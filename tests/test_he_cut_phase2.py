"""CPU-only unit and E2E tests for HE-CUT Phase 2 (ASP-LF-CUT).

Covers:
- ``paired_bank.py``: D4 mirror recovery (det < 0), 2688x1512 -> 3840x2160 pitch
  normalization, coarse 32px density Pearson r_macro disambiguation, strict 100%
  in-bounds warp support, synthetic Nckh build_paired_bank + Focus QC + manifest guard,
  and PairedBankDataset synchronized crop/D4 + THÔ-only photometric aug + resume offset.
- ``asp.py``: automatic stride-4 layer discovery (antialias True/False), frozen G BN
  running stats during H&E/encode, disjoint F_asp parameters, Li et al. Gaussian schedule,
  neighborhood shift tolerance (r=2 vs r=0), macro-only LF opponent-chroma zero HF
  gradient vs strong macro color/glass gradient, pair IoU confidence weighting, and
  end-to-end Phase2Loss optimization + state_dict checkpoint round-trip.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from tools.vs_methods.he_cut.asp import (
    MacroLowFreqChromaLoss,
    NeighborhoodASPLoss,
    Phase2Config,
    Phase2Loss,
    pair_confidence_weights,
)
from tools.vs_methods.he_cut.networks import ResnetGenerator
from tools.vs_methods.he_cut.paired_bank import (
    PairedBankDataset,
    align_serial_pair_3x3,
    build_paired_bank,
    compute_macro_density_correlation,
    sample_paired_crops,
)


def _make_asymmetric_serial_pair(
    h: int = 256,
    w: int = 320,
    seed: int = 7,
    blur_he: bool = False,
    invert_internal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize an asymmetric tissue biopsy on real-like gray glass (~0.66 THÔ, ~0.68 H&E)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Asymmetric L-shaped + lobe silhouette so mirrors/rotations are unambiguously distinct
    main_lobe = (((xx - w * 0.42) / (w * 0.24)) ** 2 + ((yy - h * 0.50) / (h * 0.28)) ** 2) <= 1.0
    side_arm = (
        (xx >= w * 0.42)
        & (xx <= w * 0.78)
        & (yy >= h * 0.22)
        & (yy <= h * 0.44)
    )
    tail = (((xx - w * 0.24) / (w * 0.11)) ** 2 + ((yy - h * 0.72) / (h * 0.12)) ** 2) <= 1.0
    tissue = main_lobe | side_arm | tail

    # Internal density variation (bright crypt lumina vs dense mucosa) for r_macro testing
    if invert_internal:
        lumen1 = (((xx - w * 0.34) / (w * 0.06)) ** 2 + ((yy - h * 0.36) / (h * 0.07)) ** 2) <= 1.0
        dense_band = (yy > h * 0.52) & tissue
    else:
        lumen1 = (((xx - w * 0.40) / (w * 0.06)) ** 2 + ((yy - h * 0.58) / (h * 0.07)) ** 2) <= 1.0
        dense_band = (yy < h * 0.46) & tissue

    # THÔ: gray glass (~0.66), darker textured tissue (~0.38..0.50)
    tho = np.full((h, w, 3), 0.66, dtype=np.float32)
    tho += rng.normal(0.0, 0.01, size=(h, w, 3)).astype(np.float32)
    tho[tissue] = np.array([0.48, 0.47, 0.45], dtype=np.float32)
    tho[dense_band] = np.array([0.36, 0.35, 0.34], dtype=np.float32)
    tho[tissue] += rng.normal(0.0, 0.035, size=(int(tissue.sum()), 3)).astype(np.float32)
    tho[lumen1 & tissue] = np.array([0.62, 0.61, 0.60], dtype=np.float32)
    tho = np.clip(tho, 0.0, 1.0)

    # H&E: gray glass (~0.68), pink-purple eosin/hematoxylin tissue (G < min(R, B))
    he = np.full((h, w, 3), 0.68, dtype=np.float32)
    he += rng.normal(0.0, 0.008, size=(h, w, 3)).astype(np.float32)
    he[tissue] = np.array([0.64, 0.36, 0.56], dtype=np.float32)
    he[dense_band] = np.array([0.46, 0.22, 0.52], dtype=np.float32)
    # Add crisp nuclear-scale texture so Laplacian variance is high unless blurred
    nuc_tex = np.sin(xx * 0.9) * np.cos(yy * 0.9) * 0.08
    he[tissue] += nuc_tex[tissue, None]
    he[lumen1 & tissue] = np.array([0.67, 0.66, 0.67], dtype=np.float32)
    he = np.clip(he, 0.0, 1.0)
    if blur_he:
        he = cv2.GaussianBlur(he, (15, 15), 5.0)
    return tho, he


def _save_rgb01(path: Path, rgb_01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(rgb_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8).save(str(path))


class TestPairedBank(unittest.TestCase):
    def test_align_serial_pair_d4_mirror_and_raw_color(self) -> None:
        tho, he = _make_asymmetric_serial_pair(h=240, w=320, seed=11)
        # Apply horizontal mirror + realistic ~28px shift to simulate water-bath-flipped adjacent slice
        he_mir = np.ascontiguousarray(he[:, ::-1])
        M_shift = np.array([[1.0, 0.0, 28.0], [0.0, 1.0, -22.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        he_flipped_shifted = cv2.warpPerspective(
            he_mir,
            M_shift,
            (320, 240),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.68, 0.68, 0.68),
        )

        res = align_serial_pair_3x3(tho, he_flipped_shifted, max_work_side=512, search_angles=False)
        self.assertEqual(res.H_3x3.shape, (3, 3))
        self.assertTrue(np.allclose(res.H_3x3[2], [0.0, 0.0, 1.0], atol=1e-6))
        self.assertTrue(res.is_mirrored, f"Expected det<0 mirror recovery, got H={res.H_3x3}")
        self.assertLess(float(np.linalg.det(res.H_3x3[:2, :2])), 0.0)
        self.assertGreaterEqual(res.sil_iou, 0.65)
        self.assertGreaterEqual(res.r_macro, 0.60)
        self.assertEqual(res.valid_mask.shape, (240, 320))
        self.assertGreater(int((res.valid_mask == 0).sum()), 0)
        # Raw gray glass preserved (NOT white-balanced to 0.965)
        glass_med = float(np.median(res.he_warped_01[:12, :12]))
        self.assertLess(glass_med, 0.80)
        self.assertGreater(glass_med, 0.55)

    def test_align_serial_pair_pitch_normalization_2688(self) -> None:
        # Build canonical 2160x3840 THÔ and 0.70x 1512x2688 H&E of the same geometry
        tho_small, he_small = _make_asymmetric_serial_pair(h=216, w=384, seed=19)
        tho_3840 = cv2.resize(tho_small, (3840, 2160), interpolation=cv2.INTER_LINEAR)
        he_2688 = cv2.resize(he_small, (2688, 1512), interpolation=cv2.INTER_AREA)

        res = align_serial_pair_3x3(tho_3840, he_2688, max_work_side=512, search_angles=False)
        self.assertFalse(res.rescaled_2688_tho)
        self.assertTrue(res.rescaled_2688_he)
        self.assertEqual(res.tho_rgb_01.shape, (2160, 3840, 3))
        self.assertEqual(res.he_warped_01.shape, (2160, 3840, 3))
        self.assertGreaterEqual(res.sil_iou, 0.70)
        self.assertGreaterEqual(res.r_macro, 0.55)

    def test_r_macro_disambiguates_fragment_swap(self) -> None:
        # Identical outer oval, opposite internal density patterns -> high r for match, low for swap
        h, w = 160, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        oval = (((xx - 80.0) / 56.0) ** 2 + ((yy - 80.0) / 56.0) ** 2) <= 1.0
        m_a = np.zeros((h, w), dtype=np.float32)
        m_b = np.zeros((h, w), dtype=np.float32)
        m_a[oval] = 0.25 + 0.75 * (yy[oval] < 80.0).astype(np.float32)
        m_b[oval] = 0.25 + 0.75 * (yy[oval] >= 80.0).astype(np.float32)
        valid = oval.astype(np.uint8)

        r_same = compute_macro_density_correlation(m_a, m_a, valid_mask=valid, block_px=16)
        r_swap = compute_macro_density_correlation(m_a, m_b, valid_mask=valid, block_px=16)
        self.assertGreater(r_same, 0.95)
        self.assertLess(r_swap, 0.0)

    def test_sample_paired_crops_strict_in_bounds_support(self) -> None:
        tho, he = _make_asymmetric_serial_pair(h=220, w=260, seed=23)
        valid = np.ones((220, 260), dtype=np.uint8)
        # Mark a 36px border invalid and paint sentinel white (1.0) there
        valid[:36, :] = 0
        valid[:, :36] = 0
        he_marked = he.copy()
        he_marked[valid == 0] = 1.0

        crops = sample_paired_crops(
            tho,
            he_marked,
            valid,
            crop=64,
            n=12,
            border_ratio=0.25,
            rng=random.Random(42),
            min_joint_tissue=0.35,
            min_border_tissue=0.08,
        )
        self.assertGreater(len(crops), 0)
        for p_tho, p_he in crops:
            self.assertEqual(p_tho.shape, (64, 64, 3))
            self.assertEqual(p_he.shape, (64, 64, 3))
            self.assertEqual(p_tho.dtype, np.uint8)
            self.assertEqual(p_he.dtype, np.uint8)
            # No sentinel 255 white border-fill pixels leaked into any crop
            self.assertLess(int(p_he.max()), 250)

    def test_build_paired_bank_and_dataset_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data" / "4X"
            bank_dir = Path(tmp) / "bank"

            # Create 3 bilateral patients so auto-split assigns >=2 to train and 1 to val.
            # Each patient has: mirrored sharp H&E (true match), sharp non-mirrored H&E,
            # plus a blurry H&E to exercise Focus QC and cross-FOV screening.
            for idx, code in enumerate(("1033", "1044", "1055")):
                tho_a, he_a = _make_asymmetric_serial_pair(h=192, w=224, seed=100 + idx)
                tho_b, he_b_blur = _make_asymmetric_serial_pair(h=192, w=224, seed=200 + idx, blur_he=True)
                he_a_mir = np.ascontiguousarray(he_a[:, ::-1])

                _save_rgb01(root / f"{code}-YCT26" / f"{code}-YCT26_THO_A" / "fov01.png", tho_a)
                _save_rgb01(root / f"{code}-YCT26" / f"{code}-YCT26_A" / "fov01.png", he_a_mir)
                _save_rgb01(root / f"{code}-YCT26" / f"{code}-YCT26_THO_B" / "fov02.png", tho_b)
                _save_rgb01(root / f"{code}-YCT26" / f"{code}-YCT26_B" / "fov02.png", he_b_blur)

            # Missing explicit manifest must raise FileNotFoundError (no silent leakage)
            with self.assertRaises(FileNotFoundError):
                build_paired_bank(
                    [str(root)],
                    str(bank_dir),
                    mag="4X",
                    split="train",
                    crop=96,
                    manifest_path=str(Path(tmp) / "missing_manifest.json"),
                )

            meta = build_paired_bank(
                [str(root)],
                str(bank_dir),
                mag="4X",
                split="train",
                crop=96,
                target_crops=20,
                border_ratio=0.2,
                seed=2026,
                manifest_path=None,
                min_iou=0.55,
                min_r_macro=0.35,
                he_blur_drop_pct=20.0,
                max_work_side=256,
                search_angles=False,
            )
            self.assertGreater(int(meta["accepted_pairs"]), 0)
            self.assertGreaterEqual(int(meta["mirrored_pairs"]), 1)
            self.assertGreater(int(meta["n"]), 0)
            self.assertGreater(int(meta["qc_dropped_blur"]), 0)
            self.assertLess(int(meta["n"]), int(meta["n_before_qc"]))
            self.assertTrue((bank_dir / "train_pair_tho.npy").is_file())
            self.assertTrue((bank_dir / "train_pair_he.npy").is_file())
            self.assertTrue((bank_dir / "train_pair_iou.npy").is_file())
            self.assertTrue((bank_dir / "train_pair_meta.json").is_file())

            saved_meta = json.loads((bank_dir / "train_pair_meta.json").read_text())
            self.assertEqual(saved_meta["n"], meta["n"])

            # Dataset contract: keys, shapes, range, resume offset, THÔ-only exposure aug
            ds = PairedBankDataset(str(bank_dir), "train", crop=64, length=16, augment=True, seed=77, offset=0)
            sample = ds[0]
            self.assertEqual(set(sample.keys()), {"Ap", "Bp", "iou"})
            self.assertEqual(tuple(sample["Ap"].shape), (3, 64, 64))
            self.assertEqual(tuple(sample["Bp"].shape), (3, 64, 64))
            self.assertGreaterEqual(float(sample["Ap"].min()), -1.0)
            self.assertLessEqual(float(sample["Ap"].max()), 1.0)
            self.assertGreaterEqual(float(sample["Bp"].min()), -1.0)
            self.assertLessEqual(float(sample["Bp"].max()), 1.0)
            self.assertGreaterEqual(float(sample["iou"].item()), 0.55)

            ds_off = PairedBankDataset(str(bank_dir), "train", crop=64, length=16, augment=True, seed=77, offset=3)
            self.assertTrue(torch.allclose(ds[3]["Ap"], ds_off[0]["Ap"]))
            self.assertTrue(torch.allclose(ds[3]["Bp"], ds_off[0]["Bp"]))

            # Regression (#52): crop == bank_crop on read-only memmap must return writable tensor (no UserWarning)
            ds_full = PairedBankDataset(str(bank_dir), "train", crop=96, length=4, augment=False, seed=77)
            full_item = ds_full[0]
            self.assertEqual(tuple(full_item["Ap"].shape), (3, 96, 96))
            self.assertEqual(tuple(full_item["Bp"].shape), (3, 96, 96))

            # Verify shared crop + D4 geometry & THÔ-only photometric aug on identical arrays
            eq_dir = Path(tmp) / "eq_bank"
            eq_dir.mkdir()
            ramp = np.linspace(40, 210, 96 * 96 * 3, dtype=np.float32).reshape(1, 96, 96, 3).astype(np.uint8)
            np.save(str(eq_dir / "train_pair_tho.npy"), ramp)
            np.save(str(eq_dir / "train_pair_he.npy"), ramp)
            np.save(str(eq_dir / "train_pair_iou.npy"), np.array([0.82], dtype=np.float32))

            ds_nophoto = PairedBankDataset(
                str(eq_dir), "train", crop=64, length=8, augment=True, seed=12, tho_photometric_aug=False
            )
            for i in range(4):
                it_s = ds_nophoto[i]
                self.assertTrue(torch.equal(it_s["Ap"], it_s["Bp"]))

            ds_photo = PairedBankDataset(
                str(eq_dir), "train", crop=64, length=8, augment=True, seed=12, tho_photometric_aug=True
            )
            it_no = ds_nophoto[1]
            it_ph = ds_photo[1]
            # Bp (H&E) must be bit-identical with or without THÔ photometric aug; Ap must differ
            self.assertTrue(torch.equal(it_no["Bp"], it_ph["Bp"]))
            self.assertFalse(torch.equal(it_no["Ap"], it_ph["Ap"]))


class TestASPLFCut(unittest.TestCase):
    def test_stride4_layers_and_frozen_bn_stats(self) -> None:
        torch.manual_seed(0)
        for antialias in (True, False):
            gen = ResnetGenerator(ngf=16, n_blocks=4, antialias=antialias)
            gen.train()
            p2 = Phase2Loss(gen, Phase2Config(mag="4X", num_patches=32, mlp_dim=32, total_iters=1000))

            # Verify every resolved ASP tap is strictly stride-4 (H/4 x W/4)
            x = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            with torch.no_grad():
                gen.eval()
                feats = gen.encode(x, p2.asp_layers)
                gen.train()
            self.assertGreaterEqual(len(p2.asp_layers), 2)
            for f in feats:
                self.assertEqual(tuple(f.shape[-2:]), (16, 16))

            # Phase2Loss.parameters() must ONLY own F_asp (disjoint from gen.parameters())
            gen_ids = {id(p) for p in gen.parameters()}
            p2_ids = {id(p) for p in p2.parameters()}
            self.assertGreater(len(p2_ids), 0)
            self.assertEqual(len(gen_ids & p2_ids), 0)

            # Snapshot all BN running stats before Phase2Loss.compute on extreme H&E values
            bn_before = [
                (m.running_mean.clone(), m.running_var.clone())
                for m in gen.modules()
                if isinstance(m, torch.nn.BatchNorm2d)
            ]
            real_a = torch.full((2, 3, 64, 64), -0.5)
            real_b = torch.full((2, 3, 64, 64), 0.9)
            loss, logs = p2.compute(real_a, None, real_b, it=10, pair_iou=torch.tensor([0.75, 0.65]))
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(logs["p2_total"], 0.0)

            bn_after = [
                (m.running_mean.clone(), m.running_var.clone())
                for m in gen.modules()
                if isinstance(m, torch.nn.BatchNorm2d)
            ]
            for (m0, v0), (m1, v1) in zip(bn_before, bn_after):
                self.assertTrue(torch.equal(m0, m1))
                self.assertTrue(torch.equal(v0, v1))

    def test_gaussian_schedule_and_neighborhood_shift_tolerance(self) -> None:
        asp = NeighborhoodASPLoss(
            num_patches=64, radius=2, total_iters=100_000, u0=0.10, u1=0.60, mu=0.75, sigma=0.25
        )
        c_vals = torch.tensor([0.90, 0.75, 0.25, -0.25])
        # Warmup phase (t/T <= 0.10): g(u) == 0 -> all weights == 1.0
        w_warm, g_warm = asp.gaussian_weight(c_vals, it=5_000)
        self.assertAlmostEqual(g_warm, 0.0, places=6)
        self.assertTrue(torch.allclose(w_warm, torch.ones_like(c_vals), atol=1e-6))

        # Full schedule (t/T >= 0.60): g(u) == 1 -> Gaussian rejection below mu=0.75
        w_full, g_full = asp.gaussian_weight(c_vals, it=60_000)
        self.assertAlmostEqual(g_full, 1.0, places=6)
        self.assertAlmostEqual(float(w_full[0]), 1.0, places=6)
        self.assertAlmostEqual(float(w_full[1]), 1.0, places=6)
        self.assertAlmostEqual(float(w_full[2]), math.exp(-2.0), places=5)
        self.assertLess(float(w_full[3]), float(w_full[2]))

        # Contrastive ordering & shift tolerance: r=2 outperforms r=0 under a 4px (=1 grid cell) shift
        torch.manual_seed(42)
        gen = ResnetGenerator(ngf=16, n_blocks=3, antialias=True)
        real_b = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        rand_b = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        shifted_b = torch.roll(real_b, shifts=(4, 4), dims=(2, 3))

        p2_r0 = Phase2Loss(gen, Phase2Config(mag="4X", asp_radius=0, num_patches=64, mlp_dim=32, lambda_lf=0.0))
        p2_r2 = Phase2Loss(gen, Phase2Config(mag="4X", asp_radius=2, num_patches=64, mlp_dim=32, lambda_lf=0.0))
        p2_r2.f_asp.load_state_dict(p2_r0.f_asp.state_dict())

        torch.manual_seed(99)
        l_match, _ = p2_r0.compute(None, real_b, real_b, it=0)
        torch.manual_seed(99)
        l_rand, _ = p2_r0.compute(None, rand_b, real_b, it=0)
        self.assertLess(float(l_match.detach().item()), float(l_rand.detach().item()))

        torch.manual_seed(99)
        l_shift_r0, log_r0 = p2_r0.compute(None, shifted_b, real_b, it=0)
        torch.manual_seed(99)
        l_shift_r2, log_r2 = p2_r2.compute(None, shifted_b, real_b, it=0)
        self.assertGreater(log_r2["p2_cos_mean"], log_r0["p2_cos_mean"])
        self.assertLess(float(l_shift_r2.detach().item()), float(l_shift_r0.detach().item()))

    def test_macro_lf_chroma_zero_hf_gradient_and_chroma_emphasis(self) -> None:
        lf = MacroLowFreqChromaLoss(scales=(32, 64))
        h, w = 128, 128
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        real_b = torch.zeros(2, 3, h, w)
        real_b[:, 0] = 0.25
        real_b[:, 1] = -0.15
        real_b[:, 2] = 0.20

        # 1) High-frequency nuclear-scale perturbation (wavelength = 8 px): near-zero loss & grad
        hf_wave = 0.5 * torch.sin(2.0 * math.pi * xx.float() / 8.0) * torch.cos(2.0 * math.pi * yy.float() / 8.0)
        fake_hf = (real_b + hf_wave.view(1, 1, h, w)).detach().requires_grad_(True)
        loss_hf = lf(fake_hf, real_b)
        loss_hf.backward()
        self.assertLess(float(loss_hf.item()), 1e-3)
        self.assertLess(float(fake_hf.grad.abs().max().item()), 1e-4)

        # 2) Macro color/glass shift: strong loss & non-zero gradient
        fake_macro = (real_b + 0.30).detach().requires_grad_(True)
        loss_macro = lf(fake_macro, real_b)
        loss_macro.backward()
        self.assertGreater(float(loss_macro.item()), 0.04)
        self.assertGreater(float(fake_macro.grad.abs().mean().item()), 1e-6)

        # 3) Equal-magnitude green-absorption chroma shift > neutral luminance shift (3x chroma weight)
        delta_lum = torch.full_like(real_b, 0.20)
        delta_chroma = torch.zeros_like(real_b)
        delta_chroma[:, 1] = 0.20 * math.sqrt(3.0)  # same L2 norm per pixel as delta_lum
        l_lum = lf(real_b + delta_lum, real_b)
        l_chr = lf(real_b + delta_chroma, real_b)
        self.assertGreater(float(l_chr.item()), float(l_lum.item()) * 3.0)

    def test_phase2_e2e_grad_iou_weights_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(123)
        gen = ResnetGenerator(ngf=16, n_blocks=3, antialias=True)
        ns = argparse.Namespace(mag="10X", iters=50_000, lr=1e-3, num_patches=32)
        p2 = Phase2Loss(gen, ns)
        self.assertEqual(p2.cfg.asp_radius, 4)
        self.assertAlmostEqual(float(p2.cfg.lambda_asp), 0.35, places=6)
        self.assertAlmostEqual(float(p2.cfg.lambda_lf), 0.30, places=6)

        # Pair confidence clamping [0.25, 1.0]
        q = pair_confidence_weights(torch.tensor([0.50, 0.675, 0.95]), 3, torch.device("cpu"), tau_iou=0.50)
        self.assertAlmostEqual(float(q[0]), 0.25, places=6)
        self.assertAlmostEqual(float(q[1]), 0.50, places=6)
        self.assertAlmostEqual(float(q[2]), 1.00, places=6)

        opt_g = torch.optim.Adam(gen.parameters(), lr=1e-3)
        real_a = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        real_b = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0).requires_grad_(True)
        iou = torch.tensor([0.85, 0.60])

        # Verify loss scales monotonically with pair_iou
        torch.manual_seed(7)
        fake_b_det = gen(real_a).detach()
        l_hi, _ = p2.compute(real_a, fake_b_det, real_b.detach(), it=0, pair_iou=torch.tensor([0.90, 0.90]))
        torch.manual_seed(7)
        l_lo, _ = p2.compute(real_a, fake_b_det, real_b.detach(), it=0, pair_iou=torch.tensor([0.50, 0.50]))
        self.assertAlmostEqual(float(l_lo.item()) / float(l_hi.item()), 0.25, places=4)

        # Two full optimization steps updating BOTH G and F_asp, zero grad into real_b
        p2.set_lr(5e-4)
        self.assertAlmostEqual(p2.opt.param_groups[0]["lr"], 5e-4, places=8)
        for step_i in range(2):
            opt_g.zero_grad(set_to_none=True)
            p2.zero_grad()
            fake_b = gen(real_a)
            loss, logs = p2.compute(real_a, fake_b, real_b, it=step_i, pair_iou=iou)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            g_grad = sum(float(p.grad.abs().sum()) for p in gen.parameters() if p.grad is not None)
            f_grad = sum(float(p.grad.abs().sum()) for p in p2.parameters() if p.grad is not None)
            self.assertGreater(g_grad, 0.0)
            self.assertGreater(f_grad, 0.0)
            self.assertIsNone(real_b.grad)
            opt_g.step()
            p2.step()
            self.assertIn("p2_asp", logs)
            self.assertIn("p2_lf", logs)

        # Checkpoint state_dict / load_state_dict round-trip
        sd = p2.state_dict()
        p2_copy = Phase2Loss(gen, ns)
        p2_copy.load_state_dict(sd)
        for p0, p1 in zip(p2.parameters(), p2_copy.parameters()):
            self.assertTrue(torch.equal(p0, p1))
        self.assertEqual(len(p2_copy.opt.state_dict()["state"]), len(p2.opt.state_dict()["state"]))


if __name__ == "__main__":
    unittest.main()
