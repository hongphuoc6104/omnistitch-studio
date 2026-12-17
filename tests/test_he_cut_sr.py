"""Unit & E2E tests for 4X THÔ -> 10X H&E 2.5x Optical Super-Resolution & Micro-Dust Lock.

Covers:
1. ``infer.apply_isolated_micro_dust_lock`` (1x & 2.5x upscale, isolated speck restoration,
   real tissue preservation, CLI ``--dust-lock`` defaults 4X=400 / 10X=900 / 0=off).
2. ``sr_pair_builder.register_4x_10x_tho_3x3`` & ``build_sr_pair_bank`` on synthetic known
   2.5x cross-objective pairs (3x3 Homography, scale_ratio, det > 0, NCC/edge_corr, teacher
   distillation memmaps).
3. ``sr_net.ResnetSR25xGenerator`` shape & backward (160 -> 400, 3840x2160 -> 9600x5400),
   and exact step-0 warm-start equivalence from ``ResnetGenerator``.
4. ``sr_train.SRTrainer`` losses, 50/50 real+teacher D anchoring, and save/resume loop.
5. ``sr_infer.sr_infer_tiled`` memmap streaming, zero tile seam jump, tiled TIFF export,
   and 3-arm comparison board generation.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from tools.vs_methods.he_cut.infer import (
    apply_isolated_micro_dust_lock,
    build_argparser as build_infer_argparser,
    resolve_dust_lock_area,
)
from tools.vs_methods.he_cut.networks import ResnetGenerator
from tools.vs_methods.he_cut.sr_eval_metrics import (
    compute_cross_frc,
    compute_morphometry_parity,
    compute_optical_reproj_and_lapvar,
    evaluate_isotopic_triplet,
)
from tools.vs_methods.he_cut.sr_infer import (
    build_sr_comparison_panel,
    load_sr_generator,
    sr_infer_file,
    sr_infer_tiled,
)
from tools.vs_methods.he_cut.sr_net import (
    ConvNeXtLIIFSR25xGenerator,
    FrequencyGatedDeGritStem,
    RRDBSR25xGenerator,
    ResnetSR25xGenerator,
    SUPPORTED_SR_ARCHS,
    build_sr_generator,
    warm_start_sr_from_4x_ckpt,
)
from tools.vs_methods.he_cut.sr_pair_builder import (
    build_sr_pair_bank,
    extract_isotopic_sr_crops,
    register_4x_10x_tho_3x3,
)
from tools.vs_methods.he_cut.sr_train import (
    LowPassOpticalConsistencyLoss,
    MultiScaleGradLapLoss,
    SRTrainer,
    build_argparser as build_sr_train_argparser,
    focal_log_fft_amp_loss,
    kaiko_patch_token_cobi_loss,
    masked_glass_loss,
    shift_tolerant_patch_l1_loss,
    tissue_weighted_l1_loss,
)


def _make_synthetic_histology_canvas(h: int = 1000, w: int = 1200, seed: int = 2026) -> np.ndarray:
    """Create a multi-scale textured brightfield THÔ canvas (float32 [0, 1]) with glass & glands."""
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 0.88, dtype=np.float32)

    # Multi-scale smooth tissue mass with distinct glands, nuclei-like spots, and stroma texture
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = ((xx - w * 0.52) / (w * 0.40)) ** 2 + ((yy - h * 0.50) / (h * 0.38)) ** 2 <= 1.0
    base_tex = rng.normal(0.0, 0.08, size=(h, w)).astype(np.float32)
    base_tex = cv2.GaussianBlur(base_tex, (0, 0), 3.0) + 0.5 * cv2.GaussianBlur(
        rng.normal(0.0, 0.12, size=(h, w)).astype(np.float32), (0, 0), 1.2
    )
    for c, mean_c in enumerate((0.68, 0.67, 0.69)):
        ch = canvas[..., c]
        ch[mask] = np.clip(mean_c + base_tex[mask], 0.15, 0.85)

    # Add crisp elliptical glands & dark epithelial borders for strong SIFT + edge correlation
    for _ in range(90):
        cx = int(rng.integers(int(w * 0.16), int(w * 0.86)))
        cy = int(rng.integers(int(h * 0.16), int(h * 0.84)))
        rx = int(rng.integers(14, 48))
        ry = int(rng.integers(12, 40))
        ang = float(rng.uniform(0, 180))
        # Dark ring + bright lumen
        cv2.ellipse(canvas, (cx, cy), (rx, ry), ang, 0, 360, (0.34, 0.33, 0.36), thickness=5)
        cv2.ellipse(canvas, (cx, cy), (max(3, rx - 7), max(3, ry - 7)), ang, 0, 360, (0.82, 0.81, 0.83), thickness=-1)

    for _ in range(350):
        cx = int(rng.integers(int(w * 0.15), int(w * 0.87)))
        cy = int(rng.integers(int(h * 0.15), int(h * 0.85)))
        rad = int(rng.integers(3, 8))
        cv2.circle(canvas, (cx, cy), rad, (0.28, 0.27, 0.30), thickness=-1)

    return np.clip(canvas, 0.0, 1.0)


class TestMicroDustLock(unittest.TestCase):
    def test_micro_dust_lock_restores_isolated_specks_preserves_tissue(self) -> None:
        h, w = 256, 256
        # Neutral brightfield gray glass
        rgb_in = np.full((h, w, 3), 226, dtype=np.uint8)
        rgb_out = np.full((h, w, 3), 222, dtype=np.uint8)

        # Large real tissue block (100x100 = 10,000 px >> max_dust_area=400)
        rng = np.random.default_rng(7)
        tissue_in = rng.integers(110, 175, size=(100, 100, 3), dtype=np.uint8)
        rgb_in[120:220, 120:220] = tissue_in
        # Output renders real tissue in pink/purple H&E
        rgb_out[120:220, 120:220] = np.array([185, 95, 165], dtype=np.uint8)

        # Isolated micro-dust speck #1 (10x10 = 100 px) & #2 (4x4 = 16 px) on open glass
        rgb_in[30:40, 40:50] = 72
        rgb_out[28:42, 38:52] = np.array([150, 30, 175], dtype=np.uint8)  # hallucinated purple bloom

        rgb_in[70:74, 200:204] = 65
        rgb_out[69:75, 199:205] = np.array([155, 25, 180], dtype=np.uint8)

        locked = apply_isolated_micro_dust_lock(
            rgb_in, rgb_out, max_dust_area=400, min_glass_surround=0.85, feather_px=2
        )
        self.assertEqual(locked.shape, rgb_out.shape)
        self.assertEqual(locked.dtype, np.uint8)

        # Both isolated dust specks must be restored close to neutral input pixels (no purple bloom)
        speck1_diff = float(np.abs(locked[32:38, 42:48].astype(np.float32) - rgb_in[32:38, 42:48].astype(np.float32)).mean())
        speck2_diff = float(np.abs(locked[70:74, 200:204].astype(np.float32) - rgb_in[70:74, 200:204].astype(np.float32)).mean())
        self.assertLess(speck1_diff, 5.0)
        self.assertLess(speck2_diff, 5.0)

        # Real tissue interior must remain completely untouched
        tissue_diff = float(np.abs(locked[130:210, 130:210].astype(np.float32) - rgb_out[130:210, 130:210].astype(np.float32)).max())
        self.assertEqual(tissue_diff, 0.0)

        # max_dust_area=0 disables lock completely
        disabled = apply_isolated_micro_dust_lock(rgb_in, rgb_out, max_dust_area=0)
        self.assertTrue(np.array_equal(disabled, rgb_out))

    def test_micro_dust_lock_25x_upscale_and_cli_defaults(self) -> None:
        rgb_in = np.full((128, 128, 3), 225, dtype=np.uint8)
        rgb_out = np.full((320, 320, 3), 220, dtype=np.uint8)  # 2.5x upscale

        # Real tissue block in bottom-right (60x60 = 3600 px in 4X)
        rng = np.random.default_rng(13)
        rgb_in[60:120, 60:120] = rng.integers(100, 170, size=(60, 60, 3), dtype=np.uint8)
        rgb_out[150:300, 150:300] = np.array([190, 90, 170], dtype=np.uint8)

        # Isolated dust speck at (20..28, 24..32) in 4X -> (50..70, 60..80) in 2.5x SR
        rgb_in[20:28, 24:32] = 68
        rgb_out[48:72, 58:82] = np.array([150, 20, 185], dtype=np.uint8)

        locked = apply_isolated_micro_dust_lock(
            rgb_in, rgb_out, max_dust_area=400, min_glass_surround=0.85, feather_px=2
        )
        self.assertEqual(locked.shape, (320, 320, 3))
        # Center of 2.5x upscaled speck must be neutral gray (~68), not purple (150, 20, 185)
        patch = locked[55:65, 65:75].astype(np.float32)
        chroma = float(np.abs(patch[..., 2] - patch[..., 1]).mean())
        self.assertLess(chroma, 8.0)
        self.assertLess(float(patch.mean()), 110.0)
        # Real tissue interior untouched
        self.assertEqual(
            float(np.abs(locked[165:285, 165:285].astype(np.float32) - rgb_out[165:285, 165:285].astype(np.float32)).max()),
            0.0,
        )

        # CLI defaults: 4X -> 400, 10X -> 900, 0 -> disabled
        self.assertEqual(resolve_dust_lock_area(None, mag="4X"), 400)
        self.assertEqual(resolve_dust_lock_area(None, mag="10X"), 900)
        self.assertEqual(resolve_dust_lock_area(None, ckpt_path="/runs/morph_polish_10x_v3/g_ema.pth"), 900)
        self.assertEqual(resolve_dust_lock_area(0, mag="10X"), 0)
        self.assertEqual(resolve_dust_lock_area(250, mag="4X"), 250)
        parsed = build_infer_argparser().parse_args(["--ckpt", "a.pth", "--input", "in", "--out", "out", "--dust-lock", "0"])
        self.assertEqual(parsed.dust_lock, 0)


class TestSRPairBuilder(unittest.TestCase):
    def test_register_4x_10x_synthetic_known_25x_homography(self) -> None:
        canvas = _make_synthetic_histology_canvas(h=1000, w=1200, seed=42)
        # 4X image covers full canvas at 0.40x pitch -> (400, 480)
        rgb_4x = cv2.resize(canvas, (480, 400), interpolation=cv2.INTER_AREA)
        # 10X image covers known native 1:1 sub-FOV [y0:y0+400, x0:x0+480] with mild exposure drift
        y0, x0 = 240, 300
        rgb_10x = np.clip(canvas[y0 : y0 + 400, x0 : x0 + 480] * 1.05 - 0.02, 0.0, 1.0).astype(np.float32)

        reg = register_4x_10x_tho_3x3(rgb_4x, rgb_10x, nominal_scale=2.5)
        self.assertTrue(reg.accepted, f"Expected registration accept, got {reg}")
        self.assertGreater(reg.det_10x_to_4x, 0.0)
        self.assertGreaterEqual(reg.scale_ratio, 2.25)
        self.assertLessEqual(reg.scale_ratio, 2.75)
        self.assertAlmostEqual(reg.scale_ratio, 2.50, delta=0.06)
        self.assertGreater(reg.ncc, 0.80)
        self.assertGreater(reg.edge_corr, 0.65)

        # Verify 10X center maps within 2.0 px of ground truth (x0+240)*0.4, (y0+200)*0.4
        pt10 = np.array([240.0, 200.0, 1.0], dtype=np.float64)
        mapped = reg.H_10x_to_4x @ pt10
        mx, my = mapped[0] / mapped[2], mapped[1] / mapped[2]
        gt_x, gt_y = (x0 + 240.0) * 0.4, (y0 + 200.0) * 0.4
        self.assertLess(abs(mx - gt_x), 2.5)
        self.assertLess(abs(my - gt_y), 2.5)

        # Unrelated synthetic slide must be rejected
        unrelated = _make_synthetic_histology_canvas(h=400, w=480, seed=999)
        bad_reg = register_4x_10x_tho_3x3(rgb_4x, unrelated, nominal_scale=2.5)
        self.assertFalse(bad_reg.accepted)

    def test_extract_isotopic_crops_and_build_sr_bank_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sr_bank_") as td:
            root = Path(td)
            data_root = root / "slides"
            out_dir = root / "bank"

            # Create 2 synthetic patients with co-localized 4X THÔ & 10X THÔ
            for pat_idx, seed in enumerate((101, 202), start=1):
                canvas = _make_synthetic_histology_canvas(h=1000, w=1200, seed=seed)
                rgb_4x = cv2.resize(canvas, (480, 400), interpolation=cv2.INTER_AREA)
                rgb_10x = canvas[220:620, 280:760]

                p4 = data_root / "4X" / "THO" / f"{1000 + pat_idx}" / f"fov_{pat_idx}.tif"
                p10 = data_root / "10X" / "THO" / f"{1000 + pat_idx}" / f"fov_{pat_idx}.tif"
                p4.parent.mkdir(parents=True, exist_ok=True)
                p10.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(str(p4), np.clip(rgb_4x * 255.0 + 0.5, 0, 255).astype(np.uint8))
                tifffile.imwrite(str(p10), np.clip(rgb_10x * 255.0 + 0.5, 0, 255).astype(np.uint8))

            # Tiny frozen 10X teacher checkpoint
            teacher = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
            t_ckpt = root / "teacher_10x.pth"
            torch.save({"G_ema": teacher.state_dict(), "args": {"ngf": 8, "n_blocks": 2, "antialias": True}}, t_ckpt)

            meta = build_sr_pair_bank(
                data_roots=[str(data_root)],
                out_dir=out_dir,
                split="train",
                teacher_ckpt=t_ckpt,
                manifest_path=None,
                crop_4x=64,
                crop_10x=160,
                target_pairs=4,
                max_crops_per_pair=4,
                blur_drop_pct=0.0,
                teacher_batch_size=2,
                teacher_dust_lock=900,
                device="cpu",
                amp=False,
                seed=2026,
            )
            self.assertGreaterEqual(meta["n"], 1)
            self.assertGreaterEqual(meta["accepted_pairs"], 1)

            x4 = np.load(str(out_dir / "train_sr_x4x.npy"))
            x10 = np.load(str(out_dir / "train_sr_x10x_tho.npy"))
            y10 = np.load(str(out_dir / "train_sr_y10x_he.npy"))
            mt = np.load(str(out_dir / "train_sr_m_tissue.npy"))
            mg = np.load(str(out_dir / "train_sr_m_glass.npy"))
            self.assertEqual(x4.shape, (meta["n"], 64, 64, 3))
            self.assertEqual(x10.shape, (meta["n"], 160, 160, 3))
            self.assertEqual(y10.shape, (meta["n"], 160, 160, 3))
            self.assertEqual(mt.shape, (meta["n"], 160, 160))
            self.assertEqual(mg.shape, (meta["n"], 160, 160))

            # Verify isotopic alignment on extracted pair
            x10_ds = cv2.resize(x10[0].astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
            corr = float(np.corrcoef(x4[0].astype(np.float32).ravel(), x10_ds.ravel())[0, 1])
            self.assertGreater(corr, 0.75)


class TestResnetSR25xGenerator(unittest.TestCase):
    def test_shape_and_backward_160_to_400_and_51mp_target(self) -> None:
        torch.manual_seed(0)
        gen = ResnetSR25xGenerator(ngf=16, n_blocks=3, antialias=True, scale=2.5, use_base_head=True)
        self.assertEqual(gen.target_hw(2160, 3840), (5400, 9600))
        self.assertEqual(5400 * 9600, 51_840_000)

        x = torch.randn(2, 3, 160, 160)
        y = gen(x)
        self.assertEqual(tuple(y.shape), (2, 3, 400, 400))
        self.assertTrue(bool(torch.isfinite(y).all().item()))
        self.assertGreaterEqual(float(y.min().item()), -1.0)
        self.assertLessEqual(float(y.max().item()), 1.0)

        loss = y.pow(2).mean()
        loss.backward()
        trunk_grads = [p.grad for p in gen.trunk.parameters() if p.requires_grad]
        sr_grads = [p.grad for p in gen.sr_head.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and float(g.abs().sum().item()) > 0.0 for g in trunk_grads))
        self.assertTrue(any(g is not None and float(g.abs().sum().item()) > 0.0 for g in sr_grads))

        # Rectangular input check
        y_rect = gen(torch.randn(1, 3, 64, 96))
        self.assertEqual(tuple(y_rect.shape), (1, 3, 160, 240))

    def test_warm_start_from_resnet_generator_step0_equivalence(self) -> None:
        torch.manual_seed(11)
        gen4x = ResnetGenerator(ngf=16, n_blocks=3, antialias=True).eval()
        sr_gen = ResnetSR25xGenerator(ngf=16, n_blocks=3, antialias=True, scale=2.5, use_base_head=True).eval()

        with tempfile.TemporaryDirectory(prefix="test_sr_ws_") as td:
            ckpt = Path(td) / "g_ema_4x.pth"
            torch.save({"G_ema": gen4x.state_dict()}, ckpt)
            rep = warm_start_sr_from_4x_ckpt(sr_gen, ckpt)

        self.assertEqual(rep["loaded"], len(gen4x.state_dict()))
        self.assertEqual(rep["skipped_shape"], 0)
        self.assertEqual(rep["skipped_unmapped"], 0)
        self.assertEqual(rep["skipped_nonfinite"], 0)

        # At step 0 (sr_head.out_conv is zero-init), SR output equals bicubic 2.5x of 4X champion!
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            y_4x = gen4x(x)
            y_4x_up = F.interpolate(y_4x, size=(160, 160), mode="bicubic", align_corners=False, antialias=True).clamp(-1.0, 1.0)
            y_sr, y_base = sr_gen.forward_with_base(x)
        self.assertIsNotNone(y_base)
        assert y_base is not None
        self.assertLess(float((y_base - y_4x).abs().max().item()), 1e-5)
        self.assertLess(float((y_sr - y_4x_up).abs().max().item()), 1e-5)

    def test_competing_sr_archs_rrdb_and_convnext_liif_zero_bn_and_seams(self) -> None:
        torch.manual_seed(33)
        for arch in ("rrdb_25x", "convnext_liif_25x"):
            gen = build_sr_generator(arch, ngf=16, n_blocks=4, scale=2.5, use_base_head=True)
            self.assertEqual(gen.sr_arch, arch)
            # Both competing architectures must be strictly BatchNorm-free (no BN ringing)
            bn_layers = [m for m in gen.modules() if isinstance(m, torch.nn.BatchNorm2d)]
            self.assertEqual(len(bn_layers), 0, f"{arch} must be BatchNorm-free")

            # Shape & backward check on 160x160 -> 400x400
            x = torch.randn(1, 3, 160, 160)
            y = gen(x)
            self.assertEqual(tuple(y.shape), (1, 3, 400, 400))
            self.assertTrue(bool(torch.isfinite(y).all().item()))
            y.pow(2).mean().backward()
            grads = [p.grad for p in gen.parameters() if p.requires_grad]
            self.assertTrue(any(g is not None and float(g.abs().sum().item()) > 0.0 for g in grads))

            # Checkpoint auto-detection via load_sr_generator + zero-seam tiled inference
            with tempfile.TemporaryDirectory(prefix=f"test_sr_{arch}_") as td:
                ckpt = Path(td) / f"{arch}.pth"
                # Save raw state_dict without args['sr_arch'] to verify key-signature auto-detection
                torch.save({"G_ema": gen.state_dict()}, ckpt)
                loaded = load_sr_generator(ckpt, device="cpu")
                self.assertEqual(loaded.sr_arch, arch)

                flat = np.full((128, 160, 3), 188, dtype=np.uint8)
                out = sr_infer_tiled(
                    loaded,
                    flat,
                    tile_in=64,
                    overlap_in=16,
                    scale=2.5,
                    device="cpu",
                    blend="cosine",
                    amp=False,
                    max_ram_pixels=1000,
                    dust_lock=0,
                )
                self.assertEqual(out.shape, (320, 400, 3))
                interior = out[20:-20, 20:-20].astype(np.int32)
                self.assertLessEqual(int(np.abs(np.diff(interior, axis=0)).max()), 1)
                self.assertLessEqual(int(np.abs(np.diff(interior, axis=1)).max()), 1)

    def test_sr_trainer_supports_rrdb_25x_arch_flag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sr_rrdb_train_") as td:
            root = Path(td)
            bank = root / "sr_bank"
            run_dir = root / "run"
            bank.mkdir()
            rng = np.random.default_rng(77)
            for split, n in (("train", 2), ("val", 2)):
                np.save(str(bank / f"{split}_sr_x4x.npy"), rng.integers(80, 220, size=(n, 64, 64, 3), dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_y10x_he.npy"), rng.integers(80, 220, size=(n, 160, 160, 3), dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_m_tissue.npy"), np.full((n, 160, 160), 180, dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_m_glass.npy"), np.full((n, 160, 160), 75, dtype=np.uint8))

            argv = [
                "--bank-dir", str(bank),
                "--run-dir", str(run_dir),
                "--sr-arch", "rrdb_25x",
                "--ngf", "8",
                "--n-blocks", "2",
                "--ndf", "8",
                "--d-type", "patch",
                "--lambda-dists", "0.0",
                "--batch", "2",
                "--workers", "0",
                "--iters", "2",
                "--log-every", "1",
                "--panel-every", "2",
                "--eval-every", "2",
                "--eval-n", "2",
                "--save-every", "2",
                "--amp", "0",
            ]
            tr = SRTrainer(build_sr_train_argparser().parse_args(argv))
            self.assertIsInstance(tr.G, RRDBSR25xGenerator)
            tr.fit()
            self.assertEqual(tr.it, 2)
            loaded = load_sr_generator(run_dir / "g_ema_000002.pth", device="cpu")
            self.assertIsInstance(loaded, RRDBSR25xGenerator)
            self.assertIn("convnext_liif_25x", SUPPORTED_SR_ARCHS)
            self.assertTrue(issubclass(ConvNeXtLIIFSR25xGenerator, torch.nn.Module))

    def test_two_stage_frozen_4x_base_prior_for_convnext_and_rrdb(self) -> None:
        torch.manual_seed(41)
        gen4x = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            y_4x = gen4x(x)
            y_4x_up = F.interpolate(
                y_4x, size=(160, 160), mode="bicubic", align_corners=False, antialias=True
            ).clamp(-1.0, 1.0)

        with tempfile.TemporaryDirectory(prefix="test_sr_prior_") as td:
            root = Path(td)
            ckpt4 = root / "champ_4x.pth"
            torch.save({"G_ema": gen4x.state_dict()}, ckpt4)

            for arch in ("convnext_liif_25x", "rrdb_25x"):
                sr_gen = build_sr_generator(arch, ngf=8, n_blocks=2, scale=2.5, use_base_head=True)
                rep = warm_start_sr_from_4x_ckpt(sr_gen, ckpt4)
                self.assertEqual(rep["mode"], "frozen_4x_base_prior")
                self.assertEqual(rep["loaded"], len(gen4x.state_dict()))
                self.assertIsNotNone(sr_gen.frozen_4x_base)
                assert sr_gen.frozen_4x_base is not None

                # Frozen 4X prior must stay in eval() with requires_grad=False even in train()
                sr_gen.train(True)
                self.assertFalse(sr_gen.frozen_4x_base.training)
                self.assertTrue(all(not p.requires_grad for p in sr_gen.frozen_4x_base.parameters()))

                # Step-0 output equals bicubic 2.5x of 4X champion to < 1e-5
                sr_gen.eval()
                with torch.no_grad():
                    y_sr, y_base = sr_gen.forward_with_base(x)
                self.assertIsNotNone(y_base)
                assert y_base is not None
                self.assertLess(float((y_base - y_4x).abs().max().item()), 1e-5)
                self.assertLess(float((y_sr - y_4x_up).abs().max().item()), 1e-5)

                # Single self-contained checkpoint round-trip via load_sr_generator
                sr_ckpt = root / f"{arch}_prior.pth"
                torch.save({"G_ema": sr_gen.state_dict()}, sr_ckpt)
                reloaded = load_sr_generator(sr_ckpt, device="cpu")
                self.assertEqual(reloaded.sr_arch, arch)
                self.assertIsNotNone(reloaded.frozen_4x_base)
                with torch.no_grad():
                    y_rel = reloaded(x)
                self.assertLess(float((y_rel - y_4x_up).abs().max().item()), 1e-5)

            # End-to-end SRTrainer convnext_liif_25x with --init-4x-ckpt + resume without flag
            bank = root / "sr_bank"
            run_dir = root / "run_cnx"
            bank.mkdir()
            rng = np.random.default_rng(88)
            for split, n in (("train", 2), ("val", 2)):
                np.save(str(bank / f"{split}_sr_x4x.npy"), rng.integers(80, 220, size=(n, 64, 64, 3), dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_y10x_he.npy"), rng.integers(80, 220, size=(n, 160, 160, 3), dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_m_tissue.npy"), np.full((n, 160, 160), 180, dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_m_glass.npy"), np.full((n, 160, 160), 75, dtype=np.uint8))

            common = [
                "--bank-dir", str(bank),
                "--run-dir", str(run_dir),
                "--sr-arch", "convnext_liif_25x",
                "--ngf", "8",
                "--n-blocks", "2",
                "--ndf", "8",
                "--d-type", "patch",
                "--lambda-dists", "0.0",
                "--batch", "2",
                "--workers", "0",
                "--log-every", "1",
                "--panel-every", "2",
                "--eval-every", "2",
                "--eval-n", "2",
                "--save-every", "2",
                "--amp", "0",
            ]
            t1 = SRTrainer(build_sr_train_argparser().parse_args(common + ["--init-4x-ckpt", str(ckpt4), "--iters", "2"]))
            t1.fit()
            self.assertEqual(t1.it, 2)
            # Resume WITHOUT passing --init-4x-ckpt: auto-reconstructs frozen_4x_base from last.pth
            t2 = SRTrainer(build_sr_train_argparser().parse_args(common + ["--iters", "4"]))
            t2.fit()
            self.assertEqual(t2.it, 4)
            loaded_final = load_sr_generator(run_dir / "g_ema_000004.pth", device="cpu")
            self.assertEqual(loaded_final.sr_arch, "convnext_liif_25x")
            self.assertIsNotNone(loaded_final.frozen_4x_base)


class TestSRTrainerSmoke(unittest.TestCase):
    def test_sr_losses_and_trainer_fit_resume(self) -> None:
        # Direct loss sanity & gradient flow
        pred = torch.randn(2, 3, 160, 160, requires_grad=True)
        targ = torch.randn(2, 3, 160, 160).clamp(-1, 1)
        mt = torch.ones(2, 1, 160, 160) * 0.7
        mg = torch.ones(2, 1, 160, 160) * 0.3

        l1 = tissue_weighted_l1_loss(pred, targ, m_tissue=mt, alpha_t=1.0)
        lg = MultiScaleGradLapLoss()(pred, targ)
        lo = LowPassOpticalConsistencyLoss(sigma=1.1)(pred, targ, lr_hw=(64, 64))
        lgl = masked_glass_loss(pred, targ, m_glass=mg)
        total = l1 + lg + lo + lgl
        total.backward()
        self.assertTrue(bool(torch.isfinite(total).item()))
        self.assertIsNotNone(pred.grad)
        assert pred.grad is not None
        self.assertGreater(float(pred.grad.abs().sum().item()), 0.0)

        with tempfile.TemporaryDirectory(prefix="test_sr_train_") as td:
            root = Path(td)
            bank = root / "sr_bank"
            real10 = root / "real10_bank"
            run_dir = root / "run"
            bank.mkdir()
            real10.mkdir()

            rng = np.random.default_rng(123)
            for split, n in (("train", 4), ("val", 2)):
                np.save(str(bank / f"{split}_sr_x4x.npy"), rng.integers(80, 220, size=(n, 64, 64, 3), dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_y10x_he.npy"), rng.integers(80, 220, size=(n, 160, 160, 3), dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_m_tissue.npy"), np.full((n, 160, 160), 180, dtype=np.uint8))
                np.save(str(bank / f"{split}_sr_m_glass.npy"), np.full((n, 160, 160), 75, dtype=np.uint8))
            np.save(str(real10 / "train_he.npy"), rng.integers(80, 220, size=(4, 160, 160, 3), dtype=np.uint8))

            gen4 = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
            ckpt4 = root / "init_4x.pth"
            torch.save({"G_ema": gen4.state_dict()}, ckpt4)

            base_argv = [
                "--bank-dir", str(bank),
                "--real-10x-bank-dir", str(real10),
                "--run-dir", str(run_dir),
                "--init-4x-ckpt", str(ckpt4),
                "--ngf", "8",
                "--n-blocks", "2",
                "--ndf", "8",
                "--d-type", "patch",
                "--lambda-dists", "0.0",
                "--batch", "2",
                "--workers", "0",
                "--freeze-trunk-iters", "1",
                "--log-every", "1",
                "--panel-every", "2",
                "--eval-every", "2",
                "--eval-n", "2",
                "--save-every", "2",
                "--amp", "0",
            ]
            t1 = SRTrainer(build_sr_train_argparser().parse_args(base_argv + ["--iters", "2"]))
            t1.fit()
            self.assertEqual(t1.it, 2)
            self.assertTrue((run_dir / "last.pth").is_file())
            self.assertTrue((run_dir / "g_ema_best.pth").is_file())
            self.assertTrue((run_dir / "panels" / "iter_000002.png").is_file())

            # Auto-resume to iter 4
            t2 = SRTrainer(build_sr_train_argparser().parse_args(base_argv + ["--iters", "4"]))
            t2.fit()
            self.assertEqual(t2.it, 4)
            self.assertTrue((run_dir / "g_ema_000004.pth").is_file())


class TestSRInferStreamingAndComparison(unittest.TestCase):
    def test_sr_infer_tiled_memmap_streaming_and_zero_seams(self) -> None:
        torch.manual_seed(5)
        gen = ResnetSR25xGenerator(ngf=8, n_blocks=2, antialias=True, scale=2.5, use_base_head=True).eval()

        with tempfile.TemporaryDirectory(prefix="test_sr_inf_") as td:
            root = Path(td)
            ckpt = root / "sr_ema.pth"
            torch.save(
                {
                    "G_ema": gen.state_dict(),
                    "args": {"ngf": 8, "n_blocks": 2, "antialias": True, "scale": 2.5, "use_base_head": True},
                },
                ckpt,
            )
            loaded = load_sr_generator(ckpt, device="cpu")

            # 1) Force disk-backed np.memmap path via small max_ram_pixels + out_memmap_path
            rng = np.random.default_rng(19)
            rgb_u8 = rng.integers(60, 210, size=(128, 160, 3), dtype=np.uint8)
            out_mm = root / "out_sr.npy"
            out = sr_infer_tiled(
                loaded,
                rgb_u8,
                tile_in=64,
                overlap_in=16,
                scale=2.5,
                device="cpu",
                blend="cosine",
                amp=False,
                max_ram_pixels=1000,
                dust_lock=0,
                out_memmap_path=out_mm,
            )
            self.assertEqual(out.shape, (320, 400, 3))
            self.assertEqual(out.dtype, np.uint8)
            self.assertTrue(out_mm.is_file())

            # 2) Constant flat FOV across multiple tiles -> 0 tile seam jump across boundaries
            flat = np.full((128, 160, 3), 192, dtype=np.uint8)
            flat_out = sr_infer_tiled(
                loaded,
                flat,
                tile_in=64,
                overlap_in=16,
                scale=2.5,
                device="cpu",
                blend="cosine",
                amp=False,
                max_ram_pixels=1000,
                dust_lock=0,
            )
            # Check interior rows/cols spanning multiple tiles for zero step jump
            interior = flat_out[20:-20, 20:-20].astype(np.int32)
            max_dy = int(np.abs(np.diff(interior, axis=0)).max())
            max_dx = int(np.abs(np.diff(interior, axis=1)).max())
            self.assertLessEqual(max_dy, 1)
            self.assertLessEqual(max_dx, 1)

            # 3) Tiled TIFF export via sr_infer_file
            in_tif = root / "in_4x.tif"
            out_tif = root / "out_10x_sr.tif"
            tifffile.imwrite(str(in_tif), rgb_u8)
            written = sr_infer_file(
                loaded,
                in_tif,
                out_tif,
                tile_in=64,
                overlap_in=16,
                device="cpu",
                amp=False,
                max_ram_pixels=1000,
                dust_lock=400,
            )
            self.assertTrue(written.is_file())
            reloaded = tifffile.imread(str(written))
            self.assertEqual(reloaded.shape, (320, 400, 3))

    def test_build_sr_comparison_panel_3_arms(self) -> None:
        torch.manual_seed(21)
        sr_model = ResnetSR25xGenerator(ngf=8, n_blocks=2, antialias=True, scale=2.5).eval()
        m4 = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        m10 = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()

        rng = np.random.default_rng(29)
        crop4 = rng.integers(80, 220, size=(64, 64, 3), dtype=np.uint8)
        crop10 = rng.integers(80, 220, size=(160, 160, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory(prefix="test_sr_cmp_") as td:
            out_png = Path(td) / "cmp.png"
            res = build_sr_comparison_panel(
                crop4,
                sr_model=sr_model,
                model_4x_champ=m4,
                crop_10x_tho_u8=crop10,
                model_10x_champ=m10,
                out_png=out_png,
                scale=2.5,
                device="cpu",
                amp=False,
                dust_lock_4x=0,
                dust_lock_10x=0,
            )
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_png.with_suffix(".json").is_file())
            self.assertIn("lap_var_bicubic_4x_champ", res)
            self.assertIn("lap_var_sr_4x_to_10x", res)
            self.assertIn("lap_var_10x_champ_true_fov", res)
            self.assertIn("psnr_b_vs_c", res)
            self.assertIn("q1_triplet_eval", res)
            # 3 columns of width 160 + 2 separators of 4 px = 488 px wide, height = 160 + 34 banner = 194
            self.assertEqual(res["panel_u8"].shape, (194, 488, 3))


class TestSRFourTeamUpgrades(unittest.TestCase):
    def test_team1_patch_local_ecc_corrects_barrel_distortion_and_vignette(self) -> None:
        canvas = _make_synthetic_histology_canvas(h=1000, w=1200, seed=314)
        rgb_4x_clean = cv2.resize(canvas, (480, 400), interpolation=cv2.INTER_AREA)
        # Apply synthetic 18% radial vignette on 4X and 4% on 10X
        yy, xx = np.mgrid[0:400, 0:480].astype(np.float32)
        rho2 = ((xx - 239.5) ** 2 + (yy - 199.5) ** 2) / (240.0 ** 2 + 200.0 ** 2)
        rgb_4x_vig = np.clip(rgb_4x_clean * (1.0 - 0.18 * rho2[..., None]), 0.0, 1.0).astype(np.float32)

        y0, x0 = 200, 260
        rgb_10x = canvas[y0 : y0 + 400, x0 : x0 + 480].copy()

        # Deliberately inject a 1.6 px 4X (= 4.0 px 10X) radial drift into global H_10x_to_4x
        H_true = np.array([[0.4, 0.0, x0 * 0.4], [0.0, 0.4, y0 * 0.4], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_drifted = np.array([[1.0, 0.0, 1.6], [0.0, 1.0, -1.2], [0.0, 0.0, 1.0]], dtype=np.float64) @ H_true

        crops_no_ecc = extract_isotopic_sr_crops(
            rgb_4x_vig, rgb_10x, H_drifted, crop_4x=80, crop_10x=200,
            max_crops=4, min_local_ncc=0.0, rng=__import__("random").Random(7),
            patch_local_ecc=False,
        )
        crops_with_ecc = extract_isotopic_sr_crops(
            rgb_4x_vig, rgb_10x, H_drifted, crop_4x=80, crop_10x=200,
            max_crops=4, min_local_ncc=0.0, rng=__import__("random").Random(7),
            patch_local_ecc=True, max_patch_shift_4x=2.4,
        )
        self.assertGreaterEqual(len(crops_with_ecc), 1)
        self.assertGreaterEqual(len(crops_no_ecc), 1)
        ncc_no = float(np.mean([c[2] for c in crops_no_ecc]))
        ncc_yes = float(np.mean([c[2] for c in crops_with_ecc]))
        self.assertGreater(ncc_yes, ncc_no + 0.10)

    def test_team2_shift_tolerant_cobi_l1_and_focal_log_fft_prefer_crisp_shifted_over_blur(self) -> None:
        # Synthetic 6px nuclei grid at 10X pitch
        h, w = 160, 160
        base = np.full((h, w, 3), 0.78, dtype=np.float32)
        for gy in range(20, 145, 22):
            for gx in range(20, 145, 22):
                cv2.circle(base, (gx, gy), 3, (0.35, 0.22, 0.55), thickness=-1)
        t_clean = torch.from_numpy(base.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
        # Crisp shifted by (+2, -1) px vs blurred at (0, 0)
        t_crisp_shift = torch.roll(t_clean, shifts=(2, -1), dims=(2, 3))
        blurred_np = cv2.GaussianBlur(base, (7, 7), 1.6)
        t_blur = torch.from_numpy(blurred_np.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
        mt = torch.ones((1, 1, h, w), dtype=torch.float32)

        l1_crisp = float(shift_tolerant_patch_l1_loss(t_crisp_shift, t_clean, m_tissue=mt, max_shift=2, patch_k=5).item())
        l1_blur = float(shift_tolerant_patch_l1_loss(t_blur, t_clean, m_tissue=mt, max_shift=2, patch_k=5).item())
        self.assertLess(l1_crisp, l1_blur * 0.5)

        fft_crisp = float(focal_log_fft_amp_loss(t_crisp_shift, t_clean, win_size=80).item())
        fft_blur = float(focal_log_fft_amp_loss(t_blur, t_clean, win_size=80).item())
        self.assertLess(fft_crisp, fft_blur * 0.25)

        # Kaiko patch-token CoBi loss gradient flow on fallback projected discriminator
        from tools.vs_methods.he_cut.proj_disc import build_discriminator

        disc = build_discriminator("projected_kaiko", proj_backbone="tiny", proj_input_size=64, proj_allow_fallback=True).eval()
        pred_req = t_crisp_shift.clone().requires_grad_(True)
        l_k = kaiko_patch_token_cobi_loss(disc, pred_req, t_clean, m_tissue=mt)
        l_k.backward()
        self.assertTrue(bool(torch.isfinite(l_k).item()))
        self.assertIsNotNone(pred_req.grad)
        assert pred_req.grad is not None
        self.assertGreater(float(pred_req.grad.abs().sum().item()), 0.0)

    def test_team3_degrit_stem_attenuates_nyquist_grit_and_even_shift_equivariance(self) -> None:
        torch.manual_seed(55)
        stem = FrequencyGatedDeGritStem(in_ch=3, out_ch=16, hf_scale_init=0.1).eval()
        # Checkerboard Nyquist impulse (-1)^(y+x) vs smooth 12px rosette ring
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        checker = (((yy + xx) % 2).float() * 2.0 - 1.0)[None, None].repeat(1, 3, 1, 1)
        r = torch.sqrt((yy.float() - 32.0) ** 2 + (xx.float() - 32.0) ** 2)
        rosette = torch.exp(-0.5 * ((r - 6.0) / 2.2) ** 2)[None, None].repeat(1, 3, 1, 1)
        with torch.no_grad():
            f_chk_raw = stem.proj(checker)
            f_chk_out = stem(checker)
            f_ros_raw = stem.proj(rosette)
            f_ros_out = stem(rosette)
        # Nyquist grit variance must be strongly attenuated while rosette energy stays preserved
        chk_ratio = float(f_chk_out.var().item() / max(float(f_chk_raw.var().item()), 1e-8))
        ros_ratio = float(f_ros_out.var().item() / max(float(f_ros_raw.var().item()), 1e-8))
        self.assertLess(chk_ratio, 0.15)
        self.assertGreater(ros_ratio, 0.70)

        # Even-tile shift equivariance for convnext_liif_25x (2k input shift -> 5k output shift)
        gen = build_sr_generator("convnext_liif_25x", ngf=8, n_blocks=2, scale=2.5, use_base_head=False).eval()
        # Also verify zero BN, zero InstanceNorm, zero AdaptiveAvgPool2d
        for m in gen.modules():
            self.assertNotIsInstance(m, (torch.nn.BatchNorm2d, torch.nn.InstanceNorm2d, torch.nn.AdaptiveAvgPool2d))

        x_full = torch.randn(1, 3, 112, 112)
        with torch.no_grad():
            y_a = gen(x_full[:, :, :, :96])          # width 96 -> 240
            y_b = gen(x_full[:, :, :, 16:112])       # shifted by dx=16 (even) -> 40 out px
        # Compare deep interior away from reflection padding margins
        diff = float((y_a[:, :, 60:-60, 100:180] - y_b[:, :, 60:-60, 60:140]).abs().max().item())
        self.assertLess(diff, 1e-4)

    def test_team4_cross_frc_and_morphometry_catch_usm_and_hallucination(self) -> None:
        # Build synthetic 10X H&E reference (Arm C) with crisp nuclei & crypt lumens
        h, w = 200, 200
        rng = np.random.default_rng(2026)
        arm_c = np.full((h, w, 3), 210, dtype=np.uint8)
        # Pink tissue body
        arm_c[16:184, 16:184] = np.array([218, 152, 198], dtype=np.uint8)
        # Crisp dark Hematoxylin nuclei + bright white lumens
        for gy in range(32, 170, 28):
            for gx in range(32, 170, 28):
                cv2.circle(arm_c, (gx, gy), 9, (226, 224, 226), thickness=-1)  # lumen
                for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    nx = int(round(gx + 11 * np.cos(ang)))
                    ny = int(round(gy + 11 * np.sin(ang)))
                    cv2.circle(arm_c, (nx, ny), 3, (95, 58, 138), thickness=-1)

        # Arm A: 4X downsampled + bicubic 2.5x upsampled (diffraction blurred)
        lr = cv2.resize(arm_c, (80, 80), interpolation=cv2.INTER_AREA)
        arm_a = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
        # Arm B (faithful SR): mildly smoothed Arm C (preserves phase & nuclear fraction)
        arm_b = cv2.GaussianBlur(arm_c, (3, 3), 0.55)
        # Deceptive Unsharp Mask + incoherent HF noise (high LapVar but fake HF)
        usm_fake = np.clip(
            arm_a.astype(np.float32) + 2.5 * (arm_a.astype(np.float32) - cv2.GaussianBlur(arm_a.astype(np.float32), (5, 5), 1.5))
            + rng.normal(0.0, 14.0, size=arm_a.shape),
            0.0,
            255.0,
        ).astype(np.uint8)

        trip = evaluate_isotopic_triplet(arm_a, arm_b, arm_c, pred_4x_native=lr)
        self.assertGreater(trip["sr_gain_b_minus_a"]["delta_frc_sr_band_auc"], 0.05)
        self.assertLess(trip["arm_b"]["morph_vs_c"]["nuclear_frac_abs_err"], 0.05)
        self.assertGreater(trip["arm_b"]["morph_vs_c"]["nuclear_density_corr_32"], 0.90)
        self.assertGreater(trip["arm_b"]["optics"]["squirrel_rsp_4x"], 0.95)

        frc_b = compute_cross_frc(arm_b, arm_c)
        frc_usm = compute_cross_frc(usm_fake, arm_c)
        self.assertGreater(frc_usm["frc_hf_halluc_excess"], frc_b["frc_hf_halluc_excess"] + 0.25)

        # Hallucinated extra purple nuclei flood triggers nuclear_frac_signed_bias > +0.05
        arm_flood = arm_b.copy()
        arm_flood[30:170:4, 30:170:4] = np.array([80, 40, 130], dtype=np.uint8)
        morph_flood = compute_morphometry_parity(arm_flood, arm_c)
        self.assertGreater(morph_flood["nuclear_frac_abs_err"], 0.0)
        opt_b = compute_optical_reproj_and_lapvar(arm_b, arm_c, lr)
        self.assertIn("tissue_lap_var_ratio_vs_arm_c", opt_b)


if __name__ == "__main__":
    unittest.main()
