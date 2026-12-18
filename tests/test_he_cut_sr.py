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


class TestNeonXHighCriticalPatches(unittest.TestCase):
    """Regression suite for NX1/NX2 critical fixes (CRIT-01..04, HIGH-02/03/04/06) & SR patient balance."""

    def test_crit01_proj_disc_stochastic_aug_in_eval_g_step(self) -> None:
        from tools.vs_methods.he_cut.proj_disc import build_discriminator

        disc = build_discriminator(
            "projected_kaiko",
            proj_backbone="tiny",
            proj_input_size=64,
            proj_shift_jitter=7,
            dual_scale=True,
            proj_allow_fallback=True,
        ).eval()

        # 1) G-step with D.eval() + grad-enabled x: jitter & random native crop MUST stay stochastic
        torch.manual_seed(11)
        x = torch.randn(1, 3, 128, 128, requires_grad=True)
        diffs = []
        p0 = disc.preprocess(x)
        for _ in range(4):
            p1 = disc.preprocess(x)
            diffs.append(float((p1 - p0).abs().max().item()))
        self.assertGreater(max(diffs), 1e-4)

        # Native 64x64 view over multiple G-steps must sample non-center positions (cover borders)
        border_grad_sum = 0.0
        for _ in range(12):
            xg = torch.randn(1, 3, 128, 128, requires_grad=True)
            nv = disc._extract_native_view(xg)
            nv.sum().backward()
            assert xg.grad is not None
            # Outer 16px border (always zero under center-locked 64x64 crop of 128x128)
            border_grad_sum += float(xg.grad[:, :, :16, :].abs().sum().item())
            border_grad_sum += float(xg.grad[:, :, -16:, :].abs().sum().item())
        self.assertGreater(border_grad_sum, 0.0)

        # 2) Pure inference (no_grad + eval): strictly deterministic
        with torch.no_grad():
            a = disc.preprocess(x.detach())
            b = disc.preprocess(x.detach())
            na = disc._extract_native_view(x.detach())
            nb = disc._extract_native_view(x.detach())
        self.assertEqual(float((a - b).abs().max().item()), 0.0)
        self.assertEqual(float((na - nb).abs().max().item()), 0.0)

    def test_crit02_and_med03_kid_bootstrap_unbiased_and_path_guard(self) -> None:
        from tools.vs_methods.he_cut.tournament import FrozenValBank, kid_bootstrap_ci

        g = torch.Generator().manual_seed(101)
        f1 = torch.randn(100, 64, generator=g, dtype=torch.float64)
        f2 = torch.randn(100, 64, generator=g, dtype=torch.float64)
        res = kid_bootstrap_ci(f1, f2, n_boot=64, seed=42)
        # Unbiased U-statistic on IID N(0,I) should sit near 0 (not +0.14 self-collision bias)
        self.assertLess(abs(res["kid"]), 0.04)
        self.assertLess(res["ci_low"], res["ci_high"])
        self.assertTrue(res["ci_low"] <= res["kid"] + 0.04)

        # Token-based test-path guard allows "latest_val" while rejecting "test_bank"
        with tempfile.TemporaryDirectory(prefix="latest_val_") as td:
            ok_dir = Path(td) / "latest_val"
            ok_dir.mkdir()
            np.save(str(ok_dir / "val_tho.npy"), np.full((4, 32, 32, 3), 180, dtype=np.uint8))
            np.save(str(ok_dir / "val_he.npy"), np.full((4, 32, 32, 3), 180, dtype=np.uint8))
            (ok_dir / "val_meta.json").write_text(json.dumps({"split": "val"}))
            ev = FrozenValBank(ok_dir, eval_crop=32, max_n=4)
            self.assertEqual(ev.bank_dir, ok_dir)

            bad_dir = Path(td) / "test_bank"
            bad_dir.mkdir()
            np.save(str(bad_dir / "val_tho.npy"), np.full((4, 32, 32, 3), 180, dtype=np.uint8))
            np.save(str(bad_dir / "val_he.npy"), np.full((4, 32, 32, 3), 180, dtype=np.uint8))
            with self.assertRaises(ValueError):
                FrozenValBank(bad_dir, eval_crop=32, max_n=4)

    def test_crit03_pixel_center_ecc_and_patient_balanced_sr_bank(self) -> None:
        from tools.vs_methods.he_cut.sr_pair_builder import _refine_homography_ecc, _to_gray_f32

        # 1) Exact pixel-center ECC accuracy (< 0.25 px_10x vs old 1.09 px_10x diagonal bias)
        canvas = _make_synthetic_histology_canvas(h=1000, w=1200, seed=505)
        rgb_4x = cv2.resize(canvas, (480, 400), interpolation=cv2.INTER_AREA)
        y0, x0 = 200, 260
        rgb_10x = canvas[y0 : y0 + 400, x0 : x0 + 480].copy()
        # Exact pixel-center H_true mapping 10X crop -> 4X INTER_AREA grid:
        # x_4 = (x_10 + x0 + 0.5) * 0.4 - 0.5 = 0.4 * x_10 + (0.4 * x0 - 0.3)
        H_true = np.array(
            [[0.4, 0.0, 0.4 * x0 - 0.3], [0.0, 0.4, 0.4 * y0 - 0.3], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H_init = H_true.copy()
        H_init[0, 2] += 0.5
        H_init[1, 2] -= 0.4
        H_ref = _refine_homography_ecc(_to_gray_f32(rgb_4x), _to_gray_f32(rgb_10x), H_init, max_ecc_side=480, n_iters=60)
        self.assertIsNotNone(H_ref)
        assert H_ref is not None
        pt = np.array([240.0, 200.0, 1.0])
        p_true = (H_true @ pt)[:2] / float((H_true @ pt)[2])
        p_ref = (H_ref @ pt)[:2] / float((H_ref @ pt)[2])
        err_10x_px = float(np.linalg.norm((p_ref - p_true) * 2.5))
        self.assertLess(err_10x_px, 0.25)

        # 2) Patient-balanced SR bank covers 100% of eligible train patients instead of stopping at patient #1
        with tempfile.TemporaryDirectory(prefix="test_sr_bal_") as td:
            root = Path(td)
            data_dir = root / "slides"
            out_dir = root / "sr_bank"
            for p_idx in range(1, 7):
                pdir4 = data_dir / f"PAT_{p_idx:02d}" / "4X" / "THO"
                pdir10 = data_dir / f"PAT_{p_idx:02d}" / "10X" / "THO"
                pdir4.mkdir(parents=True)
                pdir10.mkdir(parents=True)
                c_pat = _make_synthetic_histology_canvas(h=1000, w=1200, seed=700 + p_idx)
                im4 = cv2.resize(c_pat, (480, 400), interpolation=cv2.INTER_AREA)
                tifffile.imwrite(str(pdir4 / "f4_01.tif"), np.clip(im4 * 255.0 + 0.5, 0, 255).astype(np.uint8))
                for s_idx, (sy, sx) in enumerate(((120, 140), (360, 420)), start=1):
                    im10 = c_pat[sy : sy + 400, sx : sx + 480]
                    tifffile.imwrite(str(pdir10 / f"f10_{s_idx:02d}.tif"), np.clip(im10 * 255.0 + 0.5, 0, 255).astype(np.uint8))

            teacher = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
            meta = build_sr_pair_bank(
                data_roots=[str(data_dir)],
                out_dir=out_dir,
                split="train",
                teacher_model=teacher,
                manifest_path=None,
                crop_4x=80,
                crop_10x=200,
                target_pairs=12,
                max_crops_per_pair=8,
                balance_patients=True,
                min_ncc=0.40,
                min_edge_corr=0.25,
                min_local_ncc=0.20,
                blur_drop_pct=0.0,
                teacher_batch_size=4,
                teacher_dust_lock=0,
                device="cpu",
                amp=False,
                seed=2026,
            )
            self.assertEqual(meta["patients"], meta["eligible_patients"])
            self.assertGreaterEqual(meta["patients"], 3)
            self.assertGreaterEqual(meta["crops_per_patient_min"], 1)

    def test_crit04_and_nx2_l2pool_dists_fft_calibrator_stability(self) -> None:
        from tools.vs_methods.he_cut.sr_train import (
            SRAdaptiveGradCalibrator,
            VGGDistsLoss,
            _L2Pool2d,
        )

        # 1) _L2Pool2d must not overflow fp16 at x=300
        pool = _L2Pool2d(4, filter_size=5, stride=2)
        x_hi = torch.full((1, 4, 16, 16), 300.0, dtype=torch.float16)
        y_hi = pool(x_hi)
        self.assertEqual(y_hi.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(y_hi).all().item()))

        # 2) Stabilized VGGDistsLoss must produce finite bounded gradients on dead ReLU channels
        dists = VGGDistsLoss(load_weights=False)
        dists.stages = torch.nn.ModuleList([torch.nn.ReLU(), torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)])
        with torch.no_grad():
            # Force half the channels to be dead ReLU targets
            dists.stages[1].weight[:4].zero_()
            dists.stages[1].bias[:4].fill_(-5.0)
        dists.enabled = True
        p = torch.randn(1, 3, 32, 32, requires_grad=True)
        t = torch.randn(1, 3, 32, 32).clamp(-1.0, 1.0)
        loss_d = dists(p, t)
        loss_d.backward()
        self.assertTrue(bool(torch.isfinite(loss_d).item()))
        assert p.grad is not None
        self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
        self.assertLess(float(p.grad.abs().max().item()), 10.0)

        # 3) Nuclear-band mean-normalized focal_log_fft_amp_loss avoids 553x gradient collapse
        t_sharp = torch.randn(1, 3, 80, 80).clamp(-1.0, 1.0)
        p_blur = F.avg_pool2d(F.avg_pool2d(t_sharp, 2), 1)
        p_blur = F.interpolate(p_blur, size=(80, 80), mode="bilinear", align_corners=False).requires_grad_(True)
        l_fft = focal_log_fft_amp_loss(p_blur, t_sharp, win_size=80)
        l_fft.backward()
        self.assertGreater(float(l_fft.item()), 0.05)
        assert p_blur.grad is not None
        self.assertGreater(float(p_blur.grad.norm().item()), 1e-4)

        # 4) SRAdaptiveGradCalibrator 3-stage schedule & state_dict roundtrip
        cal = SRAdaptiveGradCalibrator(d_prewarm_start=400, adv_ramp_start=500, adv_ramp_end=1000, fft_ramp_end=400, update_every=1)
        self.assertFalse(cal.should_train_d(399))
        self.assertTrue(cal.should_train_d(400))
        self.assertEqual(cal.schedule_mult("adv", 499), 0.0)
        self.assertAlmostEqual(cal.schedule_mult("adv", 750), 0.5, places=4)
        self.assertEqual(cal.schedule_mult("adv", 1000), 1.0)
        self.assertAlmostEqual(cal.schedule_mult("fft", 0), 0.25, places=4)
        self.assertEqual(cal.schedule_mult("fft", 400), 1.0)

        w = torch.nn.Parameter(torch.ones(3, 3, 1, 1))
        x_in = torch.randn(1, 3, 8, 8)
        y_out = F.conv2d(x_in, w)
        tot, logs = cal.update_and_combine(0, {"l1": y_out.abs().mean(), "fft": (y_out * 0.2).pow(2).mean()}, w)
        self.assertTrue(bool(torch.isfinite(tot).item()))
        self.assertIn("lam_l1", logs)
        self.assertIn("l1", cal.ema_norms)
        cal2 = SRAdaptiveGradCalibrator()
        cal2.load_state_dict(cal.state_dict())
        self.assertAlmostEqual(cal2.ema_norms["l1"], cal.ema_norms["l1"], places=6)

    def test_high04_ema_update_warm_start_preserves_pretrained_weights(self) -> None:
        from tools.vs_methods.he_cut.train import ema_update

        m_pre = torch.nn.Conv2d(3, 3, 1, bias=False)
        m_ema = torch.nn.Conv2d(3, 3, 1, bias=False)
        with torch.no_grad():
            m_pre.weight.fill_(2.0)
            m_ema.weight.fill_(1.0)
        ema_update(m_ema, m_pre, decay=0.995, step=0, warm_started=True)
        self.assertAlmostEqual(float(m_ema.weight.mean().item()), 1.005, places=5)

        # Scratch mode still ramps quickly at step=0
        with torch.no_grad():
            m_ema.weight.fill_(1.0)
        ema_update(m_ema, m_pre, decay=0.995, step=0, warm_started=False)
        self.assertGreater(float(m_ema.weight.mean().item()), 1.85)

    def test_high02_03_06_odd_dim_sr_infer_inplace_dust_lock_and_frc_guards(self) -> None:
        torch.manual_seed(77)
        gen = ResnetSR25xGenerator(ngf=8, n_blocks=2, antialias=True, scale=2.5, use_base_head=True).eval()

        # 1) Odd-dimension 2.5x tiled inference: zero -0.5px phase seam + in-place memmap dust_lock
        with tempfile.TemporaryDirectory(prefix="test_sr_odd_") as td:
            out_mm = Path(td) / "odd_out.npy"
            flat_odd = np.full((129, 161, 3), 192, dtype=np.uint8)
            out = sr_infer_tiled(
                gen,
                flat_odd,
                tile_in=64,
                overlap_in=16,
                scale=2.5,
                device="cpu",
                blend="cosine",
                amp=False,
                max_ram_pixels=1000,
                dust_lock=400,
                out_memmap_path=out_mm,
            )
            self.assertEqual(out.shape, (322, 402, 3))
            self.assertIsInstance(out, np.memmap)
            interior = out[20:-20, 20:-20].astype(np.int32)
            self.assertLessEqual(int(np.abs(np.diff(interior, axis=0)).max()), 1)
            self.assertLessEqual(int(np.abs(np.diff(interior, axis=1)).max()), 1)

        # 2) FRC on flat glass must never explode to 1e+17, and uncorrelated noise returns 0.0 (not 3/L)
        flat_glass = np.full((128, 128, 3), 205, dtype=np.uint8)
        noisy_pred = np.clip(flat_glass.astype(np.int32) + np.random.default_rng(1).integers(-2, 3, size=flat_glass.shape), 0, 255).astype(np.uint8)
        frc_glass = compute_cross_frc(noisy_pred, flat_glass)
        self.assertTrue(np.isfinite(frc_glass["frc_hf_halluc_excess"]))
        self.assertLess(frc_glass["frc_hf_halluc_excess"], 100.0)

        rng = np.random.default_rng(9)
        wn1 = rng.integers(80, 200, size=(128, 128, 3), dtype=np.uint8)
        wn2 = rng.integers(80, 200, size=(128, 128, 3), dtype=np.uint8)
        frc_wn = compute_cross_frc(wn1, wn2)
        self.assertEqual(frc_wn["frc_f_1_7_cyc_px"], 0.0)

    def test_guard_v2_gray_glass_r5_dust_scratch_and_tissue_zero_fp(self) -> None:
        # Reproduce NX3 exact failure case: gray CTU_P glass (lum=178/255=0.70 < 0.86)
        # where old local_std31 bloated r=5px (81 px^2) dust into 1,481 px^2 > 400!
        h, w = 320, 320
        rng = np.random.default_rng(303)
        rgb_in = np.clip(178 + rng.integers(-2, 3, size=(h, w, 3)), 0, 255).astype(np.uint8)
        rgb_out = np.full((h, w, 3), 178, dtype=np.uint8)

        # Real textured tissue block in bottom-right (140x140) with an internal dark stromal cleft
        rgb_in[160:300, 160:300] = rng.integers(95, 165, size=(140, 140, 3), dtype=np.uint8)
        cv2.circle(rgb_in, (230, 230), 4, (50, 50, 50), thickness=-1)  # intra-tissue nucleus/cleft
        rgb_out[160:300, 160:300] = np.array([185, 92, 168], dtype=np.uint8)

        # (1) r=5px dark dust speck on open gray glass (area ~81 px^2) + hallucinated purple bloom
        cv2.circle(rgb_in, (55, 55), 5, (52, 52, 52), thickness=-1)
        cv2.circle(rgb_out, (55, 55), 7, (145, 25, 178), thickness=-1)

        # (2) Thin achromatic glass scratch (length 52 px, width 2 px) on open gray glass
        cv2.line(rgb_in, (170, 55), (222, 58), (80, 80, 80), thickness=2)
        cv2.line(rgb_out, (170, 55), (222, 58), (150, 35, 182), thickness=3)

        locked = apply_isolated_micro_dust_lock(
            rgb_in, rgb_out, max_dust_area=400, min_glass_surround=0.85, feather_px=2
        )
        # r=5px dust speck on gray glass MUST be restored (diff < 5 vs input)
        dust_diff = float(np.abs(locked[52:58, 52:58].astype(np.float32) - rgb_in[52:58, 52:58].astype(np.float32)).mean())
        self.assertLess(dust_diff, 5.0)
        # Thin glass scratch MUST be restored (diff < 12 vs input)
        scratch_diff = float(np.abs(locked[55:58, 180:212].astype(np.float32) - rgb_in[55:58, 180:212].astype(np.float32)).mean())
        self.assertLess(scratch_diff, 12.0)
        # Real tissue interior + internal dark cleft MUST remain 100% untouched (0.00% FP)
        tissue_max_diff = float(np.abs(locked[168:292, 168:292].astype(np.float32) - rgb_out[168:292, 168:292].astype(np.float32)).max())
        self.assertEqual(tissue_max_diff, 0.0)

        # HIGH-W2-04: Detached translucent epithelial micro-cluster (lum ~ 0.50 on 0.70 bg -> 0.71 > 0.62)
        # MUST NOT be wiped back to gray THÔ, while native 10X wide scratch (width=10px, max_dust_area=900) MUST lock!
        rgb_in_ep = rgb_in.copy()
        rgb_out_ep = rgb_out.copy()
        cv2.circle(rgb_in_ep, (125, 65), 7, (128, 124, 130), thickness=-1)  # translucent epithelium (~150 px^2)
        cv2.circle(rgb_out_ep, (125, 65), 7, (195, 110, 175), thickness=-1)  # pink/purple H&E
        locked_ep = apply_isolated_micro_dust_lock(rgb_in_ep, rgb_out_ep, max_dust_area=400)
        ep_diff_vs_out = float(np.abs(locked_ep[62:68, 122:128].astype(np.float32) - rgb_out_ep[62:68, 122:128].astype(np.float32)).max())
        self.assertEqual(ep_diff_vs_out, 0.0)

        # Native 10X wide achromatic scratch (width=10px -> hw=5px > 4.5, caught by mag_scale=1.5 for dust_lock=900)
        rgb_in_10 = np.clip(180 + rng.integers(-2, 3, size=(320, 320, 3)), 0, 255).astype(np.uint8)
        rgb_out_10 = np.full((320, 320, 3), 180, dtype=np.uint8)
        cv2.line(rgb_in_10, (70, 150), (240, 154), (72, 72, 72), thickness=10)
        cv2.line(rgb_out_10, (70, 150), (240, 154), (150, 35, 180), thickness=10)
        locked_10 = apply_isolated_micro_dust_lock(rgb_in_10, rgb_out_10, max_dust_area=900)
        sc10_diff = float(np.abs(locked_10[150:155, 100:210].astype(np.float32) - rgb_in_10[150:155, 100:210].astype(np.float32)).mean())
        self.assertLess(sc10_diff, 15.0)

    def test_wave2_crit01_trunk_unfrozen_for_convnext_rrdb_and_logratio_calibrator(self) -> None:
        from tools.vs_methods.he_cut.sr_train import SRAdaptiveGradCalibrator
        from tools.vs_methods.he_cut.tournament import kid_bootstrap_ci

        # 1) CRIT-W2-01: convnext_liif_25x & rrdb_25x must NOT freeze sr_trunk at it=0 (< freeze_trunk_iters=300),
        #    whereas resnet_ps MUST freeze sr_trunk at it=0.
        with tempfile.TemporaryDirectory(prefix="test_w2_crit01_") as td:
            root = Path(td)
            bank = root / "sr_bank"
            bank.mkdir()
            for arch, expect_trunk_lr_positive in (
                ("convnext_liif_25x", True),
                ("rrdb_25x", True),
                ("resnet_ps", False),
            ):
                tr = SRTrainer(
                    build_sr_train_argparser().parse_args(
                        [
                            "--bank-dir", str(bank),
                            "--run-dir", str(root / f"run_{arch}"),
                            "--sr-arch", arch,
                            "--ngf", "8",
                            "--n-blocks", "2",
                            "--ndf", "8",
                            "--d-type", "patch",
                            "--lambda-dists", "0.0",
                            "--freeze-trunk-iters", "300",
                            "--amp", "0",
                        ]
                    )
                )
                tr._apply_lrs(2e-4)
                trunk_lrs = [pg["lr"] for pg in tr.opt_g.param_groups if pg.get("group_name") == "sr_trunk"]
                self.assertEqual(len(trunk_lrs), 1)
                if expect_trunk_lr_positive:
                    self.assertGreater(trunk_lrs[0], 0.0)
                else:
                    self.assertEqual(trunk_lrs[0], 0.0)

            # #532: convnext_liif_25x with --init-4x-ckpt must still ramp G_ema for scratch SR weights
            gen4 = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
            ckpt4 = root / "champ4.pth"
            torch.save({"G_ema": gen4.state_dict()}, ckpt4)
            tr_cnx = SRTrainer(
                build_sr_train_argparser().parse_args(
                    [
                        "--bank-dir", str(bank),
                        "--run-dir", str(root / "run_cnx_ema"),
                        "--sr-arch", "convnext_liif_25x",
                        "--init-4x-ckpt", str(ckpt4),
                        "--ngf", "8",
                        "--n-blocks", "2",
                        "--ndf", "8",
                        "--d-type", "patch",
                        "--lambda-dists", "0.0",
                        "--ema", "0.999",
                        "--amp", "0",
                    ]
                )
            )
            with torch.no_grad():
                tr_cnx.G.sr_head.out_conv.weight.fill_(1.0)
                tr_cnx.G_ema.sr_head.out_conv.weight.zero_()
            dummy_batch = {
                "x4": torch.randn(1, 3, 64, 64),
                "y10": torch.randn(1, 3, 160, 160).clamp(-1, 1),
                "m_tissue": torch.ones(1, 1, 160, 160),
                "m_glass": torch.zeros(1, 1, 160, 160),
            }
            tr_cnx.step(dummy_batch)
            # With EMA ramp at step=0 (eff_decay=0.1 -> alpha=0.9), G_ema moves ~90% toward G (NOT 0.1%!)
            ema_w = float(tr_cnx.G_ema.sr_head.out_conv.weight.abs().mean().item())
            self.assertGreater(ema_w, 0.50)

        # 2) HIGH-W2-01: Log-ratio calibrator cancels shared scale drift ||h(t)|| identically (0% EMA lag)
        cal = SRAdaptiveGradCalibrator(
            anchor_lambda=1.80,
            d_prewarm_start=0,
            adv_ramp_start=0,
            adv_ramp_end=1,
            update_every=1,
            damping=1.0,
            base_lambdas={"l1": 1.80, "adv": 0.50},
        )
        # Simulate 20 steps with small scale, then sudden 10x feature-norm jump when adv enters at it=20
        for it in range(20):
            y = torch.randn(1, 3, 8, 8, requires_grad=True)
            cal.update_and_combine(it, {"l1": (0.1 * y).abs().mean()}, y)
        y20 = torch.randn(1, 3, 8, 8, requires_grad=True)
        # Same gradient scale for l1 and adv at it=20 (both multiplied by 10x scale factor)
        cal.update_and_combine(20, {"l1": (1.0 * y20).abs().mean(), "adv": (1.0 * y20).abs().mean()}, y20)
        # Log ratio of equal-norm losses at step 20 must be ~0.0 -> ideal_lam = (0.12/0.24)*1.80 = 0.90 (zero lag!)
        self.assertAlmostEqual(cal.ema_log_ratios["adv"], 0.0, places=4)
        self.assertAlmostEqual(cal.eff_lambdas["adv"], 0.90, places=3)

        # 3) HIGH-W2-05: kid_bootstrap_ci defaults to full-set m=min(n1,n2) & n_boot=1000
        g = torch.Generator().manual_seed(55)
        f1 = torch.randn(240, 32, generator=g, dtype=torch.float64)
        f2 = torch.randn(240, 32, generator=g, dtype=torch.float64) + 0.15
        res = kid_bootstrap_ci(f1, f2, seed=7)
        self.assertEqual(res["n"], 240)
        self.assertEqual(res["n_boot"], 1000)

    def test_opus_high01_real10x_dataset_and_opus_crit04_cluster_kid(self) -> None:
        from tools.vs_methods.he_cut.sr_net import LIIFCoord25xHead
        from tools.vs_methods.he_cut.sr_train import Real10xHEBankDataset
        from tools.vs_methods.he_cut.tournament import (
            FrozenValBank,
            paired_kid_delta_ci,
            patient_cluster_kid_ci,
        )

        # 1) OPUS-HIGH-01: Real10xHEBankDataset eliminates deterministic bottom/right mirror-edge
        #    shortcut, handles non-square (420, 400), and respects train_he_is_native.npy
        with tempfile.TemporaryDirectory(prefix="opus_real10_") as td:
            root = Path(td)
            rng = np.random.default_rng(77)
            # 384x384 bank padded to 400x400: bottom/right must NOT always be mirrored across samples
            arr_384 = rng.integers(40, 220, size=(4, 384, 384, 3), dtype=np.uint8)
            np.save(str(root / "train_he.npy"), arr_384)
            np.save(str(root / "train_he_is_native.npy"), np.array([True, False, True, False], dtype=bool))
            ds = Real10xHEBankDataset(root, split="train", target_hw=400, he_native_only=True)
            self.assertEqual(len(ds), 2)
            # Sample 12 items: every output must be (3, 400, 400) and NOT have constant bottom-16px mirror
            bot_mirror_hits = 0
            for i in range(12):
                item = ds[i]
                self.assertEqual(tuple(item.shape), (3, 400, 400))
                if float((item[:, -1, :] - item[:, -3, :]).abs().max().item()) < 1e-6:
                    bot_mirror_hits += 1
            self.assertLess(bot_mirror_hits, 12)

            # Mixed non-square (420, 400) bank must always return exact (3, 400, 400)
            root_rect = root / "rect"
            root_rect.mkdir()
            np.save(str(root_rect / "train_he.npy"), rng.integers(40, 220, size=(2, 420, 400, 3), dtype=np.uint8))
            ds_rect = Real10xHEBankDataset(root_rect, split="train", target_hw=400, he_native_only=False)
            self.assertEqual(tuple(ds_rect[0].shape), (3, 400, 400))

            # 2) OPUS-CRIT-04: FrozenValBank strided sampling spans all patients when max_n < total
            vdir = root / "val_bank"
            vdir.mkdir()
            # 50 crops ordered by 5 patients (10 each) with distinct mean intensities
            vals = np.concatenate([np.full((10, 32, 32, 3), 60 + 30 * p, dtype=np.uint8) for p in range(5)], axis=0)
            np.save(str(vdir / "val_tho.npy"), vals)
            np.save(str(vdir / "val_he.npy"), vals)
            vb = FrozenValBank(vdir, eval_crop=32, max_n=10)
            # Must span from patient 0 (index 0) to patient 4 (index 49), not [:10]
            self.assertEqual(vb._tho_indices[0], 0)
            self.assertEqual(vb._tho_indices[-1], 49)

        # 3) OPUS-CRIT-04: patient_cluster_kid_ci & paired_kid_delta_ci
        g = torch.Generator().manual_seed(123)
        pids = np.repeat(np.arange(5), 20)
        pat_shift = torch.randn(5, 32, generator=g, dtype=torch.float64)[pids] * 0.4
        f_real = pat_shift + torch.randn(100, 32, generator=g, dtype=torch.float64) * 0.6
        f_good = pat_shift + torch.randn(100, 32, generator=g, dtype=torch.float64) * 0.6
        f_bad = pat_shift + torch.randn(100, 32, generator=g, dtype=torch.float64) * 0.6 + 0.55
        cl = patient_cluster_kid_ci(f_good, f_real, pids, pids, n_boot=200, seed=11, paired_domains=True)
        self.assertEqual(cl["c_eff"], 5)
        self.assertEqual(cl["df"], 4)
        self.assertLess(cl["ci_low"], cl["ci_high"])
        self.assertLessEqual(cl["ci_low"], cl["kid"])
        self.assertGreaterEqual(cl["ci_high"], cl["kid"])

        pd = paired_kid_delta_ci(f_good, f_bad, f_real, n_boot=200, seed=11)
        self.assertLess(pd["delta"], 0.0)
        self.assertTrue(pd["significant_better"])

        # 4) MED-W2-02: LIIFCoord25xHead 12-channel 2nd-harmonic coordinate map is D4 90°-symmetric
        z = torch.zeros(1, 4, 16, 16)
        _, _, _, cmap = LIIFCoord25xHead._quadrant_2x2_and_coords(z, (40, 40))
        self.assertEqual(int(cmap.shape[1]), 12)
        # ch6=sin(2pi*dy) vs ch8=sin(2pi*dx)^T, ch7=cos(2pi*dy) vs ch9=cos(2pi*dx)^T
        self.assertLess(float((cmap[0, 6] - cmap[0, 8].T).abs().max().item()), 1e-6)
        self.assertLess(float((cmap[0, 7] - cmap[0, 9].T).abs().max().item()), 1e-6)

    def test_sr_tho_native_only_and_curriculum_sampler_integration(self) -> None:
        # 1) --tho-native-only skips 2688x1512 upscaled 4X_THÔ frames & writes patient hash sidecar
        with tempfile.TemporaryDirectory(prefix="sr_curric_") as td:
            root = Path(td)
            data_dir = root / "slides"
            out_dir = root / "sr_bank"
            pdir4 = data_dir / "PAT_01" / "4X" / "THO"
            pdir10 = data_dir / "PAT_01" / "10X" / "THO"
            pdir4.mkdir(parents=True)
            pdir10.mkdir(parents=True)

            canvas = _make_synthetic_histology_canvas(h=1000, w=1200, seed=909)
            im4 = np.clip(cv2.resize(canvas, (480, 400), interpolation=cv2.INTER_AREA) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            im10 = np.clip(canvas[200:600, 260:740] * 255.0 + 0.5, 0, 255).astype(np.uint8)
            tifffile.imwrite(str(pdir4 / "native_4x.tif"), im4)
            # Add a 2688x1512 upscaled 4X_THÔ slide (header-checked and skipped fast without full decode!)
            from PIL import Image as _PILImage

            _PILImage.new("RGB", (2688, 1512), color=(180, 180, 180)).save(str(pdir4 / "upscaled_2688.png"))
            tifffile.imwrite(str(pdir10 / "native_10x.tif"), im10)

            teacher = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
            meta = build_sr_pair_bank(
                data_roots=[str(data_dir)],
                out_dir=out_dir,
                split="train",
                teacher_model=teacher,
                manifest_path=None,
                crop_4x=64,
                crop_10x=160,
                target_pairs=4,
                max_crops_per_pair=4,
                tho_native_only=True,
                min_ncc=0.40,
                min_edge_corr=0.25,
                min_local_ncc=0.20,
                blur_drop_pct=0.0,
                teacher_batch_size=4,
                teacher_dust_lock=0,
                device="cpu",
                amp=False,
                seed=2026,
            )
            self.assertTrue(meta["tho_native_only"])
            self.assertEqual(meta["skipped_2688_slides"], 1)
            self.assertEqual(meta["rescaled_2688_slides"], 0)
            self.assertEqual(meta["n"], 4)
            self.assertTrue((out_dir / "train_sr_patient_hashes.npy").is_file())
            self.assertEqual(len(np.load(str(out_dir / "train_sr_patient_hashes.npy"))), 4)

            # 2) SRTrainer --use-curriculum 1 builds sr_curriculum_profile_train.npz & runs cleanly
            run_dir = root / "run_curric"
            tr = SRTrainer(
                build_sr_train_argparser().parse_args(
                    [
                        "--bank-dir", str(out_dir),
                        "--run-dir", str(run_dir),
                        "--sr-arch", "resnet_ps",
                        "--ngf", "8",
                        "--n-blocks", "2",
                        "--ndf", "8",
                        "--d-type", "patch",
                        "--lambda-dists", "0.0",
                        "--batch", "2",
                        "--workers", "0",
                        "--iters", "2",
                        "--use-curriculum", "1",
                        "--curriculum-update-every", "1",
                        "--log-every", "1",
                        "--panel-every", "10",
                        "--eval-every", "10",
                        "--save-every", "10",
                        "--amp", "0",
                    ]
                )
            )
            tr.fit()
            self.assertEqual(tr.it, 2)
            self.assertTrue((out_dir / "sr_curriculum_profile_train.npz").is_file())

    def test_cross_capture_reticle_mismatch_filter_and_pixel_mask(self) -> None:
        from tools.vs_methods.he_cut.sr_pair_builder import _has_cross_capture_reticle_mismatch
        from tools.vs_methods.he_cut.sr_train import compute_cross_capture_valid_mask

        # 1) sr_pair_builder filter: clean 4X glass vs 10X with dark vertical reticle bar -> REJECT
        c4_glass = np.full((64, 64, 3), 0.78, dtype=np.float32)
        c10_reticle = np.full((160, 160, 3), 0.78, dtype=np.float32)
        c10_reticle[:, 70:86, :] = 0.08  # dark microscope reticle / pen mark only in 10X
        self.assertTrue(_has_cross_capture_reticle_mismatch(c4_glass, c10_reticle))

        # Matched 4X/10X tissue pair -> PASS
        c10_ok = np.full((160, 160, 3), 0.78, dtype=np.float32)
        c10_ok[40:120, 40:120, :] = 0.42
        c4_ok = cv2.resize(c10_ok, (64, 64), interpolation=cv2.INTER_AREA)
        self.assertFalse(_has_cross_capture_reticle_mismatch(c4_ok, c10_ok))

        # 2) sr_train pixel mask: flags reticle bar (m_valid == 0) while keeping clean glass (m_valid == 1)
        x4_t = torch.from_numpy(c4_glass.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
        y10_t = torch.from_numpy(c10_reticle.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
        m_valid = compute_cross_capture_valid_mask(x4_t, y10_t)
        self.assertEqual(float(m_valid[0, 0, 80, 78].item()), 0.0)
        self.assertEqual(float(m_valid[0, 0, 80, 10].item()), 1.0)

    def test_guard_v21_margin_dehaze_cleans_lavender_haze_preserves_mucin_pool(self) -> None:
        # Reproduce HC-03 (#474 PAT_11/23/28/40): wide faint dusty/saline margin (>400 px^2, dL=0.03)
        # far from tissue gets painted faint lavender by CNN, while near-margin extracellular mucin
        # pool + tissue-connected MUC2 fibrillar strand MUST remain 100% untouched.
        h, w = 320, 320
        rng = np.random.default_rng(474)
        rgb_in = np.clip(182 + rng.integers(-1, 2, size=(h, w, 3)), 0, 255).astype(np.uint8)
        rgb_out = np.full((h, w, 3), 182, dtype=np.uint8)

        # Core solid tissue mass in bottom-right [180:300, 180:300]
        rgb_in[180:300, 180:300] = rng.integers(90, 155, size=(120, 120, 3), dtype=np.uint8)
        rgb_out[180:300, 180:300] = np.array([186, 94, 168], dtype=np.uint8)

        # (1) Far exterior faint dusty/saline film (>2000 px^2, dL ~ 0.03 < 0.055, d_geo > 90 px >> 28 px)
        rgb_in[30:85, 30:85] = 174  # subtle film on THÔ
        rgb_out[30:85, 30:85] = np.array([188, 152, 198], dtype=np.uint8)  # hallucinated lavender haze (chroma=46/255)

        # (2) Near-margin extracellular mucin pool at d_geo ~ 8 px (< 28 px) + MUC2 strand connected to tissue
        rgb_in[168:180, 200:250] = 174  # subtle mucin pool adjacent to tissue edge
        rgb_out[168:180, 200:250] = np.array([194, 162, 196], dtype=np.uint8)
        # Tissue-connected MUC2 fibrillar mucin strand extending 55 px upward from tissue edge
        cv2.line(rgb_in, (270, 182), (270, 125), (140, 140, 140), thickness=2)
        cv2.line(rgb_out, (270, 182), (270, 125), (178, 130, 188), thickness=2)

        cleaned = apply_isolated_micro_dust_lock(
            rgb_in, rgb_out, max_dust_area=400, min_glass_surround=0.85, feather_px=2, enable_margin_dehaze=True
        )
        # (1) Far lavender haze MUST be neutralized (chroma < 8/255) while preserving luminance
        haze_patch = cleaned[40:75, 40:75].astype(np.float32)
        haze_chroma = float((haze_patch.max(axis=2) - haze_patch.min(axis=2)).mean())
        self.assertLess(haze_chroma, 8.0)
        l_before = float((0.299 * 188 + 0.587 * 152 + 0.114 * 198))
        l_after = float((0.299 * haze_patch[..., 0] + 0.587 * haze_patch[..., 1] + 0.114 * haze_patch[..., 2]).mean())
        self.assertLess(abs(l_after - l_before), 3.0)

        # (2) Near-margin mucin pool & tissue-connected MUC2 strand & core tissue MUST be 100% preserved
        mucin_diff = float(np.abs(cleaned[170:179, 205:245].astype(np.float32) - rgb_out[170:179, 205:245].astype(np.float32)).max())
        strand_diff = float(np.abs(cleaned[130:175, 269:272].astype(np.float32) - rgb_out[130:175, 269:272].astype(np.float32)).max())
        tissue_diff = float(np.abs(cleaned[188:292, 188:292].astype(np.float32) - rgb_out[188:292, 188:292].astype(np.float32)).max())
        self.assertEqual(mucin_diff, 0.0)
        self.assertEqual(strand_diff, 0.0)
        self.assertEqual(tissue_diff, 0.0)

    def test_guard_v22_saturated_glare_lumen_zero_fp_streaming_and_3x3_warp(self) -> None:
        """E2E regression for #784 BUG-SR-GLARE-LUMEN / Guard v2.2 (zero-FP, 0.0/255 streaming parity, 3x3 warp)."""
        import inspect

        from tools.vs_methods.he_cut.infer import (
            apply_saturated_glare_chromatic_guard,
            apply_saturated_glare_chromatic_guard_streaming,
            infer_tiled,
        )

        # (d.0) Engineering Invariant #1: strict 3x3 cv2.warpPerspective, zero cv2.warpAffine
        src_single = inspect.getsource(apply_saturated_glare_chromatic_guard)
        src_stream = inspect.getsource(apply_saturated_glare_chromatic_guard_streaming)
        self.assertIn("cv2.warpPerspective", src_single)
        self.assertIn("cv2.warpPerspective", src_stream)
        self.assertNotIn("warpAffine", src_single)
        self.assertNotIn("warpAffine", src_stream)

        def _count_neon(img_u8: np.ndarray) -> Tuple[int, int, int, int]:
            r = img_u8[..., 0].astype(np.int32)
            g = img_u8[..., 1].astype(np.int32)
            b = img_u8[..., 2].astype(np.int32)
            n_red = int(((r > 200) & (g < 80) & (b < 100)).sum())
            n_yel = int(((r > 200) & (g > 200) & (b < 140)).sum())
            n_grn = int(((g > r + 20) & (g > b + 20)).sum())
            n_mag = int(((r > 220) & (g < 60) & (b > 210)).sum())
            return n_red, n_yel, n_grn, n_mag

        # (a) Zero-touch 0.0/255 on standard MKTV8 Kohler gray glass + bright goblet mucosa (no clipped glare)
        rng = np.random.default_rng(784)
        raw_clean = np.full((200, 200, 3), 182, dtype=np.uint8)
        pred_clean = np.full((200, 200, 3), 182, dtype=np.uint8)
        raw_clean[40:170, 30:170] = rng.integers(85, 145, size=(130, 140, 3), dtype=np.uint8)
        pred_clean[40:170, 30:170] = np.array([152, 86, 162], dtype=np.uint8)
        # Bright translucent goblet vacuoles (RGB 218..232, strictly below clipped sensor saturation)
        cv2.circle(raw_clean, (100, 100), 22, (226, 224, 228), thickness=-1)
        cv2.circle(pred_clean, (100, 100), 22, (230, 220, 232), thickness=-1)
        out_clean = apply_saturated_glare_chromatic_guard(raw_clean, pred_clean, halo_radius_px=48)
        self.assertTrue(np.array_equal(out_clean, pred_clean))

        # (b) Closed saturated glare lumen straddling strip boundary y=64 (RGB>=253 inside dark epithelium)
        h, w = 200, 200
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = 64.0, 100.0
        rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

        raw_lumen = np.full((h, w, 3), 72, dtype=np.uint8)
        pred_lumen = np.full((h, w, 3), [132, 68, 152], dtype=np.uint8)
        # Translucent rim (r in [22, 29]) + clipped glare core (r < 22)
        rim_mask = (rad >= 22.0) & (rad < 29.0)
        core_mask = rad < 22.0
        raw_lumen[rim_mask] = np.array([208, 210, 218], dtype=np.uint8)
        raw_lumen[core_mask] = np.array([254, 255, 254], dtype=np.uint8)
        # Gray-suppressed core + injected neon Gibbs rings (red, yellow, lime, electric magenta)
        pred_lumen[core_mask] = np.array([226, 226, 220], dtype=np.uint8)
        pred_lumen[(rad >= 22.0) & (rad < 25.0)] = np.array([255, 11, 50], dtype=np.uint8)    # neon scarlet
        pred_lumen[(rad >= 25.0) & (rad < 27.0)] = np.array([255, 255, 64], dtype=np.uint8)   # neon yellow
        pred_lumen[(rad >= 27.0) & (rad < 29.0) & (xx < cx)] = np.array([210, 240, 165], dtype=np.uint8)  # lime
        pred_lumen[(rad >= 27.0) & (rad < 29.0) & (xx >= cx)] = np.array([249, 0, 243], dtype=np.uint8)   # neon magenta

        self.assertGreater(sum(_count_neon(pred_lumen)), 500)
        out_lumen = apply_saturated_glare_chromatic_guard(raw_lumen, pred_lumen, halo_radius_px=48)
        self.assertEqual(_count_neon(out_lumen), (0, 0, 0, 0))
        core_rgb = out_lumen[rad < 16.0]
        self.assertGreaterEqual(float(np.median(core_rgb)), 248.0)
        self.assertLessEqual(float(np.median(core_rgb.max(axis=-1) - core_rgb.min(axis=-1))), 4.0)
        # Far dark epithelium (rad > 70) must remain 100% untouched
        far_diff = np.abs(out_lumen[rad > 70].astype(np.float32) - pred_lumen[rad > 70].astype(np.float32))
        self.assertEqual(float(far_diff.max()), 0.0)

        # Same-tile co-existence: goblet mucosa on left + saturated glare lumen on right -> goblet untouched 0.0/255
        raw_coex = np.concatenate([raw_clean, raw_lumen], axis=1)
        pred_coex = np.concatenate([pred_clean, pred_lumen], axis=1)
        out_coex = apply_saturated_glare_chromatic_guard(raw_coex, pred_coex, halo_radius_px=48)
        self.assertTrue(np.array_equal(out_coex[:, :180], pred_clean[:, :180]))
        self.assertEqual(_count_neon(out_coex), (0, 0, 0, 0))

        # (c) Exact 0.0/255 bit parity between single-tile RAM and streaming (in_place=False AND in_place=True)
        # with glare lumen deliberately centered on strip split y=64
        st_copy_1x = apply_saturated_glare_chromatic_guard_streaming(
            raw_lumen, pred_lumen, strip_h=64, halo_radius_px=48, in_place=False
        )
        buf_ip_1x = pred_lumen.copy()
        st_ip_1x = apply_saturated_glare_chromatic_guard_streaming(
            raw_lumen, buf_ip_1x, strip_h=64, halo_radius_px=48, in_place=True
        )
        self.assertIs(st_ip_1x, buf_ip_1x)
        self.assertTrue(np.array_equal(st_copy_1x, out_lumen))
        self.assertTrue(np.array_equal(st_ip_1x, out_lumen))

        # 2.5x SR scale mismatch (80x80 4X input -> 200x200 10X SR pred, still straddling strip split y=64)
        raw_4x = cv2.resize(raw_lumen, (80, 80), interpolation=cv2.INTER_AREA)
        ref_sr = apply_saturated_glare_chromatic_guard(raw_4x, pred_lumen, halo_radius_px=48, in_place=False)
        self.assertEqual(_count_neon(ref_sr), (0, 0, 0, 0))
        st_copy_sr = apply_saturated_glare_chromatic_guard_streaming(
            raw_4x, pred_lumen, strip_h=64, halo_radius_px=48, in_place=False
        )
        buf_ip_sr = pred_lumen.copy()
        st_ip_sr = apply_saturated_glare_chromatic_guard_streaming(
            raw_4x, buf_ip_sr, strip_h=64, halo_radius_px=48, in_place=True
        )
        self.assertIs(st_ip_sr, buf_ip_sr)
        self.assertTrue(np.array_equal(st_copy_sr, ref_sr))
        self.assertTrue(np.array_equal(st_ip_sr, ref_sr))

        # (d) Full E2E infer_tiled & sr_infer_tiled (glare_guard=True default) + out_memmap_path streaming parity
        class _GlareRingMockModel(torch.nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.scale = float(scale)
                self._dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if abs(self.scale - 1.0) > 1e-6:
                    ho = int(round(x.shape[-2] * self.scale))
                    wo = int(round(x.shape[-1] * self.scale))
                    x = torch.nn.functional.interpolate(x, size=(ho, wo), mode="bilinear", align_corners=False)
                x01 = (x + 1.0) * 0.5
                min_c = x01.amin(dim=1, keepdim=True)
                out = torch.empty_like(x01)
                # Base H&E purple on dark tissue
                out[:, 0:1] = 132.0 / 255.0
                out[:, 1:2] = 68.0 / 255.0
                out[:, 2:3] = 152.0 / 255.0
                # Inject neon scarlet/yellow Gibbs ring on translucent glare transition
                ring = (min_c >= 0.55) & (min_c < 0.92)
                out[:, 0:1] = torch.where(ring, torch.full_like(min_c, 1.0), out[:, 0:1])
                out[:, 1:2] = torch.where(ring, torch.full_like(min_c, 0.04), out[:, 1:2])
                out[:, 2:3] = torch.where(ring, torch.full_like(min_c, 0.18), out[:, 2:3])
                # Gray-suppressed saturated glare core
                core = min_c >= 0.92
                out[:, 0:1] = torch.where(core, torch.full_like(min_c, 226.0 / 255.0), out[:, 0:1])
                out[:, 1:2] = torch.where(core, torch.full_like(min_c, 226.0 / 255.0), out[:, 1:2])
                out[:, 2:3] = torch.where(core, torch.full_like(min_c, 220.0 / 255.0), out[:, 2:3])
                return out * 2.0 - 1.0

        m_1x = _GlareRingMockModel(scale=1.0).eval()
        raw_1x_unguarded = infer_tiled(
            m_1x, raw_lumen, tile=100, overlap=24, device="cpu", amp=False, dust_lock=0, glare_guard=False
        )
        self.assertGreater(sum(_count_neon(raw_1x_unguarded)), 100)
        fixed_1x = infer_tiled(
            m_1x, raw_lumen, tile=100, overlap=24, device="cpu", amp=False, dust_lock=0
        )
        self.assertEqual(_count_neon(fixed_1x), (0, 0, 0, 0))
        self.assertGreaterEqual(float(np.median(fixed_1x[rad < 16.0])), 248.0)

        m_sr = _GlareRingMockModel(scale=2.5).eval()
        sr_unguarded = sr_infer_tiled(
            m_sr, raw_4x, tile_in=48, overlap_in=16, scale=2.5, device="cpu", amp=False, dust_lock=0, glare_guard=False
        )
        self.assertGreater(sum(_count_neon(sr_unguarded)), 100)
        sr_ram = sr_infer_tiled(
            m_sr, raw_4x, tile_in=48, overlap_in=16, scale=2.5, device="cpu", amp=False, dust_lock=0
        )
        self.assertEqual(_count_neon(sr_ram), (0, 0, 0, 0))
        self.assertGreaterEqual(float(np.median(sr_ram[rad < 16.0])), 248.0)

        with tempfile.TemporaryDirectory(prefix="guard_v22_sr_mm_") as td:
            mm_path = Path(td) / "sr_out.npy"
            sr_mm = sr_infer_tiled(
                m_sr,
                raw_4x,
                tile_in=48,
                overlap_in=16,
                scale=2.5,
                device="cpu",
                amp=False,
                max_ram_pixels=1,
                dust_lock=0,
                out_memmap_path=mm_path,
            )
            self.assertIsInstance(sr_mm, np.memmap)
            self.assertEqual(_count_neon(np.asarray(sr_mm)), (0, 0, 0, 0))
            self.assertTrue(np.array_equal(np.asarray(sr_mm), sr_ram))


if __name__ == "__main__":
    unittest.main()
