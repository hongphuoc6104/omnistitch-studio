"""Unit and synthetic E2E tests for HE-CUT (`tools.vs_methods.he_cut`).

Covers:
1. Generator architecture: zero ConvTranspose2d, BatchNorm (no InstanceNorm),
   BlurPool anti-aliasing, raw-RGB tap 0 dropped, output shape == input shape,
   output range [-1, 1], feature taps.
2. PatchDiscriminator, MultiScalePatchDiscriminator, and PatchSampleMLP shapes
   & float32 L2 normalization.
3. PatchNCELoss / multilayer_nce finiteness and lower loss when q == k,
   plus LSGAN and LeCamEMA sanity.
4. patch_bank.build_bank on a tiny synthetic Nckh 4X dataset (manifest_path=None
   auto-patient-split fallback + explicit missing manifest error), mixed pixel
   pitch 2688x1512 -> 3840x2160 rescaling, H&E Laplacian-variance blur QC,
   and BankDataset sampling with THÔ-only exposure augmentation (no H&E color aug).
5. E2E Trainer on CPU (tiny ngf, 4 iters): panel + skip-safe eval, save, and
   resume continuing iteration count.
6. infer.py full-FOV tiled inference: load_generator, infer_tiled (uint8 & float32,
   non-multiple-of-4 dims), infer_file, and zero seam jump across tile boundaries
   under BatchNorm eval mode.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import tifffile
import torch
import torch.nn as nn
from PIL import Image

from tools.vs_bench.data import classify_stain_domain, extract_patient_hash
from tools.vs_methods.he_cut.asp import MacroLowFreqChromaLoss
from tools.vs_methods.he_cut.infer import infer_file, infer_tiled, load_generator
from tools.vs_methods.he_cut.losses import (
    LeCamEMA,
    PatchNCELoss,
    lsgan_d_loss,
    lsgan_g_loss,
    multilayer_nce,
)
from tools.vs_methods.he_cut.networks import (
    BlurPool,
    MultiScalePatchDiscriminator,
    PatchDiscriminator,
    PatchSampleMLP,
    ResnetGenerator,
    feature_channels,
)
from tools.vs_methods.he_cut.patch_bank import (
    BankDataset,
    build_bank,
    crop_laplacian_var,
    normalize_pixel_pitch,
)
from tools.vs_methods.he_cut.proj_disc import ProjectedDiscriminator, build_discriminator
from tools.vs_methods.he_cut.train import Trainer, build_argparser, kid


def _make_synthetic_slide(
    h: int,
    w: int,
    is_he: bool,
    seed: int,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    """Create a uint8 (H, W, 3) synthetic slide with gray glass + textured tissue region."""
    rng = np.random.default_rng(seed)
    # Realistic gray glass background (~0.70, flat, low chroma)
    img = np.full((h, w, 3), 178.0, dtype=np.float32)

    # Tissue occupies left/center ~65% so both dense and border crops exist
    yy, xx = np.ogrid[:h, :w]
    tissue = (
        (yy - h * 0.48) ** 2 / (h * 0.42) ** 2 + (xx - w * 0.42) ** 2 / (w * 0.38) ** 2
    ) <= 1.0

    # High-contrast cellular texture so adaptive tissue mask detects tissue cleanly
    tex = rng.normal(0.0, 28.0, size=(h, w, 1)).astype(np.float32)
    spots = (np.sin(yy * 0.35) * np.cos(xx * 0.35))[..., None] * 24.0
    if is_he:
        base = np.array([185.0, 95.0, 165.0], dtype=np.float32)  # pink/purple H&E
        tissue_rgb = base + tex + spots * np.array([-0.8, -0.5, 0.2], dtype=np.float32)
    else:
        base = np.array([105.0, 108.0, 102.0], dtype=np.float32)  # unstained THÔ
        tissue_rgb = base + tex + spots

    img[tissue] = tissue_rgb[tissue]
    out = np.clip(img, 0.0, 255.0).astype(np.uint8)
    if blur_sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return out


def _create_synthetic_nckh_dataset(
    root: Path,
    mag: str = "4X",
    h: int = 192,
    w: int = 192,
    codes: tuple[str, ...] = ("9001", "9002", "9003"),
) -> Path:
    """Create a tiny Nckh-like 4X/10X folder hierarchy with THÔ (.tif) and H&E (.png) slides."""
    mag_dir = root / mag
    for idx, code in enumerate(codes):
        spec = f"{code}-YCT26"
        tho_dir = mag_dir / spec / f"{spec}_THO_A"
        he_dir = mag_dir / spec / f"{spec}_A"
        tho_dir.mkdir(parents=True, exist_ok=True)
        he_dir.mkdir(parents=True, exist_ok=True)

        tho_img = _make_synthetic_slide(h, w, is_he=False, seed=100 + idx)
        he_img = _make_synthetic_slide(h, w, is_he=True, seed=200 + idx)

        tifffile.imwrite(str(tho_dir / f"fov_{idx:02d}.tif"), tho_img)
        Image.fromarray(he_img).save(he_dir / f"fov_{idx:02d}.png")
    return root


class _DummyDisabledEval:
    """Skip-safe eval extractor stub (simulates offline environment without weight download)."""

    name = "disabled"

    def __init__(self, device: torch.device) -> None:
        self.net = None
        self.device = device


class TestHeCutNetworks(unittest.TestCase):
    def test_generator_no_convtranspose_and_shape_range(self) -> None:
        torch.manual_seed(0)
        gen = ResnetGenerator(ngf=8, n_blocks=9, antialias=True).eval()

        # Zero ConvTranspose2d (anti-checkerboard invariant)
        conv_transposes = [m for m in gen.modules() if isinstance(m, nn.ConvTranspose2d)]
        self.assertEqual(len(conv_transposes), 0)

        # Uses BatchNorm2d (no InstanceNorm2d) + BlurPool anti-aliasing
        bns = [m for m in gen.modules() if isinstance(m, nn.BatchNorm2d)]
        ins = [m for m in gen.modules() if isinstance(m, nn.InstanceNorm2d)]
        blurs = [m for m in gen.modules() if isinstance(m, BlurPool)]
        self.assertGreater(len(bns), 0)
        self.assertEqual(len(ins), 0)
        self.assertEqual(len(blurs), 2)

        # Raw-RGB tap 0 is dropped; 5 post-ReLU/ResBlock taps remain
        self.assertNotIn(0, gen.nce_layers)
        self.assertEqual(len(gen.nce_layers), 5)

        # Output shape == input shape and range in [-1, 1]
        for shape in ((2, 3, 64, 64), (1, 3, 64, 96)):
            x = torch.randn(*shape).clamp(-1.0, 1.0)
            with torch.no_grad():
                y = gen(x)
            self.assertEqual(tuple(y.shape), shape)
            self.assertTrue(torch.isfinite(y).all().item())
            self.assertGreaterEqual(float(y.min().item()), -1.0)
            self.assertLessEqual(float(y.max().item()), 1.0)

    def test_discriminator_and_patch_sample_mlp_shapes(self) -> None:
        torch.manual_seed(1)
        bsz = 2
        x = torch.randn(bsz, 3, 64, 64).clamp(-1.0, 1.0)

        disc1 = PatchDiscriminator(ndf=8, n_layers=3)
        d1_out = disc1(x)
        self.assertEqual(d1_out.ndim, 4)
        self.assertEqual(d1_out.shape[:2], (bsz, 1))
        self.assertGreater(d1_out.shape[2], 0)
        self.assertGreater(d1_out.shape[3], 0)
        self.assertTrue(torch.isfinite(d1_out).all().item())

        disc2 = MultiScalePatchDiscriminator(ndf=8, n_layers=3, num_scales=2)
        d2_outs = disc2(x)
        self.assertEqual(len(d2_outs), 2)
        self.assertEqual(d2_outs[0].shape[:2], (bsz, 1))
        self.assertEqual(d2_outs[1].shape[:2], (bsz, 1))
        self.assertLess(d2_outs[1].shape[2], d2_outs[0].shape[2])

        gen = ResnetGenerator(ngf=8, n_blocks=5)
        ch = feature_channels(gen)
        self.assertEqual(len(ch), len(gen.nce_layers))

        feats = gen.encode(x, gen.nce_layers)
        self.assertEqual([f.shape[1] for f in feats], ch)

        nc = 32
        num_patches = 16
        mlp = PatchSampleMLP(ch, nc=nc)
        sk, ids = mlp(feats, num_patches=num_patches)
        sq, ids2 = mlp(feats, num_patches=num_patches, patch_ids=ids)

        self.assertEqual(len(sk), len(feats))
        self.assertEqual(len(sq), len(feats))
        for feat, s_k, s_q, pid1, pid2 in zip(feats, sk, sq, ids, ids2):
            expected_p = min(num_patches, feat.shape[2] * feat.shape[3])
            self.assertEqual(tuple(s_k.shape), (bsz * expected_p, nc))
            self.assertEqual(tuple(s_q.shape), (bsz * expected_p, nc))
            self.assertEqual(s_k.dtype, torch.float32)
            self.assertTrue(torch.equal(pid1, pid2))
            norms = s_k.norm(dim=1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

    def test_configure_nce_layers_deep_pool2_and_strict_compat(self) -> None:
        torch.manual_seed(11)
        gen_all = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        sd_all = gen_all.state_dict()
        taps_all = gen_all.configure_nce_layers("all")
        self.assertEqual(len(taps_all), 5)

        taps_deep = gen_all.configure_nce_layers("deep_pool2")
        self.assertEqual(len(taps_deep), 4)
        self.assertNotIn(gen_all._tap_conv1, taps_deep)
        self.assertNotIn(gen_all._tap_down1, taps_deep)
        self.assertEqual(taps_deep[0], gen_all._tap_down2)
        self.assertEqual(taps_deep, gen_all.nce_layers)

        # All deep taps are strictly stride-4 bottleneck features (H/4 x W/4, 4*ngf)
        x = torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0)
        feats = gen_all.encode(x, gen_all.nce_layers)
        self.assertEqual(len(feats), 4)
        for f in feats:
            self.assertEqual(tuple(f.shape), (1, 32, 16, 16))
        self.assertEqual(feature_channels(gen_all), [32, 32, 32, 32])

        # Model keys/shapes unchanged: strict=True reload works cleanly
        gen_reload = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        gen_reload.load_state_dict(sd_all, strict=True)
        self.assertEqual(len(gen_reload.state_dict()), len(sd_all))

    def test_projected_discriminator_dual_scale_native_224_path(self) -> None:
        torch.manual_seed(12)
        single = ProjectedDiscriminator(encoder_name="tiny", head_ch=16, input_size=224, dual_scale=False)
        dual = build_discriminator(
            d_type="projected_kaiko",
            ndf=8,
            proj_backbone="tiny",
            proj_head_ch=16,
            proj_input_size=224,
            dual_scale=True,
        )
        self.assertIsInstance(dual, ProjectedDiscriminator)
        self.assertEqual(dual.num_scales, single.num_scales * 2)

        # Native 224x224 crop path on both 256x256 and 384x384 inputs + small fallback
        for hw in (256, 384, 128):
            x = torch.randn(1, 3, hw, hw).clamp(-1.0, 1.0)
            dual.train()
            outs_tr = dual(x)
            self.assertEqual(len(outs_tr), dual.num_scales)
            self.assertTrue(all(torch.isfinite(o).all().item() for o in outs_tr))

            dual.eval()
            with torch.no_grad():
                outs_ev = dual(x)
            self.assertEqual(len(outs_ev), dual.num_scales)
            self.assertTrue(all(torch.isfinite(o).all().item() for o in outs_ev))


class TestHeCutLosses(unittest.TestCase):
    def test_patch_nce_finite_and_lower_when_q_equals_k(self) -> None:
        torch.manual_seed(2)
        nce = PatchNCELoss(tau=0.07)
        bsz, p, dim = 2, 16, 32
        k = torch.nn.functional.normalize(torch.randn(bsz * p, dim), dim=1)
        q_rand = torch.nn.functional.normalize(torch.randn(bsz * p, dim), dim=1)

        loss_match = nce(k.clone(), k, batch=bsz)
        loss_rand = nce(q_rand, k, batch=bsz)

        self.assertTrue(torch.isfinite(loss_match).item())
        self.assertTrue(torch.isfinite(loss_rand).item())
        self.assertLess(float(loss_match.item()), float(loss_rand.item()))

        ml_match = multilayer_nce(nce, [k.clone(), k.clone()], [k, k], batch=bsz)
        ml_rand = multilayer_nce(nce, [q_rand, q_rand], [k, k], batch=bsz)
        self.assertTrue(torch.isfinite(ml_match).item())
        self.assertLess(float(ml_match.item()), float(ml_rand.item()))

    def test_lsgan_and_lecam_losses(self) -> None:
        ones = torch.ones(2, 1, 6, 6)
        zeros = torch.zeros(2, 1, 6, 6)
        self.assertAlmostEqual(float(lsgan_d_loss(ones, zeros).item()), 0.0, places=6)
        self.assertAlmostEqual(float(lsgan_g_loss(ones).item()), 0.0, places=6)
        self.assertAlmostEqual(float(lsgan_d_loss([ones, ones], [zeros, zeros]).item()), 0.0, places=6)
        self.assertGreater(float(lsgan_d_loss(zeros, ones).item()), 0.0)
        self.assertGreater(float(lsgan_g_loss(zeros).item()), 0.0)

        lecam = LeCamEMA(decay=0.9)
        pen = lecam([ones, ones], [zeros, zeros])
        self.assertTrue(torch.isfinite(pen).item())
        self.assertGreaterEqual(float(pen.item()), 0.0)
        sd = lecam.state_dict()
        lecam2 = LeCamEMA()
        lecam2.load_state_dict(sd)
        self.assertEqual(lecam2.ema_real, lecam.ema_real)
        self.assertEqual(lecam2.ema_fake, lecam.ema_fake)


class TestHeCutPatchBankAndDataset(unittest.TestCase):
    def test_synthetic_layout_build_bank_and_dataset_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_dir = Path(td) / "bank"
            _create_synthetic_nckh_dataset(root, mag="4X", h=192, w=192, codes=("9001", "9002", "9003"))

            # Verify synthetic layout matches tools.vs_bench.data conventions
            tho_path = root / "4X" / "9001-YCT26" / "9001-YCT26_THO_A" / "fov_00.tif"
            he_path = root / "4X" / "9001-YCT26" / "9001-YCT26_A" / "fov_00.png"
            self.assertEqual(classify_stain_domain(tho_path, root), "tho")
            self.assertEqual(classify_stain_domain(he_path, root), "he")
            self.assertEqual(
                extract_patient_hash(tho_path, [root]),
                extract_patient_hash(he_path, [root]),
            )

            # Explicit nonexistent manifest must raise FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                build_bank(
                    data_roots=[str(root)],
                    out_dir=str(bank_dir),
                    mag="4X",
                    split="train",
                    crop=64,
                    target_per_domain=8,
                    manifest_path=str(Path(td) / "missing_manifest.json"),
                )

            # Build bank using manifest_path=None auto-patient-split fallback
            meta = build_bank(
                data_roots=[str(root)],
                out_dir=str(bank_dir),
                mag="4X",
                split="train",
                crop=64,
                target_per_domain=8,
                border_ratio=0.25,
                seed=42,
                manifest_path=None,
            )
            self.assertGreater(meta["tho"]["n"], 0)
            self.assertGreater(meta["he"]["n"], 0)
            self.assertTrue((bank_dir / "train_tho.npy").is_file())
            self.assertTrue((bank_dir / "train_he.npy").is_file())
            self.assertTrue((bank_dir / "train_meta.json").is_file())

            # Sample from BankDataset
            ds = BankDataset(str(bank_dir), split="train", crop=64, length=12, augment=True)
            self.assertEqual(len(ds), 12)
            sample = ds[0]
            self.assertIn("A", sample)
            self.assertIn("B", sample)
            for key in ("A", "B"):
                t = sample[key]
                self.assertEqual(tuple(t.shape), (3, 64, 64))
                self.assertEqual(t.dtype, torch.float32)
                self.assertGreaterEqual(float(t.min().item()), -1.0)
                self.assertLessEqual(float(t.max().item()), 1.0)

    def test_mixed_pixel_pitch_2688_rescaling(self) -> None:
        # Direct unit check: 1512x2688 -> 2160x3840; non-2688 untouched
        small = np.full((192, 192, 3), 0.5, dtype=np.float32)
        out_small, flag_small = normalize_pixel_pitch(small)
        self.assertFalse(flag_small)
        self.assertEqual(out_small.shape, (192, 192, 3))

        frame_2688 = np.full((1512, 2688, 3), 0.5, dtype=np.float32)
        out_3840, flag_3840 = normalize_pixel_pitch(frame_2688)
        self.assertTrue(flag_3840)
        self.assertEqual(out_3840.shape, (2160, 3840, 3))
        self.assertEqual(out_3840.dtype, np.float32)

        # End-to-end check in build_bank: rescaled_2688_slides count logged in meta
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_dir = Path(td) / "bank"
            spec = "9101-YCT26"
            tho_dir = root / "4X" / spec / f"{spec}_THO_A"
            he_dir = root / "4X" / spec / f"{spec}_A"
            tho_dir.mkdir(parents=True)
            he_dir.mkdir(parents=True)

            # One 2688x1512 THÔ slide + one normal 192x192 H&E slide
            tho_2688 = _make_synthetic_slide(1512, 2688, is_he=False, seed=301)
            he_small = _make_synthetic_slide(192, 192, is_he=True, seed=302)
            Image.fromarray(tho_2688).save(tho_dir / "fov_2688.png", compress_level=1)
            Image.fromarray(he_small).save(he_dir / "fov_small.png", compress_level=1)

            meta = build_bank(
                data_roots=[str(root)],
                out_dir=str(bank_dir),
                mag="4X",
                split="train",
                crop=64,
                target_per_domain=4,
                seed=7,
                manifest_path=None,
            )
            self.assertEqual(meta["tho"]["rescaled_2688_slides"], 1)
            self.assertEqual(meta["he"]["rescaled_2688_slides"], 0)
            self.assertGreater(meta["tho"]["n"], 0)

    def test_he_native_only_filters_2688_he_keeps_native_and_tho(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_native = Path(td) / "bank_native"
            bank_all = Path(td) / "bank_all"
            spec = "9102-YCT26"
            tho_dir = root / "4X" / spec / f"{spec}_THO_A"
            he_dir = root / "4X" / spec / f"{spec}_A"
            tho_dir.mkdir(parents=True)
            he_dir.mkdir(parents=True)

            # 1 upscaled 2688x1512 THÔ + 1 upscaled 2688x1512 H&E + 1 native H&E (non-2688)
            Image.fromarray(_make_synthetic_slide(1512, 2688, is_he=False, seed=311)).save(tho_dir / "t_2688.png", compress_level=1)
            Image.fromarray(_make_synthetic_slide(1512, 2688, is_he=True, seed=312)).save(he_dir / "h_2688.png", compress_level=1)
            Image.fromarray(_make_synthetic_slide(192, 192, is_he=True, seed=313)).save(he_dir / "h_native.png", compress_level=1)

            # 1) --he-native-only at build_bank drops 2688 H&E slide per-frame, keeps native H&E & 2688 THÔ
            meta_nat = build_bank(
                data_roots=[str(root)],
                out_dir=str(bank_native),
                mag="4X",
                split="train",
                crop=64,
                target_per_domain=6,
                seed=7,
                manifest_path=None,
                he_blur_drop_pct=0.0,
                he_native_only=True,
            )
            self.assertEqual(meta_nat["tho"]["rescaled_2688_slides"], 1)
            self.assertEqual(meta_nat["he"]["rescaled_2688_slides"], 0)
            self.assertEqual(meta_nat["he"]["skipped_2688_slides"], 1)
            self.assertGreater(meta_nat["he"]["n"], 0)
            flags_nat = np.load(str(bank_native / "train_he_is_native.npy"))
            self.assertEqual(flags_nat.shape[0], meta_nat["he"]["n"])
            self.assertTrue(bool((flags_nat == 1).all()))

            # 2) Mixed bank + BankDataset(he_native_only=True) samples strictly native crops via sidecar flags
            meta_all = build_bank(
                data_roots=[str(root)],
                out_dir=str(bank_all),
                mag="4X",
                split="train",
                crop=64,
                target_per_domain=8,
                seed=7,
                manifest_path=None,
                he_blur_drop_pct=0.0,
                he_native_only=False,
            )
            flags_all = np.load(str(bank_all / "train_he_is_native.npy"))
            self.assertGreater(int((flags_all == 0).sum()), 0)
            self.assertGreater(int((flags_all == 1).sum()), 0)

            ds_nat = BankDataset(str(bank_all), "train", crop=64, length=10, augment=False, he_native_only=True)
            self.assertIsNotNone(ds_nat._b_indices)
            assert ds_nat._b_indices is not None
            self.assertTrue(bool((flags_all[ds_nat._b_indices] == 1).all()))
            # CLI parser in train.py exposes --he-native-only & --he-upscaled-weight
            parsed = build_argparser().parse_args(
                ["--mag", "4X", "--bank-dir", str(bank_all), "--run-dir", str(Path(td) / "r"), "--he-native-only"]
            )
            self.assertTrue(parsed.he_native_only)
            self.assertEqual(parsed.he_upscaled_weight, 1.0)

    def test_he_blur_qc_drops_blurry_he_only(self) -> None:
        sharp = _make_synthetic_slide(128, 128, is_he=True, seed=401, blur_sigma=0.0)
        blurry = _make_synthetic_slide(128, 128, is_he=True, seed=401, blur_sigma=5.0)
        self.assertGreater(crop_laplacian_var(sharp), crop_laplacian_var(blurry) * 5.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_dir = Path(td) / "bank"
            spec = "9201-YCT26"
            tho_dir = root / "4X" / spec / f"{spec}_THO_A"
            he_dir = root / "4X" / spec / f"{spec}_A"
            tho_dir.mkdir(parents=True)
            he_dir.mkdir(parents=True)

            # Single patient -> all slides in train split; mix sharp + blurry H&E and THÔ
            Image.fromarray(_make_synthetic_slide(192, 192, is_he=False, seed=410)).save(tho_dir / "t_sharp.png")
            Image.fromarray(_make_synthetic_slide(192, 192, is_he=False, seed=411, blur_sigma=5.0)).save(tho_dir / "t_blur.png")
            Image.fromarray(_make_synthetic_slide(192, 192, is_he=True, seed=412)).save(he_dir / "h_sharp.png")
            Image.fromarray(_make_synthetic_slide(192, 192, is_he=True, seed=413, blur_sigma=5.0)).save(he_dir / "h_blur.png")

            meta = build_bank(
                data_roots=[str(root)],
                out_dir=str(bank_dir),
                mag="4X",
                split="train",
                crop=64,
                target_per_domain=12,
                seed=11,
                manifest_path=None,
                he_blur_drop_pct=25.0,
            )
            # H&E had blurriest crops dropped and threshold logged
            self.assertGreater(meta["he"]["qc_dropped_blur"], 0)
            self.assertLess(meta["he"]["n"], meta["he"]["n_before_qc"])
            self.assertIn("qc_lap_var_threshold", meta["he"])
            self.assertGreater(meta["he"]["qc_lap_var_median_kept"], meta["he"]["qc_lap_var_threshold"])
            # THÔ is untouched by blur QC
            self.assertEqual(meta["tho"]["n"], meta["tho"]["n_before_qc"])
            self.assertNotIn("qc_dropped_blur", meta["tho"])

    def test_tho_only_photometric_aug_leaves_he_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bank_dir = Path(td)
            # Constant-color patches so D4 flips/rotations leave pixels identical
            const_val = 150
            tho_arr = np.full((4, 64, 64, 3), const_val, dtype=np.uint8)
            he_arr = np.full((4, 64, 64, 3), const_val, dtype=np.uint8)
            np.save(str(bank_dir / "train_tho.npy"), tho_arr)
            np.save(str(bank_dir / "train_he.npy"), he_arr)

            ds = BankDataset(
                str(bank_dir),
                split="train",
                crop=64,
                length=16,
                augment=True,
                seed=99,
                tho_photometric_aug=True,
            )
            self.assertEqual(ds.tho_gain_range, (0.85, 1.20))
            expected_he = (const_val / 255.0) * 2.0 - 1.0
            tho_means = []
            for i in range(10):
                item = ds[i]
                # H&E must NEVER receive color/exposure augmentation
                self.assertTrue(
                    torch.allclose(item["B"], torch.full_like(item["B"], expected_he), atol=1e-6)
                )
                # THÔ stays in [-1, 1] and varies across samples
                self.assertGreaterEqual(float(item["A"].min().item()), -1.0)
                self.assertLessEqual(float(item["A"].max().item()), 1.0)
                tho_means.append(float(item["A"].mean().item()))

            self.assertGreater(max(tho_means) - min(tho_means), 1e-3)

    def test_macro_lf_chroma_masks_bright_glass_region(self) -> None:
        """Bright empty glass perturbations must receive near-zero MacroLowFreqChromaLoss gradient."""
        rng = np.random.default_rng(221)
        # 256x256 split: left half textured dark tissue, right half flat bright glass (0.94)
        ref = np.full((256, 256, 3), 0.94, dtype=np.float32)
        yy, xx = np.ogrid[:256, :128]
        tex = rng.normal(0.0, 0.12, size=(256, 128, 3)).astype(np.float32)
        spots = (np.sin(yy * 0.35) * np.cos(xx * 0.35))[..., None] * 0.12
        ref[:, :128, :] = np.clip(0.45 + tex + spots, 0.05, 0.85)
        ref_t = torch.from_numpy(ref.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0

        loss_fn = MacroLowFreqChromaLoss(scales=(32, 64))
        # Glass-only color perturbation on far-right bright glass (x >= 192)
        fake_glass = ref_t.clone().detach().requires_grad_(True)
        perturb_glass = torch.zeros_like(ref_t)
        perturb_glass[:, :, :, 192:] = torch.tensor([0.5, -0.5, 0.5]).view(1, 3, 1, 1)
        loss_glass = loss_fn((fake_glass + perturb_glass).clamp(-1.0, 1.0), ref_t, tissue_ref_m11=ref_t)
        loss_glass.backward()
        glass_grad_max = float(fake_glass.grad[:, :, :, 192:].abs().max().item())

        # Equal-area tissue perturbation on far-left tissue (x < 64)
        fake_tissue = ref_t.clone().detach().requires_grad_(True)
        perturb_tissue = torch.zeros_like(ref_t)
        perturb_tissue[:, :, :, :64] = torch.tensor([0.5, -0.5, 0.5]).view(1, 3, 1, 1)
        loss_tissue = loss_fn((fake_tissue + perturb_tissue).clamp(-1.0, 1.0), ref_t, tissue_ref_m11=ref_t)
        loss_tissue.backward()

        self.assertTrue(torch.isfinite(loss_glass).item())
        self.assertTrue(torch.isfinite(loss_tissue).item())
        self.assertLess(float(loss_glass.item()), float(loss_tissue.item()) * 0.05)
        self.assertLess(glass_grad_max, 1e-4)


class TestHeCutTrainerE2E(unittest.TestCase):
    def test_trainer_cpu_panel_eval_save_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_dir = Path(td) / "bank"
            run_dir = Path(td) / "run"
            _create_synthetic_nckh_dataset(root, mag="4X", h=192, w=192, codes=("9001", "9002", "9003"))

            for split in ("train", "val"):
                meta = build_bank(
                    data_roots=[str(root)],
                    out_dir=str(bank_dir),
                    mag="4X",
                    split=split,
                    crop=64,
                    target_per_domain=8,
                    seed=123,
                    manifest_path=None,
                )
                self.assertGreater(meta["tho"]["n"], 0)
                self.assertGreater(meta["he"]["n"], 0)

            base_argv = [
                "--mag", "4X",
                "--bank-dir", str(bank_dir),
                "--run-dir", str(run_dir),
                "--batch", "2",
                "--crop", "64",
                "--eval-crop", "64",
                "--ngf", "8",
                "--ndf", "8",
                "--num-patches", "16",
                "--amp", "0",
                "--workers", "0",
                "--log-every", "2",
                "--panel-every", "2",
                "--eval-every", "2",
                "--eval-n", "4",
                "--ckpt-every", "2",
                "--milestone-every", "4",
                "--seed", "7",
            ]

            with mock.patch(
                "tools.vs_methods.he_cut.train._build_eval_extractor",
                side_effect=lambda backbone, dev: _DummyDisabledEval(dev),
            ):
                # Phase 1: train 2 iterations, save checkpoint + panel + skip-safe eval
                args1 = build_argparser().parse_args(base_argv + ["--iters", "2"])
                trainer1 = Trainer(args1)
                trainer1.fit()

                self.assertEqual(trainer1.it, 2)
                self.assertTrue((run_dir / "last.pth").is_file())
                self.assertTrue((run_dir / "g_ema_last.pth").is_file())
                self.assertTrue((run_dir / "panels" / "iter_000002.png").is_file())
                self.assertTrue((run_dir / "log.jsonl").is_file())

                # Verify panel dimensions (3 columns: THÔ | fake | real H&E)
                with Image.open(run_dir / "panels" / "iter_000002.png") as pim:
                    self.assertEqual(pim.size[0], 64 * 3)
                    self.assertGreaterEqual(pim.size[1], 64)

                # Phase 2: resume and continue to 4 iterations
                args2 = build_argparser().parse_args(base_argv + ["--iters", "4"])
                trainer2 = Trainer(args2)
                trainer2.fit()

                self.assertEqual(trainer2.it, 4)
                self.assertTrue((run_dir / "g_ema_000004.pth").is_file())
                self.assertTrue((run_dir / "panels" / "iter_000004.png").is_file())

                lines = [
                    json.loads(line)
                    for line in (run_dir / "log.jsonl").read_text().splitlines()
                    if line.strip()
                ]
                iters_logged = [entry["it"] for entry in lines]
                self.assertIn(2, iters_logged)
                self.assertIn(4, iters_logged)

    def test_trainer_phase2_asp_lf_and_reggan_save_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bank_dir = Path(td) / "bank"
            bank_dir.mkdir(parents=True)
            rng = np.random.default_rng(77)
            tho_arr = rng.integers(60, 200, size=(8, 64, 64, 3), dtype=np.uint8)
            he_arr = rng.integers(60, 200, size=(8, 64, 64, 3), dtype=np.uint8)
            iou_arr = np.full((8,), 0.78, dtype=np.float32)

            for split in ("train", "val"):
                np.save(str(bank_dir / f"{split}_tho.npy"), tho_arr)
                np.save(str(bank_dir / f"{split}_he.npy"), he_arr)
            np.save(str(bank_dir / "train_pair_tho.npy"), tho_arr)
            np.save(str(bank_dir / "train_pair_he.npy"), he_arr)
            np.save(str(bank_dir / "train_pair_iou.npy"), iou_arr)

            for mode, extra in (
                ("asp_lf", ["--pair-every", "2"]),
                ("reggan", ["--pair-every", "1", "--dists-backbone", "frozen_pyramid"]),
            ):
                run_dir = Path(td) / f"run_{mode}"
                base_argv = [
                    "--mag", "4X",
                    "--bank-dir", str(bank_dir),
                    "--pair-bank-dir", str(bank_dir),
                    "--run-dir", str(run_dir),
                    "--phase2", mode,
                    "--pair-batch", "2",
                    "--batch", "2",
                    "--crop", "64",
                    "--eval-crop", "64",
                    "--ngf", "8",
                    "--ndf", "8",
                    "--num-patches", "16",
                    "--amp", "0",
                    "--workers", "0",
                    "--log-every", "2",
                    "--panel-every", "0",
                    "--eval-every", "0",
                    "--ckpt-every", "2",
                    "--milestone-every", "0",
                    "--seed", "19",
                ] + extra

                args1 = build_argparser().parse_args(base_argv + ["--iters", "2"])
                t1 = Trainer(args1)
                t1.fit()
                self.assertEqual(t1.it, 2)
                st = torch.load(run_dir / "last.pth", map_location="cpu", weights_only=False)
                self.assertIn("phase2", st)
                self.assertIsNotNone(st["phase2"])

                args2 = build_argparser().parse_args(base_argv + ["--iters", "4"])
                t2 = Trainer(args2)
                t2.fit()
                self.assertEqual(t2.it, 4)

                lines = [
                    json.loads(line)
                    for line in (run_dir / "log.jsonl").read_text().splitlines()
                    if line.strip()
                ]
                self.assertEqual([entry["it"] for entry in lines], [2, 4])

    def test_trainer_finetune_init_ckpt_freeze_spec_and_proj_disc_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bank_dir = Path(td) / "bank"
            run_dir = Path(td) / "run_ft"
            bank_dir.mkdir(parents=True)
            rng = np.random.default_rng(88)
            tho_arr = rng.integers(60, 200, size=(8, 64, 64, 3), dtype=np.uint8)
            he_arr = rng.integers(60, 200, size=(8, 64, 64, 3), dtype=np.uint8)
            for split in ("train", "val"):
                np.save(str(bank_dir / f"{split}_tho.npy"), tho_arr)
                np.save(str(bank_dir / f"{split}_he.npy"), he_arr)

            # Save a pretrained generator checkpoint for --init-ckpt
            torch.manual_seed(33)
            src_gen = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
            init_ckpt = Path(td) / "init_g_ema.pth"
            torch.save(
                {"it": 100, "G_ema": src_gen.state_dict(), "args": {"ngf": 8, "n_blocks": 9, "antialias": True}},
                init_ckpt,
            )

            freeze_spec = "enc:0-2=frozen,2+=lr0.2;res:0+=lr1.0;dec:0+=lr1.0"
            base_argv = [
                "--mag", "4X",
                "--bank-dir", str(bank_dir),
                "--run-dir", str(run_dir),
                "--init-ckpt", str(init_ckpt),
                "--init-key-map", "he_cut",
                "--freeze-spec", freeze_spec,
                "--d-type", "both",
                "--proj-backbone", "tiny",
                "--proj-input-size", "64",
                "--proj-head-ch", "16",
                "--proj-unfreeze-last-n", "1",
                "--proj-unfreeze-after", "2",
                "--proj-encoder-lr-mult", "0.1",
                "--batch", "2",
                "--crop", "64",
                "--eval-crop", "64",
                "--ngf", "8",
                "--ndf", "8",
                "--num-patches", "16",
                "--amp", "0",
                "--workers", "0",
                "--log-every", "2",
                "--panel-every", "0",
                "--eval-every", "0",
                "--ckpt-every", "2",
                "--milestone-every", "0",
                "--seed", "23",
            ]

            # Phase 1 (iters 0..2): enc is frozen -> conv1 weight & BN running_mean stay invariant
            args1 = build_argparser().parse_args(base_argv + ["--iters", "2"])
            t1 = Trainer(args1)
            enc_w0 = t1.G.model[1].weight.detach().clone()
            enc_bn0 = t1.G.model[2].running_mean.detach().clone()
            self.assertTrue(torch.allclose(enc_w0, src_gen.model[1].weight.detach()))

            t1.fit()
            self.assertEqual(t1.it, 2)
            self.assertTrue(torch.allclose(t1.G.model[1].weight.detach(), enc_w0))
            self.assertTrue(torch.allclose(t1.G.model[2].running_mean.detach(), enc_bn0))
            st = torch.load(run_dir / "last.pth", map_location="cpu", weights_only=False)
            self.assertIn("freeze", st)

            # Phase 2 (resume iters 2..4): enc unfreezes at iter 2 -> weights/BN update
            args2 = build_argparser().parse_args(base_argv + ["--iters", "4"])
            t2 = Trainer(args2)
            t2.fit()
            self.assertEqual(t2.it, 4)
            self.assertFalse(torch.allclose(t2.G.model[1].weight.detach(), enc_w0))
            self.assertFalse(torch.allclose(t2.G.model[2].running_mean.detach(), enc_bn0))

            lines = [
                json.loads(line)
                for line in (run_dir / "log.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual([entry["it"] for entry in lines], [2, 4])

    def test_trainer_morph_v2_deep_pool2_glass_reg_dual_scale_init(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bank_dir = Path(td) / "bank"
            run_dir = Path(td) / "run_morph_v2"
            bank_dir.mkdir(parents=True)
            # Include bright glass + textured tissue so eroded empty-glass mask is non-empty
            tho_slide = _make_synthetic_slide(96, 96, is_he=False, seed=253)
            he_slide = _make_synthetic_slide(96, 96, is_he=True, seed=254)
            tho_arr = np.stack([tho_slide] * 6, axis=0)
            he_arr = np.stack([he_slide] * 6, axis=0)
            for split in ("train", "val"):
                np.save(str(bank_dir / f"{split}_tho.npy"), tho_arr)
                np.save(str(bank_dir / f"{split}_he.npy"), he_arr)

            torch.manual_seed(53)
            src_gen = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
            init_ckpt = Path(td) / "g_ema_025000.pth"
            torch.save(
                {"it": 25000, "G_ema": src_gen.state_dict(), "args": {"ngf": 8, "n_blocks": 9, "antialias": True}},
                init_ckpt,
            )

            argv = [
                "--mag", "4X",
                "--bank-dir", str(bank_dir),
                "--run-dir", str(run_dir),
                "--init-ckpt", str(init_ckpt),
                "--init-state-key", "G_ema",
                "--nce-mode", "deep_pool2",
                "--lambda-nce", "0.18",
                "--lambda-idt", "0.10",
                "--lambda-glass", "0.5",
                "--d-type", "both",
                "--proj-backbone", "tiny",
                "--proj-dual-scale", "1",
                "--proj-input-size", "64",
                "--proj-head-ch", "16",
                "--batch", "2",
                "--crop", "80",
                "--eval-crop", "80",
                "--ngf", "8",
                "--ndf", "8",
                "--num-patches", "16",
                "--amp", "0",
                "--workers", "0",
                "--iters", "2",
                "--log-every", "2",
                "--panel-every", "0",
                "--eval-every", "0",
                "--ckpt-every", "2",
                "--milestone-every", "0",
                "--seed", "29",
            ]
            args = build_argparser().parse_args(argv)
            trainer = Trainer(args)
            self.assertEqual(len(trainer.G.nce_layers), 4)
            self.assertEqual(len(trainer.Fm.mlps), 4)
            self.assertTrue(torch.allclose(trainer.G.model[1].weight.detach(), src_gen.model[1].weight.detach()))

            trainer.fit()
            self.assertEqual(trainer.it, 2)
            logs = [json.loads(ln) for ln in (run_dir / "log.jsonl").read_text().splitlines() if ln.strip()]
            self.assertEqual(len(logs), 1)
            self.assertIn("glass_reg", logs[0])
            self.assertTrue(np.isfinite(logs[0]["glass_reg"]))

            # Saved g_ema_last.pth must load cleanly with infer.load_generator (strict=True)
            loaded = load_generator(run_dir / "g_ema_last.pth", device="cpu")
            out = infer_tiled(loaded, tho_slide, tile=64, overlap=16, device="cpu", amp=False)
            self.assertEqual(out.shape, tho_slide.shape)

    def test_kid_metric_sanity(self) -> None:
        torch.manual_seed(9)
        f1 = torch.randn(40, 32, dtype=torch.float64)
        f2 = torch.randn(40, 32, dtype=torch.float64) + 2.0
        same = kid(f1, f1.clone(), n_sub=10, sub=20, seed=0)
        diff = kid(f1, f2, n_sub=10, sub=20, seed=0)
        self.assertTrue(np.isfinite(same["kid"]))
        self.assertTrue(np.isfinite(diff["kid"]))
        self.assertLess(same["kid"], diff["kid"])


class TestHeCutInfer(unittest.TestCase):
    def test_tiled_inference_shape_and_no_seam_jump(self) -> None:
        torch.manual_seed(5)
        gen = ResnetGenerator(ngf=8, n_blocks=3, antialias=True)
        # Populate BN running stats with one train-mode pass, then save EMA checkpoint
        gen.train()
        _ = gen(torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0))
        gen.eval()

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "g_ema_test.pth"
            torch.save(
                {"it": 4, "G_ema": gen.state_dict(), "args": {"ngf": 8, "n_blocks": 3, "antialias": True}},
                ckpt_path,
            )
            loaded = load_generator(ckpt_path, device="cpu")
            self.assertFalse(loaded.training)

            # 1) Non-multiple-of-tile & non-multiple-of-4 input: output shape == input shape
            rng = np.random.default_rng(17)
            u8_img = rng.integers(40, 220, size=(135, 197, 3), dtype=np.uint8)
            out_u8 = infer_tiled(loaded, u8_img, tile=64, overlap=16, device="cpu", blend="cosine", amp=False)
            self.assertEqual(out_u8.shape, u8_img.shape)
            self.assertEqual(out_u8.dtype, np.uint8)

            f32_img = u8_img.astype(np.float32) / 255.0
            out_f32 = infer_tiled(loaded, f32_img, tile=64, overlap=16, device="cpu", blend="linear", amp=False)
            self.assertEqual(out_f32.shape, f32_img.shape)
            self.assertEqual(out_f32.dtype, np.float32)
            self.assertGreaterEqual(float(out_f32.min()), 0.0)
            self.assertLessEqual(float(out_f32.max()), 1.0)

            # 2) No seam jump across tile boundaries (BN eval -> translation-equivariant)
            const_fov = np.full((160, 160, 3), 0.65, dtype=np.float32)
            out_const = infer_tiled(loaded, const_fov, tile=64, overlap=16, device="cpu", blend="cosine", amp=False)
            self.assertEqual(out_const.shape, const_fov.shape)
            # Check horizontal & vertical gradients across tile boundaries (x=48, 64, 96, 112)
            dx = np.abs(np.diff(out_const, axis=1))
            dy = np.abs(np.diff(out_const, axis=0))
            self.assertLess(float(dx.max()), 1e-4)
            self.assertLess(float(dy.max()), 1e-4)

            # 3) File-level CLI helper roundtrip
            in_tif = Path(td) / "fov_in.tif"
            out_png = Path(td) / "fov_out.png"
            tifffile.imwrite(str(in_tif), u8_img)
            written = infer_file(loaded, in_tif, out_png, tile=64, overlap=16, device="cpu", amp=False)
            self.assertTrue(written.is_file())
            with Image.open(written) as im_out:
                self.assertEqual(im_out.size, (197, 135))  # PIL (W, H)


if __name__ == "__main__":
    unittest.main()
