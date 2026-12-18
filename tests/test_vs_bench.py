"""Unit and E2E synthetic verification suite for `tools.vs_bench` (CTU_P shared benchmark)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import unittest
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image
import tifffile
import torch
import torch.nn as nn

from tools.vs_bench import (
    DEFAULT_MANIFEST_PATH,
    PARALLEL_SLOTS,
    WORKSPACE_ROOT,
    PatientSplitManifest,
    VirtualStainEvaluator,
    VirtualStainingDataset,
    align_misaligned_pair_3x3,
    anonymize_patient_id,
    build_2d_cosine_window,
    build_vs_bench_bundle,
    compute_tile_starts,
    contained_path,
    discover_deduplicated_slides,
    infer,
    load_patient_split_manifest,
    plan_parallel_3slots,
    scrub_secrets,
    stream_infer_wsi_tiff,
    upload_bundle_to_colab,
)


TEST_SCRATCH_ROOT = (
    WORKSPACE_ROOT / "docs_nckh" / "research" / "bench-builder" / ".test_vs_bench_tmp"
)


def _synth_unstained_brightfield(h: int, w: int, seed: int = 0, with_glass_border: bool = True) -> np.ndarray:
    """Generate synthetic 1:1 unstained brightfield RGB `[0, 1]` with crypt geometry & dry scatter."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    crypts = 0.62 + 0.14 * np.sin(2.0 * np.pi * 5.0 * yy) * np.cos(2.0 * np.pi * 5.0 * xx)
    scatter = 0.06 * np.sin(2.0 * np.pi * 26.0 * (xx + 0.3 * yy)) + rng.normal(0.0, 0.015, (h, w)).astype(np.float32)
    lum = np.clip(crypts + scatter, 0.18, 0.92)
    rgb = np.stack([lum * 0.97, lum * 0.99, lum * 0.95], axis=-1)

    if with_glass_border:
        canvas = np.full((h, w, 3), 0.962, dtype=np.float32)
        y0, y1 = h // 6, (5 * h) // 6
        x0, x1 = w // 6, (5 * w) // 6
        canvas[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
        return canvas
    return np.clip(rgb, 0.0, 1.0)


def _synth_diagnostic_he(h: int, w: int, seed: int = 0, with_glass_border: bool = True) -> np.ndarray:
    """Generate synthetic diagnostic H&E RGB `[0, 1]` respecting Beer-Lambert & warm Eosin invariants."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    # Warm pink Eosin stroma (R > B > G)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0] = np.clip(0.88 + rng.normal(0.0, 0.015, (h, w)), 0.80, 0.94)
    rgb[..., 1] = np.clip(0.50 + 0.05 * np.sin(2.0 * np.pi * 4.0 * yy), 0.40, 0.60)
    rgb[..., 2] = np.clip(0.73 + 0.04 * np.cos(2.0 * np.pi * 4.0 * xx), 0.65, 0.82)

    # Isotropic scattered circular Hematoxylin violet-blue nuclei puncta (Poisson-jittered disks)
    yp_px, xp_px = np.ogrid[:h, :w]
    nuc_mask = np.zeros((h, w), dtype=bool)
    n_nuclei = max(24, (h * w) // 180)
    centers_y = rng.uniform(4.0, h - 4.0, size=n_nuclei)
    centers_x = rng.uniform(4.0, w - 4.0, size=n_nuclei)
    radii_sq = rng.uniform(2.0, 3.3, size=n_nuclei) ** 2
    for cy_p, cx_p, r2 in zip(centers_y, centers_x, radii_sq):
        nuc_mask |= ((yp_px - cy_p) ** 2 + (xp_px - cx_p) ** 2) <= r2
    rgb[nuc_mask, 0] = 0.27
    rgb[nuc_mask, 1] = 0.14
    rgb[nuc_mask, 2] = 0.58

    # Open white glandular crypt lumens
    for cy, cx in ((0.38, 0.40), (0.62, 0.60)):
        lumen = ((yy - cy) ** 2 + (xx - cx) ** 2) < 0.012
        rgb[lumen] = np.array([0.962, 0.962, 0.968], dtype=np.float32)

    if with_glass_border:
        canvas = np.full((h, w, 3), 0.965, dtype=np.float32)
        y0, y1 = h // 6, (5 * h) // 6
        x0, x1 = w // 6, (5 * w) // 6
        canvas[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
        return canvas
    return np.clip(rgb, 0.0, 1.0)


def _save_u8_image(path: Path, rgb_01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    if path.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(str(path), u8, photometric="rgb")
    else:
        Image.fromarray(u8, mode="RGB").save(path)


class _ShiftEquivariantStainNet(nn.Module):
    """Pointwise 1x1 network mapping [-1, 1] -> [-1, 1] for exact zero-seam tiling verification."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        with torch.no_grad():
            self.conv.weight.copy_(
                torch.tensor([0.6, -0.2, 0.1], dtype=torch.float32).view(3, 1, 1, 1).repeat(1, 3, 1, 1) * 0.35
            )
            self.conv.bias.copy_(torch.tensor([0.25, -0.20, 0.10], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.conv(x))


class _InstanceNormGenerator(nn.Module):
    """Generator using `nn.InstanceNorm2d` to test cross-tile glass-ratio stabilization (#39)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.InstanceNorm2d(8, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 3, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _NoiseConditionedBridgeStub(nn.Module):
    """Stochastic bridge stub accepting coordinate-locked `noise` kwarg."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, 3, kernel_size=1)
        nn.init.eye_(self.proj.weight.view(3, 3))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (self.proj(x) * 0.7 + 0.25 * noise).clamp(-1.0, 1.0)


class TestVSBenchInfrastructure(unittest.TestCase):
    """End-to-end verification of `omnistitch-studio/tools/vs_bench/`."""

    def setUp(self) -> None:
        if TEST_SCRATCH_ROOT.exists():
            shutil.rmtree(TEST_SCRATCH_ROOT)
        TEST_SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if TEST_SCRATCH_ROOT.exists():
            shutil.rmtree(TEST_SCRATCH_ROOT)

    def test_canonical_manifest_zero_leakage_and_path_containment(self) -> None:
        self.assertTrue(DEFAULT_MANIFEST_PATH.is_file(), "Canonical ctup_cohort_manifest.json must exist")
        manifest = load_patient_split_manifest(DEFAULT_MANIFEST_PATH)
        tr = set(manifest.splits["train"])
        va = set(manifest.splits["val"])
        te = set(manifest.splits["test"])
        self.assertEqual(len(tr), 35)
        self.assertEqual(len(va), 5)
        self.assertEqual(len(te), 6)
        self.assertEqual(len(tr & va), 0)
        self.assertEqual(len(tr & te), 0)
        self.assertEqual(len(va & te), 0)

        # Leaky manifest must raise ValueError immediately
        leaky_json = TEST_SCRATCH_ROOT / "leaky_manifest.json"
        leaky_json.write_text(
            json.dumps({"splits": {"train": ["aaaa11112222"], "val": ["aaaa11112222"]}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            load_patient_split_manifest(leaky_json)

        # Path containment must reject traversal outside workspace root
        with self.assertRaises(ValueError):
            contained_path(TEST_SCRATCH_ROOT, TEST_SCRATCH_ROOT / ".." / ".." / "outside.txt")

    def test_nckh_layout_deduplication_magnification_and_pairing_modes(self) -> None:
        cohort_dir = TEST_SCRATCH_ROOT / "local_clinical_data"
        # Simulate Nckh 4X/ and 10X/ extracted layout with distinct train/val/test specimen codes
        p_train, p_val, p_test = "4101", "4202", "4303"
        h_train = anonymize_patient_id(p_train)
        h_val = anonymize_patient_id(p_val)
        h_test = anonymize_patient_id(p_test)

        manifest_p = TEST_SCRATCH_ROOT / "split.json"
        manifest_p.write_text(
            json.dumps(
                {
                    "schema_version": "test_v1",
                    "split_seed": 2026,
                    "hash_algo": "sha256_12",
                    "splits": {"train": [h_train], "val": [h_val], "test": [h_test]},
                }
            ),
            encoding="utf-8",
        )

        for mag in ("4X", "10X"):
            for idx_p, code in enumerate((p_train, p_val, p_test)):
                tho_img = _synth_unstained_brightfield(192, 192, seed=idx_p + (10 if mag == "10X" else 0))
                he_img = _synth_diagnostic_he(192, 192, seed=idx_p + (20 if mag == "10X" else 0))

                # Apply known rigid translation (+14, -10) on H&E to verify 3x3 alignment recovery
                H_shift = np.array([[1.0, 0.0, 14.0], [0.0, 1.0, -10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                he_shifted = cv2.warpPerspective(
                    he_img, H_shift, (192, 192), borderMode=cv2.BORDER_CONSTANT, borderValue=(0.965, 0.965, 0.965)
                )

                tho_path = cohort_dir / mag / f"{code}-YCT26" / f"{code}-YCT26_THO_A" / "0468.tif"
                he_path = cohort_dir / mag / f"{code}-YCT26" / f"{code}-YCT26_A" / "0468.tif"
                _save_u8_image(tho_path, tho_img)
                _save_u8_image(he_path, he_shifted)

                # Byte-identical duplicate `0468 (1).tif` (ASCII space sorts before dot!)
                dup_path = cohort_dir / mag / f"{code}-YCT26" / f"{code}-YCT26_A" / "0468 (1).tif"
                shutil.copyfile(he_path, dup_path)

        records, n_dups = discover_deduplicated_slides([cohort_dir])
        self.assertEqual(n_dups, 6, "All 6 byte-identical *(1).tif copies must be pruned")
        self.assertTrue(all("(1)" not in r.path.name for r in records), "Canonical path must win over (1).tif")

        ds_train = VirtualStainingDataset(
            cohort_dir, split="train", mode="unpaired", manifest=manifest_p, patch_size=96, augment=False
        )
        ds_val = VirtualStainingDataset(
            cohort_dir, split="val", mode="unpaired", manifest=manifest_p, patch_size=96, augment=False
        )
        ds_test = VirtualStainingDataset(
            cohort_dir, split="test", mode="unpaired", manifest=manifest_p, patch_size=96, augment=False
        )
        self.assertEqual(ds_train.patient_hashes, {h_train})
        self.assertEqual(ds_val.patient_hashes, {h_val})
        self.assertEqual(ds_test.patient_hashes, {h_test})

        sample_up = ds_train[0]
        self.assertEqual(tuple(sample_up["unstained"].shape), (3, 96, 96))
        self.assertGreater(sample_up["unstained_tissue_frac"], 0.60)
        self.assertIn(sample_up["mag"], ("4X", "10X"))

        # Verify misaligned_paired mode with 3x3 homogeneous silhouette recovery
        ds_mis = VirtualStainingDataset(
            cohort_dir,
            split="val",
            mode="misaligned_paired",
            manifest=manifest_p,
            magnifications=("10X",),
            patch_size=96,
            prealign_3x3=True,
            augment=False,
        )
        self.assertEqual(len(ds_mis), 1)
        s_mis = ds_mis[0]
        self.assertTrue(s_mis["is_paired"])
        self.assertEqual(s_mis["patient_hash_unstained"], s_mis["patient_hash_he"])
        self.assertEqual(tuple(s_mis["transform_3x3"].shape), (3, 3))
        self.assertGreater(s_mis["pair_iou"], 0.80)

        # Direct 3x3 alignment check on known shifted islands
        base_t = _synth_unstained_brightfield(160, 160, seed=7, with_glass_border=True)
        base_h = _synth_diagnostic_he(160, 160, seed=7, with_glass_border=True)
        H_gt = np.array([[1.0, 0.0, 16.0], [0.0, 1.0, -12.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        shifted_h = cv2.warpPerspective(base_h, H_gt, (160, 160), borderValue=(0.965, 0.965, 0.965))
        warped_h, H_rec, iou_after = align_misaligned_pair_3x3(base_t, shifted_h)
        self.assertEqual(H_rec.shape, (3, 3))
        self.assertGreater(iou_after, 0.85)
        self.assertGreater(float(warped_h[0, 0].mean()), 0.90, "Border fill must be clean glass, never black 0")

    def test_evaluation_suite_paired_unpaired_and_antihallucination_gates(self) -> None:
        # 1. Good diagnostic H&E cohort (paired & unpaired across 4X and 10X)
        ev_good = VirtualStainEvaluator(device="cpu")
        for idx in range(6):
            mag = "4X" if idx < 3 else "10X"
            xin = _synth_unstained_brightfield(128, 128, seed=100 + idx)
            ref = _synth_diagnostic_he(128, 128, seed=200 + idx)
            pred = np.clip(ref + np.random.default_rng(idx).normal(0.0, 0.01, ref.shape), 0.0, 1.0).astype(np.float32)
            ev_good.update(pred, unstained=xin, ref_he=ref, is_paired=True, magnification=mag)

        rep_good = ev_good.summarize()
        ov = rep_good["overall"]
        self.assertGreater(ov["ssim_tissue"], 0.92)
        self.assertGreater(ov["scm"], 0.92)
        self.assertGreater(ov["psnr_tissue"], 32.0)
        self.assertLess(ov["lpips"], 0.15)
        self.assertIn("fid_pathology", ov)
        self.assertIn("kid_pathology_mean", ov)
        self.assertIn("histofid_floor_ratio_pathology", ov)
        self.assertLess(ov["w1_c_h"], 0.15)
        self.assertLess(ov["stain_angle_h_deg"], 15.0)
        self.assertGreater(ov["stroma_warm_eosin_frac"], 0.65)
        self.assertGreater(ov["macro_corr_with_input"], 0.60)
        self.assertGreater(ov["glass_cleanliness"], 0.93)
        self.assertGreater(ov["laplacian_var_255"], 10.0)
        self.assertTrue(all(ov["quality_gates"].values()), f"Good H&E should pass all gates: {ov['quality_gates']}")
        self.assertIn("4X", rep_good["by_magnification"])
        self.assertIn("10X", rep_good["by_magnification"])

        # 2. Pixel-wise tinting failure (copies THÔ dry-scattering edges 1:1, CASE-045)
        ev_tint = VirtualStainEvaluator(device="cpu")
        for idx in range(3):
            xin = _synth_unstained_brightfield(128, 128, seed=300 + idx, with_glass_border=False)
            tinted = np.stack([xin[..., 0] * 1.05, xin[..., 1] * 0.65, xin[..., 2] * 0.95], axis=-1).clip(0.0, 1.0)
            ref = _synth_diagnostic_he(128, 128, seed=400 + idx, with_glass_border=False)
            ev_tint.update(tinted, unstained=xin, ref_he=ref, is_paired=False, magnification="10X")
        rep_tint = ev_tint.summarize()["overall"]
        self.assertGreater(rep_tint["edge_corr_with_input"], 0.70)
        self.assertFalse(rep_tint["quality_gates"]["anti_tinting_pass"])

        # 3. Periodic diagonal Turing zebra-stripe failure (#39)
        ev_stripe = VirtualStainEvaluator(device="cpu")
        yy, xx = np.meshgrid(np.arange(128, dtype=np.float32), np.arange(128, dtype=np.float32), indexing="ij")
        zebra_wave = 0.5 + 0.42 * np.sin(2.0 * np.pi * (xx + yy) / 6.0)
        zebra_rgb = np.stack([0.85 * zebra_wave, 0.35 * zebra_wave, 0.75 * zebra_wave], axis=-1).clip(0.0, 1.0)
        xin_s = _synth_unstained_brightfield(128, 128, seed=55, with_glass_border=False)
        ev_stripe.update(zebra_rgb, unstained=xin_s, ref_he=None, is_paired=False, magnification="10X")
        rep_stripe = ev_stripe.summarize()["overall"]
        self.assertGreater(rep_stripe["spectral_anisotropy_ratio"], 8.0)
        self.assertFalse(rep_stripe["quality_gates"]["anti_zebra_stripe_pass"])

    def test_fullfov_cosine_tiled_infer_seam_unity_and_wsi_streaming(self) -> None:
        # 1. Verify exact Partition of Unity across arbitrary non-divisible frame length
        starts = compute_tile_starts(length=370, tile_len=128, overlap=32)
        total_w = torch.zeros((1, 1, 370, 290))
        x_starts = compute_tile_starts(length=290, tile_len=128, overlap=32)
        for yi, y0 in enumerate(starts):
            for xi, x0 in enumerate(x_starts):
                total_w[:, :, y0 : y0 + 128, x0 : x0 + 128] += build_2d_cosine_window(
                    128, 128, starts, x_starts, yi, xi, device=torch.device("cpu")
                )
        max_unity_err = float((total_w - 1.0).abs().max().item())
        self.assertLess(max_unity_err, 1e-5)

        # 2. Shift-equivariant pointwise model must have ZERO seam difference vs single-pass
        pw_net = _ShiftEquivariantStainNet()
        img_f32 = _synth_unstained_brightfield(290, 370, seed=12)
        out_single = infer(pw_net, img_f32, tile_size=512, overlap=64)
        out_tiled = infer(pw_net, img_f32, tile_size=128, overlap=32, batch_size=2)
        out_od_halo = infer(pw_net, img_f32, tile_size=128, overlap=32, halo_pad=16, blend_space="od")
        self.assertIsInstance(out_tiled, np.ndarray)
        self.assertEqual(out_tiled.shape, (290, 370, 3))
        self.assertLess(float(np.max(np.abs(out_single - out_tiled))), 1e-5)
        self.assertLess(float(np.max(np.abs(out_single - out_od_halo))), 1e-4)

        # Check uint8 NumPy and 3D Torch contracts
        img_u8 = np.clip(np.round(img_f32 * 255.0), 0, 255).astype(np.uint8)
        out_u8 = infer(pw_net, img_u8, tile_size=128, overlap=32)
        self.assertEqual(out_u8.dtype, np.uint8)
        self.assertEqual(out_u8.shape, img_u8.shape)

        t_m11 = torch.from_numpy(img_f32.transpose(2, 0, 1)) * 2.0 - 1.0
        out_t = infer(pw_net, t_m11, tile_size=128, overlap=32)
        self.assertIsInstance(out_t, torch.Tensor)
        self.assertEqual(tuple(out_t.shape), (3, 290, 370))

        # 3. InstanceNorm2d stabilization (#39) eliminates glass-border vs interior stats drift
        in_gen = _InstanceNormGenerator()
        out_stab = infer(in_gen, img_f32, tile_size=128, overlap=32, stabilize_instance_norm=True)
        self.assertEqual(out_stab.shape, img_f32.shape)
        self.assertTrue(np.isfinite(out_stab).all())

        # 4. Stochastic coordinate-locked spatial noise determinism
        bridge = _NoiseConditionedBridgeStub()
        b_run1 = infer(bridge, img_f32, tile_size=128, overlap=32, seed_spatial_noise=True, seed=99)
        b_run2 = infer(bridge, img_f32, tile_size=128, overlap=32, seed_spatial_noise=True, seed=99)
        self.assertLess(float(np.max(np.abs(b_run1 - b_run2))), 1e-6)

        # 5. Streaming memmap WSI TIFF inference (AGENTS.md Invariant 3)
        in_tif = TEST_SCRATCH_ROOT / "wsi_in.tif"
        out_tif = TEST_SCRATCH_ROOT / "wsi_out.tif"
        _save_u8_image(in_tif, img_f32)
        wsi_meta = stream_infer_wsi_tiff(
            pw_net, in_tif, out_tif, tile_size=128, overlap=32, scratch_dir=TEST_SCRATCH_ROOT
        )
        self.assertTrue(out_tif.is_file())
        self.assertEqual(wsi_meta["shape_hwc"], [290, 370, 3])
        reloaded = tifffile.imread(str(out_tif))
        self.assertLessEqual(int(np.max(np.abs(reloaded.astype(np.int16) - out_u8.astype(np.int16)))), 1)

    def test_colab_packager_determinism_symlinks_and_chunked_upload(self) -> None:
        method_dir = TEST_SCRATCH_ROOT / "dummy_method"
        method_dir.mkdir(parents=True, exist_ok=True)
        real_cfg = TEST_SCRATCH_ROOT / "shared_cfg.json"
        real_cfg.write_text('{"lr": 0.0002}\n', encoding="utf-8")
        (method_dir / "train.py").write_text("print('train')\n", encoding="utf-8")
        # Internal workspace symlink -> must materialize cleanly
        os.symlink(real_cfg, method_dir / "cfg_link.json")

        tar_a = TEST_SCRATCH_ROOT / "bundle_a.tar.gz"
        tar_b = TEST_SCRATCH_ROOT / "bundle_b.tar.gz"
        meta_a = build_vs_bench_bundle(tar_a, method_dir=method_dir, method_slug="m1_cut")
        meta_b = build_vs_bench_bundle(tar_b, method_dir=method_dir, method_slug="m1_cut")
        self.assertEqual(meta_a["sha256"], meta_b["sha256"], "Tarball SHA256 must be deterministic (CASE-019)")
        self.assertIn("tools/dummy_method/cfg_link.json", meta_a["materialized_symlinks"])

        with tarfile.open(tar_a, "r:gz") as tf:
            members = tf.getmembers()
            self.assertTrue(all(not m.issym() and not m.islnk() for m in members))
            names = {m.name for m in members}
            self.assertIn("tools/vs_bench/data.py", names)
            self.assertIn("tools/vs_bench/metrics.py", names)
            self.assertIn("tools/vs_bench/tiled_infer.py", names)
            self.assertIn("manifests/ctup_cohort_manifest.json", names)
            self.assertIn("run_colab_slot.sh", names)

        # External symlink escaping workspace root must raise ValueError (CASE-005)
        bad_dir = TEST_SCRATCH_ROOT / "bad_method"
        bad_dir.mkdir()
        os.symlink("/etc/hosts", bad_dir / "escape.txt")
        with self.assertRaises(ValueError):
            build_vs_bench_bundle(TEST_SCRATCH_ROOT / "bad.tar.gz", method_dir=bad_dir)

        # Secret scrubbing (CASE-006)
        raw_log = "Error uploading https://colab.research.google.com/upload?authuser=0&token=secret123 ya29.AbCdEf99"
        scrubbed = scrub_secrets(raw_log)
        self.assertNotIn("secret123", scrubbed)
        self.assertNotIn("ya29.AbCdEf99", scrubbed)

        # Mocked multi-chunk upload verification (CASE-011)
        recorded_cmds: List[List[str]] = []

        def _fake_runner(cmd: List[str], **_kwargs):
            recorded_cmds.append(cmd)
            if "exec" in cmd:
                file_idx = cmd.index("--file") + 1
                code_txt = Path(cmd[file_idx]).read_text(encoding="utf-8")
                # Temp exec script must reside inside workspace scratch, never /tmp (Rule #29)
                self.assertTrue(str(Path(cmd[file_idx]).resolve()).startswith(str(WORKSPACE_ROOT.resolve())))
                if "MKDIR_OK" in code_txt:
                    return subprocess.CompletedProcess(cmd, 0, stdout="MKDIR_OK\n", stderr="")
                if "ASSEMBLE_VERIFIED" in code_txt:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=f"ASSEMBLE_VERIFIED {meta_a['sha256']}\n", stderr=""
                    )
                if "REMOTE_BUNDLE_VERIFIED" in code_txt:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=f"REMOTE_BUNDLE_VERIFIED {meta_a['sha256']}\n", stderr=""
                    )
            return subprocess.CompletedProcess(cmd, 0, stdout="UPLOAD_OK\n", stderr="")

        up_receipt = upload_bundle_to_colab(
            profile="ultra_a",
            session="ctup-test-session",
            local_archive=tar_a,
            chunk_bytes=8192,  # force multi-chunk splitting
            scratch_dir=TEST_SCRATCH_ROOT / "sync_scratch",
            runner=_fake_runner,
        )
        self.assertGreater(up_receipt["chunks"], 2)
        self.assertEqual(up_receipt["sha256"], meta_a["sha256"])

        # 3-method parallel dispatch plan across all 3 authorized Ultra profiles (#156/#157) + 2-slot fallback
        plan = plan_parallel_3slots(("cut_od", "unsb_clean", "flow_he"))
        self.assertEqual(len(plan["slots"]), 3)
        self.assertEqual(
            plan["active_profiles"], ["ultra_a", "ultra_b", "ultra_c"]
        )
        self.assertEqual([s["wave"] for s in plan["slots"]], [1, 1, 1])
        self.assertEqual(len({s["drive_output_dir"] for s in plan["slots"]}), 3)
        self.assertEqual(len(plan["manifest_sha256"]), 64)

        plan_2acc = plan_parallel_3slots(
            ("cut_od", "unsb_clean", "flow_he"), active_slots=PARALLEL_SLOTS[:2]
        )
        self.assertEqual([s["wave"] for s in plan_2acc["slots"]], [1, 1, 2])


if __name__ == "__main__":
    unittest.main()
