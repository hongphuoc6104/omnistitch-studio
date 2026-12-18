"""Unit & E2E tests for unified WSI streaming virtual staining, 2.5x SR & trust engine."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest

import cv2
import numpy as np
import tifffile
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.cross_mag_color import (  # noqa: E402
    apply_cmcc_harmonization_streaming,
    export_cmcc_webgl2_profile_json,
)
from tools.vs_methods.he_cut.distill_realtime import MicroHEWebGPU  # noqa: E402
from tools.vs_methods.he_cut.model_profiler import export_safe_state_dict  # noqa: E402
from tools.vs_methods.he_cut.sr_net import ConvNeXtLIIFSR25xGenerator  # noqa: E402
from tools.vs_methods.he_cut.wsi_stain_cli import (  # noqa: E402
    WSIModelRunner,
    _apply_guard_v21_streaming,
    _resolve_contained_path,
    compute_tile_starts_aligned,
    detect_exterior_black_mask_2d,
    estimate_hybrid_i0_srgb,
    fill_exterior_hybrid_glass,
    main as wsi_cli_main,
    stain_wsi_streaming,
)


class _BleedSensitiveStainer(nn.Module):
    """Deterministic large-RF stainer simulating CNN purple-bleed halo off black (0,0,0) borders."""

    scale = 1.0

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("k", torch.ones(1, 1, 15, 15, dtype=torch.float32) / 225.0)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x in [-1, 1] -> [0, 1]
        x01 = (x + 1.0) * 0.5
        is_dark = (x01.amax(dim=1, keepdim=True) < 0.15).float()
        bleed = nn.functional.conv2d(nn.functional.pad(is_dark, (7, 7, 7, 7), mode="reflect"), self.k)
        # Normal glass stays glass; any neighbor of black pixel bleeds strong purple (low G, high R/B)!
        out01 = x01.clone()
        out01[:, 0:1] = (out01[:, 0:1] * (1.0 - 0.2 * bleed) + 0.1 * bleed).clamp(0.0, 1.0)
        out01[:, 1:2] = (out01[:, 1:2] * (1.0 - 0.90 * bleed)).clamp(0.0, 1.0)
        out01[:, 2:3] = (out01[:, 2:3] * (1.0 - 0.1 * bleed) + 0.25 * bleed).clamp(0.0, 1.0)
        return out01 * 2.0 - 1.0


class _FastLinearPointwiseStainer(nn.Module):
    """Ultra-fast 1x1 shift-equivariant stainer for high-res O(1) RAM memmap benchmarks."""

    scale = 1.0

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        with torch.no_grad():
            self.conv.weight.copy_(
                torch.tensor([[0.85, 0.05, 0.05], [0.05, 0.70, 0.05], [0.05, 0.05, 0.90]]).view(3, 3, 1, 1)
            )
            self.conv.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).clamp(-1.0, 1.0)


def _make_synthetic_tho_wsi(h: int, w: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    img = np.full((h, w, 3), [160, 162, 159], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Central smooth tissue structure with fine nuclear dots
    r2 = ((yy - h * 0.5) / (h * 0.35)) ** 2 + ((xx - w * 0.5) / (w * 0.35)) ** 2
    tis = r2 < 1.0
    wave = 18.0 * np.sin(xx * 0.18) * np.cos(yy * 0.18)
    img[tis, 0] = 95.0 + wave[tis]
    img[tis, 1] = 96.0 + wave[tis]
    img[tis, 2] = 84.0 + wave[tis]
    img += rng.normal(0.0, 2.0, size=(h, w, 3)).astype(np.float32)
    return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)


class TestWSIStainCLI(unittest.TestCase):
    def test_hann_pou_zero_seam_1x_and_odd_513x771_25x_sr_parity_lock(self) -> None:
        # 1) Parity-locked tile starts on odd 513x771 for 2.5x SR (WSI-03/19)
        for L in (513, 771, 257, 385):
            starts = compute_tile_starts_aligned(L, tile=256, overlap=96, align_multiple=2)
            self.assertEqual(starts[0], 0)
            self.assertTrue(all(s % 2 == 0 for s in starts), msg=f"Odd start found in {starts}")
            self.assertGreaterEqual(starts[-1] + 256, L)
            # Every s * 2.5 is an exact integer (zero 0.5 px rounding shift!)
            for s in starts:
                self.assertEqual(s * 2.5, float(int(round(s * 2.5))))

        # 2) 1X Hann Partition-of-Unity zero-seam test (seam_max_u8 <= 1 vs full-frame reference!)
        torch.manual_seed(3)
        student = MicroHEWebGPU().eval().deploy_fuse()
        runner_1x = WSIModelRunner.from_module(student, device="cpu", amp=False)
        img_1x = _make_synthetic_tho_wsi(320, 320, seed=1)

        out_full, _ = stain_wsi_streaming(
            runner_1x, img_1x, mag="10X", tile_in=320, overlap_in=0, dust_lock=0, fill_black_border=False, compute_trust=False
        )
        out_tiled, meta_1x = stain_wsi_streaming(
            runner_1x, img_1x, mag="10X", tile_in=256, overlap_in=160, batch_size=2, dust_lock=0, fill_black_border=False, compute_trust=False
        )
        self.assertEqual(meta_1x["num_tiles"], 4)
        # Interior seam jump strictly <= 1/255 vs single-pass monolithic inference!
        seam_max_u8 = int(np.max(np.abs(out_tiled[16:-16, 16:-16].astype(np.int16) - out_full[16:-16, 16:-16].astype(np.int16))))
        self.assertLessEqual(seam_max_u8, 1, msg=f"1X Hann seam_max_u8={seam_max_u8} > 1")

        # 3) Odd-size 2.5x SR (129x193 -> 322x482, exact odd-mod-4 parity geometry as 513x771!)
        torch.manual_seed(5)
        sr_net = ConvNeXtLIIFSR25xGenerator(ngf=8, n_blocks=2, scale=2.5, use_base_head=True).eval()
        runner_sr = WSIModelRunner.from_module(sr_net, device="cpu", scale=2.5, amp=False)
        img_odd = _make_synthetic_tho_wsi(129, 193, seed=2)

        sr_tiled, meta_sr = stain_wsi_streaming(
            runner_sr, img_odd, mag="4X", tile_in=96, overlap_in=48, batch_size=2, dust_lock=0, fill_black_border=False, compute_trust=False
        )
        sr_full, _ = stain_wsi_streaming(
            runner_sr, img_odd, mag="4X", tile_in=196, overlap_in=0, batch_size=1, dust_lock=0, fill_black_border=False, compute_trust=False
        )
        self.assertEqual(sr_tiled.shape, (322, 482, 3))
        self.assertEqual(sr_full.shape, (322, 482, 3))
        self.assertEqual(meta_sr["align_multiple"], 2)
        self.assertGreater(meta_sr["num_tiles"], 1)

        # Verify zero sub-pixel phase shift on odd-sized 2.5x SR mosaic
        g_t = cv2.cvtColor(sr_tiled, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_f = cv2.cvtColor(sr_full, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hann = cv2.createHanningWindow((482, 322), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(g_f, g_t, hann)
        self.assertLess(math.hypot(dx, dy), 0.10, msg=f"Odd 2.5x SR phase shift={math.hypot(dx, dy):.4f} px")
        sr_seam_u8 = int(np.max(np.abs(sr_tiled[24:-24, 24:-24].astype(np.int16) - sr_full[24:-24, 24:-24].astype(np.int16))))
        self.assertLessEqual(sr_seam_u8, 1, msg=f"Odd 2.5x SR seam_max_u8={sr_seam_u8} > 1")

    def test_fill_exterior_hybrid_glass_blocks_rotated_3x3_purple_bleed_and_preserves_folds(self) -> None:
        # Build rotated 3x3 mosaic (cv2.warpPerspective, Invariant #1) with black corners + dark interior fold
        base = _make_synthetic_tho_wsi(192, 192, seed=9)
        ang = math.radians(12.0)
        cx, cy = 96.0, 96.0
        ca, sa = math.cos(ang), math.sin(ang)
        M_rot = np.array(
            [[ca, -sa, (1 - ca) * cx + sa * cy], [sa, ca, -sa * cx + (1 - ca) * cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        rotated = cv2.warpPerspective(base, M_rot, (192, 192), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        # Inject a genuinely dark interior tissue fold (RGB=[2, 2, 2]) at center — MUST NOT be flagged as exterior!
        rotated[88:104, 88:104] = 2

        ext_mask = detect_exterior_black_mask_2d(rotated, black_thresh_u8=5)
        self.assertGreater(float(ext_mask.mean()), 0.05)
        self.assertFalse(bool(ext_mask[88:104, 88:104].any()), msg="Interior dark tissue fold falsely marked exterior!")

        filled, ext_m2, i0_hyb = fill_exterior_hybrid_glass(rotated, mag="4X", black_thresh_u8=5, feather_px=3)
        self.assertTrue(np.array_equal(ext_mask, ext_m2))
        self.assertTrue(np.array_equal(filled[~ext_mask], rotated[~ext_mask]))
        self.assertGreater(float(filled[ext_mask].mean()), 120.0)
        self.assertEqual(i0_hyb.shape, (3,))

        # Compare purple-bleed along valid glass rim immediately adjacent to rotated black border (RED vs GREEN)
        bleed_runner = WSIModelRunner.from_module(_BleedSensitiveStainer().eval(), device="cpu", amp=False)
        out_raw, _ = stain_wsi_streaming(
            bleed_runner, rotated, mag="4X", tile_in=192, overlap_in=0, fill_black_border=False, dust_lock=0, compute_trust=False
        )
        out_hyb, meta_hyb = stain_wsi_streaming(
            bleed_runner, rotated, mag="4X", tile_in=192, overlap_in=0, fill_black_border=True, exterior_output="black", dust_lock=0, compute_trust=False
        )
        self.assertGreater(meta_hyb["exterior_black_frac"], 0.05)
        # Exterior corners cleanly restored back to (0, 0, 0)
        self.assertEqual(int(out_hyb[ext_mask].max()), 0)

        # Measure purple bleed (max(R, B) - G) on valid pixels within 6 px of the black rotated border
        near_border = (cv2.dilate(ext_mask.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & (~ext_mask)
        bleed_raw = float((np.maximum(out_raw[..., 0], out_raw[..., 2]).astype(np.float32) - out_raw[..., 1].astype(np.float32))[near_border].mean())
        bleed_hyb = float((np.maximum(out_hyb[..., 0], out_hyb[..., 2]).astype(np.float32) - out_hyb[..., 1].astype(np.float32))[near_border].mean())
        self.assertGreater(bleed_raw, 20.0)
        self.assertLess(bleed_hyb, bleed_raw * 0.15, msg=f"Hybrid-I0 bleed reduction <85%: raw={bleed_raw:.2f} vs hyb={bleed_hyb:.2f}")

    def test_streaming_memmap_o1_ram_and_bit_exact_equivalence(self) -> None:
        runner = WSIModelRunner.from_module(_FastLinearPointwiseStainer().eval(), device="cpu", amp=False)
        img = _make_synthetic_tho_wsi(256, 256, seed=19)

        out_ram, meta_ram = stain_wsi_streaming(
            runner, img, mag="4X", tile_in=128, overlap_in=32, dust_lock=0, max_ram_pixels=1_000_000, compute_trust=False
        )
        out_mm, meta_mm = stain_wsi_streaming(
            runner, img, mag="4X", tile_in=128, overlap_in=32, dust_lock=0, max_ram_pixels=16_384, compute_trust=False
        )
        self.assertFalse(meta_ram["used_memmap_accumulators"])
        self.assertTrue(meta_mm["used_memmap_accumulators"])
        self.assertEqual(int(np.max(np.abs(out_ram.astype(np.int16) - out_mm.astype(np.int16)))), 0)

        # O(1) RAM check on 1024x1024x3 uint8 disk-backed np.memmap input/output
        with tempfile.TemporaryDirectory(prefix="test_wsi_o1_") as tmp:
            root = Path(tmp)
            in_mm = np.memmap(str(root / "in.dat"), dtype=np.uint8, mode="w+", shape=(1024, 1024, 3))
            out_buf = np.memmap(str(root / "out.dat"), dtype=np.uint8, mode="w+", shape=(1024, 1024, 3))
            try:
                in_mm[:] = 160
                in_mm[200:800, 200:800] = 95
                tracemalloc.start()
                try:
                    _, _ = stain_wsi_streaming(
                        runner,
                        in_mm,
                        mag="4X",
                        tile_in=256,
                        overlap_in=64,
                        batch_size=1,
                        dust_lock=0,
                        max_ram_pixels=16_384,
                        row_step=256,
                        compute_trust=False,
                        out=out_buf,
                    )
                    _, peak_bytes = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                peak_mib = peak_bytes / (1024.0 * 1024.0)
                self.assertLess(peak_mib, 24.0, msg=f"Streaming WSI peak RAM too high: {peak_mib:.2f} MiB")
            finally:
                for mm in (in_mm, out_buf):
                    if getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()

    def test_end_to_end_cli_zero_rce_guard_v21_cmcc_v3_trust_json_and_containment(self) -> None:
        torch.manual_seed(29)
        student = MicroHEWebGPU().eval()

        with tempfile.TemporaryDirectory(prefix="test_wsi_cli_e2e_") as tmp:
            root = Path(tmp)
            model_pth = root / "micro_10x.safe.pth"
            manifest = export_safe_state_dict(student, model_pth, metadata={"mag": "10X"}, deploy_fuse_if_supported=True)

            cmcc_json = root / "cmcc.json"
            export_cmcc_webgl2_profile_json(np.zeros((18, 3), dtype=np.float64), out_path=cmcc_json)

            # Synthetic 4X THÔ TIFF with open-glass dust speck + rotated black corner
            img = _make_synthetic_tho_wsi(160, 160, seed=31)
            img[:18, :18] = 0       # exterior black wedge
            img[24:28, 130:134] = 35  # isolated dark dust speck on open glass
            in_tif = root / "slide_tho.tif"
            tifffile.imwrite(str(in_tif), img, photometric="rgb")

            out_tif = root / "slide_he.tif"
            trust_json = root / "slide_he.trust.json"

            meta = wsi_cli_main(
                [
                    "--model", str(model_pth),
                    "--expected-sha256", manifest["sha256"],
                    "--mag", "4X",
                    "--input", str(in_tif),
                    "--out", str(out_tif),
                    "--trust-json", str(trust_json),
                    "--cmcc-profile", str(cmcc_json),
                    "--cmcc-porcelain", "1",
                    "--tile-in", "128",
                    "--overlap-in", "32",
                    "--batch-size", "2",
                    "--device", "cpu",
                    "--amp", "0",
                    "--workspace-root", str(root),
                ]
            )
            self.assertTrue(out_tif.is_file())
            self.assertTrue(trust_json.is_file())
            stained_back = tifffile.imread(str(out_tif))
            self.assertEqual(stained_back.shape, (160, 160, 3))
            self.assertEqual(stained_back.dtype, np.uint8)
            self.assertEqual(int(stained_back[:16, :16].max()), 0)  # exterior wedge restored black

            trust_data = json.loads(trust_json.read_text(encoding="utf-8"))
            self.assertTrue(trust_data["cmcc_applied"])
            self.assertEqual(trust_data["dust_lock_area"], 400)
            self.assertGreater(trust_data["trust"]["native_1to1_sensor_lap_var"], 0.0)
            self.assertIn("trust_mean", trust_data["trust"])
            self.assertIn("trust_grade", trust_data["trust"])
            self.assertEqual(meta["output_hw"], [160, 160])

            # Security checks: disallowed extension, path traversal, and tampered SHA-256 must fail!
            with self.assertRaisesRegex(ValueError, "Disallowed file extension"):
                wsi_cli_main(["--model", str(model_pth), "--input", str(in_tif), "--out", str(root / "evil.py"), "--workspace-root", str(root)])
            with self.assertRaisesRegex(ValueError, "escapes workspace_root"):
                wsi_cli_main(["--model", str(model_pth), "--input", str(root / ".." / "escape.tif"), "--out", str(out_tif), "--workspace-root", str(root)])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                wsi_cli_main(["--model", str(model_pth), "--expected-sha256", "0" * 64, "--input", str(in_tif), "--out", str(out_tif), "--workspace-root", str(root)])

    def test_red_team_bug_wsi_01_to_04_in_place_seams_sr_dust_o1_ram_and_rel_symlinks(self) -> None:
        # --- BUG-WSI-01: In-place CMCC-v3 & Guard v2.1 streaming MUST have 0/255 strip-boundary seam ---
        img = _make_synthetic_tho_wsi(256, 128, seed=41)
        # Non-trivial W_delta with active spatial Scharr/Airy terms (rows 9..17) so halo corruption fires hard!
        W_delta = np.zeros((18, 3), dtype=np.float64)
        W_delta[0:3, :] = np.eye(3) * 0.08
        W_delta[9:12, :] = 0.25
        W_delta[12:15, :] = 0.20

        cmcc_ref = apply_cmcc_harmonization_streaming(img, W_delta, mag="4X", row_step=512, out=None)
        cmcc_inplace = img.copy()
        apply_cmcc_harmonization_streaming(cmcc_inplace, W_delta, mag="4X", row_step=64, out=cmcc_inplace)
        cmcc_diff = int(np.max(np.abs(cmcc_ref.astype(np.int16) - cmcc_inplace.astype(np.int16))))
        self.assertEqual(cmcc_diff, 0, msg=f"BUG-WSI-01 CMCC in-place strip seam max_diff={cmcc_diff}/255 != 0")

        # Also verify Guard v2.1 in-place streaming with dust specks straddling strip boundary y=64
        tho_dust = np.full((192, 128, 3), [168, 170, 166], dtype=np.uint8)
        tho_dust[58:68, 50:60] = 35
        stained_purple = np.full((192, 128, 3), [240, 240, 240], dtype=np.uint8)
        stained_purple[56:70, 48:62] = [165, 35, 195]
        guard_ref = stained_purple.copy()
        _apply_guard_v21_streaming(tho_dust, guard_ref, max_dust_area=400, row_step=512, halo_out=32)
        guard_stream = stained_purple.copy()
        _apply_guard_v21_streaming(tho_dust, guard_stream, max_dust_area=400, row_step=64, halo_out=32)
        guard_diff = int(np.max(np.abs(guard_ref.astype(np.int16) - guard_stream.astype(np.int16))))
        self.assertEqual(guard_diff, 0, msg=f"BUG-WSI-01 Guard v2.1 in-place strip seam max_diff={guard_diff}/255 != 0")

        # --- BUG-WSI-02: 2.5x SR MUST scale Guard v2.1 max_dust_area by scale^2 (400 -> 2500 px) ---
        class _DustHallucinatingSR25x(nn.Module):
            scale = 2.5

            def __init__(self) -> None:
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h_out = int(round(x.shape[2] * 2.5))
                w_out = int(round(x.shape[3] * 2.5))
                up = nn.functional.interpolate(x, size=(h_out, w_out), mode="bilinear", align_corners=False)
                up01 = (up + 1.0) * 0.5
                is_dark = (up01.amax(dim=1, keepdim=True) < 0.35).float()
                # Turn dark dust into bright purple hallucination (RGB ~ [153, 38, 191], chroma ~ 153)
                out01 = torch.full_like(up01, 0.94)
                out01[:, 0:1] = out01[:, 0:1] * (1.0 - is_dark) + 0.60 * is_dark
                out01[:, 1:2] = out01[:, 1:2] * (1.0 - is_dark) + 0.15 * is_dark
                out01[:, 2:3] = out01[:, 2:3] * (1.0 - is_dark) + 0.75 * is_dark
                return out01 * 2.0 - 1.0

        img_4x_dust = np.full((128, 128, 3), [172, 174, 170], dtype=np.uint8)
        # 16x16 = 256 px dust speck at 4X (< 400 px) -> expands to 40x40 = 1600 px at 10X SR!
        img_4x_dust[56:72, 56:72] = 30
        sr_runner = WSIModelRunner.from_module(_DustHallucinatingSR25x().eval(), device="cpu", scale=2.5, amp=False)
        sr_out, sr_meta = stain_wsi_streaming(
            sr_runner,
            img_4x_dust,
            mag="4X",
            tile_in=128,
            overlap_in=0,
            fill_black_border=False,
            dust_lock=None,
            compute_trust=False,
        )
        self.assertEqual(sr_meta["dust_lock_area"], 2500)
        dust_roi = sr_out[140:180, 140:180].astype(np.int16)
        dust_chroma = int(np.max(np.max(dust_roi, axis=-1) - np.min(dust_roi, axis=-1)))
        self.assertLess(
            dust_chroma,
            30,
            msg=f"BUG-WSI-02 2.5x SR failed to lock 256px-4X (1600px-10X) dust: max chroma={dust_chroma}/255",
        )

        # --- BUG-WSI-03: Zero pre-allocated 2D w2d tile weight table & zero per-strip full-frame ext_u8_3 ---
        fast_runner = WSIModelRunner.from_module(_FastLinearPointwiseStainer().eval(), device="cpu", amp=False)
        with tempfile.TemporaryDirectory(prefix="test_wsi_bug03_") as tmp:
            root = Path(tmp)
            in_mm = np.memmap(str(root / "in.dat"), dtype=np.uint8, mode="w+", shape=(1024, 1024, 3))
            out_mm = np.memmap(str(root / "out.dat"), dtype=np.uint8, mode="w+", shape=(1024, 1024, 3))
            try:
                in_mm[:] = 160
                tracemalloc.start()
                try:
                    # 9x9 = 81 tiles of 256x256 -> pre-storing 2D w2d alone costs > 20.25 MiB!
                    _, meta_mem = stain_wsi_streaming(
                        fast_runner,
                        in_mm,
                        mag="4X",
                        tile_in=256,
                        overlap_in=160,
                        batch_size=1,
                        dust_lock=0,
                        fill_black_border=False,
                        max_ram_pixels=16_384,
                        row_step=256,
                        compute_trust=False,
                        out=out_mm,
                    )
                    _, peak_bytes = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertEqual(meta_mem["num_tiles"], 81)
                peak_mib = peak_bytes / (1024.0 * 1024.0)
                self.assertLess(peak_mib, 10.0, msg=f"BUG-WSI-03 tile weight RAM bloat: peak={peak_mib:.2f} MiB >= 10 MiB")
            finally:
                for mm in (in_mm, out_mm):
                    if getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()

        # --- BUG-WSI-04: Relative-path symlink bypass & workspace_root=None symlink rejection ---
        with tempfile.TemporaryDirectory(prefix="test_wsi_bug04_") as tmp:
            ws = Path(tmp)
            real_dir = ws / "real_dir"
            real_dir.mkdir()
            real_img = ws / "real.tif"
            inner_img = real_dir / "inner.tif"
            real_img.write_bytes(b"RIFF")
            inner_img.write_bytes(b"RIFF")
            sym_file = ws / "sym.tif"
            sym_dir = ws / "dir_sym"
            sym_file.symlink_to(real_img)
            sym_dir.symlink_to(real_dir)

            prev_cwd = os.getcwd()
            try:
                os.chdir(str(ws))
                # Relative file symlink with resolved workspace_root MUST be rejected
                with self.assertRaisesRegex(ValueError, "Symlink"):
                    _resolve_contained_path("sym.tif", workspace_root=ws.resolve(), reject_symlinks=True)
                # Relative directory symlink with resolved workspace_root MUST be rejected
                with self.assertRaisesRegex(ValueError, "Symlink"):
                    _resolve_contained_path("dir_sym/inner.tif", workspace_root=ws.resolve(), reject_symlinks=True)
                # workspace_root=None with reject_symlinks=True MUST still reject symlinks
                with self.assertRaisesRegex(ValueError, "Symlink"):
                    _resolve_contained_path("sym.tif", workspace_root=None, reject_symlinks=True)
                with self.assertRaisesRegex(ValueError, "Symlink"):
                    _resolve_contained_path(sym_file, workspace_root=None, reject_symlinks=True)
                # Legitimate relative regular file MUST succeed
                ok = _resolve_contained_path("real.tif", workspace_root=ws.resolve(), reject_symlinks=True)
                self.assertEqual(ok, real_img.resolve())
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
