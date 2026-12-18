"""Unit & end-to-end tests for optical test-time boosting & clinical trust map (tt_boost.py)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Tuple
import unittest

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.infer import _compute_isolated_dust_alpha  # noqa: E402
from tools.vs_methods.he_cut.networks import ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.tt_boost import (  # noqa: E402
    boosted_infer_fov,
    calibrate_patient_conformal_threshold,
    compute_bradford_linear_rgb_cat_3x3,
    compute_dct_clean_laplacian_1to1,
    compute_hybrid_hallucination_score,
    compute_optical_trust_bundle,
    compute_optical_trust_map,
    d4_invert_tensor,
    d4_transform_tensor,
    detect_eyepiece_field_stop_mask,
    detect_wsi_warp_border_mask,
    estimate_static_sensor_dust_map,
    linear_to_srgb_f32,
    main as tt_boost_main,
    normalize_source_tho_illumination,
    od_equivariant_tta_predict,
    resolve_target_luma,
    srgb_to_linear_f32,
)


def _make_vignetted_lamp_tho(
    h: int = 192,
    w: int = 224,
    *,
    lamp_rgb: Tuple[float, float, float] = (1.16, 1.00, 0.74),
    vig_strength: float = 0.24,
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic THÔ with quadratic vignette, lamp cast, central Mie tissue, and open glass."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    vig = (1.0 - float(vig_strength) * (0.5 * (xx * xx + yy * yy))).astype(np.float32)

    base = np.full((h, w, 3), 0.70, dtype=np.float32)
    base += rng.normal(0.0, 0.008, size=base.shape).astype(np.float32)
    tis_mask = (xx * xx + yy * yy) <= (0.42 ** 2)
    glass_mask = (xx * xx + yy * yy) >= (0.58 ** 2)

    # Unstained dry tissue Mie scattering texture (neutral gray attenuation + high-freq grains)
    mie = (0.45 + 0.08 * np.sin(xx * 42.0) * np.cos(yy * 42.0) + rng.normal(0.0, 0.04, size=(h, w))).astype(
        np.float32
    )
    base[tis_mask] = np.clip(mie[tis_mask, None], 0.22, 0.65)

    lamp = np.asarray(lamp_rgb, dtype=np.float32).reshape(1, 1, 3)
    img_01 = np.clip(base * vig[..., None] * lamp, 0.0, 1.0)
    img_u8 = np.clip(img_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return img_u8, tis_mask, glass_mask


class _DirectionalHallucinationModel(nn.Module):
    """Mock generator that injects a neon cobalt-blue hallucination ONLY on unrotated view 0."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = float(scale)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        ho, wo = int(round(h * self.scale)), int(round(w * self.scale))
        # Clean canonical H&E eosin stroma + purple nucleus patch in [-1, 1]
        out = torch.empty((b, 3, ho, wo), device=x.device, dtype=torch.float32)
        out[:, 0] = 0.28   # R ~ 0.64
        out[:, 1] = -0.16  # G ~ 0.42
        out[:, 2] = 0.24   # B ~ 0.62

        # Detect unrotated view 0 via a deterministic marker pixel placed at top-left corner
        is_view0 = (x[:, 0, 0, 0] > 0.85).view(b, 1, 1)
        cy, cx = ho // 2, wo // 2
        r = max(4, min(ho, wo) // 8)
        yy, xx = torch.meshgrid(
            torch.arange(ho, device=x.device), torch.arange(wo, device=x.device), indexing="ij"
        )
        spot = (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r).unsqueeze(0) & is_view0
        # Inject bright neon cobalt-blue hallucination [0.05, 0.10, 0.96] -> [-0.90, -0.80, +0.92]
        out[:, 0] = torch.where(spot, torch.full_like(out[:, 0], -0.90), out[:, 0])
        out[:, 1] = torch.where(spot, torch.full_like(out[:, 1], -0.80), out[:, 1])
        out[:, 2] = torch.where(spot, torch.full_like(out[:, 2], 0.92), out[:, 2])
        return out + 0.0 * self.dummy


class TestOpticalTTBoost(unittest.TestCase):
    """Tests for illumination pre-conditioning, Beer-Lambert OD TTA, and clinical trust map."""

    def test_normalize_source_tho_vignette_halogen_led_and_mie_contrast_preservation(self) -> None:
        # 1) Warm Halogen 3200K lamp + 24% Köhler vignetting
        hal_u8, tis_m, glass_m = _make_vignetted_lamp_tho(
            lamp_rgb=(1.18, 1.00, 0.72), vig_strength=0.24, seed=11
        )
        norm_hal, info_hal = normalize_source_tho_illumination(hal_u8, return_info=True)
        self.assertEqual(norm_hal.shape, hal_u8.shape)
        self.assertEqual(norm_hal.dtype, np.uint8)
        self.assertTrue(info_hal["valid_anchor"])
        self.assertGreater(info_hal["vignette_drop_pct"], 12.0)

        # Glass luminance flatness improved & aligned near target 0.69 * 255 = 176
        raw_g = hal_u8[glass_m].astype(np.float32) / 255.0
        nrm_g = norm_hal[glass_m].astype(np.float32) / 255.0
        raw_glum = 0.299 * raw_g[:, 0] + 0.587 * raw_g[:, 1] + 0.114 * raw_g[:, 2]
        nrm_glum = 0.299 * nrm_g[:, 0] + 0.587 * nrm_g[:, 1] + 0.114 * nrm_g[:, 2]
        self.assertLess(float(nrm_glum.std()), float(raw_glum.std()) * 0.45)
        self.assertAlmostEqual(float(nrm_glum.mean()), 0.69, delta=0.04)

        # Halogen yellow tint (R - B on glass) strongly neutralized
        raw_rb = abs(float(raw_g[:, 0].mean() - raw_g[:, 2].mean()))
        nrm_rb = abs(float(nrm_g[:, 0].mean() - nrm_g[:, 2].mean()))
        self.assertLess(nrm_rb, raw_rb * 0.25)

        # Tissue Mie contrast (relative std/mean on luminance) preserved within 5%
        raw_t = hal_u8[tis_m].astype(np.float32) / 255.0
        nrm_t = norm_hal[tis_m].astype(np.float32) / 255.0
        raw_tlum = 0.299 * raw_t[:, 0] + 0.587 * raw_t[:, 1] + 0.114 * raw_t[:, 2]
        nrm_tlum = 0.299 * nrm_t[:, 0] + 0.587 * nrm_t[:, 1] + 0.114 * nrm_t[:, 2]
        raw_cv = float(raw_tlum.std() / max(float(raw_tlum.mean()), 1e-6))
        nrm_cv = float(nrm_tlum.std() / max(float(nrm_tlum.mean()), 1e-6))
        self.assertAlmostEqual(nrm_cv, raw_cv, delta=raw_cv * 0.08)

        # 2) Cool Blue LED lamp cast neutralized
        led_u8, _, led_glass = _make_vignetted_lamp_tho(
            lamp_rgb=(0.80, 0.98, 1.22), vig_strength=0.18, seed=19
        )
        norm_led, info_led = normalize_source_tho_illumination(led_u8, return_info=True)
        self.assertTrue(info_led["valid_anchor"])
        raw_lg = led_u8[led_glass].astype(np.float32) / 255.0
        nrm_lg = norm_led[led_glass].astype(np.float32) / 255.0
        self.assertLess(
            abs(float(nrm_lg[:, 2].mean() - nrm_lg[:, 0].mean())),
            abs(float(raw_lg[:, 2].mean() - raw_lg[:, 0].mean())) * 0.25,
        )

        # 3) 100% dense dark tissue (no glass anchor) falls back cleanly to identity
        dense_u8 = np.random.default_rng(3).integers(60, 120, size=(128, 128, 3), dtype=np.uint8)
        norm_dense, info_dense = normalize_source_tho_illumination(dense_u8, return_info=True)
        self.assertFalse(info_dense["valid_anchor"])
        self.assertTrue(np.array_equal(norm_dense, dense_u8))

    def test_od_equivariant_tta_d4_symmetry_outlier_rejection_and_sr_shapes(self) -> None:
        torch.manual_seed(17)
        # 1) Exact bit-for-bit D4 group inversion on rectangular tensor (37x53)
        rect = torch.randn(2, 3, 37, 53)
        for idx in range(8):
            inv = d4_invert_tensor(d4_transform_tensor(rect, idx), idx)
            self.assertEqual(float((inv - rect).abs().max().item()), 0.0)

        # 2) Directional cobalt-blue hallucination rejection (views=4 C4)
        mock_net = _DirectionalHallucinationModel(scale=1.0)
        tile = torch.zeros(1, 3, 64, 64)
        tile[0, 0, 0, 0] = 1.0  # triggers hallucination on view 0 only

        pred_1x = od_equivariant_tta_predict(mock_net, tile, views=1)
        pred_rgb, _ = od_equivariant_tta_predict(mock_net, tile, views=4, mode="rgb_mean", return_stats=True)
        pred_od, stats_od = od_equivariant_tta_predict(
            mock_net, tile, views=4, mode="od_trim50_coh", coh_sigma=4.0, sharpness_weight=0.35, return_stats=True
        )
        pred_med = od_equivariant_tta_predict(mock_net, tile, views=4, mode="od_medoid_coh", coh_sigma=6.0)

        # Target clean H&E color at center is [0.28, -0.16, 0.24]
        clean_ref = torch.tensor([0.28, -0.16, 0.24]).view(1, 3, 1, 1)
        err_1x = float((pred_1x[:, :, 30:34, 30:34] - clean_ref).abs().mean().item())
        err_rgb = float((pred_rgb[:, :, 30:34, 30:34] - clean_ref).abs().mean().item())
        err_od = float((pred_od[:, :, 30:34, 30:34] - clean_ref).abs().mean().item())
        err_med = float((pred_med[:, :, 30:34, 30:34] - clean_ref).abs().mean().item())
        self.assertGreater(err_1x, 0.60)
        self.assertGreater(err_rgb, 0.12)
        self.assertLess(err_od, err_1x * 0.05)    # >= 95% hallucination rejected!
        self.assertLess(err_med, err_1x * 0.10)

        # Free epistemic uncertainty maps spike sharply at the hallucinated spot vs clean corner
        u_spot = float(stats_od["u_max_od"][0, 0, 32, 32].item())
        u_clean = float(stats_od["u_max_od"][0, 0, 4, 4].item())
        off_spot = float(stats_od["u_off_cone"][0, 0, 32, 32].item())
        self.assertGreater(u_spot, 0.30)
        self.assertLess(u_clean, 1e-4)
        self.assertGreater(off_spot, 0.15)

        # 3) Real ResnetGenerator + non-multiple-of-4 size + 2.5x SR scale + 3D single-tile input
        gen = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()
        odd_tile = torch.randn(3, 66, 70).clamp(-1.0, 1.0)
        out_8 = od_equivariant_tta_predict(gen, odd_tile, views=8, mode="od_trim50_coh")
        self.assertEqual(tuple(out_8.shape), (3, 66, 70))
        self.assertGreaterEqual(float(out_8.min().item()), -1.0)
        self.assertLessEqual(float(out_8.max().item()), 1.0)

        sr_mock = _DirectionalHallucinationModel(scale=2.5)
        sr_out = od_equivariant_tta_predict(sr_mock, torch.zeros(1, 3, 64, 68), views=4, scale=2.5)
        self.assertEqual(tuple(sr_out.shape), (1, 3, 160, 170))

    def test_compute_optical_trust_map_focus_fold_dust_tta_and_json_contract(self) -> None:
        h, w = 224, 256
        rng = np.random.default_rng(29)
        # Gray glass background
        tho = np.full((h, w, 3), [178, 180, 178], dtype=np.float32) + rng.normal(0.0, 2.0, (h, w, 3)).astype(np.float32)
        he = np.full((h, w, 3), [180, 182, 180], dtype=np.float32) + rng.normal(0.0, 2.0, (h, w, 3)).astype(np.float32)

        # Region 1 (top-right): sharp well-focused tissue
        yy, xx = np.ogrid[:h, :w]
        sharp_box = (yy >= 24) & (yy < 112) & (xx >= 110) & (xx < 236)
        tex = (128.0 + 36.0 * np.sin(xx * 0.9) * np.cos(yy * 0.9)).astype(np.float32)
        tho[sharp_box] = np.broadcast_to(tex[..., None], (h, w, 3))[sharp_box]
        he[sharp_box] = np.array([196.0, 128.0, 172.0], dtype=np.float32)
        nuc_grid = sharp_box & (((yy % 12) < 4) & ((xx % 12) < 4))
        he[nuc_grid] = np.array([72.0, 56.0, 130.0], dtype=np.float32)

        # Region 2 (bottom-right): thick dark tissue fold (lum ~ 0.12)
        fold_box = (yy >= 130) & (yy < 196) & (xx >= 130) & (xx < 220)
        tho[fold_box] = np.array([28.0, 30.0, 29.0], dtype=np.float32)
        he[fold_box] = np.array([24.0, 18.0, 35.0], dtype=np.float32)

        # Region 3 (left open glass): isolated r=5px micro-dust speck
        dust = ((yy - 110) ** 2 + (xx - 48) ** 2) <= 25
        tho[dust] = np.array([32.0, 33.0, 32.0], dtype=np.float32)

        # Region 4 (top-left corner): 3x3 warped black WSI border triangle
        wsi_tri = (yy + xx) < 44
        tho[wsi_tri] = 0.0
        he[wsi_tri] = 0.0

        tho_u8 = np.clip(tho, 0.0, 255.0).astype(np.uint8)
        he_u8 = np.clip(he, 0.0, 255.0).astype(np.uint8)

        # Inject a TTA disagreement hotspot on right edge of sharp box
        tta_var = np.full((h, w), 0.0004, dtype=np.float32)
        tta_hot = (yy >= 40) & (yy < 76) & (xx >= 196) & (xx < 230)
        tta_var[tta_hot] = 0.25  # u_od = 0.50

        trust_map, summary = compute_optical_trust_map(tho_u8, he_u8, tta_var=tta_var, mag="10X")
        bundle = compute_optical_trust_bundle(tho_u8, he_u8, tta_var=tta_var, mag="10X")

        # Strict JSON serialization contract
        encoded = json.dumps(summary)
        decoded = json.loads(encoded)
        for key in ("focus_quality", "fold_saturation_mask", "dust_scratch_bubble_mask", "epistemic_tta_disagreement"):
            self.assertIn(key, decoded)

        self.assertEqual(trust_map.shape, (h, w))
        self.assertEqual(trust_map.dtype, np.float32)
        self.assertGreaterEqual(float(trust_map.min()), 0.0)
        self.assertLessEqual(float(trust_map.max()), 1.0)

        # Clinical region separation checks
        self.assertTrue(summary["fold_saturation_mask"]["detected"])
        self.assertTrue(summary["dust_scratch_bubble_mask"]["detected"])
        self.assertTrue(summary["epistemic_tta_disagreement"]["provided"])
        self.assertGreater(float(bundle.fold_saturation_mask[fold_box].mean()), 0.65)
        self.assertGreater(float(bundle.dust_scratch_bubble_mask[dust].mean()), 0.80)
        self.assertEqual(float(bundle.dust_scratch_bubble_mask[sharp_box].mean()), 0.0)
        self.assertEqual(float(trust_map[wsi_tri].max()), 0.0)

        clean_sharp = sharp_box & (~tta_hot)
        t_clean = float(trust_map[clean_sharp].mean())
        t_fold = float(trust_map[fold_box].mean())
        t_dust = float(trust_map[dust].mean())
        t_hot = float(trust_map[tta_hot].mean())
        self.assertGreater(t_clean, 0.70)
        self.assertLess(t_fold, t_clean * 0.45)
        self.assertLess(t_dust, t_clean * 0.45)
        self.assertLess(t_hot, t_clean * 0.50)

        # Fractional 2.5x SR output shape compatibility (exact 3x3 warp alignment)
        he_sr = cv2.resize(he_u8, (int(w * 2.5), int(h * 2.5)), interpolation=cv2.INTER_CUBIC)
        tmap_sr, sum_sr = compute_optical_trust_map(tho_u8, he_sr, tta_var=None, mag="10X")
        self.assertEqual(tmap_sr.shape, (int(h * 2.5), int(w * 2.5)))
        self.assertEqual(sum_sr["shape_out_hw"], [int(h * 2.5), int(w * 2.5)])

    def test_boosted_infer_fov_streaming_memmap_and_cli_e2e(self) -> None:
        torch.manual_seed(31)
        gen = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()
        img_u8, _, _ = _make_vignetted_lamp_tho(h=96, w=112, vig_strength=0.18, seed=5)
        # Add top-left black border triangle to verify WSI pre-fill + restore
        yy, xx = np.ogrid[:96, :112]
        tri = (yy + xx) < 28
        img_u8[tri] = 0
        b_core, _ = detect_wsi_warp_border_mask(img_u8.astype(np.float32) / 255.0)
        self.assertTrue(bool(b_core.any()))

        # Force disk-backed memmap accumulation via tiny max_ram_pixels
        out_u8, meta = boosted_infer_fov(
            gen,
            img_u8,
            mag="10X",
            tile_in=64,
            overlap_in=16,
            views=4,
            tta_mode="od_trim50_coh",
            normalize_illum=True,
            guard_wsi_borders=True,
            max_ram_pixels=1000,
            device="cpu",
            amp=False,
            compute_trust=True,
        )
        self.assertEqual(out_u8.shape, img_u8.shape)
        self.assertEqual(out_u8.dtype, np.uint8)
        self.assertEqual(int(out_u8[tri].max()), 0)  # black WSI border cleanly restored
        self.assertIn("trust_summary", meta)
        self.assertEqual(meta["trust_map"].shape, (96, 112))

        # CLI end-to-end check
        with tempfile.TemporaryDirectory(prefix="test_tt_boost_cli_") as tmp:
            root = Path(tmp)
            ckpt = root / "g_ema.pth"
            torch.save({"G_ema": gen.state_dict(), "args": {"ngf": 16, "n_blocks": 2, "antialias": 1}}, ckpt)
            inp_png = root / "sample.png"
            Image.fromarray(img_u8).save(inp_png)
            out_dir = root / "out"
            tt_boost_main(
                [
                    "--ckpt", str(ckpt),
                    "--input", str(inp_png),
                    "--out", str(out_dir),
                    "--mag", "10X",
                    "--views", "2",
                    "--tile", "64",
                    "--overlap", "16",
                    "--device", "cpu",
                ]
            )
            self.assertTrue((out_dir / "sample_boosted.png").is_file())
            self.assertTrue((out_dir / "sample_trust.png").is_file())
            self.assertTrue((out_dir / "sample_trust.json").is_file())
            loaded_json = json.loads((out_dir / "sample_trust.json").read_text(encoding="utf-8"))
            self.assertIn("trust_grade", loaded_json)

    def test_opus1_sr25x_zero_subpixel_shift_and_i0_anchored_trust_and_memmap_norm(self) -> None:
        # 1) OPUS-HIGH-04 Part A: 162x162 (h_in % 4 == 2) -> 405x405 @ 2.5x has 0.00 px centroid shift
        class _IdentityBicubic25x(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.interpolate(
                    x, scale_factor=2.5, mode="bicubic", align_corners=False
                ).clamp(-1.0, 1.0)

        h_in, w_in = 162, 162
        yy, xx = torch.meshgrid(
            torch.arange(h_in, dtype=torch.float32), torch.arange(w_in, dtype=torch.float32), indexing="ij"
        )
        cy_in, cx_in = (h_in - 1) * 0.5, (w_in - 1) * 0.5
        blob = torch.exp(-((yy - cy_in) ** 2 + (xx - cx_in) ** 2) / (2.0 * 6.0 ** 2))
        tile = (blob.view(1, 1, h_in, w_in).repeat(1, 3, 1, 1) * 2.0 - 1.0).clamp(-1.0, 1.0)
        net = _IdentityBicubic25x()
        expected_c = (405 - 1) * 0.5  # 202.000 px
        for n_views in (1, 4):
            out = od_equivariant_tta_predict(net, tile, views=n_views, scale=2.5, mode="rgb_mean")
            self.assertEqual(tuple(out.shape), (1, 3, 405, 405))
            w_map = ((out[0, 0] + 1.0) * 0.5).clamp_min(0.0)
            oy, ox = torch.meshgrid(
                torch.arange(405, dtype=torch.float32), torch.arange(405, dtype=torch.float32), indexing="ij"
            )
            cy_out = float((w_map * oy).sum().item() / w_map.sum().item())
            cx_out = float((w_map * ox).sum().item() / w_map.sum().item())
            self.assertLess(abs(cy_out - expected_c), 0.05)
            self.assertLess(abs(cx_out - expected_c), 0.05)

        # 2) OPUS-HIGH-04 Part B: Clean vignetted gray CTU_P glass (lum=0.55) has ~0.000 off_cone_mean_od
        clean_gray = np.full((128, 128, 3), int(round(0.55 * 255)), dtype=np.uint8)
        bundle = compute_optical_trust_bundle(clean_gray, clean_gray, tta_var=None, mag="4X")
        self.assertLess(float(bundle.summary["epistemic_tta_disagreement"]["off_cone_mean_od"]), 0.01)
        self.assertFalse(bool(bundle.summary["fold_saturation_mask"]["detected"]))

        # 3) OPUS-HIGH-04 Part C: Streaming memmap `out=` in normalize_source_tho_illumination is bit-exact
        hal_u8, _, _ = _make_vignetted_lamp_tho(h=160, w=192, vig_strength=0.22, seed=41)
        ref_out = normalize_source_tho_illumination(hal_u8)
        with tempfile.TemporaryDirectory(prefix="test_tt_mmap_") as tmp:
            mm = np.memmap(str(Path(tmp) / "norm.dat"), dtype=np.uint8, mode="w+", shape=hal_u8.shape)
            got_out = normalize_source_tho_illumination(hal_u8, out=mm)
            self.assertIs(got_out, mm)
            self.assertTrue(np.array_equal(np.asarray(mm), ref_out))

    def test_wave51_self_calibration_v2_dry_mie_wb_sensor_dust_halluc_and_conformal(self) -> None:
        # 1) Magnification-matched target_luma: 4X/SR -> 0.62, 10X -> 0.72
        self.assertAlmostEqual(resolve_target_luma("4X"), 0.62, places=4)
        self.assertAlmostEqual(resolve_target_luma("SR_2.5X"), 0.62, places=4)
        self.assertAlmostEqual(resolve_target_luma("10X"), 0.72, places=4)
        self.assertAlmostEqual(resolve_target_luma(None), 0.69, places=4)

        hal_u8, _, glass_m = _make_vignetted_lamp_tho(h=160, w=192, vig_strength=0.18, seed=61)
        out_4x, info_4x = normalize_source_tho_illumination(hal_u8, mag="4X", return_info=True)
        out_10x, info_10x = normalize_source_tho_illumination(hal_u8, mag="10X", return_info=True)
        self.assertAlmostEqual(info_4x["target_luma"], 0.62, places=4)
        self.assertAlmostEqual(info_10x["target_luma"], 0.72, places=4)
        lum_4x = float((out_4x[glass_m].astype(np.float32) / 255.0).mean())
        lum_10x = float((out_10x[glass_m].astype(np.float32) / 255.0).mean())
        self.assertLess(lum_4x, lum_10x - 0.06)

        # 2) Rank-1 Dry-Tissue Achromatic Mie Ray WB at glass_frac == 0.0% under Halogen 3200K lamp
        rng = np.random.default_rng(73)
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 160), np.linspace(-1.0, 1.0, 160), indexing="ij")
        mie = np.clip(0.32 + 0.08 * np.sin(xx * 25.0) * np.cos(yy * 25.0) + rng.normal(0.0, 0.045, (160, 160)), 0.14, 0.44)
        lamp = np.array([1.22, 1.00, 0.70], dtype=np.float32).reshape(1, 1, 3)
        dense_hal = np.clip(mie[..., None] * lamp * 255.0, 0.0, 255.0).astype(np.uint8)
        corr_dense, info_d = normalize_source_tho_illumination(dense_hal, mag="10X", return_info=True)
        self.assertFalse(info_d["valid_anchor"])
        self.assertEqual(info_d["wb_fallback_mode"], "rank1_dry_mie_wb")
        raw_rb = abs(float(dense_hal[..., 0].mean() - dense_hal[..., 2].mean()))
        cor_rb = abs(float(corr_dense[..., 0].mean() - corr_dense[..., 2].mean()))
        self.assertLess(cor_rb, raw_rb * 0.25)

        # 3) Stationary CMOS sensor dust isolation across M=7 shifting 100%-dense tissue FOVs
        frames = []
        gy, gx = np.ogrid[:96, :96]
        sensor_spot = ((gy - 44) ** 2 + (gx - 52) ** 2) <= 9
        for k in range(7):
            # Random moving dense tissue texture across each FOV
            bg = np.clip(0.48 + 0.06 * np.sin((gx + k * 19) * 0.35) * np.cos((gy + k * 13) * 0.35), 0.22, 0.70)
            frm = np.stack([bg, bg, bg], axis=-1).astype(np.float32)
            frm[sensor_spot] *= 0.45  # stationary semi-opaque CMOS dust donut on top of tissue!
            frames.append(np.clip(frm * 255.0, 0.0, 255.0).astype(np.uint8))
        d_trans, dust_mask = estimate_static_sensor_dust_map(frames)
        self.assertTrue(bool(dust_mask[44, 52]))
        self.assertLess(float(d_trans[44, 52]), 0.65)
        self.assertGreater(float(d_trans[~sensor_spot].mean()), 0.98)

        # 4) Zero-GT Hybrid Hallucination Score S_halluc(x, y)
        tho_clean = np.full((128, 128, 3), 178, dtype=np.uint8)
        tho_clean[20:108, 20:108] = 128
        he_clean = np.full((128, 128, 3), 180, dtype=np.uint8)
        he_clean[20:108, 20:108] = np.array([196, 128, 172], dtype=np.uint8)
        he_hal = he_clean.copy()
        he_hal[54:74, 54:74] = np.array([15, 25, 245], dtype=np.uint8)  # neon cobalt hallucination
        u_max = np.zeros((128, 128), dtype=np.float32)
        u_max[54:74, 54:74] = 0.60
        s_clean, sum_clean = compute_hybrid_hallucination_score(tho_clean, he_clean, u_max_od=None, mag="10X")
        s_hal, sum_hal = compute_hybrid_hallucination_score(tho_clean, he_hal, u_max_od=u_max, mag="10X")
        self.assertGreater(float(s_hal[54:74, 54:74].mean()), float(s_clean[54:74, 54:74].mean()) * 5.0)
        self.assertGreater(sum_hal["s_halluc_p95"], sum_clean["s_halluc_p95"])

        # 5) Patient-Clustered Conformal Risk Control (C=5 val patients, alpha_cluster=0.20)
        p_scores = [[0.05, 0.08, 0.12, 0.55, 0.72] for _ in range(5)]
        p_errors = [[0.0, 0.0, 0.0, 1.0, 1.0] for _ in range(5)]
        crc = calibrate_patient_conformal_threshold(p_scores, p_errors, alpha_cluster=0.20)
        self.assertTrue(crc["feasible"])
        self.assertEqual(crc["c_patients"], 5)
        self.assertLessEqual(crc["finite_sample_upper_risk"], 0.20)
        self.assertEqual(crc["empirical_cluster_risk"], 0.0)
        self.assertGreaterEqual(crc["tau_hat"], 0.12)
        self.assertLess(crc["tau_hat"], 0.55)

    def test_blind01_halogen_2400k_guard_v21_dust_lock_and_trust_recall_e2e(self) -> None:
        """Red->Green E2E proof for BLIND-01: Guard v2.1 & trust map use work_01 under 2400K Halogen."""
        h, w = 224, 224
        rng = np.random.default_rng(101)
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
        vig = (1.0 - 0.16 * (0.5 * (xx * xx + yy * yy))).astype(np.float32)

        # Physical linear-radiance camera formation: brightfield glass + tissue + isolated r=5px micro-dust
        t_lin = np.full((h, w, 3), 0.72, dtype=np.float32) + rng.normal(0.0, 0.004, (h, w, 3)).astype(np.float32)
        tis = ((yy - 0.15) ** 2 + (xx - 0.15) ** 2) <= (0.36 ** 2)
        mie = (0.28 + 0.10 * np.sin(xx * 48.0) * np.cos(yy * 48.0)).astype(np.float32)
        t_lin[tis] = np.clip(mie[tis, None], 0.06, 0.55)

        gy, gx = np.ogrid[:h, :w]
        dust = ((gy - 46) ** 2 + (gx - 48) ** 2) <= 25
        t_lin[dust] = 0.035

        # True 2400K Planck tungsten-halogen radiance (glass sRGB chroma ~ 0.48 >> 0.08 Guard v2.1 gate)
        lamp_lin = np.array([1.00, 0.52, 0.16], dtype=np.float32).reshape(1, 1, 3)
        raw_01 = linear_to_srgb_f32(np.clip(t_lin * vig[..., None] * lamp_lin, 0.0, 1.0))
        raw_u8 = np.clip(raw_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        # RED baseline: running Guard v2.1 directly on un-normalized raw 2400K Halogen has 0.0% dust recall
        raw_alpha = _compute_isolated_dust_alpha(
            raw_01, max_dust_area=2500, min_glass_surround=0.85, feather_px=2, enable_scratch=True, enable_bubble=True
        )
        self.assertEqual(float(raw_alpha[dust].max()), 0.0)

        # Mock generator that attempts to stain dark dust specks bright purple & add far-glass lavender haze
        class _PurpleDustHallucinator(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x01 = (x + 1.0) * 0.5
                lum = 0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3]
                is_dark = (lum < 0.52).float()
                # Lavender-tinted glass [0.76, 0.67, 0.78] vs bright purple hallucinated specks [0.68, 0.14, 0.80]
                glass_col = torch.tensor([0.76, 0.67, 0.78], device=x.device).view(1, 3, 1, 1)
                purp_col = torch.tensor([0.68, 0.14, 0.80], device=x.device).view(1, 3, 1, 1)
                out01 = is_dark * purp_col + (1.0 - is_dark) * glass_col
                return out01 * 2.0 - 1.0 + 0.0 * self.dummy

        out_u8, meta = boosted_infer_fov(
            _PurpleDustHallucinator(),
            raw_u8,
            mag="10X",
            tile_in=224,
            overlap_in=0,
            views=1,
            normalize_illum=True,
            guard_wsi_borders=True,
            dust_lock=2500,
            device="cpu",
            amp=False,
            compute_trust=True,
        )
        # GREEN: Bradford linear CAT neutralized 2400K Halogen, Guard v2.1 got work_01 -> 100% dust lock + dehaze!
        self.assertEqual(meta["illumination"]["wb_adaptation_mode"], "bradford_linear_cat")
        out_01 = out_u8.astype(np.float32) / 255.0
        dust_chroma = float((out_01[dust].max(axis=1) - out_01[dust].min(axis=1)).mean())
        self.assertLess(dust_chroma, 0.06)

        # Far exterior glass lavender haze neutralized by Guard v2.1 Branch (D) beyond 10X R_margin=64px
        far_glass = (gy >= 195) & (gy < 220) & (gx >= 5) & (gx < 30)
        glass_chroma = float((out_01[far_glass].max(axis=1) - out_01[far_glass].min(axis=1)).mean())
        self.assertLess(glass_chroma, 0.03)

        # Clinical trust map detected the micro-dust speck (using work_01) & preserved 1:1 raw focus
        tsum = meta["trust_summary"]
        self.assertTrue(tsum["dust_scratch_bubble_mask"]["detected"])
        self.assertLess(float(meta["trust_map"][dust].mean()), 0.35)
        self.assertGreater(float(tsum["focus_quality"]["tissue_lap_var_1to1"]), 10.0)

    def test_blind02_08_bradford_linear_cat_undervolted_halogen_and_0pct_glass(self) -> None:
        """Red->Green proof for BLIND-02/08: IEC EOTF + Bradford 3x3 CAT defeats 2200K Halogen clipping."""
        # 1) Exact IEC 61966-2-1 sRGB <-> linear round-trip + Bradford luminance neutrality
        grid = np.linspace(0.0, 1.0, 257, dtype=np.float32)
        rt = linear_to_srgb_f32(srgb_to_linear_f32(grid))
        self.assertLess(float(np.max(np.abs(rt - grid))), 1e-5)

        src_lin = np.array([0.64, 0.29, 0.055], dtype=np.float64)
        cat = compute_bradford_linear_rgb_cat_3x3(src_lin, (1.0, 1.0, 1.0))
        self.assertEqual(cat.shape, (3, 3))
        mapped = cat.astype(np.float64) @ src_lin
        y_src = 0.2126729 * src_lin[0] + 0.7151522 * src_lin[1] + 0.0721750 * src_lin[2]
        y_map = 0.2126729 * mapped[0] + 0.7151522 * mapped[1] + 0.0721750 * mapped[2]
        self.assertAlmostEqual(y_map, y_src, delta=1e-4)
        self.assertLess(float(mapped.max() - mapped.min()), 1e-3)
        with self.assertRaises(ValueError):
            compute_bradford_linear_rgb_cat_3x3(np.array([np.nan, 0.5, 0.2]))

        # 2) Under-volted 2200K Halogen with glass anchor: legacy sRGB WB clips at 1.38 vs Bradford CAT clean
        hal2200_u8, tis_m, glass_m = _make_vignetted_lamp_tho(
            h=192, w=224, lamp_rgb=(1.10, 0.72, 0.30), vig_strength=0.22, seed=202
        )
        raw_g = hal2200_u8[glass_m].astype(np.float32) / 255.0
        raw_chroma = float((raw_g.max(axis=1) - raw_g.min(axis=1)).mean())
        self.assertGreater(raw_chroma, 0.35)

        # RED (legacy clipped diagonal sRGB WB): fails to neutralize warm 2200K Halogen
        leg_u8, leg_info = normalize_source_tho_illumination(
            hal2200_u8, mag="10X", use_bradford_halogen_cat=False, return_info=True
        )
        leg_g = leg_u8[glass_m].astype(np.float32) / 255.0
        leg_chroma = float((leg_g.max(axis=1) - leg_g.min(axis=1)).mean())
        self.assertEqual(leg_info["wb_adaptation_mode"], "srgb_diag_wb")
        self.assertGreater(leg_chroma, 0.14)

        # GREEN (Bradford linear-RGB 3x3 CAT): glass chroma < 0.025, luma ~ 0.72, Mie contrast preserved
        cat_u8, cat_info = normalize_source_tho_illumination(
            hal2200_u8, mag="10X", use_bradford_halogen_cat=True, return_info=True
        )
        cat_g = cat_u8[glass_m].astype(np.float32) / 255.0
        cat_chroma = float((cat_g.max(axis=1) - cat_g.min(axis=1)).mean())
        cat_glum = 0.299 * cat_g[:, 0] + 0.587 * cat_g[:, 1] + 0.114 * cat_g[:, 2]
        self.assertEqual(cat_info["wb_adaptation_mode"], "bradford_linear_cat")
        self.assertIsNotNone(cat_info["bradford_cat_3x3"])
        self.assertLess(cat_chroma, 0.025)
        self.assertAlmostEqual(float(cat_glum.mean()), 0.72, delta=0.04)

        raw_t = hal2200_u8[tis_m].astype(np.float32) / 255.0
        cat_t = cat_u8[tis_m].astype(np.float32) / 255.0
        raw_tl = 0.299 * raw_t[:, 0] + 0.587 * raw_t[:, 1] + 0.114 * raw_t[:, 2]
        cat_tl = 0.299 * cat_t[:, 0] + 0.587 * cat_t[:, 1] + 0.114 * cat_t[:, 2]
        raw_cv = float(raw_tl.std() / max(float(raw_tl.mean()), 1e-6))
        cat_cv = float(cat_tl.std() / max(float(cat_tl.mean()), 1e-6))
        self.assertAlmostEqual(cat_cv, raw_cv, delta=raw_cv * 0.10)

        # 3) 0%-glass dense tissue under 2200K Halogen uses Rank-1 Dry-Mie + Bradford CAT; neutral stays bit-exact
        rng = np.random.default_rng(203)
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 160), np.linspace(-1.0, 1.0, 160), indexing="ij")
        mie = np.clip(0.36 + 0.08 * np.sin(xx * 26.0) * np.cos(yy * 26.0) + rng.normal(0.0, 0.04, (160, 160)), 0.14, 0.52)
        dense_2200 = np.clip(
            mie[..., None] * np.array([1.18, 0.74, 0.30], dtype=np.float32).reshape(1, 1, 3) * 255.0, 0.0, 255.0
        ).astype(np.uint8)
        corr_d, info_d = normalize_source_tho_illumination(dense_2200, mag="10X", return_info=True)
        self.assertFalse(info_d["valid_anchor"])
        self.assertEqual(info_d["wb_fallback_mode"], "rank1_dry_mie_wb")
        self.assertEqual(info_d["wb_adaptation_mode"], "bradford_linear_cat")
        raw_rb = abs(float(dense_2200[..., 0].mean() - dense_2200[..., 2].mean()))
        cor_rb = abs(float(corr_d[..., 0].mean() - corr_d[..., 2].mean()))
        self.assertLess(cor_rb, raw_rb * 0.15)

        neutral_dense = rng.integers(64, 124, size=(128, 128, 3), dtype=np.uint8)
        out_neut, info_neut = normalize_source_tho_illumination(neutral_dense, return_info=True)
        self.assertEqual(info_neut["wb_adaptation_mode"], "identity")
        self.assertTrue(np.array_equal(out_neut, neutral_dense))

    def test_blind05_smartphone_eyepiece_field_stop_elevated_pedestal_and_boosted_infer_e2e(self) -> None:
        """Red->Green proof for BLIND-05: elevated-pedestal circular eyepiece mask & zero purple border."""
        h, w = 256, 256
        cx_t, cy_t, r_t = 128.0, 128.0, 104.0
        rng = np.random.default_rng(505)
        yy, xx = np.ogrid[:h, :w]
        dist = np.hypot(xx.astype(np.float32) - cx_t, yy.astype(np.float32) - cy_t)

        # Smartphone ISP elevated dark floor RGB=[0.065, 0.058, 0.072] (> 0.03 WSI black_thresh!)
        img_01 = np.empty((h, w, 3), dtype=np.float32)
        img_01[..., 0] = 0.065
        img_01[..., 1] = 0.058
        img_01[..., 2] = 0.072
        img_01 += rng.normal(0.0, 0.003, (h, w, 3)).astype(np.float32)

        inside = dist < r_t
        img_01[inside] = 0.72 + rng.normal(0.0, 0.006, (int(inside.sum()), 3)).astype(np.float32)
        # Central tissue disk inside the eyepiece circle
        tis_disk = dist < 44.0
        tex = (0.42 + 0.09 * np.sin(xx * 0.45) * np.cos(yy * 0.45)).astype(np.float32)
        img_01[tis_disk] = np.broadcast_to(tex[..., None], (h, w, 3))[tis_disk]
        img_01 = np.clip(img_01, 0.0, 1.0)
        img_u8 = np.clip(img_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        # RED baseline: detect_wsi_warp_border_mask (black_thresh=0.03) misses 100% of ISP-elevated border
        wsi_core, _ = detect_wsi_warp_border_mask(img_01)
        self.assertEqual(int(wsi_core.sum()), 0)

        # GREEN: detect_eyepiece_field_stop_mask catches elevated circle + estimates MPP from FN=20mm @ 10X
        fs_mask, fs_info = detect_eyepiece_field_stop_mask(
            img_01, obj_mag=10.0, eyepiece_fn_mm=20.0, pedestal_max_luma=0.16, rim_safety_px=14
        )
        self.assertTrue(fs_info["is_eyepiece_circle"])
        self.assertIsNotNone(fs_info["circle_cx_cy_r"])
        cx_est, cy_est, r_est = fs_info["circle_cx_cy_r"]
        self.assertLess(abs(cx_est - cx_t), 3.0)
        self.assertLess(abs(cy_est - cy_t), 3.0)
        self.assertLess(abs(r_est - r_t), 3.5)
        expected_mpp = (1000.0 * 20.0) / (10.0 * (2.0 * r_t))
        self.assertLess(abs(float(fs_info["estimated_mpp_from_fn"]) - expected_mpp) / expected_mpp, 0.035)
        self.assertGreaterEqual(float(fs_info["circle_iou"]), 0.85)
        self.assertTrue(bool(fs_mask[dist >= r_t + 4.0].all()))
        self.assertFalse(bool(fs_mask[dist <= r_t - 24.0].any()))

        # Negative control: rectangular FOV with single WSI black triangle must NOT trigger circular eyepiece
        rect_01 = np.full((h, w, 3), 0.72, dtype=np.float32)
        rect_01[(yy + xx) < 48] = 0.0
        rect_mask, rect_info = detect_eyepiece_field_stop_mask(rect_01)
        self.assertFalse(rect_info["is_eyepiece_circle"])
        self.assertEqual(int(rect_mask.sum()), 0)

        # BUG-BLIND-02 regression: dense biopsy (lum ~ 0.20) filling center 30..70% with elevated ISP pedestal 0.065
        dense_eye = img_01.copy()
        center_tis = dist < 82.0
        dense_eye[center_tis] = np.clip(
            0.20 + 0.03 * np.sin(xx * 0.5) * np.cos(yy * 0.5), 0.14, 0.28
        ).astype(np.float32)[..., None].repeat(3, axis=2)[center_tis]
        d_mask, d_info = detect_eyepiece_field_stop_mask(dense_eye, obj_mag=10.0, eyepiece_fn_mm=20.0)
        self.assertTrue(d_info["is_eyepiece_circle"])
        self.assertGreaterEqual(float(d_info["circle_iou"]), 0.85)
        self.assertTrue(bool(d_mask[dist >= r_t + 4.0].all()))

        # E2E boosted_infer_fov: generator tries to stain EVERY pixel vivid purple -> border stays unstained!
        class _AllPurpleStainer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out01 = torch.tensor([0.58, 0.14, 0.78], device=x.device).view(1, 3, 1, 1).expand_as(x)
                return out01 * 2.0 - 1.0 + 0.0 * self.dummy

        out_u8, meta = boosted_infer_fov(
            _AllPurpleStainer(),
            img_u8,
            mag="10X",
            tile_in=256,
            overlap_in=0,
            views=1,
            normalize_illum=True,
            guard_wsi_borders=True,
            dust_lock=0,
            device="cpu",
            amp=False,
            compute_trust=True,
        )
        self.assertTrue(meta["eyepiece_field_stop"]["is_eyepiece_circle"])
        out_01 = out_u8.astype(np.float32) / 255.0
        ext_ring = dist >= (r_t + 4.0)
        ext_chroma = float((out_01[ext_ring].max(axis=1) - out_01[ext_ring].min(axis=1)).mean())
        self.assertLess(ext_chroma, 0.03)
        self.assertLess(float(out_01[ext_ring].mean()), 0.12)
        self.assertEqual(float(meta["trust_map"][ext_ring].max()), 0.0)
        self.assertTrue(meta["trust_summary"]["eyepiece_field_stop"]["is_eyepiece_circle"])

    def test_blind07_dct_clean_laplacian_1to1_mjpeg_blockiness_and_trust_integration(self) -> None:
        """Red->Green proof for BLIND-07: 1:1 interior 8x8 DCT focus defeats MJPEG/JPEG block inflation."""
        h, w = 192, 192
        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
        # Smooth out-of-focus tissue phantom (strong low-frequency gradient so Q=14 creates 8x8 steps)
        smooth_luma = (
            128.0
            + 52.0 * np.sin(xx * 2.0 * np.pi * 2.5) * np.cos(yy * 2.0 * np.pi * 2.0)
            + 30.0 * np.cos((xx + yy) * 2.0 * np.pi * 1.5)
        )
        blur_u8 = cv2.GaussianBlur(np.clip(smooth_luma, 25.0, 230.0).astype(np.uint8), (15, 15), 4.5)
        blur_rgb = np.stack([blur_u8, blur_u8, blur_u8], axis=-1)

        clean_blur_stats = compute_dct_clean_laplacian_1to1(blur_rgb)
        self.assertFalse(clean_blur_stats["dct_compression_artifact_detected"])
        self.assertLess(clean_blur_stats["raw_lap_var_1to1"], 2.5)
        self.assertLess(clean_blur_stats["dct_blockiness_ratio"], 1.15)

        # Compress blurry frame with harsh JPEG Q=14 (mimicking low-bitrate UVC MJPEG / H.264 stream)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(blur_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 14])
        self.assertTrue(ok)
        jpg_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        jpg_rgb = cv2.cvtColor(jpg_bgr, cv2.COLOR_BGR2RGB)

        # RED -> GREEN: raw 1:1 LapVar inflates >10x, while DCT-clean 1:1 exposes true blur + blockiness
        dct_stats = compute_dct_clean_laplacian_1to1(jpg_rgb)
        self.assertGreater(dct_stats["raw_lap_var_1to1"], clean_blur_stats["raw_lap_var_1to1"] * 5.0)
        self.assertTrue(dct_stats["dct_compression_artifact_detected"])
        self.assertGreater(dct_stats["dct_blockiness_ratio"], 2.0)
        self.assertGreater(dct_stats["lap_inflation_ratio"], 10.0)
        self.assertLess(dct_stats["dct_clean_lap_var_1to1"], dct_stats["raw_lap_var_1to1"] * 0.15)

        # BUG-BLIND-01 regression: non-mod-8 shifted crops (e.g. 4px shift of 384x384 center crop of 1080p)
        for shift in (1, 3, 4, 6):
            shifted_crop = jpg_rgb[shift : h - (8 - shift), shift : w - (8 - shift)]
            sh_stats = compute_dct_clean_laplacian_1to1(shifted_crop)
            self.assertTrue(sh_stats["dct_compression_artifact_detected"])
            self.assertGreater(sh_stats["dct_blockiness_ratio"], 2.0)
            self.assertEqual(sh_stats["dct_grid_phase_yx"], [(7 - shift) % 8, (7 - shift) % 8])
            self.assertLess(sh_stats["dct_clean_lap_var_1to1"], sh_stats["raw_lap_var_1to1"] * 0.15)
        # Verify compute_optical_trust_map also suppresses 8x8 seams cleanly on a 4px-shifted crop
        shifted4 = jpg_rgb[4 : h - 4, 4 : w - 4]
        he_sh4 = np.full(shifted4.shape, [190, 130, 170], dtype=np.uint8)
        _, sum_sh4 = compute_optical_trust_map(shifted4, he_sh4, mag="10X")
        self.assertTrue(sum_sh4["focus_quality"]["dct_compression_artifact_detected"])
        self.assertLess(sum_sh4["focus_quality"]["score"], 0.30)

        # Negative control: genuinely sharp uncompressed tissue has blockiness ~ 1.0 & high dct_clean_lap_var
        rng = np.random.default_rng(707)
        sharp_luma = np.clip(
            128.0
            + 38.0 * np.sin(np.arange(w)[None, :] * 0.93) * np.cos(np.arange(h)[:, None] * 0.87)
            + rng.normal(0.0, 5.0, (h, w)),
            10.0,
            245.0,
        ).astype(np.uint8)
        sharp_rgb = np.stack([sharp_luma, sharp_luma, sharp_luma], axis=-1)
        sharp_stats = compute_dct_clean_laplacian_1to1(sharp_rgb)
        self.assertFalse(sharp_stats["dct_compression_artifact_detected"])
        self.assertLess(sharp_stats["dct_blockiness_ratio"], 1.20)
        self.assertGreater(sharp_stats["dct_clean_lap_var_1to1"], 100.0)

        # Integration into compute_optical_trust_map + strict JSON serialization + low focus score under Q=14
        he_mock = np.full((h, w, 3), [190, 130, 170], dtype=np.uint8)
        _, summary = compute_optical_trust_map(jpg_rgb, he_mock, mag="10X")
        decoded = json.loads(json.dumps(summary))
        fq = decoded["focus_quality"]
        self.assertTrue(fq["dct_compression_artifact_detected"])
        self.assertGreater(fq["dct_blockiness_ratio"], 1.30)
        self.assertLess(fq["dct_clean_lap_var_1to1"], dct_stats["raw_lap_var_1to1"] * 0.55)
        self.assertLess(fq["score"], 0.30)

        # Edge cases: odd size, 2D grayscale, tiny shape, and non-finite input validation
        odd_stats = compute_dct_clean_laplacian_1to1(sharp_luma[:73, :89])
        self.assertGreater(odd_stats["dct_clean_lap_var_1to1"], 50.0)
        tiny_stats = compute_dct_clean_laplacian_1to1(np.zeros((6, 6, 3), dtype=np.uint8))
        self.assertFalse(tiny_stats["dct_compression_artifact_detected"])
        self.assertEqual(tiny_stats["dct_blockiness_ratio"], 1.0)
        bad_img = np.zeros((32, 32, 3), dtype=np.float32)
        bad_img[5, 5, 0] = np.nan
        with self.assertRaises(ValueError):
            compute_dct_clean_laplacian_1to1(bad_img)


if __name__ == "__main__":
    unittest.main()
