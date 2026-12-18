"""Unit & physical-phantom E2E tests for CMCC-v3 cross-magnification color continuity."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.cross_mag_color import (  # noqa: E402
    CTUP_MAG_ANCHORS,
    I0_CLINICAL_PORCELAIN_SRGB,
    apply_cmcc_harmonization_streaming,
    apply_residual_clinician_sliders_od,
    blend_continuous_zoom_streaming,
    build_linear_od_stain_basis,
    ciede2000_lab,
    ciede2000_srgb,
    compute_cross_mag_zoom_weights,
    compute_linear_transmittance_and_od,
    estimate_kohler_flatfield_grid,
    export_cmcc_webgl2_profile_json,
    extract_cmcc_features_18d,
    fit_cmcc_w_delta,
    linear_to_srgb,
    pack_w_delta_for_webgl2_mat3_uniforms,
    pixel_center_scale_matrix_3x3,
    srgb_to_cielab_d65,
    srgb_to_linear,
    unpack_webgl2_mat3_uniforms_to_w_delta,
    unpremultiply_alpha,
    warp_4x_to_10x_phase_locked,
)


def _synthesize_gi_biopsy_pair(
    size_10x: int = 200,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Synthesize physically realistic 10X + 4X GI biopsy pair with Duysens-Jensen flattening & Köhler vignette."""
    rng = np.random.default_rng(int(seed))
    h10 = int(size_10x)
    w10 = int(size_10x)
    assert h10 % 5 == 0 and w10 % 5 == 0
    h4, w4 = h10 * 2 // 5, w10 * 2 // 5  # exact 2.5x ratio

    # Anatomical Beer-Lambert H & E concentration fields at 10X (0.85 um/px)
    yy, xx = np.mgrid[0:h10, 0:w10].astype(np.float64)
    c_h = np.zeros((h10, w10), dtype=np.float64)
    c_e = np.zeros((h10, w10), dtype=np.float64)

    # Tissue island leaving clean glass border around all 4 corners (for blind Köhler flat-field test)
    cx, cy = w10 * 0.52, h10 * 0.50
    rx, ry = w10 * 0.36, h10 * 0.37
    norm_r = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    wobble = 0.08 * np.sin(3.0 * np.arctan2(yy - cy, xx - cx) + rng.uniform(0.0, 6.28))
    tissue_mask = (norm_r + wobble) <= 1.0

    # Lamina propria & muscularis Eosin stroma with gentle spatial variation
    stroma_tex = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h10, w10)).astype(np.float32), (0, 0), 3.0).astype(np.float64)
    c_e[tissue_mask] = np.clip(0.24 + 0.08 * stroma_tex[tissue_mask], 0.14, 0.42)
    c_h[tissue_mask] = np.clip(0.06 + 0.03 * stroma_tex[tissue_mask], 0.02, 0.12)

    # 3 GI colonic crypts: central lumen + ring of goblet mucin vacuoles + ring of basal hyperchromatic nuclei
    crypt_centers = [
        (cx - 0.16 * w10, cy - 0.12 * h10),
        (cx + 0.15 * w10, cy - 0.08 * h10),
        (cx - 0.02 * w10, cy + 0.16 * h10),
    ]
    for gx, gy in crypt_centers:
        gx += float(rng.uniform(-4.0, 4.0))
        gy += float(rng.uniform(-4.0, 4.0))
        d = np.hypot(xx - gx, yy - gy)
        # Clear central lumen
        lumen = d < 7.5
        c_h[lumen] = 0.015
        c_e[lumen] = 0.015
        # Ring of 8 goblet mucin vacuoles
        for k in range(8):
            ang = 2.0 * math.pi * k / 8.0 + float(rng.uniform(-0.1, 0.1))
            vx = gx + 12.0 * math.cos(ang)
            vy = gy + 12.0 * math.sin(ang)
            vac = np.hypot(xx - vx, yy - vy) < 3.5
            c_h[vac] = 0.055
            c_e[vac] = 0.030
        # Ring of 14 dense basal epithelial nuclei (high C_H -> strong Duysens-Jensen flattening at 4X!)
        for k in range(14):
            ang = 2.0 * math.pi * k / 14.0 + float(rng.uniform(-0.08, 0.08))
            nx = gx + 19.5 * math.cos(ang)
            ny = gy + 19.5 * math.sin(ang)
            nuc = np.hypot(xx - nx, yy - ny) < 3.0
            c_h[nuc] = float(rng.uniform(0.50, 0.72))
            c_e[nuc] = float(rng.uniform(0.10, 0.18))

    # Scattered lymphocytes & eosinophilic granules in stroma
    for _ in range(35):
        px = float(rng.uniform(cx - 0.30 * w10, cx + 0.30 * w10))
        py = float(rng.uniform(cy - 0.30 * h10, cy + 0.30 * h10))
        if not tissue_mask[int(round(py)), int(round(px))]:
            continue
        spot = np.hypot(xx - px, yy - py) < 2.4
        if rng.random() < 0.7:
            c_h[spot] = float(rng.uniform(0.48, 0.68))
            c_e[spot] = 0.14
        else:
            c_h[spot] = 0.05
            c_e[spot] = float(rng.uniform(0.45, 0.62))

    # Smooth slight anti-aliasing at 10X NA=0.25 diffraction limit
    c_h = cv2.GaussianBlur(c_h.astype(np.float32), (0, 0), 0.55).astype(np.float64)
    c_e = cv2.GaussianBlur(c_e.astype(np.float32), (0, 0), 0.55).astype(np.float64)

    # Linear-OD stain vectors per magnification (DATA_REPORT §7: 44.58 deg vs 38.09 deg)
    b10 = build_linear_od_stain_basis("10X")
    b4 = build_linear_od_stain_basis("4X")
    od_10x = c_h[..., None] * b10["v_h"] + c_e[..., None] * b10["v_e"]
    od_4x_hr = c_h[..., None] * b4["v_h"] + c_e[..., None] * b4["v_e"]

    # True 2D Köhler condenser illumination fields (16.20% vignette at 4X vs 5.27% at 10X)
    u10 = (xx / max(w10 - 1.0, 1.0)) * 2.0 - 1.0
    v10 = (yy / max(h10 - 1.0, 1.0)) * 2.0 - 1.0
    r2_10 = 0.5 * (u10 * u10 + v10 * v10)
    i0_10_base = np.asarray(CTUP_MAG_ANCHORS["10X"]["i0_srgb"], dtype=np.float64)
    flat_10_true = np.clip(i0_10_base[None, None, :] * (1.03 - 0.055 * r2_10[..., None]), 0.40, 0.96)

    T_10x = np.power(10.0, -od_10x)
    img_10x = linear_to_srgb(np.clip(srgb_to_linear(flat_10_true) * T_10x, 0.0, 1.0))

    # Physical 4X acquisition: linear-radiance Airy PSF convolution + 2.5x area integration -> Duysens-Jensen!
    T_4x_hr = np.power(10.0, -od_4x_hr)
    T_4x_airy = cv2.GaussianBlur(T_4x_hr.astype(np.float32), (0, 0), sigmaX=1.35, sigmaY=1.35).astype(np.float64)
    T_4x_lr = cv2.resize(T_4x_airy.astype(np.float32), (w4, h4), interpolation=cv2.INTER_AREA).astype(np.float64)

    yy4, xx4 = np.mgrid[0:h4, 0:w4].astype(np.float64)
    u4 = (xx4 / max(w4 - 1.0, 1.0)) * 2.0 - 1.0
    v4 = (yy4 / max(h4 - 1.0, 1.0)) * 2.0 - 1.0
    r2_4 = 0.5 * (u4 * u4 + v4 * v4)
    i0_4_base = np.asarray(CTUP_MAG_ANCHORS["4X"]["i0_srgb"], dtype=np.float64)
    flat_4_true = np.clip(i0_4_base[None, None, :] * (1.12 - 0.18 * r2_4[..., None]), 0.38, 0.92)
    img_4x = linear_to_srgb(np.clip(srgb_to_linear(flat_4_true) * T_4x_lr, 0.0, 1.0))

    # Synthetic 2.5x SR output (10X-like spatial detail with mild residual color/exposure offset)
    od_sr = od_10x * np.array([0.96, 1.03, 0.98])[None, None, :]
    flat_sr_true = np.clip(i0_10_base[None, None, :] * (0.98 - 0.04 * r2_10[..., None]), 0.40, 0.96)
    img_sr = linear_to_srgb(np.clip(srgb_to_linear(flat_sr_true) * np.power(10.0, -od_sr), 0.0, 1.0))

    return {
        "img_10x": img_10x.astype(np.float32),
        "img_4x": img_4x.astype(np.float32),
        "img_sr": img_sr.astype(np.float32),
        "flat_4_true": flat_4_true.astype(np.float32),
        "flat_10_true": flat_10_true.astype(np.float32),
        "c_h": c_h.astype(np.float32),
    }


class TestCrossMagColorContinuity(unittest.TestCase):
    def test_ciede2000_sharma_2005_33_reference_pairs_and_srgb_roundtrip(self) -> None:
        # 1) Exact IEC 61966-2-1 EOTF/OETF round-trip across piecewise knee (0.04045 / 0.0031308)
        vals = np.linspace(0.0, 1.0, 1025, dtype=np.float64)
        self.assertLess(float(np.max(np.abs(linear_to_srgb(srgb_to_linear(vals)) - vals))), 1e-12)
        self.assertLess(float(np.max(np.abs(srgb_to_linear(linear_to_srgb(vals)) - vals))), 1e-12)

        # Clinical porcelain-white D65 coordinates check (IEC 61966-2-1: L*=96.943, a*=+0.225, b*=-0.611)
        porc_lab = srgb_to_cielab_d65(np.asarray(I0_CLINICAL_PORCELAIN_SRGB))
        self.assertAlmostEqual(float(porc_lab[0]), 96.943, delta=0.01)
        self.assertAlmostEqual(float(porc_lab[1]), 0.225, delta=0.01)
        self.assertAlmostEqual(float(porc_lab[2]), -0.611, delta=0.01)

        # 2) All 33 official Sharma, Wu & Dalal (2005) Table 1 CIEDE2000 reference pairs
        sharma_33 = [
            ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
            ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
            ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
            ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
            ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
            ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
            ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
            ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
            ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
            ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
            ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
            ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
            ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
            ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
            ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
            ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
            ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
            ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
            ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
            ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
            ((50.0000, 2.5000, 0.0000), (50.0000, 3.2972, 0.0000), 1.0000),
            ((50.0000, 2.5000, 0.0000), (50.0000, 1.8634, 0.5757), 1.0000),
            ((50.0000, 2.5000, 0.0000), (50.0000, 3.2592, 0.3350), 1.0000),
            ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
            ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
            ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
            ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
            ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
            ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
            ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
            ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
            ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
            ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
        ]
        self.assertEqual(len(sharma_33), 33)
        lab1 = np.array([p[0] for p in sharma_33], dtype=np.float64)
        lab2 = np.array([p[1] for p in sharma_33], dtype=np.float64)
        expected = np.array([p[2] for p in sharma_33], dtype=np.float64)
        got = ciede2000_lab(lab1, lab2)
        max_err = float(np.max(np.abs(got - expected)))
        self.assertLess(max_err, 1e-4, msg=f"Sharma 2005 max_err={max_err:.6e}")
        # Symmetry check
        got_rev = ciede2000_lab(lab2, lab1)
        self.assertLess(float(np.max(np.abs(got - got_rev))), 1e-12)
        # Identical sRGB -> exact 0.0
        self.assertEqual(float(ciede2000_srgb(np.array([0.62, 0.63, 0.62]), np.array([0.62, 0.63, 0.62]))), 0.0)

    def test_clean_glass_zero_intercept_identity_and_t19_residual_sliders(self) -> None:
        # 1) Clean flat glass theorem: Phi(1, 0) == 0_18 identically -> ANY W_delta produces exact porcelain white!
        rng = np.random.default_rng(7)
        i0_src = np.array([0.617, 0.629, 0.623], dtype=np.float32)
        glass_img = np.broadcast_to(i0_src[None, None, :], (64, 64, 3)).copy()
        flat_grid = np.broadcast_to(i0_src[None, None, :], (16, 16, 3)).copy()
        T, od = compute_linear_transmittance_and_od(glass_img, glass_img)
        phi = extract_cmcc_features_18d(T, od, step_px=1.2)
        self.assertEqual(float(np.max(np.abs(phi))), 0.0)

        W_huge = rng.normal(0.0, 2.5, size=(18, 3))
        out_glass = apply_cmcc_harmonization_streaming(
            glass_img, W_huge, flat_grid=flat_grid, mag="4X", i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB
        )
        target = np.broadcast_to(np.asarray(I0_CLINICAL_PORCELAIN_SRGB, dtype=np.float32)[None, None, :], (64, 64, 3))
        self.assertLess(float(np.max(np.abs(out_glass - target))), 1e-6)
        self.assertLess(float(np.mean(ciede2000_srgb(out_glass, target))), 1e-5)

        # 2) CLIN-CRIT-07 / T19 neutral identity across specular glare (I > I_0), pure Eosin, dark fold & premul alpha
        i0_val = np.array([0.75, 0.75, 0.75], dtype=np.float64)
        test_pixels = np.array(
            [
                [0.89, 0.89, 0.89],  # specular glare I > I_0 -> od < 0!
                [0.74, 0.30, 0.55],  # pure pink Eosin stroma
                [0.14, 0.08, 0.28],  # dense dark Hematoxylin nucleus
                [0.75, 0.75, 0.75],  # exact clean glass
            ],
            dtype=np.float64,
        )
        # Premultiplied alpha edge recovery
        premul_rgba = np.concatenate([test_pixels * 0.5, np.full((4, 1), 0.5)], axis=-1)
        straight_rgb, alpha = unpremultiply_alpha(premul_rgba, is_premul=True)
        self.assertLess(float(np.max(np.abs(straight_rgb - test_pixels))), 1e-12)
        self.assertAlmostEqual(float(alpha[0]), 0.5, places=12)

        _, od_pix = compute_linear_transmittance_and_od(straight_rgb, np.broadcast_to(i0_val, straight_rgb.shape))
        od_id = apply_residual_clinician_sliders_od(od_pix, gain_h=1.0, gain_e=1.0, ph_beta=0.0, mag="10X")
        rgb_id = linear_to_srgb(np.clip(srgb_to_linear(i0_val) * np.power(10.0, -od_id), 0.0, 1.0))
        max_u8_err = float(np.max(np.abs(rgb_id - test_pixels)) * 255.0)
        self.assertLess(max_u8_err, 1e-9, msg=f"T19 neutral identity violated: {max_u8_err}/255")

        # 3) Non-default H/pH slider perturbs nuclei but leaves clean glass strictly untouched
        od_shift = apply_residual_clinician_sliders_od(od_pix, gain_h=1.25, gain_e=1.0, ph_beta=0.6, mag="10X")
        self.assertEqual(float(np.max(np.abs(od_shift[3] - od_pix[3]))), 0.0)
        self.assertGreater(float(np.linalg.norm(od_shift[2] - od_pix[2])), 0.05)

    def test_kohler_flatfield_and_zero_shot_4x_to_10x_duysens_jensen_de00_below_08(self) -> None:
        train_pair = _synthesize_gi_biopsy_pair(size_10x=200, seed=2026)
        test_pair = _synthesize_gi_biopsy_pair(size_10x=200, seed=2027)

        # 1) Blind 2D Köhler flat-field recovers 16.20% vignetted 4X illumination accurately
        est_flat_4x = estimate_kohler_flatfield_grid(test_pair["img_4x"], mag="4X", grid_size=64)
        true_flat_4x_64 = cv2.resize(test_pair["flat_4_true"], (64, 64), interpolation=cv2.INTER_AREA)
        flat_mae = float(np.mean(np.abs(est_flat_4x - true_flat_4x_64)))
        self.assertLess(flat_mae, 0.015, msg=f"2D Köhler flat-field MAE too high: {flat_mae:.4f}")

        # 2) Fit CMCC-v3 (18x3) on train seed=2026 (passband-matched 4X -> 10X), evaluate ZERO-SHOT on seed=2027!
        W_4x, diag_tr = fit_cmcc_w_delta(
            train_pair["img_4x"],
            train_pair["img_10x"],
            src_mag="4X",
            passband_sigma=1.35,
            max_samples=2048,
            lm_iters=20,
            seed=2026,
        )
        self.assertEqual(W_4x.shape, (18, 3))
        self.assertTrue(bool(np.isfinite(W_4x).all()))
        self.assertLess(diag_tr["after"]["mean_de00"], diag_tr["before"]["mean_de00"])

        # Zero-shot evaluation on unseen seed=2027
        h10, w10 = test_pair["img_10x"].shape[:2]
        img_4x_up = warp_4x_to_10x_phase_locked(test_pair["img_4x"], (h10, w10))
        raw_de00 = float(np.mean(ciede2000_srgb(img_4x_up, test_pair["img_10x"])))
        self.assertGreater(raw_de00, 4.0)

        harm_4x = apply_cmcc_harmonization_streaming(
            img_4x_up, W_4x, flat_grid=est_flat_4x, mag="4X", step_px=3.0, row_step=64
        )
        est_flat_10x = estimate_kohler_flatfield_grid(test_pair["img_10x"], mag="10X", grid_size=64)
        ref_10x_pb = cv2.GaussianBlur(test_pair["img_10x"], (0, 0), sigmaX=1.35, sigmaY=1.35)
        clin_10x = apply_cmcc_harmonization_streaming(
            ref_10x_pb, None, flat_grid=est_flat_10x, mag="10X", w_harm=0.0, row_step=64
        )
        de_map = ciede2000_srgb(harm_4x[6:-6, 6:-6], clin_10x[6:-6, 6:-6])
        mean_de00 = float(np.mean(de_map))
        self.assertLess(mean_de00, 0.80, msg=f"Zero-shot 4X->10X Mean ΔE00={mean_de00:.4f} >= 0.80")

        # 3) Also check 2.5x SR -> 10X full-band calibration achieves ultra-low ΔE00 < 0.20!
        W_sr, diag_sr = fit_cmcc_w_delta(
            train_pair["img_sr"],
            train_pair["img_10x"],
            src_mag="SR_25X",
            passband_sigma=0.0,
            max_samples=2048,
            lm_iters=15,
            seed=2026,
        )
        harm_sr = apply_cmcc_harmonization_streaming(test_pair["img_sr"], W_sr, mag="SR_25X", step_px=1.0)
        clin_10x_fb = apply_cmcc_harmonization_streaming(test_pair["img_10x"], None, mag="10X", w_harm=0.0)
        sr_de00 = float(np.mean(ciede2000_srgb(harm_sr[4:-4, 4:-4], clin_10x_fb[4:-4, 4:-4])))
        self.assertLess(sr_de00, 0.20, msg=f"Zero-shot SR->10X Mean ΔE00={sr_de00:.4f} >= 0.20")
        self.assertLess(diag_sr["after"]["mean_de00"], 0.20)

    def test_webgl2_six_mat3_json_export_and_transpose_contract(self) -> None:
        rng = np.random.default_rng(123)
        W = rng.normal(0.0, 0.25, size=(18, 3))
        blocks = pack_w_delta_for_webgl2_mat3_uniforms(W)
        self.assertEqual(len(blocks), 6)
        self.assertTrue(all(len(b) == 9 for b in blocks))

        # Verify exact GLSL equivalence: sum_k (M_k @ feat[3k:3k+3]) == feat @ W
        feats = rng.normal(0.0, 1.0, size=(32, 18))
        ref_out = feats @ W
        glsl_out = np.zeros((32, 3), dtype=np.float64)
        for k in range(6):
            Mk = np.asarray(blocks[k], dtype=np.float64).reshape(3, 3)
            glsl_out += feats[:, 3 * k : 3 * k + 3] @ Mk.T
        self.assertLess(float(np.max(np.abs(glsl_out - ref_out))), 1e-6)

        # Round-trip unpack
        W_back = unpack_webgl2_mat3_uniforms_to_w_delta(blocks)
        self.assertLess(float(np.max(np.abs(W_back - W))), 1e-6)

        # Export JSON profile and verify schema + reload
        with tempfile.TemporaryDirectory(prefix="test_cmcc_json_") as tmp:
            out_json = Path(tmp) / "cmcc_profile.json"
            prof = export_cmcc_webgl2_profile_json(W, out_path=out_json)
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema"], "cmcc_v3_webgl2")
            self.assertTrue(loaded["transpose_required"])
            self.assertEqual(len(loaded["u_W_4x_mat3"]), 6)
            self.assertEqual(len(loaded["u_W_sr_mat3"]), 6)
            self.assertEqual(len(loaded["u_M10_lin_inv"]), 9)
            self.assertEqual(loaded["S_pc_25x"], [[2.5, 0.0, 0.75], [0.0, 2.5, 0.75], [0.0, 0.0, 1.0]])
            self.assertEqual(prof["u_I0_display_srgb"], list(I0_CLINICAL_PORCELAIN_SRGB))

    def test_continuous_c2_zoom_phase_lock_and_streaming_memmap_equivalence(self) -> None:
        # 1) C^2 Perlin quintic along ln(z) monotonicity & endpoint zero-slope check
        zs = np.geomspace(1.0, 2.5, 31)
        alphas = [compute_cross_mag_zoom_weights(float(z), 1.35, 2.15)[0] for z in zs]
        self.assertEqual(alphas[0], 0.0)
        self.assertEqual(alphas[-1], 1.0)
        self.assertTrue(all(alphas[i] <= alphas[i + 1] + 1e-12 for i in range(len(alphas) - 1)))
        # Slope vanishes smoothly near z_start and z_end
        a_eps, _ = compute_cross_mag_zoom_weights(1.35 * 1.005, 1.35, 2.15)
        self.assertLess(a_eps, 1e-4)

        # 2) Sub-pixel phase lock check: S_pc(2.5) via cv2.warpPerspective vs naive unshifted 2.5x
        pair = _synthesize_gi_biopsy_pair(size_10x=200, seed=99)
        img_10x = pair["img_10x"]
        img_4x = pair["img_4x"]
        up_locked = warp_4x_to_10x_phase_locked(img_4x, img_10x.shape[:2])
        M_naive = np.array([[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        up_naive = cv2.warpPerspective(img_4x, M_naive, (200, 200), flags=cv2.INTER_CUBIC)
        g10 = cv2.cvtColor(img_10x, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_lock = cv2.cvtColor(up_locked, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_naive = cv2.cvtColor(up_naive, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hann = cv2.createHanningWindow((200, 200), cv2.CV_32F)
        (dx_l, dy_l), _ = cv2.phaseCorrelate(g10, g_lock, hann)
        (dx_n, dy_n), _ = cv2.phaseCorrelate(g10, g_naive, hann)
        err_locked = math.hypot(dx_l, dy_l)
        err_naive = math.hypot(dx_n, dy_n)
        self.assertLess(err_locked, 0.12, msg=f"Phase-locked shift={err_locked:.4f} px")
        self.assertLess(err_locked, err_naive * 0.25, msg=f"Expected >=4x phase reduction ({err_locked:.4f} vs {err_naive:.4f})")

        # 3) Continuous 11-step zoom sweep z in [1.0, 2.5]: small inter-frame ΔE00 & flat ΔL*
        W_4x, _ = fit_cmcc_w_delta(img_4x, img_10x, src_mag="4X", passband_sigma=1.35, max_samples=1536, lm_iters=12)
        W_sr, _ = fit_cmcc_w_delta(pair["img_sr"], img_10x, src_mag="SR_25X", passband_sigma=0.0, max_samples=1536, lm_iters=10)
        flat_4 = estimate_kohler_flatfield_grid(img_4x, mag="4X")
        flat_sr = estimate_kohler_flatfield_grid(pair["img_sr"], mag="SR_25X")
        flat_10 = estimate_kohler_flatfield_grid(img_10x, mag="10X")

        zoom_frames = [
            blend_continuous_zoom_streaming(
                img_4x,
                pair["img_sr"],
                img_10x,
                float(z),
                W_delta_4x=W_4x,
                W_delta_sr=W_sr,
                flat_4x=flat_4,
                flat_sr=flat_sr,
                flat_10x=flat_10,
                row_step=64,
            )
            for z in np.geomspace(1.0, 2.5, 11)
        ]
        max_step_de00 = max(
            float(np.mean(ciede2000_srgb(zoom_frames[k][8:-8, 8:-8], zoom_frames[k - 1][8:-8, 8:-8])))
            for k in range(1, len(zoom_frames))
        )
        mean_L = [float(np.mean(srgb_to_cielab_d65(f[8:-8, 8:-8])[..., 0])) for f in zoom_frames]
        max_step_dL = max(abs(mean_L[k] - mean_L[k - 1]) for k in range(1, len(mean_L)))
        self.assertLess(max_step_de00, 0.45, msg=f"Inter-frame zoom Mean ΔE00={max_step_de00:.4f}")
        self.assertLess(max_step_dL, 0.25, msg=f"Inter-frame zoom |ΔL*|={max_step_dL:.4f}")

        # 4) Streaming row_step=48 into np.memmap matches monolithic row_step=512 bit-identically (Invariant #3)
        full_mid = blend_continuous_zoom_streaming(
            img_4x,
            pair["img_sr"],
            img_10x,
            1.75,
            W_delta_4x=W_4x,
            W_delta_sr=W_sr,
            flat_4x=flat_4,
            flat_sr=flat_sr,
            flat_10x=flat_10,
            row_step=512,
        )
        with tempfile.TemporaryDirectory(prefix="test_cmcc_mmap_") as tmp:
            mm_path = Path(tmp) / "zoom_out.dat"
            mm = np.memmap(str(mm_path), dtype=np.float32, mode="w+", shape=img_10x.shape)
            try:
                out_mm = blend_continuous_zoom_streaming(
                    img_4x,
                    pair["img_sr"],
                    img_10x,
                    1.75,
                    W_delta_4x=W_4x,
                    W_delta_sr=W_sr,
                    flat_4x=flat_4,
                    flat_sr=flat_sr,
                    flat_10x=flat_10,
                    row_step=48,
                    out=mm,
                )
                self.assertIs(out_mm, mm)
                max_seam_diff = float(np.max(np.abs(np.asarray(mm) - full_mid)))
                self.assertLess(max_seam_diff, 1e-5, msg=f"Streaming strip seam diff={max_seam_diff:.3e}")
            finally:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()

    def test_audit_regressions_cmcc_01_to_05_memory_pink_stroma_reg_and_step_px(self) -> None:
        # BUG-CMCC-01: O(1) peak memory on 2048x2048x3 uint8 WSI (must NOT allocate 98 MiB full float64 copy!)
        big_u8 = np.full((2048, 2048, 3), 160, dtype=np.uint8)
        tracemalloc.start()
        try:
            _ = estimate_kohler_flatfield_grid(big_u8, mag="4X", grid_size=64)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        peak_mib = peak_bytes / (1024.0 * 1024.0)
        self.assertLess(peak_mib, 8.0, msg=f"BUG-CMCC-01 OOM regression: peak_mib={peak_mib:.2f} MiB")

        # BUG-CMCC-02: 0%-glass pale-pink Eosin stroma must NOT be mistaken for glass I_0
        rng = np.random.default_rng(77)
        pink_stroma = np.empty((128, 128, 3), dtype=np.float32)
        pink_stroma[..., 0] = 0.72 + rng.normal(0.0, 0.01, (128, 128))
        pink_stroma[..., 1] = 0.63 + rng.normal(0.0, 0.01, (128, 128))
        pink_stroma[..., 2] = 0.68 + rng.normal(0.0, 0.01, (128, 128))
        pink_stroma = np.clip(pink_stroma, 0.0, 1.0)
        est_pink = estimate_kohler_flatfield_grid(pink_stroma, mag="4X", grid_size=32)
        med_chroma = float(np.median(est_pink.max(axis=-1) - est_pink.min(axis=-1)))
        self.assertLess(med_chroma, 0.02, msg=f"BUG-CMCC-02 pink stroma bleached as glass: chroma={med_chroma:.4f}")
        self.assertAlmostEqual(float(est_pink[..., 0].mean()), CTUP_MAG_ANCHORS["4X"]["i0_srgb"][0], places=4)

        # BUG-CMCC-03: Shifted-slide & pure-stroma fits stay well-conditioned (no ||W||_F=33.5 blowup!)
        pair = _synthesize_gi_biopsy_pair(size_10x=150, seed=505)
        shifted_10x = np.roll(np.roll(pair["img_10x"], 2, axis=0), 2, axis=1)
        W_shift, _ = fit_cmcc_w_delta(
            pair["img_4x"], shifted_10x, src_mag="4X", passband_sigma=1.35, max_samples=1536, lm_iters=15
        )
        w_frob = float(np.linalg.norm(W_shift))
        self.assertLess(w_frob, 5.0, msg=f"BUG-CMCC-03 shifted-slide ||W||_F blew up: {w_frob:.3f}")
        self.assertLess(float(np.linalg.norm(W_shift[3:])), 4.0)

        W_stroma, _ = fit_cmcc_w_delta(pink_stroma, pink_stroma, src_mag="4X", max_samples=1024, lm_iters=10)
        self.assertLess(float(np.linalg.norm(W_stroma)), 2.0)

        # BUG-CMCC-04: Explicit step_px_4x=3.0 honored identically for pre-upsampled vs native img_4x
        W_4x, _ = fit_cmcc_w_delta(
            pair["img_4x"], pair["img_10x"], src_mag="4X", passband_sigma=1.35, max_samples=1024, lm_iters=10
        )
        f4 = estimate_kohler_flatfield_grid(pair["img_4x"], mag="4X")
        f10 = estimate_kohler_flatfield_grid(pair["img_10x"], mag="10X")
        img_4x_preup = warp_4x_to_10x_phase_locked(pair["img_4x"], pair["img_10x"].shape[:2])
        out_native = blend_continuous_zoom_streaming(
            pair["img_4x"], None, pair["img_10x"], 1.0, W_delta_4x=W_4x, flat_4x=f4, flat_10x=f10, step_px_4x=3.0, row_step=64
        )
        out_preup = blend_continuous_zoom_streaming(
            img_4x_preup, None, pair["img_10x"], 1.0, W_delta_4x=W_4x, flat_4x=f4, flat_10x=f10, step_px_4x=3.0, row_step=64
        )
        self.assertLess(
            float(np.max(np.abs(out_native[6:-6, 6:-6] - out_preup[6:-6, 6:-6]))),
            5e-4,
            msg="BUG-CMCC-04 explicit step_px_4x not honored for pre-upsampled 4X input",
        )

        # BUG-CMCC-05: 4-sigma LP halo eliminates strip seam even at large lp_sigma_10x=4.5
        z_full = blend_continuous_zoom_streaming(
            pair["img_4x"], pair["img_sr"], pair["img_10x"], 1.75,
            W_delta_4x=W_4x, flat_4x=f4, flat_10x=f10, lp_sigma_10x=4.5, row_step=512
        )
        z_strip = blend_continuous_zoom_streaming(
            pair["img_4x"], pair["img_sr"], pair["img_10x"], 1.75,
            W_delta_4x=W_4x, flat_4x=f4, flat_10x=f10, lp_sigma_10x=4.5, row_step=48
        )
        self.assertLess(float(np.max(np.abs(z_full - z_strip))), 1e-4)


if __name__ == "__main__":
    unittest.main()
