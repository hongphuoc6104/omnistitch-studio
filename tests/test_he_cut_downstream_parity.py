"""Unit and end-to-end CLI tests for Clinical Diagnostic & Morphometry Parity Gate (IDEA-DT-01/02)."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from tools.vs_methods.he_cut.downstream_parity import (
    CLINICAL_GATE_PROFILES,
    MACENKO_PROFILES,
    VERDICT_PASS,
    VERDICT_REFINE,
    deconvolve_beer_lambert_od,
    evaluate_clinical_studio_readiness,
    evaluate_downstream_parity,
    extract_goblet_glandular_metrics,
    extract_nuclear_morphometry,
    infer_anonymous_patient_id,
    ks_2samp_stat,
    main as downstream_parity_main,
    patient_cluster_tost,
    resolve_profile,
    wasserstein_1d,
)


def _make_gi_mucosa_phantom(
    h: int = 256,
    w: int = 256,
    *,
    mag: str = "10X",
    seed: int = 42,
    glass_i0: tuple[float, float, float] | None = None,
    mucin_od_fill: float = 0.05,
    mucin_chroma_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    nuclear_scale: float = 1.0,
    he_ch_mult: float = 1.0,
    blur_sigma: float = 0.0,
    add_cobalt_blob: bool = False,
    add_tissue_fold: bool = False,
    add_black_border: bool = False,
    shift_nuclei_px: int = 0,
    n_crypts: int = 3,
) -> np.ndarray:
    """Synthesize a physically accurate Beer-Lambert GI mucosa brightfield H&E phantom.

    Constructs:
    - Native gray slide glass along left/right margins (``I_0 ~ 0.71`` at 10X, ``0.62`` at 4X),
    - Pink Eosin lamina propria stroma,
    - Crypt rosettes with crisp Hematoxylin basal nuclear palisades,
    - Optically clear rounded goblet-cell mucin vacuoles surrounded by stained epithelium.
    """
    rng = np.random.default_rng(seed)
    spec = MACENKO_PROFILES["4X" if str(mag).upper() == "4X" else "10X"]
    vh = np.asarray(spec["v_h"], dtype=np.float64)
    vh = vh / np.linalg.norm(vh)
    ve = np.asarray(spec["v_e"], dtype=np.float64)
    ve = ve / np.linalg.norm(ve)
    i0 = np.asarray(glass_i0 if glass_i0 is not None else spec["i0_ref"], dtype=np.float64)

    c_h = np.zeros((h, w), dtype=np.float64)
    c_e = np.zeros((h, w), dtype=np.float64)
    extra_od = np.zeros((h, w, 3), dtype=np.float64)

    # Tissue slab occupying central 74% width (leaving ~26% clean gray glass border)
    x_lo, x_hi = int(0.13 * w), int(0.87 * w)
    y_lo, y_hi = int(0.06 * h), int(0.94 * h)
    c_e[y_lo:y_hi, x_lo:x_hi] = 0.34 + rng.normal(0.0, 0.02, size=(y_hi - y_lo, x_hi - x_lo))
    c_h[y_lo:y_hi, x_lo:x_hi] = 0.04 + rng.normal(0.0, 0.01, size=(y_hi - y_lo, x_hi - x_lo))

    is_4x = str(mag).upper() == "4X"
    vac_r = 5 if is_4x else 11
    nuc_rx = max(1, int(round((2.2 if is_4x else 4.2) * nuclear_scale)))
    nuc_ry = max(1, int(round((1.8 if is_4x else 3.4) * nuclear_scale)))
    ring_r = 12 if is_4x else 24

    yy, xx = np.ogrid[:h, :w]

    # Place crypt rosettes with central clear mucin vacuole + surrounding epithelial nuclei
    centers = []
    cols = max(1, min(n_crypts, 3))
    rows = 2
    for ri in range(rows):
        for ci in range(cols):
            cy = int(y_lo + (ri + 0.5) * (y_hi - y_lo) / rows)
            cx = int(x_lo + (ci + 0.5) * (x_hi - x_lo) / cols)
            centers.append((cy, cx))

    for idx_c, (cy, cx) in enumerate(centers):
        # Epithelial crypt wall (stronger eosin + slight hematoxylin backdrop)
        wall = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (ring_r + nuc_rx + 3) ** 2
        c_e[wall] = np.maximum(c_e[wall], 0.42)

        # Goblet mucin vacuoles: central crypt lumen + 2 satellite goblet droplets
        vac_offsets = [(0, 0)] if is_4x else [(0, 0), (-14, -10), (13, 11)]
        for vo_i, (dy, dx) in enumerate(vac_offsets):
            vy, vx = cy + dy, cx + dx
            vr = vac_r if vo_i == 0 else max(4, vac_r - 4)
            vmask = ((yy - vy) ** 2 + (xx - vx) ** 2) <= vr * vr
            c_h[vmask] = 0.01 + 0.15 * mucin_od_fill
            c_e[vmask] = 0.01 + 0.85 * mucin_od_fill
            if any(abs(b) > 1e-6 for b in mucin_chroma_bias):
                extra_od[vmask] += np.asarray(mucin_chroma_bias, dtype=np.float64)

        # Palisading epithelial nuclei ring around the crypt lumen
        n_ring_nuc = 8 if is_4x else 12
        for k in range(n_ring_nuc):
            ang = 2.0 * math.pi * k / n_ring_nuc + 0.15 * idx_c
            ny = int(round(cy + (ring_r - 2) * math.sin(ang)))
            nx = int(round(cx + (ring_r - 2) * math.cos(ang))) + shift_nuclei_px
            if 4 <= ny < h - 4 and x_lo + 2 <= nx < x_hi - 2:
                nmask = (((yy - ny) / max(nuc_ry, 1)) ** 2 + ((xx - nx) / max(nuc_rx, 1)) ** 2) <= 1.0
                c_h[nmask] = 0.72 * he_ch_mult
                c_e[nmask] = 0.16

    # Scatter interstitial lamina propria lymphocyte nuclei
    n_stroma = 18 if is_4x else 28
    for _ in range(n_stroma):
        ny = int(rng.integers(y_lo + 8, y_hi - 8))
        nx = int(rng.integers(x_lo + 8, x_hi - 8)) + shift_nuclei_px
        if not (x_lo + 4 <= nx < x_hi - 4):
            continue
        # Avoid overwriting central vacuole lumen
        if c_e[ny, nx] < 0.20:
            continue
        rad = max(1, int(round((1.5 if is_4x else 3.2) * nuclear_scale)))
        nmask = ((yy - ny) ** 2 + (xx - nx) ** 2) <= rad * rad
        c_h[nmask] = 0.78 * he_ch_mult
        c_e[nmask] = 0.14

    if add_tissue_fold:
        # Muddy purple-black over-saturated tissue fold patch covering ~18% of tissue
        fy0, fy1 = y_lo + 10, y_lo + int(0.35 * (y_hi - y_lo))
        fx0, fx1 = x_lo + 10, x_lo + int(0.55 * (x_hi - x_lo))
        c_h[fy0:fy1, fx0:fx1] = 1.85
        c_e[fy0:fy1, fx0:fx1] = 0.90

    c_h = np.clip(c_h, 0.0, 2.5)
    c_e = np.clip(c_e, 0.0, 2.5)
    od = c_h[..., None] * vh[None, None, :] + c_e[..., None] * ve[None, None, :] + extra_od
    rgb_01 = i0[None, None, :] * (10.0 ** (-np.clip(od, 0.0, 3.0)))

    # Add tiny realistic brightfield sensor noise
    rgb_01 = np.clip(rgb_01 + rng.normal(0.0, 0.008, size=rgb_01.shape), 0.0, 1.0)

    if blur_sigma > 0.0:
        rgb_01 = cv2.GaussianBlur(rgb_01.astype(np.float32), (0, 0), sigmaX=blur_sigma, borderType=cv2.BORDER_REFLECT)

    if add_cobalt_blob:
        # Inject FAIL-06 neon cobalt-blue artifact (passive Beer-Lambert violation)
        rgb_01[24:64, 24:64, :] = np.array([0.04, 0.10, 0.95], dtype=np.float32)

    if add_black_border:
        rgb_01[:20, :, :] = 0.0
        rgb_01[:, :16, :] = 0.0

    return np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)


class TestDownstreamParityGate(unittest.TestCase):
    """Comprehensive verification for Beer-Lambert nuclear & goblet-mucin clinical gate."""

    def test_profile_resolution_and_all_four_tracks(self) -> None:
        self.assertEqual(resolve_profile("10x").name, "10X")
        self.assertEqual(resolve_profile("4x").name, "4X")
        self.assertEqual(resolve_profile("4x->10x").name, "SR_25X")
        self.assertEqual(resolve_profile("sr_25x").name, "SR_25X")
        self.assertEqual(resolve_profile("live_view").name, "LIVE_VIEW_STUDENT")
        self.assertEqual(resolve_profile("webgpu").name, "LIVE_VIEW_STUDENT")
        self.assertEqual(set(CLINICAL_GATE_PROFILES.keys()), {"10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"})
        with self.assertRaises(ValueError):
            resolve_profile("unknown_mag_99x")

    def test_exact_pure_numpy_stats_and_patient_tost(self) -> None:
        # KS statistic: identical -> 0.0, disjoint -> 1.0
        a = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertAlmostEqual(ks_2samp_stat(a, a), 0.0, places=6)
        self.assertAlmostEqual(ks_2samp_stat([1.0, 2.0, 3.0], [10.0, 11.0, 12.0]), 1.0, places=6)
        self.assertAlmostEqual(wasserstein_1d(a, a), 0.0, places=6)
        self.assertAlmostEqual(wasserstein_1d([0.0, 0.0], [5.0, 5.0]), 5.0, places=6)

        # Patient-clustered TOST equivalence
        p_eq = {"PAT_01": [100.0, 102.0], "PAT_02": [98.0, 101.0], "PAT_03": [103.0, 99.0], "PAT_04": [100.0, 100.0]}
        r_eq = {"PAT_01": [99.0, 101.0], "PAT_02": [100.0, 102.0], "PAT_03": [101.0, 98.0], "PAT_04": [99.0, 101.0]}
        res_eq = patient_cluster_tost(p_eq, r_eq, rel_margin=0.15, n_boot=150, seed=2026)
        self.assertTrue(res_eq["applicable"])
        self.assertTrue(res_eq["tost_equivalent"])

        p_bad = {"PAT_01": [160.0], "PAT_02": [165.0], "PAT_03": [155.0], "PAT_04": [170.0]}
        res_bad = patient_cluster_tost(p_bad, r_eq, rel_margin=0.15, n_boot=150, seed=2026)
        self.assertTrue(res_bad["applicable"])
        self.assertFalse(res_bad["tost_equivalent"])

        self.assertEqual(infer_anonymous_patient_id("PAT_23_10X_champion.png"), "PAT_23")
        self.assertEqual(infer_anonymous_patient_id("val10x_2_8eec27_3840x2160.png"), "val10x_2_8eec27")

    def test_beer_lambert_od_boundary_safety_black_and_glare(self) -> None:
        # Verify I -> 0 (black WSI warp border) and I > I_0 (bright air-bubble glare) produce finite non-NaN OD
        img = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=7, add_black_border=True)
        img_glare = img.copy()
        img_glare[40:55, 220:240, :] = 255  # bright glare I > I_0 (~180)
        od = deconvolve_beer_lambert_od(img_glare, mag="10X")
        self.assertTrue(np.all(np.isfinite(od["c_h"])))
        self.assertTrue(np.all(np.isfinite(od["c_e"])))
        self.assertTrue(np.all(od["od10"] >= 0.0))
        self.assertLess(od["cobalt_artifact_frac"], 0.0002)
        # Black warp border must be excluded from tissue mask
        self.assertFalse(bool(od["m_tissue"][:15, :15].any()))

        # All-glass flat canvas must never crash or produce NaN
        flat_glass = np.full((128, 128, 3), 182, dtype=np.uint8)
        nm = extract_nuclear_morphometry(flat_glass, mag="10X")
        gm = extract_goblet_glandular_metrics(flat_glass, mag="10X")
        self.assertEqual(nm["nuclear_count"], 0)
        self.assertFalse(gm["has_vacuoles"])
        self.assertTrue(math.isfinite(nm["chromatin_rim_contrast"]))

    def test_10x_clean_virtual_he_passes_clinical_studio_gate(self) -> None:
        reals = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=100 + i) for i in range(4)]
        preds = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=200 + i) for i in range(4)]
        pids = ["PAT_01", "PAT_02", "PAT_03", "PAT_04"]
        rep = evaluate_downstream_parity(
            preds,
            reals,
            profile="10X",
            mode="unpaired",
            pred_patient_ids=pids,
            real_patient_ids=pids,
            external_metrics={"kid_phikon_v2": 0.0041},
        )
        self.assertEqual(rep["verdict"], VERDICT_PASS, msg=f"Unexpected failures: {rep['failed_checks']}")
        self.assertGreater(rep["nuclear_parity"]["nuclear_count_pred_total"], 40)
        self.assertGreater(rep["goblet_glandular_parity"]["vacuole_count_pred_total"], 8)
        self.assertGreaterEqual(rep["goblet_glandular_parity"]["mucin_vacuole_clearing_score"], 0.60)
        self.assertTrue(rep["patient_tost"]["applicable"])

    def test_4x_clean_virtual_he_passes_4x_profile(self) -> None:
        reals = [_make_gi_mucosa_phantom(256, 256, mag="4X", seed=300 + i) for i in range(3)]
        preds = [_make_gi_mucosa_phantom(256, 256, mag="4X", seed=400 + i) for i in range(3)]
        rep = evaluate_downstream_parity(
            preds,
            reals,
            profile="4X",
            mode="unpaired",
            external_metrics={"kid_phikon_v2": 0.0095},
        )
        self.assertEqual(rep["verdict"], VERDICT_PASS, msg=f"Unexpected 4X failures: {rep['failed_checks']}")
        self.assertEqual(rep["optical_mag"], "4X")

    def test_goblet_mucin_clearing_and_glandular_boundary_catch_muddy_and_blurry(self) -> None:
        clean_reals = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=10 + i, mucin_od_fill=0.04) for i in range(3)]
        muddy_preds = [
            _make_gi_mucosa_phantom(
                256,
                256,
                mag="10X",
                seed=10 + i,
                mucin_od_fill=0.34,
                mucin_chroma_bias=(0.05, 0.24, 0.02),
            )
            for i in range(3)
        ]
        rep_muddy = evaluate_downstream_parity(muddy_preds, clean_reals, profile="10X", mode="paired")
        self.assertEqual(rep_muddy["verdict"], VERDICT_REFINE)
        self.assertLess(
            rep_muddy["goblet_glandular_parity"]["mucin_vacuole_clearing_score"],
            rep_muddy["goblet_glandular_parity"]["mucin_vacuole_clearing_score_real"] - 0.15,
        )
        failed_names = {c["metric"] for c in rep_muddy["failed_checks"]}
        self.assertIn("mucin_vacuole_clearing_ratio", failed_names)

        # Blurry regression ceiling (simulating unsharpened 4X->10X bicubic SR)
        blurry_preds = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=10 + i, blur_sigma=1.8) for i in range(3)]
        rep_blur = evaluate_downstream_parity(blurry_preds, clean_reals, profile="SR_25X", mode="paired")
        self.assertEqual(rep_blur["verdict"], VERDICT_REFINE)
        blur_fails = {c["metric"] for c in rep_blur["failed_checks"]}
        self.assertIn("chromatin_rim_contrast_ratio", blur_fails)
        self.assertIn("glandular_boundary_gradient_ratio", blur_fails)
        self.assertIn("tissue_lap_var_ratio", blur_fails)

    def test_cobalt_artifact_fold_saturation_and_glass_washout_rejected(self) -> None:
        reals = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=50 + i) for i in range(2)]

        # 1. FAIL-06 Neon cobalt-blue blob
        preds_cob = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=50 + i, add_cobalt_blob=True) for i in range(2)]
        rep_cob = evaluate_downstream_parity(preds_cob, reals, profile="10X", mode="paired")
        self.assertEqual(rep_cob["verdict"], VERDICT_REFINE)
        self.assertIn("cobalt_artifact_frac_pred", {c["metric"] for c in rep_cob["failed_checks"]})

        # 2. Purple-black tissue fold saturation + H/E drift
        preds_fold = [
            _make_gi_mucosa_phantom(256, 256, mag="10X", seed=50 + i, add_tissue_fold=True, he_ch_mult=1.5)
            for i in range(2)
        ]
        rep_fold = evaluate_downstream_parity(preds_fold, reals, profile="10X", mode="paired")
        self.assertEqual(rep_fold["verdict"], VERDICT_REFINE)
        fold_fails = {c["metric"] for c in rep_fold["failed_checks"]}
        self.assertTrue("tissue_fold_saturation_excess" in fold_fails or "he_ratio_rel_err" in fold_fails)

        # 3. White-balanced glass washout (violating LAW-02 native gray glass)
        preds_wb = [
            _make_gi_mucosa_phantom(256, 256, mag="10X", seed=50 + i, glass_i0=(0.95, 0.96, 0.95))
            for i in range(2)
        ]
        rep_wb = evaluate_downstream_parity(preds_wb, reals, profile="10X", mode="paired")
        self.assertEqual(rep_wb["verdict"], VERDICT_REFINE)
        self.assertIn("glass_luma_err", {c["metric"] for c in rep_wb["failed_checks"]})

    def test_sr_25x_and_live_view_paired_hallucination_and_suite_readiness(self) -> None:
        reals = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=70 + i) for i in range(2)]
        good_sr = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=70 + i) for i in range(2)]
        rep_sr_ok = evaluate_downstream_parity(
            good_sr,
            reals,
            profile="SR_25X",
            mode="paired",
            external_metrics={
                "kid_phikon_v2": 0.0080,
                "frc_sr_band_auc": 0.24,
                "frc_hf_halluc_excess": 0.14,
                "reproj_4x_l1": 0.018,
            },
        )
        self.assertEqual(rep_sr_ok["verdict"], VERDICT_PASS, msg=f"SR unexpected fail: {rep_sr_ok['failed_checks']}")
        self.assertIsNotNone(rep_sr_ok["paired_spatial"])
        self.assertGreaterEqual(rep_sr_ok["paired_spatial"]["paired_nuclear_dice_tol2"], 0.85)

        # Hallucinated shifted nuclei + excessive FRC HF noise must fail SR_25X
        bad_sr = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=70 + i, shift_nuclei_px=9) for i in range(2)]
        rep_sr_bad = evaluate_downstream_parity(
            bad_sr,
            reals,
            profile="SR_25X",
            mode="paired",
            external_metrics={
                "frc_sr_band_auc": 0.10,
                "frc_hf_halluc_excess": 0.48,
                "reproj_4x_l1": 0.045,
            },
        )
        self.assertEqual(rep_sr_bad["verdict"], VERDICT_REFINE)
        sr_fails = {c["metric"] for c in rep_sr_bad["failed_checks"]}
        self.assertIn("paired_nuclear_dice_tol2", sr_fails)
        self.assertIn("frc_hf_halluc_excess", sr_fails)
        self.assertIn("frc_sr_band_auc", sr_fails)
        self.assertIn("reproj_4x_l1", sr_fails)

        # Live-View Student PASS vs slow FPS FAIL
        rep_live_ok = evaluate_downstream_parity(
            good_sr, reals, profile="LIVE_VIEW_STUDENT", mode="paired", external_metrics={"kid_phikon_v2": 0.0095, "fps": 54.0}
        )
        self.assertEqual(rep_live_ok["verdict"], VERDICT_PASS)
        rep_live_slow = evaluate_downstream_parity(
            good_sr, reals, profile="LIVE_VIEW_STUDENT", mode="paired", external_metrics={"fps": 12.0}
        )
        self.assertEqual(rep_live_slow["verdict"], VERDICT_REFINE)
        self.assertIn("fps", {c["metric"] for c in rep_live_slow["failed_checks"]})

        # Global Clinical Studio Readiness Gate: requires ALL 4 tracks to PASS
        suite_pass = evaluate_clinical_studio_readiness(
            {
                "10X": {"verdict": VERDICT_PASS, "passed_checks": 11, "total_checks": 11, "failed_checks": []},
                "4X": {"verdict": VERDICT_PASS, "passed_checks": 11, "total_checks": 11, "failed_checks": []},
                "SR_25X": rep_sr_ok,
                "LIVE_VIEW_STUDENT": rep_live_ok,
            }
        )
        self.assertEqual(suite_pass["verdict"], VERDICT_PASS)
        self.assertEqual(suite_pass["tracks_passed"], 4)

        suite_block = evaluate_clinical_studio_readiness(
            {
                "10X": {"verdict": VERDICT_PASS, "passed_checks": 11, "total_checks": 11, "failed_checks": []},
                "4X": {"verdict": VERDICT_PASS, "passed_checks": 11, "total_checks": 11, "failed_checks": []},
                "SR_25X": rep_sr_bad,
                "LIVE_VIEW_STUDENT": rep_live_ok,
            }
        )
        self.assertEqual(suite_block["verdict"], VERDICT_REFINE)
        self.assertEqual(suite_block["tracks_passed"], 3)
        self.assertEqual(len(suite_block["blocking_reasons"]), 1)

    def test_cli_end_to_end_dir_npy_tournament_and_suite_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred_dir = root / "pred_10x"
            real_dir = root / "real_10x"
            pred_dir.mkdir()
            real_dir.mkdir()

            reals = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=80 + i) for i in range(3)]
            preds = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=80 + i) for i in range(3)]
            for i, (p_im, r_im) in enumerate(zip(preds, reals)):
                Image.fromarray(p_im).save(pred_dir / f"PAT_0{i+1}_virtual.png")
                Image.fromarray(r_im).save(real_dir / f"PAT_0{i+1}_real.png")

            # Tournament JSON with passing 10X KID
            t_json = root / "leaderboard.json"
            t_json.write_text(
                json.dumps(
                    {
                        "rankings": [
                            {
                                "run_id": "wave5_10x_cand",
                                "primary_kid": 0.0042,
                                "tissue_lap_var_ratio": 1.01,
                                "glass_luma_err": 0.004,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            out_json = root / "report_10x.json"
            out_md = root / "report_10x.md"
            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                rc = downstream_parity_main(
                    [
                        "--profile",
                        "10X",
                        "--mode",
                        "unpaired",
                        "--pred-dir",
                        str(pred_dir),
                        "--real-dir",
                        str(real_dir),
                        "--tournament-json",
                        str(t_json),
                        "--run-id",
                        "wave5_10x_cand",
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                        "--strict-exit",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf_ok.getvalue())["verdict"], VERDICT_PASS)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], VERDICT_PASS)
            self.assertIn("PASS_CLINICAL_STUDIO", out_md.read_text(encoding="utf-8"))

            # Memmap .npy bank + strict-exit returning 2 when failing (blurry SR)
            blur_npy = root / "blur_sr.npy"
            real_npy = root / "real_sr.npy"
            np.save(blur_npy, np.stack([cv2.GaussianBlur(r, (0, 0), 1.9) for r in reals], axis=0))
            np.save(real_npy, np.stack(reals, axis=0))
            out_sr = root / "report_sr.json"
            buf_sr = io.StringIO()
            with contextlib.redirect_stdout(buf_sr):
                rc_fail = downstream_parity_main(
                    [
                        "--profile",
                        "SR_25X",
                        "--mode",
                        "paired",
                        "--pred-npy",
                        str(blur_npy),
                        "--real-npy",
                        str(real_npy),
                        "--out-json",
                        str(out_sr),
                        "--strict-exit",
                    ]
                )
            self.assertEqual(rc_fail, 2)
            rep_sr = json.loads(out_sr.read_text(encoding="utf-8"))
            self.assertEqual(rep_sr["verdict"], VERDICT_REFINE)

            # Suite manifest CLI test
            manifest = root / "suite.json"
            manifest.write_text(
                json.dumps({"10X": str(out_json), "SR_25X": str(out_sr)}),
                encoding="utf-8",
            )
            out_suite = root / "suite_verdict.json"
            buf_suite = io.StringIO()
            with contextlib.redirect_stdout(buf_suite):
                rc_suite = downstream_parity_main(
                    ["--suite-manifest", str(manifest), "--out-json", str(out_suite), "--strict-exit"]
                )
            self.assertEqual(rc_suite, 2)
            suite_res = json.loads(out_suite.read_text(encoding="utf-8"))
            self.assertEqual(suite_res["verdict"], VERDICT_REFINE)


if __name__ == "__main__":
    unittest.main()
