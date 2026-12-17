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
    compute_cross_patient_prdc_auth,
    compute_planar_cubical_betti1_loops,
    compute_prototype_jsd,
    debiased_unbalanced_sinkhorn,
    deconvolve_beer_lambert_od,
    detect_rbc_mask_from_tho,
    evaluate_clinical_studio_readiness,
    evaluate_downstream_parity,
    extract_goblet_glandular_metrics,
    extract_nuclear_morphometry,
    extract_rbc_eosin_fidelity,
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

    def test_cross_patient_prdc_auth_mode_collapse_and_memorization(self) -> None:
        rng = np.random.default_rng(2026)
        dim = 24
        # 3 distinct histological phenotype centers across 4 patients
        c0 = np.zeros(dim); c0[:8] = 1.0
        c1 = np.zeros(dim); c1[8:16] = 1.0
        c2 = np.zeros(dim); c2[16:] = 1.0
        centers = [c0, c1, c2]
        strata_names = ["G1_goblet_crypt", "G3_dense_inflammatory", "G4_muscularis_fibrous"]

        real_list, real_pids, real_strata = [], [], []
        gen_ok_list, gen_pids = [], []
        gen_collapse_list = []
        train_list, train_pids = [], []

        for p_idx in range(4):
            pid = f"PAT_0{p_idx + 1}"
            tpid = f"PAT_T{p_idx + 1}"
            for s_idx, ctr in enumerate(centers):
                n_s = 6 if s_idx < 2 else 4  # rare muscularis stratum
                for _ in range(n_s):
                    real_list.append(ctr + rng.normal(0.0, 0.14, size=dim))
                    real_pids.append(pid)
                    real_strata.append(strata_names[s_idx])
                    gen_ok_list.append(ctr + rng.normal(0.0, 0.14, size=dim))
                    gen_pids.append(pid)
                    # Mode collapse: concentrates exclusively on c0 (drops inflammatory & muscularis!)
                    gen_collapse_list.append(c0 + rng.normal(0.0, 0.08, size=dim))
                    # Train reference sits on slightly shifted patient cohort
                    train_list.append(ctr + rng.normal(0.0, 0.14, size=dim))
                    train_pids.append(tpid)

        rf = np.stack(real_list, axis=0)
        gf_ok = np.stack(gen_ok_list, axis=0)
        gf_col = np.stack(gen_collapse_list, axis=0)
        tf = np.stack(train_list, axis=0)

        res_ok = compute_cross_patient_prdc_auth(
            rf, gf_ok, real_patients=real_pids, gen_patients=gen_pids,
            k=5, train_feats=tf, train_patients=train_pids, real_strata=real_strata,
        )
        self.assertGreaterEqual(res_ok["cp_precision"], 0.85)
        self.assertGreaterEqual(res_ok["cp_coverage"], 0.80)
        self.assertFalse(res_ok["minority_mode_collapse_warning"])
        self.assertEqual(res_ok["mode_diagnosis"], "healthy_parity")

        # Mode collapse: high precision, collapsed coverage + minority veto triggered!
        res_col = compute_cross_patient_prdc_auth(
            rf, gf_col, real_patients=real_pids, gen_patients=gen_pids,
            k=5, real_strata=real_strata,
        )
        self.assertGreaterEqual(res_col["cp_precision"], 0.90)
        self.assertLess(res_col["cp_coverage"], 0.50)
        self.assertTrue(res_col["minority_mode_collapse_warning"])
        self.assertLess(res_col["per_stratum_coverage"]["G4_muscularis_fibrous"], 0.10)

        # Memorization check: exact copy of train_feats yields auth_pct == 0.0
        res_mem = compute_cross_patient_prdc_auth(
            rf, tf, real_patients=real_pids, gen_patients=train_pids,
            k=5, train_feats=tf, train_patients=train_pids,
        )
        self.assertAlmostEqual(res_mem["auth_pct"], 0.0, places=4)

        # BUG-PRDC-01 regression: severe patient skew (15.4x [77,50,33,22,5] & 95:5) on i.i.d.
        # same-distribution draws must stay calibrated near cp_density ~= 1.0 (not 7.6x-15x!)
        skew_counts = [77, 50, 33, 22, 5]
        skew_centers = rng.normal(size=(5, 16)) * 0.4
        r_sk = np.vstack([skew_centers[i] + rng.normal(scale=0.25, size=(n, 16)) for i, n in enumerate(skew_counts)])
        g_sk = np.vstack([skew_centers[i] + rng.normal(scale=0.25, size=(n, 16)) for i, n in enumerate(skew_counts)])
        p_sk = sum([[f"PS{i}"] * n for i, n in enumerate(skew_counts)], [])
        res_skew = compute_cross_patient_prdc_auth(r_sk, g_sk, real_patients=p_sk, gen_patients=p_sk, k=5)
        self.assertGreaterEqual(res_skew["cp_density"], 0.80)
        self.assertLessEqual(res_skew["cp_density"], 1.25)

        c95 = rng.normal(size=(2, 16)) * 0.4
        r95 = np.vstack([c95[0] + rng.normal(scale=0.25, size=(95, 16)), c95[1] + rng.normal(scale=0.25, size=(5, 16))])
        g95 = np.vstack([c95[0] + rng.normal(scale=0.25, size=(95, 16)), c95[1] + rng.normal(scale=0.25, size=(5, 16))])
        p95 = ["P0"] * 95 + ["P1"] * 5
        res_95 = compute_cross_patient_prdc_auth(r95, g95, real_patients=p95, gen_patients=p95, k=5)
        self.assertGreaterEqual(res_95["cp_density"], 0.78)
        self.assertLessEqual(res_95["cp_density"], 1.25)

        # Wired into evaluate_downstream_parity: mode collapse must fail gate even on crisp images!
        reals = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=30 + i) for i in range(2)]
        rep_col = evaluate_downstream_parity(
            reals, reals, profile="10X", mode="unpaired",
            pred_feats=gf_col, real_feats=rf, real_strata=real_strata,
        )
        self.assertEqual(rep_col["verdict"], VERDICT_REFINE)
        fail_names = {c["metric"] for c in rep_col["failed_checks"]}
        self.assertIn("cp_coverage", fail_names)
        self.assertIn("minority_stratum_coverage", fail_names)

    def test_debiased_unbalanced_sinkhorn_and_prototype_jsd(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.normal(size=(30, 16))
        y_near = x + rng.normal(scale=0.10, size=(30, 16))
        y_far = rng.normal(loc=2.0, scale=0.3, size=(30, 16))

        s_xx = debiased_unbalanced_sinkhorn(x, x)
        s_xy = debiased_unbalanced_sinkhorn(x, y_near)
        s_yx = debiased_unbalanced_sinkhorn(y_near, x)
        s_xf = debiased_unbalanced_sinkhorn(x, y_far)

        self.assertLess(s_xx, 1e-7)
        self.assertAlmostEqual(s_xy, s_yx, places=6)
        self.assertGreater(s_xy, 0.0)
        self.assertGreater(s_xf, s_xy * 5.0)

        # Prototype JSD: 0 for identical distributions, elevated when a mode disappears
        protos = np.eye(4, 16)
        p_same = compute_prototype_jsd(x, x, protos)
        self.assertAlmostEqual(p_same["prototype_jsd"], 0.0, places=5)
        c_real = np.vstack([np.tile(protos[0], (10, 1)), np.tile(protos[1], (10, 1))])
        c_drop = np.tile(protos[0], (20, 1))
        p_drop = compute_prototype_jsd(c_real, c_drop, protos)
        self.assertGreater(p_drop["prototype_jsd"], 0.15)

    def test_planar_cubical_betti1_crypt_rings_and_glass_artifact_veto(self) -> None:
        # 1. Exact pixel Union-Find vs fast level-set tree on closed & broken ring
        yy, xx = np.ogrid[:64, :64]
        rad = np.hypot(yy - 32, xx - 32)
        ring = ((rad >= 10) & (rad <= 15)).astype(np.float32) * 0.75
        _, st_ex = compute_planar_cubical_betti1_loops(ring, min_persistence=0.15, exact_pixel=True, smooth_sigma=0.0)
        _, st_fs = compute_planar_cubical_betti1_loops(ring, min_persistence=0.15, exact_pixel=False, smooth_sigma=0.0)
        self.assertEqual(st_ex["betti1_persistent_count"], 1.0)
        self.assertEqual(st_fs["betti1_persistent_count"], 1.0)
        self.assertAlmostEqual(st_ex["betti1_max_persistence"], st_fs["betti1_max_persistence"], delta=0.03)

        broken = ring.copy()
        broken[30:35, 42:52] = 0.0
        _, st_br = compute_planar_cubical_betti1_loops(broken, min_persistence=0.15, exact_pixel=False, smooth_sigma=0.0)
        self.assertEqual(st_br["betti1_persistent_count"], 0.0)

        # 2. Clean GI phantom has crypt rings and 0 glass rings; injecting a purple dust ring on open glass fails gate
        clean = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=91)
        rep_clean = evaluate_downstream_parity([clean], [clean], profile="10X", mode="paired")
        self.assertEqual(rep_clean["verdict"], VERDICT_PASS)
        self.assertGreater(rep_clean["topology_parity"]["betti1_crypt_count_pred_total"], 0)
        self.assertEqual(rep_clean["topology_parity"]["betti1_glass_artifact_mean_pred"], 0.0)

        # Inject a hollow purple dust-bloom ring right in the open left glass margin (x in [4..28], y in [90..114])
        glass_ring = clean.copy()
        gy, gx = np.ogrid[:256, :256]
        gr = np.hypot(gy - 102, gx - 16)
        halo = (gr >= 5.0) & (gr <= 8.5)
        glass_ring[halo] = np.array([58, 42, 115], dtype=np.uint8)
        rep_ring = evaluate_downstream_parity([glass_ring], [clean], profile="10X", mode="paired")
        self.assertEqual(rep_ring["verdict"], VERDICT_REFINE)
        self.assertGreaterEqual(rep_ring["topology_parity"]["betti1_glass_artifact_mean_pred"], 1.0)
        self.assertIn("betti1_glass_artifact_mean_pred", {c["metric"] for c in rep_ring["failed_checks"]})

    def test_hc04_rbc_eosin_fidelity_tho_qband_and_false_purple_veto(self) -> None:
        # Build paired unstained THÔ + Virtual H&E phantoms with capillary RBCs + achromatic lymphocytes
        base_he = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=55)
        # Synthetic dry THÔ: gray glass (~180), neutral gray tissue (~130), and RBC cluster with heme Q-band (R > G, B)
        tho = np.full((256, 256, 3), 180, dtype=np.uint8)
        tho[15:241, 33:223, :] = 132
        yy, xx = np.ogrid[:256, :256]
        rbc_blob = ((yy - 128) ** 2 + (xx - 128) ** 2) <= 10 * 10
        # Hemoglobin Q-band transmittance on THÔ: R=135, G=96, B=92 -> Delta_heme >> 0.035
        tho[rbc_blob] = np.array([135, 96, 92], dtype=np.uint8)
        # Achromatic lymphocyte on THÔ (R=G=B=95) and yellow Rayleigh collagen (R≈G>B): must NOT be flagged as RBC!
        lymph_blob = ((yy - 128) ** 2 + (xx - 85) ** 2) <= 8 * 8
        tho[lymph_blob] = np.array([95, 95, 95], dtype=np.uint8)
        collagen_blob = ((yy - 128) ** 2 + (xx - 170) ** 2) <= 8 * 8
        tho[collagen_blob] = np.array([134, 130, 96], dtype=np.uint8)

        detected_rbc = detect_rbc_mask_from_tho(tho, mag="10X")
        self.assertGreater(int((detected_rbc & rbc_blob).sum()), 200)
        self.assertEqual(int((detected_rbc & lymph_blob).sum()), 0)
        self.assertEqual(int((detected_rbc & collagen_blob).sum()), 0)

        # BUG-PRDC-02 regression: very dark uint8 tile (max <= 2) must divide by 255, yielding 0 FP RBC px
        dark_u8 = np.zeros((64, 64, 3), dtype=np.uint8)
        dark_u8[16:48, 16:48, 0] = 2
        self.assertEqual(int(detect_rbc_mask_from_tho(dark_u8, mag="10X").sum()), 0)
        dark_he_res = extract_rbc_eosin_fidelity(
            np.zeros((64, 64), dtype=np.float32),
            np.full((64, 64), 0.6, dtype=np.float32),
            he_rgb_01=dark_u8,
            mag="10X",
        )
        self.assertFalse(dark_he_res["has_rbc_regions"])
        self.assertEqual(dark_he_res["rbc_px"], 0)

        # PASS case: Grade-1 bright red-orange Eosin RBCs (high C_E, low C_H)
        spec = MACENKO_PROFILES["10X"]
        vh = np.asarray(spec["v_h"], dtype=np.float64); vh /= np.linalg.norm(vh)
        ve = np.asarray(spec["v_e"], dtype=np.float64); ve /= np.linalg.norm(ve)
        i0 = np.asarray(spec["i0_ref"], dtype=np.float64)
        eosin_rgb = np.clip(np.round(i0 * (10.0 ** (-(0.02 * vh + 0.85 * ve))) * 255.0), 0, 255).astype(np.uint8)
        purple_rgb = np.clip(np.round(i0 * (10.0 ** (-(0.85 * vh + 0.12 * ve))) * 255.0), 0, 255).astype(np.uint8)

        he_good = base_he.copy()
        he_good[rbc_blob] = eosin_rgb
        rep_good = evaluate_downstream_parity([he_good], [he_good], profile="10X", mode="paired", pred_tho_images=[tho])
        self.assertEqual(rep_good["verdict"], VERDICT_PASS, msg=f"Unexpected HC-04 fail: {rep_good['failed_checks']}")
        self.assertTrue(rep_good["rbc_eosin_parity"]["has_rbc_regions"])
        self.assertEqual(rep_good["rbc_eosin_parity"]["false_purple_rbc_frac"], 0.0)
        self.assertGreaterEqual(rep_good["rbc_eosin_parity"]["rbc_eosin_dominance"], 3.5)

        # FAIL case: RBCs mis-stained purple Hematoxylin -> HC-04 rejects immediately!
        he_bad = base_he.copy()
        he_bad[rbc_blob] = purple_rgb
        od_bad = deconvolve_beer_lambert_od(he_bad, mag="10X")
        rbc_bad_st = extract_rbc_eosin_fidelity(od_bad["c_h"], od_bad["c_e"], tho_rgb_01=tho, mag="10X")
        self.assertGreater(rbc_bad_st["false_purple_rbc_frac"], 0.90)

        rep_bad = evaluate_downstream_parity([he_bad], [he_good], profile="10X", mode="paired", pred_tho_images=[tho])
        self.assertEqual(rep_bad["verdict"], VERDICT_REFINE)
        bad_fails = {c["metric"] for c in rep_bad["failed_checks"]}
        self.assertIn("false_purple_rbc_frac", bad_fails)
        self.assertIn("rbc_eosin_dominance", bad_fails)

        # CLI E2E check with --pred-feats, --real-feats, --pred-tho-dir
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_dir, r_dir, t_dir = root / "p", root / "r", root / "t"
            p_dir.mkdir(); r_dir.mkdir(); t_dir.mkdir()
            Image.fromarray(he_good).save(p_dir / "PAT_01_v.png")
            Image.fromarray(he_good).save(r_dir / "PAT_01_r.png")
            Image.fromarray(tho).save(t_dir / "PAT_01_t.png")

            rng = np.random.default_rng(7)
            feats = rng.normal(size=(24, 16))
            np.save(root / "pf.npy", feats)
            np.save(root / "rf.npy", feats + rng.normal(scale=0.05, size=(24, 16)))
            out_j, out_m = root / "cli_out.json", root / "cli_out.md"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = downstream_parity_main(
                    [
                        "--profile", "10X", "--mode", "paired",
                        "--pred-dir", str(p_dir), "--real-dir", str(r_dir),
                        "--pred-tho-dir", str(t_dir),
                        "--pred-feats", str(root / "pf.npy"),
                        "--real-feats", str(root / "rf.npy"),
                        "--out-json", str(out_j), "--out-md", str(out_m),
                        "--strict-exit",
                    ]
                )
            self.assertEqual(rc, 0)
            rep_cli = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertEqual(rep_cli["verdict"], VERDICT_PASS)
            self.assertIsNotNone(rep_cli["topology_parity"])
            self.assertTrue(rep_cli["rbc_eosin_parity"]["has_rbc_regions"])
            self.assertIsNotNone(rep_cli["unpaired_manifold_parity"])
            md_txt = out_m.read_text(encoding="utf-8")
            self.assertIn("Planar Betti-1 Crypt Topology", md_txt)
            self.assertIn("HC-04 Extravasated RBC Eosin Fidelity", md_txt)
            self.assertIn("Cross-Patient PRDC & Debiased UOT", md_txt)


if __name__ == "__main__":
    unittest.main()
