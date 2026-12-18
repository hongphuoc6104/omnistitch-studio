"""NX9 Empirical Noise-Floor, Optical DOF Ceiling & Live-View Gate Calibration Tests.

Covers GATE-CAL-01..04 & GATE-CAL-06 from
``docs_nckh/research/neon_xhigh/NX9_GATE_EMPIRICAL_FLOOR_CALIBRATION.md``:
  1. Disjoint-patient Real-vs-Real Oracle KID floor + val/test split thresholds
     (4X_test Real H&E 0.01110 & 10X Champ 0.00756 pass; degraded models rejected).
  2. Cross-capture SR_25X 1.0-offset HF excess (passes zero-hallucination 1.5 px
     elastic cover-glass warp, rejects RRDB checkerboard & v31 over-smoothing).
  3. Strict separation of same-capture ``reproj_4x_l1 <= 0.030`` vs cross-capture
     ``reproj_4x_cross_capture_l1 <= 0.125`` across ``sr_eval_metrics``,
     ``downstream_parity``, and ``suite_gate_runner``.
  4. Resolution- & runtime-pinned ``LIVE_VIEW_STUDENT`` throughput (L4 eager 720p/1080p/384ms)
     + uncompromised sharpness gate (``tissue_lap_var_ratio in [0.75, 1.25]``).
  5. ``GATE-CAL-06`` shared-patient unpaired diagonal symmetry in
     ``tournament.patient_cluster_kid_ci`` & ``suite_gate_runner._patient_cluster_paired_kid_delta_ci``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch

from tests.test_he_cut_downstream_parity import _make_gi_mucosa_phantom
from tools.vs_methods.he_cut.downstream_parity import (
    CLINICAL_GATE_PROFILES,
    MACENKO_PROFILES,
    VERDICT_PASS,
    VERDICT_REFINE,
    compute_disjoint_patient_oracle_kid,
    evaluate_clinical_gate,
    evaluate_downstream_parity,
    load_external_metrics_from_json,
    resolve_effective_kid_threshold,
)
from tools.vs_methods.he_cut.sr_eval_metrics import (
    cohort_frc_hf_power_excess,
    compute_cross_frc,
    compute_optical_reproj_and_lapvar,
    evaluate_isotopic_triplet,
)
from tools.vs_methods.he_cut.suite_gate_runner import (
    _patient_cluster_paired_kid_delta_ci,
    evaluate_cross_mag_color_continuity,
    evaluate_single_track,
    evaluate_track_sr_metrics,
    evaluate_track_tournament_kid,
)
from tools.vs_methods.he_cut.tournament import kid_bootstrap_ci, patient_cluster_kid_ci
from tools.vs_methods.he_cut.unpaired_prdc_topo import compute_cross_patient_prdc_auth


def _elastic_warp(img_u8: np.ndarray, sigma_disp_px: float, corr_len_px: float = 36.0, seed: int = 11) -> np.ndarray:
    h, w = img_u8.shape[:2]
    rng = np.random.default_rng(seed)
    dx = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigmaX=corr_len_px)
    dy = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigmaX=corr_len_px)
    dx -= dx.mean()
    dy -= dy.mean()
    rms = math.sqrt(float(np.mean(dx * dx + dy * dy)))
    scale = sigma_disp_px / max(rms, 1e-8)
    dx *= scale
    dy *= scale
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    return cv2.remap(
        img_u8,
        np.clip(xx + dx, 0, w - 1),
        np.clip(yy + dy, 0, h - 1),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


class TestNX9GateCalibration(unittest.TestCase):
    """Verify NX9 empirical noise-floor, optical DOF & live-view gate calibrations."""

    def test_gate_cal_01_disjoint_patient_oracle_kid_and_split_thresholds(self) -> None:
        rng = np.random.default_rng(2026)
        dim = 64
        counts = [30, 22, 16, 12, 4]
        pat_centers = rng.normal(0.0, 0.70, size=(len(counts), dim))
        real_feats = np.vstack(
            [pat_centers[i] + rng.normal(0.0, 0.20, size=(n, dim)) for i, n in enumerate(counts)]
        )
        real_pids = sum([[f"PAT_0{i+1}"] * n for i, n in enumerate(counts)], [])

        # 1. Stratified pooled 50/50 patch split across shared patients cancels u_p -> ~0.0,
        #    whereas disjoint-patient oracle captures the true inter-patient biological variance floor!
        idx_a, idx_b = [], []
        offset = 0
        for n in counts:
            half_n = n // 2
            idx_a.extend(range(offset, offset + half_n))
            idx_b.extend(range(offset + half_n, offset + n))
            offset += n
        pooled = kid_bootstrap_ci(
            torch.from_numpy(real_feats[idx_a]),
            torch.from_numpy(real_feats[idx_b]),
            n_boot=100,
            seed=2026,
        )["kid"]
        oracle = compute_disjoint_patient_oracle_kid(real_feats, real_pids, seed=2026)
        self.assertTrue(oracle["applicable"])
        self.assertTrue(oracle["exact_enumeration"])
        self.assertEqual(oracle["n_patients"], 5)
        self.assertEqual(oracle["n_bipartitions"], 10)
        # Stratified pooled split across shared patients cancels u_p (zero/negative finite-cluster bias),
        # whereas disjoint-patient oracle cleanly surfaces the positive inter-patient biological floor.
        self.assertLess(pooled, 0.01)
        self.assertGreater(oracle["oracle_kid_median"], 0.05)
        self.assertGreater(oracle["oracle_kid_median"] - pooled, 0.05)

        # Edge cases: C < 4 not applicable, NaN raises ValueError
        c3 = compute_disjoint_patient_oracle_kid(real_feats[:40], ["P1"] * 15 + ["P2"] * 15 + ["P3"] * 10)
        self.assertFalse(c3["applicable"])
        bad_f = real_feats.copy()
        bad_f[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_disjoint_patient_oracle_kid(bad_f, real_pids)

        # 2. Static val/test fallbacks & adaptive oracle clamping
        p10 = CLINICAL_GATE_PROFILES["10X"]
        p4 = CLINICAL_GATE_PROFILES["4X"]
        self.assertAlmostEqual(resolve_effective_kid_threshold(p10, eval_split="val")["threshold"], 0.0105, places=6)
        self.assertAlmostEqual(resolve_effective_kid_threshold(p10, eval_split="test")["threshold"], 0.0090, places=6)
        self.assertAlmostEqual(resolve_effective_kid_threshold(p4, eval_split="val")["threshold"], 0.0175, places=6)
        self.assertAlmostEqual(resolve_effective_kid_threshold(p4, eval_split="test")["threshold"], 0.0155, places=6)

        # Adaptive oracle clamps monotonically in [static_split_ceiling, abs_cap] (#730.2a):
        # High-variance cohort loosens up to abs_cap; low oracle NEVER tightens below static ceiling!
        cal_hi = resolve_effective_kid_threshold(p4, eval_split="val", oracle_kid_median=0.050)
        self.assertEqual(cal_hi["source"], "disjoint_patient_oracle")
        self.assertAlmostEqual(cal_hi["threshold"], 0.0200, places=6)
        cal_lo = resolve_effective_kid_threshold(p10, eval_split="test", oracle_kid_median=0.0005)
        self.assertEqual(cal_lo["source"], "static_test_floor_clamped")
        self.assertAlmostEqual(cal_lo["threshold"], 0.0090, places=6)
        cal_val_lo = resolve_effective_kid_threshold(p10, eval_split="val", oracle_kid_median=0.0050)
        self.assertEqual(cal_val_lo["source"], "static_val_floor_clamped")
        self.assertAlmostEqual(cal_val_lo["threshold"], 0.0105, places=6)
        cal_mid = resolve_effective_kid_threshold(p10, eval_split="val", oracle_kid_median=0.0062)
        self.assertEqual(cal_mid["source"], "disjoint_patient_oracle")
        self.assertAlmostEqual(cal_mid["threshold"], round(1.45 * 0.0062 + 0.0025, 6), places=6)

        # 3. Empirical calibration sanity on real CTU_P numbers:
        #    4X_test Real H&E (0.01110) & wiseft_4x_v52 (0.01588 val) PASS; v51_fd (0.02677) FAILS!
        #    10X Champ v3_5k (0.00756 test / 0.00803 val) PASSES; v51_best (0.01254) FAILS!
        im4 = [_make_gi_mucosa_phantom(256, 256, mag="4X", seed=10 + i) for i in range(2)]
        rep_4x_real = evaluate_downstream_parity(
            im4, im4, profile="4X", mode="unpaired", eval_split="test", external_metrics={"kid_phikon_v2": 0.01110}
        )
        self.assertEqual(rep_4x_real["verdict"], VERDICT_PASS)
        rep_4x_champ = evaluate_downstream_parity(
            im4, im4, profile="4X", mode="unpaired", eval_split="val", external_metrics={"kid_phikon_v2": 0.01588}
        )
        self.assertEqual(rep_4x_champ["verdict"], VERDICT_PASS)
        rep_4x_weak = evaluate_downstream_parity(
            im4, im4, profile="4X", mode="unpaired", eval_split="val", external_metrics={"kid_phikon_v2": 0.02677}
        )
        self.assertEqual(rep_4x_weak["verdict"], VERDICT_REFINE)
        self.assertIn("kid_phikon_v2", {c["metric"] for c in rep_4x_weak["failed_checks"]})

        im10 = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=20 + i) for i in range(2)]
        rep_10x_champ = evaluate_downstream_parity(
            im10, im10, profile="10X", mode="unpaired", eval_split="test", external_metrics={"kid_phikon_v2": 0.00756}
        )
        self.assertEqual(rep_10x_champ["verdict"], VERDICT_PASS)
        rep_10x_weak = evaluate_downstream_parity(
            im10, im10, profile="10X", mode="unpaired", eval_split="val", external_metrics={"kid_phikon_v2": 0.01254}
        )
        self.assertEqual(rep_10x_weak["verdict"], VERDICT_REFINE)
        self.assertIn("kid_phikon_v2", {c["metric"] for c in rep_10x_weak["failed_checks"]})

        # 4. suite_gate_runner.evaluate_track_tournament_kid exports disjoint_patient_oracle automatically
        t_res = evaluate_track_tournament_kid(
            pred_feats=real_feats + rng.normal(0.0, 0.02, size=real_feats.shape),
            real_feats=real_feats,
            pred_patients=real_pids,
            real_patients=real_pids,
            n_boot=50,
            seed=2026,
        )
        self.assertIn("disjoint_patient_oracle", t_res["phikon_v2"])
        self.assertIn("kid_oracle_disjoint_median", t_res["external_metrics_patch"])
        self.assertAlmostEqual(
            t_res["external_metrics_patch"]["kid_oracle_disjoint_median"],
            oracle["oracle_kid_median"],
            places=6,
        )

    def test_gate_cal_02_sr_1_0_offset_nyquist_elastic_warp_vs_checkerboard_and_sharpness(self) -> None:
        sr_prof = CLINICAL_GATE_PROFILES["SR_25X"]
        # Uncompromised sharpness invariant + 1.0-offset calibrated HF ceiling
        self.assertEqual(sr_prof.tissue_lap_var_ratio_range, (0.85, 1.25))
        self.assertAlmostEqual(sr_prof.max_frc_hf_halluc_excess, 1.35, places=5)
        self.assertAlmostEqual(sr_prof.max_frc_hf_power_excess, 0.35, places=5)

        ref = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=41)
        warped = _elastic_warp(ref, sigma_disp_px=1.5, corr_len_px=32.0, seed=42)
        frc_warp = compute_cross_frc(warped, ref)
        self.assertIn("frc_hf_power_ratio", frc_warp)
        self.assertIn("frc_hf_power_excess", frc_warp)
        # Zero-hallucination 1.5 px elastic warp violates old 0.25 gate, yet passes calibrated 1.35 / 0.35!
        self.assertGreater(frc_warp["frc_hf_halluc_excess"], 0.25)
        self.assertLessEqual(frc_warp["frc_hf_halluc_excess"], 1.35)
        self.assertLessEqual(frc_warp["frc_hf_power_excess"], 0.35)

        # RRDB-style high-frequency ringing / Mie-grit texture inside [0.20, 0.45] cyc/px MUST be caught!
        rng_hf = np.random.default_rng(99)
        hf_noise = rng_hf.normal(0.0, 38.0, size=ref.shape).astype(np.float32)
        noisy_cb = np.clip(ref.astype(np.float32) + hf_noise, 0, 255).astype(np.uint8)
        frc_cb = compute_cross_frc(noisy_cb, ref)
        self.assertGreater(frc_cb["frc_hf_halluc_excess"], 1.35)
        self.assertGreater(frc_cb["frc_hf_power_excess"], 0.35)

        rep_cb = evaluate_downstream_parity(
            [ref],
            [ref],
            profile="SR_25X",
            mode="paired",
            sr_capture_mode="cross_capture",
            external_metrics={
                "frc_hf_halluc_excess": frc_cb["frc_hf_halluc_excess"],
                "frc_hf_power_excess": frc_cb["frc_hf_power_excess"],
                "reproj_4x_l1": 0.018,
                "reproj_4x_cross_capture_l1": 0.105,
                "nuclear_density_corr_32": 0.78,
                "white_area_dice_tol2": 0.78,
            },
        )
        self.assertEqual(rep_cb["verdict"], VERDICT_REFINE)
        cb_fails = {c["metric"] for c in rep_cb["failed_checks"]}
        self.assertIn("frc_hf_halluc_excess", cb_fails)
        self.assertIn("frc_hf_power_excess", cb_fails)

        # Over-smoothed v31-like SR MUST still fail tissue_lap_var_ratio even with low HF_ex!
        blurry = cv2.GaussianBlur(ref, (0, 0), sigmaX=1.7)
        rep_blur = evaluate_downstream_parity(
            [blurry],
            [ref],
            profile="SR_25X",
            mode="paired",
            sr_capture_mode="cross_capture",
            external_metrics={"frc_hf_halluc_excess": 0.16, "frc_hf_power_excess": 0.0, "reproj_4x_l1": 0.015},
        )
        self.assertEqual(rep_blur["verdict"], VERDICT_REFINE)
        self.assertIn("tissue_lap_var_ratio", {c["metric"] for c in rep_blur["failed_checks"]})

    def test_gate_cal_03_same_capture_vs_cross_capture_reproj_4x_strict_separation(self) -> None:
        ref = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=51)
        lr4 = cv2.resize(cv2.GaussianBlur(ref, (0, 0), 1.10), (102, 102), interpolation=cv2.INTER_AREA)

        opt = compute_optical_reproj_and_lapvar(ref, img_ref_10x=ref, img_4x_champ=lr4)
        self.assertIn("reproj_4x_same_capture_l1", opt)
        self.assertIn("reproj_4x_cross_capture_l1", opt)
        self.assertEqual(opt["reproj_4x_same_capture_l1"], opt["reproj_4x_vs_4x_champ_l1"])
        self.assertEqual(opt["reproj_4x_cross_capture_l1"], opt["reproj_4x_vs_arm_c_l1"])

        trip = evaluate_isotopic_triplet(ref, ref, ref, pred_4x_native=lr4)
        self.assertEqual(trip["sr_capture_mode"], "cross_capture")
        self.assertIn("delta_frc_hf_power_excess", trip["sr_gain_b_minus_a"])

        # load_external_metrics_from_json must NEVER map Arm-C (~0.11) into same-capture reproj_4x_l1!
        with tempfile.TemporaryDirectory() as tmp:
            j_both = Path(tmp) / "sr_both.json"
            j_both.write_text(
                json.dumps(
                    {
                        "arm_b": {
                            "frc_vs_c": {"frc_hf_halluc_excess": 0.91, "frc_hf_power_excess": 0.0, "frc_sr_band_auc": 0.025},
                            "morph_vs_c": {"nuclear_density_corr_32": 0.77, "white_area_dice_tol2": 0.79},
                            "optics": {
                                "reproj_4x_vs_4x_champ_l1": 0.019,
                                "reproj_4x_vs_arm_c_l1": 0.111,
                                "squirrel_rsp_4x": 0.92,
                            },
                        },
                        "sr_gain_b_minus_a": {"delta_frc_sr_band_auc": 0.006},
                    }
                ),
                encoding="utf-8",
            )
            ext_both = load_external_metrics_from_json(sr_eval_json=j_both)
            self.assertAlmostEqual(ext_both["reproj_4x_l1"], 0.019, places=5)
            self.assertAlmostEqual(ext_both["reproj_4x_cross_capture_l1"], 0.111, places=5)
            self.assertEqual(ext_both["sr_capture_mode"], "cross_capture")

            j_cross_only = Path(tmp) / "sr_cross_only.json"
            j_cross_only.write_text(
                json.dumps({"arm_b": {"optics": {"reproj_4x_vs_arm_c_l1": 0.111}}}),
                encoding="utf-8",
            )
            ext_cross = load_external_metrics_from_json(sr_eval_json=j_cross_only)
            self.assertNotIn("reproj_4x_l1", ext_cross)
            self.assertAlmostEqual(ext_cross["reproj_4x_cross_capture_l1"], 0.111, places=5)

        # evaluate_track_sr_metrics without pred_4x_images must NOT alias Arm-C into reproj_4x_l1
        sr_no_4x = evaluate_track_sr_metrics([ref], [ref], pred_4x_images=None)
        self.assertNotIn("reproj_4x_l1", sr_no_4x["external_metrics_patch"])
        self.assertIn("reproj_4x_cross_capture_l1", sr_no_4x["external_metrics_patch"])

        # Cross-capture SR passes realistic physical envelope & rejects bad r32 or excessive cross-capture L1
        rep_ok = evaluate_downstream_parity(
            [ref],
            [ref],
            profile="SR_25X",
            mode="paired",
            sr_capture_mode="cross_capture",
            external_metrics=ext_both,
        )
        self.assertEqual(rep_ok["verdict"], VERDICT_PASS, msg=f"Unexpected fail: {rep_ok['failed_checks']}")
        self.assertEqual(rep_ok["sr_capture_mode"], "cross_capture")

        ext_bad = dict(ext_both)
        ext_bad["nuclear_density_corr_32"] = 0.52
        ext_bad["reproj_4x_cross_capture_l1"] = 0.185
        rep_bad = evaluate_downstream_parity(
            [ref],
            [ref],
            profile="SR_25X",
            mode="paired",
            sr_capture_mode="cross_capture",
            external_metrics=ext_bad,
        )
        self.assertEqual(rep_bad["verdict"], VERDICT_REFINE)
        bad_fails = {c["metric"] for c in rep_bad["failed_checks"]}
        self.assertIn("nuclear_density_corr_32", bad_fails)
        self.assertIn("reproj_4x_cross_capture_l1", bad_fails)

    def test_gate_cal_04_live_view_student_resolution_pinned_fps_and_sharpness(self) -> None:
        lv = CLINICAL_GATE_PROFILES["LIVE_VIEW_STUDENT"]
        self.assertEqual(lv.tissue_lap_var_ratio_range, (0.75, 1.25))
        self.assertAlmostEqual(lv.min_paired_nuclear_dice_tol2, 0.62, places=5)
        self.assertAlmostEqual(lv.min_fps_720p, 30.0, places=5)
        self.assertAlmostEqual(lv.min_fps_1080p_eager, 18.0, places=5)
        self.assertAlmostEqual(lv.max_tile_384_ms, 5.0, places=5)

        im = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=61)
        # Live NVIDIA L4 measurements (MicroHEWebGPU & RepAttoHE) PASS without requiring legacy unpinned 'fps'!
        for model_ext in (
            {"fps_720p": 55.1, "fps_1080p": 24.48, "fps_runtime": "pytorch_eager", "tile_384_ms": 2.904, "fp16_safe": True},
            {"fps_720p": 40.6, "fps_1080p": 18.03, "fps_runtime": "pytorch_eager", "tile_384_ms": 3.943, "fp16_safe": True},
        ):
            rep = evaluate_single_track(
                "LIVE_VIEW_STUDENT",
                {"mode": "paired", "pred_images": [im], "real_images": [im], "external_metrics": model_ext},
                allow_partial_pillars=False,
            )
            self.assertEqual(rep["verdict"], VERDICT_PASS, msg=f"L4 student failed: {rep['failed_checks']}")

        # Slow throughput or unaccelerated deployed 1080p < 30 FPS MUST FAIL
        rep_slow = evaluate_downstream_parity(
            [im],
            [im],
            profile="LIVE_VIEW_STUDENT",
            mode="paired",
            external_metrics={"fps_720p": 22.0, "fps_1080p": 24.0, "fps_runtime": "webgpu", "tile_384_ms": 6.4},
        )
        self.assertEqual(rep_slow["verdict"], VERDICT_REFINE)
        slow_fails = {c["metric"] for c in rep_slow["failed_checks"]}
        self.assertIn("fps_720p", slow_fails)
        self.assertIn("fps_1080p", slow_fails)
        self.assertIn("tile_384_ms", slow_fails)

        # Over-smoothed student (LapR < 0.75) MUST FAIL uncompromised sharpness gate
        im_blur = cv2.GaussianBlur(im, (0, 0), sigmaX=1.6)
        rep_blur = evaluate_downstream_parity(
            [im_blur],
            [im],
            profile="LIVE_VIEW_STUDENT",
            mode="paired",
            external_metrics={"fps_720p": 55.1, "tile_384_ms": 2.9},
        )
        self.assertEqual(rep_blur["verdict"], VERDICT_REFINE)
        self.assertIn("tissue_lap_var_ratio", {c["metric"] for c in rep_blur["failed_checks"]})

        # Direct evaluate_single_track return must be strictly RFC-8259 finite JSON even on NaN fps (#679 polish)
        rep_nan = evaluate_single_track(
            "LIVE_VIEW_STUDENT",
            {"mode": "paired", "pred_images": [im], "real_images": [im], "external_metrics": {"fps": float("nan"), "fp16_safe": True}},
            allow_partial_pillars=False,
        )
        self.assertEqual(rep_nan["verdict"], VERDICT_REFINE)
        self.assertIsInstance(json.dumps(rep_nan, allow_nan=False), str)

    def test_gate_cal_06_patient_cluster_kid_shared_patient_unpaired_symmetry(self) -> None:
        rng = np.random.default_rng(2026)
        dim = 64
        # 5 shared patients with strong patient-specific shift u_p and ZERO domain shift between pred & real
        pat_u = rng.normal(0.0, 0.85, size=(5, dim))
        f_real = np.vstack([pat_u[i] + rng.normal(0.0, 0.15, size=(10, dim)) for i in range(5)])
        f_cand = np.vstack([pat_u[i] + rng.normal(0.0, 0.15, size=(10, dim)) for i in range(5)])
        f_base = np.vstack([pat_u[i] + 0.25 + rng.normal(0.0, 0.15, size=(10, dim)) for i in range(5)])
        pids = sum([[f"PAT_0{i+1}"] * 10 for i in range(5)], [])

        unpaired_res = patient_cluster_kid_ci(
            torch.from_numpy(f_cand),
            torch.from_numpy(f_real),
            pids,
            pids,
            n_boot=200,
            seed=2026,
            paired_domains=False,
        )
        paired_res = patient_cluster_kid_ci(
            torch.from_numpy(f_cand),
            torch.from_numpy(f_real),
            pids,
            pids,
            n_boot=200,
            seed=2026,
            paired_domains=True,
        )
        # Symmetrically excluding u1[i] == u2[j] in unpaired shared-patient mode matches paired_domains=True
        # point estimate identically (eliminating -(2/C)*Delta_same_pat negative diagonal bias!)
        self.assertAlmostEqual(unpaired_res["kid"], paired_res["kid"], places=10)
        self.assertLess(abs(unpaired_res["kid"]), 0.08)

        # Algebraic consistency: Delta KID == KID(cand, real) - KID(base, real) under unpaired shared patients
        base_res = patient_cluster_kid_ci(
            torch.from_numpy(f_base),
            torch.from_numpy(f_real),
            pids,
            pids,
            n_boot=100,
            seed=2026,
            paired_domains=False,
        )
        delta_res = _patient_cluster_paired_kid_delta_ci(
            f_cand,
            f_base,
            f_real,
            pids,
            pids,
            n_boot=100,
            seed=2026,
            paired_domains=False,
        )
        self.assertAlmostEqual(delta_res["delta"], unpaired_res["kid"] - base_res["kid"], places=5)
        self.assertLess(delta_res["delta"], 0.0)

    def test_wave54_fake_round_robin_patient_veto_and_monotonic_kid_ceiling(self) -> None:
        """#730.2a: Modulo-C round-robin fake patient IDs MUST be vetoed; oracle never tightens below static ceiling."""
        rng = np.random.default_rng(7301)
        n_total, dim = 100, 64
        # 5 genuine contiguous patient blocks with strong inter-patient shift
        pat_centers = rng.normal(0.0, 0.70, size=(5, dim))
        feats = np.vstack([pat_centers[i] + rng.normal(0.0, 0.18, size=(20, dim)) for i in range(5)])
        fake_mod5 = [f"PAT_0{(i % 5) + 1}" for i in range(n_total)]
        real_blk5 = sum([[f"PAT_0{i + 1}"] * 20 for i in range(5)], [])

        fake_res = compute_disjoint_patient_oracle_kid(feats, fake_mod5, seed=2026)
        self.assertFalse(fake_res["applicable"])
        self.assertEqual(fake_res["reason"], "suspected_round_robin_fake_patient_ids")
        self.assertIsNone(fake_res["oracle_kid_median"])
        self.assertLess(fake_res["adj_same_patient_rate"], 0.25)
        self.assertAlmostEqual(fake_res["lag_c_repeat_rate"], 1.0, places=4)

        real_res = compute_disjoint_patient_oracle_kid(feats, real_blk5, seed=2026)
        self.assertTrue(real_res["applicable"])
        self.assertGreater(real_res["oracle_kid_median"], 0.05)

        # evaluate_track_tournament_kid records the veto transparently and does NOT inject fake oracle into patch!
        t_fake = evaluate_track_tournament_kid(
            pred_feats=feats + rng.normal(0.0, 0.01, size=feats.shape),
            real_feats=feats,
            pred_patients=fake_mod5,
            real_patients=fake_mod5,
            n_boot=40,
            seed=2026,
        )
        self.assertFalse(t_fake["phikon_v2"]["disjoint_patient_oracle"]["applicable"])
        self.assertNotIn("kid_oracle_disjoint_median", t_fake["external_metrics_patch"])

        # Monotonicity across ALL 4 profiles for val & test splits: eff >= static_split_ceiling always!
        for name, prof in CLINICAL_GATE_PROFILES.items():
            for split_name, expected_static in (
                ("val", prof.max_kid_phikon_v2),
                ("test", prof.max_kid_phikon_v2_test),
            ):
                if expected_static is None:
                    continue
                res_zero = resolve_effective_kid_threshold(prof, eval_split=split_name, oracle_kid_median=0.0)
                self.assertAlmostEqual(
                    res_zero["threshold"],
                    expected_static,
                    places=6,
                    msg=f"{name}/{split_name} tightened below static ceiling on oracle=0",
                )
                res_huge = resolve_effective_kid_threshold(prof, eval_split=split_name, oracle_kid_median=0.5)
                self.assertAlmostEqual(res_huge["threshold"], prof.max_kid_phikon_v2_abs_cap, places=6)

    def test_wave54_high_dim_1024d_cp_prdc_pca32_orth_and_fail_closed_probes(self) -> None:
        """#730.2b: 1024-D Real-Reference PCA-32 (+ orth residual) + adaptive k cures high-D collapse while failing closed."""
        rng = np.random.default_rng(7302)
        dim = 1024
        n_per_pat = 60
        n_pats = 5
        n_tot = n_per_pat * n_pats
        # Construct realistic 1024-D ViT/Phikon-v2 positive-cone embeddings (pairwise cos ~0.60):
        # 24-D biological manifold around a shared tissue prototype + weak isotropic residual noise.
        subspace, _ = np.linalg.qr(rng.normal(size=(dim, 24)))
        domain_mean = subspace[:, 0] * 3.0
        pat_lat = rng.normal(0.0, 0.35, size=(n_pats, 24))
        pids = sum([[f"PAT_0{i + 1}"] * n_per_pat for i in range(n_pats)], [])

        def _sample_cohort(seed_offset: int, noise_orth: float = 0.03) -> np.ndarray:
            r = np.random.default_rng(7302 + seed_offset)
            lat = np.vstack([pat_lat[i] + r.normal(0.0, 0.45, size=(n_per_pat, 24)) for i in range(n_pats)])
            return domain_mean[None, :] + lat @ subspace.T + r.normal(0.0, noise_orth, size=(n_tot, dim))

        real_f = _sample_cohort(1)
        good_gen = _sample_cohort(2)
        train_f = _sample_cohort(3) + rng.normal(0.0, 0.35, size=(1, dim))

        # 1. Matched distribution passes cleanly with PCA-32 + adaptive k
        res_ok = compute_cross_patient_prdc_auth(
            real_f,
            good_gen,
            real_patients=pids,
            gen_patients=pids,
            k=5,
            train_feats=train_f,
            train_patients=pids,
        )
        self.assertTrue(res_ok["pca_applied"])
        self.assertEqual(res_ok["pca_dim_used"], 32)
        self.assertTrue(res_ok["pca_orth_residual_channel"])
        self.assertEqual(res_ok["k_nn"], 12)  # min_loo = 240 -> 240 // 20 = 12
        self.assertGreaterEqual(res_ok["cp_precision"], 0.90)
        self.assertGreaterEqual(res_ok["cp_coverage"], 0.85)
        self.assertGreaterEqual(res_ok["cp_density"], 0.80)
        self.assertLessEqual(res_ok["cp_density"], 1.30)

        # 2. Biological mode collapse (all gen collapsed near 1 single real point) MUST FAIL CLOSED!
        collapsed = np.repeat(real_f[0:1], n_tot, axis=0) + rng.normal(0.0, 0.01, size=(n_tot, dim))
        res_col = compute_cross_patient_prdc_auth(real_f, collapsed, real_patients=pids, gen_patients=pids, k=5)
        self.assertLess(res_col["cp_coverage"], 0.25)
        self.assertEqual(res_col["mode_diagnosis"], "biological_mode_collapse")

        # 3. Orthogonal out-of-manifold hallucination (energy escaped into 992 orthogonal dims) MUST FAIL CLOSED!
        rand_raw = rng.normal(size=(n_tot, dim))
        rand_orth = rand_raw - (rand_raw @ subspace) @ subspace.T
        rand_orth = rand_orth / np.linalg.norm(rand_orth, axis=1, keepdims=True)
        ood_orth = 0.25 * domain_mean[None, :] + 3.50 * rand_orth
        res_ood = compute_cross_patient_prdc_auth(real_f, ood_orth, real_patients=pids, gen_patients=pids, k=5)
        self.assertLess(res_ood["cp_precision"], 0.20)
        self.assertLess(res_ood["cp_coverage"], 0.20)
        self.assertEqual(res_ood["mode_diagnosis"], "out_of_manifold_hallucination")

        # 4. In-subspace distribution shift MUST collapse cp_density below clinical floor [0.75, 1.35]!
        ood_shift = real_f + 2.50 * subspace[:, 1][None, :]
        res_shift = compute_cross_patient_prdc_auth(real_f, ood_shift, real_patients=pids, gen_patients=pids, k=5)
        self.assertLess(res_shift["cp_density"], 0.60)

        # 5. Exact train memorization MUST still yield auth_pct == 0.0!
        res_mem = compute_cross_patient_prdc_auth(
            real_f, train_f, real_patients=pids, gen_patients=pids, k=5, train_feats=train_f, train_patients=pids
        )
        self.assertEqual(res_mem["auth_pct"], 0.0)

    def test_wave54_jensen_unbiased_cohort_frc_hf_power_excess(self) -> None:
        """#730.2c: Cohort frc_hf_power_excess = max(0, mean_hf_halluc - 1.0) cures Jensen bias yet blocks checkerboard."""
        # Direct helper verification: Wave-5.3 SR_25X profile (19 crisp tiles @ 0.42 + 1 glass-edge spike @ 10.0)
        # mean = 0.899 <= 1.0 -> unbiased cohort excess == 0.0 (per-image ReLU average was 0.45 > 0.35!)
        mixed_vals = [0.42] * 19 + [10.0]
        self.assertAlmostEqual(cohort_frc_hf_power_excess(mixed_vals), 0.0, places=6)
        # RRDB checkerboard cohort (mean = 10.27) -> 9.27 >> 0.35 FAILS CLOSED!
        self.assertAlmostEqual(cohort_frc_hf_power_excess([10.27] * 10), 9.27, places=5)

        # End-to-end evaluate_track_sr_metrics: 5 crisp pairs (hf_halluc ~= 0.0) + 1 noisy pair (hf_halluc > 2.0)
        ref = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=81)
        rng = np.random.default_rng(82)
        noisy = np.clip(ref.astype(np.float32) + rng.normal(0.0, 22.0, size=ref.shape), 0, 255).astype(np.uint8)
        sr_mix = evaluate_track_sr_metrics([ref] * 5 + [noisy], [ref] * 6)
        m = sr_mix["metrics"]
        expected_unbiased = round(max(0.0, float(m["frc_hf_halluc_excess"]) - 1.0), 5)
        self.assertAlmostEqual(m["frc_hf_power_excess"], expected_unbiased, places=5)
        self.assertAlmostEqual(sr_mix["external_metrics_patch"]["frc_hf_power_excess"], expected_unbiased, places=5)
        self.assertLessEqual(m["frc_hf_power_excess"], m["frc_hf_power_excess_per_image_mean"])

        # Cohort-wide checkerboard / HF ringing MUST still fail frc_hf_power_excess > 0.35!
        heavy = np.clip(ref.astype(np.float32) + rng.normal(0.0, 40.0, size=ref.shape), 0, 255).astype(np.uint8)
        sr_bad = evaluate_track_sr_metrics([heavy] * 3, [ref] * 3)
        self.assertGreater(sr_bad["metrics"]["frc_hf_power_excess"], 0.35)

    def test_wave54_hc04_rbc_minimum_sample_guard(self) -> None:
        """#730.2d: Stray <0.05% Q-band pixels on large cohorts do not falsely veto; genuine >=1500 px clusters fail closed."""
        base_he = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=91)
        spec = MACENKO_PROFILES["10X"]
        vh = np.asarray(spec["v_h"], dtype=np.float64); vh /= np.linalg.norm(vh)
        ve = np.asarray(spec["v_e"], dtype=np.float64); ve /= np.linalg.norm(ve)
        i0 = np.asarray(spec["i0_ref"], dtype=np.float64)
        purple_rgb = np.clip(np.round(i0 * (10.0 ** (-(0.85 * vh + 0.12 * ve))) * 255.0), 0, 255).astype(np.uint8)

        # Build a 6-tile multi-tile cohort (> 512*512 total px = 393,216 px -> min_rbc_px_req = 1500 px)
        tho_clean = np.full((256, 256, 3), 180, dtype=np.uint8)
        tho_clean[15:241, 33:223, :] = 132
        yy, xx = np.ogrid[:256, :256]

        # Case A: Tiny stray Q-band spot (r=6 -> ~113 px out of 393,216 px = 0.028% << 1500 px) -> insufficient sample, NO false veto!
        tiny_blob = ((yy - 128) ** 2 + (xx - 128) ** 2) <= 6 * 6
        tho_tiny = tho_clean.copy()
        tho_tiny[tiny_blob] = np.array([135, 96, 92], dtype=np.uint8)
        he_tiny_purple = base_he.copy()
        he_tiny_purple[tiny_blob] = purple_rgb
        rep_tiny = evaluate_downstream_parity(
            [he_tiny_purple] + [base_he] * 5,
            [base_he] * 6,
            profile="10X",
            mode="paired",
            pred_tho_images=[tho_tiny] + [tho_clean] * 5,
        )
        self.assertTrue(rep_tiny["rbc_eosin_parity"]["has_rbc_regions"])
        self.assertFalse(rep_tiny["rbc_eosin_parity"]["rbc_sample_sufficient"])
        self.assertEqual(rep_tiny["rbc_eosin_parity"]["min_rbc_px_required"], 1500)
        self.assertNotIn("false_purple_rbc_frac", {c["metric"] for c in rep_tiny["failed_checks"]})

        # Case B: Genuine extravasated purple-stained RBC cluster (r=24 -> ~1809 px >= 1500 px) -> FAILS CLOSED!
        big_blob = ((yy - 128) ** 2 + (xx - 128) ** 2) <= 24 * 24
        tho_big = tho_clean.copy()
        tho_big[big_blob] = np.array([135, 96, 92], dtype=np.uint8)
        he_big_purple = base_he.copy()
        he_big_purple[big_blob] = purple_rgb
        rep_big = evaluate_downstream_parity(
            [he_big_purple] + [base_he] * 5,
            [base_he] * 6,
            profile="10X",
            mode="paired",
            pred_tho_images=[tho_big] + [tho_clean] * 5,
        )
        self.assertTrue(rep_big["rbc_eosin_parity"]["rbc_sample_sufficient"])
        self.assertEqual(rep_big["verdict"], VERDICT_REFINE)
        big_fails = {c["metric"] for c in rep_big["failed_checks"]}
        self.assertIn("false_purple_rbc_frac", big_fails)
        self.assertIn("rbc_eosin_dominance", big_fails)

        # Case C: Direct evaluate_clinical_gate backward-compat when rbc_sample_sufficient is omitted -> still enforces!
        g_compat = evaluate_clinical_gate(
            profile="10X",
            nuclear_parity=rep_tiny["nuclear_parity"],
            goblet_glandular_parity=rep_tiny["goblet_glandular_parity"],
            stain_safety=rep_tiny["stain_safety"],
            rbc_eosin_parity={
                "has_rbc_regions": True,
                "rbc_source": "tho_heme_qband",
                "false_purple_rbc_frac": 0.40,
                "rbc_eosin_dominance": 0.50,
            },
        )
        self.assertEqual(g_compat["verdict"], VERDICT_REFINE)
        self.assertIn("false_purple_rbc_frac", {c["metric"] for c in g_compat["failed_checks"]})

    def test_wave54_cmcc_cross_model_gan_compartment_gate_and_fail_closed_drift(self) -> None:
        """#735/#736: cross_model_gan passes zero-drift stochastic GANs (PSNR~21 dB) yet rejects chromatic drift."""
        from tests.test_he_cut_cross_mag_color import _synthesize_gi_biopsy_pair

        cal = _synthesize_gi_biopsy_pair(size_10x=180, seed=7351)
        ev = _synthesize_gi_biopsy_pair(size_10x=180, seed=7352)
        rng = np.random.default_rng(7353)

        # Inject realistic zero-mean inter-GAN stochastic pixel texture noise (pixelwise dE00 ~ 5-8 >> 0.50!)
        # strictly inside tissue (non-glass), keeping compartment chromaticity faithful to optical truth.
        def _add_gan_texture(img: np.ndarray, sigma: float, seed_off: int) -> np.ndarray:
            r = np.random.default_rng(7353 + seed_off)
            luma = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
            t_mask = (luma < float(np.percentile(luma, 80.0)))[..., None].astype(np.float32)
            return np.clip(img + t_mask * r.normal(0.0, sigma, size=img.shape).astype(np.float32), 0.0, 1.0)

        ev_4x_gan = _add_gan_texture(ev["img_4x"], 0.045, 1)
        ev_sr_gan = _add_gan_texture(ev["img_sr"], 0.055, 2)
        ev_10x_gan = _add_gan_texture(ev["img_10x"], 0.055, 3)

        # 1. Under legacy optical_phantom mode, stochastic inter-GAN noise fails pixelwise <= 0.50/0.80
        res_ph = evaluate_cross_mag_color_continuity(
            calib_4x=cal["img_4x"],
            calib_10x=cal["img_10x"],
            calib_sr=cal["img_sr"],
            eval_4x=ev_4x_gan,
            eval_10x=ev_10x_gan,
            eval_sr=ev_sr_gan,
            zoom_steps=5,
            eval_mode="optical_phantom",
            require_sr=True,
            require_glass=True,
        )
        self.assertFalse(res_ph["passed"])

        # 2. Under cross_model_gan mode, calibrated CMCC-v3 PASSES with clean compartment ΔE00 <= 1.0/2.0!
        res_gan = evaluate_cross_mag_color_continuity(
            calib_4x=cal["img_4x"],
            calib_10x=cal["img_10x"],
            calib_sr=cal["img_sr"],
            eval_4x=ev_4x_gan,
            eval_10x=ev_10x_gan,
            eval_sr=ev_sr_gan,
            zoom_steps=5,
            eval_mode="cross_model_gan",
            require_sr=True,
            require_glass=True,
        )
        self.assertTrue(res_gan["passed"], msg=f"cross_model_gan failed: {res_gan['failed_checks']}")
        self.assertEqual(res_gan["metrics"]["eval_mode"], "cross_model_gan")
        self.assertLessEqual(res_gan["metrics"]["cmcc_4x_to_10x_comp_max_de00"], 2.0)
        self.assertLessEqual(res_gan["metrics"]["cmcc_sr_to_10x_comp_max_de00"], 2.0)
        self.assertLessEqual(res_gan["metrics"]["cmcc_4x_to_10x_glass_comp_de00"], 1.0)

        # 3. Genuine chromatic drift (Eosin-to-Indigo crush on eval_4x & yellow glass cast on eval_sr) FAILS CLOSED!
        ev_4x_indigo = ev_4x_gan.copy()
        ev_4x_indigo[..., 0] = np.clip(ev_4x_indigo[..., 0] * 0.72, 0.0, 1.0)
        ev_4x_indigo[..., 2] = np.clip(ev_4x_indigo[..., 2] * 1.18, 0.0, 1.0)
        ev_sr_yellow = ev_sr_gan.copy()
        ev_sr_yellow[..., 2] = np.clip(ev_sr_yellow[..., 2] * 0.78, 0.0, 1.0)
        res_drift = evaluate_cross_mag_color_continuity(
            calib_4x=cal["img_4x"],
            calib_10x=cal["img_10x"],
            calib_sr=cal["img_sr"],
            eval_4x=ev_4x_indigo,
            eval_10x=ev_10x_gan,
            eval_sr=ev_sr_yellow,
            zoom_steps=5,
            eval_mode="cross_model_gan",
            require_sr=True,
            require_glass=True,
        )
        self.assertFalse(res_drift["passed"])
        drift_fails = {c["metric"] for c in res_drift["failed_checks"]}
        self.assertIn("cmcc_4x_to_10x_comp_max_de00", drift_fails)
        self.assertIn("cmcc_sr_to_10x_comp_max_de00", drift_fails)

    def test_wave56_sr_25x_cross_gan_paired_domains_false_and_bug_sr_frc_01(self) -> None:
        """#800.3(c): Independent cross-GAN SR_25X (paired_domains=False) fixes BUG-SR-FRC-01 while failing closed."""
        ref = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=8031)
        # Integer 4-px spatial roll preserves exact 1:1 sharpness & nuclear morphometry while breaking pixelwise
        # nuclear overlap (paired_nuclear_dice_tol2 < 0.65), mirroring independent cross-GAN phase offset.
        pred_shifted = np.roll(ref, shift=4, axis=1)

        # 1. Cross-GAN SR_25X (paired_domains=False) via BOTH evaluate_downstream_parity & suite_gate_runner
        ext_cross_gan_ok = {
            "paired_domains": False,
            "frc_sr_band_auc": 0.045,
            "delta_frc_sr_band_auc": 0.012,
            "frc_hf_halluc_excess": 0.942,
            "frc_hf_power_excess": 0.0,
            "reproj_4x_l1": 0.022,
            "squirrel_rsp_4x": 0.95,
            "nuclear_density_corr_32": 0.76,
            "white_area_dice_tol2": 0.72,
            "sr_nuclear_frac_abs_err": 0.04,
        }
        rep_ok = evaluate_downstream_parity(
            [pred_shifted],
            [ref],
            profile="SR_25X",
            mode="paired",
            paired_domains=False,
            sr_capture_mode="same_capture",
            external_metrics=ext_cross_gan_ok,
        )
        self.assertEqual(rep_ok["verdict"], VERDICT_PASS, msg=f"Cross-GAN SR failed: {rep_ok['failed_checks']}")
        self.assertFalse(rep_ok["paired_domains"])
        self.assertLess(float(rep_ok["paired_spatial"]["paired_nuclear_dice_tol2"]), 0.65)
        checked_metrics = {c["metric"] for c in rep_ok["checks"]}
        self.assertIn("delta_frc_sr_band_auc", checked_metrics)
        self.assertIn("frc_hf_halluc_excess", checked_metrics)
        self.assertIn("frc_hf_power_excess", checked_metrics)
        self.assertNotIn("paired_nuclear_dice_tol2", checked_metrics)

        # Same propagation through evaluate_single_track (external_metrics['paired_domains']=False)
        track_ok = evaluate_single_track(
            "SR_25X",
            {
                "mode": "paired",
                "sr_capture_mode": "same_capture",
                "pred_images": [pred_shifted],
                "real_images": [ref],
                "external_metrics": ext_cross_gan_ok,
            },
            allow_partial_pillars=True,
        )
        self.assertEqual(track_ok["verdict"], VERDICT_PASS, msg=f"Track SR failed: {track_ok['failed_checks']}")

        # 2. Fail-closed probes under cross-GAN SR_25X (paired_domains=False):
        #    (a) Checkerboard / HF ringing (>1.35 / >0.35), (b) negative delta_frc_sr_band_auc, (c) bad reproj_4x/RSP
        ext_bad = dict(ext_cross_gan_ok)
        ext_bad.update(
            {
                "frc_hf_halluc_excess": 1.80,
                "frc_hf_power_excess": 0.80,
                "delta_frc_sr_band_auc": -0.005,
                "reproj_4x_l1": 0.045,
                "squirrel_rsp_4x": 0.72,
            }
        )
        rep_bad = evaluate_downstream_parity(
            [pred_shifted],
            [ref],
            profile="SR_25X",
            mode="paired",
            paired_domains=False,
            sr_capture_mode="same_capture",
            external_metrics=ext_bad,
        )
        self.assertEqual(rep_bad["verdict"], VERDICT_REFINE)
        bad_fails = {c["metric"] for c in rep_bad["failed_checks"]}
        for m_name in (
            "frc_hf_halluc_excess",
            "frc_hf_power_excess",
            "delta_frc_sr_band_auc",
            "reproj_4x_l1",
            "squirrel_rsp_4x",
        ):
            self.assertIn(m_name, bad_fails)

        # 3. Legacy same-network pixel-paired oracle (paired_domains=True, no frc_hf_power_excess) keeps 0.35 ceiling
        rep_legacy = evaluate_downstream_parity(
            [ref],
            [ref],
            profile="SR_25X",
            mode="paired",
            paired_domains=True,
            sr_capture_mode="same_capture",
            external_metrics={"frc_sr_band_auc": 0.10, "frc_hf_halluc_excess": 0.48, "reproj_4x_l1": 0.020},
        )
        self.assertEqual(rep_legacy["verdict"], VERDICT_REFINE)
        leg_fails = {c["metric"] for c in rep_legacy["failed_checks"]}
        self.assertIn("frc_hf_halluc_excess", leg_fails)
        self.assertIn("frc_sr_band_auc", leg_fails)

    def test_wave56_cmcc_cross_gan_compartment_anchored_solver_and_zoom_windows(self) -> None:
        """#800.3(b): Upgraded CMCC-v3 cures EIV stroma attenuation on shifted noisy cross-GANs & balances zoom windows."""
        from tests.test_he_cut_cross_mag_color import _synthesize_gi_biopsy_pair
        from tools.vs_methods.he_cut.cross_mag_color import (
            compute_cross_mag_zoom_weights,
            estimate_kohler_flatfield_grid,
            export_cmcc_webgl2_profile_json,
            fit_cmcc_w_delta,
            linear_to_srgb,
            srgb_to_linear,
            warp_4x_to_10x_phase_locked,
        )

        cal = _synthesize_gi_biopsy_pair(size_10x=200, seed=8041)
        ev = _synthesize_gi_biopsy_pair(size_10x=200, seed=8042)

        def _shift_and_noise(
            img_f: np.ndarray,
            flat_true: np.ndarray,
            gamma_rgb: tuple[float, float, float],
            sigma: float,
            seed_off: int,
        ) -> np.ndarray:
            r = np.random.default_rng(8043 + seed_off)
            fl = np.maximum(srgb_to_linear(flat_true), 1e-4)
            trans = np.clip(srgb_to_linear(img_f) / fl, 1e-4, 1.0)
            od = -np.log10(trans)
            tis = (np.linalg.norm(od, axis=-1, keepdims=True) > 0.05).astype(np.float64)
            od_s = np.clip(od * np.asarray(gamma_rgb, dtype=np.float64)[None, None, :], 0.0, 2.2)
            out = linear_to_srgb(np.clip(fl * (10.0 ** (-od_s)), 0.0, 1.0))
            return np.clip(out + tis * r.normal(0.0, sigma, size=out.shape), 0.0, 1.0).astype(np.float32)

        c4 = _shift_and_noise(cal["img_4x"], cal["flat_4_true"], (1.18, 0.88, 1.14), 0.045, 1)
        e4 = _shift_and_noise(ev["img_4x"], ev["flat_4_true"], (1.18, 0.88, 1.14), 0.045, 2)
        csr = _shift_and_noise(cal["img_sr"], cal["flat_10_true"], (1.10, 0.93, 1.09), 0.045, 3)
        esr = _shift_and_noise(ev["img_sr"], ev["flat_10_true"], (1.10, 0.93, 1.09), 0.045, 4)
        c10 = _shift_and_noise(cal["img_10x"], cal["flat_10_true"], (1.0, 1.0, 1.0), 0.045, 5)
        e10 = _shift_and_noise(ev["img_10x"], ev["flat_10_true"], (1.0, 1.0, 1.0), 0.045, 6)

        # 1. Regime auto-detection in fit_cmcc_w_delta
        f_c4 = estimate_kohler_flatfield_grid(c4)
        f_c10 = estimate_kohler_flatfield_grid(c10)
        c4_w = warp_4x_to_10x_phase_locked(c4, c10.shape[:2])
        W4, diag4 = fit_cmcc_w_delta(c4_w, c10, src_mag="4X", src_flat_grid=f_c4, ref_flat_grid=f_c10)
        self.assertEqual(diag4["regime"], "cross_model_gan")
        self.assertTrue(np.all(np.isfinite(W4)))

        # 2. Full 8/8 zero-shot unseen CMCC-v3 PASS with strict pixel & compartment improvement
        rep = evaluate_cross_mag_color_continuity(
            calib_4x=c4,
            calib_10x=c10,
            calib_sr=csr,
            eval_4x=e4,
            eval_10x=e10,
            eval_sr=esr,
            zoom_steps=11,
            eval_mode="cross_model_gan",
            require_sr=True,
            require_glass=True,
        )
        self.assertTrue(rep["passed"], msg=f"Shifted cross-GAN CMCC failed: {rep['failed_checks']}")
        m = rep["metrics"]
        self.assertLess(m["cmcc_4x_to_10x_mean_de00"], m["unharm_4x_to_10x_mean_de00"])
        self.assertLess(m["cmcc_sr_to_10x_mean_de00"], m["unharm_sr_to_10x_mean_de00"])
        self.assertLessEqual(m["cmcc_4x_to_10x_comp_max_de00"], 2.0)
        self.assertLessEqual(m["cmcc_sr_to_10x_comp_max_de00"], 2.0)
        self.assertLessEqual(m["cmcc_4x_to_10x_glass_comp_de00"], 1.0)
        self.assertLessEqual(m["cmcc_sr_to_10x_glass_comp_de00"], 1.0)
        self.assertLessEqual(m["cmcc_zoom_max_step_comp_de00"], 0.80)
        self.assertLessEqual(m["cmcc_webgl2_mat3_pack_err"], 1e-5)

        # 3. Balanced ln(z) default zoom windows exported in WebGL2 profile & distributed over >= 4 steps
        prof = export_cmcc_webgl2_profile_json(W_delta_4x=W4, W_delta_sr=W4)
        self.assertEqual(prof["zoom_windows"]["4x_to_sr"], [1.2, 1.95])
        self.assertEqual(prof["zoom_windows"]["sr_to_10x"], [1.85, 2.5])
        zs = np.geomspace(1.0, 2.5, 11)
        z_sr_lo, z_sr_hi = prof["zoom_windows"]["4x_to_sr"]
        z_10_lo, z_10_hi = prof["zoom_windows"]["sr_to_10x"]
        w_sr = [compute_cross_mag_zoom_weights(float(z), z_start=z_sr_lo, z_end=z_sr_hi)[0] for z in zs]
        w_10 = [compute_cross_mag_zoom_weights(float(z), z_start=z_10_lo, z_end=z_10_hi)[0] for z in zs]
        self.assertGreaterEqual(sum(1 for w in w_sr if 0.0 < w < 1.0), 4)
        self.assertGreaterEqual(sum(1 for w in w_10 if 0.0 < w < 1.0), 3)


if __name__ == "__main__":
    unittest.main()
