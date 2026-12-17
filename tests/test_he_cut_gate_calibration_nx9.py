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
    VERDICT_PASS,
    VERDICT_REFINE,
    compute_disjoint_patient_oracle_kid,
    evaluate_downstream_parity,
    load_external_metrics_from_json,
    resolve_effective_kid_threshold,
)
from tools.vs_methods.he_cut.sr_eval_metrics import (
    compute_cross_frc,
    compute_optical_reproj_and_lapvar,
    evaluate_isotopic_triplet,
)
from tools.vs_methods.he_cut.suite_gate_runner import (
    _patient_cluster_paired_kid_delta_ci,
    evaluate_single_track,
    evaluate_track_sr_metrics,
    evaluate_track_tournament_kid,
)
from tools.vs_methods.he_cut.tournament import kid_bootstrap_ci, patient_cluster_kid_ci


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

        # Adaptive oracle clamps safely between [floor, abs_cap]
        cal_hi = resolve_effective_kid_threshold(p4, eval_split="val", oracle_kid_median=0.050)
        self.assertEqual(cal_hi["source"], "disjoint_patient_oracle")
        self.assertAlmostEqual(cal_hi["threshold"], 0.0200, places=6)
        cal_lo = resolve_effective_kid_threshold(p10, eval_split="test", oracle_kid_median=0.0005)
        self.assertAlmostEqual(cal_lo["threshold"], 0.0075, places=6)
        cal_mid = resolve_effective_kid_threshold(p10, eval_split="val", oracle_kid_median=0.0050)
        self.assertAlmostEqual(cal_mid["threshold"], round(1.45 * 0.0050 + 0.0025, 6), places=6)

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


if __name__ == "__main__":
    unittest.main()
