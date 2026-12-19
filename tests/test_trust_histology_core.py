"""Unit and E2E verification suite for shared ``trust_histology`` core infrastructure.

Covers:
- PEP 562 lazy exports with zero ``RuntimeWarning`` emissions.
- Patient-disjoint ``35/5/6`` cohort loading, zero-leakage enforcement, and path containment.
- Native 1:1 sensor ``Var(∇²I)`` focus quality (AGENTS.md Invariant #2).
- Beer-Lambert optical density conversion, closed-form NNLS ``(C_H, C_E)`` unmixing,
  stray-light OD ceiling, and intrinsic heme Q-band ``Δ_heme`` extraction (Invariant #4).
- Strict homogeneous ``3x3`` homography contract (rejects ``2x3``), ``cv2.warpPerspective``
  sub-pixel alignment, and multi-view physical overlap crop sampling (Invariant #1).
- Zero-GT same-cell overlap hallucination sensor (``Δ_overlap`` & label flip rate).
- 4-way Sim2Real cellular recovery vs. phantom hallucination & ghost-crypt audit.
- Patient-cluster LOPO Conformal Selective Risk Control (``tau_hat``, ``AURC``, ``E-AURC``).
- Non-occluding ``Cividis`` risk contour rendering with exact ``0`` interior pixel drift.
- Unified ``train_tournament`` config parsing, deterministic seeding, and JSONL logging.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

import trust_histology
from trust_histology.data import (
    CTUMP_10X_HE_VECTORS,
    CTUPCohortDataset,
    OverlapEdge,
    OverlapGraph,
    OverlapPairDataset,
    apply_stray_light_od_ceiling,
    assert_patient_disjoint,
    build_synthetic_cohort_manifest,
    compose_homographies_3x3,
    compute_heme_qband_channel,
    compute_native_laplacian_variance,
    estimate_homography_3x3_ransac,
    extract_aligned_overlap_crop_pair,
    invert_homography_3x3,
    optical_density_to_rgb,
    project_points_3x3,
    resolve_contained_path,
    rgb_to_optical_density,
    unmix_he_concentrations,
    validate_homography_3x3,
    warp_perspective_3x3,
)
from trust_histology.eval import (
    audit_sim2real_cellular_hallucination,
    calibrate_patient_cluster_conformal_threshold,
    compute_overlap_hallucination_sensor,
    compute_selective_risk_coverage,
    enforce_zero_leakage_calibration_eval,
    evaluate_lopo_conformal_risk_control,
    render_non_occluding_cividis_contours,
)
from trust_histology.train_tournament import (
    JsonlMetricLogger,
    REPO_ROOT,
    TRACK_REGISTRY,
    dispatch_track,
    load_yaml_config,
    seed_everything,
)


class TestCohortAndOpticalInvariants(unittest.TestCase):
    def test_pep562_lazy_exports_and_zero_warnings(self) -> None:
        self.assertEqual(trust_histology.__version__, "0.1.0")
        self.assertIn("OverlapGraph", dir(trust_histology))
        self.assertIs(trust_histology.OverlapGraph, OverlapGraph)
        proc = subprocess.run(
            [
                sys.executable,
                "-W",
                "error::RuntimeWarning",
                "-c",
                "import trust_histology; from trust_histology.data import OverlapGraph; "
                "from trust_histology.eval import compute_selective_risk_coverage; print('ok')",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout.strip(), "ok")

    def test_patient_disjoint_35_5_6_and_leakage_rejection(self) -> None:
        manifest = build_synthetic_cohort_manifest(35, 5, 6, seed=2026)
        self.assertEqual(manifest.split_counts(), {"train": 35, "val": 5, "test": 6})
        self.assertEqual(len(manifest.patients), 46)

        with self.assertRaises(ValueError):
            assert_patient_disjoint(["PAT_01", "PAT_02"], ["PAT_02", "PAT_03"], ["PAT_04"])

        ds = CTUPCohortDataset(
            manifest, split="val", crop_size=64, samples_per_patient=2, synthetic=True, seed=2026
        )
        self.assertEqual(len(ds), 10)
        sample = ds[0]
        self.assertEqual(tuple(sample["rgb"].shape), (3, 64, 64))
        self.assertEqual(tuple(sample["m_tissue"].shape), (1, 64, 64))
        self.assertEqual(tuple(sample["delta_heme"].shape), (1, 64, 64))
        self.assertGreaterEqual(sample["focus_lap_var"], 0.0)

        # Regression: real data_root with 0 images must raise FileNotFoundError (no silent synthetic fallback!)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                CTUPCohortDataset(manifest, split="train", data_root=tmp, synthetic=False)
            with self.assertRaises(FileNotFoundError):
                CTUPCohortDataset(
                    manifest, split="train", data_root=Path(tmp) / "missing_dir", synthetic=False
                )
            with self.assertRaises(ValueError):
                CTUPCohortDataset(manifest, split="train", data_root=None, synthetic=False)
            ds_fb = CTUPCohortDataset(
                manifest,
                split="val",
                data_root=tmp,
                crop_size=64,
                samples_per_patient=1,
                synthetic=False,
                allow_synthetic_fallback=True,
            )
            self.assertTrue(ds_fb.synthetic)
            self.assertEqual(len(ds_fb), 5)

    def test_path_containment_rejects_traversal_and_code_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cohort"
            root.mkdir()
            good_img = root / "sample.png"
            good_img.write_bytes(b"fake")
            bad_py = root / "script.py"
            bad_py.write_text("print(1)\n", encoding="utf-8")

            resolved = resolve_contained_path(root, "sample.png", require_image_ext=True)
            self.assertEqual(resolved, good_img.resolve())

            with self.assertRaises(ValueError):
                resolve_contained_path(root, "../outside.png", require_image_ext=True)
            with self.assertRaises(ValueError):
                resolve_contained_path(root, "script.py", require_image_ext=True)

    def test_native_1to1_laplacian_variance_distinguishes_focus(self) -> None:
        rng = np.random.default_rng(2026)
        sharp = np.zeros((128, 128, 3), dtype=np.uint8)
        sharp[20:108, 20:108] = rng.integers(30, 220, size=(88, 88, 3), dtype=np.uint8)
        blurred = cv2.GaussianBlur(sharp, (9, 9), sigmaX=2.5)
        mask = np.zeros((128, 128), dtype=np.float32)
        mask[24:104, 24:104] = 1.0

        var_sharp = compute_native_laplacian_variance(sharp, tissue_mask=mask)
        var_blur = compute_native_laplacian_variance(blurred, tissue_mask=mask)
        self.assertGreater(var_sharp, var_blur * 5.0)
        self.assertGreater(var_blur, 0.0)

    def test_beer_lambert_od_roundtrip_unmixing_and_heme_qband(self) -> None:
        # Construct exact H&E linear mixture in OD space and verify NNLS recovery
        c_h_gt = np.array([[0.8, 0.0], [0.4, 0.2]], dtype=np.float64)
        c_e_gt = np.array([[0.1, 0.9], [0.5, 0.0]], dtype=np.float64)
        v = CTUMP_10X_HE_VECTORS / np.linalg.norm(CTUMP_10X_HE_VECTORS, axis=1, keepdims=True)
        od_gt = c_h_gt[..., None] * v[0] + c_e_gt[..., None] * v[1]
        rgb = optical_density_to_rgb(od_gt.astype(np.float32), i0=1.0)
        od_back = rgb_to_optical_density(rgb, i0=1.0)
        np.testing.assert_allclose(od_back, od_gt, atol=1e-4)

        ch_est, ce_est, res = unmix_he_concentrations(od_back, stain_matrix=CTUMP_10X_HE_VECTORS)
        np.testing.assert_allclose(ch_est, c_h_gt, atol=1e-3)
        np.testing.assert_allclose(ce_est, c_e_gt, atol=1e-3)
        self.assertLess(float(np.max(res)), 1e-3)

        # Torch tensor path + stray-light OD ceiling
        t_od = torch.tensor([[[2.5, 2.2, 2.4]]], dtype=torch.float32)
        clamped = apply_stray_light_od_ceiling(t_od)
        self.assertAlmostEqual(float(clamped[0, 0, 0]), 1.860, places=3)
        self.assertAlmostEqual(float(clamped[0, 0, 1]), 1.667, places=3)

        # Heme Q-band signal must spike on red/hemoglobin-absorbing RBC patch vs neutral gray
        rbc_img = np.full((64, 64, 3), 210, dtype=np.uint8)
        rbc_img[20:44, 20:44] = np.array([195, 110, 120], dtype=np.uint8)  # strong G/B absorption
        l_bg = np.full((64, 64), 210.0 / 255.0, dtype=np.float32)
        d_heme = compute_heme_qband_channel(rbc_img, l_bg=l_bg)
        self.assertGreater(float(d_heme[32, 32]), float(d_heme[5, 5]) + 0.15)


class TestHomography3x3AndOverlapGraph(unittest.TestCase):
    def test_strict_3x3_homography_contract_rejects_2x3(self) -> None:
        bad_2x3 = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            validate_homography_3x3(bad_2x3)

        H = np.array([[1.0, -0.02, 12.5], [0.02, 1.0, -7.25], [1e-5, -1e-5, 1.0]], dtype=np.float64)
        H_inv = invert_homography_3x3(H)
        eye = compose_homographies_3x3(H, H_inv)
        np.testing.assert_allclose(eye, np.eye(3), atol=1e-9)

        pts = np.array([[10.0, 20.0], [100.0, 80.0]], dtype=np.float64)
        back = project_points_3x3(project_points_3x3(pts, H), H_inv)
        np.testing.assert_allclose(back, pts, atol=1e-6)

    def test_overlap_graph_warp_alignment_and_dataset(self) -> None:
        graph = OverlapGraph.build_synthetic(n_train_edges=6, n_val_edges=2, n_test_edges=2, seed=2026)
        self.assertEqual(graph.split_summary(), {"train": 6, "val": 2, "test": 2})

        # Verify JSON round-trip
        with tempfile.TemporaryDirectory() as tmp:
            p = graph.save_json(Path(tmp) / "overlap_graph.json")
            reloaded = OverlapGraph.load_json(p)
            self.assertEqual(reloaded.split_summary(), graph.split_summary())

        # Verify aligned crop extraction preserves exact same-cell geometry via 3x3 warpPerspective
        rng = np.random.default_rng(77)
        base = np.full((192, 192, 3), 185, dtype=np.uint8)
        cv2.circle(base, (96, 96), 22, (70, 50, 140), -1)
        cv2.rectangle(base, (55, 60), (75, 125), (160, 95, 140), -1)
        H_b_to_a = np.array([[1.0, 0.0, 14.0], [0.0, 1.0, -10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        img_b = warp_perspective_3x3(
            base, invert_homography_3x3(H_b_to_a), (192, 192), border_mode=cv2.BORDER_REFLECT_101
        )
        pair = extract_aligned_overlap_crop_pair(base, img_b, H_b_to_a, crop_size=96, rng=rng)
        vm = pair["valid_mask"]
        self.assertGreater(pair["valid_fraction"], 0.65)
        mae = float(np.mean(np.abs(pair["crop_a"][vm].astype(np.float32) - pair["crop_b_warped"][vm].astype(np.float32))))
        self.assertLess(mae, 1.0)

        # Verify OverlapPairDataset batch extraction
        ds = OverlapPairDataset(graph, split="train", crop_size=64, synthetic=True, seed=2026)
        item = ds[0]
        self.assertEqual(tuple(item["view_a"].shape), (3, 64, 64))
        self.assertEqual(tuple(item["view_b_warped"].shape), (3, 64, 64))
        self.assertEqual(tuple(item["H_crop_b_to_a"].shape), (3, 3))

        # Regression: non-square images (H != W) must not transpose mask_b_full in extract_aligned_overlap_crop_pair
        rect_a = rng.integers(30, 220, size=(160, 224, 3), dtype=np.uint8)
        H_rect = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, -6.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rect_b = warp_perspective_3x3(
            rect_a, invert_homography_3x3(H_rect), (160, 224), border_mode=cv2.BORDER_REFLECT_101
        )
        pair_rect = extract_aligned_overlap_crop_pair(rect_a, rect_b, H_rect, crop_size=96, rng=rng)
        self.assertEqual(pair_rect["crop_a"].shape, (96, 96, 3))
        self.assertGreater(pair_rect["focus_var_b"], 0.0)

    def test_ransac_3x3_estimation_recovers_known_translation(self) -> None:
        rng = np.random.default_rng(123)
        img_a = np.full((192, 192, 3), 210, dtype=np.uint8)
        for _ in range(45):
            cx, cy = int(rng.integers(25, 165)), int(rng.integers(25, 165))
            r = int(rng.integers(4, 12))
            col = tuple(int(v) for v in rng.integers(30, 150, size=3))
            cv2.circle(img_a, (cx, cy), r, col, -1)
        H_true = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        img_b = warp_perspective_3x3(
            img_a, invert_homography_3x3(H_true), (192, 192), border_mode=cv2.BORDER_CONSTANT, border_value=(210, 210, 210)
        )
        H_est, n_inliers, reproj = estimate_homography_3x3_ransac(img_a, img_b)
        self.assertEqual(H_est.shape, (3, 3))
        self.assertGreaterEqual(n_inliers, 10)
        self.assertLess(reproj, 1.5)
        self.assertAlmostEqual(float(H_est[0, 2]), 12.0, delta=1.5)
        self.assertAlmostEqual(float(H_est[1, 2]), -8.0, delta=1.5)


class TestHallucinationSensorsAndConformalControl(unittest.TestCase):
    def test_overlap_hallucination_sensor_zero_vs_perturbed(self) -> None:
        pred_a = np.full((64, 64, 3), 215, dtype=np.uint8)
        pred_a[16:48, 16:48] = np.array([150, 75, 165], dtype=np.uint8)
        valid = np.ones((64, 64), dtype=bool)
        cls_a = np.zeros((64, 64), dtype=np.int64)
        cls_a[16:48, 16:48] = 1

        same = compute_overlap_hallucination_sensor(
            pred_a, pred_a, valid, class_map_a=cls_a, class_map_b_warped=cls_a
        )
        self.assertAlmostEqual(same["delta_overlap_mean"], 0.0, places=6)
        self.assertAlmostEqual(same["flip_rate"], 0.0, places=6)

        pred_b = pred_a.copy()
        pred_b[20:40, 20:40] = np.array([65, 45, 130], dtype=np.uint8)  # hallucinated nuclei
        cls_b = cls_a.copy()
        cls_b[20:40, 20:40] = 2
        diff = compute_overlap_hallucination_sensor(
            pred_a, pred_b, valid, class_map_a=cls_a, class_map_b_warped=cls_b
        )
        self.assertGreater(diff["delta_overlap_mean"], 0.02)
        self.assertGreater(diff["flip_rate"], 0.05)

    def test_4way_sim2real_cellular_and_ghost_crypt_audit(self) -> None:
        gt_inst = np.zeros((64, 64), dtype=np.int64)
        gt_type = np.zeros((64, 64), dtype=np.int64)
        # 3 GT cells: cell 1 (class 1), cell 2 (class 2), cell 3 (class 5 rare)
        gt_inst[6:14, 6:14] = 1
        gt_type[6:14, 6:14] = 1
        gt_inst[6:14, 24:32] = 2
        gt_type[6:14, 24:32] = 2
        gt_inst[24:32, 6:14] = 3
        gt_type[24:32, 6:14] = 5

        pred_inst = np.zeros((64, 64), dtype=np.int64)
        pred_type = np.zeros((64, 64), dtype=np.int64)
        # Pred 1: exact match to GT 1 (TP_correct)
        pred_inst[6:14, 6:14] = 10
        pred_type[6:14, 6:14] = 1
        # Pred 2: spatial match to GT 2 but wrong class (TP_misclass)
        pred_inst[6:14, 24:32] = 20
        pred_type[6:14, 24:32] = 3
        # Pred 3: hallucinated phantom inside ghost crypt (FP_phantom)
        pred_inst[42:52, 42:52] = 30
        pred_type[42:52, 42:52] = 1
        # GT 3 missed (FN_missed)

        ghost_mask = np.zeros((64, 64), dtype=np.uint8)
        ghost_mask[38:58, 38:58] = 1

        res = audit_sim2real_cellular_hallucination(
            gt_inst, gt_type, pred_inst, pred_type, ghost_crypt_mask=ghost_mask
        )
        self.assertEqual(res["tp_correct"], 1)
        self.assertEqual(res["tp_misclass"], 1)
        self.assertEqual(res["fp_phantom"], 1)
        self.assertEqual(res["fn_missed"], 1)
        self.assertEqual(res["ghost_crypt_fp_count"], 1)
        self.assertAlmostEqual(res["pq"], res["dq"] * res["sq"], places=6)
        self.assertAlmostEqual(res["phantom_hallucination_rate"], 1.0 / 3.0, places=6)
        self.assertIsNotNone(res["mpq_4major"])
        self.assertAlmostEqual(res["mpq_2rare"], 0.0, places=6)

    def test_lopo_conformal_risk_control_and_aurc(self) -> None:
        rng = np.random.default_rng(2026)
        # 12 patients, 10 tiles each; uncertainty score monotonically tracks true hallucination loss
        patient_ids = [f"PAT_{p:02d}" for p in range(1, 13) for _ in range(10)]
        scores = rng.uniform(0.0, 1.0, size=120)
        losses = np.clip(0.85 * (scores ** 2) + rng.normal(0.0, 0.03, size=120), 0.0, 1.0)

        rc = compute_selective_risk_coverage(scores, losses)
        self.assertGreater(rc["spearman_rho"], 0.90)
        self.assertGreaterEqual(rc["aurc"], rc["oracle_aurc"] - 1e-9)
        self.assertLess(rc["e_aurc"], 0.02)

        cal = calibrate_patient_cluster_conformal_threshold(
            scores[:100], losses[:100], patient_ids[:100], alpha=0.15, loss_bound=1.0
        )
        self.assertTrue(cal["feasible"])
        self.assertLessEqual(cal["cal_upper_risk_bound"], 0.15 + 1e-9)
        self.assertGreater(cal["cal_coverage"], 0.30)

        lopo = evaluate_lopo_conformal_risk_control(scores, losses, patient_ids, alpha=0.18, loss_bound=1.0)
        self.assertEqual(lopo["n_patients"], 12)
        self.assertTrue(lopo["risk_controlled"])
        self.assertLessEqual(lopo["lopo_mean_cluster_risk"], 0.18)

        with self.assertRaises(ValueError):
            enforce_zero_leakage_calibration_eval(["PAT_01", "PAT_02"], ["PAT_02", "PAT_03"])

    def test_non_occluding_cividis_contours_preserve_interior_pixels_bit_exact(self) -> None:
        rng = np.random.default_rng(2026)
        rgb = rng.integers(40, 230, size=(96, 96, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
        dist = np.sqrt((yy - 48.0) ** 2 + (xx - 48.0) ** 2)
        risk_map = np.clip(1.0 - dist / 40.0, 0.0, 1.0)

        rendered = render_non_occluding_cividis_contours(
            rgb, risk_map, thresholds=(0.45, 0.70, 0.85), contour_thickness=2
        )
        self.assertGreater(rendered["contour_pixel_count"], 50)
        self.assertGreater(rendered["interior_pixel_count"], 100)
        self.assertEqual(rendered["interior_max_abs_diff"], 0)
        interior = rendered["interior_unchanged_mask"]
        np.testing.assert_array_equal(rendered["overlay_u8"][interior], rgb[interior])
        self.assertEqual(rendered["highest_level_interior_max_abs_diff"], 0)

    def test_conformal_infeasible_vacuous_guard_exterior_cividis_and_native_focus(self) -> None:
        import math
        from trust_histology.data.cohort_loader import compute_native_laplacian_variance
        from trust_histology.data.overlap_graph import extract_aligned_overlap_crop_pair

        # 1. Infeasible finite-sample alpha (C=5 -> min_alpha=1/6=0.1667 > 0.10): finite JSON-safe tau_hat,
        # and LOPO (6 patients -> C_cal=5, alpha=0.15 < 1/6) must NOT report risk_controlled=True at 0% cov.
        pids_5 = [f"P{i}" for i in range(5) for _ in range(4)]
        sc_5 = np.linspace(0.1, 0.9, 20)
        lo_5 = np.clip(sc_5 * 0.8, 0.0, 1.0)
        cal_inf = calibrate_patient_cluster_conformal_threshold(sc_5, lo_5, pids_5, alpha=0.10, loss_bound=1.0)
        self.assertFalse(cal_inf["feasible"])
        self.assertTrue(math.isfinite(cal_inf["tau_hat"]))
        self.assertLess(cal_inf["tau_hat"], float(sc_5.min()))
        json.dumps(cal_inf, allow_nan=False)

        pids_6 = [f"P{i}" for i in range(6) for _ in range(4)]
        sc_6 = np.linspace(0.1, 0.9, 24)
        lo_6 = np.clip(sc_6 * 0.8, 0.0, 1.0)
        lopo_inf = evaluate_lopo_conformal_risk_control(sc_6, lo_6, pids_6, alpha=0.15, loss_bound=1.0)
        self.assertFalse(lopo_inf["all_folds_feasible"])
        self.assertTrue(lopo_inf["vacuous_zero_coverage"])
        self.assertFalse(lopo_inf["risk_controlled"])
        self.assertAlmostEqual(lopo_inf["min_achievable_alpha"], 1.0 / 6.0, places=6)

        # 2. Exterior-only Cividis ring preserves inner holes (RETR_CCOMP) & core even at large thickness
        rng = np.random.default_rng(7)
        rgb = rng.integers(30, 220, size=(80, 80, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:80, 0:80].astype(np.float32)
        dist = np.sqrt((yy - 40.0) ** 2 + (xx - 40.0) ** 2)
        ring_risk = ((dist >= 12.0) & (dist <= 26.0)).astype(np.float32)
        res_ring = render_non_occluding_cividis_contours(rgb, ring_risk, thresholds=(0.50,), contour_thickness=6)
        self.assertEqual(res_ring["highest_level_interior_max_abs_diff"], 0)
        self.assertAlmostEqual(res_ring["interior_occlusion_fraction"], 0.0, places=6)
        # Inner hole boundary pixel (inside dist < 12, adjacent to ring) must be drawn!
        self.assertTrue(bool(res_ring["contour_mask"][40, 29]))

        # 3. Overlap focus_var_b is computed on native unwarped img_b ROI (AGENTS.md §2.2), not bilinear warp
        sharp_tex = rng.integers(20, 235, size=(96, 96, 3), dtype=np.uint8)
        H_shift = np.array([[1.0, 0.0, 3.5], [0.0, 1.0, 2.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        ov = extract_aligned_overlap_crop_pair(sharp_tex, sharp_tex, H_shift, crop_size=48)
        native_full_var = compute_native_laplacian_variance(sharp_tex)
        # Unwarped native ROI stays within ~20% of native full variance (bilinear warp would drop ~45-65% on white noise!)
        self.assertGreater(ov["focus_var_b"], 0.70 * native_full_var)
        self.assertIn("ghost_total_pred", audit_sim2real_cellular_hallucination(
            np.zeros((16, 16), dtype=np.int64), np.zeros((16, 16), dtype=np.int64),
            np.zeros((16, 16), dtype=np.int64), np.zeros((16, 16), dtype=np.int64),
        ))


class TestTournamentDispatcherAndConfigs(unittest.TestCase):
    def test_yaml_configs_load_cleanly_for_all_three_tracks(self) -> None:
        for key, meta in TRACK_REGISTRY.items():
            cfg_path = REPO_ROOT / meta["default_config"]
            self.assertTrue(cfg_path.is_file(), msg=f"Missing config {cfg_path}")
            cfg = load_yaml_config(cfg_path)
            self.assertEqual(cfg.get("track"), key)
            self.assertEqual(cfg.get("seed"), 2026)
            self.assertIn("training", cfg)
            self.assertIn("model", cfg)

    def test_seed_everything_and_jsonl_logger_and_dispatch_contract(self) -> None:
        seed_everything(2026)
        a = torch.randn(4)
        seed_everything(2026)
        b = torch.randn(4)
        self.assertTrue(torch.allclose(a, b))

        with tempfile.TemporaryDirectory() as tmp:
            logger = JsonlMetricLogger(tmp)
            logger.log({"step": 1, "loss": 0.42})
            lines = (Path(tmp) / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0])
            self.assertEqual(parsed["step"], 1)

            # Verify dispatch_track executes cleanly against a mocked track module
            fake_mod = mock.MagicMock()
            fake_mod.run_smoke_test = lambda out_dir, steps=2, seed=2026: {
                "status": "ok",
                "steps": steps,
                "seed": seed,
            }
            with mock.patch("importlib.import_module", return_value=fake_mod):
                summary = dispatch_track(
                    "a",
                    config={"training": {"batch_size": 2}},
                    out_dir=Path(tmp) / "run_a",
                    smoke_test=True,
                    steps=2,
                    seed=2026,
                    device="cpu",
                )
            self.assertEqual(summary["track"], "a")
            self.assertEqual(summary["result"]["status"], "ok")
            self.assertTrue((Path(tmp) / "run_a" / "tournament_summary.json").is_file())

    def test_track_c_yaml_contract_and_tournament_hyperparam_passthrough(self) -> None:
        from trust_histology.track_c_foundation.models import OPEN_PFM_SPECS
        from trust_histology.train_tournament import build_arg_parser

        # Verify Track C YAML has valid open teacher keys ('ctranspath', not 'ctranspath_swin_1mpp')
        # and exact MRL nested dim 512 (not 384).
        cfg_c = load_yaml_config(REPO_ROOT / "configs" / "track_c_foundation_conformal.yaml")
        teachers_cfg = cfg_c["model"]["frozen_pfm_teachers"]
        self.assertEqual(teachers_cfg, ["kaiko_vitb8", "ctranspath"])
        for tk in teachers_cfg:
            self.assertIn(tk, OPEN_PFM_SPECS)
        self.assertEqual(cfg_c["model"]["matryoshka_dims"], [64, 128, 256, 512, 768])

        # Verify CLI arg parser accepts all passthrough flags
        parsed = build_arg_parser().parse_args(
            [
                "--track", "c",
                "--out-dir", "/tmp/t_out",
                "--patient-manifest", "/tmp/man.json",
                "--lr", "0.00025",
                "--val-every", "250",
                "--conformal-alpha", "0.05",
                "--teachers", "kaiko_vitb8,ctranspath",
                "--variant", "small",
            ]
        )
        self.assertEqual(parsed.patient_manifest, "/tmp/man.json")
        self.assertAlmostEqual(parsed.lr, 0.00025, places=8)
        self.assertEqual(parsed.val_every, 250)
        self.assertAlmostEqual(parsed.conformal_alpha, 0.05, places=8)
        self.assertEqual(parsed.teachers, "kaiko_vitb8,ctranspath")
        self.assertEqual(parsed.variant, "small")

        # Verify dispatch_track forwards YAML + CLI hyperparams cleanly to CLI entrypoint
        captured: list[list[str]] = []

        class _FakeTrackCTrainerMod:
            @staticmethod
            def run_track_c_cli(argv: list[str]) -> dict[str, object]:
                captured.append(list(argv))
                return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("importlib.import_module", return_value=_FakeTrackCTrainerMod):
                summary = dispatch_track(
                    "c",
                    config=cfg_c,
                    out_dir=Path(tmp) / "run_c",
                    smoke_test=False,
                    steps=100,
                    batch_size=8,
                    patient_manifest="/tmp/manifest.json",
                    lr=2e-4,
                    val_every=50,
                    conformal_alpha=0.05,
                    teachers="kaiko_vitb8,ctranspath",
                    variant="small",
                    seed=2026,
                    device="cpu",
                )
            self.assertEqual(len(captured), 1)
            argv = captured[0]
            self.assertIn("--patient-manifest", argv)
            self.assertEqual(argv[argv.index("--patient-manifest") + 1], "/tmp/manifest.json")
            self.assertIn("--lr", argv)
            self.assertEqual(argv[argv.index("--lr") + 1], "0.0002")
            self.assertIn("--val-every", argv)
            self.assertEqual(argv[argv.index("--val-every") + 1], "50")
            self.assertIn("--conformal-alpha", argv)
            self.assertEqual(argv[argv.index("--conformal-alpha") + 1], "0.05")
            self.assertIn("--teachers", argv)
            self.assertEqual(argv[argv.index("--teachers") + 1], "kaiko_vitb8,ctranspath")
            self.assertIn("--variant", argv)
            self.assertEqual(argv[argv.index("--variant") + 1], "small")
            self.assertAlmostEqual(float(summary["conformal_alpha"]), 0.05, places=6)


if __name__ == "__main__":
    unittest.main()
