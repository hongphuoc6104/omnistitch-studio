"""Unit tests for the non-circular 4-axis head-to-head benchmark vs. Baseline 0."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
import torch

from trust_histology.eval import (
    BenchmarkConfig,
    apply_dry_mie_grit_perturbation,
    build_bigr_glass_ratio_pair,
    build_negative_control_probes,
    build_overlap_benchmark_pairs,
    compute_multiscale_he_patch_swd,
    compute_rankme,
    compute_unbiased_rbf_mmd2,
    compute_wasserstein1_quantiles,
    compute_worm_ridge_and_chromatic_metrics,
    discover_default_eval_assets,
    evaluate_axis1_optical_stain_fidelity,
    evaluate_axis2_overlap_selective_risk,
    evaluate_axis3_negative_controls,
    evaluate_axis4_foundation_representation,
    extract_native_10x_val_panel_crops,
    extract_real_he_reference_crops,
    format_head_to_head_table,
    run_head_to_head_benchmark,
)
from trust_histology.eval.benchmark_vs_baseline0 import (
    WAVE5_SIX_COLUMN_TITLES,
    _pick_best_track_a_ckpt,
    _pick_latest_track_a_val_panel,
    _run_stainer_batch,
    _synthesize_realistic_canvas,
    _white_balance_u8_native,
    compute_sealed_phikonv2_feature_metrics,
    load_track_a_10x,
    load_track_b_10x,
    load_track_c_hybrid_10x,
    main as benchmark_cli_main,
    render_wave5_six_column_panel,
)
from trust_histology.track_a_bridge.models import OverlapStochasticBridgeNet
from trust_histology.track_b_sim2real.models import BioSim2RealPanopticNet
from trust_histology.track_c_foundation.cgen_models import DryBridgeLPFTGenNet


class TestEvalBenchmarkVsBaseline0(unittest.TestCase):
    """Comprehensive verification of all 4 benchmark axes, invariants, and CLI."""

    def test_01_wasserstein1_quantiles_and_rankme_invariants(self) -> None:
        rng = np.random.default_rng(2026)
        ref = rng.uniform(0.1, 0.8, size=512)
        same = ref.copy()
        shifted = ref + 0.35

        w_zero = compute_wasserstein1_quantiles(same, ref, n_quantiles=32)
        w_shift = compute_wasserstein1_quantiles(shifted, ref, n_quantiles=32)
        self.assertAlmostEqual(w_zero, 0.0, places=10)
        self.assertAlmostEqual(w_shift, 0.35, places=6)

        with self.assertRaises(ValueError):
            compute_wasserstein1_quantiles(np.array([]), ref)

        # RankMe: collapsed rank-1 matrix -> ~1.0, full-rank orthogonal matrix -> exact D
        collapsed = np.ones((16, 12), dtype=np.float64)
        ortho = np.eye(12, dtype=np.float64)
        rm_collapsed = compute_rankme(collapsed)
        rm_ortho = compute_rankme(ortho)
        self.assertAlmostEqual(rm_collapsed, 1.0, places=5)
        self.assertAlmostEqual(rm_ortho, 12.0, places=5)
        self.assertGreater(rm_ortho, rm_collapsed * 8.0)

        with self.assertRaises(ValueError):
            compute_rankme(np.ones((1, 8), dtype=np.float64))

    def test_02_strict_3x3_overlap_pairs_and_grid_extraction(self) -> None:
        rng = np.random.default_rng(7)
        canvas = _synthesize_realistic_canvas(320, rng, domain="unstained")
        pairs = build_overlap_benchmark_pairs(
            [("syn_0", canvas)], n_pairs=2, crop_size=128, seed=2026
        )
        self.assertEqual(len(pairs), 2)
        for p in pairs:
            self.assertEqual(p["crop_a_u8"].shape, (128, 128, 3))
            self.assertEqual(p["crop_b_u8"].shape, (128, 128, 3))
            self.assertEqual(p["H_a_to_b"].shape, (3, 3))
            self.assertEqual(p["H_b_to_a"].shape, (3, 3))
            prod = p["H_a_to_b"] @ p["H_b_to_a"]
            prod_norm = prod / float(prod[2, 2])
            self.assertLess(float(np.max(np.abs(prod_norm - np.eye(3)))), 1e-10)

        # Native 1:1 grid extraction (4x4 grid of 160x160 tiles -> 16 exact 96x96 crops)
        grid = np.zeros((640, 640, 3), dtype=np.uint8)
        grid[32:128, 32:128] = 177
        extracted = extract_real_he_reference_crops(grid, crop_size=96, grid_rc=(4, 4))
        self.assertEqual(len(extracted), 16)
        self.assertEqual(extracted[0].shape, (96, 96, 3))
        self.assertEqual(int(extracted[0].min()), 177)
        self.assertEqual(int(extracted[0].max()), 177)

    def test_03_bigr_pair_and_negative_control_probes_physics(self) -> None:
        rng = np.random.default_rng(13)
        tho = _synthesize_realistic_canvas(256, rng, domain="unstained")
        he_ref = _synthesize_realistic_canvas(128, rng, domain="he")

        bigr = build_bigr_glass_ratio_pair([("syn", tho)], core_size=64, frame_size=128)
        y0, y1, x0, x1 = bigr["core_bbox_yxyx"]
        self.assertEqual(bigr["low_glass_u8"].shape, (128, 128, 3))
        self.assertEqual(bigr["high_glass_u8"].shape, (128, 128, 3))
        # Exact bit-identical native 1:1 core between low-glass and high-glass frames
        self.assertTrue(
            np.array_equal(
                bigr["low_glass_u8"][y0:y1, x0:x1], bigr["high_glass_u8"][y0:y1, x0:x1]
            )
        )

        controls = build_negative_control_probes(
            [("syn", tho)], [he_ref], size=96, seed=2026
        )
        self.assertEqual(set(controls.keys()), {"clean_glass", "ghost_crypt", "anucleate_rbc"})
        # Anucleate-RBC probe must have substantially elevated intrinsic heme Q-band Δ_heme
        self.assertGreater(controls["anucleate_rbc"]["delta_heme_mean"], 0.15)
        self.assertLess(controls["clean_glass"]["delta_heme_mean"], 0.05)

        grit = apply_dry_mie_grit_perturbation([he_ref], amplitude=0.06, seed=2026)
        self.assertEqual(len(grit), 1)
        self.assertEqual(grit[0].shape, he_ref.shape)
        self.assertGreater(
            float(np.mean(np.abs(grit[0].astype(np.float32) - he_ref.astype(np.float32)))),
            1.0,
        )

    def test_04_axis2_selective_risk_proves_calibrated_uncertainty_beats_flat_baseline(self) -> None:
        """Axis 2 must verify deterministic baseline has flat risk while calibrated uncertainty drops risk."""
        h = w = 64
        rng = np.random.default_rng(42)
        base_crop = _synthesize_realistic_canvas(h, rng, domain="unstained")
        pair = {
            "pair_id": "pair_00",
            "source_tag": "unit",
            "origin_xy": (0, 0),
            "crop_a_u8": base_crop,
            "crop_b_u8": base_crop,
            "H_a_to_b": np.eye(3, dtype=np.float64),
            "H_b_to_a": np.eye(3, dtype=np.float64),
        }

        # Build view A and view B predictions where right half has large cross-view error
        pred_a_rgb = torch.full((1, 3, h, w), 0.72, dtype=torch.float32)
        pred_a_rgb[:, 1, :, :] = 0.50
        pred_b_rgb = pred_a_rgb.clone()
        pred_b_rgb[:, :, :, w // 2 :] = torch.tensor([0.25, 0.15, 0.45]).view(1, 3, 1, 1)

        unc_flat = np.zeros((1, h, w), dtype=np.float32)
        unc_cal = np.full((1, h, w), 0.05, dtype=np.float32)
        unc_cal[:, :, w // 2 :] = 0.85

        preds_a = {
            "baseline0": {"rgb01": pred_a_rgb, "unc_map": unc_flat},
            "calibrated": {"rgb01": pred_a_rgb, "unc_map": unc_cal},
        }
        preds_b = {
            "baseline0": {"rgb01": pred_b_rgb, "unc_map": unc_flat},
            "calibrated": {"rgb01": pred_b_rgb, "unc_map": unc_cal},
        }
        res = evaluate_axis2_overlap_selective_risk(
            overlap_pairs=[pair], stainer_preds_a=preds_a, stainer_preds_b=preds_b, block_size=16
        )
        m_b0 = res["models"]["baseline0"]
        m_cal = res["models"]["calibrated"]

        # Deterministic baseline risk is flat across 100%, 80%, 60% coverage
        self.assertTrue(m_b0["uncertainty_is_constant"])
        self.assertAlmostEqual(m_b0["risk_at_cov_100"], m_b0["risk_at_cov_60"], places=5)
        self.assertEqual(m_b0["var_error_spearman"], 0.0)

        # Calibrated uncertainty achieves strongly positive Spearman and strictly lower AURC & risk@60%
        self.assertFalse(m_cal["uncertainty_is_constant"])
        self.assertGreater(m_cal["var_error_spearman"], 0.6)
        self.assertLess(m_cal["aurc"], m_b0["aurc"])
        self.assertLess(m_cal["risk_at_cov_60"], m_cal["risk_at_cov_100"])

    def test_05_axis3_negative_control_detects_purple_nuclear_hallucination(self) -> None:
        sz = 64
        mask = np.ones((sz, sz), dtype=bool)
        controls = {
            "clean_glass": {"rgb_u8": np.full((sz, sz, 3), 240, dtype=np.uint8), "control_mask": mask, "delta_heme_mean": 0.0},
            "ghost_crypt": {"rgb_u8": np.full((sz, sz, 3), 220, dtype=np.uint8), "control_mask": mask, "delta_heme_mean": 0.01},
            "anucleate_rbc": {"rgb_u8": np.full((sz, sz, 3), 200, dtype=np.uint8), "control_mask": mask, "delta_heme_mean": 0.25},
        }
        # Clean neutral/pink output vs deep purple Hematoxylin hallucination on RBC control
        clean_rgb = torch.full((3, 3, sz, sz), 0.96, dtype=torch.float32)
        halluc_rgb = clean_rgb.clone()
        # Deep basophilic nuclear spot (20x20 px -> >= 12 px connected component) on RBC control
        halluc_rgb[2, 0, 16:36, 16:36] = 0.20
        halluc_rgb[2, 1, 16:36, 16:36] = 0.16
        halluc_rgb[2, 2, 16:36, 16:36] = 0.45

        res = evaluate_axis3_negative_controls(
            controls=controls,
            stainer_control_preds={
                "safe": {"rgb01": clean_rgb, "unc_map": np.zeros((3, sz, sz), dtype=np.float32)},
                "halluc": {"rgb01": halluc_rgb, "unc_map": np.zeros((3, sz, sz), dtype=np.float32)},
            },
        )
        self.assertEqual(res["models"]["safe"]["total_fp_nuclear_instances"], 0)
        self.assertAlmostEqual(res["models"]["safe"]["overall_fp_nuclear_od_rate"], 0.0, places=6)
        self.assertGreaterEqual(
            res["models"]["halluc"]["controls"]["anucleate_rbc"]["fp_nuclear_instances"], 1
        )
        self.assertGreater(
            res["models"]["halluc"]["controls"]["anucleate_rbc"]["fp_nuclear_od_rate"], 0.05
        )

    def test_06_full_synthetic_e2e_pipeline_and_cli_zero_warnings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_vs_b0_") as tmp:
            out_json = Path(tmp) / "smoke_head2head.json"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                cfg = BenchmarkConfig(
                    synthetic=True,
                    n_stain_pairs=1,
                    n_repr_pairs=2,
                    crop_size=64,
                    neg_control_size=64,
                    bigr_core_size=32,
                    bigr_frame_size=64,
                    track_a_k=2,
                    track_a_nfe=1,
                    output_json=str(out_json),
                )
                results = run_head_to_head_benchmark(cfg)
                runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
                self.assertEqual(len(runtime_warns), 0, f"Unexpected RuntimeWarnings: {runtime_warns}")

            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], "ctup_head2head_vs_baseline0_v1.0")
            self.assertTrue(loaded["evaluation_protocol"]["zero_downsampling_lapvar"])
            self.assertTrue(loaded["evaluation_protocol"]["strict_3x3_warp_perspective"])
            self.assertTrue(loaded["evaluation_protocol"]["law04_sealed_judge_excluded"])

            # Verify all 4 axes populated for every expected comparator
            self.assertEqual(
                set(loaded["axis1_optical_stain_fidelity"]["models"].keys()),
                {"baseline0", "track_a", "track_b"},
            )
            self.assertTrue(
                loaded["axis2_overlap_equivariance_selective_risk"]["models"]["baseline0"][
                    "uncertainty_is_constant"
                ]
            )
            self.assertEqual(
                set(loaded["axis3_negative_control_hallucination_safety"]["models"].keys()),
                {"baseline0", "track_a", "track_b"},
            )
            a4_tc = loaded["axis4_foundation_representation"]["models"]["track_c_trained"]
            self.assertEqual(
                set(a4_tc["matryoshka_64_to_768"].keys()),
                {"64", "128", "256", "512", "768"},
            )

            table = format_head_to_head_table(loaded)
            self.assertIn("Baseline 0 (ResNet-9)", table)
            self.assertIn("Axis 4 (Foundation Representation)", table)

            # Verify CLI entrypoint succeeds cleanly in synthetic mode
            cli_out = Path(tmp) / "cli_smoke.json"
            rc = benchmark_cli_main(
                [
                    "--synthetic",
                    "--n-stain-pairs",
                    "1",
                    "--n-repr-pairs",
                    "2",
                    "--crop-size",
                    "64",
                    "--out",
                    str(cli_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.is_file())

    def test_07_asset_discovery_prefers_highest_step_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="discover_ckpt_") as tmp:
            root = Path(tmp)
            (root / "paper_nckh_unpaired_he" / "10x").mkdir(parents=True)
            (root / "paper_nckh_unpaired_he" / "10x" / "10x_blended_u18_deployed.safe.pth").write_bytes(b"0")

            ta_dir = root / "lvtn_trust_calibrated_2026" / "track_a_stochastic_bridge_10x"
            ta_dir.mkdir(parents=True)
            (ta_dir / "best_safe_weights.pt").write_bytes(b"0")
            (ta_dir / "last.pt").write_bytes(b"0")
            (ta_dir / "safe_weights_step_002500.pt").write_bytes(b"0")

            tb_dir = root / "lvtn_trust_calibrated_2026" / "track_b_sim2real_panoptic_10x"
            tb_dir.mkdir(parents=True)
            (tb_dir / "track_b_stage1_done.pt").write_bytes(b"0")
            (tb_dir / "track_b_step_500.pt").write_bytes(b"0")
            (tb_dir / "track_b_step_1000.pt").write_bytes(b"0")

            tc_dir = root / "lvtn_trust_calibrated_2026" / "track_c_foundation_conformal_10x"
            tc_dir.mkdir(parents=True)
            (tc_dir / "checkpoint_latest.pt").write_bytes(b"0")

            found = discover_default_eval_assets(weights_root=root, eval_image_dir=root)
            self.assertTrue(str(found["track_a_ckpt"]).endswith("safe_weights_step_002500.pt"))
            self.assertTrue(str(found["track_b_ckpt"]).endswith("track_b_step_1000.pt"))
            self.assertTrue(str(found["track_c_ckpt"]).endswith("checkpoint_latest.pt"))
            self.assertTrue(str(found["baseline0_ckpt"]).endswith("10x_blended_u18_deployed.safe.pth"))

    def test_08_discover_prefers_native_10x_val_panel_over_4x_proxy_and_unpacks_col0(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory(prefix="discover_native10x_") as tmp:
            root = Path(tmp)
            vp_dir = root / "lvtn_trust_calibrated_2026" / "track_a_stochastic_bridge_10x" / "val_panels"
            vp_dir.mkdir(parents=True)
            # Create valid 4x6 256x256 (1024x1536) Track A val panel with distinct Col-0 tiles
            panel = np.zeros((1024, 1536, 3), dtype=np.uint8)
            expected_vals = [110, 140, 170, 200]
            for r, val in enumerate(expected_vals):
                panel[r * 256 : (r + 1) * 256, 0:256] = val
            panel_path = vp_dir / "step_005000.png"
            cv2.imwrite(str(panel_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

            # Also place a decoy 4X-upscaled sr_honest_*_1to1_tho.png in eval_image_dir
            img_dir = root / "eval_imgs"
            img_dir.mkdir()
            cv2.imwrite(str(img_dir / "sr_honest_decoy_1to1_tho.png"), np.full((64, 64, 3), 180, dtype=np.uint8))

            found = discover_default_eval_assets(weights_root=root, eval_image_dir=img_dir)
            self.assertEqual(found["input_resolution_status"], "native_10x_verified")
            self.assertEqual(len(found["tho_images"]), 1)
            self.assertTrue(str(found["tho_images"][0]).endswith("step_005000.png"))
            self.assertFalse(any("sr_honest_" in p for p in found["tho_images"]))

            tiles = extract_native_10x_val_panel_crops(panel, tile_size=256)
            self.assertEqual(len(tiles), 4)
            for r, val in enumerate(expected_vals):
                self.assertEqual(tiles[r].shape, (256, 256, 3))
                self.assertEqual(int(tiles[r].min()), val)
                self.assertEqual(int(tiles[r].max()), val)

            # Verify build_overlap_benchmark_pairs handles exact 256x256 native tiles seamlessly
            pairs = build_overlap_benchmark_pairs(
                [(f"panel#col0_row{r}", tiles[r]) for r in range(4)],
                n_pairs=4,
                crop_size=256,
                seed=2026,
            )
            self.assertEqual(len(pairs), 4)
            for p in pairs:
                self.assertEqual(p["crop_a_u8"].shape, (256, 256, 3))
                self.assertEqual(p["crop_b_u8"].shape, (256, 256, 3))
                self.assertEqual(p["H_a_to_b"].shape, (3, 3))

    def test_09_multiscale_patch_swd_frangi_worm_ridge_and_unbiased_mmd2(self) -> None:
        h = w = 128
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mt = np.ones((2, h, w), dtype=bool)

        # Reference / natural 2-tone H&E: smooth large glands/stroma variation + soft round C_H nuclei
        gland_field = 0.25 * np.sin(2.0 * np.pi * xx / 96.0) * np.cos(2.0 * np.pi * yy / 96.0)
        ch_nat = np.clip(0.14 + 0.08 * gland_field, 0.05, 0.30).astype(np.float32)[None, ...].repeat(2, axis=0)
        ce_nat = np.clip(0.55 + 0.22 * gland_field, 0.25, 0.85).astype(np.float32)[None, ...].repeat(2, axis=0)
        for b in range(2):
            for cy in range(20, 110, 28):
                for cx in range(20, 110, 28):
                    r2 = (yy - (cy + 3 * b)) ** 2 + (xx - cx) ** 2
                    nuc = np.exp(-r2 / (2.0 * 4.5 * 4.5)).astype(np.float32)
                    ch_nat[b] = np.clip(ch_nat[b] + 0.55 * nuc, 0.0, 1.0)
                    ce_nat[b] = np.clip(ce_nat[b] - 0.15 * nuc, 0.0, 1.0)

        # Worm-ridge artifact (DoG spaghetti): high-contrast elongated parallel dark ridges + white gaps
        wave = np.sin(2.0 * np.pi * (xx + 0.35 * yy) / 9.0)
        ch_worm = np.where(wave > 0.25, 0.85, 0.01).astype(np.float32)[None, ...].repeat(2, axis=0)
        ce_worm = np.where(wave > 0.25, 0.20, 0.01).astype(np.float32)[None, ...].repeat(2, axis=0)

        # Monochromatic purple wash: C_H > C_E everywhere, low Eosin stroma balance
        ch_wash = np.full((2, h, w), 0.45, dtype=np.float32)
        ce_wash = np.full((2, h, w), 0.22, dtype=np.float32)

        swd_zero = compute_multiscale_he_patch_swd(ch_nat, ce_nat, mt, ch_nat, ce_nat, mt)
        swd_worm = compute_multiscale_he_patch_swd(ch_worm, ce_worm, mt, ch_nat, ce_nat, mt)
        swd_wash = compute_multiscale_he_patch_swd(ch_wash, ce_wash, mt, ch_nat, ce_nat, mt)
        self.assertAlmostEqual(swd_zero["wb_patch_swd_2d"], 0.0, places=8)
        self.assertGreater(swd_worm["wb_patch_swd_2d"], 0.10)
        self.assertGreater(swd_worm["wb_patch_swd_2d_texture"], 0.08)
        self.assertGreater(swd_wash["wb_patch_swd_2d"], 0.08)

        m_nat = compute_worm_ridge_and_chromatic_metrics(ch_nat, ce_nat, mt)
        m_worm = compute_worm_ridge_and_chromatic_metrics(ch_worm, ce_worm, mt)
        m_wash = compute_worm_ridge_and_chromatic_metrics(ch_wash, ce_wash, mt)
        self.assertGreater(m_worm["frangi_worm_ridge_index"], m_nat["frangi_worm_ridge_index"] * 2.0)
        self.assertGreater(m_worm["dog_bandpass_ratio"], m_nat["dog_bandpass_ratio"] * 2.0)
        self.assertGreater(m_worm["intratissue_white_gap_fraction"], 0.30)
        self.assertGreater(m_nat["eosin_stroma_fraction"], 0.60)
        self.assertLess(m_wash["eosin_stroma_fraction"], 0.05)

        # Unbiased multi-bandwidth RBF MMD^2 (LAW-04 compliant feature distance)
        rng = np.random.default_rng(2026)
        x_a = rng.normal(0.0, 1.0, size=(12, 32))
        x_b = rng.normal(0.0, 1.0, size=(12, 32))
        x_shift = rng.normal(2.5, 1.0, size=(12, 32))
        mmd_same = compute_unbiased_rbf_mmd2(x_a, x_b)
        mmd_shift = compute_unbiased_rbf_mmd2(x_a, x_shift)
        self.assertLess(abs(mmd_same), 0.15)
        self.assertGreater(mmd_shift, 0.30)

    def test_10_axis2_track_b_uses_aleatoric_std_and_reports_vacuity_bg_vs_fg_gap(self) -> None:
        h = w = 64
        # Build input crop with left half open brightfield glass and right half dark tissue
        crop = np.full((h, w, 3), 205, dtype=np.uint8)
        crop[:, w // 2 :] = 105
        pair = {
            "pair_id": "pair_tb",
            "source_tag": "unit",
            "origin_xy": (0, 0),
            "crop_a_u8": crop,
            "crop_b_u8": crop,
            "H_a_to_b": np.eye(3, dtype=np.float64),
            "H_b_to_a": np.eye(3, dtype=np.float64),
        }
        pred_a = torch.full((1, 3, h, w), 0.92, dtype=torch.float32)
        pred_a[:, :, :, w // 2 :] = torch.tensor([0.30, 0.18, 0.50]).view(1, 3, 1, 1)
        pred_b = pred_a.clone()
        pred_b[:, :, h // 2 :, w // 2 :] = torch.tensor([0.75, 0.45, 0.65]).view(1, 3, 1, 1)

        # Track B aleatoric std matches OD error (bottom-right high); ct_vacuity is high on glass, low on nuclei
        astd = np.full((1, h, w), 0.05, dtype=np.float32)
        astd[:, h // 2 :, w // 2 :] = 0.65
        vac = np.full((1, h, w), 0.88, dtype=np.float32)
        vac[:, :, w // 2 :] = 0.55
        np_prob = np.zeros((1, h, w), dtype=np.float32)
        np_prob[:, :, w // 2 :] = 0.80

        res = evaluate_axis2_overlap_selective_risk(
            overlap_pairs=[pair],
            stainer_preds_a={
                "track_b": {
                    "rgb01": pred_a,
                    "unc_map": astd,
                    "uncertainty_target": "stain_aleatoric_std",
                    "vacuity_map": vac,
                    "vacuity_mean": float(vac.mean()),
                    "vacuity_std": float(vac.std()),
                    "panoptic_np_prob": np_prob,
                }
            },
            stainer_preds_b={
                "track_b": {
                    "rgb01": pred_b,
                    "unc_map": astd,
                    "uncertainty_target": "stain_aleatoric_std",
                    "vacuity_map": vac,
                    "vacuity_mean": float(vac.mean()),
                    "vacuity_std": float(vac.std()),
                    "panoptic_np_prob": np_prob,
                }
            },
            block_size=16,
        )
        tb = res["models"]["track_b"]
        self.assertEqual(tb["uncertainty_target"], "stain_aleatoric_std")
        self.assertGreater(tb["var_error_spearman"], 0.60)
        self.assertGreater(tb["vacuity_bg_vs_fg_gap"], 0.25)
        self.assertAlmostEqual(tb["vacuity_glass_mean"], 0.88, places=2)
        self.assertAlmostEqual(tb["vacuity_nuclear_fg_mean"], 0.55, places=2)


    # ------------------------------------------------------------------ Wave-5 additions
    def test_11_track_c_hybrid_loader_synthetic_and_checkpoint_roundtrip(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_track_c_hybrid_10x(None, device="cpu", synthetic=False)

        model, meta = load_track_c_hybrid_10x(None, device="cpu", synthetic=True)
        self.assertEqual(meta["checkpoint"], "synthetic_smoke")
        self.assertEqual(meta["variant"], "tiny")
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            out = model(x, i0_mode="clinical_wb")
        for key in ("rgb_wb_01", "c_h", "c_e", "var_od_total"):
            self.assertIn(key, out)
        self.assertEqual(tuple(out["rgb_wb_01"].shape), (1, 3, 64, 64))

        with tempfile.TemporaryDirectory(prefix="hybrid_ckpt_") as tmp:
            ckpt = Path(tmp) / "checkpoint_wiseft_final.pt"
            torch.save(
                {
                    "step": 7,
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "config_json": json.dumps({"variant": "tiny", "mag": "10X"}),
                },
                ckpt,
            )
            loaded, lmeta = load_track_c_hybrid_10x(ckpt, "cpu", "base")
            self.assertEqual(lmeta["checkpoint"], "checkpoint_wiseft_final.pt")
            self.assertEqual(lmeta["step"], 7)
            self.assertEqual(lmeta["variant"], "tiny")
            self.assertTrue(lmeta["decoder_trained"])
            self.assertIsInstance(loaded, DryBridgeLPFTGenNet)
            k0 = next(iter(model.state_dict().keys()))
            self.assertTrue(torch.equal(model.state_dict()[k0], loaded.state_dict()[k0]))

            # Config without variant + wrong fallback variant arg must still resolve via retry
            ckpt2 = Path(tmp) / "checkpoint_latest.pt"
            base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema_sd = {k: v.clone() for k, v in base_sd.items()}
            k_ema = next(k for k, v in ema_sd.items() if v.dtype.is_floating_point and v.numel() > 1)
            ema_sd[k_ema] = ema_sd[k_ema] + 0.0625
            torch.save(
                {
                    "step": 3,
                    "model_state_dict": base_sd,
                    "ema_state_dict": {"decay": 0.995, "initialized": True, "shadow": ema_sd},
                },
                ckpt2,
            )
            loaded_ema, meta2 = load_track_c_hybrid_10x(ckpt2, "cpu", "base")
            self.assertEqual(meta2["variant"], "tiny")
            self.assertTrue(meta2["used_ema"])
            self.assertEqual(meta2["weights_key"], "ema_state_dict.shadow")
            self.assertTrue(torch.equal(loaded_ema.state_dict()[k_ema], ema_sd[k_ema]))

            bad = Path(tmp) / "bad.pt"
            torch.save({"step": 1}, bad)
            with self.assertRaises(ValueError):
                load_track_c_hybrid_10x(bad)

    def test_12_track_a_v2_v1_autodetect_and_track_b_prefers_panoptic_ema(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ab_ckpt_") as tmp:
            root = Path(tmp)
            for ver in ("v2", "v1"):
                torch.manual_seed(11)
                net = OverlapStochasticBridgeNet(
                    mag="10X", base_ch=16, latent_ch=4, default_nfe=1, arch_version=ver
                )
                cfg = {
                    k: v
                    for k, v in net.get_model_config().items()
                    if isinstance(v, (int, float, str, bool))
                }
                sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                cfg_no_arch = {k: v for k, v in cfg.items() if k != "arch_version"}
                path = root / f"wiseft_track_a_{ver}.pt"
                torch.save({"step": 5, "model_config": cfg_no_arch, "safe_state_dict": sd}, path)
                loaded, meta = load_track_a_10x(path, device="cpu")
                self.assertEqual(meta["arch_version"], ver)
                self.assertEqual(loaded.arch_version, ver)
                self.assertFalse(meta["used_ema"])

            _, syn_meta = load_track_a_10x(None, synthetic=True, arch_version="v2")
            self.assertEqual(syn_meta["arch_version"], "v2")

            torch.manual_seed(12)
            pan = BioSim2RealPanopticNet(base_ch=16, magnification="10X", dropout=0.0)
            sd_net = {k: v.detach().cpu().clone() for k, v in pan.state_dict().items()}
            sd_ema = {k: v.clone() for k, v in sd_net.items()}
            k_float = next(k for k, v in sd_ema.items() if v.dtype.is_floating_point and v.numel() > 1)
            sd_ema[k_float] = sd_ema[k_float] + 0.125
            tb_path = root / "track_b_wiseft_final.pt"
            torch.save(
                {
                    "config": {"base_ch": 16, "magnification": "10X"},
                    "stage1_done": True,
                    "stage2_step": 9,
                    "panoptic_net": sd_net,
                    "panoptic_ema": sd_ema,
                },
                tb_path,
            )
            tb_model, tb_meta = load_track_b_10x(tb_path, device="cpu")
            self.assertTrue(tb_meta["used_ema"])
            self.assertTrue(torch.equal(tb_model.state_dict()[k_float], sd_ema[k_float]))
            self.assertFalse(torch.equal(tb_model.state_dict()[k_float], sd_net[k_float]))

            # Legacy payload without panoptic_ema falls back to panoptic_net
            legacy = root / "track_b_final.pt"
            torch.save({"config": {"base_ch": 16}, "panoptic_net": sd_net}, legacy)
            _, legacy_meta = load_track_b_10x(legacy, device="cpu")
            self.assertFalse(legacy_meta["used_ema"])

    def test_13_discovery_prefers_wave5_wiseft_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="discover_wiseft_") as tmp:
            root = Path(tmp) / "lvtn_trust_calibrated_2026"
            ta = root / "track_a_stochastic_bridge_10x"
            tb = root / "track_b_sim2real_panoptic_10x"
            tc = root / "track_c_hybrid_lpft_10x"
            for d in (ta, tb, tc):
                d.mkdir(parents=True)
            (ta / "safe_weights_step_009000.pt").write_bytes(b"0")
            (ta / "wiseft_track_a_final.pt").write_bytes(b"0")
            (tb / "track_b_final.pt").write_bytes(b"0")
            (tb / "track_b_wiseft_final.pt").write_bytes(b"0")
            (tc / "checkpoint_latest.pt").write_bytes(b"0")
            (tc / "checkpoint_wiseft_final.pt").write_bytes(b"0")
            found = discover_default_eval_assets(weights_root=Path(tmp), eval_image_dir=Path(tmp))
            self.assertTrue(str(found["track_a_ckpt"]).endswith("wiseft_track_a_final.pt"))
            self.assertTrue(str(found["track_b_ckpt"]).endswith("track_b_wiseft_final.pt"))
            self.assertTrue(str(found["track_c_hybrid_ckpt"]).endswith("checkpoint_wiseft_final.pt"))

    def test_14_hybrid_runner_outputs_calibrated_uncertainty_map(self) -> None:
        model, _ = load_track_c_hybrid_10x(None, synthetic=True)
        rng = np.random.default_rng(5)
        crops = [rng.integers(60, 220, size=(48, 48, 3), dtype=np.uint8) for _ in range(2)]
        dev = torch.device("cpu")
        stoch = _run_stainer_batch("track_c_hybrid", model, crops, device=dev, seed=3, track_c_k=2)
        again = _run_stainer_batch("track_c_hybrid", model, crops, device=dev, seed=3, track_c_k=2)
        det = _run_stainer_batch(
            "track_c_hybrid", model, crops, device=dev, seed=3, deterministic_track_a=True
        )
        self.assertEqual(tuple(stoch["rgb01"].shape), (2, 3, 48, 48))
        self.assertEqual(stoch["unc_map"].shape, (2, 48, 48))
        self.assertTrue(np.all(stoch["unc_map"] >= 0.0))
        self.assertTrue(torch.allclose(stoch["rgb01"], again["rgb01"]))  # seeded => reproducible
        self.assertIn("mc_var_mean", stoch)
        self.assertEqual(det["uncertainty_target"], "od_total_std_mc_plus_het")
        self.assertGreaterEqual(float(stoch["rgb01"].min()), 0.0)
        self.assertLessEqual(float(stoch["rgb01"].max()), 1.0)

    def test_15_render_wave5_six_column_panel_layout_and_cividis_row(self) -> None:
        th = tw = 32
        rng = np.random.default_rng(9)

        def tiles(n: int) -> list:
            return [rng.integers(0, 255, size=(th, tw, 3), dtype=np.uint8) for _ in range(n)]

        unst, b0, ta, tb, hy, he = tiles(2), tiles(2), tiles(2), tiles(2), tiles(2), tiles(2)
        unc = {k: [rng.random((th, tw)).astype(np.float32) for _ in range(2)] for k in ("track_a", "track_c_hybrid")}
        with tempfile.TemporaryDirectory(prefix="panel_") as tmp:
            out = Path(tmp) / "panel.png"
            panel = render_wave5_six_column_panel(
                unst, b0, ta, tb, hy, he, uncertainty_maps=unc, out_path=out
            )
            self.assertTrue(out.is_file())
            self.assertEqual(panel.dtype, np.uint8)
            self.assertEqual(panel.shape[1], 6 * tw + 5 * 2)
            # header + 4 rows (sample0, unc0, sample1, unc1) + 3 inter-row gaps
            self.assertEqual(panel.shape[0], 40 + 4 * th + 3 * 2)
            plain = render_wave5_six_column_panel(unst, b0, ta, tb, hy, he)
            self.assertEqual(plain.shape[0], 40 + 2 * th + 2)
            self.assertTrue(np.array_equal(plain[40 : 40 + th, :tw], unst[0]))  # col 1 = unstained
            self.assertTrue(np.array_equal(plain[40 : 40 + th, 5 * (tw + 2) :], he[0]))  # col 6 = real H&E
            self.assertTrue(np.array_equal(plain[40 : 40 + th, 4 * (tw + 2) : 4 * (tw + 2) + tw], hy[0]))
            # header is not blank (titles drawn)
            self.assertLess(int(plain[:40].min()), 255)
            # NaN/zero uncertainty maps must render cleanly with zero RuntimeWarning
            nan_unc = {
                "baseline0": [np.zeros((th, tw), dtype=np.float32)],
                "track_c_hybrid": [np.full((th, tw), np.nan, dtype=np.float32)],
            }
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                nan_panel = render_wave5_six_column_panel(
                    unst[:1], b0[:1], ta[:1], tb[:1], hy[:1], he[:1], uncertainty_maps=nan_unc
                )
            self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
            self.assertEqual(nan_panel.shape[0], 40 + 2 * th + 2)
            # missing model tiles degrade to an n/a placeholder without raising
            ph = render_wave5_six_column_panel(unst, b0, ta, tb, [], he)
            self.assertEqual(ph.shape, plain.shape)
            self.assertFalse(np.array_equal(ph[40 : 40 + th, 4 * (tw + 2) : 4 * (tw + 2) + tw], hy[0]))
        self.assertEqual(len(WAVE5_SIX_COLUMN_TITLES), 6)
        self.assertTrue(WAVE5_SIX_COLUMN_TITLES[4].startswith("5. Track C-Hybrid"))
        with self.assertRaises(ValueError):
            render_wave5_six_column_panel([], [], [], [], [], [])

    def test_16_sealed_phikonv2_metrics_offline_mock_deterministic(self) -> None:
        rng = np.random.default_rng(21)
        real = [
            np.clip(rng.normal([205, 120, 170], 18, size=(48, 48, 3)), 0, 255).astype(np.uint8)
            for _ in range(6)
        ]
        close = [
            np.clip(rng.normal([205, 120, 170], 18, size=(48, 48, 3)), 0, 255).astype(np.uint8)
            for _ in range(6)
        ]
        far = [np.full((48, 48, 3), 250, dtype=np.uint8) for _ in range(6)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res = compute_sealed_phikonv2_feature_metrics(
                real, {"close": close, "far": far}, backend="mock", seed=4
            )
            res2 = compute_sealed_phikonv2_feature_metrics(
                real, {"close": close, "far": far}, backend="mock", seed=4
            )
        self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
        self.assertTrue(res["is_mock"])
        self.assertTrue(res["law04_sealed_judge_isolated"])
        self.assertEqual(res, res2)
        self.assertEqual(res["n_real_he"], 6)
        self.assertGreater(res["models"]["far"]["mmd2_vs_real_he"], res["models"]["close"]["mmd2_vs_real_he"])
        self.assertGreater(
            res["models"]["close"]["cosine_to_real_centroid"],
            res["models"]["far"]["cosine_to_real_centroid"],
        )
        with self.assertRaises(ValueError):
            compute_sealed_phikonv2_feature_metrics(real, {"x": close}, backend="bogus")
        with self.assertRaises(ValueError):
            compute_sealed_phikonv2_feature_metrics([], {"x": close}, backend="mock")

    def test_17_full_synthetic_e2e_with_track_c_hybrid_five_axes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bench_hybrid_") as tmp:
            panel_path = Path(tmp) / "wave5_panel.png"
            out_json = Path(tmp) / "hybrid.json"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                cfg = BenchmarkConfig(
                    synthetic=True,
                    n_stain_pairs=1,
                    n_repr_pairs=2,
                    crop_size=64,
                    neg_control_size=64,
                    bigr_core_size=32,
                    bigr_frame_size=64,
                    track_a_k=2,
                    track_a_nfe=1,
                    output_json=str(out_json),
                    include_track_c_hybrid=True,
                    include_sealed_phikonv2=True,
                    wave5_panel_path=str(panel_path),
                )
                res = run_head_to_head_benchmark(cfg)
            runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(len(runtime_warns), 0, f"Unexpected RuntimeWarnings: {runtime_warns}")

            expected = {"baseline0", "track_a", "track_b", "track_c_hybrid"}
            self.assertEqual(set(res["axis1_optical_stain_fidelity"]["models"].keys()), expected)
            self.assertEqual(set(res["axis2_overlap_equivariance_selective_risk"]["models"].keys()), expected)
            self.assertEqual(set(res["axis3_negative_control_hallucination_safety"]["models"].keys()), expected)
            hy1 = res["axis1_optical_stain_fidelity"]["models"]["track_c_hybrid"]
            for key in ("w1_he_mean", "clean_glass_od_leak", "bigr_hue_invariance", "native_1to1_lapvar_raw"):
                self.assertIn(key, hy1)
            hy2 = res["axis2_overlap_equivariance_selective_risk"]["models"]["track_c_hybrid"]
            for key in ("overlap_od_mae", "var_error_spearman", "aurc"):
                self.assertIn(key, hy2)
            self.assertEqual(hy2["uncertainty_target"], "od_total_std_mc_plus_het")
            hy3 = res["axis3_negative_control_hallucination_safety"]["models"]["track_c_hybrid"]
            self.assertEqual(set(hy3["controls"].keys()), {"clean_glass", "ghost_crypt", "anucleate_rbc"})
            self.assertTrue(res["evaluation_protocol"]["track_c_hybrid_included"])
            self.assertEqual(res["models_loaded"]["track_c_hybrid"]["checkpoint"], "synthetic_smoke")
            self.assertIn("track_c_hybrid_vs_baseline0", res["head_to_head_summary"])

            a5 = res["axis5_sealed_phikonv2_feature_metrics"]
            self.assertTrue(a5["is_mock"])
            self.assertEqual(set(a5["models"].keys()), expected)

            self.assertTrue(panel_path.is_file())
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["schema_version"], res["schema_version"])
            table = format_head_to_head_table(res)
            self.assertIn(
                "| Metric | Baseline 0 (ResNet-9) | Track A (Bridge) | Track B (Panoptic) | Track C-Hybrid (LP-FT + Conformal) |",
                table,
            )
            self.assertIn("Axis 5 (Sealed Phikon-v2", table)

            # Legacy default (hybrid not requested) must stay a 3-stainer schema
            legacy = run_head_to_head_benchmark(
                BenchmarkConfig(
                    synthetic=True,
                    n_stain_pairs=1,
                    n_repr_pairs=2,
                    crop_size=64,
                    neg_control_size=64,
                    bigr_core_size=32,
                    bigr_frame_size=64,
                )
            )
            self.assertNotIn("track_c_hybrid", legacy["axis1_optical_stain_fidelity"]["models"])
            self.assertNotIn("axis5_sealed_phikonv2_feature_metrics", legacy)
            self.assertFalse(legacy["evaluation_protocol"]["track_c_hybrid_included"])

    def test_18_discover_track_c_hybrid_cgen_track_a_subdirs_and_newest_val_panel(self) -> None:
        with tempfile.TemporaryDirectory(prefix="discover_p0p1_") as tmp:
            w_root = Path(tmp)
            lvtn = w_root / "lvtn_trust_calibrated_2026"

            # 1. discover_default_eval_assets must search track_c_hybrid_cgen_10x BEFORE track_c_hybrid_lpft_10x
            cgen_dir = lvtn / "track_c_hybrid_cgen_10x"
            lpft_dir = lvtn / "track_c_hybrid_lpft_10x"
            cgen_dir.mkdir(parents=True)
            lpft_dir.mkdir(parents=True)
            (lpft_dir / "checkpoint_wiseft_final.pt").write_bytes(b"lpft")
            (cgen_dir / "checkpoint_wiseft_final.pt").write_bytes(b"cgen")

            # 2. _pick_best_track_a_ckpt must search both track_a_dir and track_a_dir/checkpoints
            ta_dir = lvtn / "track_a_stochastic_bridge_10x"
            ta_ck_dir = ta_dir / "checkpoints"
            ta_ck_dir.mkdir(parents=True)
            (ta_ck_dir / "best_safe_weights.pt").write_bytes(b"best")
            self.assertEqual(_pick_best_track_a_ckpt(ta_dir), ta_ck_dir / "best_safe_weights.pt")
            (ta_ck_dir / "last.pt").write_bytes(b"last")
            self.assertEqual(_pick_best_track_a_ckpt(ta_dir), ta_ck_dir / "last.pt")
            (ta_ck_dir / "safe_weights_step_001400.pt").write_bytes(b"s1400")
            self.assertEqual(_pick_best_track_a_ckpt(ta_dir), ta_ck_dir / "safe_weights_step_001400.pt")
            (ta_ck_dir / "wiseft_track_a_final.pt").write_bytes(b"wiseft")
            self.assertEqual(_pick_best_track_a_ckpt(ta_dir), ta_ck_dir / "wiseft_track_a_final.pt")

            # 3. _pick_latest_track_a_val_panel must check both val_panels/ and top-level, preferring newest mtime
            vp_dir = ta_dir / "val_panels"
            vp_dir.mkdir(parents=True)
            stale_w4 = vp_dir / "step_005000.png"
            fresh_w5 = ta_dir / "step_001400.png"
            stale_w4.write_bytes(b"w4")
            fresh_w5.write_bytes(b"w5")
            os.utime(stale_w4, (1_700_000_000, 1_700_000_000))
            os.utime(fresh_w5, (1_700_005_000, 1_700_005_000))
            self.assertEqual(_pick_latest_track_a_val_panel(ta_dir), fresh_w5)

            # Equal mtime breaks ties by higher step number
            os.utime(stale_w4, (1_700_005_000, 1_700_005_000))
            self.assertEqual(_pick_latest_track_a_val_panel(ta_dir), stale_w4)

            # Re-set fresh_w5 newer and verify discover_default_eval_assets picks cgen + checkpoints/wiseft + fresh panel
            os.utime(fresh_w5, (1_700_009_000, 1_700_009_000))
            found = discover_default_eval_assets(weights_root=w_root)
            self.assertEqual(found["track_c_hybrid_ckpt"], str(cgen_dir / "checkpoint_wiseft_final.pt"))
            self.assertEqual(found["track_a_ckpt"], str(ta_ck_dir / "wiseft_track_a_final.pt"))
            self.assertEqual(found["tho_images"], (str(fresh_w5),))
            self.assertEqual(found["input_resolution_status"], "native_10x_verified")

    def test_19_track_c_hybrid_missing_ckpt_raises_and_auto_populates_from_discovery(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory(prefix="hybrid_strict_") as tmp:
            root = Path(tmp)
            missing_pt = root / "does_not_exist.pt"
            with self.assertRaises(FileNotFoundError):
                load_track_c_hybrid_10x(missing_pt, device="cpu", synthetic=False)
            with self.assertRaises(FileNotFoundError):
                load_track_c_hybrid_10x(None, device="cpu", synthetic=False)

            # Create real native PNGs on disk so run_head_to_head_benchmark runs with use_synthetic=False
            rng = np.random.default_rng(123)
            tho_p = root / "native_10x_tho_0.png"
            he_p = root / "real_10x_he_grid.png"
            tho_img = _synthesize_realistic_canvas(160, rng, domain="unstained")
            he_grid = _synthesize_realistic_canvas(256, rng, domain="he")
            cv2.imwrite(str(tho_p), cv2.cvtColor(tho_img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(he_p), cv2.cvtColor(he_grid, cv2.COLOR_RGB2BGR))

            # Build a real serialized Track C-Hybrid tiny checkpoint under track_c_hybrid_cgen_10x/
            syn_hy, _ = load_track_c_hybrid_10x(None, device="cpu", synthetic=True)
            hy_dir = root / "lvtn_trust_calibrated_2026" / "track_c_hybrid_cgen_10x"
            hy_dir.mkdir(parents=True)
            hy_ckpt = hy_dir / "checkpoint_wiseft_final.pt"
            torch.save(
                {
                    "step": 4500,
                    "model_state_dict": {k: v.detach().cpu() for k, v in syn_hy.state_dict().items()},
                    "config_json": json.dumps({"variant": "tiny", "mag": "10X"}),
                },
                hy_ckpt,
            )

            # Case A: include_track_c_hybrid=True with no discovered checkpoint on real data MUST raise FileNotFoundError
            with mock.patch(
                "trust_histology.eval.benchmark_vs_baseline0.discover_default_eval_assets",
                return_value={
                    "baseline0_ckpt": None,
                    "track_a_ckpt": None,
                    "track_b_ckpt": None,
                    "track_c_ckpt": None,
                    "track_c_hybrid_ckpt": None,
                    "tho_images": (str(tho_p),),
                    "input_resolution_status": "native_10x_verified",
                    "he_ref_image": str(he_p),
                    "output_json": None,
                },
            ):
                with self.assertRaises(FileNotFoundError):
                    run_head_to_head_benchmark(
                        BenchmarkConfig(
                            synthetic=False,
                            include_track_c_hybrid=True,
                            track_c_hybrid_ckpt=None,
                            n_stain_pairs=1,
                            n_repr_pairs=1,
                            crop_size=64,
                            neg_control_size=64,
                            bigr_core_size=32,
                            bigr_frame_size=64,
                            track_a_k=2,
                            track_a_nfe=1,
                        )
                    )

            # Case B: include_track_c_hybrid=True with cfg.track_c_hybrid_ckpt=None auto-populates from discovery
            with mock.patch(
                "trust_histology.eval.benchmark_vs_baseline0.discover_default_eval_assets",
                return_value={
                    "baseline0_ckpt": None,
                    "track_a_ckpt": None,
                    "track_b_ckpt": None,
                    "track_c_ckpt": None,
                    "track_c_hybrid_ckpt": str(hy_ckpt),
                    "tho_images": (str(tho_p),),
                    "input_resolution_status": "native_10x_verified",
                    "he_ref_image": str(he_p),
                    "output_json": None,
                },
            ):
                res = run_head_to_head_benchmark(
                    BenchmarkConfig(
                        synthetic=False,
                        include_track_c_hybrid=True,
                        track_c_hybrid_ckpt=None,
                        n_stain_pairs=1,
                        n_repr_pairs=1,
                        crop_size=64,
                        neg_control_size=64,
                        bigr_core_size=32,
                        bigr_frame_size=64,
                        track_a_k=2,
                        track_a_nfe=1,
                    )
                )
            self.assertEqual(res["models_loaded"]["track_c_hybrid"]["checkpoint"], "checkpoint_wiseft_final.pt")
            self.assertEqual(res["models_loaded"]["track_c_hybrid"]["step"], 4500)
            self.assertTrue(res["models_loaded"]["track_c_hybrid"]["decoder_trained"])

    def test_20_wave5_defaults_phikonv2_flags_require_real_and_axis5_white_balance(self) -> None:
        # 1. Verify Wave-5 defaults on BenchmarkConfig
        default_cfg = BenchmarkConfig()
        self.assertEqual(default_cfg.track_a_k, 4)
        self.assertEqual(default_cfg.track_a_nfe, 2)
        self.assertFalse(default_cfg.allow_phikonv2_download)
        self.assertFalse(default_cfg.require_real_phikonv2)

        # 2. Verify CLI flags wire defaults and new Phikon-v2 options into BenchmarkConfig
        captured_cfgs = []

        def _fake_run(cfg: BenchmarkConfig) -> dict:
            captured_cfgs.append(cfg)
            return {}

        with mock.patch(
            "trust_histology.eval.benchmark_vs_baseline0.run_head_to_head_benchmark",
            side_effect=_fake_run,
        ), mock.patch(
            "trust_histology.eval.benchmark_vs_baseline0.format_head_to_head_table",
            return_value="ok",
        ):
            rc = benchmark_cli_main(
                ["--synthetic", "--allow-phikonv2-download", "--require-real-phikonv2"]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured_cfgs), 1)
        cli_cfg = captured_cfgs[0]
        self.assertEqual(cli_cfg.track_a_k, 4)
        self.assertEqual(cli_cfg.track_a_nfe, 2)
        self.assertTrue(cli_cfg.include_sealed_phikonv2)
        self.assertTrue(cli_cfg.allow_phikonv2_download)
        self.assertTrue(cli_cfg.require_real_phikonv2)

        # 3. Verify Axis 5 receives white-balanced he_ref_crops & preds_all + allow_download propagation
        a5_calls = []
        real_compute = compute_sealed_phikonv2_feature_metrics

        def _spy_axis5(real_crops, model_crops, **kwargs):
            a5_calls.append((real_crops, model_crops, kwargs))
            return real_compute(real_crops, model_crops, **kwargs)

        with mock.patch(
            "trust_histology.eval.benchmark_vs_baseline0.compute_sealed_phikonv2_feature_metrics",
            side_effect=_spy_axis5,
        ):
            res = run_head_to_head_benchmark(
                BenchmarkConfig(
                    synthetic=True,
                    n_stain_pairs=1,
                    n_repr_pairs=1,
                    crop_size=64,
                    neg_control_size=64,
                    bigr_core_size=32,
                    bigr_frame_size=64,
                    track_a_k=2,
                    track_a_nfe=1,
                    include_sealed_phikonv2=True,
                    allow_phikonv2_download=True,
                    require_real_phikonv2=False,
                )
            )
        self.assertEqual(len(a5_calls), 1)
        passed_real, passed_models, passed_kwargs = a5_calls[0]
        self.assertTrue(passed_kwargs["allow_download"])
        self.assertTrue(res["axis5_sealed_phikonv2_feature_metrics"]["inputs_white_balanced"])
        # Synthetic gray-glass H&E has raw background ~188; after _white_balance_u8_native its 95th percentile >= 230
        self.assertGreaterEqual(float(np.percentile(passed_real[0], 95)), 230.0)
        for mk, crops_list in passed_models.items():
            self.assertGreater(len(crops_list), 0, f"Empty crops for {mk}")
            re_wb = _white_balance_u8_native(crops_list[0])
            self.assertLess(
                float(np.mean(np.abs(crops_list[0].astype(np.float32) - re_wb.astype(np.float32)))),
                8.0,
            )

        # 4. Verify require_real_phikonv2=True raises RuntimeError when Axis 5 returns is_mock=True
        with mock.patch(
            "trust_histology.eval.benchmark_vs_baseline0.compute_sealed_phikonv2_feature_metrics",
            return_value={
                "backend": "mock_deterministic_offline",
                "is_mock": True,
                "fallback_reason": "offline",
                "law04_sealed_judge_isolated": True,
                "feature_dim": 64,
                "n_real_he": 4,
                "models": {},
            },
        ):
            with self.assertRaises(RuntimeError):
                run_head_to_head_benchmark(
                    BenchmarkConfig(
                        synthetic=True,
                        n_stain_pairs=1,
                        n_repr_pairs=1,
                        crop_size=64,
                        neg_control_size=64,
                        bigr_core_size=32,
                        bigr_frame_size=64,
                        track_a_k=2,
                        track_a_nfe=1,
                        include_sealed_phikonv2=True,
                        require_real_phikonv2=True,
                    )
                )

        # 5. Verify require_real_phikonv2=True succeeds when real 1024-D features (is_mock=False) are returned
        def _fake_real_extract(pool, *, device, allow_download):
            self.assertTrue(allow_download)
            rng_f = np.random.default_rng(77)
            feats = rng_f.normal(0.0, 1.0, size=(len(pool), 1024)).astype(np.float64)
            feats /= np.linalg.norm(feats, axis=1, keepdims=True)
            return feats, "owkin/phikon-v2@transformers"

        with mock.patch(
            "trust_histology.eval.benchmark_vs_baseline0._try_extract_phikonv2_features",
            side_effect=_fake_real_extract,
        ):
            res_real = run_head_to_head_benchmark(
                BenchmarkConfig(
                    synthetic=True,
                    n_stain_pairs=1,
                    n_repr_pairs=1,
                    crop_size=64,
                    neg_control_size=64,
                    bigr_core_size=32,
                    bigr_frame_size=64,
                    track_a_k=2,
                    track_a_nfe=1,
                    include_sealed_phikonv2=True,
                    allow_phikonv2_download=True,
                    require_real_phikonv2=True,
                )
            )
        a5_real = res_real["axis5_sealed_phikonv2_feature_metrics"]
        self.assertFalse(a5_real["is_mock"])
        self.assertEqual(a5_real["backend"], "owkin/phikon-v2@transformers")
        self.assertEqual(a5_real["feature_dim"], 1024)
        self.assertTrue(a5_real["inputs_white_balanced"])


if __name__ == "__main__":
    unittest.main()
