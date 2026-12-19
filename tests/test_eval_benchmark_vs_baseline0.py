"""Unit tests for the non-circular 4-axis head-to-head benchmark vs. Baseline 0."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import torch

from trust_histology.eval import (
    BenchmarkConfig,
    apply_dry_mie_grit_perturbation,
    build_bigr_glass_ratio_pair,
    build_negative_control_probes,
    build_overlap_benchmark_pairs,
    compute_rankme,
    compute_wasserstein1_quantiles,
    discover_default_eval_assets,
    evaluate_axis1_optical_stain_fidelity,
    evaluate_axis2_overlap_selective_risk,
    evaluate_axis3_negative_controls,
    evaluate_axis4_foundation_representation,
    extract_real_he_reference_crops,
    format_head_to_head_table,
    run_head_to_head_benchmark,
)
from trust_histology.eval.benchmark_vs_baseline0 import (
    _synthesize_realistic_canvas,
    main as benchmark_cli_main,
)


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


if __name__ == "__main__":
    unittest.main()
