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


if __name__ == "__main__":
    unittest.main()
