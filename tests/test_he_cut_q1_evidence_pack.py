"""Unit & E2E tests for CLAIM-2024 Q1 Scientific Evidence Packager (``q1_evidence_pack.py``).

Verifies:
1. Exact tie-averaged Selective Risk-Coverage (``AURC``, ``Oracle-AURC``, ``E-AURC``),
   Top-5%/10%/15%/20% filtering risk reduction, Spearman rho, and Mann-Whitney AUROC/AUPRC.
2. Zero-leakage ``LAW-01`` val->test Patient-Clustered Conformal Risk Control (rejects any
   val/test patient overlap with ``ValueError``) & multi-signal uncertainty ablation.
3. Hierarchical Ablation Delta tables with ``patient_cluster_kid_ci`` (``t_{C-1}``) and
   ``patient_cluster_lopo_paired_t_ci`` + valid Markdown & escaped LaTeX ``booktabs``.
4. Pure-Python vector SVG rendering (Cross-FRC, Risk-Coverage, Ablation Forest Plot) with
   strict ``ElementTree`` XML validation, filename slug sanitization, workspace containment,
   and end-to-end CLI execution.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_he_cut_downstream_parity import _make_gi_mucosa_phantom
from tools.vs_methods.he_cut.q1_evidence_pack import (
    build_hierarchical_ablation_table,
    compute_binary_roc_auroc_auprc,
    compute_cross_frc_curve,
    compute_selective_risk_coverage_curve,
    compute_spearman_corr,
    evaluate_conformal_risk_coverage,
    evaluate_uncertainty_signal_ablation,
    main as q1_pack_main,
    render_ablation_delta_svg,
    render_ablation_latex_booktabs,
    render_ablation_markdown,
    render_cross_frc_svg,
    render_risk_coverage_svg,
)


class TestQ1EvidencePack(unittest.TestCase):
    def test_selective_risk_coverage_aurc_eaurc_auroc_and_tie_invariance(self) -> None:
        rng = np.random.default_rng(2026)
        errors = rng.uniform(0.02, 0.90, size=100)

        # 1. Exact oracle signal -> E-AURC == 0, normalized E-AURC == 0, AUROC == 1.0, Spearman == 1.0
        rc_oracle = compute_selective_risk_coverage_curve(errors, errors)
        self.assertAlmostEqual(rc_oracle["aurc"], rc_oracle["oracle_aurc"], places=6)
        self.assertAlmostEqual(rc_oracle["e_aurc"], 0.0, places=6)
        self.assertAlmostEqual(rc_oracle["normalized_e_aurc"], 0.0, places=5)
        self.assertGreater(rc_oracle["filtering_summary"]["filter_top_10pct"]["risk_reduction_pct"], 8.0)
        self.assertAlmostEqual(compute_spearman_corr(errors, errors), 1.0, places=6)

        y_top10 = errors >= np.quantile(errors, 0.90)
        roc_oracle = compute_binary_roc_auroc_auprc(errors, y_top10)
        self.assertAlmostEqual(roc_oracle["auroc"], 1.0, places=5)
        self.assertAlmostEqual(roc_oracle["auprc"], 1.0, places=5)

        # 2. Constant tied scores -> exact tie-averaging gives zero spurious gain (AURC == baseline, AUROC == 0.5)
        const_scores = np.full_like(errors, 0.5)
        rc_const = compute_selective_risk_coverage_curve(const_scores, errors)
        self.assertAlmostEqual(rc_const["aurc"], rc_const["baseline_mean_error"], places=6)
        self.assertAlmostEqual(rc_const["normalized_e_aurc"], 1.0, places=4)
        self.assertAlmostEqual(rc_const["filtering_summary"]["filter_top_15pct"]["risk_reduction_pct"], 0.0, places=3)
        roc_const = compute_binary_roc_auroc_auprc(const_scores, y_top10)
        self.assertAlmostEqual(roc_const["auroc"], 0.5, places=5)

        # 3. Anti-correlated signal -> AUROC == 0.0, Spearman == -1.0
        self.assertAlmostEqual(compute_spearman_corr(-errors, errors), -1.0, places=6)
        roc_inv = compute_binary_roc_auroc_auprc(-errors, y_top10)
        self.assertAlmostEqual(roc_inv["auroc"], 0.0, places=5)

    def test_conformal_zero_leakage_val_to_test_and_signal_ablation(self) -> None:
        rng = np.random.default_rng(42)
        # 5 disjoint val patients, 6 disjoint sealed test patients (matches CTU_P cohort split!)
        val_pids = sum([[f"PAT_VAL_{i:02d}"] * 30 for i in range(5)], [])
        test_pids = sum([[f"PAT_TST_{i:02d}"] * 30 for i in range(6)], [])

        val_err = np.clip(rng.beta(1.2, 6.0, size=150), 0.0, 1.0)
        test_err = np.clip(rng.beta(1.2, 6.0, size=180), 0.0, 1.0)
        # Strong hybrid uncertainty vs noisy single-channel signal
        val_hybrid = val_err + rng.normal(0.0, 0.04, size=150)
        test_hybrid = test_err + rng.normal(0.0, 0.04, size=180)
        val_weak = val_err + rng.normal(0.0, 0.25, size=150)
        test_weak = test_err + rng.normal(0.0, 0.25, size=180)

        # Strict LAW-01 leakage check: overlapping 1 patient ID between val & test MUST raise ValueError
        leaked_test_pids = list(test_pids)
        leaked_test_pids[0] = "PAT_VAL_00"
        with self.assertRaises(ValueError):
            evaluate_conformal_risk_coverage(
                val_scores=val_hybrid,
                val_errors=val_err,
                val_patients=val_pids,
                test_scores=test_hybrid,
                test_errors=test_err,
                test_patients=leaked_test_pids,
                alpha_cluster=0.25,
            )

        # Clean disjoint val -> test signal ablation
        ab = evaluate_uncertainty_signal_ablation(
            val_signals={"S_halluc_hybrid": val_hybrid, "Single_Channel_Noisy": val_weak},
            val_errors=val_err,
            val_patients=val_pids,
            test_signals={"S_halluc_hybrid": test_hybrid, "Single_Channel_Noisy": test_weak},
            test_errors=test_err,
            test_patients=test_pids,
            alpha_cluster=0.25,
            loss_bound=1.0,
        )
        hyb = ab["S_halluc_hybrid"]
        wk = ab["Single_Channel_Noisy"]
        self.assertTrue(hyb["zero_leakage_verified"])
        self.assertEqual(hyb["n_val_patients"], 5)
        self.assertEqual(hyb["n_test_patients"], 6)
        self.assertTrue(hyb["calibration_val"]["feasible"])
        self.assertTrue(hyb["test_at_tau_hat"]["empirical_cluster_risk_within_alpha"])
        self.assertGreater(hyb["risk_coverage_test"]["filtering_summary"]["filter_top_10pct"]["risk_reduction_pct"], 15.0)
        # Hybrid uncertainty must clearly outperform single noisy signal on E-AURC & AUROC
        self.assertLess(hyb["risk_coverage_test"]["e_aurc"], wk["risk_coverage_test"]["e_aurc"])
        self.assertGreater(hyb["high_error_detection_test"]["auroc"], wk["high_error_detection_test"]["auroc"])

    def test_hierarchical_ablation_patient_cluster_deltas_markdown_and_latex_booktabs(self) -> None:
        rng = np.random.default_rng(77)
        # 5 independent patients (df = 4)
        centers = rng.normal(size=(5, 16)) * 0.4
        pids = sum([[f"PAT_{i + 1:02d}"] * 10 for i in range(5)], [])
        rf = np.vstack([centers[i] + rng.normal(scale=0.14, size=(10, 16)) for i in range(5)])
        f_v1 = np.vstack([centers[i] + 1.10 + rng.normal(scale=0.22, size=(10, 16)) for i in range(5)])
        f_v2 = np.vstack([centers[i] + 0.45 + rng.normal(scale=0.18, size=(10, 16)) for i in range(5)])
        f_v4_bad = np.vstack([centers[i] + 1.35 + rng.normal(scale=0.24, size=(10, 16)) for i in range(5)])
        f_v51_fd = np.vstack([centers[i] + 0.04 + rng.normal(scale=0.14, size=(10, 16)) for i in range(5)])

        tbl = build_hierarchical_ablation_table(
            [
                {
                    "name": "he_cut_4x_v1",
                    "description": "Vanilla PatchNCE & PatchGAN",
                    "is_baseline": True,
                    "pred_feats": f_v1,
                    "pred_patients": pids,
                    "tissue_lap_var_ratio": 0.512,
                    "cp_precision": 0.68,
                    "cp_coverage": 0.62,
                    "betti1_glass_artifact": 0.0,
                    "verdict": "FAIL",
                },
                {
                    "name": "morph_kaiko_4x_v2",
                    "description": "Kaiko-D + deep_pool2",
                    "pred_feats": f_v2,
                    "pred_patients": pids,
                    "tissue_lap_var_ratio": 1.093,
                    "cp_precision": 0.89,
                    "cp_coverage": 0.84,
                    "betti1_glass_artifact": 0.0,
                    "verdict": "PASS",
                },
                {
                    "name": "morph_native_4x_v4",
                    "description": "Naive 16/30-BN (50.9% drop)",
                    "pred_feats": f_v4_bad,
                    "pred_patients": pids,
                    "tissue_lap_var_ratio": 0.898,
                    "cp_precision": 0.72,
                    "cp_coverage": 0.41,
                    "betti1_glass_artifact": 0.333,
                    "verdict": "FAIL",
                },
                {
                    "name": "nx_r3gan_swd_4x_v51_fd",
                    "description": "30-BN Dual-Stream + Mie Guard",
                    "pred_feats": f_v51_fd,
                    "pred_patients": pids,
                    "tissue_lap_var_ratio": 1.015,
                    "cp_precision": 0.94,
                    "cp_coverage": 0.91,
                    "betti1_glass_artifact": 0.0,
                    "verdict": "PASS_CLINICAL_STUDIO",
                },
            ],
            table_title="4X Unpaired Virtual H&E Evolution",
            track_label="4X",
            real_feats=rf,
            real_patients=pids,
            n_boot=150,
            seed=2026,
        )
        self.assertEqual(tbl["n_stages"], 4)
        rows = tbl["rows"]
        self.assertEqual(rows[0]["ci_method"], "patient_cluster_lopo_t_ci")
        self.assertEqual(rows[0]["df"], 4)
        # v51_fd must show statistically significant patient-cluster ΔKID improvement vs baseline v1
        d_v51 = rows[3]["delta_vs_base"]
        self.assertEqual(d_v51["ci_method"], "patient_cluster_lopo_paired_t_ci")
        self.assertLess(d_v51["delta"], 0.0)
        self.assertTrue(d_v51["significant_better"])
        # v4_16bn must show positive regression vs v2
        self.assertGreater(rows[2]["delta_vs_prev"]["delta"], 0.0)

        md = render_ablation_markdown(tbl)
        self.assertIn("nx_r3gan_swd_4x_v51_fd", md)
        self.assertIn("chemical H&E reference standard", md)

        tex = render_ablation_latex_booktabs(tbl)
        self.assertIn(r"\begin{table*}", tex)
        self.assertIn(r"\toprule", tex)
        self.assertIn(r"\midrule", tex)
        self.assertIn(r"\bottomrule", tex)
        self.assertIn(r"chemical H\&E reference standard", tex)
        # Special characters (% and _) must be escaped cleanly in LaTeX text columns
        self.assertIn(r"50.9\%", tex)
        self.assertIn(r"nx\_r3gan\_swd\_4x\_v51\_fd", tex)

    def test_cross_frc_curve_pure_python_svgs_xml_validity_and_cli_e2e(self) -> None:
        # Build clean vs blurred 10X GI phantoms for real Cross-FRC radial curves
        ref_im = _make_gi_mucosa_phantom(192, 192, mag="10X", seed=91)
        blur_im = cv2.GaussianBlur(ref_im, (0, 0), sigmaX=1.8, sigmaY=1.8)
        c_sharp = compute_cross_frc_curve(ref_im, ref_im, pixel_size_um=0.85, label="Stage-2 SR <v32> & Safe")
        c_blur = compute_cross_frc_curve(blur_im, ref_im, pixel_size_um=0.85, label="4X Bicubic 2.5x")
        self.assertGreater(c_sharp["summary"]["frc_sr_band_auc"], c_blur["summary"]["frc_sr_band_auc"])

        # Direct SVG XML validation with XML special characters (<, &, >)
        svg_frc = render_cross_frc_svg([c_sharp, c_blur], title="Cross-FRC <4X & 10X>")
        root_frc = ET.fromstring(svg_frc)
        self.assertTrue(root_frc.tag.endswith("svg"))

        # Full CLI E2E bundle generation + workspace containment + slug sanitization + sample template
        rng = np.random.default_rng(12)
        val_pids = sum([[f"V{i}"] * 20 for i in range(5)], [])
        tst_pids = sum([[f"T{i}"] * 20 for i in range(6)], [])
        val_e = rng.beta(1.3, 5.5, size=100)
        tst_e = rng.beta(1.3, 5.5, size=120)
        val_s = val_e + rng.normal(0.0, 0.05, size=100)
        tst_s = tst_e + rng.normal(0.0, 0.05, size=120)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ws = base / "ws"
            outside = base / "outside"
            ws.mkdir(); outside.mkdir()

            np.save(ws / "ve.npy", val_e)
            np.save(ws / "te.npy", tst_e)
            np.save(ws / "vs.npy", val_s)
            np.save(ws / "ts.npy", tst_s)
            (ws / "vp.json").write_text(json.dumps(val_pids), encoding="utf-8")
            (ws / "tp.json").write_text(json.dumps(tst_pids), encoding="utf-8")
            Image.fromarray(ref_im).save(ws / "ref.png")
            Image.fromarray(blur_im).save(ws / "blur.png")

            cfg = {
                "pack_name": "CTU_P_Q1_CLI_Test",
                "conformal_risk_coverage": {
                    "alpha_cluster": 0.25,
                    "loss_bound": 1.0,
                    "val_scores": "vs.npy",
                    "val_errors": "ve.npy",
                    "val_patients": "vp.json",
                    "test_scores": "ts.npy",
                    "test_errors": "te.npy",
                    "test_patients": "tp.json",
                },
                "ablation_tables": [
                    {
                        "table_title": "SR 4X -> 10X Ablation",
                        "track_label": "4X -> 10X / SR",
                        "stages": [
                            {"name": "bicubic_25x", "is_baseline": True, "kid": 0.042, "ci_low": 0.036, "ci_high": 0.048, "verdict": "FAIL"},
                            {
                                "name": "convnext_liif_v32",
                                "kid": 0.008,
                                "ci_low": 0.005,
                                "ci_high": 0.011,
                                "delta_vs_base": {"delta": -0.034, "ci_low": -0.041, "ci_high": -0.027, "significant_better": True},
                                "verdict": "PASS",
                            },
                        ],
                    }
                ],
                "cross_frc_curves": [
                    {"label": "Stage-2 SR", "pred_image": "ref.png", "ref_image": "ref.png"},
                    {"label": "4X Bicubic", "pred_image": "blur.png", "ref_image": "ref.png"},
                ],
            }
            cfg_p = ws / "q1_cfg.json"
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            out_dir = ws / "out_q1"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = q1_pack_main(
                    ["--config", str(cfg_p), "--out-dir", str(out_dir), "--workspace-root", str(ws)]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "q1_evidence_summary.json").read_text(encoding="utf-8"))
            self.assertIn("q1_evidence_summary.json", summary["artifacts"])
            self.assertIn("selective_risk_coverage.json", summary["artifacts"])
            self.assertIn("ablation_tables.md", summary["artifacts"])
            self.assertIn("ablation_tables.tex", summary["artifacts"])
            self.assertIn("fig_cross_frc.svg", summary["artifacts"])
            self.assertIn("fig_risk_coverage.svg", summary["artifacts"])
            # Track label "4X -> 10X / SR" must be safely slugified without directory traversal
            self.assertIn("fig_ablation_delta_4x_10x_sr.svg", summary["artifacts"])

            # Parse EVERY generated SVG to verify 100% strict XML validity
            for svg_name in ("fig_cross_frc.svg", "fig_risk_coverage.svg", "fig_ablation_delta_4x_10x_sr.svg"):
                svg_text = (out_dir / svg_name).read_text(encoding="utf-8")
                root_el = ET.fromstring(svg_text)
                self.assertTrue(root_el.tag.endswith("svg"), msg=f"Invalid SVG root in {svg_name}")

            # Direct render_risk_coverage_svg & render_ablation_delta_svg helpers
            self.assertTrue(ET.fromstring(render_risk_coverage_svg(summary["conformal_risk_coverage"]["primary"])).tag.endswith("svg"))
            self.assertTrue(ET.fromstring(render_ablation_delta_svg(summary["ablation_tables"][0])).tag.endswith("svg"))

            # Path containment: writing --out-dir outside --workspace-root MUST raise ValueError
            with self.assertRaises(ValueError):
                q1_pack_main(["--config", str(cfg_p), "--out-dir", str(outside / "leak"), "--workspace-root", str(ws)])

            # --print-sample-config outputs valid zero-PII JSON template
            buf_tpl = io.StringIO()
            with contextlib.redirect_stdout(buf_tpl):
                rc_tpl = q1_pack_main(["--print-sample-config"])
            self.assertEqual(rc_tpl, 0)
            tpl = json.loads(buf_tpl.getvalue())
            self.assertIn("conformal_risk_coverage", tpl)
            self.assertIn("ablation_tables", tpl)
            self.assertIn("cross_frc_curves", tpl)


if __name__ == "__main__":
    unittest.main()
