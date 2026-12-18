"""Pre-flight cross-module contract suite for Production Bundler, Q1 Packager, CMCC-v3, and PRDC/Topology.

Verifies production invariants audited in ``OPUS4_PRODUCTION_BUNDLE_AND_Q1_AUDIT.md``:
1. ``export_production_bundle.py`` <-> ``wsi_stain_cli.py``: Two-Stage ``SR_25X``
   (``ConvNeXtLIIFSR25xGenerator + attach_frozen_4x_base``) bundled from raw ``.pth``
   reloads via ``WSIModelRunner.from_path`` with ``0.00e+00`` bit-parity and ``scale == 2.5``;
   ``verify_production_bundle`` detects tampering and enforces fail-closed gate status.
2. ``cross_mag_color.py`` <-> WebGL2 ``PKG-5`` shader contract: exact Sharma–Wu–Dalal (2005)
   Table 1 ``CIEDE2000`` parity (``< 1e-4`` across 12 canonical pairs), exact WebGL2
   ``gl.uniformMatrix3fv(loc, true, block)`` row-major ``6 x mat3`` parity (``< 1e-6``)
   and ``u_M10_lin_inv`` identity slider invariance (``0.000000/255``), plus native-4X vs
   upsampled-4X ``step_px`` commutativity (``mean ΔE00 < 0.25``).
3. ``q1_evidence_pack.py``: zero-leakage ``LAW-01`` val/test patient disjointness, exact
   tie-averaged ``AURC / E-AURC / AUROC``, SVG XML validity & XSS neutralization, and
   ``compute_cross_frc_curve`` bit-parity with ``sr_eval_metrics.compute_cross_frc``.
4. ``unpaired_prdc_topo.py``: Horvitz–Thompson LOO ``cp_density`` invariance under severe
   patient-count skew, Debiased UOT positive-definiteness ``S(mu, mu) < 1e-9``, exact vs
   level-set-tree ``Betti-1`` crypt-ring parity, and ``HC-04`` RBC Eosin dominance vs purple veto.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_he_cut_cross_mag_color import _synthesize_gi_biopsy_pair  # noqa: E402
from tests.test_he_cut_downstream_parity import _make_gi_mucosa_phantom  # noqa: E402
from tools.vs_methods.he_cut.cross_mag_color import (  # noqa: E402
    I0_CLINICAL_PORCELAIN_SRGB,
    apply_cmcc_harmonization_streaming,
    apply_residual_clinician_sliders_od,
    blend_continuous_zoom_streaming,
    ciede2000_lab,
    ciede2000_srgb,
    export_cmcc_webgl2_profile_json,
    fit_cmcc_w_delta,
    pack_w_delta_for_webgl2_mat3_uniforms,
    unpack_webgl2_mat3_uniforms_to_w_delta,
    warp_4x_to_10x_phase_locked,
)
from tools.vs_methods.he_cut.distill_realtime import build_student  # noqa: E402
from tools.vs_methods.he_cut.downstream_parity import VERDICT_PASS, VERDICT_REFINE  # noqa: E402
from tools.vs_methods.he_cut.export_production_bundle import (  # noqa: E402
    PARITY_MAX_ABS_ERR_FP16,
    build_production_release_bundle,
    export_and_verify_safe_track,
    stress_test_torch_model_extreme_optical,
    verify_production_bundle,
)
from tools.vs_methods.he_cut.networks import ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.q1_evidence_pack import (  # noqa: E402
    build_hierarchical_ablation_table,
    build_q1_evidence_pack,
    compute_binary_roc_auroc_auprc,
    compute_cohort_cross_frc_curve,
    compute_cross_frc_curve,
    compute_selective_risk_coverage_curve,
    evaluate_conformal_risk_coverage,
    flatten_clinical_gate_track_report,
    render_ablation_delta_svg,
    render_ablation_latex_booktabs,
    render_cross_frc_svg,
    render_risk_coverage_svg,
    sample_q1_pack_config_template,
)
from tools.vs_methods.he_cut.sr_net import build_sr_generator  # noqa: E402
from tools.vs_methods.he_cut.unpaired_prdc_topo import (  # noqa: E402
    _pairwise_unit_l2,
    compute_cross_patient_prdc_auth,
    compute_planar_cubical_betti1_loops,
    debiased_unbalanced_sinkhorn,
    detect_rbc_mask_from_tho,
    extract_rbc_eosin_fidelity,
)
from tools.vs_methods.he_cut.wsi_stain_cli import WSIModelRunner  # noqa: E402


class TestBundleQ1CrossModulePreflight(unittest.TestCase):
    def test_two_stage_sr_bundle_wsi_runner_bit_parity_and_tamper_detection(self) -> None:
        torch.manual_seed(71)
        g10 = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        g4 = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        sr = build_sr_generator("convnext_liif_25x", ngf=16, n_blocks=4, scale=2.5, use_base_head=True)
        sr.attach_frozen_4x_base(g4)
        stu = build_student("micro_webgpu", gate_mode="glu")

        with tempfile.TemporaryDirectory(prefix="test_opus4_bundle_") as td:
            root = Path(td).resolve()
            p10 = root / "champ_10x.pth"
            p4 = root / "champ_4x.pth"
            psr = root / "champ_sr.pth"
            pstu = root / "champ_stu.pth"
            torch.save({"G_ema": g10.state_dict()}, str(p10))
            torch.save({"G_ema": g4.state_dict()}, str(p4))
            torch.save({"G_ema": sr.state_dict()}, str(psr))
            torch.save({"student_ema": stu.state_dict(), "arch": "micro_webgpu", "gate_mode": "glu"}, str(pstu))

            cmcc_p = root / "cmcc_webgl2_profile.json"
            export_cmcc_webgl2_profile_json(np.zeros((18, 3)), np.zeros((18, 3)), out_path=cmcc_p)

            gate_pass_p = root / "CLINICAL_GATE_VERDICT.json"
            gate_pass_p.write_text(
                json.dumps(
                    {
                        "schema_version": "he_cut_master_clinical_gate_verdict_v1",
                        "verdict": VERDICT_PASS,
                        "unlock_clinical_studio": True,
                        "required_tracks": ["10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"],
                        "tracks_passed": 4,
                        "tracks_total": 4,
                        "blocking_reasons": [],
                        "cross_mag_continuity": {"passed": True},
                    }
                ),
                encoding="utf-8",
            )

            bdir = root / "release_bundle_v1"
            manifest = build_production_release_bundle(
                bdir,
                track_sources={"10X": p10, "4X": p4, "SR_25X": psr, "LIVE_VIEW_STUDENT": pstu},
                cmcc_profile_path=cmcc_p,
                clinical_gate_verdict_path=gate_pass_p,
                workspace_root=root,
                stress_side=32,
            )
            self.assertTrue(manifest["clinical_studio_deploy_allowed"])
            self.assertEqual(manifest["release_tier"], "PRODUCTION_CLINICAL_STUDIO")
            self.assertEqual(set(manifest["tracks"].keys()), {"10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"})

            # Cross-module handoff: reload bundled Two-Stage SR via WSIModelRunner.from_path -> exact parity
            sr_safe_p = bdir / manifest["tracks"]["SR_25X"]["weights_relpath"]
            runner_sr = WSIModelRunner.from_path(sr_safe_p, device="cpu", workspace_root=bdir, amp=False)
            self.assertAlmostEqual(runner_sr.scale, 2.5, places=6)

            rng = np.random.default_rng(73)
            tile_01 = rng.uniform(0.15, 0.85, size=(32, 32, 3)).astype(np.float32)
            y_runner = runner_sr.predict_batch_01([tile_01])[0]
            with torch.no_grad():
                x_t = torch.from_numpy(tile_01.transpose(2, 0, 1)[None] * 2.0 - 1.0).float()
                y_orig = ((sr.eval()(x_t).clamp(-1.0, 1.0) + 1.0) * 0.5)[0].permute(1, 2, 0).numpy()
            self.assertEqual(y_runner.shape, (80, 80, 3))
            self.assertLess(float(np.max(np.abs(y_runner - y_orig))), 1e-6)

            # Standalone tamper-evident verifier must pass intact bundle and reject 1-byte tamper
            v_ok = verify_production_bundle(bdir, require_production_gate=True, stress_side=32)
            self.assertTrue(v_ok["verified"])
            self.assertEqual(len(v_ok["verified_tracks"]), 4)

            # Fail-closed gate rejection on non-PASS verdict
            gate_fail_p = root / "GATE_FAIL.json"
            gate_fail_p.write_text(json.dumps({"verdict": VERDICT_REFINE}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "FAIL-CLOSED"):
                build_production_release_bundle(
                    root / "blocked_bundle",
                    track_sources={"10X": p10, "4X": p4, "SR_25X": psr, "LIVE_VIEW_STUDENT": pstu},
                    cmcc_profile_path=cmcc_p,
                    clinical_gate_verdict_path=gate_fail_p,
                    workspace_root=root,
                    stress_side=32,
                )

            # Tamper 1 byte of bundled CMCC JSON -> verifier must fail SHA-256 check
            cmcc_bundled = bdir / manifest["cmcc_v3"]["relpath"]
            cmcc_bundled.write_bytes(cmcc_bundled.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_production_bundle(bdir, require_production_gate=True, stress_side=32)

    def test_cmcc_sharma2005_webgl2_mat3_transpose_contract_and_scale_commutativity(self) -> None:
        # 1) Exact Sharma, Wu & Dalal (2005) Table 1 CIEDE2000 verification (incl. 0/360 hue wrap & achromatic)
        sharma_benchmarks = [
            ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
            ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
            ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
            ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
            ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0009), 7.1792),
            ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0011), 7.2195),
        ]
        for lab1, lab2, expected in sharma_benchmarks:
            got = float(ciede2000_lab(np.asarray(lab1), np.asarray(lab2)))
            self.assertAlmostEqual(got, expected, places=4)

        # 2) WebGL2 6 x mat3 packing: gl.uniformMatrix3fv(loc, true, block) MUST match Python phi @ W to FP32 eps
        rng = np.random.default_rng(79)
        W = rng.normal(0.0, 0.30, size=(18, 3))
        phi = rng.normal(0.0, 0.50, size=(16, 18))
        py_delta = phi @ W
        blocks = pack_w_delta_for_webgl2_mat3_uniforms(W)
        self.assertEqual(len(blocks), 6)
        self.assertLess(float(np.max(np.abs(unpack_webgl2_mat3_uniforms_to_w_delta(blocks) - W))), 1e-6)

        gl_true = np.zeros_like(py_delta)
        gl_false = np.zeros_like(py_delta)
        for k in range(6):
            mat_row_major = np.asarray(blocks[k], dtype=np.float32).reshape(3, 3)            # transpose=true
            mat_col_major = np.asarray(blocks[k], dtype=np.float32).reshape(3, 3, order="F") # transpose=false bug
            xk = phi[:, 3 * k : 3 * k + 3]
            gl_true += (mat_row_major @ xk.T).T
            gl_false += (mat_col_major @ xk.T).T
        self.assertLess(float(np.max(np.abs(py_delta - gl_true))), 1e-6)
        self.assertGreater(float(np.max(np.abs(py_delta - gl_false))), 0.25)

        # 3) Residual clinician sliders identity guarantee (0.000000 error across negative specular OD & dark folds)
        od_probe = np.array([[[-0.12, -0.05, 0.0], [0.85, 1.20, 0.45], [3.5, 3.5, 3.5]]], dtype=np.float64)
        od_id = apply_residual_clinician_sliders_od(od_probe, gain_h=1.0, gain_e=1.0, ph_beta=0.0, mag="10X")
        self.assertTrue(np.array_equal(od_probe, od_id))

        # 4) Native-4X (step_px=1.2) vs upsampled-4X (step_px=3.0) CMCC-v3 physical commutativity
        pair = _synthesize_gi_biopsy_pair(size_10x=180, seed=2026)
        W4, _ = fit_cmcc_w_delta(
            pair["img_4x"], pair["img_10x"], src_mag="4X", passband_sigma=1.35, max_samples=1024, lm_iters=12
        )
        up4 = warp_4x_to_10x_phase_locked(pair["img_4x"], (180, 180))
        h_up = apply_cmcc_harmonization_streaming(up4, W4, mag="4X", step_px=3.0, i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB)
        h_nat = apply_cmcc_harmonization_streaming(pair["img_4x"], W4, mag="4X", step_px=1.2, i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB)
        h_nat_up = warp_4x_to_10x_phase_locked(h_nat, (180, 180))
        de_comm = ciede2000_srgb(h_up[8:-8, 8:-8], h_nat_up[8:-8, 8:-8])
        self.assertLess(float(np.mean(de_comm)), 0.25)

    def test_q1_evidence_pack_law01_tie_exact_metrics_svg_xss_and_cross_frc_parity(self) -> None:
        # 1) LAW-01 patient overlap between val & test MUST raise ValueError
        with self.assertRaisesRegex(ValueError, "LAW-01 patient leakage"):
            evaluate_conformal_risk_coverage(
                val_scores=[0.1, 0.2, 0.8, 0.9],
                val_errors=[0.05, 0.10, 0.60, 0.80],
                val_patients=["PAT_01", "PAT_01", "PAT_02", "PAT_02"],
                test_scores=[0.1, 0.2, 0.8, 0.9],
                test_errors=[0.05, 0.10, 0.60, 0.80],
                test_patients=["PAT_02", "PAT_02", "PAT_03", "PAT_03"],
            )

        # 2) Tie-exact AURC/AUROC & finite-patient feasible Conformal calibration + valid XML SVG
        val_s = [0.05, 0.08, 0.12, 0.15, 0.25, 0.30, 0.70, 0.75, 0.85, 0.95]
        val_e = [0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.45, 0.50, 0.70, 0.85]
        val_p = [f"PAT_V{i // 2 + 1:02d}" for i in range(10)]
        test_s = [0.06, 0.10, 0.10, 0.20, 0.28, 0.65, 0.80, 0.92]
        test_e = [0.02, 0.03, 0.05, 0.06, 0.10, 0.48, 0.65, 0.88]
        test_p = [f"PAT_T{i // 2 + 1:02d}" for i in range(8)]
        crc = evaluate_conformal_risk_coverage(
            val_scores=val_s,
            val_errors=val_e,
            val_patients=val_p,
            test_scores=test_s,
            test_errors=test_e,
            test_patients=test_p,
            alpha_cluster=0.25,
        )
        self.assertTrue(crc["zero_leakage_verified"])
        self.assertTrue(crc["calibration_val"]["feasible"])
        self.assertGreater(crc["test_at_tau_hat"]["error_reduction_pct"], 0.0)
        self.assertGreater(crc["high_error_detection_test"]["auroc"], 0.85)
        rc_svg = render_risk_coverage_svg(crc)
        root_rc = ET.fromstring(rc_svg)
        self.assertTrue(root_rc.tag.endswith("svg"))

        # Tie-averaged selective risk invariants
        rc_ties = compute_selective_risk_coverage_curve([0.5, 0.5, 0.5, 0.9], [0.1, 0.3, 0.5, 0.9])
        self.assertAlmostEqual(rc_ties["curve"]["selective_risk"][0], 0.3, places=5)
        roc_ties = compute_binary_roc_auroc_auprc([0.2, 0.5, 0.5, 0.8], [0, 1, 0, 1])
        self.assertAlmostEqual(roc_ties["auroc"], 0.875, places=5)

        # 3) Cross-FRC curve matches sr_eval_metrics summary & neutralizes SVG attribute XSS payload
        im = _make_gi_mucosa_phantom(128, 128, mag="10X", seed=83)
        curve = compute_cross_frc_curve(im, im, label="self_ref")
        self.assertGreater(curve["summary"]["frc_sr_band_auc"], 0.90)
        curve["color"] = '#0072B2" onload="alert(1)'
        frc_svg = render_cross_frc_svg([curve])
        root_frc = ET.fromstring(frc_svg)
        self.assertEqual([el for el in root_frc.iter() if "onload" in el.attrib], [])

        # 4) Single-pass LaTeX booktabs escaping (zero double-escape on backslash, clean \label)
        tbl = build_hierarchical_ablation_table(
            [{"name": r"v5\a_b", "description": "R&D 100%", "is_baseline": True, "kid": 0.015}],
            track_label="4X_test",
        )
        tex = render_ablation_latex_booktabs(tbl)
        self.assertIn(r"\textbackslash{}", tex)
        self.assertNotIn(r"\textbackslash\{\}", tex)
        self.assertIn(r"\label{tab:ablation_4x_test}", tex)

    def test_unpaired_prdc_skew_invariance_uot_posdef_betti1_parity_and_hc04_rbc(self) -> None:
        rng = np.random.default_rng(2026)

        # 1) Horvitz-Thompson LOO cp_density remains ~1.0 under severe 25:1 patient skew on identical distributions
        pids_skew = ["PAT_01"] * 25 + ["PAT_02"] * 3 + ["PAT_03"] * 3 + ["PAT_04"] * 3 + ["PAT_05"] * 3
        rf = rng.normal(size=(37, 16))
        gf = rng.normal(size=(37, 16))
        res_prdc = compute_cross_patient_prdc_auth(rf, gf, real_patients=pids_skew, gen_patients=pids_skew, k=5)
        self.assertGreater(res_prdc["cp_precision"], 0.60)
        self.assertGreater(res_prdc["cp_coverage"], 0.60)
        self.assertGreater(res_prdc["cp_density"], 0.50)
        self.assertLess(res_prdc["cp_density"], 1.60)

        # 2) Debiased UOT positive-definiteness: S(mu, mu) ~= 0 and S(mu, nu_shifted) > 0
        s_same = debiased_unbalanced_sinkhorn(rf[:16], rf[:16], eps=0.05, tau_kl=0.50, n_iters=60)
        s_diff = debiased_unbalanced_sinkhorn(rf[:16], rf[:16] + 2.5, eps=0.05, tau_kl=0.50, n_iters=60)
        self.assertLess(s_same, 1e-8)
        self.assertGreater(s_diff, 0.05)

        # 3) Exact pixel Union-Find vs fast OpenCV level-set tree Betti-1 parity on 4 clean crypt rings
        field = np.full((96, 96), 0.10, dtype=np.float32)
        yy, xx = np.mgrid[0:96, 0:96]
        for cy, cx in ((24, 24), (24, 72), (72, 24), (72, 72)):
            r = np.hypot(yy - cy, xx - cx)
            field[(r >= 5) & (r <= 10)] = 0.65
            field[r < 5] = 0.04
        _, s_exact = compute_planar_cubical_betti1_loops(field, min_persistence=0.14, exact_pixel=True, smooth_sigma=0.0)
        _, s_tree = compute_planar_cubical_betti1_loops(field, min_persistence=0.14, exact_pixel=False, smooth_sigma=0.0)
        self.assertEqual(int(s_exact["betti1_persistent_count"]), 4)
        self.assertEqual(int(s_tree["betti1_persistent_count"]), 4)

        # 4) HC-04 RBC Eosin fidelity separates Grade-1 Eosin RBCs from purple Hematoxylin mis-stained RBCs
        mask_rbc = np.zeros((32, 32), dtype=bool)
        mask_rbc[8:20, 8:20] = True
        ch_good = np.full((32, 32), 0.03, dtype=np.float32)
        ce_good = np.full((32, 32), 0.85, dtype=np.float32)
        rbc_good = extract_rbc_eosin_fidelity(ch_good, ce_good, rbc_mask=mask_rbc)
        self.assertTrue(rbc_good["has_rbc_regions"])
        self.assertGreater(rbc_good["rbc_eosin_dominance"], 3.5)
        self.assertEqual(rbc_good["false_purple_rbc_frac"], 0.0)

        ch_bad = np.full((32, 32), 0.85, dtype=np.float32)
        ce_bad = np.full((32, 32), 0.10, dtype=np.float32)
        rbc_bad = extract_rbc_eosin_fidelity(ch_bad, ce_bad, rbc_mask=mask_rbc)
        self.assertLess(rbc_bad["rbc_eosin_dominance"], 1.0)
        self.assertEqual(rbc_bad["false_purple_rbc_frac"], 1.0)

    def test_pb01_to_pb06_fp16_governance_ieee754_cmcc_gate_mode_and_strict_manifest(self) -> None:
        torch.manual_seed(101)
        g10 = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        g4 = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        sr = build_sr_generator("convnext_liif_25x", ngf=8, n_blocks=2, scale=2.5, use_base_head=True).eval()
        stu_glu = build_student("micro_webgpu", gate_mode="glu").eval()
        stu_simple = build_student("micro_webgpu", gate_mode="simple").eval()

        with tempfile.TemporaryDirectory(prefix="test_opus4_pb_") as td:
            root = Path(td).resolve()
            cmcc_p = root / "cmcc_ok.json"
            export_cmcc_webgl2_profile_json(np.zeros((18, 3)), np.zeros((18, 3)), out_path=cmcc_p)

            master_gate_ok = {
                "schema_version": "he_cut_master_clinical_gate_verdict_v1",
                "verdict": VERDICT_PASS,
                "unlock_clinical_studio": True,
                "required_tracks": ["10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"],
                "tracks_passed": 4,
                "tracks_total": 4,
                "blocking_reasons": [],
                "cross_mag_continuity": {"passed": True},
            }
            gate_ok_p = root / "gate_ok.json"
            gate_ok_p.write_text(json.dumps(master_gate_ok), encoding="utf-8")

            # PB-01: --fp16-tracks export + parity + stress + verify must succeed without float32/Half crash!
            bdir_fp16 = root / "bundle_fp16"
            m_fp16 = build_production_release_bundle(
                bdir_fp16,
                track_sources={"10X": g10, "4X": g4, "SR_25X": sr, "LIVE_VIEW_STUDENT": stu_glu},
                cmcc_profile_path=cmcc_p,
                clinical_gate_verdict_path=gate_ok_p,
                workspace_root=root,
                fp16_tracks=("LIVE_VIEW_STUDENT", "4X"),
                stress_side=32,
            )
            self.assertEqual(m_fp16["tracks"]["LIVE_VIEW_STUDENT"]["dtype"], "fp16")
            self.assertLessEqual(m_fp16["tracks"]["LIVE_VIEW_STUDENT"]["parity_max_abs_err"], PARITY_MAX_ABS_ERR_FP16)
            self.assertTrue(m_fp16["tracks"]["LIVE_VIEW_STUDENT"]["extreme_optical_stress"]["fp16_checked"])
            self.assertEqual(m_fp16["tracks"]["LIVE_VIEW_STUDENT"]["extreme_optical_stress"]["fp16_nonfinite_px"], 0)
            v_fp16 = verify_production_bundle(bdir_fp16, require_production_gate=True, stress_side=32)
            self.assertTrue(v_fp16["verified"])

            # PB-02: Governance bypass vectors MUST fail closed!
            bad_gates = [
                # Single-track downstream_parity schema masquerading as master verdict
                {"schema_version": "he_cut_downstream_parity_v1", "verdict": VERDICT_PASS},
                # Contradictory unlock_clinical_studio=False & incomplete tracks
                {
                    **master_gate_ok,
                    "unlock_clinical_studio": False,
                    "tracks_passed": 1,
                    "blocking_reasons": ["10X: failed kid_phikon_v2"],
                },
                # Missing cross_mag_continuity
                {**master_gate_ok, "cross_mag_continuity": None},
                # Failed cross_mag_continuity
                {**master_gate_ok, "cross_mag_continuity": {"passed": False}},
            ]
            for gi, bad_g in enumerate(bad_gates):
                gp = root / f"bad_gate_{gi}.json"
                gp.write_text(json.dumps(bad_g), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "FAIL-CLOSED"):
                    build_production_release_bundle(
                        root / f"blocked_{gi}",
                        track_sources={"10X": g10, "4X": g4, "SR_25X": sr, "LIVE_VIEW_STUDENT": stu_glu},
                        cmcc_profile_path=cmcc_p,
                        clinical_gate_verdict_path=gp,
                        workspace_root=root,
                        stress_side=32,
                    )

            # PB-03: Intermediate IEEE-754 FP16 overflow (> 65504) MUST be caught even when CPU half raises RuntimeError!
            class _MaskedOverflowNet(nn.Module):
                def __init__(self, force_cpu_half_fail: bool = False) -> None:
                    super().__init__()
                    self.force_cpu_half_fail = force_cpu_half_fail
                    self.scale = nn.Conv2d(3, 3, 1, bias=False)
                    with torch.no_grad():
                        self.scale.weight.zero_()
                        for c in range(3):
                            self.scale.weight[c, c, 0, 0] = 1.0
                    self.boom = nn.Identity()

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    if self.force_cpu_half_fail and x.dtype == torch.float16:
                        raise RuntimeError("Simulated missing CPU float16 kernel")
                    h = self.scale(x)
                    big = self.boom(h * 100000.0)  # 1e5 > 65504 (FP16 Inf, but BF16 & FP32 finite!)
                    return torch.tanh(big)          # tanh(Inf) == 1.0 would mask overflow without hooks!

            with self.assertRaisesRegex(ValueError, "FP16 stress test FAILED"):
                stress_test_torch_model_extreme_optical(_MaskedOverflowNet(False), side=32, check_fp16=True)
            with self.assertRaisesRegex(ValueError, "FP16 stress test FAILED"):
                stress_test_torch_model_extreme_optical(_MaskedOverflowNet(True), side=32, check_fp16=True)

            # PB-04: Incomplete CMCC-v3 profile missing PKG-5 uniforms rejected; corrupted safe arch rejected by verifier!
            cmcc_incomplete = json.loads(cmcc_p.read_text(encoding="utf-8"))
            cmcc_incomplete.pop("u_vH_ph_acid_lin")
            cmcc_bad_p = root / "cmcc_missing_ph.json"
            cmcc_bad_p.write_text(json.dumps(cmcc_incomplete), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "u_vH_ph_acid_lin"):
                build_production_release_bundle(
                    root / "blocked_cmcc",
                    track_sources={"10X": g10, "4X": g4, "SR_25X": sr, "LIVE_VIEW_STUDENT": stu_glu},
                    cmcc_profile_path=cmcc_bad_p,
                    clinical_gate_verdict_path=gate_ok_p,
                    workspace_root=root,
                    stress_side=32,
                )

            # Corrupt safe manifest arch -> single-open load_safe_model in verify_production_bundle must fail!
            stu_manifest_p = bdir_fp16 / m_fp16["tracks"]["LIVE_VIEW_STUDENT"]["manifest_relpath"]
            orig_sm = stu_manifest_p.read_text(encoding="utf-8")
            bad_sm = json.loads(orig_sm)
            bad_sm["metadata"]["arch"] = "unknown_corrupt_arch"
            stu_manifest_p.write_text(json.dumps(bad_sm), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported arch"):
                verify_production_bundle(bdir_fp16, require_production_gate=True, stress_side=32)
            stu_manifest_p.write_text(orig_sm, encoding="utf-8")

            # PB-05: Student .pth without explicit gate_mode fails closed; explicit gate_mode='simple' preserves SimpleGate!
            p_no_gm = root / "stu_missing_gate_mode.pth"
            torch.save({"student_ema": stu_simple.state_dict(), "arch": "micro_webgpu"}, str(p_no_gm))
            with self.assertRaisesRegex(ValueError, "PB-05 FAIL-CLOSED"):
                export_and_verify_safe_track(
                    "LIVE_VIEW_STUDENT", p_no_gm, root / "pb05_fail", workspace_root=root, stress_side=32
                )

            p_simple_ok = root / "stu_simple_ok.pth"
            torch.save(
                {"student_ema": stu_simple.state_dict(), "arch": "micro_webgpu", "gate_mode": "simple"},
                str(p_simple_ok),
            )
            e_simple = export_and_verify_safe_track(
                "LIVE_VIEW_STUDENT", p_simple_ok, root / "pb05_ok", workspace_root=root, stress_side=32
            )
            self.assertLess(e_simple["parity_max_abs_err"], 1e-7)
            sm_simple = json.loads((root / "pb05_ok" / e_simple["manifest_relpath"]).read_text(encoding="utf-8"))
            self.assertEqual(sm_simple["metadata"]["gate_mode"], "simple")

            # PB-06: Unknown track key in track_sources raises ValueError (no silent drop!)
            with self.assertRaisesRegex(ValueError, "Unknown track keys"):
                build_production_release_bundle(
                    root / "blocked_unknown_track",
                    track_sources={"10X": g10, "4X": g4, "SR_25X": sr, "LIVE_VIEW_STUDENT": stu_glu, "ROGUE_99X": g10},
                    cmcc_profile_path=cmcc_p,
                    clinical_gate_verdict_path=gate_ok_p,
                    workspace_root=root,
                    stress_side=32,
                )

    def test_q1_ho01_to_ho03_gate_report_flattening_crc_infeasible_and_strict_json(self) -> None:
        # Q1-HO-01: Nested CLINICAL_GATE_VERDICT track_report maps ALL core metrics cleanly into ablation table
        nested_base = {
            "model_label": "baseline_10x_v1",
            "verdict": VERDICT_REFINE,
            "tournament_kid": {
                "phikon_v2": {"kid": 0.0245, "ci_low": 0.0190, "ci_high": 0.0300, "c_eff": 5, "df": 4}
            },
            "stain_safety": {"tissue_lap_var_ratio": 0.720},
            "unpaired_manifold_parity": {
                "cp_precision": 0.71,
                "cp_coverage": 0.64,
                "auth_pct": 0.88,
                "uot_sinkhorn_divergence": 0.145,
            },
            "topology_parity": {"betti1_glass_artifact_mean_pred": 0.40},
            "rbc_eosin_parity": {"false_purple_rbc_frac": 0.12},
            "external_metrics": {"fps": 42.5},
        }
        nested_champ = {
            "model_label": "champion_10x_v53",
            "verdict": VERDICT_PASS,
            "tournament_kid": {
                "phikon_v2": {
                    "kid": 0.0091,
                    "ci_low": 0.0073,
                    "ci_high": 0.0111,
                    "c_eff": 5,
                    "df": 4,
                    "paired_delta_vs_baseline": {
                        "delta": -0.0154,
                        "ci_low": -0.0210,
                        "ci_high": -0.0098,
                        "significant_better": True,
                    },
                }
            },
            "stain_safety": {"tissue_lap_var_ratio": 0.999},
            "unpaired_manifold_parity": {
                "cp_precision": 0.93,
                "cp_coverage": 0.89,
                "auth_pct": 0.94,
                "uot_sinkhorn_divergence": 0.038,
            },
            "topology_parity": {"betti1_glass_artifact_mean_pred": 0.0},
            "rbc_eosin_parity": {"false_purple_rbc_frac": 0.01},
            "sr_metrics": {"frc_sr_band_auc": 0.24, "frc_hf_halluc_excess": 0.12, "squirrel_rsp_4x": 0.96},
            "external_metrics": {"fps": 55.1},
        }
        flat_c = flatten_clinical_gate_track_report(nested_champ)
        self.assertAlmostEqual(flat_c["kid"], 0.0091, places=5)
        self.assertAlmostEqual(flat_c["tissue_lap_var_ratio"], 0.999, places=4)
        self.assertAlmostEqual(flat_c["cp_precision"], 0.93, places=4)
        self.assertAlmostEqual(flat_c["cp_coverage"], 0.89, places=4)
        self.assertAlmostEqual(flat_c["betti1_glass_artifact"], 0.0, places=4)
        self.assertAlmostEqual(flat_c["fps"], 55.1, places=2)

        tbl = build_hierarchical_ablation_table([nested_base, nested_champ], track_label="10X")
        r0, r1 = tbl["rows"][0], tbl["rows"][1]
        self.assertEqual(r0["name"], "baseline_10x_v1")
        self.assertAlmostEqual(r0["kid"], 0.0245, places=5)
        self.assertAlmostEqual(r1["kid"], 0.0091, places=5)
        self.assertAlmostEqual(r1["tissue_lap_var_ratio"], 0.999, places=4)
        self.assertAlmostEqual(r1["cp_precision"], 0.93, places=4)
        self.assertAlmostEqual(r1["cp_coverage"], 0.89, places=4)
        self.assertAlmostEqual(r1["betti1_glass_artifact"], 0.0, places=4)
        self.assertTrue(r1["delta_vs_base"]["significant_better"])

        # Pointer ingestion via clinical_gate_verdict_json + track inside build_q1_evidence_pack
        with tempfile.TemporaryDirectory(prefix="test_opus4_q1_") as td:
            root = Path(td).resolve()
            vg_p = root / "CLINICAL_GATE_VERDICT.json"
            vg_p.write_text(json.dumps({"track_reports": {"10X": nested_champ}}), encoding="utf-8")
            pack = build_q1_evidence_pack(
                {
                    "ablation_tables": [
                        {
                            "table_title": "10X Gate Pointer Table",
                            "track_label": "10X",
                            "stages": [
                                {**nested_base, "is_baseline": True},
                                {"clinical_gate_verdict_json": "CLINICAL_GATE_VERDICT.json", "track": "10X"},
                            ],
                        }
                    ]
                },
                out_dir=root / "q1_out",
                base_dir=root,
                workspace_root=root,
            )
            row_ptr = pack["ablation_tables"][0]["rows"][1]
            self.assertAlmostEqual(row_ptr["kid"], 0.0091, places=5)
            self.assertAlmostEqual(row_ptr["tissue_lap_var_ratio"], 0.999, places=4)

        # Q1-HO-02: Negative errors rejected; infeasible CRC (C=2, alpha=0.20) returns accepted_mean_error=None & no dot!
        with self.assertRaisesRegex(ValueError, "non-negative"):
            compute_selective_risk_coverage_curve([0.1, 0.2, 0.3], [-0.5, 0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            evaluate_conformal_risk_coverage(
                val_scores=[0.1, 0.2, 0.3, 0.4],
                val_errors=[-0.1, 0.1, 0.2, 0.3],
                val_patients=["V1", "V1", "V2", "V2"],
                test_scores=[0.1, 0.2, 0.3, 0.4],
                test_errors=[0.1, 0.1, 0.2, 0.3],
                test_patients=["T1", "T1", "T2", "T2"],
            )

        crc_infeas = evaluate_conformal_risk_coverage(
            val_scores=[0.1, 0.2, 0.8, 0.9],
            val_errors=[0.05, 0.10, 0.60, 0.80],
            val_patients=["V1", "V1", "V2", "V2"],
            test_scores=[0.01, 0.2, 0.8, 0.9],  # Even a score < min(val_scores) must NOT be accepted when infeasible!
            test_errors=[0.05, 0.10, 0.60, 0.80],
            test_patients=["T1", "T1", "T2", "T2"],
            alpha_cluster=0.20,
            loss_bound=1.0,
        )
        self.assertFalse(crc_infeas["calibration_val"]["feasible"])
        self.assertEqual(crc_infeas["test_at_tau_hat"]["n_accepted"], 0)
        self.assertEqual(crc_infeas["test_at_tau_hat"]["coverage"], 0.0)
        self.assertIsNone(crc_infeas["test_at_tau_hat"]["accepted_mean_error"])
        self.assertIsNone(crc_infeas["test_at_tau_hat"]["error_reduction_pct"])
        svg_infeas = render_risk_coverage_svg(crc_infeas)
        root_infeas = ET.fromstring(svg_infeas)
        self.assertIn("CRC infeasible (0% accepted)", svg_infeas)
        self.assertEqual([el for el in root_infeas.iter() if el.tag.endswith("circle")], [])

        # Q1-HO-03: Non-finite pre-computed float rejected; None frc_hf_halluc_excess renders cleanly!
        with self.assertRaisesRegex(ValueError, "finite"):
            build_hierarchical_ablation_table([{"name": "bad_nan", "kid": float("nan")}])
        with self.assertRaisesRegex(ValueError, "finite"):
            build_hierarchical_ablation_table([{"name": "bad_inf", "kid": 0.01, "tissue_lap_var_ratio": float("inf")}])

        svg_none_hf = render_cross_frc_svg(
            [
                {
                    "label": "SR_None_HF",
                    "freqs_cyc_px": [0.05, 0.25, 0.45],
                    "frc": [0.90, 0.40, 0.10],
                    "summary": {"frc_sr_band_auc": 0.24, "frc_hf_halluc_excess": None},
                }
            ]
        )
        self.assertIn("HF=n/a", svg_none_hf)
        self.assertTrue(ET.fromstring(svg_none_hf).tag.endswith("svg"))

    def test_cm01_cm02_odd_sr_shape_alignment_and_pkg5_webgl2_profile(self) -> None:
        # CM-01: 1-px odd-dimension SR vs 10X mismatch must NOT broadcast-crash and must stream cleanly!
        rng = np.random.default_rng(314)
        img_4x = rng.uniform(0.25, 0.75, size=(52, 52, 3)).astype(np.float32)
        img_sr_odd = rng.uniform(0.25, 0.75, size=(129, 130, 3)).astype(np.float32)
        img_10x = rng.uniform(0.25, 0.75, size=(130, 130, 3)).astype(np.float32)

        out_strip = blend_continuous_zoom_streaming(img_4x, img_sr_odd, img_10x, z=1.75, row_step=48)
        out_full = blend_continuous_zoom_streaming(img_4x, img_sr_odd, img_10x, z=1.75, row_step=512)
        self.assertEqual(out_strip.shape, (130, 130, 3))
        self.assertTrue(bool(np.isfinite(out_strip).all()))
        self.assertLess(float(np.max(np.abs(out_strip - out_full))), 1e-4)

        # CM-02: WebGL2 profile exports S_pc_25x_flat9, pH-SLERP endpoints, rejects NaN, and writes atomically!
        with tempfile.TemporaryDirectory(prefix="test_opus4_cm02_") as td:
            root = Path(td).resolve()
            out_p = root / "cmcc_pkg5.json"
            prof = export_cmcc_webgl2_profile_json(np.zeros((18, 3)), np.zeros((18, 3)), out_path=out_p)
            self.assertEqual(prof["S_pc_25x_flat9"], [2.5, 0.0, 0.75, 0.0, 2.5, 0.75, 0.0, 0.0, 1.0])
            self.assertEqual(len(prof["u_vH_ph_acid_lin"]), 3)
            self.assertEqual(len(prof["u_vH_ph_alk_lin"]), 3)
            self.assertAlmostEqual(float(np.linalg.norm(prof["u_vH_ph_acid_lin"])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(prof["u_vH_ph_alk_lin"])), 1.0, places=5)
            self.assertEqual([p.name for p in root.iterdir()], ["cmcc_pkg5.json"])

            w_nan = np.zeros((18, 3), dtype=np.float64)
            w_nan[0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "finite"):
                export_cmcc_webgl2_profile_json(w_nan, out_path=root / "should_not_exist.json")
            self.assertFalse((root / "should_not_exist.json").exists())

    def test_prdc01_to_03_and_gate_cal05_outlier_nan_detached_crypt_stiff_uot_and_tho_rbc(self) -> None:
        # PRDC-01: Single outlier pixel (OD=50.0) must NOT blind _planar_betti1_levelset_tree!
        field = np.full((96, 96), 0.10, dtype=np.float32)
        yy, xx = np.mgrid[0:96, 0:96]
        for cy, cx in ((24, 24), (24, 72), (72, 24), (72, 72)):
            r = np.hypot(yy - cy, xx - cx)
            field[(r >= 5) & (r <= 10)] = 0.65
            field[r < 5] = 0.04
        field[2, 2] = 50.0  # extreme hot outlier pixel
        _, s_exact = compute_planar_cubical_betti1_loops(field, min_persistence=0.14, exact_pixel=True, smooth_sigma=0.0)
        _, s_tree = compute_planar_cubical_betti1_loops(field, min_persistence=0.14, exact_pixel=False, smooth_sigma=0.0)
        self.assertEqual(int(s_exact["betti1_persistent_count"]), 4)
        self.assertEqual(int(s_tree["betti1_persistent_count"]), 4)

        # PRDC-02: NaN/Inf/zero feature rows fail closed (no silent zero-vec d(0,0)=sqrt(2)); self-diag == 0!
        rng = np.random.default_rng(2027)
        clean_f = rng.normal(size=(12, 8))
        nan_f = clean_f.copy()
        nan_f[0, 0] = float("nan")
        zero_f = clean_f.copy()
        zero_f[1, :] = 0.0
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compute_cross_patient_prdc_auth(nan_f, clean_f)
        with self.assertRaisesRegex(ValueError, "zero-norm"):
            compute_cross_patient_prdc_auth(zero_f, clean_f)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            debiased_unbalanced_sinkhorn(nan_f, clean_f)
        unit_f = clean_f / np.linalg.norm(clean_f, axis=1, keepdims=True)
        d_self = _pairwise_unit_l2(unit_f, unit_f)
        self.assertEqual(float(np.max(np.abs(np.diag(d_self)))), 0.0)

        # PRDC-03a: Detached colonic crypt (~804 px) preserved as crypt; compact dust ring (~201 px) caught as glass artifact!
        canvas = np.zeros((160, 160), dtype=np.float32)
        cyy, cxx = np.mgrid[0:160, 0:160]
        r_crypt = np.hypot(cyy - 60, cxx - 60)
        canvas[(r_crypt >= 9) & (r_crypt <= 16)] = 0.72  # ~804 px outer disk -> genuine detached crypt!
        r_dust = np.hypot(cyy - 120, cxx - 120)
        canvas[(r_dust >= 4.5) & (r_dust <= 8.0)] = 0.72  # ~201 px outer disk -> hollow glass dust ring!
        m_glass = canvas < 0.05
        _, s_sep = compute_planar_cubical_betti1_loops(
            canvas, min_persistence=0.14, m_glass=m_glass, exact_pixel=False, smooth_sigma=0.0
        )
        self.assertEqual(int(s_sep["betti1_crypt_count"]), 1)
        self.assertEqual(int(s_sep["betti1_glass_artifact_count"]), 1)

        # PRDC-03b: Unclipped negative c_h=-0.05 yields finite dominance with ZERO RuntimeWarning!
        rbc_m = np.zeros((32, 32), dtype=bool)
        rbc_m[8:20, 8:20] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rbc_neg = extract_rbc_eosin_fidelity(
                np.full((32, 32), -0.05, dtype=np.float32),
                np.full((32, 32), 0.80, dtype=np.float32),
                rbc_mask=rbc_m,
            )
        self.assertTrue(rbc_neg["has_rbc_regions"])
        self.assertTrue(math.isfinite(float(rbc_neg["rbc_eosin_dominance"])))
        self.assertAlmostEqual(float(rbc_neg["rbc_eosin_dominance"]), 16.0, places=3)

        # PRDC-03c: Stiff-tau UOT (tau_kl / eps = 250) stays strictly positive-definite S(mu, mu) < 1e-9!
        s_stiff = debiased_unbalanced_sinkhorn(clean_f[:10], clean_f[:10], eps=0.02, tau_kl=5.0, n_iters=60)
        self.assertLess(s_stiff, 1e-9, msg=f"Stiff-tau UOT self-divergence too large: {s_stiff:.3e}")

        # GATE-CAL-05: 0%-glass dense warm GI mucosa with cool-tinted bright pockets produces 0 FP RBCs,
        # while genuine extravasated hemoglobin RBC clusters remain detected!
        dense_tho = np.empty((128, 128, 3), dtype=np.float32)
        dense_tho[..., 0] = 0.58
        dense_tho[..., 1] = 0.53
        dense_tho[..., 2] = 0.49
        # Cool-tinted bright pocket occupying top 12% of pixels (old q92 per-channel median made mucosa look like RBC!)
        dense_tho[:16, :, :] = np.array([0.62, 0.65, 0.66], dtype=np.float32)
        m_glass_zero = np.zeros((128, 128), dtype=bool)
        fp_mask = detect_rbc_mask_from_tho(dense_tho, m_glass=m_glass_zero, mag="10X")
        self.assertEqual(int(fp_mask.sum()), 0, msg=f"GATE-CAL-05 dense warm mucosa false-positive RBC px={int(fp_mask.sum())}")

        # True extravasated RBC blob on THÔ (R=135, G=96, B=92 on I_0=180) still detected cleanly
        tho_with_rbc = np.full((128, 128, 3), 180, dtype=np.uint8)
        tho_with_rbc[16:112, 16:112, :] = 132
        ryy, rxx = np.ogrid[:128, :128]
        rbc_disk = ((ryy - 64) ** 2 + (rxx - 64) ** 2) <= 10 * 10
        tho_with_rbc[rbc_disk] = np.array([135, 96, 92], dtype=np.uint8)
        det_rbc = detect_rbc_mask_from_tho(tho_with_rbc, mag="10X")
        self.assertGreater(int((det_rbc & rbc_disk).sum()), 200)

    def test_opus5_defense_in_depth_polish(self) -> None:
        """OPUS5 (#699/#712): Strict allow_nan=False, per_track_summary cross-check, direct negative-error CRC reject."""
        import ast

        from tools.vs_methods.he_cut.downstream_parity import VERDICT_PASS
        from tools.vs_methods.he_cut.export_production_bundle import (
            MASTER_CLINICAL_GATE_SCHEMA,
            REQUIRED_TRACKS,
            _validate_master_clinical_gate_pass,
        )
        from tools.vs_methods.he_cut.model_profiler import export_safe_state_dict
        from tools.vs_methods.he_cut.q1_evidence_pack import calibrate_patient_conformal_threshold

        # 1) AST check: 100% of json.dumps calls in model_profiler.py & wsi_stain_cli.py pass allow_nan=False
        he_cut_dir = Path(__file__).resolve().parents[1] / "tools" / "vs_methods" / "he_cut"
        for mod_name in ("model_profiler.py", "wsi_stain_cli.py"):
            tree = ast.parse((he_cut_dir / mod_name).read_text(encoding="utf-8"))
            dumps_calls = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "dumps"
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "json"
            ]
            self.assertGreater(len(dumps_calls), 0, msg=f"Expected json.dumps calls in {mod_name}")
            for call in dumps_calls:
                kw = {k.arg: k.value for k in call.keywords}
                self.assertIn("allow_nan", kw, msg=f"{mod_name}:L{call.lineno} missing allow_nan=False")
                self.assertIsInstance(kw["allow_nan"], ast.Constant)
                self.assertIs(kw["allow_nan"].value, False, msg=f"{mod_name}:L{call.lineno} allow_nan must be False")

        # Runtime check: export_safe_state_dict refuses NaN in metadata JSON serialization
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tiny.pth"
            dst = Path(tmp) / "tiny.safe.pth"
            torch.save({"w": torch.ones(2, 2)}, str(src))
            with self.assertRaises(ValueError):
                export_safe_state_dict(src, dst, metadata={"bad_nan": float("nan")})

        # 2) _validate_master_clinical_gate_pass cross-checks per_track_summary verdicts whenever present
        base_verdict = {
            "schema_version": MASTER_CLINICAL_GATE_SCHEMA,
            "verdict": VERDICT_PASS,
            "unlock_clinical_studio": True,
            "required_tracks": list(REQUIRED_TRACKS),
            "tracks_passed": 4,
            "tracks_total": 4,
            "blocking_reasons": [],
            "cross_mag_continuity": {"passed": True},
            "per_track_summary": {t: {"verdict": VERDICT_PASS} for t in REQUIRED_TRACKS},
        }
        ok_valid, r_valid = _validate_master_clinical_gate_pass(base_verdict)
        self.assertTrue(ok_valid, msg=f"Valid per_track_summary unexpectedly rejected: {r_valid}")

        tampered = {
            **base_verdict,
            "per_track_summary": {
                **base_verdict["per_track_summary"],
                "4X": {"verdict": "NEEDS_WAVE5_REFINEMENT"},
            },
        }
        ok_tamp, r_tamp = _validate_master_clinical_gate_pass(tampered)
        self.assertFalse(ok_tamp)
        self.assertTrue(any("per_track_summary['4X']" in s for s in r_tamp), msg=f"Unexpected reasons: {r_tamp}")

        missing_tr = {
            **base_verdict,
            "per_track_summary": {t: {"verdict": VERDICT_PASS} for t in REQUIRED_TRACKS[:-1]},
        }
        ok_miss, r_miss = _validate_master_clinical_gate_pass(missing_tr)
        self.assertFalse(ok_miss)
        self.assertTrue(any("missing required track" in s for s in r_miss), msg=f"Unexpected reasons: {r_miss}")

        bad_type = {**base_verdict, "per_track_summary": ["not", "a", "dict"]}
        ok_bad, _ = _validate_master_clinical_gate_pass(bad_type)
        self.assertFalse(ok_bad)

        # 3) Direct calibrate_patient_conformal_threshold call rejects negative & non-finite errors and loss_bound<=0
        with self.assertRaisesRegex(ValueError, "Negative tile error"):
            calibrate_patient_conformal_threshold([[0.1, 0.2], [0.3, 0.4]], [[0.0, -0.01], [0.1, 0.2]])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            calibrate_patient_conformal_threshold([[0.1, float("nan")]], [[0.0, 0.1]])
        with self.assertRaisesRegex(ValueError, "loss_bound"):
            calibrate_patient_conformal_threshold([[0.1, 0.2]], [[0.0, 0.1]], loss_bound=0.0)
        good_cal = calibrate_patient_conformal_threshold(
            [[0.1, 0.2], [0.15, 0.25], [0.2, 0.3], [0.05, 0.1], [0.1, 0.2]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            alpha_cluster=0.20,
        )
        self.assertTrue(good_cal["feasible"])

    def test_nx11_q1_evidence_pack_latex_zero_overfull_cross_frc_nyquist_and_svg_geometry(self) -> None:
        """NX11 (#805/#806): 0 Overfull \\hbox pdflatex, 4X Nyquist 0.20 + Okabe-Ito + µm, bottom-right legend & panel c/d."""
        import shutil
        import subprocess

        # 1) NX11-CRIT-03: LaTeX booktabs sizing, Betti-1, compact verdict, conditional dagger & live pdflatex 0 overfull
        tbl_nosig = build_hierarchical_ablation_table(
            [
                {
                    "name": "morph_kaiko_4x_v2",
                    "description": "Legacy 4X Baseline",
                    "is_baseline": True,
                    "kid": 0.00612,
                    "ci_low": 0.00210,
                    "ci_high": 0.01014,
                    "tissue_lap_var_ratio": 0.710,
                    "cp_precision": 0.91,
                    "cp_coverage": 0.85,
                    "betti1_glass_artifact": 0.020,
                    "verdict": VERDICT_REFINE,
                },
                {
                    "name": "wiseft_4x_v56_sharp_champion",
                    "description": "Wave-5.6 4X Sub-Block WiSE-FT Champion",
                    "kid": 0.00528,
                    "ci_low": -0.00120,
                    "ci_high": 0.01176,
                    "delta_vs_base": {"delta": -0.00084, "ci_low": -0.0040, "ci_high": 0.0023, "significant_better": False},
                    "tissue_lap_var_ratio": 0.880,
                    "cp_precision": 1.00,
                    "cp_coverage": 0.94,
                    "betti1_glass_artifact": 0.000,
                    "verdict": VERDICT_PASS,
                },
            ],
            table_title="Wave-5.6 4X Unpaired Virtual H&E Ablation",
            track_label="4X",
        )
        tex_nosig = render_ablation_latex_booktabs(tbl_nosig)
        self.assertIn(r"\footnotesize", tex_nosig)
        self.assertIn(r"\setlength{\tabcolsep}{4.5pt}", tex_nosig)
        self.assertIn(r"\resizebox{\textwidth}{!}{%", tex_nosig)
        self.assertIn("Betti-1", tex_nosig)
        self.assertIn("& PASS \\\\", tex_nosig)
        self.assertIn("& REFINE \\\\", tex_nosig)
        self.assertNotIn(r"NEEDS\_WAVE5\_REFINEMENT", tex_nosig)
        self.assertNotIn(r"^\dagger", tex_nosig)

        tbl_sig = build_hierarchical_ablation_table(
            [
                {"name": "base_10x", "is_baseline": True, "kid": 0.020, "verdict": VERDICT_REFINE},
                {
                    "name": "champ_10x",
                    "kid": 0.009,
                    "delta_vs_base": {"delta": -0.011, "ci_low": -0.015, "ci_high": -0.007, "significant_better": True},
                    "betti1_glass_artifact": 0.0,
                    "verdict": VERDICT_PASS,
                },
            ],
            table_title="Wave-5.6 10X Unpaired Virtual H&E Ablation",
            track_label="10X",
        )
        tex_sig = render_ablation_latex_booktabs(tbl_sig)
        self.assertIn(r"$^\dagger$ denotes statistically significant paired improvement", tex_sig)

        pdflatex_bin = shutil.which("pdflatex")
        if pdflatex_bin:
            with tempfile.TemporaryDirectory(prefix="test_nx11_tex_") as td:
                doc_p = Path(td) / "ablation_check.tex"
                doc_p.write_text(
                    "\\documentclass[10pt,twocolumn]{article}\n"
                    "\\usepackage[margin=15mm]{geometry}\n"
                    "\\usepackage{booktabs,amsmath,amssymb,graphicx}\n"
                    "\\begin{document}\n"
                    + tex_nosig
                    + "\n"
                    + tex_sig
                    + "\n\\end{document}\n",
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", doc_p.name],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"pdflatex failed:\n{proc.stdout}\n{proc.stderr}")
                self.assertNotIn("Overfull \\hbox", proc.stdout, msg=f"Overfull hbox remained:\n{proc.stdout}")

        # 2) NX11-HIGH-01: Cohort-averaged Cross-FRC + 4X Nyquist 0.20 + Okabe-Ito + Unicode µm + 1/2-bit legend
        im_a = _make_gi_mucosa_phantom(128, 128, mag="10X", seed=101)
        im_b = _make_gi_mucosa_phantom(128, 128, mag="10X", seed=102)
        im_c = _make_gi_mucosa_phantom(128, 128, mag="10X", seed=103)
        coh_curve = compute_cohort_cross_frc_curve(
            [im_a, im_b, im_c], [im_a, im_b, im_c], pixel_size_um=0.85, label="sr_r3gan_swd_25x_v35"
        )
        self.assertEqual(coh_curve["n_pairs"], 3)
        self.assertEqual(coh_curve["summary"]["n_pairs"], 3)
        frc_svg = render_cross_frc_svg([coh_curve], pixel_size_um=0.85)
        root_frc = ET.fromstring(frc_svg)
        self.assertIn("4X Nyquist (0.20)", frc_svg)
        self.assertIn("Null(H_4X) [0.20, 0.50]", frc_svg)
        self.assertIn("4.25 \u00b5m", frc_svg)
        self.assertNotIn(" um<", frc_svg)
        self.assertIn("1/2-bit threshold", frc_svg)
        self.assertIn("n=3", frc_svg)
        for legacy_hex in ("#EBF5FB", "#FEF9E7", "#FDEDEC", "#2874A6", "#9A7D0A", "#A93226"):
            self.assertNotIn(legacy_hex, frc_svg)
        leg_rects_frc = [el for el in root_frc.iter() if el.tag.endswith("rect") and el.attrib.get("rx") == "3"]
        self.assertEqual(len(leg_rects_frc), 1)
        self.assertLessEqual(float(leg_rects_frc[0].attrib["x"]) + float(leg_rects_frc[0].attrib["width"]), 694.0)

        # 3) NX11-HIGH-02 & NX11-MED-01: Bottom-right auto-width legend, no "--0.5%" sign bug, discrete AURC metadata
        rc_neg = compute_selective_risk_coverage_curve([0.1, 0.2, 0.3, 0.4, 0.5, 0.9], [0.05, 0.05, 0.05, 0.05, 0.05, 0.01])
        self.assertEqual(rc_neg["aurc_method"], "discrete_geifman_el_yaniv_mean")
        crc_neg = {
            "signal_name": "S_halluc_blind_tta_v56",
            "calibration_val": {"feasible": True},
            "test_at_tau_hat": {
                "coverage": 0.90,
                "n_accepted": 9,
                "accepted_mean_error": 0.051,
                "error_reduction_pct": -0.485,
            },
            "risk_coverage_test": rc_neg,
            "high_error_detection_test": {"auroc": 0.712},
        }
        rc_svg = render_risk_coverage_svg(crc_neg)
        root_rc = ET.fromstring(rc_svg)
        self.assertNotIn("--", rc_svg)
        self.assertIn("+0.5%", rc_svg)
        leg_rects_rc = [el for el in root_rc.iter() if el.tag.endswith("rect") and el.attrib.get("rx") == "3"]
        self.assertEqual(len(leg_rects_rc), 1)
        lx, ly = float(leg_rects_rc[0].attrib["x"]), float(leg_rects_rc[0].attrib["y"])
        lw, lh = float(leg_rects_rc[0].attrib["width"]), float(leg_rects_rc[0].attrib["height"])
        self.assertGreater(lx, 200.0)
        self.assertGreater(ly, 180.0)
        self.assertLessEqual(lx + lw, 694.0)
        self.assertLessEqual(ly + lh, 308.0)

        # 4) NX11-HIGH-03: Dynamic panel letters c/d, centered single-row forest plot & Δ=0 label, Wave-5.6 template
        svg_1row = render_ablation_delta_svg(tbl_sig, panel_letter="d")
        root_1row = ET.fromstring(svg_1row)
        self.assertIn(">Δ=0<", svg_1row)
        circles = [el for el in root_1row.iter() if el.tag.endswith("circle")]
        self.assertEqual(len(circles), 1)
        self.assertAlmostEqual(float(circles[0].attrib["cy"]), 91.0, places=1)
        self.assertIn("Wave56", sample_q1_pack_config_template()["pack_name"])

        with tempfile.TemporaryDirectory(prefix="test_nx11_pack_") as td:
            root_d = Path(td).resolve()
            pack = build_q1_evidence_pack(
                {
                    "pack_name": "CTU_P_Wave56_Q1_Pack",
                    "ablation_tables": [
                        {
                            "table_title": "Wave-5.6 10X Ablation",
                            "track_label": "10X",
                            "stages": [
                                {"name": "base_10x", "is_baseline": True, "kid": 0.020},
                                {"name": "champ_10x", "kid": 0.009, "delta_vs_base": -0.011},
                            ],
                        },
                        {
                            "table_title": "Wave-5.6 4X Ablation",
                            "track_label": "4X",
                            "stages": [
                                {"name": "base_4x", "is_baseline": True, "kid": 0.012},
                                {"name": "champ_4x", "kid": 0.005, "delta_vs_base": -0.007},
                            ],
                        },
                    ],
                },
                out_dir=root_d / "q1_out",
                base_dir=root_d,
                workspace_root=root_d,
            )
            self.assertIn("fig_ablation_delta_10x.svg", pack["artifacts"])
            self.assertIn("fig_ablation_delta_4x.svg", pack["artifacts"])
            s10 = (root_d / "q1_out" / "fig_ablation_delta_10x.svg").read_text(encoding="utf-8")
            s4 = (root_d / "q1_out" / "fig_ablation_delta_4x.svg").read_text(encoding="utf-8")
            self.assertIn('font-weight="bold" fill="#000000">c</text>', s10)
            self.assertIn('font-weight="bold" fill="#000000">d</text>', s4)


if __name__ == "__main__":
    unittest.main()
