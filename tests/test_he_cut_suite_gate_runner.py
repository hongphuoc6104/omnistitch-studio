"""End-to-end tests for the Unified CTU_P Master Suite & Clinical Gate Runner.

Covers all four evaluation pillars wired by ``suite_gate_runner.py``:
1. Tournament patient-clustered KID 95% CIs & paired ΔKID significance (``tournament.py``).
2. Cross-NA 2.5x SR Cross-FRC, Beer-Lambert morphometry & 4X SQUIRREL RSE/RSP (``sr_eval_metrics.py``).
3. Downstream morphometry, Horvitz-Thompson LOO PRDC/Auth, Debiased UOT, Betti-1 & HC-04 RBC
   (``downstream_parity.py`` + ``unpaired_prdc_topo.py``).
4. CMCC-v3 cross-magnification CIEDE2000 continuity (``4X <-> SR <-> 10X``) & WebGL2 ``6 x mat3``
   export (``cross_mag_color.py``), plus CLI, strict-exit codes, and workspace path containment.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_he_cut_cross_mag_color import _synthesize_gi_biopsy_pair
from tests.test_he_cut_downstream_parity import _make_gi_mucosa_phantom
from tools.vs_methods.he_cut.downstream_parity import (
    MACENKO_PROFILES,
    VERDICT_PASS,
    VERDICT_REFINE,
)
from tools.vs_methods.he_cut.suite_gate_runner import (
    evaluate_cross_mag_color_continuity,
    evaluate_track_sr_metrics,
    evaluate_track_tournament_kid,
    format_master_verdict_markdown,
    main as suite_gate_main,
    run_clinical_suite_gate,
)


def _make_paired_tho_and_rbc_he(seed: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic unstained THÔ + good Eosin-RBC Virtual H&E + bad purple-RBC H&E."""
    base_he = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=seed)
    tho = np.full((256, 256, 3), 180, dtype=np.uint8)
    tho[15:241, 33:223, :] = 132
    yy, xx = np.ogrid[:256, :256]
    rbc_blob = ((yy - 128) ** 2 + (xx - 128) ** 2) <= 9 * 9
    tho[rbc_blob] = np.array([136, 94, 90], dtype=np.uint8)  # strong heme Q-band + Soret

    spec = MACENKO_PROFILES["10X"]
    vh = np.asarray(spec["v_h"], dtype=np.float64)
    vh /= np.linalg.norm(vh)
    ve = np.asarray(spec["v_e"], dtype=np.float64)
    ve /= np.linalg.norm(ve)
    i0 = np.asarray(spec["i0_ref"], dtype=np.float64)
    eosin_rgb = np.clip(np.round(i0 * (10.0 ** (-(0.02 * vh + 0.85 * ve))) * 255.0), 0, 255).astype(np.uint8)
    purple_rgb = np.clip(np.round(i0 * (10.0 ** (-(0.85 * vh + 0.12 * ve))) * 255.0), 0, 255).astype(np.uint8)

    he_good = base_he.copy()
    he_good[rbc_blob] = eosin_rgb
    he_bad = base_he.copy()
    he_bad[rbc_blob] = purple_rgb
    return tho, he_good, he_bad


def _make_aligned_4x_optical_down(img_10x_u8: np.ndarray, scale: float = 2.5) -> np.ndarray:
    """Physically downsample a 10X image via 1.1px Gaussian PSF + 2.5x area integration."""
    f = img_10x_u8.astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(f, (0, 0), sigmaX=1.10, sigmaY=1.10, borderType=cv2.BORDER_REFLECT)
    h10, w10 = img_10x_u8.shape[:2]
    lr = cv2.resize(
        blur,
        (max(1, int(round(w10 / scale))), max(1, int(round(h10 / scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return np.clip(np.round(lr * 255.0), 0, 255).astype(np.uint8)


class TestSuiteGateRunner(unittest.TestCase):
    def test_pillar_a_patient_cluster_kid_and_paired_delta_ci(self) -> None:
        rng = np.random.default_rng(2026)
        counts = [16, 12, 8, 6]
        centers = rng.normal(size=(4, 16)) * 0.4
        r_list, g_good_list, g_base_list, pids = [], [], [], []
        for idx, n in enumerate(counts):
            r_list.append(centers[idx] + rng.normal(scale=0.18, size=(n, 16)))
            g_good_list.append(centers[idx] + rng.normal(scale=0.18, size=(n, 16)))
            # Baseline shifted away from real cohort
            g_base_list.append(centers[idx] + 0.85 + rng.normal(scale=0.22, size=(n, 16)))
            pids.extend([f"PAT_{idx + 1:02d}"] * n)

        rf = np.vstack(r_list)
        gf = np.vstack(g_good_list)
        bf = np.vstack(g_base_list)

        res = evaluate_track_tournament_kid(
            pred_feats=gf,
            real_feats=rf,
            baseline_feats=bf,
            pred_patients=pids,
            real_patients=pids,
            extra_backbones={"midnight_12k": {"pred_feats": gf, "real_feats": rf}},
            n_boot=200,
            seed=2026,
        )
        self.assertEqual(res["source"], "features_computed")
        ph = res["phikon_v2"]
        self.assertEqual(ph["ci_method"], "patient_cluster_lopo_t_ci")
        self.assertEqual(ph["c_eff"], 4)
        self.assertEqual(ph["df"], 3)
        self.assertLess(ph["kid"], 0.05)
        self.assertLessEqual(ph["ci_low"], ph["kid"])
        self.assertGreaterEqual(ph["ci_high"], ph["kid"])
        pd = ph["paired_delta_vs_baseline"]
        self.assertLess(pd["delta"], 0.0)
        self.assertTrue(pd["significant_better"])
        self.assertIn("midnight_12k", res["extra_backbones"])
        self.assertIn("kid_phikon_v2", res["external_metrics_patch"])
        self.assertIn("kid_midnight_12k", res["external_metrics_patch"])

    def test_pillar_b_sr_cross_frc_morphometry_and_squirrel_opt4x(self) -> None:
        refs = [_make_gi_mucosa_phantom(256, 256, mag="10X", seed=10 + i) for i in range(2)]
        lr4s = [_make_aligned_4x_optical_down(im) for im in refs]

        # Clean SR prediction (faithful to 10X reference + 4X passband)
        res_good = evaluate_track_sr_metrics(refs, refs, pred_4x_images=lr4s)
        m_good = res_good["metrics"]
        self.assertEqual(m_good["n_pairs"], 2)
        self.assertGreater(m_good["frc_sr_band_auc"], 0.50)
        self.assertLess(m_good["frc_hf_halluc_excess"], 0.25)
        self.assertGreater(m_good["squirrel_rsp_4x"], 0.95)
        self.assertLess(m_good["reproj_4x_vs_4x_champ_l1"], 0.02)
        self.assertAlmostEqual(m_good["nuclear_frac_abs_err"], 0.0, places=3)
        self.assertIn("frc_sr_band_auc", res_good["external_metrics_patch"])
        self.assertIn("reproj_4x_l1", res_good["external_metrics_patch"])

        # Hallucinated high-frequency noise SR degrades FRC & raises hf_halluc_excess sharply
        rng = np.random.default_rng(99)
        noisy = [
            np.clip(im.astype(np.float32) + rng.normal(0.0, 42.0, size=im.shape), 0, 255).astype(np.uint8)
            for im in refs
        ]
        res_bad = evaluate_track_sr_metrics(noisy, refs, pred_4x_images=lr4s)
        self.assertGreater(res_bad["metrics"]["frc_hf_halluc_excess"], m_good["frc_hf_halluc_excess"] + 1.5)
        self.assertLess(res_bad["metrics"]["frc_sr_band_auc"], m_good["frc_sr_band_auc"] - 0.30)

    def test_pillar_d_cmcc_v3_cross_mag_continuity_and_webgl2_export(self) -> None:
        tr = _synthesize_gi_biopsy_pair(size_10x=180, seed=2026)
        ev = _synthesize_gi_biopsy_pair(size_10x=180, seed=2027)

        with tempfile.TemporaryDirectory() as tmp:
            out_wgl = Path(tmp) / "cmcc_webgl2_profile.json"
            res = evaluate_cross_mag_color_continuity(
                calib_4x=tr["img_4x"],
                calib_10x=tr["img_10x"],
                calib_sr=tr["img_sr"],
                eval_4x=ev["img_4x"],
                eval_10x=ev["img_10x"],
                eval_sr=ev["img_sr"],
                out_webgl2_json=out_wgl,
                max_samples=1536,
                lm_iters=18,
                zoom_steps=6,
                seed=2026,
            )
            self.assertTrue(res["passed"], msg=f"CMCC-v3 failed: {res['failed_checks']}")
            self.assertEqual(res["verdict"], VERDICT_PASS)
            self.assertTrue(res["metrics"]["zero_shot_eval"])
            self.assertGreater(res["metrics"]["raw_4x_to_10x_mean_de00"], 3.5)
            self.assertLess(res["metrics"]["cmcc_4x_to_10x_mean_de00"], 0.80)
            self.assertLess(res["metrics"]["cmcc_sr_to_10x_mean_de00"], 0.50)
            self.assertLess(res["metrics"]["cmcc_zoom_max_step_de00"], 0.80)
            self.assertLess(res["metrics"]["cmcc_webgl2_mat3_pack_err"], 1e-5)
            self.assertTrue(out_wgl.is_file())

            # Reloading the exported WebGL2 profile JSON must reproduce passing zero-shot continuity
            res_reload = evaluate_cross_mag_color_continuity(
                calib_4x=ev["img_4x"],
                calib_10x=ev["img_10x"],
                calib_sr=ev["img_sr"],
                webgl2_profile_in=out_wgl,
                zoom_steps=5,
            )
            self.assertTrue(res_reload["passed"])
            self.assertAlmostEqual(
                res_reload["metrics"]["cmcc_4x_to_10x_mean_de00"],
                res["metrics"]["cmcc_4x_to_10x_mean_de00"],
                places=3,
            )

    def test_full_4track_master_suite_unlock_and_veto_cli_e2e(self) -> None:
        rng = np.random.default_rng(777)
        tho_10, he10_good, he10_bad_rbc = _make_paired_tho_and_rbc_he(seed=51)
        im10_b = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=52)
        im4_a = _make_gi_mucosa_phantom(256, 256, mag="4X", seed=61)
        im4_b = _make_gi_mucosa_phantom(256, 256, mag="4X", seed=62)
        sr_lr_a = _make_aligned_4x_optical_down(he10_good)
        sr_lr_b = _make_aligned_4x_optical_down(im10_b)

        # Well-behaved 4-patient feature banks (different train vs val so auth_pct > 0.70!)
        centers = rng.normal(size=(4, 16)) * 0.35
        r_f, g_f, b_f, t_f, pids = [], [], [], [], []
        for pi in range(4):
            r_f.append(centers[pi] + rng.normal(scale=0.14, size=(12, 16)))
            g_f.append(centers[pi] + rng.normal(scale=0.14, size=(12, 16)))
            b_f.append(centers[pi] + 0.90 + rng.normal(scale=0.20, size=(12, 16)))
            # Train cohort occupies a slightly shifted orthogonal subspace so val gens are authentic
            t_f.append(centers[pi] + rng.normal(loc=0.55, scale=0.35, size=(12, 16)))
            pids.extend([f"PAT_{pi + 1:02d}"] * 12)
        rf = np.vstack(r_f).astype(np.float32)
        gf = np.vstack(g_f).astype(np.float32)
        bf = np.vstack(b_f).astype(np.float32)
        tf = np.vstack(t_f).astype(np.float32)

        cm_tr = _synthesize_gi_biopsy_pair(size_10x=180, seed=2026)
        cm_ev = _synthesize_gi_biopsy_pair(size_10x=180, seed=2027)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Save .npy image banks, .npy feature banks, patient JSONs, and CMCC calibration PNGs
            np.save(root / "p10_good.npy", np.stack([he10_good, im10_b], axis=0))
            np.save(root / "p10_bad_rbc.npy", np.stack([he10_bad_rbc, im10_b], axis=0))
            np.save(root / "r10.npy", np.stack([he10_good, im10_b], axis=0))
            np.save(root / "t10.npy", np.stack([tho_10, np.full_like(tho_10, 180)], axis=0))
            np.save(root / "p4.npy", np.stack([im4_a, im4_b], axis=0))
            np.save(root / "r4.npy", np.stack([im4_a, im4_b], axis=0))
            np.save(root / "sr4.npy", np.stack([sr_lr_a, sr_lr_b], axis=0))

            np.save(root / "gf.npy", gf)
            np.save(root / "rf.npy", rf)
            np.save(root / "bf.npy", bf)
            np.save(root / "tf.npy", tf)
            (root / "pids.json").write_text(json.dumps(pids), encoding="utf-8")

            for name, arr in [
                ("cm_tr_4x.png", cm_tr["img_4x"]),
                ("cm_tr_10x.png", cm_tr["img_10x"]),
                ("cm_tr_sr.png", cm_tr["img_sr"]),
                ("cm_ev_4x.png", cm_ev["img_4x"]),
                ("cm_ev_10x.png", cm_ev["img_10x"]),
                ("cm_ev_sr.png", cm_ev["img_sr"]),
            ]:
                Image.fromarray(np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)).save(root / name)

            manifest = {
                "suite_name": "CTU_P_Wave51_Test_Suite",
                "tracks": {
                    "10X": {
                        "model_label": "nx_r3gan_swd_10x_v51",
                        "mode": "unpaired",
                        "pred_npy": "p10_good.npy",
                        "real_npy": "r10.npy",
                        "pred_tho_npy": "t10.npy",
                        "pred_feats": "gf.npy",
                        "real_feats": "rf.npy",
                        "baseline_feats": "bf.npy",
                        "train_feats": "tf.npy",
                        "pred_patients": "pids.json",
                        "real_patients": "pids.json",
                        "train_patients": "pids.json",
                    },
                    "4X": {
                        "model_label": "nx_r3gan_swd_4x_v51_fd",
                        "mode": "unpaired",
                        "pred_npy": "p4.npy",
                        "real_npy": "r4.npy",
                        "pred_feats": "gf.npy",
                        "real_feats": "rf.npy",
                        "pred_patients": "pids.json",
                        "real_patients": "pids.json",
                    },
                    "SR_25X": {
                        "model_label": "sr_r3gan_swd_25x_v31",
                        "mode": "paired",
                        "run_sr_metrics": True,
                        "pred_npy": "p10_good.npy",
                        "real_npy": "r10.npy",
                        "pred_4x_npy": "sr4.npy",
                    },
                    "LIVE_VIEW_STUDENT": {
                        "model_label": "micro_webgpu_10x_v1",
                        "mode": "paired",
                        "pred_npy": "p10_good.npy",
                        "real_npy": "r10.npy",
                        "max_onnx_size_kb": 512.0,
                        "external_metrics": {"fps": 60.0, "fp16_safe": True, "onnx_size_kb": 329.0},
                    },
                },
                "cross_mag_continuity": {
                    "calib_4x": "cm_tr_4x.png",
                    "calib_10x": "cm_tr_10x.png",
                    "calib_sr": "cm_tr_sr.png",
                    "eval_4x": "cm_ev_4x.png",
                    "eval_10x": "cm_ev_10x.png",
                    "eval_sr": "cm_ev_sr.png",
                    "max_samples": 1536,
                    "lm_iters": 18,
                    "zoom_steps": 11,
                },
            }
            mf_ok = root / "manifest_pass.json"
            mf_ok.write_text(json.dumps(manifest), encoding="utf-8")

            # 1) Full 4-track + CMCC-v3 PASS -> exit 0, PASS_CLINICAL_STUDIO, artifacts written
            out_dir = root / "verdict_pass"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = suite_gate_main(
                    [
                        "--manifest", str(mf_ok),
                        "--out-dir", str(out_dir),
                        "--workspace-root", str(root),
                        "--require-cross-mag",
                        "--n-boot", "150",
                        "--strict-exit",
                    ]
                )
            self.assertEqual(rc, 0, msg=buf.getvalue())
            v_json = json.loads((out_dir / "CLINICAL_GATE_VERDICT.json").read_text(encoding="utf-8"))
            self.assertEqual(v_json["verdict"], VERDICT_PASS)
            self.assertTrue(v_json["unlock_clinical_studio"])
            self.assertEqual(v_json["tracks_passed"], 4)
            self.assertEqual(v_json["tracks_total"], 4)
            self.assertTrue(v_json["cross_mag_continuity"]["passed"])
            self.assertTrue((out_dir / "cmcc_webgl2_profile.json").is_file())
            md_txt = (out_dir / "CLINICAL_GATE_VERDICT.md").read_text(encoding="utf-8")
            self.assertIn("PASS_CLINICAL_STUDIO", md_txt)
            self.assertIn("nx_r3gan_swd_10x_v51", md_txt)
            self.assertIn("CMCC-v3", md_txt)
            self.assertIn("squirrel_rsp_4x", md_txt)

            # 2) Single-track veto (10X HC-04 purple RBC + LIVE_VIEW fp16_safe=False) -> exit 2!
            bad_mf = json.loads(json.dumps(manifest))
            bad_mf["tracks"]["10X"]["pred_npy"] = "p10_bad_rbc.npy"
            bad_mf["tracks"]["LIVE_VIEW_STUDENT"]["external_metrics"]["fp16_safe"] = False
            mf_bad = root / "manifest_fail.json"
            mf_bad.write_text(json.dumps(bad_mf), encoding="utf-8")

            out_bad = root / "verdict_fail"
            buf_bad = io.StringIO()
            with contextlib.redirect_stdout(buf_bad):
                rc_bad = suite_gate_main(
                    [
                        "--manifest", str(mf_bad),
                        "--out-dir", str(out_bad),
                        "--workspace-root", str(root),
                        "--require-cross-mag",
                        "--n-boot", "100",
                        "--strict-exit",
                    ]
                )
            self.assertEqual(rc_bad, 2)
            v_bad = json.loads((out_bad / "CLINICAL_GATE_VERDICT.json").read_text(encoding="utf-8"))
            self.assertEqual(v_bad["verdict"], VERDICT_REFINE)
            self.assertFalse(v_bad["unlock_clinical_studio"])
            self.assertEqual(v_bad["tracks_passed"], 2)
            block_str = " | ".join(v_bad["blocking_reasons"])
            self.assertIn("false_purple_rbc_frac", block_str)
            self.assertIn("fp16_safe", block_str)
            self.assertGreaterEqual(len(v_bad["remediation_plan"]), 2)
            self.assertIn("NEEDS_WAVE5_REFINEMENT", format_master_verdict_markdown(v_bad))

            # 3) Missing required track + missing cross-mag blocks Studio unlock cleanly
            partial_cfg = {"tracks": {"10X": manifest["tracks"]["10X"]}}
            v_part = run_clinical_suite_gate(
                partial_cfg,
                base_dir=root,
                workspace_root=root,
                require_cross_mag=True,
                n_boot=100,
            )
            self.assertEqual(v_part["verdict"], VERDICT_REFINE)
            self.assertEqual(v_part["tracks_passed"], 1)
            self.assertIn("CROSS_MAG_COLOR", " ".join(v_part["blocking_reasons"]))

            # 4) Path traversal outside workspace_root must raise ValueError
            escape_cfg = {
                "tracks": {
                    "10X": {
                        "pred_npy": "../outside_escape.npy",
                        "real_npy": "r10.npy",
                    }
                }
            }
            with self.assertRaises(ValueError):
                run_clinical_suite_gate(escape_cfg, base_dir=root, workspace_root=root)

            # 5) --print-sample-manifest produces valid JSON covering all 4 tracks + CMCC-v3
            buf_tpl = io.StringIO()
            with contextlib.redirect_stdout(buf_tpl):
                rc_tpl = suite_gate_main(["--print-sample-manifest"])
            self.assertEqual(rc_tpl, 0)
            tpl = json.loads(buf_tpl.getvalue())
            self.assertEqual(set(tpl["tracks"].keys()), {"10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"})
            self.assertIn("cross_mag_continuity", tpl)

    def test_adversarial_probes_bug_sgr_01_to_04(self) -> None:
        im10 = _make_gi_mucosa_phantom(256, 256, mag="10X", seed=81)
        im4 = _make_gi_mucosa_phantom(256, 256, mag="4X", seed=82)

        # BUG-SGR-01: Vacuous-pass attack (no KID, no PRDC, no fp16_safe, no fps, no pred_4x, no CMCC) MUST FAIL CLOSED!
        vacuous_cfg = {
            "tracks": {
                "10X": {"mode": "unpaired", "pred_images": [im10], "real_images": [im10]},
                "4X": {"mode": "unpaired", "pred_images": [im4], "real_images": [im4]},
                "SR_25X": {"mode": "paired", "pred_images": [im10], "real_images": [im10]},
                "LIVE_VIEW_STUDENT": {"mode": "paired", "pred_images": [im10], "real_images": [im10]},
            }
        }
        v_vac = run_clinical_suite_gate(vacuous_cfg)
        self.assertEqual(v_vac["verdict"], VERDICT_REFINE)
        self.assertFalse(v_vac["unlock_clinical_studio"])
        self.assertEqual(v_vac["tracks_passed"], 0)
        blocks = " | ".join(v_vac["blocking_reasons"])
        self.assertIn("kid_phikon_v2", blocks)
        self.assertIn("cp_prdc_manifold", blocks)
        self.assertIn("squirrel_rsp_4x", blocks)
        self.assertIn("fp16_safe", blocks)
        self.assertIn("fps", blocks)
        self.assertIn("CROSS_MAG_COLOR", blocks)

        # Empty required_tracks MUST raise ValueError
        with self.assertRaises(ValueError):
            run_clinical_suite_gate(vacuous_cfg, required_tracks=[])

        # BUG-SGR-02A/B: Patient-clustered paired ΔKID + baseline order alignment guard
        rng = np.random.default_rng(101)
        centers = rng.normal(size=(4, 16)) * 0.4
        rf = np.vstack([centers[i] + rng.normal(scale=0.15, size=(10, 16)) for i in range(4)])
        gf = np.vstack([centers[i] + rng.normal(scale=0.15, size=(10, 16)) for i in range(4)])
        bf = np.vstack([centers[i] + 0.8 + rng.normal(scale=0.18, size=(10, 16)) for i in range(4)])
        pids = sum([[f"P{i}"] * 10 for i in range(4)], [])
        sids = [f"S_{k:03d}" for k in range(40)]
        perm = rng.permutation(40)

        # Permuted baseline patients without sample-ID re-indexing MUST raise ValueError
        with self.assertRaises(ValueError):
            evaluate_track_tournament_kid(
                pred_feats=gf,
                real_feats=rf,
                baseline_feats=bf[perm],
                pred_patients=pids,
                real_patients=pids,
                baseline_patients=[pids[int(i)] for i in perm],
                n_boot=100,
                seed=2026,
            )

        # Providing pred_sample_ids + baseline_sample_ids safely re-indexes bf[perm] to identical patient-cluster ΔKID!
        res_unperm = evaluate_track_tournament_kid(
            pred_feats=gf, real_feats=rf, baseline_feats=bf,
            pred_patients=pids, real_patients=pids, baseline_patients=pids, n_boot=120, seed=2026,
        )
        res_reidx = evaluate_track_tournament_kid(
            pred_feats=gf, real_feats=rf, baseline_feats=bf[perm],
            pred_patients=pids, real_patients=pids,
            pred_sample_ids=sids, baseline_sample_ids=[sids[int(i)] for i in perm],
            n_boot=120, seed=2026,
        )
        self.assertEqual(res_unperm["phikon_v2"]["paired_delta_vs_baseline"]["ci_method"], "patient_cluster_lopo_paired_t_ci")
        self.assertAlmostEqual(
            res_unperm["phikon_v2"]["paired_delta_vs_baseline"]["delta"],
            res_reidx["phikon_v2"]["paired_delta_vs_baseline"]["delta"],
            places=6,
        )
        self.assertTrue(res_reidx["phikon_v2"]["paired_delta_vs_baseline"]["significant_better"])

        # BUG-SGR-02C & BUG-SGR-03: Paired dir stem mismatch, symlink escape inside dir, and CLI containment
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ws = base / "workspace"
            outside = base / "outside"
            ws.mkdir(); outside.mkdir()

            secret_img = outside / "secret.png"
            Image.fromarray(im10).save(secret_img)

            # 2C: Mismatched stems in paired SR_25X dirs MUST raise ValueError even with max_images=2
            pd_sr, rd_sr = ws / "sr_pred", ws / "sr_real"
            pd_sr.mkdir(); rd_sr.mkdir()
            for stem in ("tile_001", "tile_002"):
                Image.fromarray(im10).save(pd_sr / f"{stem}.png")
            for stem in ("tile_000_extra", "tile_001", "tile_002"):
                Image.fromarray(im10).save(rd_sr / f"{stem}.png")
            with self.assertRaises(ValueError):
                run_clinical_suite_gate(
                    {"tracks": {"SR_25X": {"mode": "paired", "pred_dir": "sr_pred", "real_dir": "sr_real"}}},
                    base_dir=ws,
                    workspace_root=ws,
                    required_tracks=["SR_25X"],
                    require_cross_mag=False,
                    allow_partial_pillars=True,
                    max_images=2,
                )

            # 3A: Symlink inside allowed pred_dir pointing outside workspace MUST raise ValueError
            pd_sym, rd_sym = ws / "sym_pred", ws / "sym_real"
            pd_sym.mkdir(); rd_sym.mkdir()
            (pd_sym / "PAT_01.png").symlink_to(secret_img)
            Image.fromarray(im10).save(rd_sym / "PAT_01.png")
            with self.assertRaises(ValueError):
                run_clinical_suite_gate(
                    {"tracks": {"10X": {"mode": "unpaired", "pred_dir": "sym_pred", "real_dir": "sym_real"}}},
                    base_dir=ws,
                    workspace_root=ws,
                    required_tracks=["10X"],
                    require_cross_mag=False,
                    allow_partial_pillars=True,
                )

            # 3B: CLI --manifest or --out-json outside --workspace-root MUST raise ValueError
            ext_mf = outside / "ext_manifest.json"
            ext_mf.write_text(json.dumps({"tracks": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                suite_gate_main(["--manifest", str(ext_mf), "--workspace-root", str(ws)])
            ok_mf = ws / "ok_manifest.json"
            ok_mf.write_text(json.dumps({"tracks": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                suite_gate_main(
                    ["--manifest", str(ok_mf), "--out-json", str(outside / "leak.json"), "--workspace-root", str(ws)]
                )

        # BUG-SGR-04: 0%-glass dense stroma reports glass_de_4x=None (non-vacuous) + max_eval_side ROI cap works
        dense_pink = np.full((180, 180, 3), [0.68, 0.42, 0.56], dtype=np.float32)
        dense_4x = cv2.resize(dense_pink, (72, 72), interpolation=cv2.INTER_AREA)
        cm_dense = evaluate_cross_mag_color_continuity(
            calib_4x=dense_4x,
            calib_10x=dense_pink,
            max_samples=512,
            lm_iters=5,
            zoom_steps=4,
            max_eval_side=120,
        )
        self.assertIsNone(cm_dense["metrics"]["cmcc_4x_to_10x_glass_de00"])
        self.assertNotIn("cmcc_4x_to_10x_glass_de00", {c["metric"] for c in cm_dense["checks"]})


if __name__ == "__main__":
    unittest.main()
