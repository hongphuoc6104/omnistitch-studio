"""Unit & E2E tests for Zero-RCE Clinical Production Release Bundler."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.cross_mag_color import export_cmcc_webgl2_profile_json  # noqa: E402
from tools.vs_methods.he_cut.distill_realtime import MicroHEWebGPU, RepAttoHE  # noqa: E402
from tools.vs_methods.he_cut.downstream_parity import VERDICT_PASS, VERDICT_REFINE  # noqa: E402
from tools.vs_methods.he_cut.export_production_bundle import (  # noqa: E402
    RELEASE_MANIFEST_SCHEMA,
    build_extreme_optical_stress_batch,
    build_production_release_bundle,
    main as bundle_cli_main,
    stress_test_onnx_extreme_optical,
    stress_test_torch_model_extreme_optical,
    verify_production_bundle,
)
from tools.vs_methods.he_cut.networks import ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.sr_net import ConvNeXtLIIFSR25xGenerator  # noqa: E402


def _make_fake_ort_module(runner_fn):
    """Build a minimal in-memory ``onnxruntime`` mock module for deterministic ONNX stress tests."""
    fake_ort = types.ModuleType("onnxruntime")

    class _FakeInput:
        def __init__(self) -> None:
            self.name = "input"
            self.type = "tensor(float)"
            self.shape = ["batch", 3, 64, 64]

    class _FakeSession:
        def __init__(self, model_bytes: bytes, providers=None) -> None:
            self.model_bytes = model_bytes
            self.providers = providers

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _outputs, feed):
            x = feed["input"]
            return [runner_fn(x)]

    fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
    return fake_ort


class TestProductionReleaseBundle(unittest.TestCase):
    def test_full_4_track_production_bundle_cli_parity_below_1e7_and_self_verify(self) -> None:
        torch.manual_seed(42)
        g_10x = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        g_4x = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        g_sr = ConvNeXtLIIFSR25xGenerator(ngf=8, n_blocks=2, scale=2.5, use_base_head=True).eval()
        g_sr.attach_frozen_4x_base(ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval())
        student = MicroHEWebGPU(gate_mode="glu").eval()
        student_fused_ref = MicroHEWebGPU(gate_mode="glu").eval()
        student_fused_ref.load_state_dict(student.state_dict())
        student_fused_ref.deploy_fuse()

        with tempfile.TemporaryDirectory(prefix="test_prod_bundle_") as tmp:
            root = Path(tmp)
            p_10x = root / "champ_10x.pth"
            p_4x = root / "champ_4x.pth"
            p_sr = root / "champ_sr25x.pth"
            p_stu = root / "micro_webgpu.pth"
            p_onnx = root / "micro_webgpu.onnx"

            torch.save({"G_ema": g_10x.state_dict(), "it": 3000, "mag": "10X"}, str(p_10x))
            torch.save({"G_ema": g_4x.state_dict(), "it": 2500, "mag": "4X"}, str(p_4x))
            torch.save({"G_ema": g_sr.state_dict(), "it": 2000, "sr_arch": "convnext_liif", "scale": 2.5}, str(p_sr))
            torch.save(
                {"student_ema": student.state_dict(), "arch": "MicroHEWebGPU", "gate_mode": "glu", "is_fused": False},
                str(p_stu),
            )
            p_onnx.write_bytes(b"FAKE_ONNX_GRAPH_BYTES_V1")

            cmcc_p = root / "cmcc_profile.json"
            export_cmcc_webgl2_profile_json(np.zeros((18, 3), dtype=np.float64), out_path=cmcc_p)

            gate_p = root / "CLINICAL_GATE_VERDICT.json"
            gate_p.write_text(
                json.dumps(
                    {
                        "schema_version": "he_cut_master_clinical_gate_verdict_v1",
                        "verdict": VERDICT_PASS,
                        "unlock_clinical_studio": True,
                        "required_tracks": ["10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"],
                        "tracks_passed": 4,
                        "tracks_total": 4,
                        "blocking_reasons": [],
                        "blocking_checks": [],
                        "cross_mag_continuity": {"passed": True},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            bundle_dir = root / "release_bundle_v1"

            def _ort_runner(x_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    return student_fused_ref(torch.from_numpy(x_np)).float().numpy()

            with mock.patch.dict(sys.modules, {"onnxruntime": _make_fake_ort_module(_ort_runner)}):
                manifest = bundle_cli_main(
                    [
                        "--bundle-dir", str(bundle_dir),
                        "--ckpt-10x", str(p_10x),
                        "--ckpt-4x", str(p_4x),
                        "--ckpt-sr", str(p_sr),
                        "--ckpt-student", str(p_stu),
                        "--onnx-student", str(p_onnx),
                        "--cmcc-profile", str(cmcc_p),
                        "--clinical-gate-verdict", str(gate_p),
                        "--release-version", "2026.1.0",
                        "--workspace-root", str(root),
                        "--stress-side", "32",
                        "--require-onnxruntime",
                    ]
                )
                self.assertEqual(manifest["schema"], RELEASE_MANIFEST_SCHEMA)
                self.assertEqual(manifest["release_tier"], "PRODUCTION_CLINICAL_STUDIO")
                self.assertTrue(manifest["clinical_studio_deploy_allowed"])
                self.assertTrue(manifest["all_tracks_present"])
                self.assertEqual(set(manifest["tracks"].keys()), {"10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"})

                for tkey, tinfo in manifest["tracks"].items():
                    self.assertLess(tinfo["parity_max_abs_err"], 1e-7, msg=f"Parity failed for {tkey}")
                    self.assertEqual(tinfo["extreme_optical_stress"]["fp32_nonfinite_px"], 0)
                    self.assertTrue(tinfo["extreme_optical_stress"]["passed"])

                stu_info = manifest["tracks"]["LIVE_VIEW_STUDENT"]
                self.assertTrue(stu_info["extreme_optical_stress"]["fp16_checked"])
                self.assertEqual(stu_info["extreme_optical_stress"]["fp16_nonfinite_px"], 0)
                self.assertTrue(stu_info["onnx"]["extreme_optical_stress"]["onnxruntime_available"])
                self.assertEqual(stu_info["onnx"]["extreme_optical_stress"]["nonfinite_px"], 0)
                self.assertLess(stu_info["onnx"]["extreme_optical_stress"]["torch_onnx_max_abs_err"], 1e-5)

                # Standalone --verify-only CLI audit
                v_res = bundle_cli_main(
                    ["--bundle-dir", str(bundle_dir), "--verify-only", "--stress-side", "32", "--require-onnxruntime"]
                )
                self.assertTrue(v_res["verified"])
                self.assertEqual(v_res["verified_tracks"], ["10X", "4X", "LIVE_VIEW_STUDENT", "SR_25X"])

    def test_extreme_optical_stress_blocks_nan_on_od35_fold_and_i10_glare_torch_and_onnx(self) -> None:
        batch, names = build_extreme_optical_stress_batch(side=32)
        self.assertEqual(batch.shape, (4, 3, 32, 32))
        self.assertEqual(names[0], "od35_dark_fold_border")
        self.assertEqual(names[1], "mie_glare_i10")
        # Verify exact OD=3.5 transmittance (10^-3.5 -> in [-1, 1] is 2*10^-3.5 - 1) and I=1.0 (+1.0)
        self.assertAlmostEqual(float(batch[0, 0, 0, 0]), 2.0 * (10.0 ** -3.5) - 1.0, places=5)
        self.assertAlmostEqual(float(batch[1, 0, 0, 0]), 1.0, places=6)

        # Both BoundedGLU edge architectures MUST pass FP32 + FP16 extreme optical stress with 0 NaN/Inf
        torch.manual_seed(7)
        for edge_mod in (MicroHEWebGPU(gate_mode="glu").eval().deploy_fuse(), RepAttoHE(gate_mode="glu").eval().deploy_fuse()):
            rep = stress_test_torch_model_extreme_optical(edge_mod, side=32, check_fp16=True)
            self.assertEqual(rep["fp32_nonfinite_px"], 0)
            self.assertEqual(rep["fp16_nonfinite_px"], 0)
            self.assertTrue(rep["passed"])

        # Adversarial NaN-exploding model on OD=3.5 dark fold MUST fail closed
        class _ExplodingDarkFoldNet(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = x.clone()
                out[0, 0, 0, 0] = float("nan")
                return out

        with self.assertRaisesRegex(ValueError, "FP32 stress test FAILED"):
            stress_test_torch_model_extreme_optical(_ExplodingDarkFoldNet(), side=32, check_fp16=False)

        # Adversarial ONNX graph emitting NaN on OD=3.5 dark fold MUST fail closed
        with tempfile.TemporaryDirectory(prefix="test_onnx_stress_") as tmp:
            root = Path(tmp)
            op = root / "bad_student.onnx"
            op.write_bytes(b"BAD_ONNX_BYTES")

            def _nan_ort_runner(x_np: np.ndarray) -> np.ndarray:
                y = x_np.copy()
                y[0, 0, 0, 0] = np.nan
                return y

            with mock.patch.dict(sys.modules, {"onnxruntime": _make_fake_ort_module(_nan_ort_runner)}):
                with self.assertRaisesRegex(ValueError, "ONNX extreme optical stress test FAILED"):
                    stress_test_onnx_extreme_optical(op, allowed_root=root, side=32, require_onnxruntime=True)

            # Fallback when onnxruntime is unavailable still verifies SHA-256 and rejects tampered digest
            with mock.patch.dict(sys.modules, {}, clear=False):
                sys.modules.pop("onnxruntime", None)
                rep_no_ort = stress_test_onnx_extreme_optical(op, allowed_root=root, side=32, require_onnxruntime=False)
                self.assertTrue(rep_no_ort["passed"])
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    stress_test_onnx_extreme_optical(op, allowed_root=root, expected_sha256="0" * 64, side=32)

    def test_fail_closed_clinical_gate_staging_tier_tamper_symlink_and_pickle_rce_defense(self) -> None:
        torch.manual_seed(99)
        g_10x = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        g_4x = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        g_sr = ConvNeXtLIIFSR25xGenerator(ngf=8, n_blocks=2, scale=2.5, use_base_head=True).eval()
        stu = MicroHEWebGPU(gate_mode="glu").eval()

        with tempfile.TemporaryDirectory(prefix="test_prod_sec_") as tmp:
            root = Path(tmp)
            cmcc_p = root / "cmcc.json"
            export_cmcc_webgl2_profile_json(np.zeros((18, 3), dtype=np.float64), out_path=cmcc_p)
            gate_fail = root / "gate_fail.json"
            gate_fail.write_text(json.dumps({"verdict": VERDICT_REFINE, "blocking_checks": ["4X_KID"]}), encoding="utf-8")
            gate_pass = root / "gate_pass.json"
            gate_pass.write_text(
                json.dumps(
                    {
                        "schema_version": "he_cut_master_clinical_gate_verdict_v1",
                        "verdict": VERDICT_PASS,
                        "unlock_clinical_studio": True,
                        "required_tracks": ["10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"],
                        "tracks_passed": 4,
                        "tracks_total": 4,
                        "blocking_reasons": [],
                        "blocking_checks": [],
                        "cross_mag_continuity": {"passed": True},
                    }
                ),
                encoding="utf-8",
            )

            sources = {"10X": g_10x, "4X": g_4x, "SR_25X": g_sr, "LIVE_VIEW_STUDENT": stu}

            # 1) Fail-closed when CLINICAL_GATE_VERDICT != PASS_CLINICAL_STUDIO
            with self.assertRaisesRegex(ValueError, "Clinical Gate FAIL-CLOSED"):
                build_production_release_bundle(
                    root / "blocked_bundle",
                    track_sources=sources,
                    cmcc_profile_path=cmcc_p,
                    clinical_gate_verdict_path=gate_fail,
                    workspace_root=root,
                    stress_side=32,
                )

            # 2) Explicit staging bundle succeeds with STAGING_PRE_GATE, but production verifier STILL rejects it!
            staging_dir = root / "staging_bundle"
            st_manifest = build_production_release_bundle(
                staging_dir,
                track_sources=sources,
                cmcc_profile_path=cmcc_p,
                clinical_gate_verdict_path=gate_fail,
                workspace_root=root,
                allow_staging_bundle=True,
                stress_side=32,
            )
            self.assertEqual(st_manifest["release_tier"], "STAGING_PRE_GATE")
            self.assertFalse(st_manifest["clinical_studio_deploy_allowed"])
            with self.assertRaisesRegex(ValueError, "NOT approved"):
                verify_production_bundle(staging_dir, require_production_gate=True, stress_side=32)
            self.assertTrue(verify_production_bundle(staging_dir, require_production_gate=False, stress_side=32)["verified"])

            # 3) Zero-RCE defense: malicious pickle gadget blocked WITHOUT executing payload!
            rce_marker = root / "rce_pwned.txt"
            evil_pth = root / "evil_gadget.pth"

            class _EvilGadget:
                def __reduce__(self):
                    return (Path.write_text, (rce_marker, "PWNED"))

            torch.save({"G_ema": _EvilGadget()}, str(evil_pth))
            with self.assertRaisesRegex(ValueError, "Zero-RCE"):
                build_production_release_bundle(
                    root / "evil_bundle",
                    track_sources={**sources, "10X": evil_pth},
                    cmcc_profile_path=cmcc_p,
                    clinical_gate_verdict_path=gate_pass,
                    workspace_root=root,
                    stress_side=32,
                )
            self.assertFalse(rce_marker.exists(), msg="CRITICAL: Pickle RCE gadget executed!")

            # 4) Build valid production bundle, then verify tamper, symlink, and manifest traversal detection
            prod_dir = root / "prod_bundle"
            build_production_release_bundle(
                prod_dir,
                track_sources=sources,
                cmcc_profile_path=cmcc_p,
                clinical_gate_verdict_path=gate_pass,
                workspace_root=root,
                stress_side=32,
            )
            self.assertTrue(verify_production_bundle(prod_dir, require_production_gate=True, stress_side=32)["verified"])

            # Tamper 1 byte of bundled weight -> SHA-256 failure
            w_path = prod_dir / "weights" / "he_10x_champion.safe.pth"
            orig_bytes = w_path.read_bytes()
            w_path.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_production_bundle(prod_dir, require_production_gate=True, stress_side=32)
            w_path.write_bytes(orig_bytes)

            # Replace bundled weight with symlink -> O_NOFOLLOW / symlink rejection
            backup_w = prod_dir / "weights" / "backup.bin"
            backup_w.write_bytes(orig_bytes)
            w_path.unlink()
            w_path.symlink_to(backup_w)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                verify_production_bundle(prod_dir, require_production_gate=True, stress_side=32)
            w_path.unlink()
            w_path.write_bytes(orig_bytes)

            # Manifest path traversal tamper -> blocked
            m_path = prod_dir / "RELEASE_MANIFEST.json"
            m_doc = json.loads(m_path.read_text(encoding="utf-8"))
            m_doc["cmcc_v3"]["relpath"] = "../outside.json"
            m_path.write_text(json.dumps(m_doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Traversal"):
                verify_production_bundle(prod_dir, require_production_gate=True, stress_side=32)

    def test_nx10_fp16_parity_threshold_fused_sibling_and_require_onnxruntime(self) -> None:
        """NX10 [HIGH-02] & [MED-01/02]: FP16 parity=0.025, Zero-RCE *_fused.pth sibling preference, strict --require-onnxruntime."""
        import argparse
        from unittest import mock

        from tools.vs_methods.he_cut.distill_realtime import MicroHEWebGPU
        from tools.vs_methods.he_cut.export_production_bundle import (
            PARITY_MAX_ABS_ERR_FP16,
            _load_source_track_model,
            export_and_verify_safe_track,
            stress_test_onnx_extreme_optical,
        )

        # 1) NX10 [HIGH-02]: PARITY_MAX_ABS_ERR_FP16 calibrated to 0.025 (<= 3.2/255 on extreme optical edges)
        self.assertAlmostEqual(PARITY_MAX_ABS_ERR_FP16, 0.025, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stu = MicroHEWebGPU(gate_mode="glu").eval()
            stu.deploy_fuse()

            # 2) NX10 [MED-02]: Legacy-pickle student_best.pth auto-resolves sibling *_fused.pth via weights_only=True
            run_dir = root / "student_run"
            run_dir.mkdir()
            legacy_best = run_dir / "student_best.pth"
            fused_sib = run_dir / "micro_webgpu_10x_fused.pth"
            # argparse.Namespace triggers pickle rejection under weights_only=True
            torch.save(
                {
                    "student_ema": stu.state_dict(),
                    "args": argparse.Namespace(arch="MicroHEWebGPU", gate_mode="glu"),
                    "arch": "MicroHEWebGPU",
                    "gate_mode": "glu",
                    "is_fused": True,
                },
                str(legacy_best),
            )
            torch.save(
                {
                    "student_ema": stu.state_dict(),
                    "arch": "MicroHEWebGPU",
                    "gate_mode": "glu",
                    "is_fused": True,
                },
                str(fused_sib),
            )

            # Without allow_legacy_pickle_convert, student_best.pth resolves cleanly via Zero-RCE sibling *_fused.pth!
            loaded_mod, _, meta = _load_source_track_model(
                legacy_best,
                "LIVE_VIEW_STUDENT",
                workspace_root=root,
                allow_legacy_pickle_convert=False,
            )
            self.assertEqual(meta.get("resolved_from_fused_sibling"), "micro_webgpu_10x_fused.pth")
            self.assertEqual(meta.get("arch"), "MicroHEWebGPU")
            self.assertTrue(bool(getattr(loaded_mod, "is_fused", False)))

            # Export FP16 safe track passes cleanly under 0.025 ceiling
            entry = export_and_verify_safe_track(
                "LIVE_VIEW_STUDENT",
                legacy_best,
                root / "bundle_fp16",
                fp16=True,
                workspace_root=root,
                stress_side=32,
                allow_legacy_pickle_convert=False,
            )
            self.assertTrue(entry["parity_passed"])
            self.assertLessEqual(entry["parity_max_abs_err"], PARITY_MAX_ABS_ERR_FP16)

            # Replacing fused sibling with a symlink must NOT be trusted -> falls back to Zero-RCE rejection!
            real_target = root / "outside_fused.pth"
            real_target.write_bytes(fused_sib.read_bytes())
            fused_sib.unlink()
            fused_sib.symlink_to(real_target)
            with self.assertRaisesRegex(ValueError, "Zero-RCE"):
                _load_source_track_model(
                    legacy_best,
                    "LIVE_VIEW_STUDENT",
                    workspace_root=root,
                    allow_legacy_pickle_convert=False,
                )

            # 3) NX10 [MED-01]: require_onnxruntime=True fails closed when onnxruntime is unavailable
            fake_onnx = root / "student.onnx"
            fake_onnx.write_bytes(b"MOCK_ONNX_BYTES_FOR_ORT_CHECK")
            with mock.patch.dict(sys.modules, {"onnxruntime": None}), mock.patch(
                "importlib.util.find_spec", return_value=None
            ):
                # Default require_onnxruntime=False records onnxruntime_available=False
                res_opt = stress_test_onnx_extreme_optical(fake_onnx, allowed_root=root, require_onnxruntime=False)
                self.assertFalse(res_opt["onnxruntime_available"])
                self.assertTrue(res_opt["passed"])
                # Strict require_onnxruntime=True MUST fail closed!
                with self.assertRaisesRegex(RuntimeError, "onnxruntime is required"):
                    stress_test_onnx_extreme_optical(fake_onnx, allowed_root=root, require_onnxruntime=True)


if __name__ == "__main__":
    unittest.main()
