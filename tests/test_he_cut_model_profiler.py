"""Unit & Zero-RCE security tests for CLAIM-2024 model_profiler and safe weight delivery."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
import warnings

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.distill_realtime import MicroHEWebGPU, RepAttoHE  # noqa: E402
from tools.vs_methods.he_cut.model_profiler import (  # noqa: E402
    SAFE_WEIGHTS_SCHEMA,
    benchmark_inference_latency,
    build_standard_fleet_models,
    count_model_parameters,
    default_manifest_path,
    export_safe_state_dict,
    format_fleet_markdown_table,
    load_safe_model,
    load_safe_state_dict,
    main as profiler_main,
    measure_macs_at_shape,
    profile_fleet,
    profile_model_compute,
    verify_safe_weights_manifest,
)
from tools.vs_methods.he_cut.networks import ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.sr_net import build_sr_generator  # noqa: E402

_RCE_SENTINEL = False


def _trigger_rce_sentinel() -> dict:
    global _RCE_SENTINEL
    _RCE_SENTINEL = True
    return {}


class _MaliciousPickleGadget:
    """Simulates a classic pickle RCE exploit gadget attempting arbitrary callable execution."""

    def __reduce__(self):
        return (_trigger_rce_sentinel, ())


class TestModelProfilerAndZeroRCEWeights(unittest.TestCase):
    def test_exact_mac_arithmetic_spatial_linearity_and_deploy_fuse_params(self) -> None:
        # 1) Exact hand-verified MACs on standard + depthwise Conv2d
        class _ToyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.c1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
                self.dw = nn.Conv2d(8, 8, kernel_size=5, padding=2, groups=8, bias=True)
                self.pw = nn.Conv2d(8, 3, kernel_size=1, bias=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.pw(self.dw(self.c1(x)))

        toy = _ToyNet().eval()
        h, w = 16, 20
        expected_macs = h * w * (8 * 3 * 9 + 8 * 1 * 25 + 3 * 8 * 1)
        got = measure_macs_at_shape(toy, (h, w), device="cpu")
        self.assertEqual(got["total_macs"], expected_macs)
        self.assertEqual(got["fixed_filter_macs"], 0)
        self.assertAlmostEqual(got["gflops"], 2.0 * expected_macs / 1e9, places=6)

        # 2) Exact 4.000x spatial linearity on fully convolutional MicroHEWebGPU & ResnetGenerator
        for net in (MicroHEWebGPU().eval(), ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()):
            m32 = measure_macs_at_shape(net, (32, 32), device="cpu")
            m64 = measure_macs_at_shape(net, (64, 64), device="cpu")
            self.assertEqual(m64["total_macs"], 4 * m32["total_macs"])
            self.assertAlmostEqual(m64["macs_per_input_px"], m32["macs_per_input_px"], places=4)

        # 3) Exact deployed_params after deploy_fuse() for RepAttoHE (~619K) & MicroHEWebGPU (~168K)
        p_rep = count_model_parameters(RepAttoHE().eval())
        p_mic = count_model_parameters(MicroHEWebGPU().eval())
        self.assertLess(p_rep["deployed_params"], p_rep["total_params"])
        self.assertLess(p_mic["deployed_params"], p_mic["total_params"])
        self.assertGreater(p_rep["deployed_params"], 550_000)
        self.assertLess(p_rep["deployed_params"], 680_000)
        self.assertGreater(p_mic["deployed_params"], 140_000)
        self.assertLess(p_mic["deployed_params"], 190_000)

    def test_full_six_architecture_fleet_profile_latency_and_markdown_table(self) -> None:
        # Lightweight ngf=16 fleet for fast CPU profiling covering ALL 6 model families
        fleet = build_standard_fleet_models(include_two_stage_base=True, ngf=16, sr_n_blocks=2)
        self.assertEqual(len(fleet), 6)

        profiles = profile_fleet(
            models=fleet,
            ref_hw=(32, 32),
            device="cpu",
            measure_latency=False,
        )
        self.assertEqual(len(profiles), 6)
        by_name = {p["name"]: p for p in profiles}

        # Verify Two-Stage ConvNeXt-LIIF & RRDB properly separate trainable vs frozen_4x_base params
        for sr_name in ("ConvNeXt-LIIF-2.5x (Two-Stage)", "RRDB-2.5x (Two-Stage)"):
            rec = by_name[sr_name]
            self.assertTrue(rec["has_frozen_4x_base"])
            self.assertGreater(rec["trainable_params"], 0)
            self.assertGreater(rec["frozen_params"], 0)
            self.assertEqual(rec["total_params"], rec["trainable_params"] + rec["frozen_params"])
            self.assertAlmostEqual(rec["scale"], 2.5, places=3)
            self.assertGreater(rec["gmacs_384x384"], 0.0)
            self.assertGreater(rec["tflops_4k_3840x2160"], 0.0)
            self.assertGreater(rec["tflops_51_84mp_sr"], rec["tflops_4k_3840x2160"])

        # MicroHEWebGPU must be dramatically lighter than ResNetGenerator in GMACs and FP16 size
        self.assertLess(by_name["MicroHEWebGPU (Browser)"]["fp16_weight_kb"], 360.0)
        self.assertGreater(
            by_name["RepAttoHE (Edge)"]["gmacs_384x384"],
            by_name["MicroHEWebGPU (Browser)"]["gmacs_384x384"],
        )

        # Latency benchmark check on MicroHEWebGPU (both FP32 and FP16)
        lat_32 = benchmark_inference_latency(MicroHEWebGPU().eval(), input_hw=(64, 64), device="cpu", warmup=1, runs=2)
        lat_16 = benchmark_inference_latency(
            MicroHEWebGPU().eval(), input_hw=(64, 64), device="cpu", warmup=1, runs=2, fp16=True
        )
        self.assertGreater(lat_32["median_ms"], 0.0)
        self.assertGreater(lat_32["fps"], 0.0)
        self.assertEqual(lat_16["dtype"], "fp16")
        self.assertGreater(lat_16["median_ms"], 0.0)

        # Markdown table formatting check (CLAIM-2024 columns present)
        md = format_fleet_markdown_table(profiles)
        self.assertIn("GMACs @ 384×384", md)
        self.assertIn("TFLOPs @ 4K (3840×2160)", md)
        self.assertIn("TFLOPs @ 51.84 MP (9600×5400)", md)
        self.assertEqual(len(md.splitlines()), 8)  # 2 header rows + 6 architectures

    def test_zero_rce_safe_weights_export_load_all_archs_legacy_strip_and_fp16(self) -> None:
        torch.manual_seed(17)
        x_in = torch.randn(1, 3, 32, 32).clamp(-1.0, 1.0)

        base_4x = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()
        cnx_sr = build_sr_generator("convnext_liif_25x", ngf=16, n_blocks=2, scale=2.5, use_base_head=True).eval()
        cnx_sr.attach_frozen_4x_base(copy.deepcopy(base_4x))
        rrdb_sr = build_sr_generator("rrdb_25x", ngf=16, n_blocks=2, scale=2.5, use_base_head=True).eval()
        rps_sr = build_sr_generator("resnet_ps", ngf=16, n_blocks=2, antialias=True, scale=2.5, use_base_head=True).eval()
        repatto = RepAttoHE().eval()
        micro = MicroHEWebGPU().eval()

        with tempfile.TemporaryDirectory(prefix="test_safe_weights_") as tmp:
            root = Path(tmp)

            # 1) Live module export -> strict weights_only=True reload -> bit-exact output
            cases = [
                ("resnet_4x", base_4x, False, False),
                ("convnext_liif_25x", cnx_sr, False, False),
                ("rrdb_25x", rrdb_sr, False, False),
                ("resnet_ps", rps_sr, False, False),
                ("repatto_fused", repatto, True, False),
                ("micro_fused_fp16", micro, True, True),
            ]
            for tag, net, do_fuse, do_fp16 in cases:
                wpath = root / f"{tag}.safe.pth"
                manifest = export_safe_state_dict(
                    net,
                    wpath,
                    metadata={"mag": "10X", "tag": tag},
                    deploy_fuse_if_supported=do_fuse,
                    fp16=do_fp16,
                )
                self.assertEqual(manifest["schema"], SAFE_WEIGHTS_SCHEMA)
                self.assertEqual(len(manifest["sha256"]), 64)
                self.assertTrue(default_manifest_path(wpath).is_file())

                reloaded, loaded_m = load_safe_model(wpath, device="cpu")
                self.assertEqual(loaded_m["sha256"], manifest["sha256"])

                with torch.no_grad():
                    y_ref = net(x_in)
                    y_got = reloaded(x_in.half()).float() if do_fp16 else reloaded(x_in)
                tol = 5e-3 if do_fp16 else 1e-5
                self.assertLess(
                    float((y_ref - y_got).abs().max().item()),
                    tol,
                    msg=f"Safe reload mismatch for {tag}",
                )

            # 2) Legacy checkpoint containing argparse.Namespace + numpy RNG state converts cleanly to Zero-RCE!
            legacy_pth = root / "legacy_ckpt.pth"
            torch.save(
                {
                    "it": 4000,
                    "arch": "resnet_he_cut",
                    "G_ema": base_4x.state_dict(),
                    "args": argparse.Namespace(ngf=16, n_blocks=2, antialias=1),
                    "rng_numpy": np.random.get_state(),
                },
                legacy_pth,
            )
            safe_converted = root / "converted.safe.pth"
            # Also exercises CLI --convert-ckpt path with explicit --allow-legacy-pickle opt-in (BUG-PROF-02)
            with self.assertRaises(Exception):
                profiler_main(["--convert-ckpt", str(legacy_pth), "--safe-out", str(safe_converted)])
            profiler_main(
                ["--convert-ckpt", str(legacy_pth), "--safe-out", str(safe_converted), "--allow-legacy-pickle"]
            )
            sd_conv, m_conv = load_safe_state_dict(
                safe_converted, device="cpu", require_manifest=True, allowed_root=root
            )
            self.assertEqual(m_conv["num_tensors"], len(base_4x.state_dict()))
            self.assertTrue(all(type(v) is torch.Tensor for v in sd_conv.values()))

            # Check profile_model_compute reports ckpt_file_mb when ckpt_path is provided
            prof = profile_model_compute(base_4x, name="base_4x", ref_hw=(32, 32), ckpt_path=safe_converted)
            self.assertGreater(prof["ckpt_file_mb"], 0.0)

    def test_zero_rce_blocks_malicious_pickle_gadget_tamper_and_nan_tensors(self) -> None:
        global _RCE_SENTINEL
        _RCE_SENTINEL = False

        with tempfile.TemporaryDirectory(prefix="test_rce_block_") as tmp:
            root = Path(tmp)

            # 1) RED->GREEN Zero-RCE test: malicious pickle payload MUST be blocked without executing __reduce__!
            evil_pth = root / "evil_rce.pth"
            with open(evil_pth, "wb") as f:
                pickle.dump({"G_ema": _MaliciousPickleGadget()}, f)

            with self.assertRaises(Exception):
                load_safe_state_dict(evil_pth, device="cpu", require_manifest=False)
            self.assertFalse(_RCE_SENTINEL, msg="CRITICAL: pickle RCE payload executed during load_safe_state_dict!")

            # 2) Single-bit file tamper MUST fail SHA-256 verification BEFORE torch.load!
            net = MicroHEWebGPU().eval()
            safe_pth = root / "micro.safe.pth"
            manifest = export_safe_state_dict(net, safe_pth, deploy_fuse_if_supported=True)
            # Confirm clean verification passes first
            v_ok = verify_safe_weights_manifest(safe_pth, expected_sha256=manifest["sha256"])
            self.assertEqual(v_ok["sha256"], manifest["sha256"])

            raw_bytes = bytearray(safe_pth.read_bytes())
            raw_bytes[len(raw_bytes) // 2] ^= 0xFF
            safe_pth.write_bytes(bytes(raw_bytes))

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_safe_weights_manifest(safe_pth)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_safe_state_dict(safe_pth, device="cpu", require_manifest=True)

            # 3) Non-finite tensor and non-primitive metadata are deterministically rejected
            bad_sd = {"w": torch.tensor([1.0, float("nan")])}
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                export_safe_state_dict(bad_sd, root / "nan.safe.pth")
            with self.assertRaisesRegex(TypeError, "Unsupported non-primitive"):
                export_safe_state_dict(
                    {"w": torch.ones(2)},
                    root / "bad_meta.safe.pth",
                    metadata={"ns": argparse.Namespace(a=1)},
                )

            # 4) BUG-PROF-02: default export_safe_state_dict on malicious pickle MUST NOT execute RCE!
            with self.assertRaises(Exception):
                export_safe_state_dict(evil_pth, root / "should_not_exist.safe.pth")
            self.assertFalse(_RCE_SENTINEL, msg="CRITICAL: default export_safe_state_dict executed pickle RCE!")

            # 5) BUG-PROF-01: Symlink escape & allowed_root containment & max_bytes cap
            outside_dir = root / "outside"
            inside_dir = root / "inside"
            outside_dir.mkdir()
            inside_dir.mkdir()
            ext_pth = outside_dir / "ext.safe.pth"
            export_safe_state_dict(net, ext_pth, deploy_fuse_if_supported=True)
            sym_pth = inside_dir / "link.safe.pth"
            sym_pth.symlink_to(ext_pth)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                load_safe_state_dict(sym_pth, device="cpu", require_manifest=False)
            with self.assertRaisesRegex(ValueError, "escapes allowed_root"):
                load_safe_state_dict(ext_pth, device="cpu", require_manifest=True, allowed_root=inside_dir)
            with self.assertRaisesRegex(ValueError, "max_bytes"):
                load_safe_state_dict(ext_pth, device="cpu", require_manifest=True, max_bytes=128)

            # 6) BUG-PROF-03: Spoofed manifest filename/num_tensors/num_params + complex/Parameter/sparse rejection
            good_pth = inside_dir / "good.safe.pth"
            good_m = export_safe_state_dict(net, good_pth, deploy_fuse_if_supported=True)
            mp = default_manifest_path(good_pth)
            for bad_patch in (
                {"filename": "../../etc/passwd"},
                {"num_params": 999999999},
                {"num_tensors": None},
            ):
                mut = dict(good_m)
                if bad_patch.get("num_tensors") is None and "num_tensors" in bad_patch:
                    mut.pop("num_tensors", None)
                else:
                    mut.update(bad_patch)
                mp.write_text(json.dumps(mut), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_safe_state_dict(good_pth, device="cpu", require_manifest=True)

            # Complex NaN, nn.Parameter subclass, and sparse COO tensor rejected cleanly with TypeError
            for bad_name, bad_payload in (
                ("complex_nan.pth", {"z": torch.tensor([complex(float("nan"), 0.0)], dtype=torch.complex64)}),
                ("param_sub.pth", {"p": nn.Parameter(torch.ones(4))}),
                ("sparse_coo.pth", {"s": torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2), check_invariants=True)}),
            ):
                bp = inside_dir / bad_name
                torch.save(bad_payload, str(bp))
                with warnings.catch_warnings():
                    if bad_name == "sparse_coo.pth":
                        warnings.simplefilter("ignore", UserWarning)
                    with self.assertRaises(TypeError):
                        load_safe_state_dict(bp, device="cpu", require_manifest=False)

            # BUG-PROF-04: Zero leftover .tmp files after export
            self.assertEqual(list(inside_dir.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
