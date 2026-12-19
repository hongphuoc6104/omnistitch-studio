"""Tests for 13-stage divergence profiler, Algorithm 1 blending, SWA-BN, and archive parity."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from unpaired_virtual_he.blending import (
    BLEND_PRESETS,
    blend_stage_selective,
    build_generator_from_state_dict,
    load_safe_state_dict,
    profile_13_stage_divergence,
    recalibrate_batchnorm_stats,
    save_safe_state_dict,
)
from unpaired_virtual_he.models import ResnetGenerator

torch.set_num_threads(4)

ARCHIVE_ROOT = Path.home() / "Desktop" / "CTU_P" / "weights_archive" / "paper_nckh_unpaired_he"


class TestStageBlending(unittest.TestCase):
    def test_01_stage_profiler_and_algorithm1_blending_synthetic(self) -> None:
        torch.manual_seed(2026)
        g_struct = ResnetGenerator(ngf=16, n_blocks=9, antialias=True)
        sd_a = {k: v.detach().clone() for k, v in g_struct.state_dict().items()}
        sd_b = {}
        for k, v in sd_a.items():
            if k.endswith("num_batches_tracked"):
                sd_b[k] = v + 50
            elif k.endswith(".filt"):
                sd_b[k] = v.clone()
            elif k.endswith("running_var"):
                sd_b[k] = (v * 1.15).clamp(min=1e-4)
            elif "model.21." in k:  # amplify up1 drift
                sd_b[k] = v + 0.12 * torch.randn_like(v)
            else:
                sd_b[k] = v + 0.02 * torch.randn_like(v)

        div = profile_13_stage_divergence(sd_a, sd_b)
        self.assertEqual(len(div["stages"]), 13)
        self.assertEqual(div["peak_drift_stage"], "up1")
        self.assertGreater(div["total_angle_deg"], 0.0)

        blended, summary = blend_stage_selective(sd_a, sd_b, "4x_deployed")
        self.assertAlmostEqual(summary["frozen_pct"] + summary["mixed_pct"], 100.0, places=2)
        # Verify enc and up1 are strictly frozen from G_struct
        self.assertTrue(torch.equal(blended["model.1.weight"], sd_a["model.1.weight"]))
        self.assertTrue(torch.equal(blended["model.21.conv.1.weight"], sd_a["model.21.conv.1.weight"]))
        # Verify head uses alpha = 1.50 extrapolation cleanly
        expected_head = (1.0 - 1.50) * sd_a["model.24.weight"].float() + 1.50 * sd_b["model.24.weight"].float()
        self.assertTrue(torch.allclose(blended["model.24.weight"], expected_head, atol=1e-6))
        # Verify BlurPool buffer untouched & BN variance strictly positive
        self.assertTrue(torch.equal(blended["model.4.filt"], sd_a["model.4.filt"]))
        for k, v in blended.items():
            if k.endswith("running_var"):
                self.assertGreaterEqual(float(v.min().item()), 1e-5)

        gen = build_generator_from_state_dict(blended)
        with torch.no_grad():
            out = gen(torch.zeros(1, 3, 32, 32))
        self.assertEqual(tuple(out.shape), (1, 3, 32, 32))
        self.assertTrue(torch.isfinite(out).all().item())

    def test_02_safe_checkpoint_roundtrip_and_swa_bn_recalibration(self) -> None:
        torch.manual_seed(7)
        gen = ResnetGenerator(ngf=16, n_blocks=4, antialias=True)
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "model.safe.pth"
            sha = save_safe_state_dict(gen.state_dict(), out_p)
            self.assertEqual(len(sha), 64)
            reloaded = load_safe_state_dict(out_p, allow_legacy_pickle=False)
            self.assertEqual(set(reloaded.keys()), set(gen.state_dict().keys()))

        rng = np.random.default_rng(42)
        tiles = [rng.integers(40, 220, size=(32, 32, 3), dtype=np.uint8) for _ in range(5)]
        before_mean = gen.model[2].running_mean.detach().clone()
        stats = recalibrate_batchnorm_stats(gen, tiles, batch_size=2)
        self.assertGreater(stats["num_bn_layers"], 0)
        self.assertEqual(stats["num_samples"], 5)
        self.assertFalse(torch.allclose(before_mean, gen.model[2].running_mean))

    def test_03_live_weights_archive_table2_and_blend_parity(self) -> None:
        p10_s = ARCHIVE_ROOT / "10x" / "10x_g_struct_parent.pth"
        p10_a = ARCHIVE_ROOT / "10x" / "10x_g_adv_child.pth"
        p10_u18 = ARCHIVE_ROOT / "10x" / "10x_blended_u18_deployed.safe.pth"
        p4_s = ARCHIVE_ROOT / "4x" / "4x_g_struct_parent.pth"
        p4_a = ARCHIVE_ROOT / "4x" / "4x_g_adv_child.pth"
        p4_v56 = ARCHIVE_ROOT / "4x" / "4x_blended_tail_v56_deployed.safe.pth"

        if not all(p.is_file() for p in (p10_s, p10_a, p10_u18, p4_s, p4_a, p4_v56)):
            # Still assert preset invariants if archive is absent on a remote CI machine
            self.assertEqual(BLEND_PRESETS["4x_deployed"]["up1"], 0.0)
            self.assertEqual(BLEND_PRESETS["4x_deployed"]["head"], 1.50)
            return

        sd10_s = load_safe_state_dict(p10_s)
        sd10_a = load_safe_state_dict(p10_a)
        div10 = profile_13_stage_divergence(sd10_s, sd10_a)
        self.assertEqual(div10["total_params"], 11_383_427)
        self.assertAlmostEqual(div10["total_cosine"], 0.998614, delta=1e-4)
        self.assertAlmostEqual(div10["total_angle_deg"], 3.02, delta=0.05)
        self.assertAlmostEqual(div10["total_rel_drift_pct"], 5.28, delta=0.05)

        sd10_u18_ref = load_safe_state_dict(p10_u18)
        sd10_u18_calc, _ = blend_stage_selective(sd10_s, sd10_a, "10x_deployed")
        max_diff_10 = max(
            float((sd10_u18_calc[k].float() - sd10_u18_ref[k].float()).abs().max().item())
            for k in sd10_u18_ref
            if sd10_u18_ref[k].is_floating_point()
        )
        self.assertLessEqual(max_diff_10, 1e-5)

        sd4_s = load_safe_state_dict(p4_s)
        sd4_a = load_safe_state_dict(p4_a)
        div4 = profile_13_stage_divergence(sd4_s, sd4_a)
        self.assertEqual(div4["total_params"], 11_383_427)
        self.assertAlmostEqual(div4["total_cosine"], 0.997575, delta=1e-4)
        self.assertAlmostEqual(div4["total_angle_deg"], 3.99, delta=0.05)
        self.assertEqual(div4["peak_drift_stage"], "up1")
        self.assertAlmostEqual(div4["peak_drift_pct"], 9.03, delta=0.05)
        self.assertAlmostEqual(div4["peak_angle_deg"], 5.18, delta=0.05)

        sd4_v56_ref = load_safe_state_dict(p4_v56)
        sd4_v56_calc, summary4 = blend_stage_selective(sd4_s, sd4_a, "4x_deployed")
        self.assertAlmostEqual(summary4["frozen_pct"], 88.90, delta=0.05)
        self.assertAlmostEqual(summary4["mixed_pct"], 11.10, delta=0.05)
        max_diff_4 = max(
            float((sd4_v56_calc[k].float() - sd4_v56_ref[k].float()).abs().max().item())
            for k in sd4_v56_ref
            if sd4_v56_ref[k].is_floating_point()
        )
        self.assertLessEqual(max_diff_4, 1e-5)


if __name__ == "__main__":
    unittest.main()
