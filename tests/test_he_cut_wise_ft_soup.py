"""Unit & E2E tests for WiSE-FT, Layer-Selective Weight Soup & SWA-BN Recalibration."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.infer import load_generator  # noqa: E402
from tools.vs_methods.he_cut.networks import ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.wise_ft_soup import (  # noqa: E402
    build_resnet_from_state_dict,
    classify_resnet_generator_stage,
    compute_basin_connectivity_stats,
    infer_tiles_u8,
    interpolate_state_dicts_wise_ft,
    main as wise_ft_main,
    recalibrate_batchnorm_stats,
    render_comparison_panel,
    save_wise_ft_checkpoint,
    score_virtual_he_tiles_forensic,
)


def _make_tiny_tiles(n: int = 6, side: int = 64, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    tiles: list[np.ndarray] = []
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
    for k in range(n):
        img = np.full((side, side, 3), [178, 175, 180], dtype=np.float32)
        mask = ((yy - side * 0.5) ** 2 + (xx - side * 0.5) ** 2) < (side * 0.32) ** 2
        wave = 15.0 * np.sin((xx + k * 3) * 0.25) * np.cos((yy - k * 2) * 0.25)
        img[mask, 0] = 135.0 + wave[mask]
        img[mask, 1] = 85.0 + wave[mask]
        img[mask, 2] = 155.0 + wave[mask]
        img += rng.normal(0.0, 2.0, size=(side, side, 3)).astype(np.float32)
        tiles.append(np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8))
    return tiles


class TestWiSEFTSoup(unittest.TestCase):
    def test_stage_classifier_basin_connectivity_and_interpolation_invariants(self) -> None:
        self.assertEqual(classify_resnet_generator_stage("model.1.weight"), "encoder")
        self.assertEqual(classify_resnet_generator_stage("model.10.running_mean"), "encoder")
        self.assertEqual(classify_resnet_generator_stage("model.12.body.1.weight"), "res_early")
        self.assertEqual(classify_resnet_generator_stage("model.15.body.5.weight"), "res_early")
        self.assertEqual(classify_resnet_generator_stage("model.16.body.1.weight"), "res_late")
        self.assertEqual(classify_resnet_generator_stage("model.20.body.6.bias"), "res_late")
        self.assertEqual(classify_resnet_generator_stage("model.21.conv.1.weight"), "decoder")
        self.assertEqual(classify_resnet_generator_stage("model.22.conv.2.running_var"), "decoder")
        self.assertEqual(classify_resnet_generator_stage("model.24.weight"), "head")

        torch.manual_seed(11)
        g0 = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        sd0 = {k: v.detach().clone() for k, v in g0.state_dict().items()}
        sd_a = {k: v.detach().clone() for k, v in sd0.items()}
        sd_b = {k: v.detach().clone() for k, v in sd0.items()}
        for k, v in sd0.items():
            if v.is_floating_point() and not k.endswith(".filt"):
                shared = 0.02 * torch.randn_like(v)
                sd_a[k] = v + shared + 0.01 * torch.randn_like(v)
                sd_b[k] = v + shared + 0.01 * torch.randn_like(v)
                if k.endswith("running_var"):
                    sd_a[k] = sd_a[k].abs().clamp(min=0.1)
                    sd_b[k] = sd_b[k].abs().clamp(min=0.1)
        sd_a["model.2.num_batches_tracked"] = torch.tensor(100, dtype=torch.long)
        sd_b["model.2.num_batches_tracked"] = torch.tensor(250, dtype=torch.long)

        stats = compute_basin_connectivity_stats(sd_a, sd_b, sd_base=sd0)
        self.assertGreater(stats["weight_cosine"], 0.90)
        self.assertGreater(stats["delta_cosine"], 0.50)
        self.assertEqual(set(stats["stages"].keys()), {"encoder", "res_early", "res_late", "decoder", "head"})

        # Uniform boundary identities
        sd_u0 = interpolate_state_dicts_wise_ft(sd_a, sd_b, alpha=0.0)
        sd_u1 = interpolate_state_dicts_wise_ft(sd_a, sd_b, alpha=1.0)
        self.assertTrue(torch.allclose(sd_u0["model.1.weight"], sd_a["model.1.weight"]))
        self.assertTrue(torch.allclose(sd_u1["model.24.weight"], sd_b["model.24.weight"]))
        self.assertEqual(int(sd_u0["model.2.num_batches_tracked"].item()), 250)
        self.assertTrue(torch.equal(sd_u1["model.4.filt"], sd_a["model.4.filt"]))

        # Layer-selective alpha applies distinct per-stage weights
        sd_ls = interpolate_state_dicts_wise_ft(
            sd_a,
            sd_b,
            alpha={"encoder": 0.1, "res_early": 0.2, "res_late": 0.6, "decoder": 0.9, "head": 1.0},
        )
        expected_enc = 0.9 * sd_a["model.1.weight"] + 0.1 * sd_b["model.1.weight"]
        self.assertTrue(torch.allclose(sd_ls["model.1.weight"], expected_enc, atol=1e-6))
        self.assertTrue(torch.allclose(sd_ls["model.24.weight"], sd_b["model.24.weight"], atol=1e-6))

        # Task-vector extrapolation clamps running_var strictly positive
        sd_tv = interpolate_state_dicts_wise_ft(
            sd_a,
            sd_b,
            sd_base=sd0,
            task_weights={"default": (1.5, -5.0)},
        )
        for k, v in sd_tv.items():
            if k.endswith("running_var"):
                self.assertGreaterEqual(float(v.min().item()), 1e-5)

        with self.assertRaisesRegex(ValueError, "sd_base is required"):
            interpolate_state_dicts_wise_ft(sd_a, sd_b, task_weights={"default": (0.5, 0.5)})

    def test_swa_bn_recalibration_exact_cma_and_momentum_restoration(self) -> None:
        torch.manual_seed(17)
        g = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        # Corrupt all 23 BatchNorm2d running stats deliberately
        bn_layers = [m for m in g.modules() if isinstance(m, nn.BatchNorm2d)]
        self.assertEqual(len(bn_layers), 23)
        for bn in bn_layers:
            assert bn.running_mean is not None and bn.running_var is not None
            bn.running_mean.fill_(42.0)
            bn.running_var.fill_(99.0)
            bn.momentum = 0.05

        tiles = _make_tiny_tiles(n=6, side=64, seed=19)
        info = recalibrate_batchnorm_stats(g, tiles, batch_size=2, use_d4_augment=False)
        self.assertEqual(info["num_bn_layers"], 23)
        self.assertEqual(info["num_samples"], 6)
        self.assertGreater(info["mean_abs_mean_shift"], 10.0)
        self.assertFalse(g.training)

        for bn in bn_layers:
            self.assertAlmostEqual(float(bn.momentum or 0.0), 0.05, places=6)
            assert bn.running_mean is not None and bn.running_var is not None
            self.assertTrue(torch.isfinite(bn.running_mean).all())
            self.assertTrue(torch.isfinite(bn.running_var).all())
            self.assertGreater(float(bn.running_var.min().item()), 0.0)
            self.assertLess(float(bn.running_mean.abs().max().item()), 15.0)

        preds = infer_tiles_u8(g, tiles[:2], batch_size=2)
        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0].shape, (64, 64, 3))
        self.assertEqual(preds[0].dtype, np.uint8)

    def test_end_to_end_cli_checkpoint_export_load_generator_and_forensic_scorer(self) -> None:
        torch.manual_seed(23)
        g0 = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        ga = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        gb = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        ga.load_state_dict(g0.state_dict())
        gb.load_state_dict(g0.state_dict())
        with torch.no_grad():
            for p in ga.parameters():
                p.add_(0.01 * torch.randn_like(p))
            for p in gb.parameters():
                p.add_(0.01 * torch.randn_like(p))

        tiles = _make_tiny_tiles(n=10, side=64, seed=29)
        with tempfile.TemporaryDirectory(prefix="test_wiseft_cli_") as tmp:
            root = Path(tmp)
            bank_dir = root / "bank_4x"
            bank_dir.mkdir()
            np.save(str(bank_dir / "train_tho.npy"), np.stack(tiles, axis=0))

            p0 = save_wise_ft_checkpoint(g0, root / "base.pth", it=15000)
            pa = save_wise_ft_checkpoint(ga, root / "v3.pth", it=2500)
            pb = save_wise_ft_checkpoint(gb, root / "v51.pth", it=2000)
            out_dir = root / "wiseft_out"

            res = wise_ft_main(
                [
                    "--ckpt-a", str(pa),
                    "--ckpt-b", str(pb),
                    "--ckpt-base", str(p0),
                    "--bank-dir", str(bank_dir),
                    "--recal-bn-samples", "8",
                    "--bn-batch-size", "4",
                    "--target-it", "2500",
                    "--device", "cpu",
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(res["recal_bn_samples"], 8)
            self.assertEqual(len(res["candidates"]), 4)
            self.assertTrue((out_dir / "wiseft_manifest.json").is_file())

            # Verify every exported checkpoint loads cleanly via tournament's load_generator!
            loaded_preds = []
            for name, info in res["candidates"].items():
                ckpt_p = Path(info["path"])
                self.assertTrue(ckpt_p.is_file())
                raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
                self.assertEqual(raw["it"], 2500)
                self.assertIn("wise_ft_recipe", raw)
                self.assertTrue(raw["wise_ft_recipe"]["bn_recal"]["recalibrated"])

                gen = load_generator(ckpt_p, torch.device("cpu"))
                preds = infer_tiles_u8(gen, tiles[:3], batch_size=3)
                loaded_preds.append((name, preds))
                score = score_virtual_he_tiles_forensic(preds, tiles[:3])
                self.assertIn("lap_var_ratio", score)
                self.assertIn("olive_bleed_pct", score)

            panel_p = render_comparison_panel(tiles[:3], loaded_preds[:2], out_dir / "panel.png")
            self.assertTrue(panel_p.is_file())
            self.assertEqual(Image.open(panel_p).size, (64 * 3, 28 + 64 * 3))


if __name__ == "__main__":
    unittest.main()
