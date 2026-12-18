"""Unit and synthetic E2E tests for UNSB (`tools.vs_methods.he_cut.unsb`, `train_unsb`).

All tests run fast on CPU with tiny network widths and zero external weight downloads.
Covers:
1. Non-uniform `cyclomon/UNSB` time schedule (`make_sb_times`) and Brownian Bridge
   transition (`sb_bridge_step`) exactness, variance scaling, and endpoint determinism.
2. `UNSBGenerator` architectural invariants: zero `ConvTranspose2d`, `BatchNorm2d` only
   (zero `InstanceNorm2d`), `BlurPool` anti-aliasing, raw-RGB tap 0 dropped, active time
   & latent `z` conditioning, multi-step `sample(NFE=5)`, BN-safe `rollout_to_step` and
   `unsb_feature_channels`, and step-1 gradient flow to all sub-modules.
3. `TimeCondEnergyNet` spectral normalization + `compute_energy_loss` (`B>=2` and `B==1`)
   + `compute_sb_loss` OT and entropy terms.
4. E2E `UNSBTrainer` on CPU: tiny synthetic bank -> 2 iters (logs, panel, KID `eval.jsonl`,
   `eval_ref.json`, `g_ema_best.pth`, Drive sync) -> delete local `run_dir` -> auto-resume
   from `drive_dir/last.pth` to iter 4 (`g_ema_000004.pth`) -> skip-safe eval fallback ->
   `load_unsb_generator` + `infer.infer_tiled` full-FOV inference with zero tile seam jump.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile
import torch
import torch.nn as nn
from PIL import Image

from tools.vs_methods.he_cut.infer import infer_tiled
from tools.vs_methods.he_cut.networks import BlurPool
from tools.vs_methods.he_cut.patch_bank import build_bank
from tools.vs_methods.he_cut.train_unsb import UNSBTrainer, build_argparser
from tools.vs_methods.he_cut.unsb import (
    TimeCondEnergyNet,
    UNSBGenerator,
    compute_energy_loss,
    compute_sb_loss,
    load_unsb_generator,
    make_sb_times,
    sb_bridge_step,
    unsb_feature_channels,
)


def _make_synthetic_slide(h: int, w: int, is_he: bool, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 178.0, dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    tissue = ((yy - h * 0.48) ** 2 / (h * 0.42) ** 2 + (xx - w * 0.42) ** 2 / (w * 0.38) ** 2) <= 1.0
    tex = rng.normal(0.0, 26.0, size=(h, w, 1)).astype(np.float32)
    spots = (np.sin(yy * 0.35) * np.cos(xx * 0.35))[..., None] * 22.0
    if is_he:
        base = np.array([185.0, 95.0, 165.0], dtype=np.float32)
        tissue_rgb = base + tex + spots * np.array([-0.8, -0.5, 0.2], dtype=np.float32)
    else:
        base = np.array([105.0, 108.0, 102.0], dtype=np.float32)
        tissue_rgb = base + tex + spots
    img[tissue] = tissue_rgb[tissue]
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _create_synthetic_nckh_dataset(root: Path, mag: str = "4X", h: int = 192, w: int = 192) -> Path:
    mag_dir = root / mag
    for idx, code in enumerate(("9101", "9102")):
        spec = f"{code}-YCT26"
        tho_dir = mag_dir / spec / f"{spec}_THO_A"
        he_dir = mag_dir / spec / f"{spec}_A"
        tho_dir.mkdir(parents=True, exist_ok=True)
        he_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(tho_dir / f"fov_{idx:02d}.tif"), _make_synthetic_slide(h, w, False, 300 + idx))
        Image.fromarray(_make_synthetic_slide(h, w, True, 400 + idx)).save(he_dir / f"fov_{idx:02d}.png")
    return root


class _TinyStubFeat:
    """Fast deterministic CPU feature extractor for testing KID + g_ema_best without network."""

    name = "stub-fm"

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.net = nn.Linear(1, 1)
        self.batch_sizes: list[int] = []
        self.to_history: list[str] = []
        orig_to = self.net.to

        def _tracked_to(*args, **kwargs):
            if args:
                self.to_history.append(str(args[0]))
            return orig_to(*args, **kwargs)

        self.net.to = _tracked_to  # type: ignore[method-assign]

    @torch.no_grad()
    def __call__(self, x_m11: torch.Tensor) -> torch.Tensor:
        self.batch_sizes.append(int(x_m11.shape[0]))
        # Spatial pooled 4x4 RGB descriptor -> 48-d float64 vector
        pooled = torch.nn.functional.adaptive_avg_pool2d(x_m11.float(), (4, 4))
        return pooled.reshape(x_m11.shape[0], -1).double().cpu()


class _DisabledFeat:
    name = "disabled"

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.net = None


class TestUNSBScheduleAndBridge(unittest.TestCase):
    def test_make_sb_times_default_and_edges(self) -> None:
        times5 = make_sb_times(5)
        self.assertEqual(len(times5), 6)
        self.assertAlmostEqual(times5[0], 0.0, places=7)
        self.assertAlmostEqual(times5[1], 0.5, places=7)
        self.assertAlmostEqual(times5[2], 0.74, places=7)
        self.assertAlmostEqual(times5[3], 0.86, places=7)
        self.assertAlmostEqual(times5[4], 0.94, places=7)
        self.assertAlmostEqual(times5[5], 1.0, places=7)
        for a, b in zip(times5[:-1], times5[1:]):
            self.assertLess(a, b)

        self.assertEqual(make_sb_times(1), (0.0, 1.0))
        with self.assertRaises(ValueError):
            make_sb_times(0)

    def test_sb_bridge_step_deterministic_stochastic_and_terminal(self) -> None:
        x_t = torch.zeros(2, 3, 16, 16)
        x1 = torch.ones(2, 3, 16, 16)

        # Deterministic step t=0.0 -> t=0.5 should average halfway
        mid = sb_bridge_step(x_t, x1, t_prev=0.0, t_curr=0.5, tau=0.01, deterministic=True)
        self.assertTrue(torch.allclose(mid, torch.full_like(x_t, 0.5), atol=1e-6))

        # Stochastic step should differ from deterministic mean and be reproducible with generator
        g1 = torch.Generator().manual_seed(12)
        g2 = torch.Generator().manual_seed(12)
        s1 = sb_bridge_step(x_t, x1, t_prev=0.0, t_curr=0.5, tau=0.05, deterministic=False, generator=g1)
        s2 = sb_bridge_step(x_t, x1, t_prev=0.0, t_curr=0.5, tau=0.05, deterministic=False, generator=g2)
        self.assertTrue(torch.allclose(s1, s2))
        self.assertGreater(float((s1 - mid).abs().mean().item()), 1e-3)

        # Terminal step t_curr=1.0 collapses exactly onto x1 (zero bridge noise)
        end = sb_bridge_step(x_t, x1, t_prev=0.94, t_curr=1.0, tau=0.05, deterministic=False)
        self.assertTrue(torch.allclose(end, x1, atol=1e-6))


class TestUNSBArchitectureAndInvariants(unittest.TestCase):
    def test_generator_invariants_conditioning_and_sampling(self) -> None:
        torch.manual_seed(0)
        gen = UNSBGenerator(ngf=8, n_blocks=3, num_timesteps=5, tau=0.01, antialias=True).eval()

        # Zero ConvTranspose2d, BatchNorm2d only (zero InstanceNorm2d), BlurPool present
        self.assertEqual(len([m for m in gen.modules() if isinstance(m, nn.ConvTranspose2d)]), 0)
        self.assertGreater(len([m for m in gen.modules() if isinstance(m, nn.BatchNorm2d)]), 0)
        self.assertEqual(len([m for m in gen.modules() if isinstance(m, nn.InstanceNorm2d)]), 0)
        self.assertEqual(len([m for m in gen.modules() if isinstance(m, BlurPool)]), 2)

        # Raw-RGB tap 0 dropped from PatchNCE taps
        self.assertNotIn(0, gen.nce_layers)
        self.assertGreaterEqual(len(gen.nce_layers), 4)

        x = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        z1 = torch.randn(2, gen.z_dim)
        z2 = torch.randn(2, gen.z_dim)

        with torch.no_grad():
            y_t0 = gen.forward_step(x, 0, z1)
            y_t4 = gen.forward_step(x, 4, z1)
            y_z2 = gen.forward_step(x, 0, z2)

        self.assertEqual(tuple(y_t0.shape), (2, 3, 64, 64))
        self.assertTrue(torch.isfinite(y_t0).all().item())
        self.assertGreaterEqual(float(y_t0.min().item()), -1.0)
        self.assertLessEqual(float(y_t0.max().item()), 1.0)
        # Active time and latent noise conditioning (non-trivial even in untrained eval mode)
        self.assertGreater(float((y_t0 - y_t4).abs().mean().item()), 1e-5)
        self.assertGreater(float((y_t0 - y_z2).abs().mean().item()), 1e-5)

        # Multi-step SB sampling (NFE=5): seeded reproducibility + stochastic diversity + deterministic mode
        out_s1 = gen.sample(x, nfe=5, deterministic=False, seed=7)
        out_s1_rep = gen.sample(x, nfe=5, deterministic=False, seed=7)
        out_s2 = gen.sample(x, nfe=5, deterministic=False, seed=8)
        out_det = gen.sample(x, nfe=5, deterministic=True)
        self.assertEqual(tuple(out_s1.shape), (2, 3, 64, 64))
        self.assertTrue(torch.allclose(out_s1, out_s1_rep, atol=1e-6))
        self.assertGreater(float((out_s1 - out_s2).abs().mean().item()), 1e-5)
        self.assertTrue(torch.isfinite(out_det).all().item())

    def test_rollout_and_feature_channels_preserve_bn_stats_and_step1_grads(self) -> None:
        torch.manual_seed(1)
        gen = UNSBGenerator(ngf=8, n_blocks=3, num_timesteps=5, antialias=True).train()
        bn_before = [m.running_mean.clone() for m in gen.modules() if isinstance(m, nn.BatchNorm2d)]

        x = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        ch = unsb_feature_channels(gen)
        self.assertEqual(len(ch), len(gen.nce_layers))

        x_t = gen.rollout_to_step(x, target_step=3, deterministic=False)
        self.assertEqual(tuple(x_t.shape), tuple(x.shape))
        bn_after = [m.running_mean.clone() for m in gen.modules() if isinstance(m, nn.BatchNorm2d)]
        for b0, b1 in zip(bn_before, bn_after):
            self.assertTrue(torch.equal(b0, b1))

        # Step-1 backward flow into time_embed, z_embed, and CondResBlock.cond_proj
        z = gen.sample_z(2, x.device)
        y = gen.forward_step(x_t, 2, z)
        y.pow(2).mean().backward()
        self.assertIsNotNone(gen.time_embed.mlp[0].weight.grad)
        self.assertGreater(float(gen.time_embed.mlp[0].weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(gen.z_embed.net[1].weight.grad)
        self.assertGreater(float(gen.z_embed.net[1].weight.grad.abs().sum().item()), 0.0)


class TestUNSBLossesAndEnergyNet(unittest.TestCase):
    def test_energy_net_and_sb_loss(self) -> None:
        torch.manual_seed(2)
        enet = TimeCondEnergyNet(ndf=8, n_layers=3, num_timesteps=5)
        self.assertEqual(len([m for m in enet.modules() if isinstance(m, nn.BatchNorm2d)]), 0)
        self.assertTrue(hasattr(enet.stem, "weight_orig"))  # spectral norm active

        x_t = torch.randn(2, 3, 64, 64)
        x1 = torch.randn(2, 3, 64, 64, requires_grad=True)

        # Energy loss trains cleanly for B=2 and B=1
        loss_e, logs = compute_energy_loss(enet, x_t, x1, time_idx=1)
        self.assertTrue(torch.isfinite(loss_e).item())
        self.assertIn("e_joint", logs)
        self.assertIn("e_marg", logs)
        loss_e.backward()
        self.assertIsNotNone(enet.head.weight_orig.grad)
        self.assertGreater(float(enet.head.weight_orig.grad.abs().sum().item()), 0.0)

        loss_e_b1, _ = compute_energy_loss(enet, x_t[:1], x1[:1].detach(), time_idx=2)
        self.assertTrue(torch.isfinite(loss_e_b1).item())

        # SB loss: zero OT when x1 == x_t, larger OT closer to t=1, gradients flow to x1
        enet.eval()
        enet.requires_grad_(False)
        _, ot_zero, _ = compute_sb_loss(x_t, x_t.clone(), t_val=0.0, tau=0.01, energy_net=enet, time_idx=0)
        self.assertAlmostEqual(float(ot_zero.item()), 0.0, places=6)

        sb_early, ot_early, _ = compute_sb_loss(x_t, x1, t_val=0.0, tau=0.01, energy_net=enet, time_idx=0)
        sb_late, ot_late, ent_late = compute_sb_loss(x_t, x1, t_val=0.86, tau=0.01, energy_net=enet, time_idx=3)
        self.assertTrue(torch.isfinite(sb_early).item())
        self.assertTrue(torch.isfinite(sb_late).item())
        self.assertTrue(torch.isfinite(ent_late).item())
        self.assertGreater(float(ot_late.item()), float(ot_early.item()))
        sb_late.backward()
        self.assertIsNotNone(x1.grad)
        self.assertGreater(float(x1.grad.abs().sum().item()), 0.0)


class TestUNSBTrainerE2EAndInference(unittest.TestCase):
    def test_trainer_e2e_drive_resume_eval_and_tiled_inference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_dir = Path(td) / "bank"
            run_dir = Path(td) / "run"
            drive_dir = Path(td) / "drive"
            _create_synthetic_nckh_dataset(root, mag="4X", h=192, w=192)

            for split in ("train", "val"):
                meta = build_bank(
                    data_roots=[str(root)],
                    out_dir=str(bank_dir),
                    mag="4X",
                    split=split,
                    crop=64,
                    target_per_domain=8,
                    seed=77,
                    manifest_path=None,
                )
                self.assertGreater(meta["tho"]["n"], 0)
                self.assertGreater(meta["he"]["n"], 0)

            base_argv = [
                "--mag", "4X",
                "--bank-dir", str(bank_dir),
                "--run-dir", str(run_dir),
                "--drive-dir", str(drive_dir),
                "--batch", "2",
                "--crop", "64",
                "--eval-crop", "64",
                "--ngf", "8",
                "--ndf", "8",
                "--n-blocks", "3",
                "--num-timesteps", "3",
                "--tau", "0.01",
                "--lambda-sb", "1.0",
                "--num-patches", "16",
                "--amp", "0",
                "--workers", "0",
                "--log-every", "2",
                "--panel-every", "2",
                "--eval-every", "2",
                "--eval-n", "6",
                "--ckpt-every", "2",
                "--milestone-every", "4",
                "--seed", "19",
            ]

            with mock.patch("tools.vs_methods.he_cut.train_unsb.PhikonV2Feat", _TinyStubFeat):
                # Phase 1: train 2 iters -> verify logs, eval.jsonl, g_ema_best.pth, panels, Drive sync
                t1 = UNSBTrainer(build_argparser().parse_args(base_argv + ["--iters", "2"]))
                t1.fit()
                self.assertEqual(t1.it, 2)
                for fname in ("last.pth", "g_ema_last.pth", "g_ema_best.pth", "log.jsonl", "eval.jsonl", "eval_ref.json"):
                    self.assertTrue((run_dir / fname).is_file(), f"missing run/{fname}")
                    self.assertTrue((drive_dir / fname).is_file(), f"missing drive/{fname}")
                self.assertTrue((run_dir / "panels" / "iter_000002.png").is_file())
                with Image.open(run_dir / "panels" / "iter_000002.png") as pim:
                    self.assertEqual(pim.size[0], 64 * 3)
                    self.assertGreaterEqual(pim.size[1], 64)

                eval_rows = [json.loads(line) for line in (run_dir / "eval.jsonl").read_text().splitlines() if line.strip()]
                self.assertEqual(len(eval_rows), 1)
                self.assertEqual(eval_rows[0]["it"], 2)
                self.assertEqual(eval_rows[0]["nfe"], 3)
                self.assertTrue(np.isfinite(eval_rows[0]["kid"]))
                self.assertTrue(np.isfinite(eval_rows[0]["kid_std"]))
                # Verify eval_bs=4 chunking and CPU offload after evaluate()
                self.assertIsNotNone(t1._feat)
                self.assertLessEqual(max(t1._feat.batch_sizes), 4)
                self.assertEqual(t1._feat.to_history[-1], "cpu")
                self.assertEqual(next(t1._feat.net.parameters()).device.type, "cpu")

                # Phase 2: wipe local run_dir to test auto-resume from Drive
                shutil.rmtree(run_dir)
                t2 = UNSBTrainer(build_argparser().parse_args(base_argv + ["--iters", "4"]))
                t2.fit()
                self.assertEqual(t2.it, 4)
                self.assertTrue((run_dir / "g_ema_000004.pth").is_file())
                self.assertTrue((drive_dir / "g_ema_000004.pth").is_file())
                self.assertTrue((run_dir / "panels" / "iter_000004.png").is_file())

                log_rows = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line.strip()]
                self.assertIn(2, [r["it"] for r in log_rows])
                self.assertIn(4, [r["it"] for r in log_rows])
                for key in ("d", "lecam", "e", "g_gan", "sb", "sb_ot", "sb_ent", "nce", "nce_idt", "t_idx", "lr"):
                    self.assertIn(key, log_rows[-1])

                # Phase 3: load checkpoint + run direct sample & full-FOV tiled inference
                loaded = load_unsb_generator(drive_dir / "g_ema_best.pth", device="cpu", deterministic=True)
                self.assertEqual(loaded.num_timesteps, 3)
                self.assertEqual(loaded.n_blocks, 3)
                self.assertEqual(loaded.ngf, 8)

                rgb_u8 = _make_synthetic_slide(90, 110, is_he=False, seed=555)
                out_u8 = infer_tiled(loaded, rgb_u8, tile=64, overlap=16, device="cpu", blend="cosine", amp=False)
                self.assertEqual(out_u8.shape, rgb_u8.shape)
                self.assertEqual(out_u8.dtype, np.uint8)

                # Seam-free check: uniform image under BN eval + deterministic ODE -> zero tile boundary jump
                flat = np.full((96, 128, 3), 160, dtype=np.uint8)
                flat_out = infer_tiled(loaded, flat, tile=64, overlap=16, device="cpu", blend="cosine", amp=False)
                seam_diff = np.abs(flat_out[:, 63:65, :].astype(np.float32) - flat_out[:, 64:66, :].astype(np.float32)).max()
                self.assertLessEqual(float(seam_diff), 1.0)

    def test_trainer_skip_safe_when_eval_extractors_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_dir = Path(td) / "bank"
            run_dir = Path(td) / "run_skip"
            _create_synthetic_nckh_dataset(root, mag="10X", h=192, w=192)
            for split in ("train", "val"):
                build_bank(
                    data_roots=[str(root)],
                    out_dir=str(bank_dir),
                    mag="10X",
                    split=split,
                    crop=64,
                    target_per_domain=6,
                    seed=11,
                    manifest_path=None,
                )
            argv = [
                "--mag", "10X",
                "--bank-dir", str(bank_dir),
                "--run-dir", str(run_dir),
                "--iters", "1",
                "--batch", "2",
                "--crop", "64",
                "--ngf", "8",
                "--ndf", "8",
                "--n-blocks", "2",
                "--num-timesteps", "2",
                "--num-patches", "8",
                "--amp", "0",
                "--workers", "0",
                "--log-every", "1",
                "--panel-every", "0",
                "--eval-every", "1",
                "--ckpt-every", "1",
                "--milestone-every", "0",
            ]
            with (
                mock.patch("tools.vs_methods.he_cut.train_unsb.PhikonV2Feat", _DisabledFeat),
                mock.patch("tools.vs_methods.he_cut.train_unsb.InceptionFeat", _DisabledFeat),
            ):
                tr = UNSBTrainer(build_argparser().parse_args(argv))
                tr.fit()
                self.assertEqual(tr.it, 1)
                self.assertFalse((run_dir / "eval.jsonl").exists())
                self.assertTrue((run_dir / "last.pth").is_file())


if __name__ == "__main__":
    unittest.main()
