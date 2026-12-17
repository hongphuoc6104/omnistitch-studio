"""Unit and E2E integration tests for Slot C (`tools.vs_methods.slot_c`).

Strictly adheres to Disk Rule #29 (0 bytes written to `/tmp`, `~/`, or `~/.cache`;
all scratch directories live inside `the project workspace/docs_nckh/research/trainer/slot_c/.test_scratch`
and are removed in `tearDown`) and AGENTS.md Station 4 (100% real active AST assertions).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import unittest

import numpy as np
import torch
import torch.nn as nn

from tools.vs_bench.data import WORKSPACE_ROOT
from tools.vs_methods.slot_c.engine import (
    PostHocEMASynthesizer,
    SlotCEngineConfig,
    SlotCTrainer,
    TwoPhaseAtomicCheckpointer,
    compute_config_fingerprint,
    gamma_to_sigma_rel,
    sigma_rel_to_gamma,
    solve_posthoc_ema_weights,
)

SCRATCH_BASE = WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_c" / ".test_scratch"


class _TinyDummyMethod(nn.Module):
    """Minimal self-contained method satisfying `BaseSlotCMethod` contract for engine E2E tests."""

    def __init__(self) -> None:
        super().__init__()
        self.gen = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(8, 3, kernel_size=3, padding=1),
        )
        self.disc = nn.Conv2d(3, 1, kernel_size=3, padding=1)

    @property
    def has_discriminator(self) -> bool:
        return True

    def generator_module(self) -> nn.Module:
        return self.gen

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.gen(x_m11).float())

    def compute_discriminator_step(self, batch: dict, global_step: int, amp_dtype=None):
        with torch.no_grad():
            fake = self.forward(batch["unstained"])
        real_logit = self.disc(batch["he"].float())
        fake_logit = self.disc(fake.float())
        loss_d = torch.nn.functional.relu(1.0 - real_logit).mean() + torch.nn.functional.relu(1.0 + fake_logit).mean()
        return loss_d, {"loss_d": float(loss_d.item())}

    def compute_generator_step(self, batch: dict, global_step: int, amp_dtype=None):
        pred = self.forward(batch["unstained"])
        adv = -self.disc(pred).mean()
        macro_pred = torch.nn.functional.avg_pool2d(pred, kernel_size=8, stride=8)
        macro_tgt = torch.nn.functional.avg_pool2d(batch["he"].float(), kernel_size=8, stride=8)
        loss_g = 0.2 * adv + torch.nn.functional.l1_loss(macro_pred, macro_tgt)
        return loss_g, {"loss_g": float(loss_g.item())}


class TestSlotCEngineAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = SCRATCH_BASE / f"run_{os.getpid()}_{self._testMethodName}"
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
        if SCRATCH_BASE.exists() and not any(SCRATCH_BASE.iterdir()):
            SCRATCH_BASE.rmdir()

    def test_edm2_posthoc_ema_bijection_and_synthesis(self) -> None:
        for sigma in (0.03, 0.05, 0.10, 0.15, 0.22):
            g = sigma_rel_to_gamma(sigma)
            s_back = gamma_to_sigma_rel(g)
            self.assertAlmostEqual(sigma, s_back, places=7)

        # EDM2 canonical reference values: sigma_rel=0.10 -> gamma~6.94, sigma_rel=0.05 -> gamma~16.97
        self.assertAlmostEqual(sigma_rel_to_gamma(0.10), 6.94, delta=0.05)
        self.assertAlmostEqual(sigma_rel_to_gamma(0.05), 16.97, delta=0.05)

        snaps = [(100, 6.94), (100, 16.97), (200, 6.94), (200, 16.97)]
        w = solve_posthoc_ema_weights(snaps, target_step=200, target_sigma_rel=0.05)
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=6)
        # Target matches snapshot #3 (step=200, gamma~=16.97) -> dominant weight on index 3
        self.assertGreater(float(w[3]), 0.90)

        gen = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        nn.init.constant_(gen.weight, 0.0)
        nn.init.constant_(gen.bias, 0.0)
        ema = PostHocEMASynthesizer(gen, max_snapshots=3)

        for step in range(1, 13):
            with torch.no_grad():
                gen.bias.fill_(float(step))
            ema.update(gen, step)
            if step in (4, 8, 12):
                ema.save_snapshot(step, self.work_dir / "snaps")

        target_gen = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        meta = ema.synthesize_into(target_gen, target_sigma_rel=0.08, target_step=12)
        self.assertEqual(meta["target_step"], 12)
        self.assertGreater(float(target_gen.bias.mean().item()), 6.0)
        self.assertLessEqual(float(target_gen.bias.mean().item()), 12.1)

    def test_two_phase_atomic_checkpoint_rotation_and_corrupt_last_fallback(self) -> None:
        local_dir = self.work_dir / "local_vm"
        drive_dir = self.work_dir / "shared_runs" / "job_001"
        fp = compute_config_fingerprint({"slot": "slot_c", "method_name": "m", "magnification": "10X"})
        ckpter = TwoPhaseAtomicCheckpointer(local_dir, drive_dir, config_fingerprint=fp)

        r1 = ckpter.save({"global_step": 100, "epoch": 1, "marker": "s100"}, is_best=True)
        self.assertTrue(r1["drive_backup_verified"])
        self.assertTrue((drive_dir / "checkpoints" / "best_checkpoint.pth").is_file())

        r2 = ckpter.save({"global_step": 200, "epoch": 2, "marker": "s200"}, is_best=False)
        self.assertTrue(r2["drive_backup_verified"])
        self.assertTrue((drive_dir / "checkpoints" / "prev_checkpoint.pth").is_file())

        # Simulate sudden VM crash corrupting `last_checkpoint.pth` on both Drive and local
        (drive_dir / "checkpoints" / "last_checkpoint.pth").write_bytes(b"corrupt_partial_write")
        (local_dir / "checkpoints" / "last_checkpoint.pth").write_bytes(b"corrupt_partial_write")

        resumed = ckpter.resolve_and_load_resume()
        self.assertIsNotNone(resumed)
        blob, chosen_path = resumed
        self.assertEqual(chosen_path.name, "prev_checkpoint.pth")
        self.assertEqual(blob["global_step"], 100)
        self.assertEqual(blob["marker"], "s100")

        # Fingerprint mismatch must be rejected (CASE-032)
        wrong_ckpter = TwoPhaseAtomicCheckpointer(local_dir, drive_dir, config_fingerprint="deadbeef00000000")
        self.assertIsNone(wrong_ckpter.resolve_and_load_resume())

    def test_e2e_trainer_resume_posthoc_sweep_and_test_split_veto(self) -> None:
        batches = [
            {
                "unstained": torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0),
                "he": torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0),
                "split": ["train", "train"],
            }
            for _ in range(6)
        ]

        local_dir = self.work_dir / "local_train"
        drive_dir = self.work_dir / "shared_runs" / "job_e2e"

        def _fake_val_fn(gen_ema: nn.Module, step: int, panel_path: Path) -> dict:
            x = torch.zeros(1, 3, 32, 32)
            out = gen_ema(x)
            self.assertEqual(tuple(out.shape), (1, 3, 32, 32))
            panel_path.parent.mkdir(parents=True, exist_ok=True)
            panel_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            return {
                "n_pred_images": 4,
                "j_rank": round(10.0 / float(max(1, step)), 4),
                "spectral_anisotropy_ratio": 1.8,
                "gates_7": {f"G{i}": True for i in range(1, 8)},
                "all_7_gates_pass": True,
            }

        # Phase A: Train 3 steps (grad_accum=2 => 6 microbatches)
        cfg_a = SlotCEngineConfig(
            job_id="job_e2e",
            method_name="dummy",
            magnification="10X",
            patch_size=32,
            batch_size=2,
            grad_accum_steps=2,
            max_steps=3,
            warmup_steps=1,
            eval_every_steps=2,
            early_panel_steps=(),
            ckpt_every_steps=2,
            ema_snapshot_every_steps=2,
            posthoc_sigma_sweep=(0.05, 0.12),
            local_work_dir=str(local_dir),
            drive_run_dir=str(drive_dir),
        )
        trainer_a = SlotCTrainer(cfg_a, _TinyDummyMethod(), batches, val_eval_fn=_fake_val_fn, device="cpu")
        sum_a = trainer_a.train()
        self.assertEqual(sum_a["status"], "COMPLETED")
        self.assertEqual(sum_a["global_step"], 3)
        self.assertTrue((drive_dir / "COMPLETED.json").is_file())
        self.assertTrue((drive_dir / "checkpoints" / "best_checkpoint.pth").is_file())

        # Phase B: Resume seamlessly on a fresh "failover VM" directory from shared_runs/<job_id> up to step 5
        cfg_b = SlotCEngineConfig(
            **{
                **cfg_a.__dict__,
                "max_steps": 5,
                "local_work_dir": str(self.work_dir / "failover_vm"),
            }
        )
        trainer_b = SlotCTrainer(cfg_b, _TinyDummyMethod(), batches, val_eval_fn=_fake_val_fn, device="cpu")
        sum_b = trainer_b.train()
        self.assertEqual(sum_b["global_step"], 5)
        self.assertEqual(sum_b["best_gates_passed"], 7)

        # Hard TEST split guard inside training loop (#181/#182)
        with self.assertRaises(PermissionError):
            trainer_b._move_batch({"unstained": torch.zeros(1, 3, 16, 16), "split": ["test"]})

    def test_colab_job_deterministic_bundle_secret_scrub_and_dry_run(self) -> None:
        import tarfile
        from tools.vs_methods.slot_c.colab_job import (
            build_slot_c_bundle,
            scrub_text,
            submit_slot_c_job,
        )

        tar_a = self.work_dir / "bundle_a.tar.gz"
        tar_b = self.work_dir / "bundle_b.tar.gz"
        meta_a = build_slot_c_bundle(tar_a, job_id="slot_c_det_test", scratch_dir=self.work_dir / "sc")
        meta_b = build_slot_c_bundle(tar_b, job_id="slot_c_det_test", scratch_dir=self.work_dir / "sc")
        self.assertEqual(meta_a["sha256"], meta_b["sha256"])
        with tarfile.open(tar_a, "r:gz") as tf:
            names = set(tf.getnames())
        self.assertIn("tools/vs_methods/slot_c/engine.py", names)
        self.assertIn("tools/vs_bench/metrics.py", names)
        self.assertIn("manifests/ctup_cohort_manifest.json", names)

        leaked = "https://oauth2.googleapis.com/token?access_token=SECRET123 Bearer ya29.ABCDEF_99"
        redacted = scrub_text(leaked)
        self.assertNotIn("SECRET123", redacted)
        self.assertNotIn("ya29.ABCDEF_99", redacted)

        dry = submit_slot_c_job(
            job_id="slot_c_dry_001",
            train_cmd="python3 -u -m tools.vs_methods.slot_c.train_cli --smoke",
            dispatch_mode="drive_queue",
            dry_run=True,
            scratch_dir=self.work_dir / "sc_dry",
        )
        self.assertTrue(dry["dry_run"])
        self.assertIn("shared_runs/slot_c_dry_001", dry["shared_run_dir"])
        self.assertIn("shared_runs/slot_c_dry_001", dry["job_spec"]["run_drive_dir"])

    def test_stego_dcl_beerlambert_invariants_and_fp32_losses(self) -> None:
        from tools.vs_bench import infer
        from tools.vs_methods.slot_c.model_losses import (
            CTUMP_STAIN_VECTORS,
            PixelLayerNorm2d,
            SLIDE_WHITE_I0,
            build_slot_c_method,
            compute_detached_pair_gate,
        )
        from tools.vs_methods.slot_c.train_cli import run_framework_probe

        # 1. PixelLayerNorm2d must be 100% invariant at pixel (y,x) to surrounding glass fill
        pln = PixelLayerNorm2d(16).eval()
        a = torch.randn(1, 16, 8, 8)
        b = a.clone()
        b[:, :, 4:, :] = 100.0  # Simulate 50% empty bright glass in tile B
        out_a = pln(a)
        out_b = pln(b)
        self.assertTrue(torch.allclose(out_a[:, :, :4, :], out_b[:, :, :4, :], atol=1e-6))

        # 2. Build tiny-channel Stego-DCL-BeerLambert method and verify architectural invariants
        method = build_slot_c_method(
            {
                "method_name": "m3_stego_dcl_beerlambert",
                "magnification": "10X",
                "base_channels": 16,
                "enable_pathology_teacher": False,
            }
        )
        # Verify 0 InstanceNorm2d / BatchNorm2d / GroupNorm and 0 dilation > 1 in generator & D
        for m in list(method.generator_module().modules()) + list(method.netD.modules()):
            self.assertNotIsInstance(m, (nn.InstanceNorm2d, nn.BatchNorm2d, nn.GroupNorm))
            if isinstance(m, nn.Conv2d):
                self.assertEqual(tuple(m.dilation), (1, 1))

        # Verify S_gland bandwidth <= 1/4 (5-channel map incl. 10X nuclear DoG; 0 1:1 or 1:2 skip map)
        x_sample = torch.zeros(1, 3, 128, 128)
        pre = method.netG.preproc(x_sample)
        self.assertEqual(tuple(pre.s_gland.shape), (1, 5, 32, 32))

        # Verify base-10 Beer-Lambert head & deconvolution exact roundtrip consistency (#224 VÁ C-1)
        from tools.vs_methods.slot_c.model_losses import deconvolve_ctump_he_fp32
        vh_0, ve_0, _ = method.netG.head.current_stain_vectors()
        c_h_syn = torch.full((1, 1, 8, 8), 0.25)
        c_e_syn = torch.full((1, 1, 8, 8), 0.50)
        od_10 = c_h_syn * vh_0.view(1, 3, 1, 1) + c_e_syn * ve_0.view(1, 3, 1, 1)
        rgb_10 = torch.tensor(SLIDE_WHITE_I0).view(1, 3, 1, 1) * torch.pow(10.0, -od_10)
        ch_rec, ce_rec, res_rec = deconvolve_ctump_he_fp32(rgb_10, magnification="10X", white_balance=False)
        self.assertTrue(torch.allclose(ch_rec, c_h_syn, atol=1e-3))
        self.assertTrue(torch.allclose(ce_rec, c_e_syn, atol=1e-3))
        self.assertLess(float(res_rec.max().item()), 1e-3)

        # Verify pure glass region (m_tissue == 0) locks strictly to SLIDE_WHITE_I0 in FP32
        pure_glass_m11 = torch.full((1, 3, 64, 64), 0.90)
        y_glass_m11 = method.generator_module()(pure_glass_m11)
        y_glass_01 = (y_glass_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        expected_i0 = torch.tensor(SLIDE_WHITE_I0).view(1, 3, 1, 1)
        self.assertLess(float((y_glass_01 - expected_i0).abs().mean().item()), 0.02)

        # Verify Round-2 M1.d Self-Bleaching Guard (100% chromatic pink stroma receives wb_scale == 1.0)
        # AND dark-lamp (~180/255 = 0.706) neutral MKTV8 background glass white-balances cleanly to SLIDE_WHITE_I0
        from tools.vs_methods.slot_c.model_losses import white_balance_he_to_i0_fp32
        from tools.vs_methods.slot_c.data_eval import MixedUnpairedMisalignedDataset
        stroma_01 = torch.tensor([0.78, 0.42, 0.88], dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 64, 64)
        wb_stroma = white_balance_he_to_i0_fp32(stroma_01, magnification="10X")
        self.assertTrue(torch.allclose(wb_stroma, stroma_01, atol=1e-6))

        dark_lamp_he = stroma_01.clone()
        dark_lamp_he[:, :, :16, :16] = 0.706  # 180/255 neutral MKTV8 dark-lamp glass corner
        wb_dark = white_balance_he_to_i0_fp32(dark_lamp_he, magnification="10X")
        self.assertLess(float((wb_dark[:, :, :16, :16].mean(dim=(2, 3)) - expected_i0.view(1, 3)).abs().max().item()), 0.02)

        # Verify Round-2 M1.a 0.0-deg CTUMP lock & #296.2 deterministic coordinate-locked eval() chromatin excitation
        _, _, drift_deg = method.netG.head.current_stain_vectors()
        self.assertEqual(float(drift_deg.item()), 0.0)
        gen_eval = method.generator_module().eval()
        x_det = torch.zeros(1, 3, 64, 64)
        x_det[:, :, ::2, ::2] = -0.15  # Low-contrast in-focus 10X THÔ micro-texture
        out_det1 = gen_eval(x_det)
        out_det2 = gen_eval(x_det)
        self.assertTrue(torch.allclose(out_det1, out_det2, atol=1e-6))
        # Verify #296.1: relative tissue-median focus_gate stays high (>= 0.80) on sharp low-contrast 10X THÔ
        pre_sharp = gen_eval.preproc(x_det)
        self.assertGreaterEqual(float(pre_sharp.focus_gate.mean().item()), 0.80)

        # Verify #299: <250 px^2 (6x6 px) bright scattering speckle inside solid tissue fills into m_tissue & C_E >= 0.24,
        # whereas >=250 px^2 (22x22 px) open crypt lumen preserves clean white lumen!
        x_stroma = torch.full((1, 3, 96, 96), -0.05)  # Solid unstained tissue (0.475)
        x_stroma[:, :, :12, :] = 0.94                 # Exterior slide glass strip (0.97)
        x_stroma[:, :, 28:34, 20:26] = 0.92           # Small 6x6 = 36 px^2 (<250 px^2) bright scattering speckle
        x_stroma[:, :, 50:72, 54:76] = 0.93           # True 22x22 = 484 px^2 (>=250 px^2) open crypt lumen
        head_s, pre_s, _ = gen_eval.forward_with_intermediates(x_stroma)
        self.assertGreaterEqual(float(pre_s.m_tissue[:, :, 30:32, 22:24].mean().item()), 0.90)
        self.assertLessEqual(float(pre_s.m_lumen[:, :, 30:32, 22:24].mean().item()), 0.10)
        self.assertGreaterEqual(float(head_s.c_e[:, :, 30:32, 22:24].mean().item()), 0.24)
        self.assertGreaterEqual(float(pre_s.m_lumen[:, :, 58:64, 62:68].mean().item()), 0.75)
        self.assertLessEqual(float(pre_s.m_tissue[:, :, 1:4, 20:40].mean().item()), 0.05)

        # Verify Round-2 #255 Note 2: 2688x1512 10X frame normalizes to 3840x2160 BEFORE 0.40x Airy-PSF -> (864, 1536, 3)
        raw_2688 = np.full((1512, 2688, 3), 180, dtype=np.uint8)
        airy_4x = MixedUnpairedMisalignedDataset._airy_10x_to_4x_u8(raw_2688)
        self.assertEqual(airy_4x.shape, (864, 1536, 3))

        # Verify detached pair_iou gate carries zero gradient (CASE-042/043)
        iou_req = torch.tensor([0.30, 0.70], requires_grad=True)
        g_gate = compute_detached_pair_gate(iou_req, iou_req.device)
        self.assertFalse(g_gate.requires_grad)
        self.assertEqual(float(g_gate[0].item()), 0.0)
        self.assertGreater(float(g_gate[1].item()), 0.5)

        # Verify Framework Probe (forward + backward + finite grads) and vs_bench.infer OD tiling
        probe = run_framework_probe(method, patch_size=64, amp_dtype=None, device=torch.device("cpu"))
        self.assertEqual(probe["framework_probe"], "OK")
        self.assertIn("4X", CTUMP_STAIN_VECTORS)
        self.assertIn("10X", CTUMP_STAIN_VECTORS)

        tiled_he = infer(
            method.generator_module().eval(),
            np.full((96, 96, 3), 180, dtype=np.uint8),
            tile_size=64,
            overlap=16,
            halo_pad=8,
            blend_space="od",
            seed_spatial_noise=True,
        )
        self.assertEqual(tiled_he.shape, (96, 96, 3))

    def test_pivot_p2_dcl_unshackled_convnext_invariants_and_probe(self) -> None:
        from tools.vs_bench import infer
        from tools.vs_methods.slot_c.model_losses import (
            SLIDE_WHITE_I0,
            build_slot_c_method,
            simulate_achromatic_destained_tho_fp32,
        )
        from tools.vs_methods.slot_c.train_cli import run_framework_probe

        p2 = build_slot_c_method(
            {
                "method_name": "pivot_p2_dcl",
                "magnification": "4X",
                "base_ch": 16,
                "num_blocks": 3,
                "disc_base_ch": 16,
                "use_pathology_teacher": False,
                "nce_num_queries": 32,
            }
        )
        # 1. Verify 0 ConvTranspose2d, 0 InstanceNorm/BatchNorm/GroupNorm, 0 dilation > 1
        for m in list(p2.generator_module().modules()) + list(p2.dcl_branch.modules()) + list(p2.netD.modules()):
            self.assertNotIsInstance(m, (nn.ConvTranspose2d, nn.InstanceNorm2d, nn.BatchNorm2d, nn.GroupNorm))
            if isinstance(m, nn.Conv2d):
                self.assertEqual(tuple(m.dilation), (1, 1))

        # 2. Verify stride=4 max encoder bottleneck (preserves 4X 5-11 px goblet Nyquist!) & exterior-only glass mask
        x_gob = torch.full((1, 3, 96, 96), -0.05)
        x_gob[:, :, :16, :] = 0.94                  # True exterior slide glass
        x_gob[:, :, 44:52, 44:52] = 0.92            # Interior 8x8 goblet-cell mucin vacuole inside biopsy hull
        head_out, feats, m_ext_glass, _ = p2.netG.forward_with_intermediates(x_gob)
        self.assertEqual(tuple(feats[-1].shape[-2:]), (24, 24))  # 96 / 4 == 24 (stride=4!)
        self.assertGreaterEqual(float(m_ext_glass[:, :, 1:4, 20:60].mean().item()), 0.85)
        self.assertLessEqual(float(m_ext_glass[:, :, 46:50, 46:50].mean().item()), 0.10)  # Unshackled interior vacuole!
        expected_i0 = torch.tensor(SLIDE_WHITE_I0).view(1, 3, 1, 1)
        self.assertLess(float((head_out.rgb_01[:, :, 1:4, 20:60] - expected_i0).abs().mean().item()), 0.02)

        # 3. Verify #310 Note 3: 0.0 px destained anchor is strictly achromatic (R == G == B, 0 RGB color leakage!)
        gt_he = torch.tensor([0.75, 0.38, 0.86], dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 32, 32)
        ref_tho = torch.full((1, 3, 32, 32), 0.72, dtype=torch.float32)
        x_syn_m11, _ = simulate_achromatic_destained_tho_fp32(gt_he, ref_tho, magnification="4X")
        chroma_syn = x_syn_m11.max(dim=1).values - x_syn_m11.min(dim=1).values
        self.assertEqual(float(chroma_syn.max().item()), 0.0)

        # 4. Verify full forward + backward + finite gradients probe & OD tiled inference
        probe = run_framework_probe(p2, patch_size=64, amp_dtype=None, device=torch.device("cpu"))
        self.assertEqual(probe["framework_probe"], "OK")
        tiled = infer(
            p2.generator_module().eval(),
            np.full((96, 96, 3), 180, dtype=np.uint8),
            tile_size=64,
            overlap=16,
            halo_pad=8,
            blend_space="od",
            seed_spatial_noise=True,
        )
        self.assertEqual(tiled.shape, (96, 96, 3))

    def test_full_4module_e2e_data_eval_7gates_and_test_seal(self) -> None:
        from PIL import Image
        import tools.vs_methods.slot_c as slot_c_pkg
        from tools.vs_methods.slot_c.data_eval import (
            SlotCDataConfig,
            assert_not_test_split,
            build_slot_c_train_loader,
            evaluate_slot_c_val,
        )
        from tools.vs_methods.slot_c.model_losses import build_slot_c_method

        # Verify all lazy package exports resolve cleanly
        for sym in slot_c_pkg.__all__:
            self.assertIsNotNone(getattr(slot_c_pkg, sym))

        # Hard TEST split seal (#181/#182)
        with self.assertRaises(PermissionError):
            assert_not_test_split("test")

        # Create synthetic 10X train/val/test patient cohort inside workspace scratch (0 /tmp writes)
        from tools.vs_bench.data import anonymize_patient_id

        data_root = self.work_dir / "synth_cohort" / "10X"
        pat_codes = ("9901", "9902", "9903", "9904", "9905", "9906")
        for idx, pat_code in enumerate(pat_codes):
            tho_dir = data_root / f"{pat_code}-YCT26" / f"{pat_code}-YCT26_THO_A"
            he_dir = data_root / f"{pat_code}-YCT26" / f"{pat_code}-YCT26_A"
            tho_dir.mkdir(parents=True, exist_ok=True)
            he_dir.mkdir(parents=True, exist_ok=True)

            yy, xx = np.mgrid[0:160, 0:160]
            ring = np.exp(-(((np.sqrt((yy - 80) ** 2 + (xx - 80) ** 2) - 38.0) / 14.0) ** 2))
            tho_rgb = np.full((160, 160, 3), 185.0, dtype=np.float32)
            tho_rgb[..., 0] -= 75.0 * ring
            tho_rgb[..., 1] -= 80.0 * ring
            tho_rgb[..., 2] -= 70.0 * ring

            he_rgb = np.full((160, 160, 3), 246.0, dtype=np.float32)
            he_rgb[..., 0] -= 35.0 * ring
            he_rgb[..., 1] -= 115.0 * ring
            he_rgb[..., 2] -= 55.0 * ring
            nuc = ((np.sin(yy * 0.45) * np.cos(xx * 0.45)) > 0.65).astype(np.float32) * ring
            he_rgb[..., 0] -= 85.0 * nuc
            he_rgb[..., 1] -= 95.0 * nuc
            he_rgb[..., 2] -= 35.0 * nuc

            for s_idx in range(2):
                jitter_tho = np.clip(tho_rgb + float(idx * 3 + s_idx), 0, 255).astype(np.uint8)
                jitter_he = np.clip(he_rgb - float(idx * 2 + s_idx), 0, 255).astype(np.uint8)
                Image.fromarray(jitter_tho).save(tho_dir / f"00{idx}{s_idx}.png")
                Image.fromarray(jitter_he).save(he_dir / f"00{idx}{s_idx}.png")

        synth_manifest = self.work_dir / "synth_manifest.json"
        synth_manifest.write_text(
            json.dumps(
                {
                    "split_seed": 2026,
                    "hash_algo": "sha256_12",
                    "splits": {
                        "train": [anonymize_patient_id(c) for c in pat_codes[:3]],
                        "val": [anonymize_patient_id(c) for c in pat_codes[3:5]],
                        "test": [anonymize_patient_id(pat_codes[5])],
                    },
                }
            ),
            encoding="utf-8",
        )

        d_cfg = SlotCDataConfig(
            data_roots=[str(data_root)],
            manifest_path=str(synth_manifest),
            magnification="10X",
            patch_size=64,
            batch_size=2,
            num_workers=0,
            seed=2026,
        )
        loader = build_slot_c_train_loader(d_cfg)
        first_batch = next(iter(loader))
        self.assertEqual(tuple(first_batch["unstained"].shape), (2, 3, 64, 64))
        self.assertEqual(tuple(first_batch["transform_3x3"].shape), (2, 3, 3))

        method = build_slot_c_method(
            {
                "method_name": "stego_dcl_beerlambert",
                "magnification": "10X",
                "base_channels": 16,
                "enable_pathology_teacher": False,
            }
        )
        panel_out = self.work_dir / "panels" / "panel_step_000001.png"
        preds_out = self.work_dir / "val_preds" / "step_000001"
        val_rep = evaluate_slot_c_val(
            generator_ema=method.generator_module().eval(),
            data_roots=[data_root],
            manifest_path=synth_manifest,
            magnification="10X",
            output_panel_path=panel_out,
            export_val_preds_dir=preds_out,
            step=1,
            max_slides=2,
            tile_size=96,
            overlap=32,
            allow_download=False,
            device="cpu",
        )
        self.assertEqual(len(val_rep["gates_7"]), 7)
        self.assertIn("j_rank", val_rep)
        self.assertTrue(panel_out.is_file())
        self.assertEqual(val_rep["exported_val_preds_count"], 2)
        self.assertTrue((preds_out / "val_preds_manifest.json").is_file())
        self.assertEqual(len(list(preds_out.rglob("*.png"))), 2)

    def test_unshackled_dcl_netd_grad_isolation_and_biphasic_separation(self) -> None:
        from tools.vs_methods.slot_c.model_losses import build_slot_c_method

        torch.manual_seed(2026)
        method = build_slot_c_method(
            {
                "method_name": "m3_unshackled_dcl",
                "magnification": "4X",
                "base_ch": 16,
                "disc_base_ch": 16,
                "num_blocks": 2,
                "nce_num_queries": 32,
                "use_pathology_teacher": False,
            }
        )
        batch = {
            "unstained": torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0),
            "he": torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0),
            "split": ["train", "train"],
        }

        # Exact SlotCTrainer sequence: D backward FIRST, then G backward BEFORE opt_d.step()!
        method.zero_grad(set_to_none=True)
        loss_d, d_logs = method.compute_discriminator_step(batch, global_step=1, amp_dtype=None)
        self.assertIsNotNone(loss_d)
        assert loss_d is not None
        loss_d.backward()
        grads_after_d = [
            p.grad.detach().clone() for p in method.discriminator_parameters() if p.grad is not None
        ]
        self.assertGreater(len(grads_after_d), 0)

        loss_g, g_logs = method.compute_generator_step(batch, global_step=1, amp_dtype=None)
        self.assertTrue(torch.isfinite(loss_g))
        loss_g.backward()
        grads_after_d_and_g = [
            p.grad.detach().clone() for p in method.discriminator_parameters() if p.grad is not None
        ]

        # Critical invariant: loss_g.backward() MUST NOT mutate or cancel netD.grad!
        max_drift = max(
            float((ga - gb).abs().max().item()) for ga, gb in zip(grads_after_d, grads_after_d_and_g)
        )
        self.assertEqual(max_drift, 0.0)
        self.assertIn("loss_adv", g_logs)
        self.assertIn("d_logit_fake", d_logs)

    def test_bug_c1_c2_c3_teacher_lunit_gt_goblet_hull_and_10x_unshackled(self) -> None:
        from unittest import mock
        from torchvision import models as tv_models
        from tools.vs_methods.slot_c.model_losses import (
            FrozenPathologyTeacher,
            SLIDE_WHITE_I0,
            build_slot_c_method,
        )

        # [BUG-C1] Verify FrozenPathologyTeacher loads explicit Lunit checkpoint & invokes Colab URL fallback only on /content
        fake_lunit_p = self.work_dir / "bt_rn50_ep200.torch"
        rn_ref = tv_models.resnet50(weights=None)
        torch.save({"state_dict": {f"backbone.{k}": v for k, v in rn_ref.state_dict().items()}}, fake_lunit_p)
        teacher = FrozenPathologyTeacher(enabled=True, allow_download=False, lunit_weights_path=fake_lunit_p)
        self.assertEqual(teacher.loaded_source, "lunit_bt_rn50:bt_rn50_ep200.torch")
        feats = teacher.extract(torch.full((1, 3, 64, 64), 0.5))
        self.assertIsNotNone(feats)

        # Also verify Colab download fallback path when /content exists and allow_download=True (mocked, 0 network!)
        dl_called = []

        def _fake_dl(url: str, dst: str, progress: bool = False) -> None:
            dl_called.append(url)
            shutil.copy2(fake_lunit_p, dst)

        fake_cand = self.work_dir / "missing_bt_rn50.torch"
        dl_target = self.work_dir / "colab_bt_rn50_ep200.torch"
        with (
            mock.patch("tools.vs_methods.slot_c.model_losses.DEFAULT_BT_RN50_WEIGHTS", fake_cand),
            mock.patch("tools.vs_methods.slot_c.model_losses._DEFAULT_LUNIT_WEIGHTS", fake_cand),
            mock.patch("tools.vs_methods.slot_c.model_losses.COLAB_BT_RN50_CANDIDATES", (dl_target,)),
            mock.patch("tools.vs_methods.slot_c.model_losses._COLAB_LUNIT_CANDIDATES", (dl_target,)),
            mock.patch("torch.hub.download_url_to_file", side_effect=_fake_dl),
            mock.patch("tools.vs_methods.slot_c.model_losses.Path") as mock_path_cls,
        ):
            def _path_side_effect(arg):
                if arg == "/content":
                    m = mock.MagicMock()
                    m.is_dir.return_value = True
                    return m
                if arg == "/content/local_weights/bt_rn50_ep200.torch":
                    return dl_target
                return Path(arg)

            mock_path_cls.side_effect = _path_side_effect
            t_colab = FrozenPathologyTeacher(enabled=True, allow_download=True, lunit_weights_path=None)
            self.assertEqual(len(dl_called), 1)
            self.assertTrue(t_colab.loaded_source.startswith("lunit_bt_rn50:"))

        # [BUG-C2] Verify _prepare_clean_gt closes interior 8x8 goblet-cell mucin vacuoles (NOT bleached to I0!)
        # while locking exterior slide glass strictly to SLIDE_WHITE_I0
        m4 = build_slot_c_method(
            {
                "method_name": "m3_unshackled_dcl",
                "magnification": "4X",
                "base_ch": 16,
                "disc_base_ch": 16,
                "num_blocks": 2,
                "nce_num_queries": 32,
                "use_pathology_teacher": False,
            }
        )
        # Stained mucosal tissue [0.62, 0.34, 0.76] with top exterior glass strip & interior 8x8 pale mucin vacuole (0.90)
        y_01 = torch.tensor([0.62, 0.34, 0.76], dtype=torch.float32).view(1, 3, 1, 1).repeat(1, 1, 96, 96)
        y_01[:, :, :14, :] = torch.tensor(SLIDE_WHITE_I0).view(1, 3, 1, 1)
        vac_color = torch.tensor([0.90, 0.87, 0.91], dtype=torch.float32).view(1, 3, 1, 1)
        y_01[:, :, 48:56, 48:56] = vac_color
        gt_wb_01, _, conc_gt, m_hull_gt = m4._prepare_clean_gt(y_01 * 2.0 - 1.0)
        self.assertLessEqual(float(m_hull_gt[:, :, 1:4, 20:60].mean().item()), 0.10)  # Exterior glass excluded
        self.assertGreaterEqual(float(m_hull_gt[:, :, 50:54, 50:54].mean().item()), 0.90)  # Interior goblet vacuole preserved!
        self.assertGreater(float(conc_gt[:, :, 50:54, 50:54].sum(dim=1).mean().item()), 0.01)  # Not artificially zeroed to I0!

        # [BUG-C3 + 10X Unshackled] Verify 10X UnshackledConvNeXtDCLMethod forward+backward+R1 probe
        m10 = build_slot_c_method(
            {
                "method_name": "m3_unshackled_dcl",
                "magnification": "10X",
                "base_ch": 16,
                "disc_base_ch": 16,
                "num_blocks": 2,
                "nce_num_queries": 32,
                "use_pathology_teacher": False,
            }
        )
        b10 = {
            "unstained": torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0),
            "he": (y_01[:, :, :64, :64].repeat(2, 1, 1, 1) * 2.0 - 1.0),
            "split": ["train", "train"],
        }
        ld10, dlogs10 = m10.compute_discriminator_step(b10, global_step=16, amp_dtype=None)
        assert ld10 is not None
        self.assertTrue(torch.isfinite(ld10))
        self.assertLess(dlogs10["loss_d_r1"], 100.0)  # Mean-normalized R1 (no 327,680x sum explosion!)
        lg10, _ = m10.compute_generator_step(b10, global_step=16, amp_dtype=None)
        self.assertTrue(torch.isfinite(lg10))
        lg10.backward()

    def test_v21_asymmetric_counterstain_no_slate_grey_and_focus_gate_mtf(self) -> None:
        from tools.vs_methods.slot_c.model_losses import (
            FreeCTUMPODHead,
            SLIDE_WHITE_I0,
            build_slot_c_method,
        )

        head = FreeCTUMPODHead(in_ch=16, magnification="10X").eval()
        with torch.no_grad():
            head.net[0].weight.zero_()
            head.net[0].bias.zero_()
            head.net[-1].weight.zero_()
            # Force moderate C_H (~0.32) with suppressed raw C_E (-8.0 -> ~0.0): the exact v2 slate-grey failure mode!
            head.net[-1].bias.copy_(torch.tensor([-0.92, -8.0, 0.0, 0.0, 0.0]))

        feat_zero = torch.zeros(1, 16, 32, 32)
        m_ext_zero = torch.zeros(1, 1, 32, 32)
        m_solid_one = torch.ones(1, 1, 32, 32)
        m_solid_cavity = torch.zeros(1, 1, 32, 32)

        # 1. On solid parenchyma, asymmetric Eosin counterstain floor lifts C_E >= 0.14 (warm green dip R > G + 0.04, 0 slate-grey!)
        out_solid = head(feat_zero, m_ext_glass=m_ext_zero, m_solid=m_solid_one)
        self.assertGreaterEqual(float(out_solid.c_e.mean().item()), 0.14)
        self.assertGreater(float((out_solid.rgb_01[:, 0] - out_solid.rgb_01[:, 1]).mean().item()), 0.04)

        # 2. Inside clear lumen / 4X goblet vacuole (m_solid == 0), floor turns OFF -> pearl-white cavity!
        with torch.no_grad():
            head.net[-1].bias.copy_(torch.tensor([-8.0, -8.0, 0.0, 0.0, 0.0]))
        out_cav = head(feat_zero, m_ext_glass=m_ext_zero, m_solid=m_solid_cavity)
        self.assertLess(float((out_cav.c_h + out_cav.c_e).mean().item()), 0.02)
        expected_i0 = torch.tensor(SLIDE_WHITE_I0).view(1, 3, 1, 1)
        self.assertLess(float((out_cav.rgb_01 - expected_i0).abs().mean().item()), 0.015)

        # 3. At royal indigo chromatin peak (C_H >= 1.1), Eosin floor shuts OFF (< 0.01) & Eosin ceiling caps <= 1.16 (Playbook V2)
        with torch.no_grad():
            head.net[-1].bias.copy_(torch.tensor([1.25, -8.0, 0.0, 0.0, 0.0]))
        out_nuc = head(feat_zero, m_ext_glass=m_ext_zero, m_solid=m_solid_one)
        self.assertGreater(float(out_nuc.c_h.mean().item()), 1.0)
        self.assertLess(float(out_nuc.c_e.mean().item()), 0.01)

        with torch.no_grad():
            head.net[-1].bias.copy_(torch.tensor([-8.0, 20.0, 0.0, 0.0, 0.0]))
        out_eos_sat = head(feat_zero, m_ext_glass=m_ext_zero, m_solid=m_solid_one)
        self.assertLessEqual(float(out_eos_sat.c_e.max().item()), 1.16)

        # 4. Defocus MTF damping (focus_gate=0 vs focus_gate=1) damps high-frequency hallucination (< 0.35x HF energy -> G5 PASS!)
        head_hf = FreeCTUMPODHead(in_ch=16, magnification="10X").eval()
        feat_chk = torch.zeros(1, 16, 48, 48)
        feat_chk[:, :, ::2, ::2] = 3.5
        feat_chk[:, :, 1::2, 1::2] = -3.5
        out_sharp = head_hf(feat_chk, m_ext_glass=torch.zeros(1, 1, 48, 48), focus_gate=torch.ones(1, 1, 48, 48))
        out_blur = head_hf(feat_chk, m_ext_glass=torch.zeros(1, 1, 48, 48), focus_gate=torch.zeros(1, 1, 48, 48))
        hf_sharp = float((out_sharp.c_h[:, :, :, 1:] - out_sharp.c_h[:, :, :, :-1]).pow(2).mean().item())
        hf_blur = float((out_blur.c_h[:, :, :, 1:] - out_blur.c_h[:, :, :, :-1]).pow(2).mean().item())
        self.assertLess(hf_blur, 0.35 * max(hf_sharp, 1e-8))

        # 5. Strict=True state_dict warm-resume compatibility + end-to-end 10X & 4X generator/loss check
        m10 = build_slot_c_method(
            {
                "method_name": "m3_unshackled_dcl",
                "magnification": "10X",
                "base_ch": 16,
                "disc_base_ch": 16,
                "num_blocks": 2,
                "nce_num_queries": 32,
                "use_pathology_teacher": False,
            }
        )
        sd = m10.netG.state_dict()
        self.assertNotIn("head.mtf_g24_1d", sd)
        m10.netG.load_state_dict(sd, strict=True)


if __name__ == "__main__":
    unittest.main()
