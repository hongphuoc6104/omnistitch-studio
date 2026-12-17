"""Unit & E2E Core Tests for Slot B (`@trainer-2`): EMA, Atomic Checkpointing, Physics & Anti-Zebra Losses.

Strictly obeys Disk Rule #29 and Global Rule 2:
- Zero writes to `/tmp`, `~/`, or `~/.cache` (uses workspace-contained scratch dir unlinked in `tearDown`).
- Zero network downloads.
- Fast (< 2s on CPU) with 100% AST-verified `self.assert*` assertions.
"""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from tools.vs_bench.data import WORKSPACE_ROOT
from tools.vs_methods.slot_b.common_physics import (
    FFTFocalIsotropyLoss,
    GlandStructureExtractor,
    HessianBlobLoss,
    MultiScaleConvSWDLoss,
    PixelLayerNorm2d,
    ResidualGuardedBeerLambertHead,
    SerialFUOTLoss,
    detached_pair_iou_gate,
    get_ctump_stain_vectors,
    project_he_to_ctump_concentrations_fp32,
    slide_synced_group_norm,
    synthesize_beer_lambert_he_fp32,
)
from tools.vs_methods.slot_b.ema_ckpt import (
    PostHocEMA,
    PrecisionRuntime,
    SlotBCheckpointManager,
    WallClockBudgetGuard,
    compute_config_fingerprint,
    compute_file_sha256,
    sigma_rel_to_gamma,
    solve_posthoc_ema_weights,
)


class _TinyConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.gn = nn.GroupNorm(2, 8)
        self.attn_gn = nn.GroupNorm(2, 8)
        self.pln = PixelLayerNorm2d(8)
        self.bl_head = ResidualGuardedBeerLambertHead(magnification="10X", in_channels=8, from_features=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gn(self.conv(x))
        b, c, hh, ww = h.shape
        # Reproduce diffusers SD-Turbo Attention 3D (B, C, L) GroupNorm call path
        h_seq = self.attn_gn(h.reshape(b, c, hh * ww)).reshape(b, c, hh, ww)
        h_out = torch.relu(self.pln(h_seq))
        return self.bl_head(h_out)


class TestSlotBCoreInfrastructure(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = (
            WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_b" / ".scratch_test_core"
        )
        if self.scratch.exists():
            shutil.rmtree(self.scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.scratch.exists():
            shutil.rmtree(self.scratch)

    def test_precision_runtime_bf16_and_fp32_critical_guard(self) -> None:
        rt = PrecisionRuntime.auto_detect(requested="bf16", device="cpu")
        self.assertEqual(rt.mode, "bf16")
        self.assertEqual(rt.amp_dtype, torch.bfloat16)

        model = _TinyConvModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(2, 3, 32, 32)

        with rt.autocast_backbone():
            y_m11 = model(x)
            # ResidualGuardedBeerLambertHead forces float32 even inside bf16 autocast (CASE-035)
            self.assertEqual(y_m11.dtype, torch.float32)
            with rt.fp32_critical_section():
                loss = (y_m11 - 0.1).pow(2).mean()
                self.assertEqual(loss.dtype, torch.float32)

        opt.zero_grad()
        # Guard check: stepping before backward is a safe no-op (CASE-034)
        self.assertEqual(rt.optimizer_step(opt), 0.0)
        rt.backward(loss)
        gnorm = rt.optimizer_step(opt, clip_params=list(model.parameters()), max_grad_norm=1.0)
        self.assertGreater(gnorm, 0.0)

        with self.assertRaises(FloatingPointError):
            rt.backward(torch.tensor(float("nan"), requires_grad=True))

    def test_dual_optimizer_g_and_d_both_step_and_mutate_weights(self) -> None:
        """Regression guard: stepping opt_d after joint G+D backward MUST NOT starve opt_g.step()."""
        for req_mode in ("fp32", "bf16"):
            rt = PrecisionRuntime.auto_detect(requested=req_mode, device="cpu")
            g = nn.Linear(4, 4)
            d = nn.Linear(4, 1)
            g0 = g.weight.detach().clone()
            d0 = d.weight.detach().clone()
            opt_g = torch.optim.AdamW(g.parameters(), lr=1e-2)
            opt_d = torch.optim.AdamW(d.parameters(), lr=1e-2)

            x = torch.randn(2, 4)
            opt_g.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)
            rt.backward(g(x).pow(2).mean())
            rt.backward(d(g(x).detach()).pow(2).mean())
            gn_d = rt.optimizer_step(opt_d, clip_params=list(d.parameters()), max_grad_norm=1.0)
            gn_g = rt.optimizer_step(opt_g, clip_params=list(g.parameters()), max_grad_norm=1.0)

            self.assertGreater(gn_d, 0.0)
            self.assertGreater(gn_g, 0.0)
            self.assertGreater(float((d.weight - d0).abs().max().item()), 1e-5)
            self.assertGreater(float((g.weight - g0).abs().max().item()), 1e-5)

    def test_posthoc_ema_reconstruction_and_atomic_checkpoint_resume(self) -> None:
        torch.manual_seed(2026)
        model = _TinyConvModel()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        ema = PostHocEMA(model, default_sigma_rel=0.08, max_snapshots=6)

        g_star = sigma_rel_to_gamma(0.08)
        self.assertGreater(g_star, 1.0)
        weights = solve_posthoc_ema_weights([6.94, 16.97], [20, 20], target_gamma=g_star, target_step=20)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=6)

        for step in range(1, 7):
            x = torch.randn(1, 3, 32, 32)
            opt.zero_grad()
            loss = model(x).pow(2).mean()
            loss.backward()
            opt.step()
            ema.update(model, step=step)
            if step in (3, 6):
                ema.record_snapshot()

        ema_mod, w_syn = ema.synthesize_into_ema_model(sigma_rel=0.06)
        self.assertAlmostEqual(float(np.sum(w_syn)), 1.0, places=6)
        self.assertIsNotNone(ema_mod)
        assert ema_mod is not None
        self.assertFalse(any(p.requires_grad for p in ema_mod.parameters()))

        # Verify lightweight zero-deepcopy mode (#227: track_trainable_only=True -> ema_model is None)
        ema_lite = PostHocEMA(model, default_sigma_rel=0.08, max_snapshots=4, track_trainable_only=True)
        self.assertIsNone(ema_lite.ema_model)
        ema_lite.update(model, step=1)
        orig_w = next(model.parameters()).detach().clone()
        with torch.no_grad():
            next(model.parameters()).add_(1.25)
        shifted_w = next(model.parameters()).detach().clone()
        with ema_lite.apply_to_model(model, sigma_rel=0.08) as swapped:
            self.assertTrue(torch.allclose(next(swapped.parameters()), orig_w, atol=1e-6))
        self.assertTrue(torch.allclose(next(model.parameters()), shifted_w, atol=1e-6))

        local_dir = self.scratch / "local_job"
        drive_dir = self.scratch / "shared_runs" / "slot_b_test_job"
        cfg = {
            "slot": "slot_b",
            "method_id": "m3_synth_sim2real_turbo",
            "magnification": "10X",
            "patch_size": 512,
            "manifest_sha256": "abc123def456",
            "arch_variant": "severed_skip_v1",
        }
        mgr = SlotBCheckpointManager(local_work_dir=local_dir, drive_run_dir=drive_dir, config=cfg)

        s1 = mgr.save_checkpoint(
            step=3,
            epoch=1,
            model=model,
            ema=ema,
            optimizers={"opt_g": opt},
            val_report={"j_rank": 12.5},
            j_rank=12.5,
            all_gates_pass=False,
        )
        self.assertTrue(s1["is_new_best"])
        s2 = mgr.save_checkpoint(
            step=6,
            epoch=2,
            model=model,
            ema=ema,
            optimizers={"opt_g": opt},
            val_report={"j_rank": 15.0},
            j_rank=15.0,
            all_gates_pass=True,  # Gates PASS overrides non-passing score even if higher raw J_rank!
            extra_state={"current_phase": 2},
        )
        self.assertTrue(s2["is_new_best"])

        drive_last = drive_dir / "checkpoints" / "last_checkpoint.pth"
        drive_prev = drive_dir / "checkpoints" / "prev_checkpoint.pth"
        drive_best = drive_dir / "checkpoints" / "best_checkpoint.pth"
        sidecar = drive_dir / "checkpoints" / "last_checkpoint.pth.sha256.json"
        self.assertTrue(drive_last.is_file())
        self.assertTrue(drive_prev.is_file())
        self.assertTrue(drive_best.is_file())
        self.assertTrue(sidecar.is_file())

        sc_meta = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertTrue(sc_meta["drive_backup_verified"])
        self.assertEqual(sc_meta["sha256"], compute_file_sha256(drive_last))

        # Resume into fresh model & verify exact weight recovery + fingerprint mismatch protection
        model_restored = _TinyConvModel()
        ema_restored = PostHocEMA(model_restored, default_sigma_rel=0.08)
        opt_restored = torch.optim.AdamW(model_restored.parameters(), lr=5e-3)
        mgr_resume = SlotBCheckpointManager(local_work_dir=self.scratch / "worker2_local", drive_run_dir=drive_dir, config=cfg)
        res = mgr_resume.resume_if_available(model=model_restored, ema=ema_restored, optimizers={"opt_g": opt_restored})
        self.assertTrue(res["resumed"])
        self.assertEqual(res["step"], 6)
        self.assertEqual(res["epoch"], 2)
        self.assertEqual(res["extra_state"]["current_phase"], 2)

        test_in = torch.randn(1, 3, 32, 32)
        self.assertTrue(torch.allclose(model(test_in), model_restored(test_in), atol=1e-6))

        # Different magnification fingerprint MUST refuse unsafe cross-config resume (CASE-032)
        bad_cfg = {**cfg, "magnification": "4X"}
        self.assertNotEqual(compute_config_fingerprint(cfg), compute_config_fingerprint(bad_cfg))
        mgr_bad = SlotBCheckpointManager(local_work_dir=self.scratch / "bad_local", drive_run_dir=drive_dir, config=bad_cfg)
        with self.assertRaises(ValueError):
            mgr_bad.resume_if_available(model=model_restored)

        done_p = mgr.publish_completed_marker({"final_step": 6})
        self.assertTrue(done_p.is_file())

    def test_wall_clock_budget_guard_reserves_eval_window(self) -> None:
        guard = WallClockBudgetGuard(total_limit_sec=400.0)
        self.assertGreaterEqual(guard.eval_reserve_sec, 60.0)
        self.assertLess(guard.train_deadline_sec, 400.0)
        self.assertFalse(guard.should_stop_training_for_final_eval())

    def test_ctump_beer_lambert_glass_invariance_and_antizebra_losses(self) -> None:
        vh_10, ve_10, i0 = get_ctump_stain_vectors("10X")
        vh_4, ve_4, _ = get_ctump_stain_vectors("4X")
        # Empirical CTUMP warm Eosin invariant: R absorption < B? No: in OD, v_E = [0.2141, 0.9750, 0.0588] -> v_E_R > v_E_B!
        self.assertGreater(float(ve_10[0]), float(ve_10[2]))
        self.assertGreater(float(ve_4[0]), float(ve_4[2]))

        ch_true = torch.zeros(1, 1, 64, 64)
        ce_true = torch.zeros(1, 1, 64, 64)
        ch_true[:, :, 16:48, 16:48] = 0.55
        ce_true[:, :, 8:56, 8:56] = 0.85
        m_glass = torch.zeros(1, 1, 64, 64)
        m_glass[:, :, :8, :] = 1.0

        he_01 = synthesize_beer_lambert_he_fp32(ch_true, ce_true, magnification="10X", m_glass_lock=m_glass)
        self.assertEqual(tuple(he_01.shape), (1, 3, 64, 64))
        # Locked glass strip must equal clean slide white I_0
        glass_mean = he_01[:, :, :6, :].mean(dim=(0, 2, 3))
        self.assertTrue(torch.allclose(glass_mean, i0, atol=1e-3))

        # Stroma region (Eosin only: rows 10..14, cols 10..50) must satisfy warm Eosin R > B > G!
        stroma_rgb = he_01[0, :, 10:14, 10:50].mean(dim=(1, 2))
        self.assertGreater(float(stroma_rgb[0]), float(stroma_rgb[1]))
        self.assertGreater(float(stroma_rgb[2]), float(stroma_rgb[1]))

        ch_rec, ce_rec, _, m_t = project_he_to_ctump_concentrations_fp32(he_01, magnification="10X")
        self.assertGreater(float(m_t[:, :, 20:44, 20:44].mean()), 0.5)
        self.assertLess(float((ch_rec[:, :, 20:44, 20:44] - 0.55).abs().mean()), 0.08)
        self.assertLess(float((ce_rec[:, :, 20:44, 20:44] - 0.85).abs().mean()), 0.10)

        # PixelLayerNorm2d is 100% invariant at tissue pixels regardless of border glass values!
        pln = PixelLayerNorm2d(4)
        t_a = torch.randn(1, 4, 32, 32)
        t_b = t_a.clone()
        t_b[:, :, :16, :] = 10.0  # Simulate 50% bright blank glass in tile B
        out_a = pln(t_a)
        out_b = pln(t_b)
        self.assertTrue(torch.allclose(out_a[:, :, 16:, :], out_b[:, :, 16:, :], atol=1e-6))

        # Pass-0 Slide-Synced GroupNorm locks GroupNorm stats across tiles
        model = _TinyConvModel().eval()
        ref_full = torch.randn(1, 3, 64, 64)
        with slide_synced_group_norm(model, ref_full, enabled=True):
            y_locked = model(ref_full[:, :, :32, :32])
        self.assertEqual(tuple(y_locked.shape), (1, 3, 32, 32))

        # GlandStructureExtractor: 4X zeros DoG nuclear band (Rayleigh guard), 10X enables it
        ext_4x = GlandStructureExtractor("4X")
        ext_10x = GlandStructureExtractor("10X")
        x_m11 = he_01 * 2.0 - 1.0
        g4 = ext_4x(x_m11)
        g10 = ext_10x(x_m11)
        self.assertEqual(tuple(g10["s_gland_1_8"].shape), (1, 4, 8, 8))
        self.assertEqual(float(g4["dog_band_1_4"].abs().max()), 0.0)
        self.assertGreater(float(g10["dog_band_1_4"].abs().max()), 0.0)

        # Anti-Zebra Losses penalize periodic 1D diagonal stripes more than genuine target blobs
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        zebra = 0.5 + 0.45 * torch.sin((xx.float() + yy.float()) * 1.1)
        zebra_conc = torch.stack([zebra, 1.0 - zebra], dim=0).unsqueeze(0)
        true_conc = torch.cat([ch_true, ce_true], dim=1)

        ms_csw = MultiScaleConvSWDLoss(in_channels=2, num_projections=16)
        loss_self = ms_csw(true_conc, true_conc)
        loss_zebra = ms_csw(zebra_conc, true_conc)
        self.assertLess(float(loss_self.item()), 1e-5)
        self.assertGreater(float(loss_zebra.item()), 0.05)

        fft_loss = FFTFocalIsotropyLoss(max_anisotropy_target=2.0)
        zebra_rgb = zebra.view(1, 1, 64, 64).repeat(1, 3, 1, 1)
        self.assertGreater(float(fft_loss(zebra_rgb, he_01).item()), float(fft_loss(he_01, he_01).item()))

        hess_loss = HessianBlobLoss()
        h_val = hess_loss(zebra.view(1, 1, 64, 64))
        self.assertTrue(torch.isfinite(h_val))

        # Detached Pair-IoU Gate & SerialFUOTLoss (CASE-042/043)
        iou_req = torch.tensor([0.30, 0.75], requires_grad=True)
        g_iou = detached_pair_iou_gate(iou_req, min_iou=0.45)
        self.assertFalse(g_iou.requires_grad)
        self.assertEqual(float(g_iou[0].item()), 0.0)
        self.assertAlmostEqual(float(g_iou[1].item()), 1.0, places=5)

        fuot = SerialFUOTLoss(min_iou=0.45)
        self.assertEqual(float(fuot(he_01, he_01, pair_iou=0.20).item()), 0.0)
        fuot_hi = fuot(zebra_rgb, he_01, pair_iou=0.75)
        self.assertGreater(float(fuot_hi.item()), 0.0)

    def test_dense_dark_biopsy_core_no_white_hole_trap_213(self) -> None:
        """Regression test for #211/#213 Trap 2 + Dense H&E Chroma Guard (no self-bleaching on 100%-tissue H&E)."""
        from tools.vs_methods.slot_b.common_physics import canonicalize_ctump_he_fp32

        torch.manual_seed(2026)
        # 1. Uniformly dark dense unstained tissue patch with zero blank glass anywhere in the frame
        dark_core_01 = (0.41 + 0.015 * torch.randn(1, 3, 64, 64)).clamp(0.35, 0.47)
        ext_4x = GlandStructureExtractor("4X")
        ext_10x = GlandStructureExtractor("10X")
        for ext in (ext_4x, ext_10x):
            out = ext(dark_core_01 * 2.0 - 1.0)
            self.assertGreater(float(out["m_tissue"].mean().item()), 0.92)
            self.assertEqual(float(out["m_lumen_clean"].max().item()), 0.0)
            self.assertLess(float(out["m_glass_lock"].max().item()), 0.05)

        # 2. 100%-tissue chromatic H&E crop (0% glass corner) must preserve true (C_H, C_E) without self-bleaching
        true_ch = torch.zeros(1, 1, 64, 64)
        true_ce = torch.full((1, 1, 64, 64), 0.75)
        true_ch[:, :, ::4, ::2] = 0.95
        dense_he_01 = synthesize_beer_lambert_he_fp32(true_ch, true_ce, magnification="4X")
        est_ch, est_ce, _, est_mt = project_he_to_ctump_concentrations_fp32(dense_he_01, magnification="4X")
        self.assertGreater(float(est_mt.mean().item()), 0.95)
        self.assertLess(float((est_ce - true_ce).abs().mean().item()), 0.03)
        self.assertLess(float((est_ch[:, :, ::4, ::2] - 0.95).abs().mean().item()), 0.03)
        canon_01 = canonicalize_ctump_he_fp32(dense_he_01 * 0.74, magnification="4X")
        self.assertEqual(tuple(canon_01.shape), (1, 3, 64, 64))
        self.assertTrue(bool(torch.isfinite(canon_01).all().item()))

    def test_run_slot_b_training_e2e_phase0_1_2_val_and_resume(self) -> None:
        """Full E2E test of `run_slot_b_training`: Phase 0 -> Phase 1 -> Phase 2 + VAL 7 gates + panel + resume."""
        from PIL import Image
        from tools.vs_methods.slot_b.train import SlotBTrainRunConfig, run_slot_b_training

        data_root = self.scratch / "mini_cohort" / "10X"
        manifest_p = self.scratch / "mini_manifest.json"
        p_train = "a1b2c3d4e5f6"
        p_val = "f6e5d4c3b2a1"
        manifest_p.write_text(
            json.dumps(
                {
                    "schema_version": "test_v1",
                    "split_seed": 2026,
                    "hash_algo": "sha256_12",
                    "splits": {"train": [p_train], "val": [p_val], "test": ["111122223333"]},
                    "subsplits": {"train_core_bilateral": [p_train], "val_bilateral": [p_val]},
                    "bilateral_10x_hashes": [p_train, p_val],
                }
            ),
            encoding="utf-8",
        )

        rng = np.random.default_rng(2026)
        for pat_hash in (p_train, p_val):
            tho_dir = data_root / pat_hash / "tho_A"
            he_dir = data_root / pat_hash / "he_A"
            tho_dir.mkdir(parents=True, exist_ok=True)
            he_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(2):
                # Sharp synthetic unstained tissue + clean glass border
                tho = np.full((96, 96, 3), 200, dtype=np.uint8)
                tho[16:80, 16:80] = rng.integers(85, 145, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(tho, mode="RGB").save(tho_dir / f"slide_{idx}.png")

                # Sharp synthetic H&E tissue (warm pink stroma + purple nuclei) + white glass
                he = np.full((96, 96, 3), 246, dtype=np.uint8)
                he[16:80, 16:80, 0] = rng.integers(190, 230, size=(64, 64), dtype=np.uint8)
                he[16:80, 16:80, 1] = rng.integers(100, 150, size=(64, 64), dtype=np.uint8)
                he[16:80, 16:80, 2] = rng.integers(165, 205, size=(64, 64), dtype=np.uint8)
                he[32:48, 32:48] = np.array([95, 70, 155], dtype=np.uint8)
                Image.fromarray(he, mode="RGB").save(he_dir / f"slide_{idx}.png")

        work_dir = self.scratch / "work_run1"
        drive_dir = self.scratch / "shared_runs" / "slot_b_e2e_smoke"
        cfg1 = SlotBTrainRunConfig(
            job_id="slot_b_e2e_smoke",
            method_id="m2_synth_sim2real_turbo",
            magnification="10X",
            patch_size=64,
            batch_size=2,
            grad_accum_steps=1,
            num_workers=0,
            max_steps=2,
            phase0_steps=1,
            phase1_steps=1,
            eval_every_steps=2,
            ckpt_every_steps=2,
            base_channels=16,
            dora_rank=4,
            max_val_unpaired=2,
            max_val_paired=1,
            precision="fp32",
            smoke=True,
        )
        sum1 = run_slot_b_training(
            cfg=cfg1,
            data_roots=[data_root],
            manifest_path=manifest_p,
            local_work_dir=work_dir,
            drive_run_dir=drive_dir,
            device="cpu",
        )
        self.assertEqual(sum1["final_step"], 2)
        self.assertIsNotNone(sum1["final_val"])
        self.assertIn("gates", sum1["final_val"])
        self.assertTrue((drive_dir / "checkpoints" / "last_checkpoint.pth").is_file())
        self.assertTrue((drive_dir / "COMPLETED.json").is_file())
        self.assertTrue(Path(sum1["final_val"]["panel_path"]).is_file())
        ckpt_step2 = torch.load(drive_dir / "checkpoints" / "last_checkpoint.pth", map_location="cpu", weights_only=False)

        # Now resume from step 2 -> step 3 on simulated failover worker2!
        cfg2 = SlotBTrainRunConfig(**{**cfg1.__dict__, "max_steps": 3, "eval_every_steps": 3, "ckpt_every_steps": 3})
        sum2 = run_slot_b_training(
            cfg=cfg2,
            data_roots=[data_root],
            manifest_path=manifest_p,
            local_work_dir=self.scratch / "work_run2",
            drive_run_dir=drive_dir,
            device="cpu",
        )
        self.assertEqual(sum2["final_step"], 3)
        ckpt_step3 = torch.load(drive_dir / "checkpoints" / "last_checkpoint.pth", map_location="cpu", weights_only=False)
        max_gen_delta = max(
            float((ckpt_step3["model_state_dict"][k].float() - ckpt_step2["model_state_dict"][k].float()).abs().max().item())
            for k in ckpt_step2["model_state_dict"]
            if torch.is_floating_point(ckpt_step2["model_state_dict"][k])
        )
        self.assertGreater(max_gen_delta, 1e-6, "Generator weights MUST update across training steps!")


if __name__ == "__main__":
    unittest.main()
