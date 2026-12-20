"""Unit tests for Turing SM=7.5 FP16+GradScaler auto-selection, grad_accum_steps, and Host-RAM safety."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn

from trust_histology.common import (
    OrthogonalPathologyProjectedDiscriminator,
    R3GANFoundationLossEngine,
    _select_cuda_amp_dtype,
)
from trust_histology.track_b_sim2real.models import GRN
from trust_histology.track_b_sim2real.trainer import (
    RealPublicGIPanopticSampler,
    TrackBConfig,
    TrackBTrainer,
    _BoundedUInt8FrameCache,
    build_arg_parser as build_track_b_arg_parser,
)
from trust_histology.track_c_foundation.cgen_trainer import (
    DryBridgeCGenConfig,
    DryBridgeCGenTrainer,
    build_cgen_arg_parser,
    run_cgen_cli,
)
from trust_histology.track_c_foundation.trainer import _TrackCBoundedUInt8Cache


class _RecordingCPUScaler:
    """CPU-testable GradScaler stand-in that verifies exact scale -> unscale_ -> step -> update order."""

    def __init__(self, scale_factor: float = 1024.0) -> None:
        self.scale_factor = float(scale_factor)
        self.events: list[str] = []
        self._unscaled_opts: set[int] = set()

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        self.events.append("scale")
        return loss * self.scale_factor

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        oid = id(optimizer)
        if oid in self._unscaled_opts:
            raise RuntimeError("unscale_() called twice before update() on same optimizer")
        self._unscaled_opts.add(oid)
        self.events.append("unscale")
        inv = 1.0 / self.scale_factor
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad.mul_(inv)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        if id(optimizer) not in self._unscaled_opts:
            self.unscale_(optimizer)
        self.events.append("step")
        optimizer.step()

    def update(self) -> None:
        self.events.append("update")
        self._unscaled_opts.clear()

    def state_dict(self) -> dict[str, float]:
        return {"scale": self.scale_factor}

    def load_state_dict(self, sd: dict[str, float]) -> None:
        self.scale_factor = float(sd.get("scale", self.scale_factor))


class TestSelectCudaAmpDtype(unittest.TestCase):
    """Verify hardware-capability AMP auto-selection (SM >= 8 BF16 vs SM < 8 FP16+GradScaler)."""

    def test_capability_override_selection(self) -> None:
        # Turing Tesla T4 (SM=7.5) & Volta (SM=7.0) -> FP16 + GradScaler
        self.assertEqual(_select_cuda_amp_dtype(capability=(7, 5)), (torch.float16, True))
        self.assertEqual(_select_cuda_amp_dtype(capability=(7, 0)), (torch.float16, True))
        self.assertEqual(_select_cuda_amp_dtype(capability=(6, 1)), (torch.float16, True))

        # Ampere (8.0), Ada (8.9), Hopper (9.0), Blackwell (12.0) -> BF16 without GradScaler
        self.assertEqual(_select_cuda_amp_dtype(capability=(8, 0)), (torch.bfloat16, False))
        self.assertEqual(_select_cuda_amp_dtype(capability=(8, 9)), (torch.bfloat16, False))
        self.assertEqual(_select_cuda_amp_dtype(capability=(9, 0)), (torch.bfloat16, False))
        self.assertEqual(_select_cuda_amp_dtype(capability=(12, 0)), (torch.bfloat16, False))

    def test_cpu_and_mocked_cuda_device_selection(self) -> None:
        self.assertEqual(_select_cuda_amp_dtype(torch.device("cpu")), (torch.float32, False))

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        ):
            self.assertEqual(_select_cuda_amp_dtype(torch.device("cuda")), (torch.float16, True))

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 6)),
        ):
            self.assertEqual(_select_cuda_amp_dtype(torch.device("cuda")), (torch.bfloat16, False))

        self.assertIn("expandable_segments:True", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))


class TestR3GANFP16ScalerAndGradAccum(unittest.TestCase):
    """Verify FP16+GradScaler execution, FP32 lazy R1/R2, and grad_accum_steps in R3GAN engine."""

    def test_r3gan_fp16_scaler_and_accum_steps(self) -> None:
        torch.manual_seed(7501)
        disc = OrthogonalPathologyProjectedDiscriminator(
            backbone="kaiko_vitb8",
            include_haar_hf=True,
            include_patch_s1=True,
            dual_scale=False,
            shift_jitter=3,
            proj_ch=32,
            mock_backbone=True,
        )
        engine = R3GANFoundationLossEngine(
            disc=disc,
            lr_d=7.5e-5,
            reg_every=2,
            r3_burn_in=0,
            r3_ramp=10,
            swd_num_proj=16,
            swd_num_quantiles=16,
            use_amp=True,
        )
        # Simulate SM=7.5 GradScaler path deterministically on CPU
        rec_scaler = _RecordingCPUScaler(scale_factor=512.0)
        engine.scaler_d = rec_scaler  # type: ignore[assignment]
        engine.amp_dtype = torch.float16
        engine.use_grad_scaler = True

        real_a = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        fake_a = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        real_b = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        fake_b = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)

        with mock.patch.object(engine, "_sync_amp_state", return_value=(False, torch.float16, True)):
            # Micro-step 0 of 2 on reg step=2: must scale+backward ONLY (no unscale/step/R1R2 yet)
            w_before = disc.feat_heads[0].conv1.weight_orig.detach().clone()
            logs_m0 = engine.d_step(real_a, fake_a, step=2, grad_clip=5.0, micro_step=0, accum_steps=2)
            self.assertEqual(logs_m0["reg_applied"], 0.0)
            self.assertEqual(rec_scaler.events, ["scale"])
            self.assertTrue(torch.equal(w_before, disc.feat_heads[0].conv1.weight_orig.detach()))

            # Micro-step 1 of 2 on reg step=2: must unscale -> clip -> step -> update AND run FP32 R1/R2
            logs_m1 = engine.d_step(real_b, fake_b, step=2, grad_clip=5.0, micro_step=1, accum_steps=2)
            self.assertEqual(logs_m1["reg_applied"], 1.0)
            self.assertGreater(logs_m1["gp_total"], 0.0)
            self.assertEqual(rec_scaler.events, ["scale", "scale", "unscale", "step", "update"])
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in logs_m1.values()))
            self.assertFalse(torch.equal(w_before, disc.feat_heads[0].conv1.weight_orig.detach()))

            # Verify all trainable params and grads remain strictly finite
            for p in disc.trainable_parameters():
                self.assertTrue(bool(torch.isfinite(p).all().item()))
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()))


class TestTrackCGenFP16AndGradAccum(unittest.TestCase):
    """Verify DryBridgeCGenTrainer FP16+GradScaler unscale/step path and grad_accum_steps >= 2."""

    def test_cgen_cli_parser_and_grad_accum_training(self) -> None:
        parser = build_cgen_arg_parser()
        args = parser.parse_args(["--grad-accum-steps", "3", "--batch-size", "6"])
        self.assertEqual(args.grad_accum_steps, 3)
        self.assertEqual(args.batch_size, 6)

        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_cgen_cli(
                [
                    "--smoke-test",
                    "--no-pretrained-teachers",
                    "--grad-accum-steps",
                    "2",
                    "--out-dir",
                    tmpdir,
                ]
            )
            self.assertEqual(res["final_step"], 3)
            self.assertEqual(res["last_metrics"]["grad_accum_steps"], 2.0)
            self.assertEqual(res["last_metrics"]["effective_batch_size"], 4.0)
            self.assertTrue(Path(res["wiseft_checkpoint"]).is_file())
            self.assertTrue(
                all(torch.isfinite(torch.tensor(v)).item() for v in res["last_metrics"].values())
            )

    def test_cgen_fp16_grad_scaler_step_sequence_and_finite_grads(self) -> None:
        torch.manual_seed(7502)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = DryBridgeCGenConfig(
                out_dir=tmpdir,
                variant="tiny",
                mag="10X",
                pretrained_teachers=False,
                mock_disc_backbone=True,
                crop_size=64,
                batch_size=2,
                grad_accum_steps=2,
                total_steps=3,
                burn_in_steps=1,
                lp_end_steps=2,
                ema_start_step=2,
                reg_every=2,
                smoke_test=True,
            )
            tr = DryBridgeCGenTrainer(cfg, device=torch.device("cpu"))
            scaler_g = _RecordingCPUScaler(scale_factor=512.0)
            scaler_fm = _RecordingCPUScaler(scale_factor=512.0)
            tr.scaler_g = scaler_g  # type: ignore[assignment]
            tr.scaler_fm = scaler_fm  # type: ignore[assignment]
            tr.use_amp = True
            tr.amp_dtype = torch.float16
            tr.use_grad_scaler = True

            ua = torch.rand(2, 3, 64, 64)
            ub = torch.rand(2, 3, 64, 64)
            he = torch.rand(2, 3, 64, 64)
            h3 = torch.eye(3).unsqueeze(0).repeat(2, 1, 1)

            # Execute step 1 (Phase 0 burn-in), step 2 (Phase 1 LP), step 3 (Phase 2 FT) with accum_steps=2
            # Exercise the REAL GradScaler scale -> unscale_ -> clip -> step -> update path!
            # Phase 0 (step 1): updates opt_fm via scaler_fm on micro_step=1 ONLY
            m0 = tr.train_step(unst_a_01=ua, unst_b_01=ub, real_he_01=he, homography_a_to_b_3x3=h3, step=1, micro_step=0, accum_steps=2)
            self.assertEqual(scaler_fm.events, ["scale"])
            m1 = tr.train_step(unst_a_01=ua, unst_b_01=ub, real_he_01=he, homography_a_to_b_3x3=h3, step=1, micro_step=1, accum_steps=2)
            self.assertEqual(scaler_fm.events, ["scale", "scale", "unscale", "step", "update"])
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in m0.values()))
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in m1.values()))

            # Phase 1 LP (step 2): verify decoder weights & scaler_g step ONLY on micro_step=1
            w_dec_0 = tr.model.decoder.head_bl_het.head[1].weight.detach().clone()
            tr.train_step(unst_a_01=ua, unst_b_01=ub, real_he_01=he, homography_a_to_b_3x3=h3, step=2, micro_step=0, accum_steps=2)
            w_dec_mid = tr.model.decoder.head_bl_het.head[1].weight.detach().clone()
            self.assertTrue(torch.equal(w_dec_0, w_dec_mid))
            self.assertEqual(scaler_g.events, ["scale"])
            m_lp = tr.train_step(unst_a_01=ua, unst_b_01=ub, real_he_01=he, homography_a_to_b_3x3=h3, step=2, micro_step=1, accum_steps=2)
            w_dec_1 = tr.model.decoder.head_bl_het.head[1].weight.detach().clone()
            self.assertFalse(torch.equal(w_dec_0, w_dec_1))
            # Unscales BOTH opt_g and opt_fm before clipping & stepping both optimizers
            self.assertEqual(scaler_g.events, ["scale", "scale", "unscale", "unscale", "step", "step", "update"])
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in m_lp.values()))

            # Phase 2 FT (step 3): verify finite metrics and grads under accum=2 + GradScaler
            m_ft0 = tr.train_step(unst_a_01=ua, unst_b_01=ub, real_he_01=he, homography_a_to_b_3x3=h3, step=3, micro_step=0, accum_steps=2)
            m_ft1 = tr.train_step(unst_a_01=ua, unst_b_01=ub, real_he_01=he, homography_a_to_b_3x3=h3, step=3, micro_step=1, accum_steps=2)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in m_ft0.values()))
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in m_ft1.values()))
            for p in tr.model.parameters():
                self.assertTrue(bool(torch.isfinite(p).all().item()))


class TestTrackBFP16GradAccumAndRamSafety(unittest.TestCase):
    """Verify Track B GRN FP16 overflow safety, grad_accum_steps >= 2, and 12.7 GiB RAM caps."""

    def test_grn_no_fp16_overflow_on_256x256(self) -> None:
        # Without FP32 norm cast inside GRN, float16 vector_norm over 256x256 with values ~2.5 overflows 65504!
        grn = GRN(dim=16)
        x_fp16 = torch.full((2, 16, 256, 256), 2.5, dtype=torch.float16)
        y = grn(x_fp16)
        self.assertEqual(y.dtype, torch.float16)
        self.assertTrue(bool(torch.isfinite(y).all().item()))

    def test_host_ram_under_24gib_disables_dataset_precaching(self) -> None:
        fake_vmem = mock.Mock(total=int(12.7 * (1024 ** 3)), available=int(10.5 * (1024 ** 3)))
        with (
            mock.patch("psutil.virtual_memory", return_value=fake_vmem),
            mock.patch("trust_histology.track_b_sim2real.trainer._host_ram_gib", return_value=12.7),
        ):
            tb_cache = _BoundedUInt8FrameCache()
            self.assertEqual(tb_cache.max_bytes, 0)
            pgi = RealPublicGIPanopticSampler(public_gi_root=None)
            self.assertEqual(pgi._rgb_cache.max_bytes, 0)
            self.assertEqual(pgi._anno_max_bytes, 0)
            tc_cache = _TrackCBoundedUInt8Cache(enabled=True)
            self.assertEqual(tc_cache.max_bytes, 0)

    def test_track_b_cli_and_stage2_grad_accum_steps_2(self) -> None:
        parser = build_track_b_arg_parser()
        args = parser.parse_args(["--grad-accum-steps", "2", "--batch-size", "6"])
        self.assertEqual(args.grad_accum_steps, 2)
        self.assertEqual(args.batch_size, 6)

        torch.manual_seed(7503)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrackBConfig(
                magnification="10X",
                patch_size=64,
                batch_size=2,
                grad_accum_steps=2,
                stage1_batch_size=2,
                base_ch=16,
                degrad_hidden=16,
                degrad_blocks=2,
                stage1_iters=1,
                stage2_iters=3,
                phase0_burnin_steps=1,
                phase1_end_step=2,
                r3_reg_every=1,
                r3_burn_in=0,
                save_every=3,
                use_amp=False,
                use_foundation_r3gan=True,
                mock_foundation_backbone=True,
                dual_scale_disc=False,
                nce_num_patches=16,
                out_dir=tmpdir,
                seed=7503,
            )
            tr = TrackBTrainer(cfg, device=torch.device("cpu"))
            # Also exercise real GradScaler scale -> unscale_ -> clip -> step -> update path on CPU!
            sc_pan = _RecordingCPUScaler(scale_factor=512.0)
            sc_nce = _RecordingCPUScaler(scale_factor=512.0)
            sc_teach = _RecordingCPUScaler(scale_factor=512.0)
            sc_s1_c = _RecordingCPUScaler(scale_factor=512.0)
            sc_s1_d = _RecordingCPUScaler(scale_factor=512.0)
            tr.scaler_pan = sc_pan  # type: ignore[assignment]
            tr.scaler_nce = sc_nce  # type: ignore[assignment]
            tr.scaler_teach = sc_teach  # type: ignore[assignment]
            tr.scaler_s1_crit = sc_s1_c  # type: ignore[assignment]
            tr.scaler_s1_deg = sc_s1_d  # type: ignore[assignment]
            tr.use_grad_scaler = True

            # Stage 1 step exercises scaler_s1_crit and scaler_s1_deg
            m_s1 = tr.train_stage1_step()
            self.assertEqual(sc_s1_c.events, ["scale", "unscale", "step", "update"])
            self.assertEqual(sc_s1_d.events, ["scale", "unscale", "step", "update"])
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in m_s1.values()))

            # Run Phase 0 (step=0), Phase 1 (step=1), Phase 2 (step=2) all with grad_accum_steps=2 + GradScaler
            for st in (0, 1, 2):
                m = tr.train_stage2_step(step=st, total_steps=3)
                self.assertEqual(m["s2_grad_accum_steps"], 2.0)
                self.assertEqual(m["s2_effective_bs"], 4.0)
                self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in m.values()))
            self.assertEqual(sc_nce.events, ["scale", "scale", "unscale", "step", "update"])
            self.assertIn("unscale", sc_pan.events)
            self.assertIn("update", sc_pan.events)
            self.assertIn("update", sc_teach.events)
            for p in tr.panoptic_net.parameters():
                self.assertTrue(bool(torch.isfinite(p).all().item()))


if __name__ == "__main__":
    unittest.main()
