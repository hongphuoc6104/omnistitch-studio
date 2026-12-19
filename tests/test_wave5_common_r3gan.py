"""Unit tests for Wave-5 Zone-0 shared Foundation R3GAN, BlurPool, PatchNCE & WiSE-FT primitives."""

from __future__ import annotations

from collections import OrderedDict
import io
import unittest
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from trust_histology.common import (
    HaarWaveletHFDiscriminator,
    OrthogonalPathologyProjectedDiscriminator,
    PatchSampleMLP,
    R3GANFoundationLossEngine,
    SymBlurPool4,
    compute_multilayer_patchnce,
    ensure_spectral_norm_initialized,
    estimate_batch_native_i0,
    layer_selective_wiseft_blend,
)
from trust_histology.common.foundation_r3gan import (
    HaarDWT2D,
    r3gan_gamma_schedule,
    rpgan_d_loss,
    rpgan_g_loss,
    zero_centered_gp,
)


class TestSymBlurPool4(unittest.TestCase):
    """ARB-02: 4x4 [1, 3, 3, 1]/8 symmetric anti-aliased downsampler with 0.000 px phase shift."""

    def test_shape_dc_preservation_and_zero_phase_shift(self) -> None:
        torch.manual_seed(101)
        pool = SymBlurPool4(channels=3, stride=2)
        # Constant DC signal must be preserved identically
        dc = torch.full((2, 3, 32, 32), 0.73, dtype=torch.float32)
        out_dc = pool(dc)
        self.assertEqual(tuple(out_dc.shape), (2, 3, 16, 16))
        self.assertLess(float((out_dc - 0.73).abs().max().item()), 1e-6)

        # Linear coordinate ramp: interior pixels must have exact 0.000 px phase shift vs avg_pool2d(2, 2)
        x_coords = torch.arange(32, dtype=torch.float32).view(1, 1, 1, 32).expand(1, 3, 32, 32)
        y_coords = torch.arange(32, dtype=torch.float32).view(1, 1, 32, 1).expand(1, 3, 32, 32)
        out_x = pool(x_coords)
        out_y = pool(y_coords)
        ref_x = F.avg_pool2d(x_coords, kernel_size=2, stride=2)
        ref_y = F.avg_pool2d(y_coords, kernel_size=2, stride=2)
        # Interior indices [1:-1] have no reflection-boundary fold, proving exact 0.000000 px shift
        shift_x = float((out_x[:, :, 1:-1, 1:-1] - ref_x[:, :, 1:-1, 1:-1]).abs().max().item())
        shift_y = float((out_y[:, :, 1:-1, 1:-1] - ref_y[:, :, 1:-1, 1:-1]).abs().max().item())
        self.assertLess(shift_x, 1e-6)
        self.assertLess(shift_y, 1e-6)

        # High-frequency Nyquist checkerboard attenuation
        yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
        checker = (((yy + xx) % 2) * 2.0 - 1.0).float().view(1, 1, 32, 32).expand(1, 3, 32, 32)
        attenuated = pool(checker)
        self.assertLess(float(attenuated[:, :, 2:-2, 2:-2].abs().max().item()), 1e-5)

        # BF16 dtype compatibility
        out_bf16 = pool(dc.to(torch.bfloat16))
        self.assertEqual(out_bf16.dtype, torch.bfloat16)
        self.assertEqual(tuple(out_bf16.shape), (2, 3, 16, 16))


class TestSpectralNormInit(unittest.TestCase):
    """ensure_spectral_norm_initialized stabilizes stale u/v before eval()."""

    def test_stale_uv_stabilized_after_reinit(self) -> None:
        torch.manual_seed(202)
        conv = nn.utils.spectral_norm(nn.Conv2d(8, 8, kernel_size=3, padding=1))
        # Re-initialize weight_orig AFTER spectral_norm wrapper (classic stale u/v bug)
        with torch.no_grad():
            nn.init.normal_(conv.weight_orig, 0.0, 2.0)
            # Deliberately corrupt weight_u with near-zero vector to mimic stale hook
            conv.weight_u.fill_(1e-7)
        ret = ensure_spectral_norm_initialized(conv, n_iters=4)
        self.assertIsNone(ret)
        conv.eval()
        x = torch.randn(2, 8, 16, 16)
        y = conv(x)
        self.assertTrue(bool(torch.isfinite(y).all().item()))
        # Effective spectral norm should be ~1.0 (not 1e7 explosion)
        w_mat = conv.weight.detach().reshape(8, -1)
        sigma_max = float(torch.linalg.svdvals(w_mat)[0].item())
        self.assertLess(sigma_max, 1.35)
        self.assertGreater(sigma_max, 0.65)


class TestEstimateBatchNativeI0(unittest.TestCase):
    """ARB-01: Native open-glass illumination estimator from raw [0, 1] H&E batches."""

    def test_recovers_native_glass_and_handles_dense_tissue_fallback_and_clamping(self) -> None:
        torch.manual_seed(303)
        h, w = 64, 64
        # Sample 0: 50% open gray glass (0.71, 0.72, 0.70) + 50% purple/pink H&E tissue
        s0 = torch.empty((3, h, w), dtype=torch.float32)
        s0[0, :, : w // 2] = 0.71
        s0[1, :, : w // 2] = 0.72
        s0[2, :, : w // 2] = 0.70
        s0[0, :, w // 2 :] = 0.58
        s0[1, :, w // 2 :] = 0.24
        s0[2, :, w // 2 :] = 0.52

        # Sample 1: 100% dense pink/purple H&E tissue (no glass -> exact fallback_i0)
        s1 = torch.empty((3, h, w), dtype=torch.float32)
        s1[0] = 0.66
        s1[1] = 0.28
        s1[2] = 0.54

        # Sample 2: Blown-out clipped white glass (0.98, 0.98, 0.98) -> clamped to upper 0.92
        s2 = torch.full((3, h, w), 0.98, dtype=torch.float32)

        batch = torch.stack([s0, s1, s2], dim=0).requires_grad_(True)
        i0 = estimate_batch_native_i0(
            batch,
            fallback_i0=(0.706, 0.718, 0.706),
            clamp_range=(0.58, 0.92),
        )
        self.assertEqual(tuple(i0.shape), (3, 3, 1, 1))
        self.assertEqual(i0.dtype, torch.float32)
        self.assertFalse(i0.requires_grad)

        # Sample 0 exact recovery
        self.assertTrue(torch.allclose(i0[0, :, 0, 0], torch.tensor([0.71, 0.72, 0.70]), atol=1e-3))
        # Sample 1 exact fallback
        self.assertTrue(torch.allclose(i0[1, :, 0, 0], torch.tensor([0.706, 0.718, 0.706]), atol=1e-5))
        # Sample 2 clamped to <= 0.92
        self.assertTrue(torch.allclose(i0[2, :, 0, 0], torch.tensor([0.92, 0.92, 0.92]), atol=1e-5))
        self.assertGreaterEqual(float(i0.min().item()), 0.58 - 1e-6)
        self.assertLessEqual(float(i0.max().item()), 0.92 + 1e-6)


class TestHaarWaveletHFDiscriminator(unittest.TestCase):
    """Zero-BN, zero-DC HaarWaveletHFDiscriminator + CRIT-01 stochastic jitter guard."""

    def test_zero_bn_zero_dc_invariance_and_crit01_guard(self) -> None:
        torch.manual_seed(404)
        disc = HaarWaveletHFDiscriminator(in_ch=3, base_ch=32, levels=2, phase_jitter=True)
        # Zero BatchNorm anywhere
        bn_modules = [m for m in disc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
        self.assertEqual(len(bn_modules), 0)

        # DC invariance: adding a constant per-channel offset leaves Haar HF subbands identical
        dwt = HaarDWT2D(3)
        x = torch.randn(2, 3, 64, 64)
        dc_shift = torch.tensor([0.35, -0.42, 0.19]).view(1, 3, 1, 1)
        _, hf_a = dwt(x)
        _, hf_b = dwt(x + dc_shift)
        self.assertLess(float((hf_a - hf_b).abs().max().item()), 1e-5)

        disc.eval()
        with torch.no_grad():
            out_a = disc(x)
            out_b = disc(x + dc_shift)
            out_a2 = disc(x)
        self.assertEqual(len(out_a), 2)
        for la, lb, la2 in zip(out_a, out_b, out_a2):
            self.assertLess(float((la - lb).abs().max().item()), 1e-4)
            # Deterministic under eval() + no_grad()
            self.assertEqual(float((la - la2).abs().max().item()), 0.0)

        # CRIT-01: under eval() + grad enabled + x.requires_grad=True (G-step), phase jitter stays active!
        x_req = torch.randn(2, 3, 64, 64, requires_grad=True)
        observed_diffs = []
        ref = disc(x_req, stochastic=False)[0].detach()
        for seed in range(24):
            torch.manual_seed(seed)
            out_g = disc(x_req)[0].detach()
            observed_diffs.append(float((out_g - ref).abs().max().item()))
        self.assertGreater(max(observed_diffs), 1e-4)


class TestOrthogonalPathologyProjectedDiscriminator(unittest.TestCase):
    """LAW-04 Phikon ban, frozen backbone lock, zero-BN, forward & forward_split contract."""

    def test_law04_phikon_ban_raises_value_error(self) -> None:
        for bad_name in ("phikon", "phikon_v2", "Phikon-V2", "owkin/phikon-v2"):
            with self.assertRaises(ValueError):
                OrthogonalPathologyProjectedDiscriminator(backbone=bad_name, mock_backbone=True)

    def test_frozen_backbone_zero_bn_and_forward_split_contract(self) -> None:
        torch.manual_seed(505)
        disc = OrthogonalPathologyProjectedDiscriminator(
            backbone="kaiko_vitb8",
            include_haar_hf=True,
            include_patch_s1=True,
            dual_scale=True,
            shift_jitter=5,
            proj_ch=64,
            mock_backbone=True,
        )
        # Zero BatchNorm anywhere
        bn_modules = [m for m in disc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
        self.assertEqual(len(bn_modules), 0)

        # Calling train(True) and requires_grad_(True) MUST keep frozen backbone eval + requires_grad=False
        disc.train(True)
        disc.requires_grad_(True)
        self.assertFalse(disc.encoder.training)
        self.assertTrue(all(not p.requires_grad for p in disc.encoder.parameters()))
        self.assertGreater(len(disc.trainable_parameters()), 0)

        # forward() returns List[Tensor], forward_split() exposes all 6 locked keys
        x = torch.randn(2, 3, 96, 96) * 0.5
        logits = disc(x)
        self.assertIsInstance(logits, list)
        # 1 (patch_s1) + 2 (haar_hf) + 4 (global) + 4 (native dual_scale) = 11 heads
        self.assertEqual(len(logits), 11)

        split = disc.forward_split(x, return_tokens=True)
        for key in ("logits", "pix_logits", "feat_maps_detached", "feat_heads", "kaiko_tokens", "view_meta"):
            self.assertIn(key, split)
        self.assertEqual(len(split["pix_logits"]), 3)
        self.assertEqual(len(split["feat_maps_detached"]), 8)
        self.assertEqual(len(split["feat_heads"]), 8)
        self.assertEqual(len(split["kaiko_tokens"]), 4)
        self.assertTrue(all(not f.requires_grad for f in split["feat_maps_detached"]))
        self.assertIsInstance(split["view_meta"], dict)
        # Since 96 > mock input_size=64, native dual-scale view should have recorded a valid crop origin
        self.assertIsNotNone(split["view_meta"]["y0"])
        self.assertIsNotNone(split["view_meta"]["x0"])


class TestR3GANFoundationLossEngine(unittest.TestCase):
    """OPUS-CRIT-01, OPUS-CRIT-02 (0.000000 glass grad), HIGH-W2-03, Zero-Extra-ViT & persistence."""

    def _build_disc_and_engine(self, reg_every: int = 4) -> tuple[OrthogonalPathologyProjectedDiscriminator, R3GANFoundationLossEngine]:
        disc = OrthogonalPathologyProjectedDiscriminator(
            backbone="kaiko_vitb8",
            include_haar_hf=True,
            include_patch_s1=True,
            dual_scale=True,
            shift_jitter=3,
            proj_ch=32,
            mock_backbone=True,
        )
        engine = R3GANFoundationLossEngine(
            disc=disc,
            lr_d=7.5e-5,
            betas=(0.5, 0.99),
            reg_every=reg_every,
            r3_burn_in=10,
            r3_ramp=40,
            gamma_pix_range=(0.25, 0.90),
            gamma_feat_range=(0.15, 0.45),
            swd_num_proj=32,
            swd_num_quantiles=32,
        )
        return disc, engine

    def test_gamma_schedule_and_rpgan_losses(self) -> None:
        self.assertAlmostEqual(r3gan_gamma_schedule(0, 500, 2500, (0.25, 0.90)), 0.25, places=6)
        self.assertAlmostEqual(r3gan_gamma_schedule(500, 500, 2500, (0.25, 0.90)), 0.25, places=6)
        self.assertAlmostEqual(r3gan_gamma_schedule(1750, 500, 2500, (0.25, 0.90)), 0.575, places=6)
        self.assertAlmostEqual(r3gan_gamma_schedule(3000, 500, 2500, (0.25, 0.90)), 0.90, places=6)

        r = [torch.full((2, 1, 4, 4), 2.0)]
        f = [torch.full((2, 1, 4, 4), -2.0)]
        ld = rpgan_d_loss(r, f)
        lg = rpgan_g_loss(f, r)
        self.assertLess(float(ld.item()), 0.05)
        self.assertGreater(float(lg.item()), 3.5)

    def test_opus_crit01_per_head_gp_no_64x_dilution_and_zero_vit_double_backward(self) -> None:
        torch.manual_seed(606)
        # Verify OPUS-CRIT-01 spatial scaling: fixed local unit-slope PatchGAN map on 2x2 vs 8x8 vs 16x16
        # Without sqrt(H*W) scaling (o.mean()), 8x8 dilutes GP by 64x; with OPUS-CRIT-01, GP == 1.000000!
        x_2 = torch.randn(2, 3, 2, 2, requires_grad=True)
        gp_2 = zero_centered_gp([x_2[:, 0:1]], x_2)
        x_8 = torch.randn(2, 3, 8, 8, requires_grad=True)
        gp_8 = zero_centered_gp([x_8[:, 0:1]], x_8)
        x_16 = torch.randn(2, 3, 16, 16, requires_grad=True)
        gp_16 = zero_centered_gp([x_16[:, 0:1]], x_16)
        self.assertAlmostEqual(float(gp_2.item()), 1.0, places=5)
        self.assertAlmostEqual(float(gp_8.item()), 1.0, places=5)
        self.assertAlmostEqual(float(gp_16.item()), 1.0, places=5)

        # Verify d_step lazy R1/R2 triggers strictly on reg_every, uses separate opt_d_reg, and 0 ViT backward
        disc, engine = self._build_disc_and_engine(reg_every=4)
        self.assertIsNot(engine.opt_d, engine.opt_d_reg)
        self.assertAlmostEqual(engine.opt_d_reg.param_groups[0]["lr"], 7.5e-5 * (4.0 / 5.0), places=9)

        enc_backward_calls = []

        def _bwd_hook(_mod, _gin, _gout) -> None:
            enc_backward_calls.append(1)

        handle = disc.encoder.register_full_backward_hook(_bwd_hook)
        try:
            real_m11 = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            fake_m11 = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)

            logs_non_reg = engine.d_step(real_m11, fake_m11, step=1, grad_clip=5.0)
            self.assertEqual(logs_non_reg["reg_applied"], 0.0)
            self.assertEqual(logs_non_reg["gp_total"], 0.0)

            logs_reg = engine.d_step(real_m11, fake_m11, step=4, grad_clip=5.0)
            self.assertEqual(logs_reg["reg_applied"], 1.0)
            self.assertGreater(logs_reg["r1_pix"], 0.0)
            self.assertGreater(logs_reg["r2_pix"], 0.0)
            self.assertGreater(logs_reg["r1_feat"], 0.0)
            self.assertGreater(logs_reg["r2_feat"], 0.0)
            self.assertGreater(logs_reg["gp_total"], 0.0)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)).item() for v in logs_reg.values()))
            # ZERO backward passes through frozen ViT backbone during d_step (including R1/R2!)
            self.assertEqual(len(enc_backward_calls), 0)
        finally:
            handle.remove()

    def test_opus_crit02_exact_zero_glass_gradient_and_zero_extra_vit(self) -> None:
        torch.manual_seed(707)
        disc, engine = self._build_disc_and_engine(reg_every=8)
        real_m11 = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        fake_det = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)

        # Tissue on right half (1.0), pure empty glass on left half (0.0)
        m_tis = torch.zeros((2, 1, 64, 64), dtype=torch.float32)
        m_tis[:, :, :, 32:] = 1.0

        # 1) Run d_step to populate Zero-Extra-ViT cache for real_m11
        engine.d_step(real_m11, fake_det, step=1)

        # Count encoder forward passes during compute_g_adv_and_swd (should ONLY run for fake_m11!)
        enc_fwd_calls = []

        def _fwd_hook(_mod, _inp, _out) -> None:
            enc_fwd_calls.append(1)

        # Use a lightweight generator so we verify non-leaf fake_m11 gradient flow too
        gen = nn.Conv2d(3, 3, kernel_size=1)
        x_src = torch.randn(2, 3, 64, 64)
        fake_leaf = torch.randn(2, 3, 64, 64, requires_grad=True)

        handle = disc.encoder.stage0.register_forward_hook(_fwd_hook)
        try:
            # Pure SWD backward onto leaf fake_m11 -> exact 0.000000 on glass pixels!
            loss_swd, logs_swd = engine.compute_g_adv_and_swd(
                real_m11=real_m11,
                fake_m11=fake_leaf,
                m_tis_fake_01=m_tis,
                m_tis_real_01=m_tis,
                lambda_adv=0.0,
                lambda_swd=1.0,
            )
            self.assertEqual(logs_swd["zero_extra_vit_reused"], 1.0)
            self.assertEqual(logs_swd["swd_masked_glass_zero"], 1.0)
            self.assertGreater(logs_swd["loss_g_swd"], 0.0)
            self.assertAlmostEqual(float(loss_swd.item()), logs_swd["loss_g_swd"], places=5)
            # Only 2 encoder calls (global + native dual_scale for fake_leaf ONLY; 0 for real_m11!)
            self.assertEqual(len(enc_fwd_calls), 2)

            loss_swd.backward()
            self.assertIsNotNone(fake_leaf.grad)
            glass_grad_max = float(fake_leaf.grad[:, :, :, :32].abs().max().item())
            tissue_grad_max = float(fake_leaf.grad[:, :, :, 32:].abs().max().item())
            self.assertEqual(glass_grad_max, 0.0)
            self.assertGreater(tissue_grad_max, 0.0)
            self.assertTrue(bool(torch.isfinite(fake_leaf.grad).all().item()))

            # Combined RpGAN + SWD flowing into generator parameters (non-leaf fake_m11)
            fake_gen = torch.tanh(gen(x_src))
            loss_both, logs_both = engine.compute_g_adv_and_swd(
                real_m11=real_m11,
                fake_m11=fake_gen,
                m_tis_fake_01=m_tis,
                m_tis_real_01=m_tis,
                lambda_adv=1.0,
                lambda_swd=1.0,
            )
            gen.zero_grad(set_to_none=True)
            loss_both.backward()
            self.assertIsNotNone(gen.weight.grad)
            self.assertGreater(float(gen.weight.grad.abs().max().item()), 0.0)
            self.assertTrue(bool(torch.isfinite(gen.weight.grad).all().item()))
            self.assertGreater(logs_both["loss_g_adv"], 0.0)
            self.assertGreater(logs_both["loss_g_swd"], 0.0)
        finally:
            handle.remove()

    def test_state_dict_bundle_roundtrip_weights_only_safe(self) -> None:
        torch.manual_seed(808)
        _, engine1 = self._build_disc_and_engine(reg_every=4)
        real_m11 = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        fake_m11 = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        engine1.d_step(real_m11, fake_m11, step=4)

        bundle = engine1.state_dict_bundle()
        buf = io.BytesIO()
        torch.save(bundle, buf)
        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=True)

        _, engine2 = self._build_disc_and_engine(reg_every=4)
        engine2.load_state_dict_bundle(loaded, strict=True)

        for (k1, v1), (k2, v2) in zip(
            engine1.disc.state_dict().items(), engine2.disc.state_dict().items()
        ):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.equal(v1, v2))
        self.assertEqual(len(engine2.opt_d.state), len(engine1.opt_d.state))
        self.assertEqual(len(engine2.opt_d_reg.state), len(engine1.opt_d_reg.state))

    def test_zero_warnings_during_full_d_and_g_cycle(self) -> None:
        torch.manual_seed(818)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, engine = self._build_disc_and_engine(reg_every=2)
            real_m11 = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            fake_m11 = torch.randn(2, 3, 64, 64, requires_grad=True)
            m_tis = torch.zeros((2, 1, 64, 64), dtype=torch.float32)
            m_tis[:, :, :, 32:] = 1.0
            engine.d_step(real_m11, fake_m11.detach(), step=2)
            loss_g, _ = engine.compute_g_adv_and_swd(
                real_m11, fake_m11, m_tis_fake_01=m_tis, m_tis_real_01=m_tis
            )
            loss_g.backward()
        self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")


class TestPatchNCE(unittest.TestCase):
    """PatchSampleMLP & tissue-prioritized multi-layer deep_pool2 PatchNCE."""

    def test_tissue_prioritized_sampling_pool2_reuse_and_discriminability(self) -> None:
        torch.manual_seed(909)
        mlp = PatchSampleMLP(in_channels_list=[16, 32], proj_dim=64)
        fk0 = torch.randn(2, 16, 32, 32)
        fk1 = torch.randn(2, 32, 16, 16)
        fq0_match = fk0.clone().detach().requires_grad_(True)
        fq1_match = fk1.clone().detach().requires_grad_(True)

        # Tissue mask strictly on bottom half
        m_tis = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
        m_tis[:, :, 16:, :] = 1.0

        loss_match, used_ids = compute_multilayer_patchnce(
            feat_q_list=[fq0_match, fq1_match],
            feat_k_list=[fk0, fk1],
            mlp=mlp,
            m_tis_01=m_tis,
            num_patches=64,
            tissue_frac=0.85,
            tau=0.07,
            pool2_indices=(0,),
            sample_ids=None,
        )
        self.assertEqual(len(used_ids), 2)
        self.assertEqual(tuple(used_ids[0].shape), (2, 64))
        self.assertEqual(tuple(used_ids[1].shape), (2, 64))

        # Layer 0 was 2x2 pooled from 32x32 -> 16x16 (256 locations; tissue indices >= 128)
        self.assertLess(int(used_ids[0].max().item()), 16 * 16)
        tis_ratio_l0 = float((used_ids[0] >= 128).float().mean().item())
        self.assertGreater(tis_ratio_l0, 0.80)

        # Shuffled/unrelated query features with SAME reused sample_ids must yield much higher NCE loss
        fq0_rand = torch.randn_like(fk0)
        fq1_rand = torch.randn_like(fk1)
        loss_rand, reused_ids = compute_multilayer_patchnce(
            feat_q_list=[fq0_rand, fq1_rand],
            feat_k_list=[fk0, fk1],
            mlp=mlp,
            m_tis_01=m_tis,
            num_patches=64,
            tissue_frac=0.85,
            tau=0.07,
            pool2_indices=(0,),
            sample_ids=used_ids,
        )
        for a, b in zip(used_ids, reused_ids):
            self.assertTrue(torch.equal(a, b))
        self.assertLess(float(loss_match.item()), float(loss_rand.item()) * 0.25)

        # Gradients flow cleanly into query features and MLP
        loss_match.backward()
        self.assertIsNotNone(fq0_match.grad)
        self.assertIsNotNone(fq1_match.grad)
        self.assertGreater(float(fq0_match.grad.abs().max().item()), 0.0)
        self.assertGreater(float(mlp.mlps[0][0].weight.grad.abs().max().item()), 0.0)


class TestLayerSelectiveWiseFTBlend(unittest.TestCase):
    """Longest-prefix FP32 WiSE-FT blending contract."""

    def test_longest_prefix_matching_dtypes_and_validation(self) -> None:
        parent = OrderedDict(
            [
                ("encoder.weight", torch.zeros(4, 4, dtype=torch.float32)),
                ("decoder_stain.conv.weight", torch.zeros(4, 4, dtype=torch.float16)),
                ("decoder_stain.head.weight", torch.zeros(4, 4, dtype=torch.float32)),
                ("other.bias", torch.zeros(4, dtype=torch.float32)),
                ("step_counter", torch.tensor(10, dtype=torch.int64)),
            ]
        )
        child = OrderedDict(
            [
                ("encoder.weight", torch.ones(4, 4, dtype=torch.float32)),
                ("decoder_stain.conv.weight", torch.ones(4, 4, dtype=torch.float16)),
                ("decoder_stain.head.weight", torch.ones(4, 4, dtype=torch.float32)),
                ("other.bias", torch.ones(4, dtype=torch.float32)),
                ("step_counter", torch.tensor(50, dtype=torch.int64)),
            ]
        )
        blended = layer_selective_wiseft_blend(
            state_parent=parent,
            state_child=child,
            prefix_alphas={
                "encoder.": 0.0,
                "decoder_stain.": 0.4,
                "decoder_stain.head.": 0.8,  # Longer prefix must win over decoder_stain.
                "step_counter": 0.9,
            },
            default_alpha=0.25,
        )
        self.assertIsInstance(blended, OrderedDict)
        self.assertTrue(torch.allclose(blended["encoder.weight"], torch.zeros(4, 4)))
        self.assertEqual(blended["decoder_stain.conv.weight"].dtype, torch.float16)
        self.assertTrue(
            torch.allclose(blended["decoder_stain.conv.weight"].float(), torch.full((4, 4), 0.4), atol=1e-3)
        )
        self.assertTrue(torch.allclose(blended["decoder_stain.head.weight"], torch.full((4, 4), 0.8), atol=1e-6))
        self.assertTrue(torch.allclose(blended["other.bias"], torch.full((4,), 0.25), atol=1e-6))
        self.assertEqual(blended["step_counter"].dtype, torch.int64)
        self.assertEqual(int(blended["step_counter"].item()), 50)

        # Key mismatch raises ValueError
        with self.assertRaises(ValueError):
            layer_selective_wiseft_blend(parent, OrderedDict([("encoder.weight", torch.ones(4, 4))]), {})

        # Invalid alpha raises ValueError
        with self.assertRaises(ValueError):
            layer_selective_wiseft_blend(parent, child, {"encoder.": 1.5})


if __name__ == "__main__":
    unittest.main()
