"""Tests for 13-stage ResNet-9, PatchSampleMLP, discriminators, and Eq. (2-4) losses."""

from __future__ import annotations

import unittest

import torch

from unpaired_virtual_he.models import (
    STAGE_13_ORDER,
    ForegroundTokenSWDLoss,
    HaarWaveletHFDiscriminator,
    LeCamEMA,
    LogTransmittanceODLoss,
    MultiScalePatchDiscriminator,
    PatchNCELoss,
    PatchSampleMLP,
    R3GANLoss,
    ResnetGenerator,
    classify_stage_13,
    count_trainable_params,
    eroded_glass_identity_loss,
    feature_channels,
    lsgan_d_loss,
    lsgan_g_loss,
    multilayer_nce,
)
from unpaired_virtual_he.models.train import DualBranchStepConfig, DualBranchTrainer

torch.set_num_threads(4)


class TestModelsAndLosses(unittest.TestCase):
    def test_01_resnet9_exact_13_stage_parameter_counts(self) -> None:
        gen = ResnetGenerator(ngf=64, n_blocks=9, antialias=True)
        self.assertEqual(count_trainable_params(gen), 11_383_427)
        self.assertEqual(gen.nce_layers, (12, 14, 17, 20))

        stage_counts = {s: 0 for s in STAGE_13_ORDER}
        for name, param in gen.named_parameters():
            stage_counts[classify_stage_13(name)] += int(param.numel())

        self.assertEqual(stage_counts["enc"], 378_944)
        for i in range(9):
            self.assertEqual(stage_counts[f"res_{i}"], 1_180_672)
        self.assertEqual(stage_counts["up1"], 295_168)
        self.assertEqual(stage_counts["up2"], 73_856)
        self.assertEqual(stage_counts["head"], 9_411)
        self.assertEqual(sum(stage_counts.values()), 11_383_427)

    def test_02_patch_nce_and_eroded_glass_loss(self) -> None:
        gen = ResnetGenerator(ngf=16, n_blocks=9, antialias=True)
        gen.configure_nce_layers("deep_pool2")
        ch = feature_channels(gen)
        self.assertEqual(len(ch), 4)
        net_f = PatchSampleMLP(ch, nc=32)
        nce = PatchNCELoss(tau=0.07)

        x = torch.randn(2, 3, 64, 64)
        y, fk = gen.forward_with_feats(x, pool2=True)
        fq = gen.encode(y, pool2=True)
        k_proj, pids = net_f(fk, num_patches=16)
        q_proj, _ = net_f(fq, num_patches=16, patch_ids=pids)
        loss_nce = multilayer_nce(nce, q_proj, k_proj, batch=2)
        self.assertTrue(torch.isfinite(loss_nce).item())
        self.assertGreater(float(loss_nce.item()), 0.0)

        m_glass = torch.zeros(2, 1, 64, 64)
        m_glass[:, :, :24, :24] = 1.0
        loss_glass = eroded_glass_identity_loss(y, x, m_glass, erode_kernel=11)
        self.assertTrue(torch.isfinite(loss_glass).item())
        self.assertGreater(float(loss_glass.item()), 0.0)

    def test_03_foreground_swd_has_zero_glass_gradient(self) -> None:
        swd = ForegroundTokenSWDLoss(num_projections=16, num_quantiles=32, tissue_thresh=0.35)
        fake_f = torch.randn(1, 32, 8, 8, requires_grad=True)
        real_f = torch.randn(1, 32, 8, 8)
        mask_tis = torch.zeros(1, 1, 64, 64)
        mask_tis[:, :, :32, :] = 1.0  # top half tissue, bottom half empty glass

        loss = swd([fake_f], [real_f], mask_tis, mask_tis, tap_indices=(0,))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        assert fake_f.grad is not None
        glass_grad_norm = float(fake_f.grad[:, :, 4:, :].abs().max().item())
        tissue_grad_norm = float(fake_f.grad[:, :, :4, :].abs().max().item())
        self.assertEqual(glass_grad_norm, 0.0)
        self.assertGreater(tissue_grad_norm, 0.0)

    def test_04_log_transmittance_od_loss_bounded_and_zero_glass_grad(self) -> None:
        od_loss = LogTransmittanceODLoss(mag="10X", delta_od=0.05, softplus_beta=25.0, min_tissue_px=16)
        fake = torch.full((1, 3, 48, 48), 0.2, requires_grad=True)
        real = torch.rand(1, 3, 48, 48) * 1.4 - 0.7
        m_glass = torch.zeros(1, 1, 48, 48)
        m_glass[:, :, :16, :] = 1.0
        m_tis = 1.0 - m_glass

        loss, info = od_loss(fake, real, m_tis, m_glass, m_tis, m_glass)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIn("od_lap_ratio", info)
        loss.backward()
        assert fake.grad is not None
        # Strictly zero gradient inside open-glass region (detached I_0 + 5x5 eroded interior tissue)
        self.assertEqual(float(fake.grad[:, :, :12, :].abs().max().item()), 0.0)

    def test_05_r3gan_wavelet_and_dual_branch_trainer_steps(self) -> None:
        disc = MultiScalePatchDiscriminator(ndf=16, num_scales=2)
        wave = HaarWaveletHFDiscriminator(in_ch=3, ndf=12)
        r3 = R3GANLoss(gamma_pix=1.0, gamma_feat=0.0)
        lecam = LeCamEMA(decay=0.99)

        real_x = torch.randn(1, 3, 64, 64)
        fake_x = torch.randn(1, 3, 64, 64)
        d_r, d_f = disc(real_x), disc(fake_x)
        self.assertTrue(torch.isfinite(lsgan_d_loss(d_r, d_f) + lecam(d_r, d_f)).item())
        self.assertTrue(torch.isfinite(lsgan_g_loss(d_f)).item())

        gp, logs = r3.r1_r2_penalty(disc, None, real_x, fake_x, wavelet_disc=wave)
        self.assertTrue(torch.isfinite(gp).item())
        self.assertIn("r1_wave", logs)

        m_glass = torch.zeros(1, 1, 64, 64)
        m_glass[:, :, :16, :16] = 1.0
        m_tis = 1.0 - m_glass

        for branch, mag in (("struct", "10X"), ("adv", "4X")):
            trainer = DualBranchTrainer(
                branch=branch,
                cfg=DualBranchStepConfig(mag=mag, num_nce_patches=16),
                ngf=16,
                n_blocks=3,
            )
            fm_fake = [torch.randn(1, 32, 8, 8, requires_grad=True)]
            fm_real = [torch.randn(1, 32, 8, 8)]
            stats = trainer.train_step(
                real_x,
                real_x.flip(-1),
                m_glass,
                m_tis,
                m_glass,
                m_tis,
                fake_fm_feats=fm_fake,
                real_fm_feats=fm_real,
            )
            self.assertTrue(torch.isfinite(torch.tensor(stats["loss_g"])).item())
            self.assertTrue(torch.isfinite(torch.tensor(stats["loss_d"])).item())


if __name__ == "__main__":
    unittest.main()
