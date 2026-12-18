"""Clean dual-branch training step primitives for G_struct (Eq. 2) and G_adv (Eq. 3-4).

Provides explicit single-step training updates used both for full-scale training
and for fast unit/E2E verification of gradient flow and EMA weight tracking.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from .losses import (
    ForegroundTokenSWDLoss,
    LeCamEMA,
    LogTransmittanceODLoss,
    PatchNCELoss,
    R3GANLoss,
    eroded_glass_identity_loss,
    lsgan_d_loss,
    lsgan_g_loss,
    multilayer_nce,
)
from .resnet_generator import (
    HaarWaveletHFDiscriminator,
    MultiScalePatchDiscriminator,
    PatchSampleMLP,
    ResnetGenerator,
    feature_channels,
)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    """Update exponential moving average parameters and synchronize buffers."""
    d = float(decay)
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b.detach())


@dataclass
class DualBranchStepConfig:
    """Hyperparameters governing one structure-branch or adversarial-branch step."""

    mag: str = "10X"
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    lambda_nce: float = 2.0
    lambda_glass: float = 1.0
    lambda_lecam: float = 0.05
    lambda_swd: float = 1.0
    lambda_od: float = 0.5
    lambda_wave: float = 0.5
    ema_decay: float = 0.999
    num_nce_patches: int = 64


class DualBranchTrainer:
    """Clean trainer encapsulating G_struct (Eq. 2) and G_adv (Eq. 3-4) steps."""

    def __init__(
        self,
        branch: str = "struct",
        cfg: Optional[DualBranchStepConfig] = None,
        ngf: int = 64,
        n_blocks: int = 9,
        device: Optional[torch.device] = None,
    ) -> None:
        branch_l = str(branch).strip().lower()
        if branch_l not in ("struct", "adv"):
            raise ValueError(f"branch must be 'struct' or 'adv', got {branch!r}")
        self.branch = branch_l
        self.cfg = cfg or DualBranchStepConfig()
        self.device = device or torch.device("cpu")

        self.gen = ResnetGenerator(ngf=ngf, n_blocks=n_blocks, antialias=True).to(self.device)
        self.gen.configure_nce_layers("deep_pool2")
        self.gen_ema = copy.deepcopy(self.gen).eval()
        for p in self.gen_ema.parameters():
            p.requires_grad_(False)

        self.disc = MultiScalePatchDiscriminator(ndf=min(64, ngf), num_scales=2).to(self.device)
        self.wave_disc: Optional[HaarWaveletHFDiscriminator] = (
            HaarWaveletHFDiscriminator(in_ch=3, ndf=min(48, ngf)).to(self.device)
            if (self.branch == "adv" and str(self.cfg.mag).upper() == "4X")
            else None
        )
        self.net_f = PatchSampleMLP(feature_channels(self.gen), nc=min(256, ngf * 4)).to(self.device)

        self.nce_loss = PatchNCELoss(tau=0.07)
        self.lecam = LeCamEMA(decay=0.99)
        self.r3gan = R3GANLoss(gamma_pix=1.0, gamma_feat=0.0)
        self.swd_loss = ForegroundTokenSWDLoss(num_projections=32, num_quantiles=64, tissue_thresh=0.35)
        self.od_loss = LogTransmittanceODLoss(mag=self.cfg.mag, min_tissue_px=16).to(self.device)

        g_params = list(self.gen.parameters()) + list(self.net_f.parameters())
        d_params = list(self.disc.parameters()) + (
            list(self.wave_disc.parameters()) if self.wave_disc is not None else []
        )
        self.opt_g = torch.optim.Adam(g_params, lr=self.cfg.lr_g, betas=(0.5, 0.999))
        self.opt_d = torch.optim.Adam(d_params, lr=self.cfg.lr_d, betas=(0.5, 0.999))

    def train_step(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
        m_glass_a: torch.Tensor,
        m_tis_a: torch.Tensor,
        m_glass_b: torch.Tensor,
        m_tis_b: torch.Tensor,
        *,
        fake_fm_feats: Optional[Sequence[torch.Tensor]] = None,
        real_fm_feats: Optional[Sequence[torch.Tensor]] = None,
    ) -> Dict[str, float]:
        """Run one discriminator step + one generator step and return scalar diagnostics."""
        real_a = real_a.to(self.device)
        real_b = real_b.to(self.device)
        m_glass_a = m_glass_a.to(self.device)
        m_tis_a = m_tis_a.to(self.device)
        m_glass_b = m_glass_b.to(self.device)
        m_tis_b = m_tis_b.to(self.device)
        bsz = int(real_a.shape[0])

        # 1. Discriminator update
        self.opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake_b_det = self.gen(real_a).detach()
        d_real = self.disc(real_b)
        d_fake = self.disc(fake_b_det)
        if self.branch == "struct":
            loss_d = lsgan_d_loss(d_real, d_fake) + self.cfg.lambda_lecam * self.lecam(d_real, d_fake)
        else:
            loss_d = self.r3gan.d_loss(d_real, d_fake)
            if self.wave_disc is not None:
                loss_d = loss_d + self.cfg.lambda_wave * self.r3gan.d_loss(
                    self.wave_disc(real_b), self.wave_disc(fake_b_det)
                )
            gp, _ = self.r3gan.r1_r2_penalty(
                self.disc, None, real_b, fake_b_det, wavelet_disc=self.wave_disc
            )
            loss_d = loss_d + gp
        loss_d.backward()
        self.opt_d.step()

        # 2. Generator update
        self.opt_g.zero_grad(set_to_none=True)
        fake_b, feats_k = self.gen.forward_with_feats(real_a, pool2=True)
        feats_q = self.gen.encode(fake_b, pool2=True)
        k_proj, patch_ids = self.net_f(feats_k, num_patches=self.cfg.num_nce_patches)
        q_proj, _ = self.net_f(feats_q, num_patches=self.cfg.num_nce_patches, patch_ids=patch_ids)
        loss_nce = multilayer_nce(self.nce_loss, q_proj, k_proj, batch=bsz)
        loss_glass = eroded_glass_identity_loss(fake_b, real_a, m_glass_a)

        d_fake_g = self.disc(fake_b)
        metrics: Dict[str, float] = {
            "loss_d": float(loss_d.detach().item()),
            "loss_nce": float(loss_nce.detach().item()),
            "loss_glass": float(loss_glass.detach().item()),
        }

        if self.branch == "struct":
            loss_adv = lsgan_g_loss(d_fake_g)
            loss_g = loss_adv + self.cfg.lambda_nce * loss_nce + self.cfg.lambda_glass * loss_glass
        else:
            with torch.no_grad():
                d_real_ref = self.disc(real_b)
            loss_adv = self.r3gan.g_loss(d_fake_g, d_real_ref)
            if self.wave_disc is not None:
                with torch.no_grad():
                    w_real_ref = self.wave_disc(real_b)
                loss_adv = loss_adv + self.cfg.lambda_wave * self.r3gan.g_loss(
                    self.wave_disc(fake_b), w_real_ref
                )
            loss_od, od_logs = self.od_loss(fake_b, real_b, m_tis_a, m_glass_a, m_tis_b, m_glass_b)
            loss_swd = (
                self.swd_loss(fake_fm_feats, real_fm_feats, m_tis_a, m_tis_b)
                if (fake_fm_feats is not None and real_fm_feats is not None)
                else torch.zeros((), device=self.device)
            )
            loss_g = (
                loss_adv
                + self.cfg.lambda_nce * loss_nce
                + self.cfg.lambda_glass * loss_glass
                + self.cfg.lambda_od * loss_od
                + self.cfg.lambda_swd * loss_swd
            )
            metrics["loss_od"] = float(loss_od.detach().item())
            metrics["loss_swd"] = float(loss_swd.detach().item())
            metrics.update(od_logs)

        loss_g.backward()
        self.opt_g.step()
        update_ema(self.gen_ema, self.gen, decay=self.cfg.ema_decay)

        metrics["loss_adv"] = float(loss_adv.detach().item())
        metrics["loss_g"] = float(loss_g.detach().item())
        return metrics
