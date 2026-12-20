"""Wave-5 Branch 3 (`Track C-Hybrid` / `Track C-Gen`) `LP-FT` + `REPA` + `R3GAN` + `WiSE-FT` Trainer.

Implements the complete 4-phase Branch 3 training & calibration lifecycle (`RESEARCH_WAVE5_BRANCH3_HYBRID_CGEN.md`):
  - **Phase 0 (`0 .. burn_in_steps`, default `250`)**: Freeze both `E_phi` (`12k`) and `D_psi`;
    burn in `OrthogonalPathologyProjectedDiscriminator` (`Kaiko ViT-B/8` + `PatchGAN-s1` +
    `HaarWaveletHF`) and Cross-Modal `PatchNCE` projection MLPs (`F_m`) so uncalibrated step-0
    discriminator gradients never damage the decoder or encoder.
  - **Phase 1 (`burn_in_steps .. lp_end_steps`, default `250 .. 2500`, `LP`)**: Keep `E_phi`
    `100%` frozen; train `DryBridgeLPFTGenerativeDecoder` (`~12.8M` params) with:
      1. Frozen `Kaiko ViT-B/8` Projected `R3GAN` + `HaarWaveletHF` + `PatchGAN-s1` (`ARB-01`
         physics-matched native-`I_0` rendering + Split-Space Lazy `R1/R2` via dedicated `opt_d_reg`),
      2. Tissue-Stratified `Kaiko` Token `SWD` (`0.000000` glass gradient via `OPUS-CRIT-02`),
      3. Zero-Domain-Shift **Cross-Modal Semantic `PatchNCE`** (`deep_pool2`: matching frozen
         PFM spatial tokens of `fake_he` against `E_phi(x_unst)` `s8/s16` features — `E_phi`
         never sees H&E pixels!) + low-res `1/4 & 1/8` Patch Self-Similarity (`LSeSim`) OD lock,
      4. **`REPA` + `VA-VAE` Relational Structural Alignment** (`d16/d8` pairwise SSM + `MRL-Cycle`
         anchoring frozen `Kaiko`/`CTransPath` embeddings of `fake_he` to `E_{12k}(x_unst)`),
      5. Smooth-Shifted Beer-Lambert Chromatin Contrast + Tissue-Fold Saturation Cap (`OPUS-CRIT-03`),
      6. `3x3` Physical Multi-View Overlap Mean Equivariance + Detached `beta-NLL` (`beta=0.5`)
         for pixelwise heteroscedastic OD variance calibration,
      7. Warm-Start-Safe Fixed EMA (`decay=0.995`, warm-started after `ema_start_step`).
  - **Phase 2 (`lp_end_steps .. total_steps`, default `2500 .. 5000`, `FT`)**: Keep `stages.0..1`,
    `downsamples.0`, `mrl_heads`, and `delta_nuisance_basis` `100%` frozen; selectively unfreeze
    `stem.freq_gate` (under Wave-4 `L_Haar-HH` + `1-3 px` Mie grit augmentation -> `HH/LL <= 0.35`)
    and `stages.2..3` + `head_norm + shared_proj` (`0.1x` LR) with `L2-SP` (`lambda=1e-3`) +
    Frozen `12k` MRL Replay Anchor (`cos >= 0.96`) + `3x3` `stride-8/z_shared` equivariance.
  - **Phase 3 (BN-Free Layer-Selective `WiSE-FT` + `24`-Fold `LOPO-CRC`)**: Convex weight-space
    blending (`0` `SWA-BN` needed thanks to `0` `BatchNorm2d`) + unified `Hybrid-CALIFUSE-CRC`
    (`w_orth=0.45, w_disp=0.20, w_od=0.35`, `w_jsd=0.0`) + pixelwise `im2im-uq` conformal bands.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.foundation_r3gan import (
    OrthogonalPathologyProjectedDiscriminator,
    PatchSampleMLP,
    R3GANFoundationLossEngine,
    _select_cuda_amp_dtype,
    _temporarily_freeze_disc,
    compute_multilayer_patchnce,
    ensure_spectral_norm_initialized,
    estimate_batch_native_i0,
    layer_selective_wiseft_blend,
)
from .cgen_models import (
    CTUMP_NATIVE_B0,
    CTUMP_STAIN_VECTORS,
    DryBridgeLPFTGenNet,
    extract_cgen_optical_sidechannel,
)
from .conformal_gate import CalifuseConformalGate, compute_selective_risk_coverage_metrics
from .losses import warp_tensor_homography_3x3
from .models import (
    BANNED_EVAL_TEACHERS,
    DEFAULT_NESTED_DIMS,
    FrozenPFMTeacherEnsemble,
    HaarDeGritStem,
)
from .trainer import (
    TrackCConfig,
    _DirectoryOrSyntheticBatchSource,
    _host_ram_gib,
    sample_projective_homography_3x3,
    set_deterministic_seed,
)

__all__ = [
    "CGenBeerLambertChromatinLoss",
    "CGenCrossModalPatchNCELoss",
    "CGenMVOHeteroscedasticBetaNLLLoss",
    "CGenREPAVFAlignmentLoss",
    "CGenTissueFoldCapLoss",
    "DryBridgeCGenConfig",
    "DryBridgeCGenTrainer",
    "FixedWarmStartEMA",
    "blend_cgen_wiseft_checkpoints",
    "calibrate_hybrid_lopo_conformal",
    "compute_l2sp_anchor_loss",
    "run_cgen_cli",
]


def _dev_type(t: torch.Tensor) -> str:
    return t.device.type if t.device.type in ("cuda", "cpu") else "cpu"


# =============================================================================
# 1. Warm-Start-Safe Fixed EMA (`HIGH-04`, `0` Step-0 Overwrite on Phase-2 Resume)
# =============================================================================
class FixedWarmStartEMA:
    """Fixed-decay EMA (`0.995`) without `step`-based 90% overwrite hazard (`HIGH-04`)."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.initialized = False
        self.shadow: "OrderedDict[str, torch.Tensor]" = OrderedDict(
            (k, v.detach().clone()) for k, v in model.state_dict().items()
        )

    @torch.no_grad()
    def sync_from(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].copy_(v.detach().to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))
            else:
                self.shadow[k] = v.detach().clone()
        self.initialized = True

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if not self.initialized:
            self.sync_from(model)
            return
        d = self.decay
        for k, v in model.state_dict().items():
            vd = v.detach()
            if k not in self.shadow:
                self.shadow[k] = vd.clone()
                continue
            buf = self.shadow[k]
            if buf.is_floating_point():
                buf.mul_(d).add_(vd.to(device=buf.device, dtype=buf.dtype), alpha=1.0 - d)
            else:
                buf.copy_(vd.to(device=buf.device, dtype=buf.dtype))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "initialized": self.initialized,
            "shadow": OrderedDict((k, v.detach().cpu()) for k, v in self.shadow.items()),
        }

    def load_state_dict(self, sd: Mapping[str, Any], device: Optional[torch.device] = None) -> None:
        self.decay = float(sd.get("decay", self.decay))
        self.initialized = bool(sd.get("initialized", True))
        raw = sd.get("shadow", {})
        self.shadow = OrderedDict()
        for k, v in raw.items():
            t = v.detach().clone()
            if device is not None:
                t = t.to(device)
            self.shadow[str(k)] = t


# =============================================================================
# 2. Optical & Cross-Modal Structural Loss Modules (`RESEARCH_WAVE5_BRANCH3`)
# =============================================================================
class CGenBeerLambertChromatinLoss(nn.Module):
    """Smooth-Shifted Beer-Lambert Chromatin Contrast & `H_dom` Guard (`OPUS-CRIT-03`).

    Uses smooth-shifted optical density (`delta=0.05, softplus beta=25`, `<=4.5x` gradient cap),
    detached glass `I_0` (`0.000000` glass grad), `5x5` eroded valid-optical tissue mask, and
    sorted tail-band means `[0.90..0.98] - [0.45..0.55]` (`0` single-pixel quantile spikes).
    """

    def __init__(
        self,
        mag: str = "10X",
        ema_decay: float = 0.98,
        deadzone: float = 0.08,
        h_dom_tau: float = 0.05,
        min_tissue_px: int = 128,
    ) -> None:
        super().__init__()
        mag_key = "4X" if "4" in str(mag).upper() else "10X"
        vecs = CTUMP_STAIN_VECTORS[mag_key]
        v_he = F.normalize(torch.tensor([vecs["v_h"], vecs["v_e"]], dtype=torch.float32), dim=1)
        self.register_buffer("pinv", torch.linalg.pinv(v_he))
        self.register_buffer("v_r", F.normalize(torch.linalg.cross(v_he[0], v_he[1]), dim=0))
        self.register_buffer(
            "i0_fallback",
            torch.tensor(CTUMP_NATIVE_B0[mag_key], dtype=torch.float32).view(1, 3, 1, 1),
        )
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("lap_k", lap.view(1, 1, 3, 3))
        self.h_dom_range = (0.14, 0.28) if mag_key == "4X" else (0.18, 0.34)
        self.ema_decay = float(ema_decay)
        self.deadzone = float(deadzone)
        self.h_dom_tau = float(h_dom_tau)
        self.min_tissue_px = int(min_tissue_px)

        self.register_buffer("ema_lap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_gap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_std_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def _unmix_od(
        self, x_m11: torch.Tensor, m_glass: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x01 = (x_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        with torch.no_grad():
            mg = (m_glass.detach().float() > 0.5).float()
            g_cnt = mg.sum(dim=(2, 3), keepdim=True)
            g_mean = (x01.detach() * mg).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
            fb = self.i0_fallback.to(device=x01.device, dtype=torch.float32)
            i0 = torch.where(g_cnt > 256.0, g_mean, fb).clamp(0.50, 0.96)
        delta = 0.05
        od = F.softplus(-torch.log10((x01 + delta) / (i0 + delta)), beta=25.0)
        c_he = torch.einsum("bchw,ck->bkhw", od, self.pinv.to(device=od.device)).clamp_min(0.0)
        with torch.no_grad():
            off_cone = torch.einsum("bchw,c->bhw", od.detach(), self.v_r.to(device=od.device)).abs().unsqueeze(1)
            xd = x01.detach()
            x_lum = 0.299 * xd[:, 0:1] + 0.587 * xd[:, 1:2] + 0.114 * xd[:, 2:3]
            i0_lum = 0.299 * i0[:, 0:1] + 0.587 * i0[:, 1:2] + 0.114 * i0[:, 2:3]
            valid_opt = (
                (xd.amin(dim=1, keepdim=True) >= 0.05)
                & (xd[:, 1:2] <= (i0[:, 1:2] + 0.06))
                & (x_lum <= (i0_lum + 0.08))
                & (off_cone <= 0.22)
            ).float()
        return c_he[:, 0:1], c_he[:, 1:2], valid_opt

    def _stats(
        self, c_h: torch.Tensor, c_e: torch.Tensor, m_tis: torch.Tensor, valid_opt: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        mt_bin = (m_tis.detach().float() > 0.5).float() * (valid_opt.detach().float() > 0.5).float()
        mt_in = (1.0 - F.max_pool2d(1.0 - mt_bin, 5, stride=1, padding=2)).clamp(0.0, 1.0)
        sel = mt_in > 0.5
        if int(sel.sum().item()) < self.min_tissue_px:
            return None
        lap_h = F.conv2d(F.pad(c_h, (1, 1, 1, 1), mode="reflect"), self.lap_k.to(device=c_h.device))
        lap_rms = torch.sqrt((lap_h.pow(2) * mt_in).sum() / mt_in.sum().clamp_min(1.0) + 1e-8)
        ch_vals = c_h[sel]
        ce_vals = c_e[sel]
        ch_sub = ch_vals[:: max(1, ch_vals.numel() // 8192)] if ch_vals.numel() > 8192 else ch_vals
        ch_sorted, _ = torch.sort(ch_sub)
        n = int(ch_sorted.numel())
        hi_s, hi_e = int(0.90 * n), max(int(0.90 * n) + 1, int(0.98 * n))
        mid_s, mid_e = int(0.45 * n), max(int(0.45 * n) + 1, int(0.55 * n))
        gap_h = (ch_sorted[hi_s:hi_e].mean() - ch_sorted[mid_s:mid_e].mean()).clamp_min(1e-4)
        std_h = ch_vals.std(unbiased=False).clamp_min(1e-4)
        h_dom = torch.sigmoid((ch_vals - ce_vals) / self.h_dom_tau).mean()
        return lap_rms, gap_h, std_h, h_dom

    def update_real_stats(
        self, real_m11: torch.Tensor, m_tis_real: torch.Tensor, m_glass_real: torch.Tensor
    ) -> bool:
        with torch.no_grad(), torch.amp.autocast(device_type=_dev_type(real_m11), enabled=False):
            rh, re_c, rv = self._unmix_od(real_m11.detach(), m_glass_real)
            st = self._stats(rh, re_c, m_tis_real, rv)
            if st is None:
                return False
            rlap, rgap, rstd, _ = st
            if not bool(self.initialized.item()):
                self.ema_lap_h.copy_(rlap)
                self.ema_gap_h.copy_(rgap)
                self.ema_std_h.copy_(rstd)
                self.initialized.fill_(True)
            else:
                d = self.ema_decay
                self.ema_lap_h.mul_(d).add_(rlap * (1.0 - d))
                self.ema_gap_h.mul_(d).add_(rgap * (1.0 - d))
                self.ema_std_h.mul_(d).add_(rstd * (1.0 - d))
            return True

    def forward(
        self,
        fake_m11: torch.Tensor,
        real_m11: torch.Tensor,
        m_tis_fake: torch.Tensor,
        m_glass_fake: torch.Tensor,
        m_tis_real: torch.Tensor,
        m_glass_real: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        self.update_real_stats(real_m11, m_tis_real, m_glass_real)
        if not bool(self.initialized.item()):
            return torch.zeros((), device=fake_m11.device, dtype=torch.float32), {}
        with torch.amp.autocast(device_type=_dev_type(fake_m11), enabled=False):
            fh, fe, fv = self._unmix_od(fake_m11, m_glass_fake)
            st = self._stats(fh, fe, m_tis_fake, fv)
            if st is None:
                return torch.zeros((), device=fake_m11.device, dtype=torch.float32), {}
            flap, fgap, fstd, fhdom = st
            dz = self.deadzone
            err_lap = F.relu((torch.log(flap + 1e-5) - torch.log(self.ema_lap_h + 1e-5)).abs() - dz)
            err_gap = F.relu((torch.log(fgap + 1e-5) - torch.log(self.ema_gap_h + 1e-5)).abs() - dz)
            err_std = F.relu((torch.log(fstd + 1e-5) - torch.log(self.ema_std_h + 1e-5)).abs() - dz)
            lo, hi = self.h_dom_range
            err_hdom = F.relu(lo - fhdom) + F.relu(fhdom - hi)
            loss = err_lap + 0.8 * err_gap + 0.5 * err_std + 2.0 * err_hdom
            return loss, {
                "loss_chrom": float(loss.detach().item()),
                "chrom_lap_ratio": float((flap / self.ema_lap_h.clamp_min(1e-5)).detach().item()),
                "chrom_hdom": float(fhdom.detach().item()),
            }


class CGenTissueFoldCapLoss(nn.Module):
    """Upper-tail optical density ceiling (`Q_0.99(||OD||_2)`, `min_od_cap=1.28`, `0` glass grad)."""

    def __init__(
        self,
        mag: str = "10X",
        quantile: float = 0.99,
        min_od_cap: float = 1.28,
        ema_decay: float = 0.98,
        min_tissue_px: int = 128,
    ) -> None:
        super().__init__()
        mag_key = "4X" if "4" in str(mag).upper() else "10X"
        self.register_buffer(
            "i0_fallback",
            torch.tensor(CTUMP_NATIVE_B0[mag_key], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.quantile = float(quantile)
        self.min_od_cap = float(min_od_cap)
        self.ema_decay = float(ema_decay)
        self.min_tissue_px = int(min_tissue_px)
        self.register_buffer("ema_od_cap", torch.tensor(self.min_od_cap, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def _od_norm_map(self, x_m11: torch.Tensor, m_glass: torch.Tensor) -> torch.Tensor:
        x01 = (x_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        with torch.no_grad():
            mg = (m_glass.detach().float() > 0.5).float()
            g_cnt = mg.sum(dim=(2, 3), keepdim=True)
            g_mean = (x01.detach() * mg).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
            fb = self.i0_fallback.to(device=x01.device, dtype=torch.float32)
            i0 = torch.where(g_cnt > 256.0, g_mean, fb).clamp(0.50, 0.96)
        od10 = (-torch.log10((x01.clamp_min(0.015) / i0).clamp(0.015, 1.0))).clamp_min(0.0)
        return torch.sqrt(od10.pow(2).sum(dim=1, keepdim=True) + 1e-8)

    @staticmethod
    def _erode5(m_tis: torch.Tensor) -> torch.Tensor:
        mb = (m_tis.detach().float() > 0.5).float()
        return (1.0 - F.max_pool2d(1.0 - mb, 5, stride=1, padding=2)).clamp(0.0, 1.0)

    def forward(
        self,
        fake_m11: torch.Tensor,
        real_m11: Optional[torch.Tensor],
        m_tis_fake: torch.Tensor,
        m_glass_fake: torch.Tensor,
        m_tis_real: Optional[torch.Tensor] = None,
        m_glass_real: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=_dev_type(fake_m11), enabled=False):
            if real_m11 is not None and m_tis_real is not None and m_glass_real is not None:
                with torch.no_grad():
                    od_r = self._od_norm_map(real_m11.detach(), m_glass_real)
                    mt_r = self._erode5(m_tis_real) > 0.5
                    if int(mt_r.sum().item()) >= self.min_tissue_px:
                        vals = od_r[mt_r]
                        if vals.numel() > 16384:
                            vals = vals[:: max(1, vals.numel() // 16384)]
                        qv = torch.quantile(vals, self.quantile).clamp(min=self.min_od_cap, max=2.60)
                        if not bool(self.initialized.item()):
                            self.ema_od_cap.copy_(qv)
                            self.initialized.fill_(True)
                        else:
                            self.ema_od_cap.mul_(self.ema_decay).add_(qv * (1.0 - self.ema_decay))

            tau = float(max(self.min_od_cap, float(self.ema_od_cap.detach().item())))
            od_f = self._od_norm_map(fake_m11, m_glass_fake)
            mt_in = self._erode5(m_tis_fake)
            denom = mt_in.sum()
            if float(denom.item()) < float(self.min_tissue_px):
                return torch.zeros((), device=fake_m11.device, dtype=torch.float32), {
                    "loss_fold_cap": 0.0,
                    "fold_tau": tau,
                }
            excess = F.relu(od_f - tau)
            loss = (excess.pow(2) * mt_in).sum() / (denom + 1.0)
            return loss, {
                "loss_fold_cap": float(loss.detach().item()),
                "fold_tau": tau,
            }


class CGenCrossModalPatchNCELoss(nn.Module):
    """Zero-Domain-Shift Cross-Modal Semantic `PatchNCE` (`PFM(fake_he) <-> E_C(x_unst)`).

    Solves the Frozen-Encoder `PatchNCE` domain-shift trap (`RESEARCH_WAVE5_BRANCH3 §4.3.3`):
    `E_C` ONLY ever processes unstained `x_unst` (`s8, s16`), while the frozen H&E foundation
    backbone (`Kaiko ViT-B/8` taps inside `D_proj`) processes synthesized `fake_he`. Separate
    2-layer query/key projection MLPs map matched spatial grids (`s8` and `s16`) into a shared
    unit sphere for tissue-prioritized InfoNCE, paired with a low-res `1/4 & 1/8` Patch
    Self-Similarity (`LSeSim`) optical-density structural lock (`w_od_ssim = 0.25`).
    """

    def __init__(
        self,
        pfm_channels: Sequence[int],
        enc_channels: Sequence[int],
        proj_dim: int = 256,
        num_patches: int = 256,
        tissue_frac: float = 0.85,
        temperature: float = 0.07,
        w_od_ssim: float = 0.25,
    ) -> None:
        super().__init__()
        if len(pfm_channels) != len(enc_channels) or not pfm_channels:
            raise ValueError("pfm_channels and enc_channels must be non-empty and equal length")
        self.q_mlp = PatchSampleMLP(list(pfm_channels), proj_dim=int(proj_dim))
        self.k_mlp = PatchSampleMLP(list(enc_channels), proj_dim=int(proj_dim))
        self.num_patches = int(num_patches)
        self.tissue_frac = float(tissue_frac)
        self.temperature = float(temperature)
        self.w_od_ssim = float(w_od_ssim)

    @staticmethod
    def _od_lsesim_loss(
        d_dry: torch.Tensor,
        od_total_pred: torch.Tensor,
        m_tissue: torch.Tensor,
        scales: Sequence[int] = (4, 8),
        max_tokens: int = 128,
    ) -> torch.Tensor:
        """Low-resolution `1/4 & 1/8` Patch Self-Similarity (`LSeSim`) OD lock (`0` Mie grit)."""
        losses: List[torch.Tensor] = []
        d_src = d_dry.detach().float()
        d_dst = od_total_pred.float()
        mt = m_tissue.detach().float().clamp(0.0, 1.0)
        if mt.shape[-2:] != d_dst.shape[-2:]:
            mt = F.interpolate(mt, size=d_dst.shape[-2:], mode="bilinear", align_corners=False)
        for s in scales:
            sp = max(2, int(s))
            src_s = F.avg_pool2d(d_src, kernel_size=sp, stride=sp)
            dst_s = F.avg_pool2d(d_dst, kernel_size=sp, stride=sp)
            mt_s = F.avg_pool2d(mt, kernel_size=sp, stride=sp)
            # Extract 3x3 local neighborhood descriptors per coarse cell
            u_src = F.unfold(F.pad(src_s, (1, 1, 1, 1), mode="reflect"), kernel_size=3)  # (B, 9, N)
            u_dst = F.unfold(F.pad(dst_s, (1, 1, 1, 1), mode="reflect"), kernel_size=3)  # (B, 9, N)
            bsz, _, n_tok = u_src.shape
            if n_tok < 4:
                continue
            step = max(1, n_tok // max(8, int(max_tokens)))
            u_src = u_src[:, :, ::step]
            u_dst = u_dst[:, :, ::step]
            w_tok = mt_s.flatten(2)[:, 0, ::step]  # (B, M)

            u_src_c = u_src - u_src.mean(dim=1, keepdim=True)
            u_dst_c = u_dst - u_dst.mean(dim=1, keepdim=True)
            qn = F.normalize(u_dst_c, p=2, dim=1, eps=1e-5)
            kn = F.normalize(u_src_c, p=2, dim=1, eps=1e-5)
            s_dst = torch.bmm(qn.transpose(1, 2), qn)
            s_src = torch.bmm(kn.transpose(1, 2), kn)
            pair_w = (w_tok.unsqueeze(2) * w_tok.unsqueeze(1)).clamp(0.0, 1.0)
            denom = pair_w.sum().clamp_min(1.0)
            losses.append(((s_dst - s_src).abs() * pair_w).sum() / denom)
        if not losses:
            return d_dst.new_tensor(0.0)
        return torch.stack(losses).mean()

    def forward(
        self,
        pfm_feat_list: Sequence[torch.Tensor],
        enc_feat_list: Sequence[torch.Tensor],
        *,
        m_tissue: Optional[torch.Tensor] = None,
        m_tissue_od: Optional[torch.Tensor] = None,
        d_dry: Optional[torch.Tensor] = None,
        od_total_pred: Optional[torch.Tensor] = None,
        detach_keys: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if len(pfm_feat_list) != len(enc_feat_list):
            raise ValueError(
                f"Mismatched cross-modal scale count: {len(pfm_feat_list)} vs {len(enc_feat_list)}"
            )
        aligned_q: List[torch.Tensor] = []
        aligned_k: List[torch.Tensor] = []
        for idx, (fq, fk) in enumerate(zip(pfm_feat_list, enc_feat_list)):
            k_src = fk.detach() if detach_keys else fk
            # Pool/align fine grids (`deep_pool2` on s8) so 1-3 px Mie grit never dominates PatchNCE
            if idx == 0 and fq.shape[-2] >= 28 and fk.shape[-2] >= 28:
                target_hw = (min(fq.shape[-2], fk.shape[-2]) // 2, min(fq.shape[-1], fk.shape[-1]) // 2)
            else:
                target_hw = (min(fq.shape[-2], fk.shape[-2]), min(fq.shape[-1], fk.shape[-1]))
            q_al = (
                F.interpolate(fq.float(), size=target_hw, mode="bilinear", align_corners=False)
                if fq.shape[-2:] != target_hw
                else fq.float()
            )
            k_al = (
                F.interpolate(k_src.float(), size=target_hw, mode="bilinear", align_corners=False)
                if k_src.shape[-2:] != target_hw
                else k_src.float()
            )
            aligned_q.append(q_al)
            aligned_k.append(k_al)

        nce_losses: List[torch.Tensor] = []
        for idx, (q_map, k_map) in enumerate(zip(aligned_q, aligned_k)):
            bsz, _, h, w = q_map.shape
            n_loc = h * w
            n_samp = min(self.num_patches, n_loc)
            if n_samp < 4:
                continue
            # Sample shared tissue-prioritized spatial indices across query & key
            q_flat = q_map.flatten(2).transpose(1, 2)  # (B, HW, Cq)
            k_flat = k_map.flatten(2).transpose(1, 2)  # (B, HW, Ck)
            if m_tissue is not None:
                mt_s = F.interpolate(m_tissue.detach().float(), size=(h, w), mode="bilinear", align_corners=False)
                mt_flat = mt_s.flatten(1)  # (B, HW)
            else:
                mt_flat = None

            sel_q_list: List[torch.Tensor] = []
            sel_k_list: List[torch.Tensor] = []
            for b in range(bsz):
                if mt_flat is not None:
                    tis_idx = torch.nonzero(mt_flat[b] > 0.35, as_tuple=False).squeeze(-1)
                    n_tis_target = int(round(n_samp * self.tissue_frac))
                    if tis_idx.numel() >= n_tis_target and n_tis_target > 0:
                        perm_t = torch.randperm(tis_idx.numel(), device=q_map.device)[:n_tis_target]
                        chosen_t = tis_idx[perm_t]
                        rem = n_samp - chosen_t.numel()
                        if rem > 0:
                            perm_all = torch.randperm(n_loc, device=q_map.device)[:rem]
                            idx_b = torch.cat([chosen_t, perm_all], dim=0)
                        else:
                            idx_b = chosen_t
                    else:
                        idx_b = torch.randperm(n_loc, device=q_map.device)[:n_samp]
                else:
                    idx_b = torch.randperm(n_loc, device=q_map.device)[:n_samp]
                sel_q_list.append(q_flat[b, idx_b])
                sel_k_list.append(k_flat[b, idx_b])

            q_sel = torch.stack(sel_q_list, dim=0)  # (B, N, Cq)
            k_sel = torch.stack(sel_k_list, dim=0)  # (B, N, Ck)
            with torch.amp.autocast(device_type=_dev_type(q_map), enabled=False):
                q_proj = F.normalize(self.q_mlp.mlps[idx](q_sel.float()).float(), p=2, dim=-1, eps=1e-6)
                k_proj = F.normalize(self.k_mlp.mlps[idx](k_sel.float()).float(), p=2, dim=-1, eps=1e-6)
                logits = torch.bmm(q_proj, k_proj.transpose(1, 2)) / self.temperature  # (B, N, N)
                targets = torch.arange(n_samp, device=q_map.device).unsqueeze(0).expand(bsz, -1)
                nce_losses.append(F.cross_entropy(logits.reshape(-1, n_samp), targets.reshape(-1)))

        with torch.amp.autocast(device_type=_dev_type(aligned_q[0]), enabled=False):
            nce_val = torch.stack(nce_losses).mean() if nce_losses else aligned_q[0].new_tensor(0.0, dtype=torch.float32)
            ssim_val = aligned_q[0].new_tensor(0.0, dtype=torch.float32)
            mt_od = m_tissue_od if m_tissue_od is not None else m_tissue
            if d_dry is not None and od_total_pred is not None and mt_od is not None and self.w_od_ssim > 0.0:
                ssim_val = self._od_lsesim_loss(d_dry, od_total_pred, mt_od)
            total = nce_val + self.w_od_ssim * ssim_val
        return total, {
            "loss_xnce": float(nce_val.detach().item()),
            "loss_od_lsesim": float(ssim_val.detach().item()),
        }


class CGenREPAVFAlignmentLoss(nn.Module):
    """`REPA` + `VA-VAE` Relational Structural Alignment & Frozen-`12k` `MRL-Cycle` Loss.

    Implements Eq. (4.3.4) of `RESEARCH_WAVE5_BRANCH3_HYBRID_CGEN.md`:
      1. `L_MRL-Cycle`: aligns frozen open-PFM global embeddings of synthesized `fake_he`
         (`Kaiko` & `CTransPath`, `LAW-04` compliant) to the frozen `step 12k` `DryBridge-MRL`
         teacher-aligned embeddings of `x_unst`.
      2. `L_VF-Struct`: margin-relaxed (`m2=0.15`) pairwise spatial self-similarity matrix matching
         between projected decoder taps `(d16, d8)` and frozen `step 12k` encoder pyramid `(s16, s8)`.
    """

    def __init__(
        self,
        dec_dims: Mapping[str, int],
        enc_dims: Mapping[str, int],
        margin_m2: float = 0.15,
        w_mrl_cycle: float = 0.50,
        w_vf_struct: float = 0.50,
    ) -> None:
        super().__init__()
        self.margin_m2 = float(margin_m2)
        self.w_mrl_cycle = float(w_mrl_cycle)
        self.w_vf_struct = float(w_vf_struct)
        self.repa_projs = nn.ModuleDict(
            {
                key: nn.Sequential(
                    nn.Conv2d(int(dec_dims[key]), int(enc_dims[key]), kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(int(enc_dims[key]), int(enc_dims[key]), kernel_size=1),
                )
                for key in dec_dims
                if key in enc_dims
            }
        )

    @staticmethod
    def _pairwise_ssm_margin_loss(
        proj_feat: torch.Tensor,
        ref_feat: torch.Tensor,
        margin: float,
        max_tokens: int = 128,
    ) -> torch.Tensor:
        pf = proj_feat.float()
        rf = ref_feat.detach().float()
        if pf.shape[-2:] != rf.shape[-2:]:
            pf = F.interpolate(pf, size=rf.shape[-2:], mode="bilinear", align_corners=False)
        p_tok = pf.flatten(2)  # (B, C, N)
        r_tok = rf.flatten(2)
        n = p_tok.shape[-1]
        if n > max_tokens:
            step = max(1, n // max_tokens)
            p_tok = p_tok[:, :, ::step]
            r_tok = r_tok[:, :, ::step]
        pn = F.normalize(p_tok, p=2, dim=1, eps=1e-6)
        rn = F.normalize(r_tok, p=2, dim=1, eps=1e-6)
        sp = torch.bmm(pn.transpose(1, 2), pn)
        sr = torch.bmm(rn.transpose(1, 2), rn)
        return F.relu((sp - sr).abs() - float(margin)).mean()

    def forward(
        self,
        *,
        dec_taps: Mapping[str, torch.Tensor],
        ref_enc_taps: Mapping[str, torch.Tensor],
        fake_pfm_embs: Optional[Mapping[str, torch.Tensor]] = None,
        ref_mrl_embs: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = next(iter(dec_taps.values())).device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        vf_terms: List[torch.Tensor] = []
        for key, proj in self.repa_projs.items():
            if key in dec_taps and key in ref_enc_taps:
                p_feat = proj(dec_taps[key])
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    vf_terms.append(self._pairwise_ssm_margin_loss(p_feat, ref_enc_taps[key], self.margin_m2))
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            l_vf = torch.stack(vf_terms).mean() if vf_terms else torch.zeros((), device=dev, dtype=torch.float32)

            mrl_terms: List[torch.Tensor] = []
            mrl_cos_vals: List[float] = []
            if fake_pfm_embs and ref_mrl_embs:
                for t_key, f_emb in fake_pfm_embs.items():
                    if t_key in ref_mrl_embs:
                        fu = F.normalize(f_emb.float(), p=2, dim=-1, eps=1e-6)
                        ru = F.normalize(ref_mrl_embs[t_key].detach().float(), p=2, dim=-1, eps=1e-6)
                        cos_v = (fu * ru).sum(dim=-1)
                        mrl_terms.append((1.0 - cos_v).mean())
                        mrl_cos_vals.append(float(cos_v.mean().detach().item()))
            l_mrl_cyc = torch.stack(mrl_terms).mean() if mrl_terms else torch.zeros((), device=dev, dtype=torch.float32)

            total = self.w_vf_struct * l_vf + self.w_mrl_cycle * l_mrl_cyc
        return total, {
            "loss_repa_vf": float(l_vf.detach().item()),
            "loss_mrl_cycle": float(l_mrl_cyc.detach().item()),
            "mrl_cycle_cos": float(np.mean(mrl_cos_vals)) if mrl_cos_vals else 0.0,
        }


class CGenMVOHeteroscedasticBetaNLLLoss(nn.Module):
    """Exact `3x3` Multi-View Overlap Mean Equivariance + Detached `beta-NLL` (`beta=0.5`).

    Strictly enforces `AGENTS.md` §2.1 (`3x3` homogeneous projective warps via
    `warp_tensor_homography_3x3`) and isolates variance-calibration gradients strictly inside
    `log_var_od` by detaching `delta_od^2` (Seitzer et al., ICLR 2022 `arXiv:2203.09168`),
    guaranteeing zero blur conflict with `R3GAN` chromatin sharpness.
    """

    def __init__(
        self,
        beta: float = 0.5,
        w_mean: float = 1.0,
        w_beta_nll: float = 0.35,
        w_var_eq: float = 0.15,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.beta = float(beta)
        self.w_mean = float(w_mean)
        self.w_beta_nll = float(w_beta_nll)
        self.w_var_eq = float(w_var_eq)
        self.eps = float(eps)

    def forward(
        self,
        *,
        conc_a: torch.Tensor,
        conc_b: torch.Tensor,
        var_a: torch.Tensor,
        var_b: torch.Tensor,
        tau_a: torch.Tensor,
        tau_b: torch.Tensor,
        homography_a_to_b_3x3: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=_dev_type(conc_a), enabled=False):
            warped_conc_a, valid_ov = warp_tensor_homography_3x3(
                conc_a.float(), homography_a_to_b_3x3, tau_a.detach().float()
            )
            warped_var_a, _ = warp_tensor_homography_3x3(
                var_a.float(), homography_a_to_b_3x3
            )
            m_ov = (valid_ov * tau_b.detach().float()).clamp(0.0, 1.0)
            denom = m_ov.sum().clamp_min(1.0)

            delta_od = warped_conc_a - conc_b.float()  # (B, 2, H, W)
            l_mean = (m_ov * torch.sqrt(delta_od.pow(2).sum(dim=1, keepdim=True) + 1e-6)).sum() / denom

            # Detached squared residual -> 100% of beta-NLL gradients stay inside log_var_od head
            sq_err_det = delta_od.detach().pow(2)
            sigma_pair_sq = (warped_var_a + var_b.float() + self.eps).clamp_min(self.eps)
            beta_weight = (sigma_pair_sq.detach() / 0.04).clamp(0.05, 25.0).pow(self.beta)
            nll_pix = 0.5 * beta_weight * ((sq_err_det + self.eps) / sigma_pair_sq + torch.log(sigma_pair_sq))
            l_beta_nll = (m_ov * nll_pix.mean(dim=1, keepdim=True)).sum() / denom

            log_va = torch.log(warped_var_a.clamp_min(self.eps))
            log_vb = torch.log(var_b.float().clamp_min(self.eps))
            l_var_eq = (m_ov * (log_va - log_vb).abs().mean(dim=1, keepdim=True)).sum() / denom

            total = self.w_beta_nll * l_beta_nll + self.w_var_eq * l_var_eq
            if self.w_mean > 0.0:
                total = total + self.w_mean * l_mean
            od_mae = float((m_ov * delta_od.detach().abs().mean(dim=1, keepdim=True)).sum().item() / float(denom.item()))
            return total, {
                "loss_mvo_total": float(total.detach().item()),
                "loss_mvo_mean": float(l_mean.detach().item()),
                "loss_beta_nll": float(l_beta_nll.detach().item()),
                "mvo_od_mae": od_mae,
                "var_od_mean": float((m_ov * var_b.detach().float().mean(dim=1, keepdim=True)).sum().item() / float(denom.item())),
            }


def compute_l2sp_anchor_loss(
    model: DryBridgeLPFTGenNet,
    parent_encoder_params: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Compute `L2-SP` weight-space drift penalty `||phi_unfrz - phi_12k||_2^2` on unfrozen encoder."""
    dev = next(model.encoder.parameters()).device
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        acc = torch.zeros((), device=dev, dtype=torch.float32)
        n_elems = 0
        for name, p in model.encoder.named_parameters():
            if not p.requires_grad or name.startswith("stem.freq_gate."):
                continue
            if name in parent_encoder_params:
                ref = parent_encoder_params[name].to(device=dev, dtype=torch.float32)
                acc = acc + (p.float() - ref).pow(2).sum()
                n_elems += int(p.numel())
        if n_elems == 0:
            return acc
        return acc / float(n_elems)


# =============================================================================
# 3. Phase 3: BN-Free Layer-Selective `WiSE-FT` & Unified `24`-Fold `LOPO-CRC`
# =============================================================================
def blend_cgen_wiseft_checkpoints(
    parent_12k_encoder_sd: Mapping[str, torch.Tensor],
    lp_model_sd: Mapping[str, torch.Tensor],
    ft_model_sd: Mapping[str, torch.Tensor],
    *,
    alpha_encoder: float = 0.10,
    alpha_decoder: float = 0.50,
) -> "OrderedDict[str, torch.Tensor]":
    """BN-free layer-selective `WiSE-FT` blending (`RESEARCH_WAVE5_BRANCH3 §5.2`, `0` `SWA-BN`).

    Exact blending rule:
      - `encoder.stem.freq_gate.*`: `alpha = 1.0` (locks Phase-2 `L_Haar-HH` `HH/LL <= 0.35`).
      - `encoder.stages.0..1.*`, `encoder.downsamples.0.*`, `encoder.mrl_heads.*`: `alpha = 0.0`
        (100% locked to `step 12,000` foundation weights).
      - `encoder.stages.2..3.*`, `encoder.downsamples.1..2.*`, `encoder.head_norm.*`,
        `encoder.shared_proj.*`: `(1 - alpha_encoder) * phi_12k + alpha_encoder * phi_FT`.
      - `decoder.*`: `(1 - alpha_decoder) * psi_LP + alpha_decoder * psi_FT`.
    """
    ae = float(max(0.0, min(1.0, alpha_encoder)))
    ad = float(max(0.0, min(1.0, alpha_decoder)))

    # Assemble complete parent state dict combining `12k` encoder + `LP` decoder
    parent_full: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for k, v in lp_model_sd.items():
        if k.startswith("encoder."):
            sub = k[len("encoder.") :]
            parent_full[k] = parent_12k_encoder_sd.get(sub, v)
        else:
            parent_full[k] = v

    prefix_alphas = {
        "encoder.stem.freq_gate.": 1.0,
        "encoder.stages.0.": 0.0,
        "encoder.stages.1.": 0.0,
        "encoder.downsamples.0.": 0.0,
        "encoder.mrl_heads.": 0.0,
        "encoder.stages.2.": ae,
        "encoder.stages.3.": ae,
        "encoder.downsamples.1.": ae,
        "encoder.downsamples.2.": ae,
        "encoder.head_norm.": ae,
        "encoder.shared_proj.": ae,
        "decoder.": ad,
    }
    return layer_selective_wiseft_blend(
        parent_full,
        ft_model_sd,
        prefix_alphas=prefix_alphas,
        default_alpha=0.0,
    )


@torch.no_grad()
def calibrate_hybrid_lopo_conformal(
    *,
    z_clean_a: torch.Tensor,
    z_clean_b: torch.Tensor,
    var_od_q90: Sequence[float],
    errors: Sequence[float],
    patient_ids: Sequence[str],
    pixel_abs_errors: Optional[Sequence[float]] = None,
    pixel_stds: Optional[Sequence[float]] = None,
    w_orth: float = 0.45,
    w_disp: float = 0.20,
    w_od: float = 0.35,
    alpha: float = 0.10,
    eval_alphas: Sequence[float] = (0.05, 0.10),
    n_folds: Optional[int] = None,
    subspace_dim: int = 24,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Calibrate unified `Hybrid-CALIFUSE-CRC` (`w_jsd=0.0`) + `im2im-uq` pixelwise OD bands.

    Computes `S_hybrid = w_orth * 2*tanh(0.35 * orth) + w_disp * (1 - cos(z_a, z_b)) +
    w_od * (q90_var_od / s_cal)` with zero untrained-classifier JSD noise and runs exact
    patient-clustered `LOPO` / `K`-fold Cross-Conformal Risk Control (`LAW-01`).
    """
    n = int(z_clean_a.shape[0])
    if n < 4 or z_clean_b.shape != z_clean_a.shape:
        raise ValueError("z_clean_a and z_clean_b must have identical 2D shape (N >= 4, D)")
    od_arr = np.asarray(var_od_q90, dtype=np.float64).reshape(-1)
    if od_arr.size != n:
        raise ValueError(f"Expected {n} var_od_q90 entries, got {od_arr.size}")

    gate = CalifuseConformalGate(
        w_jsd=0.0,
        w_orth=float(w_orth),
        w_disp=float(w_disp),
        subspace_dim=min(int(subspace_dim), max(2, n // 2)),
    )
    gate.fit_ood_subspace(z_clean_a)
    orth = gate.ood_detector.score(z_clean_a).float()
    orth_scaled = torch.tanh(0.35 * orth) * 2.0

    u1 = F.normalize(z_clean_a.float(), p=2, dim=-1, eps=1e-6)
    u2 = F.normalize(z_clean_b.float(), p=2, dim=-1, eps=1e-6)
    disp = (1.0 - (u1 * u2).sum(dim=-1)).clamp(0.0, 2.0)

    s_cal = float(np.median(od_arr)) + 1e-6
    od_scaled = torch.tensor(od_arr / s_cal, dtype=torch.float32, device=orth.device).clamp(0.0, 4.0)

    w_sum = max(1e-8, float(w_orth) + float(w_disp) + float(w_od))
    scores = (
        (float(w_orth) / w_sum) * orth_scaled
        + (float(w_disp) / w_sum) * disp
        + (float(w_od) / w_sum) * od_scaled
    )
    scores_np = scores.cpu().numpy().tolist()

    crc_res = gate.calibrate_cross_conformal(
        scores=scores_np,
        errors=errors,
        patient_ids=patient_ids,
        alpha=float(alpha),
        n_folds=n_folds,
        eval_alphas=eval_alphas,
        seed=int(seed),
    )

    # Optional pixelwise `im2im-uq` scalar multiplier `lambda_hat` (`Angelopoulos et al. ICML 2022`)
    im2im_summary: Dict[str, Any] = {}
    if pixel_abs_errors is not None and pixel_stds is not None:
        p_err = np.asarray(pixel_abs_errors, dtype=np.float64).reshape(-1)
        p_std = np.asarray(pixel_stds, dtype=np.float64).reshape(-1).clip(1e-4, None)
        if p_err.size > 0 and p_err.size == p_std.size:
            ratios = p_err / p_std
            m = float(ratios.size)
            for a_val in eval_alphas:
                q_level = min(1.0, math.ceil((1.0 - float(a_val)) * (m + 1.0)) / m)
                lam_hat = float(np.quantile(ratios, q_level, method="higher"))
                im2im_summary[f"alpha_{float(a_val):.2f}"] = {
                    "lambda_hat": lam_hat,
                    "empirical_coverage": float(np.mean(p_err <= lam_hat * p_std)),
                }

    rc_stats = compute_selective_risk_coverage_metrics(scores_np, errors)
    return {
        "s_cal_var_od_q90": s_cal,
        "weights": {"w_jsd": 0.0, "w_orth": float(w_orth), "w_disp": float(w_disp), "w_od": float(w_od)},
        "lopo_crc": crc_res,
        "im2im_uq": im2im_summary,
        "selective_rc": rc_stats,
    }


# =============================================================================
# 4. End-to-End `DryBridgeCGenConfig` & `DryBridgeCGenTrainer`
# =============================================================================
@dataclass
class DryBridgeCGenConfig:
    """Configuration for Wave-5 Branch 3 (`DryBridgeLPFTGenNet` `LP-FT` + `R3GAN` + `WiSE-FT`)."""

    data_root: str = ""
    patient_manifest: str = ""
    overlap_manifest: str = ""
    parent_encoder_ckpt: str = ""
    out_dir: str = "./runs/track_c_hybrid_cgen"
    variant: str = "base"
    mag: str = "10X"
    teachers: Tuple[str, ...] = ("kaiko_vitb8", "ctranspath")
    pretrained_teachers: bool = True
    mock_disc_backbone: bool = False
    crop_size: int = 256
    batch_size: int = 8
    grad_accum_steps: int = 1
    use_amp: bool = True
    total_steps: int = 5000
    burn_in_steps: int = 250
    lp_end_steps: int = 2500
    lr_g_lp: float = 1.5e-4
    lr_g_ft: float = 1.0e-4
    lr_freq_gate_ft: float = 5.0e-5
    lr_enc_deep_ft: float = 1.0e-5
    lr_d: float = 7.5e-5
    weight_decay: float = 1e-4
    reg_every: int = 8
    ema_decay: float = 0.995
    ema_start_step: int = 500
    rae_sigma_start: float = 0.05
    rae_sigma_end: float = 0.01
    lambda_adv: float = 1.0
    lambda_swd: float = 2.5
    lambda_xnce: float = 1.0
    lambda_repa: float = 0.50
    lambda_chrom: float = 0.40
    lambda_fold: float = 0.30
    lambda_mvo: float = 0.50
    lambda_haar_hh: float = 0.25
    lambda_l2sp: float = 1e-3
    lambda_mrl_anchor: float = 0.50
    lambda_enc_equiv: float = 0.30
    wiseft_alpha_enc: float = 0.10
    wiseft_alpha_dec: float = 0.50
    conformal_alpha: float = 0.10
    log_every: int = 25
    save_every: int = 500
    seed: int = 2026
    smoke_test: bool = False
    resume: str = ""


class DryBridgeCGenTrainer:
    """Full 4-Phase `LP-FT` Generative Beer-Lambert Trainer on Frozen `DryBridge-MRL` (`12k`)."""

    def __init__(
        self,
        cfg: DryBridgeCGenConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg
        set_deterministic_seed(cfg.seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Cap OpenCV thread arenas cleanly on Standard 12.7 GiB Host-RAM VMs
        self.host_ram_gib = _host_ram_gib()
        if self.host_ram_gib < 24.0:
            try:
                import cv2  # type: ignore

                cv2.setNumThreads(1)
            except Exception:
                pass

        if self.cfg.use_amp and self.device.type == "cuda":
            self.amp_dtype, self.use_grad_scaler = _select_cuda_amp_dtype(self.device)
            self.use_amp = self.amp_dtype != torch.float32
        else:
            self.amp_dtype = torch.float32
            self.use_grad_scaler = False
            self.use_amp = False
        self.scaler_g = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))
        self.scaler_fm = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))

        for t_key in cfg.teachers:
            if str(t_key).strip().lower() in BANNED_EVAL_TEACHERS:
                raise ValueError(f"LAW-04 violation: {t_key!r} is strictly banned from Track C-Gen training")

        eff_variant = "tiny" if cfg.smoke_test and cfg.variant == "base" else cfg.variant
        use_pretrained = bool(cfg.pretrained_teachers and not cfg.smoke_test)
        use_mock_disc = bool(cfg.mock_disc_backbone or cfg.smoke_test or not use_pretrained)

        # Frozen open-PFM teacher ensemble (`Kaiko` & `CTransPath` for `MRL-Cycle`; `LAW-04` safe)
        self.teachers = FrozenPFMTeacherEnsemble(
            teacher_keys=cfg.teachers,
            pretrained=use_pretrained,
            allow_mock_fallback=bool(cfg.smoke_test or self.device.type != "cuda"),
        ).to(self.device)

        self.model = DryBridgeLPFTGenNet(
            teacher_dims=self.teachers.teacher_dims,
            nested_dims=DEFAULT_NESTED_DIMS,
            num_classes=4,
            variant=eff_variant,
            mag=cfg.mag,
        ).to(self.device)

        # Load completed `step 12,000` `DryBridgeMRLStudent` parent weights strictly if provided
        self.parent_ckpt_meta: Dict[str, Any] = {}
        if cfg.parent_encoder_ckpt and Path(cfg.parent_encoder_ckpt).is_file():
            self.parent_ckpt_meta = self.model.load_parent_encoder_checkpoint(
                cfg.parent_encoder_ckpt, map_location=self.device
            )

        # Snapshot parent `12k` encoder weights & frozen replay copy for Phase-2 `L2-SP` + `MRL-Anchor`
        self.parent_encoder_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in self.model.encoder.state_dict().items()
        )
        self.parent_encoder_params: Dict[str, torch.Tensor] = {
            k: p.detach().cpu().clone() for k, p in self.model.encoder.named_parameters()
        }
        self.frozen_ref_encoder = copy.deepcopy(self.model.encoder).to(self.device)
        self.frozen_ref_encoder.eval()
        for p in self.frozen_ref_encoder.parameters():
            p.requires_grad_(False)

        # Shared Wave-5 Frozen `Kaiko ViT-B/8` Projected `R3GAN` + `HaarWaveletHF` + `PatchGAN-s1`
        self.disc = OrthogonalPathologyProjectedDiscriminator(
            backbone="kaiko_vitb8",
            include_haar_hf=True,
            include_patch_s1=True,
            dual_scale=True,
            shift_jitter=7,
            proj_ch=128,
            mock_backbone=use_mock_disc,
        ).to(self.device)
        ensure_spectral_norm_initialized(self.disc, n_iters=2)

        self.r3gan_engine = R3GANFoundationLossEngine(
            self.disc,
            lr_d=cfg.lr_d,
            betas=(0.5, 0.99),
            reg_every=cfg.reg_every,
            r3_burn_in=min(cfg.burn_in_steps, 500),
            r3_ramp=max(20, cfg.lp_end_steps),
            swd_num_proj=32 if cfg.smoke_test else 128,
            swd_num_quantiles=64 if cfg.smoke_test else 256,
            use_amp=bool(cfg.use_amp),
        )

        # Infer projected PFM tap channels dynamically once for Cross-Modal `PatchNCE` (`s8, s16`)
        with torch.no_grad():
            probe = torch.zeros((1, 3, 64 if cfg.smoke_test else 224, 64 if cfg.smoke_test else 224), device=self.device)
            probe_out = self.disc.forward_split(probe, return_tokens=False)
            pfm_maps = probe_out.get("feat_maps_detached") or []
            if len(pfm_maps) >= 2:
                self._xnce_pfm_indices = (0, min(2, len(pfm_maps) - 1))
                pfm_chs = [int(pfm_maps[i].shape[1]) for i in self._xnce_pfm_indices]
            elif len(pfm_maps) == 1:
                self._xnce_pfm_indices = (0, 0)
                pfm_chs = [int(pfm_maps[0].shape[1]), int(pfm_maps[0].shape[1])]
            else:
                self._xnce_pfm_indices = ()
                pfm_chs = [3, 3]

        enc_s8_ch, enc_s16_ch = int(self.model.encoder_dims[1]), int(self.model.encoder_dims[2])
        self.xnce_loss = CGenCrossModalPatchNCELoss(
            pfm_channels=pfm_chs,
            enc_channels=(enc_s8_ch, enc_s16_ch),
            proj_dim=64 if cfg.smoke_test else 256,
            num_patches=32 if cfg.smoke_test else 256,
            w_od_ssim=0.25,
        ).to(self.device)
        self.repa_loss = CGenREPAVFAlignmentLoss(
            dec_dims=self.model.decoder.repa_dims,
            enc_dims={"d16": enc_s16_ch, "d8": enc_s8_ch},
        ).to(self.device)
        self.chrom_loss = CGenBeerLambertChromatinLoss(
            mag=cfg.mag,
            min_tissue_px=16 if cfg.smoke_test else 128,
        ).to(self.device)
        self.fold_loss = CGenTissueFoldCapLoss(
            mag=cfg.mag,
            min_tissue_px=16 if cfg.smoke_test else 128,
        ).to(self.device)
        self.mvo_loss = CGenMVOHeteroscedasticBetaNLLLoss().to(self.device)

        self.opt_fm = torch.optim.AdamW(
            list(self.xnce_loss.parameters()) + list(self.repa_loss.parameters()),
            lr=cfg.lr_g_lp,
            betas=(0.0, 0.99),
            weight_decay=cfg.weight_decay,
        )
        self.opt_g: Optional[torch.optim.Optimizer] = None
        self.ema = FixedWarmStartEMA(self.model, decay=cfg.ema_decay)
        self.lp_snapshot_sd: Optional["OrderedDict[str, torch.Tensor]"] = None
        self.step_count = 0
        self._active_phase: str = ""

        self._switch_phase("phase0_burnin" if cfg.burn_in_steps > 0 else "phase1_lp")
        if cfg.resume and Path(cfg.resume).is_file():
            self.load_checkpoint(Path(cfg.resume))

    def _switch_phase(self, phase: str) -> None:
        if phase == self._active_phase:
            return
        self._active_phase = phase
        self.model.set_training_phase(phase)
        if phase == "phase0_burnin":
            self.opt_g = None
        elif phase == "phase1_lp":
            dec_decay, dec_nodecay = [], []
            for n, p in self.model.decoder.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or n.endswith(".bias") or "norm" in n.lower():
                    dec_nodecay.append(p)
                else:
                    dec_decay.append(p)
            self.opt_g = torch.optim.AdamW(
                [
                    {"params": dec_decay, "lr": self.cfg.lr_g_lp, "weight_decay": self.cfg.weight_decay},
                    {"params": dec_nodecay, "lr": self.cfg.lr_g_lp, "weight_decay": 0.0},
                ],
                betas=(0.0, 0.99),
            )
        else:
            groups = self.model.phase2_parameter_groups(
                lr_decoder=self.cfg.lr_g_ft,
                lr_freq_gate=self.cfg.lr_freq_gate_ft,
                lr_encoder_deep=self.cfg.lr_enc_deep_ft,
                weight_decay=self.cfg.weight_decay,
            )
            self.opt_g = torch.optim.AdamW(groups, betas=(0.0, 0.99))

    def _phase_for_step(self, step: int) -> str:
        if step <= self.cfg.burn_in_steps:
            return "phase0_burnin"
        if step <= self.cfg.lp_end_steps:
            return "phase1_lp"
        return "phase2_ft"

    def _rae_sigma_for_step(self, step: int) -> float:
        if step <= self.cfg.burn_in_steps:
            return 0.0
        span = max(1, self.cfg.total_steps - self.cfg.burn_in_steps)
        prog = min(1.0, max(0.0, float(step - self.cfg.burn_in_steps) / float(span)))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(self.cfg.rae_sigma_end + (self.cfg.rae_sigma_start - self.cfg.rae_sigma_end) * cos_w)

    @staticmethod
    def _augment_mie_grit(x_01: torch.Tensor, prob: float = 0.50) -> torch.Tensor:
        """Apply tissue-masked `1-3 px` bandpass dry Mie grit during Phase-2 (`L_Haar-HH`)."""
        bsz, _, h, w = x_01.shape
        apply_mask = (torch.rand((bsz, 1, 1, 1), device=x_01.device) < float(prob)).float()
        if float(apply_mask.sum().item()) == 0.0:
            return x_01
        xi = torch.randn((bsz, 1, h, w), device=x_01.device, dtype=torch.float32)
        xi_lp = F.avg_pool2d(F.pad(xi, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        xi_bp = xi - xi_lp
        xi_bp = xi_bp / xi_bp.flatten(1).std(dim=1).view(bsz, 1, 1, 1).clamp_min(1e-4)
        tis = (0.78 - x_01.float().mean(dim=1, keepdim=True)).clamp(0.0, 0.40) / 0.40
        amp = 0.03 + 0.04 * torch.rand((bsz, 1, 1, 1), device=x_01.device)
        out = (x_01.float() + apply_mask * amp * tis * xi_bp).clamp(0.0, 1.0)
        return out.to(dtype=x_01.dtype)

    def _extract_pfm_spatial_taps(self, fake_m11: torch.Tensor) -> List[torch.Tensor]:
        """Backward-compatible wrapper returning frozen `Kaiko` spatial maps from `self.disc`."""
        dummy_s8 = fake_m11.new_zeros((fake_m11.shape[0], 1, max(1, fake_m11.shape[-2] // 8), max(1, fake_m11.shape[-1] // 8)))
        dummy_s16 = fake_m11.new_zeros((fake_m11.shape[0], 1, max(1, fake_m11.shape[-2] // 16), max(1, fake_m11.shape[-1] // 16)))
        dummy_m = fake_m11.new_ones((fake_m11.shape[0], 1, fake_m11.shape[-2], fake_m11.shape[-1]))
        taps, _, _ = self._extract_pfm_spatial_taps_and_crop_enc(fake_m11, dummy_s8, dummy_s16, dummy_m)
        return taps

    def _extract_pfm_spatial_taps_and_crop_enc(
        self,
        fake_m11: torch.Tensor,
        s8: torch.Tensor,
        s16: torch.Tensor,
        m_tis: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        """Extract frozen `Kaiko` spatial maps and crop `(s8, s16, m_tis)` to the exact same FOV."""
        if not self._xnce_pfm_indices:
            return [fake_m11, F.avg_pool2d(fake_m11, kernel_size=2, stride=2)], [s8, s16], m_tis
        # Reuse `disc`'s frozen backbone without detaching `fake_m11` so G receives NCE gradients
        split_out: Mapping[str, Any] = {}
        if hasattr(self.disc, "forward_split"):
            with _temporarily_freeze_disc(self.disc):
                split_out = self.disc.forward_split(fake_m11, return_tokens=True, stochastic=False)
            raw_maps = split_out.get("kaiko_tokens") or split_out.get("feat_maps_detached") or []
        else:
            raw_maps = []
        taps = [raw_maps[min(idx, len(raw_maps) - 1)] for idx in self._xnce_pfm_indices]
        meta = split_out.get("view_meta") if isinstance(split_out, Mapping) else None
        if isinstance(meta, Mapping) and meta.get("y0") is not None and meta.get("x0") is not None:
            y0, x0, s = int(meta["y0"]), int(meta["x0"]), int(meta.get("crop_size") or 224)
            s8_c = s8[..., y0 // 8 : (y0 + s) // 8, x0 // 8 : (x0 + s) // 8]
            s16_c = s16[..., y0 // 16 : (y0 + s) // 16, x0 // 16 : (x0 + s) // 16]
            m_c = m_tis[..., y0 : y0 + s, x0 : x0 + s]
            return taps, [s8_c, s16_c], m_c
        return taps, [s8, s16], m_tis

    def train_step(
        self,
        *,
        unst_a_01: torch.Tensor,
        unst_b_01: torch.Tensor,
        real_he_01: torch.Tensor,
        homography_a_to_b_3x3: torch.Tensor,
        step: int,
        micro_step: int = 0,
        accum_steps: int = 1,
    ) -> Dict[str, float]:
        """Execute one `LP-FT` step (or micro-step when ``accum_steps > 1``)."""
        phase = self._phase_for_step(step)
        self._switch_phase(phase)
        accum = max(1, int(accum_steps))
        m_idx = max(0, min(int(micro_step), accum - 1))
        is_first_micro = m_idx == 0
        is_last_micro = m_idx == (accum - 1)
        inv_accum = 1.0 / float(accum)

        use_amp = bool(self.use_amp and self.device.type == "cuda")
        amp_dtype = self.amp_dtype if use_amp else torch.float32
        use_scaler = bool(self.use_grad_scaler)

        real_he_01 = real_he_01.to(self.device).clamp(0.0, 1.0)
        real_m11 = real_he_01 * 2.0 - 1.0
        unst_a_in = unst_a_01.to(self.device).clamp(0.0, 1.0)
        unst_b_in = unst_b_01.to(self.device).clamp(0.0, 1.0)
        if phase == "phase2_ft":
            unst_a_in = self._augment_mie_grit(unst_a_in, prob=0.50)

        # ARB-01: detached native open-glass I_0 from real H&E batch eliminates white-balance D shortcut
        native_i0 = estimate_batch_native_i0(real_he_01)
        real_opt = extract_cgen_optical_sidechannel(real_he_01, mag=self.cfg.mag)
        m_tis_real = real_opt["m_tissue"]
        m_glass_real = real_opt["m_glass"]

        metrics: Dict[str, float] = {
            "step": float(step),
            "phase_id": float(["phase0_burnin", "phase1_lp", "phase2_ft"].index(phase)),
        }

        # ------------------------------------------------------------------
        # Step A: Discriminator step (`RpGAN` + Split-Space Lazy `R1/R2`)
        # ------------------------------------------------------------------
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            out_a_det = self.model(
                unst_a_in,
                input_range="01",
                i0_mode="raw_native",
                native_i0_override=native_i0,
                rae_noise_sigma=0.0,
            )
            fake_det_m11 = out_a_det["fake_he_m11"].detach()

        d_logs = self.r3gan_engine.d_step(
            real_m11,
            fake_det_m11,
            step=step,
            grad_clip=5.0,
            micro_step=m_idx,
            accum_steps=accum,
        )
        metrics.update({f"d_{k}" if not k.startswith("d_") else k: float(v) for k, v in d_logs.items()})

        # Phase 0 (`burn-in`): warm up `D` and Cross-Modal `PatchNCE` MLPs `F_m` ONLY (`E+D` 100% frozen)
        if phase == "phase0_burnin":
            if is_first_micro:
                self.opt_fm.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                pfm_taps_det, enc_k_det, m_tis_det_c = self._extract_pfm_spatial_taps_and_crop_enc(
                    fake_det_m11,
                    out_a_det["s8"].detach(),
                    out_a_det["s16"].detach(),
                    out_a_det["m_tissue"],
                )
                xnce_val, xnce_logs = self.xnce_loss(
                    [t.detach() for t in pfm_taps_det],
                    enc_k_det,
                    m_tissue=m_tis_det_c,
                    detach_keys=True,
                )
            xnce_scaled = xnce_val.float() * inv_accum
            if use_scaler:
                self.scaler_fm.scale(xnce_scaled).backward()
                if is_last_micro:
                    self.scaler_fm.unscale_(self.opt_fm)
                    torch.nn.utils.clip_grad_norm_(self.xnce_loss.parameters(), max_norm=2.0)
                    self.scaler_fm.step(self.opt_fm)
                    self.scaler_fm.update()
            else:
                xnce_scaled.backward()
                if is_last_micro:
                    torch.nn.utils.clip_grad_norm_(self.xnce_loss.parameters(), max_norm=2.0)
                    self.opt_fm.step()
            metrics.update(xnce_logs)
            metrics["loss_g_total"] = float(xnce_val.detach().item())
            return metrics

        del out_a_det, fake_det_m11

        # ------------------------------------------------------------------
        # Step B: Generator (+ selective Phase-2 encoder) step
        # ------------------------------------------------------------------
        assert self.opt_g is not None
        if is_first_micro:
            self.opt_g.zero_grad(set_to_none=True)
            self.opt_fm.zero_grad(set_to_none=True)

        rae_sig = self._rae_sigma_for_step(step)
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            ref_out = self.frozen_ref_encoder(unst_a_in)
            ref_s8 = ref_out["stride8_feat"].detach()
            ref_s16 = self.frozen_ref_encoder.stages[2](
                self.frozen_ref_encoder.downsamples[1](ref_s8)
            ).detach()
            ref_mrl_embs = {k: v.detach() for k, v in ref_out["teacher_embeddings"].items()}

        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            out_a = self.model(
                unst_a_in,
                input_range="01",
                i0_mode="raw_native",
                native_i0_override=native_i0,
                rae_noise_sigma=rae_sig,
            )
            out_b = self.model(
                unst_b_in,
                input_range="01",
                i0_mode="raw_native",
                native_i0_override=native_i0,
                rae_noise_sigma=rae_sig,
            )
            fake_m11 = out_a["fake_he_m11"]
            m_tis_fake = out_a["m_tissue"]
            m_glass_fake = out_a["m_glass"]

            # 1. R3GAN Adversarial + Zero-Extra-ViT Tissue-Stratified Kaiko Token SWD (`OPUS-CRIT-02`)
            loss_adv_swd, adv_logs = self.r3gan_engine.compute_g_adv_and_swd(
                real_m11,
                fake_m11,
                m_tis_fake_01=m_tis_fake,
                m_tis_real_01=m_tis_real,
                lambda_adv=self.cfg.lambda_adv,
                lambda_swd=self.cfg.lambda_swd,
            )

            # 2. Zero-Domain-Shift Cross-Modal Semantic PatchNCE (`PFM(fake_he) <-> E_C(x_unst)`)
            pfm_taps, enc_k_xnce, m_tis_xnce = self._extract_pfm_spatial_taps_and_crop_enc(
                fake_m11,
                out_a["s8"],
                out_a["s16"],
                m_tis_fake,
            )
            loss_xnce, xnce_logs = self.xnce_loss(
                pfm_taps,
                enc_k_xnce,
                m_tissue=m_tis_xnce,
                m_tissue_od=m_tis_fake,
                d_dry=out_a["d_dry"],
                od_total_pred=(out_a["c_h"] + out_a["c_e"]),
                detach_keys=(phase == "phase1_lp"),
            )

            # 3. REPA + VA-VAE Relational Alignment + Frozen Open-PFM MRL-Cycle (`LAW-04` compliant)
            # Differentiable forward through frozen PFM teachers on `fake_he_01`
            fake_pfm_embs: Dict[str, torch.Tensor] = {}
            x_he_01 = out_a["rgb_native_01"].clamp(0.0, 1.0)
            for t_key, net in self.teachers.teachers.items():
                spec = self.teachers.specs[t_key]
                xin = (
                    F.interpolate(x_he_01, size=(spec.input_size, spec.input_size), mode="bilinear", align_corners=False)
                    if x_he_01.shape[-2:] != (spec.input_size, spec.input_size)
                    else x_he_01
                )
                mean = xin.new_tensor(spec.mean).view(1, 3, 1, 1)
                std = xin.new_tensor(spec.std).view(1, 3, 1, 1)
                feat_t = net((xin - mean) / std)
                if feat_t.ndim == 3:
                    feat_t = feat_t[:, 0, :]
                elif feat_t.ndim == 4:
                    feat_t = feat_t.mean(dim=(2, 3))
                fake_pfm_embs[t_key] = feat_t.float()

            loss_repa, repa_logs = self.repa_loss(
                dec_taps={"d16": out_a["tap_d16"], "d8": out_a["tap_d8"]},
                ref_enc_taps={"d16": ref_s16, "d8": ref_s8},
                fake_pfm_embs=fake_pfm_embs,
                ref_mrl_embs=ref_mrl_embs,
            )

            # 4. Smooth-Shifted Beer-Lambert Chromatin Contrast + Tissue-Fold Saturation Cap
            loss_chrom, chrom_logs = self.chrom_loss(
                fake_m11, real_m11, m_tis_fake, m_glass_fake, m_tis_real, m_glass_real
            )
            loss_fold, fold_logs = self.fold_loss(
                fake_m11, real_m11, m_tis_fake, m_glass_fake, m_tis_real, m_glass_real
            )

            # 5. Exact 3x3 Physical Multi-View Overlap Mean Equivariance + Detached beta-NLL
            loss_mvo, mvo_logs = self.mvo_loss(
                conc_a=out_a["conc_2ch"],
                conc_b=out_b["conc_2ch"],
                var_a=out_a["var_od"],
                var_b=out_b["var_od"],
                tau_a=out_a["tau_gate"],
                tau_b=out_b["tau_gate"],
                homography_a_to_b_3x3=homography_a_to_b_3x3.to(self.device),
            )

        # Keep all loss reductions & Phase-2 anchors strictly in FP32
        with torch.amp.autocast(device_type=_dev_type(fake_m11), enabled=False):
            total_g = (
                loss_adv_swd.float()
                + self.cfg.lambda_xnce * loss_xnce.float()
                + self.cfg.lambda_repa * loss_repa.float()
                + self.cfg.lambda_chrom * loss_chrom.float()
                + self.cfg.lambda_fold * loss_fold.float()
                + self.cfg.lambda_mvo * loss_mvo.float()
            )

            # 6. Phase-2 Selective FT Anchors: `L_Haar-HH`, `L2-SP`, `12k MRL Replay`, `z_shared` Equiv
            if phase == "phase2_ft":
                loss_hh, hh_logs = HaarDeGritStem.compute_hh_attenuation_loss(
                    out_a["freq_gate"].float(), rho_max=0.35, gamma_ll=0.60
                )
                loss_l2sp = compute_l2sp_anchor_loss(self.model, self.parent_encoder_params)
                anc_terms: List[torch.Tensor] = []
                anc_cos_vals: List[float] = []
                for t_key, cur_e in out_a["teacher_embeddings"].items():
                    if t_key in ref_mrl_embs:
                        cu = F.normalize(cur_e.float(), p=2, dim=-1, eps=1e-6)
                        ru = F.normalize(ref_mrl_embs[t_key].float(), p=2, dim=-1, eps=1e-6)
                        cv = (cu * ru).sum(dim=-1)
                        anc_terms.append((1.0 - cv).mean())
                        anc_cos_vals.append(float(cv.mean().detach().item()))
                loss_mrl_anc = (
                    torch.stack(anc_terms).mean()
                    if anc_terms
                    else total_g.new_tensor(0.0, dtype=torch.float32)
                )
                za = F.normalize(out_a["z_shared"].float(), p=2, dim=-1, eps=1e-6)
                zb = F.normalize(out_b["z_shared"].float(), p=2, dim=-1, eps=1e-6)
                loss_enc_eq = (1.0 - (za * zb).sum(dim=-1)).mean()

                total_g = (
                    total_g
                    + self.cfg.lambda_haar_hh * loss_hh.float()
                    + self.cfg.lambda_l2sp * loss_l2sp.float()
                    + self.cfg.lambda_mrl_anchor * loss_mrl_anc.float()
                    + self.cfg.lambda_enc_equiv * loss_enc_eq.float()
                )
                metrics.update(hh_logs)
                metrics["loss_l2sp"] = float(loss_l2sp.detach().item())
                metrics["mrl_replay_cos"] = float(np.mean(anc_cos_vals)) if anc_cos_vals else 1.0
                metrics["loss_enc_equiv"] = float(loss_enc_eq.detach().item())

        total_g_scaled = total_g * inv_accum
        trainable_g = [p for p in self.model.parameters() if p.requires_grad]
        fm_params = list(self.xnce_loss.parameters()) + list(self.repa_loss.parameters())
        if use_scaler:
            self.scaler_g.scale(total_g_scaled).backward()
            if is_last_micro:
                self.scaler_g.unscale_(self.opt_g)
                self.scaler_g.unscale_(self.opt_fm)
                if trainable_g:
                    torch.nn.utils.clip_grad_norm_(trainable_g, max_norm=2.0)
                torch.nn.utils.clip_grad_norm_(fm_params, max_norm=2.0)
                self.scaler_g.step(self.opt_g)
                self.scaler_g.step(self.opt_fm)
                self.scaler_g.update()
        else:
            total_g_scaled.backward()
            if is_last_micro:
                if trainable_g:
                    torch.nn.utils.clip_grad_norm_(trainable_g, max_norm=2.0)
                torch.nn.utils.clip_grad_norm_(fm_params, max_norm=2.0)
                self.opt_g.step()
                self.opt_fm.step()

        # Warm-start-safe fixed EMA (`HIGH-04`) once per logical optimizer step
        if is_last_micro:
            if step == self.cfg.ema_start_step:
                self.ema.sync_from(self.model)
            elif step > self.cfg.ema_start_step:
                self.ema.update(self.model)

        metrics.update(adv_logs)
        metrics.update(xnce_logs)
        metrics.update(repa_logs)
        metrics.update(chrom_logs)
        metrics.update(fold_logs)
        metrics.update(mvo_logs)
        metrics["loss_g_total"] = float(total_g.detach().item())
        return metrics

    def save_checkpoint(self, path: Path) -> None:
        """Save strictly `weights_only=True`-safe pure-tensor checkpoint."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "step": int(self.step_count),
            "phase": self._active_phase,
            "model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "ema_state_dict": self.ema.state_dict(),
            "disc_bundle": self.r3gan_engine.state_dict_bundle(),
            "xnce_state_dict": {k: v.detach().cpu() for k, v in self.xnce_loss.state_dict().items()},
            "repa_state_dict": {k: v.detach().cpu() for k, v in self.repa_loss.state_dict().items()},
            "config_json": json.dumps(asdict(self.cfg)),
        }
        if self.use_grad_scaler:
            payload["scaler_g"] = self.scaler_g.state_dict()
            payload["scaler_fm"] = self.scaler_fm.state_dict()
        tmp = path.with_suffix(".tmp.pt")
        torch.save(payload, tmp)
        tmp.replace(path)

        # Also atomically persist an EMA-only slim checkpoint (~150 MB < 200 MB) so the
        # read-only HTTP watchdog can mirror periodic milestones locally without Drive mounted.
        ema_sd = (
            {k: v.detach().cpu() for k, v in self.ema.shadow.items()}
            if self.ema.initialized
            else payload["model_state_dict"]
        )
        slim_payload = {
            "step": int(self.step_count),
            "phase": self._active_phase,
            "model_state_dict": ema_sd,
            "config_json": payload["config_json"],
        }
        slim_path = path.parent / "checkpoint_ema_slim.pt"
        slim_tmp = slim_path.with_suffix(".tmp.pt")
        torch.save(slim_payload, slim_tmp)
        slim_tmp.replace(slim_path)

    def load_checkpoint(self, path: Path) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "ema_state_dict" in ckpt:
            self.ema.load_state_dict(ckpt["ema_state_dict"], device=self.device)
        if "xnce_state_dict" in ckpt:
            self.xnce_loss.load_state_dict(ckpt["xnce_state_dict"], strict=True)
        if "repa_state_dict" in ckpt:
            self.repa_loss.load_state_dict(ckpt["repa_state_dict"], strict=True)
        if "disc_bundle" in ckpt:
            self.r3gan_engine.load_state_dict_bundle(ckpt["disc_bundle"])
        if self.use_grad_scaler and "scaler_g" in ckpt and isinstance(ckpt["scaler_g"], Mapping):
            self.scaler_g.load_state_dict(dict(ckpt["scaler_g"]))
        if self.use_grad_scaler and "scaler_fm" in ckpt and isinstance(ckpt["scaler_fm"], Mapping):
            self.scaler_fm.load_state_dict(dict(ckpt["scaler_fm"]))
        self.step_count = int(ckpt.get("step", 0))
        return ckpt

    def train(self) -> Dict[str, Any]:
        """Run full 4-Phase `DryBridgeLPFTGenNet` training (`Phase 0 -> LP -> FT -> WiSE-FT`)."""
        out_dir = Path(self.cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "metrics.jsonl"

        src_cfg = TrackCConfig(
            data_root=self.cfg.data_root,
            patient_manifest=self.cfg.patient_manifest,
            overlap_manifest=self.cfg.overlap_manifest,
            crop_size=self.cfg.crop_size,
            batch_size=self.cfg.batch_size,
            smoke_test=self.cfg.smoke_test,
            seed=self.cfg.seed,
        )
        train_source = _DirectoryOrSyntheticBatchSource(src_cfg, split="train")
        val_source = _DirectoryOrSyntheticBatchSource(src_cfg, split="val")

        total_steps = int(self.cfg.total_steps)
        accum = max(1, int(self.cfg.grad_accum_steps))
        last_metrics: Dict[str, float] = {}
        t0 = time.time()
        print(
            f"[TrackC-Hybrid] device={self.device} amp={self.amp_dtype} scaler={self.use_grad_scaler} "
            f"bs={self.cfg.batch_size} grad_accum={accum} eff_bs={self.cfg.batch_size * accum} "
            f"ram_gib={self.host_ram_gib:.1f} cache_gib={train_source._cache.max_bytes / (1024 ** 3):.1f} "
            f"train_unst={len(train_source.unstained_files)} train_he={len(train_source.he_files)}",
            flush=True,
        )

        with metrics_path.open("a", encoding="utf-8") as log_f:
            while self.step_count < total_steps:
                self.step_count += 1
                micro_metrics: List[Dict[str, float]] = []
                for micro_idx in range(accum):
                    batch = train_source.next_batch(self.device)
                    he_crops: torch.Tensor = batch["he_crops"]  # type: ignore[assignment]
                    # Prefer real unstained CTUMP slides when available, paired via exact 3x3 overlap transform
                    if batch["serial_dry"] is not None:
                        unst_a: torch.Tensor = batch["serial_dry"]  # type: ignore[assignment]
                        h_3x3 = sample_projective_homography_3x3(
                            unst_a.shape[0], unst_a.shape[-2], unst_a.shape[-1], device=self.device
                        )
                        warped_u, valid_u = warp_tensor_homography_3x3(unst_a, h_3x3)
                        gain_j = 0.90 + 0.18 * torch.rand((unst_a.shape[0], 1, 1, 1), device=self.device)
                        border_g = (0.71 * gain_j).clamp(0.0, 1.0).expand_as(unst_a)
                        unst_b = torch.where(valid_u > 0.5, (warped_u * gain_j).clamp(0.0, 1.0), border_g)
                    else:
                        unst_a = batch["dry_view_a"]  # type: ignore[assignment]
                        unst_b = batch["dry_view_b"]  # type: ignore[assignment]
                        h_3x3 = batch["homography_3x3"]  # type: ignore[assignment]

                    m_i = self.train_step(
                        unst_a_01=unst_a,
                        unst_b_01=unst_b,
                        real_he_01=he_crops,
                        homography_a_to_b_3x3=h_3x3,
                        step=self.step_count,
                        micro_step=micro_idx,
                        accum_steps=accum,
                    )
                    micro_metrics.append(m_i)

                step_m = {
                    k: float(np.mean([m[k] for m in micro_metrics if k in m]))
                    for k in micro_metrics[-1]
                }
                step_m["step"] = float(self.step_count)
                step_m["phase_id"] = micro_metrics[-1]["phase_id"]
                step_m["grad_accum_steps"] = float(accum)
                step_m["effective_batch_size"] = float(self.cfg.batch_size * accum)
                step_m["elapsed_sec"] = round(time.time() - t0, 3)
                last_metrics = step_m

                if (
                    self.step_count == 1
                    or self.step_count == total_steps
                    or self.step_count % max(1, self.cfg.log_every) == 0
                ):
                    log_f.write(json.dumps(step_m) + "\n")
                    log_f.flush()

                if self.step_count == self.cfg.lp_end_steps:
                    src_sd = self.ema.shadow if self.ema.initialized else self.model.state_dict()
                    self.lp_snapshot_sd = OrderedDict((k, v.detach().cpu().clone()) for k, v in src_sd.items())
                    self.save_checkpoint(out_dir / "ckpt_lp_final.pt")

                if (
                    self.step_count == 600
                    or self.step_count == total_steps
                    or self.step_count % max(1, self.cfg.save_every) == 0
                ):
                    self.save_checkpoint(out_dir / "checkpoint_latest.pt")
                    self._save_val_preview_png(val_source, out_dir, self.step_count)

        # Phase 3: BN-Free Layer-Selective WiSE-FT blend (`theta_HYBRID_FINAL`)
        ft_sd = OrderedDict(
            (k, v.detach().cpu().clone())
            for k, v in (self.ema.shadow if self.ema.initialized else self.model.state_dict()).items()
        )
        if self.lp_snapshot_sd is None and (out_dir / "ckpt_lp_final.pt").is_file():
            lp_ck = torch.load(out_dir / "ckpt_lp_final.pt", map_location="cpu", weights_only=True)
            lp_ema = lp_ck.get("ema_state_dict", {})
            self.lp_snapshot_sd = (
                lp_ema.get("shadow") if lp_ema.get("initialized") else lp_ck.get("model_state_dict")
            )
        lp_sd = self.lp_snapshot_sd if self.lp_snapshot_sd is not None else ft_sd
        wiseft_sd = blend_cgen_wiseft_checkpoints(
            self.parent_encoder_sd,
            lp_sd,
            ft_sd,
            alpha_encoder=self.cfg.wiseft_alpha_enc,
            alpha_decoder=self.cfg.wiseft_alpha_dec,
        )
        wiseft_path = out_dir / "checkpoint_wiseft_final.pt"
        torch.save(
            {
                "step": int(self.step_count),
                "model_state_dict": wiseft_sd,
                "alpha_encoder": float(self.cfg.wiseft_alpha_enc),
                "alpha_decoder": float(self.cfg.wiseft_alpha_dec),
                "config_json": json.dumps(asdict(self.cfg)),
            },
            wiseft_path,
        )

        # Phase-3 LOPO-CRC calibration across all non-test patient clusters (`train + val`, LAW-01 safe)
        val_summary = self._run_phase3_conformal_eval(
            val_source, wiseft_sd, out_dir, extra_cal_sources=[train_source]
        )
        self._save_val_preview_png(val_source, out_dir, self.step_count, state_override=wiseft_sd, tag="wiseft_final")
        return {
            "final_step": int(self.step_count),
            "device": str(self.device),
            "parent_ckpt_meta": self.parent_ckpt_meta,
            "last_metrics": last_metrics,
            "checkpoint": str(out_dir / "checkpoint_latest.pt"),
            "wiseft_checkpoint": str(wiseft_path),
            "conformal_summary": val_summary,
        }

    @torch.no_grad()
    def _save_val_preview_png(
        self,
        val_source: _DirectoryOrSyntheticBatchSource,
        out_dir: Path,
        step: int,
        state_override: Optional[Mapping[str, torch.Tensor]] = None,
        tag: Optional[str] = None,
    ) -> Optional[Path]:
        try:
            import cv2  # type: ignore
        except Exception:
            return None
        orig_sd = OrderedDict((k, v.detach().clone()) for k, v in self.model.state_dict().items())
        was_train = self.model.training
        use_sd = state_override if state_override is not None else (self.ema.shadow if self.ema.initialized else None)
        if use_sd is not None:
            self.model.load_state_dict(use_sd, strict=True)
        self.model.eval()
        try:
            batch = val_source.next_batch(self.device)
            ua: torch.Tensor = batch["dry_view_a"][:4]  # type: ignore[assignment]
            out = self.model(ua, input_range="01", i0_mode="clinical_wb")
            he_01 = out["rgb_wb_01"].clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy()
            un_01 = ua.clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy()
            vod = out["var_od_total"][:, 0].float().cpu().numpy()
            rows = []
            for i in range(un_01.shape[0]):
                u_bgr = cv2.cvtColor((un_01[i] * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
                h_bgr = cv2.cvtColor((he_01[i] * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
                v_scale = max(float(np.percentile(vod[i], 98)), 1e-4)
                v_u8 = np.clip(vod[i] / v_scale * 255.0, 0, 255).round().astype(np.uint8)
                v_bgr = cv2.applyColorMap(v_u8, cv2.COLORMAP_CIVIDIS)
                rows.append(np.concatenate([u_bgr, h_bgr, v_bgr], axis=1))
            grid = np.concatenate(rows, axis=0)
            pdir = out_dir / "previews"
            pdir.mkdir(parents=True, exist_ok=True)
            fname = f"step_{int(step):06d}.png" if tag is None else f"step_{int(step):06d}_{tag}.png"
            out_p = pdir / fname
            cv2.imwrite(str(out_p), grid)
            return out_p
        except Exception:
            return None
        finally:
            self.model.load_state_dict(orig_sd, strict=True)
            self.model.train(was_train)

    @torch.no_grad()
    def _run_phase3_conformal_eval(
        self,
        val_source: _DirectoryOrSyntheticBatchSource,
        wiseft_sd: Mapping[str, torch.Tensor],
        out_dir: Path,
        extra_cal_sources: Optional[Sequence[_DirectoryOrSyntheticBatchSource]] = None,
    ) -> Dict[str, Any]:
        orig_sd = OrderedDict((k, v.detach().clone()) for k, v in self.model.state_dict().items())
        was_train = self.model.training
        self.model.load_state_dict(wiseft_sd, strict=True)
        self.model.eval()
        try:
            sources = list(extra_cal_sources or []) + [val_source]
            z_a_list: List[torch.Tensor] = []
            z_b_list: List[torch.Tensor] = []
            od_q90_list: List[float] = []
            err_list: List[float] = []
            pat_list: List[str] = []
            pix_err_list: List[float] = []
            pix_std_list: List[float] = []

            by_pat: Dict[str, Tuple[_DirectoryOrSyntheticBatchSource, List[Path]]] = {}
            for src in sources:
                pool = src.unstained_files if src.unstained_files else src.he_files
                for fpath, ptok in pool:
                    by_pat.setdefault(ptok, (src, []))[1].append(fpath)

            eval_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]] = []
            if len(by_pat) >= 4 and not self.cfg.smoke_test:
                csz = int(self.cfg.crop_size)
                chosen_items: List[Tuple[_DirectoryOrSyntheticBatchSource, Path, str]] = []
                rng_c = np.random.default_rng(int(self.cfg.seed) + 91)
                for ptok in sorted(by_pat):
                    src_p, plist = by_pat[ptok]
                    picks = rng_c.choice(len(plist), size=min(2, len(plist)), replace=False)
                    for idx_p in picks:
                        chosen_items.append((src_p, plist[int(idx_p)], ptok))
                bsz_eval = max(4, min(int(self.cfg.batch_size), 16))
                for i in range(0, len(chosen_items), bsz_eval):
                    chunk = chosen_items[i : i + bsz_eval]
                    if len(chunk) < 2:
                        continue
                    src0 = chunk[0][0]
                    crops = src0._sample_crops_parallel([(p, pt) for _, p, pt in chunk], csz, self.device)
                    if not src0.unstained_files:
                        from .trainer import stainblind_he_to_dry_bridge

                        ua_b = stainblind_he_to_dry_bridge(crops, training=False)
                    else:
                        ua_b = crops
                    h3_b = sample_projective_homography_3x3(ua_b.shape[0], csz, csz, device=self.device)
                    wu, vu = warp_tensor_homography_3x3(ua_b, h3_b)
                    gj = 0.92 + 0.14 * torch.rand((ua_b.shape[0], 1, 1, 1), device=self.device)
                    bg = (0.71 * gj).clamp(0.0, 1.0).expand_as(ua_b)
                    ub_b = torch.where(vu > 0.5, (wu * gj).clamp(0.0, 1.0), bg)
                    eval_batches.append((ua_b, ub_b, h3_b, [pt for _, _, pt in chunk]))
            else:
                n_batches = 2 if self.cfg.smoke_test else 6
                for _ in range(n_batches):
                    batch = val_source.next_batch(self.device)
                    eval_batches.append(
                        (
                            batch["dry_view_a"],  # type: ignore[arg-type]
                            batch["dry_view_b"],  # type: ignore[arg-type]
                            batch["homography_3x3"],  # type: ignore[arg-type]
                            batch["patient_ids"],  # type: ignore[arg-type]
                        )
                    )

            for ua, ub, h3, pids in eval_batches:
                oa = self.model(ua, input_range="01", i0_mode="clinical_wb")
                ob = self.model(ub, input_range="01", i0_mode="clinical_wb")
                wc_a, val_ov = warp_tensor_homography_3x3(oa["conc_2ch"].float(), h3, oa["tau_gate"].float())
                wv_a, _ = warp_tensor_homography_3x3(oa["var_od_total"].float(), h3)
                m_ov = (val_ov * ob["tau_gate"].float()).clamp(0.0, 1.0)
                mae_map = (wc_a - ob["conc_2ch"].float()).abs().mean(dim=1, keepdim=True)
                std_pair = torch.sqrt(0.5 * (wv_a + ob["var_od_total"].float()).clamp_min(1e-6))
                z_a_list.append(oa["z_shared"].float().cpu())
                z_b_list.append(ob["z_shared"].float().cpu())
                for b_i in range(ua.shape[0]):
                    vmap = oa["var_od_total"][b_i, 0].float()
                    tmask = oa["m_tissue"][b_i, 0].float() > 0.35
                    vals = vmap[tmask] if bool(tmask.any()) else vmap.reshape(-1)
                    od_q90_list.append(float(torch.quantile(vals, 0.90).item()))
                    denom = float(m_ov[b_i].sum().clamp_min(1.0).item())
                    e_b = float((m_ov[b_i] * mae_map[b_i]).sum().item() / denom)
                    err_list.append(min(1.0, max(0.0, e_b)))
                    ov_sel = m_ov[b_i, 0] > 0.5
                    if bool(ov_sel.any()):
                        pix_err_list.extend(mae_map[b_i, 0][ov_sel][::16].cpu().numpy().tolist())
                        pix_std_list.extend(std_pair[b_i, 0][ov_sel][::16].cpu().numpy().tolist())
                pat_list.extend(pids)

            summary = calibrate_hybrid_lopo_conformal(
                z_clean_a=torch.cat(z_a_list, dim=0),
                z_clean_b=torch.cat(z_b_list, dim=0),
                var_od_q90=od_q90_list,
                errors=err_list,
                patient_ids=pat_list,
                pixel_abs_errors=pix_err_list if pix_err_list else None,
                pixel_stds=pix_std_list if pix_std_list else None,
                alpha=self.cfg.conformal_alpha,
                eval_alphas=(0.05, 0.10),
                seed=self.cfg.seed,
            )
            (out_dir / "val_hybrid_conformal_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            return summary
        finally:
            self.model.load_state_dict(orig_sd, strict=True)
            self.model.train(was_train)


def build_cgen_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Wave-5 Branch 3 (Track C-Hybrid: DryBridgeLPFTGenNet) LP-FT + R3GAN + WiSE-FT Trainer"
    )
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--patient-manifest", type=str, default="")
    p.add_argument("--overlap-manifest", type=str, default="")
    p.add_argument("--parent-encoder-ckpt", type=str, default="")
    p.add_argument("--out-dir", type=str, default="./runs/track_c_hybrid_cgen")
    p.add_argument("--variant", type=str, default="base", choices=["tiny", "small", "base"])
    p.add_argument("--mag", type=str, default="10X", choices=["4X", "10X"])
    p.add_argument("--teachers", type=str, default="kaiko_vitb8,ctranspath")
    p.add_argument("--no-pretrained-teachers", action="store_true")
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=5000)
    p.add_argument("--burn-in-steps", type=int, default=250)
    p.add_argument("--lp-end-steps", type=int, default=2500)
    p.add_argument("--wiseft-alpha-enc", type=float, default=0.10)
    p.add_argument("--wiseft-alpha-dec", type=float, default=0.50)
    p.add_argument("--conformal-alpha", type=float, default=0.10)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--smoke-test", action="store_true")
    return p


def run_cgen_cli(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_cgen_arg_parser().parse_args(argv)
    teachers = tuple(t.strip() for t in args.teachers.split(",") if t.strip())
    cfg = DryBridgeCGenConfig(
        data_root=args.data_root,
        patient_manifest=args.patient_manifest,
        overlap_manifest=args.overlap_manifest,
        parent_encoder_ckpt=args.parent_encoder_ckpt,
        out_dir=args.out_dir,
        variant="tiny" if args.smoke_test else args.variant,
        mag=args.mag,
        teachers=teachers,
        pretrained_teachers=not args.no_pretrained_teachers,
        mock_disc_backbone=bool(args.smoke_test or args.no_pretrained_teachers),
        crop_size=64 if args.smoke_test and args.crop_size == 256 else args.crop_size,
        batch_size=2 if args.smoke_test and args.batch_size == 8 else args.batch_size,
        grad_accum_steps=max(1, int(args.grad_accum_steps)),
        total_steps=3 if args.smoke_test and args.total_steps == 5000 else args.total_steps,
        burn_in_steps=1 if args.smoke_test and args.burn_in_steps == 250 else args.burn_in_steps,
        lp_end_steps=2 if args.smoke_test and args.lp_end_steps == 2500 else args.lp_end_steps,
        ema_start_step=2 if args.smoke_test else 500,
        wiseft_alpha_enc=args.wiseft_alpha_enc,
        wiseft_alpha_dec=args.wiseft_alpha_dec,
        conformal_alpha=args.conformal_alpha,
        log_every=1 if args.smoke_test else args.log_every,
        save_every=args.save_every,
        seed=args.seed,
        smoke_test=bool(args.smoke_test),
        resume=args.resume,
    )
    trainer = DryBridgeCGenTrainer(cfg)
    result = trainer.train()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_cgen_cli()
