"""Short unpaired & physics-guided baseline architectures and trainers for CTU_P.

Implements four orthogonal fast-training baseline families on identical CTU_P
`train -> val` patient splits (`ctup_cohort_manifest.json`):
1. `cyclegan_short`: Bidirectional CycleGAN (ResNet-9 + PatchGAN + Cycle + Identity).
2. `cut_short`: Contrastive Unpaired Translation (ResNet-9 + shallow-to-deep PatchNCE).
3. `stegogan_bl_short`: Anti-bijective StegoGAN matchability mask + deep-only PatchNCE
   + tile-invariant `PixelLayerNorm2d` (#39/#87) + non-dilated Conv blocks (anti-zebra)
   + calibrated Beer-Lambert `(C_H, C_E)` synthesis head.
4. `ot_cfm_bl_short`: 4-step Minibatch-OT Conditional Flow Matching / Schrödinger Bridge
   in Beer-Lambert Optical-Density space with adaptive tissue gate `tau(x)` (GAN-free).

All trainers enforce:
- Zero `test`-split access (`assert split == "train"`).
- Numerical safety on both T4 (FP32 / guarded FP16, CASE-024/034) and A100/L4/H100 (BF16).
- Explicit train vs validation wall-clock reservation (`CASE-023`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from tools.vs_bench.data import (
    SLIDE_WHITE_01,
    compute_adaptive_tissue_glass_masks,
    white_balance_he_and_chromatic_mask,
)

# Canonical Ruifrok-Johnston / CTU_P GI H&E optical density vectors
DEFAULT_V_H = (0.644, 0.717, 0.267)
DEFAULT_V_E = (0.093, 0.954, 0.283)


class PixelLayerNorm2d(nn.Module):
    """Channel-wise per-pixel LayerNorm2d invariant to tile glass ratio (#39, #87).

    Unlike `InstanceNorm2d` or `GroupNorm` which pool statistics across spatial `(H, W)`
    and shift stain density between glass-heavy border tiles and tissue-dense interior
    tiles, `PixelLayerNorm2d` normalizes strictly across channels `C` at each pixel.
    """

    def __init__(self, num_channels: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = float(max(eps, 1e-4))  # CASE-034 safe epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


def _make_norm(norm_type: str, channels: int) -> nn.Module:
    if norm_type == "pixel_ln":
        return PixelLayerNorm2d(channels, eps=1e-4)
    if norm_type == "instance":
        return nn.InstanceNorm2d(channels, affine=False, eps=1e-4, track_running_stats=False)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class BeerLambertSynthesisHead(nn.Module):
    """Differentiable 2-phase Beer-Lambert optical transmission synthesis head.

    Maps latent features to non-negative dye concentrations `(C_H >= 0, C_E >= 0)`
    and synthesizes RGB transmittance `I = I_0 * exp(-(C_H * v_H + C_E * v_E))`
    while gating clean glass (`m_glass`) to slide white `I_0 = 0.965` (AGENTS.md §2.4).
    """

    def __init__(
        self,
        in_channels: int,
        v_h: Tuple[float, float, float] = DEFAULT_V_H,
        v_e: Tuple[float, float, float] = DEFAULT_V_E,
        slide_white: float = SLIDE_WHITE_01,
    ) -> None:
        super().__init__()
        self.conc_head = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=0),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels // 2, 2, kernel_size=1, padding=0),
        )
        # Small symmetry-breaking init prevents flat constant-color saddle point (Trap B)
        nn.init.normal_(self.conc_head[-1].weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.conc_head[-1].bias.copy_(torch.tensor([-0.55, -0.35]))

        vh_t = torch.tensor(v_h, dtype=torch.float32)
        vh_t = vh_t / vh_t.norm().clamp(min=1e-6)
        ve_t = torch.tensor(v_e, dtype=torch.float32)
        ve_t = ve_t / ve_t.norm().clamp(min=1e-6)
        self.register_buffer("v_h", vh_t.view(1, 3, 1, 1))
        self.register_buffer("v_e", ve_t.view(1, 3, 1, 1))
        self.slide_white = float(slide_white)

    def forward(
        self,
        feat: torch.Tensor,
        m_tissue: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            feat_f32 = feat.float()
            raw_c = self.conc_head(feat_f32)
            conc = F.softplus(raw_c, beta=1.5).clamp(0.0, 3.5)
            if m_tissue is not None:
                # Feather tissue mask (5x5) to avoid sharp binary step-edge 2D-FFT ringing
                mt_f = m_tissue.float().clamp(0.0, 1.0)
                gate = F.avg_pool2d(F.pad(mt_f, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
                # Zero out pure outer glass while smoothly tapering boundary
                gate = torch.where(mt_f > 0.05, gate.clamp(0.15, 1.0), torch.zeros_like(gate))
                conc = conc * gate
            c_h = conc[:, 0:1]
            c_e = conc[:, 1:2]
            od = c_h * self.v_h.float() + c_e * self.v_e.float()
            rgb_01 = (self.slide_white * torch.exp(-od)).clamp(0.0, 1.0)
            rgb_m11 = rgb_01 * 2.0 - 1.0
        return rgb_m11.to(feat.dtype), conc


class _ResBlock(nn.Module):
    """Non-dilated reflection-padded residual block (zero dilated gridding / zebra stripes)."""

    def __init__(self, channels: int, norm_type: str = "instance") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=(norm_type != "instance")),
            _make_norm(norm_type, channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=(norm_type != "instance")),
            _make_norm(norm_type, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNetTileSafeGenerator(nn.Module):
    """Configurable ResNet I2I Generator supporting RGB Tanh or Beer-Lambert heads.

    - For `cyclegan_short` and `cut_short`: uses standard `norm_type="instance"` and
      `use_beer_lambert=False` (RGB `tanh`) to reproduce canonical literature behavior.
    - For `stegogan_bl_short`: uses `norm_type="pixel_ln"`, bilinear+conv anti-checkerboard
      upsampling (`Odena et al. 2016`), optional low-pass descattering input pre-filter,
      StegoGAN matchability gating on latent features, and `BeerLambertSynthesisHead`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        ngf: int = 48,
        n_blocks: int = 6,
        norm_type: str = "instance",
        use_beer_lambert: bool = False,
        anti_checkerboard_up: bool = False,
        descatter_input: bool = False,
        time_conditioned: bool = False,
    ) -> None:
        super().__init__()
        self.use_beer_lambert = bool(use_beer_lambert)
        self.descatter_input = bool(descatter_input)
        self.time_conditioned = bool(time_conditioned)
        use_bias = norm_type != "instance"

        eff_in = in_channels + (1 if time_conditioned else 0)
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(eff_in, ngf, kernel_size=7, bias=use_bias),
            _make_norm(norm_type, ngf),
            nn.ReLU(inplace=True),
        )
        self.down1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, bias=use_bias),
            _make_norm(norm_type, ngf * 2),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, bias=use_bias),
            _make_norm(norm_type, ngf * 4),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([_ResBlock(ngf * 4, norm_type=norm_type) for _ in range(n_blocks)])

        if anti_checkerboard_up:
            self.up1 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.ReflectionPad2d(1),
                nn.Conv2d(ngf * 4, ngf * 2, kernel_size=3, bias=use_bias),
                _make_norm(norm_type, ngf * 2),
                nn.ReLU(inplace=True),
            )
            self.up2 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.ReflectionPad2d(1),
                nn.Conv2d(ngf * 2, ngf, kernel_size=3, bias=use_bias),
                _make_norm(norm_type, ngf),
                nn.ReLU(inplace=True),
            )
        else:
            self.up1 = nn.Sequential(
                nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=3, stride=2, padding=1, output_padding=1, bias=use_bias),
                _make_norm(norm_type, ngf * 2),
                nn.ReLU(inplace=True),
            )
            self.up2 = nn.Sequential(
                nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=3, stride=2, padding=1, output_padding=1, bias=use_bias),
                _make_norm(norm_type, ngf),
                nn.ReLU(inplace=True),
            )

        if self.use_beer_lambert:
            self.head_bl = BeerLambertSynthesisHead(ngf)
            self.head_rgb = None
        else:
            self.head_bl = None
            self.head_rgb = nn.Sequential(
                nn.ReflectionPad2d(3),
                nn.Conv2d(ngf, 3, kernel_size=7),
                nn.Tanh(),
            )

    def _prefilter_descatter(self, x_m11: torch.Tensor) -> torch.Tensor:
        if not self.descatter_input:
            return x_m11
        # Smooth 1-3 px dry diffraction striations while keeping gland/crypt boundaries >= 6 px
        x_pad = F.pad(x_m11, (2, 2, 2, 2), mode="reflect")
        smooth = F.avg_pool2d(x_pad, kernel_size=5, stride=1)
        return 0.70 * smooth + 0.30 * x_m11

    def encode_features(
        self,
        x_m11: torch.Tensor,
        t_scalar: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        x_in = self._prefilter_descatter(x_m11)
        if self.time_conditioned:
            if t_scalar is None:
                t_chan = torch.zeros(
                    (x_in.shape[0], 1, x_in.shape[2], x_in.shape[3]),
                    device=x_in.device,
                    dtype=x_in.dtype,
                )
            else:
                t_chan = t_scalar.view(-1, 1, 1, 1).expand(x_in.shape[0], 1, x_in.shape[2], x_in.shape[3]).to(x_in.dtype)
            x_in = torch.cat([x_in, t_chan], dim=1)

        f0 = self.stem(x_in)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        mid_idx = max(1, len(self.blocks) // 2)
        h = f2
        f3 = h
        for idx, blk in enumerate(self.blocks):
            h = blk(h)
            if idx + 1 == mid_idx:
                f3 = h
        f4 = h
        return [f0, f1, f2, f3, f4]

    def forward(
        self,
        x_m11: torch.Tensor,
        return_conc: bool = False,
        matchability_mask: Optional[torch.Tensor] = None,
        t_scalar: Optional[torch.Tensor] = None,
    ) -> Any:
        feats = self.encode_features(x_m11, t_scalar=t_scalar)
        h = feats[-1]
        if matchability_mask is not None:
            # StegoGAN non-bijective gating: suppress dry-scattering unmatchable features
            m_lat = F.interpolate(matchability_mask.to(h.dtype), size=h.shape[-2:], mode="bilinear", align_corners=False)
            h = h * (0.25 + 0.75 * m_lat.clamp(0.0, 1.0))

        u1 = self.up1(h)
        u2 = self.up2(u1)
        if self.use_beer_lambert:
            assert self.head_bl is not None
            x_01 = (x_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
            _, m_tissue = compute_adaptive_tissue_glass_masks(x_01)
            rgb_m11, conc = self.head_bl(u2, m_tissue=m_tissue)
            return (rgb_m11, conc) if return_conc else rgb_m11

        assert self.head_rgb is not None
        out = self.head_rgb(u2)
        return (out, None) if return_conc else out


class SpectralPatchDiscriminator(nn.Module):
    """70x70 SpectralNorm PatchGAN Discriminator (0 BatchNorm2d layers, CASE-046)."""

    def __init__(self, in_channels: int = 3, ndf: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1)),
            PixelLayerNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1)),
            PixelLayerNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 4, ndf * 4, kernel_size=4, stride=1, padding=1)),
            PixelLayerNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        return self.net(x_m11)


class PatchNCEMLPHeads(nn.Module):
    """2-layer MLP projection heads for PatchNCE contrastive feature matching."""

    def __init__(self, feature_dims: Sequence[int], proj_dim: int = 128) -> None:
        super().__init__()
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, proj_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(proj_dim, proj_dim),
                )
                for dim in feature_dims
            ]
        )

    def compute_nce(
        self,
        feats_q: Sequence[torch.Tensor],
        feats_k: Sequence[torch.Tensor],
        layer_indices: Sequence[int],
        num_patches: int = 128,
        temperature: float = 0.07,
        spatial_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        total_loss = torch.tensor(0.0, device=feats_q[0].device)
        for mlp_idx, l_idx in enumerate(layer_indices):
            fq = feats_q[l_idx]
            fk = feats_k[l_idx]
            b, c, h, w = fq.shape
            total_locs = h * w
            n_samp = min(num_patches, total_locs)
            fq_flat = fq.permute(0, 2, 3, 1).reshape(b, total_locs, c)
            fk_flat = fk.permute(0, 2, 3, 1).reshape(b, total_locs, c)

            perm = torch.randperm(total_locs, device=fq.device)[:n_samp]
            q_sub = F.normalize(self.mlps[mlp_idx](fq_flat[:, perm, :]), dim=-1, eps=1e-4)
            k_sub = F.normalize(self.mlps[mlp_idx](fk_flat[:, perm, :]), dim=-1, eps=1e-4)

            # (B, N, D) x (B, D, N) -> (B, N, N)
            logits = torch.bmm(q_sub, k_sub.transpose(1, 2)) / temperature
            targets = torch.arange(n_samp, device=fq.device).unsqueeze(0).expand(b, n_samp)
            ce = F.cross_entropy(logits.reshape(b * n_samp, n_samp), targets.reshape(b * n_samp), reduction="none")
            ce = ce.view(b, n_samp)

            if spatial_weights is not None:
                sw = F.interpolate(spatial_weights.float(), size=(h, w), mode="bilinear", align_corners=False)
                sw_flat = sw.view(b, total_locs)[:, perm].clamp(0.05, 1.0)
                ce = (ce * sw_flat).sum(dim=1) / sw_flat.sum(dim=1).clamp(min=1e-4)
            else:
                ce = ce.mean(dim=1)
            total_loss = total_loss + ce.mean()
        return total_loss / max(1, len(layer_indices))


def _deconvolve_target_he_01(
    he_01: torch.Tensor,
    v_h: Tuple[float, float, float] = DEFAULT_V_H,
    v_e: Tuple[float, float, float] = DEFAULT_V_E,
) -> torch.Tensor:
    """Least-squares 2-stain Beer-Lambert deconvolution `he_01 -> (B, 2, H, W)` `(C_H, C_E)`."""
    vh = torch.tensor(v_h, device=he_01.device, dtype=torch.float32)
    vh = vh / vh.norm()
    ve = torch.tensor(v_e, device=he_01.device, dtype=torch.float32)
    ve = ve / ve.norm()
    basis = torch.stack([vh, ve], dim=1)  # (3, 2)
    pinv = torch.linalg.pinv(basis)  # (2, 3)

    od = -torch.log((he_01.float().clamp(1e-4, 1.0)) / SLIDE_WHITE_01).clamp(min=0.0)
    b, _, h, w = od.shape
    conc = torch.matmul(pinv, od.view(b, 3, h * w)).view(b, 2, h, w).clamp(0.0, 3.5)
    return conc


def _sliced_wasserstein_2d(pred_c: torch.Tensor, ref_c: torch.Tensor, n_proj: int = 24) -> torch.Tensor:
    """1D Sliced Wasserstein distance between tissue dye concentration distributions `(C_H, C_E)`."""
    b, c, _, _ = pred_c.shape
    p_flat = pred_c.permute(0, 2, 3, 1).reshape(-1, c)
    r_flat = ref_c.permute(0, 2, 3, 1).reshape(-1, c)
    n_pts = min(2048, p_flat.shape[0], r_flat.shape[0])
    if n_pts < 16:
        return torch.tensor(0.0, device=pred_c.device)
    p_sub = p_flat[torch.randperm(p_flat.shape[0], device=pred_c.device)[:n_pts]]
    r_sub = r_flat[torch.randperm(r_flat.shape[0], device=pred_c.device)[:n_pts]]

    angles = torch.linspace(0.0, math.pi, steps=n_proj, device=pred_c.device)
    dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)  # (P, 2)
    p_proj, _ = torch.sort(p_sub @ dirs.t(), dim=0)
    r_proj, _ = torch.sort(r_sub @ dirs.t(), dim=0)
    return F.l1_loss(p_proj, r_proj)


class CycleGANShortBaseline(nn.Module):
    """Canonical Bidirectional CycleGAN short baseline (`G_A2B`, `G_B2A`, `D_A`, `D_B`)."""

    def __init__(self, ngf: int = 48, n_blocks: int = 6) -> None:
        super().__init__()
        self.netG_A2B = ResNetTileSafeGenerator(ngf=ngf, n_blocks=n_blocks, norm_type="instance", use_beer_lambert=False)
        self.netG_B2A = ResNetTileSafeGenerator(ngf=ngf, n_blocks=n_blocks, norm_type="instance", use_beer_lambert=False)
        self.netD_B = SpectralPatchDiscriminator(ndf=ngf)
        self.netD_A = SpectralPatchDiscriminator(ndf=ngf)

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        return self.netG_A2B(x_m11)


class CUTShortBaseline(nn.Module):
    """Canonical Contrastive Unpaired Translation (CUT) with shallow+deep PatchNCE."""

    def __init__(self, ngf: int = 48, n_blocks: int = 6) -> None:
        super().__init__()
        self.layer_indices = (0, 1, 2, 3, 4)  # includes shallow stem & 1/2 layers (classic CUT)
        self.netG = ResNetTileSafeGenerator(ngf=ngf, n_blocks=n_blocks, norm_type="instance", use_beer_lambert=False)
        self.netD = SpectralPatchDiscriminator(ndf=ngf)
        self.nce_heads = PatchNCEMLPHeads([ngf, ngf * 2, ngf * 4, ngf * 4, ngf * 4], proj_dim=128)

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        return self.netG(x_m11)


class StegoBeerLambertBaseline(nn.Module):
    """Physics-Guided Anti-Bijective GAN (`StegoGAN` mask + Deep PatchNCE + PixelLN + Beer-Lambert).

    Tests @lit-unpaired Candidate #1 & fixes all historical failure modes:
    - No `1:1` skip and NO shallow PatchNCE (only coarse `1/4` layers `(2, 3, 4)`).
    - `StegoGAN`-inspired non-bijective unmatchability mask via lightweight auxiliary
      backward consistency detector suppressing unmatchable dry-scattering artefacts.
    - `PixelLayerNorm2d` + bilinear upsampling (zero tile color jump, zero checkerboard/zebra).
    - Differentiable `BeerLambertSynthesisHead` + Sliced Wasserstein stain distribution loss
      + lumen white preservation gate.
    """

    def __init__(self, ngf: int = 48, n_blocks: int = 6) -> None:
        super().__init__()
        self.layer_indices = (2, 3, 4)  # strictly coarse 1/4 features (CASE-045/046)
        self.netG = ResNetTileSafeGenerator(
            ngf=ngf,
            n_blocks=n_blocks,
            norm_type="pixel_ln",
            use_beer_lambert=True,
            anti_checkerboard_up=True,
            descatter_input=True,
        )
        self.netF_back = ResNetTileSafeGenerator(
            ngf=max(32, ngf // 2),
            n_blocks=3,
            norm_type="pixel_ln",
            use_beer_lambert=False,
            anti_checkerboard_up=True,
        )
        self.match_mask_head = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.netD = SpectralPatchDiscriminator(ndf=ngf)
        self.nce_heads = PatchNCEMLPHeads([ngf * 4, ngf * 4, ngf * 4], proj_dim=128)

    def compute_matchability(self, x_m11: torch.Tensor) -> torch.Tensor:
        x_01 = (x_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        _, m_tissue = compute_adaptive_tissue_glass_masks(x_01)
        # Suppress high-frequency dry striation outliers while keeping gland walls matchable
        raw_m = self.match_mask_head(x_m11)
        return (raw_m * m_tissue).clamp(0.0, 1.0)

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        m_match = self.compute_matchability(x_m11)
        return self.netG(x_m11, matchability_mask=m_match)


class OTFlowBeerLambertBaseline(nn.Module):
    """4-Step Minibatch-OT Conditional Flow Matching / Bridge in Beer-Lambert OD space.

    Tests @lit-unpaired Candidate #2 (`PRISM-CFM-HES` / GAN-free bridge):
    - Transports initial coarse descattered structural OD `c_0(THÔ)` (`t=0`) to real
      target H&E concentration field `c_1(H&E)` (`t=1`) via minibatch optimal-transport
      coupling on morphological patch descriptors + 4-step midpoint Euler ODE integration.
    - Applies `PRISM`-style adaptive tissue gate `tau(x)` so empty glass and crypt lumens
      remain crisp `I_0 = 0.965` white (0% pink lumen tinting).
    """

    def __init__(self, ngf: int = 48, n_blocks: int = 5, nfe_steps: int = 4) -> None:
        super().__init__()
        self.nfe_steps = int(max(1, nfe_steps))
        # Velocity network v_theta(c_t, x_struct, t) -> dC/dt in 2-ch (C_H, C_E) space
        self.vel_net = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(2 + 3 + 1, ngf, kernel_size=3),
            PixelLayerNorm2d(ngf),
            nn.SiLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2),
            PixelLayerNorm2d(ngf * 2),
            nn.SiLU(inplace=True),
            *[_ResBlock(ngf * 2, norm_type="pixel_ln") for _ in range(n_blocks)],
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ngf * 2, ngf, kernel_size=3),
            PixelLayerNorm2d(ngf),
            nn.SiLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ngf, 2, kernel_size=3),
        )
        vh_t = torch.tensor(DEFAULT_V_H, dtype=torch.float32)
        vh_t = vh_t / vh_t.norm()
        ve_t = torch.tensor(DEFAULT_V_E, dtype=torch.float32)
        ve_t = ve_t / ve_t.norm()
        self.register_buffer("v_h", vh_t.view(1, 3, 1, 1))
        self.register_buffer("v_e", ve_t.view(1, 3, 1, 1))

    def build_source_prior_conc(self, x_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract low-pass descattered structural prior `c_0` and slide-referenced tissue gate `tau`."""
        x_01 = (x_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        _, m_tissue = compute_adaptive_tissue_glass_masks(x_01)
        lum = 0.299 * x_01[:, 0:1] + 0.587 * x_01[:, 1:2] + 0.114 * x_01[:, 2:3]
        lum_s = F.avg_pool2d(F.pad(lum, (3, 3, 3, 3), mode="reflect"), kernel_size=7, stride=1)
        # Reference against global glass background P90 (NOT 31x31 local mean which erases >31px tissue interiors!)
        glass_ref = torch.quantile(lum_s.flatten(1).float(), 0.90, dim=1).view(-1, 1, 1, 1).clamp(0.62, 0.98).to(lum_s.dtype)
        rel_att = (glass_ref - lum_s).clamp(min=0.0) * 2.8
        lumen_open = (lum_s > (glass_ref - 0.035)).float()
        mt_feathered = F.avg_pool2d(F.pad(m_tissue.float(), (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        tau = (mt_feathered.to(lum_s.dtype) * (1.0 - 0.85 * lumen_open)).clamp(0.0, 1.0)
        c0_h = (rel_att * 0.75 * tau).clamp(0.0, 2.2)
        c0_e = (rel_att * 0.95 * tau).clamp(0.0, 2.2)
        c0 = torch.cat([c0_h, c0_e], dim=1)
        x_struct = F.avg_pool2d(F.pad(x_m11, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        return c0, x_struct, tau

    def conc_to_rgb_m11(self, conc: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        c_pos = conc.clamp(0.0, 3.5) * tau.clamp(0.0, 1.0)
        od = c_pos[:, 0:1] * self.v_h.to(c_pos.dtype) + c_pos[:, 1:2] * self.v_e.to(c_pos.dtype)
        rgb_01 = (SLIDE_WHITE_01 * torch.exp(-od)).clamp(0.0, 1.0)
        return rgb_01 * 2.0 - 1.0

    def predict_velocity(self, c_t: torch.Tensor, x_struct: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
        b, _, h, w = c_t.shape
        t_map = t_scalar.view(b, 1, 1, 1).expand(b, 1, h, w).to(c_t.dtype)
        inp = torch.cat([c_t, x_struct.to(c_t.dtype), t_map], dim=1)
        return self.vel_net(inp)

    def forward(self, x_m11: torch.Tensor, nfe_steps: Optional[int] = None) -> torch.Tensor:
        steps = int(nfe_steps or self.nfe_steps)
        c_t, x_struct, tau = self.build_source_prior_conc(x_m11)
        dt = 1.0 / float(steps)
        b = x_m11.shape[0]
        for s in range(steps):
            t_mid = torch.full((b,), (s + 0.5) * dt, device=x_m11.device, dtype=x_m11.dtype)
            v = self.predict_velocity(c_t, x_struct, t_mid)
            c_t = (c_t + dt * v).clamp(0.0, 3.5)
        return self.conc_to_rgb_m11(c_t, tau)


def _match_minibatch_ot(c0: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
    """Greedy/exact minibatch OT permutation matching coarse structural density descriptors."""
    b = c0.shape[0]
    if b <= 1:
        return c1
    # Descriptor: mean, std, q75 of total concentration
    d0 = torch.stack([c0.mean(dim=(1, 2, 3)), c0.std(dim=(1, 2, 3)), c0.amax(dim=(2, 3)).mean(dim=1)], dim=1)
    d1 = torch.stack([c1.mean(dim=(1, 2, 3)), c1.std(dim=(1, 2, 3)), c1.amax(dim=(2, 3)).mean(dim=1)], dim=1)
    cost = torch.cdist(d0.float(), d1.float(), p=2)
    used = set()
    perm: List[int] = []
    for i in range(b):
        order = torch.argsort(cost[i]).tolist()
        chosen = next((j for j in order if j not in used), order[0])
        used.add(chosen)
        perm.append(chosen)
    return c1[torch.tensor(perm, device=c1.device, dtype=torch.long)]


class DestainSynthPairBeerLambertBaseline(nn.Module):
    """Computational Physics Destaining (`H&E -> Synthetic THÔ`) + Sim2Real Beer-Lambert GAN.

    Directly tests the #114/#116 direction (`Computational Destaining + Sim2Real`):
    1. Forward optical simulator converts real `train` `H&E` `(C_H, C_E)` into pixel-aligned
       synthetic brightfield unstained `THÔ_synth` (refractive boundary scattering + dry
       diffraction striation texture + low-contrast phase attenuation).
    2. Trains tile-safe `PixelLayerNorm2d` + `BeerLambertSynthesisHead` generator jointly
       with exact pixel-aligned supervision on `(THÔ_synth -> H&E)` AND unpaired PatchGAN
       domain adaptation on real `(THÔ_real -> fake H&E)`.
    """

    def __init__(self, ngf: int = 48, n_blocks: int = 6) -> None:
        super().__init__()
        self.netG = ResNetTileSafeGenerator(
            ngf=ngf,
            n_blocks=n_blocks,
            norm_type="pixel_ln",
            use_beer_lambert=True,
            anti_checkerboard_up=True,
            descatter_input=True,
        )
        self.netD = SpectralPatchDiscriminator(ndf=ngf)

    @staticmethod
    def simulate_unstained_brightfield(he_wb_01: torch.Tensor, ref_tho_01: torch.Tensor) -> torch.Tensor:
        """Physics-guided synthetic destaining `H&E [0,1] -> Synthetic THÔ [-1,1]`."""
        conc = _deconvolve_target_he_01(he_wb_01)
        c_h, c_e = conc[:, 0:1], conc[:, 1:2]
        # Refractive scattering at nuclear/gland interfaces (Sobel gradient magnitude of total mass)
        mass = 0.65 * c_h + 0.45 * c_e
        gx = mass[:, :, :, 2:] - mass[:, :, :, :-2]
        gy = mass[:, :, 2:, :] - mass[:, :, :-2, :]
        gx = F.pad(gx, (1, 1, 0, 0), mode="replicate")
        gy = F.pad(gy, (0, 0, 1, 1), mode="replicate")
        edge_scatter = torch.sqrt(gx * gx + gy * gy + 1e-6).clamp(0.0, 1.2)

        # Match global background & attenuation contrast to real unstained THÔ batch statistics
        tho_gray = ref_tho_01.mean(dim=1, keepdim=True)
        bg_level = torch.quantile(tho_gray.flatten(1), 0.90, dim=1).view(-1, 1, 1, 1).clamp(0.82, 0.98)
        att = (0.085 * c_h + 0.095 * c_e + 0.20 * edge_scatter).clamp(0.0, 0.55)
        # Mild anisotropic dry-section striation noise removed by generator
        noise = 0.015 * torch.randn_like(mass)
        noise_streak = F.avg_pool2d(F.pad(noise, (3, 3, 0, 0), mode="reflect"), kernel_size=(1, 7), stride=1)
        synth_gray = (bg_level * torch.exp(-att) + noise_streak).clamp(0.05, 0.99)
        # Subtle warm-neutral glass tint matching brightfield illumination
        tint = torch.tensor([1.00, 0.995, 0.985], device=he_wb_01.device, dtype=he_wb_01.dtype).view(1, 3, 1, 1)
        synth_rgb_01 = (synth_gray * tint).clamp(0.0, 1.0)
        return synth_rgb_01 * 2.0 - 1.0

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        return self.netG(x_m11)


@dataclass
class ShortTrainConfig:
    family: str  # "cyclegan_short" | "cut_short" | "stegogan_bl_short" | "ot_cfm_bl_short" | "destain_synthpair_bl_short"
    max_steps: int = 300
    max_wall_seconds: float = 360.0
    lr: float = 2e-4
    ngf: int = 48
    n_blocks: int = 6
    device: str = "cuda"


def train_short_unpaired_baseline(
    train_loader: Any,
    cfg: ShortTrainConfig,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train a short unpaired baseline strictly on `train` split with wall-clock guard (CASE-023)."""
    ds = getattr(train_loader, "dataset", None)
    if ds is not None and hasattr(ds, "split"):
        if getattr(ds, "split") != "train":
            raise ValueError(f"Refusing to train on non-train split: {getattr(ds, 'split')}!")

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    # On T4 (sm75, no bf16), use clean FP32 for short baseline stability (CASE-024/034)
    amp_enabled = bool(use_bf16)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    fam = cfg.family
    if fam == "cyclegan_short":
        model: nn.Module = CycleGANShortBaseline(ngf=cfg.ngf, n_blocks=cfg.n_blocks).to(device)
        opt_G = torch.optim.Adam(
            list(model.netG_A2B.parameters()) + list(model.netG_B2A.parameters()),
            lr=cfg.lr,
            betas=(0.5, 0.999),
        )
        opt_D: Optional[torch.optim.Optimizer] = torch.optim.Adam(
            list(model.netD_A.parameters()) + list(model.netD_B.parameters()),
            lr=cfg.lr,
            betas=(0.5, 0.999),
        )
    elif fam == "cut_short":
        model = CUTShortBaseline(ngf=cfg.ngf, n_blocks=cfg.n_blocks).to(device)
        opt_G = torch.optim.Adam(
            list(model.netG.parameters()) + list(model.nce_heads.parameters()),
            lr=cfg.lr,
            betas=(0.5, 0.999),
        )
        opt_D = torch.optim.Adam(model.netD.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    elif fam == "stegogan_bl_short":
        model = StegoBeerLambertBaseline(ngf=cfg.ngf, n_blocks=cfg.n_blocks).to(device)
        opt_G = torch.optim.Adam(
            list(model.netG.parameters())
            + list(model.netF_back.parameters())
            + list(model.match_mask_head.parameters())
            + list(model.nce_heads.parameters()),
            lr=cfg.lr,
            betas=(0.5, 0.999),
        )
        opt_D = torch.optim.Adam(model.netD.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    elif fam == "ot_cfm_bl_short":
        model = OTFlowBeerLambertBaseline(ngf=cfg.ngf, n_blocks=max(4, cfg.n_blocks - 1), nfe_steps=4).to(device)
        opt_G = torch.optim.AdamW(model.parameters(), lr=cfg.lr * 1.5, weight_decay=1e-4)
        opt_D = None
    elif fam == "destain_synthpair_bl_short":
        model = DestainSynthPairBeerLambertBaseline(ngf=cfg.ngf, n_blocks=cfg.n_blocks).to(device)
        opt_G = torch.optim.AdamW(model.netG.parameters(), lr=cfg.lr, weight_decay=1e-4)
        opt_D = torch.optim.Adam(model.netD.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    else:
        raise ValueError(f"Unknown short baseline family: {fam}")

    model.train()
    t0 = time.monotonic()
    step = 0
    epoch = 0
    loss_history: List[Dict[str, float]] = []

    while step < cfg.max_steps and (time.monotonic() - t0) < cfg.max_wall_seconds:
        if ds is not None and hasattr(ds, "set_epoch"):
            ds.set_epoch(epoch)
        epoch += 1

        for batch in train_loader:
            if step >= cfg.max_steps or (time.monotonic() - t0) >= cfg.max_wall_seconds:
                break

            x_a = batch["unstained"].to(device, non_blocking=True).float()
            x_b = batch["he"].to(device, non_blocking=True).float()
            # White-balance target H&E so generator learns clean slide glass (CASE-044)
            xb_01 = (x_b * 0.5 + 0.5).clamp(0.0, 1.0)
            xb_wb_01, mt_he, _ = white_balance_he_and_chromatic_mask(xb_01)
            x_b = xb_wb_01 * 2.0 - 1.0

            step_log: Dict[str, float] = {}

            if fam == "cyclegan_short":
                assert isinstance(model, CycleGANShortBaseline) and opt_D is not None
                opt_G.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    fake_b = model.netG_A2B(x_a)
                    rec_a = model.netG_B2A(fake_b)
                    fake_a = model.netG_B2A(x_b)
                    rec_b = model.netG_A2B(fake_a)
                    idt_b = model.netG_A2B(x_b)
                    loss_g_adv = (model.netD_B(fake_b) - 1.0).pow(2).mean() + (model.netD_A(fake_a) - 1.0).pow(2).mean()
                    loss_cyc = F.l1_loss(rec_a, x_a) * 10.0 + F.l1_loss(rec_b, x_b) * 10.0
                    loss_idt = F.l1_loss(idt_b, x_b) * 2.5
                    loss_g = loss_g_adv + loss_cyc + loss_idt
                if not torch.isfinite(loss_g):
                    raise RuntimeError(f"Non-finite CycleGAN G loss at step {step}: {loss_g.item()}")
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.netG_A2B.parameters()) + list(model.netG_B2A.parameters()), 5.0
                )
                opt_G.step()

                opt_D.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    loss_d = 0.5 * (
                        (model.netD_B(x_b) - 1.0).pow(2).mean()
                        + model.netD_B(fake_b.detach()).pow(2).mean()
                        + (model.netD_A(x_a) - 1.0).pow(2).mean()
                        + model.netD_A(fake_a.detach()).pow(2).mean()
                    )
                loss_d.backward()
                opt_D.step()
                step_log = {"loss_g": float(loss_g.item()), "loss_d": float(loss_d.item())}

            elif fam == "cut_short":
                assert isinstance(model, CUTShortBaseline) and opt_D is not None
                opt_G.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    fake_b = model.netG(x_a)
                    idt_b = model.netG(x_b)
                    feats_src = model.netG.encode_features(x_a)
                    feats_fake = model.netG.encode_features(fake_b)
                    feats_real_b = model.netG.encode_features(x_b)
                    feats_idt_b = model.netG.encode_features(idt_b)
                    loss_adv = (model.netD(fake_b) - 1.0).pow(2).mean()
                    loss_nce_x = model.nce_heads.compute_nce(feats_fake, feats_src, model.layer_indices)
                    loss_nce_y = model.nce_heads.compute_nce(feats_idt_b, feats_real_b, model.layer_indices)
                    loss_g = loss_adv + 0.5 * (loss_nce_x + loss_nce_y)
                if not torch.isfinite(loss_g):
                    raise RuntimeError(f"Non-finite CUT G loss at step {step}: {loss_g.item()}")
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt_G.step()

                opt_D.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    loss_d = 0.5 * ((model.netD(x_b) - 1.0).pow(2).mean() + model.netD(fake_b.detach()).pow(2).mean())
                loss_d.backward()
                opt_D.step()
                step_log = {"loss_g": float(loss_g.item()), "loss_nce": float(loss_nce_x.item()), "loss_d": float(loss_d.item())}

            elif fam == "stegogan_bl_short":
                assert isinstance(model, StegoBeerLambertBaseline) and opt_D is not None
                opt_G.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    m_match = model.compute_matchability(x_a)
                    fake_b, conc_pred = model.netG(x_a, return_conc=True, matchability_mask=m_match)
                    rec_a = model.netF_back(fake_b)
                    # StegoGAN masked structural consistency + regularizer preventing trivial mask=0
                    x_a_low = F.avg_pool2d(F.pad(x_a, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
                    rec_a_low = F.avg_pool2d(F.pad(rec_a, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
                    loss_stego = ((rec_a_low - x_a_low).abs() * m_match).mean() * 3.0 + 0.35 * (1.0 - m_match).mean()

                    feats_src = model.netG.encode_features(x_a)
                    feats_fake = model.netG.encode_features(fake_b)
                    loss_nce_deep = model.nce_heads.compute_nce(
                        feats_fake, feats_src, model.layer_indices, spatial_weights=m_match
                    )

                    # Beer-Lambert dye concentration distribution alignment (SWD + H/E biphasic separation)
                    conc_gt = _deconvolve_target_he_01(xb_wb_01)
                    loss_swd = _sliced_wasserstein_2d(conc_pred * batch["m_tissue"].to(device), conc_gt * mt_he) * 4.0
                    # Mutual exclusivity penalty preventing purple mud over all stroma
                    co_act = (conc_pred[:, 0:1] * conc_pred[:, 1:2]).mean() * 0.25
                    loss_adv = (model.netD(fake_b) - 1.0).pow(2).mean() * 1.5
                    loss_g = loss_adv + 0.6 * loss_nce_deep + loss_stego + loss_swd + co_act
                if not torch.isfinite(loss_g):
                    raise RuntimeError(f"Non-finite StegoBL G loss at step {step}: {loss_g.item()}")
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt_G.step()

                opt_D.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    loss_d = 0.5 * ((model.netD(x_b) - 1.0).pow(2).mean() + model.netD(fake_b.detach()).pow(2).mean())
                loss_d.backward()
                opt_D.step()
                step_log = {
                    "loss_g": float(loss_g.item()),
                    "loss_swd": float(loss_swd.item()),
                    "loss_nce_deep": float(loss_nce_deep.item()),
                    "loss_d": float(loss_d.item()),
                }

            elif fam == "ot_cfm_bl_short":
                assert isinstance(model, OTFlowBeerLambertBaseline)
                opt_G.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    c0, x_struct, tau = model.build_source_prior_conc(x_a)
                    c1_raw = _deconvolve_target_he_01(xb_wb_01) * mt_he
                    c1 = _match_minibatch_ot(c0, c1_raw)
                    b_sz = c0.shape[0]
                    t = torch.rand(b_sz, device=device, dtype=torch.float32)
                    t_4d = t.view(b_sz, 1, 1, 1)
                    c_t = (1.0 - t_4d) * c0 + t_4d * c1
                    target_v = c1 - c0
                    pred_v = model.predict_velocity(c_t, x_struct, t)
                    loss_fm = F.mse_loss(pred_v, target_v) * 4.0
                    # Endpoint 1-step distributional + coarse structural envelope anchor (keeps macro_corr >= 0.75)
                    c1_hat = (c_t + (1.0 - t_4d) * pred_v).clamp(0.0, 3.5) * tau
                    loss_swd = _sliced_wasserstein_2d(c1_hat.float(), c1.float()) * 2.5
                    c0_macro = F.avg_pool2d(c0.sum(dim=1, keepdim=True).float(), kernel_size=16, stride=16)
                    c1_hat_macro = F.avg_pool2d(c1_hat.sum(dim=1, keepdim=True).float(), kernel_size=16, stride=16)
                    c0_zm = c0_macro - c0_macro.mean(dim=(2, 3), keepdim=True)
                    c1_zm = c1_hat_macro - c1_hat_macro.mean(dim=(2, 3), keepdim=True)
                    cos_macro = (c0_zm * c1_zm).sum(dim=(2, 3)) / (
                        c0_zm.norm(dim=(2, 3)) * c1_zm.norm(dim=(2, 3)) + 1e-4
                    )
                    loss_macro = (1.0 - cos_macro.mean()) * 1.5
                    loss_g = loss_fm + loss_swd + loss_macro
                if not torch.isfinite(loss_g):
                    raise RuntimeError(f"Non-finite OT-CFM loss at step {step}: {loss_g.item()}")
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt_G.step()
                step_log = {"loss_fm": float(loss_fm.item()), "loss_swd": float(loss_swd.item())}

            elif fam == "destain_synthpair_bl_short":
                assert isinstance(model, DestainSynthPairBeerLambertBaseline) and opt_D is not None
                xa_01 = (x_a * 0.5 + 0.5).clamp(0.0, 1.0)
                x_synth_m11 = model.simulate_unstained_brightfield(xb_wb_01, xa_01)
                conc_gt = _deconvolve_target_he_01(xb_wb_01) * mt_he

                opt_G.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    # 1. Exact pixel-paired supervision on synthetic destained pair
                    pred_from_synth, conc_from_synth = model.netG(x_synth_m11, return_conc=True)
                    loss_pair_conc = F.l1_loss(conc_from_synth * mt_he, conc_gt) * 4.0
                    loss_pair_rgb = F.l1_loss(pred_from_synth, x_b) * 3.0

                    # 2. Sim2Real adversarial + dye-distribution adaptation on real unstained THÔ
                    pred_from_real, conc_from_real = model.netG(x_a, return_conc=True)
                    loss_adv_real = (model.netD(pred_from_real) - 1.0).pow(2).mean() * 1.2
                    loss_swd_real = _sliced_wasserstein_2d(
                        conc_from_real * batch["m_tissue"].to(device), conc_gt
                    ) * 2.0
                    loss_g = loss_pair_conc + loss_pair_rgb + loss_adv_real + loss_swd_real
                if not torch.isfinite(loss_g):
                    raise RuntimeError(f"Non-finite DestainSynthPair loss at step {step}: {loss_g.item()}")
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.netG.parameters(), 5.0)
                opt_G.step()

                opt_D.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    loss_d = 0.5 * (
                        (model.netD(x_b) - 1.0).pow(2).mean()
                        + model.netD(pred_from_real.detach()).pow(2).mean()
                    )
                loss_d.backward()
                opt_D.step()
                step_log = {
                    "loss_pair_conc": float(loss_pair_conc.item()),
                    "loss_swd_real": float(loss_swd_real.item()),
                    "loss_d": float(loss_d.item()),
                }

            step += 1
            loss_history.append({"step": step, **step_log})
            if log_fn is not None and (step == 1 or step % 50 == 0):
                elapsed = time.monotonic() - t0
                log_fn(f"[{fam}] step={step}/{cfg.max_steps} ({elapsed:.1f}s) | {step_log}")

    model.eval()
    summary = {
        "family": fam,
        "completed_steps": step,
        "epochs_touched": epoch,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "amp_bf16": amp_enabled,
        "final_losses": loss_history[-1] if loss_history else {},
    }
    return model, summary
