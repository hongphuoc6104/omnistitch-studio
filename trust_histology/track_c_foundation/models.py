"""Models for Track C: `DryBridge-MRL` Student, Frozen Open-PFM Teachers, & Whole-Strip Gated ABMIL.

Key physical & architectural invariants:
1. 5-Channel Biophysical Unstained Input `(I_lin / L_bg [3], Delta_heme [1], M_tis [1])`:
   Preserves native gray-glass background normalization and intrinsic heme Q-band absorption
   (`Delta_heme = I_lin_R - I_lin_G`, distinguishing anucleate `HC-04` RBCs from lymphocytes)
   with zero destructive white-balancing (`AGENTS.md` Invariant #4).
2. Native `1:1` Clarity Audit (`compute_native_laplacian_variance`, `AGENTS.md` Invariant #2).
3. 2-D Haar Frequency-Gated De-Grit Stem + Stride-4 `ConvNeXt-V2` Hierarchy (`PixelLayerNorm2d`
   + Global Response Normalization + `[1, 2, 1]` anti-aliased downsampling):
   Suppresses `3.06x` dry Mie scatter grit without collapsing `7-9 px` `10x` nuclei inside
   coarse `16x16` ViT patches, and eliminates tile-glass-ratio norm drift.
4. Multi-Teacher Nested Matryoshka Projections (`64..768-D`) + `DELTA` Counterfactual Nuisance
   Subspace Orthogonalization + `LAW-04` Sealed Judge Protection (`Phikon-v2` strictly banned
   from teacher training).
5. Memory-Safe Chunked `WholeStripGatedABMIL` (`AGENTS.md` Invariant #3) with uncertainty-gated
   attention modulation for gigapixel stitched WSI biopsy strips.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
HALF_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
HALF_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)

BANNED_EVAL_TEACHERS: Tuple[str, ...] = (
    "phikon_v2",
    "phikon-v2",
    "owkin/phikon-v2",
    "phikon",
)

DEFAULT_NESTED_DIMS: Tuple[int, ...] = (64, 128, 256, 512, 768)


@dataclass(frozen=True)
class OpenPFMSpec:
    """Specification for an open (`gated=false`) frozen Pathology Foundation Model teacher."""

    key: str
    timm_id: str
    embed_dim: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    input_size: int = 224


OPEN_PFM_SPECS: Dict[str, OpenPFMSpec] = {
    "kaiko_vitb8": OpenPFMSpec(
        key="kaiko_vitb8",
        timm_id="hf-hub:1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms",
        embed_dim=768,
        mean=HALF_MEAN,
        std=HALF_STD,
        input_size=224,
    ),
    "ctranspath": OpenPFMSpec(
        key="ctranspath",
        timm_id="hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
        embed_dim=768,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        input_size=224,
    ),
    "lunit_dino": OpenPFMSpec(
        key="lunit_dino",
        timm_id="hf-hub:1aurent/vit_small_patch16_224.lunit_dino",
        embed_dim=384,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        input_size=224,
    ),
    "lunit_dino_vits8": OpenPFMSpec(
        key="lunit_dino_vits8",
        timm_id="hf-hub:1aurent/vit_small_patch8_224.lunit_dino",
        embed_dim=384,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        input_size=224,
    ),
}


def srgb_to_linear(srgb_01: torch.Tensor) -> torch.Tensor:
    """Exact IEC 61966-2-1 sRGB -> linear light intensity conversion in FP32."""
    x = torch.clamp(srgb_01.float(), 0.0, 1.0)
    low = x / 12.92
    high = torch.pow((x + 0.055) / 1.055, 2.4)
    return torch.where(x <= 0.04045, low, high)


def build_physical_unstained_tensor(
    srgb_01: torch.Tensor,
    glass_floor: float = 0.12,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 5-channel biophysical unstained input tensor without destructive white-balance.

    Args:
        srgb_01: Raw sensor sRGB tensor in `[0, 1]` of shape `(B, 3, H, W)`.
        glass_floor: Minimum safe open-glass background luminance floor.
        eps: Numerical stabilizer for transmittance ratio.

    Returns:
        u_phys: `(B, 5, H, W)` float32 tensor `[T_R, T_G, T_B, Delta_heme, M_tis]`.
        m_tis: `(B, 1, H, W)` continuous/soft tissue mask in `[0, 1]`.
        delta_heme: `(B, 1, H, W)` intrinsic heme Q-band transmittance contrast (`R_lin - G_lin`).
        l_bg: `(B, 1, H, W)` smoothly varying open-glass illumination envelope (vignette-aware).
    """
    if srgb_01.ndim != 4 or srgb_01.shape[1] != 3:
        raise ValueError(f"Expected sRGB input shape (B, 3, H, W), got {tuple(srgb_01.shape)}")
    dev_type = srgb_01.device.type if srgb_01.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        x_01 = torch.clamp(srgb_01.float(), 0.0, 1.0)
        i_lin = srgb_to_linear(x_01)

        # Rec.601 luminance in linear space; estimate open-glass vignette envelope via coarse max-pool + blur
        lum = 0.299 * x_01[:, 0:1] + 0.587 * x_01[:, 1:2] + 0.114 * x_01[:, 2:3]
        h, w = lum.shape[-2:]
        coarse_h = max(4, h // 8)
        coarse_w = max(4, w // 8)
        lum_coarse = F.adaptive_avg_pool2d(lum, (coarse_h, coarse_w))
        env_coarse = F.max_pool2d(lum_coarse, kernel_size=5, stride=1, padding=2)
        env_coarse = F.avg_pool2d(env_coarse, kernel_size=5, stride=1, padding=2)
        l_bg_srgb = F.interpolate(env_coarse, size=(h, w), mode="bilinear", align_corners=False)
        l_bg = torch.clamp(srgb_to_linear(l_bg_srgb), min=float(glass_floor), max=1.0)

        # Local scatter texture + transmittance drop jointly separate refractive tissue from gray glass
        trans = torch.clamp(i_lin / (l_bg + float(eps)), 0.0, 1.5)
        trans_drop = torch.clamp(1.0 - trans.mean(dim=1, keepdim=True), 0.0, 1.0)
        local_mean = F.avg_pool2d(lum, kernel_size=7, stride=1, padding=3)
        local_sq = F.avg_pool2d(lum * lum, kernel_size=7, stride=1, padding=3)
        local_std = torch.sqrt(torch.clamp(local_sq - local_mean * local_mean, min=0.0) + 1e-8)
        chroma = (x_01.max(dim=1, keepdim=True).values - x_01.min(dim=1, keepdim=True).values)

        tis_signal = 3.2 * trans_drop + 8.0 * local_std + 2.5 * chroma
        m_tis = torch.sigmoid(10.0 * (tis_signal - 0.16))

        # Intrinsic HC-04 erythrocyte heme Q-band absorption cue (strong green absorption relative to red)
        delta_heme = torch.clamp(trans[:, 0:1] - trans[:, 1:2], -1.0, 1.0)

        u_phys = torch.cat([trans - 1.0, delta_heme, m_tis], dim=1)
        return u_phys, m_tis, delta_heme, l_bg


def compute_native_laplacian_variance(
    srgb_01: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    is_native_1to1: bool = True,
) -> torch.Tensor:
    """Compute variance of the discrete 2-D Laplacian strictly on native `1:1` sensor crops.

    Enforces `AGENTS.md` Engineering Invariant #2 (forbids measuring clarity on downsampled
    or interpolated canvas buffers).

    Returns:
        Per-sample float32 Laplacian variance tensor of shape `(B,)` on `0..255` luminance scale.
    """
    if not is_native_1to1:
        raise ValueError(
            "Clarity inspection Var(nabla^2 I) must operate strictly on native 1:1 sensor crops"
        )
    if srgb_01.ndim != 4 or srgb_01.shape[1] not in (1, 3):
        raise ValueError(f"Expected (B, 1|3, H, W) tensor, got {tuple(srgb_01.shape)}")
    x = torch.clamp(srgb_01.float(), 0.0, 1.0) * 255.0
    gray = (
        0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        if x.shape[1] == 3
        else x
    )
    # Unified OpenCV ksize=3 2D Laplacian kernel matching cohort_loader.py & track_b optics_sim2real.py
    # (`d^2/dx^2 + d^2/dy^2` Sobel-3x3 = [[2,0,2],[0,-8,0],[2,0,2]], zero 14.5x scale mismatch).
    kernel = gray.new_tensor([[[[2.0, 0.0, 2.0], [0.0, -8.0, 0.0], [2.0, 0.0, 2.0]]]])
    lap = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), kernel)

    if mask is None:
        flat = lap.flatten(start_dim=1)
        return flat.var(dim=1, unbiased=False)

    m = (mask.float() > 0.5).float()
    if m.shape[-2:] != lap.shape[-2:]:
        raise ValueError("Mask spatial dimensions must match native 1:1 image dimensions")
    denom = torch.clamp(m.flatten(start_dim=1).sum(dim=1, keepdim=True), min=1.0)
    flat_lap = lap.flatten(start_dim=1)
    flat_m = m.flatten(start_dim=1)
    mean = (flat_lap * flat_m).sum(dim=1, keepdim=True) / denom
    var = (((flat_lap - mean) ** 2) * flat_m).sum(dim=1, keepdim=True) / denom
    return var.squeeze(1)


class PixelLayerNorm2d(nn.Module):
    """Channel-only LayerNorm at each `(y, x)` pixel — 100% invariant to tile glass fraction."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        mu = xf.mean(dim=1, keepdim=True)
        var = (xf - mu).pow(2).mean(dim=1, keepdim=True)
        out = (xf - mu) * torch.rsqrt(var + self.eps)
        out = out * self.weight.float() + self.bias.float()
        return out.to(orig_dtype)


class BlurPool2d(nn.Module):
    """Shift-equivariant `[1, 2, 1]` binomial anti-aliasing filter before stride-2 subsampling."""

    def __init__(self, channels: int, stride: int = 2) -> None:
        super().__init__()
        self.channels = int(channels)
        self.stride = int(stride)
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("filt", k2d[None, None, :, :].repeat(self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(
            xp,
            self.filt.to(dtype=x.dtype, device=x.device),
            stride=self.stride,
            groups=self.channels,
        )


class GlobalResponseNorm2d(nn.Module):
    """ConvNeXt-V2 Global Response Normalization preventing feature channel collapse."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        gx = torch.norm(xf, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        out = self.gamma.float() * (xf * nx) + self.beta.float() + xf
        return out.to(x.dtype)


class HaarDeGritStem(nn.Module):
    """2-D Orthogonal Haar Frequency-Gated Stem separating Mie dry grit from nuclear/crypt rims.

    Decomposes the 5-channel physical tensor into exact `(LL, LH, HL, HH)` stride-2 subbands,
    applies a learned `PixelLayerNorm2d` gate to attenuate isotropic high-frequency dry scatter
    noise (`HH`, `3.06x` in air-dried slides) while retaining directional boundaries (`LH, HL`),
    and downsamples cleanly via anti-aliased `BlurPool2d` to `stride-4`.
    """

    def __init__(self, in_channels: int = 5, out_channels: int = 64) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        bank = torch.stack([ll, lh, hl, hh], dim=0)[:, None, :, :]  # (4, 1, 2, 2)
        self.register_buffer("haar_bank", bank.repeat(self.in_channels, 1, 1, 1))

        sub_ch = 4 * self.in_channels
        gate_conv = nn.Conv2d(sub_ch, sub_ch, kernel_size=1, bias=True)
        with torch.no_grad():
            # Prior-initialize frequency gate to preserve LL (+1.0 -> 0.73), keep directional
            # LH/HL neutral (0.0 -> 0.50), and attenuate isotropic HH dry Mie grit (-1.5 -> 0.18).
            # Preserves exact state_dict keys/shapes for full checkpoint compatibility.
            gate_conv.bias.zero_()
            gate_conv.bias[0::4] = 1.0
            gate_conv.bias[3::4] = -1.5
        self.freq_gate = nn.Sequential(
            PixelLayerNorm2d(sub_ch),
            gate_conv,
            nn.Sigmoid(),
        )
        self.fuse_s2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(sub_ch, out_channels, kernel_size=3, bias=False),
            PixelLayerNorm2d(out_channels),
            nn.GELU(),
        )
        self.to_s4 = nn.Sequential(
            BlurPool2d(out_channels, stride=2),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, bias=False),
            PixelLayerNorm2d(out_channels),
            nn.GELU(),
        )

    @staticmethod
    def compute_hh_attenuation_loss(
        gate: torch.Tensor,
        *,
        rho_max: float = 0.35,
        gamma_ll: float = 0.60,
        hh_l2_weight: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Spectral attenuation penalty suppressing isotropic `HH` dry Mie grit while preserving `LL`.

        Implements Wave-4 §3.3 (`WaveCNet` / Haar spectral margin):
            `L_Haar-HH(G) = relu(g_HH - rho_max * g_LL)^2 + relu(gamma_ll - g_LL)^2 + hh_l2 * g_HH^2`
        Operates strictly on the `(B, 4*C, H/2, W/2)` output of `self.freq_gate` with zero
        additional parameters or buffers, preserving 100% `strict=True` checkpoint compatibility.
        """
        if gate.ndim != 4 or gate.shape[1] % 4 != 0:
            raise ValueError(
                f"Expected 4D Haar gate tensor (B, 4*C, H, W), got {tuple(gate.shape)}"
            )
        gf = gate.float()
        ll_mean = gf[:, 0::4].mean()
        hh_mean = gf[:, 3::4].mean()

        ratio_pen = F.relu(hh_mean - float(rho_max) * ll_mean).pow(2)
        ll_floor_pen = F.relu(float(gamma_ll) - ll_mean).pow(2)
        hh_l2_pen = float(hh_l2_weight) * hh_mean.pow(2)
        loss = ratio_pen + ll_floor_pen + hh_l2_pen

        ll_v = float(ll_mean.detach().item())
        hh_v = float(hh_mean.detach().item())
        return loss, {
            "loss_haar_hh": float(loss.detach().item()),
            "haar_ll_gate": ll_v,
            "haar_hh_gate": hh_v,
            "haar_hh_to_ll_ratio": hh_v / max(ll_v, 1e-6),
        }

    def forward(self, u_phys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if u_phys.shape[2] % 2 != 0 or u_phys.shape[3] % 2 != 0:
            pad_h = u_phys.shape[2] % 2
            pad_w = u_phys.shape[3] % 2
            u_phys = F.pad(u_phys, (0, pad_w, 0, pad_h), mode="reflect")
        subbands = F.conv2d(
            u_phys,
            self.haar_bank.to(dtype=u_phys.dtype, device=u_phys.device),
            stride=2,
            groups=self.in_channels,
        )
        gate = self.freq_gate(subbands)
        gated = subbands * gate
        feat_s2 = self.fuse_s2(gated)
        feat_s4 = self.to_s4(feat_s2)
        return feat_s4, gate


class ConvNeXtV2Block(nn.Module):
    """Reflection-padded ConvNeXt-V2 block with `PixelLayerNorm2d` and `GlobalResponseNorm2d`."""

    def __init__(self, dim: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = dim * expansion
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, groups=dim, bias=True)
        self.norm = PixelLayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm2d(hidden)
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        pad_mode = "reflect" if (x.shape[-2] > 3 and x.shape[-1] > 3) else "replicate"
        h = self.dwconv(F.pad(x, (3, 3, 3, 3), mode=pad_mode))
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.grn(h)
        h = self.pw2(h)
        return residual + h


class MatryoshkaProjectionHead(nn.Module):
    """Nested Matryoshka Representation Learning (`MRL`) projection head (`Pathryoshka`)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 768,
        nested_dims: Sequence[int] = DEFAULT_NESTED_DIMS,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        valid_dims = sorted({int(d) for d in nested_dims if 0 < int(d) <= self.out_dim})
        if not valid_dims or valid_dims[-1] != self.out_dim:
            valid_dims.append(self.out_dim)
        self.nested_dims: Tuple[int, ...] = tuple(valid_dims)

        self.mlp = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.in_dim),
            nn.GELU(),
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mlp(z)

    def nested_unit_slices(self, proj: torch.Tensor) -> Dict[int, torch.Tensor]:
        """Return L2-normalized prefix vectors `proj[:, :d]` for each nested dimension `d`."""
        proj_f = proj.float()
        return {
            d: F.normalize(proj_f[:, :d], p=2, dim=-1, eps=1e-6)
            for d in self.nested_dims
        }


class DryBridgeMRLStudent(nn.Module):
    """Stain-free multi-scale student encoder aligned to frozen multi-teacher PFMs.

    Outputs:
      - `z_shared`: `(B, embed_dim)` pooled tissue-weighted representation (post-`DELTA` debiasing).
      - `z_raw`: `(B, embed_dim)` pre-`DELTA` representation.
      - `stride4_feat`: `(B, C1, H/4, W/4)` fine spatial map preserving `7-9 px` `10x` nuclei.
      - `stride8_feat`: `(B, C2, H/8, W/8)` spatial map for multi-view `3x3` overlap equivariance.
      - `teacher_embeddings`: `Dict[teacher_key, (B, D_m)]` Matryoshka vectors.
      - `teacher_nested`: `Dict[teacher_key, Dict[d, (B, d)]]` unit-norm prefix slices.
      - `teacher_logits`: `Dict[teacher_key, (B, num_classes)]` per-teacher diagnostic logits
        for **`CALIFUSE` Jensen-Shannon Disagreement**.
      - `morph_logits`: `(B, 4, H/4, W/4)` `[gland, lumen, nuclear_fg, rbc_heme_guard]`.
      - `tissue_mask`, `delta_heme`, `bg_illum`: biophysical interpretability maps.
    """

    _VARIANTS: Dict[str, Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = {
        "tiny": ((32, 64, 128, 192), (1, 1, 2, 1)),
        "small": ((64, 128, 256, 512), (2, 2, 4, 2)),
        "base": ((96, 192, 384, 768), (3, 3, 9, 3)),
    }

    def __init__(
        self,
        teacher_dims: Optional[Mapping[str, int]] = None,
        nested_dims: Sequence[int] = DEFAULT_NESTED_DIMS,
        num_classes: int = 4,
        variant: str = "base",
        embed_dim: int = 768,
        delta_rank: int = 8,
    ) -> None:
        super().__init__()
        if variant not in self._VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; choose from {list(self._VARIANTS)}")
        dims, depths = self._VARIANTS[variant]
        self.variant = variant
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.delta_rank = int(delta_rank)

        t_dims = dict(teacher_dims or {"kaiko_vitb8": 768, "ctranspath": 768})
        for t_key in t_dims:
            if t_key.strip().lower() in BANNED_EVAL_TEACHERS:
                raise ValueError(
                    f"LAW-04 violation: {t_key!r} is sealed as the external evaluator and cannot "
                    "be used as a training teacher."
                )
        self.teacher_dims = t_dims

        self.stem = HaarDeGritStem(in_channels=5, out_channels=dims[0])

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for idx in range(4):
            blocks = nn.Sequential(*[ConvNeXtV2Block(dims[idx]) for _ in range(depths[idx])])
            self.stages.append(blocks)
            if idx < 3:
                down = nn.Sequential(
                    PixelLayerNorm2d(dims[idx]),
                    BlurPool2d(dims[idx], stride=2),
                    nn.Conv2d(dims[idx], dims[idx + 1], kernel_size=1, bias=False),
                )
                self.downsamples.append(down)

        self.head_norm = nn.LayerNorm(dims[-1])
        self.shared_proj = nn.Linear(dims[-1], self.embed_dim)

        # Training-free DELTA counterfactual stain/illumination nuisance orthogonalization buffer
        self.register_buffer(
            "delta_nuisance_basis",
            torch.zeros(self.embed_dim, self.delta_rank, dtype=torch.float32),
        )
        self.register_buffer("delta_basis_active", torch.tensor(False, dtype=torch.bool))

        self.mrl_heads = nn.ModuleDict(
            {
                t_key: MatryoshkaProjectionHead(
                    in_dim=self.embed_dim,
                    out_dim=t_dim,
                    nested_dims=nested_dims,
                )
                for t_key, t_dim in self.teacher_dims.items()
            }
        )
        self.califuse_classifiers = nn.ModuleDict(
            {
                t_key: nn.Sequential(
                    nn.LayerNorm(t_dim),
                    nn.Linear(t_dim, self.num_classes),
                )
                for t_key, t_dim in self.teacher_dims.items()
            }
        )
        self.morph_decoder = nn.Sequential(
            PixelLayerNorm2d(dims[0]),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dims[0], dims[0], kernel_size=3, bias=False),
            nn.GELU(),
            nn.Conv2d(dims[0], 4, kernel_size=1, bias=True),
        )

    @torch.no_grad()
    def set_delta_nuisance_basis(self, basis: torch.Tensor) -> None:
        """Install orthonormal `DELTA` counterfactual nuisance basis `(embed_dim, r)`."""
        if basis.ndim != 2 or basis.shape[0] != self.embed_dim:
            raise ValueError(
                f"Expected basis shape ({self.embed_dim}, r), got {tuple(basis.shape)}"
            )
        q, _ = torch.linalg.qr(basis.float(), mode="reduced")
        cols = min(q.shape[1], self.delta_rank)
        buf = torch.zeros_like(self.delta_nuisance_basis)
        buf[:, :cols] = q[:, :cols]
        self.delta_nuisance_basis.copy_(buf)
        self.delta_basis_active.fill_(True)

    def apply_delta_debiasing(self, z: torch.Tensor) -> torch.Tensor:
        if not bool(self.delta_basis_active.item()):
            return z
        zf = z.float()
        v = self.delta_nuisance_basis.float()
        z_clean = zf - (zf @ v) @ v.T
        return z_clean.to(z.dtype)

    def forward(self, srgb_01: torch.Tensor) -> Dict[str, object]:
        u_phys, m_tis, delta_heme, l_bg = build_physical_unstained_tensor(srgb_01)
        x = u_phys.to(dtype=srgb_01.dtype)
        s4_in, freq_gate = self.stem(x)

        s4 = self.stages[0](s4_in)
        s8 = self.stages[1](self.downsamples[0](s4))
        s16 = self.stages[2](self.downsamples[1](s8))
        s32 = self.stages[3](self.downsamples[2](s16))

        # Tissue-masked spatial pooling prevents blank slide glass from dominating patch tokens
        m32 = F.adaptive_avg_pool2d(m_tis.float(), s32.shape[-2:])
        weights = m32 + 0.05
        pooled = (s32.float() * weights).sum(dim=(2, 3)) / weights.sum(dim=(2, 3)).clamp_min(1e-5)
        z_raw = self.shared_proj(self.head_norm(pooled.to(s32.dtype)))
        z_shared = self.apply_delta_debiasing(z_raw)

        teacher_embeddings: Dict[str, torch.Tensor] = {}
        teacher_nested: Dict[str, Dict[int, torch.Tensor]] = {}
        teacher_logits: Dict[str, torch.Tensor] = {}
        for t_key, head in self.mrl_heads.items():
            proj = head(z_shared)
            teacher_embeddings[t_key] = proj
            teacher_nested[t_key] = head.nested_unit_slices(proj)
            teacher_logits[t_key] = self.califuse_classifiers[t_key](proj)

        morph_logits = self.morph_decoder(s4)
        return {
            "z_shared": z_shared,
            "z_raw": z_raw,
            "stride4_feat": s4,
            "stride8_feat": s8,
            "freq_gate": freq_gate,
            "teacher_embeddings": teacher_embeddings,
            "teacher_nested": teacher_nested,
            "teacher_logits": teacher_logits,
            "morph_logits": morph_logits,
            "tissue_mask": m_tis,
            "delta_heme": delta_heme,
            "bg_illum": l_bg,
        }


class WholeStripGatedABMIL(nn.Module):
    """Memory-safe Uncertainty-Gated Attention MIL for gigapixel stitched WSI biopsy strips.

    Implements `AGENTS.md` Invariant #3 via chunked tile attention scoring so WSI bags of
    thousands of tiles never require monolithic allocation, while suppressing high-uncertainty
    tiles via `a_i ~ exp(w^T (tanh(V z_i) * sigmoid(U z_i)) - lambda_unc * u_i)`.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        attn_dim: int = 256,
        num_classes: int = 4,
        init_unc_penalty: float = 1.5,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.attn_dim = int(attn_dim)
        self.num_classes = int(num_classes)

        self.norm = nn.LayerNorm(self.embed_dim)
        self.attn_v = nn.Linear(self.embed_dim, self.attn_dim)
        self.attn_u = nn.Linear(self.embed_dim, self.attn_dim)
        self.attn_w = nn.Linear(self.attn_dim, 1)
        self.log_unc_penalty = nn.Parameter(
            torch.tensor(math.log(max(1e-3, float(init_unc_penalty))), dtype=torch.float32)
        )
        self.classifier = nn.Linear(self.embed_dim, self.num_classes)

    def forward(
        self,
        bag_embeddings: torch.Tensor,
        tile_uncertainties: Optional[torch.Tensor] = None,
        chunk_size: int = 256,
    ) -> Dict[str, torch.Tensor]:
        """Aggregate a WSI bag `(N_tiles, D)` or `(B, N_tiles, D)` with chunked streaming."""
        squeeze_batch = False
        if bag_embeddings.ndim == 2:
            bag = bag_embeddings.unsqueeze(0)
            if tile_uncertainties is not None:
                if tile_uncertainties.ndim != 1 or tile_uncertainties.shape[0] != bag_embeddings.shape[0]:
                    raise ValueError(
                        f"Expected 1D tile_uncertainties ({bag_embeddings.shape[0]},) for 2D bag, "
                        f"got {tuple(tile_uncertainties.shape)}"
                    )
                unc = tile_uncertainties.unsqueeze(0)
            else:
                unc = None
            squeeze_batch = True
        elif bag_embeddings.ndim == 3:
            bag = bag_embeddings
            if tile_uncertainties is not None:
                if (
                    tile_uncertainties.ndim != 2
                    or tile_uncertainties.shape != bag_embeddings.shape[:2]
                ):
                    raise ValueError(
                        f"Expected 2D tile_uncertainties {tuple(bag_embeddings.shape[:2])} for 3D bag, "
                        f"got {tuple(tile_uncertainties.shape)}"
                    )
                unc = tile_uncertainties
            else:
                unc = None
        else:
            raise ValueError(f"Expected 2D or 3D bag tensor, got {tuple(bag_embeddings.shape)}")

        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

        bsz, n_tiles, _ = bag.shape
        raw_scores: List[torch.Tensor] = []
        pen = torch.exp(self.log_unc_penalty).clamp(0.0, 20.0)

        for start in range(0, n_tiles, chunk_size):
            end = min(n_tiles, start + chunk_size)
            z_chunk = self.norm(bag[:, start:end, :])
            gated = torch.tanh(self.attn_v(z_chunk)) * torch.sigmoid(self.attn_u(z_chunk))
            score = self.attn_w(gated).squeeze(-1).float()  # (B, chunk)
            if unc is not None:
                u_chunk = unc[:, start:end].float()
                score = score - pen * u_chunk
            raw_scores.append(score)

        logits_attn = torch.cat(raw_scores, dim=1)  # (B, N_tiles)
        attn_weights = F.softmax(logits_attn, dim=1)

        # Streaming weighted sum in chunks to keep peak memory O(chunk_size * D)
        slide_vec = torch.zeros(bsz, self.embed_dim, dtype=torch.float32, device=bag.device)
        for start in range(0, n_tiles, chunk_size):
            end = min(n_tiles, start + chunk_size)
            w_chunk = attn_weights[:, start:end].unsqueeze(-1)
            slide_vec = slide_vec + (w_chunk * bag[:, start:end, :].float()).sum(dim=1)

        slide_vec_out = slide_vec.to(bag.dtype)
        slide_logits = self.classifier(slide_vec_out)

        if squeeze_batch:
            return {
                "slide_logits": slide_logits.squeeze(0),
                "slide_embedding": slide_vec_out.squeeze(0),
                "attention_weights": attn_weights.squeeze(0),
            }
        return {
            "slide_logits": slide_logits,
            "slide_embedding": slide_vec_out,
            "attention_weights": attn_weights,
        }


class CTransPathConvStem(nn.Module):
    """Convolutional patch stem required to load real pretrained `CTransPath` Swin-Tiny weights.

    `hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath` replaces the single linear patch
    embedding with two stride-2 `3x3` Conv-BN-ReLU blocks followed by a `1x1` projection and
    LayerNorm. Handles both `timm >= 0.9` (`output_fmt='NHWC'`) and legacy flattened layouts.
    """

    def __init__(
        self,
        img_size: int | Tuple[int, int] = 224,
        patch_size: int | Tuple[int, int] = 4,
        in_chans: int = 3,
        embed_dim: int = 96,
        norm_layer: Optional[type[nn.Module]] = None,
        flatten: bool = True,
        output_fmt: Optional[str] = None,
        **kwargs: object,
    ) -> None:
        super().__init__()
        img_t = (
            (int(img_size), int(img_size))
            if isinstance(img_size, int)
            else (int(img_size[0]), int(img_size[1]))
        )
        patch_t = (
            (int(patch_size), int(patch_size))
            if isinstance(patch_size, int)
            else (int(patch_size[0]), int(patch_size[1]))
        )
        if patch_t != (4, 4):
            raise ValueError(f"CTransPathConvStem requires patch_size=4, got {patch_t}")
        if int(embed_dim) % 8 != 0:
            raise ValueError(
                f"CTransPathConvStem requires embed_dim divisible by 8, got {embed_dim}"
            )
        self.img_size = img_t
        self.patch_size = patch_t
        self.grid_size = (img_t[0] // patch_t[0], img_t[1] // patch_t[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = bool(flatten)
        self.output_fmt = str(output_fmt).upper() if output_fmt is not None else None

        stem: List[nn.Module] = []
        in_dim, out_dim = int(in_chans), int(embed_dim) // 8
        for _ in range(2):
            stem.append(
                nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False)
            )
            stem.append(nn.BatchNorm2d(out_dim))
            stem.append(nn.ReLU(inplace=True))
            in_dim = out_dim
            out_dim *= 2
        stem.append(nn.Conv2d(in_dim, int(embed_dim), kernel_size=1))
        self.proj = nn.Sequential(*stem)
        self.norm = norm_layer(int(embed_dim)) if norm_layer is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        if self.output_fmt == "NCHW":
            if not isinstance(self.norm, nn.Identity):
                x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            return x
        if self.output_fmt == "NHWC" or not self.flatten:
            x = x.permute(0, 2, 3, 1)
            return self.norm(x)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class _DeterministicMockPFM(nn.Module):
    """Lightweight offline/CPU mock PFM teacher for deterministic `<3s` smoke & unit tests."""

    def __init__(self, out_dim: int, seed_offset: int = 0) -> None:
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(2026 + int(seed_offset))
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, stride=4, padding=2, bias=False)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=4, padding=1, bias=False)
        self.proj = nn.Linear(64, out_dim, bias=False)
        with torch.no_grad():
            self.conv1.weight.copy_(
                torch.randn(self.conv1.weight.shape, generator=gen) / math.sqrt(75.0)
            )
            self.conv2.weight.copy_(
                torch.randn(self.conv2.weight.shape, generator=gen) / math.sqrt(288.0)
            )
            self.proj.weight.copy_(
                torch.randn(self.proj.weight.shape, generator=gen) / math.sqrt(64.0)
            )

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x_norm))
        h = F.gelu(self.conv2(h))
        pooled = h.mean(dim=(2, 3))
        return self.proj(pooled)


class FrozenPFMTeacherEnsemble(nn.Module):
    """Frozen open (`gated=false`) Pathology Foundation Model teacher wrapper.

    Supports `kaiko_vitb8`, `ctranspath` (`1.0 mpp` Swin-Tiny), and `lunit_dino`.
    Strictly blocks `phikon_v2` (`LAW-04` Anti-Goodhart separation) and keeps all teacher
    parameters frozen in `eval()` mode even if an outer trainer calls `.train()`.
    """

    def __init__(
        self,
        teacher_keys: Sequence[str] = ("kaiko_vitb8", "ctranspath"),
        pretrained: bool = True,
        allow_mock_fallback: bool = True,
    ) -> None:
        super().__init__()
        if not teacher_keys:
            raise ValueError("teacher_keys must contain at least one open PFM key")

        self.specs: Dict[str, OpenPFMSpec] = {}
        self.teachers = nn.ModuleDict()
        self.using_pretrained: Dict[str, bool] = {}
        self.load_errors: Dict[str, str] = {}

        for idx, raw_key in enumerate(teacher_keys):
            key = str(raw_key).strip().lower()
            if key in BANNED_EVAL_TEACHERS:
                raise ValueError(
                    f"LAW-04 violation: {raw_key!r} is sealed as the external judge and must "
                    "never be loaded inside FrozenPFMTeacherEnsemble."
                )
            if key not in OPEN_PFM_SPECS:
                raise ValueError(
                    f"Unknown open teacher {raw_key!r}; supported: {list(OPEN_PFM_SPECS)}"
                )
            spec = OPEN_PFM_SPECS[key]
            self.specs[key] = spec

            loaded_net: Optional[nn.Module] = None
            is_real = False
            if pretrained:
                try:
                    import timm

                    create_kwargs: Dict[str, object] = {
                        "pretrained": True,
                        "num_classes": 0,
                    }
                    if key == "ctranspath":
                        create_kwargs["embed_layer"] = CTransPathConvStem
                    loaded_net = timm.create_model(spec.timm_id, **create_kwargs)
                    is_real = True
                except Exception as exc:
                    self.load_errors[key] = f"{type(exc).__name__}: {exc}"
                    if not allow_mock_fallback:
                        raise RuntimeError(
                            f"Failed to load real pretrained teacher {key!r} ({spec.timm_id}) "
                            f"with allow_mock_fallback=False: {exc}"
                        ) from exc
                    loaded_net = None

            if loaded_net is None:
                if pretrained and not allow_mock_fallback:
                    raise RuntimeError(
                        f"Teacher {key!r} failed to initialize real pretrained weights."
                    )
                loaded_net = _DeterministicMockPFM(spec.embed_dim, seed_offset=17 * (idx + 1))

            loaded_net.eval()
            for p in loaded_net.parameters():
                p.requires_grad = False
            self.teachers[key] = loaded_net
            self.using_pretrained[key] = is_real

        super().train(False)

    @property
    def teacher_dims(self) -> Dict[str, int]:
        return {k: spec.embed_dim for k, spec in self.specs.items()}

    def train(self, mode: bool = True) -> "FrozenPFMTeacherEnsemble":
        """Pin teachers permanently in `.eval()` with `requires_grad=False`."""
        super().train(False)
        for net in self.teachers.values():
            net.eval()
            for p in net.parameters():
                p.requires_grad = False
        return self

    @torch.no_grad()
    def forward(self, he_srgb_01: torch.Tensor) -> Dict[str, torch.Tensor]:
        if he_srgb_01.ndim != 4 or he_srgb_01.shape[1] != 3:
            raise ValueError(f"Expected H&E sRGB tensor (B, 3, H, W), got {tuple(he_srgb_01.shape)}")
        x = torch.clamp(he_srgb_01.float(), 0.0, 1.0)
        outputs: Dict[str, torch.Tensor] = {}
        for key, net in self.teachers.items():
            spec = self.specs[key]
            x_in = (
                F.interpolate(
                    x,
                    size=(spec.input_size, spec.input_size),
                    mode="bilinear",
                    align_corners=False,
                )
                if x.shape[-2:] != (spec.input_size, spec.input_size)
                else x
            )
            mean = x_in.new_tensor(spec.mean).view(1, 3, 1, 1)
            std = x_in.new_tensor(spec.std).view(1, 3, 1, 1)
            x_norm = (x_in - mean) / std
            feat = net(x_norm)
            if feat.ndim == 3:
                feat = feat[:, 0, :]
            elif feat.ndim == 4:
                feat = feat.mean(dim=(2, 3))
            outputs[key] = feat.float().detach()
        return outputs
