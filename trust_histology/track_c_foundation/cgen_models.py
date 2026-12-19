"""Wave-5 Branch 3 (`Track C-Hybrid` / `Track C-Gen`): `DryBridgeLPFTGenNet`.

Builds a BN-free (`0` `BatchNorm2d`, `100%` `PixelLayerNorm2d`) generative Beer-Lambert
heteroscedastic H&E decoder on top of the completed `DryBridgeMRLStudent` (`step 12,000`)
foundation encoder, preserving `strict=True` parent checkpoint compatibility (`239` keys)
and enforcing all CTU_P engineering invariants:
  - `LAW-03` (`CASE-045`): strictly zero `1:1` and zero `1/2` raw encoder-to-decoder skip
    connections; pyramid fusion stops at `s4` (`H/4 x W/4`, `75.5%` live spatial RankMe).
  - `LAW-04`: `Phikon-v2` is strictly excluded from training, discriminators, `REPA`,
    `PatchNCE`, and `WiSE-FT` selection.
  - `ARB-01`: illumination-independent Beer-Lambert `(c_h, c_e)` + passive optical residual
    `delta_res in [0, 0.15]^3`, supporting native-illuminant re-rendering (`native_lpf` /
    detached batch `I_0`) for discriminators and zero-cost clinical white-balanced readout
    (`I_0^WB = (0.968, 0.966, 0.972)`) from the exact same physical optical density.
  - `ARB-02`: `Bilinear x2 + ReflectionPad2d(1) + Conv3x3` upsampling (`0` `ConvTranspose2d`).
  - `ARB-04`: `100%` `PixelLayerNorm2d` (`0` `BatchNorm2d`, `0` `InstanceNorm2d`) enabling
    exact zero-`SWA-BN` layer-selective `WiSE-FT` weight blending.
  - `AGENTS.md` §2.4: `BoundedBeerLambertHeteroscedasticHead` executes strictly in `FP32`
    with geodesic-bounded CTUMP `(v_H, v_E)` vectors (`tan(theta) <= 0.10`), intrinsic
    hemoglobin Soret/Q-band erythrocyte zero-Hematoxylin veto (`R_heme`), clean-glass /
    goblet-vacuole `tau_gate` lock, dark-fold stray-light OD ceiling `[1.860, 1.667, 1.860]`,
    and heteroscedastic `(log_var_h, log_var_e)` calibrated via detached `3x3` overlap
    `beta-NLL` (`beta = 0.5`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (
    DEFAULT_NESTED_DIMS,
    DryBridgeMRLStudent,
    GlobalResponseNorm2d,
    PixelLayerNorm2d,
    build_physical_unstained_tensor,
)

# Empirical MKTV8 CTUMP brightfield calibration constants (`AGENTS.md` §2.4 & `ARB-01`)
CTUMP_WB_I0: Tuple[float, float, float] = (0.968, 0.966, 0.972)
CTUMP_NATIVE_B0: Dict[str, Tuple[float, float, float]] = {
    "4X": (0.617, 0.629, 0.623),
    "10X": (0.706, 0.718, 0.706),
}
CTUMP_STAIN_VECTORS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "4X": {
        "v_h": (0.6872, 0.6128, 0.3902),
        "v_e": (0.1515, 0.9877, 0.0376),
    },
    "10X": {
        "v_h": (0.6545, 0.6515, 0.3837),
        "v_e": (0.2141, 0.9750, 0.0588),
    },
}
STRAY_LIGHT_OD_CEILING: Tuple[float, float, float] = (1.860, 1.667, 1.860)

__all__ = [
    "CTUMP_NATIVE_B0",
    "CTUMP_STAIN_VECTORS",
    "CTUMP_WB_I0",
    "STRAY_LIGHT_OD_CEILING",
    "AdaLNConvNeXtV2Block",
    "BilinearReflectUpsample",
    "BoundedBeerLambertHeteroscedasticHead",
    "DryBridgeLPFTGenNet",
    "DryBridgeLPFTGenerativeDecoder",
    "PixelLNResBlock",
    "apply_stray_light_od_ceiling_fp32",
    "extract_cgen_optical_sidechannel",
]


def _device_type(t: torch.Tensor) -> str:
    return t.device.type if t.device.type in ("cuda", "cpu") else "cpu"


def _normalize_mag(mag: str) -> str:
    return "4X" if "4" in str(mag).strip().upper() else "10X"


def _luminance(rgb_01: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]


def _replicate_avg_pool2d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        return x
    pad_l = (kernel_size - 1) // 2
    pad_r = kernel_size - 1 - pad_l
    return F.avg_pool2d(
        F.pad(x, (pad_l, pad_r, pad_l, pad_r), mode="replicate"),
        kernel_size=kernel_size,
        stride=1,
    )


def _morphological_open(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    pad = kernel_size // 2
    eroded = -F.max_pool2d(
        F.pad(-mask, (pad, pad, pad, pad), mode="replicate"),
        kernel_size=kernel_size,
        stride=1,
    )
    return F.max_pool2d(
        F.pad(eroded, (pad, pad, pad, pad), mode="replicate"),
        kernel_size=kernel_size,
        stride=1,
    )


def _binomial_3x3_smooth(x: torch.Tensor) -> torch.Tensor:
    c = x.shape[1]
    k1d = torch.tensor([0.25, 0.50, 0.25], device=x.device, dtype=x.dtype)
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).expand(c, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k2d, groups=c)


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(2.5 * float(sigma))))
    ksize = 2 * radius + 1
    coords = torch.arange(ksize, device=x.device, dtype=x.dtype) - float(radius)
    g1d = torch.exp(-(coords * coords) / (2.0 * float(sigma) * float(sigma)))
    g1d = g1d / g1d.sum().clamp_min(1e-8)
    c = x.shape[1]
    kh = g1d.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    kv = g1d.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kh, groups=c)
    return F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), kv, groups=c)


def apply_stray_light_od_ceiling_fp32(
    od_rgb: torch.Tensor,
    ceiling: Tuple[float, float, float] = STRAY_LIGHT_OD_CEILING,
    knee_ratio: float = 0.85,
) -> torch.Tensor:
    """Apply C1-smooth physical brightfield stray-light OD ceiling `[1.860, 1.667, 1.860]`."""
    with torch.amp.autocast(device_type=_device_type(od_rgb), enabled=False):
        od = F.relu(od_rgb.float())
        cap = torch.tensor(ceiling, device=od.device, dtype=torch.float32).view(1, 3, 1, 1)
        knee = cap * float(max(0.50, min(0.98, knee_ratio)))
        margin = (cap - knee).clamp_min(1e-4)
        excess = F.relu(od - knee)
        capped = knee + margin * torch.tanh(excess / margin)
        return torch.where(od <= knee, od, capped)


@torch.no_grad()
def extract_cgen_optical_sidechannel(
    x_01: torch.Tensor,
    mag: str = "10X",
) -> Dict[str, torch.Tensor]:
    """Deterministic `FP32` optical physics side-channel (`0` learnable params, zero `DoG`).

    Computes adaptive open-glass/tissue masks (`m_glass`, `m_tissue`), per-channel flat-field
    dry pseudo-OD (`od_unst`, `d_dry`), enclosed goblet-vacuole / open crypt lumen gate
    (`m_lumen_clean`), combined stain gate (`tau_gate`), and intrinsic hemoglobin Soret/Q-band
    erythrocyte veto (`delta_heme`, `r_heme`, `m_rbc`). Strictly never enters the decoder
    convolutional trunk as raw RGB (`LAW-03` / `CASE-045`).
    """
    if x_01.ndim != 4 or x_01.shape[1] != 3:
        raise ValueError(f"Expected (B, 3, H, W) input in [0, 1], got {tuple(x_01.shape)}")
    mag_key = _normalize_mag(mag)
    with torch.amp.autocast(device_type=_device_type(x_01), enabled=False):
        xf = x_01.detach().float().clamp(0.0, 1.0)
        bsz, _, h, w = xf.shape
        x_deg = _binomial_3x3_smooth(xf)

        # 1. Adaptive slide-glass vs tissue segmentation (handles neutral MKTV8 gray glass)
        lum = _luminance(x_deg)
        chroma = x_deg.max(dim=1, keepdim=True).values - x_deg.min(dim=1, keepdim=True).values
        lum_p3 = F.pad(lum, (1, 1, 1, 1), mode="replicate")
        lum_3x3 = F.avg_pool2d(lum_p3, kernel_size=3, stride=1)
        lum_max3 = F.max_pool2d(lum_p3, kernel_size=3, stride=1)
        lum_min3 = -F.max_pool2d(-lum_p3, kernel_size=3, stride=1)
        local_range3 = lum_max3 - lum_min3

        lum_m5 = _replicate_avg_pool2d(lum, kernel_size=5)
        lum_sq5 = _replicate_avg_pool2d(lum * lum, kernel_size=5)
        local_std5 = torch.sqrt((lum_sq5 - lum_m5 * lum_m5).clamp_min(0.0) + 1e-8)

        lum_m31 = _replicate_avg_pool2d(lum, kernel_size=31)
        lum_sq31 = _replicate_avg_pool2d(lum * lum, kernel_size=31)
        local_std31 = torch.sqrt((lum_sq31 - lum_m31 * lum_m31).clamp_min(0.0) + 1e-8)

        bright_glass = (lum_3x3 > 0.86) & (chroma < 0.075) & (local_range3 < 0.10)
        flat_vignetted_glass = (
            (lum_3x3 > 0.42)
            & (lum_m31 > 0.44)
            & (local_range3 < 0.065)
            & (local_std31 < 0.032)
            & (chroma < 0.075)
        )
        near_edge_glass = (
            (lum_3x3 > 0.56)
            & (lum_m5 > 0.55)
            & (local_range3 < 0.045)
            & (local_std5 < 0.020)
            & (chroma < 0.065)
        )
        raw_glass = (bright_glass | flat_vignetted_glass | near_edge_glass).float()
        opened_tis = _morphological_open(1.0 - raw_glass, kernel_size=5)
        clean_glass = (1.0 - opened_tis).clamp(0.0, 1.0)
        m_glass = F.avg_pool2d(
            clean_glass, kernel_size=5, stride=1, padding=2, count_include_pad=False
        ).clamp(0.0, 1.0)
        m_tissue = (1.0 - m_glass).clamp(0.0, 1.0)

        # 2. Per-channel 1/8 condenser envelope & flat-field monotonic dry pseudo-OD
        pad_h8 = (8 - (h % 8)) % 8
        pad_w8 = (8 - (w % 8)) % 8
        x_pad = F.pad(x_deg, (0, pad_w8, 0, pad_h8), mode="replicate") if (pad_h8 or pad_w8) else x_deg
        rgb_1_8 = F.avg_pool2d(x_pad, kernel_size=8, stride=8)
        bg_max_rgb = F.max_pool2d(F.pad(rgb_1_8, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)

        canon_glass = 0.62 if mag_key == "4X" else 0.72
        lum_1_8 = _luminance(rgb_1_8)
        q90_bg = torch.quantile(lum_1_8.flatten(1), 0.90, dim=1).view(bsz, 1, 1, 1)
        bg_floor = torch.where(
            q90_bg < 0.56,
            torch.full_like(q90_bg, canon_glass),
            torch.full_like(q90_bg, 0.52),
        )
        bg_env_1_8 = torch.maximum(_replicate_avg_pool2d(bg_max_rgb, kernel_size=7), bg_floor).clamp(0.50, 1.0)
        bg_env_rgb = F.interpolate(bg_env_1_8, size=(h, w), mode="bilinear", align_corners=False)

        t_ff = (x_deg / bg_env_rgb.clamp_min(0.45)).clamp(1e-3, 1.05)
        od_unst = -torch.log10(t_ff.clamp(0.04, 1.0))
        d_dry = 0.299 * od_unst[:, 0:1] + 0.587 * od_unst[:, 1:2] + 0.114 * od_unst[:, 2:3]
        lum_ff = _luminance(t_ff).clamp(0.0, 1.0)

        # 3. Enclosed intratissue goblet-vacuole & open crypt lumen gate (`m_lumen_clean`)
        mt_bin = (m_tissue > 0.50).float()
        mt_dil = F.max_pool2d(F.pad(mt_bin, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1)
        mt_closed = -F.max_pool2d(F.pad(-mt_dil, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1)
        mt_eroded_env = -F.max_pool2d(F.pad(-mt_closed, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
        ext_glass = ((m_glass > 0.25) & (mt_closed < 0.50)).float()
        mg_dil_excl = F.max_pool2d(F.pad(ext_glass, (6, 6, 6, 6), mode="replicate"), kernel_size=13, stride=1)
        interior_env = (mt_eroded_env * (1.0 - mg_dil_excl)).clamp(0.0, 1.0)

        lum_orig = _luminance(xf)
        mu_5 = _replicate_avg_pool2d(lum_orig, kernel_size=5)
        var_5 = (_replicate_avg_pool2d(lum_orig * lum_orig, kernel_size=5) - mu_5 * mu_5).clamp_min(0.0)
        mu_19 = _replicate_avg_pool2d(lum_ff, kernel_size=19)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=xf.device).view(1, 1, 3, 3)
        sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=xf.device).view(1, 1, 3, 3)
        lum_orig_p = F.pad(lum_orig, (1, 1, 1, 1), mode="replicate")
        grad_3 = torch.sqrt(
            F.conv2d(lum_orig_p, sx * 0.125).pow(2) + F.conv2d(lum_orig_p, sy * 0.125).pow(2) + 1e-8
        )

        bright_clear = (
            torch.sigmoid((lum_ff - 0.88) / 0.020)
            * torch.sigmoid((0.052 - d_dry) / 0.014)
            * torch.sigmoid((lum_orig - (0.55 if mag_key == "4X" else 0.61)) / 0.024)
        )
        smooth_cavity = (
            torch.sigmoid((0.00055 - var_5) / 0.00018)
            * torch.sigmoid((0.022 - grad_3) / 0.006)
        )
        local_goblet = (
            torch.sigmoid((lum_ff - mu_19 - 0.085) / 0.020)
            * torch.sigmoid((0.18 - chroma) / 0.035)
        )
        m_lumen_raw = interior_env * bright_clear * torch.maximum(smooth_cavity, local_goblet)
        m_lumen_clean = _gaussian_blur_2d(_morphological_open(m_lumen_raw, kernel_size=3), sigma=1.4).clamp(0.0, 1.0)

        mg_smooth = _gaussian_blur_2d(m_glass, sigma=1.0).clamp(0.0, 1.0)
        tau_gate = torch.clamp(1.0 - torch.maximum(mg_smooth, m_lumen_clean), 0.0, 1.0)

        # 4. Intrinsic hemoglobin Soret/Q-band erythrocyte veto (`R_heme`, Eq. 4.1)
        od_r, od_g, od_b = od_unst[:, 0:1], od_unst[:, 1:2], od_unst[:, 2:3]
        delta_heme = F.relu(od_g - od_r) + 0.5 * F.relu(od_b - od_r)
        r_heme = delta_heme / (od_r + 0.035)
        m_rbc = (
            m_tissue
            * (1.0 - m_glass)
            * torch.sigmoid((delta_heme - 0.080) / 0.020)
            * torch.sigmoid((r_heme - 1.05) / 0.25)
        ).clamp(0.0, 1.0)

        return {
            "m_glass": m_glass,
            "m_tissue": m_tissue,
            "m_lumen_clean": m_lumen_clean,
            "tau_gate": tau_gate,
            "od_unst": od_unst,
            "d_dry": d_dry,
            "delta_heme": delta_heme,
            "r_heme": r_heme,
            "m_rbc": m_rbc,
            "bg_env_rgb": bg_env_rgb,
        }


class BilinearReflectUpsample(nn.Module):
    """Anti-checkerboard `Bilinear x2 + ReflectionPad2d(1) + Conv3x3` (`ARB-02`, `0` ConvTranspose2d)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pad = nn.ReflectionPad2d(1)
        self.conv = nn.Conv2d(int(in_ch), int(out_ch), kernel_size=3, bias=False)
        self.norm = PixelLayerNorm2d(int(out_ch))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, target_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        if target_hw is not None:
            h_up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        else:
            h_up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.act(self.norm(self.conv(self.pad(h_up))))


class AdaLNConvNeXtV2Block(nn.Module):
    """`ConvNeXt-V2` residual block with `PixelLayerNorm2d`, `GlobalResponseNorm2d`, and `AdaLN-FiLM`."""

    def __init__(self, dim: int, cond_dim: int, expansion: int = 3) -> None:
        super().__init__()
        dim_i = int(dim)
        hidden = max(dim_i, dim_i * int(expansion))
        self.dwconv = nn.Conv2d(dim_i, dim_i, kernel_size=7, groups=dim_i, bias=True)
        self.norm = PixelLayerNorm2d(dim_i)
        self.ada_film = nn.Linear(int(cond_dim), 3 * dim_i)
        # Zero-init FiLM shift/scale/gate so blocks start as clean identity residuals
        nn.init.zeros_(self.ada_film.weight)
        nn.init.zeros_(self.ada_film.bias)
        self.pw1 = nn.Conv2d(dim_i, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm2d(hidden)
        self.pw2 = nn.Conv2d(hidden, dim_i, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = x
        pad_mode = "reflect" if (x.shape[-2] > 3 and x.shape[-1] > 3) else "replicate"
        h = self.dwconv(F.pad(x, (3, 3, 3, 3), mode=pad_mode))
        h = self.norm(h)
        film = self.ada_film(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta, alpha = film.chunk(3, dim=1)
        h = h * (1.0 + gamma.to(dtype=h.dtype)) + beta.to(dtype=h.dtype)
        h = self.pw1(h)
        h = self.act(h)
        h = self.grn(h)
        h = self.pw2(h)
        gate = (1.0 + alpha.to(dtype=h.dtype)).clamp(0.25, 2.0)
        return residual + gate * h


class PixelLNResBlock(nn.Module):
    """High-resolution `PixelLayerNorm2d` reflection-padded residual block (`0` BN, `0` skips)."""

    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        d = int(dim)
        self.norm1 = PixelLayerNorm2d(d)
        self.conv1 = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(d, d, kernel_size=3, bias=True))
        self.ada_film = nn.Linear(int(cond_dim), 2 * d)
        nn.init.zeros_(self.ada_film.weight)
        nn.init.zeros_(self.ada_film.bias)
        self.norm2 = PixelLayerNorm2d(d)
        self.conv2 = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(d, d, kernel_size=3, bias=True))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        gamma, beta = self.ada_film(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = h * (1.0 + gamma.to(dtype=h.dtype)) + beta.to(dtype=h.dtype)
        h = self.conv1(self.act(h))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class BoundedBeerLambertHeteroscedasticHead(nn.Module):
    """`FP32`-locked dual physical Beer-Lambert + heteroscedastic variance head (`ARB-01` & §2.4).

    Produces:
      - Illumination-independent chromophore concentrations `(c_h, c_e)` with clean-glass/goblet
        `tau_gate` lock and intrinsic `R_heme` erythrocyte zero-Hematoxylin veto.
      - Passive non-negative residual absorption `delta_res in [0, 0.15]^3` (`0%` cobalt leak).
      - Geodesic-bounded CTUMP `(v_H, v_E)` stain vectors (`tan(theta) <= 0.10`, `<= 5.71 deg`).
      - Dual-mode physical readout from the exact same `od_phys`:
          * `rgb_native_01` / `rgb_native_m11` using `native_lpf` `I_0` (or detached batch `I_0`
            from real H&E per `ARB-01` so `D` cannot shortcut on white-balance brightness).
          * `rgb_wb_01` / `rgb_wb_m11` using clinical white-balanced `CTUMP_WB_I0`.
      - Heteroscedastic `(log_var_h, log_var_e)` and `var_od = exp(log_var_od)` masked on clean
        exterior glass (`M_glass > 0.90`).
    """

    def __init__(
        self,
        in_ch: int,
        mag: str = "10X",
        eps_res: float = 0.15,
        c_max: float = 2.8,
        max_angle_tan: float = 0.10,
        i0_lpf_k: int = 15,
        rbc_h_veto: float = 0.92,
        rbc_e_boost: float = 0.55,
    ) -> None:
        super().__init__()
        self.mag = _normalize_mag(mag)
        self.eps_res = float(eps_res)
        self.c_max = float(c_max)
        self.max_angle_tan = float(max_angle_tan)
        self.rbc_h_veto = float(rbc_h_veto)
        self.rbc_e_boost = float(rbc_e_boost)

        vecs = CTUMP_STAIN_VECTORS[self.mag]
        b0 = CTUMP_NATIVE_B0[self.mag]
        self.register_buffer("v_h0", F.normalize(torch.tensor(vecs["v_h"], dtype=torch.float32), dim=0))
        self.register_buffer("v_e0", F.normalize(torch.tensor(vecs["v_e"], dtype=torch.float32), dim=0))
        self.register_buffer("b0_native", torch.tensor(b0, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("i0_wb", torch.tensor(CTUMP_WB_I0, dtype=torch.float32).view(1, 3, 1, 1))

        self.delta_vh = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.delta_ve = nn.Parameter(torch.zeros(3, dtype=torch.float32))

        rad = max(1, int(i0_lpf_k) // 2)
        ks = 2 * rad + 1
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (coords / max(1.0, rad / 2.0)) ** 2)
        g1 = g1 / g1.sum()
        self.register_buffer("lpf_kernel", (g1[:, None] * g1[None, :]).view(1, 1, ks, ks))
        self.lpf_pad = rad

        # 11 output channels: [u_H(1), u_E(1), u_res(3), u_i0(4), u_logvar_H(1), u_logvar_E(1)]
        self.head = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(int(in_ch), 11, kernel_size=3, bias=True),
        )
        nn.init.normal_(self.head[1].weight, 0.0, 0.01)
        nn.init.zeros_(self.head[1].bias)
        with torch.no_grad():
            # Start near pale physiological stain & conservative heteroscedastic variance (~0.05)
            self.head[1].bias[0] = -1.2
            self.head[1].bias[1] = -0.8
            self.head[1].bias[2:5].fill_(-2.2)
            self.head[1].bias[5:9].zero_()
            self.head[1].bias[9:11].fill_(-3.0)

    def stain_vectors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return unit-norm geodesic-bounded `(v_H, v_E)` vectors (`<= 5.71 deg` from CTUMP)."""
        vh = F.normalize(self.v_h0 + self.max_angle_tan * torch.tanh(self.delta_vh), dim=0, eps=1e-8)
        ve = F.normalize(self.v_e0 + self.max_angle_tan * torch.tanh(self.delta_ve), dim=0, eps=1e-8)
        return vh, ve

    def _smooth_native_i0(self, i0_raw: torch.Tensor) -> torch.Tensor:
        # 4 channels -> [scalar_gain(1), rgb_tint(3)] smoothly low-pass filtered around b0_native
        gain = 0.14 * torch.tanh(i0_raw[:, 0:1])
        tint = 0.04 * torch.tanh(i0_raw[:, 1:4])
        delta_i0 = gain + tint  # (B, 3, H, W)
        k = self.lpf_kernel.to(device=delta_i0.device, dtype=torch.float32).expand(3, 1, -1, -1)
        p = self.lpf_pad
        smooth_delta = F.conv2d(F.pad(delta_i0, (p, p, p, p), mode="reflect"), k, groups=3)
        b0 = self.b0_native.to(device=delta_i0.device, dtype=torch.float32)
        return (b0 + smooth_delta).clamp(0.55, 0.94)

    def forward(
        self,
        feat: torch.Tensor,
        *,
        tau_gate: torch.Tensor,
        m_glass: torch.Tensor,
        m_rbc: torch.Tensor,
        delta_heme: torch.Tensor,
        native_i0_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Beer-Lambert physical H&E renders & heteroscedastic OD variance strictly in FP32."""
        with torch.amp.autocast(device_type=_device_type(feat), enabled=False):
            raw = self.head(feat.float()).float()
            tau = tau_gate.detach().float().clamp(0.0, 1.0)
            mg = m_glass.detach().float().clamp(0.0, 1.0)
            rbc = m_rbc.detach().float().clamp(0.0, 1.0)
            d_heme = delta_heme.detach().float().clamp(0.0, 1.5)

            c_h_raw = F.softplus(raw[:, 0:1], beta=4.0).clamp(0.0, self.c_max)
            c_e_raw = F.softplus(raw[:, 1:2], beta=4.0).clamp(0.0, self.c_max)

            # Physical goblet/glass zero-OD lock + intrinsic hemoglobin RBC zero-Hematoxylin veto
            c_h = tau * (1.0 - self.rbc_h_veto * rbc) * c_h_raw
            rbc_e_add = self.rbc_e_boost * rbc * (2.0 * d_heme).clamp(0.30, 0.90)
            c_e = (tau * (c_e_raw + rbc_e_add)).clamp(0.0, self.c_max)
            delta_res = self.eps_res * tau * torch.sigmoid(raw[:, 2:5])

            vh, ve = self.stain_vectors()
            od_raw = (
                c_h * vh.view(1, 3, 1, 1)
                + c_e * ve.view(1, 3, 1, 1)
                + delta_res
            )
            od_phys = apply_stray_light_od_ceiling_fp32(od_raw)

            i0_learned = self._smooth_native_i0(raw[:, 5:9])
            if native_i0_override is not None:
                i0_nat = native_i0_override.detach().float().to(device=od_phys.device).clamp(0.55, 0.96)
                if i0_nat.ndim == 1:
                    i0_nat = i0_nat.view(1, 3, 1, 1)
                elif i0_nat.ndim == 2:
                    i0_nat = i0_nat.unsqueeze(-1).unsqueeze(-1)
            else:
                i0_nat = i0_learned
            i0_wb = self.i0_wb.to(device=od_phys.device, dtype=torch.float32)

            trans = torch.pow(10.0, -od_phys)
            rgb_native_01 = (i0_nat * trans).clamp(0.0, 1.0)
            rgb_wb_01 = (i0_wb * trans).clamp(0.0, 1.0)

            # Heteroscedastic OD log-variance (`log_var_h, log_var_e`), zeroed on clean exterior glass
            log_var_od = raw[:, 9:11].clamp(-7.0, 1.5)
            non_glass = (mg <= 0.90).float()
            var_od = torch.exp(log_var_od) * non_glass

            return {
                "c_h": c_h,
                "c_e": c_e,
                "conc_2ch": torch.cat([c_h, c_e], dim=1),
                "delta_res": delta_res,
                "od_phys": od_phys,
                "i0_native": i0_nat,
                "i0_learned": i0_learned,
                "rgb_native_01": rgb_native_01,
                "rgb_native_m11": rgb_native_01 * 2.0 - 1.0,
                "rgb_wb_01": rgb_wb_01,
                "rgb_wb_m11": rgb_wb_01 * 2.0 - 1.0,
                "log_var_od": log_var_od,
                "var_od": var_od,
                "var_od_total": var_od.sum(dim=1, keepdim=True),
            }


class DryBridgeLPFTGenerativeDecoder(nn.Module):
    """Multi-scale `PixelLayerNorm2d` + `AdaLN-FiLM` decoder (`s32 -> s16 -> s8 -> s4 -> s2 -> s1`).

    Strictly honors `LAW-03` (`CASE-045`): fuses only deep/mid `DryBridge-MRL` pyramid levels
    `(s32, s16, s8, s4)` and performs upsampling `s4 -> s2 -> s1` with **zero `1/2` and zero
    `1:1` raw encoder skip connections**, `0` `BatchNorm2d`, and `0` `ConvTranspose2d`.
    """

    _DECODER_PROFILES: Dict[str, Tuple[int, int, int, int, int, int]] = {
        # (c32, c16, c8, c4, c2, c1)
        "tiny": (96, 64, 48, 32, 24, 24),
        "small": (256, 192, 128, 96, 48, 32),
        "base": (384, 256, 192, 128, 64, 48),
    }

    def __init__(
        self,
        encoder_dims: Tuple[int, int, int, int] = (96, 192, 384, 768),
        embed_dim: int = 768,
        variant: str = "base",
        stoch_dim: int = 32,
        cond_dim: int = 256,
        mag: str = "10X",
    ) -> None:
        super().__init__()
        if variant not in self._DECODER_PROFILES:
            raise ValueError(f"Unsupported decoder variant {variant!r}")
        self.variant = str(variant)
        self.embed_dim = int(embed_dim)
        self.stoch_dim = int(stoch_dim)
        self.cond_dim = int(cond_dim) if variant != "tiny" else 96

        c32, c16, c8, c4, c2, c1 = self._DECODER_PROFILES[self.variant]
        e4, e8, e16, e32 = (int(d) for d in encoder_dims)
        self.repa_dims = {"d16": c16, "d8": c8}
        n_blocks = 1 if self.variant == "tiny" else 2

        self.cond_norm = nn.LayerNorm(self.embed_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(self.embed_dim + self.stoch_dim, self.cond_dim),
            nn.GELU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

        # Pyramid projections (strictly s32, s16, s8, s4 — ZERO s2/s1 encoder skips!)
        self.proj_s32 = nn.Sequential(PixelLayerNorm2d(e32), nn.Conv2d(e32, c32, kernel_size=1))
        self.proj_s16 = nn.Sequential(PixelLayerNorm2d(e16), nn.Conv2d(e16, c16, kernel_size=1))
        self.proj_s8 = nn.Sequential(PixelLayerNorm2d(e8), nn.Conv2d(e8, c8, kernel_size=1))
        self.proj_s4 = nn.Sequential(PixelLayerNorm2d(e4), nn.Conv2d(e4, c4, kernel_size=1))

        self.dec_32 = nn.ModuleList([AdaLNConvNeXtV2Block(c32, self.cond_dim) for _ in range(n_blocks)])
        self.up_32_to_16 = BilinearReflectUpsample(c32, c16)
        self.fuse_16 = nn.Sequential(PixelLayerNorm2d(2 * c16), nn.Conv2d(2 * c16, c16, kernel_size=1))
        self.dec_16 = nn.ModuleList([AdaLNConvNeXtV2Block(c16, self.cond_dim) for _ in range(n_blocks)])

        self.up_16_to_8 = BilinearReflectUpsample(c16, c8)
        self.fuse_8 = nn.Sequential(PixelLayerNorm2d(2 * c8), nn.Conv2d(2 * c8, c8, kernel_size=1))
        self.dec_8 = nn.ModuleList([AdaLNConvNeXtV2Block(c8, self.cond_dim) for _ in range(n_blocks)])

        self.up_8_to_4 = BilinearReflectUpsample(c8, c4)
        self.fuse_4 = nn.Sequential(PixelLayerNorm2d(2 * c4), nn.Conv2d(2 * c4, c4, kernel_size=1))
        self.dec_4 = nn.ModuleList([AdaLNConvNeXtV2Block(c4, self.cond_dim) for _ in range(n_blocks)])

        # Strictly skip-free high-res synthesis (`LAW-03` / `CASE-045`)
        self.up_4_to_2 = BilinearReflectUpsample(c4, c2)
        self.dec_2 = nn.ModuleList([PixelLNResBlock(c2, self.cond_dim) for _ in range(n_blocks)])

        self.up_2_to_1 = BilinearReflectUpsample(c2, c1)
        self.dec_1 = nn.ModuleList([PixelLNResBlock(c1, self.cond_dim) for _ in range(n_blocks)])

        self.head_bl_het = BoundedBeerLambertHeteroscedasticHead(in_ch=c1, mag=mag)

    @staticmethod
    def _apply_rae_noise(feat: torch.Tensor, sigma_dec: float) -> torch.Tensor:
        if sigma_dec <= 0.0:
            return feat
        with torch.no_grad():
            ch_std = feat.float().std(dim=(2, 3), keepdim=True).clamp_min(1e-3).to(dtype=feat.dtype)
        return feat + float(sigma_dec) * ch_std * torch.randn_like(feat)

    def forward(
        self,
        *,
        s4: torch.Tensor,
        s8: torch.Tensor,
        s16: torch.Tensor,
        s32: torch.Tensor,
        z_clean: torch.Tensor,
        optical_side: Mapping[str, torch.Tensor],
        target_hw: Tuple[int, int],
        z_stoch: Optional[torch.Tensor] = None,
        rae_noise_sigma: float = 0.0,
        native_i0_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = z_clean.shape[0]
        if z_stoch is None:
            z_st = torch.zeros((bsz, self.stoch_dim), device=z_clean.device, dtype=z_clean.dtype)
        else:
            z_st = z_stoch.to(device=z_clean.device, dtype=z_clean.dtype)

        cond_in = torch.cat([self.cond_norm(z_clean), z_st], dim=-1)
        cond = self.cond_mlp(cond_in)

        # RAE latent noise augmentation during training (`arXiv:2510.11690`)
        sig = float(rae_noise_sigma) if self.training else 0.0
        f32 = self._apply_rae_noise(s32, sig)
        f16 = self._apply_rae_noise(s16, sig)
        f8 = self._apply_rae_noise(s8, sig)
        f4 = self._apply_rae_noise(s4, sig)

        h32 = self.proj_s32(f32)
        for blk in self.dec_32:
            h32 = blk(h32, cond)

        h16 = self.fuse_16(torch.cat([self.up_32_to_16(h32, target_hw=f16.shape[-2:]), self.proj_s16(f16)], dim=1))
        for blk in self.dec_16:
            h16 = blk(h16, cond)
        tap_d16 = h16

        h8 = self.fuse_8(torch.cat([self.up_16_to_8(h16, target_hw=f8.shape[-2:]), self.proj_s8(f8)], dim=1))
        for blk in self.dec_8:
            h8 = blk(h8, cond)
        tap_d8 = h8

        h4 = self.fuse_4(torch.cat([self.up_8_to_4(h8, target_hw=f4.shape[-2:]), self.proj_s4(f4)], dim=1))
        for blk in self.dec_4:
            h4 = blk(h4, cond)

        h_out, w_out = int(target_hw[0]), int(target_hw[1])
        hw_2 = (max(1, (h_out + 1) // 2), max(1, (w_out + 1) // 2))
        h2 = self.up_4_to_2(h4, target_hw=hw_2)
        for blk in self.dec_2:
            h2 = blk(h2, cond)

        h1 = self.up_2_to_1(h2, target_hw=(h_out, w_out))
        for blk in self.dec_1:
            h1 = blk(h1, cond)

        head_out = self.head_bl_het(
            h1,
            tau_gate=optical_side["tau_gate"],
            m_glass=optical_side["m_glass"],
            m_rbc=optical_side["m_rbc"],
            delta_heme=optical_side["delta_heme"],
            native_i0_override=native_i0_override,
        )
        head_out["tap_d16"] = tap_d16
        head_out["tap_d8"] = tap_d8
        head_out["dec_s4"] = h4
        return head_out


class DryBridgeLPFTGenNet(nn.Module):
    """Unified Wave-5 Branch 3 (`Track C-Hybrid`) Foundation + Generative Beer-Lambert Network.

    Wraps the exact `DryBridgeMRLStudent` backbone (`strict=True` loadable from `step 12,000`
    `checkpoint_latest.pt`) with `DryBridgeLPFTGenerativeDecoder`, enforcing:
      - Zero `BatchNorm2d` / `InstanceNorm2d` / `ConvTranspose2d` anywhere in `encoder` or `decoder`.
      - Strict `LP-FT` freeze/unfreeze phase control (`set_training_phase(phase)`).
      - Dual readout mode (`i0_mode="clinical_wb"` vs `"raw_native"`) from the same physical OD.
      - Fast `K`-sample stochastic posterior draw (`sample_posterior`) fusing epistemic decoder
        dispersion with heteroscedastic `var_od`.
    """

    def __init__(
        self,
        *,
        teacher_dims: Optional[Mapping[str, int]] = None,
        nested_dims: Sequence[int] = DEFAULT_NESTED_DIMS,
        num_classes: int = 4,
        variant: str = "base",
        embed_dim: Optional[int] = None,
        delta_rank: int = 8,
        stoch_dim: int = 32,
        mag: str = "10X",
    ) -> None:
        super().__init__()
        self.variant = str(variant)
        self.mag = _normalize_mag(mag)
        eff_embed_dim = int(embed_dim) if embed_dim is not None else (256 if self.variant == "tiny" else 768)

        self.encoder = DryBridgeMRLStudent(
            teacher_dims=teacher_dims or {"kaiko_vitb8": 768, "ctranspath": 768},
            nested_dims=nested_dims,
            num_classes=num_classes,
            variant=self.variant,
            embed_dim=eff_embed_dim,
            delta_rank=delta_rank,
        )
        enc_dims, _ = DryBridgeMRLStudent._VARIANTS[self.variant]
        self.encoder_dims = enc_dims
        self.decoder = DryBridgeLPFTGenerativeDecoder(
            encoder_dims=enc_dims,
            embed_dim=self.encoder.embed_dim,
            variant=self.variant,
            stoch_dim=stoch_dim,
            mag=self.mag,
        )
        self.current_phase: str = "phase1_lp"

    def load_parent_encoder_checkpoint(
        self,
        ckpt_path: str,
        *,
        map_location: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Load completed `DryBridgeMRLStudent` weights strictly (`strict=True`, `weights_only=True`)."""
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        if "student_state_dict" in ckpt:
            sd = ckpt["student_state_dict"]
        elif "encoder_state_dict" in ckpt:
            sd = ckpt["encoder_state_dict"]
        else:
            sd = ckpt
        self.encoder.load_state_dict(sd, strict=True)
        return {
            "step": int(ckpt.get("step", 0)) if isinstance(ckpt, Mapping) else 0,
            "num_keys": len(sd),
            "delta_basis_active": bool(self.encoder.delta_basis_active.item()),
        }

    def set_training_phase(self, phase: str) -> Dict[str, int]:
        """Configure exact `LP-FT` freeze/unfreeze policy across Phases 0, 1 (`LP`), and 2 (`FT`).

        - `phase0_burnin`: `encoder` and `decoder` both `100%` frozen (only `D` / `F_m` train).
        - `phase1_lp`: `encoder` `100%` frozen; `decoder` `100%` trainable.
        - `phase2_ft`: `encoder.stages.0..1`, `encoder.downsamples.0`, `encoder.mrl_heads`,
          `encoder.califuse_classifiers`, `encoder.morph_decoder`, `encoder.stem.{fuse_s2,to_s4}`
          remain `100%` frozen; ONLY `encoder.stem.freq_gate`, `encoder.downsamples.1..2`,
          `encoder.stages.2..3`, `encoder.head_norm`, `encoder.shared_proj`, and `decoder` train.
        """
        norm_p = str(phase).strip().lower()
        if norm_p not in ("phase0_burnin", "phase1_lp", "phase2_ft"):
            raise ValueError(f"Unsupported LP-FT phase {phase!r}")
        self.current_phase = norm_p

        if norm_p == "phase0_burnin":
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            for p in self.decoder.parameters():
                p.requires_grad_(False)
        elif norm_p == "phase1_lp":
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            for p in self.decoder.parameters():
                p.requires_grad_(True)
        else:
            # Phase 2 (`FT`): strictly preserve stages.0..1, mrl_heads, stem.fuse_s2/to_s4
            unfreeze_prefixes = (
                "stem.freq_gate.",
                "downsamples.1.",
                "downsamples.2.",
                "stages.2.",
                "stages.3.",
                "head_norm.",
                "shared_proj.",
            )
            for name, p in self.encoder.named_parameters():
                p.requires_grad_(name.startswith(unfreeze_prefixes))
            for p in self.decoder.parameters():
                p.requires_grad_(True)

        enc_trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        dec_trainable = sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
        return {
            "encoder_trainable_params": int(enc_trainable),
            "decoder_trainable_params": int(dec_trainable),
        }

    def phase2_parameter_groups(
        self,
        *,
        lr_decoder: float = 1.0e-4,
        lr_freq_gate: float = 5.0e-5,
        lr_encoder_deep: float = 1.0e-5,
        weight_decay: float = 1.0e-4,
    ) -> List[Dict[str, Any]]:
        """Build `LP-FT` parameter groups excluding 1D norms/biases from AdamW weight decay."""
        groups: List[Dict[str, Any]] = []

        def _split_decay(named_params: Sequence[Tuple[str, nn.Parameter]], lr: float, tag: str) -> None:
            dec, no_dec = [], []
            for n, p in named_params:
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or n.endswith(".bias") or "norm" in n.lower():
                    no_dec.append(p)
                else:
                    dec.append(p)
            if dec:
                groups.append({"params": dec, "lr": float(lr), "weight_decay": float(weight_decay), "name": f"{tag}_decay"})
            if no_dec:
                groups.append({"params": no_dec, "lr": float(lr), "weight_decay": 0.0, "name": f"{tag}_nodecay"})

        fg_params = [(n, p) for n, p in self.encoder.named_parameters() if p.requires_grad and n.startswith("stem.freq_gate.")]
        deep_params = [(n, p) for n, p in self.encoder.named_parameters() if p.requires_grad and not n.startswith("stem.freq_gate.")]
        dec_params = [(n, p) for n, p in self.decoder.named_parameters() if p.requires_grad]

        _split_decay(dec_params, lr_decoder, "decoder")
        _split_decay(fg_params, lr_freq_gate, "freq_gate")
        _split_decay(deep_params, lr_encoder_deep, "encoder_deep")
        return groups

    def extract_encoder_pyramid(self, srgb_01: torch.Tensor) -> Dict[str, Any]:
        """Extract all four `DryBridge-MRL` pyramid scales `(s4, s8, s16, s32)` + `z_shared`."""
        u_phys, m_tis_enc, delta_heme_enc, l_bg = build_physical_unstained_tensor(srgb_01)
        x = u_phys.to(dtype=srgb_01.dtype)
        s4_in, freq_gate = self.encoder.stem(x)

        s4 = self.encoder.stages[0](s4_in)
        s8 = self.encoder.stages[1](self.encoder.downsamples[0](s4))
        s16 = self.encoder.stages[2](self.encoder.downsamples[1](s8))
        s32 = self.encoder.stages[3](self.encoder.downsamples[2](s16))

        m32 = F.adaptive_avg_pool2d(m_tis_enc.float(), s32.shape[-2:])
        weights = m32 + 0.05
        pooled = (s32.float() * weights).sum(dim=(2, 3)) / weights.sum(dim=(2, 3)).clamp_min(1e-5)
        z_raw = self.encoder.shared_proj(self.encoder.head_norm(pooled.to(s32.dtype)))
        z_shared = self.encoder.apply_delta_debiasing(z_raw)

        teacher_embeddings: Dict[str, torch.Tensor] = {}
        teacher_nested: Dict[str, Dict[int, torch.Tensor]] = {}
        teacher_logits: Dict[str, torch.Tensor] = {}
        for t_key, head in self.encoder.mrl_heads.items():
            proj = head(z_shared)
            teacher_embeddings[t_key] = proj
            teacher_nested[t_key] = head.nested_unit_slices(proj)
            teacher_logits[t_key] = self.encoder.califuse_classifiers[t_key](proj)

        return {
            "s4": s4,
            "s8": s8,
            "s16": s16,
            "s32": s32,
            "freq_gate": freq_gate,
            "z_raw": z_raw,
            "z_shared": z_shared,
            "teacher_embeddings": teacher_embeddings,
            "teacher_nested": teacher_nested,
            "teacher_logits": teacher_logits,
            "tissue_mask_enc": m_tis_enc,
            "delta_heme_enc": delta_heme_enc,
            "bg_illum": l_bg,
        }

    def forward(
        self,
        x_unst: torch.Tensor,
        *,
        input_range: str = "01",
        i0_mode: str = "raw_native",
        native_i0_override: Optional[torch.Tensor] = None,
        z_stoch: Optional[torch.Tensor] = None,
        rae_noise_sigma: float = 0.0,
    ) -> Dict[str, Any]:
        """Run end-to-end foundation encoding + generative Beer-Lambert heteroscedastic decoding.

        Args:
            x_unst: `(B, 3, H, W)` unstained brightfield image in `[0, 1]` (`input_range="01"`)
                or `[-1, 1]` (`input_range="m11"`).
            i0_mode: `"raw_native"` (matches raw CTUMP slide gray glass for `D`/`SWD`) or
                `"clinical_wb"` (white-balanced display readout from the exact same `od_phys`).
            native_i0_override: Optional detached `(B, 3, 1, 1)` real H&E batch `I_0` (`ARB-01`).
            z_stoch: Optional `(B, stoch_dim)` latent noise for stochastic posterior sampling.
            rae_noise_sigma: Training-only `RAE` latent noise std (`0.0` at inference).
        """
        if x_unst.ndim != 4 or x_unst.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) unstained tensor, got {tuple(x_unst.shape)}")
        if input_range == "m11":
            x_01 = ((x_unst.float() + 1.0) * 0.5).clamp(0.0, 1.0).to(dtype=x_unst.dtype)
        elif input_range == "01":
            x_01 = x_unst.clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unsupported input_range {input_range!r}; choose '01' or 'm11'")

        optical = extract_cgen_optical_sidechannel(x_01, mag=self.mag)

        # In Phase 0 / Phase 1 (encoder 100% frozen), run encoder under no_grad for VRAM & speed
        enc_has_grad = any(p.requires_grad for p in self.encoder.parameters())
        if enc_has_grad and torch.is_grad_enabled():
            enc = self.extract_encoder_pyramid(x_01)
        else:
            with torch.no_grad():
                enc = self.extract_encoder_pyramid(x_01)

        dec = self.decoder(
            s4=enc["s4"],
            s8=enc["s8"],
            s16=enc["s16"],
            s32=enc["s32"],
            z_clean=enc["z_shared"],
            optical_side=optical,
            target_hw=(int(x_01.shape[-2]), int(x_01.shape[-1])),
            z_stoch=z_stoch,
            rae_noise_sigma=rae_noise_sigma,
            native_i0_override=native_i0_override,
        )

        if i0_mode == "clinical_wb":
            fake_he_01 = dec["rgb_wb_01"]
            fake_he_m11 = dec["rgb_wb_m11"]
        elif i0_mode == "raw_native":
            fake_he_01 = dec["rgb_native_01"]
            fake_he_m11 = dec["rgb_native_m11"]
        else:
            raise ValueError(f"Unsupported i0_mode {i0_mode!r}; choose 'raw_native' or 'clinical_wb'")

        return {
            **enc,
            **dec,
            "fake_he_01": fake_he_01,
            "fake_he_m11": fake_he_m11,
            "m_glass": optical["m_glass"],
            "m_tissue": optical["m_tissue"],
            "m_lumen_clean": optical["m_lumen_clean"],
            "tau_gate": optical["tau_gate"],
            "d_dry": optical["d_dry"],
            "delta_heme": optical["delta_heme"],
            "r_heme": optical["r_heme"],
            "m_rbc": optical["m_rbc"],
        }

    @torch.no_grad()
    def sample_posterior(
        self,
        x_unst: torch.Tensor,
        *,
        num_samples: int = 4,
        input_range: str = "01",
        i0_mode: str = "clinical_wb",
        stoch_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Run `K` stochastic posterior draws fusing MC OD dispersion with heteroscedastic `var_od`."""
        was_training = self.training
        self.eval()
        try:
            k = max(2, int(num_samples))
            x_01 = (
                ((x_unst.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                if input_range == "m11"
                else x_unst.float().clamp(0.0, 1.0)
            )
            optical = extract_cgen_optical_sidechannel(x_01, mag=self.mag)
            enc = self.extract_encoder_pyramid(x_01)

            rgb_draws: List[torch.Tensor] = []
            conc_draws: List[torch.Tensor] = []
            var_draws: List[torch.Tensor] = []
            bsz = x_01.shape[0]
            hw = (int(x_01.shape[-2]), int(x_01.shape[-1]))
            for _ in range(k):
                z_st = torch.randn((bsz, self.decoder.stoch_dim), device=x_01.device, dtype=enc["z_shared"].dtype) * float(stoch_scale)
                dec = self.decoder(
                    s4=enc["s4"],
                    s8=enc["s8"],
                    s16=enc["s16"],
                    s32=enc["s32"],
                    z_clean=enc["z_shared"],
                    optical_side=optical,
                    target_hw=hw,
                    z_stoch=z_st,
                    rae_noise_sigma=0.0,
                )
                rgb_draws.append(dec["rgb_wb_01"] if i0_mode == "clinical_wb" else dec["rgb_native_01"])
                conc_draws.append(dec["conc_2ch"])
                var_draws.append(dec["var_od"])

            rgb_stack = torch.stack(rgb_draws, dim=0)  # (K, B, 3, H, W)
            conc_stack = torch.stack(conc_draws, dim=0)  # (K, B, 2, H, W)
            mc_var_od = conc_stack.var(dim=0, unbiased=False)  # (B, 2, H, W)
            het_var_od = torch.stack(var_draws, dim=0).mean(dim=0)  # (B, 2, H, W)
            total_var_od = (mc_var_od + het_var_od) * (optical["m_glass"] <= 0.90).float()

            return {
                "mean_he_01": rgb_stack.mean(dim=0),
                "samples_he_01": rgb_stack,
                "mean_conc_2ch": conc_stack.mean(dim=0),
                "mc_var_od": mc_var_od,
                "het_var_od": het_var_od,
                "total_var_od": total_var_od,
                "total_var_map": total_var_od.sum(dim=1, keepdim=True),
                "z_shared": enc["z_shared"],
                "m_tissue": optical["m_tissue"],
                "m_glass": optical["m_glass"],
            }
        finally:
            self.train(was_training)
