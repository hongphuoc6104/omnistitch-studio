"""Track A Models: Overlap-Equivariant Stochastic Flow Bridge & Shortcut Hallucination Sampler.

Implements `OverlapStochasticBridgeNet` operating strictly in 2-channel `(C_H, C_E)` FP32
Beer-Lambert optical density space (`AGENTS.md` Invariant #4):
- Zero `1:1` and zero `1/2` raw encoder skips (`CASE-045` dry Mie-scattering grit barrier).
- Channel-only `PixelLayerNorm2d` everywhere (`0` `BatchNorm2d`, `0` `InstanceNorm2d`), so tile
  glass-to-tissue ratio never shifts stain hue (`BIGR -> 1.0`).
- Anti-aliased `[1, 2, 1]` binomial downsampling (`BlurDownsample2d`) and `[1, 3, 3, 1]`
  binomial upsampling (`BlurUpsample2d`) with zero `ConvTranspose2d` layers.
- Joint `(t, d)` sinusoidal AdaLN-Zero conditioning for Unbalanced OT Conditional Flow Matching
  and Frans et al. (ICLR 2025) Shortcut self-consistency.
- Explicit spatially calibrated Gaussian latent + Brownian bridge diffusion injection enabling
  fast `K=4..8` posterior H&E sampling in 1-to-2 NFE steps per sample, directly outputting
  `(mean_he_rgb, od_epistemic_variance_map, hallucination_risk_score)`.
- Clean-glass `CTUMP_SLIDE_I0` zero-OD lock + physical dark-fold stray-light OD ceiling
  `[1.860, 1.667, 1.860]` (`gamma_sl = [0.014, 0.022, 0.014]`).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Empirical MKTV8 brightfield calibration constants (CTUMP GI cohort)
CTUMP_SLIDE_I0: Tuple[float, float, float] = (0.968, 0.966, 0.972)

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

# Physical brightfield stray-light floor gamma_c and exact OD ceiling -log10(gamma_c / (1 + gamma_c))
STRAY_LIGHT_GAMMA: Tuple[float, float, float] = (0.014, 0.022, 0.014)
STRAY_LIGHT_OD_CEILING: Tuple[float, float, float] = (1.860, 1.667, 1.860)

__all__ = [
    "CTUMP_SLIDE_I0",
    "CTUMP_STAIN_VECTORS",
    "STRAY_LIGHT_GAMMA",
    "STRAY_LIGHT_OD_CEILING",
    "normalize_mag",
    "compute_adaptive_tissue_glass_masks",
    "white_balance_he_and_chromatic_mask",
    "deconvolve_ctump_od",
    "apply_stray_light_od_ceiling",
    "apply_nuclear_cytoplasmic_steric_exclusion",
    "compute_2d_hessian_eigenvalues",
    "compute_heme_qband_gate",
    "project_latent_to_2ch",
    "extract_physical_gland_conditioning",
    "PixelLayerNorm2d",
    "SymBlurDownsample2d",
    "BlurDownsample2d",
    "BlurUpsample2d",
    "SinusoidalTimeShortcutEmbed",
    "ConvNeXtAdaLNBlock",
    "ConvNeXtContextBlock",
    "PhysicalODContextEncoder",
    "CalibratedBeerLambertHead",
    "OverlapStochasticBridgeNet",
    "ExponentialMovingAverage",
    "compute_domain_shared_od_tensor",
]


def normalize_mag(mag: str) -> str:
    """Canonicalize magnification tag to `'4X'` or `'10X'`."""
    clean = str(mag).strip().upper()
    return "4X" if "4" in clean else "10X"


def _device_type(t: torch.Tensor) -> str:
    return t.device.type if t.device.type in ("cuda", "cpu") else "cpu"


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
    eroded = -F.max_pool2d(F.pad(-mask, (pad, pad, pad, pad), mode="replicate"), kernel_size=kernel_size, stride=1)
    opened = F.max_pool2d(F.pad(eroded, (pad, pad, pad, pad), mode="replicate"), kernel_size=kernel_size, stride=1)
    return opened


def _binomial_3x3_smooth(x: torch.Tensor) -> torch.Tensor:
    """Replicate-padded `[1, 2, 1] x [1, 2, 1] / 16` filter (exact zero at Nyquist checkerboard)."""
    c = x.shape[1]
    k1d = torch.tensor([0.25, 0.50, 0.25], device=x.device, dtype=x.dtype)
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).expand(c, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k2d, groups=c)


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(2.5 * sigma)))
    ksize = 2 * radius + 1
    coords = torch.arange(ksize, device=x.device, dtype=x.dtype) - float(radius)
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum().clamp(min=1e-8)
    c = x.shape[1]
    kh = g1d.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    kv = g1d.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kh, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), kv, groups=c)
    return out


def compute_adaptive_tissue_glass_masks(
    img_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Segment slide glass vs tissue on `[0, 1]` RGB using multi-scale local contrast in FP32.

    Handles bright clean glass, gray neutral MKTV8 glass (`157-191/255`), and vignetted corners
    with border-safe `count_include_pad=False`.
    """
    was_3d = img_01.ndim == 3
    x = img_01.unsqueeze(0) if was_3d else img_01
    with torch.amp.autocast(device_type=_device_type(x), enabled=False):
        xf = x.float().clamp(0.0, 1.0)
        lum = _luminance(xf)
        chroma = xf.max(dim=1, keepdim=True).values - xf.min(dim=1, keepdim=True).values

        lum_pad3 = F.pad(lum, (1, 1, 1, 1), mode="replicate")
        lum_3x3 = F.avg_pool2d(lum_pad3, kernel_size=3, stride=1)
        lum_max3 = F.max_pool2d(lum_pad3, kernel_size=3, stride=1)
        lum_min3 = -F.max_pool2d(F.pad(-lum, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        local_range3 = lum_max3 - lum_min3

        lum_mean5 = _replicate_avg_pool2d(lum, kernel_size=5)
        lum_sq5 = _replicate_avg_pool2d(lum * lum, kernel_size=5)
        local_std5 = torch.sqrt((lum_sq5 - lum_mean5 * lum_mean5).clamp(min=0.0) + 1e-8)

        lum_mean31 = _replicate_avg_pool2d(lum, kernel_size=31)
        lum_sq31 = _replicate_avg_pool2d(lum * lum, kernel_size=31)
        local_std31 = torch.sqrt((lum_sq31 - lum_mean31 * lum_mean31).clamp(min=0.0) + 1e-8)

        bright_glass = (lum_3x3 > 0.86) & (chroma < 0.075) & (local_range3 < 0.10)
        flat_vignetted_glass = (
            (lum_3x3 > 0.42)
            & (lum_mean31 > 0.44)
            & (local_range3 < 0.065)
            & (local_std31 < 0.032)
            & (chroma < 0.075)
        )
        # Edge-adjacent open slide glass via 5x5 local std (eliminates 15-px skirt outside tissue borders)
        near_edge_glass = (
            (lum_3x3 > 0.56)
            & (lum_mean5 > 0.55)
            & (local_range3 < 0.045)
            & (local_std5 < 0.020)
            & (chroma < 0.065)
        )
        raw_glass = (bright_glass | flat_vignetted_glass | near_edge_glass).float()
        opened_tissue = _morphological_open(1.0 - raw_glass, kernel_size=5)
        clean_glass = (1.0 - opened_tissue).clamp(0.0, 1.0)

        m_glass = F.avg_pool2d(
            clean_glass, kernel_size=5, stride=1, padding=2, count_include_pad=False
        ).clamp(0.0, 1.0)
        m_tissue = (1.0 - m_glass).clamp(0.0, 1.0)

    if was_3d:
        return m_glass.squeeze(0), m_tissue.squeeze(0)
    return m_glass, m_tissue


def white_balance_he_and_chromatic_mask(
    he_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """White-balance H&E background toward `CTUMP_SLIDE_I0` and extract chromatic tissue mask."""
    was_3d = he_01.ndim == 3
    x = he_01.unsqueeze(0) if was_3d else he_01
    with torch.amp.autocast(device_type=_device_type(x), enabled=False):
        xf = x.float().clamp(0.0, 1.0)
        bsz, _, h, w = xf.shape
        i0 = torch.tensor(CTUMP_SLIDE_I0, device=xf.device, dtype=torch.float32)

        stride = max(1, int(math.sqrt(max(1, h * w) / 65536.0)))
        x_sub = xf[:, :, ::stride, ::stride]
        lum_sub = _luminance(x_sub).reshape(bsz, -1)
        rgb_sub = x_sub.reshape(bsz, 3, -1)

        q90 = torch.quantile(lum_sub, 0.90, dim=1, keepdim=True)
        q98 = torch.quantile(lum_sub, 0.98, dim=1, keepdim=True)

        wb_list: List[torch.Tensor] = []
        for b in range(bsz):
            sel = (lum_sub[b] >= q90[b] - 1e-5) & (lum_sub[b] <= q98[b] + 1e-5)
            bg_rgb = rgb_sub[b][:, sel].mean(dim=1) if bool(sel.any()) else torch.quantile(rgb_sub[b], 0.95, dim=1)
            bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
            if bg_lum < 0.65:
                scale = torch.ones((3, 1, 1), device=xf.device, dtype=torch.float32)
            else:
                scale = (i0 / bg_rgb.clamp(min=0.50)).clamp(0.80, 1.50).view(3, 1, 1)
            wb_list.append((xf[b] * scale).clamp(0.0, 1.0))
        he_wb = torch.stack(wb_list, dim=0)

        r_ch, g_ch, b_ch = he_wb[:, 0:1], he_wb[:, 1:2], he_wb[:, 2:3]
        lum = _luminance(he_wb)
        _, m_non_glass = compute_adaptive_tissue_glass_masks(he_wb)
        rb_excess = torch.maximum(r_ch, b_ch) - g_ch
        od_total = -torch.log10((he_wb / i0.view(1, 3, 1, 1)).clamp(min=1e-4, max=1.0)).sum(dim=1, keepdim=True)

        chromatic = rb_excess > 0.05
        dense_od = (lum < 0.80) & (od_total > 0.15)
        raw_he_tissue = ((chromatic | dense_od) & (m_non_glass > 0.35)).float()
        opened = _morphological_open(raw_he_tissue, kernel_size=3)
        m_he_tissue = F.avg_pool2d(
            opened, kernel_size=5, stride=1, padding=2, count_include_pad=False
        ).clamp(0.0, 1.0)
        valid_he = (chromatic & (m_non_glass > 0.35)).float().mean(dim=(1, 2, 3)) >= 0.08

    if was_3d:
        return he_wb.squeeze(0), m_he_tissue.squeeze(0), valid_he.squeeze(0)
    return he_wb, m_he_tissue, valid_he


def deconvolve_ctump_od(
    rgb_01: torch.Tensor,
    mag: str = "10X",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deconvolve `[0, 1]` RGB H&E into exact KKT NNLS `(c_h, c_e)` `(B, 1, H, W)` in FP32.

    White-balances bright neutral slide glass toward `CTUMP_SLIDE_I0` without mutating pure tissue
    patches, computes base-10 OD `-log10(clamp(rgb_wb / I_0, 1e-4, 1.0))`, and solves exact
    closed-form 2-variable non-negative least squares onto CTUMP `(v_h, v_e)`.
    """
    was_3d = rgb_01.ndim == 3
    x_in = rgb_01.unsqueeze(0) if was_3d else rgb_01
    mag_key = normalize_mag(mag)

    with torch.amp.autocast(device_type=_device_type(x_in), enabled=False):
        x = x_in.float().clamp(1e-4, 1.0)
        bsz = x.shape[0]
        i0 = torch.tensor(CTUMP_SLIDE_I0, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)

        with torch.no_grad():
            lum = _luminance(x)
            chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
            lum_p = F.pad(lum, (1, 1, 1, 1), mode="replicate")
            l_range = F.max_pool2d(lum_p, 3, stride=1) + F.max_pool2d(-lum_p, 3, stride=1)
            # MKTV8 brightfield slide glass is neutral gray (~150-200/255 = 0.59-0.78),
            # strictly low-chroma & flat; use 0.56 so real 10X H&E glass white-balances properly
            # while stained tissue (chroma > 0.06) is never touched.
            lum_thr = 0.56
            glass_cand = (lum > lum_thr) & (chroma < 0.060) & (l_range < 0.065)

            scales: List[torch.Tensor] = []
            for b in range(bsz):
                sel = glass_cand[b, 0]
                if int(sel.sum().item()) >= 128:
                    px = x[b][:, sel]
                    if px.shape[1] > 16384:
                        px = px[:, :: max(1, px.shape[1] // 16384)]
                    bg_rgb = torch.quantile(px, 0.85, dim=1).view(3, 1, 1)
                    sc = (i0[0] / bg_rgb.clamp(min=0.50)).clamp(0.85, 1.65)
                    if float((sc - 1.0).abs().max().item()) < 0.015:
                        sc = torch.ones((3, 1, 1), device=x.device, dtype=torch.float32)
                else:
                    # Pure-tissue MKTV8 crop fallback: only white-balance if top-4% brightest
                    # pixels are genuinely neutral gray (chroma < 0.10) in MKTV8 glass range,
                    # leaving synthetic/calibrated chromatic tissue patches untouched.
                    lum_flat = lum[b, 0].reshape(-1)
                    if lum_flat.numel() > 16384:
                        st_s = max(1, lum_flat.numel() // 16384)
                        lum_sub = lum_flat[::st_s]
                        ch_sub = chroma[b, 0].reshape(-1)[::st_s]
                        rgb_sub = x[b].reshape(3, -1)[:, ::st_s]
                    else:
                        lum_sub = lum_flat
                        ch_sub = chroma[b, 0].reshape(-1)
                        rgb_sub = x[b].reshape(3, -1)
                    q96 = torch.quantile(lum_sub, 0.96)
                    hi_sel = (lum_sub >= q96 - 1e-4) & (ch_sub < 0.10) & (lum_sub >= 0.52) & (lum_sub <= 0.86)
                    if int(hi_sel.sum().item()) >= 32:
                        bg_rgb = rgb_sub[:, hi_sel].median(dim=1).values.view(3, 1, 1)
                        sc = (i0[0] / bg_rgb.clamp(min=0.50)).clamp(1.0, 1.50)
                        if float((sc - 1.0).abs().max().item()) < 0.02:
                            sc = torch.ones((3, 1, 1), device=x.device, dtype=torch.float32)
                    else:
                        sc = torch.ones((3, 1, 1), device=x.device, dtype=torch.float32)
                scales.append(sc)
            wb_scale = torch.stack(scales, dim=0)

        x_wb = (x * wb_scale).clamp(1e-4, 1.0)
        ratio = (x_wb / i0).clamp(1e-4, 1.0)
        # Apply C1-smooth physical stray-light OD ceiling [1.860, 1.667, 1.860]: exact identity
        # on normal tissue (<= 0.85 * ceiling) while preventing clipped G=0 sensor pixels from
        # exploding C_E to 4.08!
        od = apply_stray_light_od_ceiling((-torch.log10(ratio)).clamp(min=0.0))

        vec_cfg = CTUMP_STAIN_VECTORS[mag_key]
        vh = torch.tensor(vec_cfg["v_h"], device=x.device, dtype=torch.float32)
        ve = torch.tensor(vec_cfg["v_e"], device=x.device, dtype=torch.float32)
        vh = vh / vh.norm().clamp(min=1e-8)
        ve = ve / ve.norm().clamp(min=1e-8)

        g00 = (vh * vh).sum()
        g11 = (ve * ve).sum()
        g01 = (vh * ve).sum()
        det = (g00 * g11 - g01 * g01).clamp(min=1e-6)

        bh = (od * vh.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        be = (od * ve.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)

        ch_ls = (g11 * bh - g01 * be) / det
        ce_ls = (g00 * be - g01 * bh) / det
        both_nonneg = (ch_ls >= 0.0) & (ce_ls >= 0.0)

        ch_only = (bh / g00.clamp(min=1e-8)).clamp(min=0.0)
        ce_only = (be / g11.clamp(min=1e-8)).clamp(min=0.0)
        err_h = ((ch_only * vh.view(1, 3, 1, 1) - od) ** 2).sum(dim=1, keepdim=True)
        err_e = ((ce_only * ve.view(1, 3, 1, 1) - od) ** 2).sum(dim=1, keepdim=True)
        pick_h = err_h <= err_e

        ch_bnd = torch.where(pick_h, ch_only, torch.zeros_like(ch_only))
        ce_bnd = torch.where(pick_h, torch.zeros_like(ce_only), ce_only)

        c_h = torch.where(both_nonneg, ch_ls.clamp(min=0.0), ch_bnd)
        c_e = torch.where(both_nonneg, ce_ls.clamp(min=0.0), ce_bnd)

    if was_3d:
        return c_h.squeeze(0), c_e.squeeze(0)
    return c_h, c_e


def apply_stray_light_od_ceiling(
    od_rgb: torch.Tensor,
    ceiling: Tuple[float, float, float] = STRAY_LIGHT_OD_CEILING,
    knee_ratio: float = 0.85,
) -> torch.Tensor:
    """Apply C1-smooth physical dark-fold stray-light OD ceiling `[1.860, 1.667, 1.860]` in FP32.

    Exact identity for normal tissue `od <= knee_ratio * ceiling` (`<= 1.42 G / 1.58 R,B`), and
    smoothly saturates strictly below `[1.860, 1.667, 1.860]` so thick folded tissue never
    collapses into unphysical OD > 2.5 black/magenta holes.
    """
    with torch.amp.autocast(device_type=_device_type(od_rgb), enabled=False):
        od = F.relu(od_rgb.float())
        cap = torch.tensor(ceiling, device=od.device, dtype=torch.float32).view(1, 3, 1, 1)
        knee = cap * float(max(0.5, min(0.98, knee_ratio)))
        margin = (cap - knee).clamp(min=1e-4)
        excess = F.relu(od - knee)
        capped = knee + margin * torch.tanh(excess / margin)
        return torch.where(od <= knee, od, capped)


def apply_nuclear_cytoplasmic_steric_exclusion(
    conc_2ch: torch.Tensor,
    beta_excl: float = 0.35,
) -> torch.Tensor:
    """FP32 chromophore bounding & pale-stroma de-hazing preserving CTUMP H&E stroma/nuclei RGB.

    In CTUMP 10X `(v_h, v_e)` OD space, translucent rose-pink stroma has `(C_H ~ 0.06, C_E ~ 0.17)`
    (`RGB ~ [203, 150, 224]`) whereas deep dark plum nuclei have co-localized `(C_H ~ 0.45, C_E ~ 0.80)`
    (`RGB ~ [88, 19, 156]`). Suppressing `C_E` at `C_H > 0.24` previously forced quantile losses to
    dump excess `C_E` onto stroma (causing electric violet wash). Here we suppress only trace `<0.075`
    Hematoxylin haze on pale stroma and damp `C_E` only above extreme `C_H > 1.05` folds.
    """
    with torch.amp.autocast(device_type=_device_type(conc_2ch), enabled=False):
        ch = F.relu(conc_2ch[:, 0:1].float())
        ce = F.relu(conc_2ch[:, 1:2].float())
        ch = 2.10 * torch.tanh(ch / 2.10)
        ce = 1.45 * torch.tanh(ce / 1.45)
        ch_eff = ch * torch.sigmoid((ch - 0.075) / 0.030)
        ce_eff = ce * torch.exp(-float(beta_excl) * F.relu(ch_eff - 1.05))
        return torch.cat([ch_eff, ce_eff], dim=1)


def compute_2d_hessian_eigenvalues(
    field: torch.Tensor,
    sigma: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scale-normalized 2D Hessian `(lam1, lam2, trace, det)` in FP32 with `lam1 <= lam2`."""
    with torch.amp.autocast(device_type=_device_type(field), enabled=False):
        u = field.float()
        up = F.pad(u, (1, 1, 1, 1), mode="replicate")
        s2 = float(sigma * sigma)
        hxx = s2 * (up[:, :, 1:-1, 2:] - 2.0 * up[:, :, 1:-1, 1:-1] + up[:, :, 1:-1, :-2])
        hyy = s2 * (up[:, :, 2:, 1:-1] - 2.0 * up[:, :, 1:-1, 1:-1] + up[:, :, :-2, 1:-1])
        hxy = s2 * 0.25 * (
            up[:, :, 2:, 2:] - up[:, :, 2:, :-2] - up[:, :, :-2, 2:] + up[:, :, :-2, :-2]
        )
        tr = hxx + hyy
        det = hxx * hyy - hxy * hxy
        disc = torch.sqrt((hxx - hyy).pow(2) + 4.0 * hxy.pow(2) + 1e-10)
        lam1 = 0.5 * (tr - disc)
        lam2 = 0.5 * (tr + disc)
        return lam1, lam2, tr, det


def compute_heme_qband_gate(
    od_unst: torch.Tensor,
    m_tissue: torch.Tensor,
    m_glass: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute intrinsic erythrocyte hemoglobin Soret/Q-band gate `(delta_heme, r_heme, m_rbc)` in FP32.

    Separates anucleate extravasated RBCs (strong green/blue absorption vs red transmittance:
    `delta_heme > 0.08` and chromatic selectivity `r_heme = delta_heme / (od_r + 0.035) > 1.05`)
    from achromatic dry Mie-scattered nuclei and neutral thick tissue folds (`r_heme < 0.30`).
    """
    with torch.amp.autocast(device_type=_device_type(od_unst), enabled=False):
        od = od_unst.float()
        od_r = od[:, 0:1]
        od_g = od[:, 1:2]
        od_b = od[:, 2:3]
        delta_heme = F.relu(od_g - od_r) + 0.5 * F.relu(od_b - od_r)
        r_heme = delta_heme / (od_r + 0.035)
        mt = m_tissue.float().clamp(0.0, 1.0)
        mg = m_glass.float().clamp(0.0, 1.0)
        m_rbc = (
            mt
            * (1.0 - mg)
            * torch.sigmoid((delta_heme - 0.080) / 0.020)
            * torch.sigmoid((r_heme - 1.05) / 0.25)
        ).clamp(0.0, 1.0)
        return delta_heme, r_heme, m_rbc


def project_latent_to_2ch(
    z_latent: torch.Tensor,
    target_hw: Tuple[int, int],
) -> torch.Tensor:
    """Deterministically project `(B, C_z, H_z, W_z)` latent to unit-variance 2-ch `(B, 2, H, W)`."""
    with torch.amp.autocast(device_type=_device_type(z_latent), enabled=False):
        zf = z_latent.float()
        cz = zf.shape[1]
        half = max(1, cz // 2)
        z0 = zf[:, :half].sum(dim=1, keepdim=True) / math.sqrt(float(half))
        z1 = zf[:, half:].sum(dim=1, keepdim=True) / math.sqrt(float(max(1, cz - half)))
        z2 = torch.cat([z0, z1], dim=1)
        if z2.shape[-2:] != (int(target_hw[0]), int(target_hw[1])):
            z2 = F.interpolate(z2, size=(int(target_hw[0]), int(target_hw[1])), mode="bilinear", align_corners=False)
        return z2


def extract_physical_gland_conditioning(
    x_m11: torch.Tensor,
    m_glass: Optional[torch.Tensor] = None,
    m_tissue: Optional[torch.Tensor] = None,
    mag: str = "10X",
    slide_hw: Optional[Tuple[int, int]] = None,
) -> Dict[str, torch.Tensor]:
    """Extract worm-free low-bandwidth physical gland, goblet-vacuole & heme conditioning in FP32.

    Eliminates `1-4 px` dry air-mounted Mie-Fresnel scattering grit (`CASE-045`) and 1D DoG
    worm-ridge artifacts via per-RGB-channel flat-field monotonic dry pseudo-OD, convex goblet
    vacuole & open crypt lumen gating, 2D isotropic Hessian nuclear blobness vs. continuous
    eosinophilic stroma decomposition, intrinsic hemoglobin Q-band erythrocyte veto (`m_rbc`),
    slide-relative focus gate, and dark-fold stray-light indicator.
    """
    was_3d = x_m11.ndim == 3
    xin = x_m11.unsqueeze(0) if was_3d else x_m11
    mag_key = normalize_mag(mag)

    with torch.amp.autocast(device_type=_device_type(xin), enabled=False):
        xf = xin.float().clamp(-1.0, 1.0)
        x_01 = (xf * 0.5 + 0.5).clamp(0.0, 1.0)
        bsz, _, h, w = x_01.shape

        x_01_degrit = _binomial_3x3_smooth(x_01)
        if m_glass is None or m_tissue is None:
            mg_auto, mt_auto = compute_adaptive_tissue_glass_masks(x_01_degrit)
            mg = mg_auto.float() if m_glass is None else m_glass.float()
            mt = mt_auto.float() if m_tissue is None else m_tissue.float()
        else:
            mg = m_glass.float()
            mt = m_tissue.float()

        if mg.ndim == 3:
            mg = mg.unsqueeze(1)
        if mt.ndim == 3:
            mt = mt.unsqueeze(1)
        mg = mg.clamp(0.0, 1.0)
        mt = mt.clamp(0.0, 1.0)

        # 1. Per-RGB-channel 1/8 flat-field condenser envelope & monotonic dry pseudo-OD
        pad_h8 = (8 - (h % 8)) % 8
        pad_w8 = (8 - (w % 8)) % 8
        x_pad = F.pad(x_01_degrit, (0, pad_w8, 0, pad_h8), mode="replicate") if (pad_h8 or pad_w8) else x_01_degrit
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

        t_ff = (x_01_degrit / bg_env_rgb.clamp(min=0.45)).clamp(1e-3, 1.05)
        od_unst = -torch.log10(t_ff.clamp(0.04, 1.0))  # (B, 3, H, W) in [0, 1.40]
        d_dry = 0.299 * od_unst[:, 0:1] + 0.587 * od_unst[:, 1:2] + 0.114 * od_unst[:, 2:3]
        lum_ff = _luminance(t_ff).clamp(0.0, 1.0)
        dry_mass_01 = (d_dry / 1.15).clamp(0.0, 1.0)

        # 2. Scale-adaptive LL3 low-pass grid on monotonic dry optical density (zero 1:1 grit)
        max_sdim = max(slide_hw) if slide_hw is not None else max(h, w)
        use_6x6_ll3 = (mag_key == "4X") and (1400 <= max_sdim <= 3000)
        ll_pool = 6 if use_6x6_ll3 else 8
        pad_h_ll = (ll_pool - (h % ll_pool)) % ll_pool
        pad_w_ll = (ll_pool - (w % ll_pool)) % ll_pool
        g_pad = (
            F.pad(dry_mass_01, (0, pad_w_ll, 0, pad_h_ll), mode="replicate")
            if (pad_h_ll or pad_w_ll)
            else dry_mass_01
        )
        ll3 = F.avg_pool2d(g_pad, kernel_size=ll_pool, stride=ll_pool)
        ll3_smooth = _binomial_3x3_smooth(ll3)
        ll3_up = F.interpolate(ll3_smooth, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

        # 3. Coarse 1/8 gland boundary gradient
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=xf.device).view(1, 1, 3, 3)
        sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=xf.device).view(1, 1, 3, 3)
        ll3_p = F.pad(ll3_smooth, (1, 1, 1, 1), mode="replicate")
        grad_8 = torch.sqrt(F.conv2d(ll3_p, sx).pow(2) + F.conv2d(ll3_p, sy).pow(2) + 1e-8)
        grad_1_8 = F.interpolate(grad_8, size=(h, w), mode="bilinear", align_corners=False)
        grad_1_8 = (grad_1_8 / grad_1_8.amax(dim=(2, 3), keepdim=True).clamp(min=0.10)).clamp(0.0, 1.0)

        # 4. Strictly enclosed intratissue goblet-vacuole & open crypt lumen gate (~2-6% area, soft margins)
        mt_bin = (mt > 0.50).float()
        mt_dil = F.max_pool2d(F.pad(mt_bin, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1)
        mt_closed = -F.max_pool2d(F.pad(-mt_dil, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1)
        # Erode interior tissue & dilate EXTERIOR glass only (mt_closed < 0.5) by 6 px so open glass
        # borders never trigger m_lumen_clean while enclosed interior goblet vacuoles stay preserved
        mt_eroded_env = -F.max_pool2d(F.pad(-mt_closed, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
        ext_glass = ((mg > 0.25) & (mt_closed < 0.50)).float()
        mg_dil_excl = F.max_pool2d(F.pad(ext_glass, (6, 6, 6, 6), mode="replicate"), kernel_size=13, stride=1)
        interior_env = (mt_eroded_env * (1.0 - mg_dil_excl)).clamp(0.0, 1.0)

        lum_orig = _luminance(x_01)
        chroma_deg = x_01_degrit.max(dim=1, keepdim=True).values - x_01_degrit.min(dim=1, keepdim=True).values
        mu_5 = _replicate_avg_pool2d(lum_orig, kernel_size=5)
        var_5 = (_replicate_avg_pool2d(lum_orig * lum_orig, kernel_size=5) - mu_5 * mu_5).clamp(min=0.0)
        mu_19 = _replicate_avg_pool2d(lum_ff, kernel_size=19)
        lum_orig_p = F.pad(lum_orig, (1, 1, 1, 1), mode="replicate")
        grad_3 = torch.sqrt(
            F.conv2d(lum_orig_p, sx * 0.125).pow(2) + F.conv2d(lum_orig_p, sy * 0.125).pow(2) + 1e-8
        )

        # Require genuine bright clear cavity transmittance (L_ff > 0.88, D_dry < 0.052, raw lum > 0.61)
        # so pale yellowish cytoplasm/lamina propria is NEVER punched into Swiss-cheese white holes!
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
            * torch.sigmoid((0.18 - chroma_deg) / 0.035)
        )
        m_lumen_raw = interior_env * bright_clear * torch.maximum(smooth_cavity, local_goblet)
        m_lumen_open = _morphological_open(m_lumen_raw, kernel_size=3)
        # Soft feathering (sigma=1.4) prevents sharp step-cliff violet halo rims around goblet vacuoles
        m_lumen_clean = _gaussian_blur_2d(m_lumen_open, sigma=1.4).clamp(0.0, 1.0)

        # Preserve interior debris texture without creating exterior glass halos
        m_debris = (
            mt_eroded_env
            * (1.0 - mg)
            * torch.maximum(
                torch.sigmoid((var_5 - 0.00090) / 0.00025),
                torch.sigmoid((grad_3 - 0.028) / 0.008),
            )
        ).clamp(0.0, 1.0)
        mg_ext = mg.clamp(0.0, 1.0)
        mt_eff = torch.maximum(mt, 0.50 * m_debris).clamp(0.0, 1.0)

        # 5. Clean-glass & clean-lumen zero-OD trajectory gate `tau_gate`
        mg_smooth = _gaussian_blur_2d(mg_ext, sigma=1.0).clamp(0.0, 1.0)
        tau_gate = torch.clamp(1.0 - torch.maximum(mg_smooth, m_lumen_clean), 0.0, 1.0)

        # 6. Intrinsic hemoglobin Soret/Q-band erythrocyte veto (HC-04)
        delta_heme, r_heme, m_rbc = compute_heme_qband_gate(od_unst, mt_eff, mg_ext)

        # 7. Worm-free 2D concave nuclear condensation vs. continuous eosinophilic stroma decomposition
        sigma_nuc = 2.0 if mag_key == "10X" else 2.6
        sigma_fine = 1.2 if mag_key == "10X" else 1.6
        sigma_broad = 8.0 if mag_key == "10X" else 10.5
        u_nuc = _gaussian_blur_2d(d_dry, sigma=sigma_nuc)
        lam1, lam2, _, _ = compute_2d_hessian_eigenvalues(u_nuc, sigma=sigma_nuc)
        # Exact 2D concave blobness: strictly 0 on 1D Turing ridges (lam2 >= 0) and valleys
        b_nuc = (torch.sqrt(F.relu(-lam1) * F.relu(-lam2) + 1e-10) - 1e-5).clamp(min=0.0)
        d_smooth = _gaussian_blur_2d(d_dry, sigma=sigma_fine)
        d_broad = _gaussian_blur_2d(d_dry, sigma=sigma_broad)
        d_nuc = F.relu(d_smooth - 0.78 * d_broad - 0.018)

        d_q65_list: List[torch.Tensor] = []
        for bi in range(bsz):
            t_sel = tau_gate[bi, 0] > 0.35
            if int(t_sel.sum().item()) >= 32:
                vals_d = d_dry[bi, 0][t_sel]
                if vals_d.numel() > 8192:
                    vals_d = vals_d[:: max(1, vals_d.numel() // 8192)]
                q65 = torch.quantile(vals_d, 0.65)
            else:
                q65 = torch.tensor(0.30, device=xf.device, dtype=torch.float32)
            d_q65_list.append(q65.view(1, 1, 1))
        d_q65 = torch.stack(d_q65_list, dim=0)

        s_nuc = (
            tau_gate
            * (1.0 - m_rbc)
            * (1.45 * d_nuc + 2.40 * b_nuc + 0.45 * F.relu(_gaussian_blur_2d(d_dry, sigma=1.4) - d_q65))
        ).clamp(min=0.0)
        s_stroma = (
            tau_gate
            * (
                0.26 * mt_eff
                + 0.85 * _gaussian_blur_2d(d_dry, sigma=2.2)
                + 0.65 * m_rbc * (2.0 * delta_heme).clamp(0.25, 0.90)
            )
        ).clamp(min=0.0)

        c0_h = (1.65 * s_nuc).clamp(0.0, 1.35) * tau_gate
        c0_e = s_stroma.clamp(0.0, 0.95) * tau_gate
        c0_dry = torch.cat([c0_h, c0_e], dim=1)

        # Checkpoint-compatible 2-channel `dog_band` (shape (B, 2, H, W), 0 state_dict key drift)
        dog_band = torch.cat(
            [
                torch.tanh(2.2 * s_nuc),
                torch.tanh(1.6 * s_stroma - 1.2 * m_rbc),
            ],
            dim=1,
        )

        # 8. Slide-relative MTF focus gate (smoothed at 1/4 so 1:1 edges never leak)
        lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=xf.device).view(1, 1, 3, 3)
        lap_resp = F.conv2d(F.pad(lum_orig * 255.0, (1, 1, 1, 1), mode="replicate"), lap_k)
        lap_var_15 = _replicate_avg_pool2d(lap_resp * lap_resp, kernel_size=15)
        floor_v = 12.0 if mag_key == "4X" else 6.0
        med_v_list: List[torch.Tensor] = []
        for bi in range(bsz):
            t_sel = mt_eff[bi, 0] > 0.35
            if int(t_sel.sum().item()) >= 32:
                vals_v = lap_var_15[bi, 0][t_sel]
                if vals_v.numel() > 8192:
                    vals_v = vals_v[:: max(1, vals_v.numel() // 8192)]
                med_v = (0.42 * torch.quantile(vals_v, 0.50)).clamp(min=floor_v, max=40.0)
            else:
                med_v = torch.tensor(floor_v, device=xf.device, dtype=torch.float32)
            med_v_list.append(med_v.view(1, 1, 1))
        focus_thr = torch.stack(med_v_list, dim=0)
        focus_raw = torch.sigmoid((lap_var_15 - focus_thr) / 6.0) * mt_eff
        pad_h4 = (4 - h % 4) % 4
        pad_w4 = (4 - w % 4) % 4
        focus_1_4 = F.avg_pool2d(
            F.pad(focus_raw, (0, pad_w4, 0, pad_h4), mode="replicate"), kernel_size=4, stride=4
        )
        focus_gate = F.interpolate(focus_1_4, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

        # 9. Thick dark-fold / stray-light saturation indicator & local optical ambiguity field
        dark_fold_raw = torch.sigmoid((0.20 - lum_ff) / 0.05) * mt_eff
        dark_fold_1_4 = F.avg_pool2d(
            F.pad(dark_fold_raw, (0, pad_w4, 0, pad_h4), mode="replicate"), kernel_size=4, stride=4
        )
        dark_fold_mask = F.interpolate(dark_fold_1_4, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

        d_dry_p = F.pad(d_dry, (1, 1, 1, 1), mode="replicate")
        grad_dry = torch.sqrt(
            F.conv2d(d_dry_p, sx * 0.125).pow(2) + F.conv2d(d_dry_p, sy * 0.125).pow(2) + 1e-8
        )
        opt_ambiguity = (
            tau_gate
            * (
                0.10
                + 0.50 * (1.0 - focus_gate)
                + 0.65 * dark_fold_mask
                + 0.30 * torch.sigmoid(10.0 * (grad_dry - 0.05))
            ).clamp(0.08, 1.0)
        )

        s_gland = torch.cat([ll3_up, mt_eff, m_lumen_clean, grad_1_8], dim=1)

        # Wave-5 Domain-shared 4-ch physical optical density u(I) = [D_R, D_G, D_B, D_lum]
        # + neutral 16x16 low-pass c0_lp anchor (eliminates heuristic s_nuc/s_stroma bias in v2!)
        od_4ch = torch.cat([od_unst, d_dry], dim=1)
        pad_h16 = (16 - (h % 16)) % 16
        pad_w16 = (16 - (w % 16)) % 16
        d_pad16 = (
            F.pad(d_dry, (0, pad_w16, 0, pad_h16), mode="replicate")
            if (pad_h16 or pad_w16)
            else d_dry
        )
        d_lp16 = F.interpolate(
            F.avg_pool2d(d_pad16, kernel_size=16, stride=16),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        c0_lp = torch.cat(
            [(0.45 * d_lp16).clamp(0.0, 0.85), (0.65 * d_lp16).clamp(0.0, 0.85)],
            dim=1,
        ) * tau_gate
        phys_side = torch.cat(
            [
                delta_heme,
                torch.tanh(r_heme / 1.5),
                mt_eff,
                m_lumen_clean,
                m_rbc,
            ],
            dim=1,
        )

    return {
        "s_gland": s_gland,
        "c0_dry": c0_dry,
        "c0_lp": c0_lp,
        "od_4ch": od_4ch,
        "phys_side": phys_side,
        "m_glass": mg_ext,
        "m_tissue": mt_eff,
        "m_lumen_clean": m_lumen_clean,
        "tau_gate": tau_gate,
        "dog_band": dog_band,
        "focus_gate": focus_gate,
        "dark_fold_mask": dark_fold_mask,
        "d_dry": d_dry,
        "delta_heme": delta_heme,
        "r_heme": r_heme,
        "m_rbc": m_rbc,
        "s_nuc": s_nuc,
        "s_stroma": s_stroma,
        "opt_ambiguity": opt_ambiguity,
    }


def compute_domain_shared_od_tensor(
    rgb_m11: torch.Tensor,
    *,
    is_unstained: bool = False,
    i0_ref: Optional[torch.Tensor] = None,
    mag: str = "10X",
) -> torch.Tensor:
    """Compute differentiable FP32 4-ch physical optical density `[D_R, D_G, D_B, D_lum]`.

    Shared between unstained brightfield `x_THO` (with `3x3` Nyquist binomial de-grit + `1/8`
    local flat-field illumination envelope) and synthesized/real H&E `y_HE` (using `i0_ref`
    or `CTUMP_SLIDE_I0`), enabling exact weight sharing in `PhysicalODContextEncoder` (`PatchNCE`
    & `Identity-NCE`) with zero `BatchNorm2d` interference and zero `1:1` dry Mie-grit leakage.
    """
    was_3d = rgb_m11.ndim == 3
    xin = rgb_m11.unsqueeze(0) if was_3d else rgb_m11
    with torch.amp.autocast(device_type=_device_type(xin), enabled=False):
        x01 = ((xin.float() + 1.0) * 0.5).clamp(1e-3, 1.0)
        bsz, _, h, w = x01.shape
        if is_unstained:
            x_eff = _binomial_3x3_smooth(x01)
            with torch.no_grad():
                mag_key = normalize_mag(mag)
                pad_h8 = (8 - (h % 8)) % 8
                pad_w8 = (8 - (w % 8)) % 8
                x_pad = F.pad(x_eff.detach(), (0, pad_w8, 0, pad_h8), mode="replicate") if (pad_h8 or pad_w8) else x_eff.detach()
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
                bg = F.interpolate(bg_env_1_8, size=(h, w), mode="bilinear", align_corners=False)
        else:
            x_eff = x01
            if i0_ref is not None:
                bg = i0_ref.detach().float().to(device=x01.device)
                if bg.ndim == 1:
                    bg = bg.view(1, 3, 1, 1)
                elif bg.ndim == 2:
                    bg = bg.view(-1, 3, 1, 1)
                bg = bg.clamp(0.45, 1.0)
            else:
                bg = torch.tensor(CTUMP_SLIDE_I0, device=x01.device, dtype=torch.float32).view(1, 3, 1, 1)

        # Smooth shifted optical density (OPUS-CRIT-03): caps |dOD/dI| on dark folds while staying accurate
        delta = 0.03
        od_raw = -torch.log10(((x_eff + delta) / (bg + delta)).clamp(min=0.02, max=1.5))
        od_rgb = F.softplus(od_raw, beta=25.0)
        od_lum = 0.299 * od_rgb[:, 0:1] + 0.587 * od_rgb[:, 1:2] + 0.114 * od_rgb[:, 2:3]
        out = torch.cat([od_rgb, od_lum], dim=1)
    return out.squeeze(0) if was_3d else out


class PixelLayerNorm2d(nn.Module):
    """Channel-only pixel-wise LayerNorm (`C` dimension strictly, zero `(H, W)` pooling).

    Guarantees exact cross-tile glass-ratio invariance (`BIGR == 1.0`) so background glass area
    can never shift tissue H&E coloration. Variance reduction runs strictly in FP32.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.num_channels, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=_device_type(x), enabled=False):
            xf = x.float()
            mu = xf.mean(dim=1, keepdim=True)
            var = (xf - mu).pow(2).mean(dim=1, keepdim=True)
            normed = (xf - mu) * torch.rsqrt(var + self.eps)
            out = normed * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return out.to(dtype=orig_dtype)


class SymBlurDownsample2d(nn.Module):
    """Zero-phase-shift even `4x4` `[1, 3, 3, 1]/8` anti-aliased stride-2 downsampler (`ARB-02`).

    Eliminates the `+0.50 px/level` phase offset of odd `3x3` stride-2 filters (`HIGH-05`),
    keeping exact `0.000 px` spatial alignment across encoder/decoder pyramid & `3x3` MVO pairs.
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        k1d = torch.tensor([1.0, 3.0, 3.0, 1.0], dtype=torch.float32) / 8.0
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 4, 4)
        self.register_buffer("blur_k", k2d, persistent=False)
        self.proj = nn.Conv2d(int(in_ch), int(out_ch), kernel_size=3, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        pad_r = 1 + (w % 2)
        pad_b = 1 + (h % 2)
        k = self.blur_k.to(device=x.device, dtype=x.dtype).expand(x.shape[1], 1, 4, 4)
        x_ds = F.conv2d(F.pad(x, (1, pad_r, 1, pad_b), mode="replicate"), k, stride=2, groups=x.shape[1])
        return self.proj(F.pad(x_ds, (1, 1, 1, 1), mode="replicate"))


class BlurDownsample2d(nn.Module):
    """Anti-aliased `[1, 2, 1]` binomial low-pass filter followed by stride-2 Conv3x3."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        k1d = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3)
        self.register_buffer("blur_k", k2d, persistent=False)
        self.conv = nn.Conv2d(int(in_ch), int(out_ch), kernel_size=3, stride=2, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.blur_k.to(device=x.device, dtype=x.dtype).expand(x.shape[1], 1, 3, 3)
        x_blur = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=x.shape[1])
        return self.conv(F.pad(x_blur, (1, 1, 1, 1), mode="replicate"))


class BlurUpsample2d(nn.Module):
    """Anti-aliased 2x upsampling: Conv3x3 projection -> bilinear 2x -> `[1, 3, 3, 1]` binomial."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        k1d = torch.tensor([1.0, 3.0, 3.0, 1.0], dtype=torch.float32) / 8.0
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 4, 4)
        self.register_buffer("blur_k", k2d, persistent=False)
        self.proj = nn.Conv2d(int(in_ch), int(out_ch), kernel_size=3, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor, target_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        h_proj = self.proj(F.pad(x, (1, 1, 1, 1), mode="replicate"))
        if target_hw is not None:
            up = F.interpolate(h_proj, size=target_hw, mode="bilinear", align_corners=False)
        else:
            up = F.interpolate(h_proj, scale_factor=2.0, mode="bilinear", align_corners=False)
        k = self.blur_k.to(device=up.device, dtype=up.dtype).expand(up.shape[1], 1, 4, 4)
        return F.conv2d(F.pad(up, (1, 2, 1, 2), mode="replicate"), k, groups=up.shape[1])


class SinusoidalTimeShortcutEmbed(nn.Module):
    """Joint sinusoidal Fourier embedding for bridge time `t in [0, 1]` & Shortcut step `d in [0, 1]`."""

    def __init__(self, embed_dim: int = 192) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        half = max(8, self.embed_dim // 4)
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(half * 4, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.SiLU(),
        )

    def _sin_cos(self, scalar_vec: torch.Tensor) -> torch.Tensor:
        angles = scalar_vec[:, None].float() * self.freqs[None, :].float() * (2.0 * math.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(
        self,
        t: Union[float, torch.Tensor],
        d: Union[float, torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        tv = torch.as_tensor(t, device=device, dtype=torch.float32).reshape(-1)
        dv = torch.as_tensor(d, device=device, dtype=torch.float32).reshape(-1)
        if tv.numel() == 1 and batch_size > 1:
            tv = tv.expand(batch_size)
        if dv.numel() == 1 and batch_size > 1:
            dv = dv.expand(batch_size)
        raw = torch.cat([self._sin_cos(tv), self._sin_cos(dv)], dim=-1)
        return self.mlp(raw)


class ConvNeXtAdaLNBlock(nn.Module):
    """ConvNeXt residual block with `PixelLayerNorm2d` and `AdaLN-Zero(t, d)` modulation."""

    def __init__(self, channels: int, emb_dim: int, expand_ratio: int = 2) -> None:
        super().__init__()
        c = int(channels)
        hidden = max(c, c * int(expand_ratio))
        self.dwconv = nn.Conv2d(c, c, kernel_size=5, padding=0, groups=c, bias=True)
        self.norm = PixelLayerNorm2d(c)
        self.pw1 = nn.Conv2d(c, hidden, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, c, kernel_size=1, bias=True)

        self.ada = nn.Linear(int(emb_dim), 3 * c, bias=True)
        nn.init.normal_(self.ada.weight, mean=0.0, std=1e-2)
        with torch.no_grad():
            self.ada.weight[2 * c :].mul_(0.2)
            self.ada.bias.zero_()
            self.ada.bias[2 * c :] = 0.15

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(F.pad(x, (2, 2, 2, 2), mode="replicate"))
        h = self.norm(h)
        shift, scale, gate = self.ada(emb.to(dtype=h.dtype)).unsqueeze(-1).unsqueeze(-1).chunk(3, dim=1)
        h = h * (1.0 + scale) + shift
        h = self.pw2(self.act(self.pw1(h)))
        return x + gate * h


class ConvNeXtContextBlock(nn.Module):
    """Stateless `PixelLayerNorm2d` ConvNeXt `7x7` context block (`0` BatchNorm, `0` InstanceNorm)."""

    def __init__(self, channels: int, kernel_size: int = 7, expand_ratio: int = 2) -> None:
        super().__init__()
        c = int(channels)
        ks = int(kernel_size)
        self.pad = ks // 2
        hidden = max(c, c * int(expand_ratio))
        self.dwconv = nn.Conv2d(c, c, kernel_size=ks, padding=0, groups=c, bias=True)
        self.norm = PixelLayerNorm2d(c)
        self.pw1 = nn.Conv2d(c, hidden, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, c, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.25, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.pad
        h = self.dwconv(F.pad(x, (p, p, p, p), mode="reflect"))
        h = self.pw2(self.act(self.pw1(self.norm(h))))
        return x + self.gamma.to(dtype=h.dtype) * h


class PhysicalODContextEncoder(nn.Module):
    """Learned anti-aliased Shared Physical OD Encoder `E_img(u(I))` (Wave-5 Branch 1).

    Fixes the pre-network Shannon Data-Processing Inequality bottleneck of Wave-4.1 by reading
    full 4-ch `[D_R, D_G, D_B, D_lum]` brightfield optical density through `7x7` ConvNeXt stages
    and `0.000 px`-phase `SymBlurDownsample2d` (`1/2, 1/4, 1/8, 1/16`, `RF >= 176 px`):
    - Strictly `PixelLayerNorm2d` everywhere (`0` BatchNorm, `0` InstanceNorm -> `BIGR == 1.0`).
    - Never exposes `1:1` or `1/2` raw taps (`CASE-045` / `LAW-03` Mie-grit barrier).
    - Exposes deep multi-scale crypt/rosette taps `(f_4a, f_4b, f_8, f_16)` for BOTH Bridge
      conditioning AND shared-encoder `Deep-Pool2 PatchNCE` + `Identity-NCE`.
    """

    def __init__(self, base_ch: int = 48, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.base_ch = max(16, int(base_ch))
        self.use_checkpoint = bool(use_checkpoint)
        c1 = self.base_ch
        c2 = self.base_ch * 2
        c3 = self.base_ch * 3
        c4 = self.base_ch * 4
        c5 = self.base_ch * 6
        self.tap_channels: Tuple[int, int, int, int] = (c3, c3, c4, c5)

        # Stage 0 (1:1) & Stage 1 (1/2) — never tapped or skipped to decoder (LAW-03)
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(4, c1, kernel_size=7, stride=1, padding=0, bias=True),
            PixelLayerNorm2d(c1),
            nn.SiLU(),
        )
        self.blk_1_1 = ConvNeXtContextBlock(c1, kernel_size=7)
        self.down_1_2 = SymBlurDownsample2d(c1, c2)
        self.blk_1_2 = ConvNeXtContextBlock(c2, kernel_size=7)

        # Stage 2 (1/4): taps f_4a and f_4b (goblet rosettes & crypt curvature)
        self.down_1_4 = SymBlurDownsample2d(c2, c3)
        self.blk_1_4a = ConvNeXtContextBlock(c3, kernel_size=7)
        self.blk_1_4b = ConvNeXtContextBlock(c3, kernel_size=7)

        # Stage 3 (1/8): tap f_8 (full 60-90 px circular colonic crypt)
        self.down_1_8 = SymBlurDownsample2d(c3, c4)
        self.blk_1_8a = ConvNeXtContextBlock(c4, kernel_size=7)
        self.blk_1_8b = ConvNeXtContextBlock(c4, kernel_size=7)

        # Stage 4 (1/16): tap f_16 (inter-crypt glandular & lamina propria architecture)
        self.down_1_16 = SymBlurDownsample2d(c4, c5)
        self.blk_1_16a = ConvNeXtContextBlock(c5, kernel_size=7)
        self.blk_1_16b = ConvNeXtContextBlock(c5, kernel_size=7)

    def _run(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(mod, x, use_reentrant=False)
        return mod(x)

    def forward(self, od_4ch: torch.Tensor) -> Dict[str, torch.Tensor]:
        h1 = self._run(self.blk_1_1, self.stem(od_4ch))
        h2 = self._run(self.blk_1_2, self.down_1_2(h1))

        f_4a = self.down_1_4(h2)
        f_4b = self._run(self.blk_1_4b, self._run(self.blk_1_4a, f_4a))

        f_8 = self._run(self.blk_1_8b, self._run(self.blk_1_8a, self.down_1_8(f_4b)))
        f_16 = self._run(self.blk_1_16b, self._run(self.blk_1_16a, self.down_1_16(f_8)))
        return {"f_4a": f_4a, "f_4b": f_4b, "f_8": f_8, "f_16": f_16}

    def encode_nce_features(
        self,
        rgb_m11: torch.Tensor,
        *,
        is_unstained: bool = False,
        i0_ref: Optional[torch.Tensor] = None,
        mag: str = "10X",
    ) -> List[torch.Tensor]:
        """Return 4 deep `PatchNCE` taps `[f_4a, f_4b, f_8, f_16]` (zero `1:1`/`1/2` raw taps)."""
        od_4ch = compute_domain_shared_od_tensor(rgb_m11, is_unstained=is_unstained, i0_ref=i0_ref, mag=mag)
        feats = self.forward(od_4ch)
        return [feats["f_4a"], feats["f_4b"], feats["f_8"], feats["f_16"]]


class CalibratedBeerLambertHead(nn.Module):
    """FP32-locked Beer-Lambert optical density synthesis head (`AGENTS.md` Invariant #4).

    Enforces:
    1. Exact CTUMP stain vectors `(v_H, v_E)` with `max_angle_deg=0.0` default lock.
    2. Clean exterior slide glass (`m_glass`) strictly locked to `CTUMP_SLIDE_I0` (`OD = 0`).
    3. Physical dark-fold stray-light OD ceiling `[1.860, 1.667, 1.860]` (`gamma_sl = [0.014, 0.022, 0.014]`).
    """

    def __init__(
        self,
        mag: str = "10X",
        max_angle_deg: float = 0.0,
        enforce_stray_light_ceiling: bool = True,
    ) -> None:
        super().__init__()
        self.mag = normalize_mag(mag)
        self.max_angle_deg = float(max(0.0, max_angle_deg))
        self.enforce_stray_light_ceiling = bool(enforce_stray_light_ceiling)

        vec_cfg = CTUMP_STAIN_VECTORS[self.mag]
        vh0 = torch.tensor(vec_cfg["v_h"], dtype=torch.float32)
        ve0 = torch.tensor(vec_cfg["v_e"], dtype=torch.float32)
        vh0 = vh0 / vh0.norm().clamp(min=1e-8)
        ve0 = ve0 / ve0.norm().clamp(min=1e-8)

        self.register_buffer("slide_i0", torch.tensor(CTUMP_SLIDE_I0, dtype=torch.float32))
        self.register_buffer("base_v_h", vh0)
        self.register_buffer("base_v_e", ve0)
        self.register_buffer("od_ceiling", torch.tensor(STRAY_LIGHT_OD_CEILING, dtype=torch.float32))

        self.delta_v_h = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.delta_v_e = nn.Parameter(torch.zeros(3, dtype=torch.float32))

    def _bounded_vector(self, base_v: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        v0 = base_v.float()
        if self.max_angle_deg <= 1e-5:
            return v0
        d = delta.float()
        tangent = d - (d * v0).sum() * v0
        t_norm = tangent.norm()
        r_max = math.tan(math.radians(min(self.max_angle_deg, 45.0)))
        scale = r_max * torch.tanh(t_norm / max(r_max, 1e-6)) / (t_norm + 1e-8)
        v = (v0 + tangent * scale).clamp(min=0.0)
        return v / v.norm().clamp(min=1e-8)

    def effective_stain_vectors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 unit vectors `(v_h, v_e)` calibrated to CTUMP optical density."""
        return (
            self._bounded_vector(self.base_v_h, self.delta_v_h),
            self._bounded_vector(self.base_v_e, self.delta_v_e),
        )

    def conc_to_rgb_od(
        self,
        c_h: torch.Tensor,
        c_e: torch.Tensor,
        m_glass: Optional[torch.Tensor] = None,
        apply_ceiling: Optional[bool] = None,
    ) -> torch.Tensor:
        """Compute FP32 3-channel Beer-Lambert RGB optical density `(B, 3, H, W)`."""
        with torch.amp.autocast(device_type=_device_type(c_h), enabled=False):
            ch = F.relu(c_h.float())
            ce = F.relu(c_e.float())
            if ch.ndim == 3:
                ch = ch.unsqueeze(1)
            if ce.ndim == 3:
                ce = ce.unsqueeze(1)
            vh, ve = self.effective_stain_vectors()
            od = ch * vh.view(1, 3, 1, 1) + ce * ve.view(1, 3, 1, 1)
            if m_glass is not None:
                mg = m_glass.float()
                if mg.ndim == 3:
                    mg = mg.unsqueeze(1)
                od = od * (1.0 - mg.clamp(0.0, 1.0))
            use_cap = self.enforce_stray_light_ceiling if apply_ceiling is None else bool(apply_ceiling)
            if use_cap:
                od = apply_stray_light_od_ceiling(od)
            return od

    def synthesize_from_conc(
        self,
        c_h: torch.Tensor,
        c_e: torch.Tensor,
        m_glass: Optional[torch.Tensor] = None,
        return_01: bool = False,
        i0_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Synthesize FP32 RGB from non-negative `(c_h, c_e)` (`[-1, 1]` default, or `[0, 1]`).

        Supports `ARB-01` Dual-Mode Illumination Readout:
        - `i0_override=None` (default): clinical white-balanced `CTUMP_SLIDE_I0 = [0.968, 0.966, 0.972]`.
        - `i0_override=(B, 3, 1, 1)` detached native slide `I0`: physics-matched RAW rendering for
          foundation discriminators & `Kaiko` SWD (zero glass-brightness shortcut!).
        """
        with torch.amp.autocast(device_type=_device_type(c_h), enabled=False):
            od = self.conc_to_rgb_od(c_h, c_e, m_glass=m_glass)
            if i0_override is not None:
                i0 = i0_override.detach().float().to(device=od.device)
                if i0.ndim == 1:
                    i0 = i0.view(1, 3, 1, 1)
                elif i0.ndim == 2:
                    i0 = i0.view(-1, 3, 1, 1)
                i0 = i0.clamp(0.45, 1.0)
            else:
                i0 = self.slide_i0.float().view(1, 3, 1, 1)
            rgb_01 = (i0 * torch.pow(10.0, -od)).clamp(0.0, 1.0)
            if return_01:
                return rgb_01.float()
            return (rgb_01 * 2.0 - 1.0).float()


class _SpatialLatentBridgeInjector(nn.Module):
    """Injects spatially calibrated Gaussian latent `z_scaled` into `1/4, 1/8, 1/16` U-Net features."""

    def __init__(self, latent_ch: int, feat_ch: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(int(latent_ch), int(feat_ch), kernel_size=3, padding=1, bias=True),
            PixelLayerNorm2d(int(feat_ch)),
            nn.SiLU(),
            nn.Conv2d(int(feat_ch), int(feat_ch), kernel_size=1, bias=True),
        )
        # Small non-zero init preserves distinct stochastic posterior trajectories from step 0
        nn.init.normal_(self.proj[-1].weight, mean=0.0, std=0.08)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, feat: torch.Tensor, z_scaled: torch.Tensor) -> torch.Tensor:
        hw = (feat.shape[-2], feat.shape[-1])
        z_s = F.interpolate(z_scaled.to(dtype=feat.dtype), size=hw, mode="area")
        return feat + self.proj(z_s)


class _UncertaintyScaleHead(nn.Module):
    """Low-bandwidth `1/4` -> `1:1` epistemic spread & calibrated variance predictor (zero `1:1` skip).

    Predicts:
    - `sigma_lat` `(B, 2, H, W)` in `[0.015, 0.85]`: spatial latent injection & Brownian diffusion scale.
    - `base_var_od` `(B, 2, H, W)` in `[1e-4, 0.50]`: calibrated baseline residual OD variance.
    """

    def __init__(self, hidden_ch: int = 32, init_latent_scale: float = 0.18) -> None:
        super().__init__()
        hc = max(16, int(hidden_ch))
        # Input channels at 1/4 scale: s_gland(4) + dog_band(2) + focus_gate(1) + dark_fold_mask(1) = 8
        self.net_1_4 = nn.Sequential(
            nn.Conv2d(8, hc, kernel_size=3, padding=1),
            PixelLayerNorm2d(hc),
            nn.GELU(),
            nn.Conv2d(hc, hc, kernel_size=3, padding=1),
            PixelLayerNorm2d(hc),
            nn.GELU(),
        )
        self.up_1_2 = BlurUpsample2d(hc, hc // 2)
        self.up_1_1 = BlurUpsample2d(hc // 2, hc // 2)
        self.out_norm = PixelLayerNorm2d(hc // 2)
        self.out_conv = nn.Conv2d(hc // 2, 4, kernel_size=1, bias=True)
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            # Inverse-softplus init around init_latent_scale and ~0.008 baseline OD variance
            s_init = max(0.03, min(0.50, float(init_latent_scale)))
            self.out_conv.bias[0:2] = math.log(math.expm1(s_init))
            self.out_conv.bias[2:4] = math.log(math.expm1(0.008))

    def forward(self, cond: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        s_gland = cond["s_gland"]
        bsz, _, h, w = s_gland.shape
        h4 = max(1, (h + 3) // 4)
        w4 = max(1, (w + 3) // 4)
        h2 = max(1, (h + 1) // 2)
        w2 = max(1, (w + 1) // 2)

        inp_full = torch.cat(
            [
                s_gland,
                cond["dog_band"],
                cond["focus_gate"],
                cond["dark_fold_mask"],
            ],
            dim=1,
        )
        inp_1_4 = F.interpolate(inp_full, size=(h4, w4), mode="area")
        feat = self.net_1_4(inp_1_4)
        feat = self.up_1_2(feat, target_hw=(h2, w2))
        feat = self.up_1_1(feat, target_hw=(h, w))

        with torch.amp.autocast(device_type=_device_type(feat), enabled=False):
            raw = self.out_conv(self.out_norm(feat.float()))
            tau = cond["tau_gate"].float()
            sigma_lat = F.softplus(raw[:, 0:2]).clamp(0.04, 0.85) * tau
            base_var_od = F.softplus(raw[:, 2:4]).clamp(1e-4, 0.50) * tau
            return sigma_lat, base_var_od


class _UncertaintyScaleHeadV2(nn.Module):
    """Wave-5 epistemic scale predictor reading detached `1/4` `E_img` features + physical ambiguity.

    Predicts spatial `(sigma_lat, base_var_od)` in FP32, strictly zeroed on clean glass (`tau_gate`).
    """

    def __init__(self, feat_ch: int, hidden_ch: int = 48, init_latent_scale: float = 0.18) -> None:
        super().__init__()
        hc = max(24, int(hidden_ch))
        # Input at 1/4 scale: sg[f_4b](feat_ch) + [opt_ambiguity, dark_fold_mask, 1 - focus_gate, tau_gate](4)
        self.net_1_4 = nn.Sequential(
            nn.Conv2d(int(feat_ch) + 4, hc, kernel_size=3, padding=1),
            PixelLayerNorm2d(hc),
            nn.GELU(),
            nn.Conv2d(hc, hc, kernel_size=3, padding=1),
            PixelLayerNorm2d(hc),
            nn.GELU(),
        )
        self.up_1_2 = BlurUpsample2d(hc, hc // 2)
        self.up_1_1 = BlurUpsample2d(hc // 2, hc // 2)
        self.out_norm = PixelLayerNorm2d(hc // 2)
        self.out_conv = nn.Conv2d(hc // 2, 4, kernel_size=1, bias=True)
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            s_init = max(0.03, min(0.50, float(init_latent_scale)))
            self.out_conv.bias[0:2] = math.log(math.expm1(s_init))
            self.out_conv.bias[2:4] = math.log(math.expm1(0.008))

    def forward(
        self,
        cond: Dict[str, torch.Tensor],
        f_4b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tau = cond["tau_gate"]
        _, _, h, w = tau.shape
        hw4 = (int(f_4b.shape[-2]), int(f_4b.shape[-1]))
        h2 = max(1, (h + 1) // 2)
        w2 = max(1, (w + 1) // 2)
        phys_4 = F.interpolate(
            torch.cat(
                [
                    cond["opt_ambiguity"],
                    cond["dark_fold_mask"],
                    1.0 - cond["focus_gate"],
                    tau,
                ],
                dim=1,
            ).to(device=f_4b.device, dtype=f_4b.dtype),
            size=hw4,
            mode="area",
        )
        inp_1_4 = torch.cat([f_4b.detach(), phys_4], dim=1)
        feat = self.net_1_4(inp_1_4)
        feat = self.up_1_2(feat, target_hw=(h2, w2))
        feat = self.up_1_1(feat, target_hw=(h, w))
        with torch.amp.autocast(device_type=_device_type(feat), enabled=False):
            raw = self.out_conv(self.out_norm(feat.float()))
            tau_f = tau.float()
            sigma_lat = F.softplus(raw[:, 0:2]).clamp(0.04, 0.85) * tau_f
            base_var_od = F.softplus(raw[:, 2:4]).clamp(1e-4, 0.50) * tau_f
            return sigma_lat, base_var_od


class OverlapStochasticBridgeNet(nn.Module):
    """Overlap-Equivariant Stochastic Flow Bridge & Shortcut Hallucination Sampler (`Track A`).

    Supports two strictly checkpoint-compatible architectures via `arch_version`:
    - `arch_version="v2"` (Wave-5 Branch 1 default): Adds learned anti-aliased `PhysicalODContextEncoder`
      (`E_img(u(I))` with `SymBlurDownsample2d`, `0.000 px` phase shift, `RF >= 176 px`) + `A_phys`
      physical side-adapter at `1/4, 1/8, 1/16`, neutral `16x16` low-pass `c0_lp` anchor, and
      `ARB-01` Dual-Mode Illumination Readout (`clinical_wb` vs `raw_native` for Foundation `R3GAN`).
    - `arch_version="v1"` (Wave-3/4 legacy): Preserves exact `184`-key `strict=True` loading for all
      archived Wave-3/4 checkpoints (`safe_weights_step_005000.pt`, `safe_weights_step_000400.pt`).

    Both versions guarantee:
    - Zero `1:1` and zero `1/2` raw encoder skips (`CASE-045` / `LAW-03`).
    - Channel-only `PixelLayerNorm2d` everywhere (`0` BatchNorm / `0` InstanceNorm -> `BIGR == 1.0`).
    - Zero `ConvTranspose2d` layers.
    - Multi-sample posterior inference (`K=4..8` in 1-to-2 NFE steps) directly returning
      `(mean_he_rgb, od_epistemic_variance_map, hallucination_risk_score)`.
    """

    def __init__(
        self,
        mag: str = "10X",
        base_ch: int = 48,
        latent_ch: int = 4,
        default_nfe: int = 2,
        bridge_sigma: float = 0.06,
        init_latent_scale: float = 0.18,
        max_angle_deg: float = 0.0,
        enforce_stray_light_ceiling: bool = True,
        use_checkpoint: bool = False,
        arch_version: str = "v1",
    ) -> None:
        super().__init__()
        self.mag = normalize_mag(mag)
        self.base_ch = max(16, int(base_ch))
        self.latent_ch = max(2, int(latent_ch))
        self.default_nfe = max(1, int(default_nfe))
        self.bridge_sigma = float(max(0.0, bridge_sigma))
        self.init_latent_scale = float(max(0.02, init_latent_scale))
        self.use_checkpoint = bool(use_checkpoint)
        ver = str(arch_version or "v1").strip().lower()
        if ver not in ("v1", "v2"):
            raise ValueError(f"Unsupported arch_version={arch_version!r}; expected 'v1' or 'v2'")
        self.arch_version = ver

        c1 = self.base_ch
        c2 = self.base_ch * 2
        c3 = self.base_ch * 3
        c4 = self.base_ch * 4
        c5 = self.base_ch * 6
        emb_dim = max(96, self.base_ch * 3)

        self.time_embed = SinusoidalTimeShortcutEmbed(embed_dim=emb_dim)

        ds_cls = SymBlurDownsample2d if self.arch_version == "v2" else BlurDownsample2d

        # Encoder on 2-ch OD state c_t; ZERO skips retained at 1:1 or 1/2 (CASE-045)
        self.in_stem = nn.Sequential(
            nn.Conv2d(2, c1, kernel_size=3, padding=1),
            PixelLayerNorm2d(c1),
            nn.SiLU(),
        )
        self.enc_1_1 = ConvNeXtAdaLNBlock(c1, emb_dim)
        self.down_1_2 = ds_cls(c1, c2)
        self.enc_1_2 = ConvNeXtAdaLNBlock(c2, emb_dim)
        self.down_1_4 = ds_cls(c2, c3)

        if self.arch_version == "v2":
            # Learned anti-aliased Physical OD Context Encoder E_img(u(I)) + A_phys side-adapter
            self.e_img: Optional[PhysicalODContextEncoder] = PhysicalODContextEncoder(
                base_ch=self.base_ch, use_checkpoint=self.use_checkpoint
            )
            self.cond_1_4 = nn.Sequential(
                nn.Conv2d(5, c3, kernel_size=3, padding=1),
                PixelLayerNorm2d(c3),
                nn.SiLU(),
            )
            self.cond_1_8 = nn.Sequential(
                nn.Conv2d(5, c4, kernel_size=3, padding=1),
                PixelLayerNorm2d(c4),
                nn.SiLU(),
            )
            self.cond_1_16 = nn.Sequential(
                nn.Conv2d(5, c5, kernel_size=3, padding=1),
                PixelLayerNorm2d(c5),
                nn.SiLU(),
            )
        else:
            self.e_img = None
            # Legacy v1 low-bandwidth physical conditioners (exact 184-key checkpoint compatibility)
            self.cond_1_4 = nn.Sequential(
                nn.Conv2d(6, c3, kernel_size=3, padding=1),
                PixelLayerNorm2d(c3),
                nn.SiLU(),
            )
            self.cond_1_8 = nn.Sequential(
                nn.Conv2d(4, c4, kernel_size=3, padding=1),
                PixelLayerNorm2d(c4),
                nn.SiLU(),
            )
            self.cond_1_16 = nn.Sequential(
                nn.Conv2d(4, c5, kernel_size=3, padding=1),
                PixelLayerNorm2d(c5),
                nn.SiLU(),
            )

        self.z_inj_1_4 = _SpatialLatentBridgeInjector(self.latent_ch, c3)
        self.enc_1_4 = ConvNeXtAdaLNBlock(c3, emb_dim)
        self.down_1_8 = ds_cls(c3, c4)

        self.z_inj_1_8 = _SpatialLatentBridgeInjector(self.latent_ch, c4)
        self.enc_1_8 = ConvNeXtAdaLNBlock(c4, emb_dim)
        self.down_1_16 = ds_cls(c4, c5)

        self.z_inj_1_16 = _SpatialLatentBridgeInjector(self.latent_ch, c5)
        self.mid_1 = ConvNeXtAdaLNBlock(c5, emb_dim, expand_ratio=2)
        self.mid_2 = ConvNeXtAdaLNBlock(c5, emb_dim, expand_ratio=2)

        # Decoder: skips ONLY at 1/8 and 1/4; pure generative synthesis at 1/2 and 1:1
        self.up_1_8 = BlurUpsample2d(c5, c4)
        self.fuse_1_8 = nn.Conv2d(c4 * 2, c4, kernel_size=1)
        self.dec_1_8 = ConvNeXtAdaLNBlock(c4, emb_dim)

        self.up_1_4 = BlurUpsample2d(c4, c3)
        self.fuse_1_4 = nn.Conv2d(c3 * 2, c3, kernel_size=1)
        self.dec_1_4 = ConvNeXtAdaLNBlock(c3, emb_dim)

        self.up_1_2 = BlurUpsample2d(c3, c2)
        self.dec_1_2 = ConvNeXtAdaLNBlock(c2, emb_dim)

        self.up_1_1 = BlurUpsample2d(c2, c1)
        self.dec_1_1 = ConvNeXtAdaLNBlock(c1, emb_dim)

        self.vel_norm = PixelLayerNorm2d(c1)
        self.vel_out = nn.Conv2d(c1, 2, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.vel_out.weight, mean=0.0, std=0.015)
        nn.init.zeros_(self.vel_out.bias)

        if self.arch_version == "v2":
            self.uncertainty_head: nn.Module = _UncertaintyScaleHeadV2(
                feat_ch=c3,
                hidden_ch=max(32, self.base_ch),
                init_latent_scale=self.init_latent_scale,
            )
        else:
            self.uncertainty_head = _UncertaintyScaleHead(
                hidden_ch=max(24, self.base_ch // 2),
                init_latent_scale=self.init_latent_scale,
            )
        self.bl_head = CalibratedBeerLambertHead(
            mag=self.mag,
            max_angle_deg=max_angle_deg,
            enforce_stray_light_ceiling=enforce_stray_light_ceiling,
        )

    def get_model_config(self) -> Dict[str, Any]:
        """Return pure-primitive constructor config for `weights_only=True` checkpoints."""
        cfg = {
            "mag": self.mag,
            "base_ch": self.base_ch,
            "latent_ch": self.latent_ch,
            "default_nfe": self.default_nfe,
            "bridge_sigma": self.bridge_sigma,
            "init_latent_scale": self.init_latent_scale,
            "max_angle_deg": self.bl_head.max_angle_deg,
            "enforce_stray_light_ceiling": self.bl_head.enforce_stray_light_ceiling,
        }
        if self.arch_version != "v1":
            cfg["arch_version"] = self.arch_version
        return cfg

    def _run_block(self, block: ConvNeXtAdaLNBlock, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(block, x, emb, use_reentrant=False)
        return block(x, emb)

    def encode_context(
        self,
        cond: Dict[str, torch.Tensor],
        *,
        od_4ch_override: Optional[torch.Tensor] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Run `PhysicalODContextEncoder` (`v2` only) returning `{f_4a, f_4b, f_8, f_16}`."""
        if self.e_img is None:
            return None
        od_4ch = od_4ch_override if od_4ch_override is not None else cond["od_4ch"]
        return self.e_img(od_4ch)

    def encode_nce_features(
        self,
        rgb_m11: torch.Tensor,
        *,
        is_unstained: bool = False,
        i0_ref: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Extract 4 deep `PatchNCE` taps `[f_4a, f_4b, f_8, f_16]` via shared `E_img` (`v2`)."""
        if self.e_img is None:
            raise RuntimeError("encode_nce_features requires arch_version='v2'")
        return self.e_img.encode_nce_features(
            rgb_m11, is_unstained=is_unstained, i0_ref=i0_ref, mag=self.mag
        )

    def predict_uncertainty_scales(
        self,
        cond: Dict[str, torch.Tensor],
        ctx_feats: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict spatial `(sigma_lat, base_var_od)` in FP32, zeroed strictly on clean glass."""
        if self.arch_version == "v2":
            feats = ctx_feats if ctx_feats is not None else self.encode_context(cond)
            assert feats is not None
            return self.uncertainty_head(cond, feats["f_4b"])
        return self.uncertainty_head(cond)

    def sample_latent(
        self,
        batch_size: int,
        hw: Tuple[int, int],
        device: torch.device,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Draw spatially smooth Gaussian latent `z ~ N(0, I)` at `1/4` resolution `(B, C_z, H/4, W/4)`."""
        h4 = max(1, (int(hw[0]) + 3) // 4)
        w4 = max(1, (int(hw[1]) + 3) // 4)
        if generator is not None:
            z = torch.randn((batch_size, self.latent_ch, h4, w4), generator=generator, dtype=torch.float32)
            return z.to(device=device)
        return torch.randn((batch_size, self.latent_ch, h4, w4), device=device, dtype=torch.float32)

    def sample_bridge_state(
        self,
        c0: torch.Tensor,
        c1: torch.Tensor,
        t: torch.Tensor,
        tau_gate: torch.Tensor,
        sigma_lat: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct FP32 Brownian Flow Bridge interpolation `c_t` & velocity target `v_target`."""
        with torch.amp.autocast(device_type=_device_type(c0), enabled=False):
            c0_f = c0.float() * tau_gate.float()
            c1_f = c1.float() * tau_gate.float()
            t_view = t.float().reshape(-1, 1, 1, 1)
            eps = torch.randn_like(c0_f) if noise is None else noise.float()
            bridge_std = self.bridge_sigma * torch.sqrt((t_view * (1.0 - t_view)).clamp(min=0.0))
            if sigma_lat is not None:
                # Modulate Brownian bridge width smoothly with detached spatial scale
                scale = (0.5 + sigma_lat.detach().float()).clamp(0.5, 1.5)
            else:
                scale = 1.0
            c_t = F.relu((1.0 - t_view) * c0_f + t_view * c1_f + bridge_std * scale * eps) * tau_gate.float()
            v_target = (c1_f - c0_f) * tau_gate.float()
            return c_t, v_target

    def _scale_latent_for_injection(
        self,
        z_latent: Optional[torch.Tensor],
        sigma_lat: torch.Tensor,
        tau_gate: torch.Tensor,
    ) -> torch.Tensor:
        bsz, _, h, w = tau_gate.shape
        h4 = max(1, (h + 3) // 4)
        w4 = max(1, (w + 3) // 4)
        if z_latent is None:
            return torch.zeros((bsz, self.latent_ch, h4, w4), device=tau_gate.device, dtype=torch.float32)
        zf = z_latent.float()
        if zf.shape[-2:] != (h4, w4):
            zf = F.interpolate(zf, size=(h4, w4), mode="bilinear", align_corners=False)
        sig_scalar = sigma_lat.float().mean(dim=1, keepdim=True)
        sig_4 = F.interpolate(sig_scalar * tau_gate.float(), size=(h4, w4), mode="area")
        return zf * sig_4

    def forward_velocity(
        self,
        c_t: torch.Tensor,
        t: Union[float, torch.Tensor],
        d: Union[float, torch.Tensor],
        cond: Dict[str, torch.Tensor],
        z_latent: Optional[torch.Tensor] = None,
        sigma_lat: Optional[torch.Tensor] = None,
        ctx_feats: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Predict 2-channel FP32 OD velocity `v_theta(c_t, t, d, z | cond)` `(B, 2, H, W)`."""
        bsz, _, h, w = c_t.shape
        emb = self.time_embed(t, d, batch_size=bsz, device=c_t.device)

        if self.arch_version == "v2":
            feats = ctx_feats if ctx_feats is not None else self.encode_context(cond)
            assert feats is not None
        else:
            feats = None

        if sigma_lat is None:
            sigma_lat, _ = self.predict_uncertainty_scales(cond, ctx_feats=feats)
        z_scaled = self._scale_latent_for_injection(z_latent, sigma_lat, cond["tau_gate"])

        # Zero 1:1 and 1/2 skips (CASE-045)
        h1 = self._run_block(self.enc_1_1, self.in_stem(c_t), emb)
        h2 = self._run_block(self.enc_1_2, self.down_1_2(h1), emb)

        h4_in = self.down_1_4(h2)
        hw_4 = (h4_in.shape[-2], h4_in.shape[-1])
        if self.arch_version == "v2":
            assert feats is not None
            phys_side = cond["phys_side"].to(device=c_t.device, dtype=c_t.dtype)
            f4 = feats["f_4b"].to(device=c_t.device, dtype=c_t.dtype)
            if f4.shape[-2:] != hw_4:
                f4 = F.interpolate(f4, size=hw_4, mode="bilinear", align_corners=False)
            h4 = self.z_inj_1_4(
                h4_in + f4 + self.cond_1_4(F.interpolate(phys_side, size=hw_4, mode="area")),
                z_scaled,
            )
            h4 = self._run_block(self.enc_1_4, h4, emb)

            h8_in = self.down_1_8(h4)
            hw_8 = (h8_in.shape[-2], h8_in.shape[-1])
            f8 = feats["f_8"].to(device=c_t.device, dtype=c_t.dtype)
            if f8.shape[-2:] != hw_8:
                f8 = F.interpolate(f8, size=hw_8, mode="bilinear", align_corners=False)
            h8 = self.z_inj_1_8(
                h8_in + f8 + self.cond_1_8(F.interpolate(phys_side, size=hw_8, mode="area")),
                z_scaled,
            )
            h8 = self._run_block(self.enc_1_8, h8, emb)

            h16_in = self.down_1_16(h8)
            hw_16 = (h16_in.shape[-2], h16_in.shape[-1])
            f16 = feats["f_16"].to(device=c_t.device, dtype=c_t.dtype)
            if f16.shape[-2:] != hw_16:
                f16 = F.interpolate(f16, size=hw_16, mode="bilinear", align_corners=False)
            m = self.z_inj_1_16(
                h16_in + f16 + self.cond_1_16(F.interpolate(phys_side, size=hw_16, mode="area")),
                z_scaled,
            )
        else:
            s_gland = cond["s_gland"].to(device=c_t.device, dtype=c_t.dtype)
            dog_band = cond["dog_band"].to(device=c_t.device, dtype=c_t.dtype)
            cond4_cat = torch.cat(
                [
                    F.interpolate(s_gland, size=hw_4, mode="area"),
                    F.interpolate(dog_band, size=hw_4, mode="area"),
                ],
                dim=1,
            )
            h4 = self.z_inj_1_4(h4_in + self.cond_1_4(cond4_cat), z_scaled)
            h4 = self._run_block(self.enc_1_4, h4, emb)

            h8_in = self.down_1_8(h4)
            hw_8 = (h8_in.shape[-2], h8_in.shape[-1])
            h8 = self.z_inj_1_8(h8_in + self.cond_1_8(F.interpolate(s_gland, size=hw_8, mode="area")), z_scaled)
            h8 = self._run_block(self.enc_1_8, h8, emb)

            h16_in = self.down_1_16(h8)
            hw_16 = (h16_in.shape[-2], h16_in.shape[-1])
            m = self.z_inj_1_16(h16_in + self.cond_1_16(F.interpolate(s_gland, size=hw_16, mode="area")), z_scaled)

        m = self._run_block(self.mid_1, m, emb)
        m = self._run_block(self.mid_2, m, emb)

        u8 = self.up_1_8(m, target_hw=hw_8)
        u8 = self._run_block(self.dec_1_8, self.fuse_1_8(torch.cat([u8, h8], dim=1)), emb)

        u4 = self.up_1_4(u8, target_hw=hw_4)
        u4 = self._run_block(self.dec_1_4, self.fuse_1_4(torch.cat([u4, h4], dim=1)), emb)

        hw_2 = (h2.shape[-2], h2.shape[-1])
        u2 = self._run_block(self.dec_1_2, self.up_1_2(u4, target_hw=hw_2), emb)
        u1 = self._run_block(self.dec_1_1, self.up_1_1(u2, target_hw=(h, w)), emb)

        with torch.amp.autocast(device_type=_device_type(u1), enabled=False):
            u1_fp32 = self.vel_norm(u1.float())
            vel = F.conv2d(
                u1_fp32,
                self.vel_out.weight.float(),
                self.vel_out.bias.float() if self.vel_out.bias is not None else None,
                padding=1,
            )
            if self.mag == "10X" and self.arch_version == "v1":
                vel = 0.72 * vel + 0.28 * _binomial_3x3_smooth(vel)
            return vel

    def integrate_concentration(
        self,
        cond: Dict[str, torch.Tensor],
        nfe: Optional[int] = None,
        z_latent: Optional[torch.Tensor] = None,
        init_eps: Optional[torch.Tensor] = None,
        step_eps_list: Optional[List[torch.Tensor]] = None,
        sigma_lat: Optional[torch.Tensor] = None,
        base_var_od: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        posterior_scale: float = 1.0,
        ctx_feats: Optional[Dict[str, torch.Tensor]] = None,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Integrate Shortcut Stochastic Bridge in FP32 `(C_H, C_E)` space in `nfe` steps (`1..4`).

        Returns `(c1_eff, sigma_lat, base_var_od)` in FP32 (or 4-tuple with `traj` dict when
        `return_trajectory=True`, exposing `c0_init`, `velocities`, `c_raw`, and `ctx_feats`).
        """
        steps = max(1, int(self.default_nfe if nfe is None else nfe))
        p_scale = float(max(0.0, posterior_scale))
        c0_init = (cond["c0_lp"] if (self.arch_version == "v2" and "c0_lp" in cond) else cond["c0_dry"]).float()
        tau = cond["tau_gate"].float()
        bsz, _, h, w = c0_init.shape

        feats = ctx_feats if ctx_feats is not None else self.encode_context(cond)

        if sigma_lat is None or base_var_od is None:
            sig_pred, bv_pred = self.predict_uncertainty_scales(cond, ctx_feats=feats)
            if sigma_lat is None:
                sigma_lat = sig_pred
            if base_var_od is None:
                base_var_od = bv_pred

        if deterministic:
            z_use = None
            c_t = c0_init * tau
        else:
            z_raw = (
                z_latent
                if z_latent is not None
                else self.sample_latent(bsz, (h, w), device=c0_init.device)
            )
            z_use = z_raw * p_scale if p_scale != 1.0 else z_raw
            eps0 = torch.randn_like(c0_init) if init_eps is None else init_eps.to(c0_init.device, dtype=torch.float32)
            # ReSeed-inspired coherent 1/4-scale + smoothed first-step innovation prevents
            # downsampling from attenuating t=0 stochastic posterior dispersion by 16x.
            z_2ch_up = project_latent_to_2ch(z_raw, (h, w))
            eta0 = math.sqrt(0.75) * z_2ch_up + math.sqrt(0.25) * _gaussian_blur_2d(eps0, sigma=1.1)
            c_t = F.relu(c0_init + (0.34 * p_scale) * sigma_lat.float() * eta0) * tau

        c_t0 = c_t
        velocities: List[torch.Tensor] = []
        dt = 1.0 / float(steps)
        for idx in range(steps):
            t_cur = float(idx) * dt
            v_k = self.forward_velocity(
                c_t,
                t=t_cur,
                d=dt,
                cond=cond,
                z_latent=z_use,
                sigma_lat=sigma_lat,
                ctx_feats=feats,
            )
            velocities.append(v_k)
            with torch.amp.autocast(device_type=_device_type(c_t), enabled=False):
                c_next = c_t.float() + dt * tau * v_k.float()
                if (not deterministic) and (idx < steps - 1) and (self.bridge_sigma > 0.0):
                    t_next = float(idx + 1) * dt
                    diff_amp = self.bridge_sigma * p_scale * math.sqrt(max(0.0, dt * t_next * (1.0 - t_next)))
                    if step_eps_list is not None and idx < len(step_eps_list):
                        eps_k = step_eps_list[idx].to(c_t.device, dtype=torch.float32)
                    else:
                        eps_k = torch.randn_like(c_next)
                    c_next = c_next + diff_amp * (0.5 + 1.5 * sigma_lat.float()) * eps_k * tau
                c_t = F.relu(c_next) * tau

        c_raw = c_t
        mg_f = cond["m_glass"].float().clamp(0.0, 1.0)
        mg_lock = (1.0 - mg_f).clamp(0.0, 1.0)
        # Strict clean-glass zero-OD lock on open glass + soft 1-px glass fringe (zero border smudge!)
        if self.arch_version == "v2":
            mg_lock = mg_lock.pow(2) * (mg_f < 0.35).float()
        c_eff = apply_nuclear_cytoplasmic_steric_exclusion(c_raw) * tau * mg_lock

        # Intrinsic hemoglobin Soret/Q-band optical conservation (HC-04): suppress nuclear C_H -> 0
        # and route anucleate extravasated erythrocytes smoothly into eosinophilic C_E.
        m_rbc = cond.get("m_rbc")
        delta_heme = cond.get("delta_heme")
        if m_rbc is not None and delta_heme is not None:
            m_rbc_f = m_rbc.float().clamp(0.0, 1.0)
            dh_f = delta_heme.float().clamp(min=0.0)
            ch_out = c_eff[:, 0:1] * (1.0 - 0.95 * m_rbc_f)
            ce_rbc = m_rbc_f * (2.1 * dh_f).clamp(0.35, 0.95)
            ce_out = torch.maximum(c_eff[:, 1:2], ce_rbc) * tau * mg_lock
            c_eff = torch.cat([ch_out, ce_out], dim=1)

        if return_trajectory:
            return c_eff, sigma_lat, base_var_od, {
                "c_t0": c_t0,
                "c_raw": c_raw,
                "velocities": velocities,
                "ctx_feats": feats,
            }
        return c_eff, sigma_lat, base_var_od

    def sample_posterior_detailed(
        self,
        x_m11: torch.Tensor,
        num_samples: int = 4,
        nfe: Optional[int] = None,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        slide_hw: Optional[Tuple[int, int]] = None,
        posterior_scale: float = 1.0,
        i0_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Draw `K = num_samples` posterior H&E realizations in 1-to-2 NFE steps (batched).

        Supports `ARB-01` Dual-Mode Illumination Readout via optional `i0_override` (default `None`
        uses clinical white-balanced `CTUMP_SLIDE_I0`).

        Returns a rich FP32 dictionary containing:
        - `mean_he_rgb`: `(B, 3, H, W)` in `[0, 1]` synthesized from posterior mean OD.
        - `od_epistemic_variance_map`: `(B, 2, H, W)` per-channel `(Var(C_H), Var(C_E))` >= 0.
        - `hallucination_risk_score`: `(B,)` calibrated scalar hallucination risk in `[0, 1]`.
        - `hallucination_risk_map`: `(B, 1, H, W)` spatial risk map in `[0, 1]`.
        - `mean_conc`: `(B, 2, H, W)` posterior mean `(C_H, C_E)`.
        - `samples_conc`: `(B, K, 2, H, W)` individual posterior OD realizations.
        - `samples_he_rgb`: `(B, K, 3, H, W)` individual `[0, 1]` H&E RGB realizations.
        - `m_glass`, `m_tissue`, `tau_gate`, `sigma_lat`, `base_var_od`.
        """
        was_3d = x_m11.ndim == 3
        xin = x_m11.unsqueeze(0) if was_3d else x_m11
        k_samples = max(2, int(num_samples))
        steps = max(1, int(self.default_nfe if nfe is None else nfe))
        bsz, _, h, w = xin.shape

        cond = extract_physical_gland_conditioning(
            xin, m_glass=m_glass, m_tissue=m_tissue, mag=self.mag, slide_hw=slide_hw
        )
        # Compute E_img context ONCE per image and tile across K draws (K-times faster!)
        ctx_feats = self.encode_context(cond)
        sigma_lat, base_var_od = self.predict_uncertainty_scales(cond, ctx_feats=ctx_feats)

        # Tile conditioning across K draws for single-pass vectorized GPU/CPU execution
        cond_k = {k: v.repeat_interleave(k_samples, dim=0) for k, v in cond.items()}
        ctx_k = (
            {k: v.repeat_interleave(k_samples, dim=0) for k, v in ctx_feats.items()}
            if ctx_feats is not None
            else None
        )
        sigma_lat_k = sigma_lat.repeat_interleave(k_samples, dim=0)
        base_var_k = base_var_od.repeat_interleave(k_samples, dim=0)

        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))

        z_k = self.sample_latent(bsz * k_samples, (h, w), device=xin.device, generator=gen)
        if gen is not None:
            init_eps_k = torch.randn((bsz * k_samples, 2, h, w), generator=gen, dtype=torch.float32).to(xin.device)
            step_eps = [
                torch.randn((bsz * k_samples, 2, h, w), generator=gen, dtype=torch.float32).to(xin.device)
                for _ in range(max(0, steps - 1))
            ]
        else:
            init_eps_k = torch.randn((bsz * k_samples, 2, h, w), device=xin.device, dtype=torch.float32)
            step_eps = [
                torch.randn((bsz * k_samples, 2, h, w), device=xin.device, dtype=torch.float32)
                for _ in range(max(0, steps - 1))
            ]

        c_eff_k, _, _ = self.integrate_concentration(
            cond_k,
            nfe=steps,
            z_latent=z_k,
            init_eps=init_eps_k,
            step_eps_list=step_eps,
            sigma_lat=sigma_lat_k,
            base_var_od=base_var_k,
            deterministic=False,
            posterior_scale=posterior_scale,
            ctx_feats=ctx_k,
        )

        with torch.amp.autocast(device_type=_device_type(xin), enabled=False):
            m_glass_k = cond_k["m_glass"].float()
            i0_k = (
                i0_override.repeat_interleave(k_samples, dim=0)
                if (i0_override is not None and i0_override.ndim == 4 and i0_override.shape[0] == bsz)
                else i0_override
            )
            samples_rgb_flat = self.bl_head.synthesize_from_conc(
                c_eff_k[:, 0:1], c_eff_k[:, 1:2], m_glass=m_glass_k, return_01=True, i0_override=i0_k
            )
            samples_conc = c_eff_k.float().view(bsz, k_samples, 2, h, w)
            samples_he_rgb = samples_rgb_flat.float().view(bsz, k_samples, 3, h, w)

            tau = cond["tau_gate"].float()
            m_glass_f = cond["m_glass"].float()
            m_tissue_f = cond["m_tissue"].float()

            mean_conc = samples_conc.mean(dim=1) * tau  # (B, 2, H, W)
            # Synthesize mean H&E directly in Beer-Lambert OD space to eliminate RGB Jensen blur
            mean_he_rgb = self.bl_head.synthesize_from_conc(
                mean_conc[:, 0:1], mean_conc[:, 1:2], m_glass=m_glass_f, return_01=True, i0_override=i0_override
            )

            # Epistemic OD variance = unbiased Monte Carlo sample variance + calibrated residual variance
            mc_var = samples_conc.var(dim=1, unbiased=True).clamp(min=0.0)
            od_epistemic_variance_map = (mc_var + base_var_od.float()) * tau  # (B, 2, H, W)

            # Spatial hallucination risk combines:
            # (1) Epistemic OD spread across K posterior draws,
            # (2) Chromophore dominance flip disagreement across K draws,
            # (3) Proximity to physical dark-fold stray-light OD ceiling [1.860, 1.667, 1.860].
            total_od_std = torch.sqrt(od_epistemic_variance_map.sum(dim=1, keepdim=True) + 1e-8)
            var_risk = 1.0 - torch.exp(-2.8 * total_od_std)

            h_dom_samples = torch.sigmoid((samples_conc[:, :, 0:1] - samples_conc[:, :, 1:2]) * 6.0)
            dom_disagree = (2.0 * h_dom_samples.std(dim=1, unbiased=False)).clamp(0.0, 1.0)

            od_mean_rgb = self.bl_head.conc_to_rgb_od(
                mean_conc[:, 0:1], mean_conc[:, 1:2], m_glass=m_glass_f, apply_ceiling=False
            )
            ceil_vec = self.bl_head.od_ceiling.float().view(1, 3, 1, 1)
            ceil_prox = ((od_mean_rgb / ceil_vec).amax(dim=1, keepdim=True) - 0.80).clamp(0.0, 1.0) / 0.20
            fold_risk = torch.maximum(ceil_prox.clamp(0.0, 1.0), cond["dark_fold_mask"].float())

            hallucination_risk_map = (
                (0.55 * var_risk + 0.25 * dom_disagree + 0.20 * fold_risk) * tau
            ).clamp(0.0, 1.0)

            # Tissue-weighted scalar hallucination risk score in [0, 1] per image
            tis_w = (m_tissue_f * tau).clamp(0.0, 1.0)
            tis_sum = tis_w.sum(dim=(1, 2, 3))
            has_tissue = tis_sum > 1.0
            raw_score = (hallucination_risk_map * tis_w).sum(dim=(1, 2, 3)) / tis_sum.clamp(min=1.0)
            hallucination_risk_score = torch.where(has_tissue, raw_score, torch.zeros_like(raw_score)).clamp(0.0, 1.0)

        out = {
            "mean_he_rgb": mean_he_rgb,
            "od_epistemic_variance_map": od_epistemic_variance_map,
            "mc_var_od": (mc_var * tau),
            "hallucination_risk_score": hallucination_risk_score,
            "hallucination_risk_map": hallucination_risk_map,
            "mean_conc": mean_conc,
            "samples_conc": samples_conc,
            "samples_he_rgb": samples_he_rgb,
            "m_glass": m_glass_f,
            "m_tissue": m_tissue_f,
            "m_lumen_clean": cond["m_lumen_clean"].float(),
            "m_rbc": cond["m_rbc"].float(),
            "delta_heme": cond["delta_heme"].float(),
            "tau_gate": tau,
            "sigma_lat": sigma_lat.float(),
            "base_var_od": base_var_od.float(),
        }
        if was_3d:
            return {k: v.squeeze(0) for k, v in out.items()}
        return out

    def sample_posterior(
        self,
        x_m11: torch.Tensor,
        num_samples: int = 4,
        nfe: Optional[int] = None,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        slide_hw: Optional[Tuple[int, int]] = None,
        posterior_scale: float = 1.0,
        i0_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw `K=4..8` posterior H&E realizations in 1-to-2 NFE steps per sample.

        Directly returns `(mean_he_rgb, od_epistemic_variance_map, hallucination_risk_score)`.
        """
        res = self.sample_posterior_detailed(
            x_m11,
            num_samples=num_samples,
            nfe=nfe,
            m_glass=m_glass,
            m_tissue=m_tissue,
            seed=seed,
            slide_hw=slide_hw,
            posterior_scale=posterior_scale,
            i0_override=i0_override,
        )
        return (
            res["mean_he_rgb"],
            res["od_epistemic_variance_map"],
            res["hallucination_risk_score"],
        )

    def forward(
        self,
        x_m11: torch.Tensor,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        nfe: Optional[int] = None,
        deterministic: bool = True,
        slide_hw: Optional[Tuple[int, int]] = None,
        i0_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-trajectory forward pass returning `[-1, 1]` FP32 virtual H&E RGB."""
        was_3d = x_m11.ndim == 3
        xin = x_m11.unsqueeze(0) if was_3d else x_m11
        cond = extract_physical_gland_conditioning(
            xin, m_glass=m_glass, m_tissue=m_tissue, mag=self.mag, slide_hw=slide_hw
        )
        c_eff, _, _ = self.integrate_concentration(cond, nfe=nfe, deterministic=deterministic)
        he_m11 = self.bl_head.synthesize_from_conc(
            c_eff[:, 0:1], c_eff[:, 1:2], m_glass=cond["m_glass"], return_01=False, i0_override=i0_override
        )
        return he_m11.squeeze(0) if was_3d else he_m11


class ExponentialMovingAverage:
    """FP32 online EMA wrapper providing stable targets for Frans et al. Shortcut consistency."""

    def __init__(self, model: nn.Module, decay: float = 0.995, warm_started: bool = False) -> None:
        self.decay = float(max(0.0, min(0.9999, decay)))
        self.warm_started = bool(warm_started)
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module, *, fixed_decay: Optional[bool] = None) -> None:
        self.num_updates += 1
        use_fixed = self.warm_started if fixed_decay is None else bool(fixed_decay)
        if use_fixed:
            eff_decay = self.decay
        else:
            eff_decay = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        for p_ema, p_src in zip(self.ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(eff_decay).add_(p_src.detach().float().to(p_ema.device), alpha=1.0 - eff_decay)
        for b_ema, b_src in zip(self.ema_model.buffers(), model.buffers()):
            b_ema.data.copy_(b_src.detach().to(b_ema.device))

    def safe_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.ema_model.state_dict().items()}

    def load_safe_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        num_updates: Optional[int] = None,
    ) -> None:
        self.ema_model.load_state_dict(state_dict, strict=True)
        if num_updates is not None:
            self.num_updates = max(0, int(num_updates))
