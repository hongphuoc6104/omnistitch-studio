"""1/8-scale morphological background transmittance estimation and adaptive glass/tissue masks.

Corresponds to Section 3.1 and Eq. (1) of:
"Virtual H&E Staining of Gastrointestinal Biopsies via Unpaired Deep Image Generation".

Provides:
- ``estimate_background_transmittance``: Smooth 1/8-scale morphological background envelope
  ``L_bg(p)`` modeling brightfield illumination shading without altering native pixel pitch.
- ``compute_adaptive_tissue_glass_masks``: Soft glass/tissue segmentation ``(M_glass, M_tis)``
  robust to vignetted brightfield slides.
- ``compute_stray_light_od_ceiling``: Eq. (1) observed optical-density ceiling under
  stray-light leakage ``gamma_sl`` explaining why dense folded tissue saturates.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _as_rgb_01(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {arr.shape}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    out = arr.astype(np.float32)
    if out.size > 0 and float(np.nanmax(out)) > 2.0:
        out = out / 255.0
    return np.clip(out, 0.0, 1.0)


def estimate_background_transmittance(rgb: np.ndarray, downsample: int = 8) -> np.ndarray:
    """Estimate smooth 1/8-scale brightfield luminance envelope ``L_bg(p)`` (Section 3.1)."""
    rgb_01 = _as_rgb_01(rgb)
    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    ds = max(1, int(downsample))
    hs, ws = max(16, h // ds), max(16, w // ds)
    sm = cv2.resize(rgb_01, (ws, hs), interpolation=cv2.INTER_AREA)
    lum_sm = (0.299 * sm[..., 0] + 0.587 * sm[..., 1] + 0.114 * sm[..., 2]).astype(np.float32)
    k = min(15, max(5, (min(hs, ws) // 8) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_sm = cv2.dilate(lum_sm, kernel)
    bg_sm = cv2.GaussianBlur(
        bg_sm, (k | 1, k | 1), sigmaX=max(1.5, k / 3.0), borderType=cv2.BORDER_REPLICATE
    )
    return cv2.resize(bg_sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _replicate_box_pool(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    pad = kernel_size // 2
    return F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), kernel_size=kernel_size, stride=1)


def _morphological_open(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    pad = kernel_size // 2
    eroded = 1.0 - F.max_pool2d(F.pad(1.0 - mask, (pad, pad, pad, pad), mode="replicate"), kernel_size, stride=1)
    dilated = F.max_pool2d(F.pad(eroded, (pad, pad, pad, pad), mode="replicate"), kernel_size, stride=1)
    return dilated


def compute_adaptive_tissue_glass_masks(
    rgb_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute soft ``(M_glass, M_tis)`` masks in ``[0, 1]`` for ``(C, H, W)`` or ``(B, C, H, W)``."""
    was_3d = rgb_01.ndim == 3
    x = rgb_01.unsqueeze(0) if was_3d else rgb_01
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"Expected (3, H, W) or (B, 3, H, W) tensor, got {tuple(rgb_01.shape)}")
    x = x.float().clamp(0.0, 1.0)

    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values

    lum_pad3 = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    lum_3x3 = F.avg_pool2d(lum_pad3, kernel_size=3, stride=1)
    lum_max3 = F.max_pool2d(lum_pad3, kernel_size=3, stride=1)
    lum_min3 = -F.max_pool2d(F.pad(-lum, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    local_range3 = lum_max3 - lum_min3

    lum_mean31 = _replicate_box_pool(lum, kernel_size=31)
    lum_sq31 = _replicate_box_pool(lum * lum, kernel_size=31)
    local_std31 = torch.sqrt(torch.clamp(lum_sq31 - lum_mean31 * lum_mean31, min=0.0) + 1e-8)

    bright_glass = (lum_3x3 > 0.86) & (chroma < 0.075) & (local_range3 < 0.10)
    flat_vignetted_glass = (
        (lum_3x3 > 0.42)
        & (lum_mean31 > 0.44)
        & (local_range3 < 0.065)
        & (local_std31 < 0.032)
        & (chroma < 0.075)
    )
    raw_glass = (bright_glass | flat_vignetted_glass).float()
    opened_tissue = _morphological_open(1.0 - raw_glass, kernel_size=5)
    clean_glass = (1.0 - opened_tissue).clamp(0.0, 1.0)

    m_glass = F.avg_pool2d(
        clean_glass, kernel_size=5, stride=1, padding=2, count_include_pad=False
    ).clamp(0.0, 1.0)
    m_tissue = (1.0 - m_glass).clamp(0.0, 1.0)
    if was_3d:
        return m_glass.squeeze(0), m_tissue.squeeze(0)
    return m_glass, m_tissue


def compute_stray_light_od_ceiling(
    true_od: np.ndarray,
    gamma_sl: float = 0.005,
) -> np.ndarray:
    """Eq. (1): Observed optical density under stray-light fraction ``gamma_sl``.

    ``D_obs = -log10((1 - gamma_sl) * 10^(-D_true) + gamma_sl)``
    Approaches ``-log10(gamma_sl)`` in thick folded tissue where true optical density
    exceeds the dynamic range of an 8-bit brightfield CMOS camera.
    """
    g = float(gamma_sl)
    if not (0.0 <= g < 1.0):
        raise ValueError(f"gamma_sl must lie in [0, 1), got {gamma_sl}")
    d = np.maximum(np.asarray(true_od, dtype=np.float64), 0.0)
    trans = (1.0 - g) * np.power(10.0, -d) + g
    return (-np.log10(np.maximum(trans, 1e-12))).astype(np.float64)
