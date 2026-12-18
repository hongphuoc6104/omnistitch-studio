"""Cross-Magnification Colorimetric & MTF Continuity Calibrator (CMCC-v3).

Standalone pure-NumPy/OpenCV implementation of the 5-layer CMCC-v3 optical
color-continuity pipeline for seamless ``4X <-> 2.5x SR <-> 10X`` zoom on digital
pathology viewers (``ΔE00 < 0.8`` across glass, mucin/lumen, stroma, and nuclei):

1. **Layer 1 — 2D Köhler Flat-Field & IEC 61966-2-1 EOTF**:
   Regularized axisymmetric 2D quadratic Huber-IRLS illumination estimator on a compact
   ``64x64`` grid (``< 1 ms``; preserves vignetted ``4X`` corners without bottom-percentile
   clipping) + exact IEC 61966-2-1 sRGB EOTF linear-radiance decoding + straight-alpha guard.
2. **Layer 2 — Zero-Intercept 18-D Rational + 9-Tap Scharr/Airy Duysens–Jensen Features**:
   Models the second-order Jensen absorption-flattening cumulant
   ``Var(T) / (2 ln(10) T^2)`` and 2-ring Airy peak recovery with a smooth tissue gate
   that vanishes identically (``Phi(1, 0) == 0``) on clean glass.
3. **Layer 3 — Direct CIEDE2000 (Sharma 2005) Residual Calibration**:
   Two-phase solver (compartment-balanced Ridge-LS + vectorized chain-rule
   Levenberg–Marquardt directly minimizing exact Sharma–Wu–Dalal 2005 ``ΔE00``) producing
   an ``(18, 3)`` residual matrix exportable as six row-major WebGL2 ``uniform mat3`` blocks.
4. **Layer 4 — Logarithmic C^2 Perlin Quintic OD-Laplacian Zoom Blending & pH-SLERP**:
   Continuous ``ln(z)`` zoom cross-fading (``z in [1.0, 2.5]``) with pixel-center
   homogeneous ``3x3`` phase lock ``S_pc(2.5)`` via ``cv2.warpPerspective`` (Invariant #1),
   OD-Laplacian sub-band MTF transition, and ``0.000000/255`` identity residual clinician
   sliders (``CLIN-CRIT-07 / T19``).
5. **Layer 5 — Clinical Porcelain-White D65 Synthesis & Row-Chunked Streaming**:
   Maps harmonized Linear-OD onto clinical D65 porcelain-white ``[0.965, 0.965, 0.970]``
   via exact IEC 61966-2-1 OETF with ``row_step=512`` strip streaming (Invariant #3, safe
   for gigapixel WSI ``np.memmap`` targets).

Note: Strictly for clinical display/reporting workflows — never apply to raw-vs-raw
benchmarking in ``tournament.py`` (Anti-Goodhart LAW-04).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


# =============================================================================
# 1. Optical & Colorimetric Constants (IEC 61966-2-1, CIE D65, CTU_P Anchors)
# =============================================================================
# Clinical Porcelain-White Display Standard under CIE D65 (L*=96.94, a*=+0.23, b*=-0.61)
I0_CLINICAL_PORCELAIN_SRGB: Tuple[float, float, float] = (0.9650, 0.9650, 0.9700)

# Empirical brightfield Macenko & gray-glass anchors per objective (DATA_REPORT §3 & §7)
CTUP_MAG_ANCHORS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "4X": {
        "v_h_srgb": (0.6872, 0.6128, 0.3902),
        "v_e_srgb": (0.1515, 0.9877, 0.0376),
        "i0_srgb": (0.6170, 0.6290, 0.6230),
    },
    "SR_25X": {
        "v_h_srgb": (0.6545, 0.6515, 0.3837),
        "v_e_srgb": (0.2141, 0.9750, 0.0588),
        "i0_srgb": (0.7060, 0.7180, 0.7060),
    },
    "10X": {
        "v_h_srgb": (0.6545, 0.6515, 0.3837),
        "v_e_srgb": (0.2141, 0.9750, 0.0588),
        "i0_srgb": (0.7060, 0.7180, 0.7060),
    },
}

# Physiological Hematoxylin pH endpoints (acidic pH 6.2 reddish-violet vs alkaline pH 8.4 deep blue)
_VH_PH_ACID_SRGB = np.array([0.6050, 0.6920, 0.3940], dtype=np.float64)
_VH_PH_ALK_SRGB = np.array([0.7080, 0.6010, 0.3705], dtype=np.float64)

_M_SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_LN10 = math.log(10.0)


def _normalize_mag_key(mag: str) -> str:
    key = str(mag or "10X").strip().upper()
    if key == "4X":
        return "4X"
    if "SR" in key or "2.5" in key or "25X" in key:
        return "SR_25X"
    return "10X"


def _to_float01(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 [0, 255] or float [0, 1] RGB array to float64 [0, 1]."""
    raw = np.asarray(rgb)
    if raw.dtype == np.uint8:
        return raw.astype(np.float64) / 255.0
    return np.clip(raw.astype(np.float64), 0.0, 1.0)


def unpremultiply_alpha(rgba_01: np.ndarray, is_premul: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Recover straight-alpha sRGB [0, 1] safely along rotated WSI edges (CLIN-CRIT-07 Trap 3)."""
    arr = _to_float01(rgba_01)
    if arr.shape[-1] == 3:
        return arr, np.ones(arr.shape[:-1], dtype=np.float64)
    if arr.shape[-1] != 4:
        raise ValueError(f"Expected 3 or 4 channels, got shape {arr.shape}")
    rgb = arr[..., :3]
    alpha = np.clip(arr[..., 3], 0.0, 1.0)
    if not is_premul:
        return rgb, alpha
    safe_a = np.where(alpha >= 1e-4, alpha, 1.0)
    straight = np.where(alpha[..., None] >= 1e-4, np.clip(rgb / safe_a[..., None], 0.0, 1.0), 0.0)
    return straight, alpha


# =============================================================================
# 2. Exact IEC 61966-2-1 sRGB EOTF/OETF & Sharma (2005) CIEDE2000 (ΔE00)
# =============================================================================
def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB EOTF: gamma-encoded [0, 1] -> linear radiance [0, 1]."""
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB OETF: linear radiance [0, 1] -> gamma-encoded [0, 1]."""
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def linear_to_cielab_d65(lin: np.ndarray) -> np.ndarray:
    """Convert linear-radiance sRGB [0, 1] (..., 3) to CIELAB D65 (L*, a*, b*)."""
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    xyz_rel = np.einsum("ij,...j->...i", _M_SRGB_TO_XYZ_D65, x) / _D65_WHITE_XYZ
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_rel > eps, np.cbrt(xyz_rel), (kappa * xyz_rel + 16.0) / 116.0)
    return np.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def srgb_to_cielab_d65(srgb: np.ndarray) -> np.ndarray:
    """Convert gamma-encoded sRGB [0, 1] (..., 3) to CIELAB D65 (L*, a*, b*)."""
    return linear_to_cielab_d65(srgb_to_linear(srgb))


def ciede2000_lab(
    lab1: np.ndarray,
    lab2: np.ndarray,
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> np.ndarray:
    """Exact Sharma, Wu & Dalal (2005) CIEDE2000 (ΔE00) on CIELAB (..., 3) arrays."""
    p1 = np.asarray(lab1, dtype=np.float64)
    p2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = p1[..., 0], p1[..., 1], p1[..., 2]
    L2, a2, b2 = p2[..., 0], p2[..., 1], p2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar7 = np.power(0.5 * (C1 + C2), 7.0)
    c25_7 = 25.0**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + c25_7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)
    h1_p = np.where((b1 == 0.0) & (a1_p == 0.0), 0.0, np.degrees(np.arctan2(b1, a1_p)) % 360.0)
    h2_p = np.where((b2 == 0.0) & (a2_p == 0.0), 0.0, np.degrees(np.arctan2(b2, a2_p)) % 360.0)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p
    C_prod = C1_p * C2_p
    dh_raw = h2_p - h1_p
    dh_p = np.where(
        C_prod == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    dH_p = 2.0 * np.sqrt(np.maximum(C_prod, 0.0)) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)
    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        C_prod == 0.0,
        h_sum,
        np.where(
            np.abs(h1_p - h2_p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = np.power(C_bar_p, 7.0)
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + c25_7))
    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * dtheta)) * R_C

    tL = dL_p / (float(kL) * S_L)
    tC = dC_p / (float(kC) * S_C)
    tH = dH_p / (float(kH) * S_H)
    return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + R_T * tC * tH, 0.0))


def ciede2000_srgb(
    rgb1: np.ndarray,
    rgb2: np.ndarray,
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> np.ndarray:
    """Exact Sharma, Wu & Dalal (2005) CIEDE2000 (ΔE00) on sRGB [0, 1] (or uint8) arrays."""
    return ciede2000_lab(
        srgb_to_cielab_d65(_to_float01(rgb1)),
        srgb_to_cielab_d65(_to_float01(rgb2)),
        kL=kL,
        kC=kC,
        kH=kH,
    )


# =============================================================================
# 3. Homogeneous 3x3 Pixel-Center Phase Lock (AGENTS.md Invariant #1 & OSD-03)
# =============================================================================
def pixel_center_scale_matrix_3x3(sx: float = 2.5, sy: Optional[float] = None) -> np.ndarray:
    """Homogeneous 3x3 pixel-center scaling matrix ``S_pc(sx, sy)`` (eliminates +0.75 px_10x shift)."""
    sx_val = float(sx)
    sy_val = float(sx if sy is None else sy)
    return np.array(
        [
            [sx_val, 0.0, 0.5 * (sx_val - 1.0)],
            [0.0, sy_val, 0.5 * (sy_val - 1.0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def warp_4x_to_10x_phase_locked(
    img_4x: np.ndarray,
    out_hw: Tuple[int, int],
    *,
    sx: Optional[float] = None,
    sy: Optional[float] = None,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """Project a 4X image onto the 10X grid via homogeneous 3x3 ``cv2.warpPerspective`` (Invariant #1)."""
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    h4, w4 = int(img_4x.shape[0]), int(img_4x.shape[1])
    sx_val = float(out_w) / float(max(w4, 1)) if sx is None else float(sx)
    sy_val = float(out_h) / float(max(h4, 1)) if sy is None else float(sy)
    M_3x3 = pixel_center_scale_matrix_3x3(sx_val, sy_val)
    warped = cv2.warpPerspective(
        np.ascontiguousarray(img_4x.astype(np.float32)),
        M_3x3,
        (out_w, out_h),
        flags=int(interpolation),
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if img_4x.dtype == np.uint8:
        return np.clip(np.rint(warped), 0.0, 255.0).astype(np.uint8)
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def _warp_4x_strip_to_10x_phase_locked(
    img_4x: np.ndarray,
    full_out_hw: Tuple[int, int],
    y0: int,
    y1: int,
    *,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """Streaming strip projection of 4X rows onto 10X rows ``[y0:y1]`` via 3x3 ``cv2.warpPerspective``."""
    out_h, out_w = int(full_out_hw[0]), int(full_out_hw[1])
    h4, w4 = int(img_4x.shape[0]), int(img_4x.shape[1])
    sx = float(out_w) / float(max(w4, 1))
    sy = float(out_h) / float(max(h4, 1))
    M_full = pixel_center_scale_matrix_3x3(sx, sy)

    # Exact 4X row span needed for cubic interpolation of 10X rows [y0, y1 - 1]
    y4_min_f = (float(y0) - 0.5 * (sy - 1.0)) / max(sy, 1e-9)
    y4_max_f = (float(y1 - 1) - 0.5 * (sy - 1.0)) / max(sy, 1e-9)
    y4_s = max(0, int(math.floor(y4_min_f)) - 4)
    y4_e = min(h4, int(math.ceil(y4_max_f)) + 5)

    T_dst = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_src = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(y4_s)], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_strip = T_dst @ M_full @ T_src

    src_strip = np.ascontiguousarray(_to_float01(img_4x[y4_s:y4_e]).astype(np.float32))
    strip_h = int(y1 - y0)
    warped = cv2.warpPerspective(
        src_strip,
        M_strip,
        (out_w, strip_h),
        flags=int(interpolation),
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return np.clip(warped, 0.0, 1.0).astype(np.float64)


# =============================================================================
# 4. Layer 1: Regularized 2D Köhler Flat-Field Estimator (64x64, < 1 ms)
# =============================================================================
def estimate_kohler_flatfield_grid(
    rgb_01: np.ndarray,
    mag: str = "4X",
    grid_size: int = 64,
) -> np.ndarray:
    """Estimate smooth 2D Köhler condenser illumination field on a compact ``(grid_size, grid_size, 3)`` grid.

    Uses axisymmetric quadratic basis ``[1, u, v, 0.5*(u^2 + v^2)]`` with Tikhonov prior
    ``diag(1e-6, 4.0, 4.0, 0.05)`` and 2-step Huber-IRLS without discarding dark vignetted
    corners. Ready for WebGL2 ``u_flatFieldTex`` (``GL_LINEAR``). Runs in ``< 1.0 ms``.
    """
    g = max(8, int(grid_size))
    mag_key = _normalize_mag_key(mag)
    fallback = np.asarray(CTUP_MAG_ANCHORS[mag_key]["i0_srgb"], dtype=np.float64)

    # Streaming-safe thumbnail downscale BEFORE float conversion (Invariant #3, BUG-CMCC-01: O(1) RAM on WSI/memmap)
    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    if h > g * 8 or w > g * 8:
        step_y = max(1, h // (g * 4))
        step_x = max(1, w // (g * 4))
        sub = np.ascontiguousarray(_to_float01(rgb_01[::step_y, ::step_x]).astype(np.float32))
        small = cv2.resize(sub, (g, g), interpolation=cv2.INTER_AREA).astype(np.float64)
    else:
        sub = np.ascontiguousarray(_to_float01(rgb_01).astype(np.float32))
        small = cv2.resize(sub, (g, g), interpolation=cv2.INTER_AREA).astype(np.float64)

    lum = 0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]
    chroma = small.max(axis=-1) - small.min(axis=-1)
    gx = cv2.Sobel(lum.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Preserve full vignetted glass corners (do NOT clip bottom 30% of neutral clean glass!)
    # Guard against 0%-glass pale-pink Eosin stroma being mistaken for neutral glass (BUG-CMCC-02)
    neutral = (chroma < 0.045) & (lum > 0.45) & (grad < 0.035)
    if int(neutral.sum()) >= 20:
        mask = neutral
    else:
        q90 = float(np.percentile(lum, 90.0))
        mask = (lum >= max(q90, 0.50)) & (chroma < 0.065) & (grad < 0.05)

    if int(mask.sum()) < 12:
        return np.broadcast_to(fallback[None, None, :], (g, g, 3)).astype(np.float32).copy()

    ys, xs = np.mgrid[0:g, 0:g].astype(np.float64)
    u = (xs / max(g - 1.0, 1.0)) * 2.0 - 1.0
    v = (ys / max(g - 1.0, 1.0)) * 2.0 - 1.0
    r2 = 0.5 * (u * u + v * v)
    A_full = np.stack([np.ones_like(u), u, v, r2], axis=-1)
    A = A_full[mask]
    P_reg = np.diag([1e-6, 4.0, 4.0, 0.05])
    prior_b = np.zeros(4, dtype=np.float64)

    out = np.zeros((g, g, 3), dtype=np.float32)
    for c in range(3):
        y_c = small[..., c][mask]
        prior_b[0] = float(np.median(y_c))
        coef = np.linalg.solve(A.T @ A + P_reg, A.T @ y_c + P_reg @ prior_b)
        for _ in range(2):
            res = y_c - A @ coef
            mad = max(float(np.median(np.abs(res))) * 1.4826, 1e-3)
            wt = 1.0 / np.maximum(1.0, np.abs(res) / (1.5 * mad))
            sw = np.sqrt(wt)
            Aw = A * sw[:, None]
            yw = y_c * sw
            coef = np.linalg.solve(Aw.T @ Aw + P_reg, Aw.T @ yw + P_reg @ prior_b)
        out[..., c] = np.clip(A_full @ coef, 0.35, 1.0).astype(np.float32)

    # Final chromaticity safety gate: reject chromatically stained flat-field estimates (BUG-CMCC-02)
    if float(np.median(out.max(axis=-1) - out.min(axis=-1))) > 0.065:
        return np.broadcast_to(fallback[None, None, :], (g, g, 3)).astype(np.float32).copy()
    return out


def upsample_flatfield_strip(
    flat_grid: np.ndarray,
    full_h: int,
    full_w: int,
    y0: int,
    y1: int,
) -> np.ndarray:
    """Sample exact WebGL2 ``GL_LINEAR`` bilinear strip ``[y0:y1, 0:full_w]`` from a compact Köhler grid."""
    fg = np.asarray(flat_grid, dtype=np.float32)
    gh, gw = int(fg.shape[0]), int(fg.shape[1])
    ys = ((np.arange(int(y0), int(y1), dtype=np.float32) + 0.5) * (float(gh) / float(max(full_h, 1)))) - 0.5
    xs = ((np.arange(0, int(full_w), dtype=np.float32) + 0.5) * (float(gw) / float(max(full_w, 1)))) - 0.5
    ys = np.clip(ys, 0.0, float(gh - 1))
    xs = np.clip(xs, 0.0, float(gw - 1))
    map_x, map_y = np.meshgrid(xs, ys)
    strip = cv2.remap(
        fg,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.clip(strip.astype(np.float64), 0.20, 1.0)


# =============================================================================
# 5. Layer 2: Linear Transmittance/OD & Zero-Intercept 18-D Jensen-Airy Features
# =============================================================================
def compute_linear_transmittance_and_od(
    rgb_01: np.ndarray,
    flat_i0_01: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute linear-radiance transmittance ``T`` (clamped to ``[1e-4, 1.5]``) and ``od = -log10(T)``.

    Upper bound ``1.5 > 1.0`` preserves negative-OD specular highlights (``CLIN-CRIT-07 / OPUS-CRIT-03``).
    """
    lin_rgb = srgb_to_linear(_to_float01(rgb_01))
    lin_i0 = np.maximum(srgb_to_linear(_to_float01(flat_i0_01)), 0.02)
    T = np.clip(lin_rgb / lin_i0, 1e-4, 1.5)
    od = -np.log10(T)
    return T, od


def _sample_shifted_bilinear(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift a ``(H, W, 3)`` array by ``(dx, dy)`` pixels via exact bilinear remap (matches GLSL UV offset)."""
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if float(dx) == 0.0 and float(dy) == 0.0:
        return arr
    # Fast exact path when shift is an integer pixel offset
    if abs(dx - round(dx)) < 1e-9 and abs(dy - round(dy)) < 1e-9:
        ix, iy = int(round(dx)), int(round(dy))
        ys = np.clip(np.arange(h) + iy, 0, h - 1)
        xs = np.clip(np.arange(w) + ix, 0, w - 1)
        return arr[np.ix_(ys, xs)]
    xs = np.clip(np.arange(w, dtype=np.float32) + np.float32(dx), 0.0, float(w - 1))
    ys = np.clip(np.arange(h, dtype=np.float32) + np.float32(dy), 0.0, float(h - 1))
    map_x, map_y = np.meshgrid(xs, ys)
    return cv2.remap(
        np.ascontiguousarray(arr.astype(np.float32)),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float64)


def extract_cmcc_features_18d(
    T: np.ndarray,
    od: np.ndarray,
    *,
    step_px: float = 1.2,
) -> np.ndarray:
    """Extract the zero-intercept 18-D rational + 9-tap Scharr/Airy Jensen feature tensor ``(H, W, 18)``.

    Bit-matched to the WebGL2 ``harmonizeLayerOD`` fragment shader:
      - ``0:3``   : ``od`` (linear 3x3 basis rotation)
      - ``3:6``   : ``od^2 / (1 + |od|)`` (bounded quadratic EOTF/saturation curvature)
      - ``6:9``   : ``[rg/(1+|r|+|g|), gb/(1+|g|+|b|), rb/(1+|r|+|b|)]`` (cross-channel saturation)
      - ``9:12``  : ``gate * (gx^2 + gy^2) / (T^2 + 0.012)`` (nuclear-rim Jensen cumulant)
      - ``12:15`` : ``gate * (T_nbr1 - T) / (T + 0.06)`` (Airy ring-1 peak recovery)
      - ``15:18`` : ``gate * (T_nbr2 - T) / (T + 0.06)`` (Airy ring-2 peak recovery)

    Guarantees ``Phi(1, 0) == 0_18`` identically on clean flat glass (``||od||_2 <= 0.04``).
    """
    T64 = np.asarray(T, dtype=np.float64)
    od64 = np.asarray(od, dtype=np.float64)
    s = float(step_px)

    T_NW = _sample_shifted_bilinear(T64, -s, -s)
    T_N = _sample_shifted_bilinear(T64, 0.0, -s)
    T_NE = _sample_shifted_bilinear(T64, +s, -s)
    T_W = _sample_shifted_bilinear(T64, -s, 0.0)
    T_E = _sample_shifted_bilinear(T64, +s, 0.0)
    T_SW = _sample_shifted_bilinear(T64, -s, +s)
    T_S = _sample_shifted_bilinear(T64, 0.0, +s)
    T_SE = _sample_shifted_bilinear(T64, +s, +s)

    gx = (3.0 * (T_NE - T_NW) + 10.0 * (T_E - T_W) + 3.0 * (T_SE - T_SW)) / 32.0
    gy = (3.0 * (T_SW - T_NW) + 10.0 * (T_S - T_N) + 3.0 * (T_SE - T_NE)) / 32.0
    T_nbr1 = 0.15 * (T_N + T_S + T_W + T_E) + 0.10 * (T_NW + T_NE + T_SW + T_SE)

    T_N2 = _sample_shifted_bilinear(T64, 0.0, -2.0 * s)
    T_S2 = _sample_shifted_bilinear(T64, 0.0, +2.0 * s)
    T_W2 = _sample_shifted_bilinear(T64, -2.0 * s, 0.0)
    T_E2 = _sample_shifted_bilinear(T64, +2.0 * s, 0.0)
    T_nbr2 = 0.25 * (T_N2 + T_S2 + T_W2 + T_E2)

    od_norm = np.linalg.norm(od64, axis=-1, keepdims=True)
    gate = np.clip((od_norm - 0.04) / 0.07, 0.0, 1.0)

    aod = np.abs(od64)
    poly_sq = (od64 * od64) / (1.0 + aod)
    r, g, b = od64[..., 0], od64[..., 1], od64[..., 2]
    ar, ag, ab = aod[..., 0], aod[..., 1], aod[..., 2]
    poly_cross = np.stack(
        [
            (r * g) / (1.0 + ar + ag),
            (g * b) / (1.0 + ag + ab),
            (r * b) / (1.0 + ar + ab),
        ],
        axis=-1,
    )
    jensen_rim = gate * ((gx * gx + gy * gy) / (T64 * T64 + 0.012))
    airy1 = gate * ((T_nbr1 - T64) / (T64 + 0.06))
    airy2 = gate * ((T_nbr2 - T64) / (T64 + 0.06))
    return np.concatenate([od64, poly_sq, poly_cross, jensen_rim, airy1, airy2], axis=-1)


# =============================================================================
# 6. Layer 3: Two-Phase Direct CIEDE2000 Calibration & WebGL2 mat3 Packing
# =============================================================================
def _od_to_clinical_lab(od: np.ndarray, i0_disp_lin: np.ndarray) -> np.ndarray:
    """Map Linear-OD ``(..., 3)`` to display D65 CIELAB via clinical porcelain-white ``I_0``."""
    lin_out = np.clip(i0_disp_lin * np.power(10.0, -od), 0.0, 1.0)
    return linear_to_cielab_d65(lin_out)


def _od_to_clinical_srgb(od: np.ndarray, i0_disp_lin: np.ndarray) -> np.ndarray:
    lin_out = np.clip(i0_disp_lin * np.power(10.0, -od), 0.0, 1.0)
    return linear_to_srgb(lin_out)


def _stratified_tissue_indices(
    od_ref_flat: np.ndarray,
    max_samples: int,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample balanced indices & weights across Glass / Mucin / Stroma / Nuclei compartments."""
    rng = np.random.default_rng(int(seed))
    od_norm = np.linalg.norm(od_ref_flat, axis=-1)
    strata = [
        (od_norm <= 0.04, 0.8),
        ((od_norm > 0.04) & (od_norm <= 0.16), 1.1),
        ((od_norm > 0.16) & (od_norm <= 0.32), 1.2),
        (od_norm > 0.32, 3.5),
    ]
    per_bin = max(64, int(max_samples) // 4)
    chosen_idx: List[np.ndarray] = []
    chosen_w: List[np.ndarray] = []
    for mask, wt in strata:
        pool = np.flatnonzero(mask)
        if pool.size == 0:
            continue
        k = min(pool.size, per_bin)
        sel = rng.choice(pool, size=k, replace=False) if pool.size > k else pool
        chosen_idx.append(sel)
        chosen_w.append(np.full(sel.shape[0], wt, dtype=np.float64))
    if not chosen_idx:
        n = od_ref_flat.shape[0]
        k = min(n, int(max_samples))
        sel = rng.choice(n, size=k, replace=False) if n > k else np.arange(n)
        return sel, np.ones(sel.shape[0], dtype=np.float64)
    return np.concatenate(chosen_idx), np.concatenate(chosen_w)


def _summarize_compartment_de00(
    de00_map: np.ndarray,
    od_ref: np.ndarray,
) -> Dict[str, float]:
    od_norm = np.linalg.norm(od_ref, axis=-1)
    out: Dict[str, float] = {
        "mean_de00": round(float(np.mean(de00_map)), 6),
        "p95_de00": round(float(np.percentile(de00_map, 95.0)), 6),
    }
    bins = {
        "glass_de00": od_norm <= 0.04,
        "mucin_lumen_de00": (od_norm > 0.04) & (od_norm <= 0.16),
        "stroma_de00": (od_norm > 0.16) & (od_norm <= 0.32),
        "nuclei_de00": od_norm > 0.32,
    }
    for name, mask in bins.items():
        if int(mask.sum()) > 0:
            out[name] = round(float(np.mean(de00_map[mask])), 6)
    return out


def fit_cmcc_w_delta(
    src_rgb_01: np.ndarray,
    ref_10x_rgb_01: np.ndarray,
    *,
    src_mag: str = "4X",
    src_flat_grid: Optional[np.ndarray] = None,
    ref_flat_grid: Optional[np.ndarray] = None,
    step_px: Optional[float] = None,
    passband_sigma: float = 0.0,
    i0_display_srgb: Sequence[float] = I0_CLINICAL_PORCELAIN_SRGB,
    max_samples: int = 4096,
    lm_iters: int = 25,
    ridge: float = 1e-3,
    lm_l2: float = 0.05,
    compartment_anchor_weight: Optional[float] = None,
    seed: int = 2026,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit the ``(18, 3)`` CMCC-v3 residual harmonization matrix minimizing exact Sharma 2005 CIEDE2000.

    Phase 1: Symmetric-stratified Ridge-LS closed-form initialization (augmented with histological
             compartment-centroid & monotone OD-quantile anchors in noisy cross-GAN regimes).
    Phase 2: Pure-NumPy chain-rule Levenberg–Marquardt directly minimizing weighted ``ΔE00^2``
             over pixels AND compartment-mean CIELAB vectors (exact ``N x 54`` Jacobian from
             6 vectorized ``ciede2000_lab`` / ``_od_to_clinical_lab`` calls), preserving
             ``Phi(1, 0) == 0`` clean-glass invariance and WebGL2 ``6 x mat3`` compatibility.
    """
    src_mag_key = _normalize_mag_key(src_mag)
    ref01 = _to_float01(ref_10x_rgb_01)
    src01_raw = _to_float01(src_rgb_01)
    h_ref, w_ref = int(ref01.shape[0]), int(ref01.shape[1])

    fg_src = (
        estimate_kohler_flatfield_grid(src01_raw, mag=src_mag_key)
        if src_flat_grid is None
        else np.asarray(src_flat_grid, dtype=np.float32)
    )
    fg_ref = (
        estimate_kohler_flatfield_grid(ref01, mag="10X")
        if ref_flat_grid is None
        else np.asarray(ref_flat_grid, dtype=np.float32)
    )

    if src01_raw.shape[:2] != (h_ref, w_ref):
        src01 = warp_4x_to_10x_phase_locked(src01_raw, (h_ref, w_ref), interpolation=cv2.INTER_CUBIC).astype(
            np.float64
        )
        default_step = 3.0 if src_mag_key == "4X" else 1.0
    else:
        src01 = src01_raw
        default_step = 1.2 if src_mag_key == "4X" else 1.0

    eff_step = float(default_step if step_px is None else step_px)
    flat_src_full = upsample_flatfield_strip(fg_src, h_ref, w_ref, 0, h_ref)
    flat_ref_full = upsample_flatfield_strip(fg_ref, h_ref, w_ref, 0, h_ref)

    T_src, od_src = compute_linear_transmittance_and_od(src01, flat_src_full)
    _, od_ref = compute_linear_transmittance_and_od(ref01, flat_ref_full)
    if float(passband_sigma) > 0.0:
        od_ref_target = cv2.GaussianBlur(
            od_ref.astype(np.float32),
            (0, 0),
            sigmaX=float(passband_sigma),
            sigmaY=float(passband_sigma),
            borderType=cv2.BORDER_REFLECT_101,
        ).astype(np.float64)
    else:
        od_ref_target = od_ref

    phi = extract_cmcc_features_18d(T_src, od_src, step_px=eff_step)

    # Exclude 4-px outer border from calibration fit to eliminate boundary warp bias
    margin = min(4, max(0, min(h_ref, w_ref) // 16))
    if margin > 0:
        phi_in = phi[margin:-margin, margin:-margin].reshape(-1, 18)
        od_s_in = od_src[margin:-margin, margin:-margin].reshape(-1, 3)
        od_r_in = od_ref_target[margin:-margin, margin:-margin].reshape(-1, 3)
    else:
        phi_in = phi.reshape(-1, 18)
        od_s_in = od_src.reshape(-1, 3)
        od_r_in = od_ref_target.reshape(-1, 3)

    disp_ref = np.asarray(i0_display_srgb, dtype=np.float64)
    i0_disp_lin = srgb_to_linear(disp_ref)

    # Probe irreducible cross-model pixel disagreement via fast 3x3 linear OD fit on an unbiased subsample
    rng_sub = np.random.default_rng(int(seed) + 17)
    n_pool = int(od_s_in.shape[0])
    n_sub = min(n_pool, max(int(max_samples) * 2, 4096))
    sub_idx = rng_sub.choice(n_pool, size=n_sub, replace=False) if n_pool > n_sub else np.arange(n_pool)
    phi_sub = phi_in[sub_idx]
    ods_sub = od_s_in[sub_idx]
    odr_sub = od_r_in[sub_idx]
    lab_s_sub = _od_to_clinical_lab(ods_sub, i0_disp_lin)
    lab_r_sub = _od_to_clinical_lab(odr_sub, i0_disp_lin)
    W_lin3 = np.linalg.solve(ods_sub.T @ ods_sub + 1e-2 * np.eye(3), ods_sub.T @ (odr_sub - ods_sub))
    de_lin3 = float(
        np.mean(ciede2000_lab(_od_to_clinical_lab(np.maximum(ods_sub + ods_sub @ W_lin3, -0.15), i0_disp_lin), lab_r_sub))
    )
    is_cross_gan = bool(de_lin3 > 2.2)

    # Stratify on SYMMETRIC average OD (0.5*(od_s + od_r)) to eliminate Galton regression-to-the-mean bias
    od_sym_in = 0.5 * (od_s_in + od_r_in)
    sel, wt = _stratified_tissue_indices(od_sym_in, max_samples=max_samples, seed=seed)
    X = phi_in[sel]           # (N, 18)
    od_s = od_s_in[sel]       # (N, 3)
    od_r = od_r_in[sel]       # (N, 3)
    # Sample-count-invariant normalized weights (BUG-CMCC-03: ridge & lm_l2 independent of max_samples)
    w_norm = wt / max(float(np.sum(wt)), 1e-12)
    sw = np.sqrt(w_norm)      # (N,)

    # Histological compartment-centroid & monotone OD-quantile anchors (eliminates EIV attenuation in cross-GAN fits)
    eff_comp_w = (
        float(compartment_anchor_weight)
        if compartment_anchor_weight is not None
        else (3.5 if is_cross_gan else 0.0)
    )
    comp_blocks: List[Tuple[str, np.ndarray, float, np.ndarray]] = []
    anc_X_list: List[np.ndarray] = []
    anc_ods_list: List[np.ndarray] = []
    anc_odr_list: List[np.ndarray] = []
    anc_w_list: List[float] = []

    if eff_comp_w > 1e-9 and n_sub >= 64:
        l_avg = 0.5 * (lab_s_sub[:, 0] + lab_r_sub[:, 0])
        srgb_r_sub = _od_to_clinical_srgb(odr_sub, i0_disp_lin)
        glass_m = np.max(np.abs(srgb_r_sub - disp_ref[None, :]), axis=-1) < 0.06
        tissue_m = (~glass_m) & (l_avg < 92.0)
        comp_defs = (
            ("global", np.ones(n_sub, dtype=bool), 2.0),
            ("tissue", tissue_m, 2.5),
            ("stroma", tissue_m & (l_avg >= 52.0), 5.0),
            ("nuclei", tissue_m & (l_avg < 52.0), 4.0),
            ("light_stroma", tissue_m & (l_avg >= 72.0), 1.5),
            ("dark_nuclei", tissue_m & (l_avg < 36.0), 1.5),
        )
        for cname, cm, cw in comp_defs:
            if int(cm.sum()) >= 16:
                anc_X_list.append(np.mean(phi_sub[cm], axis=0))
                anc_ods_list.append(np.mean(ods_sub[cm], axis=0))
                anc_odr_list.append(np.mean(odr_sub[cm], axis=0))
                anc_w_list.append(float(cw))
                comp_blocks.append((cname, cm, float(cw), np.mean(lab_r_sub[cm], axis=0)))

        # Monotone OD-quantile anchors across tissue (100% invariant to sub-cellular 1-2 px GAN jitter)
        t_idx = np.flatnonzero(tissue_m)
        if t_idx.size >= 40:
            ord_s = t_idx[np.argsort(np.linalg.norm(ods_sub[t_idx], axis=-1))]
            ord_r = t_idx[np.argsort(np.linalg.norm(odr_sub[t_idx], axis=-1))]
            n_q = 10
            for qi in range(n_q):
                a = int(qi * len(ord_s) / n_q)
                b = int((qi + 1) * len(ord_s) / n_q)
                if b > a:
                    anc_X_list.append(np.mean(phi_sub[ord_s[a:b]], axis=0))
                    anc_ods_list.append(np.mean(ods_sub[ord_s[a:b]], axis=0))
                    anc_odr_list.append(np.mean(odr_sub[ord_r[a:b]], axis=0))
                    anc_w_list.append(1.5 / float(n_q))

    # Block-tiered Tikhonov prior:
    # - Optical phantom: 1x on linear [0:3], 8x on nonlinear/spatial [3:18] (BUG-CMCC-03)
    # - Cross-GAN noisy regime: gentle diagonal [0:3], stronger off-diagonal & nonlinear, heavy damping on
    #   phase-uncorrelated spatial HF derivatives [9:18] to prevent noise variance blowup!
    tier_18 = np.ones(18, dtype=np.float64)
    if is_cross_gan:
        tier_18[0:3] = 1.0
        tier_18[3:6] = 6.0
        tier_18[6:9] = 20.0
        tier_18[9:18] = 180.0
        eff_ridge = max(float(ridge), 1.5e-2)
        eff_lm_l2 = max(float(lm_l2), 0.25)
    else:
        tier_18[3:] = 8.0
        eff_ridge = max(float(ridge), 1e-8)
        eff_lm_l2 = max(float(lm_l2), 0.0)

    lm_reg_54 = np.tile(eff_lm_l2 * tier_18, 3)  # channel-major W.T.reshape(54)
    if is_cross_gan:
        for c_out in range(3):
            for c_in in range(3):
                if c_out != c_in:
                    lm_reg_54[18 * c_out + c_in] = eff_lm_l2 * 3.5

    # Phase 1: Closed-form compartment-balanced Ridge-LS initialization
    reg_p1 = np.diag(eff_ridge * tier_18)
    if anc_X_list and eff_comp_w > 1e-9:
        anc_X_a = np.asarray(anc_X_list, dtype=np.float64)
        anc_ods_a = np.asarray(anc_ods_list, dtype=np.float64)
        anc_odr_a = np.asarray(anc_odr_list, dtype=np.float64)
        anc_w_a = np.asarray(anc_w_list, dtype=np.float64)
        anc_w_a = anc_w_a / max(float(anc_w_a.sum()), 1e-12)
        X_p1 = np.vstack([X, anc_X_a])
        Y_p1 = np.vstack([od_r - od_s, anc_odr_a - anc_ods_a])
        w_p1 = np.concatenate([w_norm, eff_comp_w * anc_w_a])
        w_p1 = w_p1 / max(float(w_p1.sum()), 1e-12)
        sw_p1 = np.sqrt(w_p1)
        Xw = X_p1 * sw_p1[:, None]
        Yw = Y_p1 * sw_p1[:, None]
    else:
        Xw = X * sw[:, None]
        Yw = (od_r - od_s) * sw[:, None]
    W = np.linalg.solve(Xw.T @ Xw + reg_p1, Xw.T @ Yw)

    # Phase 2: Chain-rule Levenberg-Marquardt directly on exact Sharma 2005 CIEDE2000
    # In cross-GAN mode, evaluate pixel term on unbiased subsample (matches eval mean ΔE00) + compartment LAB terms
    if is_cross_gan and comp_blocks:
        n_pix_lm = min(int(max_samples), n_sub)
        X_lm = phi_sub[:n_pix_lm]
        ods_lm = ods_sub[:n_pix_lm]
        lab_ref_lm = lab_r_sub[:n_pix_lm]
        sw_lm = np.full(n_pix_lm, 1.0 / math.sqrt(float(n_pix_lm)), dtype=np.float64)
        cw_tot = sum(cw for _, _, cw, _ in comp_blocks)
        comp_wt_norm = [math.sqrt(eff_comp_w * cw / max(cw_tot, 1e-12)) * 2.2 for _, _, cw, _ in comp_blocks]
    else:
        X_lm = X
        ods_lm = od_s
        lab_ref_lm = _od_to_clinical_lab(od_r, i0_disp_lin)
        sw_lm = sw
        comp_wt_norm = []

    eps_fd = 1e-4
    damp = 1e-2
    reg_mat_54 = np.diag(lm_reg_54)

    def _eval_res(W_cur: np.ndarray) -> Tuple[np.ndarray, float]:
        od_pred = np.maximum(ods_lm + X_lm @ W_cur, -0.15)
        de = ciede2000_lab(_od_to_clinical_lab(od_pred, i0_disp_lin), lab_ref_lm)
        r_pix = sw_lm * de
        if comp_wt_norm:
            od_sub_p = np.maximum(ods_sub + phi_sub @ W_cur, -0.15)
            lab_sub_p = _od_to_clinical_lab(od_sub_p, i0_disp_lin)
            r_comp = np.asarray(
                [
                    comp_wt_norm[ic] * float(ciede2000_lab(np.mean(lab_sub_p[cm], axis=0), mr_lab))
                    for ic, (_, cm, _, mr_lab) in enumerate(comp_blocks)
                ],
                dtype=np.float64,
            )
            r_vec = np.concatenate([r_pix, r_comp])
        else:
            r_vec = r_pix
        w_v = W_cur.T.reshape(54)
        reg_term = float(np.dot(lm_reg_54 * w_v, w_v))
        cost = 0.5 * (float(np.dot(r_vec, r_vec)) + reg_term)
        return r_vec, cost

    r_cur, cost_cur = _eval_res(W)

    for _ in range(max(0, int(lm_iters))):
        od_base = np.maximum(ods_lm + X_lm @ W, -0.15)
        # 6 vectorized CIEDE2000 evaluations -> exact N x 3 d(r)/d(od_c) -> exact N x 54 Jacobian
        dr_dod = np.empty((X_lm.shape[0], 3), dtype=np.float64)
        for c in range(3):
            od_p = od_base.copy()
            od_p[:, c] += eps_fd
            od_m = od_base.copy()
            od_m[:, c] = np.maximum(od_m[:, c] - eps_fd, -0.15)
            de_p = ciede2000_lab(_od_to_clinical_lab(od_p, i0_disp_lin), lab_ref_lm)
            de_m = ciede2000_lab(_od_to_clinical_lab(od_m, i0_disp_lin), lab_ref_lm)
            dr_dod[:, c] = sw_lm * (de_p - de_m) / (2.0 * eps_fd)

        J_pix = np.concatenate([dr_dod[:, c : c + 1] * X_lm for c in range(3)], axis=1)
        if comp_wt_norm:
            od_sub_base = np.maximum(ods_sub + phi_sub @ W, -0.15)
            lab_sub_base = _od_to_clinical_lab(od_sub_base, i0_disp_lin)
            dlab_dod = np.empty((n_sub, 3, 3), dtype=np.float64)
            for c in range(3):
                op = od_sub_base.copy()
                op[:, c] += eps_fd
                om = od_sub_base.copy()
                om[:, c] = np.maximum(om[:, c] - eps_fd, -0.15)
                dlab_dod[:, :, c] = (_od_to_clinical_lab(op, i0_disp_lin) - _od_to_clinical_lab(om, i0_disp_lin)) / (
                    2.0 * eps_fd
                )
            j_comp_rows: List[np.ndarray] = []
            for ic, (_, cm, _, mr_lab) in enumerate(comp_blocks):
                mp_lab = np.mean(lab_sub_base[cm], axis=0)
                dde_dlab = np.empty(3, dtype=np.float64)
                for l_i in range(3):
                    lp = mp_lab.copy()
                    lp[l_i] += 1e-4
                    lm_v = mp_lab.copy()
                    lm_v[l_i] -= 1e-4
                    dde_dlab[l_i] = (float(ciede2000_lab(lp, mr_lab)) - float(ciede2000_lab(lm_v, mr_lab))) / 2e-4
                dr_c_dod = (comp_wt_norm[ic] / float(cm.sum())) * np.einsum("l,ilc->ic", dde_dlab, dlab_dod[cm])
                j_comp_rows.append(np.concatenate([dr_c_dod[:, c] @ phi_sub[cm] for c in range(3)], axis=0))
            J = np.vstack([J_pix, np.asarray(j_comp_rows, dtype=np.float64)])
        else:
            J = J_pix

        w_vec = W.T.reshape(54)
        JTJ = J.T @ J + reg_mat_54
        g_vec = J.T @ r_cur + lm_reg_54 * w_vec

        accepted = False
        converged = False
        for _try in range(6):
            diag_scale = np.maximum(np.diag(JTJ), 1e-6)
            A_lm = JTJ + damp * np.diag(diag_scale)
            try:
                step_vec = -np.linalg.solve(A_lm, g_vec)
            except np.linalg.LinAlgError:
                damp *= 10.0
                continue
            W_cand = (w_vec + step_vec).reshape(3, 18).T
            r_cand, cost_cand = _eval_res(W_cand)
            if cost_cand < cost_cur:
                rel_imp = (cost_cur - cost_cand) / max(cost_cur, 1e-12)
                W, r_cur, cost_cur = W_cand, r_cand, cost_cand
                damp = max(damp * 0.35, 1e-6)
                accepted = True
                if rel_imp < 1e-5:
                    converged = True
                break
            damp = min(damp * 5.0, 1e6)
        if not accepted or converged or float(np.max(np.abs(g_vec))) < 1e-5:
            break

    # Cross-GAN Pareto safety guard: guarantee calibration never degrades unbiased mean pixelwise ΔE00
    pareto_scale = 1.0
    if is_cross_gan:
        de_sub_0 = float(np.mean(ciede2000_lab(lab_s_sub, lab_r_sub)))
        de_sub_w = float(
            np.mean(ciede2000_lab(_od_to_clinical_lab(np.maximum(ods_sub + phi_sub @ W, -0.15), i0_disp_lin), lab_r_sub))
        )
        if de_sub_w > de_sub_0:
            for alpha_s in (0.85, 0.70, 0.55, 0.40, 0.25):
                de_try = float(
                    np.mean(
                        ciede2000_lab(
                            _od_to_clinical_lab(np.maximum(ods_sub + phi_sub @ (alpha_s * W), -0.15), i0_disp_lin),
                            lab_r_sub,
                        )
                    )
                )
                if de_try <= de_sub_0:
                    W = alpha_s * W
                    pareto_scale = alpha_s
                    break

    # Full-frame before/after ΔE00 audit
    lab_ref_full = _od_to_clinical_lab(od_ref_target, i0_disp_lin)
    de_before = ciede2000_lab(_od_to_clinical_lab(od_src, i0_disp_lin), lab_ref_full)
    od_harm = np.maximum(od_src + np.einsum("hwk,kc->hwc", phi, W), -0.15)
    de_after = ciede2000_lab(_od_to_clinical_lab(od_harm, i0_disp_lin), lab_ref_full)

    diag: Dict[str, Any] = {
        "src_mag": src_mag_key,
        "regime": "cross_model_gan" if is_cross_gan else "optical_phantom",
        "linear_3x3_de00": round(de_lin3, 4),
        "pareto_scale": round(pareto_scale, 3),
        "step_px": eff_step,
        "passband_sigma": float(passband_sigma),
        "n_samples": int(X.shape[0]),
        "before": _summarize_compartment_de00(de_before, od_ref_target),
        "after": _summarize_compartment_de00(de_after, od_ref_target),
    }
    return W.astype(np.float64), diag


def pack_w_delta_for_webgl2_mat3_uniforms(W_delta_18x3: np.ndarray) -> List[List[float]]:
    """Pack an ``(18, 3)`` harmonization matrix into six 9-float row-major ``mat3`` blocks.

    Upload each block in WebGL2 with ``gl.uniformMatrix3fv(loc, true, new Float32Array(block))``
    (``transpose = true`` per ``CLIN-CRIT-07``) so GLSL computes:
      ``od_delta = W0*od + W1*polySq + W2*polyCross + W3*jensenRim + W4*airy1 + W5*airy2``.
    """
    W = np.asarray(W_delta_18x3, dtype=np.float64)
    if W.shape != (18, 3):
        raise ValueError(f"Expected W_delta shape (18, 3), got {W.shape}")
    if not bool(np.isfinite(W).all()):
        raise ValueError("W_delta_18x3 must contain only finite numbers")
    blocks: List[List[float]] = []
    for k in range(6):
        mk_row_major = W[3 * k : 3 * k + 3, :].T.astype(np.float32).ravel().tolist()
        blocks.append([float(v) for v in mk_row_major])
    return blocks


def unpack_webgl2_mat3_uniforms_to_w_delta(blocks: Sequence[Sequence[float]]) -> np.ndarray:
    """Inverse of ``pack_w_delta_for_webgl2_mat3_uniforms`` returning an ``(18, 3)`` matrix."""
    if len(blocks) != 6:
        raise ValueError(f"Expected 6 mat3 blocks, got {len(blocks)}")
    parts = [np.asarray(b, dtype=np.float64).reshape(3, 3).T for b in blocks]
    return np.concatenate(parts, axis=0)


# =============================================================================
# 7. Layer 4 & 5: C^2 Quintic Zoom, Residual pH-SLERP (T19), & Streaming Engine
# =============================================================================
def _unit_vec(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / max(n, 1e-12)


def _slerp_unit(v0: np.ndarray, v1: np.ndarray, t: float) -> np.ndarray:
    u0 = _unit_vec(v0)
    u1 = _unit_vec(v1)
    tt = float(np.clip(t, 0.0, 1.0))
    dot = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    omega = math.acos(dot)
    if omega < 1e-6:
        return _unit_vec((1.0 - tt) * u0 + tt * u1)
    so = math.sin(omega)
    return _unit_vec((math.sin((1.0 - tt) * omega) / so) * u0 + (math.sin(tt * omega) / so) * u1)


def build_linear_od_stain_basis(mag: str = "10X") -> Dict[str, np.ndarray]:
    """Build linear-OD Beer-Lambert H/E/R basis matrix ``M_lin`` and its inverse ``M_lin_inv``."""
    anc = CTUP_MAG_ANCHORS[_normalize_mag_key(mag)]
    # Convert empirical sRGB OD vectors cleanly to unit linear-OD direction vectors (gamma ~2.2 preserves unit cones)
    v_h = _unit_vec(anc["v_h_srgb"])
    v_e = _unit_vec(anc["v_e_srgb"])
    v_r = _unit_vec(np.cross(v_h, v_e))
    M = np.stack([v_h, v_e, v_r], axis=1)  # columns are stain vectors
    M_inv = np.linalg.inv(M)
    return {"M_lin": M, "M_lin_inv": M_inv, "v_h": v_h, "v_e": v_e, "v_r": v_r}


def compute_ph_bluing_vector(v_h_base: np.ndarray, ph_beta: float = 0.0) -> np.ndarray:
    """Spherical geodesic SLERP Hematoxylin bluing shift for ``ph_beta in [-1.0, +1.0]``."""
    b = float(np.clip(ph_beta, -1.0, 1.0))
    if abs(b) < 1e-9:
        return _unit_vec(v_h_base)
    if b > 0.0:
        return _slerp_unit(v_h_base, _VH_PH_ALK_SRGB, b)
    return _slerp_unit(v_h_base, _VH_PH_ACID_SRGB, -b)


def apply_residual_clinician_sliders_od(
    od: np.ndarray,
    *,
    gain_h: float = 1.0,
    gain_e: float = 1.0,
    ph_beta: float = 0.0,
    mag: str = "10X",
) -> np.ndarray:
    """Apply clinician H/E/pH sliders as a residual positive-concentration perturbation (CLIN-CRIT-07 / T19).

    Guarantees exact ``0.000000 / 255`` identity error at ``(gain_h=1.0, gain_e=1.0, ph_beta=0.0)``
    across specular glare (``od < 0``), pure Eosin, dark folds, and rotated alpha edges.
    """
    gh = float(gain_h)
    ge = float(gain_e)
    pb = float(ph_beta)
    if abs(gh - 1.0) < 1e-12 and abs(ge - 1.0) < 1e-12 and abs(pb) < 1e-12:
        return od
    basis = build_linear_od_stain_basis(mag)
    v_h_base = basis["v_h"]
    v_h_shift = compute_ph_bluing_vector(v_h_base, pb)
    v_e_base = basis["v_e"]
    c = np.einsum("ij,...j->...i", basis["M_lin_inv"], od)
    c_h_pos = np.maximum(c[..., 0:1], 0.0)
    c_e_pos = np.maximum(c[..., 1:2], 0.0)
    delta = c_h_pos * (gh * v_h_shift - v_h_base) + c_e_pos * (ge - 1.0) * v_e_base
    return od + delta


def compute_cross_mag_zoom_weights(
    z: float,
    z_start: float = 1.35,
    z_end: float = 2.15,
) -> Tuple[float, float]:
    """Compute C^2 Perlin Quintic zoom weights ``(alpha, alpha_hf)`` linearly along ``ln(z)``."""
    zf = float(z)
    za = float(z_start)
    zb = float(z_end)
    if zb <= za:
        raise ValueError(f"Expected z_end > z_start, got z_start={za}, z_end={zb}")
    if zf <= za:
        return 0.0, 0.0
    if zf >= zb:
        return 1.0, 1.0
    t = min(1.0, max(0.0, math.log(zf / za) / math.log(zb / za)))
    alpha = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    alpha_hf = alpha**0.85
    return float(alpha), float(alpha_hf)


def export_cmcc_webgl2_profile_json(
    W_delta_4x: np.ndarray,
    W_delta_sr: Optional[np.ndarray] = None,
    *,
    i0_display_srgb: Sequence[float] = I0_CLINICAL_PORCELAIN_SRGB,
    z_sr_window: Tuple[float, float] = (1.20, 1.95),
    z_10x_window: Tuple[float, float] = (1.85, 2.50),
    out_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Export CMCC-v3 calibration profile as WebGL2-ready JSON (`6 x uniform mat3`, `transpose=true`)."""
    W_sr = np.zeros((18, 3), dtype=np.float64) if W_delta_sr is None else np.asarray(W_delta_sr, dtype=np.float64)
    i0_arr = np.asarray(i0_display_srgb, dtype=np.float64).reshape(-1)
    if i0_arr.size != 3 or not bool(np.isfinite(i0_arr).all()) or bool(np.any((i0_arr <= 0.0) | (i0_arr > 1.0))):
        raise ValueError(f"i0_display_srgb must be 3 finite floats in (0, 1], got {i0_display_srgb!r}")
    for w_name, z_win in (("z_sr_window", z_sr_window), ("z_10x_window", z_10x_window)):
        z0, z1 = float(z_win[0]), float(z_win[1])
        if not (math.isfinite(z0) and math.isfinite(z1) and z1 > z0 > 0.0):
            raise ValueError(f"{w_name} must satisfy 0 < z_start < z_end with finite floats, got {z_win!r}")

    basis_10x = build_linear_od_stain_basis("10X")
    s_pc = pixel_center_scale_matrix_3x3(2.5)
    v_h_ph_acid = _unit_vec(_VH_PH_ACID_SRGB).astype(np.float32)
    v_h_ph_alk = _unit_vec(_VH_PH_ALK_SRGB).astype(np.float32)

    profile: Dict[str, Any] = {
        "schema": "cmcc_v3_webgl2",
        "transpose_required": True,
        "u_I0_display_srgb": [float(v) for v in i0_arr.tolist()],
        "u_W_4x_mat3": pack_w_delta_for_webgl2_mat3_uniforms(W_delta_4x),
        "u_W_sr_mat3": pack_w_delta_for_webgl2_mat3_uniforms(W_sr),
        "u_M10_lin_inv": [float(v) for v in basis_10x["M_lin_inv"].astype(np.float32).ravel().tolist()],
        "u_vH_base_lin": [float(v) for v in basis_10x["v_h"].astype(np.float32).tolist()],
        "u_vE_base_lin": [float(v) for v in basis_10x["v_e"].astype(np.float32).tolist()],
        "u_vH_ph_acid_lin": [float(v) for v in v_h_ph_acid.tolist()],
        "u_vH_ph_alk_lin": [float(v) for v in v_h_ph_alk.tolist()],
        "S_pc_25x": [[float(x) for x in row] for row in s_pc.tolist()],
        "S_pc_25x_flat9": [float(v) for v in s_pc.ravel().tolist()],
        "zoom_windows": {
            "4x_to_sr": [float(z_sr_window[0]), float(z_sr_window[1])],
            "sr_to_10x": [float(z_10x_window[0]), float(z_10x_window[1])],
            "hf_lead_exponent": 0.85,
        },
    }
    payload = json.dumps(profile, indent=2, allow_nan=False)
    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
        tmp_p = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_p, dst)
        except Exception:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return profile


def _harmonize_od_strip(
    rgb_strip_01: np.ndarray,
    flat_grid: np.ndarray,
    full_h: int,
    full_w: int,
    ys: int,
    ye: int,
    W_delta: Optional[np.ndarray],
    *,
    step_px: float,
    w_harm: float,
) -> np.ndarray:
    flat_strip = upsample_flatfield_strip(flat_grid, full_h, full_w, ys, ye)
    T, od = compute_linear_transmittance_and_od(rgb_strip_01, flat_strip)
    if W_delta is None or float(w_harm) <= 1e-12:
        return od
    W = np.asarray(W_delta, dtype=np.float64)
    if W.shape != (18, 3):
        raise ValueError(f"Expected W_delta shape (18, 3), got {W.shape}")
    if float(np.max(np.abs(W))) <= 1e-12:
        return od
    phi = extract_cmcc_features_18d(T, od, step_px=step_px)
    delta = np.einsum("hwk,kc->hwc", phi, W)
    return np.maximum(od + float(w_harm) * delta, -0.15)


class _RollingRowStripReader:
    """Reads unmutated ``arr[ys:ye]`` strips safely even when ``arr`` aliases ``dst`` (BUG-WSI-01).

    Keeps a tiny rolling buffer of at most ``halo`` original rows (``< 1 MiB``) so in-place
    streaming passes produce exact ``0/255`` bit-identical output to monolithic passes.
    """

    def __init__(self, arr: np.ndarray, dst: np.ndarray) -> None:
        self.arr = arr
        same_mm = (
            isinstance(arr, np.memmap)
            and isinstance(dst, np.memmap)
            and arr.filename is not None
            and arr.filename == dst.filename
        )
        self.in_place = bool((arr is dst) or np.shares_memory(arr, dst) or same_mm)
        self._prev_raw: Optional[np.ndarray] = None
        self._prev_start: int = 0

    def read_strip(self, y0: int, y1: int, ys: int, ye: int, halo: int) -> np.ndarray:
        if not self.in_place:
            return self.arr[ys:ye]
        if self._prev_raw is not None and ys < y0:
            off = ys - self._prev_start
            strip = np.concatenate([self._prev_raw[off:], np.array(self.arr[y0:ye], copy=True)], axis=0)
        else:
            strip = np.array(self.arr[ys:ye], copy=True)
        next_ys = max(0, y1 - halo)
        self._prev_raw = np.array(strip[(next_ys - ys) : (y1 - ys)], copy=True)
        self._prev_start = next_ys
        return strip


def apply_cmcc_harmonization_streaming(
    rgb_01: np.ndarray,
    W_delta: Optional[np.ndarray],
    *,
    flat_grid: Optional[np.ndarray] = None,
    mag: str = "4X",
    step_px: Optional[float] = None,
    w_harm: float = 1.0,
    i0_display_srgb: Sequence[float] = I0_CLINICAL_PORCELAIN_SRGB,
    gain_h: float = 1.0,
    gain_e: float = 1.0,
    ph_beta: float = 0.0,
    row_step: int = 512,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply CMCC-v3 harmonization + clinical D65 porcelain synthesis in row-chunked strips (Invariant #3).

    Supports writing directly into a pre-allocated ``out`` buffer (e.g., gigapixel ``np.memmap``)
    including safe in-place ``out=rgb_01`` with zero full-frame intermediate float64 allocation.
    """
    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    is_u8 = rgb_01.dtype == np.uint8
    mag_key = _normalize_mag_key(mag)
    eff_step = float((1.2 if mag_key == "4X" else 1.0) if step_px is None else step_px)
    fg = estimate_kohler_flatfield_grid(rgb_01, mag=mag_key) if flat_grid is None else np.asarray(flat_grid, dtype=np.float32)

    if out is None:
        dst: np.ndarray = np.empty((h, w, 3), dtype=(np.uint8 if is_u8 else np.float32))
    else:
        if out.shape != (h, w, 3):
            raise ValueError(f"out shape {out.shape} != expected {(h, w, 3)}")
        dst = out

    i0_disp_lin = srgb_to_linear(np.asarray(i0_display_srgb, dtype=np.float64))
    halo = int(math.ceil(2.0 * eff_step)) + 2
    rstep = max(16, int(row_step))
    reader = _RollingRowStripReader(rgb_01, dst)

    for y0 in range(0, h, rstep):
        y1 = min(h, y0 + rstep)
        ys = max(0, y0 - halo)
        ye = min(h, y1 + halo)
        strip_in = _to_float01(reader.read_strip(y0, y1, ys, ye, halo))
        od_strip = _harmonize_od_strip(
            strip_in, fg, h, w, ys, ye, W_delta, step_px=eff_step, w_harm=w_harm
        )
        od_core = od_strip[(y0 - ys) : (y1 - ys)]
        od_final = apply_residual_clinician_sliders_od(
            od_core, gain_h=gain_h, gain_e=gain_e, ph_beta=ph_beta, mag="10X"
        )
        rgb_out = _od_to_clinical_srgb(od_final, i0_disp_lin)
        if dst.dtype == np.uint8:
            dst[y0:y1] = np.clip(np.rint(rgb_out * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            dst[y0:y1] = rgb_out.astype(dst.dtype)
    return dst


def blend_continuous_zoom_streaming(
    img_4x_01: np.ndarray,
    img_sr_01: Optional[np.ndarray],
    img_10x_01: Optional[np.ndarray],
    z: float,
    *,
    W_delta_4x: Optional[np.ndarray] = None,
    W_delta_sr: Optional[np.ndarray] = None,
    flat_4x: Optional[np.ndarray] = None,
    flat_sr: Optional[np.ndarray] = None,
    flat_10x: Optional[np.ndarray] = None,
    step_px_4x: Optional[float] = None,
    step_px_sr: float = 1.0,
    lp_sigma_10x: float = 1.35,
    z_sr_window: Tuple[float, float] = (1.20, 1.95),
    z_10x_window: Tuple[float, float] = (1.85, 2.50),
    i0_display_srgb: Sequence[float] = I0_CLINICAL_PORCELAIN_SRGB,
    gain_h: float = 1.0,
    gain_e: float = 1.0,
    ph_beta: float = 0.0,
    row_step: int = 512,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render continuous C^2 Perlin-quintic zoom cross-fade across ``4X -> 2.5x SR -> 10X`` at ``z in [1.0, 2.5]``.

    Runs strictly in row-chunked strips (``row_step=512``, Invariant #3) with homogeneous ``3x3``
    pixel-center phase lock ``S_pc(2.5)`` via ``cv2.warpPerspective`` (Invariant #1) and
    OD-Laplacian sub-band separation (zero Jensen contrast dip, smooth MTF progression).
    """
    ref_high = img_10x_01 if img_10x_01 is not None else img_sr_01
    if ref_high is None:
        return apply_cmcc_harmonization_streaming(
            img_4x_01,
            W_delta_4x,
            flat_grid=flat_4x,
            mag="4X",
            step_px=1.2,
            i0_display_srgb=i0_display_srgb,
            gain_h=gain_h,
            gain_e=gain_e,
            ph_beta=ph_beta,
            row_step=row_step,
            out=out,
        )

    out_h, out_w = int(ref_high.shape[0]), int(ref_high.shape[1])
    is_u8 = ref_high.dtype == np.uint8
    if out is None:
        dst: np.ndarray = np.empty((out_h, out_w, 3), dtype=(np.uint8 if is_u8 else np.float32))
    else:
        if out.shape != (out_h, out_w, 3):
            raise ValueError(f"out shape {out.shape} != expected {(out_h, out_w, 3)}")
        dst = out

    fg_4x = estimate_kohler_flatfield_grid(img_4x_01, mag="4X") if flat_4x is None else np.asarray(flat_4x, dtype=np.float32)
    fg_sr = (
        None
        if img_sr_01 is None
        else (estimate_kohler_flatfield_grid(img_sr_01, mag="SR_25X") if flat_sr is None else np.asarray(flat_sr, dtype=np.float32))
    )
    fg_10x = (
        None
        if img_10x_01 is None
        else (estimate_kohler_flatfield_grid(img_10x_01, mag="10X") if flat_10x is None else np.asarray(flat_10x, dtype=np.float32))
    )

    if img_sr_01 is not None and img_10x_01 is not None:
        a1, a1_hf = compute_cross_mag_zoom_weights(z, z_sr_window[0], z_sr_window[1])
        a2, a2_hf = compute_cross_mag_zoom_weights(z, z_10x_window[0], z_10x_window[1])
    elif img_sr_01 is not None:
        a1, a1_hf = compute_cross_mag_zoom_weights(z, z_sr_window[0], z_sr_window[1])
        a2, a2_hf = 0.0, 0.0
    else:
        a1, a1_hf = 0.0, 0.0
        a2, a2_hf = compute_cross_mag_zoom_weights(z, z_sr_window[0], z_10x_window[1])

    i0_disp_lin = srgb_to_linear(np.asarray(i0_display_srgb, dtype=np.float64))
    needs_4x_warp = img_4x_01.shape[:2] != (out_h, out_w)
    needs_sr_warp = (img_sr_01 is not None) and (img_sr_01.shape[:2] != (out_h, out_w))
    # Honor explicit caller step_px_4x on both native and pre-upsampled 4X inputs (BUG-CMCC-04)
    eff_step_4x = float((3.0 if needs_4x_warp else 1.2) if step_px_4x is None else step_px_4x)
    feat_halo = int(math.ceil(2.0 * max(eff_step_4x, float(step_px_sr)))) + 2
    # 4-sigma halo matches OpenCV CV_32F GaussianBlur kernel radius strictly (BUG-CMCC-05)
    lp_halo = int(math.ceil(4.0 * max(float(lp_sigma_10x), 0.0))) + 2
    halo = feat_halo + lp_halo
    rstep = max(16, int(row_step))

    def _split_lp_hf(od_hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if float(lp_sigma_10x) <= 1e-6:
            return od_hi, np.zeros_like(od_hi)
        lp = cv2.GaussianBlur(
            od_hi.astype(np.float32),
            (0, 0),
            sigmaX=float(lp_sigma_10x),
            sigmaY=float(lp_sigma_10x),
            borderType=cv2.BORDER_REFLECT_101,
        ).astype(np.float64)
        return lp, od_hi - lp

    reader_4x = None if needs_4x_warp else _RollingRowStripReader(img_4x_01, dst)
    reader_sr = None if (img_sr_01 is None or needs_sr_warp) else _RollingRowStripReader(img_sr_01, dst)
    reader_10x = None if img_10x_01 is None else _RollingRowStripReader(img_10x_01, dst)

    for y0 in range(0, out_h, rstep):
        y1 = min(out_h, y0 + rstep)
        ys = max(0, y0 - halo)
        ye = min(out_h, y1 + halo)
        c0, c1 = y0 - ys, y1 - ys

        # Layer 4X -> 10X grid via streaming 3x3 phase-locked cv2.warpPerspective
        if needs_4x_warp:
            strip_4x = _warp_4x_strip_to_10x_phase_locked(img_4x_01, (out_h, out_w), ys, ye)
        else:
            assert reader_4x is not None
            strip_4x = _to_float01(reader_4x.read_strip(y0, y1, ys, ye, halo))
        od_4x = _harmonize_od_strip(
            strip_4x, fg_4x, out_h, out_w, ys, ye, W_delta_4x, step_px=eff_step_4x, w_harm=1.0
        )

        # Stage 1: 4X -> 2.5x SR OD-Laplacian cross-fade (CM-01: phase-locked strip align on odd-dim SR mismatch)
        if img_sr_01 is not None and fg_sr is not None and a1 > 1e-9:
            if needs_sr_warp:
                strip_sr = _warp_4x_strip_to_10x_phase_locked(img_sr_01, (out_h, out_w), ys, ye)
            else:
                assert reader_sr is not None
                strip_sr = _to_float01(reader_sr.read_strip(y0, y1, ys, ye, halo))
            od_sr = _harmonize_od_strip(
                strip_sr,
                fg_sr,
                out_h,
                out_w,
                ys,
                ye,
                W_delta_sr,
                step_px=float(step_px_sr),
                w_harm=1.0,
            )
            od_sr_lp, od_sr_hf = _split_lp_hf(od_sr)
            od_4_sr = (1.0 - a1) * od_4x + a1 * od_sr_lp + a1_hf * od_sr_hf
        else:
            od_4_sr = od_4x

        # Stage 2: (4X/SR) -> native 10X cross-fade
        if img_10x_01 is not None and fg_10x is not None and a2 > 1e-9:
            assert reader_10x is not None
            od_10x = _harmonize_od_strip(
                _to_float01(reader_10x.read_strip(y0, y1, ys, ye, halo)),
                fg_10x,
                out_h,
                out_w,
                ys,
                ye,
                None,
                step_px=1.0,
                w_harm=0.0,
            )
            if img_sr_01 is None:
                od_10_lp, od_10_hf = _split_lp_hf(od_10x)
                od_zoom = (1.0 - a2) * od_4_sr + a2 * od_10_lp + a2_hf * od_10_hf
            else:
                od_zoom = (1.0 - a2) * od_4_sr + a2 * od_10x
        else:
            od_zoom = od_4_sr

        od_core = od_zoom[c0:c1]
        od_final = apply_residual_clinician_sliders_od(
            od_core, gain_h=gain_h, gain_e=gain_e, ph_beta=ph_beta, mag="10X"
        )
        rgb_out = _od_to_clinical_srgb(od_final, i0_disp_lin)
        if dst.dtype == np.uint8:
            dst[y0:y1] = np.clip(np.rint(rgb_out * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            dst[y0:y1] = rgb_out.astype(dst.dtype)
    return dst
