"""Zero-Retrain Optical Test-Time Boosting & Clinical Trust Map for HE-CUT / 2.5x SR.

Implements empirically validated optical pre-conditioning, Beer-Lambert Optical Density
(OD) $D_4$-equivariant test-time augmentation, and a clinical diagnostic trust map
respecting all 4 CTU_P engineering invariants (homogeneous $3\\times 3$ ``cv2.warpPerspective``,
1:1 native sensor Laplacian clarity, streaming ``np.memmap``/row-chunked I/O, and
Beer-Lambert H&E stain fidelity):

1. ``normalize_source_tho_illumination(img_u8, ...)``:
   Blank-free Huber-IRLS 2D quadratic log-luminance flat-fielding + bounded clean-glass
   lamp chromaticity alignment (handles halogen yellow / LED blue hospital microscopes
   and 21%+ Köhler vignetting while preserving 100% of local tissue Mie scattering contrast).
2. ``od_equivariant_tta_predict(model, tile_bchw, views=4, ...)``:
   Spatially-coherent sharpness-weighted $D_4$/$C_4$ consensus in Beer-Lambert Optical
   Density space (eliminates both RGB-Mean chromatin blur / Jensen H-washout AND naive
   1-px OD-medoid zipper aliasing), returning free epistemic OD disagreement maps.
3. ``compute_optical_trust_map(tho_u8, virtual_he_u8, tta_var=None, ...)``:
   Produces a pixel-level clinical reliability map ``[H, W]`` in ``[0, 1]`` plus a
   JSON-serializable summary covering 1:1 sensor ``focus_quality``, ``fold_saturation_mask``
   (thick/opaque tissue folds), ``dust_scratch_bubble_mask`` (Guard v2 + WSI $3\\times 3$
   borders), and ``epistemic_tta_disagreement`` (plus out-of-H&E-cone residual).
4. ``boosted_infer_fov(...)`` & CLI ``python3 -m tools.vs_methods.he_cut.tt_boost``:
   Streaming tiled end-to-end boosted inference for 1x (4X/10X) and 2.5x SR models.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench.data import (
    VALID_IMAGE_EXTS,
    compute_adaptive_tissue_glass_masks,
    load_native_rgb_01,
)

from .infer import (
    DEFAULT_MAX_RAM_PIXELS,
    _compute_isolated_dust_alpha,
    _resolve_device,
    apply_isolated_micro_dust_lock,
    compute_tile_starts,
    load_generator,
    make_1d_blend_weights,
    resolve_dust_lock_area,
)
from .sota_plugins import tissue_masked_laplacian_var

# Empirical CTU_P 10X_H&E Macenko SVD stain basis (theta_HE = 38.09 deg)
_VH = np.array([0.6545, 0.6515, 0.3837], dtype=np.float64)
_VH = _VH / np.linalg.norm(_VH)
_VE = np.array([0.2141, 0.9750, 0.0588], dtype=np.float64)
_VE = _VE / np.linalg.norm(_VE)
_VR = np.cross(_VH, _VE)
_VR = _VR / np.linalg.norm(_VR)
CTUP_HE_BASIS_INV = np.linalg.inv(np.stack([_VH, _VE, _VR], axis=1)).astype(np.float32)

# Canonical CTU_P neutral gray glass chromaticity ratio (luma-normalized)
DEFAULT_CANONICAL_GLASS_CHROMA: Tuple[float, float, float] = (0.996, 1.005, 0.994)

# CIE Bradford (1985) cone-response & IEC 61966-2-1 sRGB <-> XYZ matrices (BLIND-02 / BLIND-08)
_BRADFORD_M = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ],
    dtype=np.float64,
)
_BRADFORD_MINV = np.linalg.inv(_BRADFORD_M)
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XYZ_TO_SRGB = np.linalg.inv(_SRGB_TO_XYZ)

_VIEW_INDEX_MAP: Dict[int, Tuple[int, ...]] = {
    1: (0,),
    2: (0, 2),                       # {id, rot180}
    4: (0, 1, 2, 3),                 # C4: {id, rot90, rot180, rot270} -> swaps X/Y
    8: (0, 1, 2, 3, 4, 5, 6, 7),     # Full dihedral group D4
}


# =============================================================================
# 0. Linear Radiance IEC EOTF, Bradford 3x3 CAT & Eyepiece / DCT Optics Guards
# =============================================================================
def srgb_to_linear_f32(
    srgb_01: np.ndarray,
    gamma_override: Optional[float] = None,
) -> np.ndarray:
    """Convert sRGB values in ``[0, 1]`` to linear radiance via IEC 61966-2-1 EOTF."""
    x = np.clip(
        np.nan_to_num(np.asarray(srgb_01, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    if gamma_override is not None:
        g = float(gamma_override)
        if not math.isfinite(g) or g < 0.25 or g > 4.0:
            raise ValueError(f"gamma_override must be finite and in [0.25, 4.0], got {gamma_override!r}")
        if abs(g - 2.2) > 0.05:
            return np.power(x, g).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb_f32(
    lin_01: np.ndarray,
    gamma_override: Optional[float] = None,
) -> np.ndarray:
    """Convert linear radiance in ``[0, 1]`` back to display sRGB via IEC 61966-2-1 OETF."""
    x = np.clip(
        np.nan_to_num(np.asarray(lin_01, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    if gamma_override is not None:
        g = float(gamma_override)
        if not math.isfinite(g) or g < 0.25 or g > 4.0:
            raise ValueError(f"gamma_override must be finite and in [0.25, 4.0], got {gamma_override!r}")
        if abs(g - 2.2) > 0.05:
            return np.power(x, 1.0 / g).astype(np.float32)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def compute_bradford_linear_rgb_cat_3x3(
    src_white_lin_rgb: Union[np.ndarray, Sequence[float]],
    tgt_white_lin_rgb: Union[np.ndarray, Sequence[float]] = (1.0, 1.0, 1.0),
    bounds: Tuple[float, float] = (0.25, 6.00),
    strength: float = 1.0,
) -> np.ndarray:
    """Compute a luminance-neutral 3x3 Bradford cone-response CAT matrix in linear RGB.

    Neutralizes severe under-volted tungsten-halogen casts (``2200K-2800K``, where linear
    blue radiance drops ``3x-6x`` below red) without clipping at sRGB diagonal WB limits.
    """
    ws_raw = np.asarray(src_white_lin_rgb, dtype=np.float64).reshape(-1)
    wt_raw = np.asarray(tgt_white_lin_rgb, dtype=np.float64).reshape(-1)
    if ws_raw.size != 3 or wt_raw.size != 3 or not (np.all(np.isfinite(ws_raw)) and np.all(np.isfinite(wt_raw))):
        raise ValueError("src_white_lin_rgb and tgt_white_lin_rgb must be finite 3-element RGB vectors")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
        raise ValueError(f"Invalid Bradford gain bounds {bounds!r}")

    ws = np.clip(ws_raw, 0.015, 4.0)
    wt = np.clip(wt_raw, 0.015, 4.0)
    ys = max(1e-6, float(0.2126729 * ws[0] + 0.7151522 * ws[1] + 0.0721750 * ws[2]))
    yt = max(1e-6, float(0.2126729 * wt[0] + 0.7151522 * wt[1] + 0.0721750 * wt[2]))
    ws_n = ws / ys
    wt_n = wt / yt

    eff_s = float(np.clip(strength, 0.0, 1.0))
    lms_s = _BRADFORD_M @ (_SRGB_TO_XYZ @ ws_n)
    lms_t = _BRADFORD_M @ (_SRGB_TO_XYZ @ wt_n)
    ratio = np.maximum(lms_t, 1e-6) / np.maximum(lms_s, 1e-6)
    gains_lms = np.clip(np.power(ratio, eff_s), lo, hi)

    cat = _XYZ_TO_SRGB @ (_BRADFORD_MINV @ np.diag(gains_lms) @ _BRADFORD_M) @ _SRGB_TO_XYZ
    # Re-normalize so CIE linear luminance at the source white point is strictly invariant
    mapped_w = cat @ ws_n
    y_mapped = float(0.2126729 * mapped_w[0] + 0.7151522 * mapped_w[1] + 0.0721750 * mapped_w[2])
    if math.isfinite(y_mapped) and y_mapped > 1e-6:
        cat = cat / y_mapped
    return cat.astype(np.float32)


def detect_eyepiece_field_stop_mask(
    rgb_01: np.ndarray,
    *,
    obj_mag: float = 10.0,
    eyepiece_fn_mm: float = 20.0,
    pedestal_max_luma: float = 0.16,
    rim_safety_px: int = 14,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Detect circular smartphone/C-mount eyepiece field-stop borders (BLIND-05).

    Catches elevated-pedestal dark circular rings (e.g., mobile ISP black floor
    ``RGB ~ 0.065 > 0.03``) via adaptive center-anchored dark-component extraction,
    algebraic Kasa circle fitting, and exterior circle-IoU verification, while remaining
    immune to rectangular WSI warp triangles and internal dark tissue folds.

    Returns ``(field_stop_mask, info)`` where ``field_stop_mask`` is ``True`` on the
    masked-out circular exterior (+ optical safety rim) and ``False`` inside valid FOV.
    """
    if rgb_01.ndim != 3 or rgb_01.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb_01.shape}")
    if not (math.isfinite(float(obj_mag)) and float(obj_mag) > 0.0):
        raise ValueError(f"obj_mag must be finite and positive, got {obj_mag!r}")
    if not (math.isfinite(float(eyepiece_fn_mm)) and float(eyepiece_fn_mm) > 0.0):
        raise ValueError(f"eyepiece_fn_mm must be finite and positive, got {eyepiece_fn_mm!r}")
    if not (math.isfinite(float(pedestal_max_luma)) and 0.0 < float(pedestal_max_luma) <= 0.5):
        raise ValueError(f"pedestal_max_luma must be in (0, 0.5], got {pedestal_max_luma!r}")
    if int(rim_safety_px) < 0:
        raise ValueError(f"rim_safety_px must be >= 0, got {rim_safety_px!r}")

    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    empty_info: Dict[str, Any] = {
        "is_eyepiece_circle": False,
        "circle_cx_cy_r": None,
        "estimated_mpp_from_fn": None,
        "pedestal_dark_thresh": 0.0,
        "border_frac": 0.0,
        "rim_safety_px": 0.0,
        "circularity": 0.0,
        "circle_iou": 0.0,
    }
    if h < 32 or w < 32:
        return np.zeros((h, w), dtype=bool), empty_info

    is_u8 = rgb_01.dtype == np.uint8
    ds = max(1, min(h, w) // 256)
    hs = min(h, max(64, h // ds)) if h >= 64 else h
    ws = min(w, max(64, w // ds)) if w >= 64 else w
    # O(1)-RAM strided proxy before resize/float32 conversion (AGENTS.md Invariant #3)
    if h * w > 16_000_000 and ds > 1:
        step_y = max(1, h // (hs * 2))
        step_x = max(1, w // (ws * 2))
        sub = np.asarray(rgb_01[::step_y, ::step_x])
        sm_raw = cv2.resize(sub, (ws, hs), interpolation=cv2.INTER_AREA)
    else:
        sm_raw = cv2.resize(np.asarray(rgb_01), (ws, hs), interpolation=cv2.INTER_AREA)
    sm = (
        sm_raw.astype(np.float32) / 255.0
        if is_u8
        else np.clip(
            np.nan_to_num(sm_raw.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
    )

    lum = (0.299 * sm[..., 0] + 0.587 * sm[..., 1] + 0.114 * sm[..., 2]).astype(np.float32)
    mu5 = cv2.blur(lum, (5, 5), borderType=cv2.BORDER_REPLICATE)
    std5 = np.sqrt(np.maximum(cv2.blur(lum * lum, (5, 5), borderType=cv2.BORDER_REPLICATE) - mu5 * mu5, 0.0))

    cy0, cy1 = int(hs * 0.30), max(int(hs * 0.30) + 1, int(hs * 0.70))
    cx0, cx1 = int(ws * 0.30), max(int(ws * 0.30) + 1, int(ws * 0.70))
    # BUG-BLIND-02: anchor pedestal threshold on brightfield illumination (p85 center / p90 full)
    # rather than center median, so dense dark biopsy tissue filling the center FOV never suppresses detection.
    bright_anchor = max(
        float(np.percentile(lum[cy0:cy1, cx0:cx1], 85.0)),
        float(np.percentile(lum, 90.0)),
    )
    dark_thr = min(float(pedestal_max_luma), max(0.035, bright_anchor * 0.28))
    empty_info["pedestal_dark_thresh"] = round(dark_thr, 4)

    cand = ((lum <= dark_thr) & (std5 <= 0.025)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
    border_ids = (
        set(np.unique(labels[0, :]).tolist())
        | set(np.unique(labels[-1, :]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    ) - {0}
    min_comp = max(32, int(0.002 * hs * ws))
    core_sm = np.zeros((hs, ws), dtype=np.uint8)
    for cid in border_ids:
        if int(stats[cid, cv2.CC_STAT_AREA]) >= min_comp:
            core_sm[labels == cid] = 1

    valid_sm = (core_sm == 0).astype(np.uint8)
    dark_corners = (
        int(core_sm[0, 0] > 0)
        + int(core_sm[0, -1] > 0)
        + int(core_sm[-1, 0] > 0)
        + int(core_sm[-1, -1] > 0)
    )
    if float(core_sm.mean()) < 0.06 or int(valid_sm.sum()) < 256 or dark_corners < 2:
        return np.zeros((h, w), dtype=bool), empty_info

    cnts, _ = cv2.findContours(valid_sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((h, w), dtype=bool), empty_info

    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    circularity = (4.0 * math.pi * area) / max(perim * perim, 1.0)
    empty_info["circularity"] = round(circularity, 4)
    if circularity < 0.70 or len(cnt) < 24:
        return np.zeros((h, w), dtype=bool), empty_info

    pts = cnt[:, 0, :].astype(np.float64)
    not_edge = (pts[:, 0] > 2) & (pts[:, 0] < ws - 3) & (pts[:, 1] > 2) & (pts[:, 1] < hs - 3)
    if int(not_edge.sum()) < 20:
        return np.zeros((h, w), dtype=bool), empty_info
    arc = pts[not_edge]

    # Algebraic Kasa circle fit: x^2 + y^2 = 2*cx*x + 2*cy*y + (r^2 - cx^2 - cy^2)
    sol, _, _, _ = np.linalg.lstsq(
        np.column_stack([2.0 * arc[:, 0], 2.0 * arc[:, 1], np.ones(len(arc), dtype=np.float64)]),
        arc[:, 0] ** 2 + arc[:, 1] ** 2,
        rcond=None,
    )
    cx_s, cy_s = float(sol[0]), float(sol[1])
    r_sq = float(sol[2] + cx_s * cx_s + cy_s * cy_s)
    if not (math.isfinite(cx_s) and math.isfinite(cy_s) and math.isfinite(r_sq) and r_sq > 100.0):
        return np.zeros((h, w), dtype=bool), empty_info

    r_s = math.sqrt(r_sq)
    if r_s < 0.18 * float(min(hs, ws)) or r_s > 0.95 * math.hypot(float(hs), float(ws)):
        return np.zeros((h, w), dtype=bool), empty_info
    if not (-0.25 * ws <= cx_s <= 1.25 * ws and -0.25 * hs <= cy_s <= 1.25 * hs):
        return np.zeros((h, w), dtype=bool), empty_info

    med_rad_err = float(np.median(np.abs(np.hypot(arc[:, 0] - cx_s, arc[:, 1] - cy_s) - r_s)))
    if med_rad_err > max(3.5, 0.04 * r_s):
        return np.zeros((h, w), dtype=bool), empty_info

    # Verify fitted circle exterior genuinely matches the border-connected dark ring
    yy_s, xx_s = np.ogrid[0:hs, 0:ws]
    circ_ext_sm = np.hypot(xx_s.astype(np.float64) - cx_s, yy_s.astype(np.float64) - cy_s) >= r_s
    dark_bool = core_sm > 0
    inter = int((circ_ext_sm & dark_bool).sum())
    union = int((circ_ext_sm | dark_bool).sum())
    circle_iou = float(inter) / float(max(1, union))
    empty_info["circle_iou"] = round(circle_iou, 4)
    if circle_iou < 0.65:
        return np.zeros((h, w), dtype=bool), empty_info

    sx, sy = float(w) / float(ws), float(h) / float(hs)
    cx_f = (cx_s + 0.5) * sx - 0.5
    cy_f = (cy_s + 0.5) * sy - 0.5
    r_f = r_s * 0.5 * (sx + sy)
    mpp_fn = (1000.0 * float(eyepiece_fn_mm)) / (float(obj_mag) * max(2.0 * r_f, 1.0))
    eff_rim = max(float(rim_safety_px), 0.04 * r_f) if int(rim_safety_px) > 0 else 0.0

    yy, xx = np.ogrid[0:h, 0:w]
    dist = np.hypot(xx.astype(np.float32) - float(cx_f), yy.astype(np.float32) - float(cy_f))
    field_stop_mask = dist >= max(16.0, float(r_f) - eff_rim)

    info: Dict[str, Any] = {
        "is_eyepiece_circle": True,
        "circle_cx_cy_r": [round(float(cx_f), 2), round(float(cy_f), 2), round(float(r_f), 2)],
        "estimated_mpp_from_fn": round(float(mpp_fn), 4),
        "pedestal_dark_thresh": round(dark_thr, 4),
        "border_frac": round(float(field_stop_mask.mean()), 4),
        "rim_safety_px": round(float(eff_rim), 2),
        "circularity": round(circularity, 4),
        "circle_iou": round(circle_iou, 4),
    }
    return field_stop_mask, info


def compute_dct_clean_laplacian_1to1(
    img: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    blockiness_threshold: float = 1.30,
) -> Dict[str, Any]:
    """Measure 1:1 native sensor Laplacian clarity immune to 8x8 DCT/MJPEG block seams (BLIND-07).

    Strictly obeys AGENTS.md Invariant #2 (native 1:1 sensor pixels, zero downsampling):
    computes ``cv2.Laplacian`` variance exclusively on pure interior ``8x8`` DCT block
    pixels (``y % 8 in {2..5}`` and ``x % 8 in {2..5}``, >= 2 px away from all block
    boundaries) alongside the 8x8 boundary-to-interior step ratio ``dct_blockiness_ratio``.
    """
    if not (math.isfinite(float(blockiness_threshold)) and float(blockiness_threshold) > 0.0):
        raise ValueError(f"blockiness_threshold must be finite and positive, got {blockiness_threshold!r}")
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] == 3:
        is_u8 = arr.dtype == np.uint8
        f64 = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(f64)):
            raise ValueError("Input image contains non-finite values")
        if not is_u8 and float(f64.max()) <= 1.0 + 1e-4 and float(f64.min()) >= -1e-4:
            f64 = f64 * 255.0
        gray = 0.299 * f64[..., 0] + 0.587 * f64[..., 1] + 0.114 * f64[..., 2]
    elif arr.ndim == 2:
        is_u8 = arr.dtype == np.uint8
        gray = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(gray)):
            raise ValueError("Input image contains non-finite values")
        if not is_u8 and float(gray.max()) <= 1.0 + 1e-4 and float(gray.min()) >= -1e-4:
            gray = gray * 255.0
    else:
        raise ValueError(f"Expected 2D grayscale or (H, W, 3) RGB image, got shape {arr.shape}")

    h, w = int(gray.shape[0]), int(gray.shape[1])
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (h, w):
            raise ValueError(f"Mask shape {m.shape} does not match image {(h, w)}")
        valid = m.copy()
    else:
        valid = np.ones((h, w), dtype=bool)

    if h < 8 or w < 8:
        return {
            "dct_clean_lap_var_1to1": 0.0,
            "raw_lap_var_1to1": 0.0,
            "dct_blockiness_ratio": 1.0,
            "dct_compression_artifact_detected": False,
            "dct_grid_phase_yx": [7, 7],
            "lap_inflation_ratio": 1.0,
            "interior_pixel_count": 0,
            "seam_mean_step": 0.0,
            "interior_mean_step": 0.0,
        }

    # Exclude 1-px outer image border so replicate padding never biases Laplacian variance
    valid[0, :] = False
    valid[-1, :] = False
    valid[:, 0] = False
    valid[:, -1] = False

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    raw_lap_var = float(np.var(lap[valid])) if int(valid.sum()) >= 16 else 0.0

    # BUG-BLIND-01: auto-detect 8x8 DCT grid phase per axis (crop/ROI phase-invariant,
    # e.g. 384x384 center crops of 1080p where (1080-384)//2 = 348 -> 348 % 8 == 4).
    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    vx = valid[:, 1:] & valid[:, :-1]
    cx_mod = np.arange(w - 1) % 8
    px = 7
    best_sx = -1.0
    for p in range(8):
        mp = vx & (cx_mod == p)[None, :]
        if int(mp.sum()) >= 16:
            mv = float(dx[mp].mean())
            if mv > best_sx:
                best_sx = mv
                px = p

    dy = np.abs(gray[1:, :] - gray[:-1, :])
    vy = valid[1:, :] & valid[:-1, :]
    ry_mod = np.arange(h - 1) % 8
    py = 7
    best_sy = -1.0
    for p in range(8):
        mp = vy & (ry_mod == p)[:, None]
        if int(mp.sum()) >= 16:
            mv = float(dy[mp].mean())
            if mv > best_sy:
                best_sy = mv
                py = p

    # Interior 8x8 block pixels strictly >= 2 px away from detected seams at px (between px and px+1) and py
    y_rel = (np.arange(h) - (py + 1)) % 8
    x_rel = (np.arange(w) - (px + 1)) % 8
    interior_8x8 = ((y_rel >= 2) & (y_rel <= 5))[:, None] & ((x_rel >= 2) & (x_rel <= 5))[None, :]
    interior_valid = valid & interior_8x8
    n_int = int(interior_valid.sum())
    dct_clean_lap_var = float(np.var(lap[interior_valid])) if n_int >= 16 else raw_lap_var

    # 8x8 seam vs interior first-order luminance step ratio (B_8x8) aligned to (py, px)
    cx_rel = (cx_mod - px) % 8
    sx_mask = vx & (cx_rel == 0)[None, :]
    ix_mask = vx & ((cx_rel >= 2) & (cx_rel <= 6))[None, :]

    ry_rel = (ry_mod - py) % 8
    sy_mask = vy & (ry_rel == 0)[:, None]
    iy_mask = vy & ((ry_rel >= 2) & (ry_rel <= 6))[:, None]

    seam_sum = float(dx[sx_mask].sum()) + float(dy[sy_mask].sum())
    seam_cnt = int(sx_mask.sum()) + int(sy_mask.sum())
    int_sum = float(dx[ix_mask].sum()) + float(dy[iy_mask].sum())
    int_cnt = int(ix_mask.sum()) + int(iy_mask.sum())

    mean_seam = seam_sum / float(seam_cnt) if seam_cnt >= 16 else 0.0
    mean_int = int_sum / float(int_cnt) if int_cnt >= 16 else 0.0
    if seam_cnt < 16 or int_cnt < 16 or (mean_seam <= 1e-4 and mean_int <= 1e-4):
        blockiness_ratio = 1.0
    else:
        blockiness_ratio = float((mean_seam + 1e-3) / (mean_int + 1e-3))

    is_blocked = bool(blockiness_ratio >= float(blockiness_threshold) and mean_seam >= 0.25)
    lap_inflation = float(raw_lap_var / max(dct_clean_lap_var, 1e-6)) if raw_lap_var > 1e-6 else 1.0

    return {
        "dct_clean_lap_var_1to1": round(dct_clean_lap_var, 4),
        "raw_lap_var_1to1": round(raw_lap_var, 4),
        "dct_blockiness_ratio": round(blockiness_ratio, 4),
        "dct_compression_artifact_detected": is_blocked,
        "dct_grid_phase_yx": [int(py), int(px)],
        "lap_inflation_ratio": round(lap_inflation, 4),
        "interior_pixel_count": n_int,
        "seam_mean_step": round(mean_seam, 4),
        "interior_mean_step": round(mean_int, 4),
    }


# =============================================================================
# 1. WSI 3x3 Border Detection & Illumination-Matched Source THÔ Normalization
# =============================================================================
def detect_wsi_warp_border_mask(
    rgb_01: np.ndarray,
    black_thresh: float = 0.03,
    white_thresh: float = 0.975,
    flat_std_thresh: float = 0.002,
    flat_chroma_thresh: float = 0.012,
    bevel_px: int = 3,
    min_region_px: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect border-connected 3x3 warped WSI padding triangles (black, white, constant gray)."""
    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    mx = rgb_01.max(axis=2)
    mn = rgb_01.min(axis=2)
    chroma = mx - mn
    lum = (0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2]).astype(np.float32)

    mu3 = cv2.blur(lum, (3, 3), borderType=cv2.BORDER_REPLICATE)
    sq3 = cv2.blur(lum * lum, (3, 3), borderType=cv2.BORDER_REPLICATE)
    std3 = np.sqrt(np.maximum(sq3 - mu3 * mu3, 0.0))

    is_black = mx <= float(black_thresh)
    is_white = mn >= float(white_thresh)
    is_synth_gray = (std3 <= float(flat_std_thresh)) & (chroma <= float(flat_chroma_thresh))
    cand = (is_black | is_white | is_synth_gray).astype(np.uint8)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
    if n_lbl <= 1:
        empty = np.zeros((h, w), dtype=bool)
        return empty, empty

    border_ids = (
        set(np.unique(labels[0, :]).tolist())
        | set(np.unique(labels[-1, :]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    )
    border_ids.discard(0)

    core = np.zeros((h, w), dtype=np.uint8)
    for cid in border_ids:
        if int(stats[cid, cv2.CC_STAT_AREA]) < int(min_region_px):
            continue
        comp = labels == cid
        is_bw_comp = bool((is_black[comp] | is_white[comp]).mean() > 0.5)
        if not is_bw_comp and float(lum[comp].std()) > 0.004:
            continue
        core[comp] = 1

    if not bool(core.any()):
        empty = np.zeros((h, w), dtype=bool)
        return empty, empty

    bp = max(0, int(bevel_px))
    if bp > 0:
        bk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bp + 1, 2 * bp + 1))
        dilated = cv2.dilate(core, bk, iterations=1) > 0
    else:
        dilated = core > 0
    return core > 0, dilated


def prefill_wsi_warp_borders(
    rgb_01: np.ndarray,
    border_dilated: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pre-fill dilated 3x3 WSI border wedges with neutral slide glass RGB before generator."""
    if not bool(border_dilated.any()):
        return rgb_01.copy(), np.array([0.70, 0.70, 0.70], dtype=np.float32)
    valid = ~border_dilated
    t = torch.from_numpy(np.ascontiguousarray(rgb_01.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        mg_t, _ = compute_adaptive_tissue_glass_masks(t)
    glass_valid = (mg_t[0, 0].cpu().numpy() > 0.75) & valid
    if int(glass_valid.sum()) >= 50:
        fill_rgb = np.median(rgb_01[glass_valid], axis=0).astype(np.float32)
    elif bool(valid.any()):
        fill_rgb = np.percentile(rgb_01[valid], 85, axis=0).astype(np.float32)
    else:
        fill_rgb = np.array([0.70, 0.70, 0.70], dtype=np.float32)
    out = rgb_01.copy()
    out[border_dilated] = fill_rgb
    return out, fill_rgb


def _estimate_clean_glass_mask_proxy(
    sm_01: np.ndarray,
    valid_mask_sm: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Detect eroded clean exterior glass on a downsampled proxy image (lamp-tint resilient)."""
    hs, ws = int(sm_01.shape[0]), int(sm_01.shape[1])
    t_sm = torch.from_numpy(np.ascontiguousarray(sm_01.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        mg_t, _ = compute_adaptive_tissue_glass_masks(t_sm)
    mg = mg_t[0, 0].cpu().numpy()
    ek = 5 if min(hs, ws) >= 160 else 3
    glass = cv2.erode((mg > 0.85).astype(np.uint8), np.ones((ek, ek), np.uint8)) > 0
    if valid_mask_sm is not None:
        glass &= valid_mask_sm

    # Fallback for strongly tinted hospital lamps (e.g., 3200K halogen yellow or cool blue LED)
    # where high background chroma causes adaptive chroma gate to miss bright uniform glass.
    if float(glass.mean()) < 0.03:
        lum = (0.299 * sm_01[..., 0] + 0.587 * sm_01[..., 1] + 0.114 * sm_01[..., 2]).astype(np.float32)
        mu5 = cv2.blur(lum, (5, 5), borderType=cv2.BORDER_REPLICATE)
        sq5 = cv2.blur(lum * lum, (5, 5), borderType=cv2.BORDER_REPLICATE)
        std5 = np.sqrt(np.maximum(sq5 - mu5 * mu5, 0.0))
        valid_flat = valid_mask_sm if valid_mask_sm is not None else np.ones((hs, ws), dtype=bool)
        if bool(valid_flat.any()):
            l_q70 = float(np.percentile(lum[valid_flat], 70))
            s_q40 = min(0.035, max(0.012, float(np.percentile(std5[valid_flat], 40)) * 1.8))
            cv5 = std5 / np.maximum(mu5, 0.05)
            cand = valid_flat & (lum >= max(0.28, l_q70 * 0.80)) & (std5 <= s_q40) & (cv5 <= 0.050)
            cand_eroded = cv2.erode(cand.astype(np.uint8), np.ones((ek, ek), np.uint8)) > 0
            if int(cand_eroded.sum()) >= 48:
                glass = cand_eroded
    return glass


def resolve_target_luma(mag: Optional[str] = None, target_luma: Optional[float] = None) -> float:
    """Resolve magnification-matched working-point glass luminance (4X/SR -> 0.62, 10X -> 0.72)."""
    if target_luma is not None:
        return float(target_luma)
    if mag is None:
        return 0.69
    m = str(mag).strip().upper()
    if m.startswith("4X") or "SR" in m:
        return 0.62
    if m.startswith("10X"):
        return 0.72
    return 0.69


def normalize_source_tho_illumination(
    img_u8: np.ndarray,
    *,
    mag: Optional[str] = None,
    target_luma: Optional[float] = None,
    target_glass_chroma: Tuple[float, float, float] = DEFAULT_CANONICAL_GLASS_CHROMA,
    wb_strength: float = 1.0,
    gain_min: float = 0.65,
    gain_max: float = 1.45,
    wb_gain_bounds: Tuple[float, float] = (0.72, 1.38),
    use_bradford_halogen_cat: bool = True,
    bradford_bounds: Tuple[float, float] = (0.25, 6.00),
    proxy_ds: int = 8,
    ridge: float = 1e-2,
    min_glass_frac: float = 0.03,
    valid_mask: Optional[np.ndarray] = None,
    out: Optional[np.ndarray] = None,
    allow_dry_mie_wb_fallback: bool = True,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Flatten 2D quadratic vignette + adaptively align glass white balance on source THÔ.

    Uses blank-free Huber-IRLS 2D quadratic log-luminance fitting strictly on eroded clean
    glass plus a spatially-constant, luminance-neutral lamp chromaticity gain so halogen
    yellow / LED blue microscope drift is neutralized while preserving 100% of local tissue
    Mie scattering contrast. When severe warm halogen or narrowband lamp cast exceeds
    standard sRGB diagonal bounds (e.g., under-volted ``2200K-2800K`` halogen, BLIND-02/08),
    automatically upgrades to linear-radiance IEC EOTF + 3x3 Bradford cone-response CAT.
    When ``glass_frac < min_glass_frac`` (e.g. 100% dense tissue), activates the Rank-1
    Dry-Tissue Achromatic Mie Ray WB fallback whenever significant lamp chromaticity cast
    is detected. Supports caller-supplied disk-backed ``out`` memmap.
    """
    if img_u8.ndim != 3 or img_u8.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {img_u8.shape}")

    eff_target_luma = resolve_target_luma(mag=mag, target_luma=target_luma)
    is_u8 = img_u8.dtype == np.uint8
    h, w = int(img_u8.shape[0]), int(img_u8.shape[1])

    eff_ds = min(max(1, int(proxy_ds)), max(1, min(h, w) // 128))
    hs = max(32, h // eff_ds)
    ws = max(32, w // eff_ds)
    # Build proxy directly without full-res float32 allocation (AGENTS.md Invariant #3)
    if h * w > 16_000_000 and eff_ds > 1:
        step_y = max(1, h // (hs * 2))
        step_x = max(1, w // (ws * 2))
        sub = np.asarray(img_u8[::step_y, ::step_x])
        sm_raw = cv2.resize(sub, (ws, hs), interpolation=cv2.INTER_AREA)
    else:
        sm_raw = cv2.resize(np.asarray(img_u8), (ws, hs), interpolation=cv2.INTER_AREA)
    sm = (
        sm_raw.astype(np.float32) / 255.0
        if is_u8
        else np.clip(
            np.nan_to_num(sm_raw.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
    )
    vm_sm = (
        cv2.resize(valid_mask.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0
        if valid_mask is not None
        else None
    )

    glass = _estimate_clean_glass_mask_proxy(sm, valid_mask_sm=vm_sm)
    glass_frac = float(glass.mean())
    lum = (0.299 * sm[..., 0] + 0.587 * sm[..., 1] + 0.114 * sm[..., 2]).astype(np.float64)

    if glass_frac < float(min_glass_frac) or int(glass.sum()) < 48:
        wb_fb = np.ones(3, dtype=np.float32)
        fb_mode = "identity"
        wb_adapt_mode = "identity"
        cat_fb: Optional[np.ndarray] = None
        eff_wb = float(np.clip(wb_strength, 0.0, 1.0))
        if allow_dry_mie_wb_fallback and eff_wb > 1e-6:
            # Rank-1 Dry-Tissue Achromatic Mie Ray WB (CARBON §3.2(3)):
            # Smooth interior dry tissue has near-zero pigment absorption -> median RGB ratio reveals pure lamp tint.
            gx = cv2.Sobel(lum.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(lum.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            grad = np.hypot(gx, gy)
            g_thr = float(np.percentile(grad, 65.0))
            interior = (lum >= 0.16) & (lum <= 0.90) & (grad <= max(g_thr, 1e-3))
            if vm_sm is not None:
                interior &= vm_sm
            if int(interior.sum()) >= 64:
                med_rgb = np.median(sm[interior], axis=0).astype(np.float64)
                med_lum = max(0.05, float(0.299 * med_rgb[0] + 0.587 * med_rgb[1] + 0.114 * med_rgb[2]))
                cur_chroma = np.clip(med_rgb / med_lum, 0.18, 2.50)
                tgt_arr = np.asarray(target_glass_chroma, dtype=np.float64)
                tgt_lum = max(0.05, float(0.299 * tgt_arr[0] + 0.587 * tgt_arr[1] + 0.114 * tgt_arr[2]))
                tgt_chroma = tgt_arr / tgt_lum
                # Activate only on genuine lamp color cast (preserves bit-exact identity on neutral dense crops)
                if float(np.max(np.abs(cur_chroma - tgt_chroma))) > 0.04:
                    raw_wb = np.power(tgt_chroma / cur_chroma, eff_wb)
                    lo_wb, hi_wb = float(wb_gain_bounds[0]), float(wb_gain_bounds[1])
                    chroma_span = float(med_rgb.max() - med_rgb.min())
                    severe_cast = bool(
                        use_bradford_halogen_cat
                        and (float(raw_wb.min()) < lo_wb or float(raw_wb.max()) > hi_wb or chroma_span > 0.18)
                    )
                    if severe_cast:
                        src_lin = srgb_to_linear_f32(med_rgb.astype(np.float32))
                        tgt_srgb_ref = np.clip(tgt_chroma * med_lum, 0.02, 1.0).astype(np.float32)
                        tgt_lin = srgb_to_linear_f32(tgt_srgb_ref)
                        cat_fb = compute_bradford_linear_rgb_cat_3x3(
                            src_lin, tgt_lin, bounds=bradford_bounds, strength=eff_wb
                        )
                        mapped_srgb = linear_to_srgb_f32(np.clip(cat_fb @ src_lin, 0.0, 1.0))
                        wb_fb = (mapped_srgb / np.maximum(med_rgb.astype(np.float32), 1e-4)).astype(np.float32)
                        wb_adapt_mode = "bradford_linear_cat"
                    else:
                        wb_c = np.clip(raw_wb, lo_wb, hi_wb)
                        wb_lum = max(0.05, float(0.299 * wb_c[0] + 0.587 * wb_c[1] + 0.114 * wb_c[2]))
                        wb_fb = np.clip(wb_c / wb_lum, lo_wb, hi_wb).astype(np.float32)
                        wb_adapt_mode = "srgb_diag_wb"
                    fb_mode = "rank1_dry_mie_wb"

        info = {
            "valid_anchor": False,
            "wb_fallback_mode": fb_mode,
            "wb_adaptation_mode": wb_adapt_mode,
            "bradford_cat_3x3": (
                [[round(float(v), 5) for v in row] for row in cat_fb.tolist()]
                if cat_fb is not None
                else None
            ),
            "clean_glass_frac": round(glass_frac, 4),
            "vignette_drop_pct": 0.0,
            "wb_gains": [round(float(x), 4) for x in wb_fb],
            "target_luma": float(eff_target_luma),
            "coeffs": [math.log(max(float(eff_target_luma), 1e-4)), 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        if fb_mode == "rank1_dry_mie_wb":
            dst_fb = out if out is not None else np.empty((h, w, 3), dtype=(np.uint8 if is_u8 else np.float32))
            cat_fb_t = cat_fb.T.copy() if cat_fb is not None else None
            for rs in range(0, h, 512):
                re = min(h, rs + 512)
                blk_01 = (
                    np.asarray(img_u8[rs:re], dtype=np.float32) / 255.0
                    if is_u8
                    else np.clip(np.asarray(img_u8[rs:re], dtype=np.float32), 0.0, 1.0)
                )
                if cat_fb_t is not None:
                    lin_blk = srgb_to_linear_f32(blk_01)
                    adj = linear_to_srgb_f32(np.clip(lin_blk @ cat_fb_t, 0.0, 1.0))
                else:
                    adj = np.clip(blk_01 * wb_fb[None, None, :], 0.0, 1.0)
                if is_u8:
                    dst_fb[rs:re] = np.clip(adj * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                else:
                    dst_fb[rs:re] = adj.astype(np.float32)
            res_out = dst_fb
        elif out is not None:
            for rs in range(0, h, 512):
                re = min(h, rs + 512)
                out[rs:re] = img_u8[rs:re]
            res_out = out
        else:
            res_out = np.array(img_u8, copy=True)
        return (res_out, info) if return_info else res_out

    # 1) Determine whether severe lamp cast warrants linear-radiance Bradford 3x3 CAT (BLIND-02/08)
    wb_gains = np.ones(3, dtype=np.float32)
    wb_adapt_mode = "identity"
    cat_mat: Optional[np.ndarray] = None
    eff_wb = float(np.clip(wb_strength, 0.0, 1.0))
    if eff_wb > 1e-6:
        glass_rgb_med = np.median(sm[glass], axis=0).astype(np.float64)
        glass_lum = max(0.05, float(0.299 * glass_rgb_med[0] + 0.587 * glass_rgb_med[1] + 0.114 * glass_rgb_med[2]))
        cur_chroma = np.clip(glass_rgb_med / glass_lum, 0.18, 2.50)
        tgt_arr = np.asarray(target_glass_chroma, dtype=np.float64)
        tgt_lum = max(0.05, float(0.299 * tgt_arr[0] + 0.587 * tgt_arr[1] + 0.114 * tgt_arr[2]))
        tgt_chroma = tgt_arr / tgt_lum
        raw_wb = np.power(tgt_chroma / cur_chroma, eff_wb)
        lo_wb, hi_wb = float(wb_gain_bounds[0]), float(wb_gain_bounds[1])
        glass_chroma_span = float(glass_rgb_med.max() - glass_rgb_med.min())
        severe_cast = bool(
            use_bradford_halogen_cat
            and (float(raw_wb.min()) < lo_wb or float(raw_wb.max()) > hi_wb or glass_chroma_span > 0.18)
        )
        if severe_cast:
            src_lin = srgb_to_linear_f32(glass_rgb_med.astype(np.float32))
            tgt_srgb_ref = np.clip(tgt_chroma * glass_lum, 0.02, 1.0).astype(np.float32)
            tgt_lin = srgb_to_linear_f32(tgt_srgb_ref)
            cat_mat = compute_bradford_linear_rgb_cat_3x3(
                src_lin, tgt_lin, bounds=bradford_bounds, strength=eff_wb
            )
            mapped_srgb = linear_to_srgb_f32(np.clip(cat_mat @ src_lin, 0.0, 1.0))
            wb_gains = (mapped_srgb / np.maximum(glass_rgb_med.astype(np.float32), 1e-4)).astype(np.float32)
            wb_adapt_mode = "bradford_linear_cat"
        else:
            wb_c = np.clip(raw_wb, lo_wb, hi_wb)
            # Re-normalize so weighted luminance gain of wb_c == 1.0 (orthogonal to scalar vignette gain)
            wb_lum = max(0.05, float(0.299 * wb_c[0] + 0.587 * wb_c[1] + 0.114 * wb_c[2]))
            wb_gains = np.clip(wb_c / wb_lum, lo_wb, hi_wb).astype(np.float32)
            wb_adapt_mode = "srgb_diag_wb"

    # 2) Huber-IRLS 2D quadratic log-luminance surface fit (linear radiance Y when Bradford CAT active)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, hs), np.linspace(-1.0, 1.0, ws), indexing="ij")
    u, v = xx[glass], yy[glass]
    if cat_mat is not None:
        sm_lin = srgb_to_linear_f32(sm)
        lum_fit = (
            0.2126729 * sm_lin[..., 0].astype(np.float64)
            + 0.7151522 * sm_lin[..., 1].astype(np.float64)
            + 0.0721750 * sm_lin[..., 2].astype(np.float64)
        )
        y = np.log(np.clip(lum_fit[glass], 0.015, 1.0))
    else:
        y = np.log(np.clip(lum[glass], 0.05, 1.0))
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)
    eff_ridge = float(ridge) * max(1.0, 0.25 / max(glass_frac, 0.01))
    reg = np.diag([0.0, eff_ridge, eff_ridge, eff_ridge, eff_ridge, eff_ridge]) * float(len(u))

    weights = np.ones_like(y)
    coef = np.zeros(6, dtype=np.float64)
    for _ in range(4):
        Aw = A * weights[:, None]
        coef = np.linalg.solve(Aw.T @ A + reg, Aw.T @ y)
        res = np.abs(y - A @ coef)
        delta = max(0.02, 1.5 * float(np.median(res)))
        weights = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))

    log_f = coef[0] + coef[1] * xx + coef[2] * yy + coef[3] * xx * xx + coef[4] * xx * yy + coef[5] * yy * yy
    if cat_mat is not None:
        field_lin = np.clip(np.exp(log_f), 0.015, 1.25).astype(np.float32)
        field_sm = linear_to_srgb_f32(np.clip(field_lin, 0.0, 1.0))
    else:
        field_sm = np.clip(np.exp(log_f), 0.15, 1.15).astype(np.float32)
    f_max, f_min = float(field_sm.max()), float(field_sm.min())
    vig_drop = max(0.0, (f_max - f_min) / max(f_max, 1e-6) * 100.0)

    # 3) Row-chunked streaming gain application (zero full-res float32 copies; supports memmap `out`)
    dst = out if out is not None else np.empty((h, w, 3), dtype=(np.uint8 if is_u8 else np.float32))
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ys_all = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    c_f = coef.astype(np.float32)
    t_lum = float(eff_target_luma)
    g_lo, g_hi = float(gain_min), float(gain_max)
    cat_mat_t = cat_mat.T.copy() if cat_mat is not None else None
    t_lin = float(srgb_to_linear_f32(np.array([t_lum], dtype=np.float32))[0]) if cat_mat is not None else t_lum
    g_lin_lo = min(0.35, float(g_lo ** 2.4))
    g_lin_hi = max(3.80, float(g_hi ** 2.4))

    for rs in range(0, h, 512):
        re = min(h, rs + 512)
        v_blk = ys_all[rs:re, None]
        log_blk = (
            c_f[0]
            + c_f[1] * xs
            + c_f[2] * v_blk
            + c_f[3] * (xs * xs)
            + c_f[4] * (xs * v_blk)
            + c_f[5] * (v_blk * v_blk)
        )
        blk_01 = (
            np.asarray(img_u8[rs:re], dtype=np.float32) / 255.0
            if is_u8
            else np.clip(np.asarray(img_u8[rs:re], dtype=np.float32), 0.0, 1.0)
        )
        if cat_mat_t is not None:
            s_lin = np.clip(np.exp(log_blk), 0.015, 1.25)
            g_lin = np.clip(t_lin / s_lin, g_lin_lo, g_lin_hi)[..., None]
            lin_blk = srgb_to_linear_f32(blk_01)
            adj = linear_to_srgb_f32(np.clip((lin_blk @ cat_mat_t) * g_lin, 0.0, 1.0))
        else:
            s_loc = np.clip(np.exp(log_blk), 0.15, 1.15)
            g_luma = np.clip(t_lum / s_loc, g_lo, g_hi)[..., None]
            adj = np.clip(blk_01 * g_luma * wb_gains[None, None, :], 0.0, 1.0)
        if is_u8:
            dst[rs:re] = np.clip(adj * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            dst[rs:re] = adj.astype(np.float32)

    info = {
        "valid_anchor": True,
        "wb_fallback_mode": "clean_glass_anchor",
        "wb_adaptation_mode": wb_adapt_mode,
        "bradford_cat_3x3": (
            [[round(float(v), 5) for v in row] for row in cat_mat.tolist()]
            if cat_mat is not None
            else None
        ),
        "clean_glass_frac": round(glass_frac, 4),
        "vignette_drop_pct": round(vig_drop, 2),
        "wb_gains": [round(float(x), 4) for x in wb_gains],
        "target_luma": t_lum,
        "coeffs": [float(x) for x in coef],
    }
    return (dst, info) if return_info else dst


def estimate_static_sensor_dust_map(
    frames_rgb: Sequence[np.ndarray],
    *,
    hp_sigma: float = 11.0,
    iqr_thresh: float = 0.12,
    dust_drop_thresh: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Separate stationary CMOS sensor dust ``D_sensor(u, v)`` from moving tissue across ``M >= 3`` FOVs.

    Uses Temporal Median High-Pass Log-Residual (``CARBON_NBLM_CROSS_NA_AND_10X_V5.md`` §3.2(2) /
    ``PMC7308847``) so stationary sensor-glass dust lying *on top of 100% dense tissue* is isolated
    cleanly without requiring blank glass frames. Returns ``(transmittance_map_01, dust_mask_bool)``.
    """
    if len(frames_rgb) < 3:
        raise ValueError(f"estimate_static_sensor_dust_map requires >= 3 frames, got {len(frames_rgb)}")
    res_stack: List[np.ndarray] = []
    for frm in frames_rgb:
        f01 = frm.astype(np.float32) / 255.0 if frm.dtype == np.uint8 else np.clip(frm.astype(np.float32), 0.0, 1.0)
        lum = (0.299 * f01[..., 0] + 0.587 * f01[..., 1] + 0.114 * f01[..., 2]).clip(0.02, 1.0)
        log_l = np.log(lum)
        low = cv2.GaussianBlur(log_l, (0, 0), sigmaX=float(hp_sigma), borderType=cv2.BORDER_REPLICATE)
        res_stack.append((log_l - low).astype(np.float32))
    arr = np.stack(res_stack, axis=0)  # (M, H, W)
    med = np.median(arr, axis=0)
    q75, q25 = np.percentile(arr, [75.0, 25.0], axis=0)
    iqr = (q75 - q25).astype(np.float32)
    stationary = (iqr < float(iqr_thresh)) & (med < -float(dust_drop_thresh))
    log_d = np.where(stationary, np.clip(med, -1.6, 0.0), 0.0).astype(np.float32)
    d_trans = np.exp(log_d).astype(np.float32)
    return d_trans, stationary.astype(bool)


# =============================================================================
# 2. Spatially-Coherent Sharpness-Weighted Beer-Lambert OD Equivariant TTA
# =============================================================================
def d4_transform_tensor(x: torch.Tensor, idx: int) -> torch.Tensor:
    """Apply element ``idx in 0..7`` of dihedral group D4 to ``(B, C, H, W)`` tensor."""
    k = int(idx) % 4
    flip = int(idx) >= 4
    y = torch.flip(x, dims=[-1]) if flip else x
    if k > 0:
        y = torch.rot90(y, k=k, dims=[-2, -1])
    return y.contiguous()


def d4_invert_tensor(y: torch.Tensor, idx: int) -> torch.Tensor:
    """Exact inverse of :func:`d4_transform_tensor` for any rectangular ``(B, C, H, W)``."""
    k = int(idx) % 4
    flip = int(idx) >= 4
    x = torch.rot90(y, k=(4 - k) % 4, dims=[-2, -1]) if k > 0 else y
    if flip:
        x = torch.flip(x, dims=[-1])
    return x.contiguous()


def _gaussian_blur_2d_tensor(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian smoothing for ``(N, C, H, W)`` float32 tensors on any device."""
    sig = float(sigma)
    if sig <= 1e-4:
        return x
    rad = max(1, int(math.ceil(sig * 2.5)))
    coords = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
    g1 = torch.exp(-0.5 * (coords / sig) ** 2)
    g1 = g1 / g1.sum()
    c = int(x.shape[1])
    kh = g1.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = g1.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    h_out = F.conv2d(F.pad(x.float(), (rad, rad, 0, 0), mode="replicate"), kh, groups=c)
    return F.conv2d(F.pad(h_out, (0, 0, rad, rad), mode="replicate"), kv, groups=c)


def _local_od_sharpness_tensor(views_od: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    """Compute per-view local Laplacian sharpness energy on mean Optical Density ``(K, B, 1, H, W)``."""
    k_views, b, _, h, w = views_od.shape
    od_gray = views_od.mean(dim=2, keepdim=True).reshape(k_views * b, 1, h, w)
    lap_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=views_od.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(F.pad(od_gray, (1, 1, 1, 1), mode="replicate"), lap_k)
    energy = _gaussian_blur_2d_tensor(lap.pow(2), sigma=max(1.5, float(sigma)))
    return energy.view(k_views, b, 1, h, w)


@torch.no_grad()
def od_equivariant_tta_predict(
    model: nn.Module,
    tile_bchw: torch.Tensor,
    views: int = 4,
    *,
    mode: str = "od_trim50_coh",
    coh_sigma: float = 6.0,
    sharpness_weight: float = 0.35,
    scale: float = 1.0,
    amp: bool = True,
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
    """Beer-Lambert Optical Density $D_4$/$C_4$ equivariant TTA with local sharpness weighting.

    Args:
        model: Generator (1x ``ResnetGenerator``/student or 2.5x SR model) taking/returning ``[-1, 1]``.
        tile_bchw: Input tensor ``(B, 3, H, W)`` (or ``(3, H, W)``) in ``[-1, 1]``.
        views: Number of symmetry views in ``{1, 2, 4, 8}`` (default ``4`` = C4 rotation group).
        mode: ``"od_trim50_coh"`` (default: coherent outlier-trimmed sharpness-weighted OD consensus),
              ``"od_medoid_coh"`` (spatially coherent feathered OD medoid), ``"od_mean"``, or ``"rgb_mean"``.
        coh_sigma: Spatial Gaussian coherence radius in pixels (prevents 1-px zipper aliasing!).
        sharpness_weight: Local chromatin Laplacian sharpness weighting inside consensus views (>= 0).
        scale: Output spatial scale factor (``1.0`` for 4X/10X, ``2.5`` for 4X->10X SR).
        amp: Enable CUDA autocast (bf16/fp16) when running on GPU.
        return_stats: When True, returns ``(pred_bchw, stats)`` with physical OD epistemic maps.

    Returns:
        ``pred_bchw`` in ``[-1, 1]`` (or ``(pred_bchw, stats_dict)`` if ``return_stats=True``).
    """
    n_views = int(views)
    if n_views not in _VIEW_INDEX_MAP:
        raise ValueError(f"views must be one of {sorted(_VIEW_INDEX_MAP)}, got {views}")
    idxs = _VIEW_INDEX_MAP[n_views]

    squeeze_b = tile_bchw.ndim == 3
    x_in = tile_bchw.unsqueeze(0) if squeeze_b else tile_bchw
    if x_in.ndim != 4 or int(x_in.shape[1]) != 3:
        raise ValueError(f"Expected tile shape (B, 3, H, W) or (3, H, W), got {tuple(tile_bchw.shape)}")

    p_mod = next(model.parameters(), None)
    dev = p_mod.device if p_mod is not None else x_in.device
    orig_dev = x_in.device
    b, _, h_in, w_in = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2]), int(x_in.shape[3])
    h_out = int(round(float(h_in) * float(scale)))
    w_out = int(round(float(w_in) * float(scale)))

    # Symmetric padding to multiple of 4 BEFORE D4 guarantees exact 0.000-px symmetry (1x & 2.5x).
    # For fractional scales (e.g. 2.5x), top/left pad MUST be even so pt * 2.5 is an exact integer
    # (odd pt=1 makes round(2.5)=2, shifting the entire 2.5x SR output by +0.500 px — OPUS-HIGH-04!).
    mult = 4
    ph = (mult - h_in % mult) % mult
    pw = (mult - w_in % mult) % mult
    is_frac = abs(float(scale) - round(float(scale))) > 1e-3
    pt = ((ph // 4) * 2) if is_frac else (ph // 2)
    pb = ph - pt
    pl = ((pw // 4) * 2) if is_frac else (pw // 2)
    pr = pw - pl
    x_dev = x_in.to(device=dev, dtype=torch.float32)
    if ph > 0 or pw > 0:
        pad_mode = "reflect" if (max(pt, pb) < h_in and max(pl, pr) < w_in) else "replicate"
        x_sym = F.pad(x_dev, (pl, pr, pt, pb), mode=pad_mode)
    else:
        x_sym = x_dev

    pt_o = int(round(pt * float(scale)))
    pl_o = int(round(pl * float(scale)))
    use_amp = dev.type == "cuda" and bool(amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    was_training = model.training
    model.eval()
    try:
        views_rgb01_list: List[torch.Tensor] = []
        for g_idx in idxs:
            tg = d4_transform_tensor(x_sym, g_idx)
            with torch.amp.autocast(device_type=dev.type if dev.type in ("cuda", "cpu") else "cpu", dtype=amp_dtype, enabled=use_amp):
                yg = model(tg)
            yg = yg.float().clamp(-1.0, 1.0)
            y_inv = d4_invert_tensor(yg, g_idx)
            y_crop = y_inv[:, :, pt_o : pt_o + h_out, pl_o : pl_o + w_out]
            if int(y_crop.shape[-2]) != h_out or int(y_crop.shape[-1]) != w_out:
                y_crop = F.interpolate(
                    y_crop, size=(h_out, w_out), mode="bicubic", align_corners=False, antialias=True
                ).clamp(-1.0, 1.0)
            views_rgb01_list.append((y_crop + 1.0) * 0.5)

        views_rgb01 = torch.stack(views_rgb01_list, dim=0)  # (K, B, 3, H_out, W_out)
        k_views = int(views_rgb01.shape[0])

        if k_views == 1:
            out_rgb01 = views_rgb01[0]
            zeros = torch.zeros((b, 1, h_out, w_out), device=dev, dtype=torch.float32)
            out_m11 = (out_rgb01 * 2.0 - 1.0).clamp(-1.0, 1.0).to(orig_dev)
            if squeeze_b:
                out_m11 = out_m11.squeeze(0)
            if not return_stats:
                return out_m11
            z_ret = zeros.squeeze(0).to(orig_dev) if squeeze_b else zeros.to(orig_dev)
            return out_m11, {
                "u_std_od": z_ret,
                "u_mad_od": z_ret,
                "u_max_od": z_ret,
                "u_off_cone": z_ret,
                "tta_var_od": z_ret,
            }

        eps = 1.0 / 255.0
        views_od = -torch.log10(views_rgb01.clamp(min=eps, max=1.0))  # (K, B, 3, H, W)

        # Pairwise Euclidean OD consensus distance sum D_j(p) = sum_k ||o_j(p) - o_k(p)||_2
        sum_d = torch.zeros((k_views, b, 1, h_out, w_out), device=dev, dtype=torch.float32)
        for j in range(k_views):
            dj = views_od - views_od[j : j + 1]
            sum_d[j] = torch.sqrt(dj.pow(2).sum(dim=2, keepdim=True) + 1e-12).sum(dim=0)

        mode_l = str(mode).strip().lower()
        if mode_l == "rgb_mean":
            out_rgb01 = views_rgb01.mean(dim=0).clamp(0.0, 1.0)
            out_od = -torch.log10(out_rgb01.clamp(min=eps, max=1.0))
        elif mode_l == "od_mean":
            out_od = views_od.mean(dim=0)
            out_rgb01 = torch.pow(10.0, -out_od).clamp(0.0, 1.0)
        elif mode_l == "od_trim50_coh":
            sd_flat = sum_d.view(k_views * b, 1, h_out, w_out)
            sd_coh = _gaussian_blur_2d_tensor(sd_flat, sigma=float(coh_sigma)).view(k_views, b, 1, h_out, w_out)
            keep = max(1, (k_views + 1) // 2)
            order = torch.argsort(sd_coh, dim=0)[:keep]  # (keep, B, 1, H, W)
            od_sel = torch.gather(views_od, 0, order.expand(keep, b, 3, h_out, w_out))

            sw = max(0.0, float(sharpness_weight))
            if sw > 1e-6 and keep > 1:
                sharp_all = _local_od_sharpness_tensor(views_od, sigma=max(2.0, float(coh_sigma) * 0.65))
                sharp_sel = torch.gather(sharp_all, 0, order)
                sharp_norm = sharp_sel / (sharp_sel.mean(dim=0, keepdim=True).clamp_min(1e-6))
                w_sel = (1.0 + sw * sharp_norm.clamp(0.0, 4.0))
                w_sel = w_sel / w_sel.sum(dim=0, keepdim=True).clamp_min(1e-6)
                out_od = (od_sel * w_sel).sum(dim=0)
            else:
                out_od = od_sel.mean(dim=0)
            out_rgb01 = torch.pow(10.0, -out_od).clamp(0.0, 1.0)
        elif mode_l == "od_medoid_coh":
            sig = max(6.0, float(coh_sigma))
            sd_flat = sum_d.view(k_views * b, 1, h_out, w_out)
            sd_coh = _gaussian_blur_2d_tensor(sd_flat, sigma=sig).view(k_views, b, 1, h_out, w_out)
            best_idx = torch.argmin(sd_coh, dim=0)  # (B, 1, H, W)
            one_hot = torch.stack([(best_idx == k).float() for k in range(k_views)], dim=0)
            wt = _gaussian_blur_2d_tensor(one_hot.view(k_views * b, 1, h_out, w_out), sigma=1.5).view(
                k_views, b, 1, h_out, w_out
            )
            wt = wt / wt.sum(dim=0, keepdim=True).clamp_min(1e-6)
            out_od = (wt * views_od).sum(dim=0)
            out_rgb01 = torch.pow(10.0, -out_od).clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unknown OD TTA mode={mode!r}")

        out_m11 = (out_rgb01 * 2.0 - 1.0).clamp(-1.0, 1.0).to(orig_dev)
        if squeeze_b:
            out_m11 = out_m11.squeeze(0)
        if not return_stats:
            return out_m11

        delta_od = views_od - out_od.unsqueeze(0)  # (K, B, 3, H, W)
        devs = torch.sqrt(delta_od.pow(2).sum(dim=2, keepdim=True) + 1e-12)  # (K, B, 1, H, W)
        tta_var_od = devs.pow(2).mean(dim=0)
        u_std_od = torch.sqrt(tta_var_od + 1e-12)
        u_mad_od = torch.median(devs, dim=0).values
        u_max_od = torch.max(devs, dim=0).values

        vr_inv = torch.from_numpy(CTUP_HE_BASIS_INV[2]).to(device=dev, dtype=torch.float32).view(1, 1, 3, 1, 1)
        off_proj = (delta_od * vr_inv).sum(dim=2, keepdim=True)
        u_off_cone = torch.sqrt(off_proj.pow(2).mean(dim=0) + 1e-12)

        def _fmt(t: torch.Tensor) -> torch.Tensor:
            out_t = t.to(orig_dev)
            return out_t.squeeze(0) if squeeze_b else out_t

        return out_m11, {
            "u_std_od": _fmt(u_std_od),
            "u_mad_od": _fmt(u_mad_od),
            "u_max_od": _fmt(u_max_od),
            "u_off_cone": _fmt(u_off_cone),
            "tta_var_od": _fmt(tta_var_od),
        }
    finally:
        model.train(was_training)


# =============================================================================
# 3. Clinical Optical Trust Map & Structured Diagnostic JSON Summary
# =============================================================================
@dataclass
class OpticalTrustBundle:
    """Pixel-level clinical trust maps + JSON-serializable summary."""

    trust_map: np.ndarray                   # (H_out, W_out) float32 in [0, 1]
    focus_quality_map: np.ndarray           # (H_out, W_out) float32 in [0, 1]
    fold_saturation_mask: np.ndarray        # (H_out, W_out) bool
    dust_scratch_bubble_mask: np.ndarray    # (H_out, W_out) bool
    wsi_border_mask: np.ndarray             # (H_out, W_out) bool
    epistemic_disagreement_map: np.ndarray  # (H_out, W_out) float32 in [0, 1]
    summary: Dict[str, Any]


def _warp_2d_exact_3x3(arr: np.ndarray, out_hw: Tuple[int, int], *, is_mask: bool = False) -> np.ndarray:
    """Resize 2D array via exact pixel-center $3\\times 3$ homography (AGENTS.md Invariant #1)."""
    h_in, w_in = int(arr.shape[0]), int(arr.shape[1])
    h_out, w_out = int(out_hw[0]), int(out_hw[1])
    if (h_in, w_in) == (h_out, w_out):
        return arr.copy()
    sx = float(w_in) / float(max(1, w_out))
    sy = float(h_in) / float(max(1, h_out))
    H_pc = np.array(
        [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    src = arr.astype(np.uint8) if is_mask else arr.astype(np.float32, copy=False)
    warped = cv2.warpPerspective(
        src,
        H_pc,
        (w_out, h_out),
        flags=interp | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return (warped > 0) if is_mask else warped.astype(np.float32)


def _estimate_local_glass_luma_2d(rgb_01: np.ndarray, ds: int = 8) -> np.ndarray:
    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    hs, ws = max(16, h // ds), max(16, w // ds)
    sm = cv2.resize(rgb_01.astype(np.float32, copy=False), (ws, hs), interpolation=cv2.INTER_AREA)
    lum_sm = (0.299 * sm[..., 0] + 0.587 * sm[..., 1] + 0.114 * sm[..., 2]).astype(np.float32)
    k = min(15, max(5, (min(hs, ws) // 8) | 1))
    bg_sm = cv2.dilate(lum_sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg_sm = cv2.GaussianBlur(bg_sm, (k | 1, k | 1), sigmaX=max(1.5, k / 3.0), borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(bg_sm, (w, h), interpolation=cv2.INTER_LINEAR)


def compute_optical_trust_bundle(
    tho_u8: np.ndarray,
    virtual_he_u8: np.ndarray,
    tta_var: Optional[Union[np.ndarray, torch.Tensor]] = None,
    *,
    mag: str = "10X",
    max_dust_area: Optional[int] = None,
    raw_focus_tho_u8: Optional[np.ndarray] = None,
    border_mask_in: Optional[np.ndarray] = None,
) -> OpticalTrustBundle:
    """Compute full pixel-level optical trust maps & JSON summary for clinical QA."""
    if tho_u8.ndim != 3 or tho_u8.shape[2] != 3:
        raise ValueError(f"Expected tho_u8 shape (H, W, 3), got {tho_u8.shape}")
    if virtual_he_u8.ndim != 3 or virtual_he_u8.shape[2] != 3:
        raise ValueError(f"Expected virtual_he_u8 shape (H, W, 3), got {virtual_he_u8.shape}")

    tho_is_u8 = tho_u8.dtype == np.uint8
    he_is_u8 = virtual_he_u8.dtype == np.uint8
    tho_01 = tho_u8.astype(np.float32) / 255.0 if tho_is_u8 else np.clip(tho_u8.astype(np.float32), 0.0, 1.0)
    he_01 = virtual_he_u8.astype(np.float32) / 255.0 if he_is_u8 else np.clip(virtual_he_u8.astype(np.float32), 0.0, 1.0)
    tho_u8_eff = tho_u8 if tho_is_u8 else np.clip(tho_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    h_in, w_in = int(tho_01.shape[0]), int(tho_01.shape[1])
    h_out, w_out = int(he_01.shape[0]), int(he_01.shape[1])

    # Native 1:1 raw sensor pixels strictly preserved for focus & raw border geometry (BLIND-01 / Invariant #2)
    if raw_focus_tho_u8 is not None:
        if raw_focus_tho_u8.ndim != 3 or raw_focus_tho_u8.shape != (h_in, w_in, 3):
            raise ValueError(
                f"Expected raw_focus_tho_u8 shape {(h_in, w_in, 3)}, got {raw_focus_tho_u8.shape}"
            )
        rf_is_u8 = raw_focus_tho_u8.dtype == np.uint8
        focus_01 = (
            raw_focus_tho_u8.astype(np.float32) / 255.0
            if rf_is_u8
            else np.clip(raw_focus_tho_u8.astype(np.float32), 0.0, 1.0)
        )
        focus_u8_eff = (
            raw_focus_tho_u8 if rf_is_u8 else np.clip(focus_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        )
    else:
        focus_01 = tho_01
        focus_u8_eff = tho_u8_eff

    # Adaptive tissue/glass masks on (illumination-normalized) source THÔ
    t_tho = torch.from_numpy(np.ascontiguousarray(tho_01.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        mg_t, mt_t = compute_adaptive_tissue_glass_masks(t_tho)
    m_tissue_in = mt_t[0, 0].cpu().numpy() >= 0.35
    m_glass_in = mg_t[0, 0].cpu().numpy() >= 0.50

    # 1) Guard v2 dust/scratch/bubble mask + 3x3 WSI warp border & circular eyepiece field-stop mask
    wsi_border_in, _ = detect_wsi_warp_border_mask(focus_01)
    obj_mag_val = 4.0 if str(mag).strip().upper().startswith("4X") else 10.0
    eyepiece_mask_in, eyepiece_info = detect_eyepiece_field_stop_mask(focus_01, obj_mag=obj_mag_val)
    if eyepiece_info["is_eyepiece_circle"]:
        wsi_border_in = wsi_border_in | eyepiece_mask_in
    if border_mask_in is not None:
        bm_in = np.asarray(border_mask_in, dtype=bool)
        if bm_in.shape != (h_in, w_in):
            raise ValueError(f"border_mask_in shape {bm_in.shape} does not match {(h_in, w_in)}")
        wsi_border_in = wsi_border_in | bm_in
    dust_area = resolve_dust_lock_area(max_dust_area, mag=mag)
    art_alpha_in = _compute_isolated_dust_alpha(
        tho_01,
        max_dust_area=dust_area,
        min_glass_surround=0.85,
        feather_px=2,
        enable_scratch=True,
        enable_bubble=True,
    )
    art_mask_in = art_alpha_in >= 0.35

    # Exclude WSI/eyepiece borders from tissue statistics
    tissue_valid_in = m_tissue_in & (~wsi_border_in) & (~art_mask_in)

    # 2) 1:1 Native Sensor Focus Quality + 8x8 DCT Compression Artifact Guard (AGENTS.md Invariant #2 / BLIND-07)
    tho_gray_f64 = (
        0.299 * focus_u8_eff[..., 0].astype(np.float64)
        + 0.587 * focus_u8_eff[..., 1].astype(np.float64)
        + 0.114 * focus_u8_eff[..., 2].astype(np.float64)
    )
    dct_mask_in = tissue_valid_in if int(tissue_valid_in.sum()) >= 64 else (~wsi_border_in)
    dct_focus = compute_dct_clean_laplacian_1to1(focus_u8_eff, mask=dct_mask_in)
    lap_1to1 = cv2.Laplacian(tho_gray_f64, cv2.CV_64F)
    lap_sq = (lap_1to1 * lap_1to1).astype(np.float32)
    if dct_focus["dct_compression_artifact_detected"] and h_in >= 8 and w_in >= 8:
        # Suppress 8x8 DCT boundary steps in spatial focus map via phase-aligned interior-only blur
        py_dct, px_dct = dct_focus.get("dct_grid_phase_yx", [7, 7])
        y_rel = (np.arange(h_in) - (int(py_dct) + 1)) % 8
        x_rel = (np.arange(w_in) - (int(px_dct) + 1)) % 8
        int_w = (((y_rel >= 2) & (y_rel <= 5))[:, None] & ((x_rel >= 2) & (x_rel <= 5))[None, :]).astype(np.float32)
        num_lv = cv2.GaussianBlur(lap_sq * int_w, (0, 0), sigmaX=12.0, borderType=cv2.BORDER_REPLICATE)
        den_lv = np.maximum(
            cv2.GaussianBlur(int_w, (0, 0), sigmaX=12.0, borderType=cv2.BORDER_REPLICATE), 1e-4
        )
        local_lap_var = (num_lv / den_lv).astype(np.float32)
    else:
        local_lap_var = cv2.GaussianBlur(lap_sq, (0, 0), sigmaX=12.0, borderType=cv2.BORDER_REPLICATE)
    ref_lap = 120.0 if str(mag).upper() == "4X" else 45.0
    focus_map_in = (1.0 - np.exp(-local_lap_var / float(ref_lap))).astype(np.float32)
    # Clean open glass has naturally low LapVar — do not penalize clean glass focus
    focus_map_in = np.where(tissue_valid_in, focus_map_in, 1.0).astype(np.float32)
    tissue_lap_1to1 = (
        tissue_masked_laplacian_var(focus_u8_eff, tissue_valid_in, erode_px=2)
        if int(tissue_valid_in.sum()) >= 32
        else 0.0
    )
    focus_score = float(focus_map_in[tissue_valid_in].mean()) if bool(tissue_valid_in.any()) else 1.0
    low_focus_frac = (
        float((focus_map_in[tissue_valid_in] < 0.35).mean()) if bool(tissue_valid_in.any()) else 0.0
    )

    # 3) Fold / Thick Tissue Saturation Mask (optically opaque folded tissue on THÔ or saturated H&E)
    tho_lum = (0.299 * tho_01[..., 0] + 0.587 * tho_01[..., 1] + 0.114 * tho_01[..., 2]).astype(np.float32)
    tho_bg = np.maximum(_estimate_local_glass_luma_2d(tho_01, ds=8), 0.35)
    tho_od = -np.log10(np.clip(tho_lum / tho_bg, 0.02, 1.0))

    he_lum_out = (0.299 * he_01[..., 0] + 0.587 * he_01[..., 1] + 0.114 * he_01[..., 2]).astype(np.float32)
    # Anchor H&E Beer-Lambert OD to local glass I0 (CTU_P gray glass ~0.62/0.71, OPUS-CRIT-03 / OPUS-HIGH-04)
    m_glass_clean_in = m_glass_in & (~wsi_border_in) & (~art_mask_in)
    m_glass_out = _warp_2d_exact_3x3(m_glass_clean_in, (h_out, w_out), is_mask=True)
    if int(m_glass_out.sum()) > 128:
        i0_he = np.clip(np.median(he_01[m_glass_out], axis=0), 0.45, 0.98).astype(np.float32)
    else:
        i0_he = (
            np.array([0.617, 0.629, 0.623], dtype=np.float32)
            if str(mag).upper() == "4X"
            else np.array([0.706, 0.718, 0.706], dtype=np.float32)
        )
    he_od_out = np.maximum(
        -np.log10(np.clip(he_01 / i0_he[None, None, :], 1.0 / 255.0, 1.0)),
        0.0,
    ).astype(np.float32)
    he_he_proj = np.tensordot(he_od_out, CTUP_HE_BASIS_INV[:2], axes=([-1], [1]))  # (H, W, 2)
    he_total_stain = np.maximum(he_he_proj[..., 0], 0.0) + np.maximum(he_he_proj[..., 1], 0.0)
    off_cone_od_out = np.abs(np.tensordot(he_od_out, CTUP_HE_BASIS_INV[2], axes=([-1], [0]))).astype(np.float32)

    # Map source THÔ masks/maps to output resolution via exact 3x3 pixel-center warp if SR (2.5x)
    tho_lum_out = _warp_2d_exact_3x3(tho_lum, (h_out, w_out), is_mask=False)
    tho_od_out = _warp_2d_exact_3x3(tho_od, (h_out, w_out), is_mask=False)
    focus_map_out = np.clip(_warp_2d_exact_3x3(focus_map_in, (h_out, w_out), is_mask=False), 0.0, 1.0)
    art_alpha_out = np.clip(_warp_2d_exact_3x3(art_alpha_in, (h_out, w_out), is_mask=False), 0.0, 1.0)
    art_mask_out = art_alpha_out >= 0.35
    wsi_border_out = _warp_2d_exact_3x3(wsi_border_in, (h_out, w_out), is_mask=True)
    tissue_valid_out = _warp_2d_exact_3x3(tissue_valid_in, (h_out, w_out), is_mask=True)

    # Fold criteria: thick dark unstained fold (lum < 0.24 or OD > 0.52) OR saturated H&E core
    fold_raw = tissue_valid_out & (
        (tho_lum_out < 0.24)
        | (tho_od_out > 0.52)
        | ((he_lum_out < 0.14) & (he_total_stain > 2.2))
    )
    # Remove tiny 1-2 px dark chromatin dots so fold_saturation_mask isolates genuine multi-cell folds
    fk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fold_clean = cv2.morphologyEx(fold_raw.astype(np.uint8), cv2.MORPH_OPEN, fk) > 0
    fold_sev = np.clip(
        np.maximum((0.28 - tho_lum_out) / 0.18, (tho_od_out - 0.45) / 0.35),
        0.0,
        1.0,
    ).astype(np.float32)
    fold_sev = np.where(fold_clean, np.maximum(fold_sev, 0.65), 0.0).astype(np.float32)

    # 4) Epistemic TTA Disagreement + Out-of-H&E-Cone Residual
    tta_provided = tta_var is not None
    if tta_var is not None:
        tv = tta_var.detach().float().cpu().numpy() if isinstance(tta_var, torch.Tensor) else np.asarray(tta_var, dtype=np.float32)
        tv = np.squeeze(tv)
        if tv.ndim == 3:
            tv = tv.mean(axis=0 if tv.shape[0] <= 4 else -1)
        if tv.ndim != 2:
            raise ValueError(f"Expected 2D tta_var map after squeeze, got shape {tv.shape}")
        tv_out = np.maximum(0.0, _warp_2d_exact_3x3(tv, (h_out, w_out), is_mask=False))
        u_od = np.sqrt(tv_out).astype(np.float32)
    else:
        u_od = np.zeros((h_out, w_out), dtype=np.float32)

    tta_risk = (1.0 - np.exp(-u_od / 0.20)).astype(np.float32)
    # Out-of-H&E-cone residual above physiological threshold (0.18 OD catches neon cobalt/green)
    off_cone_excess = np.maximum(0.0, off_cone_od_out - 0.18)
    off_cone_risk = (1.0 - np.exp(-off_cone_excess / 0.18)).astype(np.float32)
    epistemic_map = np.clip(np.maximum(tta_risk, off_cone_risk), 0.0, 1.0).astype(np.float32)

    # Unified clinical trust map [0, 1]
    trust_map = (
        focus_map_out
        * (1.0 - 0.85 * fold_sev)
        * (1.0 - 0.90 * art_alpha_out)
        * (1.0 - 0.80 * tta_risk)
        * (1.0 - 0.70 * off_cone_risk)
    ).astype(np.float32)
    trust_map = np.where(wsi_border_out, 0.0, np.clip(trust_map, 0.0, 1.0)).astype(np.float32)

    valid_eval = ~wsi_border_out
    trust_mean = float(trust_map[valid_eval].mean()) if bool(valid_eval.any()) else 0.0
    trust_p10 = float(np.percentile(trust_map[valid_eval], 10)) if bool(valid_eval.any()) else 0.0
    trust_tissue_mean = float(trust_map[tissue_valid_out].mean()) if bool(tissue_valid_out.any()) else trust_mean

    fold_frac = float(fold_clean.mean())
    art_frac = float(art_mask_out.mean())
    border_frac = float(wsi_border_out.mean())
    tta_mean = float(u_od[valid_eval].mean()) if bool(valid_eval.any()) else 0.0
    tta_p95 = float(np.percentile(u_od[valid_eval], 95)) if bool(valid_eval.any()) else 0.0
    off_cone_mean = float(off_cone_od_out[valid_eval].mean()) if bool(valid_eval.any()) else 0.0

    if trust_tissue_mean >= 0.75 and fold_frac < 0.08 and tta_p95 < 0.25:
        grade = "HIGH_TRUST"
    elif trust_tissue_mean >= 0.50:
        grade = "REVIEW_FLAGGED"
    else:
        grade = "LOW_TRUST"

    summary: Dict[str, Any] = {
        "mag": str(mag).upper(),
        "shape_in_hw": [h_in, w_in],
        "shape_out_hw": [h_out, w_out],
        "trust_mean": round(trust_mean, 4),
        "trust_tissue_mean": round(trust_tissue_mean, 4),
        "trust_p10": round(trust_p10, 4),
        "trust_grade": grade,
        "focus_quality": {
            "score": round(focus_score, 4),
            "tissue_lap_var_1to1": round(tissue_lap_1to1, 3),
            "dct_clean_lap_var_1to1": dct_focus["dct_clean_lap_var_1to1"],
            "dct_blockiness_ratio": dct_focus["dct_blockiness_ratio"],
            "dct_compression_artifact_detected": dct_focus["dct_compression_artifact_detected"],
            "low_focus_frac": round(low_focus_frac, 4),
        },
        "eyepiece_field_stop": eyepiece_info,
        "fold_saturation_mask": {
            "detected": bool(fold_clean.any()),
            "frac": round(fold_frac, 4),
            "pixel_count": int(fold_clean.sum()),
            "max_severity": round(float(fold_sev.max()), 4),
        },
        "dust_scratch_bubble_mask": {
            "detected": bool(art_mask_out.any()),
            "frac": round(art_frac, 4),
            "pixel_count": int(art_mask_out.sum()),
            "wsi_border_frac": round(border_frac, 4),
        },
        "epistemic_tta_disagreement": {
            "provided": bool(tta_provided),
            "mean_od": round(tta_mean, 4),
            "p95_od": round(tta_p95, 4),
            "high_disagreement_frac": round(float((epistemic_map[valid_eval] >= 0.45).mean()) if bool(valid_eval.any()) else 0.0, 4),
            "off_cone_mean_od": round(off_cone_mean, 4),
        },
    }

    return OpticalTrustBundle(
        trust_map=trust_map,
        focus_quality_map=focus_map_out,
        fold_saturation_mask=fold_clean,
        dust_scratch_bubble_mask=art_mask_out,
        wsi_border_mask=wsi_border_out,
        epistemic_disagreement_map=epistemic_map,
        summary=summary,
    )


def compute_hybrid_hallucination_score(
    tho_u8: np.ndarray,
    virtual_he_u8: np.ndarray,
    u_max_od: Optional[Union[np.ndarray, torch.Tensor]] = None,
    *,
    mag: str = "10X",
    weights: Tuple[float, float, float] = (0.50, 0.25, 0.25),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Zero-GT Hybrid Hallucination Score ``S_halluc(x, y)`` (CARBON §1.3 Layer 4).

    Fuses three orthogonal label-free signals:
      1. ``U_max_od``: C4/D4 OD epistemic disagreement across symmetry views,
      2. ``|v_perp . OD_I0(HE)|``: out-of-H&E-cone physical residual anchored to local ``I_0``,
      3. ``AQuA-Lite 1-Step Destain Drift``: consistency between low-pass virtual H&E OD density
         and source dry-tissue Mie attenuation on the 4X/input grid.
    """
    tho_01 = tho_u8.astype(np.float32) / 255.0 if tho_u8.dtype == np.uint8 else np.clip(tho_u8.astype(np.float32), 0.0, 1.0)
    he_01 = (
        virtual_he_u8.astype(np.float32) / 255.0
        if virtual_he_u8.dtype == np.uint8
        else np.clip(virtual_he_u8.astype(np.float32), 0.0, 1.0)
    )
    h_in, w_in = int(tho_01.shape[0]), int(tho_01.shape[1])
    h_out, w_out = int(he_01.shape[0]), int(he_01.shape[1])

    # 1) Epistemic U_max_od
    if u_max_od is not None:
        um = u_max_od.detach().float().cpu().numpy() if isinstance(u_max_od, torch.Tensor) else np.asarray(u_max_od, dtype=np.float32)
        um = np.squeeze(um)
        if um.ndim == 3:
            um = um.mean(axis=0 if um.shape[0] <= 4 else -1)
        u_out = np.maximum(0.0, _warp_2d_exact_3x3(um.astype(np.float32), (h_out, w_out), is_mask=False))
    else:
        u_out = np.zeros((h_out, w_out), dtype=np.float32)

    # 2) I0-anchored off-cone Beer-Lambert residual
    t_tho = torch.from_numpy(np.ascontiguousarray(tho_01.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        mg_t, _ = compute_adaptive_tissue_glass_masks(t_tho)
    m_glass_in = mg_t[0, 0].cpu().numpy() >= 0.50
    wsi_border_in, _ = detect_wsi_warp_border_mask(tho_01)
    m_glass_out = _warp_2d_exact_3x3(m_glass_in & (~wsi_border_in), (h_out, w_out), is_mask=True)
    if int(m_glass_out.sum()) > 128:
        i0_he = np.clip(np.median(he_01[m_glass_out], axis=0), 0.45, 0.98).astype(np.float32)
    else:
        i0_he = (
            np.array([0.617, 0.629, 0.623], dtype=np.float32)
            if str(mag).upper() == "4X"
            else np.array([0.706, 0.718, 0.706], dtype=np.float32)
        )
    he_od = np.maximum(-np.log10(np.clip(he_01 / i0_he[None, None, :], 1.0 / 255.0, 1.0)), 0.0).astype(np.float32)
    off_cone = np.abs(np.tensordot(he_od, CTUP_HE_BASIS_INV[2], axes=([-1], [0]))).astype(np.float32)

    # 3) AQuA-Lite 1-Step Deterministic Destain Drift on source grid
    tho_lum = (0.299 * tho_01[..., 0] + 0.587 * tho_01[..., 1] + 0.114 * tho_01[..., 2]).astype(np.float32)
    tho_bg = np.maximum(_estimate_local_glass_luma_2d(tho_01, ds=8), 0.35)
    rho_mie = np.clip(-np.log10(np.clip(tho_lum / tho_bg, 0.03, 1.0)), 0.0, 1.5)
    he_od_mag = np.sqrt(np.sum(he_od * he_od, axis=-1)).astype(np.float32)
    he_od_lp = cv2.GaussianBlur(he_od_mag, (0, 0), sigmaX=1.25, borderType=cv2.BORDER_REPLICATE)
    he_od_in = _warp_2d_exact_3x3(he_od_lp, (h_in, w_in), is_mask=False)
    valid_in = ~wsi_border_in
    s_mie = max(float(np.percentile(rho_mie[valid_in], 95.0)), 0.08) if bool(valid_in.any()) else 1.0
    s_he = max(float(np.percentile(he_od_in[valid_in], 95.0)), 0.08) if bool(valid_in.any()) else 1.0
    drift_in = np.abs((he_od_in / s_he) - (rho_mie / s_mie)).astype(np.float32)
    drift_out = np.clip(_warp_2d_exact_3x3(drift_in, (h_out, w_out), is_mask=False), 0.0, 2.0)

    w1, w2, w3 = float(weights[0]), float(weights[1]), float(weights[2])
    s_map = (w1 * u_out + w2 * off_cone + w3 * drift_out).astype(np.float32)
    wsi_border_out = _warp_2d_exact_3x3(wsi_border_in, (h_out, w_out), is_mask=True)
    s_map = np.where(wsi_border_out, 0.0, s_map).astype(np.float32)
    valid_out = ~wsi_border_out
    summary = {
        "s_halluc_mean": round(float(s_map[valid_out].mean()) if bool(valid_out.any()) else 0.0, 4),
        "s_halluc_p95": round(float(np.percentile(s_map[valid_out], 95.0)) if bool(valid_out.any()) else 0.0, 4),
        "aqua_lite_drift_mean": round(float(drift_out[valid_out].mean()) if bool(valid_out.any()) else 0.0, 4),
        "off_cone_mean": round(float(off_cone[valid_out].mean()) if bool(valid_out.any()) else 0.0, 4),
    }
    return s_map, summary


def calibrate_patient_conformal_threshold(
    patient_tile_scores: Sequence[Sequence[float]],
    patient_tile_errors: Sequence[Sequence[float]],
    *,
    alpha_cluster: float = 0.20,
    loss_bound: float = 1.0,
) -> Dict[str, Any]:
    """Patient-Clustered Conformal Risk Control (Angelopoulos et al., ICLR 2024; CARBON §1.3 Layer 5).

    Finds the largest deferral threshold ``tau_hat`` (accept tiles with ``score <= tau_hat``,
    defer tiles with ``score > tau_hat``) satisfying the finite-sample patient-cluster guarantee:
        ``(C / (C + 1)) * R_hat_C(tau) + B / (C + 1) <= alpha_cluster``
    where ``R_hat_C(tau)`` averages per-patient accepted error rates across ``C`` independent patients.
    """
    c_pat = len(patient_tile_scores)
    if c_pat < 1 or c_pat != len(patient_tile_errors):
        raise ValueError(f"Mismatched patient lists: {c_pat} vs {len(patient_tile_errors)}")
    if not math.isfinite(float(loss_bound)) or float(loss_bound) <= 0.0:
        raise ValueError(f"loss_bound must be finite and > 0, got {loss_bound!r}")
    p_scores = [np.asarray(s, dtype=np.float64).reshape(-1) for s in patient_tile_scores]
    p_errors: List[np.ndarray] = []
    for i, (s, raw_e_seq) in enumerate(zip(p_scores, patient_tile_errors)):
        raw_e = np.asarray(raw_e_seq, dtype=np.float64).reshape(-1)
        if s.size == 0 or s.size != raw_e.size:
            raise ValueError(f"Invalid tile scores/errors for patient {i}: {s.size} vs {raw_e.size}")
        if not (bool(np.isfinite(s).all()) and bool(np.isfinite(raw_e).all())):
            raise ValueError(f"Non-finite tile scores/errors for patient {i}")
        if float(np.min(raw_e)) < 0.0:
            raise ValueError(
                f"Negative tile error detected for patient {i}: min={float(np.min(raw_e))}"
            )
        p_errors.append(np.clip(raw_e, 0.0, float(loss_bound)))

    all_scores = np.concatenate(p_scores)
    uniq = np.unique(all_scores)
    cands = np.concatenate(([float(uniq[0]) - 1e-6], uniq))

    def _cluster_risk(tau: float) -> Tuple[float, float]:
        per_p_risk: List[float] = []
        n_def = 0
        n_tot = 0
        for s, e in zip(p_scores, p_errors):
            acc = s <= tau
            per_p_risk.append(float(np.mean(np.where(acc, e, 0.0))))
            n_def += int((~acc).sum())
            n_tot += int(s.size)
        return float(np.mean(per_p_risk)), float(n_def) / float(max(1, n_tot))

    best_tau = float(cands[0])
    best_emp_risk, best_def = _cluster_risk(best_tau)
    best_upper = (c_pat * best_emp_risk + float(loss_bound)) / float(c_pat + 1)
    feasible = best_upper <= float(alpha_cluster)

    for tau in cands:
        emp_r, def_rate = _cluster_risk(float(tau))
        upper = (c_pat * emp_r + float(loss_bound)) / float(c_pat + 1)
        if upper <= float(alpha_cluster):
            feasible = True
            best_tau = float(tau)
            best_emp_risk = emp_r
            best_def = def_rate
            best_upper = upper

    return {
        "tau_hat": round(best_tau, 6),
        "alpha_cluster": float(alpha_cluster),
        "c_patients": int(c_pat),
        "finite_sample_upper_risk": round(best_upper, 6),
        "empirical_cluster_risk": round(best_emp_risk, 6),
        "deferral_rate": round(best_def, 4),
        "feasible": bool(feasible),
    }


def compute_optical_trust_map(
    tho_u8: np.ndarray,
    virtual_he_u8: np.ndarray,
    tta_var: Optional[Union[np.ndarray, torch.Tensor]] = None,
    *,
    mag: str = "10X",
    max_dust_area: Optional[int] = None,
    include_masks: bool = False,
    raw_focus_tho_u8: Optional[np.ndarray] = None,
    border_mask_in: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute clinical optical trust map ``[H, W]`` (float32 in ``[0, 1]``) + JSON summary.

    When ``include_masks=False`` (default), the returned summary dict is strictly
    JSON-serializable (contains ``focus_quality``, ``fold_saturation_mask``,
    ``dust_scratch_bubble_mask``, ``eyepiece_field_stop``, and ``epistemic_tta_disagreement``
    statistics). Pass ``include_masks=True`` (or use :func:`compute_optical_trust_bundle`) to
    also receive the boolean/float pixel masks for overlay rendering.
    """
    bundle = compute_optical_trust_bundle(
        tho_u8,
        virtual_he_u8,
        tta_var=tta_var,
        mag=mag,
        max_dust_area=max_dust_area,
        raw_focus_tho_u8=raw_focus_tho_u8,
        border_mask_in=border_mask_in,
    )
    report: Dict[str, Any] = dict(bundle.summary)
    if include_masks:
        report["masks"] = {
            "focus_quality_map": bundle.focus_quality_map,
            "fold_saturation_mask": bundle.fold_saturation_mask,
            "dust_scratch_bubble_mask": bundle.dust_scratch_bubble_mask,
            "wsi_border_mask": bundle.wsi_border_mask,
            "epistemic_disagreement_map": bundle.epistemic_disagreement_map,
        }
    return bundle.trust_map, report


# =============================================================================
# 4. Streaming Full-FOV Boosted Tiled Inference Pipeline & CLI
# =============================================================================
@torch.no_grad()
def boosted_infer_fov(
    model: nn.Module,
    rgb: np.ndarray,
    *,
    mag: str = "10X",
    scale: float = 1.0,
    tile_in: int = 512,
    overlap_in: int = 64,
    blend: str = "cosine",
    views: int = 4,
    tta_mode: str = "od_trim50_coh",
    coh_sigma: float = 6.0,
    sharpness_weight: float = 0.35,
    normalize_illum: bool = True,
    wb_strength: float = 1.0,
    guard_wsi_borders: bool = True,
    dust_lock: Optional[int] = None,
    max_ram_pixels: int = DEFAULT_MAX_RAM_PIXELS,
    device: Optional[Union[str, torch.device]] = None,
    amp: bool = True,
    compute_trust: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Streaming-safe boosted full-FOV inference (1x or 2.5x SR) returning ``(rgb_out, meta)``."""
    is_u8 = rgb.dtype == np.uint8
    raw_01 = rgb.astype(np.float32) / 255.0 if is_u8 else np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h_in, w_in = int(raw_01.shape[0]), int(raw_01.shape[1])
    eff_scale = float(scale)
    h_out = int(round(float(h_in) * eff_scale))
    w_out = int(round(float(w_in) * eff_scale))

    dev = _resolve_device(device) if device is not None else (
        next(model.parameters()).device if next(model.parameters(), None) is not None else _resolve_device("auto")
    )

    # Step 1: Pre-fill WSI 3x3 warped borders & circular smartphone eyepiece field stops (BLIND-05)
    eyepiece_info: Dict[str, Any] = {
        "is_eyepiece_circle": False,
        "circle_cx_cy_r": None,
        "estimated_mpp_from_fn": None,
    }
    if guard_wsi_borders:
        border_core, border_dil = detect_wsi_warp_border_mask(raw_01)
        obj_mag_val = 4.0 if str(mag).strip().upper().startswith("4X") else 10.0
        eyepiece_safe, eyepiece_info = detect_eyepiece_field_stop_mask(raw_01, obj_mag=obj_mag_val)
        if eyepiece_info.get("is_eyepiece_circle") and eyepiece_info.get("circle_cx_cy_r") is not None:
            cx_e, cy_e, r_e = eyepiece_info["circle_cx_cy_r"]
            yy_e, xx_e = np.ogrid[0:h_in, 0:w_in]
            eyepiece_core = (
                np.hypot(xx_e.astype(np.float32) - float(cx_e), yy_e.astype(np.float32) - float(cy_e))
                >= float(r_e)
            )
            border_core = border_core | eyepiece_core
            border_dil = border_dil | eyepiece_safe
        work_01, _ = prefill_wsi_warp_borders(raw_01, border_dil)
    else:
        border_core = np.zeros((h_in, w_in), dtype=bool)
        border_dil = border_core
        work_01 = raw_01.copy()

    # Step 2: Illumination flat-fielding + hospital lamp glass white-balance alignment (mag-aware target_luma)
    if normalize_illum:
        work_01, illum_info = normalize_source_tho_illumination(
            work_01,
            mag=mag,
            wb_strength=wb_strength,
            valid_mask=(~border_dil if guard_wsi_borders else ~border_core),
            return_info=True,
        )
    else:
        illum_info = {"valid_anchor": False, "vignette_drop_pct": 0.0, "wb_gains": [1.0, 1.0, 1.0]}

    th = min(int(tile_in), h_in)
    tw = min(int(tile_in), w_in)
    ov_y = min(int(overlap_in), th - 1) if th > 1 else 0
    ov_x = min(int(overlap_in), tw - 1) if tw > 1 else 0
    y_starts = compute_tile_starts(h_in, th, ov_y)
    x_starts = compute_tile_starts(w_in, tw, ov_x)
    y_spans = [(int(round(y0 * eff_scale)), min(h_out, int(round((y0 + th) * eff_scale)))) for y0 in y_starts]
    x_spans = [(int(round(x0 * eff_scale)), min(w_out, int(round((x0 + tw) * eff_scale)))) for x0 in x_starts]

    use_memmap = (h_out * w_out) > int(max_ram_pixels)
    tmpdir_ctx = tempfile.TemporaryDirectory(prefix="tt_boost_") if use_memmap else None
    acc: Any = None
    wsum: Any = None
    var_acc: Any = None
    try:
        if use_memmap and tmpdir_ctx is not None:
            td = Path(tmpdir_ctx.name)
            acc = np.memmap(str(td / "acc.dat"), dtype=np.float32, mode="w+", shape=(h_out, w_out, 3))
            wsum = np.memmap(str(td / "wsum.dat"), dtype=np.float32, mode="w+", shape=(h_out, w_out))
            var_acc = np.memmap(str(td / "var.dat"), dtype=np.float32, mode="w+", shape=(h_out, w_out))
            for rs in range(0, h_out, 512):
                re = min(h_out, rs + 512)
                acc[rs:re] = 0.0
                wsum[rs:re] = 0.0
                var_acc[rs:re] = 0.0
        else:
            acc = np.zeros((h_out, w_out, 3), dtype=np.float32)
            wsum = np.zeros((h_out, w_out), dtype=np.float32)
            var_acc = np.zeros((h_out, w_out), dtype=np.float32)

        for yi, y0 in enumerate(y_starts):
            yo0, yo1 = y_spans[yi]
            wy = make_1d_blend_weights(
                yo1 - yo0,
                y_spans[yi - 1][1] if yi > 0 else None,
                y_spans[yi + 1][0] if yi + 1 < len(y_spans) else None,
                yo0,
                mode=blend,
            )
            for xi, x0 in enumerate(x_starts):
                xo0, xo1 = x_spans[xi]
                wx = make_1d_blend_weights(
                    xo1 - xo0,
                    x_spans[xi - 1][1] if xi > 0 else None,
                    x_spans[xi + 1][0] if xi + 1 < len(x_spans) else None,
                    xo0,
                    mode=blend,
                )
                w2d = wy[:, None] * wx[None, :]
                patch = work_01[y0 : y0 + th, x0 : x0 + tw]
                t_patch = (
                    torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)))
                    .unsqueeze(0)
                    .to(dev, dtype=torch.float32)
                    * 2.0
                    - 1.0
                )
                pred_m11, stats = od_equivariant_tta_predict(
                    model,
                    t_patch,
                    views=views,
                    mode=tta_mode,
                    coh_sigma=coh_sigma,
                    sharpness_weight=sharpness_weight,
                    scale=eff_scale,
                    amp=amp,
                    return_stats=True,
                )
                pred_01 = ((pred_m11[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy()
                tvar = stats["tta_var_od"][0, 0].float().cpu().numpy()
                if pred_01.shape[0] != (yo1 - yo0) or pred_01.shape[1] != (xo1 - xo0):
                    pred_01 = pred_01[: yo1 - yo0, : xo1 - xo0]
                    tvar = tvar[: yo1 - yo0, : xo1 - xo0]
                acc[yo0:yo1, xo0:xo1] += pred_01 * w2d[..., None]
                wsum[yo0:yo1, xo0:xo1] += w2d
                var_acc[yo0:yo1, xo0:xo1] += tvar * w2d

        out_01 = np.empty((h_out, w_out, 3), dtype=np.float32)
        tta_var_full = np.empty((h_out, w_out), dtype=np.float32)
        for rs in range(0, h_out, 512):
            re = min(h_out, rs + 512)
            denom = np.maximum(wsum[rs:re, :, None], 1e-8)
            out_01[rs:re] = np.clip(acc[rs:re] / denom, 0.0, 1.0)
            tta_var_full[rs:re] = var_acc[rs:re] / np.maximum(wsum[rs:re], 1e-8)

        # Step 3: Guard v2.1 dust/scratch/bubble lock + WSI/eyepiece border restoration
        # BLIND-01: pass flat-fielded & white-balanced `work_01` (NOT raw warm Halogen `raw_01`)
        # so Guard v2.1 chroma/luma gates achieve 100% recall under 2200K-3200K halogen lamps.
        eff_dust = resolve_dust_lock_area(dust_lock, mag=mag)
        if eff_dust > 0:
            out_01 = apply_isolated_micro_dust_lock(
                work_01,
                out_01,
                max_dust_area=eff_dust,
                enable_scratch=True,
                enable_bubble=True,
            )
        if guard_wsi_borders and bool(border_core.any()):
            border_out = _warp_2d_exact_3x3(border_core, (h_out, w_out), is_mask=True)
            sx = float(w_in) / float(max(1, w_out))
            sy = float(h_in) / float(max(1, h_out))
            same_hw = (h_out == h_in) and (w_out == w_in)
            for rs in range(0, h_out, 512):
                re = min(h_out, rs + 512)
                bm = border_out[rs:re]
                if bool(bm.any()):
                    if same_hw:
                        raw_strip = raw_01[rs:re]
                    else:
                        bh = re - rs
                        H_strip = np.array(
                            [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, (rs + 0.5) * sy - 0.5], [0.0, 0.0, 1.0]],
                            dtype=np.float64,
                        )
                        raw_strip = cv2.warpPerspective(
                            raw_01,
                            H_strip,
                            (w_out, bh),
                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                    out_01[rs:re][bm] = raw_strip[bm]

        out_final = (
            np.clip(out_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8) if is_u8 else out_01.astype(np.float32)
        )
        meta: Dict[str, Any] = {
            "illumination": illum_info,
            "eyepiece_field_stop": eyepiece_info,
            "views": int(views),
            "tta_mode": tta_mode,
        }
        if compute_trust:
            raw_for_focus = rgb if is_u8 else np.clip(raw_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            work_for_trust = np.clip(work_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            he_for_trust = out_final if is_u8 else np.clip(out_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            trust_map, trust_summary = compute_optical_trust_map(
                work_for_trust,
                he_for_trust,
                tta_var=(tta_var_full if int(views) > 1 else None),
                mag=mag,
                max_dust_area=eff_dust,
                raw_focus_tho_u8=raw_for_focus,
                border_mask_in=(border_core if guard_wsi_borders else None),
            )
            meta["trust_summary"] = trust_summary
            meta["trust_map"] = trust_map
        return out_final, meta
    finally:
        if tmpdir_ctx is not None:
            del acc, wsum, var_acc
            tmpdir_ctx.cleanup()


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Optical Test-Time Boosted Inference & Clinical Trust Map")
    ap.add_argument("--ckpt", required=True, help="HE-CUT ResnetGenerator checkpoint (g_ema_best.pth)")
    ap.add_argument("--input", required=True, help="Input image file or directory")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--mag", choices=["4X", "10X"], default="10X")
    ap.add_argument("--views", type=int, choices=[1, 2, 4, 8], default=4)
    ap.add_argument("--tta-mode", choices=["od_trim50_coh", "od_medoid_coh", "od_mean", "rgb_mean"], default="od_trim50_coh")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--normalize-illum", type=int, default=1)
    ap.add_argument("--wb-strength", type=float, default=1.0)
    ap.add_argument("--dust-lock", type=int, default=-1)
    ap.add_argument("--save-trust", type=int, default=1)
    ap.add_argument("--device", default="auto")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_argparser().parse_args(argv)
    model = load_generator(a.ckpt, device=a.device)
    inp = Path(a.input)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = (
        [inp]
        if inp.is_file()
        else sorted(p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS)
    )
    for fp in files:
        rgb_u8 = np.clip(load_native_rgb_01(fp) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        pred_u8, meta = boosted_infer_fov(
            model,
            rgb_u8,
            mag=a.mag,
            tile_in=a.tile,
            overlap_in=a.overlap,
            views=a.views,
            tta_mode=a.tta_mode,
            normalize_illum=bool(a.normalize_illum),
            wb_strength=a.wb_strength,
            dust_lock=a.dust_lock,
            device=a.device,
            compute_trust=bool(a.save_trust),
        )
        Image.fromarray(pred_u8).save(out_dir / f"{fp.stem}_boosted.png")
        if bool(a.save_trust) and "trust_summary" in meta:
            tmap_u8 = np.clip(meta["trust_map"] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            Image.fromarray(tmap_u8).save(out_dir / f"{fp.stem}_trust.png")
            (out_dir / f"{fp.stem}_trust.json").write_text(
                json.dumps(meta["trust_summary"], indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    main()
