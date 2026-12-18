"""Same-slide 4X THÔ <-> 10X THÔ registration & 10X Teacher Distillation bank builder.

Builds a disk-backed ``uint8`` memmap bank of physically co-localized cross-objective
pairs for 2.5x Optical Super-Resolution Virtual Staining (``4X THÔ -> 10X H&E``):

- Enforces zero patient leakage via ``docs_nckh/research/data-miner/ctup_cohort_manifest.json``
  (35 train / 5 val / 6 test fixed split) or ``build_patient_split_from_roots``.
- Normalizes mixed 0.70x camera frames (``2688x1512 -> 3840x2160``) via
  :func:`normalize_pixel_pitch` on both 4X and 10X before registration.
- Registers each patient's ``10X_THÔ`` FOV inside its matching ``4X_THÔ`` FOV using a
  strictly 3x3 homogeneous Homography ``H_10x_to_4x`` (AGENTS.md Invariant #1:
  ``cv2.findHomography`` + ``cv2.findTransformECC(..., cv2.MOTION_HOMOGRAPHY)`` +
  ``cv2.warpPerspective``) combining multi-scale SIFT/ORB+RANSAC and normalized
  template correlation at 0.40x pitch.
- Strictly validates ``det > 0``, ``scale_ratio in [2.25, 2.75]``, bounded anisotropy,
  and ``NCC`` + ``edge_corr`` thresholds so only 100% same-physical-location pairs pass.
- Extracts exact 2.50x pixel-center-aligned isotopic pairs ``(crop_4x [160x160],
  crop_10x [400x400])`` with zero resampling on the native 1:1 10X crop, applies 1:1
  Laplacian variance focus QC (AGENTS.md Invariant #2), and runs batched GPU Teacher
  Distillation through the frozen 10X champion (``load_generator`` / ``G_ema``) to write:
    - ``{split}_sr_x4x.npy``        ``(N, 160, 160, 3)`` uint8
    - ``{split}_sr_x10x_tho.npy``   ``(N, 400, 400, 3)`` uint8
    - ``{split}_sr_y10x_he.npy``    ``(N, 400, 400, 3)`` uint8
    - ``{split}_sr_m_tissue.npy``   ``(N, 400, 400)``    uint8 (0..255)
    - ``{split}_sr_m_glass.npy``    ``(N, 400, 400)``    uint8 (0..255)
    - ``{split}_sr_meta.json``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench.data import (
    DEFAULT_MANIFEST_PATH,
    SlideRecord,
    build_patient_split_from_roots,
    compute_adaptive_tissue_glass_masks,
    discover_deduplicated_slides,
    load_native_rgb_01,
    load_patient_split_manifest,
)

from .infer import (
    _pad_to_multiple,
    _resolve_device,
    apply_isolated_micro_dust_lock,
    load_generator,
)
from .patch_bank import crop_laplacian_var, normalize_pixel_pitch, tissue_fraction_map

DEFAULT_SR_SCALE = 2.5
DEFAULT_CROP_4X = 160
DEFAULT_CROP_10X = 400


@dataclass
class SRPairRegistrationResult:
    """Verified 3x3 cross-objective registration result (10X THÔ -> 4X THÔ)."""

    accepted: bool
    H_10x_to_4x: np.ndarray  # (3, 3) float64
    scale_ratio: float  # optical zoom 10X/4X (~2.50)
    det_10x_to_4x: float
    anisotropy: float
    ncc: float
    edge_corr: float
    overlap_frac: float
    method: str
    reason: str = "ok"


def _tissue_masked_lap_var_u8(rgb_u8: np.ndarray) -> float:
    """Native 1:1 sensor Laplacian variance strictly over tissue pixels (protects sharp border crops)."""
    rgb_01 = rgb_u8.astype(np.float32) / 255.0
    lum = 0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2]
    chroma = rgb_01.max(axis=2) - rgb_01.min(axis=2)
    k3 = np.ones((3, 3), np.uint8)
    l_range3 = cv2.dilate(lum, k3) - cv2.erode(lum, k3)
    bg = float(np.percentile(lum, 92))
    is_tis = ((bg - lum) > 0.05) | (l_range3 > 0.05) | (chroma > 0.05)
    tis_core = cv2.erode(is_tis.astype(np.uint8), k3, iterations=1) > 0
    if int(tis_core.sum()) < 64:
        return crop_laplacian_var(rgb_u8)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[tis_core].var())


def _has_cross_capture_reticle_mismatch(
    crop4_01: np.ndarray,
    crop10_01: np.ndarray,
    max_tis_diff: float = 0.22,
    dark_10x_thresh: float = 0.35,
    max_dark_on_clean_glass_frac: float = 0.015,
) -> bool:
    """Detect cross-capture foreign objects (reticle / pen mark / dust) present ONLY in 10X (#532)."""
    h4, w4 = int(crop4_01.shape[0]), int(crop4_01.shape[1])
    lum4 = _to_gray_f32(crop4_01)
    lum10 = cv2.resize(_to_gray_f32(crop10_01), (w4, h4), interpolation=cv2.INTER_AREA)
    bg4 = max(float(np.percentile(lum4, 92)), 0.35)
    bg10 = max(float(np.percentile(lum10, 92)), 0.35)

    tis4 = (bg4 - lum4) > 0.07
    tis10 = (bg10 - lum10) > 0.07
    if abs(float(tis10.mean()) - float(tis4.mean())) > float(max_tis_diff):
        return True

    # Eroded clean 4X glass vs dark foreign object in 10X (reticle bar / pen mark dropped between captures)
    clean_glass_4 = cv2.erode(((bg4 - lum4) < 0.04).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    foreign_dark = clean_glass_4 & (lum10 < float(dark_10x_thresh)) & ((bg10 - lum10) > 0.25)
    return float(foreign_dark.mean()) > float(max_dark_on_clean_glass_frac)


def _to_gray_f32(rgb_01: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2],
        dtype=np.float32,
    )


def _grad_mag_f32(gray_f32: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray_f32, (3, 3), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 16 or b.size < 16:
        return 0.0
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    ac = a64 - a64.mean()
    bc = b64 - b64.mean()
    denom = float(math.sqrt(float((ac * ac).sum()) * float((bc * bc).sum())))
    if denom < 1e-9:
        return 0.0
    val = float((ac * bc).sum() / denom)
    return float(max(-1.0, min(1.0, val)))


def _flatfield_radial_vignette_gray(
    rgb_01: np.ndarray,
    prior_drop: float = 0.16,
    ds: int = 8,
) -> np.ndarray:
    """2-DOF glass-anchored radial vignette normalizer (registration/NCC proxy ONLY; raw RGB untouched)."""
    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    gray = _to_gray_f32(rgb_01)
    hs, ws = max(16, h // ds), max(16, w // ds)
    rgb_s = cv2.resize(rgb_01, (ws, hs), interpolation=cv2.INTER_AREA)
    gray_s = _to_gray_f32(rgb_s)

    t_s = torch.from_numpy(np.ascontiguousarray(rgb_s.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        m_glass_t, _ = compute_adaptive_tissue_glass_masks(t_s)
    mg = cv2.erode((m_glass_t[0, 0].numpy() > 0.65).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0

    cy, cx = (hs - 1) * 0.5, (ws - 1) * 0.5
    rmax2 = max(cx * cx + cy * cy, 1.0)
    yy, xx = np.mgrid[0:hs, 0:ws].astype(np.float64)
    rho2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / rmax2

    n_glass = int(mg.sum())
    glass_frac = float(n_glass) / float(hs * ws)
    if n_glass >= 32:
        g_vals = gray_s[mg].astype(np.float64)
        r_vals = rho2[mg]
        inner = g_vals[r_vals <= float(np.percentile(r_vals, 35))]
        c0 = float(np.median(inner)) if inner.size >= 8 else float(np.percentile(g_vals, 85))
        c0 = max(c0, 0.25)
        dr = r_vals - float(r_vals.mean())
        y_rel = 1.0 - (g_vals / c0)
        dy = y_rel - float(y_rel.mean())
        rad_span = float(np.percentile(r_vals, 95) - np.percentile(r_vals, 5))
        conf = min(1.0, (glass_frac / 0.12) * (rad_span / 0.35))
        lam = max(0.05, (1.0 - conf) * 4.0)
        alpha = float(((dr * dy).sum() + lam * prior_drop) / ((dr * dr).sum() + lam))
        alpha = float(max(0.0, min(0.26, alpha)))
    else:
        c0 = max(float(np.percentile(gray_s, 92)), 0.25)
        alpha = float(max(0.0, min(0.26, prior_drop)))

    profile_s = np.maximum(c0 * (1.0 - alpha * rho2), 0.20).astype(np.float32)
    gain = cv2.resize((0.75 / profile_s).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(gray * gain, 0.0, 1.0).astype(np.float32)


def _local_flat_ncc(g4_flat: np.ndarray, g10_ds_flat: np.ndarray, sigma_bg: float = 48.0) -> float:
    """Illumination-detrended Pearson NCC immune to peripheral vignette & NA scattering offset."""
    f4 = g4_flat / np.maximum(cv2.GaussianBlur(g4_flat, (0, 0), sigma_bg), 0.10)
    f10 = g10_ds_flat / np.maximum(cv2.GaussianBlur(g10_ds_flat, (0, 0), sigma_bg), 0.10)
    return max(_pearson_corr(g4_flat, g10_ds_flat), _pearson_corr(f4, f10))


def _refine_patch_local_translation_3x3(
    flat_gray4: np.ndarray,
    flat_gray10_crop: np.ndarray,
    H_dst4_to_src4: np.ndarray,
    crop_4x: int = DEFAULT_CROP_4X,
    pad_4x: int = 4,
    max_shift_4x: float = 2.4,
    margin: float = 2.0,
) -> Tuple[np.ndarray, float, float, float]:
    """Fold sub-pixel patch-local shift ``(du4, dv4)`` into 3x3 ``H_dst4_to_src4`` (<= 6 px_10x)."""
    h4, w4 = int(flat_gray4.shape[0]), int(flat_gray4.shape[1])
    # Match 10X OTF to 4X OTF (sigma_delta = 1.0 px_10x) before 0.40x INTER_AREA
    g10_ds = cv2.resize(
        cv2.GaussianBlur(flat_gray10_crop, (5, 5), 1.0), (crop_4x, crop_4x), interpolation=cv2.INTER_AREA
    )

    T_unpad = np.array([[1.0, 0.0, -float(pad_4x)], [0.0, 1.0, -float(pad_4x)], [0.0, 0.0, 1.0]], dtype=np.float64)
    pad_sz = int(crop_4x + 2 * pad_4x)
    g4_pad = cv2.warpPerspective(
        flat_gray4,
        H_dst4_to_src4 @ T_unpad,
        (pad_sz, pad_sz),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    g4_init = g4_pad[pad_4x : pad_4x + crop_4x, pad_4x : pad_4x + crop_4x]
    ncc_init = _local_flat_ncc(g4_init, g10_ds)
    edge_g10 = _grad_mag_f32(g10_ds)
    score_init = 0.55 * ncc_init + 0.45 * _pearson_corr(_grad_mag_f32(g4_init), edge_g10)

    dog10 = cv2.GaussianBlur(g10_ds, (3, 3), 0.6) - cv2.GaussianBlur(g10_ds, (0, 0), 20.0)
    dog4_pad = cv2.GaussianBlur(g4_pad, (3, 3), 0.6) - cv2.GaussianBlur(g4_pad, (0, 0), 20.0)
    if float(dog10.std()) < 0.008 or float(dog4_pad.std()) < 0.008:
        return H_dst4_to_src4, ncc_init, 0.0, 0.0

    _, _, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(dog4_pad, dog10, cv2.TM_CCOEFF_NORMED))
    du_seed = float(max_loc[0] - pad_4x)
    dv_seed = float(max_loc[1] - pad_4x)
    if math.hypot(du_seed, dv_seed) > max_shift_4x + 0.75:
        du_seed, dv_seed = 0.0, 0.0

    warp_mat = np.array([[1.0, 0.0, float(pad_4x) + du_seed], [0.0, 1.0, float(pad_4x) + dv_seed]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)
    du4, dv4 = du_seed, dv_seed
    try:
        _, warp_opt = cv2.findTransformECC(
            dog10, dog4_pad, warp_mat, cv2.MOTION_TRANSLATION, criteria, inputMask=None, gaussFiltSize=3
        )
        cand_du = float(warp_opt[0, 2]) - float(pad_4x)
        cand_dv = float(warp_opt[1, 2]) - float(pad_4x)
        if math.isfinite(cand_du) and math.isfinite(cand_dv):
            du4, dv4 = cand_du, cand_dv
    except cv2.error:
        pass

    norm = math.hypot(du4, dv4)
    if norm > max_shift_4x:
        du4 *= max_shift_4x / norm
        dv4 *= max_shift_4x / norm

    H_ref = H_dst4_to_src4 @ np.array([[1.0, 0.0, du4], [0.0, 1.0, dv4], [0.0, 0.0, 1.0]], dtype=np.float64)
    corners_4 = np.array(
        [[0.0, 0.0, 1.0], [crop_4x - 1.0, 0.0, 1.0], [crop_4x - 1.0, crop_4x - 1.0, 1.0], [0.0, crop_4x - 1.0, 1.0]],
        dtype=np.float64,
    )
    cp = corners_4 @ H_ref.T
    if np.any(cp[:, 2] <= 1e-4):
        return H_dst4_to_src4, ncc_init, 0.0, 0.0
    cx4, cy4 = cp[:, 0] / cp[:, 2], cp[:, 1] / cp[:, 2]
    if (
        float(cx4.min()) < margin
        or float(cx4.max()) > float(w4 - 1) - margin
        or float(cy4.min()) < margin
        or float(cy4.max()) > float(h4 - 1) - margin
    ):
        return H_dst4_to_src4, ncc_init, 0.0, 0.0

    g4_ref = cv2.warpPerspective(
        flat_gray4, H_ref, (crop_4x, crop_4x), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    ncc_ref = _local_flat_ncc(g4_ref, g10_ds)
    score_ref = 0.55 * ncc_ref + 0.45 * _pearson_corr(_grad_mag_f32(g4_ref), edge_g10)
    if score_ref < score_init + 0.002:
        return H_dst4_to_src4, ncc_init, 0.0, 0.0
    return H_ref, ncc_ref, du4, dv4


def homography_geometry_stats(
    H_10x_to_4x: np.ndarray,
    h10: int,
    w10: int,
    h4: int,
    w4: int,
) -> Tuple[bool, float, float, float, float]:
    """Inspect 3x3 ``H_10x_to_4x`` local Jacobian at 10X center and 4-corner validity.

    Returns:
        ``(valid_proj, det_10x_to_4x, scale_ratio, anisotropy, overlap_frac)``
    """
    H = np.asarray(H_10x_to_4x, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(float(H[2, 2])) < 1e-12:
        return False, 0.0, 0.0, float("inf"), 0.0
    H = H / float(H[2, 2])

    corners = np.array(
        [[0.0, 0.0, 1.0], [w10 - 1.0, 0.0, 1.0], [w10 - 1.0, h10 - 1.0, 1.0], [0.0, h10 - 1.0, 1.0]],
        dtype=np.float64,
    )
    proj = corners @ H.T
    if not np.all(np.isfinite(proj)) or np.any(proj[:, 2] <= 1e-4):
        return False, 0.0, 0.0, float("inf"), 0.0

    # Local Jacobian of (X, Y) = (u/w, v/w) at 10X image center
    cx = (float(w10) - 1.0) * 0.5
    cy = (float(h10) - 1.0) * 0.5
    u = H[0, 0] * cx + H[0, 1] * cy + H[0, 2]
    v = H[1, 0] * cx + H[1, 1] * cy + H[1, 2]
    w = H[2, 0] * cx + H[2, 1] * cy + H[2, 2]
    if abs(w) < 1e-6:
        return False, 0.0, 0.0, float("inf"), 0.0
    inv_w2 = 1.0 / (w * w)
    J = np.array(
        [
            [(H[0, 0] * w - u * H[2, 0]) * inv_w2, (H[0, 1] * w - u * H[2, 1]) * inv_w2],
            [(H[1, 0] * w - v * H[2, 0]) * inv_w2, (H[1, 1] * w - v * H[2, 1]) * inv_w2],
        ],
        dtype=np.float64,
    )
    det_val = float(np.linalg.det(J))
    if det_val <= 1e-9 or not math.isfinite(det_val):
        return False, det_val, 0.0, float("inf"), 0.0

    sv = np.linalg.svd(J, compute_uv=False)
    s_max = float(sv[0])
    s_min = float(sv[1])
    anisotropy = float(s_max / max(s_min, 1e-9))
    scale_ratio = float(1.0 / math.sqrt(det_val))

    # Approximate overlap fraction via coarse 16x16 grid in 10X
    gy = np.linspace(0.0, float(h10 - 1), 16, dtype=np.float64)
    gx = np.linspace(0.0, float(w10 - 1), 16, dtype=np.float64)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size, dtype=np.float64)], axis=1)
    p4 = pts @ H.T
    good_w = p4[:, 2] > 1e-4
    x4 = np.where(good_w, p4[:, 0] / np.where(good_w, p4[:, 2], 1.0), -1.0)
    y4 = np.where(good_w, p4[:, 1] / np.where(good_w, p4[:, 2], 1.0), -1.0)
    in_bounds = good_w & (x4 >= 0.0) & (x4 <= float(w4 - 1)) & (y4 >= 0.0) & (y4 <= float(h4 - 1))
    overlap_frac = float(in_bounds.mean())
    return True, det_val, scale_ratio, anisotropy, overlap_frac


def _pixel_center_scale_matrix(sx: float, sy: float) -> np.ndarray:
    """Exact 3x3 pixel-center scaling matrix matching ``cv2.resize(..., INTER_AREA)``."""
    return np.array(
        [
            [float(sx), 0.0, 0.5 * (float(sx) - 1.0)],
            [0.0, float(sy), 0.5 * (float(sy) - 1.0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _evaluate_alignment_metrics(
    gray4: np.ndarray,
    grad4: np.ndarray,
    gray10: np.ndarray,
    grad10: np.ndarray,
    H_10x_to_4x: np.ndarray,
    max_eval_side: int = 1280,
) -> Tuple[float, float]:
    """Warp 10X gray & grad onto 4X via ``cv2.warpPerspective`` and compute ``(ncc, edge_corr)``."""
    h4, w4 = gray4.shape[:2]
    h10, w10 = gray10.shape[:2]
    s_eval = min(1.0, float(max_eval_side) / float(max(h4, w4)))
    eh4 = max(16, int(round(h4 * s_eval)))
    ew4 = max(16, int(round(w4 * s_eval)))
    sx4 = float(ew4) / float(w4)
    sy4 = float(eh4) / float(h4)

    if s_eval < 0.999:
        g4_e = cv2.resize(gray4, (ew4, eh4), interpolation=cv2.INTER_AREA)
        e4_e = cv2.resize(grad4, (ew4, eh4), interpolation=cv2.INTER_AREA)
    else:
        g4_e, e4_e = gray4, grad4

    # Downsample 10X to roughly match eval 4X pixel pitch before warping (anti-aliased)
    s10 = min(1.0, 0.45 * s_eval)
    eh10 = max(16, int(round(h10 * s10)))
    ew10 = max(16, int(round(w10 * s10)))
    sx10 = float(ew10) / float(w10)
    sy10 = float(eh10) / float(h10)
    if s10 < 0.999:
        g10_e = cv2.resize(gray10, (ew10, eh10), interpolation=cv2.INTER_AREA)
        e10_e = cv2.resize(grad10, (ew10, eh10), interpolation=cv2.INTER_AREA)
    else:
        g10_e, e10_e = gray10, grad10

    S_out = _pixel_center_scale_matrix(sx4, sy4)
    S_in_inv = _pixel_center_scale_matrix(1.0 / sx10, 1.0 / sy10)
    H_eval = S_out @ H_10x_to_4x @ S_in_inv

    ones10 = np.ones((eh10, ew10), dtype=np.uint8)
    valid = cv2.warpPerspective(
        ones10, H_eval, (ew4, eh4), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    if int(valid.sum()) < 64:
        return 0.0, 0.0
    valid_eroded = cv2.erode(valid, np.ones((3, 3), np.uint8), iterations=1) > 0
    if int(valid_eroded.sum()) < 32:
        valid_eroded = valid > 0

    g10_w = cv2.warpPerspective(
        g10_e, H_eval, (ew4, eh4), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    e10_w = cv2.warpPerspective(
        e10_e, H_eval, (ew4, eh4), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )

    ncc = _pearson_corr(g4_e[valid_eroded], g10_w[valid_eroded])
    edge_corr = _pearson_corr(e4_e[valid_eroded], e10_w[valid_eroded])
    return ncc, edge_corr


def _feature_ransac_candidate(
    gray4: np.ndarray,
    gray10: np.ndarray,
    nominal_scale: float = DEFAULT_SR_SCALE,
    max_work_side: int = 1600,
) -> Optional[Tuple[np.ndarray, str]]:
    """Estimate 3x3 ``H_10x_to_4x`` via SIFT (or ORB fallback) + Lowe ratio + RANSAC."""
    h4, w4 = gray4.shape[:2]
    h10, w10 = gray10.shape[:2]
    s4 = min(1.0, float(max_work_side) / float(max(h4, w4)))
    w4_s = max(32, int(round(w4 * s4)))
    h4_s = max(32, int(round(h4 * s4)))
    sx4, sy4 = float(w4_s) / float(w4), float(h4_s) / float(h4)

    # Match 10X downsampled pitch to 4X working pitch (1 / nominal_scale * s4)
    s10 = min(1.0, s4 / float(nominal_scale))
    w10_s = max(32, int(round(w10 * s10)))
    h10_s = max(32, int(round(h10 * s10)))
    sx10, sy10 = float(w10_s) / float(w10), float(h10_s) / float(h10)

    u4 = np.clip(
        cv2.resize(gray4, (w4_s, h4_s), interpolation=cv2.INTER_AREA) * 255.0 + 0.5, 0.0, 255.0
    ).astype(np.uint8)
    u10 = np.clip(
        cv2.resize(gray10, (w10_s, h10_s), interpolation=cv2.INTER_AREA) * 255.0 + 0.5, 0.0, 255.0
    ).astype(np.uint8)

    # Local CLAHE contrast enhancement helps low-contrast unstained THÔ slides
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    u4_eq = clahe.apply(u4)
    u10_eq = clahe.apply(u10)

    detectors: List[Tuple[str, Any, int]] = []
    if hasattr(cv2, "SIFT_create"):
        detectors.append(("sift_ransac", cv2.SIFT_create(nfeatures=4000), cv2.NORM_L2))
    detectors.append(("orb_ransac", cv2.ORB_create(nfeatures=4000), cv2.NORM_HAMMING))

    S4_inv = _pixel_center_scale_matrix(1.0 / sx4, 1.0 / sy4)
    S10 = _pixel_center_scale_matrix(sx10, sy10)

    for name, det, norm_type in detectors:
        kp4, des4 = det.detectAndCompute(u4_eq, None)
        kp10, des10 = det.detectAndCompute(u10_eq, None)
        if des4 is None or des10 is None or len(kp4) < 8 or len(kp10) < 8:
            continue
        matcher = cv2.BFMatcher(norm_type, crossCheck=False)
        raw_matches = matcher.knnMatch(des10, des4, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 8:
            continue
        pts10 = np.float32([kp10[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts4 = np.float32([kp4[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H_small, inliers = cv2.findHomography(pts10, pts4, cv2.RANSAC, 4.0)
        if H_small is None or inliers is None or int(inliers.sum()) < 8:
            continue
        H_full = S4_inv @ H_small.astype(np.float64) @ S10
        if abs(float(H_full[2, 2])) < 1e-12:
            continue
        return H_full / float(H_full[2, 2]), name
    return None


def _template_multiscale_candidate(
    gray4: np.ndarray,
    grad4: np.ndarray,
    gray10: np.ndarray,
    grad10: np.ndarray,
    nominal_scale: float = DEFAULT_SR_SCALE,
    scale_factors: Sequence[float] = (0.94, 0.97, 1.00, 1.03, 1.06),
    coarse_max_side: int = 768,
) -> Optional[Tuple[np.ndarray, str]]:
    """Global multi-scale NCC template search at ~0.40x pitch on intensity + gradient."""
    h4, w4 = gray4.shape[:2]
    h10, w10 = gray10.shape[:2]
    s_c = min(1.0, float(coarse_max_side) / float(max(h4, w4)))
    cw4 = max(32, int(round(w4 * s_c)))
    ch4 = max(32, int(round(h4 * s_c)))
    sx4, sy4 = float(cw4) / float(w4), float(ch4) / float(h4)

    g4_c = cv2.resize(gray4, (cw4, ch4), interpolation=cv2.INTER_AREA)
    e4_c = cv2.resize(grad4, (cw4, ch4), interpolation=cv2.INTER_AREA)

    best_score = -2.0
    best_H: Optional[np.ndarray] = None

    for sf in scale_factors:
        eff_scale = float(nominal_scale) * float(sf)
        tw = max(16, int(round((w10 / eff_scale) * sx4)))
        th = max(16, int(round((h10 / eff_scale) * sy4)))
        if tw >= cw4 - 2 or th >= ch4 - 2:
            continue
        g10_t = cv2.resize(gray10, (tw, th), interpolation=cv2.INTER_AREA)
        e10_t = cv2.resize(grad10, (tw, th), interpolation=cv2.INTER_AREA)
        if float(g10_t.std()) < 1e-4 and float(e10_t.std()) < 1e-4:
            continue

        res_g = cv2.matchTemplate(g4_c, g10_t, cv2.TM_CCOEFF_NORMED)
        res_e = cv2.matchTemplate(e4_c, e10_t, cv2.TM_CCOEFF_NORMED)
        comb = 0.5 * res_g + 0.5 * res_e
        _, max_val, _, max_loc = cv2.minMaxLoc(comb)
        if float(max_val) > best_score:
            best_score = float(max_val)
            tx_c, ty_c = float(max_loc[0]), float(max_loc[1])
            sx10_t, sy10_t = float(tw) / float(w10), float(th) / float(h10)
            S4_inv = _pixel_center_scale_matrix(1.0 / sx4, 1.0 / sy4)
            T_c = np.array([[1.0, 0.0, tx_c], [0.0, 1.0, ty_c], [0.0, 0.0, 1.0]], dtype=np.float64)
            S10_t = _pixel_center_scale_matrix(sx10_t, sy10_t)
            best_H = S4_inv @ T_c @ S10_t
            best_H /= float(best_H[2, 2])

    if best_H is None:
        return None
    return best_H, "template_ncc"


def _refine_homography_ecc(
    gray4: np.ndarray,
    gray10: np.ndarray,
    H_init: np.ndarray,
    max_ecc_side: int = 1920,
    n_iters: int = 80,
) -> Optional[np.ndarray]:
    """Sub-pixel 3x3 ``cv2.findTransformECC(..., MOTION_HOMOGRAPHY)`` refinement."""
    h4, w4 = gray4.shape[:2]
    h10, w10 = gray10.shape[:2]

    # Work at 4X pixel pitch on a tight cropped ROI around the mapped 10X footprint
    s4 = min(1.0, float(max_ecc_side) / float(max(h4, w4)))
    w4_e = max(32, int(round(w4 * s4)))
    h4_e = max(32, int(round(h4 * s4)))
    sx4, sy4 = float(w4_e) / float(w4), float(h4_e) / float(h4)

    s10 = min(1.0, 0.40 * s4)
    w10_e = max(32, int(round(w10 * s10)))
    h10_e = max(32, int(round(h10 * s10)))
    sx10, sy10 = float(w10_e) / float(w10), float(h10_e) / float(h10)

    g4_e = cv2.GaussianBlur(
        cv2.resize(gray4, (w4_e, h4_e), interpolation=cv2.INTER_AREA), (3, 3), 0.8
    )
    g10_e = cv2.GaussianBlur(
        cv2.resize(gray10, (w10_e, h10_e), interpolation=cv2.INTER_AREA), (3, 3), 0.8
    )

    S_out = _pixel_center_scale_matrix(sx4, sy4)
    S_out_inv = _pixel_center_scale_matrix(1.0 / sx4, 1.0 / sy4)
    S_in_inv = _pixel_center_scale_matrix(1.0 / sx10, 1.0 / sy10)
    S_in = _pixel_center_scale_matrix(sx10, sy10)
    H_e = S_out @ H_init @ S_in_inv
    H_e = H_e / float(H_e[2, 2])

    # OpenCV findTransformECC(templateImage, inputImage, warpMatrix, MOTION_HOMOGRAPHY)
    # finds warpMatrix mapping template -> input so warpPerspective(input, M, ..., WARP_INVERSE_MAP)
    # matches template. Setting template=g10_e, input=g4_e gives M = H_e (10X -> 4X directly!).
    warp_mat = H_e.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(n_iters), 1e-4)
    try:
        _, warp_refined = cv2.findTransformECC(
            g10_e,
            g4_e,
            warp_mat,
            cv2.MOTION_HOMOGRAPHY,
            criteria,
            inputMask=None,
            gaussFiltSize=3,
        )
    except cv2.error:
        return None

    H_ref_e = warp_refined.astype(np.float64)
    if not np.all(np.isfinite(H_ref_e)) or abs(float(H_ref_e[2, 2])) < 1e-9:
        return None
    H_ref_full = S_out_inv @ H_ref_e @ S_in
    if abs(float(H_ref_full[2, 2])) < 1e-12:
        return None
    return H_ref_full / float(H_ref_full[2, 2])


def register_4x_10x_tho_3x3(
    rgb_4x_01: np.ndarray,
    rgb_10x_01: np.ndarray,
    nominal_scale: float = DEFAULT_SR_SCALE,
    scale_min: float = 2.25,
    scale_max: float = 2.75,
    min_ncc: float = 0.45,
    min_edge_corr: float = 0.30,
    min_overlap: float = 0.20,
    max_anisotropy: float = 1.25,
    use_ecc: bool = True,
) -> SRPairRegistrationResult:
    """Register same-slide ``10X_THÔ`` inside ``4X_THÔ`` with a verified 3x3 Homography.

    Combines SIFT/ORB + RANSAC and multi-scale template correlation at 0.40x pitch,
    refines via 3x3 ``cv2.findTransformECC(..., MOTION_HOMOGRAPHY)``, and strictly gates
    ``det > 0``, ``scale_ratio in [scale_min, scale_max]``, ``anisotropy``, ``overlap_frac``,
    ``ncc``, and ``edge_corr``.
    """
    h4, w4 = int(rgb_4x_01.shape[0]), int(rgb_4x_01.shape[1])
    h10, w10 = int(rgb_10x_01.shape[0]), int(rgb_10x_01.shape[1])
    gray4 = _flatfield_radial_vignette_gray(rgb_4x_01, prior_drop=0.16)
    gray10 = _flatfield_radial_vignette_gray(rgb_10x_01, prior_drop=0.04)
    grad4 = _grad_mag_f32(gray4)
    grad10 = _grad_mag_f32(gray10)

    candidates: List[Tuple[np.ndarray, str]] = []
    feat_cand = _feature_ransac_candidate(gray4, gray10, nominal_scale=nominal_scale)
    if feat_cand is not None:
        candidates.append(feat_cand)
    tmpl_cand = _template_multiscale_candidate(gray4, grad4, gray10, grad10, nominal_scale=nominal_scale)
    if tmpl_cand is not None:
        candidates.append(tmpl_cand)

    best_H = np.eye(3, dtype=np.float64)
    best_method = "none"
    best_score = -10.0
    best_stats: Tuple[bool, float, float, float, float] = (False, 0.0, 0.0, float("inf"), 0.0)
    best_ncc = 0.0
    best_edge = 0.0

    for H_cand, meth in candidates:
        valid_p, det_v, sc_r, aniso, ov = homography_geometry_stats(H_cand, h10, w10, h4, w4)
        if not valid_p or det_v <= 0.0 or ov < min_overlap * 0.5:
            continue
        if sc_r < scale_min * 0.85 or sc_r > scale_max * 1.15 or aniso > max_anisotropy * 1.3:
            continue
        ncc, edge_c = _evaluate_alignment_metrics(gray4, grad4, gray10, grad10, H_cand)
        score = 0.55 * ncc + 0.45 * edge_c
        if score > best_score:
            best_score = score
            best_H = H_cand.copy()
            best_method = meth
            best_stats = (valid_p, det_v, sc_r, aniso, ov)
            best_ncc = ncc
            best_edge = edge_c

    if best_method == "none":
        return SRPairRegistrationResult(
            accepted=False,
            H_10x_to_4x=np.eye(3, dtype=np.float64),
            scale_ratio=0.0,
            det_10x_to_4x=0.0,
            anisotropy=float("inf"),
            ncc=0.0,
            edge_corr=0.0,
            overlap_frac=0.0,
            method="none",
            reason="no_valid_candidate",
        )

    if use_ecc:
        H_ecc = _refine_homography_ecc(gray4, gray10, best_H)
        if H_ecc is not None:
            vp_e, det_e, sc_e, an_e, ov_e = homography_geometry_stats(H_ecc, h10, w10, h4, w4)
            if vp_e and det_e > 0.0 and (scale_min <= sc_e <= scale_max) and an_e <= max_anisotropy:
                ncc_e, edge_e = _evaluate_alignment_metrics(gray4, grad4, gray10, grad10, H_ecc)
                if (0.55 * ncc_e + 0.45 * edge_e) >= best_score:
                    best_H = H_ecc
                    best_method = f"{best_method}+ecc"
                    best_stats = (vp_e, det_e, sc_e, an_e, ov_e)
                    best_ncc = ncc_e
                    best_edge = edge_e

    valid_p, det_v, sc_r, aniso, ov = best_stats
    reason = "ok"
    accepted = True
    if not valid_p or det_v <= 0.0:
        accepted, reason = False, "non_positive_det"
    elif not (float(scale_min) <= sc_r <= float(scale_max)):
        accepted, reason = False, f"scale_out_of_range({sc_r:.3f})"
    elif aniso > float(max_anisotropy):
        accepted, reason = False, f"high_anisotropy({aniso:.3f})"
    elif ov < float(min_overlap):
        accepted, reason = False, f"low_overlap({ov:.3f})"
    elif best_ncc < float(min_ncc):
        accepted, reason = False, f"low_ncc({best_ncc:.3f})"
    elif best_edge < float(min_edge_corr):
        accepted, reason = False, f"low_edge_corr({best_edge:.3f})"

    return SRPairRegistrationResult(
        accepted=accepted,
        H_10x_to_4x=best_H,
        scale_ratio=round(float(sc_r), 5),
        det_10x_to_4x=round(float(det_v), 6),
        anisotropy=round(float(aniso), 5),
        ncc=round(float(best_ncc), 5),
        edge_corr=round(float(best_edge), 5),
        overlap_frac=round(float(ov), 5),
        method=best_method,
        reason=reason,
    )


def extract_isotopic_sr_crops(
    rgb_4x_01: np.ndarray,
    rgb_10x_01: np.ndarray,
    H_10x_to_4x: np.ndarray,
    crop_4x: int = DEFAULT_CROP_4X,
    crop_10x: int = DEFAULT_CROP_10X,
    max_crops: int = 48,
    border_ratio: float = 0.20,
    min_tissue: float = 0.45,
    min_local_ncc: float = 0.35,
    rng: Optional[random.Random] = None,
    patch_local_ecc: bool = True,
    max_patch_shift_4x: float = 2.4,
) -> List[Tuple[np.ndarray, np.ndarray, float, float]]:
    """Extract exact pixel-center-aligned ``(crop_4x_u8, crop_10x_u8, local_ncc, lap_var_10x)``.

    ``crop_10x_u8`` is sliced strictly 1:1 from native ``rgb_10x_01`` (zero resampling blur).
    ``crop_4x_u8`` is sampled from ``rgb_4x_01`` via a composed 3x3 ``cv2.warpPerspective``
    with pixel-center mapping matching ``F.interpolate(..., scale_factor=scale, align_corners=False)``.
    """
    h4, w4 = int(rgb_4x_01.shape[0]), int(rgb_4x_01.shape[1])
    h10, w10 = int(rgb_10x_01.shape[0]), int(rgb_10x_01.shape[1])
    if h10 < crop_10x or w10 < crop_10x or h4 < crop_4x or w4 < crop_4x:
        return []

    rgen = rng if rng is not None else random.Random(2026)
    scale_x = float(crop_10x) / float(crop_4x)
    scale_y = float(crop_10x) / float(crop_4x)
    S_4_to_10 = np.array(
        [
            [scale_x, 0.0, 0.5 * (scale_x - 1.0)],
            [0.0, scale_y, 0.5 * (scale_y - 1.0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    corners_4 = np.array(
        [
            [0.0, 0.0, 1.0],
            [float(crop_4x - 1), 0.0, 1.0],
            [float(crop_4x - 1), float(crop_4x - 1), 1.0],
            [0.0, float(crop_4x - 1), 1.0],
        ],
        dtype=np.float64,
    )

    frac, ds = tissue_fraction_map(rgb_10x_01, crop=crop_10x, is_he=False)
    if frac.size == 0:
        return []

    dense = np.argwhere(frac >= float(min_tissue))
    border = np.argwhere((frac >= 0.08) & (frac < float(min_tissue)))
    # Fallback when synthetic or sparse tissue covers less than min_tissue
    if len(dense) == 0 and len(border) == 0:
        dense = np.argwhere(frac >= 0.0)

    n_border = int(round(max_crops * border_ratio)) if len(border) else 0
    n_dense = max_crops - n_border if len(dense) else 0
    if n_dense == 0 and len(border):
        n_border = max_crops

    out: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
    chosen_centers: List[Tuple[int, int]] = []
    min_center_dist2 = (crop_10x * 0.35) ** 2
    margin = 2.0
    flat_gray4 = _flatfield_radial_vignette_gray(rgb_4x_01, prior_drop=0.16)
    flat_gray10 = _flatfield_radial_vignette_gray(rgb_10x_01, prior_drop=0.04)

    for pool, target_cnt in ((dense, n_dense), (border, n_border)):
        if target_cnt <= 0 or len(pool) == 0:
            continue
        attempts = 0
        max_attempts = max(target_cnt * 12, 40)
        got = 0
        while got < target_cnt and attempts < max_attempts:
            attempts += 1
            gy, gx = pool[rgen.randrange(len(pool))]
            y10 = min(max(0, int(gy) * ds + (rgen.randrange(ds) if ds > 1 else 0)), h10 - crop_10x)
            x10 = min(max(0, int(gx) * ds + (rgen.randrange(ds) if ds > 1 else 0)), w10 - crop_10x)

            # Avoid near-duplicate overlapping crops
            if any((y10 - cy) ** 2 + (x10 - cx) ** 2 < min_center_dist2 for cy, cx in chosen_centers):
                continue

            T_10 = np.array([[1.0, 0.0, float(x10)], [0.0, 1.0, float(y10)], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_dst4_to_src4 = H_10x_to_4x @ T_10 @ S_4_to_10

            c_proj = corners_4 @ H_dst4_to_src4.T
            if np.any(c_proj[:, 2] <= 1e-4):
                continue
            cx4 = c_proj[:, 0] / c_proj[:, 2]
            cy4 = c_proj[:, 1] / c_proj[:, 2]
            if (
                float(cx4.min()) < margin
                or float(cx4.max()) > float(w4 - 1) - margin
                or float(cy4.min()) < margin
                or float(cy4.max()) > float(h4 - 1) - margin
            ):
                continue

            crop10_01 = rgb_10x_01[y10 : y10 + crop_10x, x10 : x10 + crop_10x]
            if patch_local_ecc and float(max_patch_shift_4x) > 0.0:
                H_dst4_to_src4, local_ncc, _, _ = _refine_patch_local_translation_3x3(
                    flat_gray4,
                    flat_gray10[y10 : y10 + crop_10x, x10 : x10 + crop_10x],
                    H_dst4_to_src4,
                    crop_4x=crop_4x,
                    max_shift_4x=float(max_patch_shift_4x),
                    margin=margin,
                )
            else:
                g4_f = cv2.warpPerspective(
                    flat_gray4,
                    H_dst4_to_src4,
                    (crop_4x, crop_4x),
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                g10_f = cv2.resize(
                    flat_gray10[y10 : y10 + crop_10x, x10 : x10 + crop_10x],
                    (crop_4x, crop_4x),
                    interpolation=cv2.INTER_AREA,
                )
                local_ncc = _local_flat_ncc(g4_f, g10_f)

            # Warp RAW un-flattened rgb_4x_01 via single 3x3 cv2.warpPerspective
            crop4_01 = cv2.warpPerspective(
                rgb_4x_01,
                H_dst4_to_src4,
                (crop_4x, crop_4x),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            crop4_01 = np.clip(crop4_01, 0.0, 1.0)

            g4_std = float(_to_gray_f32(crop4_01).std())
            g10_std = float(_to_gray_f32(crop10_01).std())
            if g4_std > 0.015 and g10_std > 0.015 and local_ncc < float(min_local_ncc):
                continue
            if _has_cross_capture_reticle_mismatch(crop4_01, crop10_01):
                continue

            c4_u8 = np.clip(crop4_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            c10_u8 = np.clip(crop10_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            lap_v = _tissue_masked_lap_var_u8(c10_u8)
            out.append((c4_u8, c10_u8, float(local_ncc), float(lap_v)))
            chosen_centers.append((y10, x10))
            got += 1

    return out


@torch.no_grad()
def _distill_10x_teacher_batch(
    teacher: nn.Module,
    batch_10x_u8: np.ndarray,
    device: torch.device,
    amp: bool = True,
    teacher_dust_lock: int = 900,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen 10X champion on ``(B, H, W, 3)`` uint8 THÔ crops and compute tissue/glass masks.

    Returns:
        ``(y_he_u8, m_tissue_u8, m_glass_u8)``
    """
    t01 = torch.from_numpy(np.ascontiguousarray(batch_10x_u8)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
    m_glass_t, m_tissue_t = compute_adaptive_tissue_glass_masks(t01)
    m_tissue_u8 = (m_tissue_t[:, 0].clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0).byte().cpu().numpy()
    m_glass_u8 = (m_glass_t[:, 0].clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0).byte().cpu().numpy()

    x_m11 = t01 * 2.0 - 1.0
    x_pad, ph, pw = _pad_to_multiple(x_m11, mult=4)
    use_amp = device.type == "cuda" and bool(amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        pred = teacher(x_pad)
    pred = pred.float().clamp(-1.0, 1.0)
    if ph > 0:
        pred = pred[:, :, :-ph, :]
    if pw > 0:
        pred = pred[:, :, :, :-pw]
    y_he_u8 = ((pred + 1.0) * 127.5 + 0.5).clamp(0.0, 255.0).byte().permute(0, 2, 3, 1).cpu().numpy()

    if int(teacher_dust_lock) > 0:
        cleaned = np.empty_like(y_he_u8)
        for i in range(y_he_u8.shape[0]):
            cleaned[i] = apply_isolated_micro_dust_lock(
                batch_10x_u8[i],
                y_he_u8[i],
                max_dust_area=int(teacher_dust_lock),
                min_glass_surround=0.85,
                feather_px=2,
            )
        y_he_u8 = cleaned

    return y_he_u8, m_tissue_u8, m_glass_u8


def build_sr_pair_bank(
    data_roots: Sequence[str],
    out_dir: Union[str, Path],
    split: str = "train",
    teacher_ckpt: Optional[Union[str, Path]] = None,
    teacher_model: Optional[nn.Module] = None,
    manifest_path: Optional[Union[str, Path]] = DEFAULT_MANIFEST_PATH,
    crop_4x: int = DEFAULT_CROP_4X,
    crop_10x: int = DEFAULT_CROP_10X,
    target_pairs: int = 2000,
    max_crops_per_pair: int = 8,
    balance_patients: bool = True,
    tho_native_only: bool = False,
    border_ratio: float = 0.20,
    scale_min: float = 2.25,
    scale_max: float = 2.75,
    min_ncc: float = 0.45,
    min_edge_corr: float = 0.30,
    min_local_ncc: float = 0.35,
    blur_drop_pct: float = 10.0,
    teacher_batch_size: int = 8,
    teacher_dust_lock: int = 900,
    device: Optional[Union[str, torch.device]] = None,
    amp: bool = True,
    seed: int = 2026,
    max_patients: int = 0,
) -> Dict[str, Any]:
    """Build same-slide 4X<->10X SR pair bank with frozen 10X champion Teacher Distillation."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nominal_scale = float(crop_10x) / float(crop_4x)

    if teacher_model is None and not teacher_ckpt:
        raise ValueError("Must supply either teacher_ckpt or teacher_model for 10X Teacher Distillation")

    if manifest_path:
        mp = Path(manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Patient split manifest not found: {mp}")
        manifest = load_patient_split_manifest(mp, allowed_root=None)
        manifest_label = mp.name
        allowed = manifest.allowed_hashes(split)
    else:
        manifest = build_patient_split_from_roots(data_roots, seed=seed)
        manifest_label = "auto_patient_split_v1"
        allowed = manifest.allowed_hashes(split) if len(manifest.all_known_hashes) >= 2 else None

    records, n_dup = discover_deduplicated_slides(
        data_roots,
        known_hashes=(manifest.all_known_hashes if manifest else None),
    )

    by_pat_4x: Dict[str, List[SlideRecord]] = {}
    by_pat_10x: Dict[str, List[SlideRecord]] = {}
    for rec in records:
        if rec.domain != "tho":
            continue
        if allowed is not None and rec.patient_hash not in allowed:
            continue
        if rec.magnification == "4X":
            by_pat_4x.setdefault(rec.patient_hash, []).append(rec)
        elif rec.magnification == "10X":
            by_pat_10x.setdefault(rec.patient_hash, []).append(rec)

    common_patients = sorted(set(by_pat_4x.keys()) & set(by_pat_10x.keys()))
    rng = random.Random(f"sr-{seed}-{split}")
    rng.shuffle(common_patients)
    if max_patients > 0:
        common_patients = common_patients[:max_patients]

    t0 = time.time()
    all_x4: List[np.ndarray] = []
    all_x10: List[np.ndarray] = []
    all_lap10: List[float] = []
    all_pat_ids: List[str] = []
    accepted_pair_logs: List[Dict[str, Any]] = []
    candidate_pairs = 0
    rejected_pairs = 0
    rescaled_2688 = 0
    skipped_2688_slides = 0
    matched_patients: set[str] = set()

    def _is_2688_header(path: Path) -> bool:
        try:
            with Image.open(path) as im:
                w_im, h_im = im.size
            return (w_im == 2688 and h_im == 1512) or (w_im == 1512 and h_im == 2688)
        except Exception:
            return False

    # Over-sample slightly before blur QC
    drop_frac = max(0.0, min(0.5, float(blur_drop_pct) / 100.0))
    eff_target = int(math.ceil(float(target_pairs) / max(0.25, 1.0 - drop_frac)))

    for pat_idx, pat in enumerate(common_patients):
        rem_total = eff_target - len(all_x4)
        if rem_total <= 0:
            break
        if balance_patients and len(common_patients) > 1:
            rem_pats = max(1, len(common_patients) - pat_idx)
            pat_quota = max(1, int(math.ceil(float(rem_total) / float(rem_pats))))
        else:
            pat_quota = rem_total

        slides_4x = sorted(by_pat_4x[pat], key=lambda r: str(r.path))
        slides_10x = sorted(by_pat_10x[pat], key=lambda r: str(r.path))
        rng.shuffle(slides_10x)

        loaded_4x: List[Tuple[SlideRecord, np.ndarray]] = []
        for s4 in slides_4x:
            if tho_native_only and _is_2688_header(s4.path):
                skipped_2688_slides += 1
                continue
            img4, did_rescale = normalize_pixel_pitch(load_native_rgb_01(s4.path))
            if did_rescale:
                if tho_native_only:
                    skipped_2688_slides += 1
                    continue
                rescaled_2688 += 1
            loaded_4x.append((s4, img4))
        if not loaded_4x:
            continue

        pat_got = 0
        for s10 in slides_10x:
            if pat_got >= pat_quota or len(all_x4) >= eff_target:
                break
            if tho_native_only and _is_2688_header(s10.path):
                skipped_2688_slides += 1
                continue
            img10, did_rescale = normalize_pixel_pitch(load_native_rgb_01(s10.path))
            if did_rescale:
                if tho_native_only:
                    skipped_2688_slides += 1
                    continue
                rescaled_2688 += 1

            best_reg: Optional[SRPairRegistrationResult] = None
            best_s4_pair: Optional[Tuple[SlideRecord, np.ndarray]] = None
            for s4, img4 in loaded_4x:
                candidate_pairs += 1
                reg = register_4x_10x_tho_3x3(
                    img4,
                    img10,
                    nominal_scale=nominal_scale,
                    scale_min=scale_min,
                    scale_max=scale_max,
                    min_ncc=min_ncc,
                    min_edge_corr=min_edge_corr,
                )
                if reg.accepted:
                    if best_reg is None or (reg.ncc + reg.edge_corr) > (best_reg.ncc + best_reg.edge_corr):
                        best_reg = reg
                        best_s4_pair = (s4, img4)
                else:
                    rejected_pairs += 1

            if best_reg is None or best_s4_pair is None:
                continue

            s4_rec, img4 = best_s4_pair
            rem = min(pat_quota - pat_got, eff_target - len(all_x4))
            want = min(int(max_crops_per_pair), rem)
            crops = extract_isotopic_sr_crops(
                img4,
                img10,
                best_reg.H_10x_to_4x,
                crop_4x=crop_4x,
                crop_10x=crop_10x,
                max_crops=want,
                border_ratio=border_ratio,
                min_local_ncc=min_local_ncc,
                rng=rng,
            )
            if not crops:
                continue
            matched_patients.add(pat)
            for c4, c10, _, lap_v in crops:
                all_x4.append(c4)
                all_x10.append(c10)
                all_lap10.append(lap_v)
                all_pat_ids.append(pat)
            pat_got += len(crops)

            accepted_pair_logs.append(
                {
                    "patient_hash": pat,
                    "slide_4x": s4_rec.path.name,
                    "slide_10x": s10.path.name,
                    "scale_ratio": best_reg.scale_ratio,
                    "det": best_reg.det_10x_to_4x,
                    "ncc": best_reg.ncc,
                    "edge_corr": best_reg.edge_corr,
                    "overlap_frac": best_reg.overlap_frac,
                    "method": best_reg.method,
                    "crops": len(crops),
                }
            )

    n_before_qc = len(all_x4)
    if n_before_qc == 0:
        for fn, shp in (
            (f"{split}_sr_x4x.npy", (0, crop_4x, crop_4x, 3)),
            (f"{split}_sr_x10x_tho.npy", (0, crop_10x, crop_10x, 3)),
            (f"{split}_sr_y10x_he.npy", (0, crop_10x, crop_10x, 3)),
            (f"{split}_sr_m_tissue.npy", (0, crop_10x, crop_10x)),
            (f"{split}_sr_m_glass.npy", (0, crop_10x, crop_10x)),
        ):
            np.save(str(out / fn), np.empty(shp, dtype=np.uint8))
        meta = {
            "split": split,
            "manifest": manifest_label,
            "crop_4x": int(crop_4x),
            "crop_10x": int(crop_10x),
            "scale": nominal_scale,
            "n": 0,
            "n_before_qc": 0,
            "patients": 0,
            "candidate_pairs": candidate_pairs,
            "accepted_pairs": 0,
            "rejected_pairs": rejected_pairs,
            "duplicates_removed": n_dup,
            "rescaled_2688_slides": rescaled_2688,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        (out / f"{split}_sr_meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    # 1:1 Laplacian variance focus QC on 10X_THÔ crops
    laps = np.asarray(all_lap10, dtype=np.float64)
    if drop_frac > 0.0 and n_before_qc >= 4:
        thr = float(np.percentile(laps, drop_frac * 100.0))
        keep_idx = np.where(laps >= thr)[0]
        if keep_idx.size == 0:
            keep_idx = np.arange(n_before_qc)
    else:
        thr = float(laps.min())
        keep_idx = np.arange(n_before_qc)

    if keep_idx.size > target_pairs:
        # Stride-sample evenly across keep_idx so every patient stays proportionally represented
        sel = np.linspace(0, keep_idx.size - 1, num=int(target_pairs), dtype=np.int64)
        keep_idx = keep_idx[sel]
    n_keep = int(keep_idx.size)
    kept_pat_counts: Dict[str, int] = {}
    for idx_i in keep_idx:
        pid = all_pat_ids[int(idx_i)]
        kept_pat_counts[pid] = kept_pat_counts.get(pid, 0) + 1

    dev = _resolve_device(device)
    if teacher_model is not None:
        teacher = teacher_model.to(dev).eval()
    else:
        assert teacher_ckpt is not None
        teacher = load_generator(teacher_ckpt, device=dev)
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Stream directly to disk-backed .npy memmaps
    mm_x4 = np.lib.format.open_memmap(
        str(out / f"{split}_sr_x4x.npy"), mode="w+", dtype=np.uint8, shape=(n_keep, crop_4x, crop_4x, 3)
    )
    mm_x10 = np.lib.format.open_memmap(
        str(out / f"{split}_sr_x10x_tho.npy"), mode="w+", dtype=np.uint8, shape=(n_keep, crop_10x, crop_10x, 3)
    )
    mm_y10 = np.lib.format.open_memmap(
        str(out / f"{split}_sr_y10x_he.npy"), mode="w+", dtype=np.uint8, shape=(n_keep, crop_10x, crop_10x, 3)
    )
    mm_mt = np.lib.format.open_memmap(
        str(out / f"{split}_sr_m_tissue.npy"), mode="w+", dtype=np.uint8, shape=(n_keep, crop_10x, crop_10x)
    )
    mm_mg = np.lib.format.open_memmap(
        str(out / f"{split}_sr_m_glass.npy"), mode="w+", dtype=np.uint8, shape=(n_keep, crop_10x, crop_10x)
    )

    bs = max(1, int(teacher_batch_size))
    for s in range(0, n_keep, bs):
        e = min(n_keep, s + bs)
        idx_chunk = keep_idx[s:e]
        x4_batch = np.stack([all_x4[int(i)] for i in idx_chunk], axis=0)
        x10_batch = np.stack([all_x10[int(i)] for i in idx_chunk], axis=0)
        y10_batch, mt_batch, mg_batch = _distill_10x_teacher_batch(
            teacher,
            x10_batch,
            device=dev,
            amp=amp,
            teacher_dust_lock=teacher_dust_lock,
        )
        mm_x4[s:e] = x4_batch
        mm_x10[s:e] = x10_batch
        mm_y10[s:e] = y10_batch
        mm_mt[s:e] = mt_batch
        mm_mg[s:e] = mg_batch

    mm_x4.flush()
    mm_x10.flush()
    mm_y10.flush()
    mm_mt.flush()
    mm_mg.flush()
    del mm_x4, mm_x10, mm_y10, mm_mt, mm_mg
    np.save(
        str(out / f"{split}_sr_patient_hashes.npy"),
        np.asarray([all_pat_ids[int(i)] for i in keep_idx], dtype="<U64"),
    )

    mean_sc = float(np.mean([p["scale_ratio"] for p in accepted_pair_logs])) if accepted_pair_logs else 0.0
    mean_ncc = float(np.mean([p["ncc"] for p in accepted_pair_logs])) if accepted_pair_logs else 0.0
    mean_edge = float(np.mean([p["edge_corr"] for p in accepted_pair_logs])) if accepted_pair_logs else 0.0

    meta = {
        "split": split,
        "manifest": manifest_label,
        "teacher_ckpt": str(teacher_ckpt) if teacher_ckpt else "<injected>",
        "crop_4x": int(crop_4x),
        "crop_10x": int(crop_10x),
        "scale": nominal_scale,
        "n": n_keep,
        "n_before_qc": n_before_qc,
        "qc_blur_drop_pct": float(blur_drop_pct),
        "qc_lap_var_threshold": round(thr, 4),
        "qc_lap_var_median_kept": round(float(np.median(laps[keep_idx])), 4),
        "patients": len(kept_pat_counts),
        "eligible_patients": len(common_patients),
        "balance_patients": bool(balance_patients),
        "crops_per_patient_min": int(min(kept_pat_counts.values())) if kept_pat_counts else 0,
        "crops_per_patient_median": round(float(np.median(list(kept_pat_counts.values()))), 2) if kept_pat_counts else 0.0,
        "crops_per_patient_max": int(max(kept_pat_counts.values())) if kept_pat_counts else 0,
        "candidate_pairs": candidate_pairs,
        "accepted_pairs": len(accepted_pair_logs),
        "rejected_pairs": rejected_pairs,
        "duplicates_removed": n_dup,
        "tho_native_only": bool(tho_native_only),
        "rescaled_2688_slides": rescaled_2688,
        "skipped_2688_slides": skipped_2688_slides,
        "mean_scale_ratio": round(mean_sc, 5),
        "mean_ncc": round(mean_ncc, 5),
        "mean_edge_corr": round(mean_edge, 5),
        "teacher_dust_lock": int(teacher_dust_lock),
        "pairs": accepted_pair_logs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out / f"{split}_sr_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[sr_pair_bank] done {json.dumps({k: v for k, v in meta.items() if k != 'pairs'})}", flush=True)
    return meta


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build same-slide 4X<->10X SR pair bank with 10X Teacher Distillation")
    ap.add_argument("--data-roots", nargs="+", required=True, help="Root directories containing 4X/10X THÔ slides")
    ap.add_argument("--out-dir", required=True, help="Output directory for SR memmap bank")
    ap.add_argument("--teacher-ckpt", required=True, help="Path to frozen 10X champion checkpoint (G_ema)")
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH), help="Patient split manifest JSON ('' for auto)")
    ap.add_argument("--crop-4x", type=int, default=DEFAULT_CROP_4X)
    ap.add_argument("--crop-10x", type=int, default=DEFAULT_CROP_10X)
    ap.add_argument("--target-pairs", type=int, default=2000)
    ap.add_argument("--max-crops-per-pair", type=int, default=8)
    ap.add_argument("--balance-patients", type=int, default=1, help="Evenly budget target_pairs across all eligible patients (1/0)")
    ap.add_argument(
        "--tho-native-only",
        action="store_true",
        default=False,
        help="Skip 2688x1512 upscaled 4X/10X THÔ frames so 2.50x SR never trains on double-interpolated 3.57x blur",
    )
    ap.add_argument("--border-ratio", type=float, default=0.20)
    ap.add_argument("--scale-min", type=float, default=2.25)
    ap.add_argument("--scale-max", type=float, default=2.75)
    ap.add_argument("--min-ncc", type=float, default=0.45)
    ap.add_argument("--min-edge-corr", type=float, default=0.30)
    ap.add_argument("--min-local-ncc", type=float, default=0.35)
    ap.add_argument("--blur-drop-pct", type=float, default=10.0)
    ap.add_argument("--teacher-batch", type=int, default=8)
    ap.add_argument("--teacher-dust-lock", type=int, default=900)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-patients", type=int, default=0)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_argparser().parse_args(argv)
    mp = a.manifest if (a.manifest and a.manifest.lower() != "none") else None
    build_sr_pair_bank(
        data_roots=a.data_roots,
        out_dir=a.out_dir,
        split=a.split,
        teacher_ckpt=a.teacher_ckpt,
        manifest_path=mp,
        crop_4x=a.crop_4x,
        crop_10x=a.crop_10x,
        target_pairs=a.target_pairs,
        max_crops_per_pair=a.max_crops_per_pair,
        balance_patients=bool(a.balance_patients),
        tho_native_only=bool(a.tho_native_only),
        border_ratio=a.border_ratio,
        scale_min=a.scale_min,
        scale_max=a.scale_max,
        min_ncc=a.min_ncc,
        min_edge_corr=a.min_edge_corr,
        min_local_ncc=a.min_local_ncc,
        blur_drop_pct=a.blur_drop_pct,
        teacher_batch_size=a.teacher_batch,
        teacher_dust_lock=a.teacher_dust_lock,
        device=a.device,
        amp=bool(a.amp),
        seed=a.seed,
        max_patients=a.max_patients,
    )


if __name__ == "__main__":
    main()
