"""Registered serial-pair patch bank for HE-CUT Phase 2 (ASP-LF-CUT).

Builds synchronized ``uint8`` memmap banks of adjacent serial sections
(``{split}_pair_tho.npy``, ``{split}_pair_he.npy``, ``{split}_pair_iou.npy``,
``{split}_pair_meta.json``) alongside Phase 1's unpaired bank.

Extends :func:`tools.vs_bench.data.align_misaligned_pair_3x3` (which preserves
3x3 homogeneous ``cv2.warpPerspective`` and 100% raw un-white-balanced H&E RGB)
with three Phase 2 fixes (see ``docs_nckh/research/he_cut/PHASE2_DESIGN.md``):
1. D4 dihedral candidates including mirror reflections (``det < 0``) for the
   ~25.5% water-bath-flipped slices, plus coarse angle perturbations.
2. Pre-registration pixel-pitch normalization: ``2688x1512`` (0.70x camera mode)
   is rescaled onto ``3840x2160`` (``cv2.INTER_CUBIC``) so both modalities share
   a single um/px pitch before 3x3 registration.
3. Same-patient cross-FOV screening with macro silhouette IoU gate
   (``>= 0.55`` at 4X, ``>= 0.50`` at 10X), coarse 32px tissue-density Pearson
   disambiguation gate (``r_macro >= 0.35``), 100% in-bounds warp support
   (zero synthetic glass border-fill pixels), and H&E focus QC (dropping the
   blurriest ``he_blur_drop_pct`` crops by 1:1 luminance Laplacian variance).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from tools.vs_bench.data import (
    DEFAULT_MANIFEST_PATH,
    SlideRecord,
    _outer_hole_filled_silhouette_u8,
    align_misaligned_pair_3x3,
    build_patient_split_from_roots,
    compute_adaptive_tissue_glass_masks,
    discover_deduplicated_slides,
    load_native_rgb_01,
    load_patient_split_manifest,
    white_balance_he_and_chromatic_mask,
)
from .patch_bank import crop_laplacian_var, normalize_pixel_pitch

DEFAULT_MIN_IOU_BY_MAG: Dict[str, float] = {"4X": 0.55, "10X": 0.50}
DEFAULT_PROXY_SIDE_BY_MAG: Dict[str, int] = {"4X": 512, "10X": 384}
DEFAULT_BANK_CROP_BY_MAG: Dict[str, int] = {"4X": 512, "10X": 384}


@dataclass
class PairAlignmentResult:
    """Output of 3x3 serial-section registration with mirror + QC diagnostics."""

    tho_rgb_01: np.ndarray
    he_warped_01: np.ndarray
    H_3x3: np.ndarray
    valid_mask: np.ndarray  # uint8 {0, 1}, shape (H, W)
    sil_iou: float
    r_macro: float
    is_mirrored: bool
    rescaled_2688_tho: bool
    rescaled_2688_he: bool


def _read_npy_shape(path: Path) -> Tuple[int, ...]:
    """Read `.npy` shape from header without holding an open memmap handle."""
    with path.open("rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
        else:
            shape, _, _ = np.lib.format._read_array_header(f, version)
    return tuple(int(s) for s in shape)


def _silhouette_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a > 0, b > 0).sum())
    union = int(np.logical_or(a > 0, b > 0).sum())
    return float(inter / max(1, union))


def _tissue_density_map(rgb_01: np.ndarray, is_he: bool) -> np.ndarray:
    """Compute float32 [0, 1] tissue probability map without altering image colors."""
    t = torch.from_numpy(np.ascontiguousarray(rgb_01.transpose(2, 0, 1))).unsqueeze(0)
    if is_he:
        _, mt, _ = white_balance_he_and_chromatic_mask(t)
        if float(mt.max().item()) < 0.05:
            _, mt = compute_adaptive_tissue_glass_masks(t)
    else:
        _, mt = compute_adaptive_tissue_glass_masks(t)
    return np.ascontiguousarray(mt[0, 0].numpy(), dtype=np.float32)


def _center_d4_matrix(w: int, h: int, deg: float, mirror_x: bool) -> np.ndarray:
    """Build 3x3 homogeneous rotation (+ optional horizontal mirror) about image center."""
    cx = (float(w) - 1.0) * 0.5
    cy = (float(h) - 1.0) * 0.5
    t_to = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_bk = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    m_ref = np.diag([-1.0 if mirror_x else 1.0, 1.0, 1.0]).astype(np.float64)
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    m_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return t_bk @ m_rot @ m_ref @ t_to


def _refine_candidate_on_silhouettes(
    sil_tho: np.ndarray,
    f_tho: np.ndarray,
    sil_he: np.ndarray,
    R_init: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Phase-correlate + Euclidean-ECC refine a single 3x3 orientation initializer."""
    sh_h, sh_w = sil_tho.shape
    sil_he_rot = cv2.warpPerspective(sil_he, R_init, (sh_w, sh_h), flags=cv2.INTER_NEAREST)
    best_H = R_init.copy()
    best_iou = _silhouette_iou(sil_tho, sil_he_rot)

    f_he = cv2.GaussianBlur(sil_he_rot.astype(np.float32) / 255.0, (11, 11), 2.5)
    if float(f_he.max()) <= 1e-6 or float(f_tho.max()) <= 1e-6:
        return best_H, best_iou

    (dx, dy), _ = cv2.phaseCorrelate(f_he, f_tho)
    best_tx, best_ty = float(dx), float(dy)
    for sgn in (1.0, -1.0):
        tx, ty = sgn * float(dx), sgn * float(dy)
        T_pc = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_cand = T_pc @ R_init
        w_pc = cv2.warpPerspective(sil_he, H_cand, (sh_w, sh_h), flags=cv2.INTER_NEAREST)
        iou_pc = _silhouette_iou(sil_tho, w_pc)
        if iou_pc > best_iou:
            best_iou = iou_pc
            best_H = H_cand
            best_tx, best_ty = tx, ty

    w23 = np.array([[1.0, 0.0, best_tx], [0.0, 1.0, best_ty]], dtype=np.float32)
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        _, w23 = cv2.findTransformECC(f_he, f_tho, w23, cv2.MOTION_EUCLIDEAN, criteria)
        H_ecc = np.eye(3, dtype=np.float64)
        H_ecc[:2, :2] = w23[:2, :2]
        H_ecc[:2, 2] = w23[:2, 2]
        for H_try in (H_ecc @ R_init, np.linalg.inv(H_ecc) @ R_init):
            w_try = cv2.warpPerspective(sil_he, H_try, (sh_w, sh_h), flags=cv2.INTER_NEAREST)
            iou_try = _silhouette_iou(sil_tho, w_try)
            if iou_try > best_iou:
                best_iou = iou_try
                best_H = H_try
    except (cv2.error, np.linalg.LinAlgError):
        pass
    return best_H, best_iou


def compute_macro_density_correlation(
    m_tho: np.ndarray,
    m_he_warped: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    block_px: int = 32,
) -> float:
    """Compute Pearson r between coarse block-pooled adaptive tissue density maps.

    Disambiguates multi-fragment oval biopsies (prevents ``AA+BB`` vs ``AB+BA`` swaps).
    """
    h, w = m_tho.shape[:2]
    k = max(1, min(int(block_px), min(h, w) // 4))
    if h < k or w < k:
        return 0.0
    t_tho = torch.from_numpy(np.ascontiguousarray(m_tho, dtype=np.float32))[None, None]
    t_he = torch.from_numpy(np.ascontiguousarray(m_he_warped, dtype=np.float32))[None, None]
    p_tho = F.avg_pool2d(t_tho, kernel_size=k, stride=k)[0, 0].numpy()
    p_he = F.avg_pool2d(t_he, kernel_size=k, stride=k)[0, 0].numpy()

    if valid_mask is not None:
        t_val = torch.from_numpy((valid_mask > 0).astype(np.float32))[None, None]
        p_val = F.avg_pool2d(t_val, kernel_size=k, stride=k)[0, 0].numpy()
        keep = p_val >= 0.5
        a = p_tho[keep]
        b = p_he[keep]
    else:
        a = p_tho.ravel()
        b = p_he.ravel()

    if a.size < 4:
        return 0.0
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()))
    if denom < 1e-8:
        return 0.0
    r = float((a_c * b_c).sum() / denom)
    return float(max(-1.0, min(1.0, r)))


def _align_proxy_d4(
    tho_small: np.ndarray,
    he_small: np.ndarray,
    sil_tho: np.ndarray,
    sil_he: np.ndarray,
    m_tho: np.ndarray,
    m_he: np.ndarray,
    valid_small_src: np.ndarray,
    ds: int,
    max_work_side: int = 512,
    search_angles: bool = True,
) -> Tuple[np.ndarray, float, float]:
    """Find best D4 + angle-refined 3x3 matrix on proxy images, reusing ``align_misaligned_pair_3x3``."""
    sh_h, sh_w = sil_tho.shape
    M_x = np.array([[-1.0, 0.0, float(sh_w - 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 1) Reuse tools.vs_bench.data.align_misaligned_pair_3x3 for {I, R180} and {Mx, My=R180*Mx}
    _, H_pos, _ = align_misaligned_pair_3x3(tho_small, he_small, max_work_side=max_work_side)
    he_small_mx = np.ascontiguousarray(he_small[:, ::-1])
    _, H_mx_raw, _ = align_misaligned_pair_3x3(tho_small, he_small_mx, max_work_side=max_work_side)
    H_neg = H_mx_raw @ M_x

    best_H = np.eye(3, dtype=np.float64)
    best_iou = _silhouette_iou(sil_tho, sil_he)

    for H_cand in (H_pos, H_neg):
        w_sil = cv2.warpPerspective(sil_he, H_cand, (sh_w, sh_h), flags=cv2.INTER_NEAREST)
        iou_c = _silhouette_iou(sil_tho, w_sil)
        if iou_c > best_iou:
            best_iou = iou_c
            best_H = H_cand.copy()

    # 2) Remaining 4 D4 orientations (90 deg, 270 deg x {unmirrored, mirrored})
    f_tho = cv2.GaussianBlur(sil_tho.astype(np.float32) / 255.0, (11, 11), 2.5)
    for mirror in (False, True):
        for deg in (90.0, 270.0):
            R_init = _center_d4_matrix(sh_w, sh_h, deg=deg, mirror_x=mirror)
            H_cand, iou_c = _refine_candidate_on_silhouettes(sil_tho, f_tho, sil_he, R_init)
            if iou_c > best_iou:
                best_iou = iou_c
                best_H = H_cand

    # 3) Optional +/-15 deg perturbations around the best orientation if silhouette overlap < 0.85
    if search_angles and best_iou < 0.85:
        base_H = best_H.copy()
        for delta_deg in (-15.0, 15.0):
            R_delta = _center_d4_matrix(sh_w, sh_h, deg=delta_deg, mirror_x=False)
            R_init = R_delta @ base_H
            H_cand, iou_c = _refine_candidate_on_silhouettes(sil_tho, f_tho, sil_he, R_init)
            if iou_c > best_iou:
                best_iou = iou_c
                best_H = H_cand

    best_H = best_H / float(best_H[2, 2])
    m_he_warped = cv2.warpPerspective(
        m_he, best_H, (sh_w, sh_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    valid_w = cv2.warpPerspective(
        valid_small_src,
        best_H,
        (sh_w, sh_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    proxy_block = max(2, int(round(32.0 / float(max(1, ds)))))
    r_macro = compute_macro_density_correlation(m_tho, m_he_warped, valid_mask=valid_w, block_px=proxy_block)
    return best_H, round(float(best_iou), 4), round(float(r_macro), 4)


def _pad_he_to_canvas(he_rgb_01: np.ndarray, target_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Place ``he_rgb_01`` on a ``target_hw`` canvas without scaling; return ``(canvas, valid_u8)``."""
    h, w = target_hw
    hh, hw = he_rgb_01.shape[:2]
    valid = np.zeros((h, w), dtype=np.uint8)
    ch, cw = min(h, hh), min(w, hw)
    valid[:ch, :cw] = 1
    if (hh, hw) == (h, w):
        return he_rgb_01, valid
    glass_fill = np.percentile(he_rgb_01.reshape(-1, 3), 95, axis=0).astype(np.float32)
    canvas = np.broadcast_to(glass_fill, (h, w, 3)).copy()
    canvas[:ch, :cw] = he_rgb_01[:ch, :cw]
    return canvas, valid


def align_serial_pair_3x3(
    tho_rgb_01: np.ndarray,
    he_rgb_01: np.ndarray,
    max_work_side: int = 512,
    search_angles: bool = True,
) -> PairAlignmentResult:
    """Register serial ``he_rgb_01`` onto ``tho_rgb_01`` with D4 mirrors + pitch normalization.

    Preserves 100% raw un-white-balanced H&E RGB, enforces AGENTS.md Invariant 1
    (3x3 homogeneous transform + ``cv2.warpPerspective``), and returns an exact
    in-bounds validity mask ``valid_mask`` (1 where warped pixels come strictly
    from inside the original H&E image, 0 on glass border fill).
    """
    tho_norm, was_2688_tho = normalize_pixel_pitch(tho_rgb_01)
    he_norm, was_2688_he = normalize_pixel_pitch(he_rgb_01)

    h, w = tho_norm.shape[:2]
    he_canvas, valid_src = _pad_he_to_canvas(he_norm, (h, w))

    ds = max(1, int(math.ceil(max(h, w) / float(max(64, max_work_side)))))
    if ds > 1:
        sh_w, sh_h = max(1, w // ds), max(1, h // ds)
        tho_small = cv2.resize(tho_norm, (sh_w, sh_h), interpolation=cv2.INTER_AREA)
        he_small = cv2.resize(he_canvas, (sh_w, sh_h), interpolation=cv2.INTER_AREA)
        valid_small = cv2.resize(valid_src, (sh_w, sh_h), interpolation=cv2.INTER_NEAREST)
    else:
        sh_h, sh_w = h, w
        tho_small, he_small, valid_small = tho_norm, he_canvas, valid_src

    sil_tho = _outer_hole_filled_silhouette_u8(tho_small, is_he=False)
    sil_he = _outer_hole_filled_silhouette_u8(he_small, is_he=True)
    m_tho = _tissue_density_map(tho_small, is_he=False)
    m_he = _tissue_density_map(he_small, is_he=True)

    H_small, sil_iou, r_macro = _align_proxy_d4(
        tho_small,
        he_small,
        sil_tho,
        sil_he,
        m_tho,
        m_he,
        valid_small,
        ds=ds,
        max_work_side=max_work_side,
        search_angles=search_angles,
    )

    sx = float(w) / float(sh_w)
    sy = float(h) / float(sh_h)
    inv_sx, inv_sy = 1.0 / sx, 1.0 / sy
    S_up = np.array([[sx, 0.0, 0.5 * (sx - 1.0)], [0.0, sy, 0.5 * (sy - 1.0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    S_dn = np.array([[inv_sx, 0.0, 0.5 * (inv_sx - 1.0)], [0.0, inv_sy, 0.5 * (inv_sy - 1.0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_native = S_up @ H_small @ S_dn
    H_native /= float(H_native[2, 2])
    is_mirrored = bool(np.linalg.det(H_native[:2, :2]) < 0.0)

    glass_rgb = tuple(float(x) for x in np.percentile(he_norm.reshape(-1, 3), 95, axis=0))
    he_warped = cv2.warpPerspective(
        he_canvas,
        H_native,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=glass_rgb,
    )
    valid_warped = cv2.warpPerspective(
        valid_src,
        H_native,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return PairAlignmentResult(
        tho_rgb_01=np.clip(np.ascontiguousarray(tho_norm, dtype=np.float32), 0.0, 1.0),
        he_warped_01=np.clip(np.ascontiguousarray(he_warped, dtype=np.float32), 0.0, 1.0),
        H_3x3=H_native,
        valid_mask=(valid_warped > 0).astype(np.uint8),
        sil_iou=sil_iou,
        r_macro=r_macro,
        is_mirrored=is_mirrored,
        rescaled_2688_tho=was_2688_tho,
        rescaled_2688_he=was_2688_he,
    )


def sample_paired_crops(
    tho_rgb_01: np.ndarray,
    he_warped_01: np.ndarray,
    valid_mask: np.ndarray,
    crop: int,
    n: int,
    border_ratio: float,
    rng: random.Random,
    min_joint_tissue: float = 0.40,
    min_border_tissue: float = 0.10,
    ds: int = 4,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Sample synchronized ``(tho_u8, he_u8)`` crops with 100% in-bounds warp support."""
    h, w = tho_rgb_01.shape[:2]
    if h < crop or w < crop or n <= 0:
        return []

    # Exact integral image of invalid pixels so every candidate top-left has 0 border-fill pixels
    invalid = (valid_mask == 0).astype(np.int32)
    ii = np.pad(invalid, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    inv_cnt_full = ii[crop:, crop:] - ii[:-crop, crop:] - ii[crop:, :-crop] + ii[:-crop, :-crop]
    if not bool((inv_cnt_full == 0).any()):
        return []

    eff_ds = 1 if (min(h, w) < max(256, ds * 4) or crop < ds * 4) else ds
    t_tho = torch.from_numpy(np.ascontiguousarray(tho_rgb_01.transpose(2, 0, 1))).unsqueeze(0)
    t_he = torch.from_numpy(np.ascontiguousarray(he_warped_01.transpose(2, 0, 1))).unsqueeze(0)
    if eff_ds > 1:
        t_tho_s = F.avg_pool2d(t_tho, eff_ds)
        t_he_s = F.avg_pool2d(t_he, eff_ds)
    else:
        t_tho_s, t_he_s = t_tho, t_he

    _, m_tho = compute_adaptive_tissue_glass_masks(t_tho_s)
    _, m_he, _ = white_balance_he_and_chromatic_mask(t_he_s)
    if float(m_he.max().item()) < 0.05:
        _, m_he = compute_adaptive_tissue_glass_masks(t_he_s)

    joint = (torch.minimum(m_tho[0, 0], m_he[0, 0]) > 0.35).float()
    k = max(1, crop // eff_ds)
    if joint.shape[0] < k or joint.shape[1] < k:
        return []
    joint_frac = F.avg_pool2d(joint[None, None], k, stride=1)[0, 0].numpy()

    # Align coarse joint_frac grid with full-res valid top-left coordinates
    gh, gw = joint_frac.shape
    ys_grid = np.minimum(np.arange(gh) * eff_ds, h - crop)
    xs_grid = np.minimum(np.arange(gw) * eff_ds, w - crop)
    valid_grid = inv_cnt_full[np.ix_(ys_grid, xs_grid)] == 0

    dense = np.argwhere(valid_grid & (joint_frac >= min_joint_tissue))
    border = np.argwhere(valid_grid & (joint_frac >= min_border_tissue) & (joint_frac < min_joint_tissue))

    # Fallback: if coarse subsampling missed valid boundary offsets, sample directly from exact valid mask
    if len(dense) == 0 and len(border) == 0:
        valid_coords = np.argwhere(inv_cnt_full == 0)
        if len(valid_coords) == 0:
            return []
        out_fb: List[Tuple[np.ndarray, np.ndarray]] = []
        for _ in range(n):
            y0, x0 = valid_coords[rng.randrange(len(valid_coords))]
            y0_i, x0_i = int(y0), int(x0)
            jf_y = min(gh - 1, y0_i // eff_ds)
            jf_x = min(gw - 1, x0_i // eff_ds)
            if float(joint_frac[jf_y, jf_x]) < min_border_tissue:
                continue
            p_tho = np.clip(tho_rgb_01[y0_i:y0_i + crop, x0_i:x0_i + crop] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            p_he = np.clip(he_warped_01[y0_i:y0_i + crop, x0_i:x0_i + crop] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            out_fb.append((p_tho, p_he))
        return out_fb

    n_border = int(round(n * border_ratio)) if len(border) else 0
    n_dense = n - n_border if len(dense) else 0
    if n_dense == 0 and len(border):
        n_border = n

    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for pool, cnt in ((dense, n_dense), (border, n_border)):
        for _ in range(cnt):
            gy, gx = pool[rng.randrange(len(pool))]
            base_y = min(int(gy) * eff_ds, h - crop)
            base_x = min(int(gx) * eff_ds, w - crop)
            y0 = min(max(0, base_y + rng.randrange(eff_ds)), h - crop)
            x0 = min(max(0, base_x + rng.randrange(eff_ds)), w - crop)
            if inv_cnt_full[y0, x0] != 0:
                y0, x0 = base_y, base_x
            if int(valid_mask[y0:y0 + crop, x0:x0 + crop].min()) < 1:
                continue
            p_tho = np.clip(tho_rgb_01[y0:y0 + crop, x0:x0 + crop] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            p_he = np.clip(he_warped_01[y0:y0 + crop, x0:x0 + crop] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            out.append((p_tho, p_he))
    return out


def _compact_pair_memmaps(
    tho_npy: Path,
    he_npy: Path,
    iou_npy: Path,
    keep_indices: np.ndarray,
    crop: int,
) -> None:
    """Compact paired memmaps in RAM-safe 512-crop chunks using shared ``keep_indices``."""
    n_keep = int(len(keep_indices))
    if n_keep == 0:
        np.save(str(tho_npy), np.empty((0, crop, crop, 3), dtype=np.uint8))
        np.save(str(he_npy), np.empty((0, crop, crop, 3), dtype=np.uint8))
        np.save(str(iou_npy), np.empty((0,), dtype=np.float32))
        return

    for src in (tho_npy, he_npy):
        full = np.load(str(src), mmap_mode="r")
        tmp = src.with_name(src.stem + ".tmp.npy")
        sub = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.uint8, shape=(n_keep, crop, crop, 3))
        chunk = 512
        for s in range(0, n_keep, chunk):
            e = min(n_keep, s + chunk)
            sub[s:e] = full[keep_indices[s:e]]
        sub.flush()
        del sub, full
        tmp.replace(src)

    iou_full = np.load(str(iou_npy))
    tmp_iou = iou_npy.with_name(iou_npy.stem + ".tmp.npy")
    np.save(str(tmp_iou), np.ascontiguousarray(iou_full[keep_indices], dtype=np.float32))
    tmp_iou.replace(iou_npy)


@dataclass
class _ProxyCacheEntry:
    rec: SlideRecord
    orig_hw: Tuple[int, int]
    rescaled_2688: bool
    rgb_small: np.ndarray
    sil_u8: np.ndarray
    m_tissue: np.ndarray
    ds: int


def _load_proxy_entry(rec: SlideRecord, is_he: bool, max_work_side: int) -> Optional[_ProxyCacheEntry]:
    try:
        rgb = load_native_rgb_01(rec.path)
    except Exception as exc:
        print(f"[pair_bank] skip {rec.path.name}: {exc}")
        return None
    rgb, was_2688 = normalize_pixel_pitch(rgb)
    h, w = rgb.shape[:2]
    ds = max(1, int(math.ceil(max(h, w) / float(max(64, max_work_side)))))
    if ds > 1:
        sh_w, sh_h = max(1, w // ds), max(1, h // ds)
        small = cv2.resize(rgb, (sh_w, sh_h), interpolation=cv2.INTER_AREA)
    else:
        small = rgb
    sil = _outer_hole_filled_silhouette_u8(small, is_he=is_he)
    m_tis = _tissue_density_map(small, is_he=is_he)
    return _ProxyCacheEntry(
        rec=rec,
        orig_hw=(h, w),
        rescaled_2688=was_2688,
        rgb_small=small,
        sil_u8=sil,
        m_tissue=m_tis,
        ds=ds,
    )


def build_paired_bank(
    data_roots: Sequence[str],
    out_dir: str,
    mag: str,
    split: str = "train",
    crop: Optional[int] = None,
    target_crops: int = 12000,
    border_ratio: float = 0.20,
    seed: int = 2026,
    manifest_path: Optional[str] = None,
    max_slides: int = 0,
    min_iou: Optional[float] = None,
    min_r_macro: float = 0.35,
    he_blur_drop_pct: float = 10.0,
    max_work_side: Optional[int] = None,
    min_joint_tissue: float = 0.40,
    min_border_tissue: float = 0.10,
    search_angles: bool = True,
) -> Dict[str, object]:
    """Screen same-patient serial pairs, register 3x3 (with D4 mirrors), and build memmap bank."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mag_u = mag.upper()
    crop_px = int(DEFAULT_BANK_CROP_BY_MAG.get(mag_u, 384) if crop is None else crop)
    crop = crop_px
    iou_thr = float(DEFAULT_MIN_IOU_BY_MAG.get(mag_u, 0.50) if min_iou is None else min_iou)
    proxy_side = int(DEFAULT_PROXY_SIDE_BY_MAG.get(mag_u, 512) if max_work_side is None else max_work_side)

    if manifest_path:
        mp = Path(manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Patient split manifest not found: {mp}")
        manifest = load_patient_split_manifest(mp, allowed_root=None)
        manifest_label: Optional[str] = mp.name
        subroles: Optional[Tuple[str, ...]] = None
        if manifest.hash_to_subrole:
            if split == "train":
                subroles = ("train_core_bilateral",)
            elif split == "val":
                subroles = ("val_bilateral",)
        allowed = manifest.allowed_hashes(split, subroles=subroles, require_bilateral_mag=mag_u)
    else:
        manifest = build_patient_split_from_roots(data_roots, seed=seed)
        manifest_label = "auto_patient_split_v1"
        allowed = manifest.allowed_hashes(split) if len(manifest.all_known_hashes) >= 2 else None

    records, n_dup = discover_deduplicated_slides(
        data_roots,
        known_hashes=(manifest.all_known_hashes if manifest else None),
        default_magnification=mag_u,
    )

    by_patient_tho: Dict[str, List[SlideRecord]] = {}
    by_patient_he: Dict[str, List[SlideRecord]] = {}
    for rec in records:
        if rec.magnification != mag_u:
            continue
        if allowed is not None and rec.patient_hash not in allowed:
            continue
        if rec.domain == "tho":
            by_patient_tho.setdefault(rec.patient_hash, []).append(rec)
        elif rec.domain == "he":
            by_patient_he.setdefault(rec.patient_hash, []).append(rec)

    bilateral_patients = sorted(set(by_patient_tho.keys()) & set(by_patient_he.keys()))
    rng = random.Random(f"{seed}-{mag_u}-{split}-paired")

    # Screen all candidate (tho_rec, he_rec) within each bilateral patient
    candidate_pairs = 0
    rejected_iou = 0
    rejected_r_macro = 0
    mirrored_pairs = 0
    rescaled_2688_slides = 0
    accepted: List[Tuple[SlideRecord, SlideRecord, np.ndarray, float, float, bool]] = []
    seen_rescaled_paths = set()

    tho_queue: List[Tuple[str, SlideRecord]] = []
    for p_hash in bilateral_patients:
        for t_rec in sorted(by_patient_tho[p_hash], key=lambda r: str(r.path)):
            tho_queue.append((p_hash, t_rec))
    rng.shuffle(tho_queue)
    if max_slides > 0:
        tho_queue = tho_queue[:max_slides]

    # Group selected tho_queue back by patient so per-patient H&E proxies are cached once
    grouped_tho: Dict[str, List[SlideRecord]] = {}
    for p_hash, t_rec in tho_queue:
        grouped_tho.setdefault(p_hash, []).append(t_rec)

    t0 = time.time()
    for p_hash, t_list in grouped_tho.items():
        he_entries: List[_ProxyCacheEntry] = []
        for h_rec in sorted(by_patient_he[p_hash], key=lambda r: str(r.path)):
            ent = _load_proxy_entry(h_rec, is_he=True, max_work_side=proxy_side)
            if ent is not None:
                he_entries.append(ent)
                if ent.rescaled_2688 and str(h_rec.path) not in seen_rescaled_paths:
                    seen_rescaled_paths.add(str(h_rec.path))
                    rescaled_2688_slides += 1
        if not he_entries:
            continue

        for t_rec in t_list:
            t_ent = _load_proxy_entry(t_rec, is_he=False, max_work_side=proxy_side)
            if t_ent is None:
                continue
            if t_ent.rescaled_2688 and str(t_rec.path) not in seen_rescaled_paths:
                seen_rescaled_paths.add(str(t_rec.path))
                rescaled_2688_slides += 1

            best_match: Optional[Tuple[float, SlideRecord, np.ndarray, float, float, bool]] = None
            th_s, tw_s = t_ent.rgb_small.shape[:2]

            # Order candidates so matching section_tag is screened first
            ordered_he = sorted(
                he_entries,
                key=lambda e: (0 if (t_rec.section_tag and e.rec.section_tag == t_rec.section_tag) else 1, str(e.rec.path)),
            )

            for h_ent in ordered_he:
                candidate_pairs += 1
                he_s_canvas, valid_s = _pad_he_to_canvas(h_ent.rgb_small, (th_s, tw_s))
                sil_h_canvas = np.zeros((th_s, tw_s), dtype=np.uint8)
                m_h_canvas = np.zeros((th_s, tw_s), dtype=np.float32)
                ch, cw = min(th_s, h_ent.sil_u8.shape[0]), min(tw_s, h_ent.sil_u8.shape[1])
                sil_h_canvas[:ch, :cw] = h_ent.sil_u8[:ch, :cw]
                m_h_canvas[:ch, :cw] = h_ent.m_tissue[:ch, :cw]

                H_s, iou_s, r_s = _align_proxy_d4(
                    t_ent.rgb_small,
                    he_s_canvas,
                    t_ent.sil_u8,
                    sil_h_canvas,
                    t_ent.m_tissue,
                    m_h_canvas,
                    valid_s,
                    ds=t_ent.ds,
                    max_work_side=proxy_side,
                    search_angles=search_angles,
                )
                same_tag = bool(t_rec.section_tag and h_ent.rec.section_tag == t_rec.section_tag)
                score = iou_s + 0.25 * max(0.0, r_s) + (0.02 if same_tag else 0.0)
                is_mir = bool(np.linalg.det(H_s[:2, :2]) < 0.0)
                if best_match is None or score > best_match[0]:
                    best_match = (score, h_ent.rec, H_s, iou_s, r_s, is_mir)

            if best_match is None:
                continue
            _, win_he, win_H_s, win_iou, win_r, win_mir = best_match
            if win_iou < iou_thr:
                rejected_iou += 1
                continue
            if win_r < min_r_macro:
                rejected_r_macro += 1
                continue
            if win_mir:
                mirrored_pairs += 1
            accepted.append((t_rec, win_he, win_H_s, win_iou, win_r, win_mir))

    tho_npy = out / f"{split}_pair_tho.npy"
    he_npy = out / f"{split}_pair_he.npy"
    iou_npy = out / f"{split}_pair_iou.npy"

    if not accepted:
        np.save(str(tho_npy), np.empty((0, crop, crop, 3), dtype=np.uint8))
        np.save(str(he_npy), np.empty((0, crop, crop, 3), dtype=np.uint8))
        np.save(str(iou_npy), np.empty((0,), dtype=np.float32))
        info: Dict[str, object] = {
            "mag": mag_u,
            "split": split,
            "crop": int(crop),
            "manifest": manifest_label,
            "duplicates_removed": int(n_dup),
            "min_iou": iou_thr,
            "min_r_macro": float(min_r_macro),
            "candidate_pairs": int(candidate_pairs),
            "accepted_pairs": 0,
            "mirrored_pairs": 0,
            "rejected_iou": int(rejected_iou),
            "rejected_r_macro": int(rejected_r_macro),
            "rescaled_2688_slides": int(rescaled_2688_slides),
            "patients": 0,
            "n": 0,
            "n_before_qc": 0,
        }
        (out / f"{split}_pair_meta.json").write_text(json.dumps(info, indent=2))
        print(f"[pair_bank] done (0 pairs) {json.dumps(info)}", flush=True)
        return info

    drop_frac = (he_blur_drop_pct / 100.0) if he_blur_drop_pct > 0 else 0.0
    eff_target = int(math.ceil(target_crops / max(0.2, 1.0 - drop_frac)))
    per_pair = int(min(64, max(2, math.ceil(eff_target / len(accepted)))))
    cap = per_pair * len(accepted)

    bank_tho = np.lib.format.open_memmap(str(tho_npy), mode="w+", dtype=np.uint8, shape=(cap, crop, crop, 3))
    bank_he = np.lib.format.open_memmap(str(he_npy), mode="w+", dtype=np.uint8, shape=(cap, crop, crop, 3))
    ious = np.zeros((cap,), dtype=np.float32)

    n = 0
    lap_vars: List[float] = []
    patients_used = set()
    pair_ious_used: List[float] = []

    for idx, (t_rec, h_rec, H_s, win_iou, _win_r, _win_mir) in enumerate(accepted):
        try:
            tho_rgb, _ = normalize_pixel_pitch(load_native_rgb_01(t_rec.path))
            he_rgb, _ = normalize_pixel_pitch(load_native_rgb_01(h_rec.path))
        except Exception as exc:
            print(f"[pair_bank] skip pair {t_rec.path.name} / {h_rec.path.name}: {exc}")
            continue
        h, w = tho_rgb.shape[:2]
        if h < crop or w < crop:
            continue
        he_canvas, valid_src = _pad_he_to_canvas(he_rgb, (h, w))

        ds = max(1, int(math.ceil(max(h, w) / float(max(64, proxy_side)))))
        sh_w = max(1, w // ds) if ds > 1 else w
        sh_h = max(1, h // ds) if ds > 1 else h
        sx, sy = float(w) / float(sh_w), float(h) / float(sh_h)
        inv_sx, inv_sy = 1.0 / sx, 1.0 / sy
        S_up = np.array([[sx, 0.0, 0.5 * (sx - 1.0)], [0.0, sy, 0.5 * (sy - 1.0)], [0.0, 0.0, 1.0]], dtype=np.float64)
        S_dn = np.array([[inv_sx, 0.0, 0.5 * (inv_sx - 1.0)], [0.0, inv_sy, 0.5 * (inv_sy - 1.0)], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_native = S_up @ H_s @ S_dn
        H_native /= float(H_native[2, 2])

        glass_rgb = tuple(float(x) for x in np.percentile(he_rgb.reshape(-1, 3), 95, axis=0))
        he_warped = np.clip(
            cv2.warpPerspective(
                he_canvas,
                H_native,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=glass_rgb,
            ).astype(np.float32),
            0.0,
            1.0,
        )
        valid_warped = (
            cv2.warpPerspective(
                valid_src,
                H_native,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        ).astype(np.uint8)

        crops = sample_paired_crops(
            tho_rgb,
            he_warped,
            valid_warped,
            crop=crop,
            n=per_pair,
            border_ratio=border_ratio,
            rng=rng,
            min_joint_tissue=min_joint_tissue,
            min_border_tissue=min_border_tissue,
        )
        for p_tho, p_he in crops:
            if n >= cap:
                break
            bank_tho[n] = p_tho
            bank_he[n] = p_he
            ious[n] = np.float32(win_iou)
            lap_vars.append(crop_laplacian_var(p_he))
            n += 1
        if crops:
            patients_used.add(t_rec.patient_hash)
            pair_ious_used.append(float(win_iou))
        if (idx + 1) % 25 == 0:
            print(
                f"[pair_bank] {mag_u} {split}: {idx + 1}/{len(accepted)} pairs, {n} crops, {time.time() - t0:.0f}s",
                flush=True,
            )

    bank_tho.flush()
    bank_he.flush()
    del bank_tho, bank_he
    np.save(str(iou_npy), np.ascontiguousarray(ious[:n], dtype=np.float32))

    keep_idx = np.arange(n, dtype=np.int64)
    qc_info: Dict[str, object] = {}
    if he_blur_drop_pct > 0 and n >= 2:
        lv = np.asarray(lap_vars, dtype=np.float64)
        n_drop = min(n - 1, max(0, int(round(n * he_blur_drop_pct / 100.0))))
        if n_drop > 0 and float(lv.max()) > float(lv.min()):
            order = np.argsort(lv, kind="mergesort")
            keep_idx = np.sort(order[n_drop:])
            thr = float(lv[order[n_drop]])
            qc_info = {
                "qc_blur_drop_pct": float(he_blur_drop_pct),
                "qc_lap_var_threshold": round(thr, 4),
                "qc_dropped_blur": int(n_drop),
                "qc_lap_var_median_kept": round(float(np.median(lv[keep_idx])), 4),
            }
        else:
            qc_info = {
                "qc_blur_drop_pct": float(he_blur_drop_pct),
                "qc_lap_var_threshold": round(float(lv.min()), 4) if n else 0.0,
                "qc_dropped_blur": 0,
                "qc_lap_var_median_kept": round(float(np.median(lv)), 4) if n else 0.0,
            }

    n_final = int(len(keep_idx))
    if n_final != cap or n_final != n:
        _compact_pair_memmaps(tho_npy, he_npy, iou_npy, keep_idx, crop)

    info = {
        "mag": mag_u,
        "split": split,
        "crop": int(crop),
        "manifest": manifest_label,
        "duplicates_removed": int(n_dup),
        "min_iou": iou_thr,
        "min_r_macro": float(min_r_macro),
        "candidate_pairs": int(candidate_pairs),
        "accepted_pairs": int(len(accepted)),
        "mirrored_pairs": int(mirrored_pairs),
        "rejected_iou": int(rejected_iou),
        "rejected_r_macro": int(rejected_r_macro),
        "rescaled_2688_slides": int(rescaled_2688_slides),
        "patients": int(len(patients_used)),
        "mean_pair_iou": round(float(np.mean(pair_ious_used)), 4) if pair_ious_used else 0.0,
        "n": n_final,
        "n_before_qc": int(n),
    }
    info.update(qc_info)
    (out / f"{split}_pair_meta.json").write_text(json.dumps(info, indent=2))
    print(f"[pair_bank] done {json.dumps(info)}", flush=True)
    return info


class PairedBankDataset(torch.utils.data.Dataset):
    """Synchronized serial-pair dataset reading uint8 memmaps with shared crop + D4 aug.

    Applies identical random crop offset ``(y, x)`` and D4 dihedral transform to both
    ``Ap`` (THÔ) and ``Bp`` (registered H&E). Exposure jitter applies strictly to
    ``Ap`` (THÔ) only, never ``Bp`` (target H&E). Returns ``{"Ap", "Bp", "iou"}``
    with image tensors in ``[-1, 1]``.
    """

    def __init__(
        self,
        bank_dir: str,
        split: str,
        crop: int,
        length: Optional[int] = None,
        augment: bool = True,
        seed: int = 2026,
        offset: int = 0,
        tho_photometric_aug: bool = True,
        tho_gain_range: Tuple[float, float] = (0.85, 1.20),
        tho_offset_range: float = 0.025,
    ) -> None:
        self.dir = Path(bank_dir)
        self.split = split
        self.crop = int(crop)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.offset = int(offset)
        self.tho_photometric_aug = bool(tho_photometric_aug)
        self.tho_gain_range = (float(tho_gain_range[0]), float(tho_gain_range[1]))
        self.tho_offset_range = float(tho_offset_range)

        self._tho: Optional[np.ndarray] = None
        self._he: Optional[np.ndarray] = None
        self._iou: Optional[np.ndarray] = None
        self._pid: Optional[int] = None

        shape_t = _read_npy_shape(self.dir / f"{split}_pair_tho.npy")
        shape_h = _read_npy_shape(self.dir / f"{split}_pair_he.npy")
        shape_i = _read_npy_shape(self.dir / f"{split}_pair_iou.npy")
        if shape_t != shape_h or shape_t[0] != shape_i[0]:
            raise ValueError(
                f"Mismatched paired bank shapes in {bank_dir} ({split}): "
                f"tho={shape_t} he={shape_h} iou={shape_i}"
            )
        self.n = int(shape_t[0])
        if self.n == 0:
            raise ValueError(f"Empty paired bank in {bank_dir} ({split})")
        if min(shape_t[1], shape_t[2]) < self.crop:
            raise ValueError(f"crop={self.crop} exceeds paired bank patch size {shape_t[1:3]}")
        self.length = int(length) if length is not None else self.n

    def _open(self) -> None:
        pid = os.getpid()
        if self._tho is None or self._pid != pid:
            self._tho = np.load(str(self.dir / f"{self.split}_pair_tho.npy"), mmap_mode="r")
            self._he = np.load(str(self.dir / f"{self.split}_pair_he.npy"), mmap_mode="r")
            self._iou = np.load(str(self.dir / f"{self.split}_pair_iou.npy"), mmap_mode="r")
            self._pid = pid

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._open()
        eff_idx = int(idx) + self.offset
        mix = ((self.seed * 1000003) ^ (eff_idx * 2654435761) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(mix)
        pick = int(rng.integers(0, self.n)) if self.augment else (eff_idx % self.n)
        a_full = self._tho[pick]
        b_full = self._he[pick]
        iou_val = float(self._iou[pick])

        h, w = a_full.shape[:2]
        if self.augment:
            y = int(rng.integers(0, h - self.crop + 1)) if h > self.crop else 0
            x = int(rng.integers(0, w - self.crop + 1)) if w > self.crop else 0
        else:
            y = (h - self.crop) // 2
            x = (w - self.crop) // 2

        pa = np.array(a_full[y:y + self.crop, x:x + self.crop], dtype=np.uint8, copy=True)
        pb = np.array(b_full[y:y + self.crop, x:x + self.crop], dtype=np.uint8, copy=True)
        ta = torch.from_numpy(pa).permute(2, 0, 1).float() / 255.0
        tb = torch.from_numpy(pb).permute(2, 0, 1).float() / 255.0

        if self.augment:
            k = int(rng.integers(0, 4))
            if k:
                ta = torch.rot90(ta, k, (1, 2))
                tb = torch.rot90(tb, k, (1, 2))
            if rng.random() < 0.5:
                ta = torch.flip(ta, (2,))
                tb = torch.flip(tb, (2,))
            if self.tho_photometric_aug:
                gain = float(rng.uniform(self.tho_gain_range[0], self.tho_gain_range[1]))
                offs = rng.uniform(-self.tho_offset_range, self.tho_offset_range, size=(3, 1, 1)).astype(np.float32)
                ta = (ta * gain + torch.from_numpy(offs)).clamp(0.0, 1.0)

        return {
            "Ap": ta * 2.0 - 1.0,
            "Bp": tb * 2.0 - 1.0,
            "iou": torch.tensor(iou_val, dtype=torch.float32),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build HE-CUT Phase 2 registered serial-pair bank")
    ap.add_argument("--data-root", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mag", required=True, choices=["4X", "10X"])
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--crop", type=int, default=None, help="Bank crop size (default: 512 for 4X, 384 for 10X)")
    ap.add_argument("--target-crops", type=int, default=12000)
    ap.add_argument("--border-ratio", type=float, default=0.20)
    ap.add_argument("--min-iou", type=float, default=None)
    ap.add_argument("--min-r-macro", type=float, default=0.35)
    ap.add_argument("--he-blur-drop-pct", type=float, default=10.0)
    ap.add_argument("--max-slides", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to patient split manifest JSON (pass '' to use auto patient split)",
    )
    a = ap.parse_args()
    build_paired_bank(
        data_roots=a.data_root,
        out_dir=a.out_dir,
        mag=a.mag,
        split=a.split,
        crop=a.crop,
        target_crops=a.target_crops,
        border_ratio=a.border_ratio,
        seed=a.seed,
        manifest_path=(a.manifest if a.manifest else None),
        max_slides=a.max_slides,
        min_iou=a.min_iou,
        min_r_macro=a.min_r_macro,
        he_blur_drop_pct=a.he_blur_drop_pct,
    )


if __name__ == "__main__":
    main()
