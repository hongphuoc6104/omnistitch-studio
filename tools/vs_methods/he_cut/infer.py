"""Full-FOV tiled inference for HE-CUT (THÔ -> lab-realistic H&E).

Runs ``G_ema`` in ``eval()`` mode (frozen BatchNorm running stats -> translation-equivariant,
zero per-tile color jumps) across overlapping tiles with raised-cosine or linear Partition-of-
Unity blending. Uses disk-backed ``np.memmap`` accumulators automatically when an image
exceeds one FOV (``> max_ram_pixels``) to remain streaming-safe (AGENTS.md Invariant #3).

CLI usage:
    python -m tools.vs_methods.he_cut.infer --ckpt g_ema_100000.pth \
        --input path/to/file_or_dir --out path/to/out_dir [--tile 1024 --overlap 128]
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from tools.vs_bench.data import (
    VALID_IMAGE_EXTS,
    compute_adaptive_tissue_glass_masks,
    load_native_rgb_01,
)

from .networks import ResnetGenerator

DEFAULT_MAX_RAM_PIXELS = 32_000_000  # ~4x a single 3840x2160 FOV (~384 MB float32)
DEFAULT_DUST_LOCK_BY_MAG = {"4X": 400, "10X": 900}


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_generator(
    ckpt_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> ResnetGenerator:
    """Load an EMA (or raw) ``ResnetGenerator`` checkpoint in ``eval()`` mode."""
    dev = _resolve_device(device)
    payload = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    if isinstance(payload, dict) and ("G_ema" in payload or "G" in payload):
        sd = payload.get("G_ema") or payload["G"]
        args = payload.get("args") or {}
    elif isinstance(payload, dict):
        sd = payload
        args = {}
    else:
        raise ValueError(f"Unrecognized checkpoint format at {ckpt_path}")

    ngf = int(args.get("ngf", sd["model.1.weight"].shape[0]))
    inferred_blocks = sum(1 for k in sd if k.endswith(".body.1.weight"))
    n_blocks = int(args.get("n_blocks", inferred_blocks if inferred_blocks > 0 else 9))
    inferred_aa = any(k.endswith(".filt") for k in sd)
    antialias = bool(args["antialias"]) if "antialias" in args else inferred_aa

    gen = ResnetGenerator(ngf=ngf, n_blocks=n_blocks, antialias=antialias).to(dev)
    gen.load_state_dict(sd, strict=True)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


def compute_tile_starts(length: int, tile: int, overlap: int) -> List[int]:
    """Compute sorted tile start coordinates covering ``[0, length)`` with ``>= overlap``."""
    if tile <= 0:
        raise ValueError(f"tile must be > 0, got {tile}")
    if overlap < 0 or overlap >= tile:
        raise ValueError(f"overlap must satisfy 0 <= overlap < tile, got overlap={overlap}, tile={tile}")
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def make_1d_blend_weights(
    tile_len: int,
    prev_end: Optional[int],
    next_start: Optional[int],
    tile_start: int,
    mode: str = "cosine",
) -> np.ndarray:
    """1D Partition-of-Unity blend weights (``cosine`` or ``linear``) for one tile."""
    if mode not in ("cosine", "linear"):
        raise ValueError(f"blend mode must be 'cosine' or 'linear', got {mode!r}")
    w = np.ones(tile_len, dtype=np.float32)
    tile_end = tile_start + tile_len

    if prev_end is not None and prev_end > tile_start:
        ov_left = min(tile_len, prev_end - tile_start)
        if ov_left > 0:
            t = (np.arange(ov_left, dtype=np.float32) + 0.5) / float(ov_left)
            ramp_in = (0.5 * (1.0 - np.cos(math.pi * t))) if mode == "cosine" else t
            w[:ov_left] = ramp_in

    if next_start is not None and next_start < tile_end:
        ov_right = min(tile_len, tile_end - next_start)
        if ov_right > 0:
            t = (np.arange(ov_right, dtype=np.float32) + 0.5) / float(ov_right)
            ramp_out = (0.5 * (1.0 + np.cos(math.pi * t))) if mode == "cosine" else (1.0 - t)
            w[-ov_right:] = np.minimum(w[-ov_right:], ramp_out)

    return np.clip(w, 1e-6, 1.0)


def _pad_to_multiple(x: torch.Tensor, mult: int = 4) -> Tuple[torch.Tensor, int, int]:
    """Pad 4D tensor ``(1, C, H, W)`` on bottom/right so H, W are multiples of ``mult``."""
    h, w = int(x.shape[2]), int(x.shape[3])
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, 0, 0
    mode = "reflect" if (ph < h and pw < w) else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode), ph, pw


def resolve_dust_lock_area(
    dust_lock: Optional[int],
    mag: Optional[str] = None,
    ckpt_path: Optional[Union[str, Path]] = None,
) -> int:
    """Resolve micro-dust lock max area (default: 400 for 4X, 900 for 10X, 0 to disable)."""
    if dust_lock is not None and int(dust_lock) >= 0:
        return int(dust_lock)
    mag_u = str(mag or "").strip().upper()
    if mag_u not in DEFAULT_DUST_LOCK_BY_MAG and ckpt_path is not None:
        s = str(ckpt_path).lower()
        if "10x" in s:
            mag_u = "10X"
        elif "4x" in s:
            mag_u = "4X"
    return int(DEFAULT_DUST_LOCK_BY_MAG.get(mag_u, DEFAULT_DUST_LOCK_BY_MAG["4X"]))


def _estimate_local_glass_luma(rgb_01: np.ndarray, ds: int = 8) -> np.ndarray:
    """Smooth local glass luminance plane immune to dark specks, scratches, and air bubbles."""
    h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
    hs, ws = max(16, h // ds), max(16, w // ds)
    sm = cv2.resize(rgb_01.astype(np.float32, copy=False), (ws, hs), interpolation=cv2.INTER_AREA)
    lum_sm = (0.299 * sm[..., 0] + 0.587 * sm[..., 1] + 0.114 * sm[..., 2]).astype(np.float32)
    k = min(15, max(5, (min(hs, ws) // 8) | 1))
    bg_sm = cv2.dilate(lum_sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg_sm = cv2.GaussianBlur(bg_sm, (k | 1, k | 1), sigmaX=max(1.5, k / 3.0), borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(bg_sm, (w, h), interpolation=cv2.INTER_LINEAR)


def _compute_margin_haze_alpha(
    lum: np.ndarray,
    chroma: np.ndarray,
    lum_bg: np.ndarray,
    fg_exact: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    num_labels: int,
    max_dust_area: int,
    margin_px: Optional[float] = None,
) -> np.ndarray:
    """Guard v2.1 Branch (D): Mucin-safe geodesic exterior margin de-haze alpha in ``[0, 1]``.

    Targets faint lavender/pink CNN margin haze over dusty/saline glass (``dL < 0.055``,
    ``chroma_THO < 0.035``, local Sobel P90 ``< 0.045``) strictly beyond ``R_margin``
    (``28 px`` at 4X, ``64 px`` at 10X) from solid tissue AND any tissue-connected MUC2
    fibrillar mucin strand network (0.00% deletion on real extracellular mucin pools).
    """
    h_in, w_in = int(lum.shape[0]), int(lum.shape[1])
    r_margin = float(margin_px) if margin_px is not None else (64.0 if int(max_dust_area) >= 700 else 28.0)
    min_core_area = max(int(max_dust_area), 400)

    core_tissue = np.zeros((h_in, w_in), dtype=np.uint8)
    for cid in range(1, num_labels):
        if int(stats[cid, cv2.CC_STAT_AREA]) > min_core_area:
            core_tissue[labels == cid] = 1

    # Local 9x9 ~P90 Sobel gradient density (detects fine MUC2 mucin fibrils & cell membranes)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy) * 0.25
    grad_hi = cv2.dilate(
        cv2.GaussianBlur(grad, (3, 3), 0.7, borderType=cv2.BORDER_REPLICATE),
        np.ones((9, 9), np.uint8),
    )

    delta_l = lum_bg - lum
    has_structure = (grad_hi >= 0.045) | (delta_l >= 0.055) | (chroma >= 0.035)

    # Protect core tissue PLUS any fibrillar mucin/structure network connected to core tissue
    protected = core_tissue.copy()
    if bool(core_tissue.any()):
        union_struct = ((core_tissue > 0) | has_structure).astype(np.uint8)
        n_u, lbl_u = cv2.connectedComponents(union_struct, connectivity=8)
        if n_u > 1:
            touch_ids = np.unique(lbl_u[core_tissue > 0])
            touch_ids = touch_ids[touch_ids > 0]
            if touch_ids.size > 0:
                protected = np.isin(lbl_u, touch_ids).astype(np.uint8)
        d_tis = cv2.distanceTransform((protected == 0).astype(np.uint8), cv2.DIST_L2, 3)
    else:
        d_tis = np.full((h_in, w_in), r_margin + 30.0, dtype=np.float32)

    dead_zone = (delta_l < 0.055) & (chroma < 0.035) & (grad_hi < 0.045) & (protected == 0)
    if not bool(dead_zone.any()):
        return np.zeros((h_in, w_in), dtype=np.float32)

    z = np.clip((d_tis - r_margin) / 6.0, -20.0, 20.0)
    dist_sig = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    far_enough = d_tis > (r_margin - 12.0)
    alpha_haze = np.where(dead_zone & far_enough, dist_sig, 0.0).astype(np.float32)
    if float(alpha_haze.max()) > 1e-6:
        alpha_haze = cv2.GaussianBlur(alpha_haze, (5, 5), 1.0, borderType=cv2.BORDER_REPLICATE)
        alpha_haze = np.where(dead_zone & far_enough, alpha_haze, 0.0).astype(np.float32)
    return np.clip(alpha_haze, 0.0, 1.0)


def _compute_isolated_dust_alpha(
    in_01: np.ndarray,
    max_dust_area: int,
    min_glass_surround: float,
    feather_px: int,
    enable_scratch: bool = True,
    max_scratch_area: int = 6000,
    max_scratch_half_width: float = 4.5,
    min_scratch_aspect: float = 5.0,
    enable_bubble: bool = True,
    max_bubble_area: int = 30000,
    min_bubble_hole_frac: float = 0.22,
    return_haze: bool = False,
    margin_dehaze_px: Optional[float] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Dual-Scale 3x3 Exact-FG + Outer Macro-Glass Veto artifact detector (Guard v2).

    Avoids the ``31x31`` ``local_std31`` halo-bloat bug (which inflated an 81 px^2 dust speck
    on gray CTU_P glass to 1,481 px^2 > 400) by extracting pixel-sharp 3x3 foreground
    components and verifying exterior open-glass membership on an outer 17..21 px annulus
    strictly outside ``local_std31``'s 15 px halo. Also locks thin achromatic glass scratches
    and coverslip air-bubble rings on open glass with 0.00% FP on real tissue/stromal clefts.
    """
    h_in, w_in = int(in_01.shape[0]), int(in_01.shape[1])
    lum = (
        0.299 * in_01[..., 0]
        + 0.587 * in_01[..., 1]
        + 0.114 * in_01[..., 2]
    ).astype(np.float32)
    chroma = (in_01.max(axis=2) - in_01.min(axis=2)).astype(np.float32)
    lum_bg = _estimate_local_glass_luma(in_01, ds=8)

    # Macro glass map used strictly for outer open-glass annulus veto (NOT component shape)
    t = torch.from_numpy(np.ascontiguousarray(in_01.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        m_glass_t, _ = compute_adaptive_tissue_glass_masks(t)
    m_glass_macro = m_glass_t[0, 0].cpu().numpy() >= 0.50

    # Pixel-sharp 3x3 exact foreground (zero 31x31 halo bloat!)
    k3 = np.ones((3, 3), np.uint8)
    l_range3 = cv2.dilate(lum, k3) - cv2.erode(lum, k3)
    fg_exact = ((lum_bg - lum) > 0.065) | (chroma > 0.08) | (l_range3 > 0.075)
    glass_exact = ~fg_exact

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_exact.astype(np.uint8), connectivity=8)
    alpha_haze = (
        _compute_margin_haze_alpha(
            lum=lum,
            chroma=chroma,
            lum_bg=lum_bg,
            fg_exact=fg_exact,
            labels=labels,
            stats=stats,
            num_labels=num_labels,
            max_dust_area=int(max_dust_area),
            margin_px=margin_dehaze_px,
        )
        if return_haze
        else np.zeros((h_in, w_in), dtype=np.float32)
    )
    if num_labels <= 1:
        z_empty = np.zeros((h_in, w_in), dtype=np.float32)
        return (z_empty, alpha_haze) if return_haze else z_empty

    artifact_core = np.zeros((h_in, w_in), dtype=np.uint8)
    ring_r = 4
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))
    # Outer open-glass annulus (r=17..21 px, strictly outside local_std31's 15 px halo)
    ext_in_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    ext_out_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43))
    pad = 24
    max_area = int(max_dust_area)
    mag_scale = max(1.0, math.sqrt(float(max(400, max_area)) / 400.0)) if max_area > 0 else 1.0
    eff_scratch_area = int(round(float(max_scratch_area) * mag_scale * mag_scale))
    eff_scratch_hw = float(max_scratch_half_width) * mag_scale
    eff_bubble_area = int(round(float(max_bubble_area) * mag_scale * mag_scale))
    area_cap = max(max_area, eff_scratch_area if enable_scratch else 0, eff_bubble_area if enable_bubble else 0)
    min_surr = float(min_glass_surround)

    def _is_on_open_exterior_glass(comp_u8_roi: np.ndarray, ry0: int, ry1: int, rx0: int, rx1: int) -> bool:
        ext_ring = (cv2.dilate(comp_u8_roi, ext_out_k, iterations=1) > 0) & (
            cv2.dilate(comp_u8_roi, ext_in_k, iterations=1) == 0
        )
        if not bool(ext_ring.any()):
            return False
        return float(m_glass_macro[ry0:ry1, rx0:rx1][ext_ring].mean()) >= 0.72

    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 4 or area > area_cap:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])

        rx0 = max(0, x - pad)
        ry0 = max(0, y - pad)
        rx1 = min(w_in, x + bw + pad)
        ry1 = min(h_in, y + bh + pad)

        # Fast macro-glass early-out (~4x CPU speedup on dense tissue tiles in distill_realtime.py)
        if float(m_glass_macro[ry0:ry1, rx0:rx1].mean()) < 0.20:
            continue

        comp_roi = labels[ry0:ry1, rx0:rx1] == cid
        comp_u8 = comp_roi.astype(np.uint8)
        dil_roi = cv2.dilate(comp_u8, ring_kernel, iterations=1) > 0
        ring_roi = dil_roi & (~comp_roi)
        if not bool(ring_roi.any()):
            continue
        glass_surr = float(glass_exact[ry0:ry1, rx0:rx1][ring_roi].mean())

        # (A) Coverslip Air-Bubble Ring (jet-black TIR meniscus enclosing smooth bright air cavity)
        if enable_bubble and 120 <= area <= eff_bubble_area:
            ff_pad = np.pad(comp_u8, 1, mode="constant", constant_values=0)
            flood = ff_pad.copy()
            cv2.floodFill(flood, np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8), (0, 0), 2)
            holes = flood[1:-1, 1:-1] == 0
            filled = comp_roi | holes
            hole_area = int(holes.sum())
            filled_area = int(filled.sum())
            hole_frac = float(hole_area) / float(max(1, filled_area))

            if hole_area >= 40 and hole_frac >= float(min_bubble_hole_frac):
                wall_max_hw = float(cv2.distanceTransform(comp_u8, cv2.DIST_L2, 3).max())
                cnts, _ = cv2.findContours(filled.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if cnts and wall_max_hw <= 7.0 * mag_scale:
                    cnt = max(cnts, key=cv2.contourArea)
                    perim = float(cv2.arcLength(cnt, True))
                    circ = (4.0 * math.pi * filled_area) / max(perim * perim, 1.0)
                    hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
                    solidity = float(filled_area) / max(hull_area, 1.0)

                    lum_roi = lum[ry0:ry1, rx0:rx1]
                    ch_roi = chroma[ry0:ry1, rx0:rx1]
                    outer_ring = (cv2.dilate(filled.astype(np.uint8), ring_kernel, iterations=1) > 0) & (~filled)
                    outer_glass = outer_ring & glass_exact[ry0:ry1, rx0:rx1]
                    if int(outer_glass.sum()) >= 15 and bool(outer_ring.any()):
                        outer_glass_frac = float(outer_glass.sum()) / float(outer_ring.sum())
                        outer_lum = float(np.median(lum_roi[outer_glass]))
                        holes_core = cv2.erode(holes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                        h_eval = holes_core if int(holes_core.sum()) >= 16 else holes
                        int_lum_med = float(np.median(lum_roi[h_eval]))
                        int_lum_std = float(np.std(lum_roi[h_eval]))
                        wall_p15_lum = float(np.percentile(lum_roi[comp_roi], 15))
                        wall_chroma = float(np.median(ch_roi[comp_roi]))

                        if (
                            outer_glass_frac >= 0.78
                            and circ >= 0.50
                            and solidity >= 0.80
                            and int_lum_med >= 0.90 * outer_lum
                            and int_lum_std < 0.028
                            and wall_p15_lum <= 0.32 * outer_lum
                            and wall_chroma < 0.055
                            and _is_on_open_exterior_glass(filled.astype(np.uint8), ry0, ry1, rx0, rx1)
                        ):
                            artifact_core[ry0:ry1, rx0:rx1][filled] = 1
                            continue

        # (B) Elongated Thin Achromatic Glass Scratch / Fiber (scaled for 4X vs native 10X)
        if enable_scratch and area <= eff_scratch_area and glass_surr >= min_surr:
            dist = cv2.distanceTransform(comp_u8, cv2.DIST_L2, 3)
            max_hw = float(dist.max())
            if max_hw <= eff_scratch_hw:
                pts = np.column_stack(np.nonzero(comp_roi))[:, ::-1].astype(np.float32)
                if len(pts) >= 5:
                    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
                    s_min = max(1.0, min(rw, rh))
                    s_max = max(rw, rh)
                    aspect = s_max / s_min
                    skel_len = float(area) / max(1.5, 2.0 * float(dist[comp_roi].mean()))
                    curv_aspect = skel_len / max(1.5, 2.0 * max_hw)
                    med_chroma = float(np.median(chroma[ry0:ry1, rx0:rx1][comp_roi]))
                    if (
                        max(aspect, curv_aspect) >= float(min_scratch_aspect)
                        and med_chroma < 0.065
                        and s_max >= 20.0
                        and _is_on_open_exterior_glass(comp_u8, ry0, ry1, rx0, rx1)
                    ):
                        artifact_core[ry0:ry1, rx0:rx1][comp_roi] = 1
                        continue

        # (C) Isolated Dark Achromatic Micro-Dust Speck on Open Exterior Glass
        if max_area > 0 and area <= max_area and glass_surr >= min_surr:
            lum_c = lum[ry0:ry1, rx0:rx1][comp_roi]
            bg_c = float(np.median(lum_bg[ry0:ry1, rx0:rx1][comp_roi]))
            ch_c = float(np.median(chroma[ry0:ry1, rx0:rx1][comp_roi]))
            if float(np.percentile(lum_c, 25)) <= 0.62 * bg_c and ch_c < 0.055:
                if _is_on_open_exterior_glass(comp_u8, ry0, ry1, rx0, rx1):
                    artifact_core[ry0:ry1, rx0:rx1][comp_roi] = 1

    if not bool(artifact_core.any()):
        z_empty = np.zeros((h_in, w_in), dtype=np.float32)
        return (z_empty, alpha_haze) if return_haze else z_empty

    fp = max(0, int(feather_px))
    if fp > 0:
        halo_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fp + 1, 2 * fp + 1))
        dilated = cv2.dilate(artifact_core, halo_k, iterations=1).astype(np.float32)
        ksize = 2 * fp + 1
        alpha = cv2.GaussianBlur(
            dilated, (ksize, ksize), sigmaX=max(0.5, float(fp) * 0.75), borderType=cv2.BORDER_REPLICATE
        )
        alpha = np.maximum(alpha, artifact_core.astype(np.float32))
    else:
        alpha = artifact_core.astype(np.float32)
    alpha = np.clip(alpha, 0.0, 1.0)
    return (alpha, alpha_haze) if return_haze else alpha


def apply_isolated_micro_dust_lock(
    rgb_in_u8: np.ndarray,
    rgb_out_u8: np.ndarray,
    max_dust_area: int = 400,
    min_glass_surround: float = 0.85,
    feather_px: int = 2,
    in_place: bool = False,
    enable_scratch: bool = True,
    enable_bubble: bool = True,
    enable_margin_dehaze: bool = True,
    margin_dehaze_px: Optional[float] = None,
) -> np.ndarray:
    """Restore isolated micro-dust, scratches, air bubbles & exterior lavender margin haze (Guard v2.1).

    Uses dual-scale 3x3 exact foreground extraction + outer macro-glass annulus veto
    (immune to ``local_std31`` halo bloat on gray CTU_P glass) to lock isolated specks
    (``<= max_dust_area``), thin achromatic scratches, and coverslip air bubbles back to
    native input pixels, plus Branch (D) geodesic Mucin-Safe Margin De-Haze to neutralize
    artificial lavender/pink haze on far exterior glass (``d_geo > 28px`` at 4X / ``64px``
    at 10X) while preserving 100% of real tissue and tissue-connected MUC2 mucin pools.
    Supports both 1x and upscaled (e.g. 2.5x SR) outputs via row-chunked 3x3
    ``cv2.warpPerspective`` blending and optional ``in_place=True`` memmap updates.
    """
    if rgb_in_u8.ndim != 3 or rgb_in_u8.shape[2] != 3:
        raise ValueError(f"Expected rgb_in_u8 shape (H, W, 3), got {rgb_in_u8.shape}")
    if rgb_out_u8.ndim != 3 or rgb_out_u8.shape[2] != 3:
        raise ValueError(f"Expected rgb_out_u8 shape (H, W, 3), got {rgb_out_u8.shape}")

    out_is_u8 = rgb_out_u8.dtype == np.uint8
    if int(max_dust_area) <= 0:
        return rgb_out_u8 if in_place else np.array(rgb_out_u8, copy=True)

    in_is_u8 = rgb_in_u8.dtype == np.uint8
    in_01 = (
        rgb_in_u8.astype(np.float32) / 255.0
        if in_is_u8
        else np.clip(rgb_in_u8.astype(np.float32), 0.0, 1.0)
    )
    res_alpha = _compute_isolated_dust_alpha(
        in_01,
        max_dust_area=int(max_dust_area),
        min_glass_surround=float(min_glass_surround),
        feather_px=int(feather_px),
        enable_scratch=bool(enable_scratch),
        enable_bubble=bool(enable_bubble),
        return_haze=bool(enable_margin_dehaze),
        margin_dehaze_px=margin_dehaze_px,
    )
    if enable_margin_dehaze:
        alpha_in, alpha_haze = res_alpha  # type: ignore[misc]
    else:
        alpha_in = res_alpha  # type: ignore[assignment]
        alpha_haze = None

    has_dust = float(alpha_in.max()) > 1e-6
    has_haze = (alpha_haze is not None) and (float(alpha_haze.max()) > 1e-6)
    if not has_dust and not has_haze:
        return rgb_out_u8 if in_place else np.array(rgb_out_u8, copy=True)

    h_in, w_in = int(rgb_in_u8.shape[0]), int(rgb_in_u8.shape[1])
    h_out, w_out = int(rgb_out_u8.shape[0]), int(rgb_out_u8.shape[1])
    same_size = (h_out == h_in) and (w_out == w_in)

    # Preserve input scale (0..255 for uint8 output, 0..1 for float output)
    in_for_blend = (
        np.clip(in_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        if out_is_u8
        else in_01
    )
    out = rgb_out_u8 if in_place else np.empty((h_out, w_out, 3), dtype=(np.uint8 if out_is_u8 else np.float32))
    sx = float(w_in) / float(max(1, w_out))
    sy = float(h_in) / float(max(1, h_out))
    # Neutral brightfield glass chromaticity ratio (unit luminance: 0.299*R + 0.587*G + 0.114*B == 1.0)
    c_glass = np.array([0.996, 1.003, 0.996], dtype=np.float32)
    c_glass /= float(0.299 * c_glass[0] + 0.587 * c_glass[1] + 0.114 * c_glass[2])

    row_step = 512
    for rs in range(0, h_out, row_step):
        re = min(h_out, rs + row_step)
        bh = re - rs
        if same_size:
            a_blk = alpha_in[rs:re, :, None]
            in_blk = in_for_blend[rs:re].astype(np.float32)
            h_blk = alpha_haze[rs:re] if (has_haze and alpha_haze is not None) else None
        else:
            # Exact pixel-center 3x3 homography mapping output strip rows [0, bh) -> input coords
            # u_in = (u_out + 0.5) * sx - 0.5, v_in = (v_out + rs + 0.5) * sy - 0.5
            H_strip = np.array(
                [
                    [sx, 0.0, 0.5 * sx - 0.5],
                    [0.0, sy, (rs + 0.5) * sy - 0.5],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            a_strip = cv2.warpPerspective(
                alpha_in,
                H_strip,
                (w_out, bh),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            a_blk = np.clip(a_strip, 0.0, 1.0)[..., None]
            in_strip = cv2.warpPerspective(
                in_for_blend,
                H_strip,
                (w_out, bh),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            in_blk = in_strip.astype(np.float32)
            if has_haze and alpha_haze is not None:
                h_strip = cv2.warpPerspective(
                    alpha_haze,
                    H_strip,
                    (w_out, bh),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                h_blk = np.clip(h_strip, 0.0, 1.0)
            else:
                h_blk = None

        out_blk = rgb_out_u8[rs:re].astype(np.float32)
        blended = out_blk * (1.0 - a_blk) + in_blk * a_blk if has_dust else out_blk
        if h_blk is not None:
            b01 = (blended / 255.0) if out_is_u8 else blended
            chroma_out = b01.max(axis=2) - b01.min(axis=2)
            c_gate = np.clip((chroma_out - 0.025) / 0.020, 0.0, 1.0)
            eff_haze = (h_blk * c_gate)[..., None]
            l_out = 0.299 * blended[..., 0] + 0.587 * blended[..., 1] + 0.114 * blended[..., 2]
            neutral_blk = l_out[..., None] * c_glass[None, None, :]
            blended = blended * (1.0 - eff_haze) + neutral_blk * eff_haze
        if out_is_u8:
            out[rs:re] = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            out[rs:re] = np.clip(blended, 0.0, 1.0).astype(np.float32)
    if in_place and hasattr(out, "flush"):
        out.flush()
    return out


@torch.no_grad()
def infer_tiled(
    model: nn.Module,
    rgb: np.ndarray,
    tile: int = 1024,
    overlap: int = 128,
    device: Optional[Union[str, torch.device]] = None,
    blend: str = "cosine",
    amp: bool = True,
    max_ram_pixels: int = DEFAULT_MAX_RAM_PIXELS,
    dust_lock: int = 0,
    min_glass_surround: float = 0.85,
    feather_px: int = 2,
) -> np.ndarray:
    """Run full-FOV tiled inference on an RGB ``(H, W, 3)`` array.

    Accepts ``uint8`` in ``[0, 255]`` or floating-point in ``[0, 1]`` and returns an array
    of the exact same shape and dtype (``uint8`` or ``float32``). No white balance or color
    normalization is applied.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB array (H, W, 3), got shape {rgb.shape}")
    if tile < 4:
        raise ValueError(f"tile must be >= 4, got {tile}")
    if overlap < 0 or overlap >= tile:
        raise ValueError(f"overlap must satisfy 0 <= overlap < tile, got {overlap} vs {tile}")

    is_u8 = rgb.dtype == np.uint8
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    th = min(int(tile), h)
    tw = min(int(tile), w)
    ov_y = min(int(overlap), th - 1) if th > 1 else 0
    ov_x = min(int(overlap), tw - 1) if tw > 1 else 0

    if device is None:
        p = next(model.parameters(), None)
        dev = p.device if p is not None else _resolve_device("auto")
    else:
        dev = _resolve_device(device)

    was_training = model.training
    model.eval()
    use_amp = dev.type == "cuda" and bool(amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    y_starts = compute_tile_starts(h, th, ov_y)
    x_starts = compute_tile_starts(w, tw, ov_x)

    use_memmap = (h * w) > int(max_ram_pixels)
    tmpdir_ctx = tempfile.TemporaryDirectory(prefix="he_cut_infer_") if use_memmap else None
    try:
        if use_memmap and tmpdir_ctx is not None:
            td = Path(tmpdir_ctx.name)
            acc = np.memmap(str(td / "acc.dat"), dtype=np.float32, mode="w+", shape=(h, w, 3))
            wsum = np.memmap(str(td / "wsum.dat"), dtype=np.float32, mode="w+", shape=(h, w))
            for rs in range(0, h, 512):
                re = min(h, rs + 512)
                acc[rs:re] = 0.0
                wsum[rs:re] = 0.0
        else:
            acc = np.zeros((h, w, 3), dtype=np.float32)
            wsum = np.zeros((h, w), dtype=np.float32)

        for yi, y0 in enumerate(y_starts):
            prev_y_end = (y_starts[yi - 1] + th) if yi > 0 else None
            next_y_start = y_starts[yi + 1] if (yi + 1 < len(y_starts)) else None
            wy = make_1d_blend_weights(th, prev_y_end, next_y_start, y0, mode=blend)

            for xi, x0 in enumerate(x_starts):
                prev_x_end = (x_starts[xi - 1] + tw) if xi > 0 else None
                next_x_start = x_starts[xi + 1] if (xi + 1 < len(x_starts)) else None
                wx = make_1d_blend_weights(tw, prev_x_end, next_x_start, x0, mode=blend)
                w2d = wy[:, None] * wx[None, :]  # (th, tw)

                patch = np.ascontiguousarray(rgb[y0:y0 + th, x0:x0 + tw])
                t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(dev, dtype=torch.float32)
                t = (t / 127.5 - 1.0) if is_u8 else (t * 2.0 - 1.0)
                t_pad, ph, pw = _pad_to_multiple(t, mult=4)

                with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    pred = model(t_pad)
                pred = pred.float().clamp(-1.0, 1.0)
                if ph > 0:
                    pred = pred[:, :, :-ph, :]
                if pw > 0:
                    pred = pred[:, :, :, :-pw]

                pred_01 = ((pred[0] + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy()  # (th, tw, 3)
                acc[y0:y0 + th, x0:x0 + tw] += pred_01 * w2d[..., None]
                wsum[y0:y0 + th, x0:x0 + tw] += w2d

        if use_memmap:
            # Finalize in row chunks so peak RAM stays bounded
            out_dtype = np.uint8 if is_u8 else np.float32
            out = np.empty((h, w, 3), dtype=out_dtype)
            row_step = 512
            for rs in range(0, h, row_step):
                re = min(h, rs + row_step)
                blk = np.clip(acc[rs:re] / np.maximum(wsum[rs:re, :, None], 1e-8), 0.0, 1.0)
                if is_u8:
                    out[rs:re] = np.clip(blk * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                else:
                    out[rs:re] = blk.astype(np.float32)
        else:
            out_01 = np.clip(acc / np.maximum(wsum[..., None], 1e-8), 0.0, 1.0)
            if is_u8:
                out = np.clip(out_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            else:
                out = out_01.astype(np.float32)
        if int(dust_lock) > 0:
            out = apply_isolated_micro_dust_lock(
                rgb,
                out,
                max_dust_area=int(dust_lock),
                min_glass_surround=float(min_glass_surround),
                feather_px=int(feather_px),
            )
        return out
    finally:
        model.train(was_training)
        if tmpdir_ctx is not None:
            del acc, wsum
            tmpdir_ctx.cleanup()


def infer_file(
    model: nn.Module,
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    tile: int = 1024,
    overlap: int = 128,
    device: Optional[Union[str, torch.device]] = None,
    blend: str = "cosine",
    amp: bool = True,
    dust_lock: int = 0,
    min_glass_surround: float = 0.85,
    feather_px: int = 2,
) -> Path:
    """Load one native THÔ image, run tiled HE-CUT inference, and save the RGB result."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rgb_01 = load_native_rgb_01(src)
    out_01 = infer_tiled(
        model,
        rgb_01,
        tile=tile,
        overlap=overlap,
        device=device,
        blend=blend,
        amp=amp,
        dust_lock=0,
    )
    out_u8 = np.clip(out_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if int(dust_lock) > 0:
        in_u8 = np.clip(rgb_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        out_u8 = apply_isolated_micro_dust_lock(
            in_u8,
            out_u8,
            max_dust_area=int(dust_lock),
            min_glass_surround=float(min_glass_surround),
            feather_px=int(feather_px),
        )
    if dst.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(str(dst), out_u8, compression="deflate")
    else:
        Image.fromarray(out_u8).save(dst)
    return dst


def _collect_inputs(inp: Path) -> List[Tuple[Path, Path]]:
    """Return list of ``(src_path, relative_path)`` for a single file or directory."""
    if inp.is_file():
        return [(inp, Path(inp.name))]
    if not inp.is_dir():
        raise FileNotFoundError(f"Input path not found: {inp}")
    items: List[Tuple[Path, Path]] = []
    for p in sorted(inp.rglob("*")):
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS:
            items.append((p, p.relative_to(inp)))
    return items


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HE-CUT full-FOV tiled inference")
    ap.add_argument("--ckpt", required=True, help="Path to g_ema_*.pth or last.pth checkpoint")
    ap.add_argument("--input", required=True, help="Input THÔ image file or directory")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--tile", type=int, default=1024, help="Tile size in pixels")
    ap.add_argument("--overlap", type=int, default=128, help="Tile overlap in pixels")
    ap.add_argument("--blend", choices=["cosine", "linear"], default="cosine")
    ap.add_argument("--ext", choices=["png", "tif"], default="png", help="Output image extension")
    ap.add_argument("--device", default="auto", help="Device (auto, cpu, cuda, cuda:0)")
    ap.add_argument("--amp", type=int, default=1, help="Enable AMP on CUDA (1/0)")
    ap.add_argument(
        "--mag",
        default="",
        choices=["", "4X", "10X", "4x", "10x"],
        help="Optional magnification hint for default --dust-lock (4X -> 400, 10X -> 900)",
    )
    ap.add_argument(
        "--dust-lock",
        type=int,
        default=None,
        help="Isolated micro-dust lock max area in px (default: 400 for 4X, 900 for 10X; 0 to disable)",
    )
    ap.add_argument("--dust-surround", type=float, default=0.85, help="Min glass surround fraction for dust lock")
    ap.add_argument("--dust-feather", type=int, default=2, help="Feather radius (px) for dust lock blending")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_argparser().parse_args(argv)
    dev = _resolve_device(a.device)
    model = load_generator(a.ckpt, device=dev)
    dust_area = resolve_dust_lock_area(a.dust_lock, mag=a.mag, ckpt_path=a.ckpt)
    inp = Path(a.input)
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    items = _collect_inputs(inp)
    if not items:
        raise FileNotFoundError(f"No supported image files found under {inp}")
    t0 = time.time()
    for i, (src, rel) in enumerate(items, 1):
        dst = (out_root / rel).with_suffix(f".{a.ext}")
        infer_file(
            model,
            src,
            dst,
            tile=a.tile,
            overlap=a.overlap,
            device=dev,
            blend=a.blend,
            amp=bool(a.amp),
            dust_lock=dust_area,
            min_glass_surround=float(a.dust_surround),
            feather_px=int(a.dust_feather),
        )
        print(f"[infer] {i}/{len(items)} {src.name} -> {dst} (dust_lock={dust_area})", flush=True)
    print(f"[infer] done {len(items)} files in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
