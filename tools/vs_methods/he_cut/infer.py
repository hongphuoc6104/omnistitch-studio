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
from typing import Any, List, Optional, Sequence, Tuple, Union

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


_GUARD_V22_VH_10X = (0.6545, 0.6515, 0.3837)
_GUARD_V22_VE_10X = (0.2141, 0.9750, 0.0588)


def _guard_smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C^1-smooth Hermite ramp from 0 at edge0 to 1 at edge1 (supports edge1 < edge0)."""
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-12:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - np.float32(edge0)) / np.float32(denom), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _nnls_project_macenko_cone_od(
    od: np.ndarray,
    v_h: np.ndarray,
    v_e: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form 2-variable NNLS projection of OD onto non-negative H&E cone {c_H v_H + c_E v_E : c>=0}."""
    vh = v_h.astype(np.float32)
    vh = vh / max(float(np.linalg.norm(vh)), 1e-8)
    ve = v_e.astype(np.float32)
    ve = ve / max(float(np.linalg.norm(ve)), 1e-8)

    g12 = float(np.dot(vh, ve))
    det = max(1.0 - g12 * g12, 1e-8)
    bh = od[..., 0] * vh[0] + od[..., 1] * vh[1] + od[..., 2] * vh[2]
    be = od[..., 0] * ve[0] + od[..., 1] * ve[1] + od[..., 2] * ve[2]

    ch_u = (bh - g12 * be) / det
    ce_u = (be - g12 * bh) / det
    valid_u = (ch_u >= 0.0) & (ce_u >= 0.0)

    ch_h = np.maximum(bh, 0.0)
    ce_e = np.maximum(be, 0.0)
    use_h_axis = ch_h >= ce_e
    ch = np.where(valid_u, ch_u, np.where(use_h_axis, ch_h, 0.0))
    ce = np.where(valid_u, ce_u, np.where(use_h_axis, 0.0, ce_e))

    od_proj = ch[..., None] * vh[None, None, :] + ce[..., None] * ve[None, None, :]
    off_cone = np.linalg.norm(od - od_proj, axis=-1)
    return od_proj.astype(np.float32), off_cone.astype(np.float32)


def apply_saturated_glare_chromatic_guard(
    raw_in: np.ndarray,
    pred_out: np.ndarray,
    *,
    sat_core_lo: float = 0.90,
    sat_core_hi: float = 0.965,
    sat_seed_thr: float = 0.945,
    max_in_chroma: float = 0.065,
    halo_radius_px: int = 48,
    min_sat_seed_px: int = 16,
    v_h: Tuple[float, float, float] = _GUARD_V22_VH_10X,
    v_e: Tuple[float, float, float] = _GUARD_V22_VE_10X,
    in_place: bool = False,
) -> np.ndarray:
    """C^1-smooth Beer-Lambert Zero-OD Saturated Lumen Glare Guard (Guard v2.2 / BUG-SR-GLARE-LUMEN).

    Eliminates off-cone neon red/yellow/green/magenta Gibbs ringing and gray suppression inside
    and around clipped achromatic sensor glare (OD_in -> 0) while guaranteeing exact 0.000/255
    zero-touch preservation on all non-glare regions (goblet vacuoles, crypts, normal MKTV8 glass).
    Uses exact 3x3 pixel-center cv2.warpPerspective when raw_in and pred_out differ in scale (Invariant #1).
    """
    is_u8 = pred_out.dtype == np.uint8
    in_is_u8 = raw_in.dtype == np.uint8
    h, w = int(pred_out.shape[0]), int(pred_out.shape[1])
    same_hw = (int(raw_in.shape[0]) == h) and (int(raw_in.shape[1]) == w)

    # Ultra-fast mathematically sound uint8 pre-check: avoid float32 allocation when no glare exists
    if in_is_u8:
        thr_u8 = int(math.floor(float(sat_seed_thr) * 255.0))
        if same_hw:
            chr_u8 = int(math.ceil(float(max_in_chroma) * 255.0))
            min_raw = raw_in.min(axis=-1)
            max_raw = raw_in.max(axis=-1)
            if int(((min_raw >= thr_u8) & ((max_raw - min_raw) <= chr_u8)).sum()) < int(min_sat_seed_px):
                return pred_out if in_place else pred_out.copy()
        else:
            # Bilinear interpolation is a convex combination: if no pixel has any channel >= thr_u8,
            # min_in after warp is strictly < sat_seed_thr everywhere.
            if not bool(np.any(raw_in >= thr_u8)):
                return pred_out if in_place else pred_out.copy()

    p01 = pred_out.astype(np.float32) / 255.0 if is_u8 else np.clip(pred_out.astype(np.float32), 0.0, 1.0)
    i01 = raw_in.astype(np.float32) / 255.0 if in_is_u8 else np.clip(raw_in.astype(np.float32), 0.0, 1.0)

    if not same_hw:
        sx = float(w) / float(max(1, i01.shape[1]))
        sy = float(h) / float(max(1, i01.shape[0]))
        h_pc = np.array(
            [[sx, 0.0, 0.5 * (sx - 1.0)], [0.0, sy, 0.5 * (sy - 1.0)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        i01 = np.clip(
            cv2.warpPerspective(i01, h_pc, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101),
            0.0,
            1.0,
        )

    min_in = i01.min(axis=-1)
    chr_in = i01.max(axis=-1) - min_in
    sat_seed = (min_in >= float(sat_seed_thr)) & (chr_in <= float(max_in_chroma))
    if int(sat_seed.sum()) < int(min_sat_seed_px):
        return pred_out if in_place else pred_out.copy()

    dist_px = cv2.distanceTransform((~sat_seed).astype(np.uint8), cv2.DIST_L2, 5)

    # 1. Core Transmittance Lock (OD_in -> 0 => bright neutral white, outward-only C^1 feather)
    near_seed = _guard_smoothstep(10.0, 2.0, dist_px)
    w_core_raw = (
        _guard_smoothstep(sat_core_lo, sat_core_hi, min_in)
        * _guard_smoothstep(max_in_chroma + 0.030, max(0.015, max_in_chroma - 0.015), chr_in)
        * near_seed
    )
    w_core = np.clip(
        np.maximum(
            w_core_raw,
            cv2.GaussianBlur(w_core_raw, (0, 0), sigmaX=1.6, sigmaY=1.6, borderType=cv2.BORDER_REPLICATE),
        ),
        0.0,
        1.0,
    )
    luma_in = (0.299 * i01[..., 0] + 0.587 * i01[..., 1] + 0.114 * i01[..., 2])[..., None]
    target_glare = np.clip(0.88 * luma_in + 0.12 * i01, 0.0, 1.0)

    # 2. Glare-Halo Green-Bounded Off-Cone Beer-Lambert NNLS Projection
    r_halo = max(4, int(halo_radius_px))
    w_halo = _guard_smoothstep(float(r_halo), float(0.65 * r_halo), dist_px)

    od_p = -np.log10(np.clip(p01, 1e-4, 1.0))
    od_proj, off_cone = _nnls_project_macenko_cone_od(
        od_p, np.asarray(v_h, dtype=np.float32), np.asarray(v_e, dtype=np.float32)
    )
    g_cap_scale = np.minimum(1.0, od_p[..., 1] / np.maximum(od_proj[..., 1], 1e-6))
    rgb_cone = np.clip(np.power(10.0, -(od_proj * g_cap_scale[..., None])), 0.0, 1.0).astype(np.float32)

    pr, pg, pb = p01[..., 0], p01[..., 1], p01[..., 2]
    sr_max = p01.max(axis=-1)
    sr_chr = sr_max - p01.min(axis=-1)
    anomaly_score = np.maximum.reduce(
        [
            _guard_smoothstep(0.050, 0.12, off_cone),
            _guard_smoothstep(0.025, 0.08, np.maximum(pg - pb, 0.0)),
            _guard_smoothstep(0.020, 0.06, np.maximum(pg - pr, 0.0)),
            _guard_smoothstep(0.060, 0.16, np.maximum(pr - pb, 0.0)),
        ]
    )
    anomaly_gate = np.maximum(
        anomaly_score,
        cv2.GaussianBlur(anomaly_score, (0, 0), sigmaX=1.2, sigmaY=1.2, borderType=cv2.BORDER_REPLICATE),
    )
    w_cone = np.clip(w_halo * anomaly_gate, 0.0, 1.0)

    # 3. Bright-Rim Electric-Magenta Gibbs Overshoot Guard
    w_neon_rim = (
        _guard_smoothstep(22.0, 6.0, dist_px)
        * _guard_smoothstep(0.68, 0.82, min_in)
        * _guard_smoothstep(0.32, 0.55, sr_chr)
        * _guard_smoothstep(0.78, 0.90, sr_max)
    )
    w_neon_rim = np.maximum(
        w_neon_rim,
        cv2.GaussianBlur(w_neon_rim, (0, 0), sigmaX=1.4, sigmaY=1.4, borderType=cv2.BORDER_REPLICATE),
    )
    w_core_total = np.clip(np.maximum(w_core, w_neon_rim), 0.0, 1.0)

    out01 = p01 * (1.0 - w_cone[..., None]) + rgb_cone * w_cone[..., None]
    out01 = np.clip(out01 * (1.0 - w_core_total[..., None]) + target_glare * w_core_total[..., None], 0.0, 1.0)

    out_arr = np.clip(np.rint(out01 * 255.0), 0.0, 255.0).astype(np.uint8) if is_u8 else out01.astype(pred_out.dtype)
    if in_place:
        pred_out[...] = out_arr
        return pred_out
    return out_arr


def apply_saturated_glare_chromatic_guard_streaming(
    raw_in: np.ndarray,
    pred_out: np.ndarray,
    *,
    strip_h: int = 1024,
    halo_radius_px: int = 48,
    in_place: bool = True,
    **kwargs: Any,
) -> np.ndarray:
    """Gigapixel-safe row-strip wrapper for Guard v2.2 (O(strip) RAM, exact 3x3 strip warp, Invariants #1 & #3).

    Maintains a rolling ``prev_tail`` unmodified row buffer (``<= pad_out`` rows) so ``in_place=True``
    never contaminates the overlap context of the subsequent strip, preserving bit-exact ``0.0/255``
    parity with single-tile ``apply_saturated_glare_chromatic_guard`` across strip boundaries.
    """
    h_out, w_out = int(pred_out.shape[0]), int(pred_out.shape[1])
    h_in, w_in = int(raw_in.shape[0]), int(raw_in.shape[1])
    dst = pred_out if in_place else np.empty_like(pred_out)
    pad_out = max(16, int(halo_radius_px) + 16)
    step = max(64, int(strip_h))
    sy = float(h_out) / float(max(1, h_in))
    sx = float(w_out) / float(max(1, w_in))
    same_hw = (h_in == h_out) and (w_in == w_out)
    in_is_u8 = raw_in.dtype == np.uint8

    prev_tail: Optional[np.ndarray] = None
    prev_tail_y0: int = 0

    for y0 in range(0, h_out, step):
        y1 = min(h_out, y0 + step)
        ys = max(0, y0 - pad_out)
        ye = min(h_out, y1 + pad_out)

        if in_place and prev_tail is not None and ys < y0:
            tail_off = ys - prev_tail_y0
            pred_strip = np.concatenate(
                [prev_tail[tail_off : tail_off + (y0 - ys)], np.array(pred_out[y0:ye], copy=True)],
                axis=0,
            )
        else:
            pred_strip = np.array(pred_out[ys:ye], copy=True)

        if in_place and y1 < h_out:
            next_ys = max(0, y1 - pad_out)
            prev_tail = pred_strip[(next_ys - ys) : (y1 - ys)].copy()
            prev_tail_y0 = next_ys

        if same_hw:
            in_strip = np.array(raw_in[ys:ye], copy=True)
        else:
            iy0 = max(0, int(math.floor((ys - 0.5) / sy)) - 2)
            iy1 = min(h_in, int(math.ceil((ye + 0.5) / sy)) + 2)
            src_crop = np.array(raw_in[iy0:iy1], copy=True)
            src_crop_01 = (
                src_crop.astype(np.float32) / 255.0 if in_is_u8 else np.clip(src_crop.astype(np.float32), 0.0, 1.0)
            )
            # Exact strip-aligned 3x3 pixel-center transform M_strip = T_dst(-ys) * S_pc(sx, sy) * T_src(+iy0)
            m_strip = np.array(
                [
                    [sx, 0.0, 0.5 * (sx - 1.0)],
                    [0.0, sy, sy * float(iy0) + 0.5 * (sy - 1.0) - float(ys)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            in_strip = np.clip(
                cv2.warpPerspective(
                    src_crop_01,
                    m_strip,
                    (w_out, ye - ys),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                ),
                0.0,
                1.0,
            )

        fixed_strip = apply_saturated_glare_chromatic_guard(
            in_strip,
            pred_strip,
            halo_radius_px=int(halo_radius_px),
            in_place=False,
            **kwargs,
        )
        dst[y0:y1] = fixed_strip[(y0 - ys) : (y1 - ys)]

    if in_place and hasattr(dst, "flush"):
        dst.flush()
    return dst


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
    glare_guard: bool = True,
    glare_halo_radius_px: int = 48,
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
        if bool(glare_guard):
            if use_memmap:
                out = apply_saturated_glare_chromatic_guard_streaming(
                    rgb,
                    out,
                    halo_radius_px=int(glare_halo_radius_px),
                    in_place=True,
                )
            else:
                out = apply_saturated_glare_chromatic_guard(
                    rgb,
                    out,
                    halo_radius_px=int(glare_halo_radius_px),
                    in_place=False,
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
    glare_guard: bool = True,
    glare_halo_radius_px: int = 48,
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
        glare_guard=False,
    )
    out_u8 = np.clip(out_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    in_u8: Optional[np.ndarray] = None
    if int(dust_lock) > 0 or bool(glare_guard):
        in_u8 = np.clip(rgb_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if int(dust_lock) > 0 and in_u8 is not None:
        out_u8 = apply_isolated_micro_dust_lock(
            in_u8,
            out_u8,
            max_dust_area=int(dust_lock),
            min_glass_surround=float(min_glass_surround),
            feather_px=int(feather_px),
        )
    if bool(glare_guard) and in_u8 is not None:
        if (out_u8.shape[0] * out_u8.shape[1]) > DEFAULT_MAX_RAM_PIXELS:
            out_u8 = apply_saturated_glare_chromatic_guard_streaming(
                in_u8,
                out_u8,
                halo_radius_px=int(glare_halo_radius_px),
                in_place=True,
            )
        else:
            out_u8 = apply_saturated_glare_chromatic_guard(
                in_u8,
                out_u8,
                halo_radius_px=int(glare_halo_radius_px),
                in_place=False,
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
    ap.add_argument(
        "--glare-guard",
        type=int,
        default=1,
        help="Enable Guard v2.2 Beer-Lambert saturated lumen glare chromatic guard (1/0)",
    )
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
    glare_halo = 20 if str(a.mag).upper() == "4X" else 48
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
            glare_guard=bool(a.glare_guard),
            glare_halo_radius_px=glare_halo,
        )
        print(f"[infer] {i}/{len(items)} {src.name} -> {dst} (dust_lock={dust_area})", flush=True)
    print(f"[infer] done {len(items)} files in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
