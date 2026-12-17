"""Slot A (`@trainer-1`) zero-leakage dataloader, 7-gate clinical audit & VAL evaluation suite.

Enforces CTU_P engineering & clinical evaluation invariants (`INTERFACE.md` §2, `METHOD_SELECTION.md` §4):
1. Hard `TEST` split seal (`#181/#182`): `build_slot_a_dataloaders` raises `PermissionError` immediately
   whenever `split == "test"` without `coordinator_test_unlock=True`, and `evaluate_slot_a_val` locks
   `split="val"` unconditionally.
2. Zero top-level coupling to `models.py` or `losses.py` so `data_eval.py` works with any `nn.Module`
   or callable compatible with `tools.vs_bench.infer`.
3. `3x3` homogeneous `cv2.warpPerspective` (`AGENTS.md` Invariant 1) for both serial-section
   `misaligned_paired` pre-alignment and `2688x1512` (`1 / 0.7000 = 1.4286x`) physical pixel-pitch
   training crop normalization, while measuring clarity `Var(Laplacian)` strictly on `1:1` native
   sensor pixels (`AGENTS.md` Invariant 2).
4. Absolute H&E stain fidelity (`AGENTS.md` Invariant 4): `0%` ColorJitter on `he`; mild smooth `±6%`
   illumination field applied exclusively to `unstained` during training.
5. Zero writes to `/tmp`, `~/`, or `~/.cache` (`#29`), using pure OpenCV + Pillow PNG panel rendering
   (zero `matplotlib` font-cache side effects) and `contained_path` workspace/run-dir validation.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

try:
    cv2.setNumThreads(0)
except Exception:
    pass
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tools.vs_bench import (
    DEFAULT_MANIFEST_PATH,
    SLIDE_WHITE_01,
    WORKSPACE_ROOT,
    PathologyFeatureExtractor,
    PatientSplitManifest,
    SlideRecord,
    VirtualStainEvaluator,
    VirtualStainingDataset,
    align_misaligned_pair_3x3,
    build_patient_split_from_roots,
    compute_adaptive_tissue_glass_masks,
    compute_edge_corr_with_input,
    compute_frechet_distance,
    compute_he_stain_and_glass_diagnostics,
    compute_histofid_floor_ratio,
    compute_kid_polynomial_mmd,
    compute_cmmd_rbf,
    compute_ms_ssim,
    compute_perceptual_lpips_and_dists,
    compute_psnr,
    compute_ssim_and_scm,
    compute_tile_starts,
    contained_path,
    deconvolve_he_beer_lambert,
    discover_deduplicated_slides,
    estimate_macenko_stain_vectors,
    infer,
    load_native_rgb_01,
    load_patient_split_manifest,
    sample_native_tissue_patch,
    to_rgb_01_bchw,
    wasserstein_1d,
    white_balance_he_and_chromatic_mask,
)

# Empirical CTUMP LED MKTV8 Beer-Lambert stain constants (METHOD_SELECTION.md Table 0.1)
# Defined locally so data_eval.py has zero top-level import dependency on models.py.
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

_PITCH_2688_SHAPES = {(1512, 2688), (2688, 1512)}
_PITCH_2688_RATIO = 0.7000  # 2688 / 3840 == 1512 / 2160 == 0.7000 -> scale 1 / 0.7 = 1.4285714x
_GOLDEN_CONJ = 0.6180339887498949

_LAPLACIAN_3X3 = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
).view(1, 1, 3, 3)

__all__ = [
    "SlotADataConfig",
    "build_slot_a_dataloaders",
    "compute_tiled_seam_metrics",
    "evaluate_7_clinical_gates",
    "evaluate_slot_a_val",
    "render_compact_val_panel",
]


@dataclass
class SlotADataConfig:
    """Configuration for Slot A patient-isolated training and validation data pipelines."""

    data_roots: Union[str, Path, Sequence[Union[str, Path]]] = ()
    manifest_path: Optional[Union[str, Path]] = DEFAULT_MANIFEST_PATH
    magnification: str = "10X"
    patch_size: int = 512
    batch_size: int = 32
    num_workers: int = 0
    unpaired_ratio: float = 0.6
    normalize_2688_pitch: bool = True
    min_gt_lap_var_255: float = 25.0
    seed: int = 2026
    min_tissue_frac: float = 0.50
    num_candidates: int = 16
    prealign_3x3: bool = True
    illumination_jitter_pct: float = 0.06
    max_samples_per_mag: int = 0
    pin_memory: bool = True


def _normalize_roots(data_roots: Union[str, Path, Sequence[Union[str, Path]]]) -> List[Path]:
    if isinstance(data_roots, (str, Path)):
        roots = [Path(data_roots)]
    else:
        roots = [Path(p) for p in data_roots]
    if not roots:
        raise ValueError("SlotADataConfig.data_roots must contain at least one directory path")
    return roots


def _safe_output_path(candidate: Union[str, Path]) -> Path:
    """Enforce AGENTS.md §4.1 path containment and Rule #29 (zero /tmp or ~/.cache writes)."""
    cand_path = Path(candidate)
    if not cand_path.is_absolute():
        cand_path = WORKSPACE_ROOT / cand_path
    real_str = os.path.realpath(str(cand_path))

    home_cache = os.path.realpath(os.path.expanduser("~/.cache"))
    forbidden_prefixes = ("/tmp/", "/var/tmp/", home_cache + "/")
    if real_str in ("/tmp", "/var/tmp", home_cache) or real_str.startswith(forbidden_prefixes):
        raise ValueError(f"Disk Rule #29 violation: writing to {candidate} (/tmp or ~/.cache) is forbidden")

    allowed_roots: List[Path] = [WORKSPACE_ROOT]
    for env_key in ("CTUP_SHARED_RUN_DIR", "CTUP_RUN_DRIVE_DIR", "CTUP_WORK_DIR"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            allowed_roots.append(Path(env_val))
    if Path("/content").is_dir():
        allowed_roots.append(Path("/content"))

    for root in allowed_roots:
        root_real = os.path.realpath(str(root))
        try:
            if os.path.commonpath([root_real, real_str]) == root_real:
                return contained_path(root, cand_path)
        except ValueError:
            continue

    # Triggers canonical AGENTS.md containment error message against WORKSPACE_ROOT
    return contained_path(WORKSPACE_ROOT, cand_path)


def _resolve_manifest_for_roots(
    roots: Sequence[Path],
    manifest_path: Optional[Union[str, Path]],
    seed: int = 2026,
) -> PatientSplitManifest:
    """Resolve patient split manifest, gracefully building one when synthetic test roots are passed."""
    if isinstance(manifest_path, PatientSplitManifest):
        return manifest_path

    explicit_manifest = manifest_path is not None and Path(manifest_path) != DEFAULT_MANIFEST_PATH
    if explicit_manifest and Path(manifest_path).is_file():
        return load_patient_split_manifest(manifest_path, allowed_root=None)

    if manifest_path is not None and Path(manifest_path).is_file():
        cand_manifest = load_patient_split_manifest(manifest_path, allowed_root=None)
        records, _ = discover_deduplicated_slides(
            roots, known_hashes=cand_manifest.all_known_hashes or None
        )
        if any(r.patient_hash in cand_manifest.all_known_hashes for r in records):
            return cand_manifest

    return build_patient_split_from_roots(roots, seed=seed)


@torch.no_grad()
def _compute_native_patch_lap_var_255(rgb_m11: torch.Tensor, is_he: bool = True) -> float:
    """Measure strictly 1:1 native sensor Laplacian variance on a `(3, H, W)` `[-1, 1]` patch (~0.3ms)."""
    x_01 = (rgb_m11.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0).unsqueeze(0)
    lum = 0.299 * x_01[:, 0:1] + 0.587 * x_01[:, 1:2] + 0.114 * x_01[:, 2:3]
    chroma = x_01.amax(dim=1, keepdim=True) - x_01.amin(dim=1, keepdim=True)
    if is_he:
        mask = (chroma > 0.045) | (lum < 0.84)
    else:
        lum_s = lum[:, :, ::4, ::4].reshape(-1)
        q88 = float(torch.quantile(lum_s, 0.88).item()) if lum_s.numel() >= 8 else 0.72
        mask = (lum < (q88 - 0.035)) | (chroma > 0.045)
    lap = F.conv2d(F.pad(lum, (1, 1, 1, 1), mode="reflect"), _LAPLACIAN_3X3.to(x_01.device))
    if x_01.shape[-2] > 4 and x_01.shape[-1] > 4:
        mask = mask.clone()
        mask[:, :, 0, :] = False
        mask[:, :, -1, :] = False
        mask[:, :, :, 0, ] = False
        mask[:, :, :, -1] = False
    if int(mask.sum().item()) < 16:
        mask = torch.ones_like(mask)
    return float(lap[mask].var(unbiased=False).item() * (255.0 * 255.0))


def _warp_2688_crop_to_target_pitch_3x3(patch_m11: torch.Tensor, target_size: int) -> torch.Tensor:
    """Normalize a `2688x1512` patch to `3840x2160` physical pitch (`1 / 0.7 = 1.4286x`) via `3x3` `warpPerspective`.

    Takes the central `round(target_size * 0.7)` native sub-window of `patch_m11` and warps it onto
    `(target_size, target_size)` using a strict `3x3` homogeneous matrix (`AGENTS.md` Invariant 1).
    """
    _, h, w = patch_m11.shape
    if h != target_size or w != target_size or target_size < 16:
        return patch_m11

    sub_side = max(8, min(target_size, int(round(float(target_size) * _PITCH_2688_RATIO))))
    y0 = (target_size - sub_side) // 2
    x0 = (target_size - sub_side) // 2
    scale = float(target_size) / float(sub_side)  # ~1.4285714x (1 / 0.7)

    # 3x3 homogeneous transformation mapping source coordinates (x, y) -> ((x - x0)*scale, (y - y0)*scale)
    H_3x3 = np.array(
        [
            [scale, 0.0, -float(x0) * scale],
            [0.0, scale, -float(y0) * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    hwc_01 = np.ascontiguousarray(
        ((patch_m11.detach().cpu().float() * 0.5 + 0.5).clamp(0.0, 1.0).permute(1, 2, 0).numpy()),
        dtype=np.float32,
    )
    glass_rgb = tuple(float(v) for v in np.percentile(hwc_01.reshape(-1, 3), 95, axis=0))
    warped_01 = cv2.warpPerspective(
        hwc_01,
        H_3x3,
        (target_size, target_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=glass_rgb,
    )
    warped_01 = np.clip(warped_01.astype(np.float32), 0.0, 1.0)
    return torch.from_numpy(np.ascontiguousarray(warped_01.transpose(2, 0, 1))) * 2.0 - 1.0


def _warp_crop_to_070_pitch_3x3(patch_m11: torch.Tensor, target_size: int) -> torch.Tensor:
    """Anti-aliased `3x3` `cv2.warpPerspective` downsample (`0.70x` Dual-Pitch for `4X`, `ROUND2_PLAN.md` §1.2.2)."""
    _, h, w = patch_m11.shape
    if target_size < 16 or (h == target_size and w == target_size):
        return patch_m11
    sx = float(target_size) / float(max(1, w))
    sy = float(target_size) / float(max(1, h))
    H_3x3 = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    hwc_01 = np.ascontiguousarray(
        ((patch_m11.detach().cpu().float() * 0.5 + 0.5).clamp(0.0, 1.0).permute(1, 2, 0).numpy()),
        dtype=np.float32,
    )
    hwc_blur = cv2.GaussianBlur(hwc_01, (0, 0), sigmaX=0.65, sigmaY=0.65)
    glass_rgb = tuple(float(v) for v in np.percentile(hwc_01.reshape(-1, 3), 95, axis=0))
    warped_01 = cv2.warpPerspective(
        hwc_blur,
        H_3x3,
        (target_size, target_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=glass_rgb,
    )
    warped_01 = np.clip(warped_01.astype(np.float32), 0.0, 1.0)
    return torch.from_numpy(np.ascontiguousarray(warped_01.transpose(2, 0, 1))) * 2.0 - 1.0


def _apply_smooth_unstained_illumination_field(
    unstained_m11: torch.Tensor,
    max_pct: float,
    rng: random.Random,
) -> torch.Tensor:
    """Apply smooth low-frequency `±max_pct` brightfield condenser illumination variation to `unstained` ONLY."""
    if max_pct <= 0.0:
        return unstained_m11
    _, h, w = unstained_m11.shape
    coarse = torch.tensor(
        [[1.0 + rng.uniform(-max_pct, max_pct) for _ in range(4)] for _ in range(4)],
        dtype=torch.float32,
    ).view(1, 1, 4, 4)
    field = F.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=False).squeeze(0)
    field = field.clamp(1.0 - max_pct, 1.0 + max_pct)
    x_01 = (unstained_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    x_aug_01 = (x_01 * field).clamp(0.0, 1.0)
    return x_aug_01 * 2.0 - 1.0


_MAX_RAM_SLIDE_CACHE = 512
_MAX_RAM_PAIR_CACHE = 256
_MAX_RAM_10X_4X_CACHE = 256
_RAM_SLIDE_CACHE: "OrderedDict[Tuple[str, bool, int, int], Dict[str, Any]]" = OrderedDict()
_RAM_PAIR_CACHE: "OrderedDict[Tuple[str, str, int, int, bool], Dict[str, Any]]" = OrderedDict()
_RAM_10X_TO_4X_CACHE: "OrderedDict[Tuple[str, bool, int, int], Dict[str, Any]]" = OrderedDict()


def _d4_augment_m11(patch: torch.Tensor, k_rot: int, flip_h: bool, flip_v: bool) -> torch.Tensor:
    out = patch
    if k_rot % 4 != 0:
        out = torch.rot90(out, k=int(k_rot % 4), dims=(1, 2))
    if flip_h:
        out = torch.flip(out, dims=(2,))
    if flip_v:
        out = torch.flip(out, dims=(1,))
    return out


def _compute_fast_tissue_anchors_u8(
    rgb_u8: np.ndarray,
    is_he: bool,
    patch_size: int,
    min_tissue_frac: float,
) -> List[Tuple[int, int, float]]:
    """Precompute valid `(y0, x0, tissue_frac)` patch anchors in ~2ms via 1/8 coarse mask pooling."""
    h, w, _ = rgb_u8.shape
    if h < patch_size or w < patch_size or patch_size <= 0:
        return [(0, 0, 1.0)]
    ds = 8 if min(h, w) >= 256 else 1
    sh, sw = max(8, h // ds), max(8, w // ds)
    small_01 = cv2.resize(rgb_u8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    t_small = torch.from_numpy(np.ascontiguousarray(small_01.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        if is_he:
            _, mt_s, _ = white_balance_he_and_chromatic_mask(t_small)
        else:
            _, mt_s = compute_adaptive_tissue_glass_masks(t_small)
        win = max(1, min(sh, sw, int(round(float(patch_size) / float(ds)))))
        st = max(1, win // 4)
        pooled = F.avg_pool2d(mt_s.float(), kernel_size=win, stride=st).squeeze(0).squeeze(0)

    if pooled.numel() == 0:
        return [(max(0, (h - patch_size) // 2), max(0, (w - patch_size) // 2), 0.5)]

    gh, gw = int(pooled.shape[0]), int(pooled.shape[1])
    valid: List[Tuple[int, int, float]] = []
    best_yx = (max(0, (h - patch_size) // 2), max(0, (w - patch_size) // 2), 0.0)
    p_np = pooled.cpu().numpy()
    for gy in range(gh):
        y0 = min(h - patch_size, gy * st * ds)
        for gx in range(gw):
            x0 = min(w - patch_size, gx * st * ds)
            frac = float(p_np[gy, gx])
            if frac > best_yx[2]:
                best_yx = (y0, x0, frac)
            if frac >= min_tissue_frac:
                valid.append((y0, x0, frac))
    return valid if valid else [best_yx]


def _get_ram_cached_slide(
    path: Union[str, Path],
    is_he: bool,
    patch_size: int,
    min_tissue_frac: float,
) -> Dict[str, Any]:
    key = (str(path), bool(is_he), int(patch_size), int(round(min_tissue_frac * 1000)))
    hit = _RAM_SLIDE_CACHE.get(key)
    if hit is not None:
        _RAM_SLIDE_CACHE.move_to_end(key)
        return hit

    p_obj = Path(path)
    u8: Optional[np.ndarray] = None
    if p_obj.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        bgr = cv2.imread(str(p_obj), cv2.IMREAD_COLOR)
        if bgr is not None and bgr.dtype == np.uint8:
            u8 = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if u8 is None:
        rgb_01 = load_native_rgb_01(p_obj)
        u8 = np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)

    h, w, _ = u8.shape
    anchors = _compute_fast_tissue_anchors_u8(u8, is_he=is_he, patch_size=patch_size, min_tissue_frac=min_tissue_frac)
    entry = {"u8": u8, "hw": (int(h), int(w)), "anchors": anchors}
    _RAM_SLIDE_CACHE[key] = entry
    while len(_RAM_SLIDE_CACHE) > _MAX_RAM_SLIDE_CACHE:
        _RAM_SLIDE_CACHE.popitem(last=False)
    return entry


def _downsample_10x_u8_to_4x_3x3(u8_in: np.ndarray, min_side: int) -> np.ndarray:
    """Intra-cohort `10X -> 4X` Airy-PSF (`sigma=1.15`) + `0.40x` `3x3` downsample (`ROUND2_PLAN.md` §1.2.3 & `#255`)."""
    h, w, _ = u8_in.shape
    u8_src = u8_in
    # #255 verifier note (2): normalize 2688x1512 10X frames (e.g. 88100ba34db7) to 3840x2160 BEFORE Airy-PSF & 0.40x
    if (h, w) in _PITCH_2688_SHAPES:
        tgt_h, tgt_w = (2160, 3840) if w >= h else (3840, 2160)
        H_norm = np.array([[float(tgt_w) / float(w), 0.0, 0.0], [0.0, float(tgt_h) / float(h), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        glass_b = tuple(int(v) for v in np.percentile(u8_src[::8, ::8].reshape(-1, 3), 95, axis=0))
        u8_src = cv2.warpPerspective(
            u8_src,
            H_norm,
            (tgt_w, tgt_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=glass_b,
        )
        h, w, _ = u8_src.shape

    blurred = cv2.GaussianBlur(u8_src, (0, 0), sigmaX=1.15, sigmaY=1.15)
    out_h = max(16, int(round(float(h) * 0.40)))
    out_w = max(16, int(round(float(w) * 0.40)))
    H_4x = np.array([[float(out_w) / float(w), 0.0, 0.0], [0.0, float(out_h) / float(h), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    glass_b2 = tuple(int(v) for v in np.percentile(u8_src[::8, ::8].reshape(-1, 3), 95, axis=0))
    down = cv2.warpPerspective(
        blurred,
        H_4x,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=glass_b2,
    )
    if down.shape[0] < min_side or down.shape[1] < min_side:
        pad_h = max(0, min_side - down.shape[0])
        pad_w = max(0, min_side - down.shape[1])
        down = cv2.copyMakeBorder(down, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    return np.ascontiguousarray(down)


def _get_ram_cached_10x_to_4x_slide(
    path: Union[str, Path],
    is_he: bool,
    patch_size: int,
    min_tissue_frac: float,
) -> Dict[str, Any]:
    key = (str(path), bool(is_he), int(patch_size), int(round(min_tissue_frac * 1000)))
    hit = _RAM_10X_TO_4X_CACHE.get(key)
    if hit is not None:
        _RAM_10X_TO_4X_CACHE.move_to_end(key)
        return hit

    base_ent = _get_ram_cached_slide(path, is_he=is_he, patch_size=max(32, patch_size // 2), min_tissue_frac=min_tissue_frac)
    down_u8 = _downsample_10x_u8_to_4x_3x3(base_ent["u8"], min_side=max(32, int(round(patch_size / 0.70)) + 4))
    dh, dw, _ = down_u8.shape
    anchors = _compute_fast_tissue_anchors_u8(down_u8, is_he=is_he, patch_size=patch_size, min_tissue_frac=min_tissue_frac)
    entry = {"u8": down_u8, "hw": (int(dh), int(dw)), "anchors": anchors}
    _RAM_10X_TO_4X_CACHE[key] = entry
    while len(_RAM_10X_TO_4X_CACHE) > _MAX_RAM_10X_4X_CACHE:
        _RAM_10X_TO_4X_CACHE.popitem(last=False)
    return entry


def _get_ram_cached_pair(
    tho_path: Union[str, Path],
    he_path: Union[str, Path],
    patch_size: int,
    min_tissue_frac: float,
    prealign_3x3: bool,
) -> Dict[str, Any]:
    key = (str(tho_path), str(he_path), int(patch_size), int(round(min_tissue_frac * 1000)), bool(prealign_3x3))
    hit = _RAM_PAIR_CACHE.get(key)
    if hit is not None:
        _RAM_PAIR_CACHE.move_to_end(key)
        return hit

    tho_entry = _get_ram_cached_slide(tho_path, is_he=False, patch_size=patch_size, min_tissue_frac=min_tissue_frac)
    he_entry = _get_ram_cached_slide(he_path, is_he=True, patch_size=patch_size, min_tissue_frac=min_tissue_frac)
    tho_u8: np.ndarray = tho_entry["u8"]
    he_u8: np.ndarray = he_entry["u8"]
    h, w, _ = tho_u8.shape

    if prealign_3x3:
        # 1/4-pyramid 3x3 ORB+RANSAC homography conjugation (37x faster on 4K frames, strict 3x3 AGENTS.md Inv. 1)
        ds = 4 if max(h, w) >= 2400 else (2 if max(h, w) >= 1400 else 1)
        if ds > 1:
            sh, sw = max(64, h // ds), max(64, w // ds)
            sx = float(sw) / float(w)
            sy = float(sh) / float(h)
            tho_s01 = cv2.resize(tho_u8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            if he_u8.shape[:2] != (h, w):
                glass_u8 = np.percentile(he_u8[::8, ::8].reshape(-1, 3), 95, axis=0).astype(np.uint8)
                canvas = np.broadcast_to(glass_u8, (h, w, 3)).copy()
                ch, cw = min(h, he_u8.shape[0]), min(w, he_u8.shape[1])
                canvas[:ch, :cw] = he_u8[:ch, :cw]
                he_src_u8 = canvas
            else:
                he_src_u8 = he_u8
            he_s01 = cv2.resize(he_src_u8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            _, H_s, pair_iou = align_misaligned_pair_3x3(tho_s01, he_s01)
            S_mat = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            S_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_3x3 = S_inv @ H_s @ S_mat
            glass_border = tuple(int(x) for x in np.percentile(he_src_u8[::8, ::8].reshape(-1, 3), 95, axis=0))
            he_aligned_u8 = cv2.warpPerspective(
                he_src_u8,
                H_3x3,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=glass_border,
            )
        else:
            he_aligned_01, H_3x3, pair_iou = align_misaligned_pair_3x3(
                tho_u8.astype(np.float32) / 255.0,
                he_u8.astype(np.float32) / 255.0,
            )
            he_aligned_u8 = np.clip(np.round(he_aligned_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        H_3x3 = np.eye(3, dtype=np.float64)
        pair_iou = 0.0
        if he_u8.shape[:2] != (h, w):
            glass_u8 = np.percentile(he_u8.reshape(-1, 3), 95, axis=0).astype(np.uint8)
            canvas = np.broadcast_to(glass_u8, (h, w, 3)).copy()
            ch, cw = min(h, he_u8.shape[0]), min(w, he_u8.shape[1])
            canvas[:ch, :cw] = he_u8[:ch, :cw]
            he_aligned_u8 = canvas
        else:
            he_aligned_u8 = he_u8

    he_anchors = _compute_fast_tissue_anchors_u8(
        he_aligned_u8, is_he=True, patch_size=patch_size, min_tissue_frac=min_tissue_frac
    )
    entry = {
        "tho_u8": tho_u8,
        "he_u8": he_aligned_u8,
        "hw": (int(h), int(w)),
        "H_3x3": torch.from_numpy(H_3x3.astype(np.float32)),
        "pair_iou": float(pair_iou),
        "anchors": he_anchors if he_anchors else tho_entry["anchors"],
    }
    _RAM_PAIR_CACHE[key] = entry
    while len(_RAM_PAIR_CACHE) > _MAX_RAM_PAIR_CACHE:
        _RAM_PAIR_CACHE.popitem(last=False)
    return entry


def _crop_u8_to_m11(
    u8: np.ndarray,
    anchors: List[Tuple[int, int, float]],
    patch_size: int,
    rng: random.Random,
    jitter_px: int,
    fixed_yx: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    h, w, _ = u8.shape
    if fixed_yx is not None:
        y0, x0 = fixed_yx
    else:
        ay, ax, _ = anchors[rng.randrange(len(anchors))]
        if jitter_px > 0:
            ay += rng.randint(-jitter_px, jitter_px)
            ax += rng.randint(-jitter_px, jitter_px)
        y0 = max(0, min(h - patch_size, ay))
        x0 = max(0, min(w - patch_size, ax))
    crop_01 = u8[y0 : y0 + patch_size, x0 : x0 + patch_size].astype(np.float32) / 255.0
    t_m11 = torch.from_numpy(np.ascontiguousarray(crop_01.transpose(2, 0, 1))) * 2.0 - 1.0
    return t_m11, (int(y0), int(x0))


class _SlotAMixedDataset(Dataset):
    """Mixed `unpaired` + `misaligned_paired` (`3x3` `warpPerspective`) dataset with Slot A physics guards."""

    def __init__(
        self,
        cfg: SlotADataConfig,
        split: str,
        manifest: PatientSplitManifest,
        unpaired_ds: VirtualStainingDataset,
        misaligned_ds: Optional[VirtualStainingDataset],
        cross_10x_unpaired_ds: Optional[VirtualStainingDataset] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.manifest = manifest
        self.mag = cfg.magnification.upper()
        self.unpaired_ds = unpaired_ds
        self.misaligned_ds = (
            misaligned_ds if (misaligned_ds is not None and len(misaligned_ds) > 0) else None
        )
        self.cross_10x_unpaired_ds = (
            cross_10x_unpaired_ds
            if (split == "train" and self.mag == "4X" and cross_10x_unpaired_ds is not None and len(cross_10x_unpaired_ds) > 0)
            else None
        )
        self.epoch = 1

        raw_ratio = float(max(0.0, min(1.0, cfg.unpaired_ratio)))
        if self.misaligned_ds is None:
            self.effective_unpaired_ratio = 1.0
        elif len(self.unpaired_ds) == 0:
            self.effective_unpaired_ratio = 0.0
        else:
            self.effective_unpaired_ratio = raw_ratio

        # Cache native image dimensions by path so `he` 2688x1512 detection is O(1) after first check
        self._he_hw_cache: Dict[str, Tuple[int, int]] = {}

    @property
    def patient_hashes(self) -> set:
        hashes = set(self.unpaired_ds.patient_hashes)
        if self.misaligned_ds is not None:
            hashes |= set(self.misaligned_ds.patient_hashes)
        return hashes

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.unpaired_ds.set_epoch(self.epoch)
        if self.misaligned_ds is not None:
            self.misaligned_ds.set_epoch(self.epoch)

    def __len__(self) -> int:
        n_u = len(self.unpaired_ds)
        n_m = len(self.misaligned_ds) if self.misaligned_ds is not None else 0
        return max(n_u, n_m)

    def _get_image_hw(self, img_path: str) -> Tuple[int, int]:
        cached = self._he_hw_cache.get(img_path)
        if cached is not None:
            return cached
        try:
            with Image.open(img_path) as im:
                w, h = im.size
                hw = (int(h), int(w))
        except Exception:
            arr = load_native_rgb_01(img_path)
            hw = (int(arr.shape[0]), int(arr.shape[1]))
        self._he_hw_cache[img_path] = hw
        return hw

    def _select_use_unpaired(self, idx: int) -> bool:
        if self.misaligned_ds is None:
            return True
        if len(self.unpaired_ds) == 0:
            return False
        if self.effective_unpaired_ratio >= 1.0:
            return True
        if self.effective_unpaired_ratio <= 0.0:
            return False
        # Low-discrepancy Golden-ratio schedule ensures every batch of size B gets exact unpaired_ratio mix
        phase = ((idx + self.epoch * 131) * _GOLDEN_CONJ) % 1.0
        return phase < self.effective_unpaired_ratio

    def _sample_fast_cached_candidate(
        self,
        src_ds: VirtualStainingDataset,
        use_unpaired: bool,
        cand_idx: int,
        rng: random.Random,
    ) -> Optional[Dict[str, Any]]:
        """Sample a patch pair in ~0.2ms from the bounded `uint8` RAM slide & `3x3` aligned-pair cache."""
        ps = int(self.cfg.patch_size)
        if ps <= 0:
            return None
        tho_rec, paired_he_rec = src_ds.active_items[cand_idx]
        mag = tho_rec.magnification
        is_train = self.split == "train"
        jitter = min(32, max(8, ps // 8)) if is_train else 0
        min_tf = float(self.cfg.min_tissue_frac)

        if use_unpaired:
            tho_ent = _get_ram_cached_slide(tho_rec.path, is_he=False, patch_size=ps, min_tissue_frac=min_tf)
            th, tw = tho_ent["hw"]
            if th < ps or tw < ps:
                return None
            he_pool = src_ds.he_by_mag[mag]
            he_rec = he_pool[cand_idx % len(he_pool)] if not is_train else rng.choice(he_pool)
            he_ent = _get_ram_cached_slide(he_rec.path, is_he=True, patch_size=ps, min_tissue_frac=min_tf)
            hh, hw = he_ent["hw"]
            if hh < ps or hw < ps:
                return None
            self._he_hw_cache[str(he_rec.path)] = (hh, hw)

            tho_p, coords = _crop_u8_to_m11(tho_ent["u8"], tho_ent["anchors"], ps, rng, jitter)
            he_p, _ = _crop_u8_to_m11(he_ent["u8"], he_ent["anchors"], ps, rng, jitter)
            if is_train:
                tho_p = _d4_augment_m11(tho_p, rng.randint(0, 3), rng.random() < 0.5, rng.random() < 0.5)
                he_p = _d4_augment_m11(he_p, rng.randint(0, 3), rng.random() < 0.5, rng.random() < 0.5)

            return {
                "unstained": tho_p,
                "he": he_p,
                "mag": mag,
                "mode": "unpaired",
                "is_paired": False,
                "pair_iou": 0.0,
                "transform_3x3": torch.eye(3, dtype=torch.float32),
                "patient_hash_unstained": tho_rec.patient_hash,
                "patient_hash_he": he_rec.patient_hash,
                "unstained_path": str(tho_rec.path),
                "he_path": str(he_rec.path),
                "native_hw": torch.tensor((th, tw), dtype=torch.int64),
                "crop_yx": torch.tensor(coords, dtype=torch.int64),
            }

        if paired_he_rec is None:
            return None
        pair_ent = _get_ram_cached_pair(
            tho_rec.path,
            paired_he_rec.path,
            patch_size=ps,
            min_tissue_frac=min_tf,
            prealign_3x3=bool(self.cfg.prealign_3x3),
        )
        ph, pw = pair_ent["hw"]
        if ph < ps or pw < ps:
            return None
        self._he_hw_cache[str(paired_he_rec.path)] = (ph, pw)

        tho_p, coords = _crop_u8_to_m11(pair_ent["tho_u8"], pair_ent["anchors"], ps, rng, jitter)
        he_p, _ = _crop_u8_to_m11(pair_ent["he_u8"], pair_ent["anchors"], ps, rng, 0, fixed_yx=coords)
        if is_train:
            kr = rng.randint(0, 3)
            fh = rng.random() < 0.5
            fv = rng.random() < 0.5
            tho_p = _d4_augment_m11(tho_p, kr, fh, fv)
            he_p = _d4_augment_m11(he_p, kr, fh, fv)

        return {
            "unstained": tho_p,
            "he": he_p,
            "mag": mag,
            "mode": src_ds.mode,
            "is_paired": True,
            "pair_iou": pair_ent["pair_iou"],
            "transform_3x3": pair_ent["H_3x3"],
            "patient_hash_unstained": tho_rec.patient_hash,
            "patient_hash_he": paired_he_rec.patient_hash,
            "unstained_path": str(tho_rec.path),
            "he_path": str(paired_he_rec.path),
            "native_hw": torch.tensor((ph, pw), dtype=torch.int64),
            "crop_yx": torch.tensor(coords, dtype=torch.int64),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        use_unpaired = self._select_use_unpaired(idx)
        src_ds = self.unpaired_ds if use_unpaired else self.misaligned_ds
        assert src_ds is not None
        n_src = len(src_ds)

        is_train = self.split == "train"
        rng = random.Random(self.cfg.seed + self.epoch * 100_003 + idx * 7_919)

        min_lap = float(self.cfg.min_gt_lap_var_255) if is_train else 0.0
        max_attempts = 2 if (is_train and min_lap > 0.0) else 1

        # ROUND2_PLAN.md §1.2.2-1.2.3 (VÁ A2-3): on 4X train, 30% Intra-Cohort 10X->4X Airy-PSF + 25% Dual-Pitch 0.70x
        use_10x_to_4x = bool(
            is_train and self.mag == "4X" and self.cross_10x_unpaired_ds is not None and rng.random() < 0.30
        )
        use_070_dual_pitch = bool(is_train and self.mag == "4X" and self.cfg.patch_size > 0 and rng.random() < 0.25)

        best_raw: Optional[Dict[str, Any]] = None
        best_lap_var = -1.0

        if use_10x_to_4x and self.cross_10x_unpaired_ds is not None:
            c_ds = self.cross_10x_unpaired_ds
            ps = int(self.cfg.patch_size)
            crop_ps = int(round(float(ps) / _PITCH_2688_RATIO)) if use_070_dual_pitch else ps
            t_rec, _ = c_ds.active_items[rng.randrange(len(c_ds))]
            h_pool = c_ds.he_by_mag.get("10X", [])
            if h_pool and ps > 0:
                h_rec = rng.choice(h_pool)
                t_ent = _get_ram_cached_10x_to_4x_slide(t_rec.path, is_he=False, patch_size=ps, min_tissue_frac=float(self.cfg.min_tissue_frac))
                h_ent = _get_ram_cached_10x_to_4x_slide(h_rec.path, is_he=True, patch_size=ps, min_tissue_frac=float(self.cfg.min_tissue_frac))
                eff_t_ps = crop_ps if min(t_ent["hw"]) >= crop_ps else ps
                eff_h_ps = crop_ps if min(h_ent["hw"]) >= crop_ps else ps
                tp, coords = _crop_u8_to_m11(t_ent["u8"], t_ent["anchors"], eff_t_ps, rng, min(24, max(4, ps // 8)))
                hp, _ = _crop_u8_to_m11(h_ent["u8"], h_ent["anchors"], eff_h_ps, rng, min(24, max(4, ps // 8)))
                if eff_t_ps != ps:
                    tp = _warp_crop_to_070_pitch_3x3(tp, ps)
                if eff_h_ps != ps:
                    hp = _warp_crop_to_070_pitch_3x3(hp, ps)
                tp = _d4_augment_m11(tp, rng.randint(0, 3), rng.random() < 0.5, rng.random() < 0.5)
                hp = _d4_augment_m11(hp, rng.randint(0, 3), rng.random() < 0.5, rng.random() < 0.5)
                best_lap_var = _compute_native_patch_lap_var_255(hp, is_he=True)
                self._he_hw_cache[str(h_rec.path)] = (2160, 3840)
                best_raw = {
                    "unstained": tp,
                    "he": hp,
                    "mag": "4X",
                    "mode": "unpaired_10x_down_4x",
                    "is_paired": False,
                    "pair_iou": 0.0,
                    "transform_3x3": torch.eye(3, dtype=torch.float32),
                    "patient_hash_unstained": t_rec.patient_hash,
                    "patient_hash_he": h_rec.patient_hash,
                    "unstained_path": str(t_rec.path),
                    "he_path": str(h_rec.path),
                    "native_hw": torch.tensor((2160, 3840), dtype=torch.int64),
                    "crop_yx": torch.tensor(coords, dtype=torch.int64),
                }

        if best_raw is None:
            for attempt in range(max_attempts):
                cand_idx = (idx + attempt * 37) % n_src if attempt > 0 else (idx % n_src)
                cand = self._sample_fast_cached_candidate(src_ds, use_unpaired, cand_idx, rng)
                if cand is None:
                    cand = src_ds[cand_idx]
                # Measure clarity strictly on 1:1 native pixels BEFORE any pitch normalization (AGENTS.md Invariant 2)
                lap_val = _compute_native_patch_lap_var_255(cand["he"], is_he=True)
                if lap_val > best_lap_var:
                    best_lap_var = lap_val
                    best_raw = cand
                if lap_val >= min_lap:
                    break

        assert best_raw is not None
        tho_patch: torch.Tensor = best_raw["unstained"].float()
        he_patch: torch.Tensor = best_raw["he"].float()
        native_hw_t: torch.Tensor = best_raw["native_hw"]
        tho_hw = (int(native_hw_t[0].item()), int(native_hw_t[1].item()))
        he_hw = self._get_image_hw(str(best_raw["he_path"]))

        # Dual-Pitch 0.70x / 1.00x (ROUND2_PLAN.md §1.2.2): 75% at 1.00x (3840x2160 pitch), 25% at 0.70x (2688x1512 pitch)
        pitch_norm_applied = False
        if is_train and self.cfg.normalize_2688_pitch and self.cfg.patch_size > 0 and not use_070_dual_pitch:
            if bool(best_raw["is_paired"]):
                # Synchronized pair: warp both iff the aligned frame canvas is 2688x1512
                if tho_hw in _PITCH_2688_SHAPES:
                    tho_patch = _warp_2688_crop_to_target_pitch_3x3(tho_patch, self.cfg.patch_size)
                    he_patch = _warp_2688_crop_to_target_pitch_3x3(he_patch, self.cfg.patch_size)
                    pitch_norm_applied = True
            else:
                if tho_hw in _PITCH_2688_SHAPES:
                    tho_patch = _warp_2688_crop_to_target_pitch_3x3(tho_patch, self.cfg.patch_size)
                    pitch_norm_applied = True
                if he_hw in _PITCH_2688_SHAPES:
                    he_patch = _warp_2688_crop_to_target_pitch_3x3(he_patch, self.cfg.patch_size)
                    pitch_norm_applied = True

        # Mild smooth ±6% illumination field ONLY on unstained (0% ColorJitter on he — AGENTS.md Invariant 4)
        if is_train and self.cfg.illumination_jitter_pct > 0.0:
            tho_patch = _apply_smooth_unstained_illumination_field(
                tho_patch, max_pct=float(self.cfg.illumination_jitter_pct), rng=rng
            )

        tho_01 = (tho_patch * 0.5 + 0.5).clamp(0.0, 1.0)
        he_01 = (he_patch * 0.5 + 0.5).clamp(0.0, 1.0)
        if is_train and torch.cuda.is_available():
            # Fast ~0.4ms analytical placeholder on CPU; exact GPU-batched masks computed in train_runner in 0.4ms
            lum_t = 0.299 * tho_01[0:1] + 0.587 * tho_01[1:2] + 0.114 * tho_01[2:3]
            q90_t = float(torch.quantile(lum_t[:, ::4, ::4].reshape(-1), 0.90).item())
            m_tissue = torch.sigmoid(((q90_t - 0.035) - lum_t) / 0.025).clamp(0.0, 1.0)
            m_glass = (1.0 - m_tissue).clamp(0.0, 1.0)
            chr_h = he_01.amax(dim=0, keepdim=True) - he_01.amin(dim=0, keepdim=True)
            lum_h = 0.299 * he_01[0:1] + 0.587 * he_01[1:2] + 0.114 * he_01[2:3]
            m_he_tissue = ((chr_h > 0.045) | (lum_h < 0.84)).float()
        else:
            m_glass, m_tissue = compute_adaptive_tissue_glass_masks(tho_01)
            _, m_he_tissue, _ = white_balance_he_and_chromatic_mask(he_01)

        return {
            "unstained": tho_patch,
            "he": he_patch,
            "m_glass": m_glass,
            "m_tissue": m_tissue,
            "m_he_tissue": m_he_tissue,
            "mag": str(best_raw["mag"]),
            "mode": str(best_raw["mode"]),
            "is_paired": bool(best_raw["is_paired"]),
            "pair_iou": torch.tensor(float(best_raw["pair_iou"]), dtype=torch.float32),
            "transform_3x3": best_raw["transform_3x3"].float(),
            "patient_hash_unstained": str(best_raw["patient_hash_unstained"]),
            "patient_hash_he": str(best_raw["patient_hash_he"]),
            "unstained_path": str(best_raw["unstained_path"]),
            "he_path": str(best_raw["he_path"]),
            "unstained_tissue_frac": torch.tensor(float(m_tissue.mean().item()), dtype=torch.float32),
            "he_tissue_frac": torch.tensor(float(m_he_tissue.mean().item()), dtype=torch.float32),
            "he_native_lap_var_255": torch.tensor(float(best_lap_var), dtype=torch.float32),
            "pitch_normalized": bool(pitch_norm_applied),
            "native_hw": native_hw_t,
            "crop_yx": best_raw["crop_yx"],
        }


def _seed_worker(worker_id: int) -> None:
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed + worker_id)


def build_slot_a_dataloaders(
    cfg: SlotADataConfig,
    split: str = "train",
    coordinator_test_unlock: bool = False,
) -> Dict[str, Any]:
    """Build patient-isolated Slot A dataloaders mixing `unpaired` + `3x3` `misaligned_paired` streams.

    HARD SEAL (`#181/#182`): Raises `PermissionError` immediately if `split == "test"` and
    `coordinator_test_unlock` is not explicitly `True`.
    """
    split_norm = str(split).strip().lower()
    if split_norm == "test" and not bool(coordinator_test_unlock):
        raise PermissionError(
            "HARD SEAL (#181/#182): Access to split='test' is strictly prohibited without "
            "explicit coordinator_test_unlock=True."
        )
    if split_norm not in ("train", "val", "test"):
        raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'val'")

    roots = _normalize_roots(cfg.data_roots)
    mag = str(cfg.magnification).strip().upper()
    manifest = _resolve_manifest_for_roots(roots, cfg.manifest_path, seed=cfg.seed)

    unpaired_ds = VirtualStainingDataset(
        data_roots=roots,
        split=split_norm,
        mode="unpaired",
        manifest=manifest,
        magnifications=(mag,),
        patch_size=int(cfg.patch_size),
        min_tissue_frac=float(cfg.min_tissue_frac),
        num_candidates=int(cfg.num_candidates),
        prealign_3x3=bool(cfg.prealign_3x3),
        max_samples_per_mag=int(cfg.max_samples_per_mag),
        augment=(split_norm == "train"),
        default_magnification=mag,
        seed=int(cfg.seed),
    )

    misaligned_ds: Optional[VirtualStainingDataset] = None
    if float(cfg.unpaired_ratio) < 1.0 or split_norm != "train":
        cand_misaligned = VirtualStainingDataset(
            data_roots=roots,
            split=split_norm,
            mode="misaligned_paired",
            manifest=manifest,
            magnifications=(mag,),
            patch_size=int(cfg.patch_size),
            min_tissue_frac=float(cfg.min_tissue_frac),
            num_candidates=int(cfg.num_candidates),
            prealign_3x3=bool(cfg.prealign_3x3),
            max_samples_per_mag=int(cfg.max_samples_per_mag),
            augment=(split_norm == "train"),
            default_magnification=mag,
            seed=int(cfg.seed) + 17,
        )
        if len(cand_misaligned) > 0:
            misaligned_ds = cand_misaligned

    if len(unpaired_ds) == 0 and (misaligned_ds is None or len(misaligned_ds) == 0):
        raise ValueError(
            f"No valid {mag} slides found for split={split_norm!r} under {[str(r) for r in roots]}"
        )

    # Intra-Cohort 10X -> 4X Airy-PSF train-only dataset (ROUND2_PLAN.md §1.2.3 & #255: strictly same 35 train patients, 0% leakage!)
    cross_10x_ds: Optional[VirtualStainingDataset] = None
    if split_norm == "train" and mag == "4X":
        cand_10x_roots: List[Path] = []
        for r in roots:
            if r.name.upper() == "4X" and (r.parent / "10X").is_dir():
                cand_10x_roots.append(r.parent / "10X")
            elif (r / "10X").is_dir():
                cand_10x_roots.append(r / "10X")
        if cand_10x_roots:
            try:
                ds_10x = VirtualStainingDataset(
                    data_roots=tuple(cand_10x_roots),
                    split="train",
                    mode="unpaired",
                    manifest=manifest,
                    magnifications=("10X",),
                    patch_size=max(32, int(cfg.patch_size)),
                    min_tissue_frac=float(cfg.min_tissue_frac),
                    num_candidates=int(cfg.num_candidates),
                    prealign_3x3=False,
                    max_samples_per_mag=int(cfg.max_samples_per_mag),
                    augment=True,
                    default_magnification="10X",
                    seed=int(cfg.seed) + 31,
                )
                if len(ds_10x) > 0 and ds_10x.he_by_mag.get("10X"):
                    cross_10x_ds = ds_10x
            except Exception:
                cross_10x_ds = None

    mixed_ds = _SlotAMixedDataset(
        cfg=cfg,
        split=split_norm,
        manifest=manifest,
        unpaired_ds=unpaired_ds,
        misaligned_ds=misaligned_ds,
        cross_10x_unpaired_ds=cross_10x_ds,
    )

    bsz = max(1, int(cfg.batch_size))
    n_workers = max(0, int(cfg.num_workers)) if split_norm == "train" else 0
    use_pin = bool(cfg.pin_memory and torch.cuda.is_available())
    drop_last = bool(split_norm == "train" and len(mixed_ds) >= bsz)

    gen = torch.Generator()
    gen.manual_seed(int(cfg.seed) + (0 if split_norm == "train" else 10_007))

    loader_kwargs: Dict[str, Any] = {
        "batch_size": min(bsz, len(mixed_ds)),
        "shuffle": (split_norm == "train"),
        "num_workers": n_workers,
        "pin_memory": use_pin,
        "drop_last": drop_last,
        "worker_init_fn": _seed_worker if n_workers > 0 else None,
        "generator": gen,
    }
    if n_workers > 0:
        loader_kwargs["multiprocessing_context"] = "spawn"
        loader_kwargs["persistent_workers"] = True
    mixed_loader = DataLoader(mixed_ds, **loader_kwargs)

    unpaired_only_ds = _SlotAMixedDataset(
        cfg=SlotADataConfig(
            data_roots=roots,
            manifest_path=cfg.manifest_path,
            magnification=mag,
            patch_size=cfg.patch_size,
            batch_size=cfg.batch_size,
            num_workers=0,
            unpaired_ratio=1.0,
            normalize_2688_pitch=cfg.normalize_2688_pitch,
            min_gt_lap_var_255=cfg.min_gt_lap_var_255,
            seed=cfg.seed,
            min_tissue_frac=cfg.min_tissue_frac,
            num_candidates=cfg.num_candidates,
            prealign_3x3=cfg.prealign_3x3,
            illumination_jitter_pct=cfg.illumination_jitter_pct,
        ),
        split=split_norm,
        manifest=manifest,
        unpaired_ds=unpaired_ds,
        misaligned_ds=None,
    )
    unpaired_loader = DataLoader(
        unpaired_only_ds,
        batch_size=min(bsz, max(1, len(unpaired_only_ds))),
        shuffle=(split_norm == "train"),
        num_workers=0,
        drop_last=False,
    )

    misaligned_loader: Optional[DataLoader] = None
    if misaligned_ds is not None and len(misaligned_ds) > 0:
        paired_only_ds = _SlotAMixedDataset(
            cfg=SlotADataConfig(
                data_roots=roots,
                manifest_path=cfg.manifest_path,
                magnification=mag,
                patch_size=cfg.patch_size,
                batch_size=cfg.batch_size,
                num_workers=0,
                unpaired_ratio=0.0,
                normalize_2688_pitch=cfg.normalize_2688_pitch,
                min_gt_lap_var_255=cfg.min_gt_lap_var_255,
                seed=cfg.seed,
                min_tissue_frac=cfg.min_tissue_frac,
                num_candidates=cfg.num_candidates,
                prealign_3x3=cfg.prealign_3x3,
                illumination_jitter_pct=cfg.illumination_jitter_pct,
            ),
            split=split_norm,
            manifest=manifest,
            unpaired_ds=unpaired_ds,
            misaligned_ds=misaligned_ds,
        )
        misaligned_loader = DataLoader(
            paired_only_ds,
            batch_size=min(bsz, len(paired_only_ds)),
            shuffle=(split_norm == "train"),
            num_workers=0,
            drop_last=False,
        )

    return {
        "loader": mixed_loader,
        "dataloader": mixed_loader,
        "dataset": mixed_ds,
        "set_epoch": mixed_ds.set_epoch,
        "unpaired_dataset": unpaired_ds,
        "misaligned_dataset": misaligned_ds,
        "unpaired_loader": unpaired_loader,
        "misaligned_loader": misaligned_loader,
        "manifest": manifest,
        "manifest_sha256": manifest.manifest_sha256,
        "split": split_norm,
        "magnification": mag,
        "patient_hashes": sorted(mixed_ds.patient_hashes),
        "unpaired_ratio": mixed_ds.effective_unpaired_ratio,
    }


def _to_hwc_float01(image: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert any RGB image (`np.ndarray` or `torch.Tensor`) into contiguous `(H, W, 3)` float32 `[0, 1]`."""
    t_bchw = to_rgb_01_bchw(image)
    return np.ascontiguousarray(t_bchw[0].permute(1, 2, 0).cpu().numpy(), dtype=np.float32)


@torch.no_grad()
def compute_tiled_seam_metrics(
    model: nn.Module,
    unstained_01: np.ndarray,
    tile_size: int = 512,
    overlap: int = 128,
    device: Any = "cpu",
) -> Dict[str, float]:
    """Measure Gate G6 seamless Full-FOV tiling consistency (`bigr` and `oce_od_shift`).

    Runs `tools.vs_bench.infer(..., blend_space="od", seed_spatial_noise=True)` on `unstained_01`
    and on a `(tile_size // 4, tile_size // 4)` reflected/shifted grid to compute:
    - `bigr`: Boundary-to-Interior Beer-Lambert OD Gradient Ratio (Lahiani et al. IEEE JBHI 2021).
    - `oce_od_shift`: Shifted-grid Overlap Consistency Error (`Delta OD_shift`).
    """
    x_01 = _to_hwc_float01(unstained_01)
    h, w, _ = x_01.shape

    if h > tile_size or w > tile_size:
        eff_tile = max(32, int(tile_size))
    elif min(h, w) >= 128:
        eff_tile = max(64, (min(h, w) // 2 // 32) * 32)
    else:
        eff_tile = max(32, min(int(tile_size), h, w))
    eff_overlap = min(max(0, int(overlap)), max(0, eff_tile // 2))

    pred_base_01 = _to_hwc_float01(
        infer(
            model,
            x_01,
            tile_size=eff_tile,
            overlap=eff_overlap,
            blend_space="od",
            stabilize_instance_norm=True,
            seed_spatial_noise=True,
            device=device,
        )
    )

    # Shift by 3/8 * tile_size (odd eighth of tile_size) so every unshifted seam (even eighth)
    # lands strictly inside the deep interior (>= tile_size/8 from all shifted seams).
    shift_y = max(8, (3 * eff_tile) // 8)
    shift_x = max(8, (3 * eff_tile) // 8)
    pad_y_after = max(8, (3 * eff_tile) // 8)
    pad_x_after = max(8, (3 * eff_tile) // 8)
    x_shifted_01 = np.pad(
        x_01,
        ((shift_y, pad_y_after), (shift_x, pad_x_after), (0, 0)),
        mode="reflect",
    )
    pred_shifted_full = _to_hwc_float01(
        infer(
            model,
            x_shifted_01,
            tile_size=eff_tile,
            overlap=eff_overlap,
            blend_space="od",
            stabilize_instance_norm=True,
            seed_spatial_noise=True,
            device=device,
        )
    )
    pred_shift_01 = pred_shifted_full[shift_y : shift_y + h, shift_x : shift_x + w]

    i0 = np.asarray(CTUMP_SLIDE_I0, dtype=np.float32).reshape(1, 1, 3)
    od_base = -np.log10(np.clip(pred_base_01, 1e-4, 1.0) / i0)
    od_shift = -np.log10(np.clip(pred_shift_01, 1e-4, 1.0) / i0)

    _, m_tissue_t = compute_adaptive_tissue_glass_masks(
        torch.from_numpy(np.ascontiguousarray(x_01.transpose(2, 0, 1))).unsqueeze(0)
    )
    tmask = m_tissue_t[0, 0].cpu().numpy() > 0.35

    od_diff_map = np.mean(np.abs(od_base - od_shift), axis=2)
    if int(tmask.sum()) >= 64:
        oce_od_shift = float(np.mean(od_diff_map[tmask]))
    else:
        oce_od_shift = float(np.mean(od_diff_map))

    # Compute anatomy-matched BIGR along exact tile boundary coordinates vs shifted-grid interior
    # at the exact same anatomical pixels (eliminating false bias from crypt lumens / nuclei density).
    tile_h = min(eff_tile, h)
    tile_w = min(eff_tile, w)
    y_starts = compute_tile_starts(h, tile_h, min(eff_overlap, max(0, tile_h - 1)))
    x_starts = compute_tile_starts(w, tile_w, min(eff_overlap, max(0, tile_w - 1)))

    y_seams = sorted(
        {y0 for y0 in y_starts if 0 < y0 < h}
        | {y0 + tile_h for y0 in y_starts if 0 < y0 + tile_h < h}
    )
    x_seams = sorted(
        {x0 for x0 in x_starts if 0 < x0 < w}
        | {x0 + tile_w for x0 in x_starts if 0 < x0 + tile_w < w}
    )

    grad_y_base = np.mean(np.abs(od_base[1:, :, :] - od_base[:-1, :, :]), axis=2)
    grad_x_base = np.mean(np.abs(od_base[:, 1:, :] - od_base[:, :-1, :]), axis=2)
    grad_y_shift = np.mean(np.abs(od_shift[1:, :, :] - od_shift[:-1, :, :]), axis=2)
    grad_x_shift = np.mean(np.abs(od_shift[:, 1:, :] - od_shift[:, :-1, :]), axis=2)
    tmask_y = tmask[1:, :] & tmask[:-1, :]
    tmask_x = tmask[:, 1:] & tmask[:, :-1]

    bnd_vals: List[np.ndarray] = []
    int_vals: List[np.ndarray] = []

    if y_seams and h > 2:
        row_idx = np.arange(h - 1)
        min_dist_y = np.min(np.abs(row_idx[:, None] - (np.asarray(y_seams)[None, :] - 1)), axis=1)
        bnd_rows = min_dist_y <= 1
        by_mask = bnd_rows[:, None] & tmask_y
        if int(by_mask.sum()) >= 16:
            bnd_vals.append(grad_y_base[by_mask])
            int_vals.append(grad_y_shift[by_mask])
        elif bool(bnd_rows.any()):
            bnd_vals.append(grad_y_base[bnd_rows, :].ravel())
            int_vals.append(grad_y_shift[bnd_rows, :].ravel())

    if x_seams and w > 2:
        col_idx = np.arange(w - 1)
        min_dist_x = np.min(np.abs(col_idx[None, :] - (np.asarray(x_seams)[:, None] - 1)), axis=0)
        bnd_cols = min_dist_x <= 1
        bx_mask = bnd_cols[None, :] & tmask_x
        if int(bx_mask.sum()) >= 16:
            bnd_vals.append(grad_x_base[bx_mask])
            int_vals.append(grad_x_shift[bx_mask])
        elif bool(bnd_cols.any()):
            bnd_vals.append(grad_x_base[:, bnd_cols].ravel())
            int_vals.append(grad_x_shift[:, bnd_cols].ravel())

    if bnd_vals and int_vals:
        b_all = np.concatenate(bnd_vals)
        i_all = np.concatenate(int_vals)
        eps_grad = 1e-4
        bigr = float((np.mean(b_all) + eps_grad) / (np.mean(i_all) + eps_grad))
    else:
        bigr = 1.0

    return {
        "bigr": round(float(bigr), 4),
        "oce_od_shift": round(float(oce_od_shift), 5),
        "tile_size_used": int(eff_tile),
        "overlap_used": int(eff_overlap),
        "num_seam_lines": int(len(y_seams) + len(x_seams)),
    }


def _extract_mag_bucket(metrics_dict: Dict[str, Any], mag: str) -> Dict[str, Any]:
    """Unpack either a flat metrics dictionary or a `VirtualStainEvaluator.summarize()` structure."""
    mag_key = str(mag).strip().upper()
    merged: Dict[str, Any] = {}
    if isinstance(metrics_dict.get("overall"), dict):
        merged.update(metrics_dict["overall"])
    if isinstance(metrics_dict.get("by_magnification"), dict):
        mag_b = metrics_dict["by_magnification"].get(mag_key)
        if isinstance(mag_b, dict):
            merged.update(mag_b)
    for k, v in metrics_dict.items():
        if k not in ("overall", "by_magnification"):
            merged[k] = v
    return merged


def evaluate_7_clinical_gates(
    metrics_dict: Dict[str, Any],
    mag: str = "10X",
    seam_metrics: Optional[Dict[str, float]] = None,
    morph_aqua_metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Audit all 7 CTU_P-EVAL v1.0 Hard Clinical Gates (`G1–G7`) and compute `j_rank_score`.

    Implements exact veto and target acceptance thresholds from `METHOD_SELECTION.md` §4.3 & `#181`.
    """
    mag_key = str(mag).strip().upper()
    m = _extract_mag_bucket(metrics_dict, mag_key)
    if seam_metrics:
        m.update(seam_metrics)
    if morph_aqua_metrics:
        m.update(morph_aqua_metrics)

    gates: Dict[str, Dict[str, Any]] = {}

    # G1: Anti-Tinting & Glandular Macro-Anatomy (CASE-045, CH-01,02,10)
    edge_corr = float(m.get("edge_corr_with_input", 0.0))
    macro_corr = float(m.get("macro_corr_with_input", 0.85))
    tissue_dice = float(m.get("tissue_mask_dice", 0.95))
    g1_veto_pass = (abs(edge_corr) <= 0.35) and (macro_corr >= 0.65) and (tissue_dice >= 0.82)
    g1_target_pass = (abs(edge_corr) <= 0.25) and (macro_corr >= 0.75) and (tissue_dice >= 0.90)
    gates["G1"] = {
        "name": "anti_tinting_and_macro_anatomy",
        "hard_veto_pass": bool(g1_veto_pass),
        "target_pass": bool(g1_target_pass),
        "metrics": {
            "edge_corr_with_input": round(edge_corr, 4),
            "macro_corr_with_input": round(macro_corr, 4),
            "tissue_mask_dice": round(tissue_dice, 4),
        },
        "reason": "OK" if g1_veto_pass else f"G1 veto: edge={edge_corr:.3f}, macro={macro_corr:.3f}, dice={tissue_dice:.3f}",
    }

    # G2: Anti-Zebra / Turing Stripes 2D-FFT (#39, #183, METHOD_SELECTION.md v1.0 §4.3)
    aniso = float(m.get("spectral_anisotropy_ratio", 1.0))
    if mag_key == "4X":
        g2_veto_limit = 10.0
        g2_target_limit = 7.8
    else:
        g2_veto_limit = 5.0
        g2_target_limit = 3.5
    if "ref_spectral_anisotropy_q95" in m and float(m["ref_spectral_anisotropy_q95"]) > 0.0:
        g2_veto_limit = max(g2_veto_limit, 1.30 * float(m["ref_spectral_anisotropy_q95"]))
    g2_veto_pass = aniso <= g2_veto_limit
    g2_target_pass = aniso <= g2_target_limit
    gates["G2"] = {
        "name": "fft_spectral_isotropy",
        "hard_veto_pass": bool(g2_veto_pass),
        "target_pass": bool(g2_target_pass),
        "metrics": {
            "spectral_anisotropy_ratio": round(aniso, 4),
            "veto_limit": round(g2_veto_limit, 3),
            "target_limit": round(g2_target_limit, 3),
        },
        "reason": "OK" if g2_veto_pass else f"G2 veto ({mag_key}): spectral_anisotropy_ratio={aniso:.3f} > {g2_veto_limit:.2f}",
    }

    # G3: CTUMP Beer-Lambert Biphasic H&E Stain Fidelity (CASE-035,038,044, MPC-14)
    theta_h = float(m.get("ctump_stain_angle_h_deg", m.get("stain_angle_h_deg", 0.0)))
    theta_e = float(m.get("ctump_stain_angle_e_deg", m.get("stain_angle_e_deg", 0.0)))
    bl_res = float(m.get("ctump_beer_lambert_residual", m.get("beer_lambert_residual", 0.0)))
    gray_mud = float(m.get("gray_mud_frac", 0.0))
    biphasic = float(m.get("he_biphasic_sep", 1.6))
    green_dip_pct = float(m.get("green_dip_violation_pct", 0.0))
    g3_veto_pass = (
        (theta_h <= 15.0)
        and (theta_e <= 15.0)
        and (bl_res <= 0.15)
        and (gray_mud <= 0.15)
        and (biphasic >= 0.80)
    )
    g3_target_pass = (
        (theta_h <= 6.0)
        and (theta_e <= 6.0)
        and (bl_res <= 0.08)
        and (gray_mud <= 0.05)
        and (green_dip_pct < 1.0)
        and (biphasic >= 1.50)
    )
    gates["G3"] = {
        "name": "ctump_beer_lambert_stain_fidelity",
        "hard_veto_pass": bool(g3_veto_pass),
        "target_pass": bool(g3_target_pass),
        "metrics": {
            "stain_angle_h_deg": round(theta_h, 2),
            "stain_angle_e_deg": round(theta_e, 2),
            "beer_lambert_residual": round(bl_res, 4),
            "gray_mud_frac": round(gray_mud, 4),
            "he_biphasic_sep": round(biphasic, 4),
            "green_dip_violation_pct": round(green_dip_pct, 4),
        },
        "reason": (
            "OK"
            if g3_veto_pass
            else f"G3 veto: theta=({theta_h:.1f},{theta_e:.1f}), res={bl_res:.3f}, mud={gray_mud:.3f}, sep={biphasic:.3f}"
        ),
    }

    # G4: Clean Slide Glass & Open Crypt Lumens / Debris Retention (CASE-037,045, CH-07)
    glass_clean = float(m.get("glass_cleanliness", 0.965))
    lumen_pct = float(m.get("lumen_white_pct", 5.0))
    ref_lumen_pct = m.get("ref_lumen_white_pct", None)
    debris_ret = float(m.get("intraluminal_debris_retention", 1.0))
    g4_veto_pass = (glass_clean >= 0.90) and (lumen_pct >= 0.5)
    lumen_rel_ok = True
    if ref_lumen_pct is not None and float(ref_lumen_pct) >= 1.0:
        lumen_rel_ok = abs(lumen_pct - float(ref_lumen_pct)) / float(ref_lumen_pct) <= 0.35
    g4_target_pass = (glass_clean >= 0.94) and (lumen_pct >= 0.5) and lumen_rel_ok and (debris_ret >= 0.65)
    gates["G4"] = {
        "name": "clean_glass_and_open_lumens",
        "hard_veto_pass": bool(g4_veto_pass),
        "target_pass": bool(g4_target_pass),
        "metrics": {
            "glass_cleanliness": round(glass_clean, 4),
            "lumen_white_pct": round(lumen_pct, 4),
            "intraluminal_debris_retention": round(debris_ret, 4),
        },
        "reason": "OK" if g4_veto_pass else f"G4 veto: glass={glass_clean:.3f}, lumen_pct={lumen_pct:.2f}%",
    }

    # G5: Two-Sided 1:1 Native Sensor Clarity & Anti-Blur-Hallucination (CASE-039, ART-03, CH-08)
    default_lap = 180.60 if mag_key == "4X" else 65.13
    lap_255 = float(m.get("laplacian_var_255", default_lap))
    blur_halluc = float(m.get("blur_hallucination_ratio", 1.0))
    if mag_key == "4X":
        g5_veto_pass = (55.0 <= lap_255 <= 360.0) and (blur_halluc <= 1.35)
        g5_target_pass = (110.0 <= lap_255 <= 260.0) and (blur_halluc <= 1.25)
    else:
        g5_veto_pass = (30.0 <= lap_255 <= 220.0) and (blur_halluc <= 1.35)
        g5_target_pass = (45.0 <= lap_255 <= 165.0) and (blur_halluc <= 1.25)
    gates["G5"] = {
        "name": "native_1to1_clarity_band",
        "hard_veto_pass": bool(g5_veto_pass),
        "target_pass": bool(g5_target_pass),
        "metrics": {
            "laplacian_var_255": round(lap_255, 2),
            "blur_hallucination_ratio": round(blur_halluc, 4),
        },
        "reason": "OK" if g5_veto_pass else f"G5 veto ({mag_key}): lap_255={lap_255:.1f}, blur_halluc={blur_halluc:.3f}",
    }

    # G6: Seamless Tiled Full-FOV (BIGR & Shifted-Grid OCE, #39, CH-12)
    bigr = float(m.get("bigr", 1.0))
    oce = float(m.get("oce_od_shift", 0.0))
    g6_veto_pass = (bigr <= 1.25) and (oce <= 0.050)
    g6_target_pass = (bigr <= 1.12) and (oce <= 0.025)
    gates["G6"] = {
        "name": "seamless_tiled_fullfov",
        "hard_veto_pass": bool(g6_veto_pass),
        "target_pass": bool(g6_target_pass),
        "metrics": {
            "bigr": round(bigr, 4),
            "oce_od_shift": round(oce, 5),
        },
        "reason": "OK" if g6_veto_pass else f"G6 veto: bigr={bigr:.3f}, oce_od_shift={oce:.4f}",
    }

    # G7: Morphology (10X Nuclear Circularity/Density; 4X Gland Envelope) & AQuA-CTU Drift
    nuc_dens_err = float(m.get("nuclear_density_rel_err", 0.0))
    nuc_circ = float(m.get("nuclear_circularity_median", 0.78))
    if "aqua_reject_pct" in m:
        aqua_reject_pct = float(m["aqua_reject_pct"])
    elif "aqua_reject_rate" in m:
        aqua_reject_pct = float(m["aqua_reject_rate"]) * 100.0
    else:
        aqua_reject_pct = 0.0

    if mag_key == "4X":
        # Rayleigh/Nyquist invariant (§4.1 #2): never count single 2-5px nuclei at 4X
        gland_dice = float(m.get("gland_obj_dice", tissue_dice))
        g7_veto_pass = (gland_dice >= 0.82) and (aqua_reject_pct <= 15.0)
        g7_target_pass = (gland_dice >= 0.90) and (aqua_reject_pct < 5.0)
    else:
        g7_veto_pass = (nuc_dens_err <= 0.50) and (nuc_circ >= 0.55) and (aqua_reject_pct <= 15.0)
        g7_target_pass = (nuc_dens_err <= 0.20) and (0.70 <= nuc_circ <= 0.88) and (aqua_reject_pct < 5.0)
    gates["G7"] = {
        "name": "morphology_and_aqua_roundtrip",
        "hard_veto_pass": bool(g7_veto_pass),
        "target_pass": bool(g7_target_pass),
        "metrics": {
            "nuclear_density_rel_err": round(nuc_dens_err, 4),
            "nuclear_circularity_median": round(nuc_circ, 4),
            "aqua_reject_pct": round(aqua_reject_pct, 3),
        },
        "reason": (
            "OK"
            if g7_veto_pass
            else f"G7 veto: dens_err={nuc_dens_err:.3f}, c_nuc={nuc_circ:.3f}, aqua_rej={aqua_reject_pct:.1f}%"
        ),
    }

    gate_order = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
    failed_veto_gates = [gid for gid in gate_order if not gates[gid]["hard_veto_pass"]]
    failed_target_gates = [gid for gid in gate_order if not gates[gid]["target_pass"]]
    all_hard_veto_pass = len(failed_veto_gates) == 0
    all_target_acceptance_pass = len(failed_target_gates) == 0

    # Lexicographic Composite Ranking Score J_rank (METHOD_SELECTION.md §4.3 L369 — lower is better)
    fallback_hfr = (
        min(10.0, float(m["fid_pathology"]) / 25.0)
        if "fid_pathology" in m
        else 2.5
    )
    hfr_phikon = float(
        m.get(
            "histofid_floor_ratio_phikon_v2",
            m.get("histofid_floor_ratio_pathology", fallback_hfr),
        )
    )
    hfr_midnight = float(
        m.get(
            "histofid_floor_ratio_midnight",
            m.get(
                "histofid_floor_ratio_lunit_dino",
                m.get("histofid_floor_ratio_pathology", hfr_phikon),
            ),
        )
    )
    kid_path = max(0.0, float(m.get("kid_pathology_mean", m.get("kid_mean", 0.05))))
    w1_ch = max(0.0, float(m.get("w1_c_h", 0.0)))
    w1_ce = max(0.0, float(m.get("w1_c_e", 0.0)))
    w1_morph = max(0.0, float(m.get("w1_morph_norm", nuc_dens_err)))
    dists_qp = max(0.0, float(m.get("dists_quasi_paired", m.get("dists_pathology", 0.25))))

    j_rank_raw = (
        0.30 * hfr_phikon
        + 0.30 * hfr_midnight
        + 15.0 * kid_path
        + 2.0 * (w1_ch + w1_ce)
        + 0.20 * w1_morph
        + 0.50 * dists_qp
    )
    # Lexicographic penalty guarantees any 7/7 passing checkpoint strictly outranks any vetoed checkpoint
    veto_penalty = 0.0 if all_hard_veto_pass else (1000.0 * float(len(failed_veto_gates)))
    j_rank_score = j_rank_raw + veto_penalty

    return {
        "magnification": mag_key,
        "gates": gates,
        "all_hard_veto_pass": bool(all_hard_veto_pass),
        "all_target_acceptance_pass": bool(all_target_acceptance_pass),
        "failed_veto_gates": failed_veto_gates,
        "failed_target_gates": failed_target_gates,
        "num_hard_veto_passed": 7 - len(failed_veto_gates),
        "num_target_passed": 7 - len(failed_target_gates),
        "j_rank_raw": round(float(j_rank_raw), 6),
        "j_rank_score": round(float(j_rank_score), 6),
    }


def _to_u8_rgb(img: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    f01 = _to_hwc_float01(img)
    return np.clip(np.round(f01 * 255.0), 0.0, 255.0).astype(np.uint8)


def _fit_letterbox_u8(
    img_u8: np.ndarray,
    cell_size: int,
    roi_box_yx: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Fit full-FOV RGB `uint8` frame into `(cell_size, cell_size, 3)` with optional ROI box overlay."""
    h, w, _ = img_u8.shape
    scale = min(float(cell_size) / float(max(1, h)), float(cell_size) / float(max(1, w)))
    nh = max(1, min(cell_size, int(round(h * scale))))
    nw = max(1, min(cell_size, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST
    resized = cv2.resize(img_u8, (nw, nh), interpolation=interp)

    canvas = np.full((cell_size, cell_size, 3), 246, dtype=np.uint8)
    oy = (cell_size - nh) // 2
    ox = (cell_size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    if roi_box_yx is not None:
        y0, x0, side = roi_box_yx
        bx0 = ox + int(round(x0 * scale))
        by0 = oy + int(round(y0 * scale))
        bx1 = ox + int(round((x0 + side) * scale))
        by1 = oy + int(round((y0 + side) * scale))
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (20, 140, 220), 1)
    return canvas


def _find_best_native_zoom_yx(tho_u8: np.ndarray, zoom_side: int) -> Tuple[int, int, int]:
    """Locate highest-tissue-density `1:1` native crop coordinates `(y0, x0, side)` without resizing."""
    h, w, _ = tho_u8.shape
    side = min(zoom_side, h, w)
    if h <= side and w <= side:
        return 0, 0, side
    t_01 = torch.from_numpy(np.ascontiguousarray(tho_u8.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
    t_m11 = t_01 * 2.0 - 1.0
    _, _, (y0, x0) = sample_native_tissue_patch(
        t_m11,
        patch_size=side,
        is_he=False,
        min_tissue_frac=0.45,
        num_candidates=12,
        rng=random.Random(2026),
    )
    y0 = max(0, min(h - side, int(y0)))
    x0 = max(0, min(w - side, int(x0)))
    return y0, x0, side


def _extract_1to1_zoom_cell(img_u8: np.ndarray, y0: int, x0: int, side: int, cell_size: int) -> np.ndarray:
    """Slice strictly `1:1` native pixels (zero interpolation!) and center-pad if frame < `cell_size`."""
    h, w, _ = img_u8.shape
    ey = min(h, y0 + side)
    ex = min(w, x0 + side)
    crop = img_u8[y0:ey, x0:ex]
    if crop.shape[0] == cell_size and crop.shape[1] == cell_size:
        return crop.copy()
    canvas = np.full((cell_size, cell_size, 3), 247, dtype=np.uint8)
    ch, cw = min(cell_size, crop.shape[0]), min(cell_size, crop.shape[1])
    oy = (cell_size - ch) // 2
    ox = (cell_size - cw) // 2
    canvas[oy : oy + ch, ox : ox + cw] = crop[:ch, :cw]
    return canvas


def render_compact_val_panel(
    triplets: Sequence[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    out_path: Path,
    title: str = "",
) -> Path:
    """Render compact 6-column RGB diagnostic panel PNG with zero `/tmp` or `~/.cache` writes (`#29`).

    Columns per row:
        `[THÔ Full | Virtual H&E Full | 1:1 Native THÔ | 1:1 Native Virtual H&E | Serial Ref H&E Full | 1:1 Native Ref H&E]`
    """
    if not triplets:
        raise ValueError("render_compact_val_panel requires at least one (unstained, virtual_he, ref_he) triplet")

    safe_out = _safe_output_path(out_path)
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    cell = 256
    gap = 4
    n_cols = 6
    n_rows = len(triplets)
    header_h = 46 if title else 26
    panel_w = n_cols * cell + (n_cols + 1) * gap
    panel_h = header_h + n_rows * cell + (n_rows + 1) * gap

    canvas = np.full((panel_h, panel_w, 3), 28, dtype=np.uint8)

    if title:
        cv2.putText(
            canvas,
            str(title)[:135],
            (gap + 4, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )

    col_labels = (
        "1. THO Full-FOV",
        "2. Virtual H&E Full",
        "3. 1:1 Native THO",
        "4. 1:1 Native Virt H&E",
        "5. Serial Ref H&E",
        "6. 1:1 Native Ref H&E",
    )
    label_y = header_h - 7
    for ci, lbl in enumerate(col_labels):
        cx = gap + ci * (cell + gap) + 4
        cv2.putText(
            canvas,
            lbl,
            (cx, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (185, 215, 245),
            1,
            cv2.LINE_AA,
        )

    for ri, (tho_raw, pred_raw, ref_raw) in enumerate(triplets):
        tho_u8 = _to_u8_rgb(tho_raw)
        pred_u8 = _to_u8_rgb(pred_raw)
        y0, x0, side = _find_best_native_zoom_yx(tho_u8, cell)

        c0 = _fit_letterbox_u8(tho_u8, cell, roi_box_yx=(y0, x0, side))
        c1 = _fit_letterbox_u8(pred_u8, cell, roi_box_yx=(y0, x0, side))
        c2 = _extract_1to1_zoom_cell(tho_u8, y0, x0, side, cell)
        c3 = _extract_1to1_zoom_cell(pred_u8, y0, x0, side, cell)

        if ref_raw is not None:
            ref_u8 = _to_u8_rgb(ref_raw)
            ry0, rx0, rside = _find_best_native_zoom_yx(ref_u8, cell)
            c4 = _fit_letterbox_u8(ref_u8, cell, roi_box_yx=(ry0, rx0, rside))
            c5 = _extract_1to1_zoom_cell(ref_u8, ry0, rx0, rside, cell)
        else:
            c4 = np.full((cell, cell, 3), 244, dtype=np.uint8)
            cv2.putText(
                c4,
                "UNPAIRED / NO SERIAL REF",
                (16, cell // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (110, 115, 125),
                1,
                cv2.LINE_AA,
            )
            c5 = c4.copy()

        ry = header_h + gap + ri * (cell + gap)
        for ci, cell_img in enumerate((c0, c1, c2, c3, c4, c5)):
            cx = gap + ci * (cell + gap)
            canvas[ry : ry + cell, cx : cx + cell] = cell_img

    tmp_png = safe_out.with_name(f".{safe_out.name}.tmp")
    Image.fromarray(canvas, mode="RGB").save(tmp_png, format="PNG", optimize=True)
    os.replace(tmp_png, safe_out)
    return safe_out


@torch.no_grad()
def _compute_ctump_slide_physics(
    pred_01_hwc: np.ndarray,
    tho_01_hwc: np.ndarray,
    mag: str,
    device: Any = "cpu",
) -> Dict[str, float]:
    """Compute CTUMP Table 0.1 vector angles, green-dip compliance, debris retention & blur-hallucination."""
    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    ctump_vh = np.asarray(CTUMP_STAIN_VECTORS[mag_key]["v_h"], dtype=np.float64)
    ctump_vh /= np.linalg.norm(ctump_vh)
    ctump_ve = np.asarray(CTUMP_STAIN_VECTORS[mag_key]["v_e"], dtype=np.float64)
    ctump_ve /= np.linalg.norm(ctump_ve)

    dev_obj = torch.device(device)
    p_t = to_rgb_01_bchw(pred_01_hwc).to(dev_obj)
    x_t = to_rgb_01_bchw(tho_01_hwc).to(dev_obj)
    _, mt_in = compute_adaptive_tissue_glass_masks(x_t)
    _, mt_he, _ = white_balance_he_and_chromatic_mask(p_t)
    t_bool = (mt_in > 0.35)
    if int(t_bool.sum().item()) < 32:
        t_bool = torch.ones_like(t_bool)

    c_h, c_e, od_norm, residual = deconvolve_he_beer_lambert(
        p_t,
        v_h=CTUMP_STAIN_VECTORS[mag_key]["v_h"],
        v_e=CTUMP_STAIN_VECTORS[mag_key]["v_e"],
        i0_rgb=CTUMP_SLIDE_I0,
    )
    ctump_res = float(residual[t_bool].mean().item())

    # Green-dip violation: stained pixels where Green > max(Red, Blue) + 0.02
    r_ch, g_ch, b_ch = p_t[:, 0:1], p_t[:, 1:2], p_t[:, 2:3]
    stained_sel = t_bool & (od_norm > 0.12)
    if int(stained_sel.sum().item()) >= 16:
        viol = g_ch[stained_sel] > (torch.maximum(r_ch[stained_sel], b_ch[stained_sel]) + 0.02)
        green_dip_pct = float(viol.float().mean().item()) * 100.0
    else:
        green_dip_pct = 0.0

    # Macenko empirical vectors vs CTUMP Table 0.1 target vectors
    out: Dict[str, float] = {
        "ctump_beer_lambert_residual": round(ctump_res, 4),
        "green_dip_violation_pct": round(green_dip_pct, 4),
    }
    mac = estimate_macenko_stain_vectors(p_t, mt_he)
    if mac is not None:
        p_vh, p_ve = mac
        ang_h = math.degrees(math.acos(np.clip(float(np.dot(p_vh, ctump_vh)), -1.0, 1.0)))
        ang_e = math.degrees(math.acos(np.clip(float(np.dot(p_ve, ctump_ve)), -1.0, 1.0)))
        out["ctump_stain_angle_h_deg"] = round(ang_h, 2)
        out["ctump_stain_angle_e_deg"] = round(ang_e, 2)

    # Intraluminal high-scattering necrotic debris retention (MPC-06 / Gate G4)
    lum_x = 0.299 * x_t[:, 0:1] + 0.587 * x_t[:, 1:2] + 0.114 * x_t[:, 2:3]
    lum_pad = F.pad(lum_x, (2, 2, 2, 2), mode="reflect")
    mu5 = F.avg_pool2d(lum_pad, kernel_size=5, stride=1)
    sd5 = torch.sqrt(torch.clamp(F.avg_pool2d(lum_pad * lum_pad, kernel_size=5, stride=1) - mu5 * mu5, min=0.0) + 1e-8)
    mt_dil = F.max_pool2d(mt_in, kernel_size=9, stride=1, padding=4)
    mt_closed = -F.max_pool2d(-mt_dil, kernel_size=9, stride=1, padding=4)
    debris_mask = (mt_closed > 0.5) & (lum_x > 0.75) & (sd5 > 0.040)
    if int(debris_mask.sum().item()) >= 24:
        out["intraluminal_debris_retention"] = round(
            float((od_norm[debris_mask] > 0.05).float().mean().item()), 4
        )
    else:
        out["intraluminal_debris_retention"] = 1.0

    # Blur hallucination ratio (Gate G5): focus ratio on blurry vs sharp unstained tissue blocks
    lum_p = 0.299 * p_t[:, 0:1] + 0.587 * p_t[:, 1:2] + 0.114 * p_t[:, 2:3]
    lap_k = _LAPLACIAN_3X3.to(p_t.device)
    lap_x = F.conv2d(F.pad(lum_x, (1, 1, 1, 1), mode="reflect"), lap_k).abs()
    lap_p = F.conv2d(F.pad(lum_p, (1, 1, 1, 1), mode="reflect"), lap_k).abs()
    blk = min(32, int(p_t.shape[-2]), int(p_t.shape[-1]))
    if blk >= 16 and p_t.shape[-2] >= 2 * blk and p_t.shape[-1] >= 2 * blk:
        bx = F.avg_pool2d(lap_x, kernel_size=blk, stride=blk).reshape(-1)
        bp = F.avg_pool2d(lap_p, kernel_size=blk, stride=blk).reshape(-1)
        bm = F.avg_pool2d(mt_in, kernel_size=blk, stride=blk).reshape(-1)
        bl = F.avg_pool2d(lum_x, kernel_size=blk, stride=blk).reshape(-1)
        valid_b = (bm > 0.60) & (bl < 0.84)
        if int(valid_b.sum().item()) >= 8:
            bx_v = bx[valid_b]
            bp_v = bp[valid_b]
            q25 = torch.quantile(bx_v, 0.25)
            q50 = torch.quantile(bx_v, 0.50)
            low_f = bp_v[bx_v <= q25]
            sharp_f = bp_v[bx_v >= q50]
            if low_f.numel() >= 2 and sharp_f.numel() >= 2:
                denom_f = float(sharp_f.median().item())
                ratio = 1.0 if denom_f <= 1e-5 else float(low_f.median().item()) / denom_f
                out["blur_hallucination_ratio"] = round(min(3.0, ratio), 4)
            else:
                out["blur_hallucination_ratio"] = 1.0
        else:
            out["blur_hallucination_ratio"] = 1.0
    else:
        out["blur_hallucination_ratio"] = 1.0

    return out


def _extract_deterministic_tissue_crops(
    rgb_01_hwc: np.ndarray,
    is_he: bool,
    crop_size: int = 256,
    max_crops: int = 4,
) -> List[np.ndarray]:
    """Extract up to `max_crops` non-overlapping `1:1` native tissue crops (`m_tissue >= 0.45`, Crop-Eval)."""
    h, w, _ = rgb_01_hwc.shape
    if h <= crop_size or w <= crop_size:
        return [rgb_01_hwc]

    t = to_rgb_01_bchw(rgb_01_hwc)
    mt = white_balance_he_and_chromatic_mask(t)[1] if is_he else compute_adaptive_tissue_glass_masks(t)[1]
    density = F.avg_pool2d(mt, kernel_size=crop_size, stride=crop_size).squeeze(0).squeeze(0)
    if density.numel() == 0:
        return [rgb_01_hwc[:crop_size, :crop_size]]

    gh, gw = int(density.shape[0]), int(density.shape[1])
    flat_scores = density.reshape(-1)
    order = torch.argsort(flat_scores, descending=True).tolist()
    crops: List[np.ndarray] = []
    for idx in order:
        sc = float(flat_scores[idx].item())
        if sc < 0.45 and crops:
            break
        gy, gx = divmod(idx, gw)
        y0 = min(h - crop_size, gy * crop_size)
        x0 = min(w - crop_size, gx * crop_size)
        crops.append(rgb_01_hwc[y0 : y0 + crop_size, x0 : x0 + crop_size])
        if len(crops) >= max_crops:
            break
    return crops if crops else [rgb_01_hwc[:crop_size, :crop_size]]


def _segment_nuclei_stats_10x(rgb_01_hwc: np.ndarray) -> Tuple[float, List[float], List[float]]:
    """Deterministic offline Beer-Lambert Hematoxylin nuclear segmentation for 10X Gate G7 (`0` downloads).

    Returns:
        Tuple `(density_per_100k_tissue_px, areas_px2, circularities)`.
    """
    t = to_rgb_01_bchw(rgb_01_hwc)
    _, mt, _ = white_balance_he_and_chromatic_mask(t)
    c_h, c_e, _, _ = deconvolve_he_beer_lambert(
        t,
        v_h=CTUMP_STAIN_VECTORS["10X"]["v_h"],
        v_e=CTUMP_STAIN_VECTORS["10X"]["v_e"],
        i0_rgb=CTUMP_SLIDE_I0,
    )
    ch_np = c_h[0, 0].cpu().numpy()
    ce_np = c_e[0, 0].cpu().numpy()
    mt_np = mt[0, 0].cpu().numpy() > 0.35
    tissue_px = int(mt_np.sum())
    if tissue_px < 128:
        return 0.0, [], []

    ch_smooth = cv2.GaussianBlur(ch_np, (3, 3), 0.85)
    ch_bg = cv2.GaussianBlur(ch_smooth, (25, 25), 6.0)
    local_prom = ch_smooth - ch_bg
    q_thr = float(np.percentile(ch_smooth[mt_np], 74))
    nuc_bin = (
        mt_np
        & (ch_smooth > max(0.18, q_thr))
        & (local_prom > 0.025)
        & (ch_smooth >= 0.85 * ce_np)
    ).astype(np.uint8) * 255

    nuc_bin = cv2.morphologyEx(nuc_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if int((nuc_bin > 0).sum()) < 12:
        return 0.0, [], []

    # Distance-transform peak splitting so adjacent nuclei in pseudostratified crypts do not merge falsely
    dist = cv2.distanceTransform(nuc_bin, cv2.DIST_L2, 5)
    local_max = cv2.dilate(dist, np.ones((5, 5), np.uint8))
    peaks = ((dist >= 1.6) & (dist >= local_max - 1e-5)).astype(np.uint8)
    n_markers, markers = cv2.connectedComponents(peaks)
    if n_markers > 2:
        ws_img = cv2.cvtColor(nuc_bin, cv2.COLOR_GRAY2BGR)
        markers_ws = np.zeros_like(markers, dtype=np.int32)
        markers_ws[nuc_bin == 0] = 1
        markers_ws[markers > 0] = markers[markers > 0] + 1
        cv2.watershed(ws_img, markers_ws)
        split_mask = ((markers_ws > 1) & (nuc_bin > 0)).astype(np.uint8) * 255
    else:
        split_mask = nuc_bin

    contours, _ = cv2.findContours(split_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas: List[float] = []
    circs: List[float] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 14.0 or area > 480.0:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-4:
            continue
        c_nuc = min(1.0, (4.0 * math.pi * area) / (perim * perim))
        areas.append(area)
        circs.append(c_nuc)

    density_100k = (float(len(areas)) * 100_000.0) / float(max(1, tissue_px))
    return density_100k, areas, circs


@torch.no_grad()
def _compute_aqua_roundtrip_drift(
    pred_01_hwc: np.ndarray,
    tho_01_hwc: np.ndarray,
    mag: str,
    device: Any = "cpu",
) -> Tuple[float, List[float]]:
    """Independent analytical destaining audit `F_audit(pred) -> Envelope(THÔ)` (`AQuA-CTU`, 0 shared weights).

    Compares the predicted Beer-Lambert total dry-mass chromophore envelope (`16x16` pooled) against
    the de-scattered physical optical-density envelope of `THÔ` across `256x256` tissue ROIs.
    """
    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    dev_obj = torch.device(device)
    p_t = to_rgb_01_bchw(pred_01_hwc).to(dev_obj)
    x_t = to_rgb_01_bchw(tho_01_hwc).to(dev_obj)
    _, mt_in = compute_adaptive_tissue_glass_masks(x_t)

    c_h, c_e, _, _ = deconvolve_he_beer_lambert(
        p_t,
        v_h=CTUMP_STAIN_VECTORS[mag_key]["v_h"],
        v_e=CTUMP_STAIN_VECTORS[mag_key]["v_e"],
        i0_rgb=CTUMP_SLIDE_I0,
    )
    dry_pred = (0.60 * c_h + 0.40 * c_e) * mt_in

    lum_x = 0.299 * x_t[:, 0:1] + 0.587 * x_t[:, 1:2] + 0.114 * x_t[:, 2:3]
    q95_x = torch.quantile(lum_x.reshape(-1), 0.95).clamp(min=0.55)
    dry_in = torch.clamp(-torch.log((lum_x / q95_x).clamp(min=0.05, max=1.0)), min=0.0) * mt_in

    _, _, h, w = p_t.shape
    roi = min(256, h, w)
    k_env = min(16, max(4, roi // 8))
    roi_drifts: List[float] = []

    y_starts = compute_tile_starts(h, roi, 0) if h > roi else [0]
    x_starts = compute_tile_starts(w, roi, 0) if w > roi else [0]

    for y0 in y_starts:
        for x0 in x_starts:
            m_roi = mt_in[:, :, y0 : y0 + roi, x0 : x0 + roi]
            if float(m_roi.mean().item()) < 0.25 and (len(y_starts) * len(x_starts) > 1):
                continue
            ep = F.avg_pool2d(dry_pred[:, :, y0 : y0 + roi, x0 : x0 + roi], kernel_size=k_env, stride=max(2, k_env // 2))
            ex = F.avg_pool2d(dry_in[:, :, y0 : y0 + roi, x0 : x0 + roi], kernel_size=k_env, stride=max(2, k_env // 2))
            if ep.numel() < 4:
                continue
            ep_c = ep.reshape(-1) - ep.mean()
            ex_c = ex.reshape(-1) - ex.mean()
            den = float(torch.sqrt((ep_c * ep_c).sum() * (ex_c * ex_c).sum()).item())
            corr = float((ep_c * ex_c).sum().item()) / den if den > 1e-8 else 1.0
            # Structural envelope drift in [0, 1] (0 = exact anatomical match; > 0.45 = severe hallucination/erasure)
            drift = max(0.0, 0.5 * (1.0 - max(-1.0, min(1.0, corr))))
            roi_drifts.append(drift)

    if not roi_drifts:
        return 0.0, [0.0]
    return float(np.mean(roi_drifts)), roi_drifts


def _append_val_log_markdown(
    log_md_path: Path,
    step: int,
    mag: str,
    metrics: Dict[str, Any],
    gate_report: Dict[str, Any],
    panel_path: Optional[Path],
    job_id: str = "slot_a_val",
    method_name: str = "slot_a",
) -> None:
    """Append a 16-column markdown row matching `docs_nckh/research/trainer/slot_a/LOG.md` §1."""
    safe_md = _safe_output_path(log_md_path)
    safe_md.parent.mkdir(parents=True, exist_ok=True)

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    n_pass = gate_report["num_hard_veto_passed"]
    if gate_report["all_target_acceptance_pass"]:
        gate_badge = "PASS 7/7 (TARGET)"
    elif gate_report["all_hard_veto_pass"]:
        gate_badge = "PASS 7/7 (VETO-OK)"
    else:
        gate_badge = f"FAIL ({n_pass}/7: {','.join(gate_report['failed_veto_gates'])})"

    def _fmt(val: Any, fmt_str: str = ".4f") -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "—"
        return format(float(val), fmt_str)

    th_h = metrics.get("ctump_stain_angle_h_deg", metrics.get("stain_angle_h_deg"))
    th_e = metrics.get("ctump_stain_angle_e_deg", metrics.get("stain_angle_e_deg"))
    th_str = f"{_fmt(th_h, '.1f')}°/{_fmt(th_e, '.1f')}°" if th_h is not None and th_e is not None else "—"
    panel_str = f"`{panel_path.name}`" if panel_path is not None else "—"

    row = (
        f"| `{ts_utc}` | `{job_id}` | `{method_name} ({mag})` | `{step}` | {gate_badge} "
        f"| `{_fmt(gate_report['j_rank_score'], '.4f')}` "
        f"| `{_fmt(metrics.get('kid_pathology_mean'))}` "
        f"| `{_fmt(metrics.get('cmmd_pathology'), '.2f')}` "
        f"| `{_fmt(metrics.get('dists_quasi_paired', metrics.get('dists_pathology')))}` "
        f"| `{_fmt(metrics.get('scm'))}` "
        f"| `{_fmt(metrics.get('edge_corr_with_input'))}` "
        f"| `{_fmt(metrics.get('macro_corr_with_input'))}` "
        f"| `{_fmt(metrics.get('spectral_anisotropy_ratio'), '.2f')}` "
        f"| `{_fmt(metrics.get('glass_cleanliness'))}` "
        f"| `{th_str}` | {panel_str} |\n"
    )

    if not safe_md.exists():
        header = (
            "# Slot A Validation Milestones (`split=\"val\"`)\n\n"
            "| Timestamp (UTC) | Job ID | Method & Mag | Step | Gates `G1..G7` | `J_rank` ↓ | "
            "`KID_path` ↓ | `CMMD_path` ↓ | `DISTS` ↓ | `SCM` ↑ | `edge_corr` | `macro_corr` | "
            "`FFT_aniso` | `glass` | `θ_H/θ_E` | Panel Artifact |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        )
        safe_md.write_text(header + row, encoding="utf-8")
    else:
        existing = safe_md.read_text(encoding="utf-8")
        sep = "" if existing.endswith("\n") else "\n"
        safe_md.write_text(existing + sep + row, encoding="utf-8")


@torch.no_grad()
def evaluate_slot_a_val(
    model: nn.Module,
    data_roots: Sequence[Path],
    mag: str = "10X",
    step: int = 0,
    out_dir: Optional[Path] = None,
    log_md_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    max_val_slides: int = 12,
    tile_size: int = 1024,
    allow_download: bool = False,
    device: Any = "cpu",
    save_preds_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full CTU_P-EVAL v1.0 multi-stream validation strictly locked to `split="val"`.

    Evaluates:
        - Stream A (`unpaired` Full-FOV + `1:1` Crop-Eval): `fid`, `kid_pathology_mean`,
          `cmmd_pathology`, `histofid_floor_ratio_pathology`, CTUMP Beer-Lambert physics.
        - Stream B (`misaligned_paired` `3x3` `warpPerspective` with `pair_iou >= 0.45`):
          `dists_pathology`, `scm`, `ssim_tissue`, `psnr_tissue`, `lpips`, `ms_ssim`.
        - Stream G6: `bigr` & shifted-grid `oce_od_shift`.
        - Stream G7: `10X` nuclear circularity `C_nuc` / density & round-trip `aqua_drift`.
        - All 7 Clinical Hard Gates (`G1–G7`) + `j_rank_score`, JSON + PNG panel + `LOG.md`.
    """
    locked_split = "val"
    mag_key = str(mag).strip().upper()
    roots = _normalize_roots(data_roots)
    manifest = _resolve_manifest_for_roots(roots, manifest_path, seed=2026)

    val_hashes = manifest.allowed_hashes(locked_split)
    test_hashes = set(manifest.splits.get("test", ()))
    if not val_hashes.isdisjoint(test_hashes):
        raise PermissionError("Patient split leakage detected between val and sealed test hashes!")

    all_records, _ = discover_deduplicated_slides(
        roots,
        known_hashes=manifest.all_known_hashes or None,
        default_magnification=mag_key,
    )
    val_records = [
        r for r in all_records if r.patient_hash in val_hashes and r.magnification == mag_key
    ]
    tho_records = [r for r in val_records if r.domain == "tho"]
    he_records = [r for r in val_records if r.domain == "he"]
    if not tho_records or not he_records:
        raise ValueError(
            f"Validation requires non-empty THÔ ({len(tho_records)}) and H&E ({len(he_records)}) "
            f"slides for mag={mag_key} in split='val'"
        )

    # Stratify selected VAL slides evenly across patients so every val patient is represented
    def _stratified_pick(recs: Sequence[SlideRecord], limit: int) -> List[SlideRecord]:
        if limit <= 0 or len(recs) <= limit:
            return list(recs)
        by_pat: Dict[str, List[SlideRecord]] = {}
        for r in recs:
            by_pat.setdefault(r.patient_hash, []).append(r)
        picked: List[SlideRecord] = []
        pat_keys = sorted(by_pat.keys())
        round_idx = 0
        while len(picked) < limit:
            added = False
            for pk in pat_keys:
                if round_idx < len(by_pat[pk]):
                    picked.append(by_pat[pk][round_idx])
                    added = True
                    if len(picked) >= limit:
                        break
            if not added:
                break
            round_idx += 1
        return picked

    sel_tho = _stratified_pick(tho_records, max(1, int(max_val_slides)))
    sel_he = _stratified_pick(he_records, max(6, min(20, int(max_val_slides) + 4)))

    was_training = False
    if isinstance(model, nn.Module):
        was_training = model.training
        model.eval()

    try:
        evaluator = VirtualStainEvaluator(
            enable_inception_fid=bool(allow_download),
            allow_download=bool(allow_download),
            device=device,
        )

        # Optional decoupled pathology foundation judges on Colab (`allow_download=True`), cached across steps
        extra_judges: Dict[str, PathologyFeatureExtractor] = {}
        if allow_download:
            cache_dict: Dict[Tuple[str, str], PathologyFeatureExtractor] = globals().setdefault("_COLAB_JUDGE_CACHE", {})
            dev_key = str(torch.device(device))
            for j_name in ("phikon_v2", "lunit_dino_vits16"):
                ck = (j_name, dev_key)
                if ck in cache_dict:
                    extra_judges[j_name] = cache_dict[ck]
                    continue
                try:
                    ext = PathologyFeatureExtractor(backend=j_name, allow_download=True, device=device)
                    if not ext.loaded_source.startswith("offline_fallback"):
                        cache_dict[ck] = ext
                        extra_judges[j_name] = ext
                except Exception:
                    continue

        judge_pred_feats: Dict[str, List[np.ndarray]] = {k: [] for k in extra_judges}
        judge_ref_feats: Dict[str, List[np.ndarray]] = {k: [] for k in extra_judges}

        inferred_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        ctump_scalar_accum: Dict[str, List[float]] = {}
        pred_nuc_densities: List[float] = []
        pred_nuc_areas: List[float] = []
        pred_nuc_circs: List[float] = []
        aqua_roi_drifts_all: List[float] = []

        dev_obj = torch.device(device)
        val_bf16 = bool(dev_obj.type == "cuda" and torch.cuda.is_bf16_supported())

        # 1. Stream A (Unpaired Full-FOV OD Tiled Inference + 1:1 Crop-Eval + CTUMP Physics + AQuA)
        for t_rec in sel_tho:
            tho_01 = load_native_rgb_01(t_rec.path)
            eff_tile = min(max(64, int(tile_size)), max(tho_01.shape[0], tho_01.shape[1]))
            eff_overlap = min(256, max(16, eff_tile // 4))
            eff_halo = min(32, max(0, eff_tile // 16))
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=val_bf16):
                raw_pred = infer(
                    model,
                    tho_01,
                    tile_size=eff_tile,
                    overlap=eff_overlap,
                    halo_pad=eff_halo,
                    blend_space="od",
                    stabilize_instance_norm=True,
                    seed_spatial_noise=True,
                    device=device,
                )
            pred_01 = _to_hwc_float01(raw_pred)
            inferred_cache[str(t_rec.path)] = (tho_01, pred_01)

            # Full-frame 1:1 physics & edge diagnostics via VirtualStainEvaluator (GPU-accelerated on dev_obj!)
            evaluator.update(
                to_rgb_01_bchw(pred_01).to(dev_obj),
                unstained=to_rgb_01_bchw(tho_01).to(dev_obj),
                ref_he=None,
                is_paired=False,
                magnification=mag_key,
            )

            # Additional CTUMP vector / green-dip / blur-hallucination diagnostics
            ct_phys = _compute_ctump_slide_physics(pred_01, tho_01, mag=mag_key, device=dev_obj)
            for k, v in ct_phys.items():
                ctump_scalar_accum.setdefault(k, []).append(float(v))

            # Crop-Eval 1:1 tissue crops (`512x512` matching judge.py & BASELINES.md per PIVOT_PLAN.md §4.3; `256x256` fallback on tiny test frames)
            p_crop_sz = 512 if min(pred_01.shape[0], pred_01.shape[1]) >= 512 else 256
            pred_crops = _extract_deterministic_tissue_crops(pred_01, is_he=True, crop_size=p_crop_sz, max_crops=4)
            if len(pred_crops) > 1:
                for pc in pred_crops:
                    pc_t = to_rgb_01_bchw(pc)
                    pf = evaluator.path_extractor(pc_t).numpy()
                    evaluator._global.pred_path_feats.append(pf)
                    if mag_key in evaluator._by_mag and evaluator._by_mag[mag_key] is not evaluator._global:
                        evaluator._by_mag[mag_key].pred_path_feats.append(pf)
                    for j_name, j_ext in extra_judges.items():
                        judge_pred_feats[j_name].append(j_ext(pc_t).numpy())
            else:
                pc_t = to_rgb_01_bchw(pred_crops[0])
                for j_name, j_ext in extra_judges.items():
                    judge_pred_feats[j_name].append(j_ext(pc_t).numpy())

            if mag_key == "10X":
                for pc in pred_crops[:2]:
                    dens, areas, circs = _segment_nuclei_stats_10x(pc)
                    pred_nuc_densities.append(dens)
                    pred_nuc_areas.extend(areas)
                    pred_nuc_circs.extend(circs)

            _, slide_drifts = _compute_aqua_roundtrip_drift(pred_01, tho_01, mag=mag_key, device=dev_obj)
            aqua_roi_drifts_all.extend(slide_drifts)

        # Ingest real VAL H&E cohort distribution + reference lumen/nuclear baselines (cached across steps!)
        ref_cache_dict: Dict[Any, Dict[str, Any]] = globals().setdefault("_VAL_REF_COHORT_CACHE", {})
        ref_cache_key = (
            mag_key,
            tuple(str(r.path) for r in sel_he),
            bool(allow_download),
            tuple(sorted(extra_judges.keys())),
        )
        cached_ref = ref_cache_dict.get(ref_cache_key)
        if cached_ref is None:
            c_lumen_pcts: List[float] = []
            c_aniso_vals: List[float] = []
            c_nuc_densities: List[float] = []
            c_nuc_areas: List[float] = []
            c_nuc_circs: List[float] = []
            c_slide_records: List[Dict[str, Any]] = []
            c_judge_ref: Dict[str, List[np.ndarray]] = {k: [] for k in extra_judges}

            for h_rec in sel_he:
                ref_01 = load_native_rgb_01(h_rec.path)
                r_t = to_rgb_01_bchw(ref_01).to(dev_obj)
                r_phys = compute_he_stain_and_glass_diagnostics(r_t)
                c_lumen_pcts.append(float(r_phys["lumen_white_pct"]))
                c_aniso_vals.append(float(r_phys["spectral_anisotropy_ratio"]))

                r_feat = evaluator.path_extractor(r_t).numpy()
                r_inc = evaluator.inc_extractor(r_t).numpy() if evaluator.inc_extractor is not None else None
                _, mt_r, _ = white_balance_he_and_chromatic_mask(r_t)
                ch_r, ce_r, od_r, _ = deconvolve_he_beer_lambert(r_t)
                mac_r = estimate_macenko_stain_vectors(r_t, mt_r)

                r_crop_sz = 512 if min(ref_01.shape[0], ref_01.shape[1]) >= 512 else 256
                ref_crops = _extract_deterministic_tissue_crops(ref_01, is_he=True, crop_size=r_crop_sz, max_crops=4)
                crop_path_feats: List[np.ndarray] = []
                if len(ref_crops) > 1:
                    for rc in ref_crops:
                        rc_t = to_rgb_01_bchw(rc)
                        crop_path_feats.append(evaluator.path_extractor(rc_t).numpy())
                        for j_name, j_ext in extra_judges.items():
                            c_judge_ref[j_name].append(j_ext(rc_t).numpy())
                else:
                    rc_t = to_rgb_01_bchw(ref_crops[0])
                    for j_name, j_ext in extra_judges.items():
                        c_judge_ref[j_name].append(j_ext(rc_t).numpy())

                c_slide_records.append(
                    {
                        "r_feat": r_feat,
                        "r_inc": r_inc,
                        "ch_s": evaluator._sample_1d_vals(ch_r, mt_r.to(ch_r.device)),
                        "ce_s": evaluator._sample_1d_vals(ce_r, mt_r.to(ce_r.device)),
                        "od_s": evaluator._sample_1d_vals(od_r, mt_r.to(od_r.device)),
                        "mac_r": mac_r,
                        "crop_path_feats": crop_path_feats,
                    }
                )

                if mag_key == "10X" and len(c_nuc_densities) < 24:
                    for rc in ref_crops[:2]:
                        dens, areas, circs = _segment_nuclei_stats_10x(rc)
                        c_nuc_densities.append(dens)
                        c_nuc_areas.extend(areas)
                        c_nuc_circs.extend(circs)

            cached_ref = {
                "lumen_pcts": c_lumen_pcts,
                "aniso_vals": c_aniso_vals,
                "nuc_densities": c_nuc_densities,
                "nuc_areas": c_nuc_areas,
                "nuc_circs": c_nuc_circs,
                "slides": c_slide_records,
                "judge_ref": c_judge_ref,
            }
            if len(ref_cache_dict) > 8:
                ref_cache_dict.clear()
            ref_cache_dict[ref_cache_key] = cached_ref

        ref_lumen_pcts = list(cached_ref["lumen_pcts"])
        ref_aniso_vals = list(cached_ref["aniso_vals"])
        ref_nuc_densities = list(cached_ref["nuc_densities"])
        ref_nuc_areas = list(cached_ref["nuc_areas"])
        ref_nuc_circs = list(cached_ref["nuc_circs"])
        for j_name in extra_judges:
            judge_ref_feats[j_name].extend(cached_ref["judge_ref"].get(j_name, []))

        for s_item in cached_ref["slides"]:
            for bucket in (evaluator._global, evaluator._by_mag.get(mag_key)):
                if bucket is None:
                    continue
                bucket.n_ref += 1
                bucket.ref_path_feats.append(s_item["r_feat"])
                if s_item["r_inc"] is not None:
                    bucket.ref_inc_feats.append(s_item["r_inc"])
                bucket.ref_ch_samples.append(s_item["ch_s"])
                bucket.ref_ce_samples.append(s_item["ce_s"])
                bucket.ref_od_samples.append(s_item["od_s"])
                if s_item["mac_r"] is not None:
                    bucket.ref_vh_vecs.append(s_item["mac_r"][0])
                    bucket.ref_ve_vecs.append(s_item["mac_r"][1])
            for rf in s_item["crop_path_feats"]:
                evaluator._global.ref_path_feats.append(rf)
                if mag_key in evaluator._by_mag and evaluator._by_mag[mag_key] is not evaluator._global:
                    evaluator._by_mag[mag_key].ref_path_feats.append(rf)

        base_summary = evaluator.summarize()
        stream_a_metrics = dict(
            base_summary["by_magnification"].get(mag_key, base_summary["overall"])
        )
        if "kid_pathology_mean" in stream_a_metrics:
            stream_a_metrics["kid_bt_rn50"] = stream_a_metrics["kid_pathology_mean"]
        for k, vals in ctump_scalar_accum.items():
            if vals:
                stream_a_metrics[k] = round(float(np.mean(vals)), 4)
        if ref_lumen_pcts:
            stream_a_metrics["ref_lumen_white_pct"] = round(float(np.mean(ref_lumen_pcts)), 4)
        if ref_aniso_vals:
            stream_a_metrics["ref_spectral_anisotropy_q95"] = round(float(np.percentile(ref_aniso_vals, 95)), 4)

        # Decoupled Foundation Judge metrics when available on Colab (`Phikon-v2` + `Lunit-DINO`)
        if extra_judges:
            j_kids: List[float] = []
            j_cmmds: List[float] = []
            for j_name in extra_judges:
                if len(judge_pred_feats[j_name]) >= 2 and len(judge_ref_feats[j_name]) >= 2:
                    fp_j = np.concatenate(judge_pred_feats[j_name], axis=0).astype(np.float64)
                    fr_j = np.concatenate(judge_ref_feats[j_name], axis=0).astype(np.float64)
                    # Unit-variance L2 normalization when raw CLS norm >> sqrt(D) (e.g., lunit_dino_vits16 ~35 -> 192x cubic inflation)
                    sqrt_d = math.sqrt(float(max(1, fp_j.shape[1])))
                    if j_name == "lunit_dino_vits16" or float(np.linalg.norm(fr_j, axis=1).mean()) > 2.2 * sqrt_d:
                        fp_kid = fp_j / np.maximum(np.linalg.norm(fp_j, axis=1, keepdims=True), 1e-8) * sqrt_d
                        fr_kid = fr_j / np.maximum(np.linalg.norm(fr_j, axis=1, keepdims=True), 1e-8) * sqrt_d
                    else:
                        fp_kid, fr_kid = fp_j, fr_j
                    kid_j, _ = compute_kid_polynomial_mmd(fp_kid, fr_kid)
                    cmmd_j = compute_cmmd_rbf(fp_kid, fr_kid)
                    hfr_j = compute_histofid_floor_ratio(fp_kid, fr_kid)
                    stream_a_metrics[f"kid_{j_name}"] = kid_j
                    stream_a_metrics[f"cmmd_{j_name}"] = cmmd_j
                    if hfr_j is not None:
                        stream_a_metrics[f"histofid_floor_ratio_{j_name}"] = hfr_j
                    j_kids.append(kid_j)
                    j_cmmds.append(cmmd_j)
            if "kid_phikon_v2" in stream_a_metrics:
                # Primary held-out pathology ruler aligned 1:1 with @baseline-lab (#183, #228/#229)
                stream_a_metrics["kid_pathology_mean"] = round(float(stream_a_metrics["kid_phikon_v2"]), 6)
                stream_a_metrics["cmmd_pathology"] = round(float(stream_a_metrics.get("cmmd_phikon_v2", np.mean(j_cmmds))), 4)
            elif j_kids:
                stream_a_metrics["kid_pathology_mean"] = round(float(np.mean(j_kids)), 6)
                stream_a_metrics["cmmd_pathology"] = round(float(np.mean(j_cmmds)), 4)

        # 2. Stream B (Misaligned Quasi-Paired Serial Sections via 3x3 warpPerspective, pair_iou >= 0.45)
        he_by_pat: Dict[str, List[SlideRecord]] = {}
        for h_rec in he_records:
            he_by_pat.setdefault(h_rec.patient_hash, []).append(h_rec)

        val_pair_cache: Dict[Tuple[str, str], Tuple[np.ndarray, float]] = globals().setdefault("_VAL_ALIGNED_PAIR_CACHE", {})
        paired_candidates: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        for idx_t, t_rec in enumerate(sel_tho):
            pat_hes = he_by_pat.get(t_rec.patient_hash, [])
            if not pat_hes:
                continue
            same_sec = [c for c in pat_hes if c.section_tag and c.section_tag == t_rec.section_tag]
            pool = same_sec if same_sec else pat_hes
            h_match = pool[idx_t % len(pool)]
            tho_01, pred_01 = inferred_cache[str(t_rec.path)]
            pkey = (str(t_rec.path), str(h_match.path))
            if pkey in val_pair_cache:
                he_w_u8, pair_iou = val_pair_cache[pkey]
                he_warped_01 = he_w_u8.astype(np.float32) / 255.0
            else:
                he_raw_01 = load_native_rgb_01(h_match.path)
                vh, vw, _ = tho_01.shape
                vds = 4 if max(vh, vw) >= 2400 else (2 if max(vh, vw) >= 1400 else 1)
                if vds > 1:
                    sh, sw = max(64, vh // vds), max(64, vw // vds)
                    sx, sy = float(sw) / float(vw), float(sh) / float(vh)
                    tho_s = cv2.resize(tho_01, (sw, sh), interpolation=cv2.INTER_AREA)
                    if he_raw_01.shape[:2] != (vh, vw):
                        g_fill = np.percentile(he_raw_01[::8, ::8].reshape(-1, 3), 95, axis=0).astype(np.float32)
                        canv = np.broadcast_to(g_fill, (vh, vw, 3)).copy()
                        ch_c, cw_c = min(vh, he_raw_01.shape[0]), min(vw, he_raw_01.shape[1])
                        canv[:ch_c, :cw_c] = he_raw_01[:ch_c, :cw_c]
                        he_src_01 = canv
                    else:
                        he_src_01 = he_raw_01
                    he_s = cv2.resize(he_src_01, (sw, sh), interpolation=cv2.INTER_AREA)
                    _, H_s, pair_iou = align_misaligned_pair_3x3(tho_s, he_s)
                    S_mat = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    S_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    H_full = S_inv @ H_s @ S_mat
                    g_bdr = tuple(float(x) for x in np.percentile(he_src_01[::8, ::8].reshape(-1, 3), 95, axis=0))
                    he_warped_01 = np.clip(
                        cv2.warpPerspective(
                            he_src_01,
                            H_full,
                            (vw, vh),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=g_bdr,
                        ).astype(np.float32),
                        0.0,
                        1.0,
                    )
                else:
                    he_warped_01, _, pair_iou = align_misaligned_pair_3x3(tho_01, he_raw_01)
                if len(val_pair_cache) > 64:
                    val_pair_cache.clear()
                val_pair_cache[pkey] = (
                    np.clip(np.round(he_warped_01 * 255.0), 0.0, 255.0).astype(np.uint8),
                    float(pair_iou),
                )
            paired_candidates.append((tho_01, pred_01, he_warped_01, float(pair_iou)))

        qualified_pairs = [p for p in paired_candidates if p[3] >= 0.45]
        eval_pairs = qualified_pairs if qualified_pairs else paired_candidates

        stream_b_accum: Dict[str, List[float]] = {}
        for tho_01, pred_01, he_warped_01, p_iou in eval_pairs:
            p_t = to_rgb_01_bchw(pred_01).to(dev_obj)
            r_t = to_rgb_01_bchw(he_warped_01).to(dev_obj)
            _, mt_in = compute_adaptive_tissue_glass_masks(to_rgb_01_bchw(tho_01).to(dev_obj))
            _, mt_ref, _ = white_balance_he_and_chromatic_mask(r_t)
            joint_mt = torch.maximum(mt_in, mt_ref)

            psnr_d = compute_psnr(p_t, r_t, mask_01=joint_mt)
            ssim_d = compute_ssim_and_scm(p_t, r_t, mask_01=joint_mt)
            msssim_v = compute_ms_ssim(p_t, r_t)
            perc_d = compute_perceptual_lpips_and_dists(
                p_t, r_t, extractor=evaluator.path_extractor, allow_download=bool(allow_download)
            )
            step_b = {
                **psnr_d,
                **ssim_d,
                "ms_ssim": msssim_v,
                "lpips": float(perc_d["lpips"]),
                "dists_pathology": float(perc_d["dists_pathology"]),
                "pair_iou": p_iou,
            }
            for k, v in step_b.items():
                stream_b_accum.setdefault(k, []).append(float(v))

        stream_b_metrics: Dict[str, Any] = {
            "n_quasi_paired_total": len(paired_candidates),
            "n_quasi_paired_qualified_iou_045": len(qualified_pairs),
        }
        for k, vals in sorted(stream_b_accum.items()):
            if vals:
                stream_b_metrics[k] = round(float(np.mean(vals)), 4)
        if "dists_pathology" in stream_b_metrics:
            stream_b_metrics["dists_quasi_paired"] = stream_b_metrics["dists_pathology"]

        # Report unpaired cohort distributional keys alongside Stream B per INTERFACE.md §2
        for dist_key in ("fid", "kid_pathology_mean", "cmmd_pathology", "histofid_floor_ratio_pathology"):
            if dist_key in stream_a_metrics:
                stream_b_metrics[dist_key] = stream_a_metrics[dist_key]

        # 3. Stream G6 (Tiled Seam Consistency: BIGR & OCE)
        seam_samples = [inferred_cache[str(r.path)][0] for r in sel_tho[: min(2, len(sel_tho))]]
        seam_tile = min(int(tile_size), 512) if int(tile_size) >= 512 else max(32, int(tile_size))
        seam_ov = min(128, max(16, seam_tile // 4))
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=val_bf16):
            seam_list = [
                compute_tiled_seam_metrics(
                    model, s_img, tile_size=seam_tile, overlap=seam_ov, device=device
                )
                for s_img in seam_samples
            ]
        seam_metrics = {
            "bigr": round(float(np.mean([s["bigr"] for s in seam_list])), 4),
            "oce_od_shift": round(float(np.mean([s["oce_od_shift"] for s in seam_list])), 5),
        }

        # 4. Stream G7 (Nuclear Circularity C_nuc / Density & Round-Trip AQuA Drift)
        aqua_drift_mean = float(np.mean(aqua_roi_drifts_all)) if aqua_roi_drifts_all else 0.0
        # Flag ROIs whose structural envelope drift exceeds 0.35 (corresponds to r < 0.30 envelope mismatch)
        aqua_reject_pct = (
            float(np.mean([1.0 if d > 0.35 else 0.0 for d in aqua_roi_drifts_all])) * 100.0
            if aqua_roi_drifts_all
            else 0.0
        )

        if mag_key == "10X" and pred_nuc_circs:
            c_nuc_med = float(np.median(pred_nuc_circs))
            p_dens_mean = float(np.mean(pred_nuc_densities)) if pred_nuc_densities else 0.0
            r_dens_mean = float(np.mean(ref_nuc_densities)) if ref_nuc_densities else p_dens_mean
            dens_rel_err = (
                abs(p_dens_mean - r_dens_mean) / max(r_dens_mean, 1.0)
                if r_dens_mean > 0.0
                else 0.0
            )
            w1_area = (
                wasserstein_1d(np.asarray(pred_nuc_areas), np.asarray(ref_nuc_areas)) / 100.0
                if (pred_nuc_areas and ref_nuc_areas)
                else 0.0
            )
            w1_circ = (
                wasserstein_1d(np.asarray(pred_nuc_circs), np.asarray(ref_nuc_circs))
                if (pred_nuc_circs and ref_nuc_circs)
                else 0.0
            )
            w1_morph_norm = 0.4 * dens_rel_err + 0.3 * w1_area + 0.3 * w1_circ
        else:
            c_nuc_med = 0.78 if (mag_key == "4X" or not ref_nuc_circs) else 0.0
            p_dens_mean = float(np.mean(pred_nuc_densities)) if pred_nuc_densities else 0.0
            r_dens_mean = float(np.mean(ref_nuc_densities)) if ref_nuc_densities else 0.0
            dens_rel_err = 0.0 if mag_key == "4X" else (1.0 if r_dens_mean > 0.0 else 0.0)
            w1_morph_norm = dens_rel_err

        morph_aqua_metrics = {
            "nuclear_circularity_median": round(c_nuc_med, 4),
            "nuclear_density_pred_100k": round(p_dens_mean, 2),
            "nuclear_density_ref_100k": round(r_dens_mean, 2),
            "nuclear_density_rel_err": round(dens_rel_err, 4),
            "w1_morph_norm": round(float(w1_morph_norm), 4),
            "aqua_drift": round(aqua_drift_mean, 4),
            "aqua_reject_pct": round(aqua_reject_pct, 3),
        }

        combined_metrics: Dict[str, Any] = {
            **stream_a_metrics,
            **stream_b_metrics,
            **seam_metrics,
            **morph_aqua_metrics,
        }
        gate_report = evaluate_7_clinical_gates(
            combined_metrics,
            mag=mag_key,
            seam_metrics=seam_metrics,
            morph_aqua_metrics=morph_aqua_metrics,
        )

        # Build compact visual comparison triplets (preferring paired slides so column 5 has serial ref H&E)
        triplets: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = []
        used_tho_paths = set()
        for tho_01, pred_01, he_warped_01, _ in eval_pairs[:4]:
            triplets.append((tho_01, pred_01, he_warped_01))
        if len(triplets) < min(4, len(sel_tho)):
            for t_rec in sel_tho:
                if len(triplets) >= 4:
                    break
                p_str = str(t_rec.path)
                if p_str in used_tho_paths:
                    continue
                used_tho_paths.add(p_str)
                tho_01, pred_01 = inferred_cache[p_str]
                triplets.append((tho_01, pred_01, None))

        panel_out_path: Optional[Path] = None
        json_out_path: Optional[Path] = None
        result: Dict[str, Any] = {
            "split": locked_split,
            "magnification": mag_key,
            "step": int(step),
            "manifest_sha256": manifest.manifest_sha256,
            "val_patient_hashes": sorted( {r.patient_hash for r in sel_tho} | {r.patient_hash for r in sel_he} ),
            "n_val_tho_evaluated": len(sel_tho),
            "n_val_he_reference": len(sel_he),
            "metrics": combined_metrics,
            "stream_a_unpaired": stream_a_metrics,
            "stream_b_quasi_paired": stream_b_metrics,
            "stream_g6_seam": seam_metrics,
            "stream_g7_morph_aqua": morph_aqua_metrics,
            "clinical_gates": gate_report,
            "all_hard_veto_pass": gate_report["all_hard_veto_pass"],
            "all_target_acceptance_pass": gate_report["all_target_acceptance_pass"],
            "failed_veto_gates": gate_report["failed_veto_gates"],
            "failed_target_gates": gate_report["failed_target_gates"],
            "j_rank_raw": gate_report["j_rank_raw"],
            "j_rank_score": gate_report["j_rank_score"],
        }

        if out_dir is not None:
            safe_dir = _safe_output_path(out_dir)
            safe_dir.mkdir(parents=True, exist_ok=True)
            panel_title = (
                f"Slot A VAL ({mag_key}) | step={step} | "
                f"Gates={gate_report['num_hard_veto_passed']}/7 | "
                f"J_rank={gate_report['j_rank_score']:.3f} | "
                f"KID={combined_metrics.get('kid_pathology_mean', 0.0):.4f}"
            )
            panel_out_path = render_compact_val_panel(
                triplets,
                safe_dir / f"panel_step_{int(step):06d}.png",
                title=panel_title,
            )
            result["panel_path"] = str(panel_out_path)

            json_out_path = safe_dir / f"val_step_{int(step):06d}.json"
            result["json_path"] = str(json_out_path)
            serialized = json.dumps(result, indent=2, ensure_ascii=False)

            tmp_j = json_out_path.with_name(f".{json_out_path.name}.tmp")
            tmp_j.write_text(serialized, encoding="utf-8")
            os.replace(tmp_j, json_out_path)

            latest_j = safe_dir / "latest_val_metrics.json"
            tmp_lat = latest_j.with_name(".latest_val_metrics.json.tmp")
            tmp_lat.write_text(serialized, encoding="utf-8")
            os.replace(tmp_lat, latest_j)

        if save_preds_dir is not None:
            import re as _re

            safe_preds_dir = _safe_output_path(save_preds_dir)
            safe_preds_dir.mkdir(parents=True, exist_ok=True)
            saved_manifest: List[Dict[str, Any]] = []
            used_names: set = set()
            stem_counts: Dict[str, int] = {}
            for r_chk in sel_tho:
                s_low = r_chk.path.stem.lower()
                stem_counts[s_low] = stem_counts.get(s_low, 0) + 1

            for idx_p, t_rec in enumerate(sel_tho):
                _, pred_01_full = inferred_cache[str(t_rec.path)]
                base_stem = t_rec.path.stem
                rel_no_ext = base_stem
                for cand_r in roots:
                    try:
                        rel_no_ext = t_rec.path.resolve().relative_to(cand_r.resolve()).with_suffix("").as_posix()
                        break
                    except ValueError:
                        continue
                if rel_no_ext == base_stem and stem_counts.get(base_stem.lower(), 0) == 1:
                    fname = f"{base_stem}.png"
                else:
                    slug_name = _re.sub(r"[^a-z0-9]+", "_", rel_no_ext.lower()).strip("_")
                    fname = f"{slug_name}.png" if slug_name else f"{base_stem}.png"
                if fname in used_names:
                    fname = f"{t_rec.patient_hash}_{idx_p:02d}_{fname}"
                used_names.add(fname)
                dst_png = safe_preds_dir / fname
                tmp_p = dst_png.with_name(f".{dst_png.name}.tmp")
                Image.fromarray(_to_u8_rgb(pred_01_full), mode="RGB").save(tmp_p, format="PNG")
                os.replace(tmp_p, dst_png)
                saved_manifest.append(
                    {
                        "pred_png": fname,
                        "input_path": str(t_rec.path),
                        "patient_hash": t_rec.patient_hash,
                        "magnification": mag_key,
                    }
                )
            man_p = safe_preds_dir / "manifest.json"
            tmp_m = man_p.with_name(".manifest.json.tmp")
            tmp_m.write_text(json.dumps({"step": int(step), "slides": saved_manifest}, indent=2), encoding="utf-8")
            os.replace(tmp_m, man_p)
            result["val_preds_dir"] = str(safe_preds_dir)
            result["val_preds_count"] = len(saved_manifest)

        if log_md_path is not None:
            job_id = os.environ.get("CTUP_JOB_ID", "slot_a_val")
            method_tag = getattr(model, "method_name", model.__class__.__name__)
            _append_val_log_markdown(
                Path(log_md_path),
                step=int(step),
                mag=mag_key,
                metrics=combined_metrics,
                gate_report=gate_report,
                panel_path=panel_out_path,
                job_id=job_id,
                method_name=str(method_tag),
            )

        return result
    finally:
        if isinstance(model, nn.Module) and was_training:
            model.train()
