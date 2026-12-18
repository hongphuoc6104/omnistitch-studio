"""
data_pipeline.py — CTU-HistoSynth v9.0 Clean-Slate Native-Resolution Data Pipeline.

Pure PyTorch / NumPy / PIL implementation with zero legacy DGR/UNSB dependencies
and strictly 1:1 native sensor pixels (zero resizing or bilinear interpolation on
training patches or Full-FOV validation slides).
"""

import math
import os
import random
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


VALID_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
_SKIP_DIR_NAMES = {
    "checkpoints",
    "weights",
    "__pycache__",
    "logs",
    "previews",
    "composites",
    "manifest",
    "masks",
    "val_samples",
}
_SLIDE_WHITE_01 = 0.965
_SLIDE_WHITE_M11 = _SLIDE_WHITE_01 * 2.0 - 1.0


def _ensure_4d(tensor: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Ensure tensor has shape (B, C, H, W), returning (tensor_4d, was_3d)."""
    if tensor.ndim == 3:
        return tensor.unsqueeze(0), True
    if tensor.ndim == 4:
        return tensor, False
    raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")


def _luminance(rgb_01: torch.Tensor) -> torch.Tensor:
    """Compute Rec.601 luminance (B, 1, H, W) from RGB tensor in [0, 1]."""
    return (
        0.299 * rgb_01[:, 0:1]
        + 0.587 * rgb_01[:, 1:2]
        + 0.114 * rgb_01[:, 2:3]
    )


def _replicate_box_pool(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Apply separable 1D replicate-padded box average pooling preserving spatial size."""
    if kernel_size <= 1:
        return x
    pad = kernel_size // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    horiz = F.avg_pool2d(padded, kernel_size=(1, kernel_size), stride=1)
    return F.avg_pool2d(horiz, kernel_size=(kernel_size, 1), stride=1)


def _morphological_open_binary(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Apply separable 1D replicate-padded morphological opening on [0, 1] mask."""
    if kernel_size <= 1:
        return mask
    pad = kernel_size // 2
    p1 = F.pad(-mask, (pad, pad, pad, pad), mode="replicate")
    eroded = -F.max_pool2d(F.max_pool2d(p1, kernel_size=(1, kernel_size), stride=1), kernel_size=(kernel_size, 1), stride=1)
    p2 = F.pad(eroded, (pad, pad, pad, pad), mode="replicate")
    opened = F.max_pool2d(F.max_pool2d(p2, kernel_size=(1, kernel_size), stride=1), kernel_size=(kernel_size, 1), stride=1)
    return opened


def compute_clean_tissue_and_glass_masks(
    img_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute clean empty-glass and tissue masks from [0, 1] RGB images.

    Detects bright empty glass, flat low-variance neutral glass, and
    dark-vignetted flat exterior glass, removes isolated dust specks via
    5x5 morphological opening on tissue, and smooths ``m_glass`` using
    ``avg_pool2d(..., count_include_pad=False)`` so image borders never leak.

    Args:
        img_01: RGB tensor in ``[0, 1]`` with shape ``(B, 3, H, W)`` (or ``(3, H, W)``).

    Returns:
        Tuple ``(m_glass, m_tissue)`` in ``[0, 1]`` with shape ``(B, 1, H, W)``
        (or ``(1, H, W)`` if input was 3D).
    """
    x, was_3d = _ensure_4d(img_01)
    x = x.float().clamp(0.0, 1.0)

    lum = _luminance(x)
    chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values

    # Despeckled 3x3 luminance and 3x3 local dynamic range
    lum_padded_3 = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    lum_3x3 = F.avg_pool2d(lum_padded_3, kernel_size=3, stride=1)
    lum_max_3 = F.max_pool2d(lum_padded_3, kernel_size=3, stride=1)
    lum_min_3 = -F.max_pool2d(F.pad(-lum, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    local_range_3 = lum_max_3 - lum_min_3

    # 31x31 local mean and standard deviation for vignetted / neutral glass
    lum_mean_31 = _replicate_box_pool(lum, kernel_size=31)
    lum_sq_mean_31 = _replicate_box_pool(lum * lum, kernel_size=31)
    local_std_31 = torch.sqrt(torch.clamp(lum_sq_mean_31 - lum_mean_31 * lum_mean_31, min=0.0) + 1e-8)

    bright_glass = (lum_3x3 > 0.86) & (chroma < 0.075) & (local_range_3 < 0.10)
    flat_neutral_or_vignetted_glass = (
        (lum_3x3 > 0.42)
        & (lum_mean_31 > 0.44)
        & (local_range_3 < 0.065)
        & (local_std_31 < 0.032)
        & (chroma < 0.075)
    )

    raw_glass = (bright_glass | flat_neutral_or_vignetted_glass).float()
    raw_tissue = 1.0 - raw_glass

    # Erase isolated 1-4 px dust specks on glass without shrinking border tissue
    opened_tissue = _morphological_open_binary(raw_tissue, kernel_size=5)
    clean_glass_hard = (1.0 - opened_tissue).clamp(0.0, 1.0)

    # Smooth glass transition with count_include_pad=False to prevent border leakage
    m_glass = F.avg_pool2d(
        clean_glass_hard,
        kernel_size=5,
        stride=1,
        padding=2,
        count_include_pad=False,
    ).clamp(0.0, 1.0)
    m_tissue = (1.0 - m_glass).clamp(0.0, 1.0)

    if was_3d:
        return m_glass.squeeze(0), m_tissue.squeeze(0)
    return m_glass, m_tissue


def normalize_gt_and_extract_chromatic_mask(
    gt_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """White-balance H&E GT images and extract a strict chromatic tissue mask.

    Uses bright background percentiles (``q90..q98``) per image to normalize
    slide glass toward neutral white while preserving Beer-Lambert ratios, then
    identifies true H&E stained tissue pixels and flags whether each sample has
    sufficient chromatic stained tissue (``>= 10%``).

    Args:
        gt_01: RGB ground-truth H&E tensor in ``[0, 1]`` of shape ``(B, 3, H, W)``.

    Returns:
        Tuple ``(gt_wb, m_gt_tissue, valid_gt_mask)``:
            - ``gt_wb``: White-balanced GT tensor ``(B, 3, H, W)`` in ``[0, 1]``.
            - ``m_gt_tissue``: Chromatic H&E tissue mask ``(B, 1, H, W)`` in ``[0, 1]``.
            - ``valid_gt_mask``: Boolean tensor ``(B,)`` indicating ``>= 10%`` stained tissue.
    """
    x, was_3d = _ensure_4d(gt_01)
    x = x.float().clamp(0.0, 1.0)
    bsz, _, h, w = x.shape

    # Subsample spatially when estimating percentiles so huge Full-FOV tensors
    # stay well below PyTorch's quantile element limit and remain fast.
    stride = max(1, int(math.sqrt(max(1, h * w) / 65536.0)))
    x_sub = x[:, :, ::stride, ::stride]
    lum_sub = _luminance(x_sub).reshape(bsz, -1)
    rgb_sub = x_sub.reshape(bsz, 3, -1)

    q90 = torch.quantile(lum_sub, 0.90, dim=1, keepdim=True)
    q98 = torch.quantile(lum_sub, 0.98, dim=1, keepdim=True)

    gt_wb_list: List[torch.Tensor] = []
    for b in range(bsz):
        bg_sel = (lum_sub[b] >= q90[b] - 1e-5) & (lum_sub[b] <= q98[b] + 1e-5)
        if not bool(bg_sel.any()):
            bg_rgb = torch.quantile(rgb_sub[b], 0.95, dim=1)
        else:
            bg_rgb = rgb_sub[b][:, bg_sel].mean(dim=1)
        bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
        if bg_lum < 0.65:
            scale = torch.ones((3, 1, 1), device=x.device, dtype=x.dtype)
        else:
            scale = (_SLIDE_WHITE_01 / bg_rgb.clamp(min=0.50)).clamp(0.80, 1.60).view(3, 1, 1)
        gt_wb_list.append((x[b] * scale).clamp(0.0, 1.0))
    gt_wb = torch.stack(gt_wb_list, dim=0)

    r_ch = gt_wb[:, 0:1]
    g_ch = gt_wb[:, 1:2]
    b_ch = gt_wb[:, 2:3]
    lum = _luminance(gt_wb)

    _, m_non_glass = compute_clean_tissue_and_glass_masks(gt_wb)
    rb_excess = torch.maximum(r_ch, b_ch) - g_ch
    od_total = -torch.log(gt_wb.clamp(min=0.02, max=1.0)).sum(dim=1, keepdim=True)

    chromatic_he = rb_excess > 0.05
    dense_od_he = (lum < 0.80) & (od_total > 0.15)
    raw_gt_tissue = ((chromatic_he | dense_od_he) & (m_non_glass > 0.35)).float()

    opened_gt = _morphological_open_binary(raw_gt_tissue, kernel_size=3)
    m_gt_tissue = F.avg_pool2d(
        opened_gt,
        kernel_size=5,
        stride=1,
        padding=2,
        count_include_pad=False,
    ).clamp(0.0, 1.0)

    chromatic_pixels = (chromatic_he & (m_non_glass > 0.35)).float()
    chromatic_frac = chromatic_pixels.mean(dim=(1, 2, 3))
    valid_gt_mask = chromatic_frac >= 0.10

    if was_3d:
        return gt_wb.squeeze(0), m_gt_tissue.squeeze(0), valid_gt_mask.squeeze(0)
    return gt_wb, m_gt_tissue, valid_gt_mask


def _tissue_normalized_box_pool(feat: torch.Tensor, mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Compute tissue-only mean via normalized convolution so glass boundaries never create edge halos."""
    num = _replicate_box_pool(feat * mask, kernel_size=kernel_size)
    den = _replicate_box_pool(mask, kernel_size=kernel_size).clamp(min=1e-4)
    return num / den


def _local_contrast_norm_in_tissue(feat: torch.Tensor, mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Compute stabilized meso-scale local contrast normalization strictly inside tissue."""
    mu = _tissue_normalized_box_pool(feat, mask, kernel_size=kernel_size)
    sq_mu = _tissue_normalized_box_pool(feat * feat, mask, kernel_size=kernel_size)
    sigma = torch.sqrt(torch.clamp(sq_mu - mu * mu, min=0.0) + 1e-6)
    return ((feat - mu) / (sigma + 0.03)) * mask


def extract_coarse_structural_envelope(
    x_m11: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract a speckle-free, boundary-halo-free 3-channel coarse structural envelope."""
    x, was_3d = _ensure_4d(x_m11)
    x_01 = (x.float() * 0.5 + 0.5).clamp(0.0, 1.0)

    m_glass, m_tissue = compute_clean_tissue_and_glass_masks(x_01)
    lum = _luminance(x_01)

    # Smooth luminance strictly inside tissue so glass edges never leak a bright step into tissue
    lum_smooth = _tissue_normalized_box_pool(lum, m_tissue, kernel_size=5)

    # Meso-scale LCN at k=15 and k=31 inside tissue only (zero 3x3 grit, zero border halo)
    lcn_15 = _local_contrast_norm_in_tissue(lum_smooth, m_tissue, kernel_size=15)
    lcn_31 = _local_contrast_norm_in_tissue(lum_smooth, m_tissue, kernel_size=31)
    ch_lcn = torch.tanh(0.5 * (lcn_15 + lcn_31) * 0.65) * m_tissue

    # Tissue-normalized DoG (pool_7 - pool_23) for crypt walls/cavities without exterior glass rings
    pool_7 = _tissue_normalized_box_pool(lum_smooth, m_tissue, kernel_size=7)
    pool_23 = _tissue_normalized_box_pool(lum_smooth, m_tissue, kernel_size=23)
    ch_dog = torch.tanh((pool_7 - pool_23) * 6.0) * m_tissue

    # Signed tissue occupancy
    ch_mask = (m_tissue * 2.0 - 1.0).clamp(-1.0, 1.0)

    struct_3ch = torch.cat([ch_lcn, ch_dog, ch_mask], dim=1).clamp(-1.0, 1.0)

    if was_3d:
        return struct_3ch.squeeze(0), m_glass.squeeze(0), m_tissue.squeeze(0)
    return struct_3ch, m_glass, m_tissue


def _pad_to_min_size(img_4d: torch.Tensor, target_size: int) -> torch.Tensor:
    """Pad (B, C, H, W) tensor with slide white if smaller than target_size (1:1 scale)."""
    _, _, h, w = img_4d.shape
    pad_h = max(0, target_size - h)
    pad_w = max(0, target_size - w)
    if pad_h == 0 and pad_w == 0:
        return img_4d
    return F.pad(img_4d, (0, pad_w, 0, pad_h), mode="constant", value=_SLIDE_WHITE_M11)


def sample_tissue_dense_crop(
    img_m11: torch.Tensor,
    crop_size: int = 512,
    is_gt: bool = False,
    num_candidates: int = 16,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, float]:
    """Extract a strictly 1:1 native sensor crop maximizing tissue coverage.

    Evaluates candidate windows using dense ``avg_pool2d`` tissue density plus
    random candidate coordinates without any resizing or interpolation.

    Args:
        img_m11: Image tensor in ``[-1, 1]`` with shape ``(3, H, W)`` or ``(B, 3, H, W)``.
        crop_size: Native pixel side length of the square crop.
        is_gt: If True, scores windows using strict chromatic H&E tissue mask.
        num_candidates: Minimum number of candidate windows to sample and evaluate.
        rng: Optional Python ``Random`` instance for deterministic sampling.

    Returns:
        Tuple ``(crop_m11, tissue_fraction)`` with 1:1 cropped tensor and its
        mean tissue coverage in ``[0, 1]``.
    """
    x, was_3d = _ensure_4d(img_m11)
    x = _pad_to_min_size(x.float(), crop_size)
    _, _, h, w = x.shape

    x_01 = (x * 0.5 + 0.5).clamp(0.0, 1.0)
    max_y = max(0, h - crop_size)
    max_x = max(0, w - crop_size)
    if max_y == 0 and max_x == 0:
        if is_gt:
            _, mask, _ = normalize_gt_and_extract_chromatic_mask(x_01)
        else:
            _, mask = compute_clean_tissue_and_glass_masks(x_01)
        frac = float(mask[:, :, :crop_size, :crop_size].mean().item())
        crop = x[:, :, :crop_size, :crop_size]
        return (crop.squeeze(0) if was_3d else crop), frac

    # Fast coarse thumbnail mask evaluation on large Full-FOV frames (e.g. 3840x2144)
    # while slicing the final crop strictly at 1:1 native sensor resolution.
    ds = 8 if (min(h, w) >= 1024 and crop_size >= 128) else 1
    if ds > 1:
        x_01_ds = F.avg_pool2d(x_01, kernel_size=ds, stride=ds)
        if is_gt:
            _, mask_ds, _ = normalize_gt_and_extract_chromatic_mask(x_01_ds)
        else:
            _, mask_ds = compute_clean_tissue_and_glass_masks(x_01_ds)
        mean_mask_ds = mask_ds.mean(dim=0, keepdim=True)
        crop_ds = max(4, crop_size // ds)
        h_ds, w_ds = int(mean_mask_ds.shape[2]), int(mean_mask_ds.shape[3])
        max_y_ds = max(0, h_ds - crop_ds)
        max_x_ds = max(0, w_ds - crop_ds)
        stride_ds = max(2, min(crop_ds // 4, max(2, min(max_y_ds, max_x_ds) // 4)))
        density_map = F.avg_pool2d(mean_mask_ds, kernel_size=crop_ds, stride=stride_ds).squeeze(0).squeeze(0)
        gh, gw = density_map.shape

        rand_gen = rng if rng is not None else random
        candidates: List[Tuple[int, int, float]] = []
        flat_idx = torch.argsort(density_map.reshape(-1), descending=True)
        top_k_grid = min(max(num_candidates, 16), flat_idx.numel())
        for idx_val in flat_idx[:top_k_grid].tolist():
            gy, gx = divmod(idx_val, gw)
            cy_ds = min(max_y_ds, gy * stride_ds)
            cx_ds = min(max_x_ds, gx * stride_ds)
            cy = min(max_y, cy_ds * ds)
            cx = min(max_x, cx_ds * ds)
            score = float(mean_mask_ds[0, 0, cy_ds : cy_ds + crop_ds, cx_ds : cx_ds + crop_ds].mean().item())
            candidates.append((cy, cx, score))

        for _ in range(max(1, num_candidates)):
            cy = rand_gen.randint(0, max_y) if max_y > 0 else 0
            cx = rand_gen.randint(0, max_x) if max_x > 0 else 0
            cy_ds = min(max_y_ds, cy // ds)
            cx_ds = min(max_x_ds, cx // ds)
            score = float(mean_mask_ds[0, 0, cy_ds : cy_ds + crop_ds, cx_ds : cx_ds + crop_ds].mean().item())
            candidates.append((cy, cx, score))
    else:
        if is_gt:
            _, mask, _ = normalize_gt_and_extract_chromatic_mask(x_01)
        else:
            _, mask = compute_clean_tissue_and_glass_masks(x_01)
        rand_gen = rng if rng is not None else random
        mean_mask = mask.mean(dim=0, keepdim=True)  # (1, 1, H, W)

        stride = max(8, min(crop_size // 8, max(8, min(max_y, max_x) // 4)))
        density_map = F.avg_pool2d(mean_mask, kernel_size=crop_size, stride=stride).squeeze(0).squeeze(0)
        gh, gw = density_map.shape

        candidates = []
        flat_idx = torch.argsort(density_map.reshape(-1), descending=True)
        top_k_grid = min(max(num_candidates, 16), flat_idx.numel())
        for idx_val in flat_idx[:top_k_grid].tolist():
            gy, gx = divmod(idx_val, gw)
            cy = min(max_y, gy * stride)
            cx = min(max_x, gx * stride)
            score = float(mean_mask[0, 0, cy : cy + crop_size, cx : cx + crop_size].mean().item())
            candidates.append((cy, cx, score))

        for _ in range(max(1, num_candidates)):
            cy = rand_gen.randint(0, max_y) if max_y > 0 else 0
            cx = rand_gen.randint(0, max_x) if max_x > 0 else 0
            score = float(mean_mask[0, 0, cy : cy + crop_size, cx : cx + crop_size].mean().item())
            candidates.append((cy, cx, score))

    high_density = [c for c in candidates if c[2] >= 0.65]
    if high_density:
        # Keep diversity among tissue-rich windows while staying >= 0.65
        high_density.sort(key=lambda item: item[2], reverse=True)
        pool = high_density[: max(1, min(len(high_density), num_candidates // 2 + 1))]
        chosen_y, chosen_x, chosen_frac = rand_gen.choice(pool)
    else:
        chosen_y, chosen_x, chosen_frac = max(candidates, key=lambda item: item[2])

    crop = x[:, :, chosen_y : chosen_y + crop_size, chosen_x : chosen_x + crop_size]
    if ds > 1:
        crop_01 = (crop * 0.5 + 0.5).clamp(0.0, 1.0)
        if is_gt:
            _, crop_mask, _ = normalize_gt_and_extract_chromatic_mask(crop_01)
        else:
            _, crop_mask = compute_clean_tissue_and_glass_masks(crop_01)
        chosen_frac = float(crop_mask.mean().item())
    if was_3d:
        return crop.squeeze(0), chosen_frac
    return crop, chosen_frac


def _strip_accents(text: str) -> str:
    """Normalize Unicode accents to ASCII for robust Vietnamese folder matching."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _detect_magnification_tag(file_path: Path, roots: Sequence[Path]) -> str:
    """Detect microscope magnification tag ('4X' or '10X') from path components."""
    parts_to_check: List[str] = []
    for root in roots:
        try:
            if file_path.is_relative_to(root):
                parts_to_check.extend(reversed(root.parts))
                parts_to_check.extend(file_path.relative_to(root).parts)
                break
        except ValueError:
            continue
    if not parts_to_check:
        parts_to_check.extend(file_path.parts)

    token_re = re.compile(r"(?:^|[^0-9a-z])(10x|4x)(?:[^0-9a-z]|$)", re.IGNORECASE)
    for part in parts_to_check:
        m = token_re.search(str(part))
        if m:
            return m.group(1).upper()
    return ""


def _classify_domain(file_path: Path, root: Path) -> Optional[str]:
    """Classify image path as 'tho' (unstained) or 'he' (H&E GT), or None if ambiguous."""
    try:
        rel_parts = file_path.relative_to(root).parts
    except ValueError:
        rel_parts = file_path.parts

    # Check folder components from innermost parent up to root
    dir_parts = [_strip_accents(p) for p in reversed(rel_parts[:-1])]
    exact_tho = {"a", "traina", "vala", "testa", "tho", "input", "raw", "af", "chua_nhuom", "chuanhuom"}
    exact_he = {"b", "trainb", "valb", "testb", "he", "gt", "nhuom", "stained", "da_nhuom"}
    for part in dir_parts:
        if part in exact_tho:
            return "tho"
        if part in exact_he:
            return "he"

    tho_substrings = ("tho", "unstained", "chua_nhuom", "chua nhuom", "patches_tho", "traina", "vala")
    he_substrings = ("nhuom", "h&e", "stained", "patches_he", "trainb", "valb")
    for part in dir_parts:
        has_tho = any(tok in part for tok in tho_substrings)
        has_he = any(tok in part for tok in he_substrings) or bool(re.search(r"(?:^|[_\-\s])(he|gt)(?:$|[_\-\s])", part))
        if has_tho and not has_he:
            return "tho"
        if has_he and not has_tho:
            return "he"

    stem_norm = _strip_accents(file_path.stem)
    if any(tok in stem_norm for tok in ("tho", "unstained", "chua_nhuom")):
        return "tho"
    if any(tok in stem_norm for tok in ("nhuom", "stained", "he_gt")) or re.search(r"(?:^|[_\-])he(?:$|[_\-])", stem_norm):
        return "he"

    # Clinical patient cohort convention (e.g. 4X/1988-YCT26/1988-YCT26_A vs 1988-YCT26_THO_A):
    # Inside a patient folder (matching *-YCT* or containing sibling *_THO* subfolders),
    # subfolders without "tho"/"unstained" are H&E stained ("he").
    for part in dir_parts:
        if "yct" in part or re.search(r"\d{3,5}[\-_]", part):
            return "he"
    try:
        parent_dir = file_path.parent
        grandparent_dir = parent_dir.parent
        if grandparent_dir.is_dir():
            siblings = [_strip_accents(p.name) for p in grandparent_dir.iterdir() if p.is_dir()]
            if any("tho" in s or "chua_nhuom" in s for s in siblings):
                return "he"
    except OSError:
        pass
    return None


def _detect_explicit_split(file_path: Path, root: Path) -> Optional[str]:
    """Return 'train' or 'val' if path explicitly resides in a split directory."""
    try:
        rel_parts = [_strip_accents(p) for p in file_path.relative_to(root).parts[:-1]]
    except ValueError:
        rel_parts = [_strip_accents(p) for p in file_path.parts[:-1]]
    for part in rel_parts:
        if part in {"train", "traina", "trainb", "training"}:
            return "train"
        if part in {"val", "vala", "valb", "validation", "test", "testa", "testb"}:
            return "val"
    return None


def _load_image_m11(path: Path) -> torch.Tensor:
    """Load an image using pure PIL/NumPy into float32 (3, H, W) tensor in [-1, 1]."""
    with Image.open(path) as img:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr_f = arr.astype(np.float32)
            scale = 65535.0 if (arr.dtype == np.uint16 or float(arr_f.max()) > 255.0) else 255.0
            arr_01 = np.repeat((arr_f / scale)[..., None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[:, :, :3]
            arr_f = rgb.astype(np.float32)
            scale = 65535.0 if (rgb.dtype == np.uint16 or float(arr_f.max()) > 255.0) else 255.0
            arr_01 = arr_f / scale
            if arr.shape[2] == 4:
                alpha = arr[:, :, 3:4].astype(np.float32) / scale
                arr_01 = arr_01 * alpha + _SLIDE_WHITE_01 * (1.0 - alpha)
        else:
            rgb_img = img.convert("RGB")
            arr_01 = np.asarray(rgb_img, dtype=np.float32) / 255.0

    arr_01 = np.clip(arr_01, 0.0, 1.0)
    tensor_01 = torch.from_numpy(np.ascontiguousarray(arr_01.transpose(2, 0, 1)))
    return tensor_01 * 2.0 - 1.0


def _random_d4_augment(tensor: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Apply lossless D4 flip / 90-degree rotation with zero interpolation."""
    if rng.random() < 0.5:
        tensor = torch.flip(tensor, dims=[-1])
    if rng.random() < 0.5:
        tensor = torch.flip(tensor, dims=[-2])
    k_rot = rng.randint(0, 3)
    if k_rot > 0:
        tensor = torch.rot90(tensor, k=k_rot, dims=(-2, -1))
    return tensor


def _crop_multiple_of_32(img_m11: torch.Tensor) -> torch.Tensor:
    """Center-crop (3, H, W) tensor to largest multiples of 32 without resizing."""
    _, h, w = img_m11.shape
    if h < 32 or w < 32:
        img_m11 = _pad_to_min_size(img_m11.unsqueeze(0), 32).squeeze(0)
        _, h, w = img_m11.shape
    target_h = (h // 32) * 32
    target_w = (w // 32) * 32
    top = (h - target_h) // 2
    left = (w - target_w) // 2
    return img_m11[:, top : top + target_h, left : left + target_w]


class UnpairedTissuePatchDataset(Dataset):
    """Unpaired 1:1 native-resolution dataset for THÔ -> H&E virtual staining.

    Supports both clinical ``4X_SORTED`` / ``10X_SORTED`` cohort hierarchies
    (recursive ``THÔ`` / ``NHUỘM`` discovery) and standard ``trainA``/``trainB``
    or ``THO``/``HE`` directories. Enforces strict magnification matching
    (``4X`` THÔ <-> ``4X`` H&E, ``10X`` THÔ <-> ``10X`` H&E).
    """

    def __init__(
        self,
        data_root: Union[str, Path, Sequence[Union[str, Path]]],
        phase: str = "train",
        crop_size: int = 512,
        val_fraction: float = 0.15,
        num_candidates: int = 16,
        max_gt_retries: int = 8,
        max_samples_per_mag: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if phase not in ("train", "val"):
            raise ValueError(f"phase must be 'train' or 'val', got {phase!r}")

        if isinstance(data_root, (str, Path)):
            self.data_roots = [Path(data_root)]
        else:
            self.data_roots = [Path(p) for p in data_root]

        self.phase = phase
        self.crop_size = int(crop_size)
        self.val_fraction = float(val_fraction)
        self.num_candidates = int(num_candidates)
        self.max_gt_retries = int(max_gt_retries)
        self.max_samples_per_mag = int(max_samples_per_mag)
        self.seed = int(seed)
        self._rng = random.Random(self.seed + (0 if phase == "train" else 10_007))

        self.tho_by_mag: Dict[str, List[Path]] = {}
        self.he_by_mag: Dict[str, List[Path]] = {}
        self.samples: List[Tuple[Path, str]] = []
        self._discover_and_pair()
        self.set_epoch(1)

    def set_epoch(self, epoch: int) -> None:
        """Rebuild active sample list per epoch with balanced magnifications."""
        self.samples.clear()
        if not self.tho_by_mag:
            return
        if self.phase == "val":
            # Interleave magnifications (e.g. 4X, 10X, 4X, 10X) so val panels show all magnifications
            mag_keys = sorted(self.tho_by_mag.keys())
            max_len = max(len(self.tho_by_mag[m]) for m in mag_keys)
            for i in range(max_len):
                for m in mag_keys:
                    pool = self.tho_by_mag[m]
                    if i < len(pool):
                        self.samples.append((pool[i], m))
            return

        ep_rng = random.Random(self.seed + int(epoch) * 997)
        for mag in sorted(self.tho_by_mag.keys()):
            pool = list(self.tho_by_mag[mag])
            if self.max_samples_per_mag > 0 and len(pool) > self.max_samples_per_mag:
                ep_rng.shuffle(pool)
                pool = pool[: self.max_samples_per_mag]
            for p in pool:
                self.samples.append((p, mag))

    def _discover_and_pair(self) -> None:
        """Scan roots recursively and build magnification-isolated domain pools."""
        discovered: List[Tuple[Path, str, str, Optional[str]]] = []
        seen: set = set()

        for root in self.data_roots:
            if not root.is_dir():
                continue
            for cur_dir, dirs, files in os.walk(root):
                dirs[:] = sorted(
                    d for d in dirs if not d.startswith(".") and d.lower() not in _SKIP_DIR_NAMES
                )
                for fn in sorted(files):
                    if fn.startswith("."):
                        continue
                    path = Path(cur_dir) / fn
                    if path.suffix.lower() not in VALID_IMAGE_EXTS:
                        continue
                    resolved = str(path.resolve())
                    if resolved in seen:
                        continue
                    domain = _classify_domain(path, root)
                    if domain is None:
                        continue
                    seen.add(resolved)
                    mag = _detect_magnification_tag(path, self.data_roots)
                    explicit_split = _detect_explicit_split(path, root)
                    discovered.append((path, domain, mag, explicit_split))

        has_explicit_train = any(sp == "train" for _, _, _, sp in discovered)
        has_explicit_val = any(sp == "val" for _, _, _, sp in discovered)

        # Group by (mag, domain)
        grouped: Dict[str, Dict[str, List[Tuple[Path, Optional[str]]]]] = {}
        for path, domain, mag, split_tag in discovered:
            grouped.setdefault(mag, {"tho": [], "he": []})[domain].append((path, split_tag))

        for mag, buckets in sorted(grouped.items()):
            tho_all = sorted(buckets["tho"], key=lambda item: str(item[0]))
            he_all = sorted(buckets["he"], key=lambda item: str(item[0]))
            if not tho_all or not he_all:
                continue

            if has_explicit_train and has_explicit_val:
                tho_sel = [p for p, sp in tho_all if sp == self.phase]
                he_sel = [p for p, sp in he_all if sp == self.phase]
            elif has_explicit_train and self.phase == "train":
                tho_sel = [p for p, sp in tho_all if sp in ("train", None)]
                he_sel = [p for p, sp in he_all if sp in ("train", None)]
            else:
                tho_sel = self._split_deterministic([p for p, _ in tho_all])
                he_sel = self._split_deterministic([p for p, _ in he_all])

            if not tho_sel or not he_sel:
                continue
            self.tho_by_mag[mag] = tho_sel
            self.he_by_mag[mag] = he_sel
            for p in tho_sel:
                self.samples.append((p, mag))

    def _split_deterministic(self, paths: List[Path]) -> List[Path]:
        """Split sorted paths deterministically into train vs val subsets."""
        if len(paths) == 1:
            return paths
        n_val = max(1, int(round(len(paths) * self.val_fraction)))
        n_val = min(n_val, len(paths) - 1)
        indices = list(range(len(paths)))
        split_rng = random.Random(self.seed)
        split_rng.shuffle(indices)
        val_idx_set = set(indices[:n_val])
        if self.phase == "val":
            return [paths[i] for i in sorted(val_idx_set)]
        return [paths[i] for i in range(len(paths)) if i not in val_idx_set]

    def __len__(self) -> int:
        return len(self.samples)

    def _fast_fullfov_tissue_frac(self, img_m11: torch.Tensor, is_gt: bool) -> Tuple[float, bool]:
        """Compute tissue fraction on an 8x thumbnail for fast Full-FOV slide filtering."""
        x_01 = (img_m11.unsqueeze(0).float() * 0.5 + 0.5).clamp(0.0, 1.0)
        if min(x_01.shape[-2], x_01.shape[-1]) >= 512:
            x_01 = F.avg_pool2d(x_01, kernel_size=8, stride=8)
        if is_gt:
            _, m_gt, valid_gt = normalize_gt_and_extract_chromatic_mask(x_01)
            return float(m_gt.mean().item()), bool(valid_gt.item())
        _, m_t = compute_clean_tissue_and_glass_masks(x_01)
        frac = float(m_t.mean().item())
        return frac, (frac >= 0.15)

    def _sample_gt_patch(
        self,
        he_pool: List[Path],
        deterministic_idx: int,
    ) -> Tuple[torch.Tensor, Path, float]:
        """Sample a tissue-rich GT crop or Full-FOV slide from the same-magnification H&E pool."""
        if self.phase == "val":
            gt_path = he_pool[deterministic_idx % len(he_pool)]
            gt_full = _load_image_m11(gt_path)
            if self.crop_size <= 0:
                gt_crop = _crop_multiple_of_32(gt_full)
                gt_frac, _ = self._fast_fullfov_tissue_frac(gt_crop, is_gt=True)
                return gt_crop, gt_path, gt_frac
            gt_crop, gt_frac = sample_tissue_dense_crop(
                gt_full,
                crop_size=self.crop_size,
                is_gt=True,
                num_candidates=self.num_candidates,
                rng=random.Random(self.seed + deterministic_idx),
            )
            return gt_crop, gt_path, gt_frac

        if self.crop_size <= 0:
            best_crop: Optional[torch.Tensor] = None
            best_path = he_pool[0]
            best_frac = -1.0
            for _ in range(max(1, self.max_gt_retries)):
                cand_path = self._rng.choice(he_pool)
                gt_full = _load_image_m11(cand_path)
                crop = _crop_multiple_of_32(gt_full)
                frac, is_valid = self._fast_fullfov_tissue_frac(crop, is_gt=True)
                if frac > best_frac:
                    best_crop = crop
                    best_path = cand_path
                    best_frac = frac
                if is_valid and frac >= 0.25:
                    break
            assert best_crop is not None
            return best_crop, best_path, best_frac

        best_crop = None
        best_path = he_pool[0]
        best_frac = -1.0
        for _ in range(max(1, self.max_gt_retries)):
            cand_path = self._rng.choice(he_pool)
            gt_full = _load_image_m11(cand_path)
            crop, frac = sample_tissue_dense_crop(
                gt_full,
                crop_size=self.crop_size,
                is_gt=True,
                num_candidates=self.num_candidates,
                rng=self._rng,
            )
            _, _, valid_gt = normalize_gt_and_extract_chromatic_mask(
                (crop.unsqueeze(0) * 0.5 + 0.5).clamp(0.0, 1.0)
            )
            if frac > best_frac:
                best_crop = crop
                best_path = cand_path
                best_frac = frac
            if bool(valid_gt.item()) and frac >= 0.45:
                break

        assert best_crop is not None
        return best_crop, best_path, best_frac

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, float]]:
        tho_path, mag = self.samples[idx]
        he_pool = self.he_by_mag[mag]

        tho_full = _load_image_m11(tho_path)
        if self.crop_size <= 0:
            tho_crop = _crop_multiple_of_32(tho_full)
            tho_frac, _ = self._fast_fullfov_tissue_frac(tho_crop, is_gt=False)
            if self.phase == "train":
                if tho_frac < 0.20 and len(self.tho_by_mag[mag]) > 1:
                    for _ in range(3):
                        alt_path = self._rng.choice(self.tho_by_mag[mag])
                        alt_crop = _crop_multiple_of_32(_load_image_m11(alt_path))
                        alt_frac, _ = self._fast_fullfov_tissue_frac(alt_crop, is_gt=False)
                        if alt_frac > tho_frac:
                            tho_path, tho_crop, tho_frac = alt_path, alt_crop, alt_frac
                        if tho_frac >= 0.30:
                            break
                if self._rng.random() < 0.5:
                    tho_crop = torch.flip(tho_crop, dims=[-1])
                if self._rng.random() < 0.5:
                    tho_crop = torch.flip(tho_crop, dims=[-2])
            if min(tho_crop.shape[-2], tho_crop.shape[-1]) >= 1024:
                # Defer coarse structural envelope to GPU for large Full-FOV frames
                struct_out = torch.empty(0, dtype=torch.float32)
                glass_out = torch.empty(0, dtype=torch.float32)
                tissue_out = torch.empty(0, dtype=torch.float32)
            else:
                struct_3ch, m_glass, m_tissue = extract_coarse_structural_envelope(tho_crop.unsqueeze(0))
                struct_out = struct_3ch.squeeze(0)
                glass_out = m_glass.squeeze(0)
                tissue_out = m_tissue.squeeze(0)
        elif self.phase == "val":
            tho_crop, tho_frac = sample_tissue_dense_crop(
                tho_full,
                crop_size=self.crop_size,
                is_gt=False,
                num_candidates=self.num_candidates,
                rng=random.Random(self.seed + idx),
            )
            struct_3ch, m_glass, m_tissue = extract_coarse_structural_envelope(tho_crop.unsqueeze(0))
            struct_out = struct_3ch.squeeze(0)
            glass_out = m_glass.squeeze(0)
            tissue_out = m_tissue.squeeze(0)
        else:
            tho_crop, tho_frac = sample_tissue_dense_crop(
                tho_full,
                crop_size=self.crop_size,
                is_gt=False,
                num_candidates=self.num_candidates,
                rng=self._rng,
            )
            # Retry another same-mag THÔ slide if current slide is nearly empty glass
            if tho_frac < 0.25 and len(self.tho_by_mag[mag]) > 1:
                for _ in range(3):
                    alt_path = self._rng.choice(self.tho_by_mag[mag])
                    alt_full = _load_image_m11(alt_path)
                    alt_crop, alt_frac = sample_tissue_dense_crop(
                        alt_full,
                        crop_size=self.crop_size,
                        is_gt=False,
                        num_candidates=self.num_candidates,
                        rng=self._rng,
                    )
                    if alt_frac > tho_frac:
                        tho_path, tho_crop, tho_frac = alt_path, alt_crop, alt_frac
                    if tho_frac >= 0.45:
                        break
            tho_crop = _random_d4_augment(tho_crop, self._rng)
            struct_3ch, m_glass, m_tissue = extract_coarse_structural_envelope(tho_crop.unsqueeze(0))
            struct_out = struct_3ch.squeeze(0)
            glass_out = m_glass.squeeze(0)
            tissue_out = m_tissue.squeeze(0)

        gt_crop, gt_path, gt_frac = self._sample_gt_patch(he_pool, idx)
        if self.phase == "train":
            if self.crop_size <= 0:
                if self._rng.random() < 0.5:
                    gt_crop = torch.flip(gt_crop, dims=[-1])
                if self._rng.random() < 0.5:
                    gt_crop = torch.flip(gt_crop, dims=[-2])
            else:
                gt_crop = _random_d4_augment(gt_crop, self._rng)

        return {
            "input": tho_crop,
            "gt": gt_crop,
            "struct": struct_out,
            "m_glass": glass_out,
            "m_tissue": tissue_out,
            "mag": mag,
            "input_path": str(tho_path),
            "gt_path": str(gt_path),
            "input_tissue_frac": float(tho_frac),
            "gt_tissue_frac": float(gt_frac),
        }
