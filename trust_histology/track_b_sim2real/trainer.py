"""Standalone Colab GPU & CPU Smoke Trainer for Track B (`BioSim2Real-PanopticNet`).

Orchestrates both stages cleanly:
- Stage 1 (`PR-DegradNet v2` Calibration): Trains anti-steganographic optical de-stainer against
  real CTUMP `THO` frames via 2D-FFT Log-PSD, Tissue-Stratified Patch-SWD, and Spectral Haar
  PatchGAN, logging steganography fragility drop (`<= 0.030` gate) and native 1:1 `LapVar`.
- Stage 2 (`BioSim2Real-PanopticNet` Closed-Loop Co-Learning): Freezes `PR-DegradNet v2` to
  generate `0.00-px` `(Unstained_Sim, Real_HE, 6-Class_Nuclei, Gland_Masks)` pairs + hard
  negative controls (`ghost_crypt`, `anucleate_rbc`, `defocus_oob`), jointly trained with real
  CTUMP unstained slides (`MATCH` MC-dropout topo-consistency + `3x3` `MVO-Equiv` physical
  overlap equivariance + real H&E Patch-SWD) and closed-loop `CompactHEPanopticTeacher` gradients.

CLI Usage (Colab GPU or local `<3s` CPU smoke test):
    python3 -m track_b_sim2real.trainer --smoke-test --out-dir /tmp/track_b_smoke
    python3 -m track_b_sim2real.trainer --data-root /content/data --out-dir /content/out --mag 10X --iters 15000
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import concurrent.futures
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

from trust_histology.common.foundation_r3gan import (
    OrthogonalPathologyProjectedDiscriminator,
    PatchSampleMLP,
    R3GANFoundationLossEngine,
    _select_cuda_amp_dtype,
    compute_multilayer_patchnce,
    ensure_spectral_norm_initialized,
    estimate_batch_native_i0,
    layer_selective_wiseft_blend,
)

from .losses import (
    DifferentiableBettiGlandLoss,
    EvidentialDirichletLoss,
    HeteroscedasticBeerLambertODLoss,
    HoVerNeXtInstanceLoss,
    MATCHTopoConsistencyLoss,
    MultiScale2DChromaticPatchSWDLoss,
    MultiViewOverlapEquivarianceLoss,
    PanopticTwoToneChromaticCouplingLoss,
    RealDomainNuclearSelfTrainingLoss,
    SoftDeadzoneBeerLambertChromatinLoss,
    TissueStratifiedPatchSWDLoss,
    compute_2d_fft_log_psd_loss,
    compute_four_way_panoptic_audit,
    compute_stage1_contrast_loss,
    stage1_critic_hinge_loss,
    stage1_gen_hinge_loss,
)
from .models import BioSim2RealPanopticNet, CompactHEPanopticTeacher, warp_feature_homography_3x3
from .optics_sim2real import (
    CTUMP_OPTICS_PROFILES,
    CTUMP_WHITE_BALANCED_I0,
    MKTV8ForwardPhysics,
    PRDegradNetV2,
    SpectralHaarPatchCritic,
    SyntheticNegativeControlSynthesizer,
    align_sim2real_contrast_hp_torch,
    beer_lambert_render_torch,
    beer_lambert_unmix_torch,
    compute_local_clean_glass_mask,
    compute_native_laplacian_var,
    estimate_adaptive_tissue_mask,
    run_steganography_audit,
    white_balance_he_torch,
)


VALID_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
PUBLIC_GI_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
CRC9_CLASSES: Tuple[str, ...] = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
_STEP_CKPT_RE = re.compile(r"track_b_step_(\d+)\.pt$")


def _host_ram_gib() -> float:
    """Return total host RAM in GiB (used to guard 12.7 GiB Standard T4 VMs against Host-RAM OOM)."""
    try:
        import psutil

        return float(psutil.virtual_memory().total) / float(1024 ** 3)
    except Exception:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return float(line.split()[1]) / float(1024 * 1024)
    except Exception:
        pass
    return 16.0


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_hv_maps(inst_map: np.ndarray) -> np.ndarray:
    """Compute HoVer-Net horizontal & vertical normalized center-of-mass maps `(2, H, W)` in `[-1, 1]`."""
    h, w = inst_map.shape
    hv = np.zeros((2, h, w), dtype=np.float32)
    fg_ys, fg_xs = np.nonzero(inst_map > 0)
    if fg_ys.size == 0:
        return hv
    oids = inst_map[fg_ys, fg_xs].astype(np.int64, copy=False)
    max_id = int(oids.max())
    counts = np.bincount(oids, minlength=max_id + 1)
    xs_f = fg_xs.astype(np.float64)
    ys_f = fg_ys.astype(np.float64)
    sum_x = np.bincount(oids, weights=xs_f, minlength=max_id + 1)
    sum_y = np.bincount(oids, weights=ys_f, minlength=max_id + 1)
    denom = np.maximum(counts, 1)
    cx = (sum_x / denom)[oids]
    cy = (sum_y / denom)[oids]
    dx = (xs_f - cx).astype(np.float32)
    dy = (ys_f - cy).astype(np.float32)
    max_dx = np.zeros(max_id + 1, dtype=np.float32)
    max_dy = np.zeros(max_id + 1, dtype=np.float32)
    np.maximum.at(max_dx, oids, np.abs(dx))
    np.maximum.at(max_dy, oids, np.abs(dy))
    hv[0, fg_ys, fg_xs] = dx / np.maximum(max_dx[oids], 1.0)
    hv[1, fg_ys, fg_xs] = dy / np.maximum(max_dy[oids], 1.0)
    return hv


def _get_numpy_stain_pinv(magnification: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return normalized Beer-Lambert `(V [3x2], V_pinv [2x3])` in float32 for fast CPU unmixing."""
    mag = magnification.upper().strip()
    prof = CTUMP_OPTICS_PROFILES.get(mag, CTUMP_OPTICS_PROFILES["10X"])
    v_h = np.asarray(prof["v_h"], dtype=np.float32)
    v_e = np.asarray(prof["v_e"], dtype=np.float32)
    v_h = v_h / max(float(np.linalg.norm(v_h)), 1e-6)
    v_e = v_e / max(float(np.linalg.norm(v_e)), 1e-6)
    V = np.stack([v_h, v_e], axis=1)  # (3, 2)
    gram = V.T @ V + 1e-6 * np.eye(2, dtype=np.float32)
    V_pinv = np.linalg.solve(gram, V.T).astype(np.float32)  # (2, 3)
    return V, V_pinv


def _unmix_he_numpy(
    he_rgb_01_hwc: np.ndarray,
    V: np.ndarray,
    V_pinv: np.ndarray,
    min_i0: float = 0.84,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast NumPy Beer-Lambert stain unmixing `(H, W, 3) [0,1] -> (C_H, C_E)` float32."""
    x = np.clip(he_rgb_01_hwc, 0.0, 1.0).astype(np.float32, copy=False)
    q95 = np.percentile(x.reshape(-1, 3), 95, axis=0).astype(np.float32)
    i0_ref = np.clip(np.maximum(q95, min_i0), 0.65, 0.99).reshape(1, 1, 3)
    od = np.maximum(-np.log10((x + 0.05) / (i0_ref + 0.05)), 0.0).astype(np.float32)
    conc = np.tensordot(od, V_pinv.T, axes=([2], [0]))
    c_h = np.maximum(conc[..., 0], 0.0)
    c_e = np.maximum(conc[..., 1], 0.0)
    dot_h = np.maximum(np.tensordot(od, V[:, 0], axes=([2], [0])), 0.0)
    dot_e = np.maximum(np.tensordot(od, V[:, 1], axes=([2], [0])), 0.0)
    c_h = np.where(c_e <= 1e-6, dot_h, c_h)
    c_e = np.where(c_h <= 1e-6, dot_e, c_e)
    return c_h, c_e


def _extract_hematoxylin_nuclei_watershed(
    c_h: np.ndarray,
    c_e: np.ndarray,
    min_ch: float = 0.26,
    min_area: int = 6,
    max_area: int = 1200,
) -> np.ndarray:
    """Beer-Lambert Hematoxylin Otsu + distance-transform watershed nuclear instance segmentation."""
    h, w = c_h.shape
    scale = max(float(np.percentile(c_h, 99.5)), 0.45)
    ch_u8 = np.clip((c_h / scale) * 255.0, 0.0, 255.0).astype(np.uint8)
    ch_blur = cv2.GaussianBlur(ch_u8, (3, 3), 0)
    thr_otsu, _ = cv2.threshold(ch_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    eff_thr = max(int(thr_otsu), 70)
    fg = ((ch_blur >= eff_thr) & (c_h >= min_ch) & (c_h > 0.55 * c_e)).astype(np.uint8)
    if int(fg.sum()) < min_area:
        return np.zeros((h, w), dtype=np.int32)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
    if int(fg.sum()) < min_area:
        return np.zeros((h, w), dtype=np.int32)

    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    dil = cv2.dilate(dist, np.ones((5, 5), dtype=np.uint8))
    peaks = ((dist >= 1.2) & (dist >= dil - 1e-5) & (fg > 0)).astype(np.uint8)

    n_seeds, seed_cc = cv2.connectedComponents(peaks, connectivity=8)
    # Preserve small valid isolated nuclear components that fell below dist >= 1.2 (e.g., small lymphocytes).
    n_fg, fg_cc = cv2.connectedComponents(fg, connectivity=4)
    if n_fg > 1:
        has_seed = np.zeros(n_fg, dtype=bool)
        if n_seeds > 1:
            seeded_fg_ids = np.unique(fg_cc[seed_cc > 0])
            has_seed[seeded_fg_ids] = True
        fg_areas = np.bincount(fg_cc.ravel(), minlength=n_fg)
        next_seed = n_seeds
        for fid in range(1, n_fg):
            if not has_seed[fid] and min_area <= fg_areas[fid] <= 320:
                seed_cc[fg_cc == fid] = next_seed
                next_seed += 1
        n_seeds = next_seed

    if n_seeds <= 1:
        return np.zeros((h, w), dtype=np.int32)

    markers = np.zeros((h, w), dtype=np.int32)
    markers[fg == 0] = 1
    markers[seed_cc > 0] = seed_cc[seed_cc > 0] + 1
    inv_bgr = cv2.cvtColor(255 - ch_blur, cv2.COLOR_GRAY2BGR)
    cv2.watershed(inv_bgr, markers)

    raw_inst = np.where((markers >= 2) & (fg > 0), markers - 1, 0).astype(np.int32)
    max_id = int(raw_inst.max())
    if max_id == 0:
        return raw_inst
    areas = np.bincount(raw_inst.ravel(), minlength=max_id + 1)
    valid = (areas >= min_area) & (areas <= max_area)
    valid[0] = False
    lut = np.zeros(max_id + 1, dtype=np.int32)
    valid_ids = np.nonzero(valid)[0]
    if valid_ids.size == 0:
        return np.zeros((h, w), dtype=np.int32)
    lut[valid_ids] = np.arange(1, valid_ids.size + 1, dtype=np.int32)
    return lut[raw_inst]


def _compact_relabel_area_filter(
    inst_map: np.ndarray,
    min_area: int = 4,
    max_area: int = 320,
) -> np.ndarray:
    """Filter downsampled instance IDs by 10X pixel area bounds and compact-relabel `1..K`."""
    raw = np.asarray(inst_map, dtype=np.int32)
    max_id = int(raw.max())
    if max_id <= 0:
        return np.zeros(raw.shape, dtype=np.int32)
    areas = np.bincount(raw.ravel(), minlength=max_id + 1)
    valid = (areas >= int(min_area)) & (areas <= int(max_area))
    valid[0] = False
    valid_ids = np.nonzero(valid)[0]
    if valid_ids.size == 0:
        return np.zeros(raw.shape, dtype=np.int32)
    lut = np.zeros(max_id + 1, dtype=np.int32)
    lut[valid_ids] = np.arange(1, valid_ids.size + 1, dtype=np.int32)
    return lut[raw]


def _build_crossfaded_mosaic(
    tiles: Sequence[np.ndarray],
    grid_side: int = 2,
    blend_px: int = 16,
) -> np.ndarray:
    """Build a `(grid_side x grid_side)` seamless cross-faded mosaic from equal-sized RGB tiles.

    Eliminates hard synthetic seam edges (which would otherwise trigger false phase-gradient rims
    in `MKTV8ForwardPhysics`) so 20X `224x224` CRC tiles can be downsampled `0.5x` via `INTER_AREA`
    without EVER upscaling `224 -> 256`!
    """
    g = max(1, int(grid_side))
    th, tw = tiles[0].shape[:2]
    b = max(0, min(int(blend_px), th // 4, tw // 4))
    step_y = th - b
    step_x = tw - b
    out_h = th + (g - 1) * step_y
    out_w = tw + (g - 1) * step_x
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    w_acc = np.zeros((out_h, out_w, 1), dtype=np.float32)

    wy = np.ones((th,), dtype=np.float32)
    wx = np.ones((tw,), dtype=np.float32)
    if b > 0:
        ramp = np.linspace(0.0, 1.0, b + 2, dtype=np.float32)[1:-1]
        wy[:b] = ramp
        wy[-b:] = ramp[::-1]
        wx[:b] = ramp
        wx[-b:] = ramp[::-1]
    weight_2d = np.outer(wy, wx)[..., None]

    for r in range(g):
        for c in range(g):
            t_arr = tiles[r * g + c].astype(np.float32)
            if t_arr.shape[:2] != (th, tw):
                t_arr = cv2.resize(t_arr, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
            # Keep outer borders at full weight 1.0; only feather interior overlap seams.
            w_tile = weight_2d.copy()
            if b > 0:
                if r == 0:
                    w_tile[:b, :, :] = 1.0
                if r == g - 1:
                    w_tile[-b:, :, :] = 1.0
                if c == 0:
                    w_tile[:, :b, :] = 1.0
                if c == g - 1:
                    w_tile[:, -b:, :] = 1.0
            y0 = r * step_y
            x0 = c * step_x
            acc[y0 : y0 + th, x0 : x0 + tw] += t_arr * w_tile
            w_acc[y0 : y0 + th, x0 : x0 + tw] += w_tile
    out = acc / np.maximum(w_acc, 1e-6)
    return np.ascontiguousarray(np.clip(np.round(out), 0.0, 255.0).astype(np.uint8))


def _apply_d4_aug(
    img: np.ndarray,
    rng: np.random.Generator,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Random dihedral D4 flip + 90-deg rotation applied identically to image & optional mask."""
    k = int(rng.integers(0, 4))
    flip_h = bool(rng.integers(0, 2))
    flip_v = bool(rng.integers(0, 2))
    out_img = np.rot90(img, k) if k else img
    out_mask = (np.rot90(mask, k) if k else mask) if mask is not None else None
    if flip_h:
        out_img = out_img[:, ::-1]
        if out_mask is not None:
            out_mask = out_mask[:, ::-1]
    if flip_v:
        out_img = out_img[::-1, :]
        if out_mask is not None:
            out_mask = out_mask[::-1, :]
    out_img = np.ascontiguousarray(out_img)
    out_mask = np.ascontiguousarray(out_mask) if out_mask is not None else None
    return out_img, out_mask


class RealPublicGIPanopticSampler:
    """Fast RAM-cached sampler for real public human GI H&E datasets (`GlaS` + `CRC-VAL-HE-7K`).

    - **GlaS**: Loads real colonic H&E images + exact ground-truth gland instance masks (`*_anno.bmp`),
      extracting topologically enclosed `(gland_interior, gland_lumen, gland_wall)`, Beer-Lambert
      Hematoxylin Otsu/watershed nuclear instances & HoVer maps, and glandular/stromal cell priors.
    - **CRC-VAL-HE-7K**: Loads real 9-class human colorectal H&E patches mapped to biophysically
      grounded cellular/tissue priors (`LYM -> lymphocyte`, `MUC/TUM/NORM -> epithelial+gland`,
      `STR/MUS -> connective`, `DEB/ADI/BACK -> negative/stroma`).
    """

    def __init__(
        self,
        public_gi_root: Optional[str],
        magnification: str = "10X",
        patch_size: int = 256,
        seed: int = 2026,
        max_cache_bytes: Optional[int] = None,
    ) -> None:
        self.magnification = magnification.upper().strip()
        self.patch_size = int(patch_size)
        self.V, self.V_pinv = _get_numpy_stain_pinv(self.magnification)
        self.glas_pairs: List[Tuple[Path, Path]] = []
        self.crc_by_class: Dict[str, List[Path]] = {}
        self.crc_classes: List[str] = []
        if max_cache_bytes is None:
            ram_gib = _host_ram_gib()
            if ram_gib >= 48.0:
                eff_cache = 4 * (1024 ** 3)
            elif ram_gib >= 24.0:
                eff_cache = 1 * (1024 ** 3)
            else:
                eff_cache = 0
        else:
            eff_cache = max(0, int(max_cache_bytes))
        self._rgb_cache = _BoundedUInt8FrameCache(max_bytes=eff_cache)
        self._anno_lock = threading.Lock()
        self._anno_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._anno_used_bytes = 0
        self._anno_max_bytes = 0 if eff_cache <= 0 else max(64 * 1024 * 1024, eff_cache // 4)
        self._crc_total = 0

        if public_gi_root is not None:
            root = Path(public_gi_root)
            if root.is_dir():
                self._index_directory(root)

    def _index_directory(self, root: Path) -> None:
        crc_set = set(CRC9_CLASSES)
        seen_glas: Set[str] = set()
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if p.name.startswith(".") or "__MACOSX" in p.parts:
                continue
            ext = p.suffix.lower()
            if ext not in PUBLIC_GI_IMAGE_EXTS:
                continue
            stem_low = p.stem.lower()
            # 1. Check GlaS paired `(image, *_anno)` masks.
            if stem_low.endswith("_anno"):
                continue
            for anno_ext in (ext, ".bmp", ".png"):
                cand_anno = p.with_name(f"{p.stem}_anno{anno_ext}")
                if cand_anno.is_file():
                    key = str(p.resolve())
                    if key not in seen_glas:
                        self.glas_pairs.append((p, cand_anno))
                        seen_glas.add(key)
                    break
            else:
                # 2. Check CRC-VAL-HE-7K 9-class folder layout (parent folder is class code).
                parent_up = p.parent.name.upper().strip()
                if parent_up in crc_set:
                    self.crc_by_class.setdefault(parent_up, []).append(p)
                    self._crc_total += 1
        self.crc_classes = sorted(self.crc_by_class.keys())

    @property
    def has_glas(self) -> bool:
        return len(self.glas_pairs) > 0

    @property
    def has_crc(self) -> bool:
        return self._crc_total > 0

    @property
    def has_real_data(self) -> bool:
        return self.has_glas or self.has_crc

    def summary(self) -> Dict[str, object]:
        return {
            "glas_pairs": len(self.glas_pairs),
            "crc_patches": self._crc_total,
            "crc_classes": self.crc_classes,
            "has_real_data": self.has_real_data,
        }

    def _get_anno_mask(self, path: Path) -> np.ndarray:
        key = str(path)
        if self._anno_max_bytes > 0:
            with self._anno_lock:
                hit = self._anno_cache.get(key)
                if hit is not None:
                    self._anno_cache.move_to_end(key)
                    return hit
        raw = cv2.imread(key, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Could not read GlaS annotation mask: {path}")
        if raw.ndim == 3:
            raw = raw[..., 0]
        arr = np.ascontiguousarray(raw.astype(np.int32))
        if self._anno_max_bytes > 0 and arr.nbytes <= self._anno_max_bytes // 2:
            with self._anno_lock:
                if key not in self._anno_cache:
                    while self._anno_cache and (self._anno_used_bytes + arr.nbytes > self._anno_max_bytes):
                        _, old = self._anno_cache.popitem(last=False)
                        self._anno_used_bytes = max(0, self._anno_used_bytes - old.nbytes)
                    self._anno_cache[key] = arr
                    self._anno_used_bytes += arr.nbytes
        return arr

    def _assign_glas_cell_types(
        self,
        inst_map: np.ndarray,
        gland_interior: np.ndarray,
        c_h: np.ndarray,
        c_e: np.ndarray,
    ) -> np.ndarray:
        """Assign biophysically grounded 6-class priors to scale-aligned 10X GlaS nuclei in one pass."""
        ct_map = np.zeros(inst_map.shape, dtype=np.int64)
        fg_ys, fg_xs = np.nonzero(inst_map > 0)
        if fg_ys.size == 0:
            return ct_map
        oids = inst_map[fg_ys, fg_xs].astype(np.int64, copy=False)
        max_id = int(oids.max())
        areas = np.bincount(oids, minlength=max_id + 1)
        in_gland = np.bincount(
            oids, weights=(gland_interior[fg_ys, fg_xs] > 0.5).astype(np.float64), minlength=max_id + 1
        )
        sum_ch = np.bincount(oids, weights=c_h[fg_ys, fg_xs].astype(np.float64), minlength=max_id + 1)
        sum_ce = np.bincount(oids, weights=c_e[fg_ys, fg_xs].astype(np.float64), minlength=max_id + 1)

        min_x = np.full(max_id + 1, inst_map.shape[1], dtype=np.int32)
        max_x = np.zeros(max_id + 1, dtype=np.int32)
        min_y = np.full(max_id + 1, inst_map.shape[0], dtype=np.int32)
        max_y = np.zeros(max_id + 1, dtype=np.int32)
        np.minimum.at(min_x, oids, fg_xs)
        np.maximum.at(max_x, oids, fg_xs)
        np.minimum.at(min_y, oids, fg_ys)
        np.maximum.at(max_y, oids, fg_ys)

        denom = np.maximum(areas, 1).astype(np.float64)
        gland_frac = in_gland / denom
        mean_ch = sum_ch / denom
        mean_ce = sum_ce / denom
        bw = np.maximum(max_x - min_x + 1, 1).astype(np.float64)
        bh = np.maximum(max_y - min_y + 1, 1).astype(np.float64)
        aspect = np.maximum(bw / bh, bh / bw)

        cls_lut = np.zeros(max_id + 1, dtype=np.int64)
        # Default stromal nuclei -> plasma (3), refined by morphology & chromatin:
        cls_lut[1:] = 3
        # Connective/fibroblast: elongated spindle or lower hematoxylin density.
        cls_lut[(aspect > 1.75) | (mean_ch < 0.42)] = 4
        # Lymphocyte: compact, round, hyperchromatic stromal nucleus (Wave-5 10X area <= 22 px^2, 0.25x 20X).
        lym_max_area = 22 if self.magnification == "10X" else 60
        cls_lut[(areas <= lym_max_area) & (mean_ch >= 0.48) & (aspect <= 1.65)] = 2
        # Eosinophil: strong eosinophilic cytoplasmic signal around stromal nucleus.
        cls_lut[(mean_ce > 0.65) & (aspect <= 1.65) & (gland_frac < 0.35)] = 6
        # Epithelial: nuclei residing inside exact Warwick GlaS ground-truth glands!
        cls_lut[gland_frac >= 0.35] = 1
        cls_lut[0] = 0
        return cls_lut[inst_map]

    def _sample_glas(self, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        img_path, anno_path = self.glas_pairs[int(rng.integers(0, len(self.glas_pairs)))]
        rgb_u8 = self._rgb_cache.get_rgb_u8(img_path)
        anno = self._get_anno_mask(anno_path)
        h, w = rgb_u8.shape[:2]
        if anno.shape[:2] != (h, w):
            anno = cv2.resize(anno, (w, h), interpolation=cv2.INTER_NEAREST)

        ps = self.patch_size
        # Wave-5 exact 0.5x physical scale alignment (20X 0.50 um/px -> 10X 0.85-1.00 um/px):
        # Sample kappa in [1.65, min(2.15, min(H, W) / P)], extract 20X watershed nuclei FIRST
        # while adjacent epithelial nuclei are cleanly separated, then downsample RGB via anti-aliased
        # INTER_AREA and masks/instances via INTER_NEAREST, and recompute exact 10X HV maps!
        max_side = min(h, w)
        is_downscaled = False
        if max_side >= ps:
            max_kappa = min(2.15, max_side / float(ps))
            min_kappa = min(1.65, max_kappa)
            kappa = float(rng.uniform(min_kappa, max_kappa)) if max_kappa > min_kappa + 1e-4 else max_kappa
            src_ps = max(ps, min(int(round(ps * kappa)), max_side))
            y0 = int(rng.integers(0, h - src_ps + 1))
            x0 = int(rng.integers(0, w - src_ps + 1))
            crop_rgb_src = rgb_u8[y0 : y0 + src_ps, x0 : x0 + src_ps]
            crop_anno_src = anno[y0 : y0 + src_ps, x0 : x0 + src_ps]
            is_downscaled = src_ps > int(round(ps * 1.15))
        else:
            crop_rgb_src = rgb_u8
            crop_anno_src = anno

        crop_rgb_src, crop_anno_src = _apply_d4_aug(crop_rgb_src, rng, crop_anno_src)
        assert crop_anno_src is not None

        # Step A: Extract discrete 20X watershed nuclear instances BEFORE 0.5x downsampling!
        he_src_hwc = np.clip(crop_rgb_src.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
        ch_src, ce_src = _unmix_he_numpy(he_src_hwc, self.V, self.V_pinv)
        inst_src = _extract_hematoxylin_nuclei_watershed(ch_src, ce_src)

        # Step B: Anti-aliased INTER_AREA RGB + exact INTER_NEAREST anno/inst downsampling to 10X!
        if crop_rgb_src.shape[:2] != (ps, ps):
            interp_rgb = cv2.INTER_AREA if (crop_rgb_src.shape[0] >= ps and crop_rgb_src.shape[1] >= ps) else cv2.INTER_CUBIC
            crop_rgb = cv2.resize(crop_rgb_src, (ps, ps), interpolation=interp_rgb)
            crop_anno = cv2.resize(crop_anno_src, (ps, ps), interpolation=cv2.INTER_NEAREST)
            inst_raw_10x = cv2.resize(inst_src, (ps, ps), interpolation=cv2.INTER_NEAREST)
            inst_map = _compact_relabel_area_filter(
                inst_raw_10x,
                min_area=4 if is_downscaled else 6,
                max_area=320 if is_downscaled else 1200,
            )
        else:
            crop_rgb = crop_rgb_src
            crop_anno = crop_anno_src
            inst_map = inst_src

        # Step C: Unmix 10X anti-aliased RGB, recompute exact 10X HV maps, and use 10X k3 lumen erosion!
        he_hwc = np.clip(crop_rgb.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
        c_h, c_e = _unmix_he_numpy(he_hwc, self.V, self.V_pinv)

        gland_bin = (crop_anno > 0).astype(np.uint8)
        gland_interior = gland_bin.astype(np.float32)

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tissue_raw = (((c_h + c_e) > 0.08) | (gland_bin > 0)).astype(np.uint8)
        tissue = cv2.morphologyEx(tissue_raw, cv2.MORPH_CLOSE, k5).astype(np.float32)

        hv_map = _compute_hv_maps(inst_map)

        # Topologically enclosed lumen strictly inside 10X-eroded (k3) GT gland boundary so 6-12 px walls stay intact!
        inner_gland = cv2.erode(gland_bin, k3)
        gland_lumen = ((inner_gland > 0) & (c_h < 0.20) & (c_e < 0.26) & (inst_map == 0)).astype(np.float32)
        gland_wall = np.clip(gland_interior - gland_lumen, 0.0, 1.0).astype(np.float32)
        ct_map = self._assign_glas_cell_types(inst_map, gland_interior, c_h, c_e)

        he_chw = np.ascontiguousarray(np.transpose(he_hwc, (2, 0, 1)))
        np_mask = (inst_map > 0).astype(np.float32)[None, ...]
        gland_3ch = np.stack([gland_interior, gland_lumen, gland_wall], axis=0).astype(np.float32)
        return {
            "he_rgb_01": he_chw,
            "inst_map": inst_map,
            "np_mask": np_mask,
            "hv_map": hv_map,
            "ct_label": ct_map,
            "gland_mask": gland_3ch,
            "tissue_mask": tissue[None, ...],
        }

    def _sample_crc(self, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        cls_name = self.crc_classes[int(rng.integers(0, len(self.crc_classes)))]
        paths = self.crc_by_class[cls_name]
        ps = self.patch_size

        # Wave-5 0.5x scale alignment for 20X CRC-VAL-HE-7K (224x224 @ 0.50 um/px):
        # NEVER upscale 224 -> 256! When tiles are >= 128 px (real 20X 224x224 CRC tiles), build a
        # seamless cross-faded 2x2 or 3x3 class-consistent mosaic so source FOV spans [1.70*ps, 2.10*ps]
        # at 20X -> extract 20X watershed nuclei -> INTER_AREA RGB + INTER_NEAREST inst_map downsample
        # to exact 10X (0.88-1.05 um/px) -> recompute 10X HV! (Tiny pre-shrunk test tiles <= 64 px stay 1:1.)
        first_rgb = self._rgb_cache.get_rgb_u8(paths[int(rng.integers(0, len(paths)))])
        th, tw = first_rgb.shape[:2]
        min_side = min(th, tw)
        target_src_hi = int(round(ps * 2.10))
        if min_side >= 128 and min_side < target_src_hi:
            blend_px = min(16, max(4, min_side // 10))
            eff_step = max(8, min_side - blend_px)
            grid_side = 2 if (min_side + eff_step >= int(round(ps * 1.75))) else 3
            tiles_u8: List[np.ndarray] = []
            for ti in range(grid_side * grid_side):
                raw_t = first_rgb if ti == 0 else self._rgb_cache.get_rgb_u8(paths[int(rng.integers(0, len(paths)))])
                aug_t, _ = _apply_d4_aug(raw_t, rng, None)
                tiles_u8.append(aug_t)
            mosaic_u8 = _build_crossfaded_mosaic(tiles_u8, grid_side=grid_side, blend_px=blend_px)
            mh, mw = mosaic_u8.shape[:2]
            max_k = min(2.10, min(mh, mw) / float(ps))
            min_k = min(1.70, max_k)
            kappa = float(rng.uniform(min_k, max_k)) if max_k > min_k + 1e-4 else max_k
            src_ps = max(ps, min(int(round(ps * kappa)), min(mh, mw)))
            y0 = int(rng.integers(0, mh - src_ps + 1))
            x0 = int(rng.integers(0, mw - src_ps + 1))
            crop_rgb_src = mosaic_u8[y0 : y0 + src_ps, x0 : x0 + src_ps]
            is_downscaled = src_ps > int(round(ps * 1.15))
        elif min_side >= target_src_hi:
            max_k = min(2.10, min_side / float(ps))
            min_k = min(1.70, max_k)
            kappa = float(rng.uniform(min_k, max_k)) if max_k > min_k + 1e-4 else max_k
            src_ps = max(ps, min(int(round(ps * kappa)), min_side))
            y0 = int(rng.integers(0, th - src_ps + 1))
            x0 = int(rng.integers(0, tw - src_ps + 1))
            crop_rgb_src, _ = _apply_d4_aug(first_rgb[y0 : y0 + src_ps, x0 : x0 + src_ps], rng, None)
            is_downscaled = src_ps > int(round(ps * 1.15))
        else:
            crop_rgb_src, _ = _apply_d4_aug(first_rgb, rng, None)
            is_downscaled = False

        # Step A: Extract 20X nuclei FIRST on full-res mosaic before 0.5x downsampling!
        he_src_hwc = np.clip(crop_rgb_src.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
        ch_src, ce_src = _unmix_he_numpy(he_src_hwc, self.V, self.V_pinv)
        if cls_name == "BACK":
            inst_src = np.zeros(crop_rgb_src.shape[:2], dtype=np.int32)
        elif cls_name in ("DEB", "ADI"):
            inst_src = _extract_hematoxylin_nuclei_watershed(ch_src, ce_src, min_ch=0.38)
        else:
            inst_src = _extract_hematoxylin_nuclei_watershed(ch_src, ce_src)

        # Step B: Anti-aliased INTER_AREA RGB + INTER_NEAREST inst_map -> exact 10X HV recomputation!
        if crop_rgb_src.shape[:2] != (ps, ps):
            crop_rgb = cv2.resize(crop_rgb_src, (ps, ps), interpolation=cv2.INTER_AREA)
            inst_raw_10x = cv2.resize(inst_src, (ps, ps), interpolation=cv2.INTER_NEAREST)
            inst_map = _compact_relabel_area_filter(
                inst_raw_10x,
                min_area=4 if is_downscaled else 6,
                max_area=320 if is_downscaled else 1200,
            )
        else:
            crop_rgb = crop_rgb_src
            inst_map = inst_src

        he_hwc = np.clip(crop_rgb.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
        c_h, c_e = _unmix_he_numpy(he_hwc, self.V, self.V_pinv)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        gland_interior = np.zeros((ps, ps), dtype=np.float32)
        gland_lumen = np.zeros((ps, ps), dtype=np.float32)
        gland_wall = np.zeros((ps, ps), dtype=np.float32)

        if cls_name == "BACK":
            # Open glass / background negative control: zero nuclei, zero glands.
            tissue = ((c_h + c_e) > 0.16).astype(np.float32)
            inst_map = np.zeros((ps, ps), dtype=np.int32)
            hv_map = np.zeros((2, ps, ps), dtype=np.float32)
            ct_map = np.zeros((ps, ps), dtype=np.int64)
        elif cls_name in ("DEB", "ADI"):
            tissue = cv2.morphologyEx(((c_h + c_e) > 0.08).astype(np.uint8), cv2.MORPH_CLOSE, k5).astype(np.float32)
            hv_map = _compute_hv_maps(inst_map)
            ct_map = np.where(inst_map > 0, 4, 0).astype(np.int64)
        elif cls_name == "LYM":
            tissue = cv2.morphologyEx(((c_h + c_e) > 0.07).astype(np.uint8), cv2.MORPH_CLOSE, k5).astype(np.float32)
            hv_map = _compute_hv_maps(inst_map)
            ct_map = np.where(inst_map > 0, 2, 0).astype(np.int64)  # Lymphocyte
        elif cls_name in ("STR", "MUS"):
            tissue = cv2.morphologyEx(((c_h + c_e) > 0.07).astype(np.uint8), cv2.MORPH_CLOSE, k5).astype(np.float32)
            hv_map = _compute_hv_maps(inst_map)
            ct_map = np.where(inst_map > 0, 4, 0).astype(np.int64)  # Connective
        else:
            # MUC / TUM / NORM -> epithelial nuclei + 10X-scaled glandular architecture prior.
            tissue = cv2.morphologyEx(((c_h + c_e) > 0.06).astype(np.uint8), cv2.MORPH_CLOSE, k5).astype(np.float32)
            hv_map = _compute_hv_maps(inst_map)
            ct_map = np.where(inst_map > 0, 1, 0).astype(np.int64)  # Epithelial
            if cls_name == "MUC":
                gland_bin = cv2.morphologyEx(((c_h + c_e) > 0.04).astype(np.uint8), cv2.MORPH_CLOSE, k5)
                inner_gl = cv2.erode(gland_bin, k3)
                gland_interior = gland_bin.astype(np.float32)
                gland_lumen = ((inner_gl > 0) & (c_h < 0.18) & (inst_map == 0)).astype(np.float32)
                gland_wall = np.clip(gland_interior - gland_lumen, 0.0, 1.0).astype(np.float32)
            else:
                epi_seed = ((inst_map > 0) | (c_h > 0.22)).astype(np.uint8)
                gland_bin = cv2.morphologyEx(cv2.dilate(epi_seed, k5), cv2.MORPH_CLOSE, k5)
                inner_gl = cv2.erode(gland_bin, k3)
                gland_interior = gland_bin.astype(np.float32)
                gland_lumen = (
                    (inner_gl > 0) & (c_h < 0.18) & (c_e < 0.24) & (inst_map == 0)
                ).astype(np.float32)
                gland_wall = np.clip(gland_interior - gland_lumen, 0.0, 1.0).astype(np.float32)

        he_chw = np.ascontiguousarray(np.transpose(he_hwc, (2, 0, 1)))
        np_mask = (inst_map > 0).astype(np.float32)[None, ...]
        gland_3ch = np.stack([gland_interior, gland_lumen, gland_wall], axis=0).astype(np.float32)
        return {
            "he_rgb_01": he_chw,
            "inst_map": inst_map,
            "np_mask": np_mask,
            "hv_map": hv_map,
            "ct_label": ct_map,
            "gland_mask": gland_3ch,
            "tissue_mask": tissue[None, ...],
        }

    def sample_one(self, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        if not self.has_real_data:
            raise RuntimeError("RealPublicGIPanopticSampler has no indexed GlaS or CRC-VAL-HE-7K data.")
        if self.has_glas and self.has_crc:
            # Wave-5 cohort priority: 70% intact multi-crypt GlaS / 30% cross-faded 10X CRC mosaic!
            if float(rng.random()) < 0.70:
                return self._sample_glas(rng)
            return self._sample_crc(rng)
        if self.has_glas:
            return self._sample_glas(rng)
        return self._sample_crc(rng)


def generate_procedural_gi_sample(
    patch_size: int = 128,
    magnification: str = "10X",
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Generate a realistic procedural GI mucosa patch with exact 6-class nuclei & crypt gland masks.

    Used for fast CPU unit/smoke tests and as synthetic architectural augmentation when public
    Lizard/GlaS archives are not mounted.
    """
    gen = np.random.default_rng(2026) if rng is None else rng
    h = w = int(patch_size)
    c_h = np.zeros((h, w), dtype=np.float32)
    c_e = np.zeros((h, w), dtype=np.float32)
    inst_map = np.zeros((h, w), dtype=np.int32)
    ct_map = np.zeros((h, w), dtype=np.int64)
    hv_map = np.zeros((2, h, w), dtype=np.float32)
    gland_interior = np.zeros((h, w), dtype=np.float32)
    gland_lumen = np.zeros((h, w), dtype=np.float32)
    gland_wall = np.zeros((h, w), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Tissue region covering ~80% of patch (leaving clean open glass along one margin).
    glass_edge = int(gen.integers(max(4, w // 10), max(5, w // 5)))
    tissue = (xx >= glass_edge).astype(np.float32)
    c_e += tissue * (0.28 + 0.08 * gen.standard_normal((h, w)).astype(np.float32))
    c_e = np.clip(c_e, 0.0, 2.0)

    # Draw 1-3 colonic crypts (ring walls enclosing bright mucin lumens).
    n_crypts = max(1, min(3, patch_size // 48))
    next_oid = 1
    for _ in range(n_crypts):
        cy = float(gen.uniform(0.22 * h, 0.78 * h))
        cx = float(gen.uniform(max(glass_edge + 18, 0.25 * w), 0.78 * w))
        r_outer = float(gen.uniform(0.14 * h, 0.24 * h))
        r_lumen = r_outer * float(gen.uniform(0.38, 0.54))
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        in_crypt = (dist <= r_outer) & (tissue > 0.5)
        in_lumen = (dist <= r_lumen) & in_crypt
        in_wall = in_crypt & (~in_lumen)

        gland_interior[in_crypt] = 1.0
        gland_lumen[in_lumen] = 1.0
        gland_wall[in_wall] = 1.0

        # Crypt wall has eosinophilic cytoplasm; lumen is bright/clearing.
        c_e[in_wall] = np.maximum(c_e[in_wall], 0.45)
        c_e[in_lumen] *= 0.12
        c_h[in_lumen] *= 0.05

        # Place basal palisading epithelial nuclei (class 1) around the crypt ring.
        r_ring = 0.5 * (r_outer + r_lumen)
        n_epi = max(6, int(2.0 * math.pi * r_ring / 10.0))
        for k in range(n_epi):
            theta = 2.0 * math.pi * (k / float(n_epi)) + float(gen.uniform(-0.1, 0.1))
            ny = cy + r_ring * math.sin(theta)
            nx = cx + r_ring * math.cos(theta)
            nr = float(gen.uniform(2.8, 4.2))
            nd = (yy - ny) ** 2 + (xx - nx) ** 2 <= nr * nr
            nd = nd & in_wall & (inst_map == 0)
            if int(nd.sum()) >= 6:
                inst_map[nd] = next_oid
                ct_map[nd] = 1  # Epithelial
                c_h[nd] = float(gen.uniform(0.75, 1.15))
                xs_n = xx[nd]
                ys_n = yy[nd]
                dx = xs_n - float(xs_n.mean())
                dy = ys_n - float(ys_n.mean())
                hv_map[0, nd] = dx / max(float(np.abs(dx).max()), 1.0)
                hv_map[1, nd] = dy / max(float(np.abs(dy).max()), 1.0)
                next_oid += 1

    # Scatter lamina propria cells (lymphocytes=2, plasma=3, connective=4, rare neutrophil=5, eosinophil=6).
    n_stroma = max(6, (h * w) // 1024)
    probs = [0.42, 0.22, 0.24, 0.06, 0.06]
    classes = [2, 3, 4, 5, 6]
    for _ in range(n_stroma):
        ny = float(gen.uniform(6, h - 6))
        nx = float(gen.uniform(glass_edge + 6, w - 6))
        cls_id = int(gen.choice(classes, p=probs))
        nr = float(gen.uniform(2.5, 3.8))
        nd = ((yy - ny) ** 2 + (xx - nx) ** 2 <= nr * nr) & (gland_interior < 0.5) & (inst_map == 0)
        if int(nd.sum()) >= 5:
            inst_map[nd] = next_oid
            ct_map[nd] = cls_id
            c_h[nd] = float(gen.uniform(0.70, 1.25))
            xs_n = xx[nd]
            ys_n = yy[nd]
            dx = xs_n - float(xs_n.mean())
            dy = ys_n - float(ys_n.mean())
            hv_map[0, nd] = dx / max(float(np.abs(dx).max()), 1.0)
            hv_map[1, nd] = dy / max(float(np.abs(dy).max()), 1.0)
            if cls_id == 6:  # Eosinophil cytoplasmic ring
                ring = ((yy - ny) ** 2 + (xx - nx) ** 2 <= (nr + 1.8) ** 2) & (~nd) & (tissue > 0.5)
                c_e[ring] = np.maximum(c_e[ring], 0.92)
            next_oid += 1

    # Render physical H&E RGB via CTUMP Beer-Lambert basis at standardized white-balanced illumination.
    ch_t = torch.from_numpy(c_h).unsqueeze(0).unsqueeze(0)
    ce_t = torch.from_numpy(c_e).unsqueeze(0).unsqueeze(0)
    i0_wb = torch.tensor(CTUMP_WHITE_BALANCED_I0, dtype=torch.float32).view(1, 3, 1, 1)
    he_rgb, _ = beer_lambert_render_torch(ch_t, ce_t, magnification=magnification, i0=i0_wb)
    he_np = he_rgb.squeeze(0).numpy()  # (3, H, W)

    np_mask = (inst_map > 0).astype(np.float32)[None, ...]
    gland_3ch = np.stack([gland_interior, gland_lumen, gland_wall], axis=0).astype(np.float32)

    return {
        "he_rgb_01": he_np,
        "inst_map": inst_map,
        "np_mask": np_mask,
        "hv_map": hv_map,
        "ct_label": ct_map,
        "gland_mask": gland_3ch,
        "tissue_mask": tissue[None, ...],
    }


class _BoundedUInt8FrameCache:
    """Thread-safe bounded LRU `uint8` RGB frame cache eliminating repetitive TIFF decoding."""

    def __init__(self, max_bytes: Optional[int] = None) -> None:
        if max_bytes is None:
            try:
                import psutil

                vmem = psutil.virtual_memory()
                avail = int(vmem.available)
                total = int(getattr(vmem, "total", avail))
                if total < 24 * (1024 ** 3):
                    max_bytes = 0
                elif avail >= 120 * (1024 ** 3):
                    max_bytes = min(96 * (1024 ** 3), int(avail * 0.56))
                elif avail >= 24 * (1024 ** 3):
                    max_bytes = min(30 * (1024 ** 3), int(avail * 0.22))
                else:
                    max_bytes = 0
            except Exception:
                max_bytes = 0
        self.max_bytes = int(max(0, max_bytes))
        self.used_bytes = 0
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def get_rgb_u8(self, path: Path) -> np.ndarray:
        key = str(path)
        if self.max_bytes > 0:
            with self._lock:
                hit = self._store.get(key)
                if hit is not None:
                    self._store.move_to_end(key)
                    return hit

        if path.suffix.lower() in (".tif", ".tiff"):
            try:
                arr = tifffile.imread(key)
                if arr.ndim == 2:
                    arr = np.repeat(arr[..., None], 3, axis=-1)
                elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
                    arr = np.transpose(arr, (1, 2, 0))
                arr = arr[..., :3]
                if arr.dtype == np.uint16:
                    arr = (arr >> 8).astype(np.uint8)
                elif arr.dtype != np.uint8:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                rgb = np.ascontiguousarray(arr)
            except Exception:
                bgr = cv2.imread(key, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Could not read image: {path}")
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            bgr = cv2.imread(key, cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {path}")
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if self.max_bytes > 0 and rgb.nbytes <= self.max_bytes // 4:
            with self._lock:
                if key not in self._store:
                    while self._store and (self.used_bytes + rgb.nbytes > self.max_bytes):
                        _, old = self._store.popitem(last=False)
                        self.used_bytes = max(0, self.used_bytes - old.nbytes)
                    self._store[key] = rgb
                    self.used_bytes += rgb.nbytes
        return rgb


def _load_crop_normalized_rgb01_fast(
    path: Path,
    patch_size: int,
    seed_val: int,
    cache: _BoundedUInt8FrameCache,
    normalize_2688_to_3840: bool = True,
) -> np.ndarray:
    """Fast crop-before-resize `(C, H, W)` float32 in `[0, 1]` matching `_load_image_normalized_rgb01` scale."""
    rgb = cache.get_rgb_u8(path)
    h, w = rgb.shape[:2]
    rng_local = np.random.default_rng(seed_val)
    if normalize_2688_to_3840 and (h, w) == (1512, 2688):
        # Equivalent FOV crop at native 2688x1512 (7/10 of 3840x2160), resizing only the small crop!
        src_ps = max(8, int(round(patch_size * (1512.0 / 2160.0))))
        y0 = int(rng_local.integers(0, max(1, h - src_ps + 1)))
        x0 = int(rng_local.integers(0, max(1, w - src_ps + 1)))
        sub = rgb[y0 : y0 + src_ps, x0 : x0 + src_ps]
        crop_u8 = cv2.resize(sub, (patch_size, patch_size), interpolation=cv2.INTER_CUBIC)
    else:
        if h < patch_size or w < patch_size:
            rgb = cv2.resize(rgb, (max(w, patch_size), max(h, patch_size)), interpolation=cv2.INTER_CUBIC)
            h, w = rgb.shape[:2]
        y0 = int(rng_local.integers(0, h - patch_size + 1))
        x0 = int(rng_local.integers(0, w - patch_size + 1))
        crop_u8 = rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
    chw = np.transpose(crop_u8.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
    return np.ascontiguousarray(np.clip(chw, 0.0, 1.0))


def _load_image_normalized_rgb01(path: Path, normalize_2688_to_3840: bool = True) -> np.ndarray:
    """Load TIFF/PNG frame as float32 RGB in [0, 1], rescaling 2688x1512 -> 3840x2160 if detected."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    h, w = bgr.shape[:2]
    if normalize_2688_to_3840 and (h, w) == (1512, 2688):
        bgr = cv2.resize(bgr, (3840, 2160), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).clip(0.0, 1.0)


def _random_crop_hwc(img: np.ndarray, patch_size: int, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    if h < patch_size or w < patch_size:
        img = cv2.resize(img, (max(w, patch_size), max(h, patch_size)), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    y0 = int(rng.integers(0, h - patch_size + 1))
    x0 = int(rng.integers(0, w - patch_size + 1))
    return img[y0 : y0 + patch_size, x0 : x0 + patch_size]


def _sample_projective_pair_3x3(
    img_01: torch.Tensor,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a realistic physical-overlap view pair `(view_A, view_B, H_A_to_B)` with strict 3x3 H.

    Simulates overlapping camera FOV perspective shift + MKTV8 vignetting/exposure drift when
    an external overlap edge manifest is not provided.
    """
    b, _, h, w = img_01.shape
    device = img_01.device
    H_list = []
    for _ in range(b):
        tx = float(rng.uniform(-0.04 * w, 0.04 * w))
        ty = float(rng.uniform(-0.04 * h, 0.04 * h))
        angle = float(rng.uniform(-0.03, 0.03))
        px = float(rng.uniform(-1.5e-4, 1.5e-4))
        py = float(rng.uniform(-1.5e-4, 1.5e-4))
        ca, sa = math.cos(angle), math.sin(angle)
        H = np.array(
            [
                [ca, -sa, tx],
                [sa, ca, ty],
                [px, py, 1.0],
            ],
            dtype=np.float32,
        )
        H_list.append(H)
    H_a_to_b = torch.from_numpy(np.stack(H_list, axis=0)).to(device=device, dtype=torch.float32)
    # Generate view_B by inverse-warping view_A with H_b_to_a = inv(H_a_to_b), plus exposure/vignette jitter.
    H_b_to_a = torch.linalg.inv(H_a_to_b)
    view_b, _ = warp_feature_homography_3x3(img_01, H_b_to_a)
    gain = torch.empty(b, 1, 1, 1, device=device).uniform_(0.91, 1.09)
    view_b = (view_b * gain).clamp(0.0, 1.0)
    return img_01, view_b, H_a_to_b


class RealCTUMPDiskSampler:
    """Patient-disjoint sampler for real CTUMP `THO` and `H&E` archives on Colab/local disk."""

    def __init__(
        self,
        data_root: Optional[str],
        magnification: str = "10X",
        patch_size: int = 256,
        manifest_path: Optional[str] = None,
        split: str = "train",
        seed: int = 2026,
    ) -> None:
        self.magnification = magnification.upper().strip()
        self.patch_size = int(patch_size)
        self.rng = np.random.default_rng(seed)
        self.tho_paths: List[Path] = []
        self.he_paths: List[Path] = []
        self._cache = _BoundedUInt8FrameCache()
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

        allowed_hashes: Optional[Set[str]] = None
        if manifest_path is not None and Path(manifest_path).exists():
            mdata = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            split_hashes = mdata.get("splits", {}).get(split, [])
            if split_hashes:
                allowed_hashes = set(str(h).lower() for h in split_hashes)

        def _matches_split(path_obj: Path) -> bool:
            if allowed_hashes is None:
                return True
            for part in path_obj.parts:
                token = part.strip()
                if not token:
                    continue
                if token.lower() in allowed_hashes:
                    return True
                h12 = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
                if h12 in allowed_hashes:
                    return True
                # Also test leading numeric specimen prefix (e.g. "1234_A" -> "1234") without logging raw tokens.
                head = token.split("_")[0].split(" ")[0].strip()
                if head and hashlib.sha256(head.encode("utf-8")).hexdigest()[:12] in allowed_hashes:
                    return True
            return False

        if data_root is not None:
            root = Path(data_root)
            if root.exists():
                for p in sorted(root.rglob("*")):
                    if not p.is_file() or p.name.startswith(".") or "__MACOSX" in p.parts:
                        continue
                    if p.suffix.lower() not in VALID_IMAGE_EXTS:
                        continue
                    s_up = str(p).upper()
                    if self.magnification not in s_up and ("4X" in s_up or "10X" in s_up):
                        continue
                    if not _matches_split(p):
                        continue
                    if "H&E" in s_up or "HE_" in s_up or "/HE/" in s_up or "STAINED" in s_up:
                        self.he_paths.append(p)
                    elif "THO" in s_up or "THÔ" in s_up or "UNSTAIN" in s_up or "RAW" in s_up:
                        self.tho_paths.append(p)

        # On High-RAM GPU VMs (>=75 GiB cache budget), parallel-precache cohort once across 24 threads
        # so Stage-1 & Stage-2 run at 100% RAM hit rate and 95-100% sustained GPU utilization from step 1!
        all_paths = self.tho_paths + self.he_paths
        if self._cache.max_bytes >= 75 * (1024 ** 3) and 0 < len(all_paths) <= 4500:
            t_pc = time.time()
            n_pw = min(24, max(4, os.cpu_count() or 8))
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_pw) as ex:
                for _ in ex.map(self._cache.get_rgb_u8, all_paths):
                    pass
            print(
                f"[TrackB Cache] Warmed {len(self._cache._store)}/{len(all_paths)} CTUMP frames "
                f"({self._cache.used_bytes / (1024 ** 3):.2f} GiB) in {time.time() - t_pc:.1f}s ({n_pw} threads)",
                flush=True,
            )

    @property
    def has_real_data(self) -> bool:
        return len(self.tho_paths) > 0 and len(self.he_paths) > 0

    def sample_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.has_real_data:
            raise RuntimeError("No real CTUMP files discovered in data_root.")
        t_idx = self.rng.integers(0, len(self.tho_paths), size=batch_size)
        h_idx = self.rng.integers(0, len(self.he_paths), size=batch_size)
        t_seeds = self.rng.integers(0, 2**31 - 1, size=batch_size)
        h_seeds = self.rng.integers(0, 2**31 - 1, size=batch_size)

        if batch_size >= 4:
            if self._pool is None:
                max_w = 4 if _host_ram_gib() < 24.0 else 24
                n_w = min(max_w, max(2, os.cpu_count() or 2))
                self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_w)
            t_futs = [
                self._pool.submit(
                    _load_crop_normalized_rgb01_fast,
                    self.tho_paths[int(t_idx[i])],
                    self.patch_size,
                    int(t_seeds[i]),
                    self._cache,
                )
                for i in range(batch_size)
            ]
            h_futs = [
                self._pool.submit(
                    _load_crop_normalized_rgb01_fast,
                    self.he_paths[int(h_idx[i])],
                    self.patch_size,
                    int(h_seeds[i]),
                    self._cache,
                )
                for i in range(batch_size)
            ]
            tho_arr = np.stack([f.result() for f in t_futs], axis=0)
            he_arr = np.stack([f.result() for f in h_futs], axis=0)
        else:
            tho_arr = np.stack(
                [
                    _load_crop_normalized_rgb01_fast(
                        self.tho_paths[int(t_idx[i])], self.patch_size, int(t_seeds[i]), self._cache
                    )
                    for i in range(batch_size)
                ],
                axis=0,
            )
            he_arr = np.stack(
                [
                    _load_crop_normalized_rgb01_fast(
                        self.he_paths[int(h_idx[i])], self.patch_size, int(h_seeds[i]), self._cache
                    )
                    for i in range(batch_size)
                ],
                axis=0,
            )

        t_t = torch.from_numpy(tho_arr)
        h_t = torch.from_numpy(he_arr)
        if device.type == "cuda":
            return (
                t_t.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True),
                h_t.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True),
            )
        return t_t.to(device=device, dtype=torch.float32), h_t.to(device=device, dtype=torch.float32)


def _validate_homography_3x3_np(raw: object) -> Optional[np.ndarray]:
    """Validate and normalize a strict homogeneous 3x3 matrix (rejects 2x3 or singular matrices)."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3, 3) or not bool(np.isfinite(arr).all()):
        return None
    if abs(float(arr[2, 2])) <= 1e-12:
        return None
    normed = arr / float(arr[2, 2])
    if abs(float(np.linalg.det(normed))) <= 1e-12:
        return None
    return normed


def _resolve_contained_image_path(
    root: Path,
    rel_or_abs: str,
    allow_dataset_symlink: bool = False,
) -> Optional[Path]:
    """Resolve an image path strictly within `root` (AGENTS.md §4 path containment)."""
    if not rel_or_abs or "\x00" in rel_or_abs:
        return None
    raw_p = Path(rel_or_abs)
    if ".." in raw_p.parts:
        return None
    try:
        root_res = root.resolve(strict=True)
    except OSError:
        return None

    cand = raw_p if raw_p.is_absolute() else (root / raw_p)
    if not allow_dataset_symlink:
        try:
            resolved = cand.resolve(strict=True)
        except OSError:
            return None
        if not resolved.is_relative_to(root_res):
            return None
        if not resolved.is_file() or resolved.suffix.lower() not in PUBLIC_GI_IMAGE_EXTS:
            return None
        return resolved

    # Dataset-symlink-safe containment: reject `..` & require the link/file itself to reside
    # strictly inside `root_res`, while permitting valid dataset symlinks to extracted image files.
    try:
        parent_res = cand.parent.resolve(strict=True)
        if not parent_res.is_relative_to(root_res):
            return None
        target_res = cand.resolve(strict=True)
    except OSError:
        return None
    if not target_res.is_file():
        return None
    if cand.suffix.lower() not in PUBLIC_GI_IMAGE_EXTS or target_res.suffix.lower() not in PUBLIC_GI_IMAGE_EXTS:
        return None
    return cand


def _md5_file(path: Path) -> Optional[str]:
    try:
        h = hashlib.md5()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest().lower()
    except OSError:
        return None


class RealOverlapPairSampler:
    """Loads real intra-slide 3x3 overlap edges from `overlap_manifest_path` with graceful fallback.

    Supports both:
    - Direct `OverlapGraph` JSON manifests (`edges: [{src_frame_a, src_frame_b, H_b_to_a, ...}]`
      or `{view_a, view_b, H_a_to_b, ...}`), and
    - Grouped spanning-tree `ctup_overlap_manifest_v1.0` (`groups -> components -> frames + chain_edges`),
      resolving Colab anonymized hardlink/symlink trees via `.frame_lookup_index.json`, symlink target
      basenames, direct filename match, or MD5 fallback, and estimating strict 3x3 ORB+RANSAC
      homographies on demand (cached in RAM).

    Extracts native 1:1 uninterpolated `(crop_a, crop_b)` pairs with exact composed crop-to-crop
    3x3 projective homography `H_crop_a_to_b = T(-cx0_b, -cy0_b) @ H_full_a_to_b @ T(+cx0_a, +cy0_a)`.
    """

    def __init__(
        self,
        overlap_manifest_path: Optional[str],
        data_root: Optional[str],
        tho_paths: Sequence[Path],
        cache: _BoundedUInt8FrameCache,
        magnification: str = "10X",
        patch_size: int = 256,
        split: str = "train",
        seed: int = 2026,
    ) -> None:
        self.magnification = magnification.upper().strip()
        self.patch_size = int(patch_size)
        self.split = str(split).strip().lower()
        self.rng = np.random.default_rng(seed + 137)
        self._cache = cache
        self.manifest_edge_count = 0
        self.edges: List[Dict[str, object]] = []
        self._h_cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}
        self._h_lock = threading.Lock()

        if overlap_manifest_path is None:
            return
        mp = Path(overlap_manifest_path)
        if not mp.is_file():
            return

        odata = json.loads(mp.read_text(encoding="utf-8"))
        split_sum = odata.get("split_summary", {})
        if isinstance(split_sum, dict):
            sp_entry = split_sum.get(self.split, {})
            if isinstance(sp_entry, dict):
                self.manifest_edge_count = int(sp_entry.get("spanning_edges", 0))
            elif isinstance(sp_entry, int):
                self.manifest_edge_count = int(sp_entry)

        root_dir = Path(data_root) if data_root is not None and Path(data_root).is_dir() else mp.parent
        self._index_manifest(odata, root_dir, tho_paths)
        if self.manifest_edge_count == 0 and self.edges:
            self.manifest_edge_count = len(self.edges)

    @staticmethod
    def _load_frame_lookup_index(root_dir: Path) -> Tuple[Optional[Path], Dict[str, str]]:
        """Load `.frame_lookup_index.json` from `root_dir` or `root_dir.parent` if present."""
        cands = [root_dir / ".frame_lookup_index.json"]
        if root_dir.parent != root_dir:
            cands.append(root_dir.parent / ".frame_lookup_index.json")
        for cand in cands:
            if cand.is_file():
                try:
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        return cand.parent, {str(k).lower(): str(v) for k, v in raw.items()}
                except (OSError, ValueError):
                    continue
        return None, {}

    def _resolve_direct_edge_path(self, root_dir: Path, raw_rel: str) -> Optional[Path]:
        """Resolve a direct manifest frame path under `root_dir` (or `root_dir.parent` if prefixed with `root_dir.name/`)."""
        pa = _resolve_contained_image_path(root_dir, raw_rel, allow_dataset_symlink=True)
        if pa is not None:
            return pa
        norm_rel = str(raw_rel).replace("\\", "/").lstrip("./")
        prefix = f"{root_dir.name}/"
        if norm_rel.startswith(prefix) and root_dir.parent != root_dir and root_dir.parent.is_dir():
            return _resolve_contained_image_path(root_dir.parent, norm_rel, allow_dataset_symlink=True)
        return None

    def _index_manifest(self, odata: Dict[str, object], root_dir: Path, tho_paths: Sequence[Path]) -> None:
        # 1. Direct edge list format (`OverlapGraph` JSON or direct `view_a`/`view_b` list).
        raw_edges = odata.get("edges") if isinstance(odata, dict) else None
        if isinstance(raw_edges, list):
            for rec in raw_edges:
                if not isinstance(rec, dict):
                    continue
                rec_sp = str(rec.get("split", self.split)).strip().lower()
                if rec_sp and rec_sp != self.split:
                    continue
                rec_mag = str(rec.get("magnification", self.magnification)).upper().strip()
                if rec_mag and rec_mag != self.magnification:
                    continue
                rec_dom = str(rec.get("stain_domain", rec.get("stain", "unstained"))).lower().strip()
                if rec_dom in ("he", "h&e", "stained"):
                    continue
                raw_a = str(rec.get("src_frame_a") or rec.get("view_a") or "")
                raw_b = str(rec.get("src_frame_b") or rec.get("view_b") or "")
                pa = self._resolve_direct_edge_path(root_dir, raw_a)
                pb = self._resolve_direct_edge_path(root_dir, raw_b)
                if pa is None or pb is None:
                    continue
                H_a2b: Optional[np.ndarray] = None
                if rec.get("H_a_to_b") is not None:
                    H_a2b = _validate_homography_3x3_np(rec.get("H_a_to_b"))
                elif rec.get("H_b_to_a") is not None:
                    H_b2a = _validate_homography_3x3_np(rec.get("H_b_to_a"))
                    if H_b2a is not None:
                        H_a2b = _validate_homography_3x3_np(np.linalg.inv(H_b2a))
                self.edges.append({"path_a": pa, "path_b": pb, "H_a_to_b": H_a2b})
            return

        # 2. Grouped spanning-tree format (`ctup_overlap_manifest_v1.0`).
        groups = odata.get("groups") if isinstance(odata, dict) else None
        if not isinstance(groups, list):
            return

        idx_root, lookup_idx = self._load_frame_lookup_index(root_dir)

        by_hash_file: Dict[Tuple[str, str], Path] = {}
        by_file_only: Dict[str, Path] = {}
        contained_tho: List[Path] = []
        root_res = root_dir.resolve()
        for p in tho_paths:
            try:
                if not p.parent.resolve(strict=True).is_relative_to(root_res):
                    continue
                target_res = p.resolve(strict=True)
                if not target_res.is_file():
                    continue
            except OSError:
                continue
            contained_tho.append(p)
            cand_names = {p.name.lower(), target_res.name.lower()}
            # Collect patient hash/folder tokens from both logical path (e.g. `.../10X/THO/{ph}/{PAT_XX}/...`)
            # and resolved target path (e.g. symlink target inside raw extraction).
            all_parts = list(p.parts) + list(target_res.parts)
            for fname in cand_names:
                by_file_only.setdefault(fname, p)
                for part in all_parts:
                    tok = part.strip()
                    if not tok:
                        continue
                    by_hash_file.setdefault((tok.lower(), fname), p)
                    h12 = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:12]
                    by_hash_file.setdefault((h12, fname), p)
                    head = tok.split("_")[0].split(" ")[0].strip()
                    if head:
                        h_head = hashlib.sha256(head.encode("utf-8")).hexdigest()[:12]
                        by_hash_file.setdefault((h_head, fname), p)

        def _collect_group_edges(by_hash_md5: Dict[Tuple[str, str], Path], by_md5_only: Dict[str, Path]) -> List[Dict[str, object]]:
            out_edges: List[Dict[str, object]] = []
            for grp in groups:
                if not isinstance(grp, dict):
                    continue
                sp = str(grp.get("split", "")).strip().lower()
                if sp and sp != self.split:
                    continue
                mag = str(grp.get("magnification", self.magnification)).upper().strip()
                if mag != self.magnification:
                    continue
                stain = str(grp.get("stain", "")).upper().strip()
                if stain and stain not in ("THO", "UNSTAINED"):
                    continue
                pat_h = str(grp.get("patient_hash") or "").strip().lower()
                stain_key = "tho" if stain in ("", "THO", "UNSTAINED") else stain.lower()
                for comp in grp.get("components", []):
                    if not isinstance(comp, dict):
                        continue
                    sid_map: Dict[str, Path] = {}
                    for fr in comp.get("frames", []):
                        if not isinstance(fr, dict):
                            continue
                        sid = str(fr.get("source_id", ""))
                        fname = str(fr.get("file", "")).strip()
                        f_md5 = str(fr.get("md5", "")).strip().lower()
                        if not sid or (not fname and not f_md5):
                            continue
                        resolved: Optional[Path] = None
                        # (a) Fast O(1) `.frame_lookup_index.json` lookup (matches Colab anonymized tree!)
                        if idx_root is not None and lookup_idx and fname:
                            lkey = f"{pat_h}|{mag.lower()}|{stain_key}|{fname.lower()}"
                            rel_hit = lookup_idx.get(lkey)
                            if rel_hit:
                                resolved = _resolve_contained_image_path(
                                    idx_root, rel_hit, allow_dataset_symlink=True
                                )
                        # (b) Indexed logical/symlink filename match
                        if resolved is None and fname:
                            resolved = (
                                by_hash_file.get((pat_h, fname.lower()))
                                or _resolve_contained_image_path(root_dir, fname, allow_dataset_symlink=True)
                                or by_file_only.get(fname.lower())
                            )
                        # (c) Content MD5 fallback (resolves anonymized hardlinks even without lookup JSON)
                        if resolved is None and f_md5:
                            resolved = by_hash_md5.get((pat_h, f_md5)) or by_md5_only.get(f_md5)
                        if resolved is not None and resolved.is_file():
                            sid_map[sid] = resolved
                    for pair in comp.get("chain_edges", []):
                        H_a2b = None
                        if isinstance(pair, dict):
                            pa = sid_map.get(str(pair.get("src_a", "")))
                            pb = sid_map.get(str(pair.get("src_b", "")))
                            H_b2a = _validate_homography_3x3_np(pair.get("H_b_to_a"))
                            if H_b2a is not None:
                                H_a2b = _validate_homography_3x3_np(np.linalg.inv(H_b2a))
                        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
                            pa = sid_map.get(str(pair[0]))
                            pb = sid_map.get(str(pair[1]))
                        else:
                            continue
                        if pa is not None and pb is not None and pa != pb:
                            out_edges.append({"path_a": pa, "path_b": pb, "H_a_to_b": H_a2b})
            return out_edges

        self.edges = _collect_group_edges({}, {})
        if not self.edges and contained_tho and len(contained_tho) <= 4500:
            # Check if manifest provides MD5 hashes before spending I/O hashing local files.
            has_md5 = any(
                isinstance(fr, dict) and bool(fr.get("md5"))
                for grp in groups
                if isinstance(grp, dict)
                for comp in grp.get("components", [])
                if isinstance(comp, dict)
                for fr in comp.get("frames", [])
            )
            if has_md5:
                max_w = 4 if _host_ram_gib() < 24.0 else 16
                n_w = min(max_w, max(2, os.cpu_count() or 2))
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as ex:
                    digests = list(ex.map(_md5_file, contained_tho))
                by_hash_md5: Dict[Tuple[str, str], Path] = {}
                by_md5_only: Dict[str, Path] = {}
                for p, dig in zip(contained_tho, digests):
                    if not dig:
                        continue
                    by_md5_only.setdefault(dig, p)
                    for part in p.parts:
                        tok = part.strip().lower()
                        if tok:
                            by_hash_md5.setdefault((tok, dig), p)
                self.edges = _collect_group_edges(by_hash_md5, by_md5_only)

    @property
    def has_real_edges(self) -> bool:
        return len(self.edges) > 0

    def _estimate_or_get_H_a_to_b(
        self,
        edge: Dict[str, object],
        img_a: np.ndarray,
        img_b: np.ndarray,
    ) -> Optional[np.ndarray]:
        pre = edge.get("H_a_to_b")
        if isinstance(pre, np.ndarray):
            return pre
        key = (str(edge["path_a"]), str(edge["path_b"]))
        with self._h_lock:
            if key in self._h_cache:
                return self._h_cache[key]

        # Estimate strict 3x3 H_a_to_b via ORB + RANSAC (never 2x3 affine!).
        # Downscale 4K frames (max_dim > 1024) by 0.25x for fast feature detection, then lift
        # strictly in homogeneous 3x3 coordinates `S_inv @ H_small @ S`.
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)
        ha, wa = gray_a.shape[:2]
        hb, wb = gray_b.shape[:2]
        scale = 0.25 if max(ha, wa, hb, wb) > 1024 else 1.0
        if scale < 0.99:
            ga_s = cv2.resize(gray_a, (max(64, int(round(wa * scale))), max(64, int(round(ha * scale)))), interpolation=cv2.INTER_AREA)
            gb_s = cv2.resize(gray_b, (max(64, int(round(wb * scale))), max(64, int(round(hb * scale)))), interpolation=cv2.INTER_AREA)
        else:
            ga_s, gb_s = gray_a, gray_b

        orb = cv2.ORB_create(nfeatures=1000)
        kp_a, des_a = orb.detectAndCompute(ga_s, None)
        kp_b, des_b = orb.detectAndCompute(gb_s, None)
        H_valid: Optional[np.ndarray] = None
        min_inliers = 12 if scale < 0.99 else 8
        if des_a is not None and des_b is not None and len(kp_a) >= min_inliers and len(kp_b) >= min_inliers:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(matcher.match(des_a, des_b), key=lambda m: m.distance)[:250]
            if len(matches) >= min_inliers:
                pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                H_est, mask = cv2.findHomography(pts_a, pts_b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if H_est is not None and mask is not None and int(mask.sum()) >= min_inliers:
                    if scale < 0.99:
                        S = np.diag([scale, scale, 1.0]).astype(np.float64)
                        S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0]).astype(np.float64)
                        H_cand = _validate_homography_3x3_np(S_inv @ H_est.astype(np.float64) @ S)
                    else:
                        H_cand = _validate_homography_3x3_np(H_est)
                    if H_cand is not None:
                        sv = np.linalg.svd(H_cand[:2, :2], compute_uv=False)
                        if 0.75 <= float(sv[1]) and float(sv[0]) <= 1.25:
                            inliers = mask.ravel().astype(bool)
                            pa_in = pts_a.reshape(-1, 2)[inliers] / scale
                            pb_in = pts_b.reshape(-1, 2)[inliers] / scale
                            hom = np.concatenate([pa_in, np.ones((pa_in.shape[0], 1), dtype=np.float64)], axis=1)
                            proj = (H_cand @ hom.T).T
                            if bool(np.all(np.abs(proj[:, 2]) > 1e-6)):
                                reproj = float(np.mean(np.linalg.norm(proj[:, :2] / proj[:, 2:3] - pb_in, axis=1)))
                                if reproj <= 8.0:
                                    H_valid = H_cand
        with self._h_lock:
            self._h_cache[key] = H_valid
        return H_valid

    def sample_one_pair(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Sample one native 1:1 uninterpolated overlap crop pair `(crop_a_chw, crop_b_chw, H_crop_a_to_b)`."""
        if not self.edges:
            return None
        ps = self.patch_size
        for _ in range(6):
            edge = self.edges[int(self.rng.integers(0, len(self.edges)))]
            pa = edge["path_a"]
            pb = edge["path_b"]
            assert isinstance(pa, Path) and isinstance(pb, Path)
            img_a = self._cache.get_rgb_u8(pa)
            img_b = self._cache.get_rgb_u8(pb)
            ha, wa = img_a.shape[:2]
            hb, wb = img_b.shape[:2]
            if ha < ps or wa < ps or hb < ps or wb < ps:
                continue
            H_a2b = self._estimate_or_get_H_a_to_b(edge, img_a, img_b)
            if H_a2b is None:
                continue

            # Sample candidate crop_a origins and project center into img_b via strict 3x3 H_a_to_b.
            for _ in range(12):
                x0_a = int(self.rng.integers(0, wa - ps + 1))
                y0_a = int(self.rng.integers(0, ha - ps + 1))
                ca = np.array([x0_a + 0.5 * ps, y0_a + 0.5 * ps, 1.0], dtype=np.float64)
                cb = H_a2b @ ca
                if abs(float(cb[2])) <= 1e-8:
                    continue
                bx_c = float(cb[0] / cb[2])
                by_c = float(cb[1] / cb[2])
                x0_b = int(round(bx_c - 0.5 * ps))
                y0_b = int(round(by_c - 0.5 * ps))
                x0_b = max(0, min(wb - ps, x0_b))
                y0_b = max(0, min(hb - ps, y0_b))

                # Compose exact 3x3 crop-to-crop homography: A-crop -> A-full -> B-full -> B-crop.
                T_a = np.array([[1.0, 0.0, float(x0_a)], [0.0, 1.0, float(y0_a)], [0.0, 0.0, 1.0]], dtype=np.float64)
                T_b_inv = np.array([[1.0, 0.0, -float(x0_b)], [0.0, 1.0, -float(y0_b)], [0.0, 0.0, 1.0]], dtype=np.float64)
                H_crop = _validate_homography_3x3_np(T_b_inv @ H_a2b @ T_a)
                if H_crop is None:
                    continue

                # Check at least 40% of A-crop corners/grid project inside B-crop bounds.
                pts = np.array(
                    [
                        [0.2 * ps, 0.2 * ps, 1.0],
                        [0.8 * ps, 0.2 * ps, 1.0],
                        [0.5 * ps, 0.5 * ps, 1.0],
                        [0.2 * ps, 0.8 * ps, 1.0],
                        [0.8 * ps, 0.8 * ps, 1.0],
                    ],
                    dtype=np.float64,
                )
                proj = (H_crop @ pts.T).T
                valid_w = proj[:, 2] > 1e-6
                if not bool(valid_w.all()):
                    continue
                px = proj[:, 0] / proj[:, 2]
                py = proj[:, 1] / proj[:, 2]
                in_frac = float(np.mean((px >= 0.0) & (px < ps) & (py >= 0.0) & (py < ps)))
                if in_frac < 0.60:
                    continue

                crop_a = np.transpose(img_a[y0_a : y0_a + ps, x0_a : x0_a + ps].astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
                crop_b = np.transpose(img_b[y0_b : y0_b + ps, x0_b : x0_b + ps].astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
                return (
                    np.ascontiguousarray(np.clip(crop_a, 0.0, 1.0)),
                    np.ascontiguousarray(np.clip(crop_b, 0.0, 1.0)),
                    H_crop.astype(np.float32),
                )
        return None

    def sample_batch(
        self,
        batch_size: int,
        fallback_tho: torch.Tensor,
        rng: np.random.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Sample a batch of real 3x3 overlap pairs, gracefully falling back per-item if unavailable."""
        device = fallback_tho.device
        if not self.has_real_edges:
            va, vb, H = _sample_projective_pair_3x3(fallback_tho, rng)
            return va, vb, H, 0

        a_list: List[torch.Tensor] = []
        b_list: List[torch.Tensor] = []
        h_list: List[torch.Tensor] = []
        real_hits = 0
        for i in range(batch_size):
            pair = self.sample_one_pair()
            if pair is not None:
                ca, cb, Hc = pair
                a_list.append(torch.from_numpy(ca).unsqueeze(0).to(device=device, dtype=torch.float32))
                b_list.append(torch.from_numpy(cb).unsqueeze(0).to(device=device, dtype=torch.float32))
                h_list.append(torch.from_numpy(Hc).unsqueeze(0).to(device=device, dtype=torch.float32))
                real_hits += 1
            else:
                fa, fb, fH = _sample_projective_pair_3x3(fallback_tho[i : i + 1], rng)
                a_list.append(fa)
                b_list.append(fb)
                h_list.append(fH)
        return torch.cat(a_list, dim=0), torch.cat(b_list, dim=0), torch.cat(h_list, dim=0), real_hits


def _compute_he_tissue_glass_masks_torch(he_rgb_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """H&E-aware `(m_glass, m_tissue)` mask so pale rose-pink Eosin stroma is never mislabeled as glass."""
    x = he_rgb_01.detach().float().clamp(0.0, 1.0)
    m_gl_adp, _ = compute_local_clean_glass_mask(x)
    m_tis_adp = (1.0 - m_gl_adp).clamp(0.0, 1.0)
    rb_excess = torch.maximum(x[:, 0:1], x[:, 2:3]) - x[:, 1:2]
    chroma_raw = (rb_excess > 0.042).float()
    eroded = 1.0 - F.max_pool2d(1.0 - chroma_raw, kernel_size=3, stride=1, padding=1)
    opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
    m_he_chroma = F.avg_pool2d(opened, kernel_size=5, stride=1, padding=2, count_include_pad=False).clamp(0.0, 1.0)
    m_tis = torch.maximum(m_tis_adp, m_he_chroma).clamp(0.0, 1.0)
    m_glass = (1.0 - m_tis).clamp(0.0, 1.0)
    return m_glass, m_tis


def _cosine_lr_with_floor(
    step: int,
    start_step: int,
    total_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.20,
) -> float:
    if step <= start_step or total_steps <= start_step:
        return float(base_lr)
    prog = min(1.0, max(0.0, float(step - start_step) / float(max(1, total_steps - start_step))))
    cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog))
    floor = max(0.0, min(1.0, float(min_lr_ratio)))
    return float(base_lr) * (floor + (1.0 - floor) * cos_mult)


@torch.no_grad()
def _ema_update_fixed(src: nn.Module, ema: nn.Module, decay: float) -> None:
    """Warm-start-safe fixed-decay EMA update (`HIGH-04`: never resets on step=0)."""
    d = float(max(0.0, min(0.9999, decay)))
    for p_ema, p_src in zip(ema.parameters(), src.parameters()):
        p_ema.data.mul_(d).add_(p_src.detach().data, alpha=1.0 - d)
    for b_ema, b_src in zip(ema.buffers(), src.buffers()):
        b_ema.copy_(b_src)


def apply_track_b_stage_selective_wiseft(
    parent_ckpt_path: str,
    child_ckpt_path: str,
    out_ckpt_path: str,
    ctx_alpha: float = 0.15,
    stain_alpha: float = 0.30,
) -> Path:
    """BN-free stage-selective `WiSE-FT` weight blend for `BioSim2RealPanopticNet` (Phase 3).

    Keeps `stem..stage4` and all 3 panoptic decoders (`inst_*`, `ct_*`, `gland_*`) strictly at
    `alpha = 0.0` (bit-for-bit preserving Phase-1 10X nuclear/gland/vacuity calibration), while
    blending `stage8_conv/global_attn` (`ctx_alpha`) and `decoder_stain` (`stain_alpha`).
    Zero `SWA-BN` recalibration needed because `BioSim2RealPanopticNet` uses 100% `PixelLayerNorm2d`!
    """
    parent = torch.load(parent_ckpt_path, map_location="cpu", weights_only=True)
    child = torch.load(child_ckpt_path, map_location="cpu", weights_only=True)
    p_key = "panoptic_ema" if "panoptic_ema" in parent else "panoptic_net"
    c_key = "panoptic_ema" if "panoptic_ema" in child else "panoptic_net"
    prefix_alphas = {
        "stage8_conv.": float(ctx_alpha),
        "global_attn.": float(ctx_alpha),
        "stain_up4.": float(stain_alpha),
        "stain_up2.": float(stain_alpha),
        "stain_refine.": float(stain_alpha),
        "stain_od_head.": float(stain_alpha),
    }
    blended_sd = layer_selective_wiseft_blend(
        parent[p_key],
        child[c_key],
        prefix_alphas=prefix_alphas,
        default_alpha=0.0,
    )
    out_payload = {
        "config": dict(child.get("config", parent.get("config", {}))),
        "stage1_done": True,
        "stage2_step": int(child.get("stage2_step", parent.get("stage2_step", 0))),
        "wiseft_meta": {
            "parent": str(Path(parent_ckpt_path).name),
            "child": str(Path(child_ckpt_path).name),
            "ctx_alpha": float(ctx_alpha),
            "stain_alpha": float(stain_alpha),
        },
        "degrad_net": parent.get("degrad_net", child.get("degrad_net")),
        "panoptic_net": blended_sd,
        "panoptic_ema": blended_sd,
        "he_teacher": parent.get("he_teacher", child.get("he_teacher")),
    }
    out_p = Path(out_ckpt_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_p)
    return out_p


@dataclass
class TrackBConfig:
    """Configuration for Track B (`BioSim2Real-PanopticNet` Wave-5) training."""

    magnification: str = "10X"
    patch_size: int = 256
    batch_size: int = 8
    grad_accum_steps: int = 1
    stage1_batch_size: Optional[int] = None
    base_ch: int = 32
    degrad_hidden: int = 48
    degrad_blocks: int = 4
    stage1_iters: int = 2000
    stage2_iters: int = 5000
    lr_stage1: float = 2e-4
    lr_stage2: float = 1e-4
    enc_panoptic_lr_mult: float = 0.50
    phase0_burnin_steps: int = 250
    phase1_end_step: int = 2000
    phase2_lr_stain: float = 5e-5
    phase2_ctx_lr_mult: float = 0.25
    ema_decay: float = 0.995
    ema_decay_phase2: float = 0.997
    log_every: int = 25
    save_every: int = 400
    neg_control_prob: float = 0.15
    real_gi_ratio: float = 0.75
    target_mpp: float = 0.85
    # Wave-5 Foundation Projected R3GAN + Luminance PatchNCE + Kaiko Token SWD
    use_foundation_r3gan: bool = True
    proj_backbone: str = "kaiko_vitb8"
    mock_foundation_backbone: bool = False
    include_haar_hf: bool = True
    include_patch_s1: bool = True
    dual_scale_disc: bool = True
    shift_jitter: int = 7
    proj_ch: int = 128
    lr_d: float = 5e-5
    lr_nce: float = 1e-4
    r3_reg_every: int = 8
    r3_burn_in: int = 500
    r3_ramp: int = 2500
    gamma_pix_min: float = 0.25
    gamma_pix_max: float = 0.90
    gamma_feat_min: float = 0.15
    gamma_feat_max: float = 0.45
    lambda_adv_start: float = 0.35
    lambda_adv_end: float = 0.85
    lambda_adv_phase2: float = 1.00
    lambda_patch_nce: float = 1.50
    lambda_kaiko_swd: float = 1.00
    lambda_soft_chromatin: float = 0.15
    lambda_real_glass_lock: float = 2.50
    lambda_real_glass_np: float = 1.00
    lambda_real_glass_vacuity: float = 0.35
    nce_num_patches: int = 256
    nce_tissue_frac: float = 0.85
    nce_tau: float = 0.07
    reset_stage2_step_on_resume: bool = False
    seed: int = 2026
    use_amp: bool = True
    data_root: Optional[str] = None
    public_gi_root: Optional[str] = None
    manifest_path: Optional[str] = None
    overlap_manifest_path: Optional[str] = None
    resume: Optional[str] = None
    out_dir: str = "./track_b_runs"

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrackBConfig":
        """Load `TrackBConfig` fields cleanly from `configs/track_b_sim2real_panoptic.yaml`."""
        import yaml  # type: ignore

        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        data_cfg = raw.get("data", {}) or {}
        model_cfg = raw.get("model", {}) or {}
        loss_cfg = raw.get("loss", {}) or {}
        r3_cfg = raw.get("foundation_r3gan", {}) or {}
        train_cfg = raw.get("training", {}) or {}
        gp_range = r3_cfg.get("gamma_pix_range", [0.25, 0.90])
        gf_range = r3_cfg.get("gamma_feat_range", [0.15, 0.45])
        return cls(
            magnification=str(data_cfg.get("target_magnification", "10X")),
            patch_size=int(data_cfg.get("crop_size", 256)),
            batch_size=int(train_cfg.get("batch_size", 8)),
            grad_accum_steps=max(1, int(train_cfg.get("grad_accum_steps", 1))),
            stage1_batch_size=(
                int(train_cfg["stage1_batch_size"])
                if train_cfg.get("stage1_batch_size") is not None
                else None
            ),
            base_ch=int(model_cfg.get("base_ch", 32)),
            degrad_hidden=int(model_cfg.get("degrad_hidden", 48)),
            degrad_blocks=int(model_cfg.get("degrad_blocks", 4)),
            stage1_iters=int(train_cfg.get("stage1_iters", 2000)),
            stage2_iters=int(train_cfg.get("stage2_iters", train_cfg.get("max_steps", 5000))),
            lr_stage1=float(train_cfg.get("lr_stage1", 2e-4)),
            lr_stage2=float(train_cfg.get("lr_stage2", train_cfg.get("lr", 1e-4))),
            enc_panoptic_lr_mult=float(train_cfg.get("enc_panoptic_lr_mult", 0.50)),
            phase0_burnin_steps=int(train_cfg.get("phase0_burnin_steps", 250)),
            phase1_end_step=int(train_cfg.get("phase1_end_step", 2000)),
            phase2_lr_stain=float(train_cfg.get("phase2_lr_stain", 5e-5)),
            phase2_ctx_lr_mult=float(train_cfg.get("phase2_ctx_lr_mult", 0.25)),
            ema_decay=float(train_cfg.get("ema_decay", 0.995)),
            ema_decay_phase2=float(train_cfg.get("ema_decay_phase2", 0.997)),
            log_every=int(train_cfg.get("log_every", 25)),
            save_every=int(train_cfg.get("save_every", 400)),
            neg_control_prob=float(data_cfg.get("neg_control_prob", 0.15)),
            real_gi_ratio=float(data_cfg.get("real_gi_ratio", 0.75)),
            target_mpp=float(data_cfg.get("target_mpp", 0.85)),
            use_foundation_r3gan=bool(r3_cfg.get("enabled", True)),
            proj_backbone=str(r3_cfg.get("backbone", "kaiko_vitb8")),
            include_haar_hf=bool(r3_cfg.get("include_haar_hf", True)),
            include_patch_s1=bool(r3_cfg.get("include_patch_s1", True)),
            dual_scale_disc=bool(r3_cfg.get("dual_scale", True)),
            shift_jitter=int(r3_cfg.get("shift_jitter", 7)),
            proj_ch=int(r3_cfg.get("proj_ch", 128)),
            lr_d=float(r3_cfg.get("lr_d", 5e-5)),
            lr_nce=float(r3_cfg.get("lr_nce", 1e-4)),
            r3_reg_every=int(r3_cfg.get("reg_every", 8)),
            r3_burn_in=int(r3_cfg.get("r3_burn_in", 500)),
            r3_ramp=int(r3_cfg.get("r3_ramp", 2500)),
            gamma_pix_min=float(gp_range[0]),
            gamma_pix_max=float(gp_range[1]),
            gamma_feat_min=float(gf_range[0]),
            gamma_feat_max=float(gf_range[1]),
            lambda_adv_start=float(loss_cfg.get("lambda_adv_start", 0.35)),
            lambda_adv_end=float(loss_cfg.get("lambda_adv_end", 0.85)),
            lambda_adv_phase2=float(loss_cfg.get("lambda_adv_phase2", 1.00)),
            lambda_patch_nce=float(loss_cfg.get("lambda_patch_nce", 1.50)),
            lambda_kaiko_swd=float(loss_cfg.get("lambda_kaiko_swd", 1.00)),
            lambda_soft_chromatin=float(loss_cfg.get("lambda_soft_chromatin", 0.15)),
            lambda_real_glass_lock=float(loss_cfg.get("lambda_real_glass_lock", 2.50)),
            lambda_real_glass_np=float(loss_cfg.get("lambda_real_glass_np", 1.00)),
            lambda_real_glass_vacuity=float(loss_cfg.get("lambda_real_glass_vacuity", 0.35)),
            nce_num_patches=int(r3_cfg.get("nce_num_patches", 256)),
            nce_tissue_frac=float(r3_cfg.get("nce_tissue_frac", 0.85)),
            nce_tau=float(r3_cfg.get("nce_tau", 0.07)),
            seed=int(raw.get("seed", 2026)),
        )


class TrackBTrainer:
    """Two-Stage Bi-Directional Sim2Real & Closed-Loop Panoptic Trainer (Wave-5 Foundation R3GAN)."""

    def __init__(self, cfg: TrackBConfig, device: Optional[torch.device] = None) -> None:
        self.cfg = cfg
        set_deterministic_seed(cfg.seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.host_ram_gib = _host_ram_gib()
        if self.host_ram_gib < 24.0:
            try:
                cv2.setNumThreads(1)
            except Exception:
                pass
        if self.cfg.use_amp and self.device.type == "cuda":
            self.amp_dtype, self.use_grad_scaler = _select_cuda_amp_dtype(self.device)
            self.amp_enabled = self.amp_dtype != torch.float32
        else:
            self.amp_dtype = torch.float32
            self.use_grad_scaler = False
            self.amp_enabled = False
        self.scaler_s1_crit = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))
        self.scaler_s1_deg = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))
        self.scaler_teach = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))
        self.scaler_pan = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))
        self.scaler_nce = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))
        self.rng = np.random.default_rng(cfg.seed)
        self._proc_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # Stage-1 modules: Optical forward physics (0.85 um/px 10X) + Anti-stego PR-DegradNet v2 + Spectral Haar Critic.
        self.physics_sim = MKTV8ForwardPhysics(
            magnification=cfg.magnification,
            source_na=0.75,
            target_mpp=cfg.target_mpp,
        ).to(self.device)
        self.degrad_net = PRDegradNetV2(
            hidden_dim=cfg.degrad_hidden,
            num_blocks=cfg.degrad_blocks,
        ).to(self.device)
        self.stage1_critic = SpectralHaarPatchCritic(base_ch=max(16, cfg.base_ch)).to(self.device)

        # Stage-2 modules: BioSim2RealPanopticNet (ZERO new keys -> strict=True ckpt compat!)
        # + Warm-start-safe EMA copy + Closed-Loop H&E Teacher + Negative-Control Synth.
        self.panoptic_net = BioSim2RealPanopticNet(
            base_ch=cfg.base_ch,
            num_cell_classes=6,
            magnification=cfg.magnification,
            dropout=0.10,
        ).to(self.device)
        self.panoptic_ema = copy.deepcopy(self.panoptic_net).to(self.device)
        self.panoptic_ema.eval()
        for p in self.panoptic_ema.parameters():
            p.requires_grad_(False)
        self.he_teacher = CompactHEPanopticTeacher(
            base_ch=max(16, cfg.base_ch // 2),
            num_cell_classes=6,
        ).to(self.device)
        self.neg_synth = SyntheticNegativeControlSynthesizer(magnification=cfg.magnification)

        # Stage-1 & Stage-2 Sim2Real Panoptic Loss suites.
        self.swd_loss = TissueStratifiedPatchSWDLoss(patch_size=5, num_projections=32, num_samples=192)
        self.soft_chrom_loss = SoftDeadzoneBeerLambertChromatinLoss(
            magnification=cfg.magnification,
            ema_decay=0.98,
            deadzone=0.08,
        ).to(self.device)
        self.od_loss = HeteroscedasticBeerLambertODLoss(magnification=cfg.magnification)
        self.inst_loss = HoVerNeXtInstanceLoss(phantom_weight=3.0)
        self.edl_loss = EvidentialDirichletLoss(num_classes=6, kl_weight=0.15, uncertain_weight=1.5)
        self.gland_loss = DifferentiableBettiGlandLoss(topo_weight=0.25, enclosure_weight=0.50)
        self.match_loss = MATCHTopoConsistencyLoss()
        self.mvo_loss = MultiViewOverlapEquivarianceLoss()
        self.real_np_self_loss = RealDomainNuclearSelfTrainingLoss(
            temperature=0.75,
            min_nuclear_frac=0.10,
            max_nuclear_frac=0.26,
        )

        # Wave-5 Real-Domain Modules (stored in OPTIONAL top-level checkpoint keys — ZERO keys added to panoptic_net!):
        # - Frozen Orthogonal Kaiko ViT-B/8 Projected R3GAN + 2-level HaarWaveletHFDiscriminator + PatchGAN-s1
        # - Luminance-Manifold Multi-Layer ConvNeXt-V2 PatchNCE (taps f2/f4/f8, skipping raw f1 per LAW-03!)
        self.foundation_disc: Optional[OrthogonalPathologyProjectedDiscriminator] = None
        self.r3gan_engine: Optional[R3GANFoundationLossEngine] = None
        self.patch_nce_mlp: Optional[PatchSampleMLP] = None
        self.opt_nce: Optional[torch.optim.Optimizer] = None
        if cfg.use_foundation_r3gan:
            self.foundation_disc = OrthogonalPathologyProjectedDiscriminator(
                backbone=cfg.proj_backbone,
                include_haar_hf=cfg.include_haar_hf,
                include_patch_s1=cfg.include_patch_s1,
                dual_scale=cfg.dual_scale_disc,
                shift_jitter=cfg.shift_jitter,
                proj_ch=cfg.proj_ch,
                mock_backbone=cfg.mock_foundation_backbone,
            ).to(self.device)
            ensure_spectral_norm_initialized(self.foundation_disc, n_iters=2)
            self.r3gan_engine = R3GANFoundationLossEngine(
                self.foundation_disc,
                lr_d=cfg.lr_d,
                betas=(0.0, 0.99),
                reg_every=cfg.r3_reg_every,
                r3_burn_in=cfg.r3_burn_in,
                r3_ramp=cfg.r3_ramp,
                gamma_pix_range=(cfg.gamma_pix_min, cfg.gamma_pix_max),
                gamma_feat_range=(cfg.gamma_feat_min, cfg.gamma_feat_max),
                swd_num_proj=128,
                swd_num_quantiles=256,
                use_amp=bool(cfg.use_amp),
            )
            c2, c4, c8 = cfg.base_ch * 2, cfg.base_ch * 4, cfg.base_ch * 6
            self.patch_nce_mlp = PatchSampleMLP([c2, c4, c8], proj_dim=256).to(self.device)
            self.opt_nce = torch.optim.AdamW(self.patch_nce_mlp.parameters(), lr=cfg.lr_nce, weight_decay=1e-4)

        # Real CTUMP disk sampler (falls back seamlessly to procedural GI pairs in smoke tests).
        self.real_sampler = RealCTUMPDiskSampler(
            data_root=cfg.data_root,
            magnification=cfg.magnification,
            patch_size=cfg.patch_size,
            manifest_path=cfg.manifest_path,
            split="train",
            seed=cfg.seed,
        )
        # Real public human GI sampler (0.5x scale-aligned 10X GlaS 70% + CRC-mosaic 30%).
        self.public_gi_sampler = RealPublicGIPanopticSampler(
            public_gi_root=cfg.public_gi_root,
            magnification=cfg.magnification,
            patch_size=cfg.patch_size,
            seed=cfg.seed,
        )
        self._real_gi_samples_served = 0
        self._proc_gi_samples_served = 0
        self.overlap_sampler = RealOverlapPairSampler(
            overlap_manifest_path=cfg.overlap_manifest_path,
            data_root=cfg.data_root,
            tho_paths=self.real_sampler.tho_paths,
            cache=self.real_sampler._cache,
            magnification=cfg.magnification,
            patch_size=cfg.patch_size,
            split="train",
            seed=cfg.seed,
        )
        self.overlap_edge_count = int(self.overlap_sampler.manifest_edge_count)
        self.overlap_resolved_count = len(self.overlap_sampler.edges)
        self._real_overlap_pairs_served = 0

        # Optimizers with disjoint parameter groups for Wave-5 Freeze/Unfreeze schedule:
        # - Group 0 ("enc_panoptic"): stem..stage4 + inst/ct/gland decoders (0.5x LR Phase 1 -> FROZEN Phase 2!)
        # - Group 1 ("ctx"): stage8_conv + global_attn (0.5x LR Phase 1 -> 0.25x LR Phase 2)
        # - Group 2 ("stain"): stain_up4, stain_up2, stain_refine, stain_od_head (1.0x LR Phase 1 & Phase 2)
        self.opt_deg = torch.optim.AdamW(self.degrad_net.parameters(), lr=cfg.lr_stage1, betas=(0.5, 0.999), weight_decay=1e-4)
        self.opt_crit = torch.optim.AdamW(self.stage1_critic.parameters(), lr=cfg.lr_stage1, betas=(0.5, 0.999), weight_decay=1e-4)
        self._pan_groups = self._partition_panoptic_params()
        self.opt_pan = torch.optim.AdamW(
            [
                {
                    "params": self._pan_groups["enc_panoptic"],
                    "lr": cfg.lr_stage2 * cfg.enc_panoptic_lr_mult,
                    "group_name": "enc_panoptic",
                },
                {
                    "params": self._pan_groups["ctx"],
                    "lr": cfg.lr_stage2 * cfg.enc_panoptic_lr_mult,
                    "group_name": "ctx",
                },
                {
                    "params": self._pan_groups["stain"],
                    "lr": cfg.lr_stage2,
                    "group_name": "stain",
                },
            ],
            weight_decay=1e-4,
        )
        self.opt_teach = torch.optim.AdamW(self.he_teacher.parameters(), lr=cfg.lr_stage2 * 2.0, weight_decay=1e-4)
        self.start_stage2_step = 0
        self.stage1_done = False

        if cfg.resume:
            self._try_resume(cfg.resume)

        self.effective_stage1_batch_size = self._resolve_stage1_batch_size()
        pgi = self.public_gi_sampler.summary()
        print(
            f"[TrackB] device={self.device} amp={self.amp_dtype} scaler={self.use_grad_scaler} "
            f"stage1_bs={self.effective_stage1_batch_size} stage2_bs={self.cfg.batch_size} "
            f"grad_accum={max(1, int(self.cfg.grad_accum_steps))} eff_bs={self.cfg.batch_size * max(1, int(self.cfg.grad_accum_steps))} "
            f"base_ch={self.cfg.base_ch} degrad_hidden={self.cfg.degrad_hidden} "
            f"ctump_tho={len(self.real_sampler.tho_paths)} ctump_he={len(self.real_sampler.he_paths)} "
            f"overlap_resolved={self.overlap_resolved_count}/{self.overlap_edge_count} "
            f"public_gi_glas={pgi['glas_pairs']} public_gi_crc={pgi['crc_patches']} "
            f"real_gi_ratio={self.cfg.real_gi_ratio if self.public_gi_sampler.has_real_data else 0.0:.2f} "
            f"r3gan={cfg.use_foundation_r3gan}({cfg.proj_backbone if not cfg.mock_foundation_backbone else 'mock'}) "
            f"burnin={cfg.phase0_burnin_steps} phase1_end={cfg.phase1_end_step} "
            f"ram_gib={self.host_ram_gib:.1f} ram_cache_gib={self.real_sampler._cache.max_bytes / (1024 ** 3):.1f} "
            f"pgi_cache_gib={self.public_gi_sampler._rgb_cache.max_bytes / (1024 ** 3):.1f} "
            f"stage1_done={self.stage1_done} start_s2={self.start_stage2_step}",
            flush=True,
        )

    def _partition_panoptic_params(self) -> Dict[str, List[nn.Parameter]]:
        enc_pan: List[nn.Parameter] = []
        ctx: List[nn.Parameter] = []
        stain: List[nn.Parameter] = []
        for name, param in self.panoptic_net.named_parameters():
            if name.startswith(("stain_up4.", "stain_up2.", "stain_refine.", "stain_od_head.")):
                stain.append(param)
            elif name.startswith(("stage8_conv.", "global_attn.")):
                ctx.append(param)
            else:
                enc_pan.append(param)
        return {"enc_panoptic": enc_pan, "ctx": ctx, "stain": stain}

    def _apply_stage2_phase_schedule(self, local_step: int, total_steps: int) -> Tuple[int, float]:
        """Configure Freeze/Unfreeze (`Phase 0 -> Phase 1 -> Phase 2`), discriminative LRs, and lambda_adv."""
        burnin = max(0, int(self.cfg.phase0_burnin_steps))
        p1_end = max(burnin + 1, int(self.cfg.phase1_end_step))

        if local_step < burnin:
            # Phase 0: Freeze `panoptic_net` & `panoptic_ema` completely while burning in D/Haar/PatchNCE!
            phase = 0
            for p in self.panoptic_net.parameters():
                p.requires_grad_(False)
            self.panoptic_net.eval()
            lam_adv = 0.0
        elif local_step < p1_end:
            # Phase 1: Structural Panoptic + Crypt Anchor (enc+panoptic 0.5x, stain 1.0x, linear lambda_adv ramp)
            phase = 1
            for p in self.panoptic_net.parameters():
                p.requires_grad_(True)
            self.panoptic_net.train()
            lr_g = float(self.cfg.lr_stage2)
            for pg in self.opt_pan.param_groups:
                gname = pg.get("group_name", "")
                pg["lr"] = lr_g if gname == "stain" else lr_g * float(self.cfg.enc_panoptic_lr_mult)
            if self.r3gan_engine is not None:
                for pg in self.r3gan_engine.opt_d.param_groups:
                    pg["lr"] = float(self.cfg.lr_d)
            ramp_den = max(1, min(750, p1_end - burnin))
            ramp = min(1.0, max(0.0, float(local_step - burnin) / float(ramp_den)))
            lam_adv = float(self.cfg.lambda_adv_start) + ramp * (
                float(self.cfg.lambda_adv_end) - float(self.cfg.lambda_adv_start)
            )
        else:
            # Phase 2: Adversarial-HF Chromatin Polish — FREEZE stem..stage4 + inst/ct/gland (0.0x LR)
            # so 10X nuclear/gland/vacuity calibration is strictly preserved!
            phase = 2
            for p in self._pan_groups["enc_panoptic"]:
                p.requires_grad_(False)
                p.grad = None
            for p in self._pan_groups["ctx"]:
                p.requires_grad_(True)
            for p in self._pan_groups["stain"]:
                p.requires_grad_(True)
            self.panoptic_net.train()
            lr_stain = _cosine_lr_with_floor(
                local_step, p1_end, max(total_steps, p1_end + 1), float(self.cfg.phase2_lr_stain), min_lr_ratio=0.20
            )
            lr_d_p2 = _cosine_lr_with_floor(
                local_step, p1_end, max(total_steps, p1_end + 1), float(self.cfg.lr_d) * 0.5, min_lr_ratio=0.20
            )
            for pg in self.opt_pan.param_groups:
                gname = pg.get("group_name", "")
                if gname == "enc_panoptic":
                    pg["lr"] = 0.0
                elif gname == "ctx":
                    pg["lr"] = lr_stain * float(self.cfg.phase2_ctx_lr_mult)
                else:
                    pg["lr"] = lr_stain
            if self.r3gan_engine is not None:
                for pg in self.r3gan_engine.opt_d.param_groups:
                    pg["lr"] = lr_d_p2
            lam_adv = float(self.cfg.lambda_adv_phase2)
        return phase, lam_adv

    def _resolve_stage1_batch_size(self) -> int:
        if self.cfg.stage1_batch_size is not None and int(self.cfg.stage1_batch_size) > 0:
            return int(self.cfg.stage1_batch_size)
        if self.device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
            if vram_gb >= 70.0:
                return 64
            if vram_gb >= 36.0:
                return 32
        return int(self.cfg.batch_size)

    def _try_resume(self, resume_spec: str) -> None:
        ckpt: Optional[Path] = None
        if resume_spec.lower() == "auto":
            step_cands = []
            for p in self.out_dir.glob("track_b_step_*.pt"):
                m = _STEP_CKPT_RE.search(p.name)
                if m:
                    step_cands.append((int(m.group(1)), p))
            if step_cands:
                step_cands.sort(key=lambda x: x[0])
                ckpt = step_cands[-1][1]
            elif (self.out_dir / "track_b_stage1_done.pt").exists():
                ckpt = self.out_dir / "track_b_stage1_done.pt"
            elif (self.out_dir / "track_b_final.pt").exists():
                ckpt = self.out_dir / "track_b_final.pt"
        else:
            p = Path(resume_spec)
            if p.exists():
                ckpt = p
        if ckpt is not None:
            loaded = torch.load(ckpt, map_location=self.device, weights_only=True)
            if "degrad_net" in loaded:
                self.degrad_net.load_state_dict(loaded["degrad_net"], strict=True)
            if "panoptic_net" in loaded:
                self.panoptic_net.load_state_dict(loaded["panoptic_net"], strict=True)
            # Warm-start-safe EMA initialization: inherit panoptic_ema if saved, else mirror loaded panoptic_net!
            if "panoptic_ema" in loaded:
                self.panoptic_ema.load_state_dict(loaded["panoptic_ema"], strict=True)
            elif "panoptic_net" in loaded:
                self.panoptic_ema.load_state_dict(loaded["panoptic_net"], strict=True)
            if "he_teacher" in loaded:
                self.he_teacher.load_state_dict(loaded["he_teacher"], strict=True)
            if "soft_chrom_loss" in loaded:
                self.soft_chrom_loss.load_state_dict(loaded["soft_chrom_loss"], strict=False)
            if self.patch_nce_mlp is not None and "patch_nce_mlp" in loaded:
                self.patch_nce_mlp.load_state_dict(loaded["patch_nce_mlp"], strict=True)
            if self.r3gan_engine is not None and "r3gan_bundle" in loaded:
                try:
                    self.r3gan_engine.load_state_dict_bundle(loaded["r3gan_bundle"])
                except Exception:
                    pass
            if self.use_grad_scaler:
                if "scaler_pan" in loaded and isinstance(loaded["scaler_pan"], dict):
                    self.scaler_pan.load_state_dict(loaded["scaler_pan"])
                if "scaler_nce" in loaded and isinstance(loaded["scaler_nce"], dict):
                    self.scaler_nce.load_state_dict(loaded["scaler_nce"])
                if "scaler_teach" in loaded and isinstance(loaded["scaler_teach"], dict):
                    self.scaler_teach.load_state_dict(loaded["scaler_teach"])
            self.stage1_done = bool(loaded.get("stage1_done", False))
            if self.cfg.reset_stage2_step_on_resume:
                self.start_stage2_step = 0
            else:
                self.start_stage2_step = int(loaded.get("stage2_step", 0))

    def _amp_ctx(self):
        if self.amp_enabled and self.device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype)
        return torch.amp.autocast(device_type=self.device.type, enabled=False)

    def _backward_with_scaler(
        self,
        scaler: torch.amp.GradScaler,
        loss: torch.Tensor,
        *,
        retain_graph: bool = False,
    ) -> None:
        if self.use_grad_scaler:
            scaler.scale(loss).backward(retain_graph=retain_graph)
        else:
            loss.backward(retain_graph=retain_graph)

    def _sample_one_gi_item(self, use_real: bool, seed_val: int) -> Dict[str, np.ndarray]:
        rng_local = np.random.default_rng(int(seed_val))
        if use_real and self.public_gi_sampler.has_real_data:
            return self.public_gi_sampler.sample_one(rng_local)
        return generate_procedural_gi_sample(self.cfg.patch_size, self.cfg.magnification, rng_local)

    def _sample_labeled_gi_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        seeds = self.rng.integers(0, 2**31 - 1, size=batch_size)
        use_real_flags: List[bool] = []
        if self.public_gi_sampler.has_real_data and self.cfg.real_gi_ratio > 0.0:
            draws = self.rng.random(size=batch_size)
            use_real_flags = [bool(d < self.cfg.real_gi_ratio) for d in draws]
        else:
            use_real_flags = [False] * batch_size

        n_real = sum(1 for f in use_real_flags if f)
        self._real_gi_samples_served += n_real
        self._proc_gi_samples_served += batch_size - n_real

        if batch_size >= 4 and (self.device.type == "cuda" or self.public_gi_sampler.has_real_data):
            if self._proc_pool is None:
                max_w = 4 if self.host_ram_gib < 24.0 else 16
                n_w = min(max_w, max(2, os.cpu_count() or 2))
                self._proc_pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_w)
            futs = [
                self._proc_pool.submit(self._sample_one_gi_item, use_real_flags[i], int(seeds[i]))
                for i in range(batch_size)
            ]
            items = [f.result() for f in futs]
        else:
            items = [self._sample_one_gi_item(use_real_flags[i], int(seeds[i])) for i in range(batch_size)]

        def _to_dev(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(arr)
            if self.device.type == "cuda":
                return t.pin_memory().to(self.device, non_blocking=True)
            return t.to(self.device)

        return {
            "he_rgb_01": _to_dev(np.stack([x["he_rgb_01"] for x in items])),
            "inst_map": np.stack([x["inst_map"] for x in items]),
            "np_mask": _to_dev(np.stack([x["np_mask"] for x in items])),
            "hv_map": _to_dev(np.stack([x["hv_map"] for x in items])),
            "ct_label": _to_dev(np.stack([x["ct_label"] for x in items])),
            "gland_mask": _to_dev(np.stack([x["gland_mask"] for x in items])),
            "tissue_mask": _to_dev(np.stack([x["tissue_mask"] for x in items])),
        }

    def _sample_real_ctump_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.real_sampler.has_real_data:
            return self.real_sampler.sample_batch(batch_size, self.device)
        # Fallback synthetic real-like CTUMP unstained & H&E for CPU smoke testing.
        gi = self._sample_labeled_gi_batch(batch_size)
        with torch.no_grad():
            phys = self.physics_sim(gi["he_rgb_01"], gi["tissue_mask"], randomize_optics=True)
        return phys["tho_phys_01"], gi["he_rgb_01"]

    def train_stage1_step(self) -> Dict[str, float]:
        self.degrad_net.train()
        self.stage1_critic.train()
        real_tho, real_he = self._sample_real_ctump_batch(self.effective_stage1_batch_size)
        m_real_gl, _ = compute_local_clean_glass_mask(real_tho)
        m_real_tho = (1.0 - m_real_gl).clamp(0.0, 1.0)

        with torch.no_grad():
            phys = self.physics_sim(real_he, randomize_optics=True, apply_differential_otf=True)

        # 1. Update Spectral Haar Critic.
        use_scaler = bool(self.use_grad_scaler)
        self.opt_crit.zero_grad(set_to_none=True)
        with self._amp_ctx():
            synth_tho_det = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"]).detach()
            loss_d = stage1_critic_hinge_loss(self.stage1_critic(real_tho), self.stage1_critic(synth_tho_det))
        self._backward_with_scaler(self.scaler_s1_crit, loss_d.float())
        if use_scaler:
            self.scaler_s1_crit.unscale_(self.opt_crit)
            torch.nn.utils.clip_grad_norm_(self.stage1_critic.parameters(), max_norm=5.0)
            self.scaler_s1_crit.step(self.opt_crit)
            self.scaler_s1_crit.update()
        else:
            self.opt_crit.step()

        # 2. Update PR-DegradNet v2 (anti-stego 1D bottleneck -> match FFT Log-PSD + SWD + Contrast/HP + Critic).
        self.opt_deg.zero_grad(set_to_none=True)
        with self._amp_ctx():
            synth_tho = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"])
            l_gan = stage1_gen_hinge_loss(self.stage1_critic(synth_tho))
            l_fft = compute_2d_fft_log_psd_loss(synth_tho, real_tho)
            l_swd = self.swd_loss(synth_tho, real_tho, phys["tissue_mask"], m_real_tho)
            l_contrast = compute_stage1_contrast_loss(synth_tho, real_tho, phys["tissue_mask"], m_real_tho)
            loss_g = (0.25 * l_gan.float() + 2.0 * l_fft.float() + 2.0 * l_swd.float() + 0.65 * l_contrast.float())
        self._backward_with_scaler(self.scaler_s1_deg, loss_g)
        if use_scaler:
            self.scaler_s1_deg.unscale_(self.opt_deg)
            torch.nn.utils.clip_grad_norm_(self.degrad_net.parameters(), max_norm=5.0)
            self.scaler_s1_deg.step(self.opt_deg)
            self.scaler_s1_deg.update()
        else:
            self.opt_deg.step()

        return {
            "s1_loss_d": float(loss_d.item()),
            "s1_loss_g": float(loss_g.item()),
            "s1_fft": float(l_fft.item()),
            "s1_swd": float(l_swd.item()),
            "s1_contrast": float(l_contrast.item()),
        }

    def train_stage2_step(self, step: int, total_steps: int) -> Dict[str, float]:
        self.degrad_net.eval()
        local_step = max(0, int(step) - int(self.start_stage2_step))
        phase, lam_adv = self._apply_stage2_phase_schedule(local_step, max(1, int(total_steps) - int(self.start_stage2_step)))
        in_burnin = phase == 0
        accum = max(1, int(self.cfg.grad_accum_steps))
        inv_accum = 1.0 / float(accum)
        use_scaler = bool(self.use_grad_scaler)
        dev_type = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"

        micro_records: List[Dict[str, float]] = []
        for micro_idx in range(accum):
            is_first_micro = micro_idx == 0
            is_last_micro = micro_idx == (accum - 1)

            # 1. Sample 0.5x scale-aligned (1.0 um/px) labeled GI batch + per-sample hard negative controls.
            gi = self._sample_labeled_gi_batch(self.cfg.batch_size)
            he_gt = gi["he_rgb_01"].clone()
            np_gt = gi["np_mask"].clone()
            hv_gt = gi["hv_map"].clone()
            ct_gt = gi["ct_label"].clone()
            gl_gt = gi["gland_mask"].clone()
            tis_gt = gi["tissue_mask"].clone()
            ghost_mask = torch.zeros_like(np_gt)
            uncertain_mask = (1.0 - tis_gt).clamp(0.0, 1.0)
            rbc_mask = torch.zeros_like(np_gt)

            bsz = he_gt.shape[0]
            nc_modes = ("ghost_crypt", "anucleate_rbc", "defocus_oob")
            if self.cfg.neg_control_prob > 0.0 and bsz > 0:
                for bi in range(bsz):
                    force_one = (bsz >= 2) and (bi == bsz - 1)
                    if force_one or (float(self.rng.random()) < self.cfg.neg_control_prob):
                        mode = nc_modes[(step * accum + micro_idx + bi) % len(nc_modes)]
                        nc = self.neg_synth.apply(
                            he_gt[bi : bi + 1],
                            np_gt[bi : bi + 1],
                            ct_gt[bi : bi + 1],
                            gl_gt[bi : bi + 1],
                            mode=mode,
                            seed=self.cfg.seed + (step * accum + micro_idx) * 31 + bi,
                        )
                        he_gt[bi : bi + 1] = nc["he_rgb_01"]
                        np_gt[bi : bi + 1] = nc["np_mask"]
                        ct_gt[bi : bi + 1] = nc["ct_label"]
                        gl_gt[bi : bi + 1] = nc["gland_mask"]
                        ghost_mask[bi : bi + 1] = nc["ghost_mask"]
                        uncertain_mask[bi : bi + 1] = torch.maximum(
                            uncertain_mask[bi : bi + 1], nc["uncertain_mask"]
                        )
                        rbc_mask[bi : bi + 1] = nc["rbc_mask"]
                        if mode in ("ghost_crypt", "anucleate_rbc"):
                            hv_gt[bi : bi + 1] = hv_gt[bi : bi + 1] * (1.0 - nc["ghost_mask"])

            # Sample real CTUMP unstained + UNTOUCHED RAW real CTUMP H&E + physical 3x3 overlap pair.
            real_tho, real_he = self._sample_real_ctump_batch(self.cfg.batch_size)
            real_tho_a, real_tho_b, H_a_to_b, n_real_ov = self.overlap_sampler.sample_batch(
                self.cfg.batch_size, real_tho, self.rng
            )
            self._real_overlap_pairs_served += n_real_ov

            # Synthesize 0.00-px CTUMP-calibrated unstained input through frozen PR-DegradNet v2 + ARB-01 native I0.
            with torch.no_grad():
                phys = self.physics_sim(he_gt, tis_gt, randomize_optics=True, apply_differential_otf=True)
                x_sim_tho = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"])
                x_sim_tho = align_sim2real_contrast_hp_torch(x_sim_tho, real_tho_a, phys["tissue_mask"])
                if float(rbc_mask.sum().item()) > 0.5:
                    heme_scale = torch.tensor([1.03, 0.74, 0.96], device=x_sim_tho.device, dtype=x_sim_tho.dtype).view(1, 3, 1, 1)
                    x_sim_tho = torch.where(rbc_mask > 0.5, (x_sim_tho * heme_scale).clamp(0.0, 1.0), x_sim_tho)
                he_gt_q95 = torch.quantile(he_gt.float().flatten(2), 0.95, dim=2).view(bsz, 3, 1, 1)
                he_gt_i0 = he_gt_q95.clamp(0.75, 0.99)
                c_h_gt, c_e_gt, _ = beer_lambert_unmix_torch(he_gt, magnification=self.cfg.magnification, i0=he_gt_i0)

                # ARB-01 Physics-Matched Native I0 Estimation on UNTOUCHED RAW real_he (0 brightness shortcut!):
                prof = CTUMP_OPTICS_PROFILES.get(self.cfg.magnification, CTUMP_OPTICS_PROFILES["10X"])
                i0_real_b = estimate_batch_native_i0(
                    real_he, fallback_i0=prof["i0_he"], clamp_range=(0.58, 0.92)
                ).to(device=real_he.device, dtype=torch.float32)
                m_real_he_glass, m_real_he_tis = _compute_he_tissue_glass_masks_torch(real_he)
                real_he_m11 = (real_he.float().clamp(0.0, 1.0) * 2.0 - 1.0)

            # 2. Update CompactHEPanopticTeacher on 0.5x scale-aligned ground-truth Real H&E.
            for p in self.he_teacher.parameters():
                p.requires_grad_(True)
            self.he_teacher.train()
            if is_first_micro:
                self.opt_teach.zero_grad(set_to_none=True)
            with self._amp_ctx():
                t_out = self.he_teacher(he_gt)
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                l_t_np = F.binary_cross_entropy_with_logits(t_out["inst_np_logit"].float(), np_gt.float())
                l_t_hv = F.mse_loss(t_out["inst_hv"].float(), hv_gt.float())
                l_t_gl = F.binary_cross_entropy_with_logits(t_out["gland_logits"].float(), gl_gt.float())
                loss_teacher = (l_t_np + l_t_hv + l_t_gl) * inv_accum
            self._backward_with_scaler(self.scaler_teach, loss_teacher)
            if is_last_micro:
                if use_scaler:
                    self.scaler_teach.unscale_(self.opt_teach)
                    torch.nn.utils.clip_grad_norm_(self.he_teacher.parameters(), max_norm=5.0)
                    self.scaler_teach.step(self.opt_teach)
                    self.scaler_teach.update()
                else:
                    self.opt_teach.step()

            # ------------------------------------------------------------------
            # PHASE 0 (Cold-Start D/Haar/PatchNCE Burn-In): panoptic_net & EMA 100% FROZEN!
            # ------------------------------------------------------------------
            if in_burnin:
                with torch.no_grad(), self._amp_ctx():
                    out_burn = self.panoptic_net(real_tho_a, i0_ref=i0_real_b, return_feats=True)
                    fake_disc_m11_det = (out_burn["virt_he_01"].float().clamp(0.0, 1.0) * 2.0 - 1.0).detach()
                    m_real_glass_a = out_burn["glass_mask"]
                    m_real_tis_a = (1.0 - m_real_glass_a).clamp(0.0, 1.0)
                    self.soft_chrom_loss.update_real_stats(real_he, m_real_he_tis, m_real_he_glass, i0_real=i0_real_b)

                d_logs: Dict[str, float] = {}
                if self.r3gan_engine is not None:
                    d_logs = self.r3gan_engine.d_step(
                        real_he_m11,
                        fake_disc_m11_det,
                        step=local_step,
                        micro_step=micro_idx,
                        accum_steps=accum,
                    )

                s2_nce = 0.0
                if self.patch_nce_mlp is not None and self.opt_nce is not None:
                    with torch.no_grad():
                        with torch.amp.autocast(device_type=dev_type, enabled=False):
                            ch_b = out_burn["stain_mu_ch"].float().clamp(0.0, 2.8)
                            ce_b = out_burn["stain_mu_ce"].float().clamp(0.0, 2.8)
                            i0_lum_b = (0.299 * i0_real_b[:, 0:1] + 0.587 * i0_real_b[:, 1:2] + 0.114 * i0_real_b[:, 2:3]).detach()
                            v_dry_lum3_b = (i0_lum_b * torch.pow(10.0, -(0.34 * ch_b + 0.12 * ce_b))).clamp(0.0, 1.0).expand(-1, 3, -1, -1)
                        with self._amp_ctx():
                            _, q2, q4, q8, _ = self.panoptic_net.encode(v_dry_lum3_b)
                        k_feats = [out_burn["enc_f2"].detach(), out_burn["enc_f4"].detach(), out_burn["enc_f8"].detach()]
                        q_feats = [q2.detach(), q4.detach(), q8.detach()]
                    if is_first_micro:
                        self.opt_nce.zero_grad(set_to_none=True)
                    with self._amp_ctx():
                        l_nce_b, _ = compute_multilayer_patchnce(
                            q_feats,
                            k_feats,
                            self.patch_nce_mlp,
                            m_tis_01=m_real_tis_a,
                            num_patches=self.cfg.nce_num_patches,
                            tissue_frac=self.cfg.nce_tissue_frac,
                            tau=self.cfg.nce_tau,
                            pool2_indices=(0, 1),
                        )
                    self._backward_with_scaler(self.scaler_nce, l_nce_b.float() * inv_accum)
                    if is_last_micro:
                        if use_scaler:
                            self.scaler_nce.unscale_(self.opt_nce)
                            torch.nn.utils.clip_grad_norm_(self.patch_nce_mlp.parameters(), max_norm=2.0)
                            self.scaler_nce.step(self.opt_nce)
                            self.scaler_nce.update()
                        else:
                            torch.nn.utils.clip_grad_norm_(self.patch_nce_mlp.parameters(), max_norm=2.0)
                            self.opt_nce.step()
                    s2_nce = float(l_nce_b.detach().item())

                total_gi = max(self._real_gi_samples_served + self._proc_gi_samples_served, 1)
                micro_records.append(
                    {
                        "s2_phase": 0.0,
                        "s2_total": float(d_logs.get("loss_d", 0.0)) + s2_nce,
                        "s2_od": 0.0,
                        "s2_inst": 0.0,
                        "s2_edl": 0.0,
                        "s2_gland": 0.0,
                        "s2_closed_loop": 0.0,
                        "s2_match": 0.0,
                        "s2_mvo": 0.0,
                        "s2_delta_overlap": 0.0,
                        "s2_d_loss": float(d_logs.get("loss_d", 0.0)),
                        "s2_g_adv": 0.0,
                        "s2_kaiko_swd": 0.0,
                        "s2_patch_nce": s2_nce,
                        "s2_soft_chrom": 0.0,
                        "s2_np_tis_mean": float((torch.sigmoid(out_burn["inst_np_logit"].float()) * m_real_tis_a).sum().item() / (m_real_tis_a.sum().item() + 1.0)),
                        "s2_glass_np": 0.0,
                        "s2_real_overlap_hits": float(n_real_ov),
                        "s2_mean_vacuity": float(out_burn["ct_vacuity"].mean().item()),
                        "s2_real_gi_frac": round(self._real_gi_samples_served / float(total_gi), 4),
                    }
                )
                continue

            # ------------------------------------------------------------------
            # PHASE 1 & PHASE 2: Joint Sim2Real Panoptic + Real CTUMP Foundation R3GAN + PatchNCE + Kaiko SWD
            # ------------------------------------------------------------------
            if is_first_micro:
                self.opt_pan.zero_grad(set_to_none=True)
                if self.opt_nce is not None:
                    self.opt_nce.zero_grad(set_to_none=True)
            anneal = min(1.0, float(step + 1) / max(float(total_steps) * 0.35, 1.0))

            for p in self.he_teacher.parameters():
                p.requires_grad_(False)

            # Micro-Pass 1: 0.5x Scale-Aligned Sim2Real Panoptic Supervision + Closed-Loop Teacher gradients.
            # (In Phase 2, enc_panoptic params have requires_grad=False so only ctx + decoder_stain update from OD/loop!)
            with self._amp_ctx():
                out_sim = self.panoptic_net(x_sim_tho, i0_ref=he_gt_i0)
                t_virt = self.he_teacher(out_sim["virt_he_01"])
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                l_od = self.od_loss(
                    out_sim["stain_mu_ch"],
                    out_sim["stain_mu_ce"],
                    out_sim["stain_logvar_ch"],
                    out_sim["stain_logvar_ce"],
                    out_sim["virt_od"],
                    c_h_gt,
                    c_e_gt,
                    tis_gt,
                )
                l_inst = self.inst_loss(
                    out_sim["inst_np_logit"],
                    out_sim["inst_hv"],
                    out_sim["inst_seed_logit"],
                    out_sim["inst_bnd_logit"],
                    np_gt,
                    hv_gt,
                    ghost_mask=ghost_mask,
                )
                l_edl = self.edl_loss(
                    out_sim["ct_alpha"],
                    out_sim["ct_vacuity"],
                    ct_gt,
                    uncertain_mask=uncertain_mask,
                    anneal_factor=anneal,
                )
                l_gland = self.gland_loss(out_sim["gland_logits"], gl_gt)
                l_closed_loop = (
                    F.binary_cross_entropy_with_logits(t_virt["inst_np_logit"].float(), np_gt.float())
                    + F.mse_loss(t_virt["inst_hv"].float(), hv_gt.float())
                    + F.binary_cross_entropy_with_logits(t_virt["gland_logits"].float(), gl_gt.float())
                )
                if phase == 2:
                    loss_sim = 1.0 * l_od["od_total"] + 0.4 * l_closed_loop
                else:
                    loss_sim = (
                        1.0 * l_od["od_total"]
                        + 1.5 * l_inst["inst_total"]
                        + 1.0 * l_edl["edl_total"]
                        + 1.0 * l_gland["gland_total"]
                        + 0.4 * l_closed_loop
                    )

            s2_od = float(l_od["od_total"].detach().item())
            s2_inst = float(l_inst["inst_total"].detach().item())
            s2_edl = float(l_edl["edl_total"].detach().item())
            s2_gland = float(l_gland["gland_total"].detach().item())
            s2_closed_loop = float(l_closed_loop.detach().item())
            s2_mean_vacuity = float(out_sim["ct_vacuity"].detach().mean().item())
            loss_sim_val = float(loss_sim.detach().item())
            self._backward_with_scaler(self.scaler_pan, loss_sim.float() * inv_accum)
            del out_sim, t_virt, l_od, l_inst, l_edl, l_gland, l_closed_loop, loss_sim

            # Micro-Pass 2: Real CTUMP 10X Foundation-Projected R3GAN + HaarHF + Luminance deep_pool2 PatchNCE
            #               + Zero-Extra-ViT Kaiko Token SWD + Soft Deadzone Chromatin + 3x3 MVO + MATCH!
            # Step 2a: Forward out_real_a1 (ARB-01 native-I0 rendered!) & MATCH dropout pass.
            with self._amp_ctx():
                out_real_a1 = self.panoptic_net(real_tho_a, i0_ref=i0_real_b, return_feats=True)
                out_real_a2 = self.panoptic_net(real_tho_a, i0_ref=i0_real_b)
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                l_match = self.match_loss(out_real_a1, out_real_a2)
                loss_match = 0.35 * l_match
            s2_match = float(l_match.detach().item())
            loss_match_val = float(loss_match.detach().item())
            if loss_match.requires_grad:
                self._backward_with_scaler(self.scaler_pan, loss_match.float() * inv_accum, retain_graph=True)
            del out_real_a2, l_match, loss_match

            # Step 2b: Update Frozen-Kaiko Projected R3GAN + HaarWaveletHF + PatchGAN-s1 (and lazy Split-Space R1/R2!)
            fake_disc_m11 = (out_real_a1["virt_he_01"].float().clamp(0.0, 1.0) * 2.0 - 1.0)
            d_logs = {}
            if self.r3gan_engine is not None:
                d_logs = self.r3gan_engine.d_step(
                    real_he_m11,
                    fake_disc_m11.detach(),
                    step=local_step,
                    micro_step=micro_idx,
                    accum_steps=accum,
                )

            # Step 2c: Generator Real-Domain Tail (MVO + R3GAN-G + Kaiko Token SWD w/ OPUS-CRIT-02 glass mask
            #          + Luminance deep_pool2 PatchNCE + Soft Deadzone Chromatin + Clean Glass & Zero-Glass-NP Locks).
            with self._amp_ctx():
                out_real_b = self.panoptic_net(real_tho_b, i0_ref=i0_real_b)
                m_real_glass_a = out_real_a1["glass_mask"]
                m_real_tis_a = (1.0 - m_real_glass_a).clamp(0.0, 1.0)
                d_heme_a = out_real_a1["delta_heme_perp"]

                # Foundation Projected R3GAN G-loss + Zero-Extra-ViT Foreground-Token Kaiko SWD (0.0 glass grad!)
                l_adv_swd = torch.zeros((), device=self.device, dtype=torch.float32)
                g_adv_logs: Dict[str, float] = {}
                if self.r3gan_engine is not None:
                    l_adv_swd, g_adv_logs = self.r3gan_engine.compute_g_adv_and_swd(
                        real_he_m11,
                        fake_disc_m11,
                        m_tis_fake_01=m_real_tis_a,
                        m_tis_real_01=m_real_he_tis,
                        lambda_adv=lam_adv,
                        lambda_swd=self.cfg.lambda_kaiko_swd,
                    )

                # Dry-Mass Optical Transmittance Multi-Layer ConvNeXt-V2 PatchNCE (taps f2/f4/f8, skipping raw f1 per LAW-03!).
                # Freezes panoptic_net parameters & dropout during query encode so gradients update ONLY stain_od_head
                # and never erase Wave-5.1 R-B Mie dispersion filters or invert Green-band Eosin stroma!
                l_patch_nce = torch.zeros((), device=self.device, dtype=torch.float32)
                if self.patch_nce_mlp is not None and self.cfg.lambda_patch_nce > 0.0:
                    with torch.amp.autocast(device_type=dev_type, enabled=False):
                        ch_q = out_real_a1["stain_mu_ch"].float().clamp(0.0, 2.8)
                        ce_q = out_real_a1["stain_mu_ce"].float().clamp(0.0, 2.8)
                        i0_lum = (0.299 * i0_real_b[:, 0:1] + 0.587 * i0_real_b[:, 1:2] + 0.114 * i0_real_b[:, 2:3]).detach()
                        v_dry_lum3 = (i0_lum * torch.pow(10.0, -(0.34 * ch_q + 0.12 * ce_q))).clamp(0.0, 1.0).expand(-1, 3, -1, -1)

                    saved_req = [(p, p.requires_grad) for p in self.panoptic_net.parameters()]
                    was_tr = self.panoptic_net.training
                    try:
                        self.panoptic_net.eval()
                        for p, _ in saved_req:
                            p.requires_grad_(False)
                        _, q2, q4, q8, _ = self.panoptic_net.encode(v_dry_lum3)
                    finally:
                        for p, req in saved_req:
                            p.requires_grad_(req)
                        self.panoptic_net.train(was_tr)

                    k_feats = [out_real_a1["enc_f2"].detach(), out_real_a1["enc_f4"].detach(), out_real_a1["enc_f8"].detach()]
                    l_patch_nce, _ = compute_multilayer_patchnce(
                        [q2, q4, q8],
                        k_feats,
                        self.patch_nce_mlp,
                        m_tis_01=m_real_tis_a,
                        num_patches=self.cfg.nce_num_patches,
                        tissue_frac=self.cfg.nce_tissue_frac,
                        tau=self.cfg.nce_tau,
                        pool2_indices=(0, 1),
                    )

            # All optical, MVO, chromatin, glass-lock & tail reductions strictly in FP32
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                l_mvo = self.mvo_loss(out_real_a1, out_real_b, H_a_to_b)
                l_soft_chrom, chrom_logs = self.soft_chrom_loss(
                    out_real_a1["stain_mu_ch"],
                    out_real_a1["stain_mu_ce"],
                    m_real_tis_a,
                    real_he,
                    m_real_he_tis,
                    m_real_he_glass,
                    i0_real=i0_real_b,
                )

                # Clean-glass zero-OD (including glass-tissue rim via m_glass^0.5) + zero-glass/RBC-NP + high vacuity
                m_glass_rim = m_real_glass_a.float().clamp(0.0, 1.0).pow(0.5)
                l_real_glass = (
                    (out_real_a1["stain_mu_ch"].float().pow(2) + out_real_a1["stain_mu_ce"].float().pow(2))
                    * m_glass_rim
                ).sum() / m_glass_rim.sum().clamp(min=1.0)

                m_zero_np = ((m_real_glass_a.float() > 0.5).float() + (d_heme_a.float() >= 0.05).float() * m_real_tis_a.float()).clamp(0.0, 1.0)
                if float(m_zero_np.sum().item()) > 0.5 and phase == 1:
                    bce_z = F.binary_cross_entropy_with_logits(
                        out_real_a1["inst_np_logit"].float(),
                        torch.zeros_like(out_real_a1["inst_np_logit"].float()),
                        reduction="none",
                    )
                    l_glass_np = (bce_z * m_zero_np).sum() / (m_zero_np.sum() + 1.0)
                else:
                    l_glass_np = torch.zeros((), device=self.device, dtype=torch.float32)

                if phase == 1:
                    l_np_self_dict = self.real_np_self_loss(
                        out_real_a1,
                        out_real_b,
                        H_a_to_b,
                        real_tho_a,
                        m_real_tis_a,
                        delta_heme_perp_a=d_heme_a,
                    )
                    l_real_np_self = 0.35 * l_np_self_dict["total"]
                    l_real_glass_vac = (
                        (1.0 - out_real_a1["ct_vacuity"].float()).pow(2) * m_real_glass_a.float()
                    ).sum() / m_real_glass_a.float().sum().clamp(min=1.0)
                else:
                    l_real_np_self = torch.zeros((), device=self.device, dtype=torch.float32)
                    l_real_glass_vac = torch.zeros((), device=self.device, dtype=torch.float32)

                loss_real_tail = (
                    0.50 * l_mvo["mvo_total"].float()
                    + l_adv_swd.float()
                    + self.cfg.lambda_patch_nce * l_patch_nce.float()
                    + self.cfg.lambda_soft_chromatin * l_soft_chrom.float()
                    + self.cfg.lambda_real_glass_lock * l_real_glass.float()
                    + self.cfg.lambda_real_glass_np * l_glass_np.float()
                    + self.cfg.lambda_real_glass_vacuity * l_real_glass_vac.float()
                    + l_real_np_self.float()
                )

            s2_mvo = float(l_mvo["mvo_total"].detach().item())
            s2_delta_overlap = float(l_mvo["delta_overlap_mean"].detach().item())
            s2_g_adv = float(g_adv_logs.get("loss_g_adv", 0.0))
            s2_kaiko_swd = float(g_adv_logs.get("loss_g_swd", 0.0))
            s2_patch_nce = float(l_patch_nce.detach().item())
            s2_soft_chrom = float(l_soft_chrom.detach().item())
            s2_glass_np = float(l_glass_np.detach().item())
            s2_np_tis_mean = float(
                (torch.sigmoid(out_real_a1["inst_np_logit"].detach().float()) * m_real_tis_a.float()).sum().item()
                / (m_real_tis_a.float().sum().item() + 1.0)
            )
            loss_real_tail_val = float(loss_real_tail.detach().item())
            if loss_real_tail.requires_grad:
                self._backward_with_scaler(self.scaler_pan, loss_real_tail * inv_accum)
            del (
                out_real_a1,
                out_real_b,
                fake_disc_m11,
                l_mvo,
                l_adv_swd,
                l_patch_nce,
                l_soft_chrom,
                m_real_glass_a,
                m_glass_rim,
                m_real_tis_a,
                l_real_glass,
                l_glass_np,
                l_real_glass_vac,
                loss_real_tail,
            )

            for p in self.he_teacher.parameters():
                p.requires_grad_(True)

            if is_last_micro:
                nce_has_grad = (
                    self.patch_nce_mlp is not None
                    and self.opt_nce is not None
                    and any(p.grad is not None for p in self.patch_nce_mlp.parameters())
                )
                if use_scaler:
                    self.scaler_pan.unscale_(self.opt_pan)
                    if nce_has_grad and self.opt_nce is not None:
                        self.scaler_pan.unscale_(self.opt_nce)
                    torch.nn.utils.clip_grad_norm_(self.panoptic_net.parameters(), max_norm=2.0)
                    self.scaler_pan.step(self.opt_pan)
                    if nce_has_grad and self.patch_nce_mlp is not None and self.opt_nce is not None:
                        torch.nn.utils.clip_grad_norm_(self.patch_nce_mlp.parameters(), max_norm=2.0)
                        self.scaler_pan.step(self.opt_nce)
                    self.scaler_pan.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.panoptic_net.parameters(), max_norm=2.0)
                    self.opt_pan.step()
                    if nce_has_grad and self.patch_nce_mlp is not None and self.opt_nce is not None:
                        torch.nn.utils.clip_grad_norm_(self.patch_nce_mlp.parameters(), max_norm=2.0)
                        self.opt_nce.step()

                # Warm-start-safe fixed-decay EMA update (`HIGH-04`: never resets on step=0!)
                ema_d = self.cfg.ema_decay_phase2 if phase == 2 else self.cfg.ema_decay
                _ema_update_fixed(self.panoptic_net, self.panoptic_ema, decay=ema_d)

            total_gi = max(self._real_gi_samples_served + self._proc_gi_samples_served, 1)
            micro_records.append(
                {
                    "s2_phase": float(phase),
                    "s2_total": loss_sim_val + loss_match_val + loss_real_tail_val,
                    "s2_od": s2_od,
                    "s2_inst": s2_inst,
                    "s2_edl": s2_edl,
                    "s2_gland": s2_gland,
                    "s2_closed_loop": s2_closed_loop,
                    "s2_match": s2_match,
                    "s2_mvo": s2_mvo,
                    "s2_delta_overlap": s2_delta_overlap,
                    "s2_d_loss": float(d_logs.get("loss_d", 0.0)),
                    "s2_g_adv": s2_g_adv,
                    "s2_kaiko_swd": s2_kaiko_swd,
                    "s2_patch_nce": s2_patch_nce,
                    "s2_soft_chrom": s2_soft_chrom,
                    "s2_chrom_hdom": float(chrom_logs.get("chrom_hdom", 0.0)),
                    "s2_np_tis_mean": s2_np_tis_mean,
                    "s2_glass_np": s2_glass_np,
                    "s2_real_overlap_hits": float(n_real_ov),
                    "s2_mean_vacuity": s2_mean_vacuity,
                    "s2_real_gi_frac": round(self._real_gi_samples_served / float(total_gi), 4),
                }
            )

        out_m = {
            k: float(np.mean([r[k] for r in micro_records if k in r]))
            for k in micro_records[-1]
        }
        out_m["s2_phase"] = micro_records[-1]["s2_phase"]
        out_m["s2_real_gi_frac"] = micro_records[-1]["s2_real_gi_frac"]
        out_m["s2_grad_accum_steps"] = float(accum)
        out_m["s2_effective_bs"] = float(self.cfg.batch_size * accum)
        return out_m

    @torch.no_grad()
    def evaluate_validation_snapshot(self) -> Dict[str, object]:
        """Run Stage-1 anti-stego audit + Stage-2 4-way panoptic hallucination audit."""
        self.degrad_net.eval()
        self.panoptic_net.eval()
        gi = self._sample_labeled_gi_batch(1)
        phys = self.physics_sim(gi["he_rgb_01"], gi["tissue_mask"], randomize_optics=False)
        x_sim = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"])

        # Steganography audit + native 1:1 Laplacian variance.
        x_sim_hwc = x_sim[0].permute(1, 2, 0).cpu().numpy()
        ch_np = phys["c_h"][0, 0].cpu().numpy()
        ce_np = phys["c_e"][0, 0].cpu().numpy()
        tis_np = phys["tissue_mask"][0, 0].cpu().numpy()
        stego = run_steganography_audit(x_sim_hwc, ch_np, ce_np, tis_np, seed=self.cfg.seed)
        lap_var = compute_native_laplacian_var(x_sim_hwc, tis_np)

        # Stage-2 4-way panoptic evaluation on predicted binary components + cell types.
        out = self.panoptic_net(x_sim)
        np_prob = torch.sigmoid(out["inst_np_logit"][0, 0]).cpu().numpy()
        _, pred_inst = cv2.connectedComponents((np_prob > 0.5).astype(np.uint8), connectivity=4)
        pred_type = (out["ct_prob"][0].argmax(dim=0).cpu().numpy() + 1) * (pred_inst > 0)
        pred_wall = (torch.sigmoid(out["gland_logits"][0, 2]).cpu().numpy() > 0.5).astype(np.uint8)
        gt_wall = (gi["gland_mask"][0, 2].cpu().numpy() > 0.5).astype(np.uint8)

        panoptic = compute_four_way_panoptic_audit(
            pred_inst_map=pred_inst,
            pred_type_map=pred_type,
            gt_inst_map=gi["inst_map"][0],
            gt_type_map=gi["ct_label"][0].cpu().numpy(),
            pred_gland_wall=pred_wall,
            gt_gland_wall=gt_wall,
        )

        return {
            "steganography": stego,
            "native_1to1_lapvar": float(lap_var),
            "panoptic_audit": panoptic,
            "mean_vacuity": float(out["ct_vacuity"].mean().item()),
            "mean_aleatoric_std": float(out["stain_aleatoric_std"].mean().item()),
        }

    def save_checkpoint(self, tag: str, stage1_done: bool = True, stage2_step: int = 0) -> Path:
        """Save `weights_only=True` safe checkpoint (optional top-level Wave-5 keys, strict=True panoptic_net!)."""
        ckpt_path = self.out_dir / f"track_b_{tag}.pt"
        payload: Dict[str, object] = {
            "config": asdict(self.cfg),
            "stage1_done": bool(stage1_done),
            "stage2_step": int(stage2_step),
            "degrad_net": {k: v.detach().cpu() for k, v in self.degrad_net.state_dict().items()},
            "panoptic_net": {k: v.detach().cpu() for k, v in self.panoptic_net.state_dict().items()},
            "panoptic_ema": {k: v.detach().cpu() for k, v in self.panoptic_ema.state_dict().items()},
            "he_teacher": {k: v.detach().cpu() for k, v in self.he_teacher.state_dict().items()},
            "soft_chrom_loss": {k: v.detach().cpu() for k, v in self.soft_chrom_loss.state_dict().items()},
        }
        if self.patch_nce_mlp is not None:
            payload["patch_nce_mlp"] = {k: v.detach().cpu() for k, v in self.patch_nce_mlp.state_dict().items()}
        if self.r3gan_engine is not None:
            payload["r3gan_bundle"] = self.r3gan_engine.state_dict_bundle()
        if self.use_grad_scaler:
            payload["scaler_pan"] = self.scaler_pan.state_dict()
            payload["scaler_nce"] = self.scaler_nce.state_dict()
            payload["scaler_teach"] = self.scaler_teach.state_dict()
        torch.save(payload, ckpt_path)
        return ckpt_path

    @torch.no_grad()
    def _save_preview_grid(self, tag: str) -> Path:
        """Save lightweight 5-panel PNG (`Unstained | Virt H&E | Nuclei | Gland Wall | Vacuity`)."""
        self.degrad_net.eval()
        self.panoptic_net.eval()
        gi = self._sample_labeled_gi_batch(1)
        phys = self.physics_sim(gi["he_rgb_01"], gi["tissue_mask"], randomize_optics=False)
        x_sim = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"])
        out = self.panoptic_net(x_sim)

        def _to_u8_rgb(t_chw: torch.Tensor) -> np.ndarray:
            arr = (t_chw.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        def _heat_u8(t_hw: torch.Tensor) -> np.ndarray:
            g = (t_hw.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            return cv2.applyColorMap(g, cv2.COLORMAP_CIVIDIS)

        p1 = _to_u8_rgb(x_sim[0])
        p2 = _to_u8_rgb(out["virt_he_01"][0])
        p3 = _heat_u8(torch.sigmoid(out["inst_np_logit"][0, 0]))
        p4 = _heat_u8(torch.sigmoid(out["gland_logits"][0, 2]))
        p5 = _heat_u8(out["ct_vacuity"][0, 0])
        grid = np.concatenate([p1, p2, p3, p4, p5], axis=1)
        prev_dir = self.out_dir / "previews"
        prev_dir.mkdir(parents=True, exist_ok=True)
        out_path = prev_dir / f"track_b_preview_{tag}.png"
        cv2.imwrite(str(out_path), grid)
        return out_path

    def fit(self) -> Dict[str, object]:
        t0 = time.time()
        log_path = self.out_dir / "metrics.jsonl"
        last_s1: Dict[str, float] = {}
        last_s2: Dict[str, float] = {}

        log_ev = max(1, min(self.cfg.log_every, self.cfg.save_every))
        with log_path.open("a", encoding="utf-8") as log_f:
            if not self.stage1_done:
                for step in range(self.cfg.stage1_iters):
                    last_s1 = self.train_stage1_step()
                    if (step + 1) == 1 or (step + 1) % log_ev == 0 or (step + 1) == self.cfg.stage1_iters:
                        rec = {
                            "stage": 1,
                            "step": step + 1,
                            "stage1_bs": self.effective_stage1_batch_size,
                            "elapsed_sec": round(time.time() - t0, 2),
                            **last_s1,
                        }
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                        print(
                            f"[TrackB S1] step={step + 1}/{self.cfg.stage1_iters} bs={self.effective_stage1_batch_size} "
                            f"g={last_s1['s1_loss_g']:.4f} d={last_s1['s1_loss_d']:.4f} "
                            f"fft={last_s1['s1_fft']:.4f} swd={last_s1['s1_swd']:.4f} t={rec['elapsed_sec']}s",
                            flush=True,
                        )
                self.stage1_done = True
                self.save_checkpoint("stage1_done", stage1_done=True, stage2_step=0)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            for step in range(self.start_stage2_step, self.cfg.stage2_iters):
                last_s2 = self.train_stage2_step(step, self.cfg.stage2_iters)
                if (step + 1) == 1 or (step + 1) % log_ev == 0 or (step + 1) == self.cfg.stage2_iters:
                    rec = {
                        "stage": 2,
                        "step": step + 1,
                        "stage2_bs": self.cfg.batch_size,
                        "elapsed_sec": round(time.time() - t0, 2),
                        **last_s2,
                    }
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(
                        f"[TrackB S2 P{int(last_s2.get('s2_phase', 1))}] step={step + 1}/{self.cfg.stage2_iters} bs={self.cfg.batch_size} "
                        f"tot={last_s2['s2_total']:.4f} od={last_s2['s2_od']:.3f} inst={last_s2['s2_inst']:.3f} "
                        f"d={last_s2.get('s2_d_loss', 0.0):.3f} adv={last_s2.get('s2_g_adv', 0.0):.3f} "
                        f"swd={last_s2.get('s2_kaiko_swd', 0.0):.3f} nce={last_s2.get('s2_patch_nce', 0.0):.3f} "
                        f"mvo={last_s2['s2_mvo']:.3f} np={last_s2['s2_np_tis_mean']:.3f} "
                        f"ov={last_s2['s2_real_overlap_hits']:.0f} t={rec['elapsed_sec']}s",
                        flush=True,
                    )
                local_done = (step + 1) - int(self.start_stage2_step)
                if local_done == int(self.cfg.phase1_end_step):
                    self.save_checkpoint("phase1_struct", stage1_done=True, stage2_step=step + 1)
                if (step + 1) % max(1, self.cfg.save_every) == 0:
                    self.save_checkpoint(f"step_{step + 1}", stage1_done=True, stage2_step=step + 1)
                    self._save_preview_grid(f"step_{step + 1}")

        val_snap = self.evaluate_validation_snapshot()
        ckpt = self.save_checkpoint("final", stage1_done=True, stage2_step=self.cfg.stage2_iters)
        preview = self._save_preview_grid("final")
        summary = {
            "track": "track_b_sim2real",
            "device": str(self.device),
            "elapsed_sec": round(time.time() - t0, 3),
            "has_real_ctump_data": self.real_sampler.has_real_data,
            "public_gi_summary": self.public_gi_sampler.summary(),
            "stage1_batch_size": self.effective_stage1_batch_size,
            "stage2_batch_size": self.cfg.batch_size,
            "overlap_edges_indexed": self.overlap_edge_count,
            "overlap_edges_resolved": self.overlap_resolved_count,
            "real_overlap_pairs_served": self._real_overlap_pairs_served,
            "stage1_final": last_s1,
            "stage2_final": last_s2,
            "validation_snapshot": val_snap,
            "checkpoint_path": str(ckpt),
            "preview_path": str(preview),
        }
        (self.out_dir / "track_b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Track B (`BioSim2Real-PanopticNet`) Trainer CLI")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config file (configs/track_b_sim2real_panoptic.yaml)")
    p.add_argument("--data-root", type=str, default=None, help="Root folder of patient-disjoint CTUMP images")
    p.add_argument(
        "--public-gi-root",
        type=str,
        default=None,
        help="Optional root folder of real public GI datasets (GlaS, CRC-VAL-HE-7K)",
    )
    p.add_argument(
        "--real-gi-ratio",
        type=float,
        default=0.75,
        help="Blend ratio of real human GI patches vs procedural patches in Stage-2 when --public-gi-root is available",
    )
    p.add_argument("--manifest", type=str, default=None, help="Path to anonymized ctup_cohort_manifest.json")
    p.add_argument("--overlap-manifest", type=str, default=None, help="Path to ctup_overlap_manifest.json")
    p.add_argument("--out-dir", type=str, default="./track_b_runs", help="Output directory for checkpoints/logs")
    p.add_argument("--mag", type=str, default="10X", choices=["10X", "4X"], help="Objective magnification")
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8, help="Stage-2 BioSim2RealPanopticNet batch size")
    p.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step")
    p.add_argument(
        "--stage1-batch-size",
        type=int,
        default=None,
        help="Stage-1 PR-DegradNet v2 batch size (defaults to 64 on >=70GB GPU, else --batch-size)",
    )
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--degrad-hidden", type=int, default=48)
    p.add_argument("--stage1-iters", type=int, default=2000)
    p.add_argument("--iters", type=int, default=5000, help="Stage-2 joint closed-loop iterations")
    p.add_argument("--phase0-burnin", type=int, default=250, help="Phase-0 D/Haar/PatchNCE burn-in steps (panoptic_net frozen)")
    p.add_argument("--phase1-end", type=int, default=2000, help="End step of Phase-1 structural anchor (Phase-2 polishes decoder_stain)")
    p.add_argument("--proj-backbone", type=str, default="kaiko_vitb8", help="Orthogonal pathology backbone (LAW-04: never phikon)")
    p.add_argument("--mock-foundation", action="store_true", help="Use offline mock conv pyramid instead of Kaiko ViT-B/8")
    p.add_argument("--reset-s2-step", action="store_true", help="Reset stage2_step to 0 when warm-starting from an archived checkpoint")
    p.add_argument("--wiseft-blend", nargs=3, metavar=("PARENT_PT", "CHILD_PT", "OUT_PT"), default=None, help="Offline BN-free stage-selective WiSE-FT blend")
    p.add_argument("--wiseft-ctx-alpha", type=float, default=0.15)
    p.add_argument("--wiseft-stain-alpha", type=float, default=0.30)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=400)
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'auto' to resume from out-dir")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke-test", action="store_true", help="Fast <3s CPU smoke test (2+2 tiny steps)")
    return p


def main(argv: Optional[List[str]] = None) -> Dict[str, object]:
    args = build_arg_parser().parse_args(argv)
    if args.wiseft_blend is not None:
        out_p = apply_track_b_stage_selective_wiseft(
            args.wiseft_blend[0],
            args.wiseft_blend[1],
            args.wiseft_blend[2],
            ctx_alpha=args.wiseft_ctx_alpha,
            stain_alpha=args.wiseft_stain_alpha,
        )
        return {"track": "track_b_sim2real", "wiseft_out": str(out_p)}
    if args.smoke_test:
        cfg = TrackBConfig(
            magnification=args.mag,
            patch_size=64,
            batch_size=2,
            stage1_batch_size=2,
            base_ch=16,
            degrad_hidden=16,
            degrad_blocks=2,
            stage1_iters=2,
            stage2_iters=3,
            phase0_burnin_steps=1,
            phase1_end_step=2,
            save_every=3,
            use_amp=False,
            use_foundation_r3gan=True,
            mock_foundation_backbone=True,
            dual_scale_disc=False,
            nce_num_patches=32,
            data_root=args.data_root,
            public_gi_root=None,
            manifest_path=args.manifest,
            overlap_manifest_path=args.overlap_manifest,
            resume=args.resume,
            out_dir=args.out_dir,
            seed=args.seed,
        )
    else:
        if args.config is not None and Path(args.config).is_file():
            cfg = TrackBConfig.from_yaml(args.config)
            cfg.out_dir = args.out_dir
            if args.data_root is not None:
                cfg.data_root = args.data_root
            if args.public_gi_root is not None:
                cfg.public_gi_root = args.public_gi_root
            if args.manifest is not None:
                cfg.manifest_path = args.manifest
            if args.overlap_manifest is not None:
                cfg.overlap_manifest_path = args.overlap_manifest
            if args.resume is not None:
                cfg.resume = args.resume
            if args.mock_foundation:
                cfg.mock_foundation_backbone = True
            if args.reset_s2_step:
                cfg.reset_stage2_step_on_resume = True
            if args.grad_accum_steps > 1:
                cfg.grad_accum_steps = max(1, int(args.grad_accum_steps))
        else:
            cfg = TrackBConfig(
                magnification=args.mag,
                patch_size=args.patch_size,
                batch_size=args.batch_size,
                grad_accum_steps=max(1, int(args.grad_accum_steps)),
                stage1_batch_size=args.stage1_batch_size,
                base_ch=args.base_ch,
                degrad_hidden=args.degrad_hidden,
                stage1_iters=args.stage1_iters,
                stage2_iters=args.iters,
                phase0_burnin_steps=args.phase0_burnin,
                phase1_end_step=args.phase1_end,
                proj_backbone=args.proj_backbone,
                mock_foundation_backbone=args.mock_foundation,
                reset_stage2_step_on_resume=args.reset_s2_step,
                log_every=args.log_every,
                save_every=args.save_every,
                real_gi_ratio=args.real_gi_ratio,
                data_root=args.data_root,
                public_gi_root=args.public_gi_root,
                manifest_path=args.manifest,
                overlap_manifest_path=args.overlap_manifest,
                resume=args.resume,
                out_dir=args.out_dir,
                seed=args.seed,
            )
    trainer = TrackBTrainer(cfg)
    return trainer.fit()


if __name__ == "__main__":
    res = main()
    print(json.dumps({k: v for k, v in res.items() if k != "validation_snapshot"}, indent=2))
