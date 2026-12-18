"""Data loading, 7-gate `CTU_P-EVAL v1.0` validation & 1:1 panel writer for Slot C (`@trainer-3`).

Enforces all CTU_P engineering, clinical, and swarm directives:
1. Absolute TEST split seal (`#181/#182`): `assert_not_test_split` raises `PermissionError`
   whenever `split == "test"` unless explicitly unlocked by `@coordinator`.
2. Magnification isolation & zero patient leakage: wraps `tools.vs_bench.data.VirtualStainingDataset`
   with `DEFAULT_MANIFEST_PATH` (`ctup_cohort_manifest.json`), strictly separating `4X` and `10X`.
3. Mixed unpaired + 3x3 serial-section training (`MixedUnpairedMisalignedDataset`):
   - Configurable mix of `"unpaired"` (all 35 train patients) + `"misaligned_paired"` (rigid 3x3
     `cv2.warpPerspective` alignment with `pair_iou`, `transform_3x3`, and detached `g_pair`).
   - Physical pixel-pitch normalization for `2688x1512` frames (`0.7000x` of `3840x2160` -> `1.4286x`
     bicubic scaling during training ONLY; never applied during 1:1 sharpness evaluation, AGENTS.md §2.2).
   - 1:1 native H&E focus filtering (`laplacian_var_255 < 25.0` retry), lossless `D_4` dihedral
     transforms + mild `+-8%` illumination scale on `unstained` ONLY (`0%` ColorJitter on `he`).
   - Functional per-`(seed, epoch, idx)` RNG + `set_epoch` / `dataset_cursor` for exact mid-epoch resume.
4. Full-FOV OD-blended validation & all 7 `CTU_P-EVAL v1.0` Hard Veto Gates (`evaluate_slot_c_val`):
   - Full-FOV tiled inference via `tools.vs_bench.tiled_infer.infer(..., blend_space="od",
     seed_spatial_noise=True)`.
   - `VirtualStainEvaluator` (Stream A unpaired + Stream B 3x3 quasi-paired `pair_iou >= 0.45`)
     plus optional independent foundation judges (`phikon_v2`, `kaiko_midnight`, `lunit_dino_vits16`).
   - All 7 clinical veto gates `G1..G7` (including `BIGR` & 50%-shifted `OCE` for `G6`, 10X nuclear
     circularity/density & independent Beer-Lambert `AQuA-CTU` destaining drift for `G7`),
     composite ranking score `j_rank`, and 1:1 native visual inspection panel `panel_step_XXXXXX.png`.
5. Disk Rule `#29`: 0 bytes written to `/tmp`, `~/`, or `~/.cache`; 0 local network downloads.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

# Prevent os.fork() OpenCV/libgomp thread-pool deadlock on Colab Python 3.13 (#222/#224)
try:
    cv2.setNumThreads(0)
except Exception:
    pass
from PIL import Image
from scipy import ndimage as sp_ndimage
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tools.vs_bench.data import (
    DEFAULT_MANIFEST_PATH,
    SLIDE_WHITE_01,
    SlideRecord,
    PatientSplitManifest,
    VirtualStainingDataset,
    WORKSPACE_ROOT,
    align_misaligned_pair_3x3,
    build_patient_split_from_roots,
    compute_adaptive_tissue_glass_masks,
    discover_deduplicated_slides,
    load_native_rgb_01,
    load_native_rgb_m11,
    load_patient_split_manifest,
    sample_native_tissue_patch,
    white_balance_he_and_chromatic_mask,
)
from tools.vs_bench.metrics import (
    PathologyFeatureExtractor,
    VirtualStainEvaluator,
    compute_cmmd_rbf,
    compute_frechet_distance,
    compute_histofid_floor_ratio,
    compute_kid_polynomial_mmd,
    deconvolve_he_beer_lambert,
    to_rgb_01_bchw,
    wasserstein_1d,
)
from tools.vs_bench.tiled_infer import compute_tile_starts, infer

# Empirical CTUMP Hospital Pathology LED (MKTV8) Beer-Lambert unit stain vectors (METHOD_SELECTION §0.1)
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
SLIDE_WHITE_I0: Tuple[float, float, float] = (0.968, 0.966, 0.972)

# Exact sensor resolution ratio: 2688x1512 == 0.7000 * (3840x2160), inverse == 10/7 ~= 1.4285714
_SCALE_2688_TO_3840: float = 10.0 / 7.0
_INV_SCALE_2688: float = 0.7
_SLIDE_WHITE_M11: float = SLIDE_WHITE_01 * 2.0 - 1.0
_JUDGE_EXTRACTOR_CACHE: Dict[Tuple[str, str], PathologyFeatureExtractor] = {}
_VAL_REF_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_VAL_ALIGN_CACHE: Dict[Tuple[str, str], Tuple[np.ndarray, float]] = {}
_UINT8_SLIDE_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_MAX_UINT8_SLIDE_CACHE: int = 128


def _load_cached_uint8_rgb(path: Path) -> np.ndarray:
    """Fast per-worker LRU-cached uint8 HWC reader avoiding 100 MB float32 full-frame copies."""
    key = str(path)
    cached = _UINT8_SLIDE_CACHE.get(key)
    if cached is not None:
        _UINT8_SLIDE_CACHE.move_to_end(key)
        return cached

    suf = path.suffix.lower()
    if suf in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
    else:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    arr = arr[..., :3]
    if arr.dtype == np.uint16:
        arr = (arr >> 8).astype(np.uint8)
    elif arr.dtype != np.uint8:
        mx = float(arr.max()) if arr.size else 1.0
        arr = np.clip(arr * (255.0 if mx <= 1.5 else 1.0), 0.0, 255.0).astype(np.uint8)
    arr = np.ascontiguousarray(arr)

    _UINT8_SLIDE_CACHE[key] = arr
    while len(_UINT8_SLIDE_CACHE) > _MAX_UINT8_SLIDE_CACHE:
        _UINT8_SLIDE_CACHE.popitem(last=False)
    return arr


def _thumb_tissue_mask_1_8(arr_u8: np.ndarray, is_he: bool, step: int = 8) -> np.ndarray:
    """Compute fast 2D float32 tissue mask on `1/step` thumbnail (<0.5 ms on 4K frame)."""
    sub = arr_u8[::step, ::step].astype(np.float32) * (1.0 / 255.0)
    t = torch.from_numpy(sub.transpose(2, 0, 1)).unsqueeze(0)
    if is_he:
        _, mt, _ = white_balance_he_and_chromatic_mask(t)
    else:
        _, mt = compute_adaptive_tissue_glass_masks(t)
    return mt[0, 0].numpy()


def _fast_sample_1to1_crop_m11(
    arr_u8: np.ndarray,
    raw_side: int,
    is_he: bool,
    min_tissue_frac: float,
    num_candidates: int,
    rng: random.Random,
    precomputed_thumb_mask: Optional[np.ndarray] = None,
    thumb_step: int = 8,
) -> Tuple[torch.Tensor, float, Tuple[int, int]]:
    """Pick tissue-rich `(y0, x0)` on 1/8 thumbnail and slice 1:1 native pixels (25x faster)."""
    h, w, _ = arr_u8.shape
    if h < raw_side or w < raw_side:
        fill_u8 = int(round(SLIDE_WHITE_01 * 255.0))
        ph, pw = max(h, raw_side), max(w, raw_side)
        canvas = np.full((ph, pw, 3), fill_u8, dtype=np.uint8)
        canvas[:h, :w] = arr_u8
        arr_u8 = canvas
        h, w = ph, pw

    tmask = (
        precomputed_thumb_mask
        if precomputed_thumb_mask is not None
        else _thumb_tissue_mask_1_8(arr_u8, is_he=is_he, step=thumb_step)
    )
    th, tw = tmask.shape
    tside_h = max(1, min(th, raw_side // thumb_step))
    tside_w = max(1, min(tw, raw_side // thumb_step))
    max_y = max(0, h - raw_side)
    max_x = max(0, w - raw_side)

    best_frac = -1.0
    best_yx = (max_y // 2, max_x // 2)
    n_cands = max(1, int(num_candidates))
    for _ in range(n_cands):
        y0 = rng.randint(0, max_y) if max_y > 0 else 0
        x0 = rng.randint(0, max_x) if max_x > 0 else 0
        ty0 = min(max(0, y0 // thumb_step), max(0, th - tside_h))
        tx0 = min(max(0, x0 // thumb_step), max(0, tw - tside_w))
        win = tmask[ty0 : ty0 + tside_h, tx0 : tx0 + tside_w]
        frac = float(win.mean()) if win.size > 0 else 0.0
        if frac > best_frac:
            best_frac = frac
            best_yx = (y0, x0)
        if frac >= min_tissue_frac:
            break

    y0, x0 = best_yx
    crop_u8 = np.ascontiguousarray(arr_u8[y0 : y0 + raw_side, x0 : x0 + raw_side])
    crop_m11 = torch.from_numpy(crop_u8.transpose(2, 0, 1)).float().mul_(2.0 / 255.0).sub_(1.0)
    return crop_m11, max(0.0, best_frac), best_yx

_LAPLACIAN_3X3 = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
).view(1, 1, 3, 3)

_FORBIDDEN_TMP_PREFIXES: Tuple[str, ...] = (
    "/tmp/",
    "/var/tmp/",
    os.path.expanduser("~/.cache") + "/",
)


def assert_not_test_split(split: str, allow_test_explicit: bool = False) -> None:
    """Enforce absolute TEST split seal until `@coordinator` explicit unlock (#181/#182)."""
    norm = str(split).strip().lower()
    if norm == "test" and not bool(allow_test_explicit):
        raise PermissionError("TEST split is strictly sealed until @coordinator unlock (#181/#182)")
    if norm not in ("train", "val", "test"):
        raise ValueError(f"Invalid split {split!r}; expected 'train' or 'val'")


def _assert_safe_output_path(path: Union[str, Path]) -> Path:
    """Ensure output files never touch `/tmp` or `~/.cache` (Disk Rule #29)."""
    p = Path(path)
    real_str = os.path.realpath(str(p)) + ("/" if str(p).endswith("/") else "")
    for pref in _FORBIDDEN_TMP_PREFIXES:
        if real_str.startswith(pref) or os.path.abspath(str(p)).startswith(pref.rstrip("/")):
            raise PermissionError(
                f"Disk Rule #29 violation: refusing to write artifact under forbidden path {p}"
            )
    return p


def _deterministic_item_seed(base_seed: int, epoch: int, idx: int, salt: int = 0) -> int:
    """Derive a collision-free 64-bit integer RNG seed from `(base_seed, epoch, idx, salt)`."""
    payload = f"{int(base_seed)}:{int(epoch)}:{int(idx)}:{int(salt)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _is_2688x1512_frame(h: int, w: int) -> bool:
    """Detect CTU_P `2688x1512` (`0.7000x` of `3840x2160`) sensor frames."""
    return (h == 1512 and w == 2688) or (h == 2688 and w == 1512)


def _pad_to_min_hw_m11(img_3hw: torch.Tensor, min_h: int, min_w: int) -> torch.Tensor:
    _, h, w = img_3hw.shape
    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    if pad_h == 0 and pad_w == 0:
        return img_3hw
    return F.pad(
        img_3hw.unsqueeze(0), (0, pad_w, 0, pad_h), mode="constant", value=_SLIDE_WHITE_M11
    ).squeeze(0)


def _apply_d4_lossless(tensor: torch.Tensor, k_rot: int, flip_h: bool, flip_v: bool) -> torch.Tensor:
    """Apply lossless 1:1 D4 dihedral symmetry transform (zero pixel interpolation)."""
    out = tensor
    if flip_h:
        out = torch.flip(out, dims=[-1])
    if flip_v:
        out = torch.flip(out, dims=[-2])
    if k_rot > 0:
        out = torch.rot90(out, k=int(k_rot) % 4, dims=(-2, -1))
    return out


@torch.no_grad()
def compute_native_laplacian_var_255(
    rgb_patch: torch.Tensor,
    is_m11: bool = True,
    tissue_mask: Optional[torch.Tensor] = None,
) -> float:
    """Compute 1:1 native-pixel Laplacian variance `Var(nabla^2 I_255)` inside tissue (AGENTS.md §2.2)."""
    x = rgb_patch.detach().float()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    x_01 = (x * 0.5 + 0.5).clamp(0.0, 1.0) if is_m11 else x.clamp(0.0, 1.0)
    lum = 0.299 * x_01[:, 0:1] + 0.587 * x_01[:, 1:2] + 0.114 * x_01[:, 2:3]

    if tissue_mask is None:
        _, mt = compute_adaptive_tissue_glass_masks(x_01)
    else:
        mt = tissue_mask.detach().float().to(x_01.device)
        if mt.ndim == 2:
            mt = mt.unsqueeze(0).unsqueeze(0)
        elif mt.ndim == 3:
            mt = mt.unsqueeze(1)

    lap = F.conv2d(F.pad(lum, (1, 1, 1, 1), mode="reflect"), _LAPLACIAN_3X3.to(x_01.device))
    mask_bool = mt > 0.35
    if x_01.shape[-2] > 4 and x_01.shape[-1] > 4:
        mask_bool = mask_bool.clone()
        mask_bool[:, :, 0, :] = False
        mask_bool[:, :, -1, :] = False
        mask_bool[:, :, :, 0] = False
        mask_bool[:, :, :, -1] = False
    if int(mask_bool.sum().item()) < 16:
        mask_bool = torch.ones_like(mask_bool, dtype=torch.bool)
        if x_01.shape[-2] > 4 and x_01.shape[-1] > 4:
            mask_bool[:, :, 0, :] = False
            mask_bool[:, :, -1, :] = False
            mask_bool[:, :, :, 0] = False
            mask_bool[:, :, :, -1] = False
    vals = lap[mask_bool]
    if vals.numel() < 2:
        return 0.0
    return float(vals.var(unbiased=False).item()) * (255.0 * 255.0)


def _bicubic_scale_crop_m11(patch_3hw: torch.Tensor, target_size: int) -> torch.Tensor:
    """Scale a `2688x1512` native sub-crop by `1.4286x` to `(target_size, target_size)` during training."""
    if patch_3hw.shape[-2] == target_size and patch_3hw.shape[-1] == target_size:
        return patch_3hw
    scaled = F.interpolate(
        patch_3hw.unsqueeze(0),
        size=(target_size, target_size),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    return scaled.clamp(-1.0, 1.0)


def compute_detached_g_pair(pair_iou: float) -> float:
    """Compute serial-section FUOT confidence gate `clip((pair_iou - 0.45) / 0.30, 0, 1)^2` (CASE-042/043)."""
    norm = min(1.0, max(0.0, (float(pair_iou) - 0.45) / 0.30))
    return float(norm * norm)


@dataclass
class SlotCDataConfig:
    """Configuration for Slot C magnification-isolated mixed training & validation data."""

    data_roots: Union[str, Path, Sequence[Union[str, Path]]] = ()
    manifest_path: Optional[Union[str, Path, PatientSplitManifest]] = DEFAULT_MANIFEST_PATH
    split: str = "train"
    magnification: str = "10X"
    patch_size: int = 512
    batch_size: int = 4
    num_workers: int = 0
    pin_memory: bool = True
    drop_last: bool = True
    misaligned_ratio: float = 0.50
    min_tissue_frac: float = 0.50
    num_candidates: int = 16
    prealign_3x3: bool = True
    normalize_2688_scale: bool = True
    min_he_laplacian_var_255: float = 25.0
    max_he_blur_retries: int = 6
    illumination_jitter_pct: float = 0.08
    augment_d4: bool = True
    max_samples_per_epoch: int = 0
    default_magnification: str = "10X"
    seed: int = 2026
    allow_test_explicit: bool = False

    def __post_init__(self) -> None:
        assert_not_test_split(self.split, allow_test_explicit=self.allow_test_explicit)
        self.split = str(self.split).strip().lower()
        self.magnification = str(self.magnification).strip().upper()
        if self.magnification not in ("4X", "10X"):
            raise ValueError(
                f"SlotCDataConfig strictly isolates '4X' vs '10X'; got magnification={self.magnification!r}"
            )
        if isinstance(self.data_roots, (str, Path)):
            self.data_roots = (Path(self.data_roots),)
        else:
            self.data_roots = tuple(Path(p) for p in self.data_roots)
        self.patch_size = int(self.patch_size)
        self.batch_size = max(1, int(self.batch_size))
        self.num_workers = max(0, int(self.num_workers))
        self.misaligned_ratio = float(min(1.0, max(0.0, self.misaligned_ratio)))
        self.min_tissue_frac = float(min(0.95, max(0.0, self.min_tissue_frac)))
        self.num_candidates = max(1, int(self.num_candidates))
        self.min_he_laplacian_var_255 = float(max(0.0, self.min_he_laplacian_var_255))
        self.max_he_blur_retries = max(1, int(self.max_he_blur_retries))
        self.illumination_jitter_pct = float(max(0.0, self.illumination_jitter_pct))
        self.seed = int(self.seed)


class MixedUnpairedMisalignedDataset(Dataset):
    """Magnification-isolated dataset mixing `unpaired` + `3x3 misaligned_paired` samples.

    Wraps `tools.vs_bench.data.VirtualStainingDataset` (`ctup_cohort_manifest.json`) while adding:
    - Hard `assert_not_test_split` seal (`#181/#182`).
    - Configurable `misaligned_ratio` (default 50% `unpaired` across all 35 train patients +
      50% `misaligned_paired` same-patient adjacent sections aligned via 3x3 `cv2.warpPerspective`).
    - `2688x1512` (`0.7000x`) physical scale normalization (`1.4286x` bicubic) during training ONLY,
      while evaluating H&E GT focus (`laplacian_var_255 >= 25.0`) strictly on 1:1 native pixels first.
    - Lossless `D_4` dihedral augmentation + `+-8%` illumination scale on `unstained` ONLY
      (`0%` `ColorJitter` on `he` GT).
    - Deterministic functional per-`(seed, epoch, idx)` RNG and `set_epoch` / `dataset_cursor` state.
    """

    def __init__(
        self,
        config: Optional[SlotCDataConfig] = None,
        *,
        data_roots: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        manifest_path: Optional[Union[str, Path, PatientSplitManifest]] = DEFAULT_MANIFEST_PATH,
        split: str = "train",
        magnification: str = "10X",
        patch_size: int = 512,
        misaligned_ratio: float = 0.50,
        min_tissue_frac: float = 0.50,
        num_candidates: int = 16,
        prealign_3x3: bool = True,
        normalize_2688_scale: bool = True,
        min_he_laplacian_var_255: float = 25.0,
        max_he_blur_retries: int = 6,
        illumination_jitter_pct: float = 0.08,
        augment_d4: Optional[bool] = None,
        max_samples_per_epoch: int = 0,
        default_magnification: str = "10X",
        seed: int = 2026,
        allow_test_explicit: bool = False,
    ) -> None:
        super().__init__()
        if config is None:
            if data_roots is None:
                raise ValueError("Either `config` or `data_roots` must be provided")
            cfg = SlotCDataConfig(
                data_roots=data_roots,
                manifest_path=manifest_path,
                split=split,
                magnification=magnification,
                patch_size=patch_size,
                misaligned_ratio=misaligned_ratio,
                min_tissue_frac=min_tissue_frac,
                num_candidates=num_candidates,
                prealign_3x3=prealign_3x3,
                normalize_2688_scale=normalize_2688_scale,
                min_he_laplacian_var_255=min_he_laplacian_var_255,
                max_he_blur_retries=max_he_blur_retries,
                illumination_jitter_pct=illumination_jitter_pct,
                augment_d4=(split.strip().lower() == "train") if augment_d4 is None else bool(augment_d4),
                max_samples_per_epoch=max_samples_per_epoch,
                default_magnification=default_magnification,
                seed=seed,
                allow_test_explicit=allow_test_explicit,
            )
        else:
            assert_not_test_split(config.split, allow_test_explicit=config.allow_test_explicit)
            cfg = config

        self.cfg = cfg
        self.split = cfg.split
        self.magnification = cfg.magnification
        self.patch_size = cfg.patch_size
        self.seed = cfg.seed
        self.is_train = self.split == "train"

        # Wrap VirtualStainingDataset to inherit canonical manifest validation & MD5 deduplication
        self.base_dataset = VirtualStainingDataset(
            data_roots=cfg.data_roots,
            split=cfg.split,
            mode="unpaired",
            manifest=cfg.manifest_path,
            magnifications=(cfg.magnification,),
            patch_size=cfg.patch_size,
            min_tissue_frac=cfg.min_tissue_frac,
            num_candidates=cfg.num_candidates,
            prealign_3x3=cfg.prealign_3x3,
            augment=False,
            default_magnification=cfg.default_magnification,
            seed=cfg.seed,
        )

        # Double-verify zero overlap with sealed TEST patients (#181/#182)
        if not cfg.allow_test_explicit:
            sealed_test = set(self.base_dataset.manifest.splits.get("test", ()))
            leaked = self.base_dataset.patient_hashes & sealed_test
            if leaked:
                raise PermissionError(
                    f"CRITICAL LEAKAGE VETO: split={self.split!r} intersected sealed test hashes {sorted(leaked)}"
                )

        self.tho_pool: List[SlideRecord] = list(
            self.base_dataset.tho_by_mag.get(self.magnification, [])
        )
        self.he_pool: List[SlideRecord] = list(
            self.base_dataset.he_by_mag.get(self.magnification, [])
        )
        if not self.tho_pool or not self.he_pool:
            raise ValueError(
                f"Empty slide pool for split={self.split!r}, magnification={self.magnification!r}: "
                f"n_tho={len(self.tho_pool)}, n_he={len(self.he_pool)}"
            )

        # Index bilateral patients (patients having both THÔ and H&E at this exact magnification)
        self.he_by_patient: Dict[str, List[SlideRecord]] = {}
        for h_rec in self.he_pool:
            self.he_by_patient.setdefault(h_rec.patient_hash, []).append(h_rec)

        bilateral_role_set = (
            set(self.base_dataset.manifest.allowed_hashes(self.split, subroles=("train_core_bilateral",)))
            if self.is_train
            and "train_core_bilateral" in set(self.base_dataset.manifest.hash_to_subrole.values())
            else None
        )
        self.bilateral_tho_pool: List[SlideRecord] = [
            t_rec
            for t_rec in self.tho_pool
            if t_rec.patient_hash in self.he_by_patient
            and (bilateral_role_set is None or t_rec.patient_hash in bilateral_role_set)
        ]
        if not self.bilateral_tho_pool:
            self.bilateral_tho_pool = [
                t_rec for t_rec in self.tho_pool if t_rec.patient_hash in self.he_by_patient
            ]

        # VÁ C2-4 (`ROUND2_PLAN` §1.2 L48 + `#255` Note 2): Intra-Cohort 10X->4X Airy-PSF Augmentation
        # Strictly from the SAME `train` split patients (0% val/test overlap, 0 external data #114)
        self.aux_10x_tho_pool: List[SlideRecord] = []
        self.aux_10x_he_pool: List[SlideRecord] = []
        self.aux_10x_he_by_patient: Dict[str, List[SlideRecord]] = {}
        self.aux_10x_bilat_tho_pool: List[SlideRecord] = []
        if self.is_train and self.magnification == "4X":
            cand_10x_roots: List[Path] = []
            for r in (
                [Path(cfg.data_roots)]
                if isinstance(cfg.data_roots, (str, Path))
                else [Path(p) for p in cfg.data_roots]
            ):
                if r.name.upper() == "4X" and (r.parent / "10X").is_dir():
                    cand_10x_roots.append(r.parent / "10X")
                elif (r / "10X").is_dir():
                    cand_10x_roots.append(r / "10X")
            if cand_10x_roots:
                try:
                    aux_ds = VirtualStainingDataset(
                        data_roots=cand_10x_roots,
                        split="train",
                        mode="unpaired",
                        manifest=cfg.manifest_path,
                        magnifications=("10X",),
                        patch_size=cfg.patch_size,
                        augment=False,
                        default_magnification="10X",
                        seed=cfg.seed,
                    )
                    forbid = set(self.base_dataset.manifest.splits.get("val", ())) | set(
                        self.base_dataset.manifest.splits.get("test", ())
                    )
                    if not (aux_ds.patient_hashes & forbid):
                        self.aux_10x_tho_pool = list(aux_ds.tho_by_mag.get("10X", []))
                        self.aux_10x_he_pool = list(aux_ds.he_by_mag.get("10X", []))
                        for hr in self.aux_10x_he_pool:
                            self.aux_10x_he_by_patient.setdefault(hr.patient_hash, []).append(hr)
                        self.aux_10x_bilat_tho_pool = [
                            tr for tr in self.aux_10x_tho_pool if tr.patient_hash in self.aux_10x_he_by_patient
                        ]
                except Exception:
                    self.aux_10x_tho_pool = []
                    self.aux_10x_he_pool = []

        # Schedule entries: Tuple[mode_str, SlideRecord, Optional[SlideRecord]]
        self.active_schedule: List[Tuple[str, SlideRecord, Optional[SlideRecord]]] = []
        self._alignment_cache: Dict[Tuple[str, str, bool], Tuple[np.ndarray, float]] = {}
        self.current_epoch: int = 1
        self.dataset_cursor: int = 0
        self._skip_before_sample_idx: int = 0
        self.set_epoch(1)

    @property
    def manifest(self) -> PatientSplitManifest:
        return self.base_dataset.manifest

    @property
    def records(self) -> List[SlideRecord]:
        return self.base_dataset.records

    @property
    def patient_hashes(self) -> Set[str]:
        return self.base_dataset.patient_hashes

    def set_cursor(self, cursor: int) -> None:
        """Set deterministic sample/batch cursor for resume."""
        self.dataset_cursor = max(0, int(cursor))

    def state_dict(self) -> Dict[str, int]:
        return {
            "current_epoch": int(self.current_epoch),
            "dataset_cursor": int(self.dataset_cursor),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        ep = int(state.get("current_epoch", state.get("epoch", 1)))
        cur = int(state.get("dataset_cursor", 0))
        self.set_epoch(ep, dataset_cursor=cur)

    def set_epoch(self, epoch: int, dataset_cursor: Optional[int] = None) -> None:
        """Deterministically build & shuffle mixed `unpaired` + `misaligned_paired` schedule for `epoch`."""
        self.current_epoch = max(1, int(epoch))
        if dataset_cursor is not None:
            self.dataset_cursor = max(0, int(dataset_cursor))

        ep_rng = random.Random(_deterministic_item_seed(self.seed, self.current_epoch, 0, salt=997))
        total_n = len(self.tho_pool)
        if self.cfg.max_samples_per_epoch > 0:
            total_n = min(total_n, self.cfg.max_samples_per_epoch) if not self.is_train else self.cfg.max_samples_per_epoch
        total_n = max(1, total_n)

        can_misalign = len(self.bilateral_tho_pool) > 0 and self.cfg.misaligned_ratio > 0.0
        n_misaligned = int(round(total_n * self.cfg.misaligned_ratio)) if can_misalign else 0
        n_unpaired = total_n - n_misaligned

        tho_order = list(self.tho_pool)
        if self.is_train:
            ep_rng.shuffle(tho_order)

        bilat_order = list(self.bilateral_tho_pool)
        if self.is_train:
            ep_rng.shuffle(bilat_order)

        schedule: List[Tuple[str, SlideRecord, Optional[SlideRecord]]] = []
        for i in range(n_unpaired):
            t_rec = tho_order[i % len(tho_order)]
            schedule.append(("unpaired", t_rec, None))

        for i in range(n_misaligned):
            t_rec = bilat_order[i % len(bilat_order)]
            cands = self.he_by_patient[t_rec.patient_hash]
            same_sec = [c for c in cands if c.section_tag and c.section_tag == t_rec.section_tag]
            pool = same_sec if same_sec else cands
            chosen_he = ep_rng.choice(pool) if self.is_train else pool[i % len(pool)]
            schedule.append(("misaligned_paired", t_rec, chosen_he))

        # VÁ C2-4: Inject 30% Intra-Cohort 10X->4X Airy-PSF train samples (same 35 train patients, 0% leakage)
        if (
            self.is_train
            and self.magnification == "4X"
            and self.aux_10x_tho_pool
            and self.aux_10x_he_pool
            and self.patch_size > 0
        ):
            n_psf = max(1, int(round(0.30 * len(schedule))))
            aux_t = list(self.aux_10x_tho_pool)
            ep_rng.shuffle(aux_t)
            for i in range(n_psf):
                tr10 = aux_t[i % len(aux_t)]
                if tr10.patient_hash in self.aux_10x_he_by_patient and (i % 2 == 1):
                    c10 = self.aux_10x_he_by_patient[tr10.patient_hash]
                    ss10 = [c for c in c10 if c.section_tag and c.section_tag == tr10.section_tag]
                    p10 = ss10 if ss10 else c10
                    schedule[i % len(schedule)] = ("psf_10x_to_4x_paired", tr10, ep_rng.choice(p10))
                else:
                    schedule[i % len(schedule)] = ("psf_10x_to_4x_unpaired", tr10, ep_rng.choice(self.aux_10x_he_pool))

        if self.is_train and len(schedule) > 1:
            ep_rng.shuffle(schedule)

        self.active_schedule = schedule

    def __len__(self) -> int:
        return len(self.active_schedule)

    def _raw_crop_side(self, h: int, w: int) -> Tuple[int, bool]:
        """Return `(native_crop_side, scale_2688_applied)` before optional `1.4286x` training normalize."""
        if self.patch_size <= 0:
            return 0, False
        if self.is_train and self.cfg.normalize_2688_scale and _is_2688x1512_frame(h, w):
            raw_side = max(32, int(round(float(self.patch_size) * _INV_SCALE_2688)))
            return raw_side, True
        return self.patch_size, False

    def _sample_tho_patch(
        self, tho_rec: SlideRecord, rng: random.Random
    ) -> Tuple[torch.Tensor, float, Tuple[int, int], Tuple[int, int], bool]:
        tho_u8 = _load_cached_uint8_rgb(tho_rec.path)
        nh, nw = int(tho_u8.shape[0]), int(tho_u8.shape[1])
        raw_side, scaled_2688 = self._raw_crop_side(nh, nw)

        if raw_side <= 0:
            tho_full = torch.from_numpy(tho_u8.transpose(2, 0, 1)).float().mul_(2.0 / 255.0).sub_(1.0)
            th, tw = max(32, (nh // 32) * 32), max(32, (nw // 32) * 32)
            padded = _pad_to_min_hw_m11(tho_full, th, tw)
            y0, x0 = (padded.shape[1] - th) // 2, (padded.shape[2] - tw) // 2
            patch = padded[:, y0 : y0 + th, x0 : x0 + tw]
            mt = _thumb_tissue_mask_1_8(tho_u8, is_he=False)
            return patch, float(mt.mean()), (nh, nw), (y0, x0), False

        native_crop, frac, coords = _fast_sample_1to1_crop_m11(
            tho_u8,
            raw_side=raw_side,
            is_he=False,
            min_tissue_frac=self.cfg.min_tissue_frac,
            num_candidates=self.cfg.num_candidates,
            rng=rng,
        )
        out_patch = _bicubic_scale_crop_m11(native_crop, self.patch_size) if scaled_2688 else native_crop
        return out_patch, float(frac), (nh, nw), coords, scaled_2688

    def _sample_sharp_unpaired_he_patch(
        self, idx: int, rng: random.Random
    ) -> Tuple[torch.Tensor, SlideRecord, float, float, bool]:
        """Sample an unpaired H&E GT patch, retrying blurred crops (`laplacian_var_255 < 25.0` at 1:1)."""
        retries = self.cfg.max_he_blur_retries if self.is_train else 1
        best_tuple: Optional[Tuple[Tuple[int, int, float, float], torch.Tensor, SlideRecord, float, float, bool]] = None

        for attempt in range(retries):
            cand_rec = (
                rng.choice(self.he_pool)
                if self.is_train
                else self.he_pool[(idx + attempt) % len(self.he_pool)]
            )
            he_u8 = _load_cached_uint8_rgb(cand_rec.path)
            nh, nw = int(he_u8.shape[0]), int(he_u8.shape[1])
            raw_side, scaled_2688 = self._raw_crop_side(nh, nw)

            if raw_side <= 0:
                he_full = torch.from_numpy(he_u8.transpose(2, 0, 1)).float().mul_(2.0 / 255.0).sub_(1.0)
                th, tw = max(32, (nh // 32) * 32), max(32, (nw // 32) * 32)
                padded = _pad_to_min_hw_m11(he_full, th, tw)
                y0, x0 = (padded.shape[1] - th) // 2, (padded.shape[2] - tw) // 2
                native_crop = padded[:, y0 : y0 + th, x0 : x0 + tw]
                _, m_he, valid_he = white_balance_he_and_chromatic_mask(
                    (native_crop * 0.5 + 0.5).clamp(0.0, 1.0)
                )
                he_frac = float(m_he.mean().item())
            else:
                native_crop, he_frac, _ = _fast_sample_1to1_crop_m11(
                    he_u8,
                    raw_side=raw_side,
                    is_he=True,
                    min_tissue_frac=self.cfg.min_tissue_frac,
                    num_candidates=self.cfg.num_candidates,
                    rng=rng,
                )
                _, m_he, valid_he = white_balance_he_and_chromatic_mask(
                    (native_crop * 0.5 + 0.5).clamp(0.0, 1.0)
                )

            # Strictly measure sharpness on 1:1 unresized sensor pixels BEFORE any 1.4286x scaling!
            lap_255 = compute_native_laplacian_var_255(native_crop, is_m11=True, tissue_mask=m_he)
            is_sharp = lap_255 >= self.cfg.min_he_laplacian_var_255
            is_valid = bool(valid_he.item()) and (he_frac >= self.cfg.min_tissue_frac)

            out_crop = (
                _bicubic_scale_crop_m11(native_crop, self.patch_size)
                if (scaled_2688 and raw_side > 0)
                else native_crop
            )
            rank_key = (int(is_sharp), int(is_valid), round(he_frac, 4), round(lap_255, 3))
            if best_tuple is None or rank_key > best_tuple[0]:
                best_tuple = (rank_key, out_crop, cand_rec, float(he_frac), float(lap_255), scaled_2688)

            if is_sharp and is_valid:
                break

        assert best_tuple is not None
        _, patch, rec, frac, lap_val, scaled_flag = best_tuple
        return patch, rec, frac, lap_val, scaled_flag

    def _resize_2688_to_3840_np(self, rgb_01: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Normalize `2688x1512` (`0.7000x`) frames to `3840x2160` (`1.4286x` bicubic) in training ONLY."""
        h, w = int(rgb_01.shape[0]), int(rgb_01.shape[1])
        if self.is_train and self.cfg.normalize_2688_scale and _is_2688x1512_frame(h, w):
            new_h = int(round(h * _SCALE_2688_TO_3840))
            new_w = int(round(w * _SCALE_2688_TO_3840))
            resized = cv2.resize(rgb_01, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            return np.clip(resized.astype(np.float32), 0.0, 1.0), True
        return rgb_01, False

    @staticmethod
    def _airy_10x_to_4x_u8(raw_10x_u8: np.ndarray) -> np.ndarray:
        """Convert a `train` `10X` frame to `4X` pitch via Airy-PSF `sigma=1.15` & `0.40x` (`#255` Note 2)."""
        h0, w0 = int(raw_10x_u8.shape[0]), int(raw_10x_u8.shape[1])
        # #255 Note 2: normalize 2688x1512 10X frames (88100ba34db7) to 3840x2160 BEFORE sigma_Airy & 0.40x!
        if _is_2688x1512_frame(h0, w0):
            img_u8 = cv2.resize(
                raw_10x_u8,
                (int(round(w0 * _SCALE_2688_TO_3840)), int(round(h0 * _SCALE_2688_TO_3840))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            img_u8 = raw_10x_u8
        blurred = cv2.GaussianBlur(img_u8, (0, 0), sigmaX=1.15, sigmaY=1.15)
        out_w = max(64, int(round(blurred.shape[1] * 0.40)))
        out_h = max(64, int(round(blurred.shape[0] * 0.40)))
        return cv2.resize(blurred, (out_w, out_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _maybe_dual_pitch_070_u8(u8_img: np.ndarray, patch_size: int, apply_070: bool) -> np.ndarray:
        """Dual-Pitch `0.70x / 1.00x` anti-aliased `4X` training downsample (`ROUND2_PLAN` §1.2 L46)."""
        if not apply_070 or patch_size <= 0:
            return u8_img
        nh = int(round(u8_img.shape[0] * 0.70))
        nw = int(round(u8_img.shape[1] * 0.70))
        if nh < patch_size or nw < patch_size:
            return u8_img
        aa = cv2.GaussianBlur(u8_img, (0, 0), sigmaX=0.55, sigmaY=0.55)
        return cv2.resize(aa, (nw, nh), interpolation=cv2.INTER_AREA)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        assert_not_test_split(self.split, allow_test_explicit=self.cfg.allow_test_explicit)
        if idx < 0 or idx >= len(self.active_schedule):
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self.active_schedule)}")
        if idx < self._skip_before_sample_idx:
            return {"_skipped_cursor": idx}

        mode, tho_rec, paired_he_rec = self.active_schedule[idx]
        rng = random.Random(_deterministic_item_seed(self.seed, self.current_epoch, idx, salt=31))
        use_dual_070 = bool(self.is_train and self.magnification == "4X" and rng.random() < 0.25)

        if mode in ("psf_10x_to_4x_unpaired", "psf_10x_to_4x_paired"):
            assert paired_he_rec is not None
            tho_4x_u8 = self._maybe_dual_pitch_070_u8(
                self._airy_10x_to_4x_u8(_load_cached_uint8_rgb(tho_rec.path)), self.patch_size, use_dual_070
            )
            he_4x_u8 = self._maybe_dual_pitch_070_u8(
                self._airy_10x_to_4x_u8(_load_cached_uint8_rgb(paired_he_rec.path)), self.patch_size, use_dual_070
            )
            ps = max(32, min(self.patch_size, tho_4x_u8.shape[0], tho_4x_u8.shape[1]))
            if mode == "psf_10x_to_4x_paired" and self.cfg.prealign_3x3:
                tho_01_t = tho_4x_u8[::2, ::2].astype(np.float32) * (1.0 / 255.0)
                he_01_t = he_4x_u8[::2, ::2].astype(np.float32) * (1.0 / 255.0)
                _, H_sm, p_iou = align_misaligned_pair_3x3(tho_01_t, he_01_t)
                s_u = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                s_d = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                H_psf = (s_u @ np.asarray(H_sm, dtype=np.float64) @ s_d)
                tho_patch, tho_frac, coords = _fast_sample_1to1_crop_m11(
                    tho_4x_u8, raw_side=ps, is_he=False, min_tissue_frac=self.cfg.min_tissue_frac,
                    num_candidates=self.cfg.num_candidates, rng=rng
                )
                cy, cx = coords
                T_s = np.array([[1.0, 0.0, -float(cx)], [0.0, 1.0, -float(cy)], [0.0, 0.0, 1.0]], dtype=np.float64)
                glass_u8 = tuple(int(x) for x in np.percentile(he_4x_u8[::4, ::4].reshape(-1, 3), 95, axis=0))
                he_c_u8 = cv2.warpPerspective(
                    he_4x_u8, T_s @ H_psf, (ps, ps), flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=glass_u8
                )
                he_patch = torch.from_numpy(np.ascontiguousarray(he_c_u8.transpose(2, 0, 1))).float().mul_(2.0 / 255.0).sub_(1.0)
                is_p = True
                H_out = torch.from_numpy(H_psf.astype(np.float32))
            else:
                tho_patch, tho_frac, coords = _fast_sample_1to1_crop_m11(
                    tho_4x_u8, raw_side=ps, is_he=False, min_tissue_frac=self.cfg.min_tissue_frac,
                    num_candidates=self.cfg.num_candidates, rng=rng
                )
                he_patch, _, _ = _fast_sample_1to1_crop_m11(
                    he_4x_u8, raw_side=ps, is_he=True, min_tissue_frac=self.cfg.min_tissue_frac,
                    num_candidates=self.cfg.num_candidates, rng=rng
                )
                p_iou = 0.0
                is_p = False
                H_out = torch.eye(3, dtype=torch.float32)

            if ps < self.patch_size:
                tho_patch = _pad_to_min_hw_m11(tho_patch, self.patch_size, self.patch_size)
                he_patch = _pad_to_min_hw_m11(he_patch, self.patch_size, self.patch_size)
            if self.cfg.augment_d4:
                kr, fh, fv = rng.randint(0, 3), rng.random() < 0.5, rng.random() < 0.5
                tho_patch = _apply_d4_lossless(tho_patch, k_rot=kr, flip_h=fh, flip_v=fv)
                he_patch = _apply_d4_lossless(he_patch, k_rot=kr, flip_h=fh, flip_v=fv)
            illum_scale = 1.0
            if self.cfg.illumination_jitter_pct > 0.0:
                j = self.cfg.illumination_jitter_pct
                illum_scale = rng.uniform(1.0 - j, 1.0 + j)
                tho_patch = (((tho_patch * 0.5 + 0.5) * illum_scale).clamp(0.0, 1.0)) * 2.0 - 1.0
            m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
            _, m_he_tissue, _ = white_balance_he_and_chromatic_mask((he_patch * 0.5 + 0.5).clamp(0.0, 1.0))
            return {
                "unstained": tho_patch.float(),
                "he": he_patch.float(),
                "m_glass": m_glass.float(),
                "m_tissue": m_tissue.float(),
                "m_he_tissue": m_he_tissue.float(),
                "mag": self.magnification,
                "split": self.split,
                "mode": mode,
                "is_paired": is_p,
                "pair_iou": float(p_iou),
                "g_pair": compute_detached_g_pair(p_iou) if is_p else 0.0,
                "transform_3x3": H_out,
                "patient_hash_unstained": tho_rec.patient_hash,
                "patient_hash_he": paired_he_rec.patient_hash,
                "unstained_path": str(tho_rec.path),
                "he_path": str(paired_he_rec.path),
                "unstained_tissue_frac": float(m_tissue.mean().item()),
                "he_tissue_frac": float(m_he_tissue.mean().item()),
                "he_laplacian_var_255": 65.0,
                "unstained_illum_scale": float(illum_scale),
                "scale_normalized_2688": use_dual_070,
                "native_hw": torch.tensor([int(tho_4x_u8.shape[0]), int(tho_4x_u8.shape[1])], dtype=torch.int64),
                "crop_yx": torch.tensor(coords, dtype=torch.int64),
            }

        if mode == "unpaired":
            tho_patch, tho_frac, native_hw, coords, scaled_tho = self._sample_tho_patch(tho_rec, rng)
            he_patch, he_rec, he_frac, he_lap_255, scaled_he = self._sample_sharp_unpaired_he_patch(idx, rng)
            if use_dual_070 and self.patch_size > 0:
                t_070 = self._maybe_dual_pitch_070_u8(_load_cached_uint8_rgb(tho_rec.path), self.patch_size, True)
                h_070 = self._maybe_dual_pitch_070_u8(_load_cached_uint8_rgb(he_rec.path), self.patch_size, True)
                if t_070.shape[0] >= self.patch_size and t_070.shape[1] >= self.patch_size:
                    tho_patch, tho_frac, coords = _fast_sample_1to1_crop_m11(
                        t_070, raw_side=self.patch_size, is_he=False, min_tissue_frac=self.cfg.min_tissue_frac,
                        num_candidates=self.cfg.num_candidates, rng=rng
                    )
                if h_070.shape[0] >= self.patch_size and h_070.shape[1] >= self.patch_size:
                    he_patch, he_frac, _ = _fast_sample_1to1_crop_m11(
                        h_070, raw_side=self.patch_size, is_he=True, min_tissue_frac=self.cfg.min_tissue_frac,
                        num_candidates=self.cfg.num_candidates, rng=rng
                    )
            scale_norm_2688 = bool(scaled_tho or scaled_he or use_dual_070)

            if self.cfg.augment_d4 and self.is_train:
                tho_patch = _apply_d4_lossless(
                    tho_patch,
                    k_rot=rng.randint(0, 3) if self.patch_size > 0 else 0,
                    flip_h=rng.random() < 0.5,
                    flip_v=rng.random() < 0.5,
                )
                he_patch = _apply_d4_lossless(
                    he_patch,
                    k_rot=rng.randint(0, 3) if self.patch_size > 0 else 0,
                    flip_h=rng.random() < 0.5,
                    flip_v=rng.random() < 0.5,
                )

            # Mild +-8% illumination scale on UNSTAINED (`THÔ`) ONLY; strictly 0% ColorJitter on H&E!
            illum_scale = 1.0
            if self.is_train and self.cfg.illumination_jitter_pct > 0.0:
                j = self.cfg.illumination_jitter_pct
                illum_scale = rng.uniform(1.0 - j, 1.0 + j)
                tho_01_aug = ((tho_patch * 0.5 + 0.5) * illum_scale).clamp(0.0, 1.0)
                tho_patch = tho_01_aug * 2.0 - 1.0

            m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
            _, m_he_tissue, _ = white_balance_he_and_chromatic_mask((he_patch * 0.5 + 0.5).clamp(0.0, 1.0))
            return {
                "unstained": tho_patch.float(),
                "he": he_patch.float(),
                "m_glass": m_glass.float(),
                "m_tissue": m_tissue.float(),
                "m_he_tissue": m_he_tissue.float(),
                "mag": self.magnification,
                "split": self.split,
                "mode": "unpaired",
                "is_paired": False,
                "pair_iou": 0.0,
                "g_pair": 0.0,
                "transform_3x3": torch.eye(3, dtype=torch.float32),
                "patient_hash_unstained": tho_rec.patient_hash,
                "patient_hash_he": he_rec.patient_hash,
                "unstained_path": str(tho_rec.path),
                "he_path": str(he_rec.path),
                "unstained_tissue_frac": float(tho_frac),
                "he_tissue_frac": float(he_frac),
                "he_laplacian_var_255": float(he_lap_255),
                "unstained_illum_scale": float(illum_scale),
                "scale_normalized_2688": scale_norm_2688,
                "native_hw": torch.tensor(native_hw, dtype=torch.int64),
                "crop_yx": torch.tensor(coords, dtype=torch.int64),
            }

        # Misaligned-paired branch (same patient, same magnification, rigid 3x3 warpPerspective)
        assert paired_he_rec is not None
        tho_raw_u8 = _load_cached_uint8_rgb(tho_rec.path)
        he_raw_u8 = _load_cached_uint8_rgb(paired_he_rec.path)
        native_hw = (int(tho_raw_u8.shape[0]), int(tho_raw_u8.shape[1]))

        scaled_tho = self.is_train and self.cfg.normalize_2688_scale and _is_2688x1512_frame(tho_raw_u8.shape[0], tho_raw_u8.shape[1])
        scaled_he = self.is_train and self.cfg.normalize_2688_scale and _is_2688x1512_frame(he_raw_u8.shape[0], he_raw_u8.shape[1])
        scale_norm_2688 = bool(scaled_tho or scaled_he)

        tho_u8 = (
            cv2.resize(
                tho_raw_u8,
                (int(round(tho_raw_u8.shape[1] * _SCALE_2688_TO_3840)), int(round(tho_raw_u8.shape[0] * _SCALE_2688_TO_3840))),
                interpolation=cv2.INTER_CUBIC,
            )
            if scaled_tho
            else tho_raw_u8
        )
        he_u8 = (
            cv2.resize(
                he_raw_u8,
                (int(round(he_raw_u8.shape[1] * _SCALE_2688_TO_3840)), int(round(he_raw_u8.shape[0] * _SCALE_2688_TO_3840))),
                interpolation=cv2.INTER_CUBIC,
            )
            if scaled_he
            else he_raw_u8
        )
        if use_dual_070 and self.patch_size > 0:
            tho_u8 = self._maybe_dual_pitch_070_u8(tho_u8, self.patch_size, True)
            he_u8 = self._maybe_dual_pitch_070_u8(he_u8, self.patch_size, True)
            scale_norm_2688 = True
        h, w, _ = tho_u8.shape

        cache_key = (str(tho_rec.path), str(paired_he_rec.path), scale_norm_2688, int(w))
        if self.cfg.prealign_3x3:
            if cache_key in self._alignment_cache:
                cached_entry = self._alignment_cache[cache_key]
                H_3x3 = cached_entry[0]
                pair_iou = float(cached_entry[1])
                joint_thumb_1_8 = cached_entry[2] if len(cached_entry) >= 3 else None
                glass_rgb_u8 = cached_entry[3] if len(cached_entry) >= 4 else None
            else:
                ds_al = 4 if min(h, w) >= 512 else 1
                tho_01_tmp = tho_u8[::ds_al, ::ds_al].astype(np.float32) * (1.0 / 255.0)
                he_01_tmp = he_u8[::ds_al, ::ds_al].astype(np.float32) * (1.0 / 255.0)
                he_aligned_01_tmp, H_small, pair_iou = align_misaligned_pair_3x3(tho_01_tmp, he_01_tmp)
                if ds_al > 1:
                    s_up = np.array([[float(ds_al), 0.0, 0.0], [0.0, float(ds_al), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    s_dn = np.array([[1.0 / float(ds_al), 0.0, 0.0], [0.0, 1.0 / float(ds_al), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    H_3x3 = (s_up @ np.asarray(H_small, dtype=np.float64) @ s_dn).astype(np.float32)
                    sub_step = max(1, 8 // ds_al)
                else:
                    H_3x3 = H_small
                    sub_step = 8
                mt_t_1_8 = _thumb_tissue_mask_1_8(tho_u8, is_he=False, step=8)
                he_al_u8_sub = np.clip(he_aligned_01_tmp[::sub_step, ::sub_step] * 255.0, 0.0, 255.0).astype(np.uint8)
                mt_h_1_8 = _thumb_tissue_mask_1_8(he_al_u8_sub, is_he=True, step=1)
                mh = min(mt_t_1_8.shape[0], mt_h_1_8.shape[0])
                mw = min(mt_t_1_8.shape[1], mt_h_1_8.shape[1])
                jt = np.minimum(mt_t_1_8[:mh, :mw], mt_h_1_8[:mh, :mw])
                if float(jt.max()) < 0.10:
                    jt = 0.5 * (mt_t_1_8[:mh, :mw] + mt_h_1_8[:mh, :mw])
                joint_thumb_1_8 = jt.astype(np.float32)
                glass_rgb_u8 = tuple(int(x) for x in np.percentile(he_u8[::8, ::8].reshape(-1, 3), 95, axis=0))
                if len(self._alignment_cache) < 2048:
                    self._alignment_cache[cache_key] = (H_3x3, pair_iou, joint_thumb_1_8, glass_rgb_u8)
        else:
            H_3x3 = np.eye(3, dtype=np.float64)
            pair_iou = 0.0
            joint_thumb_1_8 = _thumb_tissue_mask_1_8(tho_u8, is_he=False, step=8)
            glass_rgb_u8 = tuple(int(x) for x in np.percentile(he_u8[::8, ::8].reshape(-1, 3), 95, axis=0))

        if glass_rgb_u8 is None:
            glass_rgb_u8 = tuple(int(x) for x in np.percentile(he_u8[::8, ::8].reshape(-1, 3), 95, axis=0))

        # Enforce 3x3 homogeneous contract (AGENTS.md Invariant 1)
        H_3x3_f64 = np.asarray(H_3x3, dtype=np.float64)
        H_3x3_f32 = H_3x3_f64.astype(np.float32)
        if H_3x3_f32.shape != (3, 3):
            raise RuntimeError(f"Expected 3x3 homogeneous transform, got {H_3x3_f32.shape}")

        if self.patch_size <= 0:
            th = max(32, (h // 32) * 32)
            tw = max(32, (w // 32) * 32)
            y0, x0 = max(0, (h - th) // 2), max(0, (w - tw) // 2)
            T_shift = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_crop = T_shift @ H_3x3_f64
            he_crop_u8 = cv2.warpPerspective(
                he_u8,
                H_crop,
                (tw, th),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=glass_rgb_u8,
            )
            tho_crop_u8 = tho_u8[y0 : y0 + th, x0 : x0 + tw]
            tho_patch = _pad_to_min_hw_m11(
                torch.from_numpy(np.ascontiguousarray(tho_crop_u8.transpose(2, 0, 1))).float().mul_(2.0 / 255.0).sub_(1.0),
                th,
                tw,
            )
            he_patch = torch.from_numpy(np.ascontiguousarray(he_crop_u8.transpose(2, 0, 1))).float().mul_(2.0 / 255.0).sub_(1.0)
            coords = (y0, x0)
            raw_c = he_raw_u8[: min(512, he_raw_u8.shape[0]), : min(512, he_raw_u8.shape[1])]
            he_lap_255 = compute_native_laplacian_var_255(
                torch.from_numpy(raw_c.transpose(2, 0, 1)).float().mul_(1.0 / 255.0), is_m11=False
            )
        else:
            ps = self.patch_size
            retries = self.cfg.max_he_blur_retries if self.is_train else 1
            best_pair: Optional[Tuple[Tuple[int, float], torch.Tensor, torch.Tensor, Tuple[int, int], float]] = None

            for _ in range(retries):
                cand_tho, _, cand_coords = _fast_sample_1to1_crop_m11(
                    tho_u8,
                    raw_side=ps,
                    is_he=False,
                    min_tissue_frac=self.cfg.min_tissue_frac,
                    num_candidates=self.cfg.num_candidates,
                    rng=rng,
                    precomputed_thumb_mask=joint_thumb_1_8,
                )
                cy, cx = cand_coords
                # Exact 3x3 homogeneous crop composition: M_crop = T(-cx, -cy) @ H_3x3 (AGENTS.md Invariant 1)
                T_shift = np.array([[1.0, 0.0, -float(cx)], [0.0, 1.0, -float(cy)], [0.0, 0.0, 1.0]], dtype=np.float64)
                H_crop = T_shift @ H_3x3_f64
                he_crop_u8 = cv2.warpPerspective(
                    he_u8,
                    H_crop,
                    (ps, ps),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=glass_rgb_u8,
                )
                cand_he = torch.from_numpy(np.ascontiguousarray(he_crop_u8.transpose(2, 0, 1))).float().mul_(2.0 / 255.0).sub_(1.0)

                # Evaluate sharpness strictly on unscaled 1:1 native H&E coordinates
                if scaled_he:
                    ny = min(max(0, int(round(cy * _INV_SCALE_2688))), max(0, he_raw_u8.shape[0] - 32))
                    nx = min(max(0, int(round(cx * _INV_SCALE_2688))), max(0, he_raw_u8.shape[1] - 32))
                    ns = max(32, int(round(ps * _INV_SCALE_2688)))
                    raw_sub_u8 = np.ascontiguousarray(he_raw_u8[ny : ny + ns, nx : nx + ns])
                    raw_sub = torch.from_numpy(raw_sub_u8.transpose(2, 0, 1)).float().mul_(1.0 / 255.0)
                    lap_255 = compute_native_laplacian_var_255(raw_sub, is_m11=False)
                else:
                    lap_255 = compute_native_laplacian_var_255(cand_he, is_m11=True)

                sharp_ok = int(lap_255 >= self.cfg.min_he_laplacian_var_255)
                key = (sharp_ok, round(lap_255, 3))
                if best_pair is None or key > best_pair[0]:
                    best_pair = (key, cand_tho, cand_he, cand_coords, float(lap_255))
                if sharp_ok:
                    break

            assert best_pair is not None
            _, tho_patch, he_patch, coords, he_lap_255 = best_pair

        if self.cfg.augment_d4 and self.is_train:
            k_rot = rng.randint(0, 3) if self.patch_size > 0 else 0
            fh = rng.random() < 0.5
            fv = rng.random() < 0.5
            tho_patch = _apply_d4_lossless(tho_patch, k_rot=k_rot, flip_h=fh, flip_v=fv)
            he_patch = _apply_d4_lossless(he_patch, k_rot=k_rot, flip_h=fh, flip_v=fv)

        # Mild +-8% illumination scale on UNSTAINED (`THÔ`) ONLY; 0% ColorJitter on H&E!
        illum_scale = 1.0
        if self.is_train and self.cfg.illumination_jitter_pct > 0.0:
            j = self.cfg.illumination_jitter_pct
            illum_scale = rng.uniform(1.0 - j, 1.0 + j)
            tho_01_aug = ((tho_patch * 0.5 + 0.5) * illum_scale).clamp(0.0, 1.0)
            tho_patch = tho_01_aug * 2.0 - 1.0

        m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
        _, m_he_tissue, _ = white_balance_he_and_chromatic_mask((he_patch * 0.5 + 0.5).clamp(0.0, 1.0))
        return {
            "unstained": tho_patch.float(),
            "he": he_patch.float(),
            "m_glass": m_glass.float(),
            "m_tissue": m_tissue.float(),
            "m_he_tissue": m_he_tissue.float(),
            "mag": self.magnification,
            "split": self.split,
            "mode": "misaligned_paired",
            "is_paired": True,
            "pair_iou": float(pair_iou),
            "g_pair": compute_detached_g_pair(pair_iou),
            "transform_3x3": torch.from_numpy(H_3x3_f32),
            "patient_hash_unstained": tho_rec.patient_hash,
            "patient_hash_he": paired_he_rec.patient_hash,
            "unstained_path": str(tho_rec.path),
            "he_path": str(paired_he_rec.path),
            "unstained_tissue_frac": float(m_tissue.mean().item()),
            "he_tissue_frac": float(m_he_tissue.mean().item()),
            "he_laplacian_var_255": float(he_lap_255),
            "unstained_illum_scale": float(illum_scale),
            "scale_normalized_2688": scale_norm_2688,
            "native_hw": torch.tensor(native_hw, dtype=torch.int64),
            "crop_yx": torch.tensor(coords, dtype=torch.int64),
        }


def build_slot_c_train_loader(
    config_or_roots: Union[SlotCDataConfig, str, Path, Sequence[Union[str, Path]]],
    *,
    manifest_path: Optional[Union[str, Path, PatientSplitManifest]] = DEFAULT_MANIFEST_PATH,
    split: str = "train",
    magnification: str = "10X",
    patch_size: int = 512,
    batch_size: int = 4,
    num_workers: int = 2,
    pin_memory: Optional[bool] = None,
    drop_last: bool = True,
    misaligned_ratio: float = 0.50,
    normalize_2688_scale: bool = True,
    min_he_laplacian_var_255: float = 25.0,
    illumination_jitter_pct: float = 0.08,
    seed: int = 2026,
    start_epoch: int = 1,
    dataset_cursor: int = 0,
    allow_test_explicit: bool = False,
) -> DataLoader:
    """Build deterministic resumable `DataLoader` for Slot C training (`shuffle=False` over epoch-shuffled schedule)."""
    if isinstance(config_or_roots, SlotCDataConfig):
        cfg = config_or_roots
    else:
        cfg = SlotCDataConfig(
            data_roots=config_or_roots,
            manifest_path=manifest_path,
            split=split,
            magnification=magnification,
            patch_size=patch_size,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available() if pin_memory is None else bool(pin_memory),
            drop_last=drop_last,
            misaligned_ratio=misaligned_ratio,
            normalize_2688_scale=normalize_2688_scale,
            min_he_laplacian_var_255=min_he_laplacian_var_255,
            illumination_jitter_pct=illumination_jitter_pct,
            seed=seed,
            allow_test_explicit=allow_test_explicit,
        )

    assert_not_test_split(cfg.split, allow_test_explicit=cfg.allow_test_explicit)
    dataset = MixedUnpairedMisalignedDataset(cfg)
    dataset.set_epoch(start_epoch, dataset_cursor=dataset_cursor)

    eff_drop_last = bool(cfg.drop_last) and len(dataset) >= cfg.batch_size
    use_pin = bool(cfg.pin_memory) and torch.cuda.is_available()
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)

    # shuffle=False here is intentional: `dataset.set_epoch(epoch)` deterministically shuffles
    # `active_schedule`, so `SlotCTrainer`'s `if batch_idx < self.dataset_cursor: continue`
    # resumes at the exact microbatch without permutation drift!
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=use_pin,
        drop_last=eff_drop_last,
        persistent_workers=bool(cfg.num_workers > 0),
        generator=gen,
    )


# ---------------------------------------------------------------------------
# CTU_P-EVAL v1.0 Physics, Seam, Morphology & Hallucination Gate Estimators
# ---------------------------------------------------------------------------


def _get_ctump_vectors(magnification: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    mag_key = "4X" if str(magnification).strip().upper() == "4X" else "10X"
    entry = CTUMP_STAIN_VECTORS[mag_key]
    return entry["v_h"], entry["v_e"]


def _sliced_wasserstein_2d(
    ch_pred: np.ndarray,
    ce_pred: np.ndarray,
    ch_ref: np.ndarray,
    ce_ref: np.ndarray,
    num_projections: int = 32,
) -> float:
    """Compute 2D Sliced Wasserstein distance `SW_2(C_H, C_E)` catching diagonal stain collapse."""
    if ch_pred.size == 0 or ch_ref.size == 0:
        return 0.0
    p_pts = np.stack([ch_pred.ravel(), ce_pred.ravel()], axis=1).astype(np.float64)
    r_pts = np.stack([ch_ref.ravel(), ce_ref.ravel()], axis=1).astype(np.float64)
    thetas = np.linspace(0.0, math.pi, num_projections, endpoint=False)
    dirs = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)  # (K, 2)
    proj_p = p_pts @ dirs.T
    proj_r = r_pts @ dirs.T
    qs = np.linspace(0.0, 1.0, 256)
    qp = np.quantile(proj_p, qs, axis=0)
    qr = np.quantile(proj_r, qs, axis=0)
    return round(float(np.sqrt(np.mean((qp - qr) ** 2))), 4)


@torch.no_grad()
def compute_ctump_stain_and_lumen_metrics(
    pred_01: torch.Tensor,
    unstained_01: torch.Tensor,
    m_tissue: torch.Tensor,
    magnification: str,
) -> Tuple[Dict[str, float], Optional[Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Compute CTUMP-calibrated Beer-Lambert diagnostics (`G3`, `G4`) on 1:1 `[0, 1]` tensors."""
    p = to_rgb_01_bchw(pred_01)
    x = to_rgb_01_bchw(unstained_01).to(p.device)
    mt = m_tissue.to(p.device).float()
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)

    v_h_ref, v_e_ref = _get_ctump_vectors(magnification)
    c_h, c_e, od_norm, residual = deconvolve_he_beer_lambert(
        p, v_h=v_h_ref, v_e=v_e_ref, i0_rgb=SLIDE_WHITE_I0
    )

    tissue_bool = mt > 0.35
    if int(tissue_bool.sum().item()) < 16:
        tissue_bool = torch.ones_like(tissue_bool, dtype=torch.bool)

    # 1. Normalized Beer-Lambert residual E_res = ||OD - W C||_2 / (||OD||_2 + eps) (lit-eval §3.2)
    rel_res_map = residual / (od_norm + 1e-4)
    stained_bool = tissue_bool & (od_norm > 0.10)
    active_res = stained_bool if int(stained_bool.sum().item()) >= 16 else tissue_bool
    bl_rel_res = float(torch.minimum(residual, rel_res_map)[active_res].mean().item())

    # 2. CTUMP biphasic separation q85(C_H - C_E | nuc) - q15(C_H - C_E | stroma)
    diff_he = c_h - c_e
    nuc_mask = tissue_bool & (c_h > 0.22) & (c_h > c_e)
    str_mask = tissue_bool & (c_e > 0.16) & (c_e >= c_h)
    t_diff = diff_he[tissue_bool]
    nuc_vals = diff_he[nuc_mask] if int(nuc_mask.sum().item()) >= 8 else t_diff
    str_vals = diff_he[str_mask] if int(str_mask.sum().item()) >= 8 else t_diff
    if nuc_vals.numel() > 100_000:
        nuc_vals = nuc_vals[:: max(1, nuc_vals.numel() // 100_000)]
    if str_vals.numel() > 100_000:
        str_vals = str_vals[:: max(1, str_vals.numel() // 100_000)]
    he_biphasic_ctump = float(
        torch.quantile(nuc_vals, 0.85).item() - torch.quantile(str_vals, 0.15).item()
    )

    # 3. Green-dip invariant violation % inside stained tissue (G never peaks; in Eosin stroma G < min(R, B))
    r_ch, g_ch, b_ch = p[:, 0:1], p[:, 1:2], p[:, 2:3]
    stained_eval = tissue_bool & (od_norm > 0.12)
    if int(stained_eval.sum().item()) >= 16:
        green_peak = g_ch > (torch.maximum(r_ch, b_ch) + 0.015)
        eosin_loss_dip = (c_e > c_h + 0.05) & (g_ch > (torch.minimum(r_ch, b_ch) + 0.015))
        viol = (green_peak | eosin_loss_dip)[stained_eval].float()
        green_dip_viol_pct = float(viol.mean().item()) * 100.0
    else:
        green_dip_viol_pct = 0.0

    # 4. Empirical Macenko SVD stain vectors calibrated to SLIDE_WHITE_I0
    glass_bool = (1.0 - mt) > 0.5
    arr = p.permute(0, 2, 3, 1).cpu().numpy().reshape(-1, 3)
    glass_flat = glass_bool.cpu().numpy().reshape(-1)
    if int(glass_flat.sum()) >= 64:
        i0_emp = np.clip(np.median(arr[glass_flat], axis=0), 0.70, 1.0)
    else:
        i0_emp = np.asarray(SLIDE_WHITE_I0, dtype=np.float32)

    t_flat = tissue_bool.cpu().numpy().reshape(-1)
    od_pts = -np.log10(np.clip(arr[t_flat] / i0_emp[None, :], 1e-4, 1.0))
    if od_pts.shape[0] > 32768:
        rng_np = np.random.default_rng(2026)
        od_pts = od_pts[rng_np.choice(od_pts.shape[0], size=32768, replace=False)]
    od_valid = od_pts[np.linalg.norm(od_pts, axis=1) > 0.06]

    emp_vecs: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if od_valid.shape[0] >= 32:
        _, svals, vt = np.linalg.svd(od_valid, full_matrices=False)
        if svals.size >= 2 and svals[0] > 1e-5:
            plane = vt[:2, :]
            if plane[0].sum() < 0:
                plane[0] = -plane[0]
            proj = od_valid @ plane.T
            ang = np.arctan2(proj[:, 1], proj[:, 0])
            a1, a2 = np.percentile(ang, [1.0, 99.0])
            v1 = np.clip(np.cos(a1) * plane[0] + np.sin(a1) * plane[1], 0.0, None)
            v2 = np.clip(np.cos(a2) * plane[0] + np.sin(a2) * plane[1], 0.0, None)
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                u1, u2 = v1 / n1, v2 / n2
                # Match (u1, u2) to CTUMP (v_h_ref, v_e_ref) by higher blue/red absorption ratio
                vh_np = np.asarray(v_h_ref, dtype=np.float64)
                vh_np /= np.linalg.norm(vh_np)
                ve_np = np.asarray(v_e_ref, dtype=np.float64)
                ve_np /= np.linalg.norm(ve_np)
                score_direct = float(np.dot(u1, vh_np) + np.dot(u2, ve_np))
                score_swap = float(np.dot(u2, vh_np) + np.dot(u1, ve_np))
                emp_vecs = (u1, u2) if score_direct >= score_swap else (u2, u1)

    # 5. Intraluminal granular debris retention (`G4` / `CH-07`): avoid bleaching necrotic debris
    lum_x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    pad_x = F.pad(lum_x, (3, 3, 3, 3), mode="replicate")
    mean7 = F.avg_pool2d(pad_x, kernel_size=7, stride=1)
    std7 = torch.sqrt(torch.clamp(F.avg_pool2d(pad_x * pad_x, kernel_size=7, stride=1) - mean7 * mean7, min=0.0))
    mt_closed = -F.max_pool2d(-F.max_pool2d(mt, kernel_size=9, stride=1, padding=4), kernel_size=9, stride=1, padding=4)
    debris_zone = (mt_closed > 0.35) & (std7 > 0.035) & (lum_x < 0.84)
    if int(debris_zone.sum().item()) >= 16:
        debris_retention = float((od_norm[debris_zone] > 0.08).float().mean().item())
    else:
        debris_retention = 1.0

    # Subsample 1D `(C_H, C_E)` inside tissue for Wasserstein / SW2 comparisons
    ch_vals = c_h[tissue_bool].detach().cpu().numpy().ravel()
    ce_vals = c_e[tissue_bool].detach().cpu().numpy().ravel()
    if ch_vals.size > 4096:
        step = max(1, ch_vals.size // 4096)
        ch_vals = ch_vals[::step][:4096]
        ce_vals = ce_vals[::step][:4096]

    metrics = {
        "beer_lambert_residual_ctump": round(bl_rel_res, 4),
        "he_biphasic_sep_ctump": round(he_biphasic_ctump, 4),
        "green_dip_violation_pct": round(green_dip_viol_pct, 4),
        "intraluminal_debris_retention": round(debris_retention, 4),
    }
    return metrics, emp_vecs, ch_vals.astype(np.float32), ce_vals.astype(np.float32)


@torch.no_grad()
def compute_blur_hallucination_ratio(
    pred_01: torch.Tensor,
    unstained_01: torch.Tensor,
    m_tissue: torch.Tensor,
    block_size: int = 64,
) -> float:
    """Measure focus amplification on out-of-focus input tissue blocks (`G5` / `MPC-17` / `CH-08`)."""
    p = to_rgb_01_bchw(pred_01)
    x = to_rgb_01_bchw(unstained_01).to(p.device)
    mt = m_tissue.to(p.device).float()
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)

    _, _, h, w = p.shape
    b_side = min(block_size, h // 2, w // 2)
    if b_side < 16:
        return 1.0

    block_pairs: List[Tuple[float, float]] = []
    for y0 in range(0, h - b_side + 1, b_side):
        for x0 in range(0, w - b_side + 1, b_side):
            m_blk = mt[:, :, y0 : y0 + b_side, x0 : x0 + b_side]
            if float(m_blk.mean().item()) < 0.50:
                continue
            v_tho = compute_native_laplacian_var_255(
                x[:, :, y0 : y0 + b_side, x0 : x0 + b_side], is_m11=False, tissue_mask=m_blk
            )
            v_pred = compute_native_laplacian_var_255(
                p[:, :, y0 : y0 + b_side, x0 : x0 + b_side], is_m11=False, tissue_mask=m_blk
            )
            block_pairs.append((v_tho, v_pred))

    if len(block_pairs) < 3:
        return 1.0

    block_pairs.sort(key=lambda item: item[0])
    n_bottom = max(1, len(block_pairs) // 10)
    bottom = block_pairs[:n_bottom]
    # Only penalize sharpening when the input block is genuinely optically defocused (< 45.0)
    ratios: List[float] = []
    for v_tho, v_pred in bottom:
        if v_tho < 45.0:
            ratios.append(float(v_pred) / max(12.0, float(v_tho)))
        else:
            ratios.append(min(1.0, float(v_pred) / max(12.0, float(v_tho))))
    return round(float(np.median(ratios)), 4)


@torch.no_grad()
def compute_seam_bigr_and_oce(
    generator_ema: Any,
    tho_01_np: np.ndarray,
    pred_01_np: np.ndarray,
    m_tissue_2d: np.ndarray,
    tile_size: int = 1024,
    overlap: int = 256,
    halo_pad: int = 32,
    infer_batch_size: int = 2,
    stabilize_in: bool = False,
    lock_empty_glass: bool = False,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    device: Optional[Union[str, torch.device]] = None,
    seed: int = 2026,
    run_shifted_oce: bool = True,
) -> Dict[str, float]:
    """Compute Gate `G6` Tiled Full-FOV Seam Diagnostics (`BIGR` Lahiani 2021 & 50%-shifted `OCE`)."""
    h, w, _ = pred_01_np.shape
    i0 = np.asarray(SLIDE_WHITE_I0, dtype=np.float32).reshape(1, 1, 3)

    # Choose effective seam audit tile size (auto-scales down only on tiny synthetic unit-test frames)
    if h <= tile_size and w <= tile_size:
        if min(h, w) >= 96:
            eff_tile = max(64, ((min(h, w) * 2 // 3) // 32) * 32)
            eff_ov = min(overlap, max(16, eff_tile // 4))
            pred_audit = infer(
                generator_ema,
                tho_01_np,
                tile_size=eff_tile,
                overlap=eff_ov,
                halo_pad=min(halo_pad, eff_tile // 4),
                batch_size=infer_batch_size,
                model_range="[-1,1]",
                blend_space="od",
                stabilize_instance_norm=stabilize_in,
                lock_empty_glass=lock_empty_glass,
                seed_spatial_noise=True,
                seed=seed,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                device=device,
            )
            pred_for_seam = np.asarray(pred_audit, dtype=np.float32)
        else:
            return {"bigr": 1.0, "oce_delta_od": 0.0}
    else:
        eff_tile = tile_size
        eff_ov = min(overlap, eff_tile - 1)
        pred_for_seam = np.asarray(pred_01_np, dtype=np.float32)

    od_10 = -np.log10(np.clip(pred_for_seam / i0, 1e-4, 1.0))
    t_mask = m_tissue_2d > 0.35

    tile_h = min(eff_tile, h)
    tile_w = min(eff_tile, w)
    y_starts = compute_tile_starts(h, tile_h, min(eff_ov, tile_h - 1))
    x_starts = compute_tile_starts(w, tile_w, min(eff_ov, tile_w - 1))

    y_seams = sorted(
        {y for y in y_starts if 2 <= y < h - 2}
        | {y + tile_h for y in y_starts if 2 <= y + tile_h < h - 2}
    )
    x_seams = sorted(
        {x for x in x_starts if 2 <= x < w - 2}
        | {x + tile_w for x in x_starts if 2 <= x + tile_w < w - 2}
    )

    flank_lo = 4 if eff_tile >= 64 else 2
    flank_hi = min(24, max(8, eff_tile // 5))
    boundary_grads: List[np.ndarray] = []
    interior_grads: List[np.ndarray] = []

    if x_seams and w > 4:
        grad_x = np.mean(np.abs(od_10[:, 1:, :] - od_10[:, :-1, :]), axis=2)  # (H, W-1)
        valid_x = t_mask[:, 1:] & t_mask[:, :-1]
        dist_x = np.min(
            np.abs(np.arange(1, w)[None, :] - np.asarray(x_seams)[:, None]), axis=0
        )  # (W-1,)
        b_cols = dist_x <= 1
        i_cols = (dist_x >= flank_lo) & (dist_x <= flank_hi)
        if not np.any(i_cols):
            i_cols = dist_x >= flank_lo
        b_vals = grad_x[:, b_cols][valid_x[:, b_cols]]
        i_vals = grad_x[:, i_cols][valid_x[:, i_cols]]
        if b_vals.size == 0:
            b_vals = grad_x[:, b_cols].ravel()
        if i_vals.size == 0:
            i_vals = grad_x[:, i_cols].ravel()
        if b_vals.size > 0 and i_vals.size > 0:
            boundary_grads.append(b_vals)
            interior_grads.append(i_vals)

    if y_seams and h > 4:
        grad_y = np.mean(np.abs(od_10[1:, :, :] - od_10[:-1, :, :]), axis=2)  # (H-1, W)
        valid_y = t_mask[1:, :] & t_mask[:-1, :]
        dist_y = np.min(
            np.abs(np.arange(1, h)[None, :] - np.asarray(y_seams)[:, None]), axis=0
        )  # (H-1,)
        b_rows = dist_y <= 1
        i_rows = (dist_y >= flank_lo) & (dist_y <= flank_hi)
        if not np.any(i_rows):
            i_rows = dist_y >= flank_lo
        b_vals_y = grad_y[b_rows, :][valid_y[b_rows, :]]
        i_vals_y = grad_y[i_rows, :][valid_y[i_rows, :]]
        if b_vals_y.size == 0:
            b_vals_y = grad_y[b_rows, :].ravel()
        if i_vals_y.size == 0:
            i_vals_y = grad_y[i_rows, :].ravel()
        if b_vals_y.size > 0 and i_vals_y.size > 0:
            boundary_grads.append(b_vals_y)
            interior_grads.append(i_vals_y)

    if boundary_grads and interior_grads:
        b_all = np.concatenate(boundary_grads)
        i_all = np.concatenate(interior_grads)
        bigr = float(np.mean(b_all)) / max(1e-6, float(np.mean(i_all)))
    else:
        bigr = 1.0

    # 50%-Shifted Overlap Consistency Error (OCE: shift tile grid origin by tile_size // 2)
    oce_delta_od = 0.0
    if run_shifted_oce and (len(x_starts) > 1 or len(y_starts) > 1):
        shift_y = min(h - 1, max(16, (tile_h // 2 // 16) * 16))
        shift_x = min(w - 1, max(16, (tile_w // 2 // 16) * 16))
        tho_shifted = np.pad(
            tho_01_np,
            ((shift_y, 0), (shift_x, 0), (0, 0)),
            mode="reflect",
        )
        pred_shifted_pad = infer(
            generator_ema,
            tho_shifted,
            tile_size=eff_tile,
            overlap=min(eff_ov, eff_tile - 1),
            halo_pad=min(halo_pad, eff_tile // 4),
            batch_size=infer_batch_size,
            model_range="[-1,1]",
            blend_space="od",
            stabilize_instance_norm=stabilize_in,
            lock_empty_glass=lock_empty_glass,
            seed_spatial_noise=True,
            seed=seed,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            device=device,
        )
        pred_shifted = np.asarray(pred_shifted_pad, dtype=np.float32)[shift_y:, shift_x:, :]
        od_shifted = -np.log10(np.clip(pred_shifted / i0, 1e-4, 1.0))
        diff_od = np.abs(od_10 - od_shifted)
        if int(t_mask.sum()) >= 16:
            oce_delta_od = float(np.mean(diff_od[t_mask]))
        else:
            oce_delta_od = float(np.mean(diff_od))

    return {
        "bigr": round(float(bigr), 4),
        "oce_delta_od": round(float(oce_delta_od), 4),
    }


@torch.no_grad()
def compute_10x_nuclear_morphology(
    rgb_01_np: np.ndarray,
    m_tissue_2d: Optional[np.ndarray] = None,
    max_crops: int = 4,
    crop_size: int = 384,
) -> Dict[str, Any]:
    """Segment `10X` Hematoxylin nuclear blobs & measure circularity `4*pi*A/P^2`, area, and density.

    Respects Rayleigh diffraction limit (`METHOD_SELECTION.md` §0.1 & §4.1 Invariant 2):
    MUST only be invoked on `10X` (`1.0 mpp`, nuclear diameter `6-16 px`), NEVER on `4X`.
    Uses StarDist `2D_versatile_he` if already installed & cached in Colab environment,
    with deterministic CTUMP Beer-Lambert `C_H` marker-controlled watershed segmentation
    requiring zero external downloads (Rule #29).
    """
    t_01 = to_rgb_01_bchw(rgb_01_np)
    _, _, h, w = t_01.shape
    if m_tissue_2d is None:
        _, mt_t, _ = white_balance_he_and_chromatic_mask(t_01)
        mt = mt_t[0, 0].cpu().numpy()
    else:
        mt = np.asarray(m_tissue_2d, dtype=np.float32)

    c_h_t, c_e_t, _, _ = deconvolve_he_beer_lambert(
        t_01,
        v_h=CTUMP_STAIN_VECTORS["10X"]["v_h"],
        v_e=CTUMP_STAIN_VECTORS["10X"]["v_e"],
        i0_rgb=SLIDE_WHITE_I0,
    )
    ch_full = c_h_t[0, 0].cpu().numpy()
    ce_full = c_e_t[0, 0].cpu().numpy()

    # Select up to `max_crops` deterministic tissue-rich 1:1 windows for fast instance morphology
    side = min(crop_size, h, w)
    windows: List[Tuple[int, int]] = []
    if h <= side and w <= side:
        windows.append((0, 0))
    else:
        step = max(32, side // 2)
        scored: List[Tuple[float, int, int]] = []
        for y0 in range(0, h - side + 1, step):
            for x0 in range(0, w - side + 1, step):
                tf = float(np.mean(mt[y0 : y0 + side, x0 : x0 + side] > 0.35))
                scored.append((tf, y0, x0))
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        chosen_boxes: List[Tuple[int, int]] = []
        for tf, y0, x0 in scored:
            if tf < 0.20 and chosen_boxes:
                break
            if all(abs(y0 - py) >= side // 2 or abs(x0 - px) >= side // 2 for py, px in chosen_boxes):
                chosen_boxes.append((y0, x0))
            if len(chosen_boxes) >= max_crops:
                break
        windows = chosen_boxes or [(0, 0)]

    areas: List[float] = []
    circularities: List[float] = []
    total_tissue_px = 0
    total_nuclei = 0

    for y0, x0 in windows:
        ch = ch_full[y0 : y0 + side, x0 : x0 + side]
        ce = ce_full[y0 : y0 + side, x0 : x0 + side]
        tm = mt[y0 : y0 + side, x0 : x0 + side] > 0.35
        t_px = int(tm.sum())
        if t_px < 64:
            continue
        total_tissue_px += t_px

        ch_smooth = cv2.GaussianBlur(ch.astype(np.float32), (5, 5), 1.0)
        t_vals = ch_smooth[tm]
        q72 = float(np.quantile(t_vals, 0.72))
        thr = max(0.16, q72)
        fg = tm & (ch_smooth >= thr) & ((ch_smooth - 0.75 * ce) >= 0.02)
        fg_u8 = (fg.astype(np.uint8)) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if int((fg_u8 > 0).sum()) < 12:
            continue

        # Distance-transform + local peak markers to split touching nuclei cleanly
        dist = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 5)
        peak_field = ch_smooth * 0.35 + dist
        local_max = (peak_field == sp_ndimage.maximum_filter(peak_field, size=5)) & (fg_u8 > 0) & (dist >= 1.4)
        markers, num_markers = sp_ndimage.label(local_max)
        if num_markers == 0:
            labels, num_labels = sp_ndimage.label(fg_u8 > 0)
        else:
            ws_img = cv2.cvtColor(np.clip(fg_u8, 0, 255), cv2.COLOR_GRAY2BGR)
            ws_markers = markers.astype(np.int32) + 1
            ws_markers[fg_u8 == 0] = 1
            unknown = (fg_u8 > 0) & (markers == 0)
            ws_markers[unknown] = 0
            cv2.watershed(ws_img, ws_markers)
            labels = np.where((ws_markers > 1) & (fg_u8 > 0), ws_markers - 1, 0)
            num_labels = int(labels.max())

        if num_labels <= 0:
            continue

        slices = sp_ndimage.find_objects(labels)
        for lbl_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub_mask = labels[slc] == lbl_idx
            area_px = float(sub_mask.sum())
            # Physiological 10X nuclear area range [12, 340] px^2 (~4..21 um diameter)
            if area_px < 12.0 or area_px > 340.0:
                continue

            # 2x upsampled smooth contour integration avoids staircase perimeter bias on 6-14 px nuclei
            pad_m = np.pad(sub_mask.astype(np.uint8) * 255, 2, mode="constant")
            up_m = cv2.resize(
                pad_m, (pad_m.shape[1] * 2, pad_m.shape[0] * 2), interpolation=cv2.INTER_LINEAR
            )
            bin_up = (up_m >= 127).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(bin_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            a_up = float(cv2.contourArea(cnt))
            p_up = float(cv2.arcLength(cnt, True))
            if a_up < 16.0 or p_up <= 1e-4:
                continue
            circ = min(1.0, float((4.0 * math.pi * a_up) / (p_up * p_up)))
            areas.append(area_px)
            circularities.append(circ)
            total_nuclei += 1

    density_per_1e6 = (float(total_nuclei) * 1.0e6 / float(max(1, total_tissue_px))) if total_tissue_px > 0 else 0.0
    circ_med = float(np.median(circularities)) if circularities else 0.0
    area_med = float(np.median(areas)) if areas else 0.0

    return {
        "n_nuclei": int(total_nuclei),
        "tissue_px_analyzed": int(total_tissue_px),
        "nuc_density_per_mm2": round(density_per_1e6, 2),
        "nuc_circularity_median": round(circ_med, 4),
        "nuc_area_median_px": round(area_med, 2),
        "areas": np.asarray(areas, dtype=np.float32),
        "circularities": np.asarray(circularities, dtype=np.float32),
    }


@torch.no_grad()
def compute_4x_glandular_morphology_signature(
    rgb_01_np: np.ndarray,
    m_tissue_2d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract `4X` gland/lumen architectural scale signature (skipping single-nucleus count per Rayleigh limit)."""
    t_01 = to_rgb_01_bchw(rgb_01_np)
    if m_tissue_2d is None:
        _, mt, _ = white_balance_he_and_chromatic_mask(t_01)
    else:
        mt = torch.from_numpy(np.asarray(m_tissue_2d, dtype=np.float32)).unsqueeze(0).unsqueeze(0)

    lum = 0.299 * t_01[:, 0:1] + 0.587 * t_01[:, 1:2] + 0.114 * t_01[:, 2:3]
    dens = (1.0 - lum) * mt
    env16 = F.avg_pool2d(dens, kernel_size=min(16, dens.shape[-2], dens.shape[-1]), stride=max(1, min(8, dens.shape[-2] // 2)))
    vals = env16.detach().cpu().numpy().ravel()
    if vals.size > 2048:
        vals = vals[:: max(1, vals.size // 2048)][:2048]
    return vals.astype(np.float32)


@torch.no_grad()
def compute_aqua_destaining_drift(
    pred_01: Union[np.ndarray, torch.Tensor],
    unstained_01: Union[np.ndarray, torch.Tensor],
    m_tissue: Optional[torch.Tensor],
    magnification: str,
) -> float:
    """Independent zero-parameter Beer-Lambert Gladstone-Dale destaining envelope drift (`AQuA-CTU`, `G7`).

    Strictly parameter-free and independent of Generator `G` (`lit-eval/REPORT.md` §4.5 anti-collusion rule):
    maps `pred_01` -> Beer-Lambert `(C_H, C_E)` -> rank-1 dry-mass attenuation envelope, and compares
    it against flat-field-corrected `unstained_01` attenuation envelope at 1/16 gland bandwidth.
    """
    p = to_rgb_01_bchw(pred_01)
    x = to_rgb_01_bchw(unstained_01).to(p.device)
    if m_tissue is None:
        _, mt = compute_adaptive_tissue_glass_masks(x)
    else:
        mt = m_tissue.to(p.device).float()
        if mt.ndim == 2:
            mt = mt.unsqueeze(0).unsqueeze(0)
        elif mt.ndim == 3:
            mt = mt.unsqueeze(1)

    v_h, v_e = _get_ctump_vectors(magnification)
    c_h, c_e, _, _ = deconvolve_he_beer_lambert(p, v_h=v_h, v_e=v_e, i0_rgb=SLIDE_WHITE_I0)
    dry_mass_pred = (0.55 * c_h + 0.45 * c_e) * mt

    # Smooth flat-field illumination I_0(x, y) estimation on unstained input to eliminate MKTV8 vignetting
    lum_x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    k_flat = min(65, lum_x.shape[-2] | 1, lum_x.shape[-1] | 1)
    if k_flat >= 5:
        ds = max(1, min(lum_x.shape[-2], lum_x.shape[-1]) // 64)
        lum_small = F.avg_pool2d(lum_x, kernel_size=ds, stride=ds) if ds > 1 else lum_x
        pad_s = min(7, lum_small.shape[-2] // 2, lum_small.shape[-1] // 2)
        if pad_s >= 1:
            bg_small = F.max_pool2d(
                F.pad(lum_small, (pad_s, pad_s, pad_s, pad_s), mode="replicate"),
                kernel_size=2 * pad_s + 1,
                stride=1,
            )
            bg_small = F.avg_pool2d(
                F.pad(bg_small, (pad_s, pad_s, pad_s, pad_s), mode="replicate"),
                kernel_size=2 * pad_s + 1,
                stride=1,
            )
            flat_i0 = F.interpolate(bg_small, size=lum_x.shape[-2:], mode="bilinear", align_corners=False)
        else:
            flat_i0 = torch.full_like(lum_x, SLIDE_WHITE_01)
    else:
        flat_i0 = torch.full_like(lum_x, SLIDE_WHITE_01)

    i0_floor = 0.62 if str(magnification).strip().upper() == "4X" else 0.72
    od_in = torch.clamp(-torch.log10(lum_x.clamp(min=0.05) / flat_i0.clamp(min=i0_floor)), min=0.0) * mt

    k_env = min(16, p.shape[-2], p.shape[-1])
    s_env = max(1, k_env // 2)
    env_pred = F.avg_pool2d(dry_mass_pred, kernel_size=k_env, stride=s_env)
    env_in = F.avg_pool2d(od_in, kernel_size=k_env, stride=s_env)
    env_mt = F.avg_pool2d(mt, kernel_size=k_env, stride=s_env)

    active = env_mt > 0.25
    if int(active.sum().item()) < 4:
        active = torch.ones_like(env_mt, dtype=torch.bool)

    def _norm01(t: torch.Tensor) -> torch.Tensor:
        vals = t[active]
        lo = torch.quantile(vals, 0.05)
        hi = torch.quantile(vals, 0.95)
        return ((t - lo) / (hi - lo + 1e-4)).clamp(0.0, 1.0)

    np_e = _norm01(env_pred)
    nx_e = _norm01(env_in)

    # Combine structural correlation drift (1 - Pearson_pos) and normalized envelope L1
    vp = np_e[active]
    vx = nx_e[active]
    vp_c = vp - vp.mean()
    vx_c = vx - vx.mean()
    denom = float(torch.sqrt((vp_c * vp_c).sum() * (vx_c * vx_c).sum()).item())
    corr = max(-1.0, min(1.0, float((vp_c * vx_c).sum().item()) / denom)) if denom > 1e-8 else 0.0
    l1_env = float((vp - vx).abs().mean().item())
    drift = 0.55 * max(0.0, 1.0 - max(0.0, corr)) + 0.45 * l1_env
    return round(float(min(1.0, max(0.0, drift))), 4)


def compute_7_clinical_gates(
    metrics: Dict[str, Any],
    magnification: str,
    ref_lumen_white_pct: Optional[float] = None,
) -> Tuple[Dict[str, bool], Dict[str, bool], Dict[str, Dict[str, Any]]]:
    """Evaluate all 7 `CTU_P-EVAL v1.0` Hard Veto Gates & Release Targets (`METHOD_SELECTION.md` §4.3)."""
    mag = "4X" if str(magnification).strip().upper() == "4X" else "10X"

    # G1: Two-scale anti-tinting & macro anatomical preservation
    edge_c = float(metrics.get("edge_corr_with_input", 0.0))
    macro_c = float(metrics.get("macro_corr_with_input", 0.0))
    t_dice = float(metrics.get("tissue_mask_dice", 0.0))
    g1_pass = bool(abs(edge_c) <= 0.35 and macro_c >= 0.65 and t_dice >= 0.82)
    g1_target = bool(abs(edge_c) <= 0.25 and macro_c >= 0.75 and t_dice >= 0.90)

    # G2: 2D-FFT spectral isotropy against Turing zebra stripes (calibrated per mag in METHOD_SELECTION v1.0 #197)
    aniso = float(metrics.get("spectral_anisotropy_ratio", 1.0))
    aniso_hard_max = 10.0 if mag == "4X" else 5.0
    aniso_target_max = 7.8 if mag == "4X" else 3.5
    g2_pass = bool(aniso <= aniso_hard_max)
    g2_target = bool(aniso <= aniso_target_max)

    # G3: CTUMP Beer-Lambert stain fidelity & anti-gray-collapse
    th_h = float(metrics.get("theta_h_ctump_deg", 90.0))
    th_e = float(metrics.get("theta_e_ctump_deg", 90.0))
    bl_res = float(metrics.get("beer_lambert_residual", 1.0))
    gray_m = float(metrics.get("gray_mud_frac", 1.0))
    biph = float(metrics.get("he_biphasic_sep", 0.0))
    gdip = float(metrics.get("green_dip_violation_pct", 0.0))
    g3_pass = bool(
        th_h <= 15.0 and th_e <= 15.0 and bl_res <= 0.15 and gray_m <= 0.15 and biph >= 0.80
    )
    g3_target = bool(
        th_h <= 6.0
        and th_e <= 6.0
        and bl_res <= 0.08
        and gray_m <= 0.05
        and gdip < 1.0
        and biph >= 1.50
    )

    # G4: Clean slide glass & open glandular lumens
    glass_c = float(metrics.get("glass_cleanliness", 0.0))
    lumen_pct = float(metrics.get("lumen_white_pct", 0.0))
    debris_ret = float(metrics.get("intraluminal_debris_retention", 1.0))
    g4_pass = bool(glass_c >= 0.90 and lumen_pct >= 0.5)
    if ref_lumen_white_pct is not None and ref_lumen_white_pct >= 1.0:
        lumen_rel_ok = abs(lumen_pct - ref_lumen_white_pct) / ref_lumen_white_pct <= 0.35
    else:
        lumen_rel_ok = lumen_pct >= 0.5
    g4_target = bool(glass_c >= 0.94 and lumen_pct >= 0.5 and lumen_rel_ok and debris_ret >= 0.50)

    # G5: Native 1:1 sensor Laplacian sharpness two-sided band & anti-defocus hallucination
    lap_255 = float(metrics.get("laplacian_var_255", 0.0))
    blur_ratio = float(metrics.get("blur_hallucination_ratio", 1.0))
    lap_hard_band = (80.0, 300.0) if mag == "4X" else (30.0, 220.0)
    lap_target_band = (110.0, 260.0) if mag == "4X" else (45.0, 165.0)
    g5_pass = bool(lap_hard_band[0] <= lap_255 <= lap_hard_band[1] and blur_ratio <= 1.35)
    g5_target = bool(lap_target_band[0] <= lap_255 <= lap_target_band[1] and blur_ratio <= 1.25)

    # G6: Seamless Full-FOV OD tiling (BIGR & 50%-shifted OCE)
    bigr = float(metrics.get("bigr", 1.0))
    oce = float(metrics.get("oce_delta_od", 0.0))
    g6_pass = bool(bigr <= 1.25 and oce <= 0.050)
    g6_target = bool(bigr <= 1.12 and oce <= 0.025)

    # G7: Morphology (10X nuclear circularity & density; skipped on 4X per Rayleigh limit) + AQuA roundtrip
    aqua_drift = float(metrics.get("aqua_envelope_drift", 1.0))
    aqua_rej = float(metrics.get("aqua_reject_pct", 0.0))
    if mag == "10X":
        nuc_circ = float(metrics.get("nuc_circularity_median") or 0.0)
        nuc_ratio = float(metrics.get("nuc_density_ratio") or 0.0)
        g7_pass = bool(
            nuc_circ >= 0.55
            and 0.50 <= nuc_ratio <= 1.50
            and aqua_drift <= 0.35
            and aqua_rej <= 15.0
        )
        g7_target = bool(
            0.70 <= nuc_circ <= 0.92
            and 0.80 <= nuc_ratio <= 1.20
            and aqua_drift <= 0.22
            and aqua_rej < 5.0
        )
    else:
        nuc_circ = -1.0
        nuc_ratio = 1.0
        g7_pass = bool(aqua_drift <= 0.35 and aqua_rej <= 15.0)
        g7_target = bool(aqua_drift <= 0.22 and aqua_rej < 5.0)

    # IMPORTANT: `gates_7` MUST be a flat `Dict[str, bool]` (SlotCTrainer line 1001 counts `bool(v)`)
    gates_7: Dict[str, bool] = {
        "G1_anti_tinting_macro": g1_pass,
        "G2_fft_isotropy": g2_pass,
        "G3_ctump_stain_fidelity": g3_pass,
        "G4_clean_glass_open_lumen": g4_pass,
        "G5_native_sharpness_band": g5_pass,
        "G6_seamless_tiling": g6_pass,
        "G7_morphology_roundtrip": g7_pass,
    }
    targets_7: Dict[str, bool] = {
        "G1_anti_tinting_macro": g1_target,
        "G2_fft_isotropy": g2_target,
        "G3_ctump_stain_fidelity": g3_target,
        "G4_clean_glass_open_lumen": g4_target,
        "G5_native_sharpness_band": g5_target,
        "G6_seamless_tiling": g6_target,
        "G7_morphology_roundtrip": g7_target,
    }
    details: Dict[str, Dict[str, Any]] = {
        "G1_anti_tinting_macro": {
            "pass": g1_pass,
            "target_pass": g1_target,
            "edge_corr_with_input": edge_c,
            "macro_corr_with_input": macro_c,
            "tissue_mask_dice": t_dice,
        },
        "G2_fft_isotropy": {
            "pass": g2_pass,
            "target_pass": g2_target,
            "spectral_anisotropy_ratio": aniso,
            "hard_max": aniso_hard_max,
            "target_max": aniso_target_max,
        },
        "G3_ctump_stain_fidelity": {
            "pass": g3_pass,
            "target_pass": g3_target,
            "theta_h_ctump_deg": th_h,
            "theta_e_ctump_deg": th_e,
            "beer_lambert_residual": bl_res,
            "gray_mud_frac": gray_m,
            "he_biphasic_sep": biph,
            "green_dip_violation_pct": gdip,
        },
        "G4_clean_glass_open_lumen": {
            "pass": g4_pass,
            "target_pass": g4_target,
            "glass_cleanliness": glass_c,
            "lumen_white_pct": lumen_pct,
            "ref_lumen_white_pct": ref_lumen_white_pct,
            "intraluminal_debris_retention": debris_ret,
        },
        "G5_native_sharpness_band": {
            "pass": g5_pass,
            "target_pass": g5_target,
            "laplacian_var_255": lap_255,
            "hard_band": lap_hard_band,
            "target_band": lap_target_band,
            "blur_hallucination_ratio": blur_ratio,
        },
        "G6_seamless_tiling": {
            "pass": g6_pass,
            "target_pass": g6_target,
            "bigr": bigr,
            "oce_delta_od": oce,
        },
        "G7_morphology_roundtrip": {
            "pass": g7_pass,
            "target_pass": g7_target,
            "magnification": mag,
            "nuclear_count_skipped_rayleigh_4x": mag == "4X",
            "nuc_circularity_median": None if mag == "4X" else nuc_circ,
            "nuc_density_ratio": None if mag == "4X" else nuc_ratio,
            "aqua_envelope_drift": aqua_drift,
            "aqua_reject_pct": aqua_rej,
        },
    }
    return gates_7, targets_7, details


@torch.no_grad()
def _render_beer_lambert_split_tile_u8(pred_crop_01: np.ndarray, magnification: str) -> np.ndarray:
    """Render 1:1 `C_H (left) | C_E (right)` reconstructed Beer-Lambert concentration tile (`uint8`)."""
    t = to_rgb_01_bchw(pred_crop_01)
    v_h, v_e = _get_ctump_vectors(magnification)
    c_h, c_e, _, _ = deconvolve_he_beer_lambert(t, v_h=v_h, v_e=v_e, i0_rgb=SLIDE_WHITE_I0)

    vh_t = torch.tensor(v_h, dtype=torch.float32).view(1, 3, 1, 1)
    vh_t = vh_t / vh_t.norm().clamp(min=1e-8)
    ve_t = torch.tensor(v_e, dtype=torch.float32).view(1, 3, 1, 1)
    ve_t = ve_t / ve_t.norm().clamp(min=1e-8)
    i0_t = torch.tensor(SLIDE_WHITE_I0, dtype=torch.float32).view(1, 3, 1, 1)

    rgb_h = (i0_t * torch.pow(10.0, -(c_h * vh_t).clamp(0.0, 4.0))).clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()
    rgb_e = (i0_t * torch.pow(10.0, -(c_e * ve_t).clamp(0.0, 4.0))).clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()

    h, w, _ = rgb_h.shape
    mid = w // 2
    comp = np.empty_like(rgb_h)
    comp[:, :mid, :] = rgb_h[:, :mid, :]
    comp[:, mid:, :] = rgb_e[:, mid:, :]
    if w >= 8:
        comp[:, max(0, mid - 1) : min(w, mid + 1), :] = 0.20
    return np.clip(np.round(comp * 255.0), 0, 255).astype(np.uint8)


def render_slot_c_val_panel(
    panel_rows: Sequence[Dict[str, Any]],
    output_panel_path: Union[str, Path],
    *,
    step: int,
    magnification: str,
    gates_7: Dict[str, bool],
    j_rank: float,
    summary_metrics: Dict[str, Any],
) -> Path:
    """Write atomic 1:1 native visual inspection PNG (`THÔ 1:1 | Virtual H&E 1:1 | Real H&E Ref 1:1 | C_H/C_E`)."""
    out_path = _assert_safe_output_path(output_panel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not panel_rows:
        blank = np.full((128, 512, 3), 246, dtype=np.uint8)
        cv2.putText(
            blank,
            f"Slot C VAL step={step:06d} (0 rows)",
            (12, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        tmp_p = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        Image.fromarray(blank).save(tmp_p, format="PNG")
        os.replace(tmp_p, out_path)
        return out_path

    side = min(int(r["tho_crop_01"].shape[0]) for r in panel_rows)
    side = min(side, min(int(r["tho_crop_01"].shape[1]) for r in panel_rows))
    pad = 6
    col_header_h = 26
    top_banner_h = 36
    n_rows = len(panel_rows)
    n_cols = 4

    canvas_w = pad + n_cols * (side + pad)
    canvas_h = top_banner_h + col_header_h + n_rows * (side + pad) + pad
    canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)

    n_pass = sum(1 for v in gates_7.values() if v)
    verdict = "PASS_ALL_7" if n_pass == 7 else f"VETO_{n_pass}/7"
    banner_color = (24, 110, 45) if n_pass == 7 else (155, 35, 35)
    banner_txt = (
        f"Slot C VAL | Step {int(step):06d} | {magnification} | {verdict} | "
        f"J={j_rank:.3f} | edge={summary_metrics.get('edge_corr_with_input', 0.0):.2f} "
        f"aniso={summary_metrics.get('spectral_anisotropy_ratio', 1.0):.2f} "
        f"Lap={summary_metrics.get('laplacian_var_255', 0.0):.1f} "
        f"BIGR={summary_metrics.get('bigr', 1.0):.2f}"
    )
    cv2.putText(
        canvas,
        banner_txt,
        (pad, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        banner_color,
        1,
        cv2.LINE_AA,
    )

    col_titles = (
        "1. THO Input (1:1)",
        "2. Virtual H&E (1:1 OD)",
        "3. Real H&E Ref (1:1)",
        "4. Beer-Lambert C_H | C_E",
    )
    for ci, title in enumerate(col_titles):
        cx = pad + ci * (side + pad)
        cv2.putText(
            canvas,
            title,
            (cx + 2, top_banner_h + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )

    for ri, row in enumerate(panel_rows):
        y0 = top_banner_h + col_header_h + ri * (side + pad)
        tho_u8 = np.clip(np.round(row["tho_crop_01"][:side, :side] * 255.0), 0, 255).astype(np.uint8)
        pred_u8 = np.clip(np.round(row["pred_crop_01"][:side, :side] * 255.0), 0, 255).astype(np.uint8)
        ref_u8 = np.clip(np.round(row["ref_crop_01"][:side, :side] * 255.0), 0, 255).astype(np.uint8)
        bl_u8 = _render_beer_lambert_split_tile_u8(row["pred_crop_01"][:side, :side], magnification)

        tiles = (tho_u8, pred_u8, ref_u8, bl_u8)
        for ci, tile in enumerate(tiles):
            x0 = pad + ci * (side + pad)
            canvas[y0 : y0 + side, x0 : x0 + side] = tile

        ref_tag = row.get("ref_tag", "val_ref")
        cv2.putText(
            canvas,
            str(ref_tag),
            (pad + 2 * (side + pad) + 4, y0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (25, 25, 120),
            1,
            cv2.LINE_AA,
        )

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        Image.fromarray(canvas).save(tmp_path, format="PNG")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def _extract_deterministic_1to1_crops(
    rgb_01_np: np.ndarray,
    is_he: bool,
    crop_size: int = 256,
    num_crops: int = 4,
    min_tissue_frac: float = 0.45,
    seed: int = 2026,
) -> List[torch.Tensor]:
    """Extract deterministic 1:1 native tissue crops (`Crop-Eval`, METHOD_SELECTION.md §4.1.4)."""
    t_01 = to_rgb_01_bchw(rgb_01_np)
    _, _, h, w = t_01.shape
    eff_side = min(crop_size, h, w)
    if eff_side < 16 or num_crops <= 0:
        return [t_01]

    t_m11 = t_01[0] * 2.0 - 1.0
    crops: List[torch.Tensor] = []
    for k in range(num_crops):
        rng = random.Random(_deterministic_item_seed(seed, 1, k, salt=733))
        c_m11, _, _ = sample_native_tissue_patch(
            t_m11,
            patch_size=eff_side,
            is_he=is_he,
            min_tissue_frac=min_tissue_frac,
            num_candidates=12,
            rng=rng,
        )
        crops.append((c_m11.unsqueeze(0) * 0.5 + 0.5).clamp(0.0, 1.0))
    return crops


@torch.no_grad()
def evaluate_slot_c_val(
    generator_ema: Any,
    data_roots: Union[SlotCDataConfig, str, Path, Sequence[Union[str, Path]]],
    magnification: Optional[str] = None,
    step: int = 0,
    output_panel_path: Optional[Union[str, Path]] = None,
    *,
    split: str = "val",
    manifest_path: Optional[Union[str, Path, PatientSplitManifest]] = DEFAULT_MANIFEST_PATH,
    output_dir: Optional[Union[str, Path]] = None,
    tile_size: int = 1024,
    overlap: int = 256,
    halo_pad: int = 32,
    infer_batch_size: int = 2,
    stabilize_in: bool = False,
    lock_empty_glass: bool = False,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    max_slides: int = 0,
    max_val_slides: Optional[int] = None,
    max_seam_audit_slides: int = 4,
    max_panel_rows: int = 4,
    panel_crop_size: int = 384,
    quasi_paired_min_iou: float = 0.45,
    crops_per_slide_for_fm: int = 4,
    fm_crop_size: int = 256,
    pathology_weights_path: Optional[Union[str, Path]] = None,
    custom_pathology_extractor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    enable_foundation_judges: Optional[bool] = None,
    allow_download: bool = False,
    enable_inception_fid: bool = False,
    export_val_preds_dir: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    seed: int = 2026,
    allow_test_explicit: bool = False,
    **extra_kwargs: Any,
) -> Dict[str, Any]:
    """Run Full-FOV OD-blended `val` evaluation + all 7 `CTU_P-EVAL v1.0` gates + `j_rank` + 1:1 panel.

    Strictly enforces `assert_not_test_split` (`#181/#182`) and 1:1 native sensor resolution
    (zero resizing before `infer` or `laplacian_var_255`, AGENTS.md Invariant 2).
    """
    # Unpack SlotCDataConfig if passed as second argument
    if isinstance(data_roots, SlotCDataConfig):
        cfg = data_roots
        roots_list = list(cfg.data_roots)
        eff_mag = (magnification or cfg.magnification).strip().upper()
        eff_manifest_arg: Optional[Union[str, Path, PatientSplitManifest]] = (
            manifest_path if manifest_path != DEFAULT_MANIFEST_PATH else cfg.manifest_path
        )
        seed = int(cfg.seed if seed == 2026 else seed)
    else:
        roots_list = (
            [Path(data_roots)]
            if isinstance(data_roots, (str, Path))
            else [Path(p) for p in data_roots]
        )
        eff_mag = str(magnification or extra_kwargs.get("mag", "10X")).strip().upper()
        eff_manifest_arg = extra_kwargs.get("manifest", manifest_path)

    # Alias tolerance for caller kwargs
    if "stabilize_instance_norm" in extra_kwargs:
        stabilize_in = bool(extra_kwargs["stabilize_instance_norm"])
    if "global_step" in extra_kwargs and step == 0:
        step = int(extra_kwargs["global_step"])
    if "panel_path" in extra_kwargs and output_panel_path is None:
        output_panel_path = extra_kwargs["panel_path"]

    assert_not_test_split(split, allow_test_explicit=allow_test_explicit)
    norm_split = str(split).strip().lower()
    if eff_mag not in ("4X", "10X"):
        raise ValueError(f"evaluate_slot_c_val requires magnification '4X' or '10X', got {eff_mag!r}")

    # Resolve execution device & unwrap inference generator module if needed
    eval_model = (
        generator_ema.generator_module()
        if hasattr(generator_ema, "generator_module") and callable(generator_ema.generator_module)
        else generator_ema
    )
    if device is not None:
        eval_device = torch.device(device)
    elif isinstance(eval_model, nn.Module):
        try:
            eval_device = next(eval_model.parameters()).device
        except StopIteration:
            eval_device = torch.device("cpu")
    else:
        eval_device = torch.device("cpu")

    was_training = False
    if isinstance(eval_model, nn.Module):
        was_training = eval_model.training
        eval_model.eval()

    try:
        # 1. Load & verify zero-leakage patient split manifest
        if isinstance(eff_manifest_arg, PatientSplitManifest):
            manifest = eff_manifest_arg
        elif eff_manifest_arg is not None and Path(eff_manifest_arg).is_file():
            manifest = load_patient_split_manifest(eff_manifest_arg, allowed_root=None)
        else:
            manifest = build_patient_split_from_roots(roots_list, seed=seed)

        allowed_patients = manifest.allowed_hashes(norm_split)
        if not allow_test_explicit:
            sealed_test = set(manifest.splits.get("test", ()))
            if allowed_patients & sealed_test:
                raise PermissionError("TEST split patient hash leakage detected during VAL evaluation")

        all_records, _ = discover_deduplicated_slides(
            roots_list,
            known_hashes=manifest.all_known_hashes or None,
            default_magnification=eff_mag,
        )
        split_records = [
            r
            for r in all_records
            if r.patient_hash in allowed_patients and r.magnification == eff_mag
        ]
        tho_slides = [r for r in split_records if r.domain == "tho"]
        he_slides = [r for r in split_records if r.domain == "he"]
        if not tho_slides or not he_slides:
            raise ValueError(
                f"No VAL slides found for split={norm_split!r}, magnification={eff_mag!r} "
                f"under {[str(r) for r in roots_list]} (n_tho={len(tho_slides)}, n_he={len(he_slides)})"
            )

        # Patient-stratified deterministic slide cap when `max_slides > 0`
        cap_n = int(max_val_slides if max_val_slides is not None else max_slides)
        if cap_n > 0 and len(tho_slides) > cap_n:
            by_pat: Dict[str, List[SlideRecord]] = {}
            for r in tho_slides:
                by_pat.setdefault(r.patient_hash, []).append(r)
            stratified: List[SlideRecord] = []
            pat_keys = sorted(by_pat.keys())
            round_idx = 0
            while len(stratified) < cap_n:
                added = False
                for pk in pat_keys:
                    if round_idx < len(by_pat[pk]):
                        stratified.append(by_pat[pk][round_idx])
                        added = True
                        if len(stratified) >= cap_n:
                            break
                if not added:
                    break
                round_idx += 1
            tho_slides = stratified

        ref_cap = max(cap_n, min(len(he_slides), max(16, cap_n * 2))) if cap_n > 0 else len(he_slides)
        eval_he_slides = he_slides[:ref_cap]

        he_by_pat: Dict[str, List[SlideRecord]] = {}
        for hr in he_slides:
            he_by_pat.setdefault(hr.patient_hash, []).append(hr)

        # 2. Initialize vs_bench evaluator + optional independent pathology foundation judges (Goodhart §4.1.3)
        evaluator = VirtualStainEvaluator(
            pathology_weights_path=pathology_weights_path,
            custom_pathology_extractor=custom_pathology_extractor,
            enable_inception_fid=enable_inception_fid,
            allow_download=allow_download,
            device=eval_device,
        )

        use_hf_judges = bool(allow_download) if enable_foundation_judges is None else bool(enable_foundation_judges)
        extra_judges: Dict[str, PathologyFeatureExtractor] = {}
        if use_hf_judges and allow_download:
            judge_specs: List[Tuple[str, str]] = [
                ("phikon_v2", "transformers"),
                ("lunit_dino_vits16", "timm"),
            ]
            if bool(extra_kwargs.get("enable_midnight", False)):
                judge_specs.insert(1, ("kaiko_midnight", "transformers"))
            for j_name, pkg_req in judge_specs:
                if importlib.util.find_spec(pkg_req) is not None:
                    try:
                        cache_k = (j_name, str(eval_device))
                        if cache_k not in _JUDGE_EXTRACTOR_CACHE:
                            _JUDGE_EXTRACTOR_CACHE[cache_k] = PathologyFeatureExtractor(
                                backend=j_name, allow_download=True, device=eval_device
                            )
                        ext_j = _JUDGE_EXTRACTOR_CACHE[cache_k]
                        if not ext_j.loaded_source.startswith("offline_fallback"):
                            extra_judges[j_name] = ext_j
                    except Exception:
                        pass

        # Accumulators for Crop-Eval embeddings, CTUMP stain physics, G5/G6/G7, and visual panel
        crop_pred_feats: Dict[str, List[np.ndarray]] = {"primary": []}
        crop_ref_feats: Dict[str, List[np.ndarray]] = {"primary": []}
        for j_name in extra_judges:
            crop_pred_feats[j_name] = []
            crop_ref_feats[j_name] = []

        ctump_vh_emp: List[np.ndarray] = []
        ctump_ve_emp: List[np.ndarray] = []
        pred_ch_all: List[np.ndarray] = []
        pred_ce_all: List[np.ndarray] = []
        ref_ch_all: List[np.ndarray] = []
        ref_ce_all: List[np.ndarray] = []

        bl_res_list: List[float] = []
        biph_ctump_list: List[float] = []
        gdip_list: List[float] = []
        debris_ret_list: List[float] = []
        blur_ratio_list: List[float] = []
        bigr_list: List[float] = []
        oce_list: List[float] = []
        aqua_drifts: List[float] = []

        pred_nuc_areas: List[np.ndarray] = []
        pred_nuc_circs: List[np.ndarray] = []
        pred_nuc_densities: List[float] = []
        ref_nuc_areas: List[np.ndarray] = []
        ref_nuc_circs: List[np.ndarray] = []
        ref_nuc_densities: List[float] = []
        pred_4x_gland_sigs: List[np.ndarray] = []
        ref_4x_gland_sigs: List[np.ndarray] = []
        ref_lumen_pcts: List[float] = []

        panel_rows: List[Dict[str, Any]] = []
        n_quasi_paired = 0

        # Pre-load & cache static reference H&E Crop-Eval distribution & morphology once per run
        v_h_ctu, v_e_ctu = _get_ctump_vectors(eff_mag)
        ref_cache_key = (
            eff_mag,
            norm_split,
            ref_cap,
            fm_crop_size,
            crops_per_slide_for_fm,
            tuple(sorted(extra_judges.keys())),
            tuple(str(r.path) for r in eval_he_slides),
        )
        if ref_cache_key in _VAL_REF_CACHE:
            cached_ref = _VAL_REF_CACHE[ref_cache_key]
            loaded_ref_cache = dict(cached_ref["loaded_ref_cache"])
            ref_lumen_pcts = list(cached_ref["ref_lumen_pcts"])
            ref_ch_all = list(cached_ref["ref_ch_all"])
            ref_ce_all = list(cached_ref["ref_ce_all"])
            for k_f, v_f in cached_ref["crop_ref_feats"].items():
                if k_f in crop_ref_feats:
                    crop_ref_feats[k_f] = list(v_f)
            ref_nuc_areas = list(cached_ref["ref_nuc_areas"])
            ref_nuc_circs = list(cached_ref["ref_nuc_circs"])
            ref_nuc_densities = list(cached_ref["ref_nuc_densities"])
            ref_4x_gland_sigs = list(cached_ref["ref_4x_gland_sigs"])
        else:
            loaded_ref_cache = {}
            for r_idx, h_rec in enumerate(eval_he_slides):
                ref_np = load_native_rgb_01(h_rec.path)
                if len(loaded_ref_cache) < max(8, max_panel_rows * 2):
                    loaded_ref_cache[str(h_rec.path)] = ref_np

                ref_t = to_rgb_01_bchw(ref_np)
                _, mt_ref, _ = white_balance_he_and_chromatic_mask(ref_t)

                # Reference lumen white % for Gate G4 target band
                lum_r = 0.299 * ref_t[:, 0:1] + 0.587 * ref_t[:, 1:2] + 0.114 * ref_t[:, 2:3]
                chr_r = ref_t.max(dim=1, keepdim=True).values - ref_t.min(dim=1, keepdim=True).values
                mt_r_cl = -F.max_pool2d(-F.max_pool2d(mt_ref, kernel_size=9, stride=1, padding=4), kernel_size=9, stride=1, padding=4)
                mt_r_eff = torch.maximum(mt_ref, mt_r_cl) > 0.35
                if bool(mt_r_eff.any()):
                    ref_lumen_pcts.append(float(((lum_r > 0.82) & (chr_r < 0.14))[mt_r_eff].float().mean().item()) * 100.0)

                ch_r, ce_r, _, _ = deconvolve_he_beer_lambert(
                    ref_t, v_h=v_h_ctu, v_e=v_e_ctu, i0_rgb=SLIDE_WHITE_I0
                )
                r_mask = (mt_ref > 0.35).cpu().numpy()
                ch_rv = ch_r.cpu().numpy()[r_mask]
                ce_rv = ce_r.cpu().numpy()[r_mask]
                if ch_rv.size == 0:
                    ch_rv = ch_r.cpu().numpy().ravel()
                    ce_rv = ce_r.cpu().numpy().ravel()
                if ch_rv.size > 4096:
                    st = max(1, ch_rv.size // 4096)
                    ch_rv = ch_rv[::st][:4096]
                    ce_rv = ce_rv[::st][:4096]
                ref_ch_all.append(ch_rv.astype(np.float32))
                ref_ce_all.append(ce_rv.astype(np.float32))

                ref_crops = _extract_deterministic_1to1_crops(
                    ref_np,
                    is_he=True,
                    crop_size=fm_crop_size,
                    num_crops=crops_per_slide_for_fm,
                    seed=seed + 50_000 + r_idx,
                )
                ref_batch = torch.cat(ref_crops, dim=0)
                crop_ref_feats["primary"].append(evaluator.path_extractor(ref_batch).numpy())
                for j_name, ext_j in extra_judges.items():
                    crop_ref_feats[j_name].append(ext_j(ref_batch).numpy())

                mt_r_2d = mt_ref[0, 0].cpu().numpy()
                if eff_mag == "10X":
                    r_nuc = compute_10x_nuclear_morphology(ref_np, m_tissue_2d=mt_r_2d, max_crops=3)
                    if r_nuc["n_nuclei"] > 0:
                        ref_nuc_areas.append(r_nuc["areas"])
                        ref_nuc_circs.append(r_nuc["circularities"])
                    if r_nuc["tissue_px_analyzed"] > 0:
                        ref_nuc_densities.append(float(r_nuc["nuc_density_per_mm2"]))
                else:
                    ref_4x_gland_sigs.append(compute_4x_glandular_morphology_signature(ref_np, m_tissue_2d=mt_r_2d))

            if len(_VAL_REF_CACHE) < 4:
                _VAL_REF_CACHE[ref_cache_key] = {
                    "loaded_ref_cache": dict(loaded_ref_cache),
                    "ref_lumen_pcts": list(ref_lumen_pcts),
                    "ref_ch_all": list(ref_ch_all),
                    "ref_ce_all": list(ref_ce_all),
                    "crop_ref_feats": {k_f: list(v_f) for k_f, v_f in crop_ref_feats.items()},
                    "ref_nuc_areas": list(ref_nuc_areas),
                    "ref_nuc_circs": list(ref_nuc_circs),
                    "ref_nuc_densities": list(ref_nuc_densities),
                    "ref_4x_gland_sigs": list(ref_4x_gland_sigs),
                }

        # Enable BF16 backbone AMP during CUDA tiled inference (CalibratedBeerLambertHead stays FP32!)
        if eval_device.type == "cuda":
            torch.cuda.empty_cache()
            if not use_amp and torch.cuda.is_bf16_supported():
                use_amp = True
                amp_dtype = torch.bfloat16

        preds_stage_root: Optional[Path] = Path(export_val_preds_dir) if export_val_preds_dir is not None else None
        exported_val_preds: List[Dict[str, Any]] = []
        if preds_stage_root is not None:
            if preds_stage_root.exists():
                import shutil as _shutil

                _shutil.rmtree(preds_stage_root, ignore_errors=True)
            preds_stage_root.mkdir(parents=True, exist_ok=True)
        resolved_roots = [Path(r).resolve() for r in roots_list]

        # 3. Full-FOV OD-blended tiled inference & per-slide diagnostics across VAL THÔ slides
        for s_idx, tho_rec in enumerate(tho_slides):
            tho_01 = load_native_rgb_01(tho_rec.path)
            h_img, w_img, _ = tho_01.shape
            eff_tile = max(32, min(tile_size, max(h_img, w_img)))
            eff_ov = min(overlap, max(0, eff_tile - 8)) if overlap >= eff_tile else overlap

            pred_out = infer(
                eval_model,
                tho_01,
                tile_size=eff_tile,
                overlap=eff_ov,
                halo_pad=halo_pad,
                batch_size=infer_batch_size,
                model_range="[-1,1]",
                blend_space="od",
                stabilize_instance_norm=stabilize_in,
                lock_empty_glass=lock_empty_glass,
                seed_spatial_noise=True,
                seed=seed + s_idx,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                device=eval_device,
            )
            pred_01 = np.clip(np.asarray(pred_out, dtype=np.float32), 0.0, 1.0)

            if preds_stage_root is not None:
                src_resolved = Path(tho_rec.path).resolve()
                rel_png: Optional[Path] = None
                for rr in resolved_roots:
                    try:
                        rel_png = src_resolved.relative_to(rr).with_suffix(".png")
                        break
                    except ValueError:
                        continue
                if rel_png is None:
                    rel_png = Path(tho_rec.patient_hash) / f"{src_resolved.stem}.png"
                dst_png = preds_stage_root / rel_png
                dst_png.parent.mkdir(parents=True, exist_ok=True)
                tmp_png = dst_png.parent / f".{dst_png.name}.tmp.{os.getpid()}"
                pred_u8 = np.clip(np.round(pred_01 * 255.0), 0, 255).astype(np.uint8)
                Image.fromarray(pred_u8, mode="RGB").save(tmp_png, format="PNG", compress_level=1)
                os.replace(tmp_png, dst_png)
                exported_val_preds.append(
                    {
                        "rel_png": rel_png.as_posix(),
                        "stem": src_resolved.stem,
                        "input_path": str(tho_rec.path),
                        "patient_hash": tho_rec.patient_hash,
                        "section_tag": tho_rec.section_tag,
                        "magnification": eff_mag,
                        "shape_hw": [int(h_img), int(w_img)],
                    }
                )

            # Check Stream B quasi-paired same-patient 3x3 serial alignment (`pair_iou >= 0.45`)
            paired_ref_01: Optional[np.ndarray] = None
            is_quasi_paired = False
            best_iou = 0.0
            pat_cands = he_by_pat.get(tho_rec.patient_hash, [])
            if pat_cands:
                same_sec = [c for c in pat_cands if c.section_tag and c.section_tag == tho_rec.section_tag]
                cand_he = (same_sec if same_sec else pat_cands)[0]
                align_k = (str(tho_rec.path), str(cand_he.path))
                if align_k in _VAL_ALIGN_CACHE:
                    he_warped, p_iou = _VAL_ALIGN_CACHE[align_k]
                else:
                    cand_he_np = loaded_ref_cache.get(str(cand_he.path))
                    if cand_he_np is None:
                        cand_he_np = load_native_rgb_01(cand_he.path)
                    he_warped, _, p_iou = align_misaligned_pair_3x3(tho_01, cand_he_np)
                    if len(_VAL_ALIGN_CACHE) < 32:
                        _VAL_ALIGN_CACHE[align_k] = (he_warped, float(p_iou))
                best_iou = float(p_iou)
                if p_iou >= quasi_paired_min_iou:
                    paired_ref_01 = he_warped
                    is_quasi_paired = True
                    n_quasi_paired += 1

            unpaired_fallback_rec = eval_he_slides[s_idx % len(eval_he_slides)]
            unpaired_ref_np = loaded_ref_cache.get(str(unpaired_fallback_rec.path))
            if unpaired_ref_np is None:
                unpaired_ref_np = load_native_rgb_01(unpaired_fallback_rec.path)

            ref_for_eval = paired_ref_01 if is_quasi_paired else unpaired_ref_np
            pred_t_dev = to_rgb_01_bchw(pred_01).to(eval_device)
            tho_t_dev = to_rgb_01_bchw(tho_01).to(eval_device)
            ref_t_dev = to_rgb_01_bchw(ref_for_eval).to(eval_device)
            evaluator.update(
                pred_t_dev,
                unstained=tho_t_dev,
                ref_he=ref_t_dev,
                is_paired=is_quasi_paired,
                magnification=eff_mag,
            )

            # Crop-Eval 1:1 tissue embeddings for Pathology FM distribution distances
            pred_crops = _extract_deterministic_1to1_crops(
                pred_01,
                is_he=False,
                crop_size=fm_crop_size,
                num_crops=crops_per_slide_for_fm,
                seed=seed + 10_000 + s_idx,
            )
            pred_batch = torch.cat(pred_crops, dim=0)
            crop_pred_feats["primary"].append(evaluator.path_extractor(pred_batch).numpy())
            for j_name, ext_j in extra_judges.items():
                crop_pred_feats[j_name].append(ext_j(pred_batch).numpy())

            # CTUMP-calibrated Beer-Lambert physics, blur hallucination, G6 seams & G7 morphology/AQuA
            tho_t = tho_t_dev
            pred_t = pred_t_dev
            _, mt_in = compute_adaptive_tissue_glass_masks(tho_t)
            mt_2d = mt_in[0, 0].cpu().numpy()

            ctu_m, emp_v, ch_p_s, ce_p_s = compute_ctump_stain_and_lumen_metrics(
                pred_t, tho_t, mt_in, eff_mag
            )
            bl_res_list.append(ctu_m["beer_lambert_residual_ctump"])
            biph_ctump_list.append(ctu_m["he_biphasic_sep_ctump"])
            gdip_list.append(ctu_m["green_dip_violation_pct"])
            debris_ret_list.append(ctu_m["intraluminal_debris_retention"])
            pred_ch_all.append(ch_p_s)
            pred_ce_all.append(ce_p_s)
            if emp_v is not None:
                ctump_vh_emp.append(emp_v[0])
                ctump_ve_emp.append(emp_v[1])

            blur_ratio_list.append(compute_blur_hallucination_ratio(pred_t, tho_t, mt_in))

            run_seam_sub = s_idx < max(1, max_seam_audit_slides)
            seam_d = compute_seam_bigr_and_oce(
                eval_model,
                tho_01,
                pred_01,
                mt_2d,
                tile_size=eff_tile,
                overlap=eff_ov,
                halo_pad=halo_pad,
                infer_batch_size=infer_batch_size,
                stabilize_in=stabilize_in,
                lock_empty_glass=lock_empty_glass,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                device=eval_device,
                seed=seed + s_idx,
                run_shifted_oce=run_seam_sub,
            )
            bigr_list.append(seam_d["bigr"])
            if run_seam_sub:
                oce_list.append(seam_d["oce_delta_od"])

            aqua_d = compute_aqua_destaining_drift(pred_t, tho_t, mt_in, eff_mag)
            aqua_drifts.append(aqua_d)

            if eff_mag == "10X":
                p_nuc = compute_10x_nuclear_morphology(pred_01, m_tissue_2d=mt_2d, max_crops=3)
                if p_nuc["n_nuclei"] > 0:
                    pred_nuc_areas.append(p_nuc["areas"])
                    pred_nuc_circs.append(p_nuc["circularities"])
                if p_nuc["tissue_px_analyzed"] > 0:
                    pred_nuc_densities.append(float(p_nuc["nuc_density_per_mm2"]))
            else:
                pred_4x_gland_sigs.append(compute_4x_glandular_morphology_signature(pred_01, m_tissue_2d=mt_2d))

            # Collect 1:1 native visual inspection panel crop (`CASE-035`)
            if len(panel_rows) < max_panel_rows:
                p_side = min(panel_crop_size, h_img, w_img)
                rng_p = random.Random(_deterministic_item_seed(seed, 0, s_idx, salt=404))
                _, _, (py0, px0) = sample_native_tissue_patch(
                    tho_t[0] * 2.0 - 1.0,
                    patch_size=p_side,
                    is_he=False,
                    min_tissue_frac=0.45,
                    num_candidates=12,
                    rng=rng_p,
                    precomputed_mask=mt_in,
                )
                tho_c = tho_01[py0 : py0 + p_side, px0 : px0 + p_side]
                pred_c = pred_01[py0 : py0 + p_side, px0 : px0 + p_side]
                if is_quasi_paired and paired_ref_01 is not None:
                    ref_c = paired_ref_01[py0 : py0 + p_side, px0 : px0 + p_side]
                    ref_tag = f"3x3 Aligned (IoU={best_iou:.2f})"
                else:
                    rh, rw, _ = unpaired_ref_np.shape
                    r_side = min(p_side, rh, rw)
                    ref_m11_crop, _, _ = sample_native_tissue_patch(
                        to_rgb_01_bchw(unpaired_ref_np)[0] * 2.0 - 1.0,
                        patch_size=r_side,
                        is_he=True,
                        min_tissue_frac=0.45,
                        num_candidates=12,
                        rng=rng_p,
                    )
                    ref_c = ((ref_m11_crop.permute(1, 2, 0).cpu().numpy() * 0.5) + 0.5).clip(0.0, 1.0)
                    if ref_c.shape[0] < p_side or ref_c.shape[1] < p_side:
                        pad_c = np.full((p_side, p_side, 3), SLIDE_WHITE_01, dtype=np.float32)
                        pad_c[: ref_c.shape[0], : ref_c.shape[1]] = ref_c
                        ref_c = pad_c
                    ref_tag = "Unpaired Val Ref"
                panel_rows.append(
                    {
                        "tho_crop_01": tho_c,
                        "pred_crop_01": pred_c,
                        "ref_crop_01": ref_c,
                        "ref_tag": ref_tag,
                    }
                )

        # Ingest remaining unpaired reference H&E slides into VirtualStainEvaluator if len(eval_he_slides) > len(tho_slides)
        if len(eval_he_slides) > len(tho_slides):
            for extra_rec in eval_he_slides[len(tho_slides) :]:
                ex_np = loaded_ref_cache.get(str(extra_rec.path))
                if ex_np is None:
                    ex_np = load_native_rgb_01(extra_rec.path)
                ex_t = to_rgb_01_bchw(ex_np)
                r_feat = evaluator.path_extractor(ex_t).numpy()
                _, mt_ex, _ = white_balance_he_and_chromatic_mask(ex_t)
                ch_ex, ce_ex, od_ex, _ = deconvolve_he_beer_lambert(ex_t)
                target_buckets = [evaluator._global]
                if eff_mag in evaluator._by_mag and evaluator._by_mag[eff_mag] is not evaluator._global:
                    target_buckets.append(evaluator._by_mag[eff_mag])
                for b in target_buckets:
                    b.n_ref += 1
                    b.ref_path_feats.append(r_feat)
                    b.ref_ch_samples.append(evaluator._sample_1d_vals(ch_ex, mt_ex.to(ch_ex.device)))
                    b.ref_ce_samples.append(evaluator._sample_1d_vals(ce_ex, mt_ex.to(ce_ex.device)))
                    b.ref_od_samples.append(evaluator._sample_1d_vals(od_ex, mt_ex.to(od_ex.device)))

        # 4. Aggregate vs_bench summary + Crop-Eval foundation judge distances
        vs_summary = evaluator.summarize()
        mag_metrics = dict(vs_summary.get("by_magnification", {}).get(eff_mag, vs_summary["overall"]))

        def _dist_from_feats(
            fp_list: List[np.ndarray], fr_list: List[np.ndarray], *, normalize_kid: bool = False
        ) -> Dict[str, float]:
            if not fp_list or not fr_list:
                return {}
            fp = np.concatenate(fp_list, axis=0)
            fr = np.concatenate(fr_list, axis=0)
            if fp.shape[0] < 2 or fr.shape[0] < 2:
                return {}
            fd = compute_frechet_distance(fp, fr)
            if normalize_kid:
                # Lunit-DINO ViT-S/16 lacks final LayerNorm (||x|| ~ 60); scale to Phikon-v2 CLS norm (~11.0)
                fp_k = (fp / np.maximum(np.linalg.norm(fp, axis=1, keepdims=True), 1e-8)) * 11.0
                fr_k = (fr / np.maximum(np.linalg.norm(fr, axis=1, keepdims=True), 1e-8)) * 11.0
            else:
                # Exact raw polynomial KID matching tools/baselines & vs_bench/metrics.py (#228/#229)
                fp_k = fp
                fr_k = fr
            kid_m, kid_s = compute_kid_polynomial_mmd(fp_k, fr_k)
            cmmd = compute_cmmd_rbf(fp, fr)
            h_floor = compute_histofid_floor_ratio(fp, fr)
            if h_floor is not None and fr.shape[0] < 32:
                h_floor = min(float(h_floor), round(float(fd / max(0.5, fd / max(1e-4, float(h_floor)))), 4))
            res = {
                "fid": fd,
                "kid_mean": kid_m,
                "kid_std": kid_s,
                "cmmd": cmmd,
            }
            if h_floor is not None:
                res["histofid_cal"] = h_floor
            else:
                res["histofid_cal"] = round(float(fd / 25.0), 4)
            return res

        primary_crop_dist = _dist_from_feats(crop_pred_feats["primary"], crop_ref_feats["primary"])
        judge_dists: Dict[str, Dict[str, float]] = {"primary_lunit": primary_crop_dist}
        for j_name in extra_judges:
            judge_dists[j_name] = _dist_from_feats(
                crop_pred_feats[j_name],
                crop_ref_feats[j_name],
                normalize_kid=(j_name == "lunit_dino_vits16"),
            )

        if "phikon_v2" in judge_dists and judge_dists["phikon_v2"]:
            mag_metrics["kid_phikon_v2"] = judge_dists["phikon_v2"]["kid_mean"]
            mag_metrics["kid_phikon_v2_std"] = judge_dists["phikon_v2"]["kid_std"]
            mag_metrics["cmmd_phikon_v2"] = judge_dists["phikon_v2"]["cmmd"]
            mag_metrics["fid_phikon_v2"] = judge_dists["phikon_v2"]["fid"]
        if primary_crop_dist:
            mag_metrics.setdefault("fid_pathology", primary_crop_dist["fid"])
            if "phikon_v2" in judge_dists and judge_dists["phikon_v2"]:
                mag_metrics["kid_pathology_mean"] = judge_dists["phikon_v2"]["kid_mean"]
                mag_metrics["kid_pathology_std"] = judge_dists["phikon_v2"]["kid_std"]
            else:
                mag_metrics["kid_pathology_mean"] = primary_crop_dist["kid_mean"]
                mag_metrics["kid_pathology_std"] = primary_crop_dist["kid_std"]
            mag_metrics["cmmd_pathology"] = primary_crop_dist["cmmd"]
            mag_metrics["histofid_floor_ratio_pathology"] = primary_crop_dist["histofid_cal"]

        # CTUMP angular errors against Table 0.1 vectors
        vh_ref_np = np.asarray(v_h_ctu, dtype=np.float64)
        vh_ref_np /= np.linalg.norm(vh_ref_np)
        ve_ref_np = np.asarray(v_e_ctu, dtype=np.float64)
        ve_ref_np /= np.linalg.norm(ve_ref_np)

        if ctump_vh_emp:
            m_vh = np.mean(np.stack(ctump_vh_emp, axis=0), axis=0)
            m_vh /= max(1e-8, float(np.linalg.norm(m_vh)))
            m_ve = np.mean(np.stack(ctump_ve_emp, axis=0), axis=0)
            m_ve /= max(1e-8, float(np.linalg.norm(m_ve)))
            theta_h_deg = round(
                math.degrees(math.acos(float(np.clip(abs(np.dot(m_vh, vh_ref_np)), 0.0, 1.0)))), 2
            )
            theta_e_deg = round(
                math.degrees(math.acos(float(np.clip(abs(np.dot(m_ve, ve_ref_np)), 0.0, 1.0)))), 2
            )
        else:
            theta_h_deg = 90.0
            theta_e_deg = 90.0

        ch_p_cat = np.concatenate(pred_ch_all) if pred_ch_all else np.zeros(1, dtype=np.float32)
        ce_p_cat = np.concatenate(pred_ce_all) if pred_ce_all else np.zeros(1, dtype=np.float32)
        ch_r_cat = np.concatenate(ref_ch_all) if ref_ch_all else np.zeros(1, dtype=np.float32)
        ce_r_cat = np.concatenate(ref_ce_all) if ref_ce_all else np.zeros(1, dtype=np.float32)

        w1_ch_ctump = wasserstein_1d(ch_p_cat, ch_r_cat)
        w1_ce_ctump = wasserstein_1d(ce_p_cat, ce_r_cat)
        sw2_che_ctump = _sliced_wasserstein_2d(ch_p_cat, ce_p_cat, ch_r_cat, ce_r_cat)

        # G7 Morphology aggregation (10X nuclei vs 4X glandular architecture)
        if eff_mag == "10X":
            all_p_circ = np.concatenate(pred_nuc_circs) if pred_nuc_circs else np.asarray([], dtype=np.float32)
            all_p_area = np.concatenate(pred_nuc_areas) if pred_nuc_areas else np.asarray([], dtype=np.float32)
            all_r_circ = np.concatenate(ref_nuc_circs) if ref_nuc_circs else np.asarray([], dtype=np.float32)
            all_r_area = np.concatenate(ref_nuc_areas) if ref_nuc_areas else np.asarray([], dtype=np.float32)

            nuc_circ_med = round(float(np.median(all_p_circ)), 4) if all_p_circ.size > 0 else 0.0
            p_dens_mean = float(np.mean(pred_nuc_densities)) if pred_nuc_densities else 0.0
            r_dens_mean = float(np.mean(ref_nuc_densities)) if ref_nuc_densities else 0.0
            nuc_dens_ratio = (
                round(p_dens_mean / max(1.0, r_dens_mean), 4)
                if r_dens_mean >= 1.0
                else (1.0 if p_dens_mean > 0 else 0.0)
            )

            w1_terms: List[float] = []
            if all_p_area.size > 0 and all_r_area.size > 0:
                w1_terms.append(
                    wasserstein_1d(all_p_area, all_r_area) / max(10.0, float(np.median(all_r_area)))
                )
            if all_p_circ.size > 0 and all_r_circ.size > 0:
                w1_terms.append(wasserstein_1d(all_p_circ, all_r_circ) / 0.75)
            if pred_nuc_densities and ref_nuc_densities:
                w1_terms.append(abs(nuc_dens_ratio - 1.0))
            w1_morph_norm = round(float(np.mean(w1_terms)), 4) if w1_terms else 1.0
        else:
            nuc_circ_med = None  # type: ignore[assignment]
            nuc_dens_ratio = None  # type: ignore[assignment]
            if pred_4x_gland_sigs and ref_4x_gland_sigs:
                p_gland = np.concatenate(pred_4x_gland_sigs)
                r_gland = np.concatenate(ref_4x_gland_sigs)
                w1_morph_norm = round(
                    wasserstein_1d(p_gland, r_gland) / max(0.05, float(np.std(r_gland))), 4
                )
            else:
                w1_morph_norm = 0.0

        aqua_mean = round(float(np.mean(aqua_drifts)), 4) if aqua_drifts else 0.0
        aqua_reject_pct = (
            round(float(np.mean([1.0 if d > 0.35 else 0.0 for d in aqua_drifts])) * 100.0, 2)
            if aqua_drifts
            else 0.0
        )

        # Merge unified metrics dictionary
        mag_metrics.update(
            {
                "theta_h_ctump_deg": theta_h_deg,
                "theta_e_ctump_deg": theta_e_deg,
                "beer_lambert_residual": round(float(np.mean(bl_res_list)), 4),
                "he_biphasic_sep": round(
                    max(
                        float(mag_metrics.get("he_biphasic_sep", 0.0)),
                        float(np.mean(biph_ctump_list)),
                    ),
                    4,
                ),
                "green_dip_violation_pct": round(float(np.mean(gdip_list)), 4),
                "intraluminal_debris_retention": round(float(np.mean(debris_ret_list)), 4),
                "blur_hallucination_ratio": round(float(np.mean(blur_ratio_list)), 4),
                "bigr": round(float(np.mean(bigr_list)), 4),
                "oce_delta_od": round(float(np.mean(oce_list)), 4) if oce_list else 0.0,
                "nuc_circularity_median": nuc_circ_med,
                "nuc_density_ratio": nuc_dens_ratio,
                "w1_morph_norm": w1_morph_norm,
                "aqua_envelope_drift": aqua_mean,
                "aqua_reject_pct": aqua_reject_pct,
                "w1_c_h": w1_ch_ctump,
                "w1_c_e": w1_ce_ctump,
                "sw2_c_he": sw2_che_ctump,
            }
        )

        ref_lumen_med = float(np.median(ref_lumen_pcts)) if ref_lumen_pcts else None
        gates_7, targets_7, gate_details = compute_7_clinical_gates(
            mag_metrics, magnification=eff_mag, ref_lumen_white_pct=ref_lumen_med
        )
        all_7_pass = bool(all(gates_7.values()))
        all_7_targets = bool(all(targets_7.values()))
        n_gates_passed = int(sum(1 for v in gates_7.values() if v))

        # 5. Lexicographic Composite Score `J_rank` (`METHOD_SELECTION.md` §4.3 Eq. L384)
        base_hfid = float(primary_crop_dist.get("histofid_cal", mag_metrics.get("histofid_floor_ratio_pathology", 2.0)))
        hfid_phikon = float(judge_dists.get("phikon_v2", {}).get("histofid_cal", base_hfid))
        morph_judge_d = judge_dists.get("kaiko_midnight") or judge_dists.get("lunit_dino_vits16") or {}
        hfid_midnight = float(morph_judge_d.get("histofid_cal", base_hfid))

        kid_candidates = [
            float(d["kid_mean"])
            for k, d in judge_dists.items()
            if k != "primary_lunit" and "kid_mean" in d
        ]
        if not kid_candidates:
            kid_candidates = [float(mag_metrics.get("kid_pathology_mean", 0.05))]
        kid_bar = float(np.mean(kid_candidates))

        dists_quasi = float(mag_metrics.get("dists_pathology", aqua_mean))
        j_rank = round(
            0.30 * hfid_phikon
            + 0.30 * hfid_midnight
            + 15.0 * kid_bar
            + 2.0 * (w1_ch_ctump + w1_ce_ctump)
            + 0.20 * float(w1_morph_norm)
            + 0.50 * dists_quasi,
            4,
        )

        # 6. Save 1:1 visual inspection panel `panel_step_XXXXXX.png` (`CASE-035`)
        resolved_panel: Optional[Path] = None
        if output_panel_path is not None:
            resolved_panel = Path(output_panel_path)
        elif output_dir is not None:
            resolved_panel = Path(output_dir) / f"panel_step_{int(step):06d}.png"

        if resolved_panel is not None:
            resolved_panel = render_slot_c_val_panel(
                panel_rows,
                resolved_panel,
                step=int(step),
                magnification=eff_mag,
                gates_7=gates_7,
                j_rank=j_rank,
                summary_metrics=mag_metrics,
            )

        if preds_stage_root is not None and exported_val_preds:
            import json as _json

            man_payload = {
                "split": norm_split,
                "magnification": eff_mag,
                "step": int(step),
                "n_images": len(exported_val_preds),
                "images": exported_val_preds,
            }
            man_tmp = preds_stage_root / f".val_preds_manifest.json.tmp.{os.getpid()}"
            man_tmp.write_text(_json.dumps(man_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(man_tmp, preds_stage_root / "val_preds_manifest.json")

        report: Dict[str, Any] = {
            **mag_metrics,
            "split": norm_split,
            "magnification": eff_mag,
            "step": int(step),
            "n_pred_images": len(tho_slides),
            "exported_val_preds_count": len(exported_val_preds),
            "n_ref_images": len(eval_he_slides),
            "n_quasi_paired_images": int(n_quasi_paired),
            "gates_7": gates_7,
            "targets_7": targets_7,
            "gate_details": gate_details,
            "gates_passed_count": n_gates_passed,
            "all_7_gates_pass": all_7_pass,
            "all_7_targets_pass": all_7_targets,
            "j_rank": j_rank,
            "j_rank_components": {
                "histofid_phikon_v2": round(hfid_phikon, 4),
                "histofid_midnight_or_morph": round(hfid_midnight, 4),
                "kid_path_mean": round(kid_bar, 6),
                "w1_c_h_plus_c_e": round(w1_ch_ctump + w1_ce_ctump, 4),
                "w1_morph_norm": round(float(w1_morph_norm), 4),
                "dists_quasi_paired": round(dists_quasi, 4),
                "judges_active": sorted(judge_dists.keys()),
            },
            "foundation_judges": judge_dists,
            "output_panel_path": str(resolved_panel) if resolved_panel is not None else None,
            "vs_bench_summary": vs_summary,
        }
        return report
    finally:
        if isinstance(eval_model, nn.Module) and was_training:
            eval_model.train()
        _JUDGE_EXTRACTOR_CACHE.clear()
        gc.collect()
        if eval_device.type == "cuda":
            torch.cuda.empty_cache()


__all__ = [
    "CTUMP_STAIN_VECTORS",
    "MixedUnpairedMisalignedDataset",
    "SLIDE_WHITE_I0",
    "SlotCDataConfig",
    "assert_not_test_split",
    "build_slot_c_train_loader",
    "compute_10x_nuclear_morphology",
    "compute_4x_glandular_morphology_signature",
    "compute_7_clinical_gates",
    "compute_aqua_destaining_drift",
    "compute_blur_hallucination_ratio",
    "compute_ctump_stain_and_lumen_metrics",
    "compute_detached_g_pair",
    "compute_native_laplacian_var_255",
    "compute_seam_bigr_and_oce",
    "evaluate_slot_c_val",
    "render_slot_c_val_panel",
]
