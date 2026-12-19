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
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import (
    DifferentiableBettiGlandLoss,
    EvidentialDirichletLoss,
    HeteroscedasticBeerLambertODLoss,
    HoVerNeXtInstanceLoss,
    MATCHTopoConsistencyLoss,
    MultiViewOverlapEquivarianceLoss,
    TissueStratifiedPatchSWDLoss,
    compute_2d_fft_log_psd_loss,
    compute_four_way_panoptic_audit,
    stage1_critic_hinge_loss,
    stage1_gen_hinge_loss,
)
from .models import BioSim2RealPanopticNet, CompactHEPanopticTeacher, warp_feature_homography_3x3
from .optics_sim2real import (
    MKTV8ForwardPhysics,
    PRDegradNetV2,
    SpectralHaarPatchCritic,
    SyntheticNegativeControlSynthesizer,
    beer_lambert_render_torch,
    beer_lambert_unmix_torch,
    compute_native_laplacian_var,
    estimate_adaptive_tissue_mask,
    run_steganography_audit,
)


VALID_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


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
    for oid in np.unique(inst_map):
        if oid <= 0:
            continue
        ys, xs = np.nonzero(inst_map == oid)
        if ys.size == 0:
            continue
        cy, cx = float(ys.mean()), float(xs.mean())
        dx = xs.astype(np.float32) - cx
        dy = ys.astype(np.float32) - cy
        mx = max(float(np.abs(dx).max()), 1.0)
        my = max(float(np.abs(dy).max()), 1.0)
        hv[0, ys, xs] = dx / mx
        hv[1, ys, xs] = dy / my
    return hv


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

    # Render physical H&E RGB via CTUMP Beer-Lambert basis.
    ch_t = torch.from_numpy(c_h).unsqueeze(0).unsqueeze(0)
    ce_t = torch.from_numpy(c_e).unsqueeze(0).unsqueeze(0)
    he_rgb, _ = beer_lambert_render_torch(ch_t, ce_t, magnification=magnification)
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

                avail = int(psutil.virtual_memory().available)
                if avail >= 120 * (1024 ** 3):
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
                    if not p.is_file() or p.suffix.lower() not in VALID_IMAGE_EXTS:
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
                n_w = min(10, max(2, os.cpu_count() or 4))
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


@dataclass
class TrackBConfig:
    """Configuration for Track B (`BioSim2Real-PanopticNet`) training."""

    magnification: str = "10X"
    patch_size: int = 256
    batch_size: int = 8
    base_ch: int = 32
    degrad_hidden: int = 48
    degrad_blocks: int = 4
    stage1_iters: int = 2000
    stage2_iters: int = 10000
    lr_stage1: float = 2e-4
    lr_stage2: float = 1e-4
    log_every: int = 25
    save_every: int = 500
    neg_control_prob: float = 0.15
    target_mpp: float = 0.65
    seed: int = 2026
    use_amp: bool = True
    data_root: Optional[str] = None
    manifest_path: Optional[str] = None
    overlap_manifest_path: Optional[str] = None
    resume: Optional[str] = None
    out_dir: str = "./track_b_runs"


class TrackBTrainer:
    """Two-Stage Bi-Directional Sim2Real & Closed-Loop Panoptic Trainer."""

    def __init__(self, cfg: TrackBConfig, device: Optional[torch.device] = None) -> None:
        self.cfg = cfg
        set_deterministic_seed(cfg.seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.rng = np.random.default_rng(cfg.seed)
        self._proc_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # Stage-1 modules: Optical forward physics + Anti-stego PR-DegradNet v2 + Spectral Haar Critic.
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

        # Stage-2 modules: BioSim2RealPanopticNet + Closed-Loop H&E Teacher + Negative-Control Synth.
        self.panoptic_net = BioSim2RealPanopticNet(
            base_ch=cfg.base_ch,
            num_cell_classes=6,
            magnification=cfg.magnification,
            dropout=0.10,
        ).to(self.device)
        self.he_teacher = CompactHEPanopticTeacher(
            base_ch=max(16, cfg.base_ch // 2),
            num_cell_classes=6,
        ).to(self.device)
        self.neg_synth = SyntheticNegativeControlSynthesizer(magnification=cfg.magnification)

        # Loss suites.
        self.swd_loss = TissueStratifiedPatchSWDLoss(patch_size=5, num_projections=32, num_samples=192)
        self.od_loss = HeteroscedasticBeerLambertODLoss()
        self.inst_loss = HoVerNeXtInstanceLoss(phantom_weight=3.0)
        self.edl_loss = EvidentialDirichletLoss(num_classes=6, kl_weight=0.15, uncertain_weight=1.5)
        self.gland_loss = DifferentiableBettiGlandLoss(topo_weight=0.25, enclosure_weight=0.50)
        self.match_loss = MATCHTopoConsistencyLoss()
        self.mvo_loss = MultiViewOverlapEquivarianceLoss()

        # Real CTUMP disk sampler (falls back seamlessly to procedural GI pairs in smoke tests).
        self.real_sampler = RealCTUMPDiskSampler(
            data_root=cfg.data_root,
            magnification=cfg.magnification,
            patch_size=cfg.patch_size,
            manifest_path=cfg.manifest_path,
            split="train",
            seed=cfg.seed,
        )
        self.overlap_edge_count = 0
        if cfg.overlap_manifest_path is not None and Path(cfg.overlap_manifest_path).exists():
            odata = json.loads(Path(cfg.overlap_manifest_path).read_text(encoding="utf-8"))
            self.overlap_edge_count = int(odata.get("split_summary", {}).get("train", {}).get("spanning_edges", 0))

        # Optimizers.
        self.opt_deg = torch.optim.AdamW(self.degrad_net.parameters(), lr=cfg.lr_stage1, betas=(0.5, 0.999), weight_decay=1e-4)
        self.opt_crit = torch.optim.AdamW(self.stage1_critic.parameters(), lr=cfg.lr_stage1, betas=(0.5, 0.999), weight_decay=1e-4)
        self.opt_pan = torch.optim.AdamW(self.panoptic_net.parameters(), lr=cfg.lr_stage2, weight_decay=1e-4)
        self.opt_teach = torch.optim.AdamW(self.he_teacher.parameters(), lr=cfg.lr_stage2 * 2.0, weight_decay=1e-4)
        self.start_stage2_step = 0
        self.stage1_done = False

        if cfg.resume:
            self._try_resume(cfg.resume)

    def _try_resume(self, resume_spec: str) -> None:
        ckpt: Optional[Path] = None
        if resume_spec.lower() == "auto":
            cands = sorted(self.out_dir.glob("track_b_step_*.pt"))
            if cands:
                ckpt = cands[-1]
            elif (self.out_dir / "track_b_final.pt").exists():
                ckpt = self.out_dir / "track_b_final.pt"
        else:
            p = Path(resume_spec)
            if p.exists():
                ckpt = p
        if ckpt is not None:
            loaded = torch.load(ckpt, map_location=self.device, weights_only=True)
            if "degrad_net" in loaded:
                self.degrad_net.load_state_dict(loaded["degrad_net"])
            if "panoptic_net" in loaded:
                self.panoptic_net.load_state_dict(loaded["panoptic_net"])
            if "he_teacher" in loaded:
                self.he_teacher.load_state_dict(loaded["he_teacher"])
            self.stage1_done = bool(loaded.get("stage1_done", False))
            self.start_stage2_step = int(loaded.get("stage2_step", 0))

    def _amp_ctx(self):
        use_bf16 = self.cfg.use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        if use_bf16:
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return torch.amp.autocast(device_type=self.device.type, enabled=False)

    def _sample_labeled_gi_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        seeds = self.rng.integers(0, 2**31 - 1, size=batch_size)
        if batch_size >= 6 and self.device.type == "cuda":
            if self._proc_pool is None:
                n_w = min(10, max(2, os.cpu_count() or 4))
                self._proc_pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_w)
            futs = [
                self._proc_pool.submit(
                    generate_procedural_gi_sample,
                    self.cfg.patch_size,
                    self.cfg.magnification,
                    np.random.default_rng(int(s)),
                )
                for s in seeds
            ]
            items = [f.result() for f in futs]
        else:
            items = [
                generate_procedural_gi_sample(
                    self.cfg.patch_size, self.cfg.magnification, np.random.default_rng(int(s))
                )
                for s in seeds
            ]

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
        real_tho, real_he = self._sample_real_ctump_batch(self.cfg.batch_size)
        m_real_tho = estimate_adaptive_tissue_mask(real_tho)

        with torch.no_grad():
            phys = self.physics_sim(real_he, randomize_optics=True, apply_differential_otf=True)

        # 1. Update Spectral Haar Critic.
        self.opt_crit.zero_grad(set_to_none=True)
        with self._amp_ctx():
            synth_tho_det = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"]).detach()
            loss_d = stage1_critic_hinge_loss(self.stage1_critic(real_tho), self.stage1_critic(synth_tho_det))
        loss_d.backward()
        self.opt_crit.step()

        # 2. Update PR-DegradNet v2 (anti-stego 1D bottleneck -> match FFT Log-PSD + SWD + Critic).
        self.opt_deg.zero_grad(set_to_none=True)
        with self._amp_ctx():
            synth_tho = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"])
            l_gan = stage1_gen_hinge_loss(self.stage1_critic(synth_tho))
            l_fft = compute_2d_fft_log_psd_loss(synth_tho, real_tho)
            l_swd = self.swd_loss(synth_tho, real_tho, phys["tissue_mask"], m_real_tho)
            loss_g = 0.25 * l_gan + 2.0 * l_fft + 2.0 * l_swd
        loss_g.backward()
        self.opt_deg.step()

        return {
            "s1_loss_d": float(loss_d.item()),
            "s1_loss_g": float(loss_g.item()),
            "s1_fft": float(l_fft.item()),
            "s1_swd": float(l_swd.item()),
        }

    def train_stage2_step(self, step: int, total_steps: int) -> Dict[str, float]:
        self.degrad_net.eval()
        self.panoptic_net.train()
        self.he_teacher.train()

        # 1. Sample 0.00-px labeled GI batch + inject hard negative controls on a subset.
        gi = self._sample_labeled_gi_batch(self.cfg.batch_size)
        he_gt = gi["he_rgb_01"]
        np_gt = gi["np_mask"]
        hv_gt = gi["hv_map"]
        ct_gt = gi["ct_label"]
        gl_gt = gi["gland_mask"]
        tis_gt = gi["tissue_mask"]
        ghost_mask = torch.zeros_like(np_gt)
        uncertain_mask = torch.zeros_like(np_gt)

        if float(self.rng.random()) < self.cfg.neg_control_prob:
            mode = str(self.rng.choice(["ghost_crypt", "anucleate_rbc", "defocus_oob"]))
            nc = self.neg_synth.apply(he_gt, np_gt, ct_gt, gl_gt, mode=mode, seed=self.cfg.seed + step)
            he_gt = nc["he_rgb_01"]
            np_gt = nc["np_mask"]
            ct_gt = nc["ct_label"]
            gl_gt = nc["gland_mask"]
            ghost_mask = nc["ghost_mask"]
            uncertain_mask = nc["uncertain_mask"]
            if mode in ("ghost_crypt", "anucleate_rbc"):
                hv_gt = hv_gt * (1.0 - ghost_mask)

        # Synthesize 0.00-px CTUMP-calibrated unstained input through frozen PR-DegradNet v2.
        with torch.no_grad():
            phys = self.physics_sim(he_gt, tis_gt, randomize_optics=True, apply_differential_otf=True)
            x_sim_tho = self.degrad_net(phys["tho_phys_01"], phys["tissue_mask"])
            c_h_gt, c_e_gt, _ = beer_lambert_unmix_torch(he_gt, magnification=self.cfg.magnification)

        # 2. Update CompactHEPanopticTeacher on ground-truth Real H&E (so teacher guides virtual H&E).
        self.opt_teach.zero_grad(set_to_none=True)
        with self._amp_ctx():
            t_out = self.he_teacher(he_gt)
            l_t_np = F.binary_cross_entropy_with_logits(t_out["inst_np_logit"].float(), np_gt.float())
            l_t_hv = F.mse_loss(t_out["inst_hv"].float(), hv_gt.float())
            l_t_gl = F.binary_cross_entropy_with_logits(t_out["gland_logits"].float(), gl_gt.float())
            loss_teacher = l_t_np + l_t_hv + l_t_gl
        loss_teacher.backward()
        self.opt_teach.step()

        # 3. Sample real CTUMP unstained + real H&E + physical 3x3 overlap pair.
        real_tho, real_he = self._sample_real_ctump_batch(self.cfg.batch_size)
        real_tho_a, real_tho_b, H_a_to_b = _sample_projective_pair_3x3(real_tho, self.rng)
        m_real_he = estimate_adaptive_tissue_mask(real_he)

        # 4. Update BioSim2RealPanopticNet (Sim2Real supervised + Closed-Loop + Real CTUMP MATCH & MVO).
        self.opt_pan.zero_grad(set_to_none=True)
        anneal = min(1.0, float(step + 1) / max(float(total_steps) * 0.35, 1.0))

        # Freeze teacher parameters temporarily during closed-loop backprop into decoder_stain.
        for p in self.he_teacher.parameters():
            p.requires_grad_(False)

        with self._amp_ctx():
            # Sim2Real paired pass
            out_sim = self.panoptic_net(x_sim_tho)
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

            # Closed-Loop Task-Driven Supervision through frozen H&E Teacher onto virt_he_01!
            t_virt = self.he_teacher(out_sim["virt_he_01"])
            l_closed_loop = (
                F.binary_cross_entropy_with_logits(t_virt["inst_np_logit"].float(), np_gt.float())
                + F.mse_loss(t_virt["inst_hv"].float(), hv_gt.float())
                + F.binary_cross_entropy_with_logits(t_virt["gland_logits"].float(), gl_gt.float())
            )

            # Real CTUMP Domain Adaptation: MATCH MC-dropout topo-consistency + 3x3 MVO-Equiv + Real H&E SWD.
            out_real_a1 = self.panoptic_net(real_tho_a)
            out_real_a2 = self.panoptic_net(real_tho_a)
            out_real_b = self.panoptic_net(real_tho_b)
            l_match = self.match_loss(out_real_a1, out_real_a2)
            l_mvo = self.mvo_loss(out_real_a1, out_real_b, H_a_to_b)
            m_real_virt = estimate_adaptive_tissue_mask(out_real_a1["virt_he_01"].detach())
            l_real_swd = self.swd_loss(out_real_a1["virt_he_01"], real_he, m_real_virt, m_real_he)

            loss_total = (
                1.0 * l_od["od_total"]
                + 1.5 * l_inst["inst_total"]
                + 1.0 * l_edl["edl_total"]
                + 1.0 * l_gland["gland_total"]
                + 0.4 * l_closed_loop
                + 0.35 * l_match
                + 0.50 * l_mvo["mvo_total"]
                + 0.60 * l_real_swd
            )

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(self.panoptic_net.parameters(), max_norm=2.0)
        self.opt_pan.step()

        for p in self.he_teacher.parameters():
            p.requires_grad_(True)

        return {
            "s2_total": float(loss_total.item()),
            "s2_od": float(l_od["od_total"].item()),
            "s2_inst": float(l_inst["inst_total"].item()),
            "s2_edl": float(l_edl["edl_total"].item()),
            "s2_gland": float(l_gland["gland_total"].item()),
            "s2_closed_loop": float(l_closed_loop.item()),
            "s2_match": float(l_match.item()),
            "s2_mvo": float(l_mvo["mvo_total"].item()),
            "s2_delta_overlap": float(l_mvo["delta_overlap_mean"].item()),
            "s2_real_swd": float(l_real_swd.item()),
            "s2_mean_vacuity": float(out_sim["ct_vacuity"].mean().item()),
        }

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
        """Save `weights_only=True` safe checkpoint containing pure tensors & primitive metadata."""
        ckpt_path = self.out_dir / f"track_b_{tag}.pt"
        payload = {
            "config": asdict(self.cfg),
            "stage1_done": bool(stage1_done),
            "stage2_step": int(stage2_step),
            "degrad_net": {k: v.detach().cpu() for k, v in self.degrad_net.state_dict().items()},
            "panoptic_net": {k: v.detach().cpu() for k, v in self.panoptic_net.state_dict().items()},
            "he_teacher": {k: v.detach().cpu() for k, v in self.he_teacher.state_dict().items()},
        }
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
                        rec = {"stage": 1, "step": step + 1, "elapsed_sec": round(time.time() - t0, 2), **last_s1}
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                self.stage1_done = True

            for step in range(self.start_stage2_step, self.cfg.stage2_iters):
                last_s2 = self.train_stage2_step(step, self.cfg.stage2_iters)
                if (step + 1) == 1 or (step + 1) % log_ev == 0 or (step + 1) == self.cfg.stage2_iters:
                    rec = {"stage": 2, "step": step + 1, "elapsed_sec": round(time.time() - t0, 2), **last_s2}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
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
            "overlap_edges_indexed": self.overlap_edge_count,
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
    p.add_argument("--data-root", type=str, default=None, help="Root folder of patient-disjoint CTUMP images")
    p.add_argument("--manifest", type=str, default=None, help="Path to anonymized ctup_cohort_manifest.json")
    p.add_argument("--overlap-manifest", type=str, default=None, help="Path to ctup_overlap_manifest.json")
    p.add_argument("--out-dir", type=str, default="./track_b_runs", help="Output directory for checkpoints/logs")
    p.add_argument("--mag", type=str, default="10X", choices=["10X", "4X"], help="Objective magnification")
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--degrad-hidden", type=int, default=48)
    p.add_argument("--stage1-iters", type=int, default=2000)
    p.add_argument("--iters", type=int, default=10000, help="Stage-2 joint closed-loop iterations")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'auto' to resume from out-dir")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke-test", action="store_true", help="Fast <3s CPU smoke test (2+2 tiny steps)")
    return p


def main(argv: Optional[List[str]] = None) -> Dict[str, object]:
    args = build_arg_parser().parse_args(argv)
    if args.smoke_test:
        cfg = TrackBConfig(
            magnification=args.mag,
            patch_size=64,
            batch_size=2,
            base_ch=16,
            degrad_hidden=16,
            degrad_blocks=2,
            stage1_iters=2,
            stage2_iters=2,
            save_every=2,
            use_amp=False,
            data_root=args.data_root,
            manifest_path=args.manifest,
            overlap_manifest_path=args.overlap_manifest,
            resume=args.resume,
            out_dir=args.out_dir,
            seed=args.seed,
        )
    else:
        cfg = TrackBConfig(
            magnification=args.mag,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            base_ch=args.base_ch,
            degrad_hidden=args.degrad_hidden,
            stage1_iters=args.stage1_iters,
            stage2_iters=args.iters,
            log_every=args.log_every,
            save_every=args.save_every,
            data_root=args.data_root,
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
