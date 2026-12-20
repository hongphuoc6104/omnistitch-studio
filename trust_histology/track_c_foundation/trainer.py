"""Colab GPU & Smoke-Test Trainer for Track C (`DryBridge-MRL + CALIFUSE-CRC`).

Supports:
  - Real directory / CTUMP `35/5/6` patient-disjoint training (`10X` / `4X` unstained & wet H&E)
    with optional `3x3` multi-view physical overlap manifest (`3,376` train overlap edges) +
    stain-blind physical de-stain bridging (`0.0 px` `Real H&E -> Pseudo-Unstained` with
    STE `uint8` quantization barrier so `MatryoshkaMultiTeacherLoss` aligns exact local tokens
    while `DebiasedUnbalancedSinkhornLoss` + `MultiViewOverlapEquivarianceLoss` adapt directly
    to real CTUMP unstained slides!).
  - AMP `bfloat16` mixed-precision GPU execution (`A100` / `G4` / `H100` / `L4`) with FP32
    optical/Sinkhorn/conformal reductions.
  - Pure-tensor/primitive `safe_state_dict` checkpoints loadable strictly with
    `torch.load(..., weights_only=True)`.
  - Fast deterministic `--smoke-test` mode (`<3s` on CPU, zero network calls).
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
import re
import threading
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import tifffile
import torch
import torch.nn.functional as F

from .conformal_gate import CalifuseConformalGate, fit_delta_counterfactual_basis
from .losses import TrackCLossSuite, warp_tensor_homography_3x3
from .models import (
    DEFAULT_NESTED_DIMS,
    DryBridgeMRLStudent,
    FrozenPFMTeacherEnsemble,
    WholeStripGatedABMIL,
    srgb_to_linear,
)

VALID_IMG_EXTS: Tuple[str, ...] = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class TrackCConfig:
    """Configuration for Track C (`DryBridge-MRL + CALIFUSE-CRC`) training & calibration."""

    data_root: str = ""
    patient_manifest: str = ""
    overlap_manifest: str = ""
    out_dir: str = "./runs/track_c_foundation"
    variant: str = "small"
    teachers: Tuple[str, ...] = ("kaiko_vitb8", "ctranspath")
    pretrained_teachers: bool = True
    allow_mock_fallback: Optional[bool] = None
    crop_size: int = 224
    batch_size: int = 16
    iters: int = 2000
    lr: float = 3e-4
    weight_decay: float = 1e-2
    queue_size: int = 1024
    num_classes: int = 4
    conformal_alpha: float = 0.10
    w_haar_hh: float = 0.20
    log_every: int = 20
    save_every: int = 200
    val_every: int = 0
    seed: int = 2026
    smoke_test: bool = False
    resume: str = ""


def set_deterministic_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stainblind_he_to_dry_bridge(
    he_srgb_01: torch.Tensor,
    training: bool = True,
) -> torch.Tensor:
    """Anti-steganographic `0.00 px` physical de-stain bridge (`Real H&E -> Pseudo-Unstained`).

    Enforces `I((C_H, C_E); X_dry | L_phys) = 0` by collapsing H&E strictly to a 1-D monochrome
    optical density proxy -> phase-gradient refractive rim scatter -> vignetted gray-glass field
    -> Straight-Through Estimator (STE) 8-bit `uint8` sensor barrier.
    """
    x_lin = srgb_to_linear(he_srgb_01)
    od_1d = -torch.log10(x_lin.mean(dim=1, keepdim=True).clamp_min(1e-3))  # 1D stain-blind mass

    # Refractive Becke-line scatter at nuclear/gland walls via isotropic Laplacian + Sobel energy
    gx = od_1d[:, :, :, 2:] - od_1d[:, :, :, :-2]
    gy = od_1d[:, :, 2:, :] - od_1d[:, :, :-2, :]
    gx = F.pad(gx, (1, 1, 0, 0), mode="reflect")
    gy = F.pad(gy, (0, 0, 1, 1), mode="reflect")
    scatter_rim = torch.sqrt(gx * gx + gy * gy + 1e-6)

    # Radial vignette envelope modeling upright brightfield gray-glass (`157..191/255`)
    bsz, _, h, w = he_srgb_01.shape
    yy = torch.linspace(-1.0, 1.0, h, device=he_srgb_01.device, dtype=torch.float32)
    xx = torch.linspace(-1.0, 1.0, w, device=he_srgb_01.device, dtype=torch.float32)
    gy_grid, gx_grid = torch.meshgrid(yy, xx, indexing="ij")
    r2 = (gx_grid * gx_grid + gy_grid * gy_grid).view(1, 1, h, w)
    vignette = 1.0 - 0.12 * (r2 / 2.0)

    glass_level = 0.72 * vignette
    dry_trans = glass_level * torch.exp(-0.42 * od_1d - 0.55 * scatter_rim)
    # Slight blue-shifted Mie dispersion observed in air-dried unstained CTUMP slides (`B > R`)
    dispersion = dry_trans.new_tensor([0.985, 1.000, 1.020]).view(1, 3, 1, 1)
    dry_rgb = (dry_trans.repeat(1, 3, 1, 1) * dispersion).clamp(0.0, 1.0)

    if training:
        # Realistic 1-3px band-limited Mie dry-scatter grit + sensor read noise so HaarDeGritStem
        # learns genuine HH high-frequency attenuation instead of passing dry grit into z_shared.
        grit_raw = torch.randn((bsz, 1, h, w), device=he_srgb_01.device, dtype=torch.float32)
        grit_lp = F.avg_pool2d(F.pad(grit_raw, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        grit_hf = grit_raw - grit_lp
        tissue_w = (1.0 - torch.exp(-1.5 * od_1d)).clamp(0.0, 1.0)
        grit_amp = 0.035 * torch.rand((bsz, 1, 1, 1), device=he_srgb_01.device)
        dry_rgb = (dry_rgb + grit_amp * grit_hf * tissue_w + 0.008 * torch.randn_like(dry_rgb)).clamp(0.0, 1.0)
    q = torch.round(dry_rgb * 255.0) / 255.0
    return dry_rgb + (q - dry_rgb).detach()


def sample_projective_homography_3x3(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    max_shift_px: float = 10.0,
    max_persp: float = 1.5e-4,
) -> torch.Tensor:
    """Sample realistic near-rigid + slight projective `3x3` FOV-overlap homographies."""
    mats: List[torch.Tensor] = []
    cx, cy = 0.5 * float(width), 0.5 * float(height)
    for _ in range(batch_size):
        angle = (torch.rand((), device=device).item() - 0.5) * 0.08  # +/- ~2.3 deg
        cos_a = float(np.cos(angle))
        sin_a = float(np.sin(angle))
        tx = (torch.rand((), device=device).item() - 0.5) * 2.0 * max_shift_px
        ty = (torch.rand((), device=device).item() - 0.5) * 2.0 * max_shift_px
        p1 = (torch.rand((), device=device).item() - 0.5) * 2.0 * max_persp
        p2 = (torch.rand((), device=device).item() - 0.5) * 2.0 * max_persp

        t_to_origin = torch.tensor(
            [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]],
            device=device,
            dtype=torch.float32,
        )
        rot_persp = torch.tensor(
            [[cos_a, -sin_a, tx], [sin_a, cos_a, ty], [p1, p2, 1.0]],
            device=device,
            dtype=torch.float32,
        )
        t_back = torch.tensor(
            [[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]],
            device=device,
            dtype=torch.float32,
        )
        h_mat = t_back @ rot_persp @ t_to_origin
        h_mat = h_mat / h_mat[2, 2].clamp_min(1e-6)
        mats.append(h_mat)
    return torch.stack(mats, dim=0)


def _host_ram_gib() -> float:
    """Return total host RAM in GiB (used to guard 12.7 GiB Standard T4 VMs against RAM OOM)."""
    try:
        import psutil

        return float(psutil.virtual_memory().total) / float(1024 ** 3)
    except Exception:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = float(line.split()[1])
                return kb / float(1024 * 1024)
    except Exception:
        pass
    return 16.0


class _TrackCBoundedUInt8Cache:
    """Thread-safe bounded LRU `uint8` RGB frame cache for high-core GPU hosts."""

    def __init__(self, enabled: bool = True) -> None:
        max_bytes = 0
        if enabled:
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
                    max_bytes = min(48 * (1024 ** 3), int(avail * 0.28))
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
                with Image.open(path) as im:
                    rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        else:
            with Image.open(path) as im:
                rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))

        if self.max_bytes > 0 and rgb.nbytes <= self.max_bytes // 4:
            with self._lock:
                if key not in self._store:
                    while self._store and (self.used_bytes + rgb.nbytes > self.max_bytes):
                        _, old = self._store.popitem(last=False)
                        self.used_bytes = max(0, self.used_bytes - old.nbytes)
                    self._store[key] = rgb
                    self.used_bytes += rgb.nbytes
        return rgb


class _DirectoryOrSyntheticBatchSource:
    """Zero-leakage batch sampler supporting real CTUMP/GI folders or synthetic `--smoke-test`."""

    def __init__(self, cfg: TrackCConfig, split: str = "train") -> None:
        self.cfg = cfg
        self.split = split
        self.unstained_files: List[Tuple[Path, str]] = []
        self.he_files: List[Tuple[Path, str]] = []
        self.overlap_records: List[Dict[str, object]] = []
        self._cache = _TrackCBoundedUInt8Cache(enabled=(not cfg.smoke_test))
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

        if not cfg.smoke_test and cfg.data_root and Path(cfg.data_root).is_dir():
            self._discover_files(Path(cfg.data_root), cfg.patient_manifest, split)
        if not cfg.smoke_test and cfg.overlap_manifest and Path(cfg.overlap_manifest).is_file():
            try:
                raw_ov = json.loads(Path(cfg.overlap_manifest).read_text(encoding="utf-8"))
                edges = raw_ov.get("edges", raw_ov) if isinstance(raw_ov, dict) else raw_ov
                if isinstance(edges, list):
                    self.overlap_records = [
                        e for e in edges if isinstance(e, dict) and e.get("split", split) == split
                    ]
            except Exception:
                self.overlap_records = []

    def _discover_files(self, root: Path, manifest_path: str, split: str) -> None:
        if ".." in Path(str(root)).parts:
            raise ValueError(f"Path traversal ('..') rejected in data_root: {root}")
        allowed_pats: Optional[set[str]] = None
        if manifest_path and Path(manifest_path).is_file():
            if ".." in Path(str(manifest_path)).parts:
                raise ValueError(f"Path traversal ('..') rejected in patient_manifest: {manifest_path}")
            data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            parsed_pats: set[str] = set()
            has_split_schema = False

            # 1. `splits` schema (`{"splits": {"train": [...], "val": [...], "test": [...]}}`)
            splits = data.get("splits")
            if isinstance(splits, dict) and split in splits:
                has_split_schema = True
                entries = splits[split]
                if isinstance(entries, list):
                    for e in entries:
                        if isinstance(e, dict):
                            for k in ("folder_code_sha256_12", "patient_hash", "sha256_12", "patient_uid", "patient_id"):
                                if e.get(k):
                                    parsed_pats.add(str(e[k]))
                        else:
                            parsed_pats.add(str(e))

            # 2. `patients` list schema (`cohort_loader.py` format)
            patients = data.get("patients")
            if isinstance(patients, list):
                has_split_schema = True
                for e in patients:
                    if isinstance(e, dict) and str(e.get("split", "")).strip().lower() == split.lower():
                        for k in ("folder_code_sha256_12", "patient_hash", "sha256_12", "patient_uid", "patient_id"):
                            if e.get(k):
                                parsed_pats.add(str(e[k]))

            # 3. `hash_to_split` dict schema (`{hash12: "train"|"val"|"test"}`)
            h2s = data.get("hash_to_split")
            if isinstance(h2s, dict):
                has_split_schema = True
                for h_key, sp_val in h2s.items():
                    if str(sp_val).strip().lower() == split.lower():
                        parsed_pats.add(str(h_key))

            # Never silently fall back to `allowed_pats=None` (which leaks all splits) when a manifest exists!
            if has_split_schema:
                allowed_pats = parsed_pats
            else:
                raise ValueError(
                    f"Manifest {manifest_path} contains no recognized split schema ('splits'/'patients'/'hash_to_split')"
                )

        for dirpath, _, filenames in os.walk(root):
            rel_parts = Path(dirpath).relative_to(root).parts if Path(dirpath) != root else ()
            d_low = "/".join(rel_parts).lower() if rel_parts else dirpath.lower()
            is_he = ("he" in d_low or "h&e" in d_low or "stained" in d_low) and (
                "unstained" not in d_low and "tho" not in d_low and "thô" not in d_low
            )

            candidate_tokens: set[str] = set()
            matched_hash: Optional[str] = None
            for part in (rel_parts or Path(dirpath).parts):
                p_clean = part.strip()
                if not p_clean:
                    continue
                candidate_tokens.add(p_clean)
                candidate_tokens.add(p_clean.upper())
                candidate_tokens.add(hashlib.sha256(p_clean.encode("utf-8")).hexdigest()[:12])
                for num_tok in re.findall(r"\d+", p_clean):
                    h12 = hashlib.sha256(num_tok.strip().encode("utf-8")).hexdigest()[:12]
                    candidate_tokens.add(h12)
                    if allowed_pats is not None and h12 in allowed_pats:
                        matched_hash = h12

            if allowed_pats is not None:
                inter = candidate_tokens.intersection(allowed_pats)
                if not inter:
                    continue
                pat_token = matched_hash or sorted(inter)[0]
            else:
                pat_token = hashlib.sha256(Path(dirpath).name.encode("utf-8")).hexdigest()[:12]

            for fn in filenames:
                if Path(fn).suffix.lower() in VALID_IMG_EXTS:
                    fpath = Path(dirpath) / fn
                    if is_he:
                        self.he_files.append((fpath, pat_token))
                    else:
                        self.unstained_files.append((fpath, pat_token))

    def _load_random_crop_np(self, path: Path, crop_size: int, seed_val: int) -> np.ndarray:
        rgb = self._cache.get_rgb_u8(path)
        h, w = rgb.shape[:2]
        if w < crop_size or h < crop_size:
            im = Image.fromarray(rgb).resize((max(w, crop_size), max(h, crop_size)), Image.Resampling.BILINEAR)
            rgb = np.asarray(im, dtype=np.uint8)
            h, w = rgb.shape[:2]
        rng_l = np.random.default_rng(seed_val)
        x0 = int(rng_l.integers(0, w - crop_size + 1))
        y0 = int(rng_l.integers(0, h - crop_size + 1))
        crop = rgb[y0 : y0 + crop_size, x0 : x0 + crop_size]
        return np.ascontiguousarray(np.transpose(crop.astype(np.float32) * (1.0 / 255.0), (2, 0, 1)))

    def _load_random_crop(self, path: Path, crop_size: int) -> torch.Tensor:
        arr = self._load_random_crop_np(path, crop_size, random.randint(0, 2**31 - 1))
        return torch.from_numpy(arr)

    def _sample_crops_parallel(
        self, chosen: Sequence[Tuple[Path, str]], crop_size: int, device: torch.device
    ) -> torch.Tensor:
        seeds = [random.randint(0, 2**31 - 1) for _ in chosen]
        if len(chosen) >= 6 and not self.cfg.smoke_test:
            if self._pool is None:
                max_w = 4 if _host_ram_gib() < 24.0 else 32
                n_w = min(max_w, max(2, os.cpu_count() or 2))
                self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_w)
            futs = [
                self._pool.submit(self._load_random_crop_np, p, crop_size, s)
                for (p, _), s in zip(chosen, seeds)
            ]
            batch_np = np.stack([f.result() for f in futs], axis=0)
        else:
            batch_np = np.stack(
                [self._load_random_crop_np(p, crop_size, s) for (p, _), s in zip(chosen, seeds)],
                axis=0,
            )
        t = torch.from_numpy(batch_np)
        if device.type == "cuda":
            return t.pin_memory().to(device, non_blocking=True)
        return t.to(device)

    def next_batch(self, device: torch.device) -> Dict[str, object]:
        bsz = int(self.cfg.batch_size)
        csz = int(self.cfg.crop_size)

        if self.he_files:
            chosen_he = [random.choice(self.he_files) for _ in range(bsz)]
            he_crops = self._sample_crops_parallel(chosen_he, csz, device)
            pat_ids = [pat for _, pat in chosen_he]
        else:
            # Structured synthetic H&E histological phantom for CPU `--smoke-test`
            pat_pool = (
                [f"PAT_TRAIN_{i:02d}" for i in range(1, 7)]
                if self.split == "train"
                else [f"PAT_{self.split.upper()}_{i:02d}" for i in range(1, 5)]
            )
            pat_ids = [pat_pool[i % len(pat_pool)] for i in range(bsz)]
            yy = torch.linspace(0.0, 6.28, csz, device=device)
            xx = torch.linspace(0.0, 6.28, csz, device=device)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            rings = 0.5 + 0.5 * torch.sin(2.0 * gx) * torch.cos(2.0 * gy)
            he_crops = torch.zeros((bsz, 3, csz, csz), device=device, dtype=torch.float32)
            for b in range(bsz):
                phase = 0.35 * float(b)
                crypt = torch.sigmoid(4.0 * (torch.sin(2.5 * gx + phase) * torch.cos(2.5 * gy) - 0.2))
                he_crops[b, 0] = (0.85 - 0.45 * crypt - 0.10 * rings).clamp(0.05, 0.98)
                he_crops[b, 1] = (0.82 - 0.62 * crypt - 0.22 * rings).clamp(0.05, 0.98)
                he_crops[b, 2] = (0.88 - 0.25 * crypt - 0.08 * rings).clamp(0.05, 0.98)
            he_crops = (he_crops + 0.02 * torch.randn_like(he_crops)).clamp(0.0, 1.0)

        dry_view_a = stainblind_he_to_dry_bridge(he_crops, training=(self.split == "train"))
        h_a_to_b = sample_projective_homography_3x3(bsz, csz, csz, device=device)
        warped_a, valid_b = warp_tensor_homography_3x3(dry_view_a, h_a_to_b)
        # Simulate second overlapping FOV capture under shifted corner vignetting + exposure drift,
        # plus tissue-masked 1-3px bandpass dry Mie grit during training so HaarDeGritStem
        # directly learns HH grit invariance under 3x3 MultiViewOverlapEquivarianceLoss.
        gain_jitter = 0.88 + 0.20 * torch.rand((bsz, 1, 1, 1), device=device)
        border_glass = (0.70 * gain_jitter).clamp(0.0, 1.0).expand_as(dry_view_a)
        dry_b_clean = (warped_a * gain_jitter).clamp(0.0, 1.0)
        if self.split == "train":
            xi = torch.randn((bsz, 1, csz, csz), device=device, dtype=torch.float32)
            xi_lp = F.avg_pool2d(F.pad(xi, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
            xi_bp = xi - xi_lp
            xi_std = xi_bp.flatten(1).std(dim=1).view(bsz, 1, 1, 1).clamp_min(1e-4)
            xi_bp = xi_bp / xi_std
            tis_b = (0.78 - dry_b_clean.mean(dim=1, keepdim=True)).clamp(0.0, 0.40) / 0.40
            grit_amp = 0.03 + 0.04 * torch.rand((bsz, 1, 1, 1), device=device)
            dry_b_clean = (dry_b_clean + grit_amp * tis_b * xi_bp).clamp(0.0, 1.0)
        dry_view_b = torch.where(
            valid_b > 0.5,
            dry_b_clean,
            border_glass,
        )

        serial_dry: Optional[torch.Tensor] = None
        if self.unstained_files:
            chosen_u = [random.choice(self.unstained_files) for _ in range(bsz)]
            serial_dry = self._sample_crops_parallel(chosen_u, csz, device)

        return {
            "he_crops": he_crops,
            "dry_view_a": dry_view_a,
            "dry_view_b": dry_view_b,
            "serial_dry": serial_dry,
            "homography_3x3": h_a_to_b,
            "patient_ids": pat_ids,
        }


class TrackCTrainer:
    """End-to-end trainer & Conformal `CALIFUSE-CRC` calibrator for Track C."""

    def __init__(self, cfg: TrackCConfig, device: Optional[torch.device] = None) -> None:
        self.cfg = cfg
        set_deterministic_seed(cfg.seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        use_pretrained = bool(cfg.pretrained_teachers and not cfg.smoke_test)
        if cfg.allow_mock_fallback is None:
            # Strict fail-fast on GPU whenever pretrained real teachers are requested
            allow_mock = bool(cfg.smoke_test or not use_pretrained or self.device.type != "cuda")
        else:
            allow_mock = bool(cfg.allow_mock_fallback)
        self.teachers = FrozenPFMTeacherEnsemble(
            teacher_keys=cfg.teachers,
            pretrained=use_pretrained,
            allow_mock_fallback=allow_mock,
        ).to(self.device)
        if use_pretrained and not allow_mock and not all(self.teachers.using_pretrained.values()):
            raise RuntimeError(
                f"Expected all requested teachers to load real pretrained weights, got "
                f"{self.teachers.using_pretrained} (errors={self.teachers.load_errors})"
            )

        student_variant = "tiny" if cfg.smoke_test and cfg.variant == "base" else cfg.variant
        self.student = DryBridgeMRLStudent(
            teacher_dims=self.teachers.teacher_dims,
            nested_dims=DEFAULT_NESTED_DIMS,
            num_classes=cfg.num_classes,
            variant=student_variant,
            embed_dim=768 if student_variant != "tiny" else 256,
        ).to(self.device)

        self.mil_head = WholeStripGatedABMIL(
            embed_dim=self.student.embed_dim,
            attn_dim=128 if student_variant == "tiny" else 256,
            num_classes=cfg.num_classes,
        ).to(self.device)

        self.loss_suite = TrackCLossSuite(
            teacher_dims=self.teachers.teacher_dims,
            nested_dims=DEFAULT_NESTED_DIMS,
            queue_size=min(cfg.queue_size, 128) if cfg.smoke_test else cfg.queue_size,
            w_haar_hh=cfg.w_haar_hh,
        ).to(self.device)

        # Optimizer parameter-group hygiene: exclude 1D biases and norm scales (including
        # `stem.freq_gate.1.bias`) from AdamW weight decay so Haar LL/HH prior biases never decay to 0.
        decay_params: List[torch.nn.Parameter] = []
        no_decay_params: List[torch.nn.Parameter] = []
        for mod in (self.student, self.mil_head):
            for name, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                    no_decay_params.append(p)
                else:
                    decay_params.append(p)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": cfg.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=cfg.lr,
        )
        self.step_count = 0

        if cfg.resume and Path(cfg.resume).is_file():
            self.load_checkpoint(Path(cfg.resume))

    def save_checkpoint(self, path: Path) -> None:
        """Save strictly `weights_only=True`-safe tensor & primitive checkpoint dictionary."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": int(self.step_count),
            "student_state_dict": {
                k: v.detach().cpu() for k, v in self.student.state_dict().items()
            },
            "mil_state_dict": {
                k: v.detach().cpu() for k, v in self.mil_head.state_dict().items()
            },
            "loss_queue_state_dict": {
                k: v.detach().cpu() for k, v in self.loss_suite.state_dict().items()
            },
            "config_json": json.dumps(asdict(self.cfg)),
        }
        tmp_path = path.with_suffix(".tmp.pt")
        torch.save(payload, tmp_path)
        tmp_path.replace(path)

    def load_checkpoint(self, path: Path) -> Dict[str, object]:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.student.load_state_dict(ckpt["student_state_dict"])
        self.mil_head.load_state_dict(ckpt["mil_state_dict"])
        if "loss_queue_state_dict" in ckpt:
            self.loss_suite.load_state_dict(ckpt["loss_queue_state_dict"])
        self.step_count = int(ckpt.get("step", 0))
        return ckpt

    def _scheduled_lr(self, step: int, total_iters: int) -> float:
        base_lr = float(self.cfg.lr)
        if total_iters <= 20:
            return base_lr
        warmup_steps = min(50, max(5, total_iters // 50))
        if step <= warmup_steps:
            frac = float(step) / float(max(1, warmup_steps))
            return base_lr * (0.1 + 0.9 * frac)
        progress = float(step - warmup_steps) / float(max(1, total_iters - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (0.05 + 0.95 * cosine)

    def train(self) -> Dict[str, object]:
        out_dir = Path(self.cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "metrics.jsonl"

        train_source = _DirectoryOrSyntheticBatchSource(self.cfg, split="train")
        val_source = _DirectoryOrSyntheticBatchSource(self.cfg, split="val")

        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_amp else torch.float32

        self.student.train()
        self.mil_head.train()
        self.teachers.eval()

        total_iters = 2 if self.cfg.smoke_test and self.cfg.iters > 10 else int(self.cfg.iters)
        if not self.cfg.smoke_test:
            init_banner = {
                "event": "track_c_init",
                "device": str(self.device),
                "variant": self.student.variant,
                "batch_size": int(self.cfg.batch_size),
                "iters": int(total_iters),
                "using_pretrained_teachers": dict(self.teachers.using_pretrained),
                "all_teachers_pretrained": bool(all(self.teachers.using_pretrained.values())),
                "train_he_files": len(train_source.he_files),
                "train_unstained_files": len(train_source.unstained_files),
                "unique_train_he_patients": len({p for _, p in train_source.he_files}),
                "unique_train_unstained_patients": len({p for _, p in train_source.unstained_files}),
                "val_he_files": len(val_source.he_files),
            }
            print(json.dumps(init_banner), flush=True)

        last_metrics: Dict[str, float] = {}
        t0 = time.time()

        with metrics_path.open("a", encoding="utf-8") as log_f:
            while self.step_count < total_iters:
                self.step_count += 1
                cur_lr = self._scheduled_lr(self.step_count, total_iters)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = cur_lr

                batch = train_source.next_batch(self.device)
                he_crops: torch.Tensor = batch["he_crops"]  # type: ignore[assignment]
                dry_a: torch.Tensor = batch["dry_view_a"]  # type: ignore[assignment]
                dry_b: torch.Tensor = batch["dry_view_b"]  # type: ignore[assignment]
                serial_dry: Optional[torch.Tensor] = batch["serial_dry"]  # type: ignore[assignment]
                h_3x3: torch.Tensor = batch["homography_3x3"]  # type: ignore[assignment]
                pat_ids: List[str] = batch["patient_ids"]  # type: ignore[assignment]

                with torch.no_grad(), torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    teacher_targets = self.teachers(he_crops)

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    out_a = self.student(dry_a)
                    out_b = self.student(dry_b)
                    serial_student_out = self.student(serial_dry) if serial_dry is not None else None

                    # Strictly keep paired (out_a, out_b, teacher_targets) aligned for MRL KD,
                    # MuCoDi, 3x3 overlap equivariance, and intra-patient NCE; pass unpaired
                    # real unstained `serial_student_out` solely for distributional UOT + var-cov.
                    loss, step_metrics = self.loss_suite(
                        out_view_a=out_a,
                        out_view_b=out_b,
                        teacher_targets_a=teacher_targets,
                        homography_a_to_b_3x3=h_3x3,
                        patient_ids=pat_ids,
                        serial_he_teacher_bag=(
                            teacher_targets if serial_student_out is not None else None
                        ),
                        serial_student_out=serial_student_out,
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=2.0)
                self.optimizer.step()

                step_metrics["lr"] = round(cur_lr, 8)
                step_metrics["step"] = float(self.step_count)
                step_metrics["elapsed_sec"] = round(time.time() - t0, 3)
                last_metrics = step_metrics

                if (
                    self.step_count == 1
                    or self.step_count == total_iters
                    or self.step_count % max(1, self.cfg.log_every) == 0
                ):
                    log_f.write(json.dumps(step_metrics) + "\n")
                    log_f.flush()

                if (
                    self.step_count == total_iters
                    or self.step_count % max(1, self.cfg.save_every) == 0
                ):
                    self.save_checkpoint(out_dir / "checkpoint_latest.pt")

                if (
                    self.cfg.val_every > 0
                    and self.step_count < total_iters
                    and self.step_count % max(1, self.cfg.val_every) == 0
                ):
                    self.calibrate_validation_conformal(
                        val_source,
                        out_dir,
                        fit_source=train_source,
                        save_checkpoint=False,
                        summary_filename=f"val_conformal_step_{self.step_count:06d}.json",
                    )

        # Post-training DELTA counterfactual debiasing + CALIFUSE-CRC validation calibration
        val_summary = self.calibrate_validation_conformal(
            val_source,
            out_dir,
            fit_source=train_source,
            save_checkpoint=True,
        )
        return {
            "final_step": self.step_count,
            "device": str(self.device),
            "using_pretrained_teachers": self.teachers.using_pretrained,
            "last_metrics": last_metrics,
            "conformal_summary": val_summary,
            "checkpoint": str(out_dir / "checkpoint_latest.pt"),
        }

    @torch.no_grad()
    def _collect_conformal_features(
        self,
        source: _DirectoryOrSyntheticBatchSource,
        num_batches: int,
    ) -> Dict[str, object]:
        """Run student + frozen teachers on `num_batches` batches of `source` (eval mode, no grad)."""
        z_raw_a_all: List[torch.Tensor] = []
        z_raw_b_all: List[torch.Tensor] = []
        z_shared_a_all: List[torch.Tensor] = []
        z_shared_b_all: List[torch.Tensor] = []
        emb_a_all: Dict[str, List[torch.Tensor]] = {k: [] for k in self.teachers.teacher_dims}
        emb_b_all: Dict[str, List[torch.Tensor]] = {k: [] for k in self.teachers.teacher_dims}
        logits_all: Dict[str, List[torch.Tensor]] = {k: [] for k in self.teachers.teacher_dims}
        errors_all: List[float] = []
        pats_all: List[str] = []

        for _ in range(max(1, int(num_batches))):
            batch = source.next_batch(self.device)
            he_crops: torch.Tensor = batch["he_crops"]  # type: ignore[assignment]
            dry_a: torch.Tensor = batch["dry_view_a"]  # type: ignore[assignment]
            dry_b: torch.Tensor = batch["dry_view_b"]  # type: ignore[assignment]
            pat_ids: List[str] = batch["patient_ids"]  # type: ignore[assignment]

            use_amp_val = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            amp_dtype_val = torch.bfloat16 if use_amp_val else torch.float32
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=amp_dtype_val,
                enabled=use_amp_val,
            ):
                t_targets = self.teachers(he_crops)
                out_a = self.student(dry_a)
                out_b = self.student(dry_b)

            z_raw_a_all.append(out_a["z_raw"].float().cpu())  # type: ignore[union-attr]
            z_raw_b_all.append(out_b["z_raw"].float().cpu())  # type: ignore[union-attr]
            z_shared_a_all.append(out_a["z_shared"].float().cpu())  # type: ignore[union-attr]
            z_shared_b_all.append(out_b["z_shared"].float().cpu())  # type: ignore[union-attr]
            for k in logits_all:
                logits_all[k].append(out_a["teacher_logits"][k].float().cpu())  # type: ignore[index]
                emb_a_all[k].append(out_a["teacher_embeddings"][k].float().cpu())  # type: ignore[index]
                emb_b_all[k].append(out_b["teacher_embeddings"][k].float().cpu())  # type: ignore[index]

            # Multi-teacher mean cross-modal representation error in [0, 1] across ALL active teachers
            per_t_errs: List[torch.Tensor] = []
            for t_key, t_vec in t_targets.items():
                su = F.normalize(out_a["teacher_embeddings"][t_key].float(), p=2, dim=-1)  # type: ignore[index]
                tu = F.normalize(t_vec.float(), p=2, dim=-1)
                per_t_errs.append((0.5 * (1.0 - (su * tu).sum(dim=-1))).clamp(0.0, 1.0))
            cos_err = torch.stack(per_t_errs, dim=0).mean(dim=0)
            errors_all.extend(cos_err.cpu().tolist())
            pats_all.extend(pat_ids)

        return {
            "z_raw_a": torch.cat(z_raw_a_all, dim=0),
            "z_raw_b": torch.cat(z_raw_b_all, dim=0),
            "z_shared_a": torch.cat(z_shared_a_all, dim=0),
            "z_shared_b": torch.cat(z_shared_b_all, dim=0),
            "emb_a": {k: torch.cat(v, dim=0) for k, v in emb_a_all.items()},
            "emb_b": {k: torch.cat(v, dim=0) for k, v in emb_b_all.items()},
            "logits": {k: torch.cat(v, dim=0) for k, v in logits_all.items()},
            "errors": errors_all,
            "patient_ids": pats_all,
        }

    @torch.no_grad()
    def calibrate_validation_conformal(
        self,
        val_source: _DirectoryOrSyntheticBatchSource,
        out_dir: Path,
        *,
        fit_source: Optional[_DirectoryOrSyntheticBatchSource] = None,
        save_checkpoint: bool = True,
        num_val_batches: Optional[int] = None,
        test_source: Optional[_DirectoryOrSyntheticBatchSource] = None,
        num_test_batches: Optional[int] = None,
        summary_filename: str = "val_conformal_summary.json",
        use_classifier_jsd: bool = False,
    ) -> Dict[str, object]:
        """Patient-disjoint DELTA debiasing + `CALIFUSE-CRC` calibration on `val` (& optional `test`).

        Fixes three methodological pitfalls:
        1. **Patient-disjoint score fitting**: When `fit_source` (`train` split) is supplied, DELTA
           counterfactual SVD and the OOD orthogonal subspace are fit exclusively on `fit_source`
           (zero patient overlap with `val`, keeping 100% of `val` patients for CRC calibration).
           Without `fit_source`, splits strictly by patient IDs when >= 4 val patients exist.
        2. **Pre/post-DELTA symmetry**: Installs the DELTA nuisance basis BEFORE running both
           `val` calibration and `test` evaluation so `errors`, `teacher_embeddings`, and `z_shared`
           come from the exact same post-DELTA forward pass. Restores original student buffers in
           `finally` whenever `save_checkpoint=False` (non-destructive periodic/offline eval).
        3. **No untrained-classifier JSD noise**: `califuse_classifiers` receive zero supervised
           labels during Stage-1 pretraining; by default (`use_classifier_jsd=False`), sets
           `w_jsd=0.0` and uses orthogonal subspace OOD + multi-teacher counterfactual dispersion.
        """
        was_training = (self.student.training, self.mil_head.training)
        orig_delta_basis = self.student.delta_nuisance_basis.detach().clone()
        orig_delta_active = self.student.delta_basis_active.detach().clone()
        self.student.eval()
        self.mil_head.eval()
        try:
            n_batches = (
                int(num_val_batches)
                if num_val_batches is not None
                else (2 if self.cfg.smoke_test else 8)
            )
            score_fit_patient_disjoint = False
            score_fit_origin = "val_in_sample"

            if fit_source is not None:
                # Step 1: Fit DELTA basis strictly on patient-disjoint fit_source (e.g. train split)
                fit_raw = self._collect_conformal_features(fit_source, n_batches)
                fit_z_raw_a: torch.Tensor = fit_raw["z_raw_a"]  # type: ignore[assignment]
                fit_z_raw_b: torch.Tensor = fit_raw["z_raw_b"]  # type: ignore[assignment]
                fit_pats = set(str(p) for p in fit_raw["patient_ids"])  # type: ignore[arg-type]
                n_fit = int(fit_z_raw_a.shape[0])

                delta_basis = fit_delta_counterfactual_basis(
                    fit_z_raw_a,
                    fit_z_raw_b,
                    rank=min(self.student.delta_rank, max(1, n_fit // 2)),
                )
                self.student.set_delta_nuisance_basis(delta_basis.to(self.device))
                if save_checkpoint:
                    self.save_checkpoint(out_dir / "checkpoint_latest.pt")

                # Step 2: Fit OOD subspace on post-DELTA fit_source embeddings
                z_fit_clean = self.student.apply_delta_debiasing(fit_z_raw_a.to(self.device)).cpu()

                # Step 3: Collect val calibration features AFTER DELTA is active (symmetric with test!)
                cal_feats = self._collect_conformal_features(val_source, n_batches)
                cal_z_a: torch.Tensor = cal_feats["z_shared_a"]  # type: ignore[assignment]
                cal_z_b: torch.Tensor = cal_feats["z_shared_b"]  # type: ignore[assignment]
                cal_emb_a: Dict[str, torch.Tensor] = cal_feats["emb_a"]  # type: ignore[assignment]
                cal_emb_b: Dict[str, torch.Tensor] = cal_feats["emb_b"]  # type: ignore[assignment]
                cal_logits: Dict[str, torch.Tensor] = cal_feats["logits"]  # type: ignore[assignment]
                cal_errors: List[float] = cal_feats["errors"]  # type: ignore[assignment]
                cal_pats: List[str] = cal_feats["patient_ids"]  # type: ignore[assignment]
                score_fit_patient_disjoint = len(fit_pats.intersection(set(cal_pats))) == 0
                score_fit_origin = "fit_source"
                n_val_total = int(cal_z_a.shape[0])
            else:
                # No external fit_source: collect val features, split strictly by patient IDs if possible
                pre_feats = self._collect_conformal_features(val_source, n_batches)
                z_raw_a_all: torch.Tensor = pre_feats["z_raw_a"]  # type: ignore[assignment]
                z_raw_b_all: torch.Tensor = pre_feats["z_raw_b"]  # type: ignore[assignment]
                pats_all: List[str] = pre_feats["patient_ids"]  # type: ignore[assignment]
                uniq_pats = sorted(set(pats_all))
                n_val_total = int(z_raw_a_all.shape[0])

                fit_idx: List[int]
                cal_idx: List[int]
                if len(uniq_pats) >= 4:
                    fit_pat_set = set(uniq_pats[: max(1, len(uniq_pats) // 3)])
                    fit_idx = [i for i, p in enumerate(pats_all) if p in fit_pat_set]
                    cal_idx = [i for i, p in enumerate(pats_all) if p not in fit_pat_set]
                    if len(fit_idx) >= 4 and len(cal_idx) >= 2:
                        score_fit_patient_disjoint = True
                        score_fit_origin = "val_patient_split"
                    else:
                        fit_idx = list(range(n_val_total))
                        cal_idx = list(range(n_val_total))
                else:
                    fit_idx = list(range(n_val_total))
                    cal_idx = list(range(n_val_total))

                n_fit = len(fit_idx)
                delta_basis = fit_delta_counterfactual_basis(
                    z_raw_a_all[fit_idx],
                    z_raw_b_all[fit_idx],
                    rank=min(self.student.delta_rank, max(1, n_fit // 2)),
                )
                self.student.set_delta_nuisance_basis(delta_basis.to(self.device))
                if save_checkpoint:
                    self.save_checkpoint(out_dir / "checkpoint_latest.pt")

                z_fit_clean = self.student.apply_delta_debiasing(z_raw_a_all[fit_idx].to(self.device)).cpu()
                # Re-collect val post-DELTA so calibration & test are strictly symmetric
                post_feats = self._collect_conformal_features(val_source, n_batches)
                if score_fit_patient_disjoint:
                    post_pats: List[str] = post_feats["patient_ids"]  # type: ignore[assignment]
                    fit_pat_set_v = {pats_all[i] for i in fit_idx}
                    post_cal_idx = [i for i, p in enumerate(post_pats) if p not in fit_pat_set_v]
                    if len(post_cal_idx) < 2:
                        post_cal_idx = list(range(len(post_pats)))
                        score_fit_patient_disjoint = False
                        score_fit_origin = "val_in_sample"
                else:
                    post_cal_idx = list(range(len(post_feats["patient_ids"])))  # type: ignore[arg-type]

                cal_z_a = post_feats["z_shared_a"][post_cal_idx]  # type: ignore[index]
                cal_z_b = post_feats["z_shared_b"][post_cal_idx]  # type: ignore[index]
                cal_emb_a = {k: v[post_cal_idx] for k, v in post_feats["emb_a"].items()}  # type: ignore[union-attr]
                cal_emb_b = {k: v[post_cal_idx] for k, v in post_feats["emb_b"].items()}  # type: ignore[union-attr]
                cal_logits = {k: v[post_cal_idx] for k, v in post_feats["logits"].items()}  # type: ignore[union-attr]
                cal_errors = [post_feats["errors"][i] for i in post_cal_idx]  # type: ignore[index]
                cal_pats = [post_feats["patient_ids"][i] for i in post_cal_idx]  # type: ignore[index]

            gate = CalifuseConformalGate(
                w_jsd=0.45 if use_classifier_jsd else 0.0,
                w_orth=0.35 if use_classifier_jsd else 0.60,
                w_disp=0.20 if use_classifier_jsd else 0.40,
                subspace_dim=min(16, max(2, n_fit // 2)),
            )
            gate.fit_ood_subspace(z_fit_clean)
            scores = gate.compute_nonconformity_score(
                z_shared=cal_z_a,
                teacher_logits=cal_logits if use_classifier_jsd else None,
                z_counterfactual_view=cal_z_b,
                teacher_embeddings=cal_emb_a,
                teacher_embeddings_cf=cal_emb_b,
            )
            summary: Dict[str, object] = dict(
                gate.calibrate_patient_clusters(
                    scores=scores.numpy().tolist(),
                    errors=cal_errors,
                    patient_ids=cal_pats,
                    alpha=self.cfg.conformal_alpha,
                )
            )
            summary.update(
                {
                    "step": int(self.step_count),
                    "score_fit_disjoint": bool(score_fit_patient_disjoint),
                    "score_fit_patient_disjoint": bool(score_fit_patient_disjoint),
                    "score_fit_origin": score_fit_origin,
                    "post_delta_symmetric": True,
                    "jsd_mode": "trained_classifiers" if use_classifier_jsd else "disabled_untrained_classifiers",
                    "num_score_fit_samples": int(n_fit),
                    "num_val_samples": int(n_val_total),
                    "num_val_batches": int(n_batches),
                    "val_data_source": "real" if val_source.he_files else "synthetic_phantom",
                    "val_bridge_note": "synthetic_stainblind_he_to_dry_bridge_proxy",
                    "loss_teachers": sorted(self.teachers.teacher_dims.keys()),
                    "using_pretrained_teachers": dict(self.teachers.using_pretrained),
                    "all_teachers_pretrained": bool(all(self.teachers.using_pretrained.values())),
                    "loss_definition": "mean_over_teachers(0.5*(1-cos(student_emb, frozen_HE_teacher_emb))) in [0,1]",
                }
            )

            if test_source is not None:
                n_tb = int(num_test_batches) if num_test_batches is not None else n_batches
                t_feats = self._collect_conformal_features(test_source, n_tb)
                t_scores = gate.compute_nonconformity_score(
                    z_shared=t_feats["z_shared_a"],  # type: ignore[arg-type]
                    teacher_logits=t_feats["logits"] if use_classifier_jsd else None,  # type: ignore[arg-type]
                    z_counterfactual_view=t_feats["z_shared_b"],  # type: ignore[arg-type]
                    teacher_embeddings=t_feats["emb_a"],  # type: ignore[arg-type]
                    teacher_embeddings_cf=t_feats["emb_b"],  # type: ignore[arg-type]
                )
                test_eval = dict(
                    gate.evaluate_heldout_patients(
                        scores=t_scores.numpy().tolist(),
                        errors=t_feats["errors"],  # type: ignore[arg-type]
                        patient_ids=t_feats["patient_ids"],  # type: ignore[arg-type]
                    )
                )
                test_eval["test_data_source"] = "real" if test_source.he_files else "synthetic_phantom"
                test_eval["num_test_samples"] = int(len(t_feats["errors"]))  # type: ignore[arg-type]
                summary["heldout_test"] = test_eval

            out_dir.mkdir(parents=True, exist_ok=True)
            summary_path = out_dir / summary_filename
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary
        finally:
            if not save_checkpoint:
                self.student.delta_nuisance_basis.copy_(orig_delta_basis)
                self.student.delta_basis_active.copy_(orig_delta_active)
            self.student.train(was_training[0])
            self.mil_head.train(was_training[1])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track C (DryBridge-MRL + CALIFUSE-CRC) Stain-Free Foundation Alignment Trainer"
    )
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--patient-manifest", type=str, default="")
    parser.add_argument("--overlap-manifest", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="./runs/track_c_foundation")
    parser.add_argument("--variant", type=str, default="small", choices=["tiny", "small", "base"])
    parser.add_argument(
        "--teachers",
        type=str,
        default="kaiko_vitb8,ctranspath",
        help="Comma-separated open frozen PFM teachers (Phikon-v2 banned by LAW-04)",
    )
    parser.add_argument("--no-pretrained-teachers", action="store_true")
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--conformal-alpha", type=float, default=0.10)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--val-every", type=int, default=0, help="Run periodic non-destructive val conformal eval every N steps (0=end only)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def run_track_c_cli(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    args = build_arg_parser().parse_args(argv)
    teacher_tuple = tuple(t.strip() for t in args.teachers.split(",") if t.strip())
    cfg = TrackCConfig(
        data_root=args.data_root,
        patient_manifest=args.patient_manifest,
        overlap_manifest=args.overlap_manifest,
        out_dir=args.out_dir,
        variant="tiny" if args.smoke_test else args.variant,
        teachers=teacher_tuple,
        pretrained_teachers=not args.no_pretrained_teachers,
        crop_size=64 if args.smoke_test and args.crop_size == 224 else args.crop_size,
        batch_size=4 if args.smoke_test and args.batch_size == 16 else args.batch_size,
        iters=2 if args.smoke_test and args.iters == 2000 else args.iters,
        lr=args.lr,
        conformal_alpha=args.conformal_alpha,
        log_every=args.log_every,
        save_every=args.save_every,
        val_every=args.val_every,
        seed=args.seed,
        smoke_test=bool(args.smoke_test),
        resume=args.resume,
    )
    trainer = TrackCTrainer(cfg)
    result = trainer.train()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_track_c_cli()
