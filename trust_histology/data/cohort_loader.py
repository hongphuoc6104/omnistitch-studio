"""Patient-disjoint 35/5/6 cohort loader, native 1:1 focus metrics & Beer-Lambert OD helpers.

Engineering invariants enforced throughout this module:
- **Zero Patient Leakage**: Patient-level disjoint ``35 train / 5 val / 6 test`` splits
  indexed strictly by anonymized UIDs (``PAT_01..PAT_46``) or 12-hex SHA-256 hashes.
- **Native 1:1 Focus Sharpness**: ``compute_native_laplacian_variance`` operates strictly
  on raw native-resolution sensor pixels with zero downsampling or interpolation.
- **Beer-Lambert Stain Fidelity**: FP32/FP64 optical-density conversions, closed-form
  2-stain non-negative least-squares ``(C_H, C_E)`` unmixing calibrated to empirical
  CTUMP MKTV8 brightfield H&E stain vectors, stray-light OD ceilings, and intrinsic
  hemoglobin Q-band signal extraction (``Δ_heme``) for unstained brightfield red blood cells.
- **Workspace Path Containment**: Every disk read resolves through ``resolve_contained_path``
  rejecting path traversal (``..``), escaping symlinks, and non-image extensions.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from unpaired_virtual_he.inference.background import (
    compute_adaptive_tissue_glass_masks,
    estimate_background_transmittance,
)

# Valid brightfield pathology image formats (never source code / configs)
VALID_IMAGE_EXTS: Tuple[str, ...] = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")

# Empirical CTUMP MKTV8 unit-norm Beer-Lambert H&E optical density basis vectors:
# row 0 = Hematoxylin (v_H), row 1 = Eosin (v_E)
CTUMP_10X_HE_VECTORS: np.ndarray = np.asarray(
    [
        [0.6545, 0.6515, 0.3837],
        [0.2141, 0.9750, 0.0588],
    ],
    dtype=np.float64,
)
CTUMP_4X_HE_VECTORS: np.ndarray = np.asarray(
    [
        [0.6872, 0.6128, 0.3902],
        [0.1515, 0.9877, 0.0376],
    ],
    dtype=np.float64,
)

# Stray-light optical density ceiling (R, G, B) observed in dense folded brightfield CMOS crops
DEFAULT_STRAY_LIGHT_OD_CEILING: Tuple[float, float, float] = (1.860, 1.667, 1.860)

DEFAULT_SPLIT_COUNTS: Dict[str, int] = {"train": 35, "val": 5, "test": 6}


# =============================================================================
# 1. Path Containment & Zero-Leakage Cohort Manifest Utilities
# =============================================================================
def resolve_contained_path(
    root_dir: Union[str, Path],
    rel_or_abs_path: Union[str, Path],
    *,
    require_image_ext: bool = False,
) -> Path:
    """Resolve ``rel_or_abs_path`` strictly inside ``root_dir``.

    Rejects path traversal (``..``), symlinks escaping ``root_dir``, and (when requested)
    disallowed non-image extensions.
    """
    root = Path(root_dir).resolve()
    raw = Path(rel_or_abs_path)
    if ".." in raw.parts:
        raise ValueError(f"Path traversal ('..') rejected: {rel_or_abs_path!r}")
    candidate = raw if raw.is_absolute() else (root / raw)
    # Check symlink target before resolving final path
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Path {rel_or_abs_path!r} resolves outside root directory {str(root)!r}"
        ) from exc
    if require_image_ext and resolved.suffix.lower() not in VALID_IMAGE_EXTS:
        raise ValueError(
            f"Unsupported image extension {resolved.suffix!r}; allowed: {VALID_IMAGE_EXTS}"
        )
    return resolved


def assert_patient_disjoint(
    train_ids: Iterable[str],
    val_ids: Iterable[str],
    test_ids: Iterable[str],
) -> None:
    """Assert strict zero patient leakage across train/val/test splits."""
    tr = {str(p).strip() for p in train_ids if str(p).strip()}
    va = {str(p).strip() for p in val_ids if str(p).strip()}
    te = {str(p).strip() for p in test_ids if str(p).strip()}

    overlap_tr_va = tr & va
    overlap_tr_te = tr & te
    overlap_va_te = va & te
    if overlap_tr_va or overlap_tr_te or overlap_va_te:
        raise ValueError(
            "Patient leakage detected across splits: "
            f"train∩val={sorted(overlap_tr_va)}, "
            f"train∩test={sorted(overlap_tr_te)}, "
            f"val∩test={sorted(overlap_va_te)}"
        )


@dataclass(frozen=True)
class PatientRecord:
    """Anonymized per-patient metadata entry (zero raw clinical identifiers)."""

    patient_uid: str
    patient_hash: str
    split: str
    subrole: str = "standard"
    has_4x_unstained: bool = True
    has_4x_he: bool = True
    has_10x_unstained: bool = True
    has_10x_he: bool = True
    n_frames_10x_unstained: int = 0
    n_frames_10x_he: int = 0
    n_frames_4x_unstained: int = 0
    n_frames_4x_he: int = 0

    @property
    def is_bilateral_10x(self) -> bool:
        return self.has_10x_unstained and self.has_10x_he

    @property
    def is_bilateral_4x(self) -> bool:
        return self.has_4x_unstained and self.has_4x_he


@dataclass
class CohortManifest:
    """Patient-disjoint cohort registry enforcing the canonical 35/5/6 split."""

    schema_version: str
    split_seed: int
    patients: List[PatientRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        seen_uids = set()
        seen_hashes = set()
        by_split: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
        for rec in self.patients:
            if rec.split not in by_split:
                raise ValueError(f"Unknown split {rec.split!r} for patient {rec.patient_uid!r}")
            if rec.patient_uid in seen_uids:
                raise ValueError(f"Duplicate patient_uid: {rec.patient_uid!r}")
            if rec.patient_hash in seen_hashes:
                raise ValueError(f"Duplicate patient_hash: {rec.patient_hash!r}")
            seen_uids.add(rec.patient_uid)
            seen_hashes.add(rec.patient_hash)
            by_split[rec.split].append(rec.patient_uid)
        assert_patient_disjoint(by_split["train"], by_split["val"], by_split["test"])

    def patients_for_split(self, split: str) -> List[PatientRecord]:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Split must be one of 'train', 'val', 'test'; got {split!r}")
        return [p for p in self.patients if p.split == split]

    def split_counts(self) -> Dict[str, int]:
        counts = {"train": 0, "val": 0, "test": 0}
        for rec in self.patients:
            counts[rec.split] += 1
        return counts

    def hash_to_split(self) -> Dict[str, str]:
        return {rec.patient_hash: rec.split for rec in self.patients}

    def uid_to_split(self) -> Dict[str, str]:
        return {rec.patient_uid: rec.split for rec in self.patients}


def load_cohort_manifest(manifest_path: Union[str, Path]) -> CohortManifest:
    """Load and validate an anonymized ``ctup_cohort_manifest.json`` file."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    schema_version = str(raw.get("schema_version", "ctup_cohort_manifest_v1.0"))
    split_seed = int(raw.get("split_seed", 2026))
    hash_to_split = raw.get("hash_to_split", {})
    hash_to_subrole = raw.get("hash_to_subrole", {})

    records: List[PatientRecord] = []
    raw_patients = raw.get("patients", [])
    if isinstance(raw_patients, list) and raw_patients:
        for idx, item in enumerate(raw_patients, start=1):
            p_hash = str(
                item.get("folder_code_sha256_12")
                or item.get("patient_hash")
                or item.get("hash")
                or item.get("sha256_12")
                or hashlib.sha256(f"PAT_{idx:02d}".encode("utf-8")).hexdigest()[:12]
            )
            p_uid = str(item.get("patient_uid") or item.get("uid") or f"PAT_{idx:02d}")
            split = str(item.get("split") or hash_to_split.get(p_hash, "train"))
            subrole = str(
                item.get("split_subrole")
                or item.get("subrole")
                or hash_to_subrole.get(p_hash, "standard")
            )
            mag4 = item.get("4X") if isinstance(item.get("4X"), Mapping) else {}
            mag10 = item.get("10X") if isinstance(item.get("10X"), Mapping) else {}
            n_4x_tho = int(
                mag4.get("tho_unique_frames", item.get("n_4x_tho", item.get("n_frames_4x_unstained", 0)))
            )
            n_4x_he = int(
                mag4.get("he_unique_frames", item.get("n_4x_he", item.get("n_frames_4x_he", 0)))
            )
            n_10x_tho = int(
                mag10.get("tho_unique_frames", item.get("n_10x_tho", item.get("n_frames_10x_unstained", 0)))
            )
            n_10x_he = int(
                mag10.get("he_unique_frames", item.get("n_10x_he", item.get("n_frames_10x_he", 0)))
            )
            records.append(
                PatientRecord(
                    patient_uid=p_uid,
                    patient_hash=p_hash,
                    split=split,
                    subrole=subrole,
                    has_4x_unstained=bool(item.get("has_4x_unstained", n_4x_tho > 0)),
                    has_4x_he=bool(item.get("has_4x_he", n_4x_he > 0)),
                    has_10x_unstained=bool(item.get("has_10x_unstained", n_10x_tho > 0)),
                    has_10x_he=bool(item.get("has_10x_he", n_10x_he > 0)),
                    n_frames_10x_unstained=n_10x_tho,
                    n_frames_10x_he=n_10x_he,
                    n_frames_4x_unstained=n_4x_tho,
                    n_frames_4x_he=n_4x_he,
                )
            )
    elif isinstance(hash_to_split, Mapping) and hash_to_split:
        for idx, (p_hash, split) in enumerate(sorted(hash_to_split.items()), start=1):
            records.append(
                PatientRecord(
                    patient_uid=f"PAT_{idx:02d}",
                    patient_hash=str(p_hash),
                    split=str(split),
                    subrole=str(hash_to_subrole.get(p_hash, "standard")),
                )
            )
    else:
        raise ValueError(f"Cohort manifest at {path} contains no patient records")

    return CohortManifest(schema_version=schema_version, split_seed=split_seed, patients=records)


def build_synthetic_cohort_manifest(
    n_train: int = 35,
    n_val: int = 5,
    n_test: int = 6,
    seed: int = 2026,
) -> CohortManifest:
    """Build a deterministic anonymized 35/5/6 cohort manifest for CI and smoke testing."""
    total = int(n_train) + int(n_val) + int(n_test)
    splits = ["train"] * int(n_train) + ["val"] * int(n_val) + ["test"] * int(n_test)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(total)
    records: List[PatientRecord] = []
    for pos, idx in enumerate(perm):
        uid = f"PAT_{int(pos) + 1:02d}"
        p_hash = hashlib.sha256(f"synthetic_{seed}_{uid}".encode("utf-8")).hexdigest()[:12]
        split = splits[int(idx)]
        subrole = "train_core_bilateral" if split == "train" else f"{split}_bilateral"
        records.append(
            PatientRecord(
                patient_uid=uid,
                patient_hash=p_hash,
                split=split,
                subrole=subrole,
                n_frames_10x_unstained=12,
                n_frames_10x_he=10,
                n_frames_4x_unstained=4,
                n_frames_4x_he=4,
            )
        )
    return CohortManifest(
        schema_version="ctup_cohort_manifest_synthetic_v1",
        split_seed=int(seed),
        patients=records,
    )


# =============================================================================
# 2. Native 1:1 Sensor Focus Sharpness (AGENTS.md Invariant #2)
# =============================================================================
def compute_native_laplacian_variance(
    rgb: np.ndarray,
    tissue_mask: Optional[np.ndarray] = None,
    *,
    mask_threshold: float = 0.5,
) -> float:
    """Compute native 1:1 sensor focus sharpness ``Var(∇²I)`` with ZERO downsampling.

    Args:
        rgb: Native sensor RGB array ``(H, W, 3)`` (uint8 ``[0, 255]`` or float ``[0, 1]``)
            or grayscale ``(H, W)``. Never resized or interpolated prior to Laplacian.
        tissue_mask: Optional binary/soft ``(H, W)`` mask restricting variance computation
            to tissue pixels so open clear glass does not bias the sharpness reading.
        mask_threshold: Threshold applied when ``tissue_mask`` is provided.

    Returns:
        Non-negative float64 Laplacian variance on native sensor scale ``[0, 255]``.
    """
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.dtype == np.uint8:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float64)
        else:
            f = arr.astype(np.float64)
            if f.size > 0 and float(np.nanmax(f)) <= 1.5:
                f = np.clip(f, 0.0, 1.0) * 255.0
            gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    elif arr.ndim == 2:
        gray = arr.astype(np.float64)
        if arr.dtype != np.uint8 and gray.size > 0 and float(np.nanmax(gray)) <= 1.5:
            gray = np.clip(gray, 0.0, 1.0) * 255.0
    else:
        raise ValueError(f"Expected (H, W, 3) or (H, W) native sensor array, got {arr.shape}")

    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    if tissue_mask is not None:
        m = np.asarray(tissue_mask, dtype=np.float64)
        if m.shape != gray.shape:
            raise ValueError(
                f"tissue_mask shape {m.shape} must match native image shape {gray.shape}"
            )
        sel = m >= float(mask_threshold)
        if int(np.sum(sel)) >= 16:
            return float(np.var(lap[sel]))
    return float(np.var(lap))


# =============================================================================
# 3. Beer-Lambert Optical Density & Intrinsic Heme Helpers (AGENTS.md Invariant #4)
# =============================================================================
def _normalize_stain_matrix(stain_matrix: np.ndarray) -> np.ndarray:
    mat = np.asarray(stain_matrix, dtype=np.float64)
    if mat.shape != (2, 3):
        raise ValueError(f"Expected (2, 3) H&E stain matrix, got {mat.shape}")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Stain basis vectors must have non-zero norm")
    return mat / norms


def rgb_to_optical_density(
    rgb: Union[np.ndarray, torch.Tensor],
    *,
    i0: Union[float, np.ndarray, torch.Tensor] = 1.0,
    eps: float = 1e-4,
) -> Union[np.ndarray, torch.Tensor]:
    """Convert brightfield RGB to base-10 Beer-Lambert optical density ``-log10(I / I0)``."""
    if isinstance(rgb, torch.Tensor):
        x = rgb.float()
        if x.numel() > 0 and float(x.max().item()) > 1.5:
            x = x / 255.0
        ref = torch.as_tensor(i0, dtype=torch.float32, device=x.device).clamp_min(eps)
        trans = (x / ref).clamp(min=eps, max=1.0)
        return -torch.log10(trans)

    arr = np.asarray(rgb, dtype=np.float32)
    if arr.size > 0 and float(np.nanmax(arr)) > 1.5:
        arr = arr / 255.0
    ref_np = np.maximum(np.asarray(i0, dtype=np.float32), float(eps))
    trans_np = np.clip(arr / ref_np, float(eps), 1.0)
    return (-np.log10(trans_np)).astype(np.float32)


def optical_density_to_rgb(
    od: Union[np.ndarray, torch.Tensor],
    *,
    i0: Union[float, np.ndarray, torch.Tensor] = 1.0,
) -> Union[np.ndarray, torch.Tensor]:
    """Convert base-10 Beer-Lambert optical density back to RGB transmittance ``I0 * 10^(-OD)``."""
    if isinstance(od, torch.Tensor):
        d = od.float().clamp_min(0.0)
        ref = torch.as_tensor(i0, dtype=torch.float32, device=d.device)
        return (ref * torch.pow(10.0, -d)).clamp(0.0, 1.0)

    d_np = np.maximum(np.asarray(od, dtype=np.float32), 0.0)
    ref_np = np.asarray(i0, dtype=np.float32)
    return np.clip(ref_np * np.power(10.0, -d_np), 0.0, 1.0).astype(np.float32)


def apply_stray_light_od_ceiling(
    od: Union[np.ndarray, torch.Tensor],
    ceiling: Tuple[float, float, float] = DEFAULT_STRAY_LIGHT_OD_CEILING,
    *,
    channel_dim: int = -1,
) -> Union[np.ndarray, torch.Tensor]:
    """Clamp Beer-Lambert optical density to physical brightfield CMOS stray-light ceilings."""
    if isinstance(od, torch.Tensor):
        c = torch.tensor(ceiling, dtype=od.dtype, device=od.device)
        shape = [1] * od.ndim
        shape[channel_dim] = 3
        return torch.minimum(od.clamp_min(0.0), c.view(*shape))

    arr = np.maximum(np.asarray(od, dtype=np.float32), 0.0)
    c_np = np.asarray(ceiling, dtype=np.float32)
    shape_np = [1] * arr.ndim
    shape_np[channel_dim] = 3
    return np.minimum(arr, c_np.reshape(shape_np)).astype(np.float32)


def unmix_he_concentrations(
    od_rgb: np.ndarray,
    stain_matrix: np.ndarray = CTUMP_10X_HE_VECTORS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form 2-variable NNLS Beer-Lambert H&E unmixing on ``(..., 3)`` OD arrays.

    Returns:
        ``(c_h, c_e, od_residual)`` where ``c_h >= 0`` is Hematoxylin concentration,
        ``c_e >= 0`` is Eosin concentration, and ``od_residual`` is the Euclidean
        off-cone optical-density residual (sensitive to 3rd-chromophore pigments/glare).
    """
    od = np.maximum(np.asarray(od_rgb, dtype=np.float64), 0.0)
    if od.ndim < 1 or od.shape[-1] != 3:
        raise ValueError(f"Expected (..., 3) OD array, got {od.shape}")
    v = _normalize_stain_matrix(stain_matrix)  # (2, 3)
    v_h, v_e = v[0], v[1]

    # Gram matrix G = V V^T with unit diagonal (g11 = g22 = 1, g12 = v_h . v_e)
    g12 = float(np.dot(v_h, v_e))
    det = max(1.0 - g12 * g12, 1e-10)

    b1 = np.tensordot(od, v_h, axes=([-1], [0]))
    b2 = np.tensordot(od, v_e, axes=([-1], [0]))

    # Unconstrained 2x2 least squares solution
    c_h = (b1 - g12 * b2) / det
    c_e = (b2 - g12 * b1) / det

    # Active-set KKT projection onto the non-negative orthant (c_h >= 0, c_e >= 0)
    neg_h = c_h < 0.0
    neg_e = c_e < 0.0
    both_neg = neg_h & neg_e

    # Candidate 1: c_h = 0, c_e = max(0, b2)
    only_h_neg = neg_h & (~neg_e)
    c_h = np.where(only_h_neg, 0.0, c_h)
    c_e = np.where(only_h_neg, np.maximum(b2, 0.0), c_e)

    # Candidate 2: c_e = 0, c_h = max(0, b1)
    only_e_neg = neg_e & (~neg_h)
    c_h = np.where(only_e_neg, np.maximum(b1, 0.0), c_h)
    c_e = np.where(only_e_neg, 0.0, c_e)

    # Candidate 3: both negative -> compare boundary projections
    c_h_cand = np.maximum(b1, 0.0)
    c_e_cand = np.maximum(b2, 0.0)
    pick_h = c_h_cand >= c_e_cand
    c_h = np.where(both_neg, np.where(pick_h, c_h_cand, 0.0), c_h)
    c_e = np.where(both_neg, np.where(pick_h, 0.0, c_e_cand), c_e)

    c_h = np.maximum(c_h, 0.0)
    c_e = np.maximum(c_e, 0.0)

    recon = c_h[..., None] * v_h + c_e[..., None] * v_e
    residual = np.linalg.norm(od - recon, axis=-1)
    return c_h.astype(np.float32), c_e.astype(np.float32), residual.astype(np.float32)


def compute_heme_qband_channel(
    rgb_unstained: np.ndarray,
    l_bg: Optional[np.ndarray] = None,
    *,
    eps: float = 1e-4,
) -> np.ndarray:
    """Extract intrinsic hemoglobin Q-band signal ``Δ_heme`` from unstained brightfield RGB.

    Unstained extravasated red blood cells absorb strongly in the blue/green Soret & Q-band
    (540–580 nm) relative to red transmittance:
        ``Δ_heme = max(0, OD_G - OD_R) + 0.5 * max(0, OD_B - OD_R)``
    providing a physical anti-hallucination anchor against painting anucleate RBCs purple
    as pseudo-lymphocytes (``HC-04``).
    """
    arr = np.asarray(rgb_unstained, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {arr.shape}")
    if arr.size > 0 and float(np.nanmax(arr)) > 1.5:
        arr = arr / 255.0
    if l_bg is None:
        bg = estimate_background_transmittance(arr)
    else:
        bg = np.asarray(l_bg, dtype=np.float32)
    if bg.ndim == 2:
        bg = bg[..., None]
    od = rgb_to_optical_density(arr, i0=bg, eps=eps)
    delta_gr = np.maximum(od[..., 1] - od[..., 0], 0.0)
    delta_br = np.maximum(od[..., 2] - od[..., 0], 0.0)
    return (delta_gr + 0.5 * delta_br).astype(np.float32)


# =============================================================================
# 4. Patient-Disjoint PyTorch Dataset (Memory-Safe Crop Sampling)
# =============================================================================
def _read_image_rgb_u8(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _generate_synthetic_histology_crop(
    crop_size: int,
    rng: np.random.Generator,
    domain: str = "unstained",
) -> np.ndarray:
    """Generate a lightweight synthetic brightfield crop for CPU smoke tests."""
    h = w = int(crop_size)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vignette = 1.0 - 0.12 * (((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2)

    if domain == "he":
        img = np.ones((h, w, 3), dtype=np.float32) * 0.90 * vignette[..., None]
        # Synthetic eosinophilic gland rings and basophilic nuclei
        n_glands = int(rng.integers(2, 5))
        for _ in range(n_glands):
            cy = float(rng.uniform(0.2 * h, 0.8 * h))
            cx = float(rng.uniform(0.2 * w, 0.8 * w))
            rad = float(rng.uniform(0.10 * h, 0.22 * h))
            dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            ring = (dist >= rad * 0.55) & (dist <= rad)
            img[ring] = np.array([0.82, 0.45, 0.72], dtype=np.float32)
        n_nuc = int(rng.integers(12, 26))
        for _ in range(n_nuc):
            cy = float(rng.uniform(8, h - 8))
            cx = float(rng.uniform(8, w - 8))
            rad = float(rng.uniform(2.5, 5.5))
            dist = (yy - cy) ** 2 + (xx - cx) ** 2
            img[dist <= rad * rad] = np.array([0.28, 0.20, 0.55], dtype=np.float32)
    else:
        # Unstained brightfield: gray glass ~0.68 with scattering rings + subtle heme cue
        img = np.ones((h, w, 3), dtype=np.float32) * 0.72 * vignette[..., None]
        n_glands = int(rng.integers(2, 5))
        for _ in range(n_glands):
            cy = float(rng.uniform(0.2 * h, 0.8 * h))
            cx = float(rng.uniform(0.2 * w, 0.8 * w))
            rad = float(rng.uniform(0.10 * h, 0.22 * h))
            dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            ring = (dist >= rad * 0.55) & (dist <= rad)
            img[ring] *= 0.84
        noise = rng.normal(0.0, 0.015, size=(h, w, 3)).astype(np.float32)
        img = np.clip(img + noise, 0.05, 0.98)

    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


class CTUPCohortDataset(Dataset):
    """Patient-disjoint cohort dataset yielding normalized brightfield histology crops.

    Supports both on-disk directory trees (verified via ``resolve_contained_path``) and
    deterministic synthetic generation when ``synthetic=True`` for rapid CPU smoke tests.
    """

    def __init__(
        self,
        manifest: CohortManifest,
        split: str = "train",
        *,
        data_root: Optional[Union[str, Path]] = None,
        domain: str = "unstained",
        crop_size: int = 256,
        samples_per_patient: int = 4,
        synthetic: bool = False,
        allow_synthetic_fallback: bool = False,
        seed: int = 2026,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split!r}")
        if domain not in ("unstained", "he"):
            raise ValueError(f"Invalid domain: {domain!r}")
        self.manifest = manifest
        self.split = split
        self.domain = domain
        self.crop_size = int(crop_size)
        self.synthetic = bool(synthetic)
        self.allow_synthetic_fallback = bool(allow_synthetic_fallback)
        self.seed = int(seed)
        self.patients = manifest.patients_for_split(split)
        if not self.patients:
            raise ValueError(f"No patients found in manifest for split={split!r}")

        self.data_root = Path(data_root).resolve() if data_root is not None else None
        self.items: List[Tuple[str, Optional[Path], int]] = []

        if self.synthetic:
            for p_idx, rec in enumerate(self.patients):
                for k in range(max(1, int(samples_per_patient))):
                    self.items.append((rec.patient_uid, None, p_idx * 1000 + k))
        elif self.data_root is None:
            if not self.allow_synthetic_fallback:
                raise ValueError(
                    "data_root must be provided when synthetic=False "
                    "(pass synthetic=True or allow_synthetic_fallback=True for synthetic crops)"
                )
            self.synthetic = True
            for p_idx, rec in enumerate(self.patients):
                for k in range(max(1, int(samples_per_patient))):
                    self.items.append((rec.patient_uid, None, p_idx * 1000 + k))
        else:
            if not self.data_root.is_dir():
                if self.allow_synthetic_fallback:
                    self.synthetic = True
                    for p_idx, rec in enumerate(self.patients):
                        for k in range(max(1, int(samples_per_patient))):
                            self.items.append((rec.patient_uid, None, p_idx * 1000 + k))
                else:
                    raise FileNotFoundError(
                        f"Cohort data_root directory does not exist: {str(self.data_root)!r} "
                        "(pass allow_synthetic_fallback=True or synthetic=True to override)"
                    )
            else:
                for p_idx, rec in enumerate(self.patients):
                    cand_dirs = [self.data_root / split / domain / rec.patient_uid]
                    if rec.patient_hash and rec.patient_hash != rec.patient_uid:
                        cand_dirs.append(self.data_root / split / domain / rec.patient_hash)
                    for p_dir in cand_dirs:
                        if p_dir.is_dir():
                            for img_file in sorted(p_dir.iterdir()):
                                if img_file.is_file() and img_file.suffix.lower() in VALID_IMAGE_EXTS:
                                    safe_p = resolve_contained_path(
                                        self.data_root, img_file, require_image_ext=True
                                    )
                                    self.items.append((rec.patient_uid, safe_p, p_idx))
                            break
                if not self.items:
                    if not self.allow_synthetic_fallback:
                        raise FileNotFoundError(
                            f"No valid image files found for split={split!r}, domain={domain!r} "
                            f"under data_root={str(self.data_root)!r} "
                            "(refusing silent synthetic fallback; pass allow_synthetic_fallback=True "
                            "or synthetic=True to override)"
                        )
                    self.synthetic = True
                    for p_idx, rec in enumerate(self.patients):
                        for k in range(max(1, int(samples_per_patient))):
                            self.items.append((rec.patient_uid, None, p_idx * 1000 + k))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        patient_uid, img_path, item_seed = self.items[int(index)]
        rng = np.random.default_rng(self.seed + int(item_seed) * 97 + int(index))

        if img_path is not None:
            full = _read_image_rgb_u8(img_path)
            h, w = full.shape[:2]
            cs = min(self.crop_size, h, w)
            y0 = int(rng.integers(0, max(1, h - cs + 1)))
            x0 = int(rng.integers(0, max(1, w - cs + 1)))
            crop_u8 = full[y0 : y0 + cs, x0 : x0 + cs]
            if cs != self.crop_size:
                crop_u8 = cv2.copyMakeBorder(
                    crop_u8,
                    0,
                    self.crop_size - cs,
                    0,
                    self.crop_size - cs,
                    borderType=cv2.BORDER_REFLECT_101,
                )
        else:
            crop_u8 = _generate_synthetic_histology_crop(
                self.crop_size, rng, domain=self.domain
            )

        rgb_01 = torch.from_numpy(crop_u8.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        m_glass, m_tis = compute_adaptive_tissue_glass_masks(rgb_01)
        l_bg = estimate_background_transmittance(crop_u8)
        focus_lap_var = compute_native_laplacian_variance(
            crop_u8, tissue_mask=m_tis.squeeze(0).numpy()
        )
        delta_heme = compute_heme_qband_channel(crop_u8, l_bg=l_bg)

        return {
            "rgb": rgb_01,
            "m_tissue": m_tis,
            "m_glass": m_glass,
            "l_bg": torch.from_numpy(l_bg[None, ...].astype(np.float32)),
            "delta_heme": torch.from_numpy(delta_heme[None, ...].astype(np.float32)),
            "patient_uid": patient_uid,
            "split": self.split,
            "domain": self.domain,
            "focus_lap_var": float(focus_lap_var),
        }
