"""Method-agnostic 1:1 native-resolution dataset & patient-split loader for CTU_P virtual staining.

Enforces CTU_P engineering and clinical data invariants:
1. Zero patient or byte-identical MD5 leakage across train/val/test partitions
   via @data-miner's de-identified SHA256-12 manifest (`ctup_cohort_manifest.json`).
2. Handles Drive `Nckh` extraction layouts seamlessly (`4X_SORTED.zip` -> `4X/`,
   `10X_SORTED.zip` -> `10X/`, `4X_SORTED/`, `10X_SORTED/`, and `trainA`/`trainB`).
3. Canonical deduplication: prioritizes primary filenames over `*(1).tif` copies
   and deduplicates same-size byte-identical files without dropping primary FOVs.
4. Strictly 1:1 native sensor pixels (zero resizing/interpolation on patches),
   multi-scale adaptive glass/vignette filtering, strict magnification matching
   (`4X<->4X`, `10X<->10X`), and 3x3 homogeneous `cv2.warpPerspective` alignment
   with estimated glass border fill for `misaligned_paired` serial sections.
5. Workspace path containment (`contained_path`) against path traversal.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

# Allow header inspection of 200+ MP stitched WSI mosaics without PIL bomb crash;
# actual WSI inference uses streaming tiled readers (AGENTS.md Invariant 3).
Image.MAX_IMAGE_PIXELS = None

STUDIO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = STUDIO_ROOT.parent
DEFAULT_MANIFEST_PATH = (
    WORKSPACE_ROOT / "docs_nckh" / "research" / "data-miner" / "ctup_cohort_manifest.json"
)

VALID_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
SLIDE_WHITE_01 = 0.965
SLIDE_WHITE_M11 = SLIDE_WHITE_01 * 2.0 - 1.0

_SKIP_DIR_NAMES = {
    "__pycache__",
    ".git",
    "checkpoints",
    "composites",
    "logs",
    "manifest",
    "masks",
    "panels",
    "previews",
    "weights",
}

_SECONDARY_COPY_RE = re.compile(r"\(\d+\)\.(?:tif|tiff|jpg|jpeg|png|bmp)$", re.IGNORECASE)
_HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
_SPECIMEN_YCT_RE = re.compile(r"(?:^|[^0-9])(\d{3,5})[\-_]?yct", re.IGNORECASE)
_PATIENT_TOKEN_RE = re.compile(
    r"(?:^|[_\-/])(?:pat|patient|case|bn|mau)[_\-]?(\d{2,6})(?:$|[_\-/])",
    re.IGNORECASE,
)
_FOUR_DIGIT_FOLDER_RE = re.compile(r"(?:^|[^0-9])(\d{4})(?:[^0-9]|$)")
_RESOLUTION_TOKEN_RE = re.compile(r"^\d{3,5}x\d{3,5}$", re.IGNORECASE)
_MAG_TOKEN_RE = re.compile(r"(?:^|[^0-9a-z])(4x|10x|20x|40x)(?:[^0-9a-z]|$)", re.IGNORECASE)


def contained_path(root: Union[str, Path], candidate: Union[str, Path]) -> Path:
    """Resolve ``candidate`` and enforce containment inside ``root`` (AGENTS.md §4.1)."""
    root_real = os.path.realpath(str(root))
    cand_real = os.path.realpath(str(candidate))
    try:
        is_inside = os.path.commonpath([root_real, cand_real]) == root_real
    except ValueError:
        is_inside = False
    if not is_inside:
        raise ValueError(
            f"Path escapes allowed root (AGENTS.md containment): {candidate} not inside {root}"
        )
    return Path(cand_real)


def anonymize_patient_id(raw_code: str) -> str:
    """Compute @data-miner's deterministic 12-hex-char SHA256 patient hash (0% PII)."""
    cleaned = str(raw_code).strip()
    if not cleaned:
        raise ValueError("raw_code for anonymize_patient_id must not be empty")
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]


def _strip_accents_lower(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(2 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def detect_magnification(file_path: Path, roots: Sequence[Path] = ()) -> str:
    """Detect magnification tag ('4X' or '10X') from relative path or parent names."""
    parts: List[str] = []
    for root in roots:
        try:
            rel = file_path.resolve().relative_to(root.resolve())
            parts.extend(rel.parts)
            parts.extend(reversed(root.parts[-2:]))
            break
        except ValueError:
            continue
    if not parts:
        parts.extend(file_path.parts)

    for part in parts:
        m = _MAG_TOKEN_RE.search(str(part))
        if m:
            return m.group(1).upper()
    return ""


def classify_stain_domain(file_path: Path, root: Optional[Path] = None) -> Optional[str]:
    """Classify slide/patch path into ``'tho'`` (unstained) or ``'he'`` (stained H&E)."""
    if root is not None:
        try:
            rel_parts = file_path.resolve().relative_to(root.resolve()).parts
        except ValueError:
            rel_parts = file_path.parts
    else:
        rel_parts = file_path.parts

    dir_parts = [_strip_accents_lower(p) for p in reversed(rel_parts[:-1])]
    exact_tho = {
        "a",
        "traina",
        "vala",
        "testa",
        "tho",
        "unstained",
        "input",
        "raw",
        "chua_nhuom",
        "chuanhuom",
    }
    exact_he = {
        "b",
        "trainb",
        "valb",
        "testb",
        "he",
        "gt",
        "nhuom",
        "stained",
        "da_nhuom",
    }
    for part in dir_parts:
        if part in exact_tho:
            return "tho"
        if part in exact_he:
            return "he"

    tho_tokens = ("tho", "unstained", "chua_nhuom", "chua nhuom", "patches_tho", "traina", "vala", "testa")
    he_tokens = ("nhuom", "h&e", "stained", "patches_he", "trainb", "valb", "testb")
    for part in dir_parts:
        has_tho = any(t in part for t in tho_tokens)
        has_he = any(t in part for t in he_tokens) or bool(
            re.search(r"(?:^|[_\-\s])(he|gt)(?:$|[_\-\s])", part)
        )
        if has_tho and not has_he:
            return "tho"
        if has_he and not has_tho:
            return "he"

    stem = _strip_accents_lower(file_path.stem)
    if any(t in stem for t in ("tho", "unstained", "chua_nhuom")):
        return "tho"
    if any(t in stem for t in ("nhuom", "stained", "he_gt")) or re.search(
        r"(?:^|[_\-])he(?:$|[_\-])", stem
    ):
        return "he"

    # Clinical Nckh convention: 4X/<CODE>-YCT26/<CODE>-YCT26_A (HE) vs <CODE>-YCT26_THO_A (THO)
    for part in dir_parts:
        if "yct" in part:
            return "he"
    try:
        grandparent = file_path.parent.parent
        if grandparent.is_dir():
            siblings = [_strip_accents_lower(p.name) for p in grandparent.iterdir() if p.is_dir()]
            if any("tho" in s or "chua_nhuom" in s for s in siblings):
                return "he"
    except OSError:
        pass
    return None


def extract_section_tag(file_path: Path) -> str:
    """Extract section letter tag (e.g. 'A', 'B') from section folder like '1033-YCT26_THO_A'."""
    parent_name = _strip_accents_lower(file_path.parent.name)
    m = re.search(r"[_\-]([a-z])(?:$|[_\-])", parent_name)
    if m and m.group(1) not in ("x",):
        return m.group(1).upper()
    return ""


def extract_patient_hash(
    file_path: Path,
    roots: Sequence[Path] = (),
    known_hashes: Optional[Set[str]] = None,
) -> str:
    """Extract anonymized 12-hex patient hash from clinical or synthetic directory tree."""
    rel_parts: List[str] = []
    for root in roots:
        try:
            rel_parts = list(file_path.resolve().relative_to(root.resolve()).parts)
            break
        except ValueError:
            continue
    if not rel_parts:
        rel_parts = list(file_path.parts)

    # 1. Direct pre-anonymized 12-char hex folder/token
    for part in rel_parts:
        clean = part.strip().lower()
        if _HEX12_RE.match(clean):
            if known_hashes is None or clean in known_hashes:
                return clean

    # 2. Clinical `<4-digit>-YCT26` specimen folder convention (highest priority)
    rel_joined = "/".join(rel_parts)
    for m in _SPECIMEN_YCT_RE.finditer(rel_joined):
        cand_hash = anonymize_patient_id(m.group(1))
        if known_hashes is None or cand_hash in known_hashes:
            return cand_hash

    # 3. Explicit `patient_XXXX` / `pat_XX` / `case_XXXX` token
    for m in _PATIENT_TOKEN_RE.finditer(rel_joined):
        raw_tok = m.group(1)
        for variant in (raw_tok, raw_tok.lstrip("0") or raw_tok):
            cand_hash = anonymize_patient_id(variant)
            if known_hashes is not None and cand_hash in known_hashes:
                return cand_hash
        return anonymize_patient_id(raw_tok)

    # 4. 4-digit specimen folder in directory components (excluding file stem & resolutions)
    for part in rel_parts[:-1]:
        if _RESOLUTION_TOKEN_RE.match(part):
            continue
        for m in _FOUR_DIGIT_FOLDER_RE.finditer(part):
            code = m.group(1)
            if code in {"2024", "2025", "2026", "3840", "2160", "2688", "1512", "1024", "2048"}:
                continue
            cand_hash = anonymize_patient_id(code)
            if known_hashes is None or cand_hash in known_hashes:
                return cand_hash

    # 5. Fallback on filename prefix (e.g., `10X_1033_patch01.png`)
    for m in _FOUR_DIGIT_FOLDER_RE.finditer(file_path.stem):
        code = m.group(1)
        cand_hash = anonymize_patient_id(code)
        if known_hashes is not None and cand_hash in known_hashes:
            return cand_hash

    # Deterministic fallback hash of immediate specimen/group directory
    fallback_key = rel_parts[0] if len(rel_parts) > 1 else file_path.stem
    return anonymize_patient_id(fallback_key)


@dataclass(frozen=True)
class PatientSplitManifest:
    """Validated zero-leakage patient split manifest compatible with `ctup_cohort_manifest.json`."""

    schema_version: str
    split_seed: int
    hash_algo: str
    splits: Dict[str, Tuple[str, ...]]
    hash_to_split: Dict[str, str]
    hash_to_subrole: Dict[str, str] = field(default_factory=dict)
    bilateral_4x_hashes: FrozenSet[str] = field(default_factory=frozenset)  # type: ignore[name-defined]
    bilateral_10x_hashes: FrozenSet[str] = field(default_factory=frozenset)  # type: ignore[name-defined]
    resolution_2688_hashes: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    manifest_sha256: str = ""

    def allowed_hashes(
        self,
        split: str,
        subroles: Optional[Sequence[str]] = None,
        require_bilateral_mag: Optional[str] = None,
    ) -> Set[str]:
        if split not in self.splits:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(self.splits)}")
        allowed = set(self.splits[split])
        if subroles:
            role_set = set(subroles)
            allowed = {h for h in allowed if self.hash_to_subrole.get(h) in role_set}
        if require_bilateral_mag == "4X" and self.bilateral_4x_hashes:
            allowed &= set(self.bilateral_4x_hashes)
        elif require_bilateral_mag == "10X" and self.bilateral_10x_hashes:
            allowed &= set(self.bilateral_10x_hashes)
        return allowed

    @property
    def all_known_hashes(self) -> Set[str]:
        return set(self.hash_to_split.keys())


def load_patient_split_manifest(
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    allowed_root: Optional[Union[str, Path]] = WORKSPACE_ROOT,
) -> PatientSplitManifest:
    """Load and cryptographically validate a patient-level split manifest JSON."""
    p = Path(manifest_path)
    if allowed_root is not None:
        p = contained_path(allowed_root, p)
    raw_bytes = p.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))

    raw_splits = payload.get("splits")
    if not isinstance(raw_splits, dict) or not raw_splits:
        raise ValueError(f"Manifest {p} missing non-empty 'splits' dictionary")

    splits: Dict[str, Tuple[str, ...]] = {}
    seen_owner: Dict[str, str] = {}
    for split_name, hashes in raw_splits.items():
        if not isinstance(hashes, list):
            raise ValueError(f"Split {split_name!r} in {p} must be a list of patient hashes")
        norm_list: List[str] = []
        for h in hashes:
            h_str = str(h).strip().lower()
            if h_str in seen_owner and seen_owner[h_str] != split_name:
                raise ValueError(
                    f"Patient leakage detected in manifest {p}: {h_str} appears in both "
                    f"{seen_owner[h_str]!r} and {split_name!r}"
                )
            seen_owner[h_str] = split_name
            norm_list.append(h_str)
        splits[split_name] = tuple(sorted(set(norm_list)))

    hash_to_subrole: Dict[str, str] = {}
    if isinstance(payload.get("hash_to_subrole"), dict):
        for k, v in payload["hash_to_subrole"].items():
            hash_to_subrole[str(k).strip().lower()] = str(v)
    elif isinstance(payload.get("subsplits"), dict):
        for role, hlist in payload["subsplits"].items():
            for h in hlist:
                hash_to_subrole[str(h).strip().lower()] = str(role)

    res_2688: Dict[str, Tuple[str, ...]] = {}
    if isinstance(payload.get("resolution_2688x1512_hashes"), dict):
        for mag, hlist in payload["resolution_2688x1512_hashes"].items():
            res_2688[str(mag).upper()] = tuple(str(x).strip().lower() for x in hlist)

    return PatientSplitManifest(
        schema_version=str(payload.get("schema_version", "custom_v1")),
        split_seed=int(payload.get("split_seed", 2026)),
        hash_algo=str(payload.get("hash_algo", "sha256_12")),
        splits=splits,
        hash_to_split=seen_owner,
        hash_to_subrole=hash_to_subrole,
        bilateral_4x_hashes=frozenset(
            str(x).strip().lower() for x in payload.get("bilateral_4x_hashes", [])
        ),
        bilateral_10x_hashes=frozenset(
            str(x).strip().lower() for x in payload.get("bilateral_10x_hashes", [])
        ),
        resolution_2688_hashes=res_2688,
        manifest_sha256=manifest_sha,
    )


def build_patient_split_from_roots(
    data_roots: Sequence[Union[str, Path]],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 2026,
) -> PatientSplitManifest:
    """Discover patient hashes from ``data_roots`` and build a zero-leakage patient split."""
    roots = [Path(r) for r in data_roots]
    patient_hashes: Set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for cur_dir, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in _SKIP_DIR_NAMES)
            for fn in sorted(files):
                fp = Path(cur_dir) / fn
                if fp.suffix.lower() not in VALID_IMAGE_EXTS:
                    continue
                if classify_stain_domain(fp, root) is None:
                    continue
                patient_hashes.add(extract_patient_hash(fp, roots))

    ordered = sorted(patient_hashes)
    if not ordered:
        raise ValueError(f"No valid histology images discovered under {[str(r) for r in roots]}")

    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n >= 3:
        n_test = max(1, int(round(n * test_fraction))) if test_fraction > 0 else 0
        n_val = max(1, int(round(n * val_fraction))) if val_fraction > 0 else 0
        if n_test + n_val >= n:
            n_test = min(n_test, max(0, n - 2))
            n_val = min(n_val, max(1, n - 1 - n_test))
    elif n == 2:
        n_test = 0
        n_val = 1
    else:
        n_test = 0
        n_val = 0

    test_h = tuple(sorted(shuffled[:n_test]))
    val_h = tuple(sorted(shuffled[n_test : n_test + n_val]))
    train_h = tuple(sorted(shuffled[n_test + n_val :]))
    if not train_h:
        train_h = val_h

    splits = {"train": train_h, "val": val_h, "test": test_h}
    h2s: Dict[str, str] = {}
    for sp, hs in splits.items():
        for h in hs:
            h2s[h] = sp
    return PatientSplitManifest(
        schema_version="auto_patient_split_v1",
        split_seed=seed,
        hash_algo="sha256_12",
        splits=splits,
        hash_to_split=h2s,
        manifest_sha256=hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest(),
    )


@dataclass(frozen=True)
class SlideRecord:
    """Metadata for a single deduplicated 1:1 native histology frame."""

    path: Path
    domain: str  # 'tho' or 'he'
    magnification: str  # '4X', '10X', or 'UNK'
    patient_hash: str
    section_tag: str
    size_bytes: int


def discover_deduplicated_slides(
    data_roots: Sequence[Union[str, Path]],
    known_hashes: Optional[Set[str]] = None,
    default_magnification: str = "10X",
) -> Tuple[List[SlideRecord], int]:
    """Scan ``data_roots`` and deduplicate byte-identical copies (`*(1).tif` / raw 4X dups).

    Files are ordered canonically so primary paths (`0468.tif`) always precede
    secondary copies (`0468 (1).tif`), and MD5 is only computed across files
    that collide in exact byte size, keeping startup instantaneous while catching
    100% of byte-identical duplicates.

    Returns:
        Tuple ``(records, num_duplicates_removed)``.
    """
    roots = [Path(r) for r in data_roots]
    raw_candidates: List[Tuple[Tuple[int, int, str], Path, str, str, str, str, int]] = []
    seen_realpaths: Set[str] = set()

    for root in roots:
        if not root.is_dir():
            continue
        for cur_dir, dirs, files in os.walk(root):
            dirs[:] = sorted(
                d for d in dirs if not d.startswith(".") and d.lower() not in _SKIP_DIR_NAMES
            )
            for fn in files:
                if fn.startswith("."):
                    continue
                fp = Path(cur_dir) / fn
                if fp.suffix.lower() not in VALID_IMAGE_EXTS:
                    continue
                real_str = os.path.realpath(str(fp))
                if real_str in seen_realpaths:
                    continue
                domain = classify_stain_domain(fp, root)
                if domain is None:
                    continue
                seen_realpaths.add(real_str)

                mag = detect_magnification(fp, roots) or default_magnification.upper()
                pat_hash = extract_patient_hash(fp, roots, known_hashes=known_hashes)
                sec_tag = extract_section_tag(fp)
                size_b = fp.stat().st_size

                try:
                    rel_posix = fp.relative_to(root).as_posix()
                except ValueError:
                    rel_posix = fp.as_posix()
                is_secondary = 1 if _SECONDARY_COPY_RE.search(fp.name) else 0
                is_flat_dup = 1 if "__root__" in rel_posix.lower() else 0
                sort_key = (is_secondary, is_flat_dup, rel_posix)
                raw_candidates.append((sort_key, fp, domain, mag, pat_hash, sec_tag, size_b))

    raw_candidates.sort(key=lambda item: item[0])

    # Group by (domain, magnification, size_bytes) to detect byte-identical duplicates cleanly
    by_size: Dict[Tuple[str, str, int], List[int]] = {}
    for idx, item in enumerate(raw_candidates):
        _, _, domain, mag, _, _, size_b = item
        by_size.setdefault((domain, mag, size_b), []).append(idx)

    drop_indices: Set[int] = set()
    for indices in by_size.values():
        if len(indices) <= 1:
            continue
        seen_md5: Set[str] = set()
        for idx in indices:
            fp = raw_candidates[idx][1]
            digest = _md5_file(fp)
            if digest in seen_md5:
                drop_indices.add(idx)
            else:
                seen_md5.add(digest)

    records: List[SlideRecord] = []
    for idx, (_, fp, domain, mag, pat_hash, sec_tag, size_b) in enumerate(raw_candidates):
        if idx in drop_indices:
            continue
        records.append(
            SlideRecord(
                path=fp,
                domain=domain,
                magnification=mag,
                patient_hash=pat_hash,
                section_tag=sec_tag,
                size_bytes=size_b,
            )
        )
    return records, len(drop_indices)


def load_native_rgb_01(path: Union[str, Path]) -> np.ndarray:
    """Load an image at 1:1 native sensor resolution into float32 RGB ``[0, 1]`` ``(H, W, 3)``."""
    p = Path(path)
    ext = p.suffix.lower()
    arr: Optional[np.ndarray] = None
    if ext in (".tif", ".tiff"):
        try:
            arr = tifffile.imread(str(p))
        except Exception:
            arr = None
    if arr is None:
        with Image.open(p) as im:
            arr = np.asarray(im)

    if arr.ndim == 2:
        scale = 65535.0 if (arr.dtype == np.uint16 or float(arr.max()) > 255.0) else 255.0
        gray = arr.astype(np.float32) / scale
        rgb_01 = np.repeat(gray[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        # Handle channel-first TIFFs if encountered (3, H, W)
        if arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4) and arr.shape[1] > 16:
            arr = np.transpose(arr, (1, 2, 0))
        rgb = arr[:, :, :3]
        scale = 65535.0 if (rgb.dtype == np.uint16 or float(rgb.max()) > 255.0) else 255.0
        rgb_01 = rgb.astype(np.float32) / scale
        if arr.shape[2] == 4:
            alpha = arr[:, :, 3:4].astype(np.float32) / scale
            rgb_01 = rgb_01 * alpha + SLIDE_WHITE_01 * (1.0 - alpha)
    else:
        with Image.open(p) as im:
            rgb_01 = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    return np.clip(np.ascontiguousarray(rgb_01, dtype=np.float32), 0.0, 1.0)


def load_native_rgb_m11(path: Union[str, Path]) -> torch.Tensor:
    """Load 1:1 native sensor RGB image as ``(3, H, W)`` float32 tensor in ``[-1, 1]``."""
    rgb_01 = load_native_rgb_01(path)
    t_01 = torch.from_numpy(np.ascontiguousarray(rgb_01.transpose(2, 0, 1)))
    return t_01 * 2.0 - 1.0


def _ensure_4d(tensor: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    if tensor.ndim == 3:
        return tensor.unsqueeze(0), True
    if tensor.ndim == 4:
        return tensor, False
    raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(tensor.shape)}")


def _luminance(rgb_01: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]


def _replicate_box_pool(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        return x
    pad = kernel_size // 2
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    horiz = F.avg_pool2d(padded, kernel_size=(1, kernel_size), stride=1)
    return F.avg_pool2d(horiz, kernel_size=(kernel_size, 1), stride=1)


def _morphological_open(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    if kernel_size <= 1:
        return mask
    pad = kernel_size // 2
    p1 = F.pad(-mask, (pad, pad, pad, pad), mode="replicate")
    eroded = -F.max_pool2d(
        F.max_pool2d(p1, kernel_size=(1, kernel_size), stride=1),
        kernel_size=(kernel_size, 1),
        stride=1,
    )
    p2 = F.pad(eroded, (pad, pad, pad, pad), mode="replicate")
    return F.max_pool2d(
        F.max_pool2d(p2, kernel_size=(1, kernel_size), stride=1),
        kernel_size=(kernel_size, 1),
        stride=1,
    )


def compute_adaptive_tissue_glass_masks(
    img_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Segment slide glass vs tissue on ``[0, 1]`` RGB using multi-scale local contrast.

    Handles bright empty glass, flat neutral gray glass, and dark vignetted corner
    glass (CASE-037, CASE-043..046) with border-safe ``count_include_pad=False``.

    Returns:
        ``(m_glass, m_tissue)`` in ``[0, 1]`` with shape ``(B, 1, H, W)`` or ``(1, H, W)``.
    """
    x, was_3d = _ensure_4d(img_01)
    x = x.float().clamp(0.0, 1.0)
    lum = _luminance(x)
    chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values

    lum_pad3 = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    lum_3x3 = F.avg_pool2d(lum_pad3, kernel_size=3, stride=1)
    lum_max3 = F.max_pool2d(lum_pad3, kernel_size=3, stride=1)
    lum_min3 = -F.max_pool2d(F.pad(-lum, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    local_range3 = lum_max3 - lum_min3

    lum_mean31 = _replicate_box_pool(lum, kernel_size=31)
    lum_sq31 = _replicate_box_pool(lum * lum, kernel_size=31)
    local_std31 = torch.sqrt(torch.clamp(lum_sq31 - lum_mean31 * lum_mean31, min=0.0) + 1e-8)

    bright_glass = (lum_3x3 > 0.86) & (chroma < 0.075) & (local_range3 < 0.10)
    flat_vignetted_glass = (
        (lum_3x3 > 0.42)
        & (lum_mean31 > 0.44)
        & (local_range3 < 0.065)
        & (local_std31 < 0.032)
        & (chroma < 0.075)
    )
    raw_glass = (bright_glass | flat_vignetted_glass).float()
    opened_tissue = _morphological_open(1.0 - raw_glass, kernel_size=5)
    clean_glass = (1.0 - opened_tissue).clamp(0.0, 1.0)

    m_glass = F.avg_pool2d(
        clean_glass, kernel_size=5, stride=1, padding=2, count_include_pad=False
    ).clamp(0.0, 1.0)
    m_tissue = (1.0 - m_glass).clamp(0.0, 1.0)
    if was_3d:
        return m_glass.squeeze(0), m_tissue.squeeze(0)
    return m_glass, m_tissue


def white_balance_he_and_chromatic_mask(
    he_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """White-balance H&E background to 0.965 and extract strict chromatic tissue mask (CASE-044)."""
    x, was_3d = _ensure_4d(he_01)
    x = x.float().clamp(0.0, 1.0)
    bsz, _, h, w = x.shape

    stride = max(1, int(math.sqrt(max(1, h * w) / 65536.0)))
    x_sub = x[:, :, ::stride, ::stride]
    lum_sub = _luminance(x_sub).reshape(bsz, -1)
    rgb_sub = x_sub.reshape(bsz, 3, -1)

    q90 = torch.quantile(lum_sub, 0.90, dim=1, keepdim=True)
    q98 = torch.quantile(lum_sub, 0.98, dim=1, keepdim=True)

    wb_list: List[torch.Tensor] = []
    for b in range(bsz):
        sel = (lum_sub[b] >= q90[b] - 1e-5) & (lum_sub[b] <= q98[b] + 1e-5)
        bg_rgb = rgb_sub[b][:, sel].mean(dim=1) if bool(sel.any()) else torch.quantile(rgb_sub[b], 0.95, dim=1)
        bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
        if bg_lum < 0.65:
            scale = torch.ones((3, 1, 1), device=x.device, dtype=x.dtype)
        else:
            scale = (SLIDE_WHITE_01 / bg_rgb.clamp(min=0.50)).clamp(0.80, 1.60).view(3, 1, 1)
        wb_list.append((x[b] * scale).clamp(0.0, 1.0))
    he_wb = torch.stack(wb_list, dim=0)

    r_ch, g_ch, b_ch = he_wb[:, 0:1], he_wb[:, 1:2], he_wb[:, 2:3]
    lum = _luminance(he_wb)
    _, m_non_glass = compute_adaptive_tissue_glass_masks(he_wb)
    rb_excess = torch.maximum(r_ch, b_ch) - g_ch
    od_total = -torch.log(he_wb.clamp(min=0.02, max=1.0)).sum(dim=1, keepdim=True)

    chromatic = rb_excess > 0.05
    dense_od = (lum < 0.80) & (od_total > 0.15)
    raw_he_tissue = ((chromatic | dense_od) & (m_non_glass > 0.35)).float()
    opened = _morphological_open(raw_he_tissue, kernel_size=3)
    m_he_tissue = F.avg_pool2d(
        opened, kernel_size=5, stride=1, padding=2, count_include_pad=False
    ).clamp(0.0, 1.0)
    valid_he = (chromatic & (m_non_glass > 0.35)).float().mean(dim=(1, 2, 3)) >= 0.10

    if was_3d:
        return he_wb.squeeze(0), m_he_tissue.squeeze(0), valid_he.squeeze(0)
    return he_wb, m_he_tissue, valid_he


def _pad_to_min_size_m11(img_4d: torch.Tensor, min_h: int, min_w: int) -> torch.Tensor:
    _, _, h, w = img_4d.shape
    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    if pad_h == 0 and pad_w == 0:
        return img_4d
    return F.pad(img_4d, (0, pad_w, 0, pad_h), mode="constant", value=SLIDE_WHITE_M11)


def sample_native_tissue_patch(
    img_m11: torch.Tensor,
    patch_size: int = 512,
    is_he: bool = False,
    min_tissue_frac: float = 0.55,
    num_candidates: int = 16,
    rng: Optional[random.Random] = None,
    precomputed_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float, Tuple[int, int]]:
    """Slice a strictly 1:1 native sensor patch maximizing tissue coverage (zero interpolation).

    Returns:
        Tuple ``(patch_m11, tissue_fraction, (y0, x0))``.
    """
    x, was_3d = _ensure_4d(img_m11.float())
    x = _pad_to_min_size_m11(x, patch_size, patch_size)
    _, _, h, w = x.shape
    x_01 = (x * 0.5 + 0.5).clamp(0.0, 1.0)

    max_y = max(0, h - patch_size)
    max_x = max(0, w - patch_size)
    if max_y == 0 and max_x == 0:
        if precomputed_mask is not None:
            m = _ensure_4d(precomputed_mask)[0]
        elif is_he:
            _, m, _ = white_balance_he_and_chromatic_mask(x_01)
        else:
            _, m = compute_adaptive_tissue_glass_masks(x_01)
        frac = float(m[:, :, :patch_size, :patch_size].mean().item())
        crop = x[:, :, :patch_size, :patch_size]
        return (crop.squeeze(0) if was_3d else crop), frac, (0, 0)

    rand_gen = rng if rng is not None else random
    ds = 8 if (min(h, w) >= 1024 and patch_size >= 128) else 1
    if precomputed_mask is not None:
        m_full = _ensure_4d(precomputed_mask.float())[0]
        m_full = F.pad(m_full, (0, max(0, patch_size - m_full.shape[-1]), 0, max(0, patch_size - m_full.shape[-2])))
        mask_ds = F.avg_pool2d(m_full, kernel_size=ds, stride=ds) if ds > 1 else m_full
    elif ds > 1:
        x_ds = F.avg_pool2d(x_01, kernel_size=ds, stride=ds)
        mask_ds = white_balance_he_and_chromatic_mask(x_ds)[1] if is_he else compute_adaptive_tissue_glass_masks(x_ds)[1]
    else:
        mask_ds = white_balance_he_and_chromatic_mask(x_01)[1] if is_he else compute_adaptive_tissue_glass_masks(x_01)[1]

    mean_mask_ds = mask_ds.mean(dim=0, keepdim=True)
    patch_ds = max(4, patch_size // ds)
    h_ds, w_ds = int(mean_mask_ds.shape[-2]), int(mean_mask_ds.shape[-1])
    max_y_ds = max(0, h_ds - patch_ds)
    max_x_ds = max(0, w_ds - patch_ds)
    stride_ds = max(2, min(patch_ds // 4, max(2, min(max_y_ds, max_x_ds) // 4)))

    density_map = F.avg_pool2d(mean_mask_ds, kernel_size=patch_ds, stride=stride_ds).squeeze(0).squeeze(0)
    _, gw = density_map.shape

    candidates: List[Tuple[int, int, float]] = []
    flat_idx = torch.argsort(density_map.reshape(-1), descending=True)
    top_k = min(max(num_candidates, 16), flat_idx.numel())
    for idx_val in flat_idx[:top_k].tolist():
        gy, gx = divmod(idx_val, gw)
        cy_ds = min(max_y_ds, gy * stride_ds)
        cx_ds = min(max_x_ds, gx * stride_ds)
        cy = min(max_y, cy_ds * ds)
        cx = min(max_x, cx_ds * ds)
        sc = float(mean_mask_ds[0, 0, cy_ds : cy_ds + patch_ds, cx_ds : cx_ds + patch_ds].mean().item())
        candidates.append((cy, cx, sc))

    for _ in range(max(1, num_candidates)):
        cy = rand_gen.randint(0, max_y) if max_y > 0 else 0
        cx = rand_gen.randint(0, max_x) if max_x > 0 else 0
        cy_ds = min(max_y_ds, cy // ds)
        cx_ds = min(max_x_ds, cx // ds)
        sc = float(mean_mask_ds[0, 0, cy_ds : cy_ds + patch_ds, cx_ds : cx_ds + patch_ds].mean().item())
        candidates.append((cy, cx, sc))

    rich = [c for c in candidates if c[2] >= min_tissue_frac]
    if rich:
        rich.sort(key=lambda c: c[2], reverse=True)
        pool = rich[: max(1, min(len(rich), num_candidates // 2 + 1))]
        y0, x0, chosen_frac = rand_gen.choice(pool)
    else:
        y0, x0, chosen_frac = max(candidates, key=lambda c: c[2])

    crop = x[:, :, y0 : y0 + patch_size, x0 : x0 + patch_size]
    if ds > 1:
        crop_01 = (crop * 0.5 + 0.5).clamp(0.0, 1.0)
        cm = white_balance_he_and_chromatic_mask(crop_01)[1] if is_he else compute_adaptive_tissue_glass_masks(crop_01)[1]
        chosen_frac = float(cm.mean().item())

    return (crop.squeeze(0) if was_3d else crop), chosen_frac, (y0, x0)


def _outer_hole_filled_silhouette_u8(rgb_01: np.ndarray, is_he: bool) -> np.ndarray:
    """Extract outer hole-filled tissue silhouette via RETR_EXTERNAL (CASE-012, CASE-041)."""
    t = torch.from_numpy(np.ascontiguousarray(rgb_01.transpose(2, 0, 1))).unsqueeze(0)
    mt = white_balance_he_and_chromatic_mask(t)[1] if is_he else compute_adaptive_tissue_glass_masks(t)[1]
    mask_u8 = (mt[0, 0].numpy() > 0.35).astype(np.uint8) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask_u8)
    min_area = max(32, (rgb_01.shape[0] * rgb_01.shape[1]) // 400)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(out, [cnt], -1, 255, -1)
    return out


def align_misaligned_pair_3x3(
    tho_rgb_01: np.ndarray,
    he_rgb_01: np.ndarray,
    max_work_side: int = 512,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Align misaligned/serial ``he_rgb_01`` onto ``tho_rgb_01`` using a 3x3 homogeneous matrix.

    Enforces AGENTS.md Invariant 1 (`3x3` homogeneous transform + `cv2.warpPerspective`)
    and CASE-041 (outer `RETR_EXTERNAL` silhouette + estimated glass `borderValue`, never 0).

    Returns:
        Tuple ``(he_warped_01, H_3x3, silhouette_iou)``.
    """
    h, w, _ = tho_rgb_01.shape
    if he_rgb_01.shape[:2] != (h, w):
        # Pad or crop canvas 1:1 without spatial scaling so sensor pixel pitch stays 1:1
        hh, hw, _ = he_rgb_01.shape
        glass_fill = np.percentile(he_rgb_01.reshape(-1, 3), 95, axis=0).astype(np.float32)
        canvas = np.broadcast_to(glass_fill, (h, w, 3)).copy()
        ch, cw = min(h, hh), min(w, hw)
        canvas[:ch, :cw] = he_rgb_01[:ch, :cw]
        he_rgb_01 = canvas

    ds = max(1, int(math.ceil(max(h, w) / float(max(64, max_work_side)))))
    if ds > 1:
        tho_small = cv2.resize(tho_rgb_01, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
        he_small = cv2.resize(he_rgb_01, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    else:
        tho_small, he_small = tho_rgb_01, he_rgb_01

    sil_tho = _outer_hole_filled_silhouette_u8(tho_small, is_he=False)
    sil_he = _outer_hole_filled_silhouette_u8(he_small, is_he=True)

    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = int(np.logical_and(a > 0, b > 0).sum())
        union = int(np.logical_or(a > 0, b > 0).sum())
        return float(inter / max(1, union))

    best_iou = _iou(sil_tho, sil_he)
    best_H_small = np.eye(3, dtype=np.float64)

    sh_h, sh_w = sil_tho.shape
    # Check 0 deg and 180 deg slide flip candidates (CASE-041)
    rot_candidates = [
        np.eye(3, dtype=np.float64),
        np.array([[-1.0, 0.0, float(sh_w - 1)], [0.0, -1.0, float(sh_h - 1)], [0.0, 0.0, 1.0]], dtype=np.float64),
    ]

    f_tho = cv2.GaussianBlur(sil_tho.astype(np.float32) / 255.0, (11, 11), 2.5)
    for R_init in rot_candidates:
        sil_he_rot = cv2.warpPerspective(sil_he, R_init, (sh_w, sh_h), flags=cv2.INTER_NEAREST)
        f_he = cv2.GaussianBlur(sil_he_rot.astype(np.float32) / 255.0, (11, 11), 2.5)
        (dx, dy), _ = cv2.phaseCorrelate(f_he, f_tho)

        # Evaluate both translation signs from phaseCorrelate
        for sgn in (1.0, -1.0):
            T_pc = np.array([[1.0, 0.0, sgn * float(dx)], [0.0, 1.0, sgn * float(dy)], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_cand = T_pc @ R_init
            warped_pc = cv2.warpPerspective(sil_he, H_cand, (sh_w, sh_h), flags=cv2.INTER_NEAREST)
            iou_pc = _iou(sil_tho, warped_pc)
            if iou_pc > best_iou:
                best_iou = iou_pc
                best_H_small = H_cand

        # Refine with Euclidean ECC lifted strictly to 3x3
        w23 = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
            _, w23 = cv2.findTransformECC(f_he, f_tho, w23, cv2.MOTION_EUCLIDEAN, criteria)
            H_ecc = np.eye(3, dtype=np.float64)
            H_ecc[:2, :2] = w23[:2, :2]
            H_ecc[:2, 2] = w23[:2, 2]
            for H_try in (H_ecc @ R_init, np.linalg.inv(H_ecc) @ R_init):
                w_try = cv2.warpPerspective(sil_he, H_try, (sh_w, sh_h), flags=cv2.INTER_NEAREST)
                iou_try = _iou(sil_tho, w_try)
                if iou_try > best_iou:
                    best_iou = iou_try
                    best_H_small = H_try
        except cv2.error:
            pass

    sx = float(w) / float(sh_w)
    sy = float(h) / float(sh_h)
    inv_sx, inv_sy = 1.0 / sx, 1.0 / sy
    S_up = np.array([[sx, 0.0, 0.5 * (sx - 1.0)], [0.0, sy, 0.5 * (sy - 1.0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    S_dn = np.array([[inv_sx, 0.0, 0.5 * (inv_sx - 1.0)], [0.0, inv_sy, 0.5 * (inv_sy - 1.0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_native_3x3 = S_up @ best_H_small @ S_dn
    H_native_3x3 /= H_native_3x3[2, 2]

    glass_rgb = tuple(float(x) for x in np.percentile(he_rgb_01.reshape(-1, 3), 95, axis=0))
    he_warped = cv2.warpPerspective(
        he_rgb_01,
        H_native_3x3,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=glass_rgb,
    )
    return np.clip(he_warped.astype(np.float32), 0.0, 1.0), H_native_3x3, round(best_iou, 4)


def _apply_d4_augment(tensor: torch.Tensor, k_rot: int, flip_h: bool, flip_v: bool) -> torch.Tensor:
    """Lossless 1:1 D4 dihedral transform (zero interpolation)."""
    out = tensor
    if flip_h:
        out = torch.flip(out, dims=[-1])
    if flip_v:
        out = torch.flip(out, dims=[-2])
    if k_rot > 0:
        out = torch.rot90(out, k=k_rot, dims=(-2, -1))
    return out


class VirtualStainingDataset(Dataset):
    """Method-agnostic 1:1 native-resolution dataset for CTU_P virtual staining.

    Supports three training/evaluation pairing regimes:
        - ``"unpaired"``: Same-magnification (`4X<->4X`, `10X<->10X`) independent
          1:1 tissue-dense crops strictly isolated to ``split`` patients.
        - ``"misaligned_paired"``: Same-patient, same-magnification serial/adjacent
          pairs (preferring matching section tag `_A<->_A`) with optional 3x3
          homogeneous rigid pre-alignment (`cv2.warpPerspective`) and synchronized
          1:1 tissue-overlap crop coordinates + `pair_iou` confidence score.
        - ``"paired"``: Co-registered stem-matched pairs `(THÔ, H&E)` with
          synchronized 1:1 crop coordinates and synchronized D4 augmentation.
    """

    def __init__(
        self,
        data_roots: Union[str, Path, Sequence[Union[str, Path]]],
        split: str = "train",
        mode: str = "unpaired",
        manifest: Optional[Union[str, Path, PatientSplitManifest]] = DEFAULT_MANIFEST_PATH,
        magnifications: Sequence[str] = ("4X", "10X"),
        patch_size: int = 512,
        min_tissue_frac: float = 0.50,
        num_candidates: int = 16,
        prealign_3x3: bool = True,
        subroles: Optional[Sequence[str]] = None,
        max_samples_per_mag: int = 0,
        augment: Optional[bool] = None,
        default_magnification: str = "10X",
        seed: int = 2026,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
        if mode not in ("unpaired", "misaligned_paired", "paired"):
            raise ValueError(f"mode must be 'unpaired', 'misaligned_paired', or 'paired', got {mode!r}")

        if isinstance(data_roots, (str, Path)):
            self.data_roots = [Path(data_roots)]
        else:
            self.data_roots = [Path(p) for p in data_roots]

        self.split = split
        self.mode = mode
        self.magnifications = tuple(m.upper() for m in magnifications)
        self.patch_size = int(patch_size)
        self.min_tissue_frac = float(min_tissue_frac)
        self.num_candidates = int(num_candidates)
        self.prealign_3x3 = bool(prealign_3x3)
        self.max_samples_per_mag = int(max_samples_per_mag)
        self.augment = (split == "train") if augment is None else bool(augment)
        self.seed = int(seed)
        self._rng = random.Random(self.seed + {"train": 0, "val": 10_007, "test": 20_011}[split])

        if isinstance(manifest, PatientSplitManifest):
            self.manifest = manifest
        elif manifest is not None and Path(manifest).is_file():
            self.manifest = load_patient_split_manifest(manifest, allowed_root=None)
        else:
            self.manifest = build_patient_split_from_roots(self.data_roots, seed=self.seed)

        # In misaligned_paired train mode, automatically exclude single-domain aux cases if subroles exist
        effective_subroles = subroles
        if (
            effective_subroles is None
            and mode == "misaligned_paired"
            and split == "train"
            and "train_core_bilateral" in set(self.manifest.hash_to_subrole.values())
        ):
            effective_subroles = ("train_core_bilateral",)

        allowed_patients = self.manifest.allowed_hashes(split, subroles=effective_subroles)
        all_records, self.duplicates_removed = discover_deduplicated_slides(
            self.data_roots,
            known_hashes=self.manifest.all_known_hashes or None,
            default_magnification=default_magnification,
        )

        # Filter strictly to allowed patients in this split and requested magnifications
        self.records = [
            r
            for r in all_records
            if r.patient_hash in allowed_patients and r.magnification in self.magnifications
        ]

        self.tho_by_mag: Dict[str, List[SlideRecord]] = {}
        self.he_by_mag: Dict[str, List[SlideRecord]] = {}
        for rec in self.records:
            if rec.domain == "tho":
                self.tho_by_mag.setdefault(rec.magnification, []).append(rec)
            else:
                self.he_by_mag.setdefault(rec.magnification, []).append(rec)

        self.active_items: List[Tuple[SlideRecord, Optional[SlideRecord]]] = []
        self._alignment_cache: Dict[Tuple[str, str], Tuple[np.ndarray, float]] = {}
        self.set_epoch(1)

    @property
    def patient_hashes(self) -> Set[str]:
        """Return unique anonymized patient hashes active in this dataset split."""
        return {r.patient_hash for r in self.records}

    def set_epoch(self, epoch: int) -> None:
        """Build epoch sample list with strict magnification matching (`4X<->4X`, `10X<->10X`)."""
        self.active_items.clear()
        ep_rng = random.Random(self.seed + int(epoch) * 997)

        for mag in sorted(self.tho_by_mag.keys()):
            tho_pool = list(self.tho_by_mag.get(mag, []))
            he_pool = list(self.he_by_mag.get(mag, []))
            if not tho_pool or not he_pool:
                continue

            items_mag: List[Tuple[SlideRecord, Optional[SlideRecord]]] = []
            if self.mode == "unpaired":
                for t_rec in tho_pool:
                    items_mag.append((t_rec, None))
            elif self.mode == "paired":
                he_by_stem: Dict[str, SlideRecord] = {}
                for h_rec in he_pool:
                    h_stem = h_rec.path.stem
                    clean_stem = re.sub(r"(?:^|[_\-])(he|gt|nhuom|stained)(?:$|[_\-])", "_", h_stem, flags=re.I)
                    he_by_stem[h_stem.lower()] = h_rec
                    he_by_stem[clean_stem.strip("_").lower()] = h_rec
                for t_rec in tho_pool:
                    t_stem = t_rec.path.stem
                    clean_t = re.sub(r"(?:^|[_\-])(tho|unstained|chua_nhuom)(?:$|[_\-])", "_", t_stem, flags=re.I)
                    match = he_by_stem.get(t_stem.lower()) or he_by_stem.get(clean_t.strip("_").lower())
                    if match is not None and match.patient_hash == t_rec.patient_hash:
                        items_mag.append((t_rec, match))
            elif self.mode == "misaligned_paired":
                he_by_pat: Dict[str, List[SlideRecord]] = {}
                for h_rec in he_pool:
                    he_by_pat.setdefault(h_rec.patient_hash, []).append(h_rec)
                for idx_t, t_rec in enumerate(tho_pool):
                    cands = he_by_pat.get(t_rec.patient_hash, [])
                    if not cands:
                        continue
                    same_sec = [c for c in cands if c.section_tag and c.section_tag == t_rec.section_tag]
                    target_pool = same_sec if same_sec else cands
                    chosen_he = (
                        target_pool[idx_t % len(target_pool)]
                        if self.split != "train"
                        else ep_rng.choice(target_pool)
                    )
                    items_mag.append((t_rec, chosen_he))

            if self.split == "train" and self.max_samples_per_mag > 0 and len(items_mag) > self.max_samples_per_mag:
                ep_rng.shuffle(items_mag)
                items_mag = items_mag[: self.max_samples_per_mag]
            self.active_items.extend(items_mag)

    def __len__(self) -> int:
        return len(self.active_items)

    def _crop_fullfov_multiple_32(self, img_m11: torch.Tensor) -> torch.Tensor:
        _, h, w = img_m11.shape
        if h < 32 or w < 32:
            img_m11 = _pad_to_min_size_m11(img_m11.unsqueeze(0), 32, 32).squeeze(0)
            _, h, w = img_m11.shape
        th, tw = (h // 32) * 32, (w // 32) * 32
        y0, x0 = (h - th) // 2, (w - tw) // 2
        return img_m11[:, y0 : y0 + th, x0 : x0 + tw]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        tho_rec, paired_he_rec = self.active_items[idx]
        mag = tho_rec.magnification
        det_rng = random.Random(self.seed + idx) if self.split != "train" else self._rng

        if self.mode == "unpaired":
            tho_full = load_native_rgb_m11(tho_rec.path)
            native_hw = (int(tho_full.shape[1]), int(tho_full.shape[2]))
            if self.patch_size <= 0:
                tho_patch = self._crop_fullfov_multiple_32(tho_full)
                _, m_t = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
                tho_frac = float(m_t.mean().item())
                coords = (0, 0)
            else:
                tho_patch, tho_frac, coords = sample_native_tissue_patch(
                    tho_full,
                    patch_size=self.patch_size,
                    is_he=False,
                    min_tissue_frac=self.min_tissue_frac,
                    num_candidates=self.num_candidates,
                    rng=det_rng,
                )

            he_pool = self.he_by_mag[mag]
            best_he_patch: Optional[torch.Tensor] = None
            best_he_rec = he_pool[idx % len(he_pool)]
            best_he_frac = -1.0
            retries = 1 if self.split != "train" else min(6, len(he_pool))
            for attempt in range(retries):
                cand_rec = he_pool[idx % len(he_pool)] if self.split != "train" else det_rng.choice(he_pool)
                he_full = load_native_rgb_m11(cand_rec.path)
                if self.patch_size <= 0:
                    he_patch = self._crop_fullfov_multiple_32(he_full)
                    _, m_he, valid_he = white_balance_he_and_chromatic_mask((he_patch * 0.5 + 0.5).clamp(0.0, 1.0))
                    he_frac = float(m_he.mean().item())
                else:
                    he_patch, he_frac, _ = sample_native_tissue_patch(
                        he_full,
                        patch_size=self.patch_size,
                        is_he=True,
                        min_tissue_frac=self.min_tissue_frac,
                        num_candidates=self.num_candidates,
                        rng=det_rng,
                    )
                    _, _, valid_he = white_balance_he_and_chromatic_mask((he_patch * 0.5 + 0.5).clamp(0.0, 1.0))
                if he_frac > best_he_frac:
                    best_he_patch, best_he_rec, best_he_frac = he_patch, cand_rec, he_frac
                if bool(valid_he.item()) and he_frac >= self.min_tissue_frac:
                    break
            assert best_he_patch is not None

            if self.augment:
                tho_patch = _apply_d4_augment(
                    tho_patch,
                    k_rot=det_rng.randint(0, 3) if self.patch_size > 0 else 0,
                    flip_h=det_rng.random() < 0.5,
                    flip_v=det_rng.random() < 0.5,
                )
                best_he_patch = _apply_d4_augment(
                    best_he_patch,
                    k_rot=det_rng.randint(0, 3) if self.patch_size > 0 else 0,
                    flip_h=det_rng.random() < 0.5,
                    flip_v=det_rng.random() < 0.5,
                )

            m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
            return {
                "unstained": tho_patch,
                "he": best_he_patch,
                "m_glass": m_glass,
                "m_tissue": m_tissue,
                "mag": mag,
                "mode": self.mode,
                "is_paired": False,
                "pair_iou": 0.0,
                "transform_3x3": torch.eye(3, dtype=torch.float32),
                "patient_hash_unstained": tho_rec.patient_hash,
                "patient_hash_he": best_he_rec.patient_hash,
                "unstained_path": str(tho_rec.path),
                "he_path": str(best_he_rec.path),
                "unstained_tissue_frac": float(tho_frac),
                "he_tissue_frac": float(best_he_frac),
                "native_hw": torch.tensor(native_hw, dtype=torch.int64),
                "crop_yx": torch.tensor(coords, dtype=torch.int64),
            }

        # Paired or Misaligned-Paired branch (same patient, same magnification)
        assert paired_he_rec is not None
        tho_01 = load_native_rgb_01(tho_rec.path)
        he_01 = load_native_rgb_01(paired_he_rec.path)
        native_hw = (int(tho_01.shape[0]), int(tho_01.shape[1]))

        if self.mode == "misaligned_paired" and self.prealign_3x3:
            cache_key = (str(tho_rec.path), str(paired_he_rec.path))
            if cache_key in self._alignment_cache:
                H_3x3, pair_iou = self._alignment_cache[cache_key]
                h, w, _ = tho_01.shape
                if he_01.shape[:2] != (h, w):
                    glass_fill = np.percentile(he_01.reshape(-1, 3), 95, axis=0).astype(np.float32)
                    canvas = np.broadcast_to(glass_fill, (h, w, 3)).copy()
                    ch, cw = min(h, he_01.shape[0]), min(w, he_01.shape[1])
                    canvas[:ch, :cw] = he_01[:ch, :cw]
                    he_01 = canvas
                glass_rgb = tuple(float(x) for x in np.percentile(he_01.reshape(-1, 3), 95, axis=0))
                he_aligned_01 = np.clip(
                    cv2.warpPerspective(
                        he_01,
                        H_3x3,
                        (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=glass_rgb,
                    ).astype(np.float32),
                    0.0,
                    1.0,
                )
            else:
                he_aligned_01, H_3x3, pair_iou = align_misaligned_pair_3x3(tho_01, he_01)
                self._alignment_cache[cache_key] = (H_3x3, pair_iou)
        else:
            H_3x3 = np.eye(3, dtype=np.float64)
            h, w, _ = tho_01.shape
            if he_01.shape[:2] != (h, w):
                glass_fill = np.percentile(he_01.reshape(-1, 3), 95, axis=0).astype(np.float32)
                canvas = np.broadcast_to(glass_fill, (h, w, 3)).copy()
                ch, cw = min(h, he_01.shape[0]), min(w, he_01.shape[1])
                canvas[:ch, :cw] = he_01[:ch, :cw]
                he_aligned_01 = canvas
            else:
                he_aligned_01 = he_01
            pair_iou = 1.0 if self.mode == "paired" else 0.0

        tho_m11 = torch.from_numpy(np.ascontiguousarray(tho_01.transpose(2, 0, 1))) * 2.0 - 1.0
        he_m11 = torch.from_numpy(np.ascontiguousarray(he_aligned_01.transpose(2, 0, 1))) * 2.0 - 1.0

        if self.patch_size <= 0:
            tho_patch = self._crop_fullfov_multiple_32(tho_m11)
            he_patch = self._crop_fullfov_multiple_32(he_m11)
            coords = (0, 0)
        else:
            # Synchronized 1:1 crop maximizing joint tissue overlap (CASE-041)
            _, mt_tho = compute_adaptive_tissue_glass_masks((tho_m11 * 0.5 + 0.5).clamp(0.0, 1.0))
            _, mt_he, _ = white_balance_he_and_chromatic_mask((he_m11 * 0.5 + 0.5).clamp(0.0, 1.0))
            joint_mask = torch.minimum(mt_tho, mt_he)
            if float(joint_mask.max().item()) < 0.10:
                joint_mask = 0.5 * (mt_tho + mt_he)

            tho_patch, _, coords = sample_native_tissue_patch(
                tho_m11,
                patch_size=self.patch_size,
                is_he=False,
                min_tissue_frac=self.min_tissue_frac,
                num_candidates=self.num_candidates,
                rng=det_rng,
                precomputed_mask=joint_mask,
            )
            he_padded = _pad_to_min_size_m11(he_m11.unsqueeze(0), self.patch_size, self.patch_size).squeeze(0)
            y0, x0 = coords
            he_patch = he_padded[:, y0 : y0 + self.patch_size, x0 : x0 + self.patch_size]

        if self.augment:
            k_rot = det_rng.randint(0, 3) if self.patch_size > 0 else 0
            fh = det_rng.random() < 0.5
            fv = det_rng.random() < 0.5
            tho_patch = _apply_d4_augment(tho_patch, k_rot=k_rot, flip_h=fh, flip_v=fv)
            he_patch = _apply_d4_augment(he_patch, k_rot=k_rot, flip_h=fh, flip_v=fv)

        m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
        _, m_he_tissue, _ = white_balance_he_and_chromatic_mask((he_patch * 0.5 + 0.5).clamp(0.0, 1.0))
        return {
            "unstained": tho_patch,
            "he": he_patch,
            "m_glass": m_glass,
            "m_tissue": m_tissue,
            "mag": mag,
            "mode": self.mode,
            "is_paired": True,
            "pair_iou": float(pair_iou),
            "transform_3x3": torch.from_numpy(H_3x3.astype(np.float32)),
            "patient_hash_unstained": tho_rec.patient_hash,
            "patient_hash_he": paired_he_rec.patient_hash,
            "unstained_path": str(tho_rec.path),
            "he_path": str(paired_he_rec.path),
            "unstained_tissue_frac": float(m_tissue.mean().item()),
            "he_tissue_frac": float(m_he_tissue.mean().item()),
            "native_hw": torch.tensor(native_hw, dtype=torch.int64),
            "crop_yx": torch.tensor(coords, dtype=torch.int64),
        }
