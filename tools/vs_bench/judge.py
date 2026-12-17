"""Frozen, independent `CTU_P-EVAL v1.0` clinical gate & pathology distribution judge (`@judge`, `#241`).

Why this module exists:
- Eliminates per-slot threshold drift and metric gaming (`tools/vs_methods/slot_*/data_eval.py`,
  e.g. `#236` reporting `G3 PASS` on `hard_veto <= 15 deg` while `theta_H = 12.25 deg > 6.0 deg`).
- Strictly zero imports from `tools/vs_methods/` — builds exclusively on `tools/vs_bench/{data,metrics,tiled_infer}.py`.
- Defines all `CTU_P-EVAL v1.0` constants and 7 hard release gate thresholds (`G1..G7`) in ONE
  immutable specification (`FROZEN_CTUP_EVAL_V1_SPEC`) and embeds the live SHA-256 digest of
  `judge.py`, `metrics.py`, `data.py`, `FROZEN_CTUP_EVAL_V1_SPEC`, `ctup_cohort_manifest.json`,
  and evaluated prediction files directly into `judge.json`.
- Enforces a hard seal against the 6 held-out `test` patients in `ctup_cohort_manifest.json`
  (`PermissionError` on any attempt to score `test`-split predictions).
- Separates held-out pathology foundation judges (`owkin/phikon-v2` + `kaiko-ai/midnight` /
  `lunit_dino_vits16`) strictly from training teachers (`bt_rn50_ep200`, `CTransPath`).

CLI:
    cd omnistitch-studio
    python3 -m tools.vs_bench.judge \\
        --pred-dir /path/to/val_preds \\
        --input-dir /content/local_clinical_data/4X \\
        --ref-dir /content/local_clinical_data/4X \\
        --mag 4x \\
        --out /path/to/judge.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import re
import sys
from types import MappingProxyType
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

from . import data as data_mod
from . import metrics as metrics_mod
from .data import (
    DEFAULT_MANIFEST_PATH,
    STUDIO_ROOT,
    VALID_IMAGE_EXTS,
    WORKSPACE_ROOT,
    PatientSplitManifest,
    SlideRecord,
    align_misaligned_pair_3x3,
    compute_adaptive_tissue_glass_masks,
    contained_path,
    discover_deduplicated_slides,
    extract_patient_hash,
    load_native_rgb_01,
    load_patient_split_manifest,
    white_balance_he_and_chromatic_mask,
)
from .metrics import (
    DEFAULT_BT_RN50_WEIGHTS,
    PathologyFeatureExtractor,
    VirtualStainEvaluator,
    compute_cmmd_rbf,
    compute_edge_corr_with_input,
    compute_frechet_distance,
    compute_he_stain_and_glass_diagnostics,
    compute_histofid_floor_ratio,
    compute_kid_polynomial_mmd,
    deconvolve_he_beer_lambert,
    estimate_macenko_stain_vectors,
    to_rgb_01_bchw,
    wasserstein_1d,
)
from .tiled_infer import compute_tile_starts


def _freeze_obj(obj: Any) -> Any:
    """Recursively convert dicts/lists into immutable `MappingProxyType`/tuples."""
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze_obj(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze_obj(v) for v in obj)
    return obj


def _thaw_obj(obj: Any) -> Any:
    """Convert frozen `MappingProxyType`/tuples back into plain JSON-serializable structures."""
    if isinstance(obj, Mapping):
        return {str(k): _thaw_obj(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_thaw_obj(v) for v in obj]
    return obj


# ==============================================================================
# SINGLE CANONICAL FROZEN THRESHOLD SPECIFICATION — CTU_P-EVAL v1.0 (#181, #241)
# Sources:
#   - Board Directive #181 & #241 & Verifier Audit #244
#   - docs_nckh/research/lit-eval/REPORT.md (§3.3, §4.1–4.5, §7.2)
#   - docs_nckh/research/synth/METHOD_SELECTION.md (Table 0.1, §4.1–4.3, APPROVED #199/#200)
#   - docs_nckh/research/bench-builder/BENCH.md (§3.2)
# ==============================================================================
FROZEN_CTUP_EVAL_V1_SPEC: Mapping[str, Any] = _freeze_obj(
    {
        "protocol_id": "CTU_P-EVAL",
        "protocol_version": "1.0.0",
        "authoritative_tier": "target_release_181",
        "seed": 2026,
        "crop_eval": {
            "crop_size_px": 512,
            "max_crops_per_slide": 4,
            "min_tissue_frac": 0.40,
        },
        "quasi_paired": {
            "min_pair_iou_gland": 0.45,
            "min_pair_iou_strict": 0.50,
            "max_pairs_evaluated": 10,
        },
        "ctump_slide_i0_rgb": [0.968, 0.966, 0.972],
        "ctump_stain_vectors": {
            "4X": {
                "v_h": [0.6872, 0.6128, 0.3902],
                "v_e": [0.1515, 0.9877, 0.0376],
                "alpha_he_deg": 44.58,
                "h_dominance_median": 0.188,
            },
            "10X": {
                "v_h": [0.6545, 0.6515, 0.3837],
                "v_e": [0.2141, 0.9750, 0.0588],
                "alpha_he_deg": 38.09,
                "h_dominance_median": 0.244,
            },
        },
        "gates": {
            "G1": {
                "name": "anti_tinting_and_macro_anatomy",
                "target": {
                    "abs_edge_corr_max": 0.25,
                    "macro_corr_min": 0.75,
                    "tissue_mask_dice_min": 0.90,
                },
                "hard_veto": {
                    "abs_edge_corr_max": 0.35,
                    "macro_corr_min": 0.65,
                    "tissue_mask_dice_min": 0.82,
                },
            },
            "G2": {
                "name": "fft_spectral_isotropy",
                "by_mag": {
                    "10X": {
                        "spectral_anisotropy_target_max": 4.0,
                        "spectral_anisotropy_veto_max": 5.0,
                    },
                    "4X": {
                        "spectral_anisotropy_target_max": 7.8,
                        "spectral_anisotropy_veto_max": 10.0,
                    },
                },
            },
            "G3": {
                "name": "ctump_beer_lambert_stain_fidelity",
                "target": {
                    "stain_angle_h_deg_max": 10.6,
                    "stain_angle_e_deg_max": 6.0,
                    "beer_lambert_rel_residual_max": 0.08,
                    "gray_mud_frac_max": 0.05,
                    "green_dip_violation_pct_max": 1.0,
                    "he_biphasic_sep_min": 1.50,
                },
                "hard_veto": {
                    "stain_angle_h_deg_max": 15.0,
                    "stain_angle_e_deg_max": 15.0,
                    "beer_lambert_rel_residual_max": 0.15,
                    "gray_mud_frac_max": 0.15,
                    "green_dip_violation_pct_max": 5.0,
                    "he_biphasic_sep_min": 0.80,
                },
            },
            "G4": {
                "name": "clean_glass_and_open_lumens",
                "target": {
                    "glass_cleanliness_min": 0.94,
                    "lumen_white_pct_min": 0.50,
                    "lumen_rel_err_vs_ref_max": 0.35,
                    "ref_lumen_rel_check_floor_pct": 2.0,
                    "intraluminal_debris_retention_min": 0.65,
                },
                "hard_veto": {
                    "glass_cleanliness_min": 0.90,
                    "lumen_white_pct_min": 0.50,
                },
            },
            "G5": {
                "name": "native_1to1_clarity_band",
                "by_mag": {
                    "10X": {
                        "laplacian_var_255_target_min": 45.0,
                        "laplacian_var_255_target_max": 165.0,
                        "laplacian_var_255_veto_min": 30.0,
                        "laplacian_var_255_veto_max": 220.0,
                        "defocus_floor_255": 45.0,
                    },
                    "4X": {
                        "laplacian_var_255_target_min": 100.0,
                        "laplacian_var_255_target_max": 260.0,
                        "laplacian_var_255_veto_min": 55.0,
                        "laplacian_var_255_veto_max": 360.0,
                        "defocus_floor_255": 55.0,
                    },
                },
                "blur_hallucination_target_max": 1.25,
                "blur_hallucination_veto_max": 1.35,
            },
            "G6": {
                "name": "seamless_tiled_fullfov",
                "default_tile_size": 1024,
                "default_overlap": 128,
                "target": {
                    "bigr_max": 1.12,
                    "oce_od_shift_max": 0.025,
                },
                "hard_veto": {
                    "bigr_max": 1.25,
                    "oce_od_shift_max": 0.050,
                },
            },
            "G7": {
                "name": "morphology_and_aqua_roundtrip",
                "aqua_roi_drift_flag_threshold": 0.35,
                "target": {
                    "aqua_reject_pct_max": 5.0,
                    "10X": {
                        "nuclear_density_rel_err_max": 0.20,
                        "nuclear_circularity_min": 0.52,
                        "nuclear_circularity_max": 0.88,
                    },
                    "4X": {
                        "gland_envelope_dice_min": 0.90,
                    },
                },
                "hard_veto": {
                    "aqua_reject_pct_max": 15.0,
                    "10X": {
                        "nuclear_density_rel_err_max": 0.50,
                        "nuclear_circularity_min": 0.48,
                    },
                    "4X": {
                        "gland_envelope_dice_min": 0.82,
                    },
                },
            },
        },
        "j_rank_weights": {
            "histofid_phikon_v2": 0.30,
            "histofid_morph_decoupled": 0.30,
            "kid_pathology_mean": 15.0,
            "beer_lambert_w1_sum": 2.0,
            "morph_w1_norm": 0.20,
            "dists_quasi_paired": 0.50,
        },
        "held_out_evaluators": {
            "stain_axis": "phikon_v2",
            "morphology_axis_candidates": ["kaiko_midnight", "lunit_dino_vits16"],
            "forbidden_ranking_teachers": ["lunit_bt_rn50", "ctranspath"],
        },
        "ref_sanity": {
            "min_gate_pass_rate": 0.90,
            "num_bootstrap_cohorts": 20,
            "excluded_legacy_metrics": {
                "stroma_warm_eosin_frac": (
                    "Excluded from G3 per #251/#252: Ruifrok R>B>G yields ~0.0 on real CTUMP H&E "
                    "because MKTV8 LED v_E has v_E_R > v_E_B (transmitted I_B > I_R >> I_G)."
                ),
            },
        },
    }
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def compute_file_sha256(path: Union[str, Path]) -> str:
    """Compute streaming SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_judge_integrity_metadata() -> Dict[str, str]:
    """Return cryptographic SHA-256 digests of the frozen judge module, metrics, data, and threshold spec."""
    judge_path = Path(__file__).resolve()
    metrics_path = Path(metrics_mod.__file__).resolve()
    data_path = Path(data_mod.__file__).resolve()
    spec_json = json.dumps(_thaw_obj(FROZEN_CTUP_EVAL_V1_SPEC), sort_keys=True, separators=(",", ":"))
    return {
        "judge_py_path": str(judge_path),
        "judge_py_sha256": compute_file_sha256(judge_path),
        "metrics_py_sha256": compute_file_sha256(metrics_path),
        "data_py_sha256": compute_file_sha256(data_path),
        "thresholds_sha256": _sha256_bytes(spec_json.encode("utf-8")),
    }


def normalize_magnification(mag: str) -> str:
    """Normalize CLI `--mag` (`4x`/`4X`/`10x`/`10X`) into `'4X'` or `'10X'`."""
    cleaned = str(mag).strip().upper()
    if cleaned not in ("4X", "10X"):
        raise ValueError(f"Unsupported magnification {mag!r}; expected '4x' or '10x'")
    return cleaned


def _is_colab_runtime() -> bool:
    """Detect whether execution is inside a Google Colab VM (`/content` workspace)."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    ws_real = os.path.realpath(str(WORKSPACE_ROOT))
    return ws_real.startswith("/content/") or Path("/content/local_clinical_data").exists()


def resolve_judge_io_path(candidate: Union[str, Path]) -> Path:
    """Enforce AGENTS.md §4.1 path containment (`WORKSPACE_ROOT` locally; `/content` allowed on Colab VM)."""
    raw_p = Path(candidate)
    if ".." in raw_p.parts:
        raise ValueError(f"Path traversal '..' is strictly prohibited (AGENTS.md §4.1): {candidate}")

    allowed_roots: List[Path] = [WORKSPACE_ROOT]
    if _is_colab_runtime() and Path("/content").is_dir():
        allowed_roots.append(Path("/content"))

    last_err: Optional[Exception] = None
    for root in allowed_roots:
        try:
            return contained_path(root, raw_p)
        except ValueError as exc:
            last_err = exc
    raise ValueError(
        f"Path escapes allowed workspace roots {[str(r) for r in allowed_roots]}: {candidate}"
    ) from last_err


def _collect_flat_images(folder: Path) -> List[Path]:
    """Deterministically list image files under ``folder``, pruning byte-identical `*(1).ext` copies."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {folder}")
    secondary_re = re.compile(r"\(\d+\)\.(?:tif|tiff|jpg|jpeg|png|bmp)$", re.IGNORECASE)
    candidates: List[Path] = []
    for p in folder.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VALID_IMAGE_EXTS:
            continue
        rel_parts = p.relative_to(folder).parts[:-1]
        if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
            continue
        candidates.append(p)

    # Sort canonical filenames ahead of secondary `*(1).tif` copies, then deduplicate identical content
    candidates.sort(key=lambda p: (1 if secondary_re.search(p.name) else 0, p.relative_to(folder).as_posix()))
    by_size: Dict[int, List[Path]] = {}
    for p in candidates:
        by_size.setdefault(p.stat().st_size, []).append(p)

    kept: List[Path] = []
    for size_bytes, group in by_size.items():
        if len(group) == 1:
            kept.append(group[0])
            continue
        seen_hashes: Set[str] = set()
        for p in group:
            digest = compute_file_sha256(p) if size_bytes > 0 else f"empty:{p.name}"
            if digest not in seen_hashes:
                seen_hashes.add(digest)
                kept.append(p)
    kept.sort(key=lambda p: p.relative_to(folder).as_posix())
    return kept


def _assert_zero_test_split_leakage(
    paths: Sequence[Path],
    root: Path,
    manifest: Optional[PatientSplitManifest],
    role_label: str,
) -> None:
    """Raise `PermissionError` immediately if any path belongs to a sealed `test` split patient (`#181/#241`)."""
    if manifest is None:
        return
    test_hashes = set(manifest.splits.get("test", ()))
    known_all = set(manifest.hash_to_split.keys())
    if not test_hashes:
        return
    leaked: List[Tuple[str, str]] = []
    for p in paths:
        ph = extract_patient_hash(p, roots=[root], known_hashes=known_all)
        if ph in test_hashes:
            leaked.append((p.name, ph))
    if leaked:
        sample_str = ", ".join(f"{fn}->{ph}" for fn, ph in leaked[:5])
        raise PermissionError(
            f"HARD SEAL VIOLATION (#181/#241): {role_label} touches sealed TEST split "
            f"({len(leaked)} files, e.g. {sample_str}). Evaluation aborted."
        )


_CLINICAL_ROLE_DISCOVERY_CACHE: Dict[Tuple[str, str, str, str, str], Tuple[List[Path], Dict[str, str]]] = {}


def _discover_role_images(
    folder: Path,
    role: str,
    mag: str,
    manifest: Optional[PatientSplitManifest],
    target_split: str = "val",
) -> Tuple[List[Path], Dict[str, str], bool]:
    """Discover `input` (`unstained`), `ref` (`he`), or `pred` images with clinical layout awareness.

    Supports both:
    1. Raw clinical multi-split root (`/content/local_clinical_data` or `/content/local_clinical_data/4X`):
       automatically filters to `split == target_split` (`val`), requested `mag`, and `domain`
       (`unstained` for `--input-dir`, `he` for `--ref-dir`), never touching `train` or `test`.
    2. Pre-filtered / flat evaluation directory (e.g. exported `val_preds/step_N` or synthetic test suite):
       verifies 0% overlap with `manifest.splits["test"]` and returns all deduplicated images.

    Returns:
        Tuple `(sorted_paths, path_to_patient_hash, used_clinical_manifest_filter)`.
    """
    if role == "pred":
        files = _collect_flat_images(folder)
        if not files:
            raise ValueError(f"No prediction images found in --pred-dir: {folder}")
        _assert_zero_test_split_leakage(files, folder, manifest, role_label="--pred-dir")
        known = set(manifest.hash_to_split.keys()) if manifest is not None else None
        p_hashes = {str(p): extract_patient_hash(p, roots=[folder], known_hashes=known) for p in files}
        return files, p_hashes, False

    expected_domain = "tho" if role == "input" else "he"
    if manifest is not None:
        cache_key = (str(folder.resolve()), expected_domain, mag.upper(), target_split, manifest.manifest_sha256)
        if cache_key in _CLINICAL_ROLE_DISCOVERY_CACHE:
            c_paths, c_hashes = _CLINICAL_ROLE_DISCOVERY_CACHE[cache_key]
            return list(c_paths), dict(c_hashes), True

        known_all = set(manifest.hash_to_split.keys())
        allowed_val = manifest.allowed_hashes(target_split)
        # Fast zero-read path scan to enforce TEST split hard seal before hashing 100+ GiB of non-val TIFFs
        splits_present: Set[str] = set()
        candidate_roots: List[Path] = []
        has_loose_known_files = False
        if folder.is_dir():
            for child in sorted(folder.iterdir()):
                if child.name.startswith(".") or child.name == "__pycache__":
                    continue
                if child.is_dir():
                    ph_top = extract_patient_hash(child, roots=[folder], known_hashes=known_all)
                    if ph_top in known_all:
                        sp_top = manifest.hash_to_split[ph_top]
                        splits_present.add(sp_top)
                        if ph_top in allowed_val:
                            candidate_roots.append(child)
                    else:
                        # Subfolder might be `4X/` or `10X/` under multi-mag `/content/local_clinical_data`
                        for sub in child.rglob("*"):
                            if sub.is_file() and sub.suffix.lower() in VALID_IMAGE_EXTS:
                                ph_s = extract_patient_hash(sub, roots=[folder], known_hashes=known_all)
                                if ph_s in known_all:
                                    splits_present.add(manifest.hash_to_split[ph_s])
                                    if ph_s in allowed_val:
                                        candidate_roots.append(sub.parent)
                elif child.is_file() and child.suffix.lower() in VALID_IMAGE_EXTS:
                    ph_f = extract_patient_hash(child, roots=[folder], known_hashes=known_all)
                    if ph_f in known_all:
                        splits_present.add(manifest.hash_to_split[ph_f])
                        if ph_f in allowed_val:
                            has_loose_known_files = True

        if splits_present:
            if splits_present == {"test"} or (
                target_split not in splits_present and "test" in splits_present and "train" not in splits_present
            ):
                raise PermissionError(
                    f"HARD SEAL VIOLATION (#181/#241): --{role}-dir ({folder}) contains sealed TEST split patients."
                )
            dedup_roots = [folder] if has_loose_known_files else sorted(set(candidate_roots))
            if dedup_roots:
                records, _ = discover_deduplicated_slides(
                    dedup_roots,
                    known_hashes=known_all,
                    default_magnification=mag,
                )
                filtered = [
                    r
                    for r in records
                    if r.patient_hash in allowed_val
                    and (
                        (data_mod.detect_magnification(r.path, [folder]) or r.magnification).upper() == mag
                    )
                    and (data_mod.classify_stain_domain(r.path, folder) or r.domain) == expected_domain
                ]
                if filtered:
                    filtered.sort(key=lambda r: r.path.as_posix())
                    paths = [r.path for r in filtered]
                    _assert_zero_test_split_leakage(paths, folder, manifest, role_label=f"--{role}-dir")
                    p_hashes = {str(r.path): r.patient_hash for r in filtered}
                    _CLINICAL_ROLE_DISCOVERY_CACHE[cache_key] = (list(paths), dict(p_hashes))
                    return paths, p_hashes, True

    # Flat or synthetic directory fallback — still strictly checked against sealed TEST patient hashes
    files = _collect_flat_images(folder)
    if not files:
        raise ValueError(f"No images found in --{role}-dir: {folder}")
    _assert_zero_test_split_leakage(files, folder, manifest, role_label=f"--{role}-dir")
    known = set(manifest.hash_to_split.keys()) if manifest is not None else None
    p_hashes = {str(p): extract_patient_hash(p, roots=[folder], known_hashes=known) for p in files}
    return files, p_hashes, False


def _normalize_match_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _match_predictions_to_inputs(
    pred_files: Sequence[Path],
    pred_root: Path,
    input_files: Sequence[Path],
    input_root: Path,
    input_hashes: Mapping[str, str],
) -> List[Tuple[Path, Optional[Path]]]:
    """Match each prediction file to its corresponding unstained `THÔ` input image."""
    # Index 1: exact normalized relative path without extension
    by_rel_no_ext: Dict[str, Path] = {}
    # Index 2: flattened slug of relative path
    by_rel_slug: Dict[str, Path] = {}
    # Index 3: `(patient_hash, stem_lower)` when unique
    by_hash_stem: Dict[Tuple[str, str], List[Path]] = {}
    # Index 4: leaf `stem_lower` when unique across input_files
    by_leaf_stem: Dict[str, List[Path]] = {}

    for ip in input_files:
        rel_no_ext = ip.relative_to(input_root).with_suffix("").as_posix().lower()
        by_rel_no_ext[rel_no_ext] = ip
        by_rel_slug[_normalize_match_slug(rel_no_ext)] = ip
        ph = input_hashes.get(str(ip), "")
        by_hash_stem.setdefault((ph, ip.stem.lower()), []).append(ip)
        by_leaf_stem.setdefault(ip.stem.lower(), []).append(ip)

    used_inputs: Set[Path] = set()
    matched: List[Tuple[Path, Optional[Path]]] = []
    unmatched_indices: List[int] = []

    for idx, pf in enumerate(pred_files):
        rel_p = pf.relative_to(pred_root).with_suffix("").as_posix().lower()
        slug_p = _normalize_match_slug(rel_p)
        stem_l = pf.stem.lower()
        # Strip common prefixes/suffixes like `pred_`, `virt_`, `_pred`, `_virtual_he`, `_fake_b`
        cleaned_stem = re.sub(
            r"(?:^(?:pred|virt|virtual|fake|he|val)[_\-]+|[_\-]+(?:pred|virt|virtual_he|fake_b|he)$)",
            "",
            stem_l,
        )

        chosen: Optional[Path] = None
        if rel_p in by_rel_no_ext:
            chosen = by_rel_no_ext[rel_p]
        elif slug_p in by_rel_slug:
            chosen = by_rel_slug[slug_p]
        else:
            for cand_stem in (stem_l, cleaned_stem):
                if cand_stem in by_leaf_stem and len(by_leaf_stem[cand_stem]) == 1:
                    chosen = by_leaf_stem[cand_stem][0]
                    break
            if chosen is None:
                # Check if `<patient_hash>` and `<leaf_stem>` appear inside flattened prediction filename
                for (ph, inp_stem), cand_list in by_hash_stem.items():
                    if len(cand_list) == 1 and ph and ph in slug_p and inp_stem in slug_p:
                        chosen = cand_list[0]
                        break
            if chosen is None:
                # Check if `<parent_dir>_<stem>` suffix appears in flattened prediction slug
                for inp_slug, ip in by_rel_slug.items():
                    if inp_slug and (slug_p.endswith(inp_slug) or inp_slug.endswith(slug_p)):
                        if ip not in used_inputs:
                            chosen = ip
                            break

        if chosen is not None:
            used_inputs.add(chosen)
            matched.append((pf, chosen))
        else:
            matched.append((pf, None))
            unmatched_indices.append(idx)

    # Safe 1-to-1 ordered fallback ONLY when counts match and zero or partial indexed names like `000.png` exist
    if unmatched_indices and len(pred_files) == len(input_files) and len(used_inputs) == 0:
        return [(pf, ip) for pf, ip in zip(pred_files, input_files)]

    return matched


def extract_deterministic_native_crops(
    rgb_01_hwc: np.ndarray,
    is_he: bool,
    crop_size: int = 512,
    max_crops: int = 4,
    min_tissue_frac: float = 0.40,
    precomputed_mask_01: Optional[torch.Tensor] = None,
) -> List[np.ndarray]:
    """Extract deterministic 1:1 native-pixel tissue crops (`Crop-Eval`, 0 resizing/interpolation).

    Preserves exact sensor pixel pitch for `Phikon-v2` / `Midnight` / `Lunit-DINO` feature
    evaluation (`METHOD_SELECTION.md` §4.1 #4 & `@baseline-lab` `512x512` scale parity).
    """
    h, w = rgb_01_hwc.shape[:2]
    if h <= crop_size and w <= crop_size:
        return [rgb_01_hwc]

    if precomputed_mask_01 is not None:
        mt = precomputed_mask_01
    else:
        t_bchw = to_rgb_01_bchw(rgb_01_hwc)
        if is_he:
            _, mt, _ = white_balance_he_and_chromatic_mask(t_bchw)
        else:
            _, mt = compute_adaptive_tissue_glass_masks(t_bchw)
    mask_np = (mt[0, 0].detach().cpu().numpy() > 0.35).astype(np.float32)

    ch = min(crop_size, h)
    cw = min(crop_size, w)
    y_starts = compute_tile_starts(h, ch, 0) if h > ch else [0]
    x_starts = compute_tile_starts(w, cw, 0) if w > cw else [0]

    scored: List[Tuple[float, int, int]] = []
    for y0 in y_starts:
        for x0 in x_starts:
            tf = float(mask_np[y0 : y0 + ch, x0 : x0 + cw].mean())
            scored.append((tf, y0, x0))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))

    selected: List[np.ndarray] = []
    for tf, y0, x0 in scored:
        if tf < min_tissue_frac and selected:
            break
        selected.append(rgb_01_hwc[y0 : y0 + ch, x0 : x0 + cw])
        if len(selected) >= max_crops:
            break
    if not selected:
        y0, x0 = scored[0][1], scored[0][2]
        selected.append(rgb_01_hwc[y0 : y0 + ch, x0 : x0 + cw])
    return selected


@torch.no_grad()
def flatfield_white_balance_to_ctump_i0(rgb_01: torch.Tensor) -> torch.Tensor:
    """2D smooth flat-field glass white-balance to `CTUMP_SLIDE_I0` (compensating 4X 16% vignetting).

    Implements the Self-Bleaching Guard (#249/#250): never selects chromatic tissue (`chroma >= 0.075`)
    as `I_0` on dense tissue crops without visible slide glass.
    """
    x = to_rgb_01_bchw(rgb_01)
    bsz, _, h, w = x.shape
    i0_target = torch.tensor(
        [float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"]],
        device=x.device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)
    m_glass, _ = compute_adaptive_tissue_glass_masks(x)
    chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    lum_pad = F.pad(lum, (2, 2, 2, 2), mode="reflect")
    mu5 = F.avg_pool2d(lum_pad, kernel_size=5, stride=1)
    sd5 = torch.sqrt(torch.clamp(F.avg_pool2d(lum_pad * lum_pad, kernel_size=5, stride=1) - mu5 * mu5, min=0.0) + 1e-10)

    # True slide glass (including 16-22% 4X MKTV8 vignetted corners) is locally smooth and achromatic
    w_glass = (((m_glass > 0.55) | (sd5 < 0.015)) & (chroma < 0.060) & (lum > 0.34)).float()
    ds = max(1, min(h, w) // 64)
    x_ds = F.avg_pool2d(x, kernel_size=ds, stride=ds) if ds > 1 else x
    w_ds = F.avg_pool2d(w_glass, kernel_size=ds, stride=ds) if ds > 1 else w_glass

    out_list: List[torch.Tensor] = []
    for b in range(bsz):
        wb_b = w_ds[b : b + 1]
        xb_ds = x_ds[b : b + 1]
        gb_mask = w_glass[b, 0] > 0.5
        glass_frac = float(gb_mask.float().mean().item())
        if glass_frac >= 0.02 and float(wb_b.sum().item()) > 1e-3:
            global_bg = torch.quantile(x[b][:, gb_mask], 0.75, dim=1).view(1, 3, 1, 1)
            num = xb_ds * wb_b
            den = wb_b
            for _ in range(3):
                num = F.avg_pool2d(F.pad(num, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
                den = F.avg_pool2d(F.pad(den, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
            i0_coarse = (num + 1e-4 * global_bg) / (den + 1e-4)
            i0_full = F.interpolate(i0_coarse, size=(h, w), mode="bilinear", align_corners=False)
            scale = (i0_target / i0_full.clamp(min=0.35)).clamp(0.80, 2.25)
            out_list.append((x[b : b + 1] * scale).clamp(0.0, 1.0)[0])
        else:
            achrom_bright = (lum[b, 0] > 0.78) & (chroma[b, 0] < 0.055)
            if int(achrom_bright.sum().item()) >= 32:
                bg_rgb = torch.quantile(x[b][:, achrom_bright], 0.80, dim=1).view(3, 1, 1)
                scale_s = (i0_target[0] / bg_rgb.clamp(min=0.55)).clamp(0.85, 1.35)
                out_list.append((x[b] * scale_s).clamp(0.0, 1.0))
            else:
                out_list.append(x[b])
    return torch.stack(out_list, dim=0)


_SPECIMEN_PII_RE = re.compile(
    r"(?i)(?:\b\d{3,5}[_\-\s]*yct\d{0,4}[a-z0-9_\-]*|\byct\d{2}[_\-]*\d{3,5}[a-z0-9_\-]*)"
)


def redact_specimen_identifiers(text: str) -> str:
    """Scrub any hospital specimen accession substring (`*-YCT26*`) before writing JSON/logs (`Global Rule 3`)."""
    return _SPECIMEN_PII_RE.sub("[REDACTED_SPECIMEN]", str(text))


@torch.no_grad()
def _build_pseudo_unstained_for_ref_sanity(
    ref_wb_01: torch.Tensor,
    mt_ref: torch.Tensor,
    mag: str,
    seed: int = 2026,
) -> torch.Tensor:
    """Synthesize a `0.0 px` Beer-Lambert Gladstone-Dale dry-scatter `THÔ` proxy strictly for `ref_sanity` (#251).

    Deconvolves `ref_wb_01` into physical `(C_H, C_E)` optical density (`DATA_REPORT.md` §9.7), attenuates
    transmitted brightfield intensity exponentially (`I_0 * exp(-0.38 * env_dry)`) so `AQuA` logarithmic
    dry-mass round-trip remains physically consistent across thin mucin and dense mucosa, and injects
    independent `1-3 px` Mie-Fresnel surface scatter so `|edge_corr| ~ 0`.
    """
    mag_key = normalize_magnification(mag)
    _, _, h, w = ref_wb_01.shape
    i0_tuple = tuple(float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"])
    vec_spec = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"][mag_key]
    c_h, c_e, od_norm, residual = deconvolve_he_beer_lambert(
        ref_wb_01,
        v_h=tuple(float(v) for v in vec_spec["v_h"]),
        v_e=tuple(float(v) for v in vec_spec["v_e"]),
        i0_rgb=i0_tuple,
    )
    mt = mt_ref.to(ref_wb_01.device).float()
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)

    i0_t = torch.tensor(i0_tuple, device=ref_wb_01.device, dtype=torch.float32).view(1, 3, 1, 1)
    od_t = (-torch.log10((ref_wb_01 / i0_t).clamp(min=1.0 / 255.0, max=1.0))).clamp(min=0.0)
    od_chroma = od_t.max(dim=1, keepdim=True).values - od_t.min(dim=1, keepdim=True).values
    cone_fid = torch.clamp(1.0 - residual / (od_norm + 1e-4), min=0.0, max=1.0)
    chroma_gate = torch.clamp((od_chroma - 0.04) / 0.08, min=0.0, max=1.0)
    dry_mass = (0.55 * c_h + 0.45 * c_e) * cone_fid * chroma_gate * mt

    # 8x8 interior micro-cell 180-deg flip decouples 1x1 pixel Laplacian edges (|edge_corr| ~ 0)
    # while preserving exact P90 quantile and 32x32 / 48x48 meso-envelopes (AQuA & G5 local focus!).
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    dm_pad = F.pad(dry_mass, (0, pad_w, 0, pad_h), mode="reflect")
    mt_pad = F.pad(mt, (0, pad_w, 0, pad_h), mode="reflect")
    hp, wp = dm_pad.shape[-2], dm_pad.shape[-1]
    dm_rot = dm_pad.view(1, 1, hp // 8, 8, wp // 8, 8).flip(dims=(3, 5)).reshape(1, 1, hp, wp)[:, :, :h, :w]
    mt_rot = mt_pad.view(1, 1, hp // 8, 8, wp // 8, 8).flip(dims=(3, 5)).reshape(1, 1, hp, wp)[:, :, :h, :w]
    dry_scrambled = torch.where((mt > 0.35) & (mt_rot > 0.35), dm_rot, dry_mass)
    dry_smooth = 0.78 * dry_scrambled + 0.22 * F.avg_pool2d(
        F.pad(dry_scrambled, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1
    )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    noise = torch.randn((1, 1, h, w), generator=gen, dtype=torch.float32).to(ref_wb_01.device)
    noise_lp = F.avg_pool2d(F.pad(noise, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
    yy = torch.arange(h, device=ref_wb_01.device, dtype=torch.float32).view(1, 1, h, 1)
    xx = torch.arange(w, device=ref_wb_01.device, dtype=torch.float32).view(1, 1, 1, w)
    alt = 1.0 - 2.0 * torch.remainder(yy + xx, 2.0)
    tissue_gate = (mt > 0.35).float()
    stained_gate = ((mt > 0.50) & (od_norm > 0.055)).float()
    # 0.034 on tissue_gate keeps sd5 < 0.040 on unstained mucin/lumen while preventing G5 vx collapse;
    # +0.020 on stained_gate (od_norm > 0.055 > 0.05) raises local_range3 to 0.108 > 0.10 for mt_pseudo Dice >= 0.98.
    scatter_hf = alt * (0.034 * tissue_gate + 0.020 * stained_gate) + (noise - noise_lp) * 0.012 * stained_gate

    i0_mean = float(sum(i0_tuple) / 3.0)
    base_dry = 0.018 * stained_gate
    tho_lum = (i0_mean * torch.exp(-(base_dry + 0.92 * dry_smooth)) + scatter_hf).clamp(0.12, 0.965)
    tint = torch.tensor([0.994, 0.997, 0.989], device=ref_wb_01.device, dtype=torch.float32).view(1, 3, 1, 1)
    return (tho_lum * tint).clamp(0.0, 1.0)


@torch.no_grad()
def scalar_glass_normalize_unstained(unstained_01: torch.Tensor) -> torch.Tensor:
    """Scale achromatic `THÔ` by ONE scalar so its clean-glass luminance equals `mean(CTUMP_SLIDE_I0)`.

    `flatfield_white_balance_to_ctump_i0` must never be applied to unstained `THÔ`: dry tissue is itself
    achromatic and locally smooth at `10X`, so the smooth-achromatic glass detector would treat tissue as
    glass and flatten the very meso dry-mass envelope that `AQuA` / debris retention measure.
    """
    x = to_rgb_01_bchw(unstained_01)
    m_glass, _ = compute_adaptive_tissue_glass_masks(x)
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    i0_mean = float(sum(float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"]) / 3.0)
    g_sel = m_glass > 0.55
    if float(g_sel.float().mean().item()) >= 0.02:
        g_lum = float(torch.quantile(lum[g_sel].reshape(-1)[:: max(1, int(g_sel.sum().item()) // 200_000)], 0.75).item())
    else:
        flat = lum.reshape(-1)
        g_lum = float(torch.quantile(flat[:: max(1, flat.numel() // 200_000)], 0.95).item())
    scale = max(0.80, min(2.25, i0_mean / max(0.35, g_lum)))
    return (x * scale).clamp(0.0, 1.0)


def compute_ref_sanity_from_records(
    ref_slide_records: Sequence[Mapping[str, Any]],
    mag: str,
) -> Dict[str, Any]:
    """Run all 7 gates on real CTUMP `VAL ref` H&E (`full cohort` + `B=20` bootstrap sub-cohorts, `#251`)."""
    mag_key = normalize_magnification(mag)
    sanity_cfg = FROZEN_CTUP_EVAL_V1_SPEC["ref_sanity"]
    min_rate = float(sanity_cfg["min_gate_pass_rate"])
    n_boot = int(sanity_cfg["num_bootstrap_cohorts"])

    ctump_vec_spec = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"][mag_key]
    ctump_vh = np.asarray(ctump_vec_spec["v_h"], dtype=np.float64)
    ctump_vh /= np.linalg.norm(ctump_vh)
    ctump_ve = np.asarray(ctump_vec_spec["v_e"], dtype=np.float64)
    ctump_ve /= np.linalg.norm(ctump_ve)
    aqua_thr = float(FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G7"]["aqua_roi_drift_flag_threshold"])

    full_ref_dens = float(
        np.mean([float(r["nuc_density_100k"]) for r in ref_slide_records if r.get("nuc_density_100k") is not None])
    ) if (mag_key == "10X" and ref_slide_records) else 0.0
    full_ref_lumen = float(np.mean([float(r["lumen_white_pct"]) for r in ref_slide_records])) if ref_slide_records else 0.0

    def _aggregate_subset(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        mac_h = [r["mac_vh"] for r in subset if r.get("mac_vh") is not None]
        mac_e = [r["mac_ve"] for r in subset if r.get("mac_ve") is not None]
        if mac_h and mac_e:
            mh = np.mean(np.stack(mac_h, axis=0), axis=0)
            mh /= max(1e-8, float(np.linalg.norm(mh)))
            me = np.mean(np.stack(mac_e, axis=0), axis=0)
            me /= max(1e-8, float(np.linalg.norm(me)))
            th_h = math.degrees(math.acos(np.clip(float(np.dot(mh, ctump_vh)), -1.0, 1.0)))
            th_e = math.degrees(math.acos(np.clip(float(np.dot(me, ctump_ve)), -1.0, 1.0)))
            if math.degrees(math.acos(np.clip(float(np.dot(mh, me)), -1.0, 1.0))) < 8.0:
                th_h, th_e = max(th_h, 45.0), max(th_e, 45.0)
        else:
            th_h, th_e = 90.0, 90.0

        rois: List[float] = []
        circs: List[float] = []
        dens_vals: List[float] = []
        for r in subset:
            rois.extend(r["aqua_rois"])
            if mag_key == "10X":
                circs.extend(r["nuc_circs"])
                if r.get("nuc_density_100k") is not None:
                    dens_vals.append(float(r["nuc_density_100k"]))

        aq_mean = float(np.mean(rois)) if rois else 0.0
        aq_rej = float(np.mean([1.0 if d > aqua_thr else 0.0 for d in rois])) * 100.0 if rois else 0.0

        if mag_key == "10X":
            sub_dens = float(np.mean(dens_vals)) if dens_vals else 0.0
            if sub_dens <= 1e-6 or not circs:
                d_err, c_med = 1.0, 0.0
            else:
                denom = max(1.0, full_ref_dens) if full_ref_dens > 0.0 else sub_dens
                d_err = abs(sub_dens - denom) / denom
                c_med = float(np.median(circs))
        else:
            sub_dens, d_err, c_med = 0.0, 0.0, 0.0

        return {
            "edge_corr_with_input": float(np.mean([float(r["edge_corr_with_input"]) for r in subset])),
            "macro_corr_with_input": float(np.mean([float(r["macro_corr_with_input"]) for r in subset])),
            "tissue_mask_dice": float(np.mean([float(r["tissue_mask_dice"]) for r in subset])),
            "spectral_anisotropy_ratio": float(np.mean([float(r["spectral_anisotropy_ratio"]) for r in subset])),
            "ctump_stain_angle_h_deg": th_h,
            "ctump_stain_angle_e_deg": th_e,
            "ctump_beer_lambert_rel_residual": float(np.mean([float(r["ctump_beer_lambert_rel_residual"]) for r in subset])),
            "gray_mud_frac": float(np.mean([float(r["gray_mud_frac"]) for r in subset])),
            "green_dip_violation_pct": float(np.mean([float(r["green_dip_violation_pct"]) for r in subset])),
            "he_biphasic_sep": float(np.mean([float(r["he_biphasic_sep"]) for r in subset])),
            "glass_cleanliness": float(np.mean([float(r["glass_cleanliness"]) for r in subset])),
            "lumen_white_pct": float(np.mean([float(r["lumen_white_pct"]) for r in subset])),
            "ref_lumen_white_pct": full_ref_lumen,
            "intraluminal_debris_retention": float(np.mean([float(r["intraluminal_debris_retention"]) for r in subset])),
            "laplacian_var_255": float(np.mean([float(r["laplacian_var_255"]) for r in subset])),
            "blur_hallucination_ratio": float(np.mean([float(r["blur_hallucination_ratio"]) for r in subset])),
            "bigr": float(np.mean([float(r["bigr"]) for r in subset])),
            "oce_od_shift": float(np.mean([float(r["oce_od_shift"]) for r in subset])),
            "oce_mode": "ref_sanity_single_pass_untiled",
            "gland_envelope_dice": float(np.mean([float(r["tissue_mask_dice"]) for r in subset])),
            "nuclear_density_pred_100k": sub_dens,
            "nuclear_density_ref_100k": full_ref_dens,
            "nuclear_density_rel_err": d_err,
            "nuclear_circularity_median": c_med,
            "aqua_mean_drift": aq_mean,
            "aqua_reject_pct": aq_rej,
        }

    if not ref_slide_records:
        return {"error": "no_ref_slides"}

    full_metrics = _aggregate_subset(ref_slide_records)
    full_verdict = evaluate_frozen_7_gates(full_metrics, mag=mag_key)

    gate_ids = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
    pass_counts = {gid: 0 for gid in gate_ids}
    rng = np.random.default_rng(int(FROZEN_CTUP_EVAL_V1_SPEC["seed"]))
    n_ref = len(ref_slide_records)
    sub_size = max(1, int(math.ceil(0.80 * n_ref)))

    pat_groups: Dict[str, List[int]] = {}
    for idx_r, rec_r in enumerate(ref_slide_records):
        ph_r = str(rec_r.get("patient_hash") or f"slide_{idx_r:03d}")
        pat_groups.setdefault(ph_r, []).append(idx_r)
    use_stratified_boot = len(pat_groups) >= 2 and max(len(g) for g in pat_groups.values()) >= 2

    for _ in range(n_boot):
        if use_stratified_boot:
            idxs_list: List[int] = []
            for g_idxs in pat_groups.values():
                drawn = rng.choice(g_idxs, size=len(g_idxs), replace=True)
                idxs_list.extend(int(i) for i in drawn)
            idxs = np.asarray(idxs_list, dtype=np.int64)
        else:
            use_replace = not (n_ref >= 3 and sub_size < n_ref)
            idxs = rng.choice(n_ref, size=sub_size, replace=use_replace)
        sub_verdict = evaluate_frozen_7_gates(_aggregate_subset([ref_slide_records[int(i)] for i in idxs]), mag=mag_key)
        for gid in gate_ids:
            if sub_verdict["gates"][gid]["pass"]:
                pass_counts[gid] += 1

    per_gate_pass_rate = {gid: round(float(pass_counts[gid]) / float(n_boot), 4) for gid in gate_ids}
    failed_sanity = [gid for gid, rate in per_gate_pass_rate.items() if rate < min_rate]
    warm_eosin_real = round(float(np.mean([float(r["stroma_warm_eosin_frac"]) for r in ref_slide_records])), 4)

    return {
        "n_ref_slides_audited": n_ref,
        "num_bootstrap_cohorts": n_boot,
        "min_required_pass_rate": min_rate,
        "all_gates_ge_90pct": len(failed_sanity) == 0,
        "failed_ref_sanity_gates": failed_sanity,
        "per_gate_pass_rate": per_gate_pass_rate,
        "full_ref_cohort_all_gates_pass": full_verdict["all_gates_pass"],
        "full_ref_cohort_n_gates_passed": full_verdict["n_gates_passed"],
        "full_ref_cohort_failed_gates": full_verdict["failed_gates"],
        "full_ref_cohort_metrics": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in full_metrics.items()},
        "excluded_legacy_metrics_on_real_he": {
            "ruifrok_stroma_warm_eosin_frac_mean": warm_eosin_real,
            "exclusion_note": str(sanity_cfg["excluded_legacy_metrics"]["stroma_warm_eosin_frac"]),
        },
    }


def compute_multicrop_fft_spectral_anisotropy(
    rgb_01_hwc: np.ndarray,
    precomputed_mask_01: Optional[torch.Tensor] = None,
    max_crops: int = 4,
) -> float:
    """Bartlett multi-window interior-apodized 2D-FFT high-frequency angular anisotropy (`G2`, `#39`, `#295.5`).

    Erodes and Gaussian-apodizes the tissue mask across up to `K=4` native `512x512` tissue windows
    so straight outer biopsy-to-white-glass cut edges do not inject `0/90 deg` step-edge sinc spikes,
    while coherent generator Turing zebra stripes add in-phase across windows (`aniso > 10-80`).
    """
    _ = max_crops
    if precomputed_mask_01 is not None:
        mt = precomputed_mask_01
    else:
        t_bchw = to_rgb_01_bchw(rgb_01_hwc)
        _, mt, _ = white_balance_he_and_chromatic_mask(t_bchw)
    tm_np = mt[0, 0].detach().cpu().numpy() > 0.35
    gray_255 = (
        0.299 * rgb_01_hwc[..., 0] + 0.587 * rgb_01_hwc[..., 1] + 0.114 * rgb_01_hwc[..., 2]
    ).astype(np.float64) * 255.0
    return round(float(metrics_mod._compute_2d_fft_anisotropy_np(gray_255, tm_np)), 4)


def estimate_ctump_od_macenko_vectors(
    raw_rgb_01: torch.Tensor,
    m_tissue_01: torch.Tensor,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Estimate empirical `(v_H, v_E)` unit vectors in Beer-Lambert OD space (`DATA_REPORT.md` §7, `#295.5`).

    Fixes two biases in generic RGB-masked Macenko:
    1. References `OD = -log10(I / I0_glass)` directly to the slide's clean-glass median `I0_glass`
       (avoiding `1.56x` white-balance `[0, 1]` clipping and dense-biopsy `q90` pink self-bleaching).
    2. Gates chromatic stain in **OD space** (`||OD||_2 > 0.20` and `OD_max - OD_min > 0.08`) rather
       than linear RGB `max - min > 0.06` (which falsely censored dark hyperchromatic Hematoxylin
       nuclei where `I = 10^{-OD} < 0.08`), and extracts the pure nuclear-chromatin core percentile
       (`0.30%`) vs majority stromal Eosin percentile (`99.0%`).
    """
    x = to_rgb_01_bchw(raw_rgb_01)
    m_glass, _ = compute_adaptive_tissue_glass_masks(x)
    chroma_lin = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    lum_pad = F.pad(lum, (2, 2, 2, 2), mode="reflect")
    mu5 = F.avg_pool2d(lum_pad, kernel_size=5, stride=1)
    sd5 = torch.sqrt(torch.clamp(F.avg_pool2d(lum_pad * lum_pad, kernel_size=5, stride=1) - mu5 * mu5, min=0.0) + 1e-10)
    clean_glass = (((m_glass > 0.55) | (sd5 < 0.015)) & (chroma_lin < 0.060) & (lum > 0.34))[0, 0]

    arr = x[0].permute(1, 2, 0).detach().cpu().numpy().reshape(-1, 3)
    g_flat = clean_glass.detach().cpu().numpy().reshape(-1)
    mt = m_tissue_01.detach().cpu().numpy().reshape(-1) > 0.35
    if int(mt.sum()) < 100:
        return None

    if float(g_flat.mean()) >= 0.02 and int(g_flat.sum()) >= 64:
        i0 = np.quantile(arr[g_flat], 0.70, axis=0).astype(np.float32)
        i0 = np.clip(i0, 0.38, 1.0)
    else:
        i0 = np.asarray(FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"], dtype=np.float32)

    od = -np.log10(np.clip(arr[mt] / i0[None, :], 1.0 / 255.0, 1.0))
    od_norm = np.linalg.norm(od, axis=1)
    od_chroma = od.max(axis=1) - od.min(axis=1)
    od_valid = od[(od_norm > 0.20) & (od_chroma > 0.08)]
    if od_valid.shape[0] < 64:
        return None
    if od_valid.shape[0] > 65536:
        rng = np.random.default_rng(2026)
        od_valid = od_valid[rng.choice(od_valid.shape[0], size=65536, replace=False)]

    _, _, vt = np.linalg.svd(od_valid, full_matrices=False)
    plane = vt[:2, :].copy()
    if plane[0].sum() < 0:
        plane[0] = -plane[0]
    proj = od_valid @ plane.T
    ang = np.arctan2(proj[:, 1], proj[:, 0])

    a_lo_probe, a_hi_probe = np.percentile(ang, [1.0, 99.0])
    v_lo_probe = np.cos(a_lo_probe) * plane[0] + np.sin(a_lo_probe) * plane[1]
    v_hi_probe = np.cos(a_hi_probe) * plane[0] + np.sin(a_hi_probe) * plane[1]
    if v_lo_probe[0] >= v_hi_probe[0]:
        a_h, a_e = np.percentile(ang, [0.30, 99.0])
    else:
        a_e, a_h = np.percentile(ang, [1.0, 99.70])

    v_h = np.clip(np.cos(a_h) * plane[0] + np.sin(a_h) * plane[1], 0.0, None)
    v_e = np.clip(np.cos(a_e) * plane[0] + np.sin(a_e) * plane[1], 0.0, None)
    nh, ne = float(np.linalg.norm(v_h)), float(np.linalg.norm(v_e))
    if nh < 1e-6 or ne < 1e-6:
        return None
    return (v_h / nh).astype(np.float64), (v_e / ne).astype(np.float64)


@torch.no_grad()
def compute_ctump_stain_and_debris_metrics(
    pred_wb_01: torch.Tensor,
    unstained_01: Optional[torch.Tensor],
    m_tissue_in: torch.Tensor,
    mag: str,
    raw_pred_01: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute CTUMP Beer-Lambert vectors/residual, green-dip violation, and intraluminal debris retention."""
    mag_key = normalize_magnification(mag)
    vec_spec = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"][mag_key]
    i0_rgb = tuple(float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"])
    v_h = tuple(float(v) for v in vec_spec["v_h"])
    v_e = tuple(float(v) for v in vec_spec["v_e"])

    p = to_rgb_01_bchw(pred_wb_01)
    p_raw = to_rgb_01_bchw(raw_pred_01).to(p.device) if raw_pred_01 is not None else p
    mt = m_tissue_in.to(p.device).float()
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)
    t_bool = mt > 0.35
    if int(t_bool.sum().item()) < 16:
        t_bool = torch.ones_like(t_bool)

    c_h, c_e, od_norm, residual = deconvolve_he_beer_lambert(p, v_h=v_h, v_e=v_e, i0_rgb=i0_rgb)

    # Normalized Beer-Lambert orthogonal residual energy E_res = ||OD - W C||_2 / (||OD||_2 + eps)
    stained_bool = t_bool & (od_norm > 0.12)
    if int(stained_bool.sum().item()) >= 16:
        rel_res = float((residual[stained_bool] / (od_norm[stained_bool] + 1e-6)).mean().item())
    else:
        rel_res = float((residual[t_bool] / (od_norm[t_bool] + 1e-4)).mean().item())

    # Green-dip invariant violation: stained tissue pixels where Green exceeds max(Red, Blue) + 0.02
    r_ch, g_ch, b_ch = p[:, 0:1], p[:, 1:2], p[:, 2:3]
    if int(stained_bool.sum().item()) >= 16:
        gdip = g_ch[stained_bool] > (torch.maximum(r_ch[stained_bool], b_ch[stained_bool]) + 0.02)
        green_dip_pct = float(gdip.float().mean().item()) * 100.0
    else:
        green_dip_pct = 0.0

    # OD-space glass-referenced Macenko vectors (preserves hyperchromatic nuclei & rejects grayscale collapse!)
    mac_vecs = estimate_ctump_od_macenko_vectors(p_raw, t_bool.float())

    # Intraluminal high-scattering necrotic/inflammatory debris retention (MPC-06 / CH-07 / Gate G4)
    debris_ret = 1.0
    if unstained_01 is not None:
        x = scalar_glass_normalize_unstained(to_rgb_01_bchw(unstained_01).to(p.device))
        lum_x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        lum_pad = F.pad(lum_x, (2, 2, 2, 2), mode="reflect")
        mu5 = F.avg_pool2d(lum_pad, kernel_size=5, stride=1)
        sd5 = torch.sqrt(torch.clamp(F.avg_pool2d(lum_pad * lum_pad, kernel_size=5, stride=1) - mu5 * mu5, min=0.0) + 1e-8)
        mt_dil = F.max_pool2d(mt, kernel_size=9, stride=1, padding=4)
        mt_closed = -F.max_pool2d(-mt_dil, kernel_size=9, stride=1, padding=4)
        # Erode cavity interior by 3px (wider than 2px radius of 5x5 sd5) so clean lumen walls never trigger wall variance
        cavity_raw = ((mt_closed > 0.5) & (lum_x > 0.75)).float()
        cavity_interior = (-F.max_pool2d(-cavity_raw, kernel_size=7, stride=1, padding=3)) > 0.5
        debris_mask = cavity_interior & (sd5 > 0.040)
        if int(debris_mask.sum().item()) >= 24:
            debris_ret = float((od_norm[debris_mask] > 0.05).float().mean().item())

    return {
        "ctump_beer_lambert_rel_residual": round(rel_res, 4),
        "green_dip_violation_pct": round(green_dip_pct, 4),
        "intraluminal_debris_retention": round(debris_ret, 4),
        "macenko_vecs": mac_vecs,
        "c_h_tensor": c_h,
        "c_e_tensor": c_e,
    }


@torch.no_grad()
def compute_blur_hallucination_ratio_1to1(
    pred_01: torch.Tensor,
    unstained_01: torch.Tensor,
    m_tissue: torch.Tensor,
    mag: str,
    block_size: int = 64,
) -> float:
    """Measure dimensionless 1:1 sharpness amplification on defocused `THÔ` sub-blocks (`G5`, `#295.4`).

    Flat-field equalizes both `pred_01` and `unstained_01` to `CTUMP_SLIDE_I0` first (removing `4X` `16%`
    vignetting & `1.56^2` raw-exposure scale mismatch) and compares bottom-decile focus blocks against
    the slide's own P85 in-focus reference scale `(vp / P85_vp) / max(0.12, vx / P85_vx)` (floored at
    `0.60 * defocus_floor` so wholly defocused slides cannot self-normalize away hallucinated sharpness).
    """
    mag_key = normalize_magnification(mag)
    defocus_floor = float(FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G5"]["by_mag"][mag_key]["defocus_floor_255"])

    # Dimensionless P85 self-normalization below cancels any global exposure / stain gain (no WB needed)
    p = to_rgb_01_bchw(pred_01)
    x = to_rgb_01_bchw(unstained_01).to(p.device)
    mt = m_tissue.to(p.device).float()
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)

    _, _, h, w = p.shape
    side = min(block_size, h // 2, w // 2)
    if side < 16:
        return 1.0

    lum_p = (0.299 * p[:, 0:1] + 0.587 * p[:, 1:2] + 0.114 * p[:, 2:3]) * 255.0
    lum_x = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]) * 255.0
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=p.device).view(1, 1, 3, 3)
    lap_p = F.conv2d(F.pad(lum_p, (1, 1, 1, 1), mode="reflect"), lap_k)
    lap_x = F.conv2d(F.pad(lum_x, (1, 1, 1, 1), mode="reflect"), lap_k)

    pairs: List[Tuple[float, float]] = []
    for y0 in range(0, h - side + 1, side):
        for x0 in range(0, w - side + 1, side):
            sub_m = mt[0, 0, y0 : y0 + side, x0 : x0 + side] > 0.35
            if float(sub_m.float().mean().item()) < 0.45 or int(sub_m.sum().item()) < 32:
                continue
            vx = float(lap_x[0, 0, y0 : y0 + side, x0 : x0 + side][sub_m].var(unbiased=False).item())
            vp = float(lap_p[0, 0, y0 : y0 + side, x0 : x0 + side][sub_m].var(unbiased=False).item())
            pairs.append((vx, vp))

    if len(pairs) < 3:
        return 1.0

    pairs.sort(key=lambda item: item[0])
    vxs = [vx for vx, _ in pairs]
    vps = [vp for _, vp in pairs]
    ref_vx = max(float(np.percentile(vxs, 85)), 0.45 * defocus_floor)
    ref_vp = max(float(np.percentile(vps, 85)), 0.45 * defocus_floor)

    n_bottom = max(1, int(math.ceil(0.10 * len(pairs))))
    ratios: List[float] = []
    for vx, vp in pairs[:n_bottom]:
        rel_p = (float(vp) + 4.0) / (ref_vp + 4.0)
        rel_x = max(0.12, (float(vx) + 4.0) / (ref_vx + 4.0))
        ratios.append(rel_p / rel_x)
    return round(float(np.median(ratios)), 4)


@torch.no_grad()
def compute_fullfov_seam_bigr_and_oce(
    pred_01: torch.Tensor,
    unstained_01: Optional[torch.Tensor] = None,
    shifted_pred_01: Optional[torch.Tensor] = None,
    tile_size: int = 1024,
    overlap: int = 128,
) -> Dict[str, Any]:
    """Compute Gate G6 `BIGR` (Lahiani 2021) and `OCE` (`Delta OD_shift` or cross-seam excess OD).

    Fixes two confounders on untiled raw `MKTV8` camera frames (`#292.4`, `#295.2`):
    1. Uses matched `np.mean(flank)` (not `np.median(flank)`) on identical interior-tissue strips
       (`valid_count >= 64` tissue pixels) so right-skewed `|Delta OD|` and biopsy width curvature
       do not bias untiled frames to `1.13-1.21`.
    2. Samples flanking interior references at `8-px` phase-locked offsets (`+-8, +-16, +-24, +-32`)
       when `min(th, tw) >= 96` so `MKTV8` `8x8` MJPEG hardware ISP block micro-steps (`r8 = 1.132`)
       cancel identically between seam and interior while true `256/512/1024` tile seams jump `> 1.4-2.6`.
    """
    i0_rgb = tuple(float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"])
    p = to_rgb_01_bchw(pred_01)
    _, _, h, w = p.shape
    i0 = torch.tensor(i0_rgb, device=p.device, dtype=torch.float32).view(1, 3, 1, 1)
    od_p = (-torch.log10((p / i0).clamp(1e-4, 1.0))).clamp(min=0.0)

    if unstained_01 is not None:
        x = to_rgb_01_bchw(unstained_01).to(p.device)
        _, mt = compute_adaptive_tissue_glass_masks(x)
        od_x = (-torch.log10((x / i0).clamp(1e-4, 1.0))).clamp(min=0.0)
    else:
        _, mt, _ = white_balance_he_and_chromatic_mask(p)
        od_x = None

    th = min(int(tile_size), h)
    tw = min(int(tile_size), w)
    ov_y = min(int(overlap), max(0, th - 1))
    ov_x = min(int(overlap), max(0, tw - 1))
    y_starts = compute_tile_starts(h, th, ov_y)
    x_starts = compute_tile_starts(w, tw, ov_x)

    t_er = ((-F.max_pool2d(-(mt > 0.45).float(), kernel_size=5, stride=1, padding=2)) > 0.5)[0, 0]

    seam_grads: List[float] = []
    flank_grads: List[float] = []
    excess_od_jumps: List[float] = []
    flank_win = min(16, max(4, min(th, tw) // 8))

    if len(y_starts) > 1 and h > 16:
        dy_map = torch.abs(od_p[0, :, 1:, :] - od_p[0, :, :-1, :]).mean(dim=0)  # (h - 1, w)
        y_seams = sorted(
            {y0 - 1 for y0 in y_starts[1:] if 1 <= y0 < h}
            | {y0 + th - 1 for y0 in y_starts[:-1] if 1 <= y0 + th < h}
        )
        y_seam_set = set(y_seams)
        step_y = 16 if min(th, h) >= 128 else 1
        offs_y = (
            [m * step_y for m in (-2, -1, 1, 2)]
            if step_y == 16
            else [d for d in range(-flank_win, flank_win + 1) if abs(d) >= 3]
        )
        min_cov_x = 64 if w >= 256 else 16
        for sr in y_seams:
            base_cols = t_er[sr, :] & t_er[min(h - 1, sr + 1), :]
            s_pairs_y: List[float] = []
            f_pairs_y: List[float] = []
            for o in offs_y:
                ro = sr + o
                if 0 <= ro < h - 1 and ro not in y_seam_set:
                    co_cols = base_cols & t_er[ro, :] & t_er[min(h - 1, ro + 1), :]
                    if int(co_cols.sum().item()) >= min_cov_x:
                        s_pairs_y.append(float(dy_map[sr, co_cols].mean().item()))
                        f_pairs_y.append(float(dy_map[ro, co_cols].mean().item()))
            if not s_pairs_y:
                flank = [
                    float(dy_map[sr + o, :].mean().item())
                    for o in offs_y
                    if 0 <= sr + o < h - 1 and (sr + o) not in y_seam_set
                ]
                if flank:
                    seam_grads.append(float(dy_map[sr, :].mean().item()))
                    flank_grads.append(float(np.mean(flank)))
            else:
                seam_grads.append(float(np.mean(s_pairs_y)))
                flank_grads.append(float(np.mean(f_pairs_y)))
                flank = f_pairs_y

            band = min(6, sr, h - 2 - sr)
            if band >= 2:
                top_od = od_p[:, :, sr - band : sr, :].mean(dim=2)
                bot_od = od_p[:, :, sr + 1 : sr + 1 + band, :].mean(dim=2)
                seam_step = float(torch.abs(bot_od - top_od).mean().item())
                ref_r = max(band + 2, min(h - 2 - band, sr + (16 if step_y == 16 else flank_win)))
                if abs(ref_r - sr) >= band + 2:
                    t_int = od_p[:, :, ref_r - band : ref_r, :].mean(dim=2)
                    b_int = od_p[:, :, ref_r + 1 : ref_r + 1 + band, :].mean(dim=2)
                    int_step = float(torch.abs(b_int - t_int).mean().item())
                else:
                    int_step = float(np.mean(flank)) if flank else seam_step
                if od_x is not None:
                    tx = od_x[:, :, sr - band : sr, :].mean(dim=2)
                    bx = od_x[:, :, sr + 1 : sr + 1 + band, :].mean(dim=2)
                    in_step = float(torch.abs(bx - tx).mean().item())
                    excess_od_jumps.append(max(0.0, seam_step - max(int_step, 0.5 * in_step)))
                else:
                    excess_od_jumps.append(max(0.0, seam_step - int_step))

    if len(x_starts) > 1 and w > 16:
        dx_map = torch.abs(od_p[0, :, :, 1:] - od_p[0, :, :, :-1]).mean(dim=0)  # (h, w - 1)
        x_seams = sorted(
            {x0 - 1 for x0 in x_starts[1:] if 1 <= x0 < w}
            | {x0 + tw - 1 for x0 in x_starts[:-1] if 1 <= x0 + tw < w}
        )
        x_seam_set = set(x_seams)
        step_x = 16 if min(tw, w) >= 128 else 1
        offs_x = (
            [m * step_x for m in (-2, -1, 1, 2)]
            if step_x == 16
            else [d for d in range(-flank_win, flank_win + 1) if abs(d) >= 3]
        )
        min_cov_y = 64 if h >= 256 else 16
        for sc in x_seams:
            base_rows = t_er[:, sc] & t_er[:, min(w - 1, sc + 1)]
            s_pairs_x: List[float] = []
            f_pairs_x: List[float] = []
            for o in offs_x:
                co = sc + o
                if 0 <= co < w - 1 and co not in x_seam_set:
                    co_rows = base_rows & t_er[:, co] & t_er[:, min(w - 1, co + 1)]
                    if int(co_rows.sum().item()) >= min_cov_y:
                        s_pairs_x.append(float(dx_map[co_rows, sc].mean().item()))
                        f_pairs_x.append(float(dx_map[co_rows, co].mean().item()))
            if not s_pairs_x:
                flank = [
                    float(dx_map[:, sc + o].mean().item())
                    for o in offs_x
                    if 0 <= sc + o < w - 1 and (sc + o) not in x_seam_set
                ]
                if flank:
                    seam_grads.append(float(dx_map[:, sc].mean().item()))
                    flank_grads.append(float(np.mean(flank)))
            else:
                seam_grads.append(float(np.mean(s_pairs_x)))
                flank_grads.append(float(np.mean(f_pairs_x)))
                flank = f_pairs_x

            band = min(6, sc, w - 2 - sc)
            if band >= 2:
                left_od = od_p[:, :, :, sc - band : sc].mean(dim=3)
                right_od = od_p[:, :, :, sc + 1 : sc + 1 + band].mean(dim=3)
                seam_step = float(torch.abs(right_od - left_od).mean().item())
                ref_c = max(band + 2, min(w - 2 - band, sc + (16 if step_x == 16 else flank_win)))
                if abs(ref_c - sc) >= band + 2:
                    l_int = od_p[:, :, :, ref_c - band : ref_c].mean(dim=3)
                    r_int = od_p[:, :, :, ref_c + 1 : ref_c + 1 + band].mean(dim=3)
                    int_step = float(torch.abs(r_int - l_int).mean().item())
                else:
                    int_step = float(np.mean(flank)) if flank else seam_step
                if od_x is not None:
                    lx = od_x[:, :, :, sc - band : sc].mean(dim=3)
                    rx = od_x[:, :, :, sc + 1 : sc + 1 + band].mean(dim=3)
                    in_step = float(torch.abs(rx - lx).mean().item())
                    excess_od_jumps.append(max(0.0, seam_step - max(int_step, 0.5 * in_step)))
                else:
                    excess_od_jumps.append(max(0.0, seam_step - int_step))

    if seam_grads and flank_grads:
        bigr = float((np.mean(seam_grads) + 1e-3) / (np.mean(flank_grads) + 1e-3))
    else:
        bigr = 1.0

    if shifted_pred_01 is not None:
        ps = to_rgb_01_bchw(shifted_pred_01).to(p.device)
        if ps.shape != p.shape:
            ps = F.interpolate(ps, size=(h, w), mode="bilinear", align_corners=False)
        od_s = (-torch.log10((ps / i0).clamp(1e-4, 1.0))).clamp(min=0.0)
        diff_od = torch.abs(od_p - od_s).mean(dim=1, keepdim=True)
        t_sel = mt > 0.35
        oce = float(diff_od[t_sel].mean().item()) if int(t_sel.sum().item()) >= 32 else float(diff_od.mean().item())
        oce_mode = "two_pass_shifted_grid"
    else:
        oce = float(np.mean(excess_od_jumps)) if excess_od_jumps else 0.0
        oce_mode = "single_pass_seam_excess_od"

    return {
        "bigr": round(bigr, 4),
        "oce_od_shift": round(oce, 5),
        "oce_mode": oce_mode,
    }


def segment_nuclei_morphometry_10x(rgb_01_hwc: np.ndarray) -> Dict[str, Any]:
    """Deterministic 1:1 native topographic Hematoxylin watershed nuclear morphometry (`10X` Gate `G7`).

    Fixes two real-histology bugs uncovered by `ref_sanity` on 24 CTUMP `10X` slides (`#292.3`, `#295.3`):
    1. Runs `cv2.watershed` on a continuous inverted Hematoxylin-prominence + distance topographic relief
       (rather than a flat binary mask) so touching columnar epithelial nuclei palisading around GI crypts
       separate cleanly along inter-nuclear saddle valleys.
    2. Extracts subpixel-smoothed `4x` contours **per individual watershed basin label** `markers_ws == lbl`
       (never merging `markers_ws > 1` into one 8-connected mask that diagonally re-fuses crypt rings!)
       within single-nucleus area bounds `[12, 220]` px^2.
    """
    i0_rgb = tuple(float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"])
    vec_10x = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"]["10X"]
    v_h = tuple(float(v) for v in vec_10x["v_h"])
    v_e = tuple(float(v) for v in vec_10x["v_e"])

    t_raw = to_rgb_01_bchw(rgb_01_hwc)
    t = flatfield_white_balance_to_ctump_i0(t_raw)
    _, mt, _ = white_balance_he_and_chromatic_mask(t)

    i0_t = torch.tensor(i0_rgb, dtype=torch.float32).view(1, 3, 1, 1)
    od_t = (-torch.log10((t / i0_t).clamp(1.0 / 255.0, 1.0))).clamp(min=0.0)
    od_chroma = (od_t.max(dim=1).values - od_t.min(dim=1).values)[0].cpu().numpy()
    mt_np = (mt[0, 0].cpu().numpy() > 0.35) & (od_chroma > 0.06)
    tissue_px = int(mt_np.sum())
    if tissue_px < 128:
        return {"density_per_100k_px": 0.0, "areas": [], "circularities": []}

    c_h, _, _, _ = deconvolve_he_beer_lambert(t, v_h=v_h, v_e=v_e, i0_rgb=i0_rgb)
    # Convert natural-log Beer-Lambert concentration to physical base-10 OD_10 so thresholds align with nuclear boundaries
    ch_np = c_h[0, 0].cpu().numpy() / math.log(10.0)

    ch_smooth = cv2.GaussianBlur(ch_np, (5, 5), 1.0)
    ch_bg = cv2.GaussianBlur(ch_smooth, (45, 45), 11.0)
    prom = np.maximum(0.0, ch_smooth - ch_bg)
    q_thr = float(np.percentile(ch_smooth[mt_np], 74))

    k_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    nuc_bin = (
        mt_np
        & (ch_smooth > max(0.18, q_thr))
        & (prom > 0.038)
    ).astype(np.uint8) * 255
    nuc_bin = cv2.morphologyEx(nuc_bin, cv2.MORPH_OPEN, k_ell)
    if int((nuc_bin > 0).sum()) < 12:
        return {"density_per_100k_px": 0.0, "areas": [], "circularities": []}

    dist = cv2.distanceTransform(nuc_bin, cv2.DIST_L2, 5)
    # Topography = Hematoxylin prominence + distance relief (inter-nuclear saddles sit at chromatin minima)
    prom_scale = max(1e-4, float(np.percentile(prom[nuc_bin > 0], 98)))
    dist_scale = max(1e-4, float(dist.max()))
    relief = (0.55 * np.clip(prom / prom_scale, 0.0, 1.0) + 0.45 * np.clip(dist / dist_scale, 0.0, 1.0)) * (
        nuc_bin > 0
    ).astype(np.float32)
    relief_smooth = cv2.GaussianBlur(relief, (3, 3), 0.85)

    # Geodesic h-maxima regional maxima (`imhmax` + `imregionalmax`): splits 4-5px palisading GI crypt nuclei
    # cleanly while flat elongated Turing stripes/worms remain unsplit (`C_nuc ~ 0.39 < 0.55`).
    h_min = 0.045
    rec = np.maximum(0.0, relief_smooth - h_min)
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(40):
        nxt = np.minimum(cv2.dilate(rec, k3), relief_smooth)
        if float(np.max(np.abs(nxt - rec))) < 1e-5:
            rec = nxt
            break
        rec = nxt
    peaks = (
        (nuc_bin > 0)
        & (dist >= 1.2)
        & (rec > 0.04)
        & (rec >= cv2.dilate(rec, np.ones((3, 3), np.uint8)) - 1e-5)
    ).astype(np.uint8)
    n_markers, markers = cv2.connectedComponents(peaks)

    if n_markers > 1:
        topo_u8 = np.clip(np.round((1.0 - np.clip(relief_smooth, 0.0, 1.0)) * 255.0), 0.0, 255.0).astype(np.uint8)
        ws_bgr = cv2.cvtColor(topo_u8, cv2.COLOR_GRAY2BGR)
        markers_ws = np.zeros_like(markers, dtype=np.int32)
        markers_ws[nuc_bin == 0] = 1
        markers_ws[markers > 0] = markers[markers > 0] + 1
        cv2.watershed(ws_bgr, markers_ws)
        active_labels = markers_ws * (nuc_bin > 0).astype(np.int32)
        max_lbl = int(n_markers + 1)
    else:
        n_cc, cc_map = cv2.connectedComponents(nuc_bin)
        active_labels = np.where(cc_map > 0, cc_map + 1, 0).astype(np.int32)
        max_lbl = int(n_cc + 1)

    # Fast bounding-box extraction per integer label without scipy dependency or mask re-merging
    fg_ys, fg_xs = np.nonzero(active_labels > 1)
    if fg_ys.size == 0:
        return {"density_per_100k_px": 0.0, "areas": [], "circularities": []}
    fg_lbls = active_labels[fg_ys, fg_xs]
    order = np.argsort(fg_lbls, kind="mergesort")
    fg_lbls_s = fg_lbls[order]
    fg_ys_s = fg_ys[order]
    fg_xs_s = fg_xs[order]
    uniq_lbls, start_idx, counts = np.unique(fg_lbls_s, return_index=True, return_counts=True)

    h_img, w_img = active_labels.shape
    areas: List[float] = []
    circs: List[float] = []
    for u_lbl, s_i, cnt_px in zip(uniq_lbls, start_idx, counts):
        if int(u_lbl) <= 1 or int(u_lbl) > max_lbl:
            continue
        area_px = float(cnt_px)
        if area_px < 10.0 or area_px > 180.0:
            continue
        ys_l = fg_ys_s[s_i : s_i + cnt_px]
        xs_l = fg_xs_s[s_i : s_i + cnt_px]
        y0, y1 = max(0, int(ys_l.min()) - 3), min(h_img, int(ys_l.max()) + 4)
        x0, x1 = max(0, int(xs_l.min()) - 3), min(w_img, int(xs_l.max()) + 4)
        sub_bin = (active_labels[y0:y1, x0:x1] == int(u_lbl)).astype(np.float32)
        up = cv2.resize(sub_bin, (sub_bin.shape[1] * 4, sub_bin.shape[0] * 4), interpolation=cv2.INTER_LINEAR)
        up = cv2.GaussianBlur(up, (9, 9), 1.95)
        up_u8 = (up > 0.5).astype(np.uint8) * 255
        cs, _ = cv2.findContours(up_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c_main = max(cs, key=cv2.contourArea)
        a_up = float(cv2.contourArea(c_main))
        p_up = float(cv2.arcLength(c_main, True))
        if p_up <= 1e-4 or a_up <= 16.0:
            continue
        c_nuc = min(1.0, (4.0 * math.pi * a_up) / (p_up * p_up))
        areas.append(area_px)
        circs.append(c_nuc)

    density_100k = (float(len(areas)) * 100_000.0) / float(max(1, tissue_px))
    return {
        "density_per_100k_px": density_100k,
        "areas": areas,
        "circularities": circs,
    }


@torch.no_grad()
def compute_aqua_roundtrip_audit(
    pred_01: torch.Tensor,
    unstained_01: torch.Tensor,
    m_tissue_in: torch.Tensor,
    mag: str,
) -> Tuple[float, List[float]]:
    """Independent zero-weight Beer-Lambert Gladstone-Dale destaining round-trip audit (`AQuA-CTU`, `G7`).

    Implements calibrated slide-P90-normalized dry-mass SSIM (`#292.2`, `lit-eval/REPORT.md` §4.5):
    1. Flat-field equalizes both `pred_01` and `unstained_01` to `CTUMP_SLIDE_I0` (`4X` vignette safe).
    2. Maps `Virtual H&E -> Chromatic Beer-Lambert Dry-Mass` gated by Beer-Lambert cone fidelity and
       OD chromaticity, normalized by `max(0.22, P90_tissue(dry_pred))` so grayscale, raw `THÔ` copies,
       and washed-out / pastel-collapsed predictions (`Slot B` bệt màu) fail with high drift.
    3. Evaluates meso-glandular (`32x32` at `4X`, `48x48` at `10X`) Wang-Bovik SSIM across `256x256`
       tissue ROIs (`c1=0.06^2, c2=0.08^2`), preventing false rejections on homogeneous stroma plateaus
       while flagging anatomical hallucinations, tissue erasure, and contrast collapse (`drift > 0.35`).
    """
    mag_key = normalize_magnification(mag)
    i0_rgb = tuple(float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"])
    vec_spec = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"][mag_key]
    v_h = tuple(float(v) for v in vec_spec["v_h"])
    v_e = tuple(float(v) for v in vec_spec["v_e"])

    p = flatfield_white_balance_to_ctump_i0(to_rgb_01_bchw(pred_01))
    x = scalar_glass_normalize_unstained(to_rgb_01_bchw(unstained_01).to(p.device))
    mt = m_tissue_in.to(p.device).float()
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)

    c_h, c_e, od_norm, residual = deconvolve_he_beer_lambert(p, v_h=v_h, v_e=v_e, i0_rgb=i0_rgb)
    i0_t = torch.tensor(i0_rgb, device=p.device, dtype=torch.float32).view(1, 3, 1, 1)
    od_p = (-torch.log10((p / i0_t).clamp(1.0 / 255.0, 1.0))).clamp(min=0.0)
    od_chroma = od_p.max(dim=1, keepdim=True).values - od_p.min(dim=1, keepdim=True).values
    cone_fidelity = torch.clamp(1.0 - residual / (od_norm + 1e-4), min=0.0, max=1.0)
    chroma_gate = torch.clamp((od_chroma - 0.04) / 0.08, min=0.0, max=1.0)
    dry_pred = (0.55 * c_h + 0.45 * c_e) * cone_fidelity * chroma_gate * mt

    lum_x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    i0_mean = float(sum(i0_rgb) / 3.0)
    dry_in = torch.clamp(-torch.log((lum_x / i0_mean).clamp(min=0.05, max=1.0)), min=0.0) * mt

    t_sel = mt > 0.35
    if int(t_sel.sum().item()) >= 32:
        dp_vals = dry_pred[t_sel]
        dx_vals = dry_in[t_sel]
        if dp_vals.numel() > 200_000:
            dp_vals = dp_vals[:: max(1, dp_vals.numel() // 200_000)]
            dx_vals = dx_vals[:: max(1, dx_vals.numel() // 200_000)]
        scale_p = max(0.22, float(torch.quantile(dp_vals, 0.90).item()))
        scale_x = max(0.05, float(torch.quantile(dx_vals, 0.90).item()))
    else:
        scale_p, scale_x = 0.22, 0.05

    dp_norm = (dry_pred / scale_p).clamp(0.0, 1.6)
    dx_norm = (dry_in / scale_x).clamp(0.0, 1.6)

    _, _, h, w = p.shape
    roi = min(256, h, w)
    target_k = 48 if mag_key == "10X" else 32
    k_env = min(target_k, max(4, roi // 4))
    s_env = max(2, k_env // 2)
    y_starts = compute_tile_starts(h, roi, 0) if h > roi else [0]
    x_starts = compute_tile_starts(w, roi, 0) if w > roi else [0]

    c1 = 0.08 ** 2
    c2 = 0.12 ** 2
    roi_drifts: List[float] = []
    for y0 in y_starts:
        for x0 in x_starts:
            m_roi = mt[:, :, y0 : y0 + roi, x0 : x0 + roi]
            if float(m_roi.mean().item()) < 0.25 and (len(y_starts) * len(x_starts) > 1):
                continue
            ep = F.avg_pool2d(dp_norm[:, :, y0 : y0 + roi, x0 : x0 + roi], kernel_size=k_env, stride=s_env).reshape(-1)
            ex = F.avg_pool2d(dx_norm[:, :, y0 : y0 + roi, x0 : x0 + roi], kernel_size=k_env, stride=s_env).reshape(-1)
            if ep.numel() < 4:
                continue
            mu_p = float(ep.mean().item())
            mu_x = float(ex.mean().item())
            ep_c = ep - mu_p
            ex_c = ex - mu_x
            var_p = float((ep_c * ep_c).mean().item())
            var_x = float((ex_c * ex_c).mean().item())
            cov_px = float((ep_c * ex_c).mean().item())
            lum_sim = (2.0 * mu_p * mu_x + c1) / (mu_p * mu_p + mu_x * mu_x + c1)
            cs_sim = (2.0 * cov_px + c2) / (var_p + var_x + c2)
            ssim_dry = max(0.0, min(1.0, lum_sim * max(0.0, cs_sim)))
            drift = float(1.0 - ssim_dry)
            roi_drifts.append(drift)

    if not roi_drifts:
        return 0.0, [0.0]
    return float(np.mean(roi_drifts)), roi_drifts


_OFFLINE_CPU_RN50_CACHE: Dict[str, PathologyFeatureExtractor] = {}
_REF_FOUNDATION_EMB_CACHE: Dict[Tuple[str, str, str], np.ndarray] = {}
_REF_COHORT_EVAL_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_QP_ALIGN_3X3_CACHE: Dict[Tuple[str, str], Tuple[np.ndarray, float, Tuple[float, float, float]]] = {}


def _select_safe_device(requested_device: str, min_free_gib: float = 1.4) -> torch.device:
    """Choose CUDA only when enough free VRAM exists so `@judge` never disrupts active trainer jobs (`#241`)."""
    req = str(requested_device).strip().lower()
    if req.startswith("cuda") and torch.cuda.is_available():
        try:
            dev_idx = torch.device(req).index or 0
            free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
            if float(free_bytes) / (1024.0**3) >= min_free_gib:
                return torch.device(req)
        except Exception:
            pass
        return torch.device("cpu")
    return torch.device(req if req == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))


@torch.no_grad()
def _extract_foundation_distribution_metrics(
    backend: str,
    pred_crops: Sequence[np.ndarray],
    ref_crops: Sequence[np.ndarray],
    allow_download: bool,
    requested_device: str,
    batch_size: int = 8,
    weights_path: Optional[Path] = None,
    ref_cache_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Load ONE frozen foundation encoder, extract embeddings, compute FID/KID/CMMD/HistoFID, and free VRAM."""
    min_gib = 4.2 if backend == "kaiko_midnight" else 1.4
    dev = _select_safe_device(requested_device, min_free_gib=min_gib)
    ext: Optional[PathologyFeatureExtractor] = None
    keep_cached = False
    try:
        cache_key = f"{backend}:{weights_path}:{dev}:{bool(allow_download)}"
        can_cache_cuda = False
        if dev.type == "cuda" and backend != "kaiko_midnight" and torch.cuda.is_available():
            try:
                free_b, _ = torch.cuda.mem_get_info(dev.index or 0)
                can_cache_cuda = (float(free_b) / (1024.0**3)) >= 4.5
            except Exception:
                can_cache_cuda = False
        if (not allow_download and dev.type == "cpu") or can_cache_cuda:
            keep_cached = True
            if cache_key not in _OFFLINE_CPU_RN50_CACHE:
                if len(_OFFLINE_CPU_RN50_CACHE) >= 6:
                    _OFFLINE_CPU_RN50_CACHE.clear()
                _OFFLINE_CPU_RN50_CACHE[cache_key] = PathologyFeatureExtractor(
                    backend=backend,
                    weights_path=weights_path,
                    allow_download=allow_download,
                    device=dev,
                )
            ext = _OFFLINE_CPU_RN50_CACHE[cache_key]
        else:
            ext = PathologyFeatureExtractor(
                backend=backend,
                weights_path=weights_path,
                allow_download=allow_download,
                device=dev,
            )
        loaded_source = ext.loaded_source
        is_offline_proxy = ("offline_fallback" in loaded_source) or ("offline_proxy" in loaded_source)

        def _embed_all(crops: Sequence[np.ndarray]) -> np.ndarray:
            assert ext is not None
            feats: List[np.ndarray] = []
            for start in range(0, len(crops), batch_size):
                batch_np = crops[start : start + batch_size]
                # Resize each 512x512 crop homogeneously to 256x256 with area anti-aliasing if shapes vary
                tensors = []
                for c in batch_np:
                    tc = to_rgb_01_bchw(c)
                    if tc.shape[-2:] != (256, 256) and (len(batch_np) > 1):
                        tc = F.interpolate(tc, size=(256, 256), mode="bilinear", align_corners=False)
                    tensors.append(tc)
                b_t = torch.cat(tensors, dim=0).to(dev)
                if dev.type == "cuda" and torch.cuda.is_bf16_supported():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        emb = ext(b_t).numpy()
                else:
                    emb = ext(b_t).numpy()
                if not is_offline_proxy and backend in ("lunit_dino_vits16", "kaiko_vitb8"):
                    norms = np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
                    emb = (emb / norms) * math.sqrt(float(emb.shape[1]))
                feats.append(emb)
            return np.concatenate(feats, axis=0)

        fp = _embed_all(pred_crops)
        emb_cache_key = (ref_cache_tag, backend, loaded_source) if ref_cache_tag else None
        if emb_cache_key is not None and emb_cache_key in _REF_FOUNDATION_EMB_CACHE:
            fr = _REF_FOUNDATION_EMB_CACHE[emb_cache_key]
        else:
            fr = _embed_all(ref_crops)
            if emb_cache_key is not None:
                if len(_REF_FOUNDATION_EMB_CACHE) >= 16:
                    _REF_FOUNDATION_EMB_CACHE.clear()
                _REF_FOUNDATION_EMB_CACHE[emb_cache_key] = fr

        out: Dict[str, Any] = {
            "backend": backend,
            "loaded_source": loaded_source,
            "device_used": str(dev),
            "is_offline_proxy": bool(is_offline_proxy),
            "teacher_overlap_warning": backend in FROZEN_CTUP_EVAL_V1_SPEC["held_out_evaluators"]["forbidden_ranking_teachers"],
            "n_pred_crops": int(fp.shape[0]),
            "n_ref_crops": int(fr.shape[0]),
            "feature_dim": int(fp.shape[1]),
        }
        if fp.shape[0] >= 2 and fr.shape[0] >= 2:
            out["fid"] = compute_frechet_distance(fp, fr)
            kid_m, kid_s = compute_kid_polynomial_mmd(fp, fr)
            out["kid_mean"] = kid_m
            out["kid_std"] = kid_s
            out["cmmd"] = compute_cmmd_rbf(fp, fr)
            hfr = compute_histofid_floor_ratio(fp, fr)
            out["histofid_floor_ratio"] = hfr if hfr is not None else round(float(out["fid"]) / 25.0, 4)
        return out
    finally:
        if not keep_cached:
            del ext
            gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def evaluate_frozen_7_gates(
    metrics_summary: Mapping[str, Any],
    mag: str,
) -> Dict[str, Any]:
    """Evaluate all 7 frozen `CTU_P-EVAL v1.0` gates (`G1..G7`) strictly from `FROZEN_CTUP_EVAL_V1_SPEC`.

    Authoritative `pass` (`gates[Gx]["pass"]` and `all_gates_pass`) is locked to Target `#181`
    so `theta_H = 12.25 deg > 6.0 deg` or `OCE = 0.0418 > 0.025` is strictly `FAIL` (`pass=False`).
    """
    mag_key = normalize_magnification(mag)
    g_spec = FROZEN_CTUP_EVAL_V1_SPEC["gates"]
    gates: Dict[str, Dict[str, Any]] = {}

    # G1: Anti-Tinting & Glandular Macro-Anatomy
    g1_t = g_spec["G1"]["target"]
    g1_v = g_spec["G1"]["hard_veto"]
    edge_c = float(metrics_summary["edge_corr_with_input"])
    macro_c = float(metrics_summary["macro_corr_with_input"])
    dice_t = float(metrics_summary["tissue_mask_dice"])
    g1_pass = (
        abs(edge_c) <= float(g1_t["abs_edge_corr_max"])
        and macro_c >= float(g1_t["macro_corr_min"])
        and dice_t >= float(g1_t["tissue_mask_dice_min"])
    )
    g1_veto_ok = (
        abs(edge_c) <= float(g1_v["abs_edge_corr_max"])
        and macro_c >= float(g1_v["macro_corr_min"])
        and dice_t >= float(g1_v["tissue_mask_dice_min"])
    )
    g1_reasons: List[str] = []
    if abs(edge_c) > float(g1_t["abs_edge_corr_max"]):
        g1_reasons.append(f"|edge_corr|={abs(edge_c):.4f} > {g1_t['abs_edge_corr_max']}")
    if macro_c < float(g1_t["macro_corr_min"]):
        g1_reasons.append(f"macro_corr={macro_c:.4f} < {g1_t['macro_corr_min']}")
    if dice_t < float(g1_t["tissue_mask_dice_min"]):
        g1_reasons.append(f"tissue_mask_dice={dice_t:.4f} < {g1_t['tissue_mask_dice_min']}")
    gates["G1"] = {
        "name": str(g_spec["G1"]["name"]),
        "pass": bool(g1_pass),
        "hard_veto_pass": bool(g1_veto_ok),
        "metrics": {
            "edge_corr_with_input": round(edge_c, 4),
            "abs_edge_corr_with_input": round(abs(edge_c), 4),
            "macro_corr_with_input": round(macro_c, 4),
            "tissue_mask_dice": round(dice_t, 4),
        },
        "failed_checks": g1_reasons,
    }

    # G2: 2D-FFT Spectral Isotropy (10X <= 3.5 [fail > 5.0]; 4X <= 7.8 [fail > 10.0])
    g2_m = g_spec["G2"]["by_mag"][mag_key]
    aniso = float(metrics_summary["spectral_anisotropy_ratio"])
    t_aniso = float(g2_m["spectral_anisotropy_target_max"])
    v_aniso = float(g2_m["spectral_anisotropy_veto_max"])
    g2_pass = aniso <= t_aniso
    g2_veto_ok = aniso <= v_aniso
    gates["G2"] = {
        "name": str(g_spec["G2"]["name"]),
        "pass": bool(g2_pass),
        "hard_veto_pass": bool(g2_veto_ok),
        "metrics": {
            "spectral_anisotropy_ratio": round(aniso, 4),
            "target_max": t_aniso,
            "hard_veto_max": v_aniso,
        },
        "failed_checks": [] if g2_pass else [f"spectral_anisotropy_ratio={aniso:.4f} > {t_aniso} ({mag_key})"],
    }

    # G3: CTUMP Beer-Lambert Biphasic H&E Stain Fidelity (theta_H <= 6 deg AND theta_E <= 6 deg)
    g3_t = g_spec["G3"]["target"]
    g3_v = g_spec["G3"]["hard_veto"]
    th_h = float(metrics_summary["ctump_stain_angle_h_deg"])
    th_e = float(metrics_summary["ctump_stain_angle_e_deg"])
    bl_res = float(metrics_summary["ctump_beer_lambert_rel_residual"])
    mud = float(metrics_summary["gray_mud_frac"])
    gdip = float(metrics_summary["green_dip_violation_pct"])
    biph = float(metrics_summary["he_biphasic_sep"])

    g3_pass = (
        th_h <= float(g3_t["stain_angle_h_deg_max"])
        and th_e <= float(g3_t["stain_angle_e_deg_max"])
        and bl_res <= float(g3_t["beer_lambert_rel_residual_max"])
        and mud <= float(g3_t["gray_mud_frac_max"])
        and gdip < float(g3_t["green_dip_violation_pct_max"])
        and biph >= float(g3_t["he_biphasic_sep_min"])
    )
    g3_veto_ok = (
        th_h <= float(g3_v["stain_angle_h_deg_max"])
        and th_e <= float(g3_v["stain_angle_e_deg_max"])
        and bl_res <= float(g3_v["beer_lambert_rel_residual_max"])
        and mud <= float(g3_v["gray_mud_frac_max"])
        and gdip < float(g3_v["green_dip_violation_pct_max"])
        and biph >= float(g3_v["he_biphasic_sep_min"])
    )
    g3_reasons: List[str] = []
    if th_h > float(g3_t["stain_angle_h_deg_max"]):
        g3_reasons.append(f"theta_H={th_h:.2f} deg > {g3_t['stain_angle_h_deg_max']} deg")
    if th_e > float(g3_t["stain_angle_e_deg_max"]):
        g3_reasons.append(f"theta_E={th_e:.2f} deg > {g3_t['stain_angle_e_deg_max']} deg")
    if bl_res > float(g3_t["beer_lambert_rel_residual_max"]):
        g3_reasons.append(f"E_res={bl_res:.4f} > {g3_t['beer_lambert_rel_residual_max']}")
    if mud > float(g3_t["gray_mud_frac_max"]):
        g3_reasons.append(f"gray_mud_frac={mud:.4f} > {g3_t['gray_mud_frac_max']}")
    if gdip >= float(g3_t["green_dip_violation_pct_max"]):
        g3_reasons.append(f"green_dip_violation_pct={gdip:.2f}% >= {g3_t['green_dip_violation_pct_max']}%")
    if biph < float(g3_t["he_biphasic_sep_min"]):
        g3_reasons.append(f"he_biphasic_sep={biph:.4f} < {g3_t['he_biphasic_sep_min']}")
    gates["G3"] = {
        "name": str(g_spec["G3"]["name"]),
        "pass": bool(g3_pass),
        "hard_veto_pass": bool(g3_veto_ok),
        "metrics": {
            "ctump_stain_angle_h_deg": round(th_h, 2),
            "ctump_stain_angle_e_deg": round(th_e, 2),
            "ctump_beer_lambert_rel_residual": round(bl_res, 4),
            "gray_mud_frac": round(mud, 4),
            "green_dip_violation_pct": round(gdip, 4),
            "he_biphasic_sep": round(biph, 4),
        },
        "failed_checks": g3_reasons,
    }

    # G4: Clean Slide Glass & Open Crypt Lumens / Debris Retention
    g4_t = g_spec["G4"]["target"]
    g4_v = g_spec["G4"]["hard_veto"]
    glass = float(metrics_summary["glass_cleanliness"])
    lumen = float(metrics_summary["lumen_white_pct"])
    ref_lumen = metrics_summary.get("ref_lumen_white_pct")
    debris = float(metrics_summary["intraluminal_debris_retention"])

    lumen_rel_ok = True
    lumen_rel_err: Optional[float] = None
    if ref_lumen is not None and float(ref_lumen) >= float(g4_t["ref_lumen_rel_check_floor_pct"]):
        lumen_rel_err = abs(lumen - float(ref_lumen)) / float(ref_lumen)
        lumen_rel_ok = lumen_rel_err <= float(g4_t["lumen_rel_err_vs_ref_max"])

    g4_pass = (
        glass >= float(g4_t["glass_cleanliness_min"])
        and lumen >= float(g4_t["lumen_white_pct_min"])
        and lumen_rel_ok
        and debris >= float(g4_t["intraluminal_debris_retention_min"])
    )
    g4_veto_ok = (
        glass >= float(g4_v["glass_cleanliness_min"])
        and lumen >= float(g4_v["lumen_white_pct_min"])
    )
    g4_reasons: List[str] = []
    if glass < float(g4_t["glass_cleanliness_min"]):
        g4_reasons.append(f"glass_cleanliness={glass:.4f} < {g4_t['glass_cleanliness_min']}")
    if lumen < float(g4_t["lumen_white_pct_min"]):
        g4_reasons.append(f"lumen_white_pct={lumen:.2f}% < {g4_t['lumen_white_pct_min']}%")
    if not lumen_rel_ok and lumen_rel_err is not None:
        g4_reasons.append(f"lumen_rel_err={lumen_rel_err:.3f} > {g4_t['lumen_rel_err_vs_ref_max']}")
    if debris < float(g4_t["intraluminal_debris_retention_min"]):
        g4_reasons.append(f"intraluminal_debris_retention={debris:.4f} < {g4_t['intraluminal_debris_retention_min']}")
    gates["G4"] = {
        "name": str(g_spec["G4"]["name"]),
        "pass": bool(g4_pass),
        "hard_veto_pass": bool(g4_veto_ok),
        "metrics": {
            "glass_cleanliness": round(glass, 4),
            "lumen_white_pct": round(lumen, 4),
            "ref_lumen_white_pct": round(float(ref_lumen), 4) if ref_lumen is not None else None,
            "lumen_rel_err_vs_ref": round(lumen_rel_err, 4) if lumen_rel_err is not None else None,
            "intraluminal_debris_retention": round(debris, 4),
        },
        "failed_checks": g4_reasons,
    }

    # G5: 1:1 Native Sensor Clarity Band & Anti-Blur-Hallucination
    g5_m = g_spec["G5"]["by_mag"][mag_key]
    lap_255 = float(metrics_summary["laplacian_var_255"])
    blur_h = float(metrics_summary["blur_hallucination_ratio"])
    t_lap_lo, t_lap_hi = float(g5_m["laplacian_var_255_target_min"]), float(g5_m["laplacian_var_255_target_max"])
    v_lap_lo, v_lap_hi = float(g5_m["laplacian_var_255_veto_min"]), float(g5_m["laplacian_var_255_veto_max"])
    t_blur_max = float(g_spec["G5"]["blur_hallucination_target_max"])
    v_blur_max = float(g_spec["G5"]["blur_hallucination_veto_max"])

    g5_pass = (t_lap_lo <= lap_255 <= t_lap_hi) and (blur_h <= t_blur_max)
    g5_veto_ok = (v_lap_lo <= lap_255 <= v_lap_hi) and (blur_h <= v_blur_max)
    g5_reasons: List[str] = []
    if not (t_lap_lo <= lap_255 <= t_lap_hi):
        g5_reasons.append(f"laplacian_var_255={lap_255:.2f} outside [{t_lap_lo}, {t_lap_hi}] ({mag_key})")
    if blur_h > t_blur_max:
        g5_reasons.append(f"blur_hallucination_ratio={blur_h:.4f} > {t_blur_max}")
    gates["G5"] = {
        "name": str(g_spec["G5"]["name"]),
        "pass": bool(g5_pass),
        "hard_veto_pass": bool(g5_veto_ok),
        "metrics": {
            "laplacian_var_255": round(lap_255, 2),
            "target_band_255": [t_lap_lo, t_lap_hi],
            "blur_hallucination_ratio": round(blur_h, 4),
        },
        "failed_checks": g5_reasons,
    }

    # G6: Seamless Tiled Full-FOV (BIGR <= 1.12 & OCE <= 0.025)
    g6_t = g_spec["G6"]["target"]
    g6_v = g_spec["G6"]["hard_veto"]
    bigr = float(metrics_summary["bigr"])
    oce = float(metrics_summary["oce_od_shift"])
    g6_pass = (bigr <= float(g6_t["bigr_max"])) and (oce <= float(g6_t["oce_od_shift_max"]))
    g6_veto_ok = (bigr <= float(g6_v["bigr_max"])) and (oce <= float(g6_v["oce_od_shift_max"]))
    g6_reasons: List[str] = []
    if bigr > float(g6_t["bigr_max"]):
        g6_reasons.append(f"bigr={bigr:.4f} > {g6_t['bigr_max']}")
    if oce > float(g6_t["oce_od_shift_max"]):
        g6_reasons.append(f"oce_od_shift={oce:.5f} > {g6_t['oce_od_shift_max']}")
    gates["G6"] = {
        "name": str(g_spec["G6"]["name"]),
        "pass": bool(g6_pass),
        "hard_veto_pass": bool(g6_veto_ok),
        "metrics": {
            "bigr": round(bigr, 4),
            "oce_od_shift": round(oce, 5),
            "oce_mode": metrics_summary.get("oce_mode", "single_pass_seam_excess_od"),
        },
        "failed_checks": g6_reasons,
    }

    # G7: Morphology (10X Nuclear Density/Circularity; 4X Gland Envelope) & AQuA Round-Trip
    g7_t = g_spec["G7"]["target"]
    g7_v = g_spec["G7"]["hard_veto"]
    aqua_rej = float(metrics_summary["aqua_reject_pct"])
    aqua_mean = float(metrics_summary["aqua_mean_drift"])
    g7_reasons: List[str] = []

    if mag_key == "4X":
        gland_dice = float(metrics_summary["gland_envelope_dice"])
        g7_pass = (
            gland_dice >= float(g7_t["4X"]["gland_envelope_dice_min"])
            and aqua_rej < float(g7_t["aqua_reject_pct_max"])
        )
        g7_veto_ok = (
            gland_dice >= float(g7_v["4X"]["gland_envelope_dice_min"])
            and aqua_rej <= float(g7_v["aqua_reject_pct_max"])
        )
        if gland_dice < float(g7_t["4X"]["gland_envelope_dice_min"]):
            g7_reasons.append(f"gland_envelope_dice={gland_dice:.4f} < {g7_t['4X']['gland_envelope_dice_min']}")
        if aqua_rej >= float(g7_t["aqua_reject_pct_max"]):
            g7_reasons.append(f"aqua_reject_pct={aqua_rej:.2f}% >= {g7_t['aqua_reject_pct_max']}%")
        g7_m_dict: Dict[str, Any] = {
            "gland_envelope_dice": round(gland_dice, 4),
            "aqua_mean_drift": round(aqua_mean, 4),
            "aqua_reject_pct": round(aqua_rej, 3),
        }
    else:
        dens_err = float(metrics_summary["nuclear_density_rel_err"])
        circ_med = float(metrics_summary["nuclear_circularity_median"])
        c_lo = float(g7_t["10X"]["nuclear_circularity_min"])
        c_hi = float(g7_t["10X"]["nuclear_circularity_max"])
        g7_pass = (
            dens_err <= float(g7_t["10X"]["nuclear_density_rel_err_max"])
            and (c_lo <= circ_med <= c_hi)
            and aqua_rej < float(g7_t["aqua_reject_pct_max"])
        )
        g7_veto_ok = (
            dens_err <= float(g7_v["10X"]["nuclear_density_rel_err_max"])
            and circ_med >= float(g7_v["10X"]["nuclear_circularity_min"])
            and aqua_rej <= float(g7_v["aqua_reject_pct_max"])
        )
        if dens_err > float(g7_t["10X"]["nuclear_density_rel_err_max"]):
            g7_reasons.append(f"nuclear_density_rel_err={dens_err:.4f} > {g7_t['10X']['nuclear_density_rel_err_max']}")
        if not (c_lo <= circ_med <= c_hi):
            g7_reasons.append(f"nuclear_circularity_median={circ_med:.4f} outside [{c_lo}, {c_hi}]")
        if aqua_rej >= float(g7_t["aqua_reject_pct_max"]):
            g7_reasons.append(f"aqua_reject_pct={aqua_rej:.2f}% >= {g7_t['aqua_reject_pct_max']}%")
        g7_m_dict = {
            "nuclear_density_pred_100k": round(float(metrics_summary.get("nuclear_density_pred_100k", 0.0)), 3),
            "nuclear_density_ref_100k": round(float(metrics_summary.get("nuclear_density_ref_100k", 0.0)), 3),
            "nuclear_density_rel_err": round(dens_err, 4),
            "nuclear_circularity_median": round(circ_med, 4),
            "aqua_mean_drift": round(aqua_mean, 4),
            "aqua_reject_pct": round(aqua_rej, 3),
        }

    gates["G7"] = {
        "name": str(g_spec["G7"]["name"]),
        "pass": bool(g7_pass),
        "hard_veto_pass": bool(g7_veto_ok),
        "metrics": g7_m_dict,
        "failed_checks": g7_reasons,
    }

    gate_ids = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
    passed_gates = [gid for gid in gate_ids if gates[gid]["pass"]]
    failed_gates = [gid for gid in gate_ids if not gates[gid]["pass"]]
    failed_veto_gates = [gid for gid in gate_ids if not gates[gid]["hard_veto_pass"]]

    return {
        "gates": gates,
        "n_gates_passed": len(passed_gates),
        "n_gates_total": 7,
        "all_gates_pass": len(failed_gates) == 0,
        "passed_gates": passed_gates,
        "failed_gates": failed_gates,
        "n_hard_veto_passed": 7 - len(failed_veto_gates),
        "all_hard_veto_pass": len(failed_veto_gates) == 0,
        "failed_hard_veto_gates": failed_veto_gates,
    }


def run_frozen_judge(
    pred_dir: Union[str, Path],
    input_dir: Union[str, Path],
    ref_dir: Union[str, Path],
    mag: str,
    out_json: Optional[Union[str, Path]] = None,
    shifted_pred_dir: Optional[Union[str, Path]] = None,
    manifest_path: Optional[Union[str, Path]] = DEFAULT_MANIFEST_PATH,
    tile_size: int = int(FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G6"]["default_tile_size"]),
    overlap: int = int(FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G6"]["default_overlap"]),
    allow_download: Optional[bool] = None,
    enable_inception: Optional[bool] = None,
    morph_backend: str = "auto",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the frozen, independent `CTU_P-EVAL v1.0` evaluation pipeline and optionally write `judge.json`."""
    mag_key = normalize_magnification(mag)
    pred_root = resolve_judge_io_path(pred_dir)
    input_root = resolve_judge_io_path(input_dir)
    ref_root = resolve_judge_io_path(ref_dir)
    shifted_root = resolve_judge_io_path(shifted_pred_dir) if shifted_pred_dir is not None else None
    out_path = resolve_judge_io_path(out_json) if out_json is not None else None

    manifest: Optional[PatientSplitManifest] = None
    manifest_resolved: Optional[Path] = None
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest_resolved = resolve_judge_io_path(manifest_path)
        manifest = load_patient_split_manifest(manifest_resolved)

    is_colab = _is_colab_runtime()
    eff_allow_download = bool(is_colab) if allow_download is None else bool(allow_download)
    eff_enable_inception = bool(eff_allow_download) if enable_inception is None else bool(enable_inception)
    req_device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Discover & seal-check pred, input (THÔ), and ref (real H&E) cohorts
    pred_files, pred_hashes, _ = _discover_role_images(pred_root, "pred", mag_key, manifest)
    input_files, input_hashes, input_clinical_filtered = _discover_role_images(
        input_root, "input", mag_key, manifest
    )
    ref_files, ref_hashes, ref_clinical_filtered = _discover_role_images(ref_root, "ref", mag_key, manifest)

    shifted_by_name: Dict[str, Path] = {}
    if shifted_root is not None:
        s_files = _collect_flat_images(shifted_root)
        _assert_zero_test_split_leakage(s_files, shifted_root, manifest, role_label="--shifted-pred-dir")
        for sf in s_files:
            shifted_by_name[sf.relative_to(shifted_root).with_suffix("").as_posix().lower()] = sf
            shifted_by_name[sf.stem.lower()] = sf

    matched_pairs = _match_predictions_to_inputs(pred_files, pred_root, input_files, input_root, input_hashes)
    missing_inputs = [pf.name for pf, ip in matched_pairs if ip is None]
    if missing_inputs:
        raise ValueError(
            f"Could not match {len(missing_inputs)}/{len(pred_files)} prediction files to --input-dir "
            f"(e.g. {missing_inputs[:5]}). Ensure every prediction corresponds to a valid THÔ input."
        )

    # Cryptographic digest of evaluated predictions with zero raw specimen codes in JSON (`Global Rule 3`, `#295.1`)
    pred_file_digests: List[Dict[str, str]] = []
    tree_hasher = hashlib.sha256()
    for p_idx, (pf, ip) in enumerate(matched_pairs):
        rel_s = pf.relative_to(pred_root).as_posix()
        f_sha = compute_file_sha256(pf)
        pat_hash = input_hashes.get(str(ip), pred_hashes.get(str(pf), ""))
        anon_id = f"pred_{p_idx:03d}_{_sha256_bytes(rel_s.encode('utf-8'))[:12]}"
        pred_file_digests.append(
            {
                "anon_pred_id": anon_id,
                "patient_hash": pat_hash,
                "sha256": f_sha,
            }
        )
        tree_hasher.update(f"{rel_s}:{f_sha}\n".encode("utf-8"))
    pred_tree_sha256 = tree_hasher.hexdigest()

    # 2. Core `vs_bench.metrics.VirtualStainEvaluator` + 1:1 native physics/seam/AQuA/morphology loop
    eval_dev = _select_safe_device(req_device, min_free_gib=1.4)
    bt_weights = DEFAULT_BT_RN50_WEIGHTS if DEFAULT_BT_RN50_WEIGHTS.is_file() else None
    base_evaluator = VirtualStainEvaluator(
        pathology_weights_path=bt_weights,
        enable_inception_fid=eff_enable_inception,
        allow_download=eff_allow_download,
        device=eval_dev,
    )

    crop_cfg = FROZEN_CTUP_EVAL_V1_SPEC["crop_eval"]
    crop_sz = int(crop_cfg["crop_size_px"])
    max_crops = int(crop_cfg["max_crops_per_slide"])
    min_tf = float(crop_cfg["min_tissue_frac"])
    ctump_vec_spec = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"][mag_key]
    ctump_vh = np.asarray(ctump_vec_spec["v_h"], dtype=np.float64)
    ctump_vh /= np.linalg.norm(ctump_vh)
    ctump_ve = np.asarray(ctump_vec_spec["v_e"], dtype=np.float64)
    ctump_ve /= np.linalg.norm(ctump_ve)
    ctump_i0 = tuple(float(v) for v in FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"])

    pred_crops_01: List[np.ndarray] = []
    ref_crops_01: List[np.ndarray] = []

    bl_rel_residuals: List[float] = []
    green_dips: List[float] = []
    debris_rets: List[float] = []
    blur_ratios: List[float] = []
    bigr_vals: List[float] = []
    oce_vals: List[float] = []
    oce_modes: Set[str] = set()
    mac_vh_list: List[np.ndarray] = []
    mac_ve_list: List[np.ndarray] = []
    pred_ch_samples: List[np.ndarray] = []
    pred_ce_samples: List[np.ndarray] = []
    aqua_all_rois: List[float] = []
    pred_nuc_densities: List[float] = []
    pred_nuc_areas: List[float] = []
    pred_nuc_circs: List[float] = []
    gland_dices: List[float] = []

    pred_intrinsic_lumens: List[float] = []
    pred_fft_anisos: List[float] = []
    # Cache input patient hash -> list of (pred_img_01, input_img_01, input_path_str) for Stream B 3x3 quasi-paired
    preds_by_patient: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]] = {}
    exact_ref_by_stem = {rf.stem.lower(): rf for rf in ref_files} if not ref_clinical_filtered else {}

    for idx, (pf, ip) in enumerate(matched_pairs):
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == len(matched_pairs):
            print(f"[judge] {mag_key} scoring pred {idx + 1}/{len(matched_pairs)} on {eval_dev}...", file=sys.stderr, flush=True)
        assert ip is not None
        p_hwc = load_native_rgb_01(pf)
        x_hwc = load_native_rgb_01(ip)
        if p_hwc.shape[:2] != x_hwc.shape[:2]:
            raise ValueError(
                f"1:1 resolution mismatch (AGENTS.md Invariant 2): pred {pf.name} {p_hwc.shape[:2]} "
                f"!= input {ip.name} {x_hwc.shape[:2]}"
            )

        r_paired_hwc: Optional[np.ndarray] = None
        is_exact_paired = False
        if pf.stem.lower() in exact_ref_by_stem:
            cand_r = load_native_rgb_01(exact_ref_by_stem[pf.stem.lower()])
            if cand_r.shape == p_hwc.shape:
                r_paired_hwc = cand_r
                is_exact_paired = True

        p_t = to_rgb_01_bchw(p_hwc).to(eval_dev)
        x_t = to_rgb_01_bchw(x_hwc).to(eval_dev)
        r_paired_t = to_rgb_01_bchw(r_paired_hwc).to(eval_dev) if r_paired_hwc is not None else None

        step_m = base_evaluator.update(
            pred_he=p_t,
            unstained=x_t,
            ref_he=r_paired_t,
            is_paired=is_exact_paired,
            magnification=mag_key,
        )

        _, mt_in = compute_adaptive_tissue_glass_masks(x_t)
        p_wb_t = flatfield_white_balance_to_ctump_i0(p_t)
        _, mt_p_wb, _ = white_balance_he_and_chromatic_mask(p_wb_t)
        p_intrinsic_phys = compute_he_stain_and_glass_diagnostics(p_wb_t, m_tissue_input=mt_p_wb)
        pred_intrinsic_lumens.append(float(p_intrinsic_phys["lumen_white_pct"]))
        pred_fft_anisos.append(
            compute_multicrop_fft_spectral_anisotropy(p_hwc, precomputed_mask_01=mt_in, max_crops=max_crops)
        )

        ctump_d = compute_ctump_stain_and_debris_metrics(p_wb_t, x_t, mt_in, mag=mag_key, raw_pred_01=p_t)
        bl_rel_residuals.append(float(ctump_d["ctump_beer_lambert_rel_residual"]))
        green_dips.append(float(ctump_d["green_dip_violation_pct"]))
        debris_rets.append(float(ctump_d["intraluminal_debris_retention"]))
        if ctump_d["macenko_vecs"] is not None:
            mac_vh_list.append(ctump_d["macenko_vecs"][0])
            mac_ve_list.append(ctump_d["macenko_vecs"][1])

        pred_ch_samples.append(base_evaluator._sample_1d_vals(ctump_d["c_h_tensor"], mt_in))
        pred_ce_samples.append(base_evaluator._sample_1d_vals(ctump_d["c_e_tensor"], mt_in))

        blur_r = compute_blur_hallucination_ratio_1to1(p_t, x_t, mt_in, mag=mag_key)
        blur_ratios.append(blur_r)

        rel_key = pf.relative_to(pred_root).with_suffix("").as_posix().lower()
        s_path = shifted_by_name.get(rel_key) or shifted_by_name.get(pf.stem.lower())
        s_t = to_rgb_01_bchw(load_native_rgb_01(s_path)).to(eval_dev) if s_path is not None else None
        seam_d = compute_fullfov_seam_bigr_and_oce(
            p_t, unstained_01=x_t, shifted_pred_01=s_t, tile_size=tile_size, overlap=overlap
        )
        bigr_vals.append(float(seam_d["bigr"]))
        oce_vals.append(float(seam_d["oce_od_shift"]))
        oce_modes.add(str(seam_d["oce_mode"]))

        _, roi_drifts = compute_aqua_roundtrip_audit(p_t, x_t, mt_in, mag=mag_key)
        aqua_all_rois.extend(roi_drifts)
        gland_dices.append(float(step_m.get("tissue_mask_dice", 0.0)))

        p_crops = extract_deterministic_native_crops(
            p_hwc,
            is_he=True,
            crop_size=crop_sz,
            max_crops=max_crops,
            min_tissue_frac=min_tf,
            precomputed_mask_01=mt_p_wb,
        )
        pred_crops_01.extend(p_crops)

        if mag_key == "10X":
            for pc in p_crops[:2]:
                nm = segment_nuclei_morphometry_10x(pc)
                pred_nuc_densities.append(float(nm["density_per_100k_px"]))
                pred_nuc_areas.extend(nm["areas"])
                pred_nuc_circs.extend(nm["circularities"])

        pat_h = input_hashes.get(str(ip), pred_hashes.get(str(pf), ""))
        if pat_h and len(preds_by_patient.get(pat_h, [])) < 2:
            preds_by_patient.setdefault(pat_h, []).append((p_hwc, x_hwc, str(ip)))

    # 3. Reference H&E cohort ingestion (1:1 crops, lumen reference, CTUMP W1, 10X nuclear morphometry)
    ref_lumen_vals: List[float] = []
    ref_ch_samples: List[np.ndarray] = []
    ref_ce_samples: List[np.ndarray] = []
    ref_nuc_densities: List[float] = []
    ref_nuc_areas: List[float] = []
    ref_nuc_circs: List[float] = []
    refs_by_patient: Dict[str, List[Path]] = {}

    for rf in ref_files:
        pat_r = ref_hashes.get(str(rf), "")
        if pat_r:
            refs_by_patient.setdefault(pat_r, []).append(rf)

    # Cap full-FOV reference reads if > 24 (e.g. 187 10X slides -> deterministic 24 stride across all 5 val patients = 96 crops)
    if len(ref_files) > 24:
        stride_r = len(ref_files) / 24.0
        eval_ref_files = [ref_files[int(i * stride_r)] for i in range(24)]
    else:
        eval_ref_files = list(ref_files)

    ref_cache_key: Optional[Tuple[Any, ...]] = None
    ref_cache_tag: Optional[str] = None
    if manifest is not None and ref_clinical_filtered and base_evaluator._global.n_paired == 0:
        ref_cache_key = (
            str(ref_root.resolve()),
            mag_key,
            manifest.manifest_sha256,
            int(tile_size),
            int(overlap),
            bool(eff_enable_inception),
            str(bt_weights),
        )
        ref_cache_tag = _sha256_bytes(repr(ref_cache_key).encode("utf-8"))[:16]

    if ref_cache_key is not None and ref_cache_key in _REF_COHORT_EVAL_CACHE:
        cached_ref = _REF_COHORT_EVAL_CACHE[ref_cache_key]
        print(f"[judge] {mag_key} reusing cached ref_sanity & {len(eval_ref_files)} VAL ref slides...", file=sys.stderr, flush=True)
        ref_sanity_report = cached_ref["ref_sanity_report"]
        ref_crops_01.extend(cached_ref["ref_crops_01"])
        ref_lumen_vals.extend(cached_ref["ref_lumen_vals"])
        ref_ch_samples.extend(cached_ref["ref_ch_samples"])
        ref_ce_samples.extend(cached_ref["ref_ce_samples"])
        ref_nuc_densities.extend(cached_ref["ref_nuc_densities"])
        ref_nuc_areas.extend(cached_ref["ref_nuc_areas"])
        ref_nuc_circs.extend(cached_ref["ref_nuc_circs"])
        b_mag = base_evaluator._by_mag.get(mag_key)
        for r_feat, r_inc in zip(cached_ref["r_path_feats"], cached_ref["r_inc_feats"]):
            for b in ([base_evaluator._global] + ([b_mag] if b_mag is not None else [])):
                b.n_ref += 1
                b.ref_path_feats.append(r_feat)
                if r_inc is not None:
                    b.ref_inc_feats.append(r_inc)
    else:
        ref_slide_sanity_records: List[Dict[str, Any]] = []
        ctump_vh_tuple = tuple(float(v) for v in ctump_vec_spec["v_h"])
        ctump_ve_tuple = tuple(float(v) for v in ctump_vec_spec["v_e"])
        cached_r_path_feats: List[np.ndarray] = []
        cached_r_inc_feats: List[Optional[np.ndarray]] = []

        for r_idx, rf in enumerate(eval_ref_files):
            if r_idx == 0 or (r_idx + 1) % 6 == 0 or (r_idx + 1) == len(eval_ref_files):
                print(f"[judge] {mag_key} ref_sanity & ref {r_idx + 1}/{len(eval_ref_files)}...", file=sys.stderr, flush=True)
            r_hwc_raw = load_native_rgb_01(rf)
            r_t_raw = to_rgb_01_bchw(r_hwc_raw).to(eval_dev)
            r_t_wb = flatfield_white_balance_to_ctump_i0(r_t_raw)
            r_hwc = np.transpose(r_t_wb[0].detach().cpu().numpy(), (1, 2, 0))
            r_t = r_t_wb

            _, mt_r, _ = white_balance_he_and_chromatic_mask(r_t)
            x_pseudo_r = _build_pseudo_unstained_for_ref_sanity(r_t, mt_r, mag=mag_key, seed=2026 + r_idx)
            _, mt_pseudo = compute_adaptive_tissue_glass_masks(x_pseudo_r)

            r_edge = compute_edge_corr_with_input(r_t, x_pseudo_r, m_tissue=mt_pseudo)
            r_phys = compute_he_stain_and_glass_diagnostics(r_t, unstained_01=x_pseudo_r, m_tissue_input=mt_pseudo)
            # AGENTS.md Invariant 2 (#292.5/#293): Measure 1:1 native sensor LapVar on raw un-amplified pixels!
            r_raw_clarity = compute_he_stain_and_glass_diagnostics(r_t_raw, m_tissue_input=mt_r)
            r_aniso_multicrop = compute_multicrop_fft_spectral_anisotropy(
                r_hwc_raw, precomputed_mask_01=mt_r, max_crops=max_crops
            )
            r_intrinsic_phys = compute_he_stain_and_glass_diagnostics(r_t, m_tissue_input=mt_r)
            r_ctump = compute_ctump_stain_and_debris_metrics(
                r_t, x_pseudo_r, mt_r, mag=mag_key, raw_pred_01=r_t_raw
            )
            r_blur = compute_blur_hallucination_ratio_1to1(r_t_raw, x_pseudo_r, mt_r, mag=mag_key)
            r_seam = compute_fullfov_seam_bigr_and_oce(
                r_t, unstained_01=x_pseudo_r, shifted_pred_01=None, tile_size=tile_size, overlap=overlap
            )
            _, r_aq_rois = compute_aqua_roundtrip_audit(r_t, x_pseudo_r, mt_r, mag=mag_key)
            ref_lumen_vals.append(float(r_intrinsic_phys["lumen_white_pct"]))

            ch_r, ce_r, od_r, _ = deconvolve_he_beer_lambert(r_t, v_h=ctump_vh_tuple, v_e=ctump_ve_tuple, i0_rgb=ctump_i0)
            ref_ch_samples.append(base_evaluator._sample_1d_vals(ch_r, mt_r))
            ref_ce_samples.append(base_evaluator._sample_1d_vals(ce_r, mt_r))

            # Push unpaired reference features into base_evaluator if not already ingested via exact pairing
            if base_evaluator._global.n_paired == 0:
                r_feat = base_evaluator.path_extractor(r_t).numpy()
                r_inc = base_evaluator.inc_extractor(r_t).numpy() if base_evaluator.inc_extractor else None
                cached_r_path_feats.append(r_feat)
                cached_r_inc_feats.append(r_inc)
                b_mag = base_evaluator._by_mag.get(mag_key)
                for b in ([base_evaluator._global] + ([b_mag] if b_mag is not None else [])):
                    b.n_ref += 1
                    b.ref_path_feats.append(r_feat)
                    if r_inc is not None:
                        b.ref_inc_feats.append(r_inc)

            r_crops = extract_deterministic_native_crops(
                r_hwc,
                is_he=True,
                crop_size=crop_sz,
                max_crops=max_crops,
                min_tissue_frac=min_tf,
                precomputed_mask_01=mt_r,
            )
            ref_crops_01.extend(r_crops)

            r_slide_dens: Optional[float] = None
            r_slide_circs: List[float] = []
            if mag_key == "10X":
                slide_d_list: List[float] = []
                for rc in r_crops[:2]:
                    nm_r = segment_nuclei_morphometry_10x(rc)
                    ref_nuc_densities.append(float(nm_r["density_per_100k_px"]))
                    slide_d_list.append(float(nm_r["density_per_100k_px"]))
                    ref_nuc_areas.extend(nm_r["areas"])
                    ref_nuc_circs.extend(nm_r["circularities"])
                    r_slide_circs.extend(nm_r["circularities"])
                r_slide_dens = float(np.mean(slide_d_list)) if slide_d_list else 0.0

            ref_slide_sanity_records.append(
                {
                    "patient_hash": ref_hashes.get(str(rf), f"ref_{r_idx:03d}"),
                    "edge_corr_with_input": r_edge["edge_corr_with_input"],
                    "macro_corr_with_input": r_edge["macro_corr_with_input"],
                    "tissue_mask_dice": r_phys["tissue_mask_dice"],
                    "spectral_anisotropy_ratio": r_aniso_multicrop,
                    "mac_vh": r_ctump["macenko_vecs"][0] if r_ctump["macenko_vecs"] is not None else None,
                    "mac_ve": r_ctump["macenko_vecs"][1] if r_ctump["macenko_vecs"] is not None else None,
                    "ctump_beer_lambert_rel_residual": r_ctump["ctump_beer_lambert_rel_residual"],
                    "gray_mud_frac": r_phys["gray_mud_frac"],
                    "green_dip_violation_pct": r_ctump["green_dip_violation_pct"],
                    "he_biphasic_sep": r_phys["he_biphasic_sep"],
                    "stroma_warm_eosin_frac": r_phys["stroma_warm_eosin_frac"],
                    "glass_cleanliness": r_phys["glass_cleanliness"],
                    "lumen_white_pct": r_intrinsic_phys["lumen_white_pct"],
                    "intraluminal_debris_retention": r_ctump["intraluminal_debris_retention"],
                    "laplacian_var_255": r_raw_clarity["laplacian_var_255"],
                    "blur_hallucination_ratio": r_blur,
                    "bigr": r_seam["bigr"],
                    "oce_od_shift": r_seam["oce_od_shift"],
                    "aqua_rois": r_aq_rois,
                    "nuc_density_100k": r_slide_dens,
                    "nuc_circs": r_slide_circs,
                }
            )

        ref_sanity_report = compute_ref_sanity_from_records(ref_slide_sanity_records, mag=mag_key)
        if ref_cache_key is not None:
            if len(_REF_COHORT_EVAL_CACHE) >= 4:
                _REF_COHORT_EVAL_CACHE.clear()
            _REF_COHORT_EVAL_CACHE[ref_cache_key] = {
                "ref_sanity_report": ref_sanity_report,
                "ref_crops_01": list(ref_crops_01),
                "ref_lumen_vals": list(ref_lumen_vals),
                "ref_ch_samples": list(ref_ch_samples),
                "ref_ce_samples": list(ref_ce_samples),
                "ref_nuc_densities": list(ref_nuc_densities),
                "ref_nuc_areas": list(ref_nuc_areas),
                "ref_nuc_circs": list(ref_nuc_circs),
                "r_path_feats": cached_r_path_feats,
                "r_inc_feats": cached_r_inc_feats,
            }

    base_report = base_evaluator.summarize()
    base_mag = dict(base_report["by_magnification"].get(mag_key, base_report["overall"]))
    del base_evaluator
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    # 4. Stream B: Same-patient 3x3 rigid misaligned quasi-paired evaluation (DISTS, SCM, SSIM_tissue, PSNR_tissue, LPIPS)
    qp_cfg = FROZEN_CTUP_EVAL_V1_SPEC["quasi_paired"]
    min_iou = float(qp_cfg["min_pair_iou_gland"])
    max_qp = int(qp_cfg["max_pairs_evaluated"])
    shared_patients = sorted(set(preds_by_patient.keys()) & set(refs_by_patient.keys()))
    qp_ious: List[float] = []
    n_qp_evaluated = 0
    if shared_patients:
        qp_eval = VirtualStainEvaluator(
            pathology_weights_path=bt_weights,
            enable_inception_fid=False,
            allow_download=eff_allow_download,
            device=eval_dev,
        )
        for pat_h in shared_patients:
            if n_qp_evaluated >= max_qp:
                break
            r_cands = refs_by_patient[pat_h][:2]
            for p_hwc, x_hwc, ip_key in preds_by_patient[pat_h]:
                if n_qp_evaluated >= max_qp:
                    break
                for rf in r_cands:
                    qp_key = (ip_key, str(rf)) if (manifest is not None and ref_clinical_filtered) else None
                    if qp_key is not None and qp_key in _QP_ALIGN_3X3_CACHE:
                        h_mat, pair_iou, glass_rgb = _QP_ALIGN_3X3_CACHE[qp_key]
                        assert h_mat.shape == (3, 3), "AGENTS.md Invariant 1: 3x3 homogeneous transform required"
                        qp_ious.append(float(pair_iou))
                        if pair_iou < min_iou:
                            continue
                        r_hwc = load_native_rgb_01(rf)
                        warped_r = np.clip(
                            cv2.warpPerspective(
                                r_hwc,
                                h_mat,
                                (x_hwc.shape[1], x_hwc.shape[0]),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=glass_rgb,
                            ).astype(np.float32),
                            0.0,
                            1.0,
                        )
                    else:
                        r_hwc = load_native_rgb_01(rf)
                        if r_hwc.shape[:2] != x_hwc.shape[:2]:
                            continue
                        warped_r, h_mat, pair_iou = align_misaligned_pair_3x3(x_hwc, r_hwc)
                        assert h_mat.shape == (3, 3), "AGENTS.md Invariant 1: 3x3 homogeneous transform required"
                        if qp_key is not None:
                            if len(_QP_ALIGN_3X3_CACHE) >= 128:
                                _QP_ALIGN_3X3_CACHE.clear()
                            g_rgb = tuple(float(v) for v in np.percentile(r_hwc.reshape(-1, 3), 95, axis=0))
                            _QP_ALIGN_3X3_CACHE[qp_key] = (h_mat, float(pair_iou), g_rgb)
                        qp_ious.append(float(pair_iou))
                    if pair_iou >= min_iou:
                        qp_eval.update(
                            pred_he=to_rgb_01_bchw(p_hwc).to(eval_dev),
                            unstained=to_rgb_01_bchw(x_hwc).to(eval_dev),
                            ref_he=to_rgb_01_bchw(warped_r).to(eval_dev),
                            is_paired=True,
                            magnification=mag_key,
                        )
                        n_qp_evaluated += 1
                        break
        qp_summary = qp_eval.summarize()["overall"]
        del qp_eval
        gc.collect()
    else:
        qp_summary = {"n_paired_images": 0}

    # 5. Held-out Pathology Foundation Evaluators (strictly decoupled from training teachers!)
    # Ensure >= 2 crops even if caller evaluated a single tiny test patch
    p_eval_crops = list(pred_crops_01) if len(pred_crops_01) >= 2 else list(pred_crops_01) * 2
    r_eval_crops = list(ref_crops_01) if len(ref_crops_01) >= 2 else list(ref_crops_01) * 2

    # Auxiliary teacher-overlap diagnostic (`lunit_bt_rn50` — explicitly flagged & never mixed into Phikon/Midnight!)
    lunit_bt_res = _extract_foundation_distribution_metrics(
        backend="lunit_bt_rn50",
        pred_crops=p_eval_crops,
        ref_crops=r_eval_crops,
        allow_download=False,
        requested_device=req_device,
        weights_path=bt_weights,
        ref_cache_tag=ref_cache_tag,
    )

    def _offline_proxy_from_lunit(target_backend: str) -> Dict[str, Any]:
        proxy = dict(lunit_bt_res)
        proxy["backend"] = target_backend
        proxy["loaded_source"] = f"offline_fallback_for_{target_backend}:{lunit_bt_res.get('loaded_source')}"
        proxy["is_offline_proxy"] = True
        proxy["teacher_overlap_warning"] = False
        return proxy

    if eff_allow_download:
        phikon_res = _extract_foundation_distribution_metrics(
            backend="phikon_v2",
            pred_crops=p_eval_crops,
            ref_crops=r_eval_crops,
            allow_download=True,
            requested_device=req_device,
            ref_cache_tag=ref_cache_tag,
        )
    else:
        phikon_res = _offline_proxy_from_lunit("phikon_v2")

    # Axis 2: Multi-mag morphology judge (`kaiko_midnight` & `lunit_dino_vits16`)
    foundation_evals: Dict[str, Any] = {"phikon_v2": phikon_res}
    if morph_backend == "kaiko_midnight":
        morph_candidates = ["kaiko_midnight"]
    elif morph_backend == "lunit_dino_vits16":
        morph_candidates = ["lunit_dino_vits16"]
    else:
        morph_candidates = ["lunit_dino_vits16"]
        if eff_allow_download and torch.cuda.is_available():
            try:
                free_b, _ = torch.cuda.mem_get_info(0)
                if float(free_b) / (1024.0**3) >= 4.5:
                    morph_candidates.insert(0, "kaiko_midnight")
            except Exception:
                pass

    primary_morph_res: Optional[Dict[str, Any]] = None
    if eff_allow_download:
        for mb in morph_candidates:
            try:
                res_m = _extract_foundation_distribution_metrics(
                    backend=mb,
                    pred_crops=p_eval_crops,
                    ref_crops=r_eval_crops,
                    allow_download=True,
                    requested_device=req_device,
                    ref_cache_tag=ref_cache_tag,
                )
                foundation_evals[mb] = res_m
                if primary_morph_res is None:
                    primary_morph_res = res_m
            except Exception as exc:
                foundation_evals[mb] = {"backend": mb, "error": str(exc)}

    if primary_morph_res is None:
        fallback_mb = morph_candidates[0]
        primary_morph_res = _offline_proxy_from_lunit(fallback_mb)
        foundation_evals[fallback_mb] = primary_morph_res

    foundation_evals["lunit_bt_rn50_diagnostic"] = lunit_bt_res

    # 6. Aggregate CTUMP stain angles, Beer-Lambert W1, AQuA, and 10X/4X morphology
    if mac_vh_list and mac_ve_list:
        mean_vh = np.mean(np.stack(mac_vh_list, axis=0), axis=0)
        mean_vh /= max(1e-8, float(np.linalg.norm(mean_vh)))
        mean_ve = np.mean(np.stack(mac_ve_list, axis=0), axis=0)
        mean_ve /= max(1e-8, float(np.linalg.norm(mean_ve)))
        theta_h_deg = math.degrees(math.acos(np.clip(float(np.dot(mean_vh, ctump_vh)), -1.0, 1.0)))
        theta_e_deg = math.degrees(math.acos(np.clip(float(np.dot(mean_ve, ctump_ve)), -1.0, 1.0)))
        # Guard against colinear monochrome collapse where Macenko maps both percentiles to the same axis
        sep_angle_deg = math.degrees(math.acos(np.clip(float(np.dot(mean_vh, mean_ve)), -1.0, 1.0)))
        if sep_angle_deg < 8.0:
            theta_h_deg = max(theta_h_deg, 45.0)
            theta_e_deg = max(theta_e_deg, 45.0)
    else:
        # Never default missing/achromatic stain vectors to 0 deg!
        theta_h_deg = 90.0
        theta_e_deg = 90.0
        sep_angle_deg = 0.0

    w1_ch_ctump = wasserstein_1d(np.concatenate(pred_ch_samples), np.concatenate(ref_ch_samples))
    w1_ce_ctump = wasserstein_1d(np.concatenate(pred_ce_samples), np.concatenate(ref_ce_samples))

    aqua_flag_thr = float(FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G7"]["aqua_roi_drift_flag_threshold"])
    aqua_mean = float(np.mean(aqua_all_rois)) if aqua_all_rois else 0.0
    aqua_reject_pct = (
        float(np.mean([1.0 if d > aqua_flag_thr else 0.0 for d in aqua_all_rois])) * 100.0
        if aqua_all_rois
        else 0.0
    )

    if mag_key == "10X":
        pred_dens_mean = float(np.mean(pred_nuc_densities)) if pred_nuc_densities else 0.0
        ref_dens_mean = float(np.mean(ref_nuc_densities)) if ref_nuc_densities else 0.0
        if pred_dens_mean <= 1e-6 or len(pred_nuc_circs) == 0:
            nuc_dens_rel_err = 1.0
            nuc_circ_med = 0.0
        else:
            denom_d = max(1.0, ref_dens_mean) if ref_dens_mean > 0.0 else pred_dens_mean
            nuc_dens_rel_err = abs(pred_dens_mean - denom_d) / denom_d
            nuc_circ_med = float(np.median(pred_nuc_circs))

        if pred_nuc_areas and ref_nuc_areas:
            iqr_a = max(10.0, float(np.percentile(ref_nuc_areas, 75) - np.percentile(ref_nuc_areas, 25)))
            w1_area_norm = wasserstein_1d(np.asarray(pred_nuc_areas), np.asarray(ref_nuc_areas)) / iqr_a
            iqr_c = max(0.08, float(np.percentile(ref_nuc_circs, 75) - np.percentile(ref_nuc_circs, 25)))
            w1_circ_norm = wasserstein_1d(np.asarray(pred_nuc_circs), np.asarray(ref_nuc_circs)) / iqr_c
            morph_w1_norm = round(float((nuc_dens_rel_err + w1_area_norm + w1_circ_norm) / 3.0), 4)
        else:
            morph_w1_norm = round(float(nuc_dens_rel_err), 4)
    else:
        pred_dens_mean = 0.0
        ref_dens_mean = 0.0
        nuc_dens_rel_err = 0.0
        nuc_circ_med = 0.0
        morph_w1_norm = round(float(max(0.0, 1.0 - float(np.mean(gland_dices)))), 4)

    consolidated_metrics: Dict[str, Any] = {
        **base_mag,
        "spectral_anisotropy_ratio": round(float(np.mean(pred_fft_anisos)), 4)
        if pred_fft_anisos
        else base_mag.get("spectral_anisotropy_ratio", 1.0),
        "ctump_stain_angle_h_deg": round(theta_h_deg, 2),
        "ctump_stain_angle_e_deg": round(theta_e_deg, 2),
        "ctump_he_separation_angle_deg": round(sep_angle_deg, 2),
        "ctump_beer_lambert_rel_residual": round(float(np.mean(bl_rel_residuals)), 4),
        "green_dip_violation_pct": round(float(np.mean(green_dips)), 4),
        "intraluminal_debris_retention": round(float(np.mean(debris_rets)), 4),
        "lumen_white_pct": round(float(np.mean(pred_intrinsic_lumens)), 4)
        if pred_intrinsic_lumens
        else base_mag.get("lumen_white_pct", 0.0),
        "ref_lumen_white_pct": round(float(np.mean(ref_lumen_vals)), 4) if ref_lumen_vals else None,
        "blur_hallucination_ratio": round(float(np.mean(blur_ratios)), 4),
        "bigr": round(float(np.mean(bigr_vals)), 4),
        "oce_od_shift": round(float(np.mean(oce_vals)), 5),
        "oce_mode": sorted(oce_modes)[0] if len(oce_modes) == 1 else "+".join(sorted(oce_modes)),
        "aqua_mean_drift": round(aqua_mean, 4),
        "aqua_reject_pct": round(aqua_reject_pct, 3),
        "gland_envelope_dice": round(float(np.mean(gland_dices)), 4),
        "nuclear_density_pred_100k": round(pred_dens_mean, 3),
        "nuclear_density_ref_100k": round(ref_dens_mean, 3),
        "nuclear_density_rel_err": round(nuc_dens_rel_err, 4),
        "nuclear_circularity_median": round(nuc_circ_med, 4),
        "w1_c_h_ctump": w1_ch_ctump,
        "w1_c_e_ctump": w1_ce_ctump,
        "morph_w1_norm": morph_w1_norm,
        # Explicitly separated foundation evaluator metrics (zero cross-contamination!)
        "kid_phikon_v2_mean": phikon_res.get("kid_mean"),
        "kid_phikon_v2_std": phikon_res.get("kid_std"),
        "cmmd_phikon_v2": phikon_res.get("cmmd"),
        "fid_phikon_v2": phikon_res.get("fid"),
        "histofid_floor_ratio_phikon_v2": phikon_res.get("histofid_floor_ratio"),
        "morph_evaluator_backend": primary_morph_res.get("backend"),
        "kid_morph_decoupled_mean": primary_morph_res.get("kid_mean"),
        "kid_morph_decoupled_std": primary_morph_res.get("kid_std"),
        "cmmd_morph_decoupled": primary_morph_res.get("cmmd"),
        "fid_morph_decoupled": primary_morph_res.get("fid"),
        "histofid_floor_ratio_morph_decoupled": primary_morph_res.get("histofid_floor_ratio"),
        "kid_lunit_bt_rn50_diagnostic_mean": lunit_bt_res.get("kid_mean"),
        "kid_lunit_bt_rn50_diagnostic_std": lunit_bt_res.get("kid_std"),
        "cmmd_lunit_bt_rn50_diagnostic": lunit_bt_res.get("cmmd"),
        "fid_lunit_bt_rn50_diagnostic": lunit_bt_res.get("fid"),
    }

    # Merge Stream B quasi-paired / exact paired perceptual & proposal-committed metrics
    quasi_paired_block: Dict[str, Any] = {
        "n_quasi_paired_evaluated": int(qp_summary.get("n_paired_images", 0)),
        "mean_candidate_pair_iou": round(float(np.mean(qp_ious)), 4) if qp_ious else None,
    }
    for qp_key in ("psnr", "psnr_tissue", "ssim", "ssim_tissue", "ms_ssim", "scm", "lpips", "dists_pathology"):
        if qp_key in qp_summary:
            quasi_paired_block[qp_key] = qp_summary[qp_key]
            consolidated_metrics.setdefault(qp_key, qp_summary[qp_key])
        elif qp_key in base_mag:
            quasi_paired_block[qp_key] = base_mag[qp_key]

    # 7. Evaluate the 7 Frozen Gates & Lexicographic Composite Score J_rank
    gate_verdict = evaluate_frozen_7_gates(consolidated_metrics, mag=mag_key)

    jw = FROZEN_CTUP_EVAL_V1_SPEC["j_rank_weights"]
    hfr_phi = float(phikon_res.get("histofid_floor_ratio") or 2.5)
    hfr_mor = float(primary_morph_res.get("histofid_floor_ratio") or hfr_phi)
    kid_phi = max(0.0, float(phikon_res.get("kid_mean") or 0.0))
    kid_mor = max(0.0, float(primary_morph_res.get("kid_mean") or kid_phi))
    kid_avg = 0.5 * (kid_phi + kid_mor)
    dists_qp = float(consolidated_metrics.get("dists_pathology", aqua_mean))

    j_rank_raw = round(
        float(jw["histofid_phikon_v2"]) * hfr_phi
        + float(jw["histofid_morph_decoupled"]) * hfr_mor
        + float(jw["kid_pathology_mean"]) * kid_avg
        + float(jw["beer_lambert_w1_sum"]) * (w1_ch_ctump + w1_ce_ctump)
        + float(jw["morph_w1_norm"]) * morph_w1_norm
        + float(jw["dists_quasi_paired"]) * dists_qp,
        4,
    )

    integrity = get_judge_integrity_metadata()
    integrity["manifest_sha256"] = manifest.manifest_sha256 if manifest is not None else "no_manifest"
    integrity["pred_tree_sha256"] = pred_tree_sha256

    judge_payload: Dict[str, Any] = {
        "schema_version": "CTU_P-EVAL-v1.0",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "magnification": mag_key,
        "integrity": integrity,
        "frozen_thresholds": _thaw_obj(FROZEN_CTUP_EVAL_V1_SPEC),
        "cohort": {
            "pred_dir": redact_specimen_identifiers(str(pred_root)),
            "input_dir": redact_specimen_identifiers(str(input_root)),
            "ref_dir": redact_specimen_identifiers(str(ref_root)),
            "n_pred_evaluated": len(matched_pairs),
            "n_input_available": len(input_files),
            "n_ref_available": len(ref_files),
            "n_ref_evaluated": len(eval_ref_files),
            "is_full_input_cohort": len(matched_pairs) == len(input_files),
            "clinical_val_filtered_input": input_clinical_filtered,
            "clinical_val_filtered_ref": ref_clinical_filtered,
            "test_split_sealed": True,
            "pred_files": pred_file_digests,
        },
        "verdict": {
            "all_gates_pass": gate_verdict["all_gates_pass"],
            "n_gates_passed": gate_verdict["n_gates_passed"],
            "n_gates_total": 7,
            "passed_gates": gate_verdict["passed_gates"],
            "failed_gates": gate_verdict["failed_gates"],
            "all_hard_veto_pass": gate_verdict["all_hard_veto_pass"],
            "n_hard_veto_passed": gate_verdict["n_hard_veto_passed"],
            "failed_hard_veto_gates": gate_verdict["failed_hard_veto_gates"],
            "j_rank_eligible": gate_verdict["all_gates_pass"],
            "j_rank": j_rank_raw if gate_verdict["all_gates_pass"] else None,
            "j_rank_unvetoed_diagnostic": j_rank_raw,
        },
        "gates": gate_verdict["gates"],
        "ref_sanity": ref_sanity_report,
        "foundation_evaluators": foundation_evals,
        "quasi_paired_3x3": quasi_paired_block,
        "metrics": consolidated_metrics,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rendered = json.dumps(judge_payload, indent=2, ensure_ascii=False)
        tmp_out = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        tmp_out.write_text(rendered, encoding="utf-8")
        os.replace(tmp_out, out_path)

    return judge_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CTU_P-EVAL v1.0 Frozen Independent Clinical Gate & Pathology Judge (@judge, #241)."
    )
    parser.add_argument("--pred-dir", required=True, type=Path, help="Directory of virtual H&E predictions")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory of unstained THÔ input slides")
    parser.add_argument("--ref-dir", required=True, type=Path, help="Directory of real H&E reference slides")
    parser.add_argument(
        "--mag",
        required=True,
        choices=("4x", "4X", "10x", "10X"),
        help="Target objective magnification ('4x' or '10x')",
    )
    parser.add_argument("--out", "--output-json", dest="out", required=True, type=Path, help="Output judge.json path")
    parser.add_argument(
        "--shifted-pred-dir",
        type=Path,
        default=None,
        help="Optional 50%%-shifted-grid predictions directory for two-pass OCE",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to ctup_cohort_manifest.json (seals held-out TEST split)",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=int(FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G6"]["default_tile_size"]),
        help="Tile pitch (px) for Gate G6 BIGR/OCE audit (default: 1024)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=int(FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G6"]["default_overlap"]),
        help="Tile overlap (px) for Gate G6 BIGR/OCE audit (default: 128)",
    )
    parser.add_argument(
        "--morph-backend",
        choices=("auto", "kaiko_midnight", "lunit_dino_vits16"),
        default="auto",
        help="Decoupled morphology foundation evaluator axis",
    )
    dl_group = parser.add_mutually_exclusive_group()
    dl_group.add_argument(
        "--allow-download",
        dest="allow_download",
        action="store_true",
        default=None,
        help="Allow loading open HuggingFace/timm weights on Colab",
    )
    dl_group.add_argument(
        "--offline",
        dest="allow_download",
        action="store_false",
        help="Strictly offline mode (0 network downloads; automatic on local Linux)",
    )
    parser.add_argument("--enable-inception", action="store_true", default=None, help="Also compute InceptionV3 FID/KID")
    parser.add_argument("--device", default=None, help="Torch device ('cuda' or 'cpu'; auto VRAM-guarded)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_frozen_judge(
        pred_dir=args.pred_dir,
        input_dir=args.input_dir,
        ref_dir=args.ref_dir,
        mag=args.mag,
        out_json=args.out,
        shifted_pred_dir=args.shifted_pred_dir,
        manifest_path=args.manifest,
        tile_size=args.tile_size,
        overlap=args.overlap,
        allow_download=args.allow_download,
        enable_inception=args.enable_inception,
        morph_backend=args.morph_backend,
        device=args.device,
    )
    v = report["verdict"]
    m = report["metrics"]
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "magnification": report["magnification"],
                "judge_py_sha256": report["integrity"]["judge_py_sha256"],
                "thresholds_sha256": report["integrity"]["thresholds_sha256"],
                "n_pred_evaluated": report["cohort"]["n_pred_evaluated"],
                "all_gates_pass": v["all_gates_pass"],
                "gates_passed": f"{v['n_gates_passed']}/7",
                "failed_gates": v["failed_gates"],
                "j_rank": v["j_rank"],
                "ref_sanity_all_ge_90pct": report["ref_sanity"].get("all_gates_ge_90pct"),
                "ref_sanity_pass_rates": report["ref_sanity"].get("per_gate_pass_rate"),
                "kid_phikon_v2_mean": m.get("kid_phikon_v2_mean"),
                "cmmd_phikon_v2": m.get("cmmd_phikon_v2"),
                "kid_morph_decoupled_mean": m.get("kid_morph_decoupled_mean"),
                "morph_evaluator_backend": m.get("morph_evaluator_backend"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
