"""Track A Standalone Trainer & CLI for `OverlapStochasticBridgeNet`.

Supports:
1. Full High-GPU Colab training (`AMP bf16` backbone + strict `FP32` Beer-Lambert OD, Unbalanced
   Sinkhorn OT, Shortcut self-consistency, `3x3` overlap warping, and `L_mvo` losses).
2. Zero-leakage CTUMP patient-split enforcement (`ctup_cohort_manifest.json`) & flexible
   `3x3` physical overlap manifest ingestion (JSON / JSONL / CSV with strict path containment).
3. Atomic `weights_only=True` safe checkpoints (`safe_state_dict`, `ema_safe_state_dict`),
   JSON metrics logs (`train_metrics.jsonl`, `val_summary.json`), and PIL visual validation panels.
4. Fast local CPU smoke-test mode (`--smoke-test`: 2 steps on tiny synthetic crops in `<3s`).

Example Colab CLI:
    python3 -m track_a_bridge.trainer \\
        --data-root /content/local_data/10X \\
        --overlap-manifest /content/manifests/overlap_edges_train.json \\
        --out-dir /content/runs/track_a_bridge_10x \\
        --iters 10000 --batch-size 8 --save-every 500
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow loading high-resolution stitched microscopy frames safely when needed
Image.MAX_IMAGE_PIXELS = None

# Support both `python3 -m track_a_bridge.trainer` and direct script execution
if __package__ in (None, ""):
    _PKG_PARENT = str(Path(__file__).resolve().parents[1])
    if _PKG_PARENT not in sys.path:
        sys.path.insert(0, _PKG_PARENT)
    from track_a_bridge.losses import (  # type: ignore
        TrackABridgeLossSuite,
        build_ot_aligned_od_target,
        compute_ambiguity_diversity_loss,
        compute_gi_cytology_safety_loss,
        compute_glass_and_stray_light_loss,
        compute_heme_exclusion_loss,
        compute_multiview_overlap_loss,
        compute_sb_lowpass_kinetic_loss,
        compute_shortcut_self_consistency_loss,
        extract_od_structure_descriptor,
        warp_perspective_3x3_torch,
    )
    from track_a_bridge.models import (  # type: ignore
        CTUMP_SLIDE_I0,
        STRAY_LIGHT_OD_CEILING,
        ExponentialMovingAverage,
        OverlapStochasticBridgeNet,
        _gaussian_blur_2d,
        apply_nuclear_cytoplasmic_steric_exclusion,
        compute_2d_hessian_eigenvalues,
        compute_adaptive_tissue_glass_masks,
        deconvolve_ctump_od,
        extract_physical_gland_conditioning,
        normalize_mag,
    )
else:
    from .losses import (
        TrackABridgeLossSuite,
        build_ot_aligned_od_target,
        compute_ambiguity_diversity_loss,
        compute_gi_cytology_safety_loss,
        compute_glass_and_stray_light_loss,
        compute_heme_exclusion_loss,
        compute_multiview_overlap_loss,
        compute_sb_lowpass_kinetic_loss,
        compute_shortcut_self_consistency_loss,
        extract_od_structure_descriptor,
        warp_perspective_3x3_torch,
    )
    from .models import (
        CTUMP_SLIDE_I0,
        STRAY_LIGHT_OD_CEILING,
        ExponentialMovingAverage,
        OverlapStochasticBridgeNet,
        _gaussian_blur_2d,
        apply_nuclear_cytoplasmic_steric_exclusion,
        compute_2d_hessian_eigenvalues,
        compute_adaptive_tissue_glass_masks,
        deconvolve_ctump_od,
        extract_physical_gland_conditioning,
        normalize_mag,
    )

try:
    from trust_histology.common.foundation_r3gan import (  # type: ignore
        OrthogonalPathologyProjectedDiscriminator,
        PatchSampleMLP,
        R3GANFoundationLossEngine,
        compute_multilayer_patchnce,
        estimate_batch_native_i0,
        layer_selective_wiseft_blend,
    )
    _HAS_COMMON_R3GAN = True
except ImportError:
    OrthogonalPathologyProjectedDiscriminator = None  # type: ignore
    PatchSampleMLP = None  # type: ignore
    R3GANFoundationLossEngine = None  # type: ignore
    compute_multilayer_patchnce = None  # type: ignore
    estimate_batch_native_i0 = None  # type: ignore
    layer_selective_wiseft_blend = None  # type: ignore
    _HAS_COMMON_R3GAN = False

VALID_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
_SECONDARY_COPY_RE = re.compile(r"\(\d+\)\.(?:tif|tiff|jpg|jpeg|png|bmp)$", re.IGNORECASE)
_HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
_SPECIMEN_YCT_RE = re.compile(r"(?:^|[^0-9])(\d{3,5})[\-_]?yct", re.IGNORECASE)

TRACK_A_WISEFT_DEFAULT_ALPHAS: Dict[str, float] = {
    "e_img.": 0.15,
    "in_stem.": 0.30,
    "enc_": 0.30,
    "down_": 0.30,
    "cond_": 0.30,
    "z_inj_": 0.30,
    "mid_": 0.30,
    "up_": 0.65,
    "fuse_": 0.65,
    "dec_": 0.65,
    "vel_": 0.65,
    "uncertainty_head.": 0.00,
    "bl_head.": 0.25,
}

__all__ = [
    "TRACK_A_WISEFT_DEFAULT_ALPHAS",
    "TrackATrainConfig",
    "TrackATrainer",
    "SyntheticHistologySmokeDataset",
    "TrackABridgeDataset",
    "contained_path",
    "load_cohort_split_hashes",
    "load_overlap_manifest",
    "load_track_a_yaml_config",
    "build_safe_checkpoint",
    "load_safe_weights",
    "blend_wise_ft_track_a",
    "build_arg_parser",
    "parse_args",
    "run_training",
    "run_smoke_test",
    "main",
]


@dataclass
class TrackATrainConfig:
    """Pure-primitive configuration for Track A Stochastic Bridge training (Wave-5 v2 & legacy v1)."""

    config: str = ""
    data_root: str = ""
    cohort_manifest: str = ""
    overlap_manifest: str = ""
    out_dir: str = "./track_a_runs"
    mag: str = "10X"
    arch_version: str = "v2"
    use_wave5_r3gan: bool = True
    use_heuristic_ot_target: bool = False
    iters: int = 3500
    batch_size: int = 16
    grad_accum: int = 1
    patch_size: int = 256
    base_ch: int = 48
    latent_ch: int = 4
    nfe: int = 2
    num_posterior_samples: int = 4
    mvo_train_samples: int = 2
    mvo_every: int = 2
    bridge_sigma: float = 0.06
    ot_eps: float = 0.04
    ot_tau: float = 0.30
    # Wave-5 Adversarial Foundation-Projected Stochastic Bridge hyperparameters
    disc_backbone: str = "kaiko_vitb8"
    disc_include_haar_hf: bool = True
    disc_include_patch_s1: bool = True
    disc_dual_scale: bool = True
    disc_shift_jitter: int = 7
    disc_proj_ch: int = 128
    disc_mock_backbone: bool = False
    lr_d: float = 7.5e-5
    r3_reg_every: int = 8
    r3_burn_in: int = 500
    r3_ramp: int = 2500
    gamma_pix_min: float = 0.25
    gamma_pix_max: float = 0.90
    gamma_feat_min: float = 0.15
    gamma_feat_max: float = 0.45
    d_burnin_iters: int = 150
    adv_ramp_iters: int = 150
    e_img_decay_after: int = 2500
    e_img_lr_mult: float = 0.20
    lr_decay_start: float = 0.35
    min_lr_ratio: float = 0.20
    w_gan: float = 1.00
    w_nce: float = 1.00
    w_idt: float = 1.00
    w_idt_od: float = 0.25
    w_swd_kaiko: float = 0.80
    w_sb_lp: float = 0.40
    w_div: float = 0.60
    w_gi: float = 0.15
    w_wri: float = 0.25
    nce_num_patches: int = 256
    nce_tissue_frac: float = 0.75
    nce_tau: float = 0.07
    # Shared / Legacy Wave-4 weights
    w_vel: float = 0.00
    w_shortcut: float = 0.50
    w_od_dist: float = 0.00
    w_morph: float = 0.25
    w_heme: float = 1.50
    w_macro: float = 0.40
    w_glass_stray: float = 2.00
    w_mvo: float = 0.85
    mvo_cal_weight: float = 0.40
    mvo_mc_cal_weight: float = 0.65
    mvo_mc_floor_weight: float = 0.40
    mvo_base_dom_weight: float = 0.50
    heme_aug_prob: float = 0.25
    lr: float = 1.5e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    save_every: int = 400
    val_every: int = 200
    log_every: int = 25
    amp_dtype: str = "auto"  # "auto" | "bf16" | "fp32"
    use_checkpoint: bool = False
    num_workers: int = 0
    precache_ram: bool = True
    seed: int = 2026
    device: str = "auto"
    resume: str = ""
    init_from: str = ""
    freeze_uncertainty_head: bool = False
    wiseft_blend: str = ""  # Optional "parent.pt,child.pt,out.pt" CLI utility
    smoke_test: bool = False


def _fallback_parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "None", "~", ""):
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [] if not inner else [_fallback_parse_yaml_scalar(tok) for tok in inner.split(",")]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_track_a_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load `configs/track_a_stochastic_bridge.yaml` safely and map nested keys to `TrackATrainConfig`."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Track A YAML config not found: {p}")
    text = p.read_text(encoding="utf-8")
    raw: Dict[str, Any]
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        raw = dict(loaded) if isinstance(loaded, dict) else {}
    except ImportError:
        raw = {}
        stack: List[Tuple[int, Dict[str, Any]]] = [(-1, raw)]
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip() or ":" not in line:
                continue
            indent = len(line) - len(line.lstrip(" "))
            key, _, rest = line.strip().partition(":")
            while len(stack) > 1 and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            if rest.strip() == "":
                child: Dict[str, Any] = {}
                parent[key.strip()] = child
                stack.append((indent, child))
            else:
                parent[key.strip()] = _fallback_parse_yaml_scalar(rest)

    return _yaml_dict_to_config_overrides(raw)


def _yaml_dict_to_config_overrides(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested Track A YAML config dict into `TrackATrainConfig` field overrides."""
    out: Dict[str, Any] = {}
    if "seed" in raw and raw["seed"] is not None:
        out["seed"] = int(raw["seed"])

    data_sec = raw.get("data", {}) if isinstance(raw.get("data"), dict) else {}
    if "crop_size" in data_sec:
        out["patch_size"] = int(data_sec["crop_size"])
    if "magnifications" in data_sec and isinstance(data_sec["magnifications"], (list, tuple)) and data_sec["magnifications"]:
        out["mag"] = normalize_mag(str(data_sec["magnifications"][0]))
    if "mag" in data_sec:
        out["mag"] = normalize_mag(str(data_sec["mag"]))

    model_sec = raw.get("model", {}) if isinstance(raw.get("model"), dict) else {}
    if "arch_version" in model_sec and model_sec["arch_version"] is not None:
        out["arch_version"] = str(model_sec["arch_version"]).strip().lower()
    if "base_channels" in model_sec:
        out["base_ch"] = int(model_sec["base_channels"])
    if "base_ch" in model_sec:
        out["base_ch"] = int(model_sec["base_ch"])
    if "latent_channels" in model_sec:
        out["latent_ch"] = int(model_sec["latent_channels"])
    if "latent_ch" in model_sec:
        out["latent_ch"] = int(model_sec["latent_ch"])
    if "inference_nfe" in model_sec:
        out["nfe"] = int(model_sec["inference_nfe"])
    if "posterior_samples_k" in model_sec:
        out["num_posterior_samples"] = int(model_sec["posterior_samples_k"])
    if "bridge_sigma" in model_sec:
        out["bridge_sigma"] = float(model_sec["bridge_sigma"])

    disc_sec = raw.get("discriminator", {}) if isinstance(raw.get("discriminator"), dict) else {}
    if "backbone" in disc_sec and disc_sec["backbone"] is not None:
        out["disc_backbone"] = str(disc_sec["backbone"]).strip()
    if "include_haar_hf" in disc_sec and disc_sec["include_haar_hf"] is not None:
        out["disc_include_haar_hf"] = bool(disc_sec["include_haar_hf"])
    if "include_patch_s1" in disc_sec and disc_sec["include_patch_s1"] is not None:
        out["disc_include_patch_s1"] = bool(disc_sec["include_patch_s1"])
    if "dual_scale" in disc_sec and disc_sec["dual_scale"] is not None:
        out["disc_dual_scale"] = bool(disc_sec["dual_scale"])
    if "shift_jitter" in disc_sec and disc_sec["shift_jitter"] is not None:
        out["disc_shift_jitter"] = int(disc_sec["shift_jitter"])
    if "proj_ch" in disc_sec and disc_sec["proj_ch"] is not None:
        out["disc_proj_ch"] = int(disc_sec["proj_ch"])
    if "mock_backbone" in disc_sec and disc_sec["mock_backbone"] is not None:
        out["disc_mock_backbone"] = bool(disc_sec["mock_backbone"])
    for dk, cfg_k, cast in (
        ("lr_d", "lr_d", float),
        ("reg_every", "r3_reg_every", int),
        ("r3_burn_in", "r3_burn_in", int),
        ("r3_ramp", "r3_ramp", int),
        ("gamma_pix_min", "gamma_pix_min", float),
        ("gamma_pix_max", "gamma_pix_max", float),
        ("gamma_feat_min", "gamma_feat_min", float),
        ("gamma_feat_max", "gamma_feat_max", float),
    ):
        if dk in disc_sec and disc_sec[dk] is not None:
            out[cfg_k] = cast(disc_sec[dk])

    loss_sec = raw.get("loss", {}) if isinstance(raw.get("loss"), dict) else {}
    if "use_wave5_r3gan" in loss_sec and loss_sec["use_wave5_r3gan"] is not None:
        out["use_wave5_r3gan"] = bool(loss_sec["use_wave5_r3gan"])
    if "use_heuristic_ot_target" in loss_sec and loss_sec["use_heuristic_ot_target"] is not None:
        out["use_heuristic_ot_target"] = bool(loss_sec["use_heuristic_ot_target"])
    if "nce_num_patches" in loss_sec and loss_sec["nce_num_patches"] is not None:
        out["nce_num_patches"] = int(loss_sec["nce_num_patches"])
    loss_key_map = {
        "uot_sinkhorn_eps": "ot_eps",
        "uot_sinkhorn_tau": "ot_tau",
        "w_gan": "w_gan",
        "w_nce": "w_nce",
        "w_idt": "w_idt",
        "w_idt_od": "w_idt_od",
        "w_swd_kaiko": "w_swd_kaiko",
        "w_sb_lp": "w_sb_lp",
        "w_div": "w_div",
        "w_gi": "w_gi",
        "w_wri": "w_wri",
        "nce_tissue_frac": "nce_tissue_frac",
        "nce_tau": "nce_tau",
        "w_vel": "w_vel",
        "lambda_cfm": "w_vel",
        "w_shortcut": "w_shortcut",
        "lambda_shortcut": "w_shortcut",
        "w_od_dist": "w_od_dist",
        "w_morph": "w_morph",
        "w_heme": "w_heme",
        "w_macro": "w_macro",
        "w_glass_stray": "w_glass_stray",
        "lambda_clean_glass_od": "w_glass_stray",
        "w_mvo": "w_mvo",
        "lambda_overlap_equivariance": "w_mvo",
        "mvo_cal_weight": "mvo_cal_weight",
        "lambda_variance_calibration": "mvo_cal_weight",
        "mvo_mc_cal_weight": "mvo_mc_cal_weight",
        "mvo_mc_floor_weight": "mvo_mc_floor_weight",
        "mvo_base_dom_weight": "mvo_base_dom_weight",
        "heme_aug_prob": "heme_aug_prob",
    }
    # Apply legacy `lambda_*` keys first, then explicit Wave-4/5 `w_*` / `mvo_*` keys so explicit keys win
    for src_k in (
        "lambda_cfm",
        "lambda_shortcut",
        "lambda_clean_glass_od",
        "lambda_overlap_equivariance",
        "lambda_variance_calibration",
        "uot_sinkhorn_eps",
        "uot_sinkhorn_tau",
        "w_gan",
        "w_nce",
        "w_idt",
        "w_idt_od",
        "w_swd_kaiko",
        "w_sb_lp",
        "w_div",
        "w_gi",
        "w_wri",
        "nce_tissue_frac",
        "nce_tau",
        "w_vel",
        "w_shortcut",
        "w_od_dist",
        "w_morph",
        "w_heme",
        "w_macro",
        "w_glass_stray",
        "w_mvo",
        "mvo_cal_weight",
        "mvo_mc_cal_weight",
        "mvo_mc_floor_weight",
        "mvo_base_dom_weight",
        "heme_aug_prob",
    ):
        if src_k in loss_sec and loss_sec[src_k] is not None:
            out[loss_key_map[src_k]] = float(loss_sec[src_k])

    train_sec = raw.get("training", {}) if isinstance(raw.get("training"), dict) else {}
    if "max_steps" in train_sec:
        out["iters"] = int(train_sec["max_steps"])
    if "iters" in train_sec:
        out["iters"] = int(train_sec["iters"])
    if "d_burnin_iters" in train_sec:
        out["d_burnin_iters"] = int(train_sec["d_burnin_iters"])
    if "adv_ramp_iters" in train_sec:
        out["adv_ramp_iters"] = int(train_sec["adv_ramp_iters"])
    if "e_img_decay_after" in train_sec:
        out["e_img_decay_after"] = int(train_sec["e_img_decay_after"])
    if "e_img_lr_mult" in train_sec:
        out["e_img_lr_mult"] = float(train_sec["e_img_lr_mult"])
    if "lr_decay_start" in train_sec:
        out["lr_decay_start"] = float(train_sec["lr_decay_start"])
    if "min_lr_ratio" in train_sec:
        out["min_lr_ratio"] = float(train_sec["min_lr_ratio"])
    if "batch_size" in train_sec:
        out["batch_size"] = int(train_sec["batch_size"])
    if "grad_accum" in train_sec:
        out["grad_accum"] = int(train_sec["grad_accum"])
    if "lr" in train_sec:
        out["lr"] = float(train_sec["lr"])
    if "weight_decay" in train_sec:
        out["weight_decay"] = float(train_sec["weight_decay"])
    if "grad_clip" in train_sec:
        out["grad_clip"] = float(train_sec["grad_clip"])
    if "ema_decay" in train_sec:
        out["ema_decay"] = float(train_sec["ema_decay"])
    if "save_every" in train_sec:
        out["save_every"] = int(train_sec["save_every"])
    if "val_every" in train_sec:
        out["val_every"] = int(train_sec["val_every"])
    if "log_every" in train_sec:
        out["log_every"] = int(train_sec["log_every"])
    if "mvo_train_samples" in train_sec:
        out["mvo_train_samples"] = int(train_sec["mvo_train_samples"])
    if "mvo_every" in train_sec:
        out["mvo_every"] = int(train_sec["mvo_every"])
    if "amp_dtype" in train_sec and train_sec["amp_dtype"] is not None:
        amp_raw = str(train_sec["amp_dtype"]).strip().lower()
        out["amp_dtype"] = "bf16" if amp_raw in ("bf16", "bfloat16") else ("fp32" if amp_raw == "fp32" else "auto")
    return out


def contained_path(root: Union[str, Path], candidate: Union[str, Path]) -> Path:
    """Enforce workspace/root path containment (`AGENTS.md` §4.1), rejecting `..` escape."""
    raw_str = str(candidate)
    if ".." in Path(raw_str).parts:
        raise ValueError(f"Path traversal ('..') rejected by containment policy: {candidate}")
    root_real = os.path.realpath(str(root))
    cand_path = Path(raw_str)
    if not cand_path.is_absolute():
        cand_path = Path(root_real) / cand_path
    cand_real = os.path.realpath(str(cand_path))
    try:
        inside = os.path.commonpath([root_real, cand_real]) == root_real
    except ValueError:
        inside = False
    if not inside:
        raise ValueError(f"Path escapes allowed root ({root_real}): {candidate}")
    return Path(cand_real)


def _strip_accents_lower(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _anonymize_code(raw_code: str) -> str:
    return hashlib.sha256(str(raw_code).strip().encode("utf-8")).hexdigest()[:12]


def _extract_patient_hash(path: Path) -> str:
    parts = list(path.parts)
    for p in parts:
        clean = p.strip().lower()
        if _HEX12_RE.match(clean):
            return clean
    joined = "/".join(parts)
    m = _SPECIMEN_YCT_RE.search(joined)
    if m:
        return _anonymize_code(m.group(1))
    return ""


def _classify_domain(path: Path, root: Optional[Path] = None) -> Optional[str]:
    if root is not None:
        try:
            rel_parts = path.resolve().relative_to(root.resolve()).parts
        except ValueError:
            rel_parts = path.parts
    else:
        rel_parts = path.parts

    dir_parts = [_strip_accents_lower(p) for p in reversed(rel_parts[:-1])]
    exact_tho = {"a", "traina", "vala", "testa", "tho", "unstained", "input", "raw", "chua_nhuom"}
    exact_he = {"b", "trainb", "valb", "testb", "he", "gt", "nhuom", "stained", "da_nhuom"}
    for part in dir_parts:
        if part in exact_tho:
            return "tho"
        if part in exact_he:
            return "he"
    for part in dir_parts:
        has_tho = any(t in part for t in ("tho", "unstained", "chua_nhuom", "traina"))
        has_he = any(t in part for t in ("nhuom", "h&e", "stained", "trainb")) or bool(
            re.search(r"(?:^|[_\-\s])(he|gt)(?:$|[_\-\s])", part)
        )
        if has_tho and not has_he:
            return "tho"
        if has_he and not has_tho:
            return "he"
    stem = _strip_accents_lower(path.stem)
    if any(t in stem for t in ("tho", "unstained")):
        return "tho"
    if any(t in stem for t in ("nhuom", "stained", "_he", "he_")):
        return "he"
    for part in dir_parts:
        if "yct" in part:
            return "he"
    return None


def load_cohort_split_hashes(manifest_path: Union[str, Path]) -> Dict[str, Set[str]]:
    """Load zero-leakage patient hash splits (`train`, `val`, `test`) from cohort manifest."""
    empty: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    if not manifest_path:
        return empty
    p = Path(manifest_path)
    if not p.is_file():
        return empty
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    splits = data.get("splits", {})
    out = {
        "train": {str(h).strip().lower() for h in splits.get("train", [])},
        "val": {str(h).strip().lower() for h in splits.get("val", [])},
        "test": {str(h).strip().lower() for h in splits.get("test", [])},
    }
    # Also support per-patient record lists using `folder_code_sha256_12` or `patient_hash`
    for item in data.get("patients", []):
        if not isinstance(item, dict):
            continue
        sp = str(item.get("split", "")).strip().lower()
        h = str(
            item.get("folder_code_sha256_12")
            or item.get("patient_hash")
            or item.get("sha256_12")
            or ""
        ).strip().lower()
        if sp in out and h:
            out[sp].add(h)
    return out


def _estimate_homography_3x3_orb_ransac(
    img_a_u8: np.ndarray,
    img_b_u8: np.ndarray,
    max_side: int = 960,
    min_inliers: int = 12,
) -> Optional[np.ndarray]:
    """Estimate exact full `3x3` projective homography `H_a_to_b` via ORB+RANSAC (scaled to 1:1 px)."""
    ha, wa = img_a_u8.shape[:2]
    hb, wb = img_b_u8.shape[:2]
    sa = min(1.0, float(max_side) / float(max(ha, wa, 1)))
    sb = min(1.0, float(max_side) / float(max(hb, wb, 1)))

    ga = cv2.cvtColor(img_a_u8, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(img_b_u8, cv2.COLOR_RGB2GRAY)
    if sa < 1.0:
        ga = cv2.resize(ga, (max(16, int(round(wa * sa))), max(16, int(round(ha * sa)))), interpolation=cv2.INTER_AREA)
    if sb < 1.0:
        gb = cv2.resize(gb, (max(16, int(round(wb * sb))), max(16, int(round(hb * sb)))), interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(nfeatures=1500)
    kp_a, des_a = orb.detectAndCompute(ga, None)
    kp_b, des_b = orb.detectAndCompute(gb, None)
    if des_a is None or des_b is None or len(kp_a) < min_inliers or len(kp_b) < min_inliers:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = matcher.knnMatch(des_a, des_b, k=2)
    good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < min_inliers:
        return None

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H_small, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 4.0)
    if H_small is None or mask is None or int(mask.sum()) < min_inliers:
        return None

    # Rescale homography from downsampled space back to exact 1:1 sensor coordinates:
    # p_b_full = S_b^{-1} @ H_small @ S_a @ p_a_full
    S_a = np.array([[sa, 0.0, 0.0], [0.0, sa, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    S_b_inv = np.array([[1.0 / sb, 0.0, 0.0], [0.0, 1.0 / sb, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_full = S_b_inv @ H_small.astype(np.float64) @ S_a
    if not np.all(np.isfinite(H_full)) or abs(float(np.linalg.det(H_full))) < 1e-8:
        return None
    if abs(float(H_full[2, 2])) > 1e-8:
        H_full /= H_full[2, 2]
    return H_full.astype(np.float32)


def _parse_homography_3x3(raw: Any) -> Optional[np.ndarray]:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return None
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            parts = [float(tok) for tok in re.split(r"[\s,;]+", raw) if tok]
            raw = parts
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size != 9:
        return None
    mat = arr.reshape(3, 3)
    if not np.all(np.isfinite(mat)):
        return None
    if abs(float(np.linalg.det(mat))) < 1e-8:
        return None
    if abs(float(mat[2, 2])) > 1e-8:
        mat = mat / mat[2, 2]
    return mat.astype(np.float32)


def _parse_ctup_overlap_manifest_v1(
    payload: Dict[str, Any],
    tho_paths: Sequence[Path],
    mag: str,
    excluded_hashes: Set[str],
    allowed_split: str,
) -> List[Dict[str, Any]]:
    """Parse `ctup_overlap_manifest_v1.0` (`groups -> components -> frames + chain_edges`)."""
    mag_key = normalize_mag(mag)
    # Build fast lookup by (patient_hash, filename_lower) and (patient_hash, canonical_name_no_copy_suffix)
    by_pat_file: Dict[Tuple[str, str], Path] = {}
    by_pat_canon: Dict[Tuple[str, str], Path] = {}
    for p in tho_paths:
        ph = _extract_patient_hash(p)
        fname = p.name.lower()
        canon = re.sub(r"\s*\(\d+\)(?=\.[^.]+$)", "", fname)
        by_pat_file[(ph, fname)] = p
        by_pat_canon.setdefault((ph, canon), p)

    edges: List[Dict[str, Any]] = []
    for grp in payload.get("groups", []):
        if not isinstance(grp, dict):
            continue
        sp = str(grp.get("split", "")).strip().lower()
        if allowed_split and sp and sp != allowed_split.lower():
            continue
        g_mag = normalize_mag(str(grp.get("magnification", mag_key)))
        if g_mag != mag_key:
            continue
        stain = str(grp.get("stain", "")).strip().upper()
        if stain and stain != "THO":
            continue
        pat_h = str(grp.get("patient_hash") or grp.get("folder_code_sha256_12") or "").strip().lower()
        if pat_h and pat_h in excluded_hashes:
            continue

        for comp in grp.get("components", []):
            if not isinstance(comp, dict):
                continue
            sid_to_path: Dict[str, Path] = {}
            for fr in comp.get("frames", []):
                if not isinstance(fr, dict):
                    continue
                sid = str(fr.get("source_id", ""))
                fname = str(fr.get("file", "")).strip().lower()
                if not sid or not fname:
                    continue
                canon = re.sub(r"\s*\(\d+\)(?=\.[^.]+$)", "", fname)
                resolved = by_pat_file.get((pat_h, fname)) or by_pat_canon.get((pat_h, canon))
                if resolved is not None and resolved.is_file():
                    sid_to_path[sid] = resolved

            for pair in comp.get("chain_edges", []):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    continue
                pa = sid_to_path.get(str(pair[0]))
                pb = sid_to_path.get(str(pair[1]))
                if pa is not None and pb is not None:
                    edges.append(
                        {
                            "view_a": str(pa),
                            "view_b": str(pb),
                            "H_a_to_b": None,  # Estimated on demand via 3x3 ORB+RANSAC & cached
                            "patient_hash": pat_h,
                        }
                    )
    return edges


def load_overlap_manifest(
    manifest_path: Union[str, Path],
    data_root: Optional[Union[str, Path]] = None,
    excluded_hashes: Optional[Set[str]] = None,
    allowed_split: str = "train",
    mag: str = "10X",
    tho_paths: Optional[Sequence[Path]] = None,
) -> List[Dict[str, Any]]:
    """Load physical multi-view overlap pairs `(view_a, view_b, H_a_to_b)` from JSON/JSONL/CSV.

    Supports both:
    - Direct edge manifests (`[{"view_a", "view_b", "H_a_to_b"}]` in JSON/JSONL/CSV), AND
    - `ctup_overlap_manifest_v1.0` (`groups -> components -> frames + chain_edges`).

    Enforces strict `3x3` homographies, strict path containment (rejecting `..`), and zero leakage.
    """
    if not manifest_path:
        return []
    mp = Path(manifest_path)
    if not mp.is_file():
        return []

    excl = {h.lower() for h in (excluded_hashes or set())}
    raw_records: List[Dict[str, Any]] = []
    suffix = mp.suffix.lower()
    if suffix == ".jsonl":
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    raw_records.append(json.loads(s))
    elif suffix == ".csv":
        with mp.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_records.append(dict(row))
    else:
        with mp.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "groups" in payload and isinstance(payload["groups"], list):
            paths_pool = list(tho_paths) if tho_paths is not None else (
                _discover_unpaired_slides(data_root, mag=mag, excluded_hashes=excl)[0] if data_root else []
            )
            return _parse_ctup_overlap_manifest_v1(
                payload, tho_paths=paths_pool, mag=mag, excluded_hashes=excl, allowed_split=allowed_split
            )
        if isinstance(payload, list):
            raw_records = payload
        elif isinstance(payload, dict):
            for key in ("edges", "pairs", "overlaps", "items"):
                if key in payload and isinstance(payload[key], list):
                    raw_records = payload[key]
                    break

    root_for_contain = Path(data_root).resolve() if data_root else mp.resolve().parent
    parsed: List[Dict[str, Any]] = []

    for rec in raw_records:
        if not isinstance(rec, dict):
            continue
        rec_split = str(rec.get("split", "")).strip().lower()
        if allowed_split and rec_split and rec_split != allowed_split.lower():
            continue

        pat_hash = str(rec.get("patient_hash") or rec.get("folder_code_sha256_12") or "").strip().lower()
        if pat_hash and pat_hash in excl:
            continue

        raw_a = rec.get("view_a") or rec.get("src_path") or rec.get("path_a") or rec.get("img_a")
        raw_b = rec.get("view_b") or rec.get("dst_path") or rec.get("path_b") or rec.get("img_b")
        if not raw_a or not raw_b:
            continue

        path_a = contained_path(root_for_contain, str(raw_a))
        path_b = contained_path(root_for_contain, str(raw_b))

        if path_a.suffix.lower() not in VALID_IMAGE_EXTS or path_b.suffix.lower() not in VALID_IMAGE_EXTS:
            continue

        inferred_a = _extract_patient_hash(path_a)
        inferred_b = _extract_patient_hash(path_b)
        if (inferred_a and inferred_a in excl) or (inferred_b and inferred_b in excl):
            continue

        h_raw = (
            rec.get("H_a_to_b")
            or rec.get("homography")
            or rec.get("H")
            or rec.get("H_src_to_dst")
            or rec.get("matrix_3x3")
        )
        if h_raw is None and all(f"h{i}{j}" in rec for i in range(3) for j in range(3)):
            h_raw = [[float(rec[f"h{i}{j}"]) for j in range(3)] for i in range(3)]
        h_mat = _parse_homography_3x3(h_raw)
        if h_mat is None:
            continue

        if path_a.is_file() and path_b.is_file():
            parsed.append(
                {
                    "view_a": str(path_a),
                    "view_b": str(path_b),
                    "H_a_to_b": h_mat,
                    "patient_hash": pat_hash or inferred_a or inferred_b,
                }
            )
    return parsed


_WORKER_FRAME_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_WORKER_CACHE_BYTES: int = 0
_WORKER_MAX_CACHE_BYTES: Optional[int] = None
_WORKER_CACHE_DIVISOR: int = 4

# Zero-copy POSIX anonymous shared-memory RAM cache populated BEFORE DataLoader fork
_SHARED_MMAP_BUF: Optional[mmap.mmap] = None
_SHARED_FRAME_INDEX: Dict[str, Tuple[int, int, int, int]] = {}
_SLIDE_WB_SCALE_CACHE: Dict[str, np.ndarray] = {}


def _get_he_slide_wb_scale(path_key: str, full_rgb_u8: np.ndarray) -> np.ndarray:
    """Estimate per-slide MKTV8 gray-glass -> `CTUMP_SLIDE_I0` white-balance gain from full FOV.

    A 256x256 interior tissue crop often lacks open glass pixels (`~[188, 188, 185]`), which
    otherwise inflates `C_E` by `+0.12..+0.20` spurious OD. Subsampling the full 4K frame (`::16`)
    recovers the exact slide background `I_0` in `<0.05 ms` and caches the 3-float scale.
    """
    cached = _SLIDE_WB_SCALE_CACHE.get(path_key)
    if cached is not None:
        return cached
    h, w = full_rgb_u8.shape[:2]
    step = 16 if (h >= 512 and w >= 512) else max(1, min(h, w) // 32)
    sub = full_rgb_u8[::step, ::step, :3].reshape(-1, 3).astype(np.float32)
    lum = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
    chroma = sub.max(axis=1) - sub.min(axis=1)
    i0_255 = np.array(CTUMP_SLIDE_I0, dtype=np.float32) * 255.0

    q88 = float(np.quantile(lum, 0.88))
    gl_sel = (lum >= max(135.0, q88)) & (chroma < 20.0)
    if int(gl_sel.sum()) >= 24:
        bg_rgb = np.median(sub[gl_sel], axis=0)
    else:
        q95 = float(np.quantile(lum, 0.95))
        hi_sel = (lum >= max(130.0, q95)) & (chroma < 28.0)
        if int(hi_sel.sum()) >= 12:
            bg_rgb = np.median(sub[hi_sel], axis=0)
        else:
            # Nominal MKTV8 10X brightfield glass reference (~190/255) when entire 4K FOV is covered
            bg_rgb = np.array([191.0, 190.0, 188.0], dtype=np.float32)

    scale = np.clip(i0_255 / np.clip(bg_rgb, 120.0, 250.0), 0.90, 1.60).astype(np.float32).reshape(1, 1, 3)
    if len(_SLIDE_WB_SCALE_CACHE) < 16384:
        _SLIDE_WB_SCALE_CACHE[path_key] = scale
    return scale


def _apply_he_slide_wb(path: Union[str, Path], full_rgb_u8: np.ndarray, crop_u8: np.ndarray) -> np.ndarray:
    scale = _get_he_slide_wb_scale(str(path), full_rgb_u8)
    if float(np.max(np.abs(scale - 1.0))) < 0.015:
        return crop_u8
    return np.clip(np.round(crop_u8.astype(np.float32) * scale), 0, 255).astype(np.uint8)


def _get_worker_max_cache_bytes() -> int:
    global _WORKER_MAX_CACHE_BYTES
    if _WORKER_MAX_CACHE_BYTES is None:
        try:
            import psutil

            avail = int(psutil.virtual_memory().available)
            div = max(1, int(_WORKER_CACHE_DIVISOR))
            # Budget up to 50% of available RAM split evenly across workers (<= 24 GiB/worker; 0 if < 12 GiB free)
            _WORKER_MAX_CACHE_BYTES = (
                min(24 * (1024 ** 3), int(avail * 0.50 / div)) if avail >= 12 * (1024 ** 3) else 0
            )
        except Exception:
            _WORKER_MAX_CACHE_BYTES = 0
    return _WORKER_MAX_CACHE_BYTES


def _decode_rgb_uint8_uncached(path: Union[str, Path]) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() in (".tif", ".tiff"):
        # Fast GIL-free C++ libtiff path (13x faster on MKTV8 2160-strip RowsPerStrip=1 TIFFs);
        # falls back cleanly to tifffile for 16-bit / float / planar / non-standard TIFFs.
        im_cv = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im_cv is not None and im_cv.dtype == np.uint8:
            if im_cv.ndim == 3 and im_cv.shape[2] == 3:
                return np.ascontiguousarray(cv2.cvtColor(im_cv, cv2.COLOR_BGR2RGB))
            if im_cv.ndim == 3 and im_cv.shape[2] == 4:
                return np.ascontiguousarray(cv2.cvtColor(im_cv, cv2.COLOR_BGRA2RGB))
            if im_cv.ndim == 2:
                return np.ascontiguousarray(np.repeat(im_cv[..., None], 3, axis=-1))
        arr = tifffile.imread(str(p))
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        arr = arr[..., :3]
        if arr.dtype == np.uint16:
            arr = np.clip(np.round(arr.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            scale = 255.0 if float(arr.max()) <= 1.5 else 1.0
            arr = np.clip(np.round(arr.astype(np.float32) * scale), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
    with Image.open(str(p)) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def _probe_image_hw(path: Path) -> Optional[Tuple[int, int]]:
    try:
        if path.suffix.lower() in (".tif", ".tiff"):
            with tifffile.TiffFile(str(path)) as tf:
                sh = tf.pages[0].shape
                if len(sh) == 2:
                    return int(sh[0]), int(sh[1])
                if len(sh) == 3:
                    if sh[0] in (3, 4) and sh[-1] not in (3, 4):
                        return int(sh[1]), int(sh[2])
                    return int(sh[0]), int(sh[1])
                return None
        with Image.open(str(path)) as im:
            w, h = im.size
            return int(h), int(w)
    except Exception:
        return None


def _precache_frames_shared_mmap(paths: Sequence[Path], max_ram_frac: float = 0.72) -> Dict[str, Any]:
    """Decode all unique train frames ONCE into a single anonymous `MAP_SHARED` `mmap` buffer.

    Populated in the parent process BEFORE `DataLoader` forks so every worker reads 100% of
    frames directly from shared uint8 RAM with zero disk I/O, zero TIFF decode overhead, and
    zero Copy-on-Write duplication across workers.
    """
    global _SHARED_MMAP_BUF, _SHARED_FRAME_INDEX
    if not paths or not hasattr(mmap, "MAP_SHARED") or sys.platform == "win32":
        return {"enabled": False, "reason": "unsupported_or_empty"}
    try:
        import psutil

        avail = int(psutil.virtual_memory().available)
    except Exception:
        return {"enabled": False, "reason": "no_psutil"}

    if avail < 24 * (1024 ** 3):
        return {"enabled": False, "reason": "low_ram", "avail_gib": round(avail / (1024 ** 3), 2)}

    unique_paths = sorted({p.resolve() for p in paths if p.is_file()})
    if not unique_paths:
        return {"enabled": False, "reason": "no_files"}

    # Quick header scan to compute exact byte offsets before allocating shared mmap
    t0 = time.perf_counter()
    n_threads = max(2, min(12, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        hw_list = list(pool.map(_probe_image_hw, unique_paths))

    budget = int(avail * max_ram_frac)
    entries: List[Tuple[Path, int, int, int]] = []
    offset = 0
    for p, hw in zip(unique_paths, hw_list):
        if hw is None or hw[0] <= 0 or hw[1] <= 0:
            continue
        nbytes = hw[0] * hw[1] * 3
        if offset + nbytes > budget:
            break
        entries.append((p, offset, hw[0], hw[1]))
        offset += nbytes

    if not entries or offset <= 0:
        return {"enabled": False, "reason": "exceeds_budget", "avail_gib": round(avail / (1024 ** 3), 2)}

    # Release any prior shared buffer cleanly before allocating a new one
    if _SHARED_MMAP_BUF is not None:
        try:
            _SHARED_MMAP_BUF.close()
        except Exception:
            pass
        _SHARED_MMAP_BUF = None
        _SHARED_FRAME_INDEX = {}

    buf = mmap.mmap(-1, offset, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    new_index: Dict[str, Tuple[int, int, int, int]] = {}
    failed = 0

    def _fill_slot(item: Tuple[Path, int, int, int]) -> Tuple[str, Optional[Tuple[int, int, int, int]]]:
        p_i, off_i, h_i, w_i = item
        try:
            arr = _decode_rgb_uint8_uncached(p_i)
            if arr.shape[0] != h_i or arr.shape[1] != w_i or arr.shape[2] != 3:
                return str(p_i), None
            view = np.frombuffer(buf, dtype=np.uint8, count=h_i * w_i * 3, offset=off_i).reshape(h_i, w_i, 3)
            np.copyto(view, arr)
            return str(p_i), (off_i, h_i, w_i, 3)
        except Exception:
            return str(p_i), None

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for key, meta in pool.map(_fill_slot, entries):
            if meta is not None:
                new_index[key] = meta
            else:
                failed += 1

    _SHARED_MMAP_BUF = buf
    _SHARED_FRAME_INDEX = new_index
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "enabled": True,
        "cached_frames": len(new_index),
        "total_frames": len(unique_paths),
        "failed": failed,
        "cached_gib": round(offset / (1024 ** 3), 2),
        "elapsed_s": elapsed,
    }


def _read_rgb_uint8(path: Union[str, Path]) -> np.ndarray:
    global _WORKER_CACHE_BYTES
    key = str(path)
    meta = _SHARED_FRAME_INDEX.get(key)
    if meta is not None and _SHARED_MMAP_BUF is not None:
        off, h, w, c = meta
        return np.frombuffer(_SHARED_MMAP_BUF, dtype=np.uint8, count=h * w * c, offset=off).reshape(h, w, c)
    # Also check resolved path key in case path string wasn't canonicalized
    if _SHARED_FRAME_INDEX and _SHARED_MMAP_BUF is not None:
        rkey = os.path.realpath(key)
        meta = _SHARED_FRAME_INDEX.get(rkey)
        if meta is not None:
            off, h, w, c = meta
            return np.frombuffer(_SHARED_MMAP_BUF, dtype=np.uint8, count=h * w * c, offset=off).reshape(h, w, c)

    max_b = _get_worker_max_cache_bytes()
    if max_b > 0 and key in _WORKER_FRAME_CACHE:
        _WORKER_FRAME_CACHE.move_to_end(key)
        return _WORKER_FRAME_CACHE[key]

    out = _decode_rgb_uint8_uncached(path)

    if max_b > 0 and out.nbytes <= max_b // 4:
        while _WORKER_FRAME_CACHE and (_WORKER_CACHE_BYTES + out.nbytes > max_b):
            _, old = _WORKER_FRAME_CACHE.popitem(last=False)
            _WORKER_CACHE_BYTES = max(0, _WORKER_CACHE_BYTES - old.nbytes)
        _WORKER_FRAME_CACHE[key] = out
        _WORKER_CACHE_BYTES += out.nbytes
    return out


def _numpy_u8_to_m11(rgb_u8: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).float().permute(2, 0, 1) / 255.0
    return (t * 2.0 - 1.0).clamp(-1.0, 1.0)


def _crop_native_patch(rgb_u8: np.ndarray, patch_size: int, rng: random.Random) -> Tuple[np.ndarray, int, int]:
    h, w = rgb_u8.shape[:2]
    ps = int(patch_size)
    if h < ps or w < ps:
        pad_h = max(0, ps - h)
        pad_w = max(0, ps - w)
        rgb_u8 = np.pad(rgb_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        h, w = rgb_u8.shape[:2]

    max_y = h - ps
    max_x = w - ps
    best_crop = rgb_u8[0:ps, 0:ps]
    best_y, best_x = 0, 0
    best_score = -1.0
    stride = 4 if ps >= 128 else 1
    for _ in range(6):
        y0 = rng.randint(0, max_y) if max_y > 0 else 0
        x0 = rng.randint(0, max_x) if max_x > 0 else 0
        crop = rgb_u8[y0 : y0 + ps, x0 : x0 + ps]
        # Prefer crisp glandular/cellular structure (high std) at physiological biopsy transmittance
        # (mean ~ 105..165 mixing translucent stroma, dark nuclei, and lumen/glass), penalizing
        # pitch-black crushed folds (mean < 65) and blank empty glass (std < 6, mean > 175).
        gray = crop[::stride, ::stride].mean(axis=2)
        g_mean = float(gray.mean())
        g_std = float(gray.std())
        band_bonus = max(0.0, 24.0 - abs(g_mean - 135.0) * 0.32)
        fold_pen = max(0.0, (65.0 - g_mean) * 0.60)
        glass_pen = 20.0 if (g_std < 6.0 and g_mean > 175.0) else 0.0
        score = g_std * 1.15 + band_bonus - fold_pen - glass_pen
        if score > best_score:
            best_score = score
            best_crop = crop
            best_y, best_x = y0, x0
    return np.ascontiguousarray(best_crop.copy()), best_y, best_x


def _make_synthetic_vignette_overlap(
    crop_b_u8: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a physically realistic `(view_a_vignetted, view_b_center, H_a_to_b)` `3x3` overlap pair."""
    h, w = crop_b_u8.shape[:2]
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    angle_deg = rng.uniform(-5.0, 5.0)
    rad = math.radians(angle_deg)
    scale = rng.uniform(0.97, 1.03)
    tx = rng.uniform(-0.08 * w, 0.08 * w)
    ty = rng.uniform(-0.08 * h, 0.08 * h)
    # Mild projective tilt (strictly non-affine 3x3 homography!)
    p0 = rng.uniform(-1.8e-4, 1.8e-4)
    p1 = rng.uniform(-1.8e-4, 1.8e-4)

    t_to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_back = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot_scale = np.array(
        [
            [scale * math.cos(rad), -scale * math.sin(rad), tx],
            [scale * math.sin(rad), scale * math.cos(rad), ty],
            [p0, p1, 1.0],
        ],
        dtype=np.float64,
    )
    H_a_to_b = (t_back @ rot_scale @ t_to_origin).astype(np.float64)
    H_a_to_b /= H_a_to_b[2, 2]
    H_b_to_a = np.linalg.inv(H_a_to_b)

    view_a = cv2.warpPerspective(
        crop_b_u8,
        H_b_to_a,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Apply realistic MKTV8 corner vignetting (up to ~16%) + exposure drift (+/- 7%) on view A
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    r2 = np.clip((xx - rng.uniform(-0.25, 0.25)) ** 2 + (yy - rng.uniform(-0.25, 0.25)) ** 2, 0.0, 2.0)
    vig_strength = rng.uniform(0.08, 0.16)
    exp_gain = rng.uniform(0.93, 1.07)
    illum = np.clip((1.0 - vig_strength * 0.5 * r2) * exp_gain, 0.72, 1.12)[..., None]
    view_a_vig = np.clip(np.round(view_a.astype(np.float32) * illum), 0, 255).astype(np.uint8)
    return view_a_vig, crop_b_u8, H_a_to_b.astype(np.float32)


def _sample_physical_overlap_crop_pair(
    edge: Dict[str, Any],
    patch_size: int,
    rng: random.Random,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract overlapping 1:1 sensor crops from two physical FOVs + exact crop-local `3x3` `H_patch`."""
    if edge.get("_ransac_failed"):
        return None
    img_a = _read_rgb_uint8(edge["view_a"])
    img_b = _read_rgb_uint8(edge["view_b"])
    if edge.get("H_a_to_b") is None:
        h_est = _estimate_homography_3x3_orb_ransac(img_a, img_b)
        if h_est is None:
            edge["_ransac_failed"] = True
            return None
        edge["H_a_to_b"] = h_est
    H_full = np.asarray(edge["H_a_to_b"], dtype=np.float64)
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    ps = int(patch_size)
    if ha < ps or wa < ps or hb < ps or wb < ps:
        return None

    corners_a = np.array([[0, 0, 1], [wa - 1, 0, 1], [wa - 1, ha - 1, 1], [0, ha - 1, 1]], dtype=np.float64).T
    mapped = H_full @ corners_a
    if np.any(np.abs(mapped[2]) < 1e-6):
        return None
    mapped_xy = mapped[:2] / mapped[2:3]

    x_min = max(0, int(math.floor(float(mapped_xy[0].min()))))
    x_max = min(wb - ps, int(math.ceil(float(mapped_xy[0].max()))) - ps)
    y_min = max(0, int(math.floor(float(mapped_xy[1].min()))))
    y_max = min(hb - ps, int(math.ceil(float(mapped_xy[1].max()))) - ps)
    if x_max < x_min or y_max < y_min:
        return None

    H_inv = np.linalg.inv(H_full)
    # Try up to 4 candidate overlap positions to prefer tissue-rich regions over blank glass
    best_pair: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    best_score = -1e9
    stride_s = 4 if ps >= 128 else 1
    for _ in range(4):
        xb0 = rng.randint(x_min, x_max)
        yb0 = rng.randint(y_min, y_max)
        cb = np.array([xb0 + 0.5 * ps, yb0 + 0.5 * ps, 1.0], dtype=np.float64)
        ca = H_inv @ cb
        if abs(ca[2]) < 1e-6:
            continue
        xa_c = ca[0] / ca[2]
        ya_c = ca[1] / ca[2]
        xa0 = int(round(xa_c - 0.5 * ps))
        ya0 = int(round(ya_c - 0.5 * ps))
        xa0 = max(0, min(wa - ps, xa0))
        ya0 = max(0, min(ha - ps, ya0))

        crop_b = img_b[yb0 : yb0 + ps, xb0 : xb0 + ps]
        gray_b = crop_b[::stride_s, ::stride_s].mean(axis=2)
        g_mean = float(gray_b.mean())
        g_std = float(gray_b.std())
        score = g_std * 1.2 + max(0.0, 20.0 - abs(g_mean - 135.0) * 0.25) - (
            25.0 if (g_std < 6.0 and g_mean > 175.0) else 0.0
        )
        if score > best_score:
            best_score = score
            crop_a = np.ascontiguousarray(img_a[ya0 : ya0 + ps, xa0 : xa0 + ps].copy())
            crop_b_c = np.ascontiguousarray(crop_b.copy())
            T_a = np.array([[1.0, 0.0, float(xa0)], [0.0, 1.0, float(ya0)], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_b_inv = np.array([[1.0, 0.0, float(-xb0)], [0.0, 1.0, float(-yb0)], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_patch = T_b_inv @ H_full @ T_a
            if abs(float(H_patch[2, 2])) > 1e-8:
                H_patch /= H_patch[2, 2]
            best_pair = (crop_a, crop_b_c, H_patch.astype(np.float32))
    return best_pair


def _discover_unpaired_slides(
    data_root: Union[str, Path],
    mag: str = "10X",
    excluded_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Path], List[Path]]:
    root = Path(data_root).resolve()
    if not root.is_dir():
        return [], []
    excl = {h.lower() for h in (excluded_hashes or set())}
    mag_key = normalize_mag(mag).lower()

    tho_paths: List[Path] = []
    he_paths: List[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VALID_IMAGE_EXTS:
            continue
        if _SECONDARY_COPY_RE.search(p.name):
            continue
        rel_low = "/".join(p.relative_to(root).parts).lower()
        # Respect magnification folder filter when both 4x and 10x live under root
        if ("4x" in rel_low or "10x" in rel_low) and (mag_key not in rel_low):
            continue
        pat_h = _extract_patient_hash(p)
        if pat_h and pat_h in excl:
            continue
        dom = _classify_domain(p, root=root)
        if dom == "tho":
            tho_paths.append(p)
        elif dom == "he":
            he_paths.append(p)
    return tho_paths, he_paths


class SyntheticHistologySmokeDataset(Dataset):
    """Deterministic tiny synthetic histology dataset (`64x64`) for `<3s` CPU smoke tests."""

    def __init__(self, patch_size: int = 64, length: int = 16, seed: int = 2026) -> None:
        self.patch_size = int(patch_size)
        self.length = max(4, int(length))
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.length

    def _make_pair(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed + idx * 97)
        ps = self.patch_size
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, ps, dtype=np.float32),
            np.linspace(-1.0, 1.0, ps, dtype=np.float32),
            indexing="ij",
        )
        # Gray MKTV8 glass background (~178/255) + elliptical tissue island + nuclei + open lumen
        r_tissue = np.sqrt(((xx - rng.uniform(-0.1, 0.1)) / 0.72) ** 2 + ((yy - rng.uniform(-0.1, 0.1)) / 0.68) ** 2)
        tissue = (r_tissue < 1.0).astype(np.float32)
        # Open central crypt lumen
        r_lumen = np.sqrt(((xx - 0.08) / 0.18) ** 2 + ((yy + 0.05) / 0.16) ** 2)
        lumen = (r_lumen < 1.0).astype(np.float32)
        tissue_ring = np.clip(tissue - lumen, 0.0, 1.0)

        # Synthetic nuclei blobs inside tissue ring
        nuc = np.zeros((ps, ps), dtype=np.float32)
        for _ in range(10):
            cx = float(rng.uniform(-0.55, 0.55))
            cy = float(rng.uniform(-0.55, 0.55))
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            nuc += np.exp(-d2 / (2.0 * 0.055 ** 2))
        nuc = np.clip(nuc, 0.0, 1.0) * tissue_ring

        # Unstained dry THÔ image (neutral gray glass + Mie scatter texture on tissue)
        scatter = rng.normal(0.0, 0.035, size=(ps, ps)).astype(np.float32) * tissue_ring
        tho_lum = np.clip(0.74 - 0.24 * tissue_ring - 0.18 * nuc + scatter, 0.12, 0.92)
        tho_rgb = np.stack([tho_lum * 0.99, tho_lum * 1.00, np.clip(tho_lum * 1.02, 0.0, 1.0)], axis=-1)
        tho_u8 = np.clip(np.round(tho_rgb * 255.0), 0, 255).astype(np.uint8)

        # Matching synthetic H&E target strictly obeying CTUMP Beer-Lambert physics
        i0 = np.array(CTUMP_SLIDE_I0, dtype=np.float32).reshape(1, 1, 3)
        vh = np.array([0.6545, 0.6515, 0.3837], dtype=np.float32).reshape(1, 1, 3)
        ve = np.array([0.2141, 0.9750, 0.0588], dtype=np.float32).reshape(1, 1, 3)
        ch = (0.85 * nuc)[..., None]
        ce = (0.45 * tissue_ring * (1.0 - 0.65 * nuc))[..., None]
        od = ch * vh + ce * ve
        he_01 = np.clip(i0 * np.power(10.0, -od), 0.0, 1.0)
        he_u8 = np.clip(np.round(he_01 * 255.0), 0, 255).astype(np.uint8)
        return tho_u8, he_u8

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        py_rng = random.Random(self.seed + idx * 131)
        tho_u8, he_u8 = self._make_pair(idx)
        view_a_u8, view_b_u8, H_a_to_b = _make_synthetic_vignette_overlap(tho_u8, py_rng)
        return {
            "unstained": _numpy_u8_to_m11(tho_u8),
            "he": _numpy_u8_to_m11(he_u8),
            "he_raw": _numpy_u8_to_m11(he_u8),
            "overlap_a": _numpy_u8_to_m11(view_a_u8),
            "overlap_b": _numpy_u8_to_m11(view_b_u8),
            "H_a_to_b": torch.from_numpy(H_a_to_b),
            "is_real_overlap": torch.tensor(0.0, dtype=torch.float32),
        }


class TrackABridgeDataset(Dataset):
    """Native 1:1 histology dataset combining unpaired CTUMP slides + physical 3x3 overlap pairs."""

    def __init__(
        self,
        tho_paths: Sequence[Path],
        he_paths: Sequence[Path],
        overlap_edges: Sequence[Dict[str, Any]],
        patch_size: int = 256,
        virtual_length: int = 2048,
        seed: int = 2026,
    ) -> None:
        if not tho_paths or not he_paths:
            raise ValueError("TrackABridgeDataset requires non-empty tho_paths and he_paths")
        self.tho_paths = list(tho_paths)
        self.he_paths = list(he_paths)
        self.overlap_edges = list(overlap_edges)
        self.patch_size = int(patch_size)
        self.virtual_length = max(len(self.tho_paths), int(virtual_length))
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.virtual_length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = random.Random(self.seed + idx * 1009 + int(time.time_ns() & 0xFFFF))
        tho_p = self.tho_paths[idx % len(self.tho_paths)]
        he_p = self.he_paths[rng.randrange(len(self.he_paths))]

        tho_u8, _, _ = _crop_native_patch(_read_rgb_uint8(tho_p), self.patch_size, rng)
        he_full = _read_rgb_uint8(he_p)
        he_raw_crop, _, _ = _crop_native_patch(he_full, self.patch_size, rng)
        he_u8 = _apply_he_slide_wb(he_p, he_full, he_raw_crop)

        ov_sample: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        is_real = 0.0
        if self.overlap_edges:
            n_tries = min(3, len(self.overlap_edges))
            for _ in range(n_tries):
                edge = self.overlap_edges[rng.randrange(len(self.overlap_edges))]
                ov_sample = _sample_physical_overlap_crop_pair(edge, self.patch_size, rng)
                if ov_sample is not None:
                    is_real = 1.0
                    break
        if ov_sample is None:
            ov_sample = _make_synthetic_vignette_overlap(tho_u8, rng)

        view_a_u8, view_b_u8, H_a_to_b = ov_sample
        return {
            "unstained": _numpy_u8_to_m11(tho_u8),
            "he": _numpy_u8_to_m11(he_u8),
            "he_raw": _numpy_u8_to_m11(he_raw_crop),
            "overlap_a": _numpy_u8_to_m11(view_a_u8),
            "overlap_b": _numpy_u8_to_m11(view_b_u8),
            "H_a_to_b": torch.from_numpy(H_a_to_b),
            "is_real_overlap": torch.tensor(is_real, dtype=torch.float32),
        }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device_and_amp(cfg: TrackATrainConfig) -> Tuple[torch.device, bool, torch.dtype]:
    if cfg.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(cfg.device)

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    req = cfg.amp_dtype.strip().lower()
    if req == "fp32":
        return dev, False, torch.float32
    if req in ("auto", "bf16", "bfloat16"):
        if dev.type == "cuda" and torch.cuda.is_bf16_supported():
            return dev, True, torch.bfloat16
        return dev, False, torch.float32
    return dev, False, torch.float32


def _to_safe_primitives(obj: Any) -> Any:
    """Recursively convert nested containers into strictly `weights_only=True` safe objects."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_safe_primitives(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_safe_primitives(v) for v in obj]
    return str(obj)


def build_safe_checkpoint(
    model: OverlapStochasticBridgeNet,
    ema: ExponentialMovingAverage,
    step: int,
    cfg: TrackATrainConfig,
    metrics: Dict[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None,
    include_optimizer: bool = False,
    best_val_score: Optional[float] = None,
    r3gan_bundle: Optional[Dict[str, Any]] = None,
    nce_mlp: Optional[nn.Module] = None,
    opt_f: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, Any]:
    """Construct a `torch.load(..., weights_only=True)`-safe checkpoint dict (`v2` or `v1`)."""
    schema = "track_a_bridge_safe_ckpt_v2" if getattr(model, "arch_version", "v1") == "v2" else "track_a_bridge_safe_ckpt_v1"
    payload: Dict[str, Any] = {
        "schema": schema,
        "step": int(step),
        "ema_num_updates": int(getattr(ema, "num_updates", step)),
        "model_config": _to_safe_primitives(model.get_model_config()),
        "train_config": _to_safe_primitives(asdict(cfg)),
        "metrics": _to_safe_primitives(metrics),
        "safe_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema_safe_state_dict": ema.safe_state_dict(),
    }
    if best_val_score is not None and math.isfinite(float(best_val_score)):
        payload["best_val_score"] = float(best_val_score)
    if include_optimizer and optimizer is not None:
        payload["optimizer_state_dict"] = _to_safe_primitives(optimizer.state_dict())
    if include_optimizer and r3gan_bundle is not None:
        payload["r3gan_state_bundle"] = _to_safe_primitives(r3gan_bundle)
    if include_optimizer and nce_mlp is not None:
        payload["nce_mlp_state_dict"] = {k: v.detach().cpu() for k, v in nce_mlp.state_dict().items()}
    if include_optimizer and opt_f is not None:
        payload["opt_f_state_dict"] = _to_safe_primitives(opt_f.state_dict())
    return payload


def _atomic_torch_save(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, str(tmp_path))
    os.replace(str(tmp_path), str(path))


def load_safe_weights(
    ckpt_path: Union[str, Path],
    model: Optional[OverlapStochasticBridgeNet] = None,
    use_ema: bool = True,
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[OverlapStochasticBridgeNet, Dict[str, Any]]:
    """Load `safe_state_dict` strictly via `torch.load(..., weights_only=True)`.

    Auto-detects `arch_version="v1"` vs `"v2"` from checkpoint `model_config` / `state_dict`
    keys (`e_img.*`) so ALL archived Wave-3/4 `v1` checkpoints (`184` keys) AND new Wave-5 `v2`
    checkpoints load cleanly with `strict=True`.
    """
    ckpt = torch.load(str(ckpt_path), map_location=map_location, weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}")
    key = "ema_safe_state_dict" if (use_ema and "ema_safe_state_dict" in ckpt) else "safe_state_dict"
    sd = ckpt[key]
    if model is None:
        mcfg = dict(ckpt.get("model_config", {}))
        if "arch_version" not in mcfg:
            has_v2 = any(str(k).startswith("e_img.") for k in sd.keys())
            mcfg["arch_version"] = "v2" if has_v2 else "v1"
        model = OverlapStochasticBridgeNet(**mcfg)
    model.load_state_dict(sd, strict=True)
    return model, ckpt


def blend_wise_ft_track_a(
    parent_ckpt: Union[str, Path],
    child_ckpt: Union[str, Path],
    out_path: Optional[Union[str, Path]] = None,
    *,
    prefix_alphas: Optional[Dict[str, float]] = None,
    default_alpha: float = 0.25,
    use_ema: bool = True,
) -> Dict[str, Any]:
    """Stateless Layer-Selective `WiSE-FT` blend between Stage-2A Parent & Stage-2B Child.

    Zero extra inference cost and zero `SWA-BN` recalibration thanks to `PixelLayerNorm2d` (`ARB-04`).
    """
    raw_a = torch.load(str(parent_ckpt), map_location="cpu", weights_only=True)
    raw_b = torch.load(str(child_ckpt), map_location="cpu", weights_only=True)
    key_a = "ema_safe_state_dict" if (use_ema and "ema_safe_state_dict" in raw_a) else "safe_state_dict"
    key_b = "ema_safe_state_dict" if (use_ema and "ema_safe_state_dict" in raw_b) else "safe_state_dict"
    sd_a = raw_a[key_a]
    sd_b = raw_b[key_b]

    alphas = dict(TRACK_A_WISEFT_DEFAULT_ALPHAS if prefix_alphas is None else prefix_alphas)
    if layer_selective_wiseft_blend is not None:
        blended_sd = layer_selective_wiseft_blend(sd_a, sd_b, alphas, default_alpha=float(default_alpha))
    else:
        if set(sd_a.keys()) != set(sd_b.keys()):
            raise ValueError("Parent and child checkpoints have mismatched state_dict keys")
        blended_sd = OrderedDict()
        for k in sd_a.keys():
            ta, tb = sd_a[k], sd_b[k]
            if not ta.is_floating_point():
                blended_sd[k] = ta.detach().cpu().clone()
                continue
            alpha_k = float(default_alpha)
            for pref, a_val in alphas.items():
                if str(k).startswith(pref):
                    alpha_k = float(a_val)
                    break
            blended_sd[k] = ((1.0 - alpha_k) * ta.detach().cpu().float() + alpha_k * tb.detach().cpu().float()).to(
                dtype=ta.dtype
            )

    out_payload: Dict[str, Any] = {
        "schema": raw_a.get("schema", "track_a_bridge_safe_ckpt_v2"),
        "step": int(raw_b.get("step", raw_a.get("step", 0))),
        "ema_num_updates": int(raw_b.get("ema_num_updates", 0)),
        "model_config": _to_safe_primitives(raw_a.get("model_config", {})),
        "train_config": _to_safe_primitives(raw_b.get("train_config", raw_a.get("train_config", {}))),
        "metrics": _to_safe_primitives(
            {
                "wiseft_parent_step": int(raw_a.get("step", 0)),
                "wiseft_child_step": int(raw_b.get("step", 0)),
                "wiseft_prefix_alphas": alphas,
                "wiseft_default_alpha": float(default_alpha),
            }
        ),
        "safe_state_dict": blended_sd,
        "ema_safe_state_dict": blended_sd,
    }
    if out_path is not None:
        _atomic_torch_save(out_payload, Path(out_path))
    return out_payload


def _spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    if af.size < 8 or float(af.std()) < 1e-12 or float(bf.std()) < 1e-12:
        return 0.0
    if af.size > 4096:
        stride = max(1, af.size // 4096)
        af = af[::stride]
        bf = bf[::stride]
    ra = np.argsort(np.argsort(af)).astype(np.float64)
    rb = np.argsort(np.argsort(bf)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 1e-12 else 0.0


def _heatmap_u8(map_2d: np.ndarray, vmax: float) -> np.ndarray:
    norm = np.clip(map_2d / max(1e-6, float(vmax)), 0.0, 1.0)
    # Clean perceptually legible inferno-like RGB ramp (zero matplotlib dependency)
    r = np.clip(np.power(norm, 0.65) * 1.15, 0.0, 1.0)
    g = np.clip(np.power(norm, 1.45) * 0.95, 0.0, 1.0)
    b = np.clip(0.35 * np.sin(norm * math.pi) + 0.25 * (1.0 - norm) * (norm > 0.05), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _save_validation_panel(
    out_path: Path,
    x_m11: torch.Tensor,
    post: Dict[str, torch.Tensor],
) -> None:
    """Save compact PIL panel: [Input | Mean H&E | Sample 1 | Sample 2 | OD Var | Risk].

    Saves 1 row for tiny smoke-test crops (`<=64px` or `B<=2`) and stacks up to 4 diverse
    patient rows vertically for full `256px` training validation panels.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bsz = int(x_m11.shape[0])
    w_px = int(x_m11.shape[-1])
    n_rows = 1 if (w_px <= 64 or bsz <= 2) else min(4, bsz)

    rows: List[np.ndarray] = []
    for idx in range(n_rows):
        x_01 = ((x_m11[idx].detach().cpu().float() * 0.5 + 0.5).clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0)
        mean_he = (post["mean_he_rgb"][idx].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0)
        s0 = (post["samples_he_rgb"][idx, 0].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0)
        s1 = (post["samples_he_rgb"][idx, 1].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0)

        var_tot = post["od_epistemic_variance_map"][idx].detach().cpu().float().sum(dim=0).numpy()
        vmax = max(0.02, float(np.percentile(var_tot, 99.0)))
        var_rgb = _heatmap_u8(var_tot, vmax=vmax)

        risk_2d = post["hallucination_risk_map"][idx, 0].detach().cpu().float().numpy()
        risk_rgb = _heatmap_u8(risk_2d, vmax=1.0)

        tiles = [
            np.clip(np.round(x_01), 0, 255).astype(np.uint8),
            np.clip(np.round(mean_he), 0, 255).astype(np.uint8),
            np.clip(np.round(s0), 0, 255).astype(np.uint8),
            np.clip(np.round(s1), 0, 255).astype(np.uint8),
            var_rgb,
            risk_rgb,
        ]
        rows.append(np.concatenate(tiles, axis=1))

    panel = rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)
    Image.fromarray(panel, mode="RGB").save(str(out_path))


def _compute_he_chromatic_tissue_mask(he_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute H&E-aware `(m_glass, m_tissue)` without mislabeling pale pink Eosin stroma as glass.

    Unions adaptive brightfield morphology with `max(R, B) - G > 0.042` chromaticity (`OPUS-CRIT-03`)
    for symmetric clean-glass neutralization before `D` & `Kaiko` Tissue-SWD.
    """
    x = he_01.detach().float().clamp(0.0, 1.0)
    _, m_tis_adp = compute_adaptive_tissue_glass_masks(x)
    rb_excess = torch.maximum(x[:, 0:1], x[:, 2:3]) - x[:, 1:2]
    chroma_raw = (rb_excess > 0.042).float()
    eroded = 1.0 - F.max_pool2d(1.0 - chroma_raw, kernel_size=3, stride=1, padding=1)
    opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
    m_he_chroma = F.avg_pool2d(opened, kernel_size=5, stride=1, padding=2, count_include_pad=False).clamp(0.0, 1.0)
    m_tis = torch.maximum(m_tis_adp.clamp(0.0, 1.0), m_he_chroma).clamp(0.0, 1.0)
    m_glass = (1.0 - m_tis).clamp(0.0, 1.0)
    return m_glass, m_tis


def _estimate_native_i0_fallback(
    he_raw_01: torch.Tensor,
    fallback_i0: Tuple[float, float, float] = (0.706, 0.718, 0.706),
) -> torch.Tensor:
    """Detached FP32 `(B, 3, 1, 1)` native open-glass illumination `I0` estimator (`ARB-01`)."""
    if estimate_batch_native_i0 is not None:
        return estimate_batch_native_i0(he_raw_01, fallback_i0=fallback_i0, clamp_range=(0.58, 0.92))
    with torch.no_grad():
        x = he_raw_01.detach().float().clamp(0.0, 1.0)
        bsz = x.shape[0]
        fb = torch.tensor(fallback_i0, device=x.device, dtype=torch.float32).view(3, 1, 1)
        m_gl, _ = _compute_he_chromatic_tissue_mask(x)
        outs: List[torch.Tensor] = []
        for b in range(bsz):
            sel = m_gl[b, 0] > 0.65
            if int(sel.sum().item()) >= 128:
                bg = x[b][:, sel].median(dim=1).values.view(3, 1, 1).clamp(0.58, 0.92)
            else:
                bg = fb
            outs.append(bg)
        return torch.stack(outs, dim=0)


class TrackATrainer:
    """Standalone GPU/CPU trainer for `OverlapStochasticBridgeNet` (`v2` Wave-5 & legacy `v1`)."""

    def __init__(self, cfg: TrackATrainConfig) -> None:
        self.cfg = cfg
        if self.cfg.smoke_test:
            self.cfg.patch_size = min(self.cfg.patch_size, 64)
            self.cfg.base_ch = min(self.cfg.base_ch, 16)
            self.cfg.iters = min(self.cfg.iters, 2)
            self.cfg.batch_size = min(self.cfg.batch_size, 2)
            self.cfg.save_every = min(self.cfg.save_every, self.cfg.iters)
            self.cfg.val_every = min(self.cfg.val_every, self.cfg.iters)
            self.cfg.log_every = 1
            self.cfg.num_posterior_samples = 2
            self.cfg.mvo_train_samples = 2
            self.cfg.d_burnin_iters = 0
            self.cfg.adv_ramp_iters = 0
            self.cfg.nce_num_patches = min(self.cfg.nce_num_patches, 32)
            self.cfg.disc_mock_backbone = True
            self.cfg.disc_dual_scale = False

        _seed_everything(self.cfg.seed)
        self.device, self.amp_enabled, self.amp_dtype = _resolve_device_and_amp(self.cfg)
        self.out_dir = Path(self.cfg.out_dir)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.panel_dir = self.out_dir / "val_panels"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.panel_dir.mkdir(parents=True, exist_ok=True)

        self.arch_version = str(self.cfg.arch_version or "v2").strip().lower()
        self.use_wave5_r3gan = bool(self.cfg.use_wave5_r3gan and self.arch_version == "v2")

        self.model = OverlapStochasticBridgeNet(
            mag=self.cfg.mag,
            base_ch=self.cfg.base_ch,
            latent_ch=self.cfg.latent_ch,
            default_nfe=self.cfg.nfe,
            bridge_sigma=self.cfg.bridge_sigma,
            use_checkpoint=self.cfg.use_checkpoint,
            arch_version=self.arch_version,
        ).to(self.device)

        warm_started = bool(self.cfg.init_from and Path(self.cfg.init_from).is_file())
        if warm_started:
            init_raw = torch.load(str(self.cfg.init_from), map_location=self.device, weights_only=True)
            sd_key = "ema_safe_state_dict" if "ema_safe_state_dict" in init_raw else "safe_state_dict"
            self.model.load_state_dict(init_raw[sd_key], strict=True)

        if self.cfg.freeze_uncertainty_head:
            for p in self.model.uncertainty_head.parameters():
                p.requires_grad_(False)

        self.ema = ExponentialMovingAverage(
            self.model, decay=self.cfg.ema_decay, warm_started=warm_started
        )
        self.ema.ema_model.to(self.device)

        self.loss_suite = TrackABridgeLossSuite(
            mag=self.cfg.mag,
            ot_eps=self.cfg.ot_eps,
            ot_tau=self.cfg.ot_tau,
            num_swd_projections=16 if self.cfg.smoke_test else 32,
            w_vel=self.cfg.w_vel,
            w_shortcut=self.cfg.w_shortcut,
            w_mvo=self.cfg.w_mvo,
            w_od_dist=self.cfg.w_od_dist,
            w_morph=self.cfg.w_morph,
            w_heme=self.cfg.w_heme,
            w_macro=self.cfg.w_macro,
            w_glass_stray=self.cfg.w_glass_stray,
        ).to(self.device)

        # Separate parameter groups so Stage 2A/2B can decay E_img early stages cleanly (RESEARCH_WAVE5 §4)
        e_img_early: List[nn.Parameter] = []
        e_img_late: List[nn.Parameter] = []
        bridge_mid: List[nn.Parameter] = []
        bridge_dec: List[nn.Parameter] = []
        for pname, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith(("e_img.stem.", "e_img.blk_1_1.", "e_img.down_1_2.", "e_img.blk_1_2.")):
                e_img_early.append(p)
            elif pname.startswith("e_img."):
                e_img_late.append(p)
            elif pname.startswith(("up_", "fuse_", "dec_", "vel_", "bl_head.")):
                bridge_dec.append(p)
            else:
                bridge_mid.append(p)

        g_groups: List[Dict[str, Any]] = []
        for gname, plist in (
            ("e_img_early", e_img_early),
            ("e_img_late", e_img_late),
            ("bridge_mid", bridge_mid),
            ("bridge_dec", bridge_dec),
        ):
            if plist:
                g_groups.append({"params": plist, "lr": self.cfg.lr, "group_name": gname})

        self.optimizer = torch.optim.AdamW(
            g_groups if g_groups else self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            betas=(0.5, 0.99) if self.use_wave5_r3gan else (0.9, 0.99),
        )

        # Wave-5 Foundation-Projected R3GAN Discriminator + Deep-Pool2 PatchSampleMLP (LAW-04 compliant)
        self.disc: Optional[nn.Module] = None
        self.r3gan_engine: Optional[Any] = None
        self.nce_mlp: Optional[nn.Module] = None
        self.opt_f: Optional[torch.optim.Optimizer] = None
        if self.use_wave5_r3gan:
            if not _HAS_COMMON_R3GAN or OrthogonalPathologyProjectedDiscriminator is None:
                raise ImportError(
                    "Wave-5 Track A requires trust_histology.common.foundation_r3gan "
                    "(OrthogonalPathologyProjectedDiscriminator, R3GANFoundationLossEngine, PatchSampleMLP)."
                )
            assert self.model.e_img is not None
            self.disc = OrthogonalPathologyProjectedDiscriminator(
                backbone=self.cfg.disc_backbone,
                include_haar_hf=self.cfg.disc_include_haar_hf,
                include_patch_s1=self.cfg.disc_include_patch_s1,
                dual_scale=self.cfg.disc_dual_scale,
                shift_jitter=self.cfg.disc_shift_jitter,
                proj_ch=32 if self.cfg.smoke_test else self.cfg.disc_proj_ch,
                mock_backbone=bool(self.cfg.disc_mock_backbone or self.cfg.smoke_test),
            ).to(self.device)
            self.r3gan_engine = R3GANFoundationLossEngine(
                self.disc,
                lr_d=self.cfg.lr_d,
                betas=(0.5, 0.99),
                reg_every=self.cfg.r3_reg_every,
                r3_burn_in=self.cfg.r3_burn_in,
                r3_ramp=self.cfg.r3_ramp,
                gamma_pix_range=(self.cfg.gamma_pix_min, self.cfg.gamma_pix_max),
                gamma_feat_range=(self.cfg.gamma_feat_min, self.cfg.gamma_feat_max),
                swd_num_proj=16 if self.cfg.smoke_test else 128,
                swd_num_quantiles=32 if self.cfg.smoke_test else 256,
            )
            self.nce_mlp = PatchSampleMLP(
                in_channels_list=list(self.model.e_img.tap_channels),
                proj_dim=256,
            ).to(self.device)
            self.opt_f = torch.optim.AdamW(
                self.nce_mlp.parameters(),
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
                betas=(0.5, 0.99),
            )

        self.overlap_source = "synthetic_vignette_fallback"
        self.train_loader, self.val_batch = self._build_data()
        self.step = 0
        self.best_val_score = float("inf")

        if self.cfg.resume:
            self._maybe_resume(self.cfg.resume)

    def _build_data(self) -> Tuple[DataLoader, Dict[str, torch.Tensor]]:
        global _WORKER_CACHE_DIVISOR
        _WORKER_CACHE_DIVISOR = max(1, int(self.cfg.num_workers))
        self.precache_info: Dict[str, Any] = {"enabled": False}
        val_tho_pool: List[Path] = []
        overlap_edges_for_val: List[Dict[str, Any]] = []
        he_paths_for_val: List[Path] = []

        if self.cfg.smoke_test or not self.cfg.data_root:
            ds: Dataset = SyntheticHistologySmokeDataset(
                patch_size=self.cfg.patch_size,
                length=max(8, self.cfg.batch_size * 4),
                seed=self.cfg.seed,
            )
            self.overlap_source = "synthetic_smoke"
        else:
            splits = load_cohort_split_hashes(self.cfg.cohort_manifest)
            excluded = splits["val"] | splits["test"]
            tho_paths, he_paths = _discover_unpaired_slides(
                self.cfg.data_root, mag=self.cfg.mag, excluded_hashes=excluded
            )
            # Also discover held-out val THO/H&E slides & val overlap edges (zero train leakage!)
            val_overlap_edges: List[Dict[str, Any]] = []
            val_he_pool: List[Path] = []
            if splits["val"]:
                val_excl = splits["train"] | splits["test"]
                val_tho_pool, val_he_pool = _discover_unpaired_slides(
                    self.cfg.data_root, mag=self.cfg.mag, excluded_hashes=val_excl
                )
                val_overlap_edges = load_overlap_manifest(
                    self.cfg.overlap_manifest,
                    data_root=self.cfg.data_root,
                    excluded_hashes=val_excl,
                    allowed_split="val",
                    mag=self.cfg.mag,
                    tho_paths=val_tho_pool,
                )
            overlap_edges = load_overlap_manifest(
                self.cfg.overlap_manifest,
                data_root=self.cfg.data_root,
                excluded_hashes=excluded,
                allowed_split="train",
                mag=self.cfg.mag,
                tho_paths=tho_paths,
            )
            overlap_edges_for_val = val_overlap_edges if val_overlap_edges else overlap_edges
            he_paths_for_val = val_he_pool if val_he_pool else he_paths
            if overlap_edges:
                self.overlap_source = f"physical_manifest({len(overlap_edges)}_edges)"
            else:
                self.overlap_source = "synthetic_vignette_fallback"

            if tho_paths and he_paths:
                if self.cfg.precache_ram:
                    all_train_paths: List[Path] = list(tho_paths) + list(he_paths)
                    for e in overlap_edges:
                        all_train_paths.append(Path(e["view_a"]))
                        all_train_paths.append(Path(e["view_b"]))
                    self.precache_info = _precache_frames_shared_mmap(all_train_paths)
                    if self.precache_info.get("enabled"):
                        print(f"[track_a] Shared RAM precache ready: {self.precache_info}", flush=True)
                ds = TrackABridgeDataset(
                    tho_paths=tho_paths,
                    he_paths=he_paths,
                    overlap_edges=overlap_edges,
                    patch_size=self.cfg.patch_size,
                    virtual_length=max(256, self.cfg.iters * self.cfg.batch_size),
                    seed=self.cfg.seed,
                )
            else:
                ds = SyntheticHistologySmokeDataset(
                    patch_size=self.cfg.patch_size,
                    length=max(16, self.cfg.batch_size * 4),
                    seed=self.cfg.seed,
                )
                self.overlap_source = "synthetic_fallback_empty_root"

        loader_kwargs: Dict[str, Any] = {
            "batch_size": self.cfg.batch_size,
            "shuffle": True,
            "num_workers": self.cfg.num_workers,
            "drop_last": len(ds) >= self.cfg.batch_size,
            "pin_memory": (self.device.type == "cuda"),
        }
        if self.cfg.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 4
        loader = DataLoader(ds, **loader_kwargs)

        # Fixed validation batch for consistent longitudinal tracking
        if isinstance(ds, TrackABridgeDataset) and self.cfg.patch_size > 64:
            val_rng = random.Random(self.cfg.seed + 777)
            src_pool = val_tho_pool if val_tho_pool else ds.tho_paths
            # Pick 4 evenly spaced slides across distinct patients (avoiding single-patient bias)
            n_val = 4
            val_samples: List[Dict[str, torch.Tensor]] = []
            for vi in range(n_val):
                p_tho = src_pool[(vi * len(src_pool)) // n_val + min(len(src_pool) - 1, len(src_pool) // (2 * n_val))]
                p_he = he_paths_for_val[(vi * len(he_paths_for_val)) // n_val]
                tho_u8, _, _ = _crop_native_patch(_read_rgb_uint8(p_tho), self.cfg.patch_size, val_rng)
                he_full_v = _read_rgb_uint8(p_he)
                he_raw_v, _, _ = _crop_native_patch(he_full_v, self.cfg.patch_size, val_rng)
                he_u8 = _apply_he_slide_wb(p_he, he_full_v, he_raw_v)
                ov_s: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
                is_r = 0.0
                if overlap_edges_for_val:
                    for tries in range(6):
                        e_idx = ((vi * len(overlap_edges_for_val)) // n_val + tries * 7) % len(overlap_edges_for_val)
                        ov_s = _sample_physical_overlap_crop_pair(
                            overlap_edges_for_val[e_idx], self.cfg.patch_size, val_rng
                        )
                        if ov_s is not None:
                            is_r = 1.0
                            break
                if ov_s is None:
                    ov_s = _make_synthetic_vignette_overlap(tho_u8, val_rng)
                va_u8, vb_u8, H_ab = ov_s
                val_samples.append(
                    {
                        "unstained": _numpy_u8_to_m11(tho_u8),
                        "he": _numpy_u8_to_m11(he_u8),
                        "he_raw": _numpy_u8_to_m11(he_raw_v),
                        "overlap_a": _numpy_u8_to_m11(va_u8),
                        "overlap_b": _numpy_u8_to_m11(vb_u8),
                        "H_a_to_b": torch.from_numpy(H_ab),
                        "is_real_overlap": torch.tensor(is_r, dtype=torch.float32),
                    }
                )
        else:
            val_samples = [ds[i] for i in range(min(2, len(ds)))]
        val_batch = {
            k: torch.stack([s[k] for s in val_samples], dim=0)
            for k in val_samples[0].keys()
        }
        return loader, val_batch

    def _maybe_resume(self, resume_spec: str) -> None:
        ckpt_p = (self.ckpt_dir / "last.pt") if resume_spec == "auto" else Path(resume_spec)
        if not ckpt_p.is_file():
            return
        ckpt = torch.load(str(ckpt_p), map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["safe_state_dict"], strict=True)
        self.step = int(ckpt.get("step", 0))
        if "ema_safe_state_dict" in ckpt:
            ema_updates = int(ckpt.get("ema_num_updates", self.step))
            self.ema.load_safe_state_dict(ckpt["ema_safe_state_dict"], num_updates=ema_updates)
            self.ema.ema_model.to(self.device)
        if "optimizer_state_dict" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
        if self.r3gan_engine is not None and "r3gan_state_bundle" in ckpt:
            try:
                self.r3gan_engine.load_state_dict_bundle(ckpt["r3gan_state_bundle"])
            except Exception:
                pass
        if self.nce_mlp is not None and "nce_mlp_state_dict" in ckpt:
            try:
                self.nce_mlp.load_state_dict(ckpt["nce_mlp_state_dict"], strict=True)
            except RuntimeError:
                pass
        if self.opt_f is not None and "opt_f_state_dict" in ckpt:
            try:
                self.opt_f.load_state_dict(ckpt["opt_f_state_dict"])
            except Exception:
                pass
        if "best_val_score" in ckpt:
            bvs = float(ckpt["best_val_score"])
            if math.isfinite(bvs):
                self.best_val_score = bvs

    @staticmethod
    @torch.no_grad()
    def _inject_synthetic_heme_discs(
        x_m11: torch.Tensor,
        prob: float = 0.25,
    ) -> torch.Tensor:
        """Inject 1-2 realistic biconcave amber-red RBC discs into a fraction of training crops.

        Provides continuous active `L_heme` gradients for `v_theta` even on hemorrhage-free slides
        so anucleate erythrocytes natively suppress `C_H -> 0` and route to eosinophilic `C_E`.
        """
        if prob <= 0.0 or x_m11.ndim != 4:
            return x_m11
        bsz, _, h, w = x_m11.shape
        if min(h, w) < 32:
            return x_m11
        if float(torch.rand(1).item()) > float(prob):
            return x_m11

        x_aug = x_m11.clone()
        x01 = (x_aug * 0.5 + 0.5).clamp(0.0, 1.0)
        dev = x01.device
        yy = torch.arange(h, device=dev, dtype=torch.float32).view(h, 1)
        xx = torch.arange(w, device=dev, dtype=torch.float32).view(1, w)
        rim_rgb = torch.tensor([0.65, 0.41, 0.34], device=dev, dtype=torch.float32).view(3, 1, 1)
        ctr_rgb = torch.tensor([0.71, 0.52, 0.45], device=dev, dtype=torch.float32).view(3, 1, 1)

        n_aug = max(1, bsz // 4)
        margin = max(8, min(16, min(h, w) // 5))
        for bi in range(n_aug):
            n_discs = 1 if min(h, w) <= 64 else 2
            for _ in range(n_discs):
                cy = float(torch.empty(1).uniform_(margin, max(margin + 1, h - margin)).item())
                cx = float(torch.empty(1).uniform_(margin, max(margin + 1, w - margin)).item())
                rad = float(torch.empty(1).uniform_(4.5 if min(h, w) <= 64 else 5.2, 6.8).item())
                dist = torch.sqrt((yy - cy).pow(2) + (xx - cx).pow(2) + 1e-8)
                t_rim = (dist / max(rad, 1e-4)).clamp(0.0, 1.0)
                alpha = torch.sigmoid((rad - dist) * 2.5).unsqueeze(0)
                profile = (1.0 - t_rim) * 0.55 + 0.45
                col = rim_rgb * (1.0 - 0.35 * (1.0 - t_rim).unsqueeze(0)) + (
                    ctr_rgb - rim_rgb
                ) * (1.0 - profile).unsqueeze(0)
                x01[bi] = x01[bi] * (1.0 - alpha) + col * alpha
        return (x01 * 2.0 - 1.0).clamp(-1.0, 1.0)

    def _lr_scale(self, step: int) -> float:
        if self.use_wave5_r3gan:
            # Proven cosine-with-floor schedule (decay_start=0.35, floor=0.20, RESEARCH_WAVE5 §4)
            s = float(self.cfg.iters) * float(self.cfg.lr_decay_start)
            if float(step) < s or float(self.cfg.iters) <= s:
                return 1.0
            prog = min(1.0, max(0.0, (float(step) - s) / max(1.0, float(self.cfg.iters) - s)))
            floor = max(0.05, min(1.0, float(self.cfg.min_lr_ratio)))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
        warmup = min(100, max(1, self.cfg.iters // 10))
        if step < warmup:
            return max(0.05, float(step + 1) / float(warmup))
        prog = min(1.0, float(step - warmup) / float(max(1, self.cfg.iters - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _apply_step_lrs(self, step: int) -> Tuple[float, float]:
        scale = self._lr_scale(step - 1)
        lr_g = self.cfg.lr * scale
        lr_d = self.cfg.lr_d * scale
        decay_e_img = (self.cfg.e_img_decay_after > 0) and (step >= self.cfg.e_img_decay_after)
        for pg in self.optimizer.param_groups:
            gname = pg.get("group_name", "")
            mult = float(self.cfg.e_img_lr_mult) if (decay_e_img and gname == "e_img_early") else 1.0
            pg["lr"] = lr_g * mult
        if self.opt_f is not None:
            for pg in self.opt_f.param_groups:
                pg["lr"] = lr_g
        if self.r3gan_engine is not None:
            for pg in self.r3gan_engine.opt_d.param_groups:
                pg["lr"] = lr_d
            reg_every = max(1, int(self.cfg.r3_reg_every))
            lazy_c = float(reg_every) / float(reg_every + 1)
            for pg in self.r3gan_engine.opt_d_reg.param_groups:
                pg["lr"] = lr_d * lazy_c
        return lr_g, lr_d

    def _wave5_train_step(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        step: int,
        run_mvo: bool,
    ) -> Dict[str, float]:
        """Wave-5 Adversarial Foundation-Projected Stochastic Bridge training step (`v2`).

        Implements `RESEARCH_WAVE5_BRANCH1_TRACK_A.md` + `ARB-01..ARB-04`:
        - ZERO heuristic `build_ot_aligned_od_target` velocity regression;
        - `ARB-01`: Estimates detached native open-glass `i0_real` from RAW H&E (`he_raw`),
          re-renders fake `(C_H, C_E)` at `sg(i0_real)` and neutralizes real open glass to
          `sg(i0_real)` so `D` & `Kaiko` SWD have ZERO glass shot-noise or brightness shortcuts;
        - Step 1 (`D` update): Spatial-patch `R3GAN` (`Kaiko` Projected + `HaarWaveletHF` +
          `PatchGAN-s1`) on fresh stochastic draw `z_1`, with lazy Split-Space `R1/R2` every 8
          steps on dedicated `opt_d_reg` (`0` ViT double-backward);
        - Step 2 (`G` + `Fm` update): `Stage 1A` (`step <= d_burnin_iters`) freezes adversarial
          loss (`w_gan=0`) while calibrating `D`, `Fm`, `L_idt`, `L_SB-LP`, `L_heme`, `L_glass`
          (or freezing `G` & `G_ema` completely when warm-started via `--init-from`); `Stage 1B`
          linearly ramps `w_gan, w_swd_kaiko, w_mvo, w_div` over `adv_ramp_iters`; full step
          unifies `R3GAN + Kaiko Tissue-SWD (0.0 glass grad) + Deep-Pool2 PatchNCE + Identity-NCE
          + Shortcut + SB-LP + L_mvo (3x3 beta-NLL) + L_div (mode-seeking) + Heme/Glass/GI safety`.
        """
        assert self.r3gan_engine is not None and self.nce_mlp is not None and self.opt_f is not None
        assert compute_multilayer_patchnce is not None

        x_m11 = batch["unstained"].to(self.device, dtype=torch.float32)
        y_wb_m11 = batch["he"].to(self.device, dtype=torch.float32)
        y_raw_m11 = batch.get("he_raw", batch["he"]).to(self.device, dtype=torch.float32)
        bsz, _, h, w = x_m11.shape

        in_burnin = (self.cfg.d_burnin_iters > 0) and (step <= self.cfg.d_burnin_iters)
        warm_started = bool(self.cfg.init_from and Path(self.cfg.init_from).is_file())
        freeze_g_burnin = in_burnin and warm_started

        if in_burnin:
            adv_ramp = 0.0
        elif self.cfg.adv_ramp_iters > 0:
            adv_ramp = min(1.0, max(0.0, float(step - self.cfg.d_burnin_iters) / float(self.cfg.adv_ramp_iters)))
        else:
            adv_ramp = 1.0

        with torch.no_grad():
            if self.cfg.heme_aug_prob > 0.0 and not freeze_g_burnin:
                x_m11 = self._inject_synthetic_heme_discs(x_m11, prob=self.cfg.heme_aug_prob)
            cond = extract_physical_gland_conditioning(x_m11, mag=self.cfg.mag)
            y_wb_01 = (y_wb_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
            y_raw_01 = (y_raw_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
            ch_gt, ce_gt = deconvolve_ctump_od(y_wb_01, mag=self.cfg.mag)
            c1_gt = torch.cat([ch_gt.clamp(0.0, 2.05), ce_gt.clamp(0.0, 1.42)], dim=1)

            # ARB-01: Estimate detached native open-glass I0 & symmetric clean-glass neutralization
            fb_i0 = (0.617, 0.629, 0.623) if normalize_mag(self.cfg.mag) == "4X" else (0.706, 0.718, 0.706)
            i0_real = _estimate_native_i0_fallback(y_raw_01, fallback_i0=fb_i0)  # (B, 3, 1, 1)
            m_glass_real, m_tis_real = _compute_he_chromatic_tissue_mask(y_raw_01)
            y_real_for_d_01 = (1.0 - m_glass_real) * y_raw_01 + m_glass_real * i0_real
            y_real_for_d_m11 = (y_real_for_d_01 * 2.0 - 1.0).clamp(-1.0, 1.0)

            z1 = self.model.sample_latent(bsz, (h, w), device=self.device)
            z2 = self.model.sample_latent(bsz, (h, w), device=self.device)

        # Forward generator (2-NFE fresh stochastic draw z1) — detached for D step!
        if freeze_g_burnin:
            self.model.eval()
            with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                ctx_x = self.model.encode_context(cond)
                c1_eff, sigma_lat, base_var_od, traj = self.model.integrate_concentration(
                    cond, nfe=self.cfg.nfe, z_latent=z1, deterministic=False, ctx_feats=ctx_x, return_trajectory=True
                )
        else:
            self.model.train()
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                ctx_x = self.model.encode_context(cond)
                c1_eff, sigma_lat, base_var_od, traj = self.model.integrate_concentration(
                    cond, nfe=self.cfg.nfe, z_latent=z1, deterministic=False, ctx_feats=ctx_x, return_trajectory=True
                )

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            m_glass_x = cond["m_glass"].float()
            m_tis_x = cond["m_tissue"].float()
            m_lum_x = cond["m_lumen_clean"].float()
            tau_x = cond["tau_gate"].float()

            # ARB-01: Render fake H&E at detached native i0_real for D & Kaiko SWD (0 glass shortcut!)
            fake_for_d_m11 = self.model.bl_head.synthesize_from_conc(
                c1_eff[:, 0:1], c1_eff[:, 1:2], m_glass=m_glass_x, return_01=False, i0_override=i0_real
            )
            fake_wb_01 = self.model.bl_head.synthesize_from_conc(
                c1_eff[:, 0:1], c1_eff[:, 1:2], m_glass=m_glass_x, return_01=True, i0_override=None
            )
            fake_wb_m11 = (fake_wb_01 * 2.0 - 1.0).clamp(-1.0, 1.0)

        # ------------------------------------------------------------------
        # Step 1: Discriminator update (R3GAN + decoupled lazy R1/R2 every 8)
        # ------------------------------------------------------------------
        d_metrics = self.r3gan_engine.d_step(
            y_real_for_d_m11,
            fake_for_d_m11.detach(),
            step=step,
            grad_clip=max(1.0, float(self.cfg.grad_clip) * 5.0),
        )

        # ------------------------------------------------------------------
        # Step 2: Generator + PatchSampleMLP update
        # ------------------------------------------------------------------
        metrics: Dict[str, float] = {k: round(float(v), 5) for k, v in d_metrics.items()}
        metrics["adv_ramp"] = round(float(adv_ramp), 4)

        # 2a. Warm-started D/Fm burn-in: update ONLY Fm (keep G & G_ema 100% frozen!)
        if freeze_g_burnin:
            assert ctx_x is not None
            fk_x = [ctx_x["f_4a"].detach(), ctx_x["f_4b"].detach(), ctx_x["f_8"].detach(), ctx_x["f_16"].detach()]
            with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                fq_fake = self.model.encode_nce_features(fake_wb_m11.detach(), is_unstained=False)
            l_nce_bi, _ = compute_multilayer_patchnce(
                [f.detach() for f in fq_fake],
                fk_x,
                self.nce_mlp,
                m_tis_01=m_tis_x,
                num_patches=self.cfg.nce_num_patches,
                tissue_frac=self.cfg.nce_tissue_frac,
                tau=self.cfg.nce_tau,
                pool2_indices=(0, 1),
            )
            self.opt_f.zero_grad(set_to_none=True)
            l_nce_bi.backward()
            if self.cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.nce_mlp.parameters(), max_norm=self.cfg.grad_clip)
            self.opt_f.step()
            metrics["loss_nce"] = round(float(l_nce_bi.detach().item()), 5)
            metrics["loss_total"] = metrics["loss_nce"]
            metrics["in_burnin"] = 1.0
            return metrics

        # 2b. Adversarial R3GAN + Zero-Extra-ViT Tissue-Stratified Kaiko SWD (OPUS-CRIT-02 0.0 glass grad!)
        eff_w_gan = float(self.cfg.w_gan) * adv_ramp
        eff_w_swd = float(self.cfg.w_swd_kaiko) * adv_ramp
        if eff_w_gan > 0.0 or eff_w_swd > 0.0:
            l_adv_swd, g_adv_m = self.r3gan_engine.compute_g_adv_and_swd(
                y_real_for_d_m11,
                fake_for_d_m11,
                m_tis_fake_01=m_tis_x,
                m_tis_real_01=m_tis_real,
                lambda_adv=eff_w_gan,
                lambda_swd=eff_w_swd,
            )
            for k, v in g_adv_m.items():
                metrics[k] = round(float(v), 5)
        else:
            l_adv_swd = fake_for_d_m11.sum() * 0.0
            metrics["loss_g_adv"] = 0.0
            metrics["loss_g_swd"] = 0.0

        # 2c. Tissue-Prioritized Deep-Pool2 Multi-Layer PatchNCE (zero 1:1/1/2 raw taps!)
        assert ctx_x is not None
        fk_x = [ctx_x["f_4a"].detach(), ctx_x["f_4b"].detach(), ctx_x["f_8"].detach(), ctx_x["f_16"].detach()]
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            fq_fake = self.model.encode_nce_features(fake_wb_m11, is_unstained=False)
        l_nce, _ = compute_multilayer_patchnce(
            fq_fake,
            fk_x,
            self.nce_mlp,
            m_tis_01=m_tis_x,
            num_patches=self.cfg.nce_num_patches,
            tissue_frac=self.cfg.nce_tissue_frac,
            tau=self.cfg.nce_tau,
            pool2_indices=(0, 1),
        )

        # 2d. H&E Identity PatchNCE + Weak Beer-Lambert OD Identity Anchor (anchors E_img & bl_head from Step 1)
        n_idt = max(1, min(4, bsz // 2)) if bsz >= 2 else 1
        y_idt_m11 = y_wb_m11[:n_idt]
        c1_gt_idt = c1_gt[:n_idt]
        with torch.no_grad():
            m_gl_idt, m_tis_idt = _compute_he_chromatic_tissue_mask(y_wb_01[:n_idt])
            cond_idt = extract_physical_gland_conditioning(
                y_idt_m11, m_glass=m_gl_idt, m_tissue=m_tis_idt, mag=self.cfg.mag
            )
            # Zero erythrocyte gate on real H&E identity pass so stained Eosin isn't misread as dry heme
            cond_idt["m_rbc"] = torch.zeros_like(cond_idt["m_rbc"])
            cond_idt["delta_heme"] = torch.zeros_like(cond_idt["delta_heme"])
            cond_idt["r_heme"] = torch.zeros_like(cond_idt["r_heme"])
            cond_idt["phys_side"] = torch.cat(
                [
                    torch.zeros_like(m_tis_idt),
                    torch.zeros_like(m_tis_idt),
                    m_tis_idt,
                    cond_idt["m_lumen_clean"],
                    torch.zeros_like(m_tis_idt),
                ],
                dim=1,
            )
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            fk_idt_list = self.model.encode_nce_features(y_idt_m11, is_unstained=False)
            ctx_idt = {
                "f_4a": fk_idt_list[0],
                "f_4b": fk_idt_list[1],
                "f_8": fk_idt_list[2],
                "f_16": fk_idt_list[3],
            }
            c1_idt_hat, _, _ = self.model.integrate_concentration(
                cond_idt, nfe=self.cfg.nfe, deterministic=True, ctx_feats=ctx_idt
            )
            y_idt_hat_m11 = self.model.bl_head.synthesize_from_conc(
                c1_idt_hat[:, 0:1], c1_idt_hat[:, 1:2], m_glass=m_gl_idt, return_01=False
            )
            fq_idt_list = self.model.encode_nce_features(y_idt_hat_m11, is_unstained=False)

        l_idt_nce, _ = compute_multilayer_patchnce(
            fq_idt_list,
            [f.detach() for f in fk_idt_list],
            self.nce_mlp,
            m_tis_01=m_tis_idt,
            num_patches=self.cfg.nce_num_patches,
            tissue_frac=self.cfg.nce_tissue_frac,
            tau=self.cfg.nce_tau,
            pool2_indices=(0, 1),
        )
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            tau_idt = cond_idt["tau_gate"].float()
            l_idt_od = ((c1_idt_hat.float() - c1_gt_idt.float()).abs() * tau_idt).sum() / (
                tau_idt.sum() * 2.0
            ).clamp(min=1.0)
        l_idt = l_idt_nce + float(self.cfg.w_idt_od) * l_idt_od

        # 2e. Frans et al. (ICLR 2025) Shortcut Self-Consistency on trajectory (c_t0, z1)
        n_sc = max(1, min(4, bsz // 2)) if bsz >= 2 else 1
        c_t0_sc = traj["c_t0"][:n_sc].detach()
        cond_sc = {k: v[:n_sc] for k, v in cond.items()}
        ctx_sc = {k: v[:n_sc] for k, v in ctx_x.items()}
        z_sc = z1[:n_sc]
        d_sc = torch.full((n_sc,), 0.5, device=self.device, dtype=torch.float32)
        t_sc = torch.zeros((n_sc,), device=self.device, dtype=torch.float32)
        with torch.no_grad():
            self.ema.ema_model.eval()
            ctx_ema = self.ema.ema_model.encode_context(cond_sc)
            sig_ema, _ = self.ema.ema_model.predict_uncertainty_scales(cond_sc, ctx_feats=ctx_ema)
            v1_ema = (
                self.ema.ema_model.forward_velocity(
                    c_t0_sc, t_sc, d_sc, cond_sc, z_latent=z_sc, sigma_lat=sig_ema, ctx_feats=ctx_ema
                ).float()
                * tau_x[:n_sc]
            )
            c_mid_ema = F.relu(c_t0_sc.float() + 0.5 * v1_ema) * tau_x[:n_sc]
            v2_ema = (
                self.ema.ema_model.forward_velocity(
                    c_mid_ema, t_sc + 0.5, d_sc, cond_sc, z_latent=z_sc, sigma_lat=sig_ema, ctx_feats=ctx_ema
                ).float()
                * tau_x[:n_sc]
            )
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            v_2d_pred = (
                self.model.forward_velocity(
                    c_t0_sc, t_sc, 2.0 * d_sc, cond_sc, z_latent=z_sc, sigma_lat=sigma_lat[:n_sc], ctx_feats=ctx_sc
                ).float()
                * tau_x[:n_sc]
            )
        l_sc = compute_shortcut_self_consistency_loss(v_2d_pred, v1_ema, v2_ema, tau_gate=tau_x[:n_sc])

        # 2f. Low-Pass Kinetic & 16x16 Dry-Mass Transport Anchor (L_SB-LP, zero pixelwise heuristic bias!)
        l_sb_lp, sb_m = compute_sb_lowpass_kinetic_loss(
            c1_eff, cond["d_dry"], c1_gt, tau_gate=tau_x, velocities=traj["velocities"]
        )
        metrics.update(sb_m)

        # 2g. Ambiguity-Modulated Mode-Seeking Diversity (L_div, prevents R3GAN mc_var collapse!)
        eff_w_div = float(self.cfg.w_div) * adv_ramp
        if eff_w_div > 0.0:
            n_div = max(1, min(4, bsz // 2)) if bsz >= 2 else 1
            cond_div = {k: v[:n_div] for k, v in cond.items()}
            ctx_div = {k: v[:n_div].detach() for k, v in ctx_x.items()}
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                c1_z2, _, _ = self.model.integrate_concentration(
                    cond_div,
                    nfe=self.cfg.nfe,
                    z_latent=z2[:n_div],
                    sigma_lat=sigma_lat[:n_div],
                    base_var_od=base_var_od[:n_div],
                    deterministic=False,
                    ctx_feats=ctx_div,
                )
            l_div, div_m = compute_ambiguity_diversity_loss(
                c1_eff[:n_div],
                c1_z2,
                z1[:n_div],
                z2[:n_div],
                cond["opt_ambiguity"][:n_div],
                tau_x[:n_div],
            )
            metrics.update(div_m)
        else:
            l_div = c1_eff.sum() * 0.0
            metrics["loss_div"] = 0.0

        # 2h. Multi-View 3x3 Physical Overlap Equivariance & Decoupled beta-NLL Calibration (L_mvo)
        eff_w_mvo = float(self.cfg.w_mvo) * adv_ramp
        if run_mvo and eff_w_mvo > 0.0:
            n_mvo = max(1, min(4, bsz // 4)) if bsz >= 4 else 1
            ov_a = batch["overlap_a"][:n_mvo].to(self.device, dtype=torch.float32)
            ov_b = batch["overlap_b"][:n_mvo].to(self.device, dtype=torch.float32)
            H_ab = batch["H_a_to_b"][:n_mvo].to(self.device, dtype=torch.float32)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                post_a = self.model.sample_posterior_detailed(
                    ov_a, num_samples=self.cfg.mvo_train_samples, nfe=self.cfg.nfe
                )
                post_b = self.model.sample_posterior_detailed(
                    ov_b, num_samples=self.cfg.mvo_train_samples, nfe=self.cfg.nfe
                )
            l_mvo, mvo_m = compute_multiview_overlap_loss(
                mu_a=post_a["mean_conc"],
                var_a=post_a["od_epistemic_variance_map"],
                tau_a=post_a["tau_gate"],
                mu_b=post_b["mean_conc"],
                var_b=post_b["od_epistemic_variance_map"],
                tau_b=post_b["tau_gate"],
                H_a_to_b=H_ab,
                cal_weight=self.cfg.mvo_cal_weight,
                mc_var_a=post_a["mc_var_od"],
                mc_var_b=post_b["mc_var_od"],
                base_var_a=post_a["base_var_od"],
                base_var_b=post_b["base_var_od"],
                mc_cal_weight=self.cfg.mvo_mc_cal_weight,
                base_dominance_weight=self.cfg.mvo_base_dom_weight,
                mc_floor_weight=self.cfg.mvo_mc_floor_weight,
                num_mc_samples=self.cfg.mvo_train_samples,
                border_margin_px=4.0 if h >= 128 else 1.0,
            )
            metrics.update(mvo_m)
        else:
            l_mvo = c1_eff.sum() * 0.0

        # 2i. Clinical Safety Floor: Heme RBC Zero-Hematoxylin + Clean Glass/Stray-Light + GI/WRI
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            c_raw_x = traj["c_raw"].float()
            vh, ve = self.model.bl_head.effective_stain_vectors()
            l_heme = compute_heme_exclusion_loss(c_raw_x, delta_heme=cond["delta_heme"], m_rbc=cond["m_rbc"])
            l_gl_sl, gl_m = compute_glass_and_stray_light_loss(
                c_raw_x[:, 0:1],
                c_raw_x[:, 1:2],
                fake_wb_01,
                m_glass_x,
                m_lum_x,
                v_h=vh,
                v_e=ve,
            )
            l_gi, l_wri_h, gi_m = compute_gi_cytology_safety_loss(
                c1_eff, c1_gt, m_tissue=m_tis_x, m_lumen_clean=m_lum_x, mag=self.cfg.mag
            )
            metrics.update(gl_m)
            metrics.update(gi_m)

            loss_total = (
                l_adv_swd
                + float(self.cfg.w_nce) * l_nce
                + float(self.cfg.w_idt) * l_idt
                + float(self.cfg.w_shortcut) * l_sc
                + float(self.cfg.w_sb_lp) * l_sb_lp
                + eff_w_div * l_div
                + eff_w_mvo * l_mvo
                + float(self.cfg.w_heme) * l_heme
                + float(self.cfg.w_glass_stray) * l_gl_sl
                + float(self.cfg.w_gi) * l_gi
                + float(self.cfg.w_wri) * l_wri_h
            )

        if not bool(torch.isfinite(loss_total).all().item()):
            raise FloatingPointError(f"Non-finite Wave-5 Track A loss at step {step}: {metrics}")

        self.optimizer.zero_grad(set_to_none=True)
        self.opt_f.zero_grad(set_to_none=True)
        loss_total.backward()
        if self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.grad_clip)
            torch.nn.utils.clip_grad_norm_(self.nce_mlp.parameters(), max_norm=self.cfg.grad_clip)
        self.optimizer.step()
        self.opt_f.step()
        self.ema.update(self.model)

        metrics["loss_total"] = round(float(loss_total.detach().item()), 5)
        metrics["loss_nce"] = round(float(l_nce.detach().item()), 5)
        metrics["loss_idt"] = round(float(l_idt.detach().item()), 5)
        metrics["loss_shortcut"] = round(float(l_sc.detach().item()), 5)
        metrics["loss_mvo"] = round(float(l_mvo.detach().item()), 5)
        metrics["loss_heme"] = round(float(l_heme.detach().item()), 5)
        metrics["in_burnin"] = 1.0 if in_burnin else 0.0
        return metrics

    def _compute_microbatch_loss(
        self,
        batch: Dict[str, torch.Tensor],
        run_mvo: bool,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        x_m11 = batch["unstained"].to(self.device, dtype=torch.float32)
        y_m11 = batch["he"].to(self.device, dtype=torch.float32)
        bsz, _, h, w = x_m11.shape

        with torch.no_grad():
            if self.model.training and self.cfg.heme_aug_prob > 0.0:
                x_m11 = self._inject_synthetic_heme_discs(x_m11, prob=self.cfg.heme_aug_prob)
            cond = extract_physical_gland_conditioning(x_m11, mag=self.cfg.mag)
            y_01 = (y_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
            ch_gt, ce_gt = deconvolve_ctump_od(y_01, mag=self.cfg.mag)
            # Keep real H&E targets inside the exact reachable physical OD codomain of the head
            c1_gt = torch.cat([ch_gt.clamp(0.0, 2.05), ce_gt.clamp(0.0, 1.42)], dim=1)

            # Unbalanced Sinkhorn OT coupling (eps=0.04, tau=0.30) in OD/structure space
            if bsz >= 2:
                x_desc = extract_od_structure_descriptor(cond["c0_dry"], cond["m_tissue"], cond["m_lumen_clean"])
                mt_y = ((c1_gt[:, 0:1] + c1_gt[:, 1:2]) > 0.08).float()
                y_desc = extract_od_structure_descriptor(c1_gt, mt_y, None)
                rho_tis_x = cond["m_tissue"].mean(dim=(1, 2, 3))
                rho_lum_x = cond["m_lumen_clean"].mean(dim=(1, 2, 3))
                rho_tis_y = mt_y.mean(dim=(1, 2, 3))
                rho_lum_y = (1.0 - mt_y).mean(dim=(1, 2, 3)) * 0.2
                pi_idx, ot_weights, _ = self.loss_suite.coupler.couple_with_weights(
                    x_feat=x_desc,
                    y_feat=y_desc,
                    rho_tis_x=rho_tis_x,
                    rho_tis_y=rho_tis_y,
                    rho_lum_x=rho_lum_x,
                    rho_lum_y=rho_lum_y,
                )
                c1_coupled = c1_gt[pi_idx]
            else:
                c1_coupled = c1_gt
                ot_weights = torch.ones((bsz,), device=self.device, dtype=torch.float32)

            tau_gate = cond["tau_gate"]
            c0_dry = cond["c0_dry"] * tau_gate
            # Logit-normal flow time t in [1e-3, 1 - 1e-3] and latent draw z BEFORE target coupling
            t = torch.sigmoid(torch.randn((bsz,), device=self.device, dtype=torch.float32) * 0.8).clamp(1e-3, 1.0 - 1e-3)
            d_base = torch.full((bsz,), 1.0 / float(max(1, self.cfg.nfe)), device=self.device, dtype=torch.float32)
            z_lat = self.model.sample_latent(bsz, (h, w), device=self.device)

            # Build worm-free, bi-compartment, latent-coupled stochastic bridge endpoint c1_stoch(x, z)
            # guaranteeing non-zero d v_target / d z while preserving rose-pink stroma & goblet vacuoles!
            c1_aligned = build_ot_aligned_od_target(cond, c1_coupled, z_latent=z_lat)

        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            sigma_lat, base_var_od = self.model.predict_uncertainty_scales(cond)
            c_t, v_target = self.model.sample_bridge_state(
                c0_dry, c1_aligned, t, tau_gate=tau_gate, sigma_lat=sigma_lat
            )
            v_pred = self.model.forward_velocity(c_t, t, d_base, cond, z_latent=z_lat, sigma_lat=sigma_lat)

        # Shortcut Self-Consistency Branch (Frans et al. ICLR 2025) covering both d=0.5 (nfe=2) & d=1.0 (nfe=1)
        n_sc = max(1, min(8, bsz // 4)) if bsz >= 4 else 1
        d_choices = torch.tensor([0.25, 0.5], device=self.device, dtype=torch.float32)
        d_sc = d_choices[torch.randint(0, 2, (n_sc,), device=self.device)]
        t_sc = torch.rand((n_sc,), device=self.device, dtype=torch.float32) * (1.0 - 2.0 * d_sc).clamp(min=0.0)
        cond_sc = {k: v[:n_sc] for k, v in cond.items()}
        z_sc = z_lat[:n_sc]
        c_t_sc, _ = self.model.sample_bridge_state(
            c0_dry[:n_sc], c1_aligned[:n_sc], t_sc, tau_gate=tau_gate[:n_sc], sigma_lat=sigma_lat[:n_sc]
        )

        with torch.no_grad():
            self.ema.ema_model.eval()
            sig_ema, _ = self.ema.ema_model.predict_uncertainty_scales(cond_sc)
            v1_ema = (
                self.ema.ema_model.forward_velocity(c_t_sc, t_sc, d_sc, cond_sc, z_latent=z_sc, sigma_lat=sig_ema).float()
                * tau_gate[:n_sc].float()
            )
            c_mid = F.relu(c_t_sc.float() + d_sc.view(n_sc, 1, 1, 1) * v1_ema) * tau_gate[:n_sc].float()
            v2_ema = (
                self.ema.ema_model.forward_velocity(
                    c_mid, t_sc + d_sc, d_sc, cond_sc, z_latent=z_sc, sigma_lat=sig_ema
                ).float()
                * tau_gate[:n_sc].float()
            )

        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            v_2d_pred = (
                self.model.forward_velocity(
                    c_t_sc, t_sc, 2.0 * d_sc, cond_sc, z_latent=z_sc, sigma_lat=sigma_lat[:n_sc]
                ).float()
                * tau_gate[:n_sc].float()
            )

        # True t=0->1 rollout branches (zero c_t leakage!) for 4-scale 2D real-H&E SWD + morphology supervision
        n_roll = max(1, min(8, bsz // 4)) if bsz >= 4 else 1
        n_nfe1 = max(1, min(4, bsz // 8)) if bsz >= 8 else 1
        cond_roll = {k: v[:n_roll] for k, v in cond.items()}
        cond_nfe1 = {k: v[:n_nfe1] for k, v in cond.items()}
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            c1_roll_x, _, _ = self.model.integrate_concentration(
                cond_roll,
                nfe=self.cfg.nfe,
                z_latent=z_lat[:n_roll],
                sigma_lat=sigma_lat[:n_roll],
                base_var_od=base_var_od[:n_roll],
                deterministic=False,
            )
            c1_nfe1_x, _, _ = self.model.integrate_concentration(
                cond_nfe1,
                nfe=1,
                z_latent=z_lat[:n_nfe1],
                sigma_lat=sigma_lat[:n_nfe1],
                base_var_od=base_var_od[:n_nfe1],
                deterministic=False,
            )

        # Multi-View Physical Overlap Equivariance & Decoupled Posterior Calibration (L_mvo) at EXACT inference NFE!
        mvo_loss: Optional[torch.Tensor] = None
        mvo_metrics: Optional[Dict[str, float]] = None
        c1_rollout_all = c1_roll_x
        mt_rollout_all = cond_roll["m_tissue"]
        ml_rollout_all = cond_roll["m_lumen_clean"]
        tau_rollout_all = cond_roll["tau_gate"]
        c0_rollout_all = c0_dry[:n_roll]
        s_nuc_rollout_all = cond_roll["s_nuc"]
        d_dry_rollout_all = cond_roll["d_dry"]
        m_rbc_rollout_all = cond_roll["m_rbc"]
        dh_rollout_all = cond_roll["delta_heme"]
        if run_mvo:
            n_mvo = max(1, min(6, bsz // 4)) if bsz >= 4 else 1
            ov_a = batch["overlap_a"][:n_mvo].to(self.device, dtype=torch.float32)
            ov_b = batch["overlap_b"][:n_mvo].to(self.device, dtype=torch.float32)
            H_ab = batch["H_a_to_b"][:n_mvo].to(self.device, dtype=torch.float32)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                post_a = self.model.sample_posterior_detailed(
                    ov_a, num_samples=self.cfg.mvo_train_samples, nfe=self.cfg.nfe
                )
                post_b = self.model.sample_posterior_detailed(
                    ov_b, num_samples=self.cfg.mvo_train_samples, nfe=self.cfg.nfe
                )
            mvo_loss, mvo_metrics = compute_multiview_overlap_loss(
                mu_a=post_a["mean_conc"],
                var_a=post_a["od_epistemic_variance_map"],
                tau_a=post_a["tau_gate"],
                mu_b=post_b["mean_conc"],
                var_b=post_b["od_epistemic_variance_map"],
                tau_b=post_b["tau_gate"],
                H_a_to_b=H_ab,
                cal_weight=self.cfg.mvo_cal_weight,
                mc_var_a=post_a["mc_var_od"],
                mc_var_b=post_b["mc_var_od"],
                base_var_a=post_a["base_var_od"],
                base_var_b=post_b["base_var_od"],
                mc_cal_weight=self.cfg.mvo_mc_cal_weight,
                base_dominance_weight=self.cfg.mvo_base_dom_weight,
                mc_floor_weight=self.cfg.mvo_mc_floor_weight,
                num_mc_samples=self.cfg.mvo_train_samples,
                border_margin_px=4.0 if h >= 128 else 1.0,
            )
            # Couple MVO posterior means directly into 2D real-H&E distribution/morphology supervision
            # so L_mvo can NEVER collapse post_a/post_b toward zero or constant color!
            c1_rollout_all = torch.cat([c1_roll_x, post_a["mean_conc"], post_b["mean_conc"]], dim=0)
            mt_rollout_all = torch.cat([cond_roll["m_tissue"], post_a["m_tissue"], post_b["m_tissue"]], dim=0)
            with torch.no_grad():
                cond_ova = extract_physical_gland_conditioning(ov_a, mag=self.cfg.mag)
                cond_ovb = extract_physical_gland_conditioning(ov_b, mag=self.cfg.mag)
            ml_rollout_all = torch.cat(
                [cond_roll["m_lumen_clean"], cond_ova["m_lumen_clean"], cond_ovb["m_lumen_clean"]], dim=0
            )
            tau_rollout_all = torch.cat(
                [cond_roll["tau_gate"], post_a["tau_gate"].detach(), post_b["tau_gate"].detach()], dim=0
            )
            c0_rollout_all = torch.cat(
                [
                    c0_dry[:n_roll],
                    cond_ova["c0_dry"] * post_a["tau_gate"].detach(),
                    cond_ovb["c0_dry"] * post_b["tau_gate"].detach(),
                ],
                dim=0,
            )
            s_nuc_rollout_all = torch.cat([cond_roll["s_nuc"], cond_ova["s_nuc"], cond_ovb["s_nuc"]], dim=0)
            d_dry_rollout_all = torch.cat([cond_roll["d_dry"], cond_ova["d_dry"], cond_ovb["d_dry"]], dim=0)
            m_rbc_rollout_all = torch.cat([cond_roll["m_rbc"], cond_ova["m_rbc"], cond_ovb["m_rbc"]], dim=0)
            dh_rollout_all = torch.cat([cond_roll["delta_heme"], cond_ova["delta_heme"], cond_ovb["delta_heme"]], dim=0)

        # Strict FP32 Beer-Lambert reconstruction & unified Wave-4 Track A loss
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            t_view = t.float().view(bsz, 1, 1, 1)
            v_gated = v_pred.float() * tau_gate.float()
            c1_raw = F.relu(c_t.float() + (1.0 - t_view) * v_gated) * tau_gate.float()
            c1_hat = apply_nuclear_cytoplasmic_steric_exclusion(c1_raw) * tau_gate.float()
            pred_01 = self.model.bl_head.synthesize_from_conc(
                c1_hat[:, 0:1], c1_hat[:, 1:2], m_glass=cond["m_glass"].float(), return_01=True
            )
            vh, ve = self.model.bl_head.effective_stain_vectors()

            loss_total, metrics = self.loss_suite.compute_bridge_step_loss(
                v_gated=v_gated,
                v_target=v_target.float(),
                t=t.float(),
                c1_raw=c1_raw,
                c1_hat=c1_hat,
                c1_target=c1_coupled.float(),
                c0_dry=c0_dry.float(),
                pred_01=pred_01,
                m_tissue=cond["m_tissue"].float(),
                m_glass=cond["m_glass"].float(),
                m_lumen_clean=cond["m_lumen_clean"].float(),
                v_h=vh,
                v_e=ve,
                ot_weights=ot_weights,
                shortcut_v_2d=v_2d_pred,
                shortcut_v1_ema=v1_ema,
                shortcut_v2_ema=v2_ema,
                shortcut_tau_gate=tau_gate[:n_sc].float(),
                mvo_loss=mvo_loss,
                mvo_metrics=mvo_metrics,
                c1_rollout=c1_rollout_all,
                m_tissue_rollout=mt_rollout_all,
                m_lumen_rollout=ml_rollout_all,
                c0_dry_rollout=c0_rollout_all,
                c1_nfe1=c1_nfe1_x,
                m_tissue_nfe1=cond_nfe1["m_tissue"],
                m_lumen_nfe1=cond_nfe1["m_lumen_clean"],
                m_rbc=cond["m_rbc"].float(),
                delta_heme=cond["delta_heme"].float(),
                tau_rollout=tau_rollout_all,
                s_nuc_rollout=s_nuc_rollout_all,
                d_dry_rollout=d_dry_rollout_all,
                m_rbc_rollout=m_rbc_rollout_all,
                delta_heme_rollout=dh_rollout_all,
            )
            metrics["ot_weight_min"] = round(float(ot_weights.min().item()), 4)
            metrics["ot_weight_mean"] = round(float(ot_weights.mean().item()), 4)
        return loss_total, metrics

    @torch.no_grad()
    def run_validation(self, step: int) -> Dict[str, Any]:
        """Run K-sample posterior validation on EMA model, writing JSON summary & visual PNG."""
        eval_model = self.ema.ema_model
        eval_model.eval()
        x_val = self.val_batch["unstained"].to(self.device, dtype=torch.float32)
        ov_a = self.val_batch["overlap_a"].to(self.device, dtype=torch.float32)
        ov_b = self.val_batch["overlap_b"].to(self.device, dtype=torch.float32)
        H_ab = self.val_batch["H_a_to_b"].to(self.device, dtype=torch.float32)

        post = eval_model.sample_posterior_detailed(
            x_val,
            num_samples=self.cfg.num_posterior_samples,
            nfe=self.cfg.nfe,
            seed=self.cfg.seed,
        )
        post_a = eval_model.sample_posterior_detailed(
            ov_a, num_samples=self.cfg.num_posterior_samples, nfe=self.cfg.nfe, seed=self.cfg.seed + 11
        )
        post_b = eval_model.sample_posterior_detailed(
            ov_b, num_samples=self.cfg.num_posterior_samples, nfe=self.cfg.nfe, seed=self.cfg.seed + 23
        )

        post_nfe1 = eval_model.sample_posterior_detailed(
            x_val,
            num_samples=2,
            nfe=1,
            seed=self.cfg.seed + 5,
        )

        # Clean-glass zero-OD leak & stray-light OD ceiling compliance
        mg = post["m_glass"].float()
        mt = post["m_tissue"].float()
        mean_c = post["mean_conc"].float()
        mean_c1 = post_nfe1["mean_conc"].float()
        mt_sum = mt.sum().clamp(min=1.0)
        val_ch_mean = float(((mean_c[:, 0:1] * mt).sum() / mt_sum).item())
        val_ce_mean = float(((mean_c[:, 1:2] * mt).sum() / mt_sum).item())
        val_nfe1_ch_mean = float(((mean_c1[:, 0:1] * mt).sum() / mt_sum).item())
        val_nfe1_ce_mean = float(((mean_c1[:, 1:2] * mt).sum() / mt_sum).item())
        mc_var_t = post["samples_conc"].var(dim=1, unbiased=True).clamp(min=0.0)
        val_mc_var = float(((mc_var_t.mean(dim=1, keepdim=True) * mt).sum() / mt_sum).item())
        val_base_var = float(((post["base_var_od"].mean(dim=1, keepdim=True) * mt).sum() / mt_sum).item())
        val_base_to_mc_ratio = round(val_base_var / max(val_mc_var, 1e-8), 3)
        glass_od_leak = float((((mean_c[:, 0:1] + mean_c[:, 1:2]) * mg).sum() / mg.sum().clamp(min=1.0)).item())

        # Morphological & H&E compartment realism telemetry (pink stroma balance & Hessian WRI)
        tau_v = post["tau_gate"].float()
        tis_sel = tau_v > 0.35
        if int(tis_sel.sum().item()) >= 16:
            ch_t_v = mean_c[:, 0:1][tis_sel]
            ce_t_v = mean_c[:, 1:2][tis_sel]
            val_pink_stroma_frac = float(((ce_t_v > ch_t_v) & (ce_t_v > 0.08)).float().mean().item())
            val_nuc_frac = float(((ch_t_v > 0.30) & (ch_t_v > 0.5 * ce_t_v)).float().mean().item())
        else:
            val_pink_stroma_frac = 0.0
            val_nuc_frac = 0.0
        vmax_wri = torch.zeros_like(mean_c[:, 0:1])
        for sig_w in (1.5, 2.5, 3.5):
            u_w = _gaussian_blur_2d(mean_c[:, 0:1], sigma=sig_w)
            l1_w, l2_w, _, _ = compute_2d_hessian_eigenvalues(u_w, sigma=sig_w)
            swap = l1_w.abs() > l2_w.abs()
            a1 = torch.where(swap, l2_w, l1_w)
            a2 = torch.where(swap, l1_w, l2_w)
            rb = a1.abs() / (a2.abs() + 1e-6)
            s2 = a1 * a1 + a2 * a2
            v_w = (a2 < 0.0).float() * torch.exp(-(rb * rb) / 0.5) * (1.0 - torch.exp(-s2 / (2.0 * 0.12 * 0.12)))
            vmax_wri = torch.maximum(vmax_wri, v_w)
        val_wri = float(((vmax_wri * mt).sum() / mt_sum).item())
        val_lumen_clean_frac = float((post["m_lumen_clean"].float() > 0.35).float().mean().item())

        od_rgb = eval_model.bl_head.conc_to_rgb_od(mean_c[:, 0:1], mean_c[:, 1:2], m_glass=mg, apply_ceiling=True)
        ceil_t = torch.tensor(STRAY_LIGHT_OD_CEILING, device=od_rgb.device, dtype=torch.float32).view(1, 3, 1, 1)
        max_ceil_excess = float(F.relu(od_rgb - ceil_t).max().item())

        # Cross-view overlap equivariance & uncertainty calibration rank correlation
        mu_a_w, valid_w = warp_perspective_3x3_torch(post_a["mean_conc"], H_ab, border_margin_px=2.0)
        var_a_w, _ = warp_perspective_3x3_torch(post_a["od_epistemic_variance_map"], H_ab, border_margin_px=2.0)
        tau_a_w, _ = warp_perspective_3x3_torch(post_a["tau_gate"], H_ab, border_margin_px=2.0)
        m_ov = (valid_w * tau_a_w * post_b["tau_gate"]).clamp(0.0, 1.0)

        err_map = (mu_a_w - post_b["mean_conc"]).abs().mean(dim=1, keepdim=True)
        var_map = 0.5 * (var_a_w + post_b["od_epistemic_variance_map"]).mean(dim=1, keepdim=True)
        ov_mae = float(((err_map * m_ov).sum() / m_ov.sum().clamp(min=1.0)).item())
        ov_sel = (m_ov > 0.5).cpu().numpy()
        spearman = _spearman_rank_corr(var_map.cpu().numpy()[ov_sel], err_map.cpu().numpy()[ov_sel])

        panel_path = self.panel_dir / f"step_{step:06d}.png"
        _save_validation_panel(panel_path, x_val, post)

        summary: Dict[str, Any] = {
            "step": int(step),
            "mag": self.cfg.mag,
            "nfe": int(self.cfg.nfe),
            "num_posterior_samples": int(self.cfg.num_posterior_samples),
            "overlap_source": self.overlap_source,
            "mean_hallucination_risk": round(float(post["hallucination_risk_score"].mean().item()), 5),
            "mean_od_epistemic_var": round(float(post["od_epistemic_variance_map"].mean().item()), 6),
            "val_mc_var_mean": round(val_mc_var, 6),
            "val_base_var_mean": round(val_base_var, 6),
            "val_base_to_mc_ratio": val_base_to_mc_ratio,
            "val_ch_mean": round(val_ch_mean, 5),
            "val_ce_mean": round(val_ce_mean, 5),
            "val_nfe1_ch_mean": round(val_nfe1_ch_mean, 5),
            "val_nfe1_ce_mean": round(val_nfe1_ce_mean, 5),
            "val_pink_stroma_frac": round(val_pink_stroma_frac, 5),
            "val_nuc_frac": round(val_nuc_frac, 5),
            "val_worm_ridge_index": round(val_wri, 5),
            "val_lumen_clean_frac": round(val_lumen_clean_frac, 5),
            "glass_od_leak": round(glass_od_leak, 6),
            "stray_light_max_excess": round(max_ceil_excess, 6),
            "overlap_od_mae": round(ov_mae, 5),
            "var_error_spearman": round(spearman, 5),
            "panel_file": panel_path.name,
        }
        with (self.out_dir / "val_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary

    @staticmethod
    def _compute_best_checkpoint_score(
        metrics: Dict[str, Any],
        val_summary: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Selection score balancing overlap MAE, glass leak, and uncertainty calibration rank."""
        if val_summary is not None:
            mae = float(val_summary["overlap_od_mae"])
            leak = float(val_summary["glass_od_leak"])
            spearman = max(0.0, float(val_summary.get("var_error_spearman", 0.0)))
            return mae + leak - 0.10 * spearman
        return float(metrics.get("loss_total", float("inf")))

    def save_checkpoints(
        self,
        step: int,
        metrics: Dict[str, Any],
        val_summary: Optional[Dict[str, Any]] = None,
        *,
        save_best_only: bool = False,
    ) -> None:
        score = self._compute_best_checkpoint_score(metrics, val_summary)
        is_best = score <= self.best_val_score
        if is_best:
            self.best_val_score = score

        weights_ckpt = build_safe_checkpoint(
            self.model,
            self.ema,
            step=step,
            cfg=self.cfg,
            metrics=val_summary if val_summary is not None else metrics,
            include_optimizer=False,
            best_val_score=self.best_val_score,
        )
        if not save_best_only:
            full_ckpt = build_safe_checkpoint(
                self.model,
                self.ema,
                step=step,
                cfg=self.cfg,
                metrics=metrics,
                optimizer=self.optimizer,
                include_optimizer=True,
                best_val_score=self.best_val_score,
                r3gan_bundle=(self.r3gan_engine.state_dict_bundle() if self.r3gan_engine is not None else None),
                nce_mlp=self.nce_mlp,
                opt_f=self.opt_f,
            )
            _atomic_torch_save(full_ckpt, self.ckpt_dir / "last.pt")
            _atomic_torch_save(weights_ckpt, self.ckpt_dir / f"safe_weights_step_{step:06d}.pt")

        if is_best:
            _atomic_torch_save(weights_ckpt, self.ckpt_dir / "best_safe_weights.pt")

    def train(self) -> Dict[str, Any]:
        """Run the full training loop and return final summary metrics."""
        t0 = time.perf_counter()
        with (self.out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(asdict(self.cfg), f, indent=2)

        metrics_log_path = self.out_dir / "train_metrics.jsonl"
        data_iter = iter(self.train_loader)
        last_metrics: Dict[str, float] = {}
        last_val: Optional[Dict[str, Any]] = None

        self.model.train()
        t_log_win = time.perf_counter()
        steps_in_win = 0
        while self.step < self.cfg.iters:
            self.step += 1
            steps_in_win += 1
            lr_now, lr_d_now = self._apply_step_lrs(self.step)
            run_mvo = (self.cfg.mvo_every > 0) and (self.step % self.cfg.mvo_every == 0)

            if self.use_wave5_r3gan:
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)
                accum_metrics = self._wave5_train_step(batch, step=self.step, run_mvo=run_mvo)
                accum_metrics["lr_d"] = round(lr_d_now, 7)
            else:
                self.optimizer.zero_grad(set_to_none=True)
                accum_metrics = {}
                for micro in range(max(1, self.cfg.grad_accum)):
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        data_iter = iter(self.train_loader)
                        batch = next(data_iter)

                    loss_mb, mb_metrics = self._compute_microbatch_loss(batch, run_mvo=(run_mvo and micro == 0))
                    if not bool(torch.isfinite(loss_mb).all().item()):
                        raise FloatingPointError(f"Non-finite Track A loss at step {self.step}: {mb_metrics}")

                    (loss_mb / float(max(1, self.cfg.grad_accum))).backward()
                    for k, v in mb_metrics.items():
                        accum_metrics[k] = accum_metrics.get(k, 0.0) + float(v) / float(max(1, self.cfg.grad_accum))

                if self.cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.grad_clip)
                self.optimizer.step()
                self.ema.update(self.model)

            last_metrics = {k: round(v, 5) for k, v in accum_metrics.items()}
            last_metrics["step"] = float(self.step)
            last_metrics["lr"] = round(lr_now, 7)

            if self.step % max(1, self.cfg.log_every) == 0 or self.step == self.cfg.iters:
                dt_win = max(1e-6, time.perf_counter() - t_log_win)
                last_metrics["sec_per_step"] = round(dt_win / float(max(1, steps_in_win)), 4)
                with metrics_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(last_metrics) + "\n")
                t_log_win = time.perf_counter()
                steps_in_win = 0

            # Bug A3 fix: always run fresh validation before saving checkpoints (even when
            # save_every is not a multiple of val_every) AND evaluate best_safe_weights.pt on every
            # validation step so best_safe_weights never freezes on an early stale step!
            do_save = (self.cfg.save_every > 0 and self.step % self.cfg.save_every == 0) or (self.step == self.cfg.iters)
            do_val = (self.cfg.val_every > 0 and self.step % self.cfg.val_every == 0) or do_save
            if do_val:
                last_val = self.run_validation(self.step)
                self.model.train()

            if do_save:
                self.save_checkpoints(self.step, last_metrics, val_summary=last_val, save_best_only=False)
            elif do_val:
                self.save_checkpoints(self.step, last_metrics, val_summary=last_val, save_best_only=True)

        elapsed_s = round(time.perf_counter() - t0, 3)
        return {
            "status": "ok",
            "steps_completed": int(self.step),
            "elapsed_s": elapsed_s,
            "device": str(self.device),
            "amp_enabled": self.amp_enabled,
            "amp_dtype": str(self.amp_dtype),
            "overlap_source": self.overlap_source,
            "last_metrics": last_metrics,
            "val_summary": last_val,
            "out_dir": str(self.out_dir),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Track A CLI argument parser (discoverable by `train_tournament.py`)."""
    parser = argparse.ArgumentParser(description="Track A Overlap-Equivariant Stochastic Flow Bridge Trainer")
    parser.add_argument("--config", type=str, default="", help="Optional path to configs/track_a_stochastic_bridge.yaml")
    parser.add_argument("--data-root", type=str, default=None, help="Root directory containing 10X/4X slides")
    parser.add_argument(
        "--cohort-manifest",
        "--manifest",
        "--patient-manifest",
        dest="cohort_manifest",
        type=str,
        default=None,
        help="Path to ctup_cohort_manifest.json",
    )
    parser.add_argument("--overlap-manifest", type=str, default=None, help="Path to 3x3 physical overlap edges manifest")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for checkpoints & logs")
    parser.add_argument("--mag", type=str, default=None, choices=["4X", "10X"], help="Magnification calibration")
    parser.add_argument("--arch-version", type=str, default=None, choices=["v1", "v2"], help="Bridge architecture version (v2=Wave-5, v1=legacy)")
    parser.add_argument("--iters", type=int, default=None, help="Total optimizer iterations")
    parser.add_argument("--d-burnin-iters", type=int, default=None, help="Stage-1A D/Fm burn-in steps before adversarial G ramp")
    parser.add_argument("--adv-ramp-iters", type=int, default=None, help="Stage-1B linear adversarial weight ramp steps")
    parser.add_argument("--lr-d", type=float, default=None, help="Discriminator AdamW learning rate (TTUR)")
    parser.add_argument("--disc-backbone", type=str, default=None, help="Orthogonal frozen PFM discriminator backbone (kaiko_vitb8)")
    parser.add_argument("--disc-mock-backbone", action="store_true", help="Use tiny offline mock discriminator backbone")
    parser.add_argument("--init-from", type=str, default=None, help="Warm-start model weights from parent checkpoint (Stage 2B polish)")
    parser.add_argument("--freeze-uncertainty-head", action="store_true", help="Freeze uncertainty_head during Stage 2B polish")
    parser.add_argument("--wiseft-blend", type=str, default=None, help="Run Stage-3 stateless WiSE-FT blend: 'parent.pt,child.pt,out.pt'")
    parser.add_argument("--legacy-v1-ot", action="store_true", help="Disable Wave-5 R3GAN and run legacy Wave-4 heuristic OT mode")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-step microbatch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--patch-size", type=int, default=None, help="Native 1:1 sensor crop size")
    parser.add_argument("--base-ch", type=int, default=None, help="Base channel width of OverlapStochasticBridgeNet")
    parser.add_argument("--latent-ch", type=int, default=None, help="Gaussian latent channel width")
    parser.add_argument("--nfe", type=int, default=None, help="Shortcut ODE/Bridge NFE steps per sample (1..4)")
    parser.add_argument("--num-posterior-samples", type=int, default=None, help="Validation posterior draws K (4..8)")
    parser.add_argument("--mvo-train-samples", type=int, default=None, help="Posterior draws K during L_mvo training")
    parser.add_argument("--mvo-every", type=int, default=None, help="Apply L_mvo overlap loss every N steps")
    parser.add_argument("--bridge-sigma", type=float, default=None, help="Brownian bridge diffusion scale")
    parser.add_argument("--ot-eps", type=float, default=None, help="Unbalanced Sinkhorn entropy regularization")
    parser.add_argument("--ot-tau", type=float, default=None, help="Unbalanced Sinkhorn marginal relaxation tau")
    parser.add_argument("--w-vel", type=float, default=None, help="Weight on stochastic UOT-CFM velocity loss")
    parser.add_argument("--w-shortcut", type=float, default=None, help="Weight on Shortcut self-consistency loss")
    parser.add_argument("--w-od-dist", type=float, default=None, help="Weight on 4-scale 2D Patch-SWD & OD dist loss")
    parser.add_argument("--w-morph", type=float, default=None, help="Weight on anti-worm Hessian & stromal floor loss")
    parser.add_argument("--w-heme", type=float, default=None, help="Weight on intrinsic erythrocyte heme exclusion loss")
    parser.add_argument("--w-macro", type=float, default=None, help="Weight on coarse gland envelope correlation loss")
    parser.add_argument("--w-glass-stray", type=float, default=None, help="Weight on glass zero-OD & stray-light guard")
    parser.add_argument("--w-mvo", type=float, default=None, help="Weight on 3x3 multi-view overlap loss")
    parser.add_argument("--heme-aug-prob", type=float, default=None, help="Probability of synthetic RBC heme disc batch aug")
    parser.add_argument("--lr", type=float, default=None, help="AdamW peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay")
    parser.add_argument("--grad-clip", type=float, default=None, help="Global gradient norm clip")
    parser.add_argument("--ema-decay", type=float, default=None, help="EMA target decay for Shortcut consistency")
    parser.add_argument("--save-every", type=int, default=None, help="Save safe checkpoints every N steps")
    parser.add_argument("--val-every", type=int, default=None, help="Run K-sample validation every N steps")
    parser.add_argument("--log-every", type=int, default=None, help="Append JSONL metrics every N steps")
    parser.add_argument("--amp-dtype", type=str, default=None, choices=["auto", "bf16", "fp32"])
    parser.add_argument("--use-checkpoint", action="store_true", help="Enable activation gradient checkpointing")
    parser.add_argument("--num-workers", type=int, default=None, help="PyTorch DataLoader worker count")
    parser.add_argument("--no-precache-ram", action="store_true", help="Disable shared-mmap RAM precaching")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cuda", "cpu"])
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'auto' to resume last.pt")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 2-step synthetic CPU smoke test (<3s)")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> TrackATrainConfig:
    parser = build_arg_parser()
    ns = parser.parse_args(argv)

    cfg_dict: Dict[str, Any] = asdict(TrackATrainConfig())
    if ns.config:
        cfg_dict.update(load_track_a_yaml_config(ns.config))
        cfg_dict["config"] = str(ns.config)

    cli_fields = (
        "data_root",
        "cohort_manifest",
        "overlap_manifest",
        "out_dir",
        "mag",
        "arch_version",
        "iters",
        "d_burnin_iters",
        "adv_ramp_iters",
        "lr_d",
        "disc_backbone",
        "init_from",
        "wiseft_blend",
        "batch_size",
        "grad_accum",
        "patch_size",
        "base_ch",
        "latent_ch",
        "nfe",
        "num_posterior_samples",
        "mvo_train_samples",
        "mvo_every",
        "bridge_sigma",
        "ot_eps",
        "ot_tau",
        "w_vel",
        "w_shortcut",
        "w_od_dist",
        "w_morph",
        "w_heme",
        "w_macro",
        "w_glass_stray",
        "w_mvo",
        "heme_aug_prob",
        "lr",
        "weight_decay",
        "grad_clip",
        "ema_decay",
        "save_every",
        "val_every",
        "log_every",
        "amp_dtype",
        "num_workers",
        "seed",
        "device",
        "resume",
    )
    for field_name in cli_fields:
        val = getattr(ns, field_name)
        if val is not None:
            cfg_dict[field_name] = val

    if ns.use_checkpoint:
        cfg_dict["use_checkpoint"] = True
    if ns.no_precache_ram:
        cfg_dict["precache_ram"] = False
    if ns.disc_mock_backbone:
        cfg_dict["disc_mock_backbone"] = True
    if ns.freeze_uncertainty_head:
        cfg_dict["freeze_uncertainty_head"] = True
    if ns.legacy_v1_ot:
        cfg_dict["arch_version"] = "v1"
        cfg_dict["use_wave5_r3gan"] = False
        cfg_dict["use_heuristic_ot_target"] = True
    if ns.smoke_test:
        cfg_dict["smoke_test"] = True
    return TrackATrainConfig(**cfg_dict)


def run_training(
    *,
    config: Optional[Dict[str, Any]] = None,
    out_dir: str = "./track_a_runs",
    smoke_test: bool = False,
    iters: Optional[int] = None,
    steps: Optional[int] = None,
    batch_size: Optional[int] = None,
    data_root: Optional[str] = None,
    cohort_manifest: Optional[str] = None,
    overlap_manifest: Optional[str] = None,
    resume: Optional[str] = None,
    seed: Optional[int] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Programmatic entrypoint invoked by `train_tournament.py` preserving all YAML hyperparameters."""
    cfg_dict: Dict[str, Any] = asdict(TrackATrainConfig())
    if isinstance(config, dict) and config:
        cfg_dict.update(_yaml_dict_to_config_overrides(config))
    cfg_dict["out_dir"] = str(out_dir)
    cfg_dict["smoke_test"] = bool(smoke_test)
    eff_iters = iters if iters is not None else steps
    if eff_iters is not None:
        cfg_dict["iters"] = int(eff_iters)
    if batch_size is not None:
        cfg_dict["batch_size"] = int(batch_size)
    if data_root:
        cfg_dict["data_root"] = str(data_root)
    if cohort_manifest:
        cfg_dict["cohort_manifest"] = str(cohort_manifest)
    if overlap_manifest:
        cfg_dict["overlap_manifest"] = str(overlap_manifest)
    if resume:
        cfg_dict["resume"] = str(resume)
    if seed is not None:
        cfg_dict["seed"] = int(seed)
    if device:
        cfg_dict["device"] = str(device)
    trainer = TrackATrainer(TrackATrainConfig(**cfg_dict))
    return trainer.train()


def run_smoke_test(
    *,
    config: Optional[Dict[str, Any]] = None,
    out_dir: str = "./track_a_smoke",
    steps: int = 2,
    batch_size: int = 2,
    seed: int = 2026,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Fast deterministic CPU/GPU smoke-test hook invoked by `train_tournament.py --smoke-test`."""
    return run_training(
        config=config,
        out_dir=out_dir,
        smoke_test=True,
        iters=max(1, min(2, int(steps))),
        batch_size=max(2, min(2, int(batch_size))),
        seed=int(seed),
        device=str(device),
    )


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    cfg = parse_args(argv)
    if cfg.wiseft_blend:
        parts = [p.strip() for p in str(cfg.wiseft_blend).split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError("--wiseft-blend expects 'parent.pt,child.pt,out.pt'")
        out = blend_wise_ft_track_a(parts[0], parts[1], parts[2])
        summary = {
            "status": "ok",
            "mode": "wiseft_blend",
            "out_path": parts[2],
            "metrics": out.get("metrics", {}),
        }
        print(json.dumps(summary, indent=2))
        return summary
    trainer = TrackATrainer(cfg)
    summary = trainer.train()
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
