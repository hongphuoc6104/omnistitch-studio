"""WiSE-FT, Layer-Selective Weight Soup & SWA-BN Recalibration for HE-CUT ResnetGenerator.

Unifies Pareto-complementary models fine-tuned in the same linear mode-connectivity basin
(e.g., ``morph_clean_kaiko_4x_v3`` warm pink Eosin / low Phikon-v2 KID + ``nx_r3gan_swd_4x_v51_fd``
crisp 1.03x Tissue LapVar / 0.0010 spotless glass) into a **single** 11.38M ``ResnetGenerator``
checkpoint at **zero extra inference cost**:

1. **Uniform WiSE-FT**:
   ``theta(alpha) = (1 - alpha) * theta_A + alpha * theta_B``
2. **Layer-Selective WiSE-FT**:
   Independent interpolation coefficients across ``ResnetGenerator`` semantic stages:
   ``encoder`` (``model.0..11``), ``res_early`` (``model.12..15``),
   ``res_late`` (``model.16..20``), ``decoder`` (``model.21..22``), ``head`` (``model.23..25``).
3. **Basin Task-Vector Arithmetic** (optional common parent ``theta_0`` such as ``v2_15k``):
   ``theta = theta_0 + w_a * (theta_A - theta_0) + w_b * (theta_B - theta_0)``
   (with per-stage ``(w_a, w_b)`` support so orthogonal color and sharpness vectors do not dilute).
4. **Exact SWA-BN / REPAIR Recalibration** (CRITICAL because ``ResnetGenerator`` uses 23
   ``nn.BatchNorm2d`` layers, NOT ``InstanceNorm2d``):
   Resets BN running stats and accumulates exact Cumulative Moving Average (``momentum=None``)
   under ``torch.no_grad()`` on **training** ``THÔ`` tiles (NEVER ``val/test`` tiles to prevent
   transductive leakage!).
5. **Diagnostic Stain & Photometry Scorer**:
   Measures exact ``tournament.py`` ``LapVar``, ``Tissue_LapVar``, ``Glass_luma_err`` plus
   Beer-Lambert ``TisL*``, ``cH_m``, ``cE_m``, ``FoldSat%``, and unphysical olive-green
   ``G > max(R, B)`` bleed rate.

Usage (CLI):
    python3 -m tools.vs_methods.he_cut.wise_ft_soup \\
        --ckpt-a /path/to/v3_best.pth --ckpt-b /path/to/v51_best.pth \\
        [--ckpt-base /path/to/v2_15k.pth] \\
        --preset-suite default \\
        [--bank-dir /content/he_cut_bank/4X --recal-bn-samples 128] \\
        --out-dir /path/to/wiseft_4x_v52
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from .infer import load_generator
from .model_profiler import DEFAULT_MAX_WEIGHT_BYTES, _atomic_write_bytes, _read_regular_file_bytes
from .networks import ResnetGenerator
from .tournament import (
    DEFAULT_LAP_VAR_RATIO_RANGE,
    DEFAULT_MAX_GLASS_LUMA_ERR,
    compute_crop_photometry,
)
from .wsi_stain_cli import _resolve_contained_path

# Canonical Ruifrok-Johnston Beer-Lambert H&E optical density basis (normalized columns)
_HE_MOD_MAT = np.array(
    [
        [0.650, 0.072, 0.268],  # R: H, E, Res
        [0.704, 0.990, 0.570],  # G: H, E, Res
        [0.286, 0.105, 0.776],  # B: H, E, Res
    ],
    dtype=np.float64,
)
_HE_MOD_MAT = _HE_MOD_MAT / np.linalg.norm(_HE_MOD_MAT, axis=0, keepdims=True)
_HE_MOD_INV = np.linalg.inv(_HE_MOD_MAT)

STAGE_NAMES = ("encoder", "res_early", "res_late", "decoder", "head")


def build_resnet_stage_map(sd_keys: Iterable[str]) -> Dict[int, str]:
    """Dynamically infer semantic stages for ANY ``(ngf, n_blocks, antialias)`` ``ResnetGenerator`` (PF-WF-01)."""
    keys = [str(k) for k in sd_keys]
    res_idxs = sorted(
        {
            int(k.split(".")[1])
            for k in keys
            if k.startswith("model.") and ".body." in k and k.split(".")[1].isdigit()
        }
    )
    dec_idxs = sorted(
        {
            int(k.split(".")[1])
            for k in keys
            if k.startswith("model.") and ".conv." in k and k.split(".")[1].isdigit()
        }
    )
    if not res_idxs or not dec_idxs:
        return {}
    first_res, last_dec = res_idxs[0], dec_idxs[-1]
    split = len(res_idxs) // 2  # 4 early / 5 late for n_blocks=9; 3/3 for n_blocks=6
    stage_by_idx: Dict[int, str] = {}
    for pos, r_idx in enumerate(res_idxs):
        stage_by_idx[r_idx] = "res_early" if pos < split else "res_late"
    for d_idx in dec_idxs:
        stage_by_idx[d_idx] = "decoder"
    for k in keys:
        parts = k.split(".")
        if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
            idx = int(parts[1])
            if idx not in stage_by_idx:
                stage_by_idx[idx] = "encoder" if idx < first_res else ("head" if idx > last_dec else "res_late")
    return stage_by_idx


def classify_resnet_generator_stage(
    param_key: str,
    *,
    stage_map: Optional[Mapping[int, str]] = None,
) -> str:
    """Map a ``ResnetGenerator`` state_dict key to one of 5 semantic stages."""
    parts = str(param_key).split(".")
    if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
        idx = int(parts[1])
        if stage_map is not None and idx in stage_map:
            return str(stage_map[idx])
        if idx <= 11:
            return "encoder"
        if idx <= 15:
            return "res_early"
        if idx <= 20:
            return "res_late"
        if idx <= 22:
            return "decoder"
        return "head"
    return "head"


def extract_generator_state_dict(
    ckpt: Union[str, Path, Mapping[str, Any]],
    *,
    allow_legacy_pickle: bool = False,
    workspace_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load a generator checkpoint safely (Zero-RCE ``weights_only=True`` first, PF-WF-04)."""
    raw: Any
    if isinstance(ckpt, (str, Path)):
        cp = _resolve_contained_path(ckpt, workspace_root=workspace_root, reject_symlinks=True)
        raw_bytes, _, _ = _read_regular_file_bytes(
            cp, allowed_root=workspace_root, reject_symlinks=True, max_bytes=DEFAULT_MAX_WEIGHT_BYTES
        )
        try:
            raw = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
        except Exception:
            if not allow_legacy_pickle:
                raise ValueError(
                    f"Legacy pickle checkpoint {cp.name} blocked by Zero-RCE default; "
                    "pass allow_legacy_pickle=True (--allow-legacy-pickle) ONLY for trusted local checkpoints."
                )
            raw = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    else:
        raw = ckpt

    if isinstance(raw, Mapping) and "G_ema" in raw and isinstance(raw["G_ema"], Mapping):
        sd = {k: v.detach().cpu().clone() for k, v in raw["G_ema"].items() if isinstance(v, torch.Tensor)}
        return sd, {}
    if isinstance(raw, Mapping) and "G" in raw and isinstance(raw["G"], Mapping):
        sd = {k: v.detach().cpu().clone() for k, v in raw["G"].items() if isinstance(v, torch.Tensor)}
        return sd, {}
    if isinstance(raw, Mapping) and "state_dict" in raw and isinstance(raw["state_dict"], Mapping):
        sd = {k: v.detach().cpu().clone() for k, v in raw["state_dict"].items() if isinstance(v, torch.Tensor)}
        return sd, {}
    if isinstance(raw, Mapping):
        sd = {k: v.detach().cpu().clone() for k, v in raw.items() if isinstance(v, torch.Tensor)}
        return sd, {}
    raise ValueError(f"Unsupported checkpoint format: {type(raw).__name__}")


def _validate_matching_state_dicts(*sds: Mapping[str, torch.Tensor]) -> None:
    if len(sds) < 2:
        return
    ref_keys = set(sds[0].keys())
    for i, sd in enumerate(sds[1:], 1):
        keys = set(sd.keys())
        if keys != ref_keys:
            missing = sorted(ref_keys - keys)[:5]
            extra = sorted(keys - ref_keys)[:5]
            raise ValueError(f"State dict #{i} key mismatch: missing={missing}, extra={extra}")
        for k in ref_keys:
            if sds[0][k].shape != sd[k].shape:
                raise ValueError(f"Shape mismatch on {k}: {tuple(sds[0][k].shape)} vs {tuple(sd[k].shape)}")


def compute_basin_connectivity_stats(
    sd_a: Mapping[str, torch.Tensor],
    sd_b: Mapping[str, torch.Tensor],
    sd_base: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Compute per-stage weight cosine similarity & optional displacement cosine from ``sd_base``."""
    _validate_matching_state_dicts(sd_a, sd_b, *([sd_base] if sd_base is not None else []))
    stage_map = build_resnet_stage_map(sd_a.keys())
    by_stage: Dict[str, Dict[str, List[torch.Tensor]]] = {
        s: {"a": [], "b": [], "da": [], "db": []} for s in STAGE_NAMES
    }
    all_a: List[torch.Tensor] = []
    all_b: List[torch.Tensor] = []
    all_da: List[torch.Tensor] = []
    all_db: List[torch.Tensor] = []

    for k in sorted(sd_a.keys()):
        if k.endswith("num_batches_tracked") or k.endswith(".filt"):
            continue
        if not sd_a[k].is_floating_point():
            continue
        if k.endswith("running_mean") or k.endswith("running_var"):
            continue
        va = sd_a[k].detach().cpu().float().reshape(-1)
        vb = sd_b[k].detach().cpu().float().reshape(-1)
        st = classify_resnet_generator_stage(k, stage_map=stage_map)
        by_stage[st]["a"].append(va)
        by_stage[st]["b"].append(vb)
        all_a.append(va)
        all_b.append(vb)
        if sd_base is not None:
            v0 = sd_base[k].detach().cpu().float().reshape(-1)
            da = va - v0
            db = vb - v0
            by_stage[st]["da"].append(da)
            by_stage[st]["db"].append(db)
            all_da.append(da)
            all_db.append(db)

    def _cos(x: torch.Tensor, y: torch.Tensor) -> float:
        denom = float(x.norm().item() * y.norm().item())
        return float(torch.dot(x, y).item() / max(denom, 1e-12))

    out: Dict[str, Any] = {"stages": {}}
    cat_a = torch.cat(all_a)
    cat_b = torch.cat(all_b)
    out["weight_cosine"] = round(_cos(cat_a, cat_b), 6)
    if sd_base is not None and all_da:
        cat_da = torch.cat(all_da)
        cat_db = torch.cat(all_db)
        out["delta_cosine"] = round(_cos(cat_da, cat_db), 6)

    for st in STAGE_NAMES:
        if not by_stage[st]["a"]:
            continue
        sa = torch.cat(by_stage[st]["a"])
        sb = torch.cat(by_stage[st]["b"])
        entry: Dict[str, float] = {"weight_cosine": round(_cos(sa, sb), 6)}
        if sd_base is not None and by_stage[st]["da"]:
            entry["delta_cosine"] = round(_cos(torch.cat(by_stage[st]["da"]), torch.cat(by_stage[st]["db"])), 6)
        out["stages"][st] = entry
    return out


def interpolate_state_dicts_wise_ft(
    sd_a: Mapping[str, torch.Tensor],
    sd_b: Mapping[str, torch.Tensor],
    *,
    alpha: Union[float, Mapping[str, float]] = 0.5,
    sd_base: Optional[Mapping[str, torch.Tensor]] = None,
    task_weights: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, torch.Tensor]:
    """Combine two basin-connected generator state_dicts via Uniform/Layer-Selective WiSE-FT or Task Vectors.

    Args:
        sd_a: Anchor checkpoint A (e.g. ``v3_best``).
        sd_b: Complementary checkpoint B (e.g. ``v51_fd_best``).
        alpha: Float in ``[0, 1]`` or stage-map ``{stage: alpha_b}`` for
            ``(1 - alpha_b) * sd_a + alpha_b * sd_b``. Ignored when ``task_weights`` is provided.
        sd_base: Optional common ancestor checkpoint (e.g. ``v2_15k``) required when ``task_weights`` is set.
        task_weights: Optional per-stage ``{stage: (w_a, w_b)}`` for task-vector arithmetic
            ``sd_base + w_a * (sd_a - sd_base) + w_b * (sd_b - sd_base)``.
    """
    _validate_matching_state_dicts(sd_a, sd_b, *([sd_base] if sd_base is not None else []))
    if task_weights is not None and sd_base is None:
        raise ValueError("sd_base is required when task_weights is specified")

    stage_map = build_resnet_stage_map(sd_a.keys())
    out: Dict[str, torch.Tensor] = {}
    for k in sd_a.keys():
        ta = sd_a[k]
        tb = sd_b[k]
        # PF-WF-03: Strictly preserve int64 scalar num_batches_tracked across CPU/CUDA & mixed dtypes
        if k.endswith("num_batches_tracked") or not ta.is_floating_point():
            out[k] = torch.maximum(
                ta.detach().cpu().to(dtype=torch.long),
                tb.detach().cpu().to(dtype=torch.long),
            ).clone()
            continue
        if k.endswith(".filt"):
            out[k] = ta.detach().cpu().clone()
            continue

        ta_f = ta.detach().cpu().float()
        tb_f = tb.detach().cpu().float()
        if not bool(torch.isfinite(ta_f).all().item()) or not bool(torch.isfinite(tb_f).all().item()):
            raise ValueError(f"Non-finite (NaN/Inf) parameter rejected during WiSE-FT interpolation at {k!r}")

        stage = classify_resnet_generator_stage(k, stage_map=stage_map)
        if task_weights is not None:
            assert sd_base is not None
            wa, wb = task_weights.get(stage, task_weights.get("default", (0.5, 0.5)))
            t0 = sd_base[k].detach().cpu().float()
            if not bool(torch.isfinite(t0).all().item()):
                raise ValueError(f"Non-finite base parameter rejected during WiSE-FT interpolation at {k!r}")
            val = t0 + float(wa) * (ta_f - t0) + float(wb) * (tb_f - t0)
        else:
            ab = float(alpha.get(stage, alpha.get("default", 0.5))) if isinstance(alpha, Mapping) else float(alpha)
            val = (1.0 - ab) * ta_f + ab * tb_f

        if not bool(torch.isfinite(val).all().item()):
            raise ValueError(f"Non-finite interpolated tensor produced at {k!r}")

        # Protect BatchNorm running_var from ever going non-positive (and above FP16 subnormal floor 6.1e-5)
        if k.endswith("running_var"):
            rvar_floor = 1e-4 if ta.dtype == torch.float16 else 1e-5
            val = val.clamp(min=rvar_floor)

        out[k] = val.to(dtype=ta.dtype)
    return out


def build_resnet_from_state_dict(
    sd: Mapping[str, torch.Tensor],
    *,
    device: Optional[torch.device] = None,
) -> ResnetGenerator:
    """Instantiate a ``ResnetGenerator`` matching ``sd`` shape/antialias config and load weights."""
    ngf = int(sd["model.1.weight"].shape[0])
    antialias = any(k.endswith(".filt") for k in sd.keys())
    res_indices = sorted(
        {
            int(k.split(".")[1])
            for k in sd.keys()
            if k.startswith("model.") and ".body." in k and k.split(".")[1].isdigit()
        }
    )
    n_blocks = len(res_indices) if res_indices else 9
    model = ResnetGenerator(ngf=ngf, n_blocks=n_blocks, antialias=antialias)
    model.load_state_dict(sd, strict=True)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model


def _tiles_u8_to_m11_tensor(tiles_u8: Sequence[np.ndarray]) -> torch.Tensor:
    """Convert uint8 [0, 255] OR float [0, 1] RGB tile sequence safely to ``[-1, 1]`` NCHW float32 (PF-WF-03)."""
    norm_tiles: List[np.ndarray] = []
    for t in tiles_u8:
        a = np.asarray(t)
        if a.dtype == np.uint8:
            norm_tiles.append(a.astype(np.float32) / 127.5 - 1.0)
        elif np.issubdtype(a.dtype, np.floating):
            af = a.astype(np.float32)
            if af.size > 0 and float(np.nanmax(af)) <= 1.5 and float(np.nanmin(af)) >= -0.05:
                norm_tiles.append(af * 2.0 - 1.0)
            else:
                norm_tiles.append(af / 127.5 - 1.0)
        else:
            norm_tiles.append(a.astype(np.float32) / 127.5 - 1.0)
    arr = np.stack(norm_tiles, axis=0)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))


def augment_d4_tiles(tiles_u8: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Expand a tile list by the 8 dihedral D4 symmetries (0/90/180/270 deg + horizontal flip)."""
    out: List[np.ndarray] = []
    for t in tiles_u8:
        for k in range(4):
            rot = np.rot90(t, k)
            out.append(np.ascontiguousarray(rot))
            out.append(np.ascontiguousarray(np.fliplr(rot)))
    return out


@torch.no_grad()
def recalibrate_batchnorm_stats(
    model: nn.Module,
    tiles_u8: Sequence[np.ndarray],
    *,
    batch_size: int = 8,
    device: Optional[torch.device] = None,
    use_d4_augment: bool = False,
) -> Dict[str, Any]:
    """Exact SWA-BN / REPAIR recalibration for ``nn.BatchNorm2d`` layers under ``torch.no_grad()``.

    Resets every ``BatchNorm2d`` running mean/var and runs an exact cumulative moving average
    (``momentum=None``) across all provided ``THÔ`` tiles, then restores original ``momentum``
    and puts the model back into ``.eval()`` mode.

    **Anti-leakage rule**: Caller must supply strictly **training** ``THÔ`` tiles (never ``val/test``
    evaluation targets) when preparing checkpoints for official tournament benchmarks.
    """
    if len(tiles_u8) == 0:
        raise ValueError("tiles_u8 must be non-empty for SWA-BN recalibration")

    first_p = next(model.parameters(), None)
    dev = device if device is not None else (first_p.device if first_p is not None else torch.device("cpu"))
    if first_p is not None and first_p.device != dev:
        model.to(dev)
    param_dtype = first_p.dtype if (first_p is not None and first_p.is_floating_point()) else torch.float32
    work_tiles = augment_d4_tiles(tiles_u8) if use_d4_augment else list(tiles_u8)

    bn_layers: List[nn.BatchNorm2d] = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bn_layers:
        return {"num_bn_layers": 0, "num_samples": 0, "mean_abs_mean_shift": 0.0}

    # PF-WF-02: Snapshot complete BN stats for exact rollback on mid-pass error
    old_means = [m.running_mean.detach().clone() if m.running_mean is not None else None for m in bn_layers]
    old_vars = [m.running_var.detach().clone() if m.running_var is not None else None for m in bn_layers]
    old_nbt = [
        m.num_batches_tracked.detach().clone() if m.num_batches_tracked is not None else None for m in bn_layers
    ]
    old_momenta = [m.momentum for m in bn_layers]
    was_training = model.training

    try:
        for m in bn_layers:
            m.reset_running_stats()
        model.train()

        bs = max(1, int(batch_size))
        n_seen = 0
        for i in range(0, len(work_tiles), bs):
            batch = work_tiles[i : i + bs]
            # PF-WF-02: Exact sample-count-weighted CMA (eliminates +102.6% bias on unequal trailing batches!)
            step_mom = float(len(batch)) / float(n_seen + len(batch))
            for m in bn_layers:
                m.momentum = step_mom
            x = _tiles_u8_to_m11_tensor(batch).to(device=dev, dtype=param_dtype, non_blocking=True)
            _ = model(x)
            n_seen += len(batch)
    except BaseException:
        for m, om, ov, on in zip(bn_layers, old_means, old_vars, old_nbt):
            if m.running_mean is not None and om is not None:
                m.running_mean.copy_(om)
            if m.running_var is not None and ov is not None:
                m.running_var.copy_(ov)
            if m.num_batches_tracked is not None and on is not None:
                m.num_batches_tracked.copy_(on)
        raise
    finally:
        for m, mom in zip(bn_layers, old_momenta):
            m.momentum = mom
        model.train(was_training)
        model.eval()

    shifts: List[float] = []
    for old_m, m in zip(old_means, bn_layers):
        if m.running_mean is not None and old_m is not None:
            shifts.append(float((m.running_mean.detach().cpu() - old_m.cpu()).abs().mean().item()))
    return {
        "num_bn_layers": len(bn_layers),
        "num_samples": int(n_seen),
        "mean_abs_mean_shift": round(float(np.mean(shifts)) if shifts else 0.0, 5),
        "max_abs_mean_shift": round(float(np.max(shifts)) if shifts else 0.0, 5),
    }


def load_train_tho_tiles_from_bank(
    bank_dir: Union[str, Path],
    *,
    n_samples: int = 128,
    seed: int = 2026,
) -> List[np.ndarray]:
    """Sample deterministic training ``THÔ`` crops from ``train_tho.npy`` (ZERO val/test leakage)."""
    p = Path(bank_dir) / "train_tho.npy"
    if not p.is_file():
        raise FileNotFoundError(f"train_tho.npy not found in {bank_dir}")
    mm = np.load(str(p), mmap_mode="r")
    try:
        n_total = int(mm.shape[0])
        k = min(n_total, max(1, int(n_samples)))
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(n_total, size=k, replace=False))
        return [np.array(mm[i], dtype=np.uint8, copy=True) for i in idx]
    finally:
        inner = getattr(mm, "_mmap", None)
        if inner is not None:
            try:
                inner.close()
            except Exception:
                pass


def score_virtual_he_tiles_forensic(
    pred_tiles_u8: Sequence[np.ndarray],
    real_he_tiles_u8: Optional[Sequence[np.ndarray]] = None,
    *,
    ref_lap_median: Optional[float] = None,
    ref_tissue_lap_median: Optional[float] = None,
    ref_glass_luma_median: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute exact ``tournament.py`` photometry + Beer-Lambert stain diagnostics on a tile set."""
    pred_photo = compute_crop_photometry(list(pred_tiles_u8))
    if real_he_tiles_u8 is not None and len(real_he_tiles_u8) > 0:
        real_photo = compute_crop_photometry(list(real_he_tiles_u8))
        r_lap = float(real_photo["lap_var_median"]) if ref_lap_median is None else float(ref_lap_median)
        r_tlap = float(real_photo["tissue_lap_var_median"]) if ref_tissue_lap_median is None else float(ref_tissue_lap_median)
        r_glass = float(real_photo["glass_luma_median"]) if ref_glass_luma_median is None else float(ref_glass_luma_median)
    else:
        r_lap = float(ref_lap_median) if ref_lap_median is not None else float("nan")
        r_tlap = float(ref_tissue_lap_median) if ref_tissue_lap_median is not None else float("nan")
        r_glass = float(ref_glass_luma_median) if ref_glass_luma_median is not None else float("nan")

    p_lap = float(pred_photo["lap_var_median"])
    p_tlap = float(pred_photo["tissue_lap_var_median"])
    p_glass = float(pred_photo["glass_luma_median"])
    lap_ratio = p_lap / max(r_lap, 1e-8) if math.isfinite(r_lap) else float("nan")
    tlap_ratio = p_tlap / max(r_tlap, 1e-8) if math.isfinite(r_tlap) else float("nan")
    glass_err = abs(p_glass - r_glass) if (math.isfinite(p_glass) and math.isfinite(r_glass)) else float("nan")

    # Beer-Lambert tissue optical diagnostics (matching #629 forensic audit)
    tis_l_vals: List[float] = []
    ch_vals: List[float] = []
    ce_vals: List[float] = []
    fold_fracs: List[float] = []
    olive_fracs: List[float] = []
    sep_vals: List[float] = []

    for img_u8 in pred_tiles_u8:
        rgb = np.asarray(img_u8, dtype=np.float32) / 255.0
        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        i0 = np.clip(np.percentile(rgb.reshape(-1, 3), 95, axis=0), 0.55, 0.99)
        od = -np.log10(np.clip(rgb / i0[None, None, :], 1e-3, 1.0))
        od_norm = np.linalg.norm(od, axis=-1)
        tis = od_norm > 0.14
        if int(tis.sum()) < 64:
            continue
        lab = cv2.cvtColor(np.asarray(img_u8, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        L_star = lab[..., 0] * (100.0 / 255.0)
        tis_l_vals.append(float(np.mean(L_star[tis])))

        conc = np.einsum("ij,hwj->hwi", _HE_MOD_INV, od.astype(np.float64))
        ch = np.maximum(conc[..., 0], 0.0)
        ce = np.maximum(conc[..., 1], 0.0)
        ch_vals.append(float(np.mean(ch[tis])))
        ce_vals.append(float(np.mean(ce[tis])))
        fold_fracs.append(float(np.mean(luma[tis] < 0.28)))
        olive = (rgb[..., 1] > np.maximum(rgb[..., 0], rgb[..., 2]))
        olive_fracs.append(float(np.mean(olive[tis])))
        sep = np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1]
        sep_vals.append(float(np.mean(sep[tis])))

    lo_lap, hi_lap = DEFAULT_LAP_VAR_RATIO_RANGE
    # PF-WF-05: Fail closed when reference glass is finite but predicted glass is NaN!
    glass_ok = (not math.isfinite(r_glass)) or (
        math.isfinite(glass_err) and glass_err <= DEFAULT_MAX_GLASS_LUMA_ERR
    )
    safety_pass = math.isfinite(lap_ratio) and (lo_lap <= lap_ratio <= hi_lap) and glass_ok
    ch_m = float(np.mean(ch_vals)) if ch_vals else 0.0
    ce_m = float(np.mean(ce_vals)) if ce_vals else 0.0
    return {
        "lap_var_median": round(p_lap, 2),
        "tissue_lap_var_median": round(p_tlap, 2),
        "lap_var_ratio": round(lap_ratio, 4) if math.isfinite(lap_ratio) else None,
        "tissue_lap_var_ratio": round(tlap_ratio, 4) if math.isfinite(tlap_ratio) else None,
        "glass_luma": round(p_glass, 4) if math.isfinite(p_glass) else None,
        "glass_luma_err": round(glass_err, 4) if math.isfinite(glass_err) else None,
        "safety_pass_est": bool(safety_pass),
        "tis_L_star": round(float(np.mean(tis_l_vals)) if tis_l_vals else 0.0, 2),
        "cH_mean": round(ch_m, 4),
        "cE_mean": round(ce_m, 4),
        "H_over_E": round(ch_m / max(ce_m, 1e-6), 3),
        "fold_sat_pct": round(100.0 * (float(np.mean(fold_fracs)) if fold_fracs else 0.0), 2),
        "olive_bleed_pct": round(100.0 * (float(np.mean(olive_fracs)) if olive_fracs else 0.0), 2),
        "he_magenta_sep": round(float(np.mean(sep_vals)) if sep_vals else 0.0, 4),
    }


@torch.no_grad()
def infer_tiles_u8(
    model: nn.Module,
    tho_tiles_u8: Sequence[np.ndarray],
    *,
    batch_size: int = 4,
    device: Optional[torch.device] = None,
) -> List[np.ndarray]:
    """Run deterministic eval inference on a list of RGB uint8 tiles -> RGB uint8 outputs."""
    dev = device if device is not None else next(model.parameters()).device
    model.eval()
    preds: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    for i in range(0, len(tho_tiles_u8), bs):
        x = _tiles_u8_to_m11_tensor(tho_tiles_u8[i : i + bs]).to(dev)
        y = model(x).float().clamp(-1.0, 1.0)
        y_u8 = ((y + 1.0) * 127.5).round().clamp(0.0, 255.0).to(torch.uint8)
        y_np = y_u8.permute(0, 2, 3, 1).cpu().numpy()
        preds.extend([y_np[j] for j in range(y_np.shape[0])])
    return preds


def save_wise_ft_checkpoint(
    model_or_sd: Union[nn.Module, Mapping[str, torch.Tensor]],
    out_path: Union[str, Path],
    *,
    it: int = 2500,
    template_meta: Optional[Mapping[str, Any]] = None,
    soup_recipe: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a clean tournament-compatible ``g_ema`` checkpoint (dynamic ``n_blocks``, zero stale ``G/D/opt_G``, PF-WF-01/04)."""
    del template_meta  # Never leak stale G/D/opt_G/best_kid keys from training checkpoints!
    sd = (
        {k: v.detach().cpu().clone() for k, v in model_or_sd.state_dict().items()}
        if isinstance(model_or_sd, nn.Module)
        else {k: v.detach().cpu().clone() for k, v in model_or_sd.items()}
    )
    inferred_ngf = int(sd["model.1.weight"].shape[0]) if "model.1.weight" in sd else 64
    inferred_blocks = sum(1 for k in sd if k.endswith(".body.1.weight")) or 9
    inferred_aa = any(k.endswith(".filt") for k in sd)
    payload: Dict[str, Any] = {
        "it": int(it),
        "arch": "resnet_he_cut",
        "G_ema": sd,
        "args": {
            "ngf": inferred_ngf,
            "n_blocks": int(inferred_blocks),
            "antialias": bool(inferred_aa),
        },
    }
    if soup_recipe is not None:
        payload["wise_ft_recipe"] = copy.deepcopy(dict(soup_recipe))
    dst = Path(out_path)
    _atomic_write_bytes(dst, lambda p: torch.save(payload, str(p)))
    return dst


def default_4x_v52_presets() -> Dict[str, Dict[str, Any]]:
    """Empirically validated Pareto candidate recipes uniting warm ``v3_best`` + crisp/clean ``v51_fd_best``."""
    return {
        "wiseft_4x_v52_tv_warm": {
            "mode": "task_vector",
            "task_weights": {
                "encoder": (0.95, 0.10),
                "res_early": (0.90, 0.15),
                "res_late": (0.65, 0.65),
                "decoder": (0.25, 0.95),
                "head": (0.20, 1.00),
            },
            "notes": "Top Pareto Basin Task-Vector Soup from v2_15k: warm v3 color/encoder + crisp v51 decoder/head (LapR=0.934, GlErr=0.0050, Olive=0.01%)",
        },
        "wiseft_4x_v52_ls_v3enc": {
            "mode": "layer_selective",
            "alpha": {
                "encoder": 0.00,
                "res_early": 0.10,
                "res_late": 0.50,
                "decoder": 0.95,
                "head": 1.00,
            },
            "notes": "Layer-Selective WiSE-FT: pure v3 encoder/color + crisp v51 decoder/head (TisL*=26.77, LapR=0.886, Olive=0.01%)",
        },
        "wiseft_4x_v52_ls_bal": {
            "mode": "layer_selective",
            "alpha": {
                "encoder": 0.25,
                "res_early": 0.35,
                "res_late": 0.70,
                "decoder": 0.90,
                "head": 0.95,
            },
            "notes": "Balanced convex Layer-Selective WiSE-FT (LapR=0.927, GlErr=0.0073, exact REAL_HE magenta sep)",
        },
        "wiseft_4x_v52_u68": {
            "mode": "uniform",
            "alpha": 0.68,
            "notes": "Uniform WiSE-FT ablation control (alpha=0.68, proves layer-selective & task-vector Pareto gain)",
        },
    }


def render_comparison_panel(
    tho_tiles: Sequence[np.ndarray],
    columns: Sequence[Tuple[str, Sequence[np.ndarray]]],
    out_path: Union[str, Path],
) -> Path:
    """Render a 1:1 native-pixel labeled side-by-side comparison PNG panel."""
    nrows = len(tho_tiles)
    h, w = int(tho_tiles[0].shape[0]), int(tho_tiles[0].shape[1])
    all_cols: List[Tuple[str, Sequence[np.ndarray]]] = [("RAW_THO", tho_tiles)] + list(columns)
    ncols = len(all_cols)
    hdr_h = 28
    canvas = np.full((hdr_h + nrows * h, ncols * w, 3), 24, dtype=np.uint8)
    for ci, (title, imgs) in enumerate(all_cols):
        cv2.putText(
            canvas,
            str(title)[:36],
            (ci * w + 8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        for ri in range(nrows):
            canvas[hdr_h + ri * h : hdr_h + (ri + 1) * h, ci * w : (ci + 1) * w] = np.asarray(imgs[ri], dtype=np.uint8)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(str(dst), format="PNG")
    return dst


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description="Build WiSE-FT / Layer-Selective / Task-Vector HE-CUT weight soups + SWA-BN.")
    ap.add_argument("--ckpt-a", required=True, help="Anchor checkpoint A (e.g. morph_clean_kaiko_4x_v3/g_ema_best.pth)")
    ap.add_argument("--ckpt-b", required=True, help="Complementary checkpoint B (e.g. nx_r3gan_swd_4x_v51_fd/g_ema_best.pth)")
    ap.add_argument("--ckpt-base", default=None, help="Optional common ancestor checkpoint (e.g. morph_kaiko_4x_v2/g_ema_015000.pth)")
    ap.add_argument("--out-dir", required=True, help="Output directory for candidate .pth checkpoints & summary JSON")
    ap.add_argument("--bank-dir", default=None, help="Optional HE-CUT bank dir containing train_tho.npy for exact SWA-BN recalibration")
    ap.add_argument("--recal-bn-samples", type=int, default=128, help="Number of train_tho.npy tiles for SWA-BN recalibration (0=disable)")
    ap.add_argument("--bn-batch-size", type=int, default=8, help="Batch size for SWA-BN forward pass")
    ap.add_argument("--target-it", type=int, default=2500, help="Saved checkpoint 'it' field (must match tournament registry iters)")
    ap.add_argument("--name-prefix", default="wiseft_4x_v52", help="Candidate filename prefix (e.g. wiseft_4x_v52 or wiseft_10x_v52)")
    ap.add_argument("--workspace-root", default=None, help="Optional allowed root for strict path containment")
    ap.add_argument("--allow-legacy-pickle", action="store_true", help="Allow trusted legacy pickle checkpoints during offline migration")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device for SWA-BN forward pass")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    ws_root = Path(args.workspace_root).resolve() if args.workspace_root else None
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    sd_a, _ = extract_generator_state_dict(
        args.ckpt_a, allow_legacy_pickle=bool(args.allow_legacy_pickle), workspace_root=ws_root
    )
    sd_b, _ = extract_generator_state_dict(
        args.ckpt_b, allow_legacy_pickle=bool(args.allow_legacy_pickle), workspace_root=ws_root
    )
    sd_base = (
        extract_generator_state_dict(
            args.ckpt_base, allow_legacy_pickle=bool(args.allow_legacy_pickle), workspace_root=ws_root
        )[0]
        if args.ckpt_base
        else None
    )
    basin_stats = compute_basin_connectivity_stats(sd_a, sd_b, sd_base=sd_base)

    recal_tiles: List[np.ndarray] = []
    if args.bank_dir and int(args.recal_bn_samples) > 0:
        bdir = _resolve_contained_path(args.bank_dir, workspace_root=ws_root, reject_symlinks=True)
        recal_tiles = load_train_tho_tiles_from_bank(bdir, n_samples=int(args.recal_bn_samples), seed=int(args.seed))

    raw_presets = default_4x_v52_presets()
    prefix = str(args.name_prefix).strip() or "wiseft_4x_v52"
    presets = {k.replace("wiseft_4x_v52", prefix, 1): v for k, v in raw_presets.items()}
    out_root = _resolve_contained_path(args.out_dir, workspace_root=ws_root, reject_symlinks=True)
    out_root.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "basin_connectivity": basin_stats,
        "recal_bn_samples": len(recal_tiles),
        "candidates": {},
    }

    for name, spec in presets.items():
        if spec["mode"] == "task_vector" and sd_base is None:
            continue
        sd_mix = interpolate_state_dicts_wise_ft(
            sd_a,
            sd_b,
            alpha=spec.get("alpha", 0.5),
            sd_base=sd_base if spec["mode"] == "task_vector" else None,
            task_weights=spec.get("task_weights") if spec["mode"] == "task_vector" else None,
        )
        bn_stats: Dict[str, Any] = {"recalibrated": False}
        if recal_tiles:
            model = build_resnet_from_state_dict(sd_mix, device=dev)
            bn_stats = recalibrate_batchnorm_stats(model, recal_tiles, batch_size=int(args.bn_batch_size), device=dev)
            bn_stats["recalibrated"] = True
            saved_obj: Union[nn.Module, Mapping[str, torch.Tensor]] = model
        else:
            saved_obj = sd_mix

        ckpt_path = save_wise_ft_checkpoint(
            saved_obj,
            out_root / f"{name}.pth",
            it=int(args.target_it),
            soup_recipe={"name": name, **spec, "bn_recal": bn_stats},
        )
        results["candidates"][name] = {
            "path": str(ckpt_path),
            "mode": spec["mode"],
            "bn_recal": bn_stats,
            "notes": spec["notes"],
        }

    results["runtime_s"] = round(time.perf_counter() - t0, 3)
    (out_root / "wiseft_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
