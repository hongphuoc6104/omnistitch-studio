"""Slot B data loaders (`0%` test split access) & `CTU_P-EVAL v1.0` 7-gate (`G1–G7`) validation suite.

Owned exclusively by `@sb-data-eval` under `#184` / `#194` anti-collision contract.
Designed to import cleanly under both `tools.vs_methods.slot_b.data_eval` and `tools.slot_b.data_eval`.

Core engineering & clinical invariants enforced:
1. `guard_no_test_split`: Hard `ValueError` veto on `split == "test"` unless explicit
   post-lock token `"COORDINATOR_APPROVED_FINAL_TEST"` is supplied (`#181`, `#182`).
2. `SlotBTrainDataConfig` & `build_slot_b_train_loaders`:
   - Strictly `split="train"` only, never mixing `4X` and `10X` (`METHOD_SELECTION.md` §4.1).
   - Supports both `mode="unpaired"` and `mode="misaligned_paired"` (strict $3 \times 3$
     homogeneous `cv2.warpPerspective` alignment with glass border fill and detached
     confidence gate `g_pair = clip((pair_iou - 0.45) / 0.30, 0, 1)^2` per `CASE-041..043`).
   - Enforces 1:1 native sensor pixel clarity QC (`Var(Laplacian_255) >= 25.0` on real H&E)
     BEFORE `0.7000x` (`2688x1512 -> 3840x2160`, `1/0.7 = 1.42857x` `cv2.INTER_CUBIC`)
     physical pixel-pitch normalization and `patch_size` slicing (AGENTS.md Invariant 2).
   - Supports optional `synth_pair_fn(he_01_bchw, mag) -> (tho_synth_m11, he_canon_m11, c_h, c_e, m_tissue)`
     backed by `docs_nckh/research/synth-pair/pipeline/physics_simulator.py` (`enable_synth_pairs=True`)
     for `0.0 px` Replay + Real `THÔ` `Dual-Source Spatial CutMix`.
3. `evaluate_slot_b_Gates_G1_G7` & `evaluate_slot_b_on_val`:
   - Hard-locked to `split="val"`; runs Full-FOV tiled inference via
     `tools.vs_bench.infer(..., blend_space="od", seed_spatial_noise=True)`.
   - Evaluates Unpaired (Stream A) + Quasi-Paired $3 \times 3$ (`pair_iou >= 0.45`, Stream B)
     metrics via `VirtualStainEvaluator` + independent FM judges (`Phikon-v2` +
     `Midnight`/`lunit_dino_vits16` when `allow_download=True` on Colab; `lunit_bt_rn50`
     zero-download offline fallback on local host per `#29`).
   - Checks all 7 clinical veto gates `G1–G7` (`CTU_P-EVAL v1.0`), computes lexicographic
     composite score `J_rank`, and exports compact 1:1 native-pixel PNG panels
     (`THÔ | Virtual H&E | Ref H&E`).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
from types import ModuleType
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from tools.vs_bench.data import (
        DEFAULT_MANIFEST_PATH,
        SLIDE_WHITE_01,
        SLIDE_WHITE_M11,
        STUDIO_ROOT,
        WORKSPACE_ROOT,
        PatientSplitManifest,
        SlideRecord,
        VirtualStainingDataset,
        align_misaligned_pair_3x3,
        build_patient_split_from_roots,
        compute_adaptive_tissue_glass_masks,
        discover_deduplicated_slides,
        load_native_rgb_01,
        load_patient_split_manifest,
        sample_native_tissue_patch,
        white_balance_he_and_chromatic_mask,
    )
    from tools.vs_bench.metrics import (
        PathologyFeatureExtractor,
        VirtualStainEvaluator,
        compute_cmmd_rbf,
        compute_edge_corr_with_input,
        compute_frechet_distance,
        compute_he_stain_and_glass_diagnostics,
        compute_histofid_floor_ratio,
        compute_kid_polynomial_mmd,
        compute_ms_ssim,
        compute_perceptual_lpips_and_dists,
        compute_psnr,
        compute_ssim_and_scm,
        to_rgb_01_bchw,
        wasserstein_1d,
    )
    from tools.vs_bench.tiled_infer import compute_tile_starts, infer
except ModuleNotFoundError:  # pragma: no cover - fallback when cwd is outside omnistitch-studio
    for _anc in Path(__file__).resolve().parents:
        if (_anc / "tools" / "vs_bench").is_dir():
            if str(_anc) not in sys.path:
                sys.path.insert(0, str(_anc))
            break
    from tools.vs_bench.data import (
        DEFAULT_MANIFEST_PATH,
        SLIDE_WHITE_01,
        SLIDE_WHITE_M11,
        STUDIO_ROOT,
        WORKSPACE_ROOT,
        PatientSplitManifest,
        SlideRecord,
        VirtualStainingDataset,
        align_misaligned_pair_3x3,
        build_patient_split_from_roots,
        compute_adaptive_tissue_glass_masks,
        discover_deduplicated_slides,
        load_native_rgb_01,
        load_patient_split_manifest,
        sample_native_tissue_patch,
        white_balance_he_and_chromatic_mask,
    )
    from tools.vs_bench.metrics import (
        PathologyFeatureExtractor,
        VirtualStainEvaluator,
        compute_cmmd_rbf,
        compute_edge_corr_with_input,
        compute_frechet_distance,
        compute_he_stain_and_glass_diagnostics,
        compute_histofid_floor_ratio,
        compute_kid_polynomial_mmd,
        compute_ms_ssim,
        compute_perceptual_lpips_and_dists,
        compute_psnr,
        compute_ssim_and_scm,
        to_rgb_01_bchw,
        wasserstein_1d,
    )
    from tools.vs_bench.tiled_infer import compute_tile_starts, infer


COORDINATOR_TEST_TOKEN = "COORDINATOR_APPROVED_FINAL_TEST"

# Empirical CTUMP Beer-Lambert stain absorption vectors (DATA_REPORT.md Sec. 7 & #194)
CTUMP_V_H_4X = (0.6872, 0.6128, 0.3902)
CTUMP_V_E_4X = (0.1515, 0.9877, 0.0376)
CTUMP_V_H_10X = (0.6545, 0.6515, 0.3837)
CTUMP_V_E_10X = (0.2141, 0.9750, 0.0588)
CTUMP_SLIDE_I0_RGB = (0.965, 0.965, 0.970)

PITCH_07X_SHAPES_HW = frozenset({(1512, 2688), (2688, 1512)})
PITCH_07X_SCALE = 1.0 / 0.7  # 1.4285714285714286x -> (2160, 3840)

_LAPLACIAN_KERNEL_3X3 = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32
)

SynthPairFn = Callable[
    [torch.Tensor, str],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]

_CACHED_PHYS_SIM_MOD: Optional[ModuleType] = None


def guard_no_test_split(split: str, allow_test_token: Optional[str] = None) -> str:
    """Enforce zero access to the sealed 6-patient `test` cohort (`#181`, `#182`, `#194`).

    Raises:
        ValueError: Immediately if `split` resolves to `"test"` unless
            `allow_test_token == "COORDINATOR_APPROVED_FINAL_TEST"`, or if `split`
            is not one of `("train", "val", "test")`.
    """
    norm = str(split).strip().lower()
    if norm == "test" or "test" in norm:
        if norm == "test" and allow_test_token == COORDINATOR_TEST_TOKEN:
            return "test"
        raise ValueError(
            f"HARD VETO (#181/#182): Access to split={split!r} is strictly prohibited during "
            "model development, hyperparameter tuning, and checkpoint selection."
        )
    if norm not in ("train", "val"):
        raise ValueError(f"Invalid split {split!r}; expected 'train' or 'val'.")
    return norm


def normalize_magnification(magnification: str) -> str:
    """Validate and normalize magnification tag strictly to `'4X'` or `'10X'` (never mixed)."""
    mag = str(magnification).strip().upper()
    if mag not in ("4X", "10X"):
        raise ValueError(
            f"Slot B requires strict separation between '4X' and '10X'; got magnification={magnification!r}"
        )
    return mag


def get_ctump_stain_vectors(magnification: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit-normalized empirical CTUMP `(v_H, v_E)` vectors for `'4X'` or `'10X'`."""
    mag = normalize_magnification(magnification)
    vh = np.asarray(CTUMP_V_H_4X if mag == "4X" else CTUMP_V_H_10X, dtype=np.float64)
    ve = np.asarray(CTUMP_V_E_4X if mag == "4X" else CTUMP_V_E_10X, dtype=np.float64)
    vh = vh / max(1e-8, float(np.linalg.norm(vh)))
    ve = ve / max(1e-8, float(np.linalg.norm(ve)))
    return vh, ve


def _validate_safe_output_path(candidate: Union[str, Path]) -> Path:
    """Enforce workspace / Colab `/content` containment and block `/tmp`, `~/`, `..` (`#29`, AGENTS.md §4.1)."""
    p = Path(candidate)
    if ".." in p.parts:
        raise ValueError(f"Path traversal '..' is prohibited (AGENTS.md §4.1): {candidate}")
    real_cand = os.path.realpath(str(p))
    for banned_prefix in ("/tmp/", "/var/tmp/"):
        if real_cand == banned_prefix.rstrip("/") or real_cand.startswith(banned_prefix):
            raise ValueError(f"Disk Rule #29 violation: writing to {real_cand} (/tmp) is prohibited.")

    ws_real = os.path.realpath(str(WORKSPACE_ROOT))
    home_real = os.path.realpath(str(Path.home()))
    # Block ~/.cache and home root outside workspace symlink target (the project workspace)
    try:
        inside_ws = os.path.commonpath([ws_real, real_cand]) == ws_real
    except ValueError:
        inside_ws = False

    inside_colab = real_cand == "/content" or real_cand.startswith("/content/")
    if not inside_ws and not inside_colab:
        raise ValueError(
            f"Output path {candidate} (resolved: {real_cand}) escapes workspace {ws_real} "
            f"(home={home_real} & /tmp writes prohibited by #29 / AGENTS.md §4.1)."
        )
    return Path(real_cand)


def compute_detached_pair_gate(
    pair_iou: Union[float, torch.Tensor],
    iou_floor: float = 0.45,
    iou_span: float = 0.30,
) -> torch.Tensor:
    """Compute detached quadratic serial-pair confidence gate `g_pair` (`CASE-042/043`).

    Formula (`METHOD_SELECTION.md` §3.1 & `#194`):
        `g_pair = clip((pair_iou - 0.45) / 0.30, 0, 1)^2` with `.detach()` forced.
    """
    if isinstance(pair_iou, torch.Tensor):
        t = pair_iou.detach().float()
    else:
        t = torch.tensor(float(pair_iou), dtype=torch.float32)
    gated = torch.clamp((t - float(iou_floor)) / max(1e-6, float(iou_span)), 0.0, 1.0)
    return (gated * gated).detach()


def _estimate_tissue_mask_fast_01(arr_rgb_01: np.ndarray, is_he: bool) -> np.ndarray:
    """Compute smooth `(H, W)` float32 tissue mask `[0, 1]` (`250x` faster on 4K via `<=960px` pyramid)."""
    h, w = arr_rgb_01.shape[:2]
    max_side = max(h, w)
    if max_side > 960:
        scale = 960.0 / float(max_side)
        sh = max(16, int(round(h * scale)))
        sw = max(16, int(round(w * scale)))
        sub = cv2.resize(arr_rgb_01[:, :, :3], (sw, sh), interpolation=cv2.INTER_AREA)
        t_ten = torch.from_numpy(np.ascontiguousarray(sub.transpose(2, 0, 1))).unsqueeze(0)
        if is_he:
            _, mt_sub, _ = white_balance_he_and_chromatic_mask(t_ten)
        else:
            _, mt_sub = compute_adaptive_tissue_glass_masks(t_ten)
        m_sub = mt_sub[0, 0].numpy().astype(np.float32)
        return cv2.resize(m_sub, (w, h), interpolation=cv2.INTER_LINEAR)

    t_ten = torch.from_numpy(np.ascontiguousarray(arr_rgb_01[:, :, :3].transpose(2, 0, 1))).unsqueeze(0)
    if is_he:
        _, mt, _ = white_balance_he_and_chromatic_mask(t_ten)
    else:
        _, mt = compute_adaptive_tissue_glass_masks(t_ten)
    return mt[0, 0].numpy().astype(np.float32)


def compute_native_laplacian_var_255(
    rgb_01: np.ndarray,
    is_he: bool = True,
    tissue_mask_01: Optional[np.ndarray] = None,
) -> float:
    """Measure 1:1 native sensor pixel clarity `Var(Laplacian_255)` inside tissue (AGENTS.md Invariant 2).

    Uses the exact 4-neighbor `3x3` Laplacian kernel `[[0,1,0],[1,-4,1],[0,1,0]]` consistent
    with `vs_bench/metrics.py` (`laplacian_var_255`), strictly prior to any spatial resizing.
    """
    arr = np.clip(np.asarray(rgb_01, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) float32 RGB image, got shape {arr.shape}")

    lum_255 = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) * 255.0
    lap = cv2.filter2D(lum_255, cv2.CV_32F, _LAPLACIAN_KERNEL_3X3, borderType=cv2.BORDER_REFLECT_101)

    if tissue_mask_01 is not None:
        t_bool = np.asarray(tissue_mask_01) > 0.35
    else:
        t_bool = _estimate_tissue_mask_fast_01(arr, is_he=is_he) > 0.35

    h, w = lum_255.shape
    if h > 4 and w > 4:
        interior = np.zeros_like(t_bool, dtype=bool)
        interior[1:-1, 1:-1] = True
        eval_mask = t_bool & interior
    else:
        eval_mask = t_bool

    if int(eval_mask.sum()) < 16:
        eval_mask = np.ones_like(t_bool, dtype=bool)
        if h > 4 and w > 4:
            eval_mask[0, :] = False
            eval_mask[-1, :] = False
            eval_mask[:, 0] = False
            eval_mask[:, -1] = False

    vals = lap[eval_mask].astype(np.float64)
    if vals.size == 0:
        return 0.0
    return float(np.var(vals))


def normalize_pitch_07x_rgb01(
    rgb_01: np.ndarray,
    force_07x: bool = False,
) -> Tuple[np.ndarray, bool]:
    """Normalize MKTV8 `2688x1512` (`0.7000x` driver mode) frames by `1/0.7 = 1.42857x` (`cv2.INTER_CUBIC`).

    Must ONLY be called AFTER `compute_native_laplacian_var_255` has verified 1:1 sensor focus clarity.

    Returns:
        Tuple `(normalized_rgb_01, was_upscaled)`.
    """
    arr = np.asarray(rgb_01, dtype=np.float32)
    h, w = arr.shape[:2]
    if force_07x or (h, w) in PITCH_07X_SHAPES_HW:
        th = int(round(float(h) * PITCH_07X_SCALE))
        tw = int(round(float(w) * PITCH_07X_SCALE))
        up = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_CUBIC)
        return np.clip(up, 0.0, 1.0).astype(np.float32), True
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False), False


def load_physics_simulator_module() -> ModuleType:
    """Dynamically load `physics_simulator.py` from workspace or Colab bundle (`0` network downloads)."""
    global _CACHED_PHYS_SIM_MOD
    if _CACHED_PHYS_SIM_MOD is not None:
        return _CACHED_PHYS_SIM_MOD

    try:
        mod = importlib.import_module("synth_pair_pipeline.physics_simulator")
        _CACHED_PHYS_SIM_MOD = mod
        return mod
    except ModuleNotFoundError:
        pass

    candidates = [
        WORKSPACE_ROOT / "docs_nckh" / "research" / "synth-pair" / "pipeline" / "physics_simulator.py",
        STUDIO_ROOT / "synth_pair_pipeline" / "physics_simulator.py",
        STUDIO_ROOT.parent / "synth_pair_pipeline" / "physics_simulator.py",
        Path.cwd() / "synth_pair_pipeline" / "physics_simulator.py",
    ]
    for cand in candidates:
        if cand.is_file():
            mod_name = "_ctup_slot_b_physics_simulator"
            spec = importlib.util.spec_from_file_location(mod_name, str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                _CACHED_PHYS_SIM_MOD = mod
                return mod

    raise FileNotFoundError(
        "Could not locate `physics_simulator.py` in `docs_nckh/research/synth-pair/pipeline/` "
        "or `synth_pair_pipeline/`."
    )


def build_default_physics_synth_pair_fn(
    randomize: bool = True,
    seed: int = 2026,
) -> SynthPairFn:
    """Build default `synth_pair_fn(he_01_bchw, mag) -> (tho_synth_m11, he_canon_m11, c_h, c_e, m_tissue)`."""
    phys_mod = load_physics_simulator_module()
    call_counter = [0]

    def _synth_pair_fn(
        he_01_bchw: torch.Tensor,
        mag: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_mag = normalize_magnification(mag)
        x = he_01_bchw.detach().float()
        was_3d = x.ndim == 3
        if was_3d:
            x = x.unsqueeze(0)
        x_cpu = x.clamp(0.0, 1.0).cpu()
        dev = he_01_bchw.device

        tho_list: List[torch.Tensor] = []
        hec_list: List[torch.Tensor] = []
        ch_list: List[torch.Tensor] = []
        ce_list: List[torch.Tensor] = []
        mt_list: List[torch.Tensor] = []

        base_step = call_counter[0]
        call_counter[0] += 1

        for b in range(x_cpu.shape[0]):
            he_np = np.ascontiguousarray(x_cpu[b].permute(1, 2, 0).numpy(), dtype=np.float32)
            sim_out = phys_mod.simulate_unstained_brightfield_physics(
                he_np,
                magnification=norm_mag,
                randomize=randomize,
                seed=int(seed) + base_step * 131 + b * 17,
            )
            tho_01 = np.ascontiguousarray(sim_out["tho_phys_01"].transpose(2, 0, 1), dtype=np.float32)
            hec_01 = np.ascontiguousarray(sim_out["canonical_he_01"].transpose(2, 0, 1), dtype=np.float32)
            ch_np = np.ascontiguousarray(sim_out["c_h"][None, ...], dtype=np.float32)
            ce_np = np.ascontiguousarray(sim_out["c_e"][None, ...], dtype=np.float32)
            mt_np = np.ascontiguousarray(sim_out["tissue_mask"][None, ...], dtype=np.float32)

            tho_list.append(torch.from_numpy(tho_01) * 2.0 - 1.0)
            hec_list.append(torch.from_numpy(hec_01) * 2.0 - 1.0)
            ch_list.append(torch.from_numpy(ch_np).clamp(min=0.0))
            ce_list.append(torch.from_numpy(ce_np).clamp(min=0.0))
            mt_list.append(torch.from_numpy(mt_np).clamp(0.0, 1.0))

        tho_m11 = torch.stack(tho_list, dim=0).to(dev)
        hec_m11 = torch.stack(hec_list, dim=0).to(dev)
        c_h = torch.stack(ch_list, dim=0).to(dev)
        c_e = torch.stack(ce_list, dim=0).to(dev)
        m_tis = torch.stack(mt_list, dim=0).to(dev)

        if was_3d:
            return tho_m11[0], hec_m11[0], c_h[0], c_e[0], m_tis[0]
        return tho_m11, hec_m11, c_h, c_e, m_tis

    return _synth_pair_fn


def _make_feathered_cutmix_mask(
    h: int,
    w: int,
    rng: random.Random,
    area_range: Tuple[float, float] = (0.25, 0.65),
    feather_px: int = 12,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Create a smooth cosine-feathered rectangular spatial CutMix mask `(1, H, W)` in `[0, 1]`."""
    frac = rng.uniform(area_range[0], area_range[1])
    aspect = math.exp(rng.uniform(-0.35, 0.35))
    bh = max(8, min(h, int(round(math.sqrt(h * w * frac / aspect)))))
    bw = max(8, min(w, int(round(math.sqrt(h * w * frac * aspect)))))
    y0 = rng.randint(0, max(0, h - bh))
    x0 = rng.randint(0, max(0, w - bw))

    mask_np = np.zeros((h, w), dtype=np.float32)
    mask_np[y0 : y0 + bh, x0 : x0 + bw] = 1.0
    eff_feather = min(feather_px, max(0, min(bh, bw) // 3))
    if eff_feather >= 2:
        k = eff_feather * 2 + 1
        mask_np = cv2.GaussianBlur(mask_np, (k, k), sigmaX=eff_feather * 0.45)
        mask_np = np.clip(mask_np, 0.0, 1.0)
    return torch.from_numpy(mask_np).unsqueeze(0).to(device)


def apply_dual_source_spatial_cutmix(
    real_unstained_m11: torch.Tensor,
    real_he_m11: torch.Tensor,
    tho_synth_m11: torch.Tensor,
    he_canon_m11: torch.Tensor,
    synth_replay_ratio: float = 0.40,
    cutmix_prob: float = 0.50,
    feather_px: int = 12,
    rng: Optional[random.Random] = None,
) -> Dict[str, torch.Tensor]:
    """Mix `0.0 px` Synthetic Replay anchors + Real `THÔ` via `Dual-Source Spatial CutMix`.

    For each batch element `b in [0, B)`:
    - Pure Replay Anchor (`~synth_replay_ratio` of batch): `mixed_unstained = tho_synth_m11`,
      `mixed_target_he = he_canon_m11`, `sup_mask_0px = 1.0` everywhere (`is_synth_replay = True`).
    - Dual-Source Spatial CutMix (`cutmix_prob` on remaining items): smoothly splices a feathered
      `0.0 px` `tho_synth_m11` region into `real_unstained_m11` with exact pixelwise `sup_mask_0px`
      restricted strictly to the synthetic `0.0 px` support (preventing misaligned L1 bleed `CASE-036`).
    - Pure Real Clinical `THÔ`: `mixed_unstained = real_unstained_m11`, `sup_mask_0px = 0.0`.
    """
    rand_gen = rng if rng is not None else random
    bsz, _, h, w = real_unstained_m11.shape
    dev = real_unstained_m11.device

    n_replay = min(bsz, max(0, int(round(bsz * float(synth_replay_ratio)))))
    if bsz >= 2 and float(synth_replay_ratio) > 0.0 and n_replay == 0:
        n_replay = 1

    indices = list(range(bsz))
    rand_gen.shuffle(indices)
    replay_set = set(indices[:n_replay])

    mixed_x = real_unstained_m11.clone()
    mixed_y = real_he_m11.clone()
    sup_mask = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=dev)
    cutmix_mask = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=dev)
    is_replay = torch.zeros((bsz,), dtype=torch.bool, device=dev)

    for b in range(bsz):
        if b in replay_set:
            mixed_x[b] = tho_synth_m11[b]
            mixed_y[b] = he_canon_m11[b]
            sup_mask[b].fill_(1.0)
            cutmix_mask[b].fill_(1.0)
            is_replay[b] = True
        elif rand_gen.random() < float(cutmix_prob):
            m_box = _make_feathered_cutmix_mask(h, w, rand_gen, feather_px=feather_px, device=dev)
            mixed_x[b] = m_box * tho_synth_m11[b] + (1.0 - m_box) * real_unstained_m11[b]
            mixed_y[b] = m_box * he_canon_m11[b] + (1.0 - m_box) * real_he_m11[b]
            sup_mask[b] = m_box.detach()
            cutmix_mask[b] = m_box.detach()

    return {
        "mixed_unstained": mixed_x.clamp(-1.0, 1.0),
        "mixed_target_he": mixed_y.clamp(-1.0, 1.0),
        "sup_mask_0px": sup_mask.detach(),
        "cutmix_mask": cutmix_mask.detach(),
        "is_synth_replay": is_replay,
    }


@dataclass
class SlotBTrainDataConfig:
    """Configuration for Slot B train-only data loaders (`4X` vs `10X` strictly separated)."""

    data_roots: Union[str, Path, Sequence[Union[str, Path]]]
    magnification: str = "10X"
    split: str = "train"
    manifest: Optional[Union[str, Path, PatientSplitManifest]] = None
    manifest_path: Optional[Union[str, Path, PatientSplitManifest]] = None
    modes: Tuple[str, ...] = ("unpaired", "misaligned_paired")
    patch_size: int = 512
    batch_size: int = 4
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False
    min_tissue_frac: float = 0.50
    num_candidates: int = 16
    prealign_3x3: bool = True
    min_he_laplacian_var_255: float = 25.0
    max_focus_retries: int = 8
    pair_iou_floor: float = 0.45
    pair_iou_span: float = 0.30
    unpaired_batch_prob: float = 0.50
    enable_synth_pairs: bool = False
    synth_randomize: bool = True
    synth_replay_ratio: float = 0.40
    cutmix_prob: float = 0.50
    max_samples_per_mag: int = 0
    max_cached_slides: int = 160
    augment: bool = True
    seed: int = 2026

    def __post_init__(self) -> None:
        checked_split = guard_no_test_split(self.split, allow_test_token=None)
        if checked_split != "train":
            raise ValueError(
                f"SlotBTrainDataConfig strictly allows split='train' only; got split={self.split!r}"
            )
        self.split = "train"
        if self.manifest is None and self.manifest_path is not None:
            self.manifest = self.manifest_path
        elif self.manifest is None and self.manifest_path is None:
            self.manifest = DEFAULT_MANIFEST_PATH
        if self.manifest_path is None:
            self.manifest_path = self.manifest
        self.magnification = normalize_magnification(self.magnification)
        if isinstance(self.modes, str):
            self.modes = (self.modes,)
        else:
            self.modes = tuple(self.modes)
        if not self.modes:
            raise ValueError("SlotBTrainDataConfig.modes must contain at least one mode")
        for m in self.modes:
            if m not in ("unpaired", "misaligned_paired"):
                raise ValueError(
                    f"Unsupported Slot B train mode {m!r}; expected 'unpaired' or 'misaligned_paired'"
                )
        if int(self.patch_size) < 32:
            raise ValueError(f"patch_size must be >= 32, got {self.patch_size}")


def _apply_d4_tensor(t: torch.Tensor, k_rot: int, flip_h: bool, flip_v: bool) -> torch.Tensor:
    out = t
    if flip_h:
        out = torch.flip(out, dims=[-1])
    if flip_v:
        out = torch.flip(out, dims=[-2])
    if k_rot > 0:
        out = torch.rot90(out, k=k_rot, dims=(-2, -1))
    return out


class SlotBTrainDataset(Dataset):
    """Slot B wrapper around `VirtualStainingDataset` (`split='train'`, single magnification).

    Adds:
    1. Strictly 1:1 native sensor clarity QC (`Var(Laplacian_255) >= min_he_laplacian_var_255`)
       measured on raw H&E pixels BEFORE `2688x1512 -> 3840x2160` (`1/0.7x` `cv2.INTER_CUBIC`)
       physical pixel-pitch normalization.
    2. Detached `g_pair = clip((pair_iou - 0.45) / 0.30, 0, 1)^2` confidence weight (`CASE-042/043`).
    """

    def __init__(self, cfg: SlotBTrainDataConfig, mode: str) -> None:
        super().__init__()
        guard_no_test_split(cfg.split, allow_test_token=None)
        if cfg.split != "train":
            raise ValueError(f"SlotBTrainDataset strictly requires split='train', got {cfg.split!r}")
        if mode not in ("unpaired", "misaligned_paired"):
            raise ValueError(f"Unsupported mode {mode!r}")

        self.cfg = cfg
        self.mode = mode
        self.magnification = normalize_magnification(cfg.magnification)
        self.patch_size = int(cfg.patch_size)
        self.min_he_lap_255 = float(cfg.min_he_laplacian_var_255)

        self.base = VirtualStainingDataset(
            data_roots=cfg.data_roots,
            split="train",
            mode=mode,
            manifest=cfg.manifest,
            magnifications=(self.magnification,),
            patch_size=self.patch_size,
            min_tissue_frac=cfg.min_tissue_frac,
            num_candidates=cfg.num_candidates,
            prealign_3x3=cfg.prealign_3x3,
            max_samples_per_mag=cfg.max_samples_per_mag,
            augment=cfg.augment,
            default_magnification=self.magnification,
            seed=cfg.seed,
        )
        self._rng = random.Random(cfg.seed + (101 if mode == "unpaired" else 211))
        self._slide_lap_cache: Dict[str, float] = {}
        self._rejected_blurry_he: set[str] = set()
        self._alignment_cache_phys: Dict[Tuple[str, str], Tuple[np.ndarray, float]] = {}
        self._slide_u8_cache: "OrderedDict[Tuple[str, bool], Dict[str, Any]]" = OrderedDict()
        self._aligned_pair_u8_cache: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()
        self._psf_10x_to_4x_cache: "OrderedDict[Tuple[str, bool], Dict[str, Any]]" = OrderedDict()
        self._train_10x_tho_pool: List[SlideRecord] = []
        self._train_10x_he_pool: List[SlideRecord] = []

        # §1.2(3) Intra-Cohort 10X->4X Airy-PSF Augmentation strictly from the SAME 35 train patients (0% val/test leakage!)
        if self.magnification == "4X" and self.mode == "unpaired":
            sib_roots: List[Path] = []
            raw_roots = [Path(cfg.data_roots)] if isinstance(cfg.data_roots, (str, Path)) else [Path(p) for p in cfg.data_roots]
            for rt in raw_roots:
                sib_roots.append(rt)
                if rt.name.upper() == "4X" and (rt.parent / "10X").is_dir():
                    sib_roots.append(rt.parent / "10X")
                elif (rt / "10X").is_dir():
                    sib_roots.append(rt / "10X")
            try:
                allowed_train_hashes = set(self.base.manifest.allowed_hashes("train"))
                forbidden_hashes = set(self.base.manifest.allowed_hashes("val")) | set(self.base.manifest.allowed_hashes("test"))
                assert len(allowed_train_hashes & forbidden_hashes) == 0
                cand_recs, _ = discover_deduplicated_slides(
                    sib_roots,
                    known_hashes=self.base.manifest.all_known_hashes or None,
                    default_magnification="10X",
                )
                for cr in cand_recs:
                    if cr.magnification == "10X" and cr.patient_hash in allowed_train_hashes and cr.patient_hash not in forbidden_hashes:
                        if cr.domain == "tho":
                            self._train_10x_tho_pool.append(cr)
                        elif cr.domain == "he":
                            self._train_10x_he_pool.append(cr)
            except Exception:
                self._train_10x_tho_pool = []
                self._train_10x_he_pool = []

        # Pre-filter H&E pool eagerly when cohort is small (<= 64 slides) for instant deterministic QC;
        # for multi-thousand 4K cohorts on Colab, lazy caching avoids startup I/O stall.
        he_pool = self.base.he_by_mag.get(self.magnification, [])
        if 1 < len(he_pool) <= 64:
            sharp_he: List[SlideRecord] = []
            best_rec: Optional[SlideRecord] = None
            best_lap = -1.0
            for h_rec in he_pool:
                he_raw = load_native_rgb_01(h_rec.path)
                lap_v = compute_native_laplacian_var_255(he_raw, is_he=True)
                self._slide_lap_cache[str(h_rec.path)] = lap_v
                if lap_v > best_lap:
                    best_lap = lap_v
                    best_rec = h_rec
                if lap_v >= self.min_he_lap_255:
                    sharp_he.append(h_rec)
                else:
                    self._rejected_blurry_he.add(str(h_rec.path))
            if sharp_he:
                self.base.he_by_mag[self.magnification] = sharp_he
                self.base.set_epoch(1)
            elif best_rec is not None:
                self.base.he_by_mag[self.magnification] = [best_rec]
                self.base.set_epoch(1)

    @property
    def patient_hashes(self) -> set[str]:
        return self.base.patient_hashes

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.base)

    def _get_cached_slide_u8(self, path: Union[str, Path], is_he: bool) -> Dict[str, Any]:
        """Load, 1:1 focus-score, pitch-normalize, and LRU-cache `uint8` slide + `O(1)` integral tissue mask."""
        key = (str(path), bool(is_he))
        cached = self._slide_u8_cache.get(key)
        if cached is not None:
            self._slide_u8_cache.move_to_end(key)
            return cached

        nat_01 = load_native_rgb_01(path)
        native_hw = (int(nat_01.shape[0]), int(nat_01.shape[1]))
        nat_mask_01 = _estimate_tissue_mask_fast_01(nat_01, is_he=is_he)
        # 1:1 native Laplacian clarity QC strictly BEFORE 0.7000x resize (AGENTS.md Invariant 2)
        slide_lap = compute_native_laplacian_var_255(nat_01, is_he=is_he, tissue_mask_01=nat_mask_01)
        self._slide_lap_cache[str(path)] = slide_lap

        phys_01, was_07x = normalize_pitch_07x_rgb01(nat_01)
        phys_u8 = np.clip(np.rint(phys_01 * 255.0), 0.0, 255.0).astype(np.uint8)
        nat_u8 = np.clip(np.rint(nat_01 * 255.0), 0.0, 255.0).astype(np.uint8) if was_07x else phys_u8

        mask_f32 = (
            cv2.resize(nat_mask_01, (phys_u8.shape[1], phys_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
            if was_07x
            else nat_mask_01
        )
        integral = cv2.integral(mask_f32)

        entry = {
            "nat_u8": nat_u8,
            "phys_u8": phys_u8,
            "was_07x": bool(was_07x),
            "native_hw": native_hw,
            "slide_lap": float(slide_lap),
            "mask_f32": mask_f32,
            "integral": integral,
        }
        max_cap = max(8, int(getattr(self.cfg, "max_cached_slides", 160)))
        self._slide_u8_cache[key] = entry
        while len(self._slide_u8_cache) > max_cap:
            self._slide_u8_cache.popitem(last=False)
        return entry

    def _sample_patch_from_u8_integral(
        self,
        phys_u8: np.ndarray,
        integral: np.ndarray,
    ) -> Tuple[torch.Tensor, float, Tuple[int, int]]:
        """O(1) integral-image tissue-guided patch sampler returning `(3, ps, ps)` float32 in `[-1, 1]`."""
        ps = self.patch_size
        ph, pw = phys_u8.shape[:2]
        if ph < ps or pw < ps:
            pad_h = max(0, ps - ph)
            pad_w = max(0, ps - pw)
            work_u8 = np.pad(phys_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=247)
            mask_base = np.diff(np.diff(integral, axis=0), axis=1).astype(np.float32)
            mask_pad = np.pad(mask_base, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
            work_int = cv2.integral(mask_pad)
            ph, pw = work_u8.shape[:2]
        else:
            work_u8 = phys_u8
            work_int = integral

        max_y = max(0, ph - ps)
        max_x = max(0, pw - ps)
        area = float(max(1, ps * ps))
        best_yx = (0, 0)
        best_frac = -1.0
        n_cand = max(1, int(self.cfg.num_candidates))
        for _ in range(n_cand):
            y0 = self._rng.randint(0, max_y) if max_y > 0 else 0
            x0 = self._rng.randint(0, max_x) if max_x > 0 else 0
            box_sum = float(
                work_int[y0 + ps, x0 + ps]
                - work_int[y0, x0 + ps]
                - work_int[y0 + ps, x0]
                + work_int[y0, x0]
            )
            frac = box_sum / area
            if frac > best_frac:
                best_frac = frac
                best_yx = (y0, x0)
            if frac >= float(self.cfg.min_tissue_frac):
                break

        by, bx = best_yx
        crop_u8 = work_u8[by : by + ps, bx : bx + ps]
        patch_m11 = torch.from_numpy(np.ascontiguousarray(crop_u8.transpose(2, 0, 1))).to(torch.float32) * (2.0 / 255.0) - 1.0
        return patch_m11, max(0.0, float(best_frac)), best_yx

    def _native_crop_laplacian_255(
        self,
        he_native: np.ndarray,
        was_07x: bool,
        coords_phys: Tuple[int, int],
    ) -> float:
        """Compute 1:1 native sensor Laplacian variance on the exact unresized crop footprint."""
        y0_p, x0_p = coords_phys
        nh, nw = he_native.shape[:2]
        if was_07x:
            y0_n = min(max(0, int(round(y0_p * 0.7))), max(0, nh - 8))
            x0_n = min(max(0, int(round(x0_p * 0.7))), max(0, nw - 8))
            side_n = max(8, int(round(self.patch_size * 0.7)))
        else:
            y0_n = min(max(0, y0_p), max(0, nh - 8))
            x0_n = min(max(0, x0_p), max(0, nw - 8))
            side_n = self.patch_size
        crop_raw = he_native[y0_n : min(nh, y0_n + side_n), x0_n : min(nw, x0_n + side_n)]
        if crop_raw.dtype == np.uint8:
            crop_nat = crop_raw.astype(np.float32) * (1.0 / 255.0)
        else:
            crop_nat = crop_raw
        if crop_nat.shape[0] < 8 or crop_nat.shape[1] < 8:
            full_01 = he_native.astype(np.float32) * (1.0 / 255.0) if he_native.dtype == np.uint8 else he_native
            return compute_native_laplacian_var_255(full_01, is_he=True)
        return compute_native_laplacian_var_255(crop_nat, is_he=True)

    def _sample_sharp_he_unpaired(
        self, idx: int
    ) -> Tuple[torch.Tensor, SlideRecord, float, float, bool]:
        """Select a sharp H&E patch passing 1:1 `Var(Lap_255) >= min_he_lap_255` before `0.7x` resize."""
        he_pool = [
            r for r in self.base.he_by_mag[self.magnification] if str(r.path) not in self._rejected_blurry_he
        ]
        if not he_pool:
            he_pool = list(self.base.he_by_mag[self.magnification])

        best_patch: Optional[torch.Tensor] = None
        best_rec = he_pool[idx % len(he_pool)]
        best_lap = -1.0
        best_frac = 0.0
        best_07x = False

        max_tries = max(1, min(self.cfg.max_focus_retries, len(he_pool) * 2))
        for attempt in range(max_tries):
            cand_rec = he_pool[(idx + attempt) % len(he_pool)] if attempt == 0 else self._rng.choice(he_pool)
            key = str(cand_rec.path)
            he_entry = self._get_cached_slide_u8(cand_rec.path, is_he=True)
            slide_lap = he_entry["slide_lap"]
            if slide_lap < self.min_he_lap_255 and len(he_pool) > 1:
                self._rejected_blurry_he.add(key)
                he_pool = [r for r in he_pool if str(r.path) not in self._rejected_blurry_he] or [cand_rec]
                continue

            was_07x = he_entry["was_07x"]
            he_patch, he_frac, coords_p = self._sample_patch_from_u8_integral(
                he_entry["phys_u8"], he_entry["integral"]
            )
            crop_lap_native = self._native_crop_laplacian_255(he_entry["nat_u8"], was_07x, coords_p)
            if crop_lap_native > best_lap:
                best_patch = he_patch
                best_rec = cand_rec
                best_lap = crop_lap_native
                best_frac = he_frac
                best_07x = was_07x
            if crop_lap_native >= self.min_he_lap_255:
                break

        assert best_patch is not None
        return best_patch, best_rec, best_lap, best_frac, best_07x

    def _get_cached_10x_down_4x_psf(self, path: Union[str, Path], is_he: bool) -> Dict[str, Any]:
        """§1.2(3) & #255 Note 2: Normalize 2688x1512 -> 3840x2160 FIRST, blur sigma_Airy=1.15, downsample 0.40x."""
        key = (str(path), bool(is_he))
        cached = self._psf_10x_to_4x_cache.get(key)
        if cached is not None:
            self._psf_10x_to_4x_cache.move_to_end(key)
            return cached
        nat_01 = load_native_rgb_01(path)
        nat_mask = _estimate_tissue_mask_fast_01(nat_01, is_he=is_he)
        slide_lap = compute_native_laplacian_var_255(nat_01, is_he=is_he, tissue_mask_01=nat_mask)
        phys_01, _ = normalize_pitch_07x_rgb01(nat_01)
        blurred = cv2.GaussianBlur(phys_01, (0, 0), sigmaX=1.15, sigmaY=1.15)
        th = max(self.patch_size, int(round(blurred.shape[0] * 0.40)))
        tw = max(self.patch_size, int(round(blurred.shape[1] * 0.40)))
        down_01 = cv2.resize(blurred, (tw, th), interpolation=cv2.INTER_AREA)
        down_u8 = np.clip(np.rint(down_01 * 255.0), 0.0, 255.0).astype(np.uint8)
        mask_f32 = _estimate_tissue_mask_fast_01(down_01, is_he=is_he)
        entry = {
            "phys_u8": down_u8,
            "integral": cv2.integral(mask_f32),
            "slide_lap": float(slide_lap),
            "native_hw": (th, tw),
        }
        self._psf_10x_to_4x_cache[key] = entry
        while len(self._psf_10x_to_4x_cache) > 96:
            self._psf_10x_to_4x_cache.popitem(last=False)
        return entry

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if (
            self.mode == "unpaired"
            and self.magnification == "4X"
            and self.cfg.augment
            and self._train_10x_tho_pool
            and self._train_10x_he_pool
            and self._rng.random() < 0.30
        ):
            t10_rec = self._rng.choice(self._train_10x_tho_pool)
            t10_entry = self._get_cached_10x_down_4x_psf(t10_rec.path, is_he=False)
            tho_patch, tho_frac, coords = self._sample_patch_from_u8_integral(
                t10_entry["phys_u8"], t10_entry["integral"]
            )
            h10_rec = self._rng.choice(self._train_10x_he_pool)
            h10_entry = self._get_cached_10x_down_4x_psf(h10_rec.path, is_he=True)
            for _ in range(4):
                if h10_entry["slide_lap"] >= self.min_he_lap_255:
                    break
                cand_h = self._rng.choice(self._train_10x_he_pool)
                cand_e = self._get_cached_10x_down_4x_psf(cand_h.path, is_he=True)
                if cand_e["slide_lap"] > h10_entry["slide_lap"]:
                    h10_rec, h10_entry = cand_h, cand_e
            he_patch, he_frac, _ = self._sample_patch_from_u8_integral(
                h10_entry["phys_u8"], h10_entry["integral"]
            )
            tho_patch = _apply_d4_tensor(
                tho_patch, k_rot=self._rng.randint(0, 3), flip_h=self._rng.random() < 0.5, flip_v=self._rng.random() < 0.5
            )
            he_patch = _apply_d4_tensor(
                he_patch, k_rot=self._rng.randint(0, 3), flip_h=self._rng.random() < 0.5, flip_v=self._rng.random() < 0.5
            )
            m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
            g_pair = compute_detached_pair_gate(0.0, iou_floor=self.cfg.pair_iou_floor, iou_span=self.cfg.pair_iou_span)
            return {
                "unstained": tho_patch,
                "he": he_patch,
                "m_glass": m_glass,
                "m_tissue": m_tissue,
                "mag": "4X",
                "mode": "unpaired",
                "is_paired": False,
                "pair_iou": 0.0,
                "g_pair": g_pair,
                "transform_3x3": torch.eye(3, dtype=torch.float32),
                "he_native_laplacian_var_255": float(max(self.min_he_lap_255, h10_entry["slide_lap"])),
                "tho_was_07x_upscaled": False,
                "he_was_07x_upscaled": False,
                "patient_hash_unstained": t10_rec.patient_hash,
                "patient_hash_he": h10_rec.patient_hash,
                "unstained_path": str(t10_rec.path),
                "he_path": str(h10_rec.path),
                "unstained_tissue_frac": float(tho_frac),
                "he_tissue_frac": float(he_frac),
                "native_hw": torch.tensor(t10_entry["native_hw"], dtype=torch.int64),
                "crop_yx": torch.tensor(coords, dtype=torch.int64),
            }

        tho_rec, paired_he_rec = self.base.active_items[idx]
        tho_entry = self._get_cached_slide_u8(tho_rec.path, is_he=False)
        native_hw = tho_entry["native_hw"]
        tho_was_07x = tho_entry["was_07x"]

        if self.mode == "unpaired":
            # §1.2(2) Dual-Pitch 0.70x / 1.00x training for 4X (25% anti-aliased 0.70x pitch matching 2688x1512 frames!)
            use_07x_pitch = (
                self.magnification == "4X"
                and self.cfg.augment
                and min(tho_entry["phys_u8"].shape[0], tho_entry["phys_u8"].shape[1]) >= int(round(self.patch_size / 0.70))
                and self._rng.random() < 0.25
            )
            if use_07x_pitch:
                t_07_u8 = cv2.resize(
                    tho_entry["phys_u8"],
                    (max(self.patch_size, int(round(tho_entry["phys_u8"].shape[1] * 0.70))), max(self.patch_size, int(round(tho_entry["phys_u8"].shape[0] * 0.70)))),
                    interpolation=cv2.INTER_AREA,
                )
                m_07 = cv2.resize(tho_entry["mask_f32"], (t_07_u8.shape[1], t_07_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
                tho_patch, tho_frac, coords = self._sample_patch_from_u8_integral(t_07_u8, cv2.integral(m_07))
            else:
                tho_patch, tho_frac, coords = self._sample_patch_from_u8_integral(
                    tho_entry["phys_u8"], tho_entry["integral"]
                )
            he_patch, he_rec, he_lap_255, he_frac, he_was_07x = self._sample_sharp_he_unpaired(idx)

            if self.cfg.augment:
                tho_patch = _apply_d4_tensor(
                    tho_patch,
                    k_rot=self._rng.randint(0, 3),
                    flip_h=self._rng.random() < 0.5,
                    flip_v=self._rng.random() < 0.5,
                )
                he_patch = _apply_d4_tensor(
                    he_patch,
                    k_rot=self._rng.randint(0, 3),
                    flip_h=self._rng.random() < 0.5,
                    flip_v=self._rng.random() < 0.5,
                )

            m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
            g_pair = compute_detached_pair_gate(
                0.0, iou_floor=self.cfg.pair_iou_floor, iou_span=self.cfg.pair_iou_span
            )
            return {
                "unstained": tho_patch,
                "he": he_patch,
                "m_glass": m_glass,
                "m_tissue": m_tissue,
                "mag": self.magnification,
                "mode": "unpaired",
                "is_paired": False,
                "pair_iou": 0.0,
                "g_pair": g_pair,
                "transform_3x3": torch.eye(3, dtype=torch.float32),
                "he_native_laplacian_var_255": float(he_lap_255),
                "tho_was_07x_upscaled": bool(tho_was_07x),
                "he_was_07x_upscaled": bool(he_was_07x),
                "patient_hash_unstained": tho_rec.patient_hash,
                "patient_hash_he": he_rec.patient_hash,
                "unstained_path": str(tho_rec.path),
                "he_path": str(he_rec.path),
                "unstained_tissue_frac": float(tho_frac),
                "he_tissue_frac": float(he_frac),
                "native_hw": torch.tensor(native_hw, dtype=torch.int64),
                "crop_yx": torch.tensor(coords, dtype=torch.int64),
            }

        # Misaligned-Paired branch (same patient, same magnification, strict 3x3 warpPerspective)
        assert paired_he_rec is not None
        chosen_he_rec = paired_he_rec
        he_entry_p = self._get_cached_slide_u8(chosen_he_rec.path, is_he=True)
        he_slide_lap = he_entry_p["slide_lap"]

        # If chosen serial H&E fails 1:1 focus QC (< 25.0), search same-patient sharp alternatives first
        if he_slide_lap < self.min_he_lap_255:
            self._rejected_blurry_he.add(str(chosen_he_rec.path))
            same_pat_cands = [
                r
                for r in self.base.he_by_mag.get(self.magnification, [])
                if r.patient_hash == tho_rec.patient_hash and str(r.path) not in self._rejected_blurry_he
            ]
            for alt_rec in same_pat_cands:
                alt_entry = self._get_cached_slide_u8(alt_rec.path, is_he=True)
                if alt_entry["slide_lap"] >= self.min_he_lap_255:
                    chosen_he_rec = alt_rec
                    he_entry_p = alt_entry
                    he_slide_lap = alt_entry["slide_lap"]
                    break

        # If this patient has zero sharp H&E slides, retry another sharp active_item so batch stays sharp
        if he_slide_lap < self.min_he_lap_255 and len(self.base.active_items) > 1:
            for shift in range(1, min(len(self.base.active_items), self.cfg.max_focus_retries + 1)):
                alt_t, alt_h = self.base.active_items[(idx + shift) % len(self.base.active_items)]
                if alt_h is None or str(alt_h.path) in self._rejected_blurry_he:
                    continue
                alt_h_entry = self._get_cached_slide_u8(alt_h.path, is_he=True)
                if alt_h_entry["slide_lap"] >= self.min_he_lap_255:
                    tho_rec, chosen_he_rec = alt_t, alt_h
                    tho_entry = self._get_cached_slide_u8(tho_rec.path, is_he=False)
                    native_hw = tho_entry["native_hw"]
                    tho_was_07x = tho_entry["was_07x"]
                    he_entry_p = alt_h_entry
                    he_slide_lap = alt_h_entry["slide_lap"]
                    break

        he_was_07x = he_entry_p["was_07x"]
        pair_key = (str(tho_rec.path), str(chosen_he_rec.path))
        pair_cached = self._aligned_pair_u8_cache.get(pair_key)
        if pair_cached is not None:
            self._aligned_pair_u8_cache.move_to_end(pair_key)
            he_aligned_u8 = pair_cached["he_aligned_u8"]
            H_3x3 = pair_cached["H_3x3"]
            pair_iou = pair_cached["pair_iou"]
            joint_integral = pair_cached["joint_integral"]
        else:
            tho_phys_01 = tho_entry["phys_u8"].astype(np.float32) * (1.0 / 255.0)
            he_phys_01 = he_entry_p["phys_u8"].astype(np.float32) * (1.0 / 255.0)
            if self.cfg.prealign_3x3:
                he_aligned_01, H_3x3, pair_iou = align_misaligned_pair_3x3(tho_phys_01, he_phys_01)
                self._alignment_cache_phys[pair_key] = (H_3x3, pair_iou)
            else:
                H_3x3 = np.eye(3, dtype=np.float64)
                he_aligned_01 = he_phys_01
                pair_iou = 0.0
            he_aligned_u8 = np.clip(np.rint(he_aligned_01 * 255.0), 0.0, 255.0).astype(np.uint8)
            he_t = torch.from_numpy(np.ascontiguousarray(he_aligned_01.transpose(2, 0, 1))).unsqueeze(0)
            _, mt_he, _ = white_balance_he_and_chromatic_mask(he_t)
            mt_he_np = mt_he[0, 0].numpy().astype(np.float32)
            mt_tho_np = tho_entry["mask_f32"]
            ch_m = min(mt_tho_np.shape[0], mt_he_np.shape[0])
            cw_m = min(mt_tho_np.shape[1], mt_he_np.shape[1])
            jm = np.zeros_like(mt_tho_np, dtype=np.float32)
            jm[:ch_m, :cw_m] = np.minimum(mt_tho_np[:ch_m, :cw_m], mt_he_np[:ch_m, :cw_m])
            if float(jm.max()) < 0.10:
                jm[:ch_m, :cw_m] = 0.5 * (mt_tho_np[:ch_m, :cw_m] + mt_he_np[:ch_m, :cw_m])
            joint_integral = cv2.integral(jm)
            self._aligned_pair_u8_cache[pair_key] = {
                "he_aligned_u8": he_aligned_u8,
                "H_3x3": H_3x3,
                "pair_iou": float(pair_iou),
                "joint_integral": joint_integral,
            }
            while len(self._aligned_pair_u8_cache) > 64:
                self._aligned_pair_u8_cache.popitem(last=False)

        tho_patch, _, coords = self._sample_patch_from_u8_integral(tho_entry["phys_u8"], joint_integral)
        ps = self.patch_size
        hh_a, hw_a = he_aligned_u8.shape[:2]
        if hh_a < ps or hw_a < ps:
            he_work_u8 = np.pad(
                he_aligned_u8,
                ((0, max(0, ps - hh_a)), (0, max(0, ps - hw_a)), (0, 0)),
                mode="constant",
                constant_values=247,
            )
        else:
            he_work_u8 = he_aligned_u8
        y0, x0 = coords
        he_crop_u8 = he_work_u8[y0 : y0 + ps, x0 : x0 + ps]
        he_patch = torch.from_numpy(np.ascontiguousarray(he_crop_u8.transpose(2, 0, 1))).to(torch.float32) * (2.0 / 255.0) - 1.0
        he_lap_native = max(he_slide_lap, self._native_crop_laplacian_255(he_entry_p["nat_u8"], he_was_07x, coords))

        if self.cfg.augment:
            k_rot = self._rng.randint(0, 3)
            fh = self._rng.random() < 0.5
            fv = self._rng.random() < 0.5
            tho_patch = _apply_d4_tensor(tho_patch, k_rot=k_rot, flip_h=fh, flip_v=fv)
            he_patch = _apply_d4_tensor(he_patch, k_rot=k_rot, flip_h=fh, flip_v=fv)

        m_glass, m_tissue = compute_adaptive_tissue_glass_masks((tho_patch * 0.5 + 0.5).clamp(0.0, 1.0))
        _, m_he_tissue, _ = white_balance_he_and_chromatic_mask((he_patch * 0.5 + 0.5).clamp(0.0, 1.0))
        g_pair = compute_detached_pair_gate(
            pair_iou, iou_floor=self.cfg.pair_iou_floor, iou_span=self.cfg.pair_iou_span
        )
        return {
            "unstained": tho_patch,
            "he": he_patch,
            "m_glass": m_glass,
            "m_tissue": m_tissue,
            "mag": self.magnification,
            "mode": "misaligned_paired",
            "is_paired": True,
            "pair_iou": float(pair_iou),
            "g_pair": g_pair,
            "transform_3x3": torch.from_numpy(H_3x3.astype(np.float32)),
            "he_native_laplacian_var_255": float(he_lap_native),
            "tho_was_07x_upscaled": bool(tho_was_07x),
            "he_was_07x_upscaled": bool(he_was_07x),
            "patient_hash_unstained": tho_rec.patient_hash,
            "patient_hash_he": chosen_he_rec.patient_hash,
            "unstained_path": str(tho_rec.path),
            "he_path": str(chosen_he_rec.path),
            "unstained_tissue_frac": float(m_tissue.mean().item()),
            "he_tissue_frac": float(m_he_tissue.mean().item()),
            "native_hw": torch.tensor(native_hw, dtype=torch.int64),
            "crop_yx": torch.tensor(coords, dtype=torch.int64),
        }


class _SynthAugmentedDataLoader:
    """Wraps a `DataLoader` to inject detached `g_pair` & optional `synth_pair_fn` + Dual-Source CutMix."""

    def __init__(
        self,
        loader: DataLoader,
        cfg: SlotBTrainDataConfig,
        synth_pair_fn: Optional[SynthPairFn] = None,
    ) -> None:
        self.loader = loader
        self.dataset = loader.dataset
        self.cfg = cfg
        self.synth_pair_fn = synth_pair_fn
        self._rng = random.Random(cfg.seed + 777)

    def __len__(self) -> int:
        return len(self.loader)

    def enrich_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if "g_pair" in batch and isinstance(batch["g_pair"], torch.Tensor):
            batch["g_pair"] = batch["g_pair"].detach().float()
        elif "pair_iou" in batch:
            batch["g_pair"] = compute_detached_pair_gate(
                batch["pair_iou"], iou_floor=self.cfg.pair_iou_floor, iou_span=self.cfg.pair_iou_span
            )

        if self.synth_pair_fn is not None:
            he_01 = (batch["he"].detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
            tho_syn, he_can, c_h, c_e, m_he_t = self.synth_pair_fn(he_01, self.cfg.magnification)
            batch["tho_synth"] = tho_syn.detach()
            batch["he_canon"] = he_can.detach()
            batch["c_h"] = c_h.detach()
            batch["c_e"] = c_e.detach()
            batch["m_he_tissue"] = m_he_t.detach()
            cutmix_d = apply_dual_source_spatial_cutmix(
                real_unstained_m11=batch["unstained"],
                real_he_m11=batch["he"],
                tho_synth_m11=batch["tho_synth"],
                he_canon_m11=batch["he_canon"],
                synth_replay_ratio=self.cfg.synth_replay_ratio,
                cutmix_prob=self.cfg.cutmix_prob,
                rng=self._rng,
            )
            batch.update(cutmix_d)
        return batch

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for batch in self.loader:
            yield self.enrich_batch(batch)


class _MixedSlotBLoader:
    """Alternates/mixes `unpaired` and `misaligned_paired` batches according to `unpaired_batch_prob`."""

    def __init__(
        self,
        unpaired_loader: Optional[_SynthAugmentedDataLoader],
        misaligned_loader: Optional[_SynthAugmentedDataLoader],
        cfg: SlotBTrainDataConfig,
    ) -> None:
        self.unpaired_loader = unpaired_loader
        self.misaligned_loader = misaligned_loader
        self.cfg = cfg
        self._rng = random.Random(cfg.seed + 991)

    def __len__(self) -> int:
        n_u = len(self.unpaired_loader) if self.unpaired_loader is not None else 0
        n_m = len(self.misaligned_loader) if self.misaligned_loader is not None else 0
        return max(1, n_u + n_m)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        if self.unpaired_loader is not None and self.misaligned_loader is None:
            yield from self.unpaired_loader
            return
        if self.misaligned_loader is not None and self.unpaired_loader is None:
            yield from self.misaligned_loader
            return
        assert self.unpaired_loader is not None and self.misaligned_loader is not None
        it_u = iter(self.unpaired_loader)
        it_m = iter(self.misaligned_loader)
        total = len(self)
        for _ in range(total):
            choose_u = self._rng.random() < float(self.cfg.unpaired_batch_prob)
            if choose_u:
                try:
                    yield next(it_u)
                except StopIteration:
                    it_u = iter(self.unpaired_loader)
                    yield next(it_u)
            else:
                try:
                    yield next(it_m)
                except StopIteration:
                    it_m = iter(self.misaligned_loader)
                    yield next(it_m)


class SlotBTrainLoaders(dict):
    """Dict-compatible container exposing `['unpaired']`, `['misaligned_paired']`, and `['mixed']`."""

    def __init__(
        self,
        mapping: Dict[str, Any],
        config: SlotBTrainDataConfig,
        synth_pair_fn: Optional[SynthPairFn],
    ) -> None:
        super().__init__(mapping)
        self.config = config
        self.magnification = config.magnification
        self.synth_pair_fn = synth_pair_fn

    @property
    def unpaired(self) -> Optional[_SynthAugmentedDataLoader]:
        return self.get("unpaired")

    @property
    def misaligned_paired(self) -> Optional[_SynthAugmentedDataLoader]:
        return self.get("misaligned_paired")

    @property
    def mixed(self) -> _MixedSlotBLoader:
        return self["mixed"]


def build_slot_b_train_loaders(
    config: Optional[SlotBTrainDataConfig] = None,
    synth_pair_fn: Optional[SynthPairFn] = None,
    **kwargs: Any,
) -> SlotBTrainLoaders:
    """Build train-only Slot B DataLoaders (`4X` or `10X` isolated, `0%` val/test leakage).

    Supports both `build_slot_b_train_loaders(cfg, synth_pair_fn=...)` and direct keyword construction
    `build_slot_b_train_loaders(data_roots=..., magnification='10X', enable_synth_pairs=True)`.
    """
    if config is None:
        cfg = SlotBTrainDataConfig(**kwargs)
    else:
        if kwargs:
            merged = {**config.__dict__, **kwargs}
            cfg = SlotBTrainDataConfig(**merged)
        else:
            cfg = config

    guard_no_test_split(cfg.split, allow_test_token=None)
    if cfg.split != "train":
        raise ValueError("build_slot_b_train_loaders strictly permits split='train' only.")

    active_synth_fn = synth_pair_fn
    if active_synth_fn is None and cfg.enable_synth_pairs:
        active_synth_fn = build_default_physics_synth_pair_fn(
            randomize=cfg.synth_randomize,
            seed=cfg.seed,
        )

    loaders_map: Dict[str, Any] = {}
    manifest_sha = ""
    non_empty_count = 0
    for mode in cfg.modes:
        ds = SlotBTrainDataset(cfg, mode=mode)
        if not manifest_sha and getattr(ds.base, "manifest", None) is not None:
            manifest_sha = str(ds.base.manifest.manifest_sha256)
        if len(ds) == 0:
            if mode == "misaligned_paired" and len(cfg.modes) > 1:
                loaders_map[mode] = None
                continue
            raise ValueError(
                f"SlotBTrainDataset found 0 valid train items for magnification={cfg.magnification!r}, "
                f"mode={mode!r} under {cfg.data_roots}"
            )
        non_empty_count += 1
        gen = torch.Generator()
        gen.manual_seed(cfg.seed + (11 if mode == "unpaired" else 29))
        mp_ctx = "spawn" if (int(cfg.num_workers) > 0 and torch.cuda.is_available()) else None

        def _worker_init(_wid: int) -> None:
            cv2.setNumThreads(0)
            torch.set_num_threads(1)

        raw_loader = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=cfg.drop_last,
            generator=gen,
            multiprocessing_context=mp_ctx,
            worker_init_fn=_worker_init if int(cfg.num_workers) > 0 else None,
        )
        loaders_map[mode] = _SynthAugmentedDataLoader(raw_loader, cfg, synth_pair_fn=active_synth_fn)

    if non_empty_count == 0:
        raise ValueError(
            f"SlotBTrainDataset found 0 valid train items across modes={cfg.modes!r} "
            f"for magnification={cfg.magnification!r} under {cfg.data_roots}"
        )

    loaders_map["unpaired_loader"] = loaders_map.get("unpaired")
    loaders_map["misaligned_loader"] = loaders_map.get("misaligned_paired")
    loaders_map["manifest_sha256"] = manifest_sha
    loaders_map["mixed"] = _MixedSlotBLoader(
        unpaired_loader=loaders_map.get("unpaired"),
        misaligned_loader=loaders_map.get("misaligned_paired"),
        cfg=cfg,
    )
    return SlotBTrainLoaders(loaders_map, config=cfg, synth_pair_fn=active_synth_fn)


# ---------------------------------------------------------------------------
# CTU_P-EVAL v1.0 Physics, Morphology, Seam (`BIGR`/`OCE`), `AQuA-CTU` & 7 Gates
# ---------------------------------------------------------------------------


def compute_ctump_beer_lambert_stats(
    pred_01: Union[np.ndarray, torch.Tensor],
    magnification: str,
    m_tissue_input: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Measure CTUMP empirical stain angles `(theta_H_deg, theta_E_deg)`, `E_res`, and `green_dip_violation_pct`."""
    mag = normalize_magnification(magnification)
    vh_ref, ve_ref = get_ctump_stain_vectors(mag)
    pred = to_rgb_01_bchw(pred_01)

    if m_tissue_input is not None:
        mt = m_tissue_input.to(pred.device).float()
        if mt.ndim == 3:
            mt = mt.unsqueeze(1)
    else:
        _, mt, _ = white_balance_he_and_chromatic_mask(pred)

    i0 = torch.tensor(CTUMP_SLIDE_I0_RGB, device=pred.device, dtype=torch.float32).view(1, 3, 1, 1)
    wb = (pred / i0).clamp(1e-4, 1.0)
    od = (-torch.log10(wb)).clamp(min=0.0)  # base-10 OD >= 0

    w_ref = torch.tensor(np.stack([vh_ref, ve_ref], axis=1), device=pred.device, dtype=torch.float32)  # (3, 2)
    pinv_ref = torch.linalg.pinv(w_ref)  # (2, 3)
    conc = torch.einsum("sc,bchw->bshw", pinv_ref, od).clamp(min=0.0)
    od_recon = torch.einsum("cs,bshw->bchw", w_ref, conc)

    res_l2 = torch.sqrt(((od - od_recon) ** 2).sum(dim=1, keepdim=True) + 1e-10)
    od_l2 = torch.sqrt((od * od).sum(dim=1, keepdim=True) + 1e-10)

    t_bool = (mt > 0.35) & (od_l2 > 0.08)
    if int(t_bool.sum().item()) < 16:
        t_bool = mt > 0.35
    if int(t_bool.sum().item()) < 8:
        t_bool = torch.ones_like(od_l2, dtype=torch.bool)

    e_res_ratio = float((res_l2[t_bool] / torch.clamp(od_l2[t_bool], min=0.12)).mean().item())

    # Green-dip invariant on stained tissue: both Hematoxylin & Eosin absorb Green relative to R-B chord
    r_wb, g_wb, b_wb = wb[:, 0:1], wb[:, 1:2], wb[:, 2:3]
    green_excess = g_wb - (0.5 * (r_wb + b_wb) + 0.015)
    stained_bool = (mt > 0.35) & (od_l2 > 0.12)
    if int(stained_bool.sum().item()) >= 8:
        green_viol_pct = float((green_excess[stained_bool] > 0.0).float().mean().item()) * 100.0
    else:
        green_viol_pct = 0.0

    # Macenko SVD angle estimation against CTUMP empirical v_H, v_E (works even on 64x64 test patches)
    od_np = od.permute(0, 2, 3, 1).cpu().numpy().reshape(-1, 3)
    mask_np = (mt.cpu().numpy().reshape(-1) > 0.35) & (np.linalg.norm(od_np, axis=1) > 0.10)
    od_valid = od_np[mask_np]
    if od_valid.shape[0] > 32768:
        rng = np.random.default_rng(2026)
        od_valid = od_valid[rng.choice(od_valid.shape[0], size=32768, replace=False)]

    theta_h_deg = 90.0
    theta_e_deg = 90.0
    if od_valid.shape[0] >= 16:
        _, s_vals, vt = np.linalg.svd(od_valid.astype(np.float64), full_matrices=False)
        if s_vals.size >= 2 and s_vals[0] > 1e-6:
            plane = vt[:2, :].copy()
            if plane[0].sum() < 0:
                plane[0] = -plane[0]
            proj = od_valid @ plane.T
            ang = np.arctan2(proj[:, 1], proj[:, 0])
            a1, a2 = np.percentile(ang, [1.5, 98.5])
            v1 = np.clip(np.cos(a1) * plane[0] + np.sin(a1) * plane[1], 0.0, None)
            v2 = np.clip(np.cos(a2) * plane[0] + np.sin(a2) * plane[1], 0.0, None)
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                v1 /= n1
                v2 /= n2
                # Match candidate pair order minimizing total angular discrepancy to CTUMP (v_H, v_E)
                score_12 = float(np.dot(v1, vh_ref) + np.dot(v2, ve_ref))
                score_21 = float(np.dot(v2, vh_ref) + np.dot(v1, ve_ref))
                vh_est, ve_est = (v1, v2) if score_12 >= score_21 else (v2, v1)
                theta_h_deg = math.degrees(math.acos(float(np.clip(abs(np.dot(vh_est, vh_ref)), -1.0, 1.0))))
                theta_e_deg = math.degrees(math.acos(float(np.clip(abs(np.dot(ve_est, ve_ref)), -1.0, 1.0))))

    return {
        "theta_H_deg": round(float(theta_h_deg), 3),
        "theta_E_deg": round(float(theta_e_deg), 3),
        "E_res": round(float(e_res_ratio), 4),
        "green_dip_violation_pct": round(float(green_viol_pct), 4),
    }


@torch.no_grad()
def compute_blur_hallucination_ratio(
    pred_01: Union[np.ndarray, torch.Tensor],
    unstained_01: Union[np.ndarray, torch.Tensor],
    m_tissue: Optional[torch.Tensor] = None,
    subpatch_size: int = 64,
    noise_floor_255: float = 4.0,
) -> float:
    """Measure focus-amplification ratio on the bottom-10% blurriest `THÔ` tissue sub-patches (`G5`, `MPC-17`)."""
    p = to_rgb_01_bchw(pred_01)
    x = to_rgb_01_bchw(unstained_01).to(p.device)
    if m_tissue is None:
        _, mt = compute_adaptive_tissue_glass_masks(x)
    else:
        mt = m_tissue.to(p.device).float()
        if mt.ndim == 3:
            mt = mt.unsqueeze(1)

    _, _, h, w = p.shape
    side = min(subpatch_size, max(16, min(h, w) // 2))
    pairs: List[Tuple[float, float]] = []

    p_np = p.permute(0, 2, 3, 1).cpu().numpy()
    x_np = x.permute(0, 2, 3, 1).cpu().numpy()
    m_np = mt[:, 0].cpu().numpy()

    for b in range(p.shape[0]):
        for y0 in range(0, max(1, h - side + 1), side):
            for x0 in range(0, max(1, w - side + 1), side):
                sub_m = m_np[b, y0 : y0 + side, x0 : x0 + side]
                if float(sub_m.mean()) < 0.30:
                    continue
                v_tho = compute_native_laplacian_var_255(
                    x_np[b, y0 : y0 + side, x0 : x0 + side], is_he=False, tissue_mask_01=sub_m
                )
                v_pred = compute_native_laplacian_var_255(
                    p_np[b, y0 : y0 + side, x0 : x0 + side], is_he=True, tissue_mask_01=sub_m
                )
                pairs.append((v_tho, v_pred))

    if not pairs:
        v_tho_all = compute_native_laplacian_var_255(x_np[0], is_he=False, tissue_mask_01=m_np[0])
        v_pred_all = compute_native_laplacian_var_255(p_np[0], is_he=True, tissue_mask_01=m_np[0])
        return round(float((v_pred_all + noise_floor_255) / (v_tho_all + noise_floor_255)), 4)

    pairs.sort(key=lambda item: item[0])
    k_bottom = max(1, int(math.ceil(0.10 * len(pairs))))
    ratios = [
        (vp + noise_floor_255) / (vt + noise_floor_255)
        for vt, vp in pairs[:k_bottom]
    ]
    return round(float(np.mean(ratios)), 4)


@torch.no_grad()
def compute_bigr_tile_seam_ratio(
    pred_01: Union[np.ndarray, torch.Tensor],
    tile_size: int = 1024,
    overlap: int = 256,
) -> float:
    """Compute local Boundary-to-Interior Gradient Ratio (`BIGR`, Lahiani et al. IEEE JBHI 2021) in OD space (`G6`).

    Compares `|Delta OD|` along each tile boundary line against its immediate flanking interior lines
    (`2..win` px away on the same tissue strip) so outer empty slide-glass margins never bias the denominator.
    """
    p = to_rgb_01_bchw(pred_01)
    _, _, h, w = p.shape
    th = min(tile_size, h)
    tw = min(tile_size, w)
    ov_y = min(overlap, max(0, th - 1))
    ov_x = min(overlap, max(0, tw - 1))
    y_starts = compute_tile_starts(h, th, ov_y)
    x_starts = compute_tile_starts(w, tw, ov_x)

    if len(y_starts) <= 1 and len(x_starts) <= 1:
        return 1.0

    i0 = torch.tensor(CTUMP_SLIDE_I0_RGB, device=p.device, dtype=torch.float32).view(1, 3, 1, 1)
    od = (-torch.log10((p / i0).clamp(1e-4, 1.0))).clamp(min=0.0)
    _, mt = compute_adaptive_tissue_glass_masks(p)
    t_f = (mt > 0.5).float()
    g_f = (mt < 0.2).float()
    t_er = (-F.max_pool2d(-t_f, kernel_size=5, stride=1, padding=2)) > 0.5
    g_er = (-F.max_pool2d(-g_f, kernel_size=5, stride=1, padding=2)) > 0.5

    eps = 1e-3
    seam_vals: List[float] = []
    flank_vals: List[float] = []
    flank_win = min(16, max(4, min(th, tw) // 6))

    if len(y_starts) > 1 and h > 4:
        # Exclude 2-px anatomical tissue<->glass transition rim so biopsy borders don't masquerade as seams
        same_dom_y = ((t_er[:, :, 1:, :] & t_er[:, :, :-1, :]) | (g_er[:, :, 1:, :] & g_er[:, :, :-1, :])).float()
        diff_y = torch.abs(od[:, :, 1:, :] - od[:, :, :-1, :]).mean(dim=1, keepdim=True)
        denom_y = same_dom_y.sum(dim=(0, 1, 3)).clamp(min=1.0)
        dy = ((diff_y * same_dom_y).sum(dim=(0, 1, 3)) / denom_y).cpu().numpy()

        seam_rows: set[int] = set()
        for y0 in y_starts[1:]:
            if 1 <= y0 < h:
                seam_rows.add(y0 - 1)
        for y0 in y_starts[:-1]:
            ye = y0 + th
            if 1 <= ye < h:
                seam_rows.add(ye - 1)
        for sr in sorted(seam_rows):
            flank = [
                float(dy[r])
                for r in range(max(0, sr - flank_win), min(h - 1, sr + flank_win + 1))
                if abs(r - sr) >= 2 and r not in seam_rows
            ]
            if flank:
                seam_vals.append(float(dy[sr]))
                flank_vals.extend(flank)

    if len(x_starts) > 1 and w > 4:
        same_dom_x = ((t_er[:, :, :, 1:] & t_er[:, :, :, :-1]) | (g_er[:, :, :, 1:] & g_er[:, :, :, :-1])).float()
        diff_x = torch.abs(od[:, :, :, 1:] - od[:, :, :, :-1]).mean(dim=1, keepdim=True)
        denom_x = same_dom_x.sum(dim=(0, 1, 2)).clamp(min=1.0)
        dx = ((diff_x * same_dom_x).sum(dim=(0, 1, 2)) / denom_x).cpu().numpy()

        seam_cols: set[int] = set()
        for x0 in x_starts[1:]:
            if 1 <= x0 < w:
                seam_cols.add(x0 - 1)
        for x0 in x_starts[:-1]:
            xe = x0 + tw
            if 1 <= xe < w:
                seam_cols.add(xe - 1)
        for sc in sorted(seam_cols):
            flank = [
                float(dx[c])
                for c in range(max(0, sc - flank_win), min(w - 1, sc + flank_win + 1))
                if abs(c - sc) >= 2 and c not in seam_cols
            ]
            if flank:
                seam_vals.append(float(dx[sc]))
                flank_vals.extend(flank)

    if not seam_vals or not flank_vals:
        return 1.0
    return round(float((float(np.mean(seam_vals)) + eps) / (float(np.mean(flank_vals)) + eps)), 4)


def _infer_with_slide_lock(model: Any, image_unstained: Any, **kwargs: Any) -> Any:
    """Invoke `vs_bench.infer` under `model.slide_global_lock(image_unstained)` when supported (`v3.1`)."""
    lock_fn = getattr(model, "slide_global_lock", None)
    if callable(lock_fn):
        with lock_fn(image_unstained):
            return infer(model, image_unstained, **kwargs)
    return infer(model, image_unstained, **kwargs)


@torch.no_grad()
def compute_oce_50pct_shift(
    model: Any,
    image_unstained_01: np.ndarray,
    pred_base_01: Optional[np.ndarray] = None,
    tile_size: int = 1024,
    overlap: int = 256,
    halo_pad: int = 32,
    stabilize_instance_norm: bool = True,
    seed: int = 2026,
    use_amp: bool = False,
    device: Optional[Union[str, torch.device]] = None,
) -> float:
    """Compute 50%-Shifted Overlap Consistency Error (`OCE`, `delta_od_shift`, `G6`)."""
    h, w = image_unstained_01.shape[:2]
    eff_tile = min(tile_size, h, w)
    if eff_tile < 32:
        return 0.0

    if pred_base_01 is None:
        base_01 = _infer_with_slide_lock(
            model,
            image_unstained_01,
            tile_size=tile_size,
            overlap=min(overlap, max(0, eff_tile // 4)),
            halo_pad=halo_pad,
            blend_space="od",
            stabilize_instance_norm=stabilize_instance_norm,
            seed_spatial_noise=True,
            seed=seed,
            use_amp=use_amp,
            device=device,
        )
    else:
        base_01 = pred_base_01

    shift_y = max(16, (min(tile_size, h) // 2 // 16) * 16)
    shift_x = max(16, (min(tile_size, w) // 2 // 16) * 16)
    shift_y = min(shift_y, max(1, h - 1))
    shift_x = min(shift_x, max(1, w - 1))

    padded_in = cv2.copyMakeBorder(
        image_unstained_01.astype(np.float32),
        shift_y,
        shift_y,
        shift_x,
        shift_x,
        borderType=cv2.BORDER_REFLECT_101,
    )
    shifted_full = _infer_with_slide_lock(
        model,
        padded_in,
        tile_size=tile_size,
        overlap=min(overlap, max(0, eff_tile // 4)),
        halo_pad=halo_pad,
        blend_space="od",
        stabilize_instance_norm=stabilize_instance_norm,
        seed_spatial_noise=True,
        seed=seed,
        use_amp=use_amp,
        device=device,
    )
    shifted_crop = np.asarray(shifted_full)[shift_y : shift_y + h, shift_x : shift_x + w, :3]

    i0 = np.asarray(CTUMP_SLIDE_I0_RGB, dtype=np.float32).reshape(1, 1, 3)
    od_a = -np.log10(np.clip(np.asarray(base_01)[:, :, :3] / i0, 1e-4, 1.0))
    od_b = -np.log10(np.clip(shifted_crop / i0, 1e-4, 1.0))
    return round(float(np.mean(np.abs(od_a - od_b))), 5)


def compute_10x_nuclear_morphology(
    rgb_01: Union[np.ndarray, torch.Tensor],
) -> Dict[str, float]:
    """Deterministic 10X Hematoxylin nuclear instance morphology (`D_nuc`, `A_nuc`, `C_nuc = 4*pi*A/P^2`, `G7`).

    Strictly intended for `10X` frames (never `4X`, obeying Rayleigh/Nyquist invariant `#194`).
    Uses CTUMP `10X` Beer-Lambert Hematoxylin projection + marker-controlled distance watershed.
    """
    t = to_rgb_01_bchw(rgb_01)
    vh_10x, ve_10x = get_ctump_stain_vectors("10X")
    w_mat = np.stack([vh_10x, ve_10x], axis=1).astype(np.float32)
    pinv = np.linalg.pinv(w_mat).astype(np.float32)
    i0 = np.asarray(CTUMP_SLIDE_I0_RGB, dtype=np.float32).reshape(1, 1, 3)

    densities: List[float] = []
    all_areas: List[float] = []
    all_circs: List[float] = []

    _, mt_b, _ = white_balance_he_and_chromatic_mask(t)

    for b in range(t.shape[0]):
        img = np.ascontiguousarray(t[b].permute(1, 2, 0).cpu().numpy(), dtype=np.float32)
        mt = mt_b[b, 0].cpu().numpy()
        od = np.maximum(-np.log10(np.clip(img / i0, 1e-4, 1.0)), 0.0)
        conc = np.maximum(od @ pinv.T, 0.0)
        c_h = conc[..., 0]
        c_e = conc[..., 1]

        ch_s = cv2.GaussianBlur(c_h, (0, 0), sigmaX=0.85)
        t_bool = mt > 0.35
        tissue_px = max(1, int(t_bool.sum()))
        if int(t_bool.sum()) >= 32:
            q_thr = float(np.percentile(ch_s[t_bool], 72.0))
        else:
            q_thr = 0.18
        thr = max(0.16, min(0.45, q_thr))
        nuc_fg = t_bool & (ch_s >= thr) & ((ch_s - 0.45 * c_e) > 0.04)
        fg_u8 = (nuc_fg.astype(np.uint8)) * 255

        if min(img.shape[0], img.shape[1]) >= 96:
            fg_u8 = cv2.morphologyEx(
                fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )

        dist = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 5)
        score = dist + 0.25 * ch_s
        dil = cv2.dilate(score, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        peaks = (fg_u8 > 0) & (score >= dil - 1e-6) & (dist >= 1.2)
        n_mk, markers = cv2.connectedComponents(peaks.astype(np.uint8))

        if n_mk > 1:
            ws_markers = np.zeros(fg_u8.shape, dtype=np.int32)
            ws_markers[fg_u8 == 0] = 1
            ws_markers[markers > 0] = markers[markers > 0].astype(np.int32) + 1
            # Build 3-channel gradient image for OpenCV watershed restricted to nuclear foreground
            ch_u8 = np.clip((1.0 - np.clip(ch_s / max(float(ch_s.max()), 1e-3), 0.0, 1.0)) * 255.0, 0, 255).astype(
                np.uint8
            )
            ws_img = np.repeat(ch_u8[..., None], 3, axis=2)
            cv2.watershed(ws_img, ws_markers)
            labels = np.where((ws_markers > 1) & (fg_u8 > 0), ws_markers - 1, 0)
            max_lbl = int(labels.max())
        else:
            max_lbl_cc, labels = cv2.connectedComponents(fg_u8)
            max_lbl = max_lbl_cc - 1

        valid_count = 0
        if max_lbl > 0:
            from scipy.ndimage import find_objects

            slices = find_objects(labels)
            h_img, w_img = labels.shape
            for idx_lbl, bbox in enumerate(slices):
                if bbox is None:
                    continue
                lbl = idx_lbl + 1
                sy, sx = bbox
                sub_lbl = labels[sy, sx]
                comp_crop = (sub_lbl == lbl).astype(np.uint8)
                px_area = int(comp_crop.sum())
                if px_area < 6 or px_area > 600:
                    continue
                # Pad 1px zero border around tight bbox so boundary contours remain closed & exact
                comp_pad = np.pad(comp_crop * 255, 1, mode="constant", constant_values=0)
                contours, _ = cv2.findContours(comp_pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not contours:
                    continue
                cnt = max(contours, key=cv2.contourArea)
                cnt_smooth = cv2.approxPolyDP(cnt, epsilon=0.45, closed=True)
                poly_area = float(cv2.contourArea(cnt_smooth))
                perim = float(cv2.arcLength(cnt_smooth, True))
                if poly_area >= 4.0 and perim > 1e-3:
                    circ = min(1.0, (4.0 * math.pi * poly_area) / (perim * perim))
                elif perim > 1e-3:
                    circ = min(1.0, (4.0 * math.pi * float(px_area)) / ((perim + 2.0) ** 2))
                else:
                    continue
                valid_count += 1
                all_areas.append(float(px_area))
                all_circs.append(float(circ))

        # Nuclei per 10,000 tissue pixels (100x100 tissue box)
        densities.append(float(valid_count) / max(float(tissue_px) / 10_000.0, 1e-3))

    d_nuc = float(np.mean(densities)) if densities else 0.0
    a_nuc = float(np.median(all_areas)) if all_areas else 0.0
    c_nuc = float(np.median(all_circs)) if all_circs else 0.0
    return {
        "D_nuc": round(d_nuc, 4),
        "A_nuc": round(a_nuc, 3),
        "C_nuc": round(c_nuc, 4),
        "n_nuclei_detected": int(len(all_areas)),
    }


def compute_aqua_ctu_drift(
    pred_01: np.ndarray,
    unstained_01: np.ndarray,
    magnification: str = "10X",
    destain_audit_fn: Optional[Callable[[np.ndarray, str], np.ndarray]] = None,
    drift_reject_threshold: float = 0.28,
) -> Dict[str, Any]:
    """Independent destaining cycle hallucination audit (`AQuA-CTU`, Huang & Ozcan Nat BME 2025, `G7`).

    Maps `Virtual H&E -> Synthetic Unstained Envelope` via an independent physics destainer
    (zero shared weights with generator `G`) and measures meso-scale optical-density envelope drift
    against the input `THÔ` frame.
    """
    mag = normalize_magnification(magnification)
    pred_arr = np.clip(np.asarray(pred_01, dtype=np.float32), 0.0, 1.0)
    tho_arr = np.clip(np.asarray(unstained_01, dtype=np.float32), 0.0, 1.0)
    max_s = max(pred_arr.shape[0], pred_arr.shape[1])
    if max_s > 1024 and destain_audit_fn is None:
        sc = 1024.0 / float(max_s)
        nh = max(32, int(round(pred_arr.shape[0] * sc)))
        nw = max(32, int(round(pred_arr.shape[1] * sc)))
        pred_arr = cv2.resize(pred_arr[:, :, :3], (nw, nh), interpolation=cv2.INTER_AREA)
        tho_arr = cv2.resize(tho_arr[:, :, :3], (nw, nh), interpolation=cv2.INTER_AREA)

    if destain_audit_fn is not None:
        re_tho_01 = np.clip(np.asarray(destain_audit_fn(pred_arr, mag), dtype=np.float32), 0.0, 1.0)
    else:
        try:
            phys_mod = load_physics_simulator_module()
            re_tho_01 = phys_mod.simulate_unstained_brightfield_physics(
                pred_arr, magnification=mag, randomize=False, seed=2026
            )["tho_phys_01"]
        except Exception:
            # Analytical Gladstone-Dale Beer-Lambert dry-mass fallback if simulator file absent
            vh, ve = get_ctump_stain_vectors(mag)
            pinv = np.linalg.pinv(np.stack([vh, ve], axis=1)).astype(np.float32)
            i0 = np.asarray(CTUMP_SLIDE_I0_RGB, dtype=np.float32).reshape(1, 1, 3)
            od = np.maximum(-np.log10(np.clip(pred_arr / i0, 1e-4, 1.0)), 0.0)
            conc = np.maximum(od @ pinv.T, 0.0)
            rho = 0.52 * conc[..., 0] + 0.58 * conc[..., 1]
            re_tho_01 = np.repeat(np.clip(0.75 * np.power(10.0, -0.52 * rho), 0.0, 1.0)[..., None], 3, axis=2)

    def _norm_envelope(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mt_np = _estimate_tissue_mask_fast_01(rgb[:, :, :3], is_he=False)
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        # Background-relative optical drop pooled at 16x16 meso-envelope scale
        glass_sel = mt_np <= 0.35
        bg_lum = float(np.median(lum[glass_sel])) if int(glass_sel.sum()) >= 16 else float(np.percentile(lum, 92.0))
        drop = np.clip((bg_lum - lum) / max(bg_lum, 0.25), 0.0, 1.0) * mt_np
        k = min(17, max(3, (min(rgb.shape[0], rgb.shape[1]) // 16) | 1))
        env = cv2.GaussianBlur(drop.astype(np.float32), (k, k), sigmaX=max(1.5, k * 0.25))
        scale = float(np.percentile(env, 95.0))
        if scale > 0.03:
            env = np.clip(env / scale, 0.0, 1.2)
        return env, mt_np

    env_in, mt_in = _norm_envelope(tho_arr)
    env_re, mt_re = _norm_envelope(re_tho_01)
    union_m = (mt_in > 0.25) | (mt_re > 0.25)

    h, w = env_in.shape
    roi_side = min(128, max(16, min(h, w) // 2))
    roi_drifts: List[float] = []
    for y0 in range(0, max(1, h - roi_side + 1), roi_side):
        for x0 in range(0, max(1, w - roi_side + 1), roi_side):
            sub_u = union_m[y0 : y0 + roi_side, x0 : x0 + roi_side]
            if float(sub_u.mean()) < 0.10:
                continue
            diff = np.abs(
                env_in[y0 : y0 + roi_side, x0 : x0 + roi_side]
                - env_re[y0 : y0 + roi_side, x0 : x0 + roi_side]
            )
            roi_drifts.append(float(np.mean(diff[sub_u])) if bool(sub_u.any()) else float(np.mean(diff)))

    if not roi_drifts:
        full_drift = float(np.mean(np.abs(env_in - env_re)))
        roi_drifts = [full_drift]

    mean_drift = float(np.mean(roi_drifts))
    reject_rate = float(np.mean([1.0 if d > drift_reject_threshold else 0.0 for d in roi_drifts]))
    return {
        "aqua_mean_drift": round(mean_drift, 4),
        "aqua_p95_drift": round(float(np.percentile(roi_drifts, 95.0)), 4),
        "aqua_reject_rate": round(reject_rate, 4),
        "aqua_n_rois": len(roi_drifts),
    }


def compute_j_rank_score(
    metrics_dict: Dict[str, Any],
    all_gates_pass: bool = True,
    num_failed_gates: int = 0,
) -> Dict[str, float]:
    """Compute `CTU_P-EVAL v1.0` composite ranking score `J_rank` (`METHOD_SELECTION.md` §4.3 L369).

    Formula (lower is better; lexicographically penalized by `+1000 * num_failed_gates` on gate veto):
        `J_rank = 0.30*HistoFID_PhikonV2 + 0.30*HistoFID_Midnight + 15.0*KID_path`
        `         + 2.0*(W1(C_H) + W1(C_E)) + 0.20*W1_morph + 0.50*DISTS_quasi_paired`
    """
    fallback_hfid = metrics_dict.get("histofid_floor_ratio_pathology")
    if fallback_hfid is None:
        fid_p = float(metrics_dict.get("fid_pathology", metrics_dict.get("fid", 10.0)))
        fallback_hfid = fid_p / 100.0

    hfid_phikon = float(metrics_dict.get("histofid_floor_ratio_phikon_v2", fallback_hfid))
    hfid_axis2 = float(
        metrics_dict.get(
            "histofid_floor_ratio_midnight",
            metrics_dict.get("histofid_floor_ratio_lunit_dino_vits16", fallback_hfid),
        )
    )

    kid_candidates = [
        metrics_dict[k]
        for k in ("kid_phikon_v2_mean", "kid_midnight_mean", "kid_lunit_dino_vits16_mean")
        if k in metrics_dict and isinstance(metrics_dict[k], (int, float))
    ]
    if kid_candidates:
        kid_bar = max(0.0, float(np.mean(kid_candidates)))
    else:
        kid_bar = max(0.0, float(metrics_dict.get("kid_pathology_mean", metrics_dict.get("kid_mean", 0.0))))

    w1_ch = max(0.0, float(metrics_dict.get("w1_c_h", 0.0)))
    w1_ce = max(0.0, float(metrics_dict.get("w1_c_e", 0.0)))
    w1_morph = max(0.0, float(metrics_dict.get("w1_morph_tilde", 0.0)))
    dists_qp = max(0.0, float(metrics_dict.get("dists_pathology", 0.0)))

    j_raw = (
        0.30 * hfid_phikon
        + 0.30 * hfid_axis2
        + 15.0 * kid_bar
        + 2.0 * (w1_ch + w1_ce)
        + 0.20 * w1_morph
        + 0.50 * dists_qp
    )
    penalty = 0.0 if all_gates_pass else (1000.0 * float(max(1, num_failed_gates)))
    return {
        "j_rank_raw": round(float(j_raw), 5),
        "J_rank": round(float(j_raw + penalty), 5),
    }


def evaluate_slot_b_Gates_G1_G7(
    metrics_dict: Dict[str, Any],
    magnification: str,
    seam_stats: Optional[Dict[str, Any]] = None,
    morph_stats: Optional[Dict[str, Any]] = None,
    aqua_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all 7 `CTU_P-EVAL v1.0` clinical veto gates (`G1–G7`) and compute `J_rank` (`#194`).

    Evaluates both HARD VETO thresholds (`pass`) and clinical acceptance TARGET thresholds
    (`target_pass`) strictly stratified by `magnification` (`'4X'` vs `'10X'`).
    """
    mag = normalize_magnification(magnification)
    m = dict(metrics_dict)
    if seam_stats:
        m.update(seam_stats)
    if morph_stats:
        m.update(morph_stats)
    if aqua_stats:
        m.update(aqua_stats)

    # G1: Two-scale anti-tinting & gland envelope faithfulness
    edge_corr = float(m.get("edge_corr_with_input", 0.0))
    abs_edge = abs(edge_corr)
    macro_corr = float(m.get("macro_corr_with_input", 1.0))
    t_dice = float(m.get("tissue_mask_dice", 1.0))
    g1_hard = (abs_edge <= 0.35) and (macro_corr >= 0.65) and (t_dice >= 0.82)
    g1_target = (abs_edge <= 0.25) and (macro_corr >= 0.75) and (t_dice >= 0.90)

    # G2: 2D-FFT high-frequency angular anisotropy (METHOD_SELECTION.md v1.0 §4.3 L375 & #204:
    # 10X target <= 3.5, FAIL > 5.0; 4X target <= 7.8, FAIL > 10.0)
    aniso = float(m.get("spectral_anisotropy_ratio", 1.0))
    aniso_hard_max = 10.0 if mag == "4X" else 5.0
    aniso_target_max = 7.8 if mag == "4X" else 3.5
    g2_hard = aniso <= aniso_hard_max
    g2_target = aniso <= aniso_target_max

    # G3: CTUMP Beer-Lambert stain fidelity, anti-gray-mud & green-dip invariant
    theta_h = float(m.get("theta_H_deg", m.get("stain_angle_h_deg", 0.0)))
    theta_e = float(m.get("theta_E_deg", m.get("stain_angle_e_deg", 0.0)))
    e_res = float(m.get("E_res", m.get("beer_lambert_residual", 0.0)))
    gray_mud = float(m.get("gray_mud_frac", 0.0))
    biphasic = float(m.get("he_biphasic_sep", 1.5))
    green_viol = float(m.get("green_dip_violation_pct", 0.0))
    g3_hard = (
        theta_h <= 15.0
        and theta_e <= 15.0
        and e_res <= 0.15
        and gray_mud <= 0.15
        and biphasic >= 0.80
        and green_viol <= 5.0
    )
    g3_target = (
        theta_h <= 6.0
        and theta_e <= 6.0
        and e_res <= 0.08
        and gray_mud <= 0.05
        and biphasic >= 1.50
        and green_viol < 1.0
    )

    # G4: Slide glass cleanliness & open gland lumina
    glass_clean = float(m.get("glass_cleanliness", 0.965))
    lumen_pct = float(m.get("lumen_white_pct", 2.0))
    has_glands = bool(m.get("has_gland_lumina", True))
    ref_lumen = m.get("ref_lumen_white_pct")
    g4_hard = (glass_clean >= 0.90) and ((not has_glands) or (lumen_pct >= 0.5))
    if isinstance(ref_lumen, (int, float)) and float(ref_lumen) >= 0.5:
        lumen_rel_ok = abs(lumen_pct - float(ref_lumen)) / float(ref_lumen) <= 0.35
    else:
        lumen_rel_ok = (not has_glands) or (lumen_pct >= 0.5)
    g4_target = (glass_clean >= 0.94) and lumen_rel_ok

    # G5: Two-sided 1:1 sensor clarity band + anti-blur hallucination ratio
    default_lap = 85.0 if mag == "10X" else 180.0
    lap_255 = float(m.get("laplacian_var_255", default_lap))
    blur_halluc = float(m.get("blur_hallucination_ratio", 1.0))
    if mag == "10X":
        lap_hard_ok = 30.0 <= lap_255 <= 220.0
        lap_target_ok = 45.0 <= lap_255 <= 165.0
    else:
        lap_hard_ok = 80.0 <= lap_255 <= 300.0
        lap_target_ok = 110.0 <= lap_255 <= 260.0
    g5_hard = lap_hard_ok and (blur_halluc <= 1.35)
    g5_target = lap_target_ok and (blur_halluc <= 1.25)

    # G6: Tiled seam integrity (BIGR & 50%-shifted OCE)
    bigr = float(m.get("BIGR", m.get("bigr", 1.0)))
    delta_od_shift = float(m.get("delta_od_shift", m.get("oce_delta_od_shift", 0.0)))
    g6_hard = (bigr <= 1.25) and (delta_od_shift <= 0.050)
    g6_target = (bigr <= 1.12) and (delta_od_shift <= 0.025)

    # G7: 10X nuclear morphology (D_nuc, A_nuc, C_nuc >= 0.55) & independent AQuA-CTU cycle drift
    aqua_rej = float(m.get("aqua_reject_rate", 0.0))
    c_nuc = float(m.get("C_nuc", 0.80))
    d_nuc = float(m.get("D_nuc", 10.0))
    a_nuc = float(m.get("A_nuc", 45.0))
    d_nuc_rel_err = m.get("D_nuc_rel_err")
    if mag == "10X":
        dens_hard_ok = (float(d_nuc_rel_err) <= 0.50) if isinstance(d_nuc_rel_err, (int, float)) else (d_nuc > 0.0)
        dens_target_ok = (float(d_nuc_rel_err) <= 0.20) if isinstance(d_nuc_rel_err, (int, float)) else (d_nuc > 0.0)
        g7_hard = (c_nuc >= 0.55) and dens_hard_ok and (aqua_rej <= 0.15)
        g7_target = (0.70 <= c_nuc <= 0.88) and dens_target_ok and (aqua_rej < 0.05)
    else:
        # At 4X, single-nucleus counting is forbidden by Rayleigh/Nyquist optical limit (#194 / L331)
        g7_hard = aqua_rej <= 0.15
        g7_target = aqua_rej < 0.05

    gates = {
        "G1_anti_tinting_macro": {
            "pass": bool(g1_hard),
            "target_pass": bool(g1_target),
            "abs_edge_corr": round(abs_edge, 4),
            "macro_corr": round(macro_corr, 4),
            "tissue_mask_dice": round(t_dice, 4),
        },
        "G2_fft_anti_zebra": {
            "pass": bool(g2_hard),
            "target_pass": bool(g2_target),
            "spectral_anisotropy_ratio": round(aniso, 4),
        },
        "G3_ctump_stain_fidelity": {
            "pass": bool(g3_hard),
            "target_pass": bool(g3_target),
            "theta_H_deg": round(theta_h, 3),
            "theta_E_deg": round(theta_e, 3),
            "E_res": round(e_res, 4),
            "gray_mud_frac": round(gray_mud, 4),
            "he_biphasic_sep": round(biphasic, 4),
            "green_dip_violation_pct": round(green_viol, 4),
        },
        "G4_clean_glass_open_lumen": {
            "pass": bool(g4_hard),
            "target_pass": bool(g4_target),
            "glass_cleanliness": round(glass_clean, 4),
            "lumen_white_pct": round(lumen_pct, 4),
        },
        "G5_native_clarity_anti_halluc": {
            "pass": bool(g5_hard),
            "target_pass": bool(g5_target),
            "laplacian_var_255": round(lap_255, 2),
            "blur_hallucination_ratio": round(blur_halluc, 4),
        },
        "G6_tile_seam_consistency": {
            "pass": bool(g6_hard),
            "target_pass": bool(g6_target),
            "BIGR": round(bigr, 4),
            "delta_od_shift": round(delta_od_shift, 5),
        },
        "G7_morphology_aqua": {
            "pass": bool(g7_hard),
            "target_pass": bool(g7_target),
            "magnification": mag,
            "D_nuc": round(d_nuc, 4) if mag == "10X" else None,
            "A_nuc": round(a_nuc, 3) if mag == "10X" else None,
            "C_nuc": round(c_nuc, 4) if mag == "10X" else None,
            "D_nuc_rel_err": round(float(d_nuc_rel_err), 4)
            if (mag == "10X" and isinstance(d_nuc_rel_err, (int, float)))
            else None,
            "aqua_reject_rate": round(aqua_rej, 4),
        },
    }

    failed_gates = [gname for gname, gval in gates.items() if not gval["pass"]]
    all_pass = len(failed_gates) == 0
    all_target = all(gval["target_pass"] for gval in gates.values())
    j_scores = compute_j_rank_score(m, all_gates_pass=all_pass, num_failed_gates=len(failed_gates))

    # Expose short gate aliases G1..G7 alongside descriptive keys
    short_aliases = {
        "G1": gates["G1_anti_tinting_macro"],
        "G2": gates["G2_fft_anti_zebra"],
        "G3": gates["G3_ctump_stain_fidelity"],
        "G4": gates["G4_clean_glass_open_lumen"],
        "G5": gates["G5_native_clarity_anti_halluc"],
        "G6": gates["G6_tile_seam_consistency"],
        "G7": gates["G7_morphology_aqua"],
    }

    return {
        "magnification": mag,
        "all_pass": bool(all_pass),
        "all_gates_pass": bool(all_pass),
        "all_targets_pass": bool(all_target),
        "num_failed_gates": len(failed_gates),
        "failed_gates": failed_gates,
        "gates": {**gates, **short_aliases},
        "j_rank": j_scores["J_rank"],
        **j_scores,
    }


evaluate_slot_b_gates_g1_g7 = evaluate_slot_b_Gates_G1_G7


def render_slot_b_val_panel_png(
    triplets: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    output_png_path: Union[str, Path],
    magnification: str = "10X",
    step: int = 0,
    crop_size: int = 256,
) -> Path:
    """Export a compact 1:1 native-pixel PNG panel (`THÔ | Virtual H&E | Ref H&E`, zero spatial resize)."""
    out_p = _validate_safe_output_path(output_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not triplets:
        raise ValueError("triplets must contain at least one (tho_01, pred_01, ref_01) tuple")

    rows_u8: List[np.ndarray] = []
    det_rng = random.Random(2026 + int(step))
    sep_v = np.full((1, 2, 3), 230, dtype=np.uint8)

    for tho_01, pred_01, ref_01 in triplets:
        h, w = tho_01.shape[:2]
        cs = min(int(crop_size), h, w, ref_01.shape[0], ref_01.shape[1])
        tho_m11 = torch.from_numpy(np.ascontiguousarray(tho_01[:, :, :3].transpose(2, 0, 1))) * 2.0 - 1.0
        tho_fast_m = torch.from_numpy(_estimate_tissue_mask_fast_01(tho_01, is_he=False)).unsqueeze(0).unsqueeze(0)
        _, _, (y0, x0) = sample_native_tissue_patch(
            tho_m11,
            patch_size=cs,
            is_he=False,
            min_tissue_frac=0.35,
            num_candidates=8,
            rng=det_rng,
            precomputed_mask=tho_fast_m,
        )
        c_tho = np.clip(np.rint(tho_01[y0 : y0 + cs, x0 : x0 + cs, :3] * 255.0), 0, 255).astype(np.uint8)
        c_pred = np.clip(np.rint(pred_01[y0 : y0 + cs, x0 : x0 + cs, :3] * 255.0), 0, 255).astype(np.uint8)

        if ref_01.shape[:2] == tho_01.shape[:2]:
            c_ref = np.clip(np.rint(ref_01[y0 : y0 + cs, x0 : x0 + cs, :3] * 255.0), 0, 255).astype(np.uint8)
        else:
            ref_m11 = torch.from_numpy(np.ascontiguousarray(ref_01[:, :, :3].transpose(2, 0, 1))) * 2.0 - 1.0
            ref_fast_m = torch.from_numpy(_estimate_tissue_mask_fast_01(ref_01, is_he=True)).unsqueeze(0).unsqueeze(0)
            _, _, (ry, rx) = sample_native_tissue_patch(
                ref_m11,
                patch_size=cs,
                is_he=True,
                min_tissue_frac=0.35,
                num_candidates=8,
                rng=det_rng,
                precomputed_mask=ref_fast_m,
            )
            c_ref = np.clip(np.rint(ref_01[ry : ry + cs, rx : rx + cs, :3] * 255.0), 0, 255).astype(np.uint8)

        sv = np.broadcast_to(sep_v, (cs, 2, 3)).copy()
        row = np.concatenate([c_tho, sv, c_pred, sv, c_ref], axis=1)
        rows_u8.append(row)

    target_w = min(r.shape[1] for r in rows_u8)
    trimmed_rows = [r[:, :target_w, :] for r in rows_u8]
    sep_h = np.full((2, target_w, 3), 230, dtype=np.uint8)

    body_parts: List[np.ndarray] = []
    for idx, r in enumerate(trimmed_rows):
        if idx > 0:
            body_parts.append(sep_h)
        body_parts.append(r)
    body = np.concatenate(body_parts, axis=0)

    header_h = 24
    header = np.full((header_h, target_w, 3), 28, dtype=np.uint8)
    col_w = (target_w - 4) // 3
    labels = [
        f"{magnification.upper()} s{step} | THO (1:1)",
        "Virtual H&E (1:1)",
        "Ref H&E (1:1)",
    ]
    for ci, lbl in enumerate(labels):
        tx = ci * (col_w + 2) + 6
        cv2.putText(header, lbl, (tx, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)

    panel = np.concatenate([header, body], axis=0)
    Image.fromarray(panel, mode="RGB").save(out_p, format="PNG", optimize=True)
    return out_p


def _extract_1to1_eval_crops(
    rgb_01: np.ndarray,
    is_he: bool,
    crop_size: int,
    num_crops: int,
    seed: int,
) -> List[np.ndarray]:
    """Extract deterministic 1:1 native tissue crops (`Crop-Eval`, Graikos et al. CVPR 2024)."""
    h, w = rgb_01.shape[:2]
    cs = min(crop_size, h, w)
    if num_crops <= 1 or (h <= cs and w <= cs):
        return [rgb_01]
    mask_f32 = _estimate_tissue_mask_fast_01(rgb_01[:, :, :3], is_he=is_he)
    integral = cv2.integral(mask_f32)
    max_y = max(0, h - cs)
    max_x = max(0, w - cs)
    area = float(max(1, cs * cs))
    det_rng = random.Random(seed)
    crops: List[np.ndarray] = []
    for _ in range(num_crops):
        best_yx = (0, 0)
        best_frac = -1.0
        for _ in range(8):
            y0 = det_rng.randint(0, max_y) if max_y > 0 else 0
            x0 = det_rng.randint(0, max_x) if max_x > 0 else 0
            frac = float(
                integral[y0 + cs, x0 + cs] - integral[y0, x0 + cs] - integral[y0 + cs, x0] + integral[y0, x0]
            ) / area
            if frac > best_frac:
                best_frac = frac
                best_yx = (y0, x0)
            if frac >= 0.45:
                break
        by, bx = best_yx
        crops.append(np.ascontiguousarray(rgb_01[by : by + cs, bx : bx + cs, :3], dtype=np.float32))
    return crops


_FM_JUDGE_CACHE: Dict[Tuple[str, str], PathologyFeatureExtractor] = {}


def _get_cached_fm_judge(backend_id: str, eval_dev: torch.device) -> PathologyFeatureExtractor:
    key = (str(eval_dev), backend_id)
    ext = _FM_JUDGE_CACHE.get(key)
    if ext is None:
        ext = PathologyFeatureExtractor(backend=backend_id, allow_download=True, device=eval_dev)
        _FM_JUDGE_CACHE[key] = ext
    return ext


@torch.no_grad()
def evaluate_slot_b_on_val(
    model: Any,
    data_roots: Union[str, Path, Sequence[Union[str, Path]]],
    magnification: str,
    output_dir: Union[str, Path],
    step: int,
    split: str = "val",
    manifest: Optional[Union[str, Path, PatientSplitManifest]] = None,
    manifest_path: Optional[Union[str, Path, PatientSplitManifest]] = None,
    patch_size: int = 512,
    tile_size: int = 1024,
    overlap: int = 256,
    halo_pad: int = 32,
    stabilize_instance_norm: bool = True,
    pair_iou_threshold: float = 0.45,
    allow_download: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    use_amp: bool = False,
    max_val_slides: int = 0,
    max_val_unpaired: int = 0,
    max_val_paired: int = 0,
    crops_per_slide: int = 3,
    crop_eval_size: int = 256,
    oce_audit_samples: int = 2,
    panel_crop_size: int = 256,
    max_panel_rows: int = 3,
    seed: int = 2026,
    custom_pathology_extractor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    destain_audit_fn: Optional[Callable[[np.ndarray, str], np.ndarray]] = None,
    save_preds_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run periodic `VAL` evaluation for Slot B (`HARD VETO` on `split != 'val'`).

    Executes Full-FOV tiled OD-cosine inference, evaluates Unpaired + Quasi-Paired $3 \times 3$
    (`pair_iou >= 0.45`) streams, independent FM judges (`Phikon-v2` + `Midnight`/`lunit_dino_vits16`
    on Colab when `allow_download=True`; `lunit_bt_rn50` offline locally), all 7 gates `G1–G7`,
    `J_rank`, and writes both JSON report and 1:1 native PNG panel (`THÔ | Virtual H&E | Ref H&E`).
    """
    _ = patch_size  # accepted for train.py compatibility; Full-FOV tiling uses tile_size
    checked_split = guard_no_test_split(split, allow_test_token=None)
    if checked_split != "val":
        raise ValueError(f"evaluate_slot_b_on_val is hard-locked to split='val'; got split={split!r}")
    mag = normalize_magnification(magnification)
    safe_out_dir = _validate_safe_output_path(output_dir)
    safe_out_dir.mkdir(parents=True, exist_ok=True)

    active_manifest = manifest if manifest is not None else (manifest_path if manifest_path is not None else DEFAULT_MANIFEST_PATH)
    roots = [Path(data_roots)] if isinstance(data_roots, (str, Path)) else [Path(p) for p in data_roots]
    if isinstance(active_manifest, PatientSplitManifest):
        man = active_manifest
    elif active_manifest is not None and Path(active_manifest).is_file():
        man = load_patient_split_manifest(active_manifest, allowed_root=None)
    else:
        man = build_patient_split_from_roots(roots, seed=seed)

    val_hashes = man.allowed_hashes("val")
    all_records, _ = discover_deduplicated_slides(
        roots, known_hashes=man.all_known_hashes or None, default_magnification=mag
    )
    val_records = [r for r in all_records if r.patient_hash in val_hashes and r.magnification == mag]
    all_val_tho = [r for r in val_records if r.domain == "tho"]
    val_leaf_counts = Counter(r.path.stem.lower() for r in all_val_tho)
    val_hash_stem_counts = Counter((r.patient_hash.lower(), r.path.stem.lower()) for r in all_val_tho)
    tho_records = list(all_val_tho)
    he_records = [r for r in val_records if r.domain == "he"]
    if not tho_records or not he_records:
        raise ValueError(
            f"Val split missing slides for magnification={mag!r}: "
            f"found {len(tho_records)} THO and {len(he_records)} HE slides."
        )

    eff_cap = int(max_val_slides) if int(max_val_slides) > 0 else int(max_val_unpaired)
    if eff_cap > 0:
        tho_records = tho_records[:eff_cap]
        he_records = he_records[: max(2, eff_cap)]

    if device is not None:
        eval_dev = torch.device(device)
    elif isinstance(model, torch.nn.Module):
        try:
            eval_dev = next(model.parameters()).device
        except StopIteration:
            eval_dev = torch.device("cpu")
    else:
        eval_dev = torch.device("cpu")

    evaluator = VirtualStainEvaluator(
        custom_pathology_extractor=custom_pathology_extractor,
        enable_inception_fid=bool(allow_download),
        allow_download=bool(allow_download),
        device=eval_dev,
    )

    # Independent FM judges on Colab (Rule #29: strictly skipped when allow_download=False)
    if eval_dev.type == "cuda":
        torch.cuda.empty_cache()
    fm_judges: Dict[str, PathologyFeatureExtractor] = {}
    if allow_download and custom_pathology_extractor is None:
        if getattr(evaluator.path_extractor, "active_backend", "") == "phikon_v2":
            fm_judges["phikon_v2"] = evaluator.path_extractor
        else:
            try:
                fm_judges["phikon_v2"] = _get_cached_fm_judge("phikon_v2", eval_dev)
            except Exception:
                pass
        free_vram_gb = 99.0
        if eval_dev.type == "cuda":
            try:
                free_b, _ = torch.cuda.mem_get_info(eval_dev)
                free_vram_gb = float(free_b) / float(1024**3)
            except Exception:
                free_vram_gb = 0.0
        # Load 1.1B FP32 ViT-Giant Midnight (~4.6 GiB) only when >= 24.0 GiB VRAM is free (A100);
        # on 23 GiB L4 use authorized lightweight orthogonal judge lunit_dino_vits16 + Phikon-v2 (~4x faster VAL!).
        if free_vram_gb >= 24.0:
            try:
                fm_judges["midnight"] = _get_cached_fm_judge("kaiko_midnight", eval_dev)
            except Exception:
                pass
        if "midnight" not in fm_judges:
            try:
                fm_judges["lunit_dino_vits16"] = _get_cached_fm_judge("lunit_dino_vits16", eval_dev)
            except Exception:
                pass

    fm_pred_feats: Dict[str, List[np.ndarray]] = {k: [] for k in fm_judges}
    fm_ref_feats: Dict[str, List[np.ndarray]] = {k: [] for k in fm_judges}

    he_by_pat: Dict[str, List[SlideRecord]] = {}
    for hr in he_records:
        he_by_pat.setdefault(hr.patient_hash, []).append(hr)

    # Pre-load clean unwarped Val H&E references for Stream A (unpaired distribution + morphology)
    ref_phys_slides: List[np.ndarray] = []
    ref_lumen_vals: List[float] = []
    ref_morph_d: List[float] = []
    ref_morph_a: List[float] = []
    ref_morph_c: List[float] = []

    eff_crops = max(1, int(crops_per_slide))
    if len(he_records) * eff_crops < 6:
        eff_crops = max(eff_crops, int(math.ceil(6.0 / max(1, len(he_records)))))

    for r_idx, hr in enumerate(he_records):
        he_raw = load_native_rgb_01(hr.path)
        he_phys, _ = normalize_pitch_07x_rgb01(he_raw)
        ref_phys_slides.append(he_phys)
        he_phys_dev = to_rgb_01_bchw(he_phys).to(eval_dev)
        he_diag = compute_he_stain_and_glass_diagnostics(he_phys_dev)
        ref_lumen_vals.append(float(he_diag["lumen_white_pct"]))
        if mag == "10X":
            rm = compute_10x_nuclear_morphology(he_phys_dev)
            ref_morph_d.append(rm["D_nuc"])
            ref_morph_a.append(rm["A_nuc"])
            ref_morph_c.append(rm["C_nuc"])

        # Feed clean unwarped 1:1 tissue crops into unpaired reference distribution
        r_crops = _extract_1to1_eval_crops(
            he_phys, is_he=True, crop_size=crop_eval_size, num_crops=eff_crops, seed=seed + r_idx * 31
        )
        for rc in r_crops:
            rc_t = to_rgb_01_bchw(rc).to(eval_dev)
            r_feat = evaluator.path_extractor(rc_t).numpy()
            r_inc = evaluator.inc_extractor(rc_t).numpy() if evaluator.inc_extractor is not None else None
            _, mt_r, _ = white_balance_he_and_chromatic_mask(rc_t)
            from tools.vs_bench.metrics import deconvolve_he_beer_lambert, estimate_macenko_stain_vectors

            ch_r, ce_r, od_r, _ = deconvolve_he_beer_lambert(rc_t)
            mac_r = estimate_macenko_stain_vectors(rc_t, mt_r)
            for bkt in (evaluator._global, evaluator._by_mag.setdefault(mag, evaluator._global.__class__())):
                bkt.n_ref += 1
                bkt.ref_path_feats.append(r_feat)
                if r_inc is not None:
                    bkt.ref_inc_feats.append(r_inc)
                bkt.ref_ch_samples.append(evaluator._sample_1d_vals(ch_r, mt_r.to(ch_r.device)))
                bkt.ref_ce_samples.append(evaluator._sample_1d_vals(ce_r, mt_r.to(ce_r.device)))
                bkt.ref_od_samples.append(evaluator._sample_1d_vals(od_r, mt_r.to(od_r.device)))
                if mac_r is not None:
                    bkt.ref_vh_vecs.append(mac_r[0])
                    bkt.ref_ve_vecs.append(mac_r[1])
            for jk, jext in fm_judges.items():
                fm_ref_feats[jk].append(jext(rc_t).numpy())

    ctump_theta_h: List[float] = []
    ctump_theta_e: List[float] = []
    ctump_e_res: List[float] = []
    ctump_green_viol: List[float] = []
    blur_ratios: List[float] = []
    bigr_vals: List[float] = []
    oce_vals: List[float] = []
    pred_morph_d: List[float] = []
    pred_morph_a: List[float] = []
    pred_morph_c: List[float] = []
    aqua_drifts: List[float] = []
    aqua_rejects: List[float] = []

    qp_psnr: List[float] = []
    qp_psnr_t: List[float] = []
    qp_ssim: List[float] = []
    qp_ssim_t: List[float] = []
    qp_scm: List[float] = []
    qp_msssim: List[float] = []
    qp_lpips: List[float] = []
    qp_dists: List[float] = []
    qp_ious: List[float] = []

    panel_triplets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    safe_preds_dir: Optional[Path] = None
    saved_pred_entries: List[Dict[str, str]] = []
    used_pred_stems: set[str] = set()
    if save_preds_dir is not None:
        safe_preds_dir = _validate_safe_output_path(save_preds_dir)
        safe_preds_dir.mkdir(parents=True, exist_ok=True)

    for s_idx, tr in enumerate(tho_records):
        tho_raw = load_native_rgb_01(tr.path)
        tho_phys, _ = normalize_pitch_07x_rgb01(tho_raw)
        eff_tile = min(int(tile_size), tho_phys.shape[0], tho_phys.shape[1])
        eff_tile = max(32, eff_tile)
        eff_ov = min(int(overlap), max(0, eff_tile // 4))

        # Pass-0 Masked Slide-Level Synced GroupNorm for SD-Turbo VAE & UNet (#87, METHOD_SELECTION §3.2.1(ii))
        has_gn = isinstance(model, torch.nn.Module) and any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
        if has_gn:
            from .common_physics import flat_field_white_balance_01, slide_synced_group_norm

            ref_side = min(512, (tho_phys.shape[0] // 16) * 16, (tho_phys.shape[1] // 16) * 16)
            ref_side = max(32, ref_side)
            tho_t_m11 = torch.from_numpy(np.ascontiguousarray(tho_phys.transpose(2, 0, 1))) * 2.0 - 1.0
            tho_fast_m = torch.from_numpy(_estimate_tissue_mask_fast_01(tho_phys, is_he=False)).unsqueeze(0).unsqueeze(0)
            ref_crop, _, _ = sample_native_tissue_patch(
                tho_t_m11, patch_size=ref_side, is_he=False, num_candidates=8, precomputed_mask=tho_fast_m
            )
            ref_crop_dev = ref_crop.unsqueeze(0).to(eval_dev, dtype=torch.float32)
            _, ref_mt, _ = flat_field_white_balance_01((ref_crop_dev * 0.5 + 0.5).clamp(0.0, 1.0), magnification=mag)
        else:
            ref_crop_dev = None
            ref_mt = None

        def _run_slide_infer_and_oce() -> Tuple[np.ndarray, Optional[float]]:
            p_arr = np.asarray(
                _infer_with_slide_lock(
                    model,
                    tho_phys,
                    tile_size=eff_tile,
                    overlap=eff_ov,
                    halo_pad=int(halo_pad),
                    blend_space="od",
                    stabilize_instance_norm=stabilize_instance_norm,
                    seed_spatial_noise=True,
                    seed=int(seed) + s_idx,
                    use_amp=use_amp,
                    device=eval_dev,
                ),
                dtype=np.float32,
            )
            oce_v: Optional[float] = None
            if s_idx < int(oce_audit_samples):
                oce_v = compute_oce_50pct_shift(
                    model,
                    tho_phys,
                    pred_base_01=p_arr,
                    tile_size=eff_tile,
                    overlap=eff_ov,
                    halo_pad=int(halo_pad),
                    stabilize_instance_norm=stabilize_instance_norm,
                    seed=int(seed) + s_idx,
                    use_amp=use_amp,
                    device=eval_dev,
                )
            return p_arr, oce_v

        if has_gn and ref_crop_dev is not None:
            from .common_physics import slide_synced_group_norm

            with slide_synced_group_norm(model, ref_crop_dev, m_tissue=ref_mt, enabled=True):
                pred_01, cur_oce = _run_slide_infer_and_oce()
        else:
            pred_01, cur_oce = _run_slide_infer_and_oce()

        if safe_preds_dir is not None:
            if tho_raw.shape[:2] != tho_phys.shape[:2]:
                nat_tile = min(int(tile_size), tho_raw.shape[0], tho_raw.shape[1])
                nat_tile = max(32, nat_tile)
                nat_ov = min(int(overlap), max(0, nat_tile // 4))
                if has_gn and ref_crop_dev is not None:
                    from .common_physics import slide_synced_group_norm

                    with slide_synced_group_norm(model, ref_crop_dev, m_tissue=ref_mt, enabled=True):
                        pred_nat = np.asarray(
                            _infer_with_slide_lock(
                                model,
                                tho_raw,
                                tile_size=nat_tile,
                                overlap=nat_ov,
                                halo_pad=int(halo_pad),
                                blend_space="od",
                                stabilize_instance_norm=stabilize_instance_norm,
                                seed_spatial_noise=True,
                                seed=int(seed) + s_idx,
                                use_amp=use_amp,
                                device=eval_dev,
                            ),
                            dtype=np.float32,
                        )[:, :, :3]
                else:
                    pred_nat = np.asarray(
                        _infer_with_slide_lock(
                            model,
                            tho_raw,
                            tile_size=nat_tile,
                            overlap=nat_ov,
                            halo_pad=int(halo_pad),
                            blend_space="od",
                            stabilize_instance_norm=stabilize_instance_norm,
                            seed_spatial_noise=True,
                            seed=int(seed) + s_idx,
                            use_amp=use_amp,
                            device=eval_dev,
                        ),
                        dtype=np.float32,
                    )[:, :, :3]
            else:
                pred_nat = pred_01[:, :, :3]
            pred_u8 = np.clip(np.rint(pred_nat * 255.0), 0.0, 255.0).astype(np.uint8)
            # Deterministic 1-to-1 match with vs_bench/judge.py (_match_predictions_to_inputs) & ROUND2_PLAN.md §3 L113
            stem_l = tr.path.stem.lower()
            ph_l = tr.patient_hash.lower()
            if val_leaf_counts[stem_l] <= 1 and tr.path.stem not in used_pred_stems:
                fname = f"{tr.path.stem}.png"
            elif (
                val_hash_stem_counts[(ph_l, stem_l)] <= 1
                and f"{tr.patient_hash}__{tr.path.stem}" not in used_pred_stems
            ):
                fname = f"{tr.patient_hash}__{tr.path.stem}.png"
            else:
                rel_parts: Optional[Tuple[str, ...]] = None
                for rt in roots:
                    try:
                        rp = tr.path.resolve().relative_to(rt.resolve()).with_suffix("").parts
                        if rp and rp[0].upper() in ("4X", "10X"):
                            rp = rp[1:]
                        if rp:
                            rel_parts = rp
                            break
                    except ValueError:
                        continue
                cand_base = "__".join(rel_parts) if rel_parts else f"{tr.patient_hash}_{s_idx:03d}_{tr.path.stem}"
                if cand_base in used_pred_stems:
                    cand_base = f"{cand_base}_{s_idx:03d}"
                fname = f"{cand_base}.png"
            used_pred_stems.add(Path(fname).stem)
            dst_png = safe_preds_dir / fname
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pred_u8, mode="RGB").save(dst_png, format="PNG")
            saved_pred_entries.append(
                {
                    "pred_rel_path": fname,
                    "input_stem": tr.path.stem,
                    "input_name": tr.path.name,
                    "patient_hash": tr.patient_hash,
                    "native_hw": f"{tho_raw.shape[0]}x{tho_raw.shape[1]}",
                }
            )

        # Unpaired Stream A update + 1:1 Crop-Eval embeddings (strictly 1:1 native crops per CASE-038; GPU accelerated!)
        pred_dev = to_rgb_01_bchw(pred_01).to(eval_dev)
        tho_dev = to_rgb_01_bchw(tho_phys).to(eval_dev)
        evaluator.update(pred_dev, unstained=tho_dev, ref_he=None, is_paired=False, magnification=mag)
        p_crops = _extract_1to1_eval_crops(
            pred_01, is_he=True, crop_size=crop_eval_size, num_crops=eff_crops, seed=seed + s_idx * 47
        )
        for pc_idx, pc in enumerate(p_crops[:eff_crops]):
            pc_t = to_rgb_01_bchw(pc).to(eval_dev)
            if pc_idx < max(0, eff_crops - 1):
                pf = evaluator.path_extractor(pc_t).numpy()
                pi = evaluator.inc_extractor(pc_t).numpy() if evaluator.inc_extractor is not None else None
                for bkt in (evaluator._global, evaluator._by_mag[mag]):
                    bkt.pred_path_feats.append(pf)
                    if pi is not None:
                        bkt.pred_inc_feats.append(pi)
            for jk, jext in fm_judges.items():
                fm_pred_feats[jk].append(jext(pc_t).numpy())

        # CTUMP physics, blur hallucination, seam BIGR/OCE, 10X morphology & AQuA-CTU (all on eval_dev!)
        bl_d = compute_ctump_beer_lambert_stats(pred_dev, magnification=mag)
        if bl_d["theta_H_deg"] < 89.9:
            ctump_theta_h.append(bl_d["theta_H_deg"])
            ctump_theta_e.append(bl_d["theta_E_deg"])
        ctump_e_res.append(bl_d["E_res"])
        ctump_green_viol.append(bl_d["green_dip_violation_pct"])
        blur_ratios.append(compute_blur_hallucination_ratio(pred_dev, tho_dev))
        bigr_vals.append(compute_bigr_tile_seam_ratio(pred_dev, tile_size=eff_tile, overlap=eff_ov))

        if cur_oce is not None:
            oce_vals.append(cur_oce)

        if mag == "10X":
            pm = compute_10x_nuclear_morphology(pred_dev)
            pred_morph_d.append(pm["D_nuc"])
            pred_morph_a.append(pm["A_nuc"])
            pred_morph_c.append(pm["C_nuc"])

        aq = compute_aqua_ctu_drift(pred_01, tho_phys, magnification=mag, destain_audit_fn=destain_audit_fn)
        aqua_drifts.append(aq["aqua_mean_drift"])
        aqua_rejects.append(aq["aqua_reject_rate"])

        # Stream B: Quasi-Paired 3x3 evaluation on same-patient serial sections (pair_iou >= 0.45)
        pat_cands = he_by_pat.get(tr.patient_hash, [])
        panel_ref = ref_phys_slides[s_idx % len(ref_phys_slides)]
        can_eval_paired = (int(max_val_paired) <= 0) or (len(qp_psnr) < int(max_val_paired))
        if pat_cands and (can_eval_paired or len(panel_triplets) < int(max_panel_rows)):
            same_sec = [c for c in pat_cands if c.section_tag and c.section_tag == tr.section_tag]
            chosen_he = (same_sec if same_sec else pat_cands)[0]
            he_cand_phys, _ = normalize_pitch_07x_rgb01(load_native_rgb_01(chosen_he.path))
            he_warped_01, _, p_iou = align_misaligned_pair_3x3(tho_phys, he_cand_phys)
            panel_ref = he_warped_01
            if can_eval_paired and p_iou >= float(pair_iou_threshold):
                qp_ious.append(p_iou)
                p_t = pred_dev
                r_t = to_rgb_01_bchw(he_warped_01).to(eval_dev)
                _, mt_in = compute_adaptive_tissue_glass_masks(tho_dev)
                _, mt_rf, _ = white_balance_he_and_chromatic_mask(r_t)
                joint_mt = torch.maximum(mt_in, mt_rf)
                psnr_d = compute_psnr(p_t, r_t, mask_01=joint_mt)
                ssim_d = compute_ssim_and_scm(p_t, r_t, mask_01=joint_mt)
                perc_d = compute_perceptual_lpips_and_dists(
                    p_t, r_t, extractor=evaluator.path_extractor, allow_download=allow_download
                )
                qp_psnr.append(psnr_d["psnr"])
                qp_psnr_t.append(psnr_d["psnr_tissue"])
                qp_ssim.append(ssim_d["ssim"])
                qp_ssim_t.append(ssim_d["ssim_tissue"])
                qp_scm.append(ssim_d["scm"])
                qp_msssim.append(compute_ms_ssim(p_t, r_t))
                qp_lpips.append(float(perc_d["lpips"]))
                qp_dists.append(float(perc_d["dists_pathology"]))

        if len(panel_triplets) < int(max_panel_rows):
            panel_triplets.append((tho_phys, pred_01, panel_ref))

    summary = evaluator.summarize()["by_magnification"].get(mag, evaluator.summarize()["overall"])
    metrics_out: Dict[str, Any] = dict(summary)
    metrics_out["split"] = "val"
    metrics_out["magnification"] = mag
    metrics_out["step"] = int(step)

    if qp_psnr:
        metrics_out.update(
            {
                "n_quasi_paired": len(qp_psnr),
                "mean_pair_iou": round(float(np.mean(qp_ious)), 4),
                "psnr": round(float(np.mean(qp_psnr)), 4),
                "psnr_tissue": round(float(np.mean(qp_psnr_t)), 4),
                "ssim": round(float(np.mean(qp_ssim)), 4),
                "ssim_tissue": round(float(np.mean(qp_ssim_t)), 4),
                "scm": round(float(np.mean(qp_scm)), 4),
                "ms_ssim": round(float(np.mean(qp_msssim)), 4),
                "lpips": round(float(np.mean(qp_lpips)), 4),
                "dists_pathology": round(float(np.mean(qp_dists)), 4),
            }
        )

    for jk in fm_judges:
        if fm_pred_feats[jk] and fm_ref_feats[jk]:
            fp_j = np.concatenate(fm_pred_feats[jk], axis=0)
            fr_j = np.concatenate(fm_ref_feats[jk], axis=0)
            if jk == "lunit_dino_vits16":
                # Match Phikon-v2 LayerNorm scale ||f||_2 = sqrt(D) so cubic KID stays calibrated (#230)
                scale_d = math.sqrt(float(max(1, fp_j.shape[-1])))
                fp_j = fp_j * (scale_d / np.maximum(np.linalg.norm(fp_j, axis=-1, keepdims=True), 1e-8))
                fr_j = fr_j * (scale_d / np.maximum(np.linalg.norm(fr_j, axis=-1, keepdims=True), 1e-8))
            if fp_j.shape[0] >= 2 and fr_j.shape[0] >= 2:
                metrics_out[f"fid_{jk}"] = compute_frechet_distance(fp_j, fr_j)
                km, ks = compute_kid_polynomial_mmd(fp_j, fr_j)
                metrics_out[f"kid_{jk}_mean"] = km
                metrics_out[f"kid_{jk}_std"] = ks
                metrics_out[f"cmmd_{jk}"] = compute_cmmd_rbf(fp_j, fr_j)
                hfr = compute_histofid_floor_ratio(fp_j, fr_j)
                if hfr is not None:
                    metrics_out[f"histofid_floor_ratio_{jk}"] = hfr
    if "kid_phikon_v2_mean" in metrics_out:
        metrics_out["kid_pathology_mean"] = metrics_out["kid_phikon_v2_mean"]

    metrics_out["theta_H_deg"] = round(float(np.mean(ctump_theta_h)), 3) if ctump_theta_h else 0.0
    metrics_out["theta_E_deg"] = round(float(np.mean(ctump_theta_e)), 3) if ctump_theta_e else 0.0
    metrics_out["E_res"] = round(float(np.mean(ctump_e_res)), 4) if ctump_e_res else 0.0
    metrics_out["green_dip_violation_pct"] = (
        round(float(np.mean(ctump_green_viol)), 4) if ctump_green_viol else 0.0
    )
    metrics_out["blur_hallucination_ratio"] = round(float(np.mean(blur_ratios)), 4) if blur_ratios else 1.0
    if ref_lumen_vals:
        metrics_out["ref_lumen_white_pct"] = round(float(np.mean(ref_lumen_vals)), 4)

    seam_stats = {
        "BIGR": round(float(np.mean(bigr_vals)), 4) if bigr_vals else 1.0,
        "delta_od_shift": round(float(np.mean(oce_vals)), 5) if oce_vals else 0.0,
    }
    metrics_out.update(seam_stats)

    morph_stats: Dict[str, Any] = {}
    if mag == "10X" and pred_morph_d:
        d_pred = float(np.mean(pred_morph_d))
        a_pred = float(np.median(pred_morph_a))
        c_pred = float(np.median(pred_morph_c))
        morph_stats["D_nuc"] = round(d_pred, 4)
        morph_stats["A_nuc"] = round(a_pred, 3)
        morph_stats["C_nuc"] = round(c_pred, 4)
        if ref_morph_d:
            d_ref = float(np.mean(ref_morph_d))
            a_ref = max(1.0, float(np.median(ref_morph_a)))
            morph_stats["ref_D_nuc"] = round(d_ref, 4)
            morph_stats["ref_A_nuc"] = round(a_ref, 3)
            morph_stats["ref_C_nuc"] = round(float(np.median(ref_morph_c)), 4)
            rel_d = abs(d_pred - d_ref) / max(d_ref, 1e-3)
            morph_stats["D_nuc_rel_err"] = round(rel_d, 4)
            w1_d = wasserstein_1d(np.asarray(pred_morph_d), np.asarray(ref_morph_d)) / max(d_ref, 1.0)
            w1_a = wasserstein_1d(np.asarray(pred_morph_a), np.asarray(ref_morph_a)) / a_ref
            w1_c = wasserstein_1d(np.asarray(pred_morph_c), np.asarray(ref_morph_c))
            morph_stats["w1_morph_tilde"] = round(float((w1_d + w1_a + w1_c) / 3.0), 4)
    elif mag == "4X" and ref_lumen_vals:
        morph_stats["w1_morph_tilde"] = round(
            abs(float(metrics_out.get("lumen_white_pct", 0.0)) - float(np.mean(ref_lumen_vals)))
            / max(float(np.mean(ref_lumen_vals)), 1.0),
            4,
        )
    metrics_out.update(morph_stats)

    aqua_stats = {
        "aqua_mean_drift": round(float(np.mean(aqua_drifts)), 4) if aqua_drifts else 0.0,
        "aqua_reject_rate": round(float(np.mean(aqua_rejects)), 4) if aqua_rejects else 0.0,
    }
    metrics_out.update(aqua_stats)

    gates_report = evaluate_slot_b_Gates_G1_G7(
        metrics_out,
        magnification=mag,
        seam_stats=seam_stats,
        morph_stats=morph_stats,
        aqua_stats=aqua_stats,
    )

    panel_name = f"val_{mag.lower()}_step_{int(step):06d}.png"
    panel_dst = (
        safe_out_dir / panel_name
        if safe_out_dir.name.lower() == "panels"
        else safe_out_dir / "panels" / panel_name
    )
    panel_path = render_slot_b_val_panel_png(
        panel_triplets,
        output_png_path=panel_dst,
        magnification=mag,
        step=int(step),
        crop_size=panel_crop_size,
    )

    full_report: Dict[str, Any] = {
        "step": int(step),
        "split": "val",
        "magnification": mag,
        "metrics": metrics_out,
        "metrics_mag": metrics_out,
        "gates": gates_report,
        "gates_evaluation": gates_report,
        "all_gates_pass": gates_report["all_gates_pass"],
        "all_targets_pass": gates_report["all_targets_pass"],
        "J_rank": gates_report["J_rank"],
        "j_rank": gates_report["J_rank"],
        "j_rank_raw": gates_report["j_rank_raw"],
        "panel_path": str(panel_path),
        "panel_png_path": str(panel_path),
    }

    json_path = safe_out_dir / f"metrics_val_{mag.lower()}_step_{int(step):06d}.json"
    json_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    full_report["metrics_json_path"] = str(json_path)
    if safe_preds_dir is not None:
        manifest_out = safe_preds_dir / "val_preds_manifest.json"
        manifest_out.write_text(
            json.dumps(
                {
                    "step": int(step),
                    "split": "val",
                    "magnification": mag,
                    "n_saved": len(saved_pred_entries),
                    "entries": saved_pred_entries,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        full_report["val_preds_dir"] = str(safe_preds_dir)
        full_report["n_val_preds_saved"] = len(saved_pred_entries)
    return full_report


__all__ = [
    "COORDINATOR_TEST_TOKEN",
    "CTUMP_SLIDE_I0_RGB",
    "CTUMP_V_E_10X",
    "CTUMP_V_E_4X",
    "CTUMP_V_H_10X",
    "CTUMP_V_H_4X",
    "PITCH_07X_SCALE",
    "PITCH_07X_SHAPES_HW",
    "SlotBTrainDataConfig",
    "SlotBTrainDataset",
    "SlotBTrainLoaders",
    "apply_dual_source_spatial_cutmix",
    "build_default_physics_synth_pair_fn",
    "build_slot_b_train_loaders",
    "compute_10x_nuclear_morphology",
    "compute_aqua_ctu_drift",
    "compute_bigr_tile_seam_ratio",
    "compute_blur_hallucination_ratio",
    "compute_ctump_beer_lambert_stats",
    "compute_detached_pair_gate",
    "compute_j_rank_score",
    "compute_native_laplacian_var_255",
    "compute_oce_50pct_shift",
    "evaluate_slot_b_Gates_G1_G7",
    "evaluate_slot_b_gates_g1_g7",
    "evaluate_slot_b_on_val",
    "get_ctump_stain_vectors",
    "guard_no_test_split",
    "load_physics_simulator_module",
    "normalize_magnification",
    "normalize_pitch_07x_rgb01",
    "render_slot_b_val_panel_png",
]
