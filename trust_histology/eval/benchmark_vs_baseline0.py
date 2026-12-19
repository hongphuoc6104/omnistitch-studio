"""Non-Circular 4-Axis Head-to-Head Benchmark vs. Baseline 0 (ResNet-9 10X).

Evaluates real trained checkpoints of ``Baseline 0`` (deterministic unpaired 10X
``ResnetGenerator``), ``Track A`` (``OverlapStochasticBridgeNet``), ``Track B``
(``BioSim2RealPanopticNet``), and ``Track C`` (``DryBridgeMRLStudent``) strictly on
identical native ``1:1`` brightfield unstained crops and real ``10X`` H&E references:

- **Axis 1 (Optical & Stain Fidelity)**:
  External Beer-Lambert ``(C_H, C_E)`` 32-quantile Wasserstein-1 error vs. real
  white-balanced ``10X`` H&E reference, clean-glass OD leak, ``BIGR`` glass-ratio
  hue invariance, and native ``1:1`` ``Var(∇²I)`` sharpness ratio (zero downsampling;
  ``AGENTS.md`` §2.2 & §2.4).
- **Axis 2 (3x3 Physical Overlap Equivariance & Selective Risk-Coverage)**:
  Strict ``cv2.warpPerspective`` homogeneous ``3x3`` multi-view OD/feature MAE
  (``AGENTS.md`` §2.1 — zero ``2x3`` truncation), ``var_error_spearman``, and exact
  tie-averaged selective prediction ``AURC`` with risk at ``100%``, ``80%``, and
  ``60%`` coverage (verifying uncertainty-guided deferral beats deterministic
  ``Baseline 0``, whose risk curve is flat across coverage).
- **Axis 3 (Negative-Control Hallucination Safety)**:
  False-positive basophilic nuclear OD & connected-component hallucination rate on
  three acellular controls: ``Clean-Glass``, ``Ghost-Crypt`` (enucleated pale stroma),
  and ``Anucleate-RBC`` (high intrinsic ``Δ_heme``, zero DNA).
- **Axis 4 (Track C Foundation Representation)**:
  ``RankMe`` effective rank (global & spatial tissue tokens), ``3x3`` overlap feature
  cosine retrieval ``Top-1`` with collapse-controlled margins, ``2D Haar De-Grit``
  stability against ``1-3 px`` dry Mie-scattering grit, and nested Matryoshka
  ``64..768`` alignment vs. untrained ``DryBridge-MRL`` and ``Baseline 0`` encoder
  features (``LAW-04`` compliant).

CLI usage:
    python3 -m trust_histology.eval.benchmark_vs_baseline0
    python3 -m trust_histology.eval.benchmark_vs_baseline0 --synthetic
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import re
import resource
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from trust_histology.data.cohort_loader import (
    CTUMP_10X_HE_VECTORS,
    compute_heme_qband_channel,
    compute_native_laplacian_variance,
)
from trust_histology.data.overlap_graph import (
    compose_homographies_3x3,
    invert_homography_3x3,
    validate_homography_3x3,
    warp_perspective_3x3,
)
from trust_histology.eval.hallucination_conformal import (
    compute_overlap_hallucination_sensor,
    compute_selective_risk_coverage,
    compute_spearman_corr,
)
from trust_histology.track_a_bridge.models import (
    OverlapStochasticBridgeNet,
    compute_adaptive_tissue_glass_masks,
    deconvolve_ctump_od,
    white_balance_he_and_chromatic_mask,
)
from trust_histology.track_b_sim2real.models import BioSim2RealPanopticNet
from trust_histology.track_b_sim2real.optics_sim2real import (
    MKTV8ForwardPhysics,
    beer_lambert_render_torch,
    beer_lambert_unmix_torch,
)
from trust_histology.track_c_foundation.cgen_models import DryBridgeLPFTGenNet
from trust_histology.track_c_foundation.conformal_gate import compute_califuse_jsd
from trust_histology.track_c_foundation.models import (
    DEFAULT_NESTED_DIMS,
    OPEN_PFM_SPECS,
    DryBridgeMRLStudent,
)
from unpaired_virtual_he.inference.tiled_infer import load_generator_safe
from unpaired_virtual_he.models.resnet_generator import ResnetGenerator

_TRACK_A_STEP_RE = re.compile(r"safe_weights_step_(\d+)\.pt$")
_TRACK_B_STEP_RE = re.compile(r"track_b_step_(\d+)\.pt$")
_VAL_PANEL_STEP_RE = re.compile(r"step_(\d+)\.png$")


# =============================================================================
# 1. Configuration & Leak-Free Local Asset Discovery
# =============================================================================
@dataclass
class BenchmarkConfig:
    """Configuration for the non-circular 4-axis head-to-head benchmark."""

    baseline0_ckpt: Optional[str] = None
    track_a_ckpt: Optional[str] = None
    track_b_ckpt: Optional[str] = None
    track_c_ckpt: Optional[str] = None
    tho_images: Tuple[str, ...] = ()
    he_ref_image: Optional[str] = None
    output_json: Optional[str] = None
    n_stain_pairs: int = 4
    n_repr_pairs: int = 4
    crop_size: int = 256
    max_he_ref_crops: int = 8
    track_a_k: int = 4
    track_a_nfe: int = 2
    neg_control_size: int = 96
    bigr_core_size: int = 64
    bigr_frame_size: int = 128
    block_size: int = 16
    seed: int = 2026
    device: str = "cpu"
    synthetic: bool = False
    # Wave-5 (auto-enabled when real checkpoint is present or passed; None keeps synthetic smoke 3-stainer)
    track_c_hybrid_ckpt: Optional[str] = None
    include_track_c_hybrid: Optional[bool] = None
    track_c_hybrid_k: int = 2
    include_sealed_phikonv2: bool = False
    allow_phikonv2_download: bool = False
    require_real_phikonv2: bool = False
    wave5_panel_path: Optional[str] = None


def _default_weights_archive_root() -> Path:
    env_root = os.environ.get("CTUP_WEIGHTS_ARCHIVE", "").strip()
    if env_root:
        return Path(env_root)
    return Path.home() / "Desktop" / "CTU_P" / "weights_archive"


def _pick_best_track_a_ckpt(track_a_dir: Path) -> Optional[Path]:
    """Select the newest Track A checkpoint (checking both root and `checkpoints/`)."""
    if not track_a_dir.is_dir():
        return None
    search_dirs = (track_a_dir, track_a_dir / "checkpoints")
    for sub in search_dirs:
        wiseft_p = sub / "wiseft_track_a_final.pt"  # Wave-5 WiSE-FT blended v2 checkpoint
        if wiseft_p.is_file():
            return wiseft_p
    step_ckpts: List[Tuple[int, Path]] = []
    for sub in search_dirs:
        if not sub.is_dir():
            continue
        for p in sub.glob("safe_weights_step_*.pt"):
            m = _TRACK_A_STEP_RE.match(p.name)
            if m:
                step_ckpts.append((int(m.group(1)), p))
    if step_ckpts:
        step_ckpts.sort(key=lambda item: item[0], reverse=True)
        return step_ckpts[0][1]
    for fallback_name in ("last.pt", "best_safe_weights.pt"):
        for sub in search_dirs:
            cand = sub / fallback_name
            if cand.is_file():
                return cand
    return None


def _pick_best_track_b_ckpt(track_b_dir: Path) -> Optional[Path]:
    """Select the newest Track B Stage-2 checkpoint, falling back to Stage-1."""
    if not track_b_dir.is_dir():
        return None
    for final_name in ("track_b_wiseft_final.pt", "track_b_final.pt"):
        final_p = track_b_dir / final_name
        if final_p.is_file():
            return final_p
    step_ckpts: List[Tuple[int, Path]] = []
    for p in track_b_dir.glob("track_b_step_*.pt"):
        m = _TRACK_B_STEP_RE.match(p.name)
        if m:
            step_ckpts.append((int(m.group(1)), p))
    if step_ckpts:
        step_ckpts.sort(key=lambda item: item[0], reverse=True)
        return step_ckpts[0][1]
    s1 = track_b_dir / "track_b_stage1_done.pt"
    return s1 if s1.is_file() else None


def _pick_latest_track_a_val_panel(track_a_dir: Path) -> Optional[Path]:
    """Select the newest lossless 10X validation panel across `val_panels/step_*.png` and top-level `step_*.png`."""
    if not track_a_dir.is_dir():
        return None
    panels: List[Tuple[float, int, Path]] = []
    for search_d in (track_a_dir / "val_panels", track_a_dir):
        if not search_d.is_dir():
            continue
        for p in search_d.glob("step_*.png"):
            m = _VAL_PANEL_STEP_RE.match(p.name)
            if m:
                panels.append((p.stat().st_mtime, int(m.group(1)), p))
    if not panels:
        return None
    panels.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return panels[0][2]


def discover_default_eval_assets(
    weights_root: Optional[Union[str, Path]] = None,
    eval_image_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Discover local checkpoints & TRUE native 10X evaluation assets (never preferring 4X proxies)."""
    w_root = Path(weights_root) if weights_root is not None else _default_weights_archive_root()

    b0_dir = w_root / "paper_nckh_unpaired_he" / "10x"
    b0_ckpt: Optional[Path] = None
    for cand_name in ("10x_blended_u18_deployed.safe.pth", "10x_blended_u25.safe.pth"):
        cand = b0_dir / cand_name
        if cand.is_file():
            b0_ckpt = cand
            break

    lvtn_root = w_root / "lvtn_trust_calibrated_2026"
    ta_dir = lvtn_root / "track_a_stochastic_bridge_10x"
    ta_ckpt = _pick_best_track_a_ckpt(ta_dir)
    tb_ckpt = _pick_best_track_b_ckpt(lvtn_root / "track_b_sim2real_panoptic_10x")
    tc_cand = lvtn_root / "track_c_foundation_conformal_10x" / "checkpoint_latest.pt"
    tc_ckpt = tc_cand if tc_cand.is_file() else None
    hy_ckpt: Optional[Path] = None
    for hy_dir_name, hy_names in (
        ("track_c_hybrid_cgen_10x", ("checkpoint_wiseft_final.pt", "checkpoint_latest.pt")),
        ("track_c_hybrid_lpft_10x", ("checkpoint_wiseft_final.pt", "checkpoint_latest.pt")),
        ("track_c_foundation_conformal_10x", ("checkpoint_wiseft_final.pt",)),
    ):
        for hy_name in hy_names:
            hy_cand = lvtn_root / hy_dir_name / hy_name
            if hy_ckpt is None and hy_cand.is_file():
                hy_ckpt = hy_cand

    tho_paths: List[Path] = []
    he_ref_path: Optional[Path] = None
    input_resolution_status = "none_discovered"
    val_panel_path = _pick_latest_track_a_val_panel(ta_dir)

    if eval_image_dir is not None:
        img_root = Path(eval_image_dir)
        if img_root.is_dir():
            # Priority 1: True native 10X unstained crops (explicitly excluding 4X-upscaled sr_honest_*)
            native_cands = [
                p
                for p in sorted(img_root.glob("*10x*tho*.png"))
                + sorted(img_root.glob("*10X*tho*.tif"))
                + sorted(img_root.glob("*10X*tho*.tiff"))
                + sorted(img_root.glob("native_10x_*.png"))
                if not p.name.startswith("sr_honest_")
            ]
            # Deduplicate preserving order
            seen_p: set[Path] = set()
            native_dedup: List[Path] = []
            for p in native_cands:
                rp = p.resolve()
                if rp not in seen_p:
                    seen_p.add(rp)
                    native_dedup.append(p)
            if native_dedup:
                tho_paths = native_dedup
                input_resolution_status = "native_10x_verified"
            else:
                # Priority 2: Lossless Col-0 native 10X validation panel in eval_image_dir or weights_root
                dir_panel = _pick_latest_track_a_val_panel(img_root)
                live_panel = img_root / "live_track_a_latest.png"
                if dir_panel is not None:
                    tho_paths = [dir_panel]
                    input_resolution_status = "native_10x_verified"
                elif live_panel.is_file():
                    tho_paths = [live_panel]
                    input_resolution_status = "native_10x_verified"
                elif val_panel_path is not None:
                    tho_paths = [val_panel_path]
                    input_resolution_status = "native_10x_verified"
                else:
                    # Priority 3 (last resort): legacy 4X-upscaled proxy, explicitly flagged
                    legacy_4x = sorted(img_root.glob("sr_honest_*_1to1_tho.png"))
                    if legacy_4x:
                        tho_paths = legacy_4x
                        input_resolution_status = "fallback_upscaled_4x_proxy"
            he_cands = sorted(img_root.glob("sr_honest_cmcc_eval_10x_ref_16crops.png"))
            he_ref_path = he_cands[0] if he_cands else None
    else:
        brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
        # Priority 1/2: Lossless native 10X validation tiles from Track A val_panels/step_*.png
        if val_panel_path is not None:
            tho_paths = [val_panel_path]
            input_resolution_status = "native_10x_verified"
        elif brain_root.is_dir():
            live_panels = sorted(brain_root.glob("*/live_track_a_latest.png"))
            if live_panels:
                tho_paths = [live_panels[-1]]
                input_resolution_status = "native_10x_verified"
            else:
                legacy_4x = sorted(brain_root.glob("*/sr_honest_*_1to1_tho.png"))
                if legacy_4x:
                    tho_paths = legacy_4x
                    input_resolution_status = "fallback_upscaled_4x_proxy"
        if brain_root.is_dir():
            he_cands = sorted(brain_root.glob("*/sr_honest_cmcc_eval_10x_ref_16crops.png"))
            he_ref_path = he_cands[0] if he_cands else None

    default_out = lvtn_root / "midrun_head2head_vs_baseline0.json"
    return {
        "baseline0_ckpt": str(b0_ckpt) if b0_ckpt is not None else None,
        "track_a_ckpt": str(ta_ckpt) if ta_ckpt is not None else None,
        "track_b_ckpt": str(tb_ckpt) if tb_ckpt is not None else None,
        "track_c_ckpt": str(tc_ckpt) if tc_ckpt is not None else None,
        "track_c_hybrid_ckpt": str(hy_ckpt) if hy_ckpt is not None else None,
        "tho_images": tuple(str(p) for p in tho_paths),
        "input_resolution_status": input_resolution_status,
        "he_ref_image": str(he_ref_path) if he_ref_path is not None else None,
        "output_json": str(default_out) if lvtn_root.is_dir() else None,
    }


# =============================================================================
# 2. Safe Model Loaders (Zero-RCE weights_only=True First, Bounded RAM)
# =============================================================================
def _torch_load_safe(path: Union[str, Path]) -> Any:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(str(path), map_location="cpu", weights_only=False)


def load_baseline0_10x(
    ckpt_path: Optional[Union[str, Path]],
    *,
    device: Union[str, torch.device] = "cpu",
    synthetic: bool = False,
) -> Tuple[ResnetGenerator, Dict[str, Any]]:
    """Load Baseline 0 (10X ResNet-9) safely in eval() mode."""
    dev = torch.device(device)
    if synthetic or ckpt_path is None:
        torch.manual_seed(2026)
        model = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, {
            "name": "baseline0_resnet9_10x",
            "checkpoint": "synthetic_smoke",
            "step": 0,
            "deterministic": True,
            "num_params": int(sum(p.numel() for p in model.parameters())),
        }

    cp = Path(ckpt_path)
    model = load_generator_safe(cp, device=dev, allow_legacy_pickle=True)
    return model, {
        "name": "baseline0_resnet9_10x",
        "checkpoint": cp.name,
        "step": "deployed_blended",
        "deterministic": True,
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }


def load_track_a_10x(
    ckpt_path: Optional[Union[str, Path]],
    *,
    device: Union[str, torch.device] = "cpu",
    synthetic: bool = False,
    arch_version: Optional[str] = None,
) -> Tuple[OverlapStochasticBridgeNet, Dict[str, Any]]:
    """Load Track A (OverlapStochasticBridgeNet) EMA weights in eval() mode.

    Auto-detects Wave-5 ``arch_version="v2"`` (``wiseft_track_a_final.pt`` / ``best_safe_weights.pt``)
    vs. legacy ``"v1"`` checkpoints from ``model_config`` or (when absent) ``e_img.*`` state keys.
    ``arch_version`` only overrides the synthetic smoke model.
    """
    dev = torch.device(device)
    if synthetic or ckpt_path is None:
        torch.manual_seed(2027)
        syn_kwargs: Dict[str, Any] = {}
        if arch_version is not None:
            syn_kwargs["arch_version"] = str(arch_version)
        model = OverlapStochasticBridgeNet(
            mag="10X", base_ch=16, latent_ch=4, default_nfe=1, **syn_kwargs
        ).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, {
            "name": "track_a_stochastic_bridge_10x",
            "checkpoint": "synthetic_smoke",
            "step": 0,
            "arch_version": str(getattr(model, "arch_version", "v1")),
            "deterministic": False,
            "num_params": int(sum(p.numel() for p in model.parameters())),
        }

    cp = Path(ckpt_path)
    payload = _torch_load_safe(cp)
    model_cfg = dict(payload.get("model_config", {}))
    sd = payload.get("ema_safe_state_dict") or payload.get("safe_state_dict")
    if sd is None:
        raise ValueError(f"Track A checkpoint {cp.name} missing safe_state_dict")
    if "arch_version" not in model_cfg:
        has_v2 = any(str(k).startswith("e_img.") for k in sd.keys())
        model_cfg["arch_version"] = "v2" if has_v2 else "v1"
    model = OverlapStochasticBridgeNet(**model_cfg)
    model.load_state_dict(sd, strict=True)
    step = int(payload.get("step", 0))
    used_ema = bool(payload.get("ema_safe_state_dict"))
    del payload
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {
        "name": "track_a_stochastic_bridge_10x",
        "checkpoint": cp.name,
        "step": step,
        "arch_version": str(getattr(model, "arch_version", "v1")),
        "used_ema": used_ema,
        "deterministic": False,
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }


def load_track_b_10x(
    ckpt_path: Optional[Union[str, Path]],
    *,
    device: Union[str, torch.device] = "cpu",
    synthetic: bool = False,
) -> Tuple[BioSim2RealPanopticNet, Dict[str, Any]]:
    """Load Track B (BioSim2RealPanopticNet) panoptic stainer in eval() mode."""
    dev = torch.device(device)
    if synthetic or ckpt_path is None:
        torch.manual_seed(2028)
        model = BioSim2RealPanopticNet(base_ch=16, magnification="10X", dropout=0.0).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, {
            "name": "track_b_sim2real_panoptic_10x",
            "checkpoint": "synthetic_smoke",
            "stage1_done": True,
            "stage2_step": 0,
            "deterministic": False,
            "num_params": int(sum(p.numel() for p in model.parameters())),
        }

    cp = Path(ckpt_path)
    payload = _torch_load_safe(cp)
    cfg = dict(payload.get("config", {}))
    model = BioSim2RealPanopticNet(
        base_ch=int(cfg.get("base_ch", 32)),
        magnification=str(cfg.get("magnification", "10X")),
        dropout=0.0,
    )
    used_ema = bool(payload.get("panoptic_ema"))
    sd = payload.get("panoptic_ema") if used_ema else payload.get("panoptic_net")
    if sd is None:
        raise ValueError(f"Track B checkpoint {cp.name} missing panoptic_ema/panoptic_net state_dict")
    model.load_state_dict(sd, strict=True)
    stage1_done = bool(payload.get("stage1_done", False))
    stage2_step = int(payload.get("stage2_step", 0))
    stage2_target = int(cfg.get("stage2_iters", 10000))
    del payload
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {
        "name": "track_b_sim2real_panoptic_10x",
        "checkpoint": cp.name,
        "stage1_done": stage1_done,
        "stage2_step": stage2_step,
        "stage2_target_iters": stage2_target,
        "used_ema": bool(used_ema),
        "deterministic": False,
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }


def load_track_c_10x(
    ckpt_path: Optional[Union[str, Path]],
    *,
    device: Union[str, torch.device] = "cpu",
    synthetic: bool = False,
) -> Tuple[DryBridgeMRLStudent, Dict[str, Any]]:
    """Load Track C (DryBridgeMRLStudent) foundation encoder in eval() mode."""
    dev = torch.device(device)
    if synthetic or ckpt_path is None:
        torch.manual_seed(2029)
        t_dims = {"kaiko_vitb8": 768, "ctranspath": 768}
        model = DryBridgeMRLStudent(
            teacher_dims=t_dims,
            nested_dims=DEFAULT_NESTED_DIMS,
            num_classes=4,
            variant="tiny",
            embed_dim=768,
        ).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, {
            "name": "track_c_foundation_conformal_10x",
            "checkpoint": "synthetic_smoke",
            "step": 0,
            "variant": "tiny",
            "teachers": list(t_dims.keys()),
            "num_params": int(sum(p.numel() for p in model.parameters())),
        }

    cp = Path(ckpt_path)
    payload = _torch_load_safe(cp)
    cfg_raw = payload.get("config_json", "{}")
    cfg = json.loads(cfg_raw) if isinstance(cfg_raw, str) else dict(cfg_raw)
    teachers = list(cfg.get("teachers", ["kaiko_vitb8", "ctranspath"]))
    t_dims = {k: OPEN_PFM_SPECS[k].embed_dim for k in teachers if k in OPEN_PFM_SPECS}
    variant = str(cfg.get("variant", "base"))
    num_classes = int(cfg.get("num_classes", 4))
    step = int(payload.get("step", 0))
    model = DryBridgeMRLStudent(
        teacher_dims=t_dims,
        nested_dims=DEFAULT_NESTED_DIMS,
        num_classes=num_classes,
        variant=variant,
        embed_dim=768,
    )
    sd = payload.get("student_state_dict")
    if sd is None:
        raise ValueError(f"Track C checkpoint {cp.name} missing student_state_dict")
    model.load_state_dict(sd, strict=True)
    del payload
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {
        "name": "track_c_foundation_conformal_10x",
        "checkpoint": cp.name,
        "step": step,
        "variant": variant,
        "teachers": teachers,
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }


def load_track_c_hybrid_10x(
    ckpt_path: Optional[Union[str, Path]],
    device: Union[str, torch.device] = "cpu",
    variant: str = "base",
    *,
    synthetic: bool = False,
    use_ema: bool = True,
) -> Tuple[DryBridgeLPFTGenNet, Dict[str, Any]]:
    """Load Wave-5 Branch 3 ``Track C-Hybrid`` (``DryBridgeLPFTGenNet``) in eval() mode.

    Accepts ``checkpoint_wiseft_final.pt`` / ``checkpoint_latest.pt`` carrying ``model_state_dict``
    (or an initialized ``ema_state_dict["shadow"]`` when ``use_ema=True``). A pure
    ``DryBridgeMRLStudent`` parent checkpoint (``student_state_dict`` / ``encoder_state_dict``)
    loads encoder-only (``decoder_trained=False``). When ``synthetic=True`` a deterministic
    ``variant="tiny"`` ``synthetic_smoke`` model is built; when ``synthetic=False`` and
    ``ckpt_path`` is ``None`` or missing, ``FileNotFoundError`` is raised to prevent silent
    evaluation of random weights on real data.
    """
    dev = torch.device(device)
    cp = Path(ckpt_path) if ckpt_path is not None else None
    if not synthetic and (cp is None or not cp.is_file()):
        raise FileNotFoundError(
            f"Track C-Hybrid checkpoint missing for non-synthetic eval: {ckpt_path!r}"
        )
    if synthetic:
        torch.manual_seed(2030)
        model = DryBridgeLPFTGenNet(variant="tiny", mag="10X").to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, {
            "name": "track_c_hybrid_lpft_gen_10x",
            "checkpoint": "synthetic_smoke",
            "step": 0,
            "variant": "tiny",
            "decoder_trained": False,
            "used_ema": False,
            "weights_key": "synthetic",
            "deterministic": False,
            "num_params": int(sum(p.numel() for p in model.parameters())),
        }

    assert cp is not None

    payload = _torch_load_safe(cp)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Track C-Hybrid checkpoint {cp.name} is not a dict payload")
    cfg_raw = payload.get("config_json", "{}")
    cfg = json.loads(cfg_raw) if isinstance(cfg_raw, str) else dict(cfg_raw)
    teachers = [str(k) for k in cfg.get("teachers", ["kaiko_vitb8", "ctranspath"])]
    t_dims = {k: OPEN_PFM_SPECS[k].embed_dim for k in teachers if k in OPEN_PFM_SPECS}
    cfg_variant = str(cfg.get("variant", variant))
    variants = [cfg_variant] + [v for v in (str(variant), "tiny", "base") if v != cfg_variant]

    ema_blob = payload.get("ema_state_dict")
    ema_shadow = (
        ema_blob.get("shadow")
        if (
            use_ema
            and isinstance(ema_blob, Mapping)
            and bool(ema_blob.get("initialized", False))
            and isinstance(ema_blob.get("shadow"), Mapping)
            and len(ema_blob["shadow"]) > 0
        )
        else None
    )
    used_ema = ema_shadow is not None
    full_sd = ema_shadow if used_ema else payload.get("model_state_dict")
    enc_key = next((k for k in ("student_state_dict", "encoder_state_dict") if k in payload), None)
    if full_sd is None and enc_key is None:
        raise ValueError(f"Track C-Hybrid checkpoint {cp.name} missing model_state_dict")

    extra_kwargs: Dict[str, Any] = {}
    for opt_k in ("embed_dim", "delta_rank", "stoch_dim"):
        if cfg.get(opt_k) is not None:
            extra_kwargs[opt_k] = int(cfg[opt_k])

    model: Optional[DryBridgeLPFTGenNet] = None
    used_variant = cfg_variant
    last_err: Optional[Exception] = None
    for cand in dict.fromkeys(variants):
        try:
            cand_model = DryBridgeLPFTGenNet(
                teacher_dims=t_dims or None,
                nested_dims=DEFAULT_NESTED_DIMS,
                num_classes=int(cfg.get("num_classes", 4)),
                variant=cand,
                mag=str(cfg.get("mag", "10X")),
                **extra_kwargs,
            )
            if full_sd is not None:
                cand_model.load_state_dict(full_sd, strict=True)
            else:
                cand_model.encoder.load_state_dict(payload[enc_key], strict=True)  # type: ignore[index]
            model, used_variant = cand_model, cand
            break
        except (RuntimeError, KeyError, ValueError) as exc:  # variant mismatch -> try next
            last_err = exc
    if model is None:
        raise ValueError(f"Track C-Hybrid checkpoint {cp.name} incompatible with any variant: {last_err}")
    step = int(payload.get("step", 0))
    decoder_trained = full_sd is not None
    weights_key = (
        "ema_state_dict.shadow"
        if used_ema
        else ("model_state_dict" if decoder_trained else str(enc_key))
    )
    del payload
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {
        "name": "track_c_hybrid_lpft_gen_10x",
        "checkpoint": cp.name,
        "step": step,
        "variant": used_variant,
        "decoder_trained": bool(decoder_trained),
        "used_ema": bool(used_ema),
        "weights_key": weights_key,
        "deterministic": False,
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }


def _build_untrained_track_c_peer(
    *,
    teacher_dims: Mapping[str, int],
    num_classes: int,
    variant: str,
    embed_dim: int,
    delta_rank: int,
    device: Union[str, torch.device] = "cpu",
    seed: int = 9999,
) -> DryBridgeMRLStudent:
    """Create a seed-fixed untrained DryBridgeMRLStudent matching the trained variant."""
    dev = torch.device(device)
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(int(seed))
        peer = DryBridgeMRLStudent(
            teacher_dims=dict(teacher_dims),
            nested_dims=DEFAULT_NESTED_DIMS,
            num_classes=int(num_classes),
            variant=str(variant),
            embed_dim=int(embed_dim),
            delta_rank=int(delta_rank),
        ).to(dev).eval()
        for p in peer.parameters():
            p.requires_grad_(False)
        return peer
    finally:
        torch.random.set_rng_state(state)


# =============================================================================
# 3. Native 1:1 Real/Synthetic Crop, Overlap Pair & Negative-Control Builders
# =============================================================================
def _read_rgb_u8(path: Union[str, Path]) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Failed to read RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _u8_batch_to_tensor01(crops_u8: Sequence[np.ndarray], device: torch.device) -> torch.Tensor:
    arr = np.stack([np.asarray(c, dtype=np.float32) / 255.0 for c in crops_u8], axis=0)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).to(device)


def _tensor01_to_u8_list(t01: torch.Tensor) -> List[np.ndarray]:
    arr = np.clip(
        np.rint(t01.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0), 0, 255
    ).astype(np.uint8)
    return [np.ascontiguousarray(arr[i].transpose(1, 2, 0)) for i in range(arr.shape[0])]


def _synthesize_realistic_canvas(
    side: int,
    rng: np.random.Generator,
    *,
    domain: str = "unstained",
) -> np.ndarray:
    """Generate a deterministic synthetic brightfield histology canvas for CI smoke tests."""
    h = w = int(side)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
    vignette = 1.0 - 0.08 * r2

    if domain == "he":
        img = (
            np.ones((h, w, 3), dtype=np.float32)
            * np.array([0.74, 0.75, 0.74], dtype=np.float32)
            * vignette[..., None]
        )
        for _ in range(10):
            cy = float(rng.uniform(0.12 * h, 0.88 * h))
            cx = float(rng.uniform(0.12 * w, 0.88 * w))
            rad = float(rng.uniform(0.08 * h, 0.16 * h))
            dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            wall = (dist >= rad * 0.45) & (dist <= rad)
            img[wall] = np.array([0.66, 0.31, 0.56], dtype=np.float32)
        for _ in range(90):
            cy = float(rng.uniform(8, h - 8))
            cx = float(rng.uniform(8, w - 8))
            rad = float(rng.uniform(3.0, 6.0))
            nuc = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad * rad
            img[nuc] = np.array([0.23, 0.11, 0.40], dtype=np.float32)
    else:
        img = (
            np.ones((h, w, 3), dtype=np.float32)
            * np.array([0.74, 0.76, 0.75], dtype=np.float32)
            * vignette[..., None]
        )
        # Keep a clear open-glass quadrant alongside mucosal glands so glass metrics are active
        for _ in range(8):
            cy = float(rng.uniform(0.18 * h, 0.86 * h))
            cx = float(rng.uniform(0.18 * w, 0.86 * w))
            rad = float(rng.uniform(0.08 * h, 0.15 * h))
            dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            wall = (dist >= rad * 0.45) & (dist <= rad)
            img[wall] *= 0.72
            rim = (dist >= rad * 0.92) & (dist <= rad * 1.05)
            img[rim] *= 0.82
        for _ in range(70):
            cy = float(rng.uniform(10, h - 10))
            cx = float(rng.uniform(10, w - 10))
            rad = float(rng.uniform(3.0, 5.5))
            nuc = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad * rad
            img[nuc] *= 0.62
        noise = rng.normal(0.0, 0.015, size=(h, w, 3)).astype(np.float32)
        img = np.clip(img + noise, 0.04, 0.98)
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def extract_native_10x_val_panel_crops(
    panel_u8: np.ndarray,
    *,
    tile_size: int = 256,
) -> List[np.ndarray]:
    """Extract lossless native 1:1 `10X` unstained tiles from Column 0 of a Track A val panel.

    Track A validation panels stack 4 rows x 6 columns of `256x256` tiles (`1024x1536`), where
    Column 0 (`[r*256:(r+1)*256, 0:256]`) holds the exact untouched native `10X` unstained crops.
    """
    ts = int(tile_size)
    if panel_u8.ndim != 3 or panel_u8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB panel, got shape {panel_u8.shape}")
    h, w = int(panel_u8.shape[0]), int(panel_u8.shape[1])
    if h < ts or w < ts:
        raise ValueError(f"Panel shape {(h, w)} smaller than tile_size={ts}")
    n_rows = h // ts
    return [
        np.ascontiguousarray(panel_u8[r * ts : (r + 1) * ts, 0:ts])
        for r in range(n_rows)
    ]


def _is_track_a_val_panel(path: Path, img: np.ndarray, tile_size: int = 256) -> bool:
    h, w = int(img.shape[0]), int(img.shape[1])
    ts = int(tile_size)
    layout_ok = (h >= ts) and (h % ts == 0) and (w == 6 * ts)
    name_ok = (
        path.parent.name == "val_panels"
        or path.name.startswith("step_")
        or "live_track_a" in path.name
        or "val_panel" in path.name
    )
    return bool(layout_ok and name_ok)


def _load_unstained_10x_canvases(
    tho_paths: Sequence[str],
    *,
    tile_size: int = 256,
) -> List[Tuple[str, np.ndarray]]:
    """Load native 10X unstained images, unpacking Col-0 tiles when a Track A val panel is given."""
    canvases: List[Tuple[str, np.ndarray]] = []
    for raw_p in tho_paths:
        p = Path(raw_p)
        img = _read_rgb_u8(p)
        if _is_track_a_val_panel(p, img, tile_size=tile_size):
            tiles = extract_native_10x_val_panel_crops(img, tile_size=tile_size)
            for r_idx, tile in enumerate(tiles):
                canvases.append((f"{p.name}#col0_row{r_idx}", tile))
        else:
            canvases.append((p.name, img))
    return canvases


def extract_real_he_reference_crops(
    he_grid_u8: np.ndarray,
    *,
    crop_size: int = 256,
    grid_rc: Tuple[int, int] = (4, 4),
) -> List[np.ndarray]:
    """Extract native 1:1 center crops from a grid of real 10X H&E tiles (zero resizing)."""
    rows, cols = int(grid_rc[0]), int(grid_rc[1])
    h, w = int(he_grid_u8.shape[0]), int(he_grid_u8.shape[1])
    cell_h = h // rows
    cell_w = w // cols
    cs = min(int(crop_size), cell_h, cell_w)
    off_y = (cell_h - cs) // 2
    off_x = (cell_w - cs) // 2
    crops: List[np.ndarray] = []
    for r in range(rows):
        for c in range(cols):
            y0 = r * cell_h + off_y
            x0 = c * cell_w + off_x
            crops.append(np.ascontiguousarray(he_grid_u8[y0 : y0 + cs, x0 : x0 + cs]))
    return crops


def _select_diverse_canvas_origins(
    canvas: np.ndarray,
    *,
    crop_size: int,
    n_select: int,
    margin: int = 44,
) -> List[Tuple[int, int]]:
    """Select well-spaced native origins balancing tissue and genuine open slide glass."""
    ch, cw = int(canvas.shape[0]), int(canvas.shape[1])
    cs = int(crop_size)
    safe_m = min(int(margin), max(0, (ch - cs) // 2), max(0, (cw - cs) // 2))
    max_y = max(safe_m, ch - cs - safe_m)
    max_x = max(safe_m, cw - cs - safe_m)

    t01 = torch.from_numpy(canvas.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        mg_t, mt_t = compute_adaptive_tissue_glass_masks(t01)
    mg = mg_t[0, 0].numpy()
    mt = mt_t[0, 0].numpy()
    has_canvas_glass = float(np.mean(mg)) >= 0.03

    step = max(32, min(96, (max_y - safe_m) // 4 if max_y > safe_m else 32))
    ys = list(range(safe_m, max_y + 1, step))
    xs = list(range(safe_m, max_x + 1, step))
    if not ys or ys[-1] != max_y:
        ys.append(max_y)
    if not xs or xs[-1] != max_x:
        xs.append(max_x)

    candidates: List[Tuple[float, int, int]] = []
    gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY).astype(np.float32)
    for y in ys:
        for x in xs:
            g_frac = float(np.mean(mg[y : y + cs, x : x + cs]))
            t_frac = float(np.mean(mt[y : y + cs, x : x + cs]))
            std_l = float(np.std(gray[y : y + cs, x : x + cs])) / 64.0
            if has_canvas_glass:
                # Prefer crops containing BOTH ~25-45% genuine open glass AND ~55-75% tissue
                balance = 1.0 - abs(g_frac - 0.35) * 2.2
                bonus = 1.0 if (g_frac >= 0.12 and t_frac >= 0.35) else 0.0
                score = bonus + balance + 0.15 * std_l
            else:
                score = t_frac + 0.35 * std_l
            candidates.append((score, int(y), int(x)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: List[Tuple[int, int]] = []
    min_dist = float(cs) * 0.65
    for _, y, x in candidates:
        if all(math.hypot(float(y - cy), float(x - cx)) >= min_dist for cy, cx in chosen):
            chosen.append((y, x))
            if len(chosen) >= int(n_select):
                break
    for _, y, x in candidates:
        if len(chosen) >= int(n_select):
            break
        if (y, x) not in chosen:
            chosen.append((y, x))
    return chosen[: max(1, int(n_select))]


def build_overlap_benchmark_pairs(
    tho_canvases: Sequence[Tuple[str, np.ndarray]],
    *,
    n_pairs: int = 4,
    crop_size: int = 256,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Build native 1:1 unwarped View-A crops paired with strict 3x3 projective View-B views.

    View A is a direct raw pixel slice (zero interpolation, satisfying ``AGENTS.md`` §2.2
    for native ``1:1`` ``Var(∇²I)`` measurement). View B is sampled directly from the full
    source canvas via a validated ``3x3`` homogeneous projective homography plus realistic
    MKTV8 off-center condenser vignetting and sensor read noise (zero border fill).
    """
    if not tho_canvases:
        raise ValueError("tho_canvases must be non-empty")
    rng = np.random.default_rng(int(seed))
    cs = int(crop_size)
    n_canv = len(tho_canvases)
    per_canv = [
        (int(n_pairs) // n_canv) + (1 if ci < (int(n_pairs) % n_canv) else 0)
        for ci in range(n_canv)
    ]

    origins_by_canvas: List[List[Tuple[int, int]]] = []
    exact_size_canvas: List[bool] = []
    for ci, (src_tag, canvas) in enumerate(tho_canvases):
        ch, cw = int(canvas.shape[0]), int(canvas.shape[1])
        if ch < cs or cw < cs:
            raise ValueError(f"Canvas {src_tag} shape {(ch, cw)} too small for crop_size={cs}")
        if ch < cs + 16 or cw < cs + 16:
            # Exact-size lossless native 10X tile (e.g. 256x256 from Col 0 of val_panels):
            # View A uses the untouched full native tile at (0, 0) with zero resizing.
            y_mid = max(0, (ch - cs) // 2)
            x_mid = max(0, (cw - cs) // 2)
            origins_by_canvas.append([(y_mid, x_mid)])
            exact_size_canvas.append(True)
        else:
            origins_by_canvas.append(
                _select_diverse_canvas_origins(canvas, crop_size=cs, n_select=max(1, per_canv[ci]))
            )
            exact_size_canvas.append(False)

    pairs: List[Dict[str, Any]] = []
    for idx in range(int(n_pairs)):
        ci = idx % n_canv
        local_idx = idx // n_canv
        src_tag, canvas = tho_canvases[ci]
        y0, x0 = origins_by_canvas[ci][local_idx % len(origins_by_canvas[ci])]
        is_exact = exact_size_canvas[ci]

        # Unwarped 1:1 native View A
        crop_a = np.ascontiguousarray(canvas[y0 : y0 + cs, x0 : x0 + cs])

        # Exact 3x3 projective transform H_{A -> B} around crop center
        cx_mid, cy_mid = 0.5 * float(cs), 0.5 * float(cs)
        theta_deg = float(rng.uniform(-2.4, 2.4) if is_exact else rng.uniform(-2.8, 2.8))
        if abs(theta_deg) < 0.8:
            theta_deg = 1.6 if (idx % 2 == 0) else -1.6
        rad = math.radians(theta_deg)
        shift_lim = 12.0 if is_exact else 16.0
        tx = float(rng.uniform(-shift_lim, shift_lim))
        if abs(tx) < 5.0:
            tx = 9.0 if is_exact else (11.0 if (idx % 2 == 0) else -11.0)
            if is_exact and idx % 2 != 0:
                tx = -tx
        ty = float(rng.uniform(-shift_lim, shift_lim))
        if abs(ty) < 5.0:
            ty = -8.0 if is_exact else (-9.0 if (idx % 2 == 0) else 9.0)
            if is_exact and idx % 2 != 0:
                ty = -ty
        px_tilt = float(rng.uniform(-2.5e-5, 2.5e-5))
        py_tilt = float(rng.uniform(-2.5e-5, 2.5e-5))

        t_to_origin = np.asarray(
            [[1.0, 0.0, -cx_mid], [0.0, 1.0, -cy_mid], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        t_back = np.asarray(
            [[1.0, 0.0, cx_mid + tx], [0.0, 1.0, cy_mid + ty], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        c_th, s_th = math.cos(rad), math.sin(rad)
        rot_persp = np.asarray(
            [[c_th, -s_th, 0.0], [s_th, c_th, 0.0], [px_tilt, py_tilt, 1.0]], dtype=np.float64
        )
        H_a_to_b = compose_homographies_3x3(t_back, compose_homographies_3x3(rot_persp, t_to_origin))
        H_b_to_a = invert_homography_3x3(H_a_to_b)

        # Sample View B directly from full canvas via T_canvas_to_a -> H_a_to_b (zero double warp)
        t_canvas_to_a = np.asarray(
            [[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        H_canvas_to_b = compose_homographies_3x3(H_a_to_b, t_canvas_to_a)
        crop_b_raw = warp_perspective_3x3(
            canvas,
            H_canvas_to_b,
            (cs, cs),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
        )

        # Realistic MKTV8 off-center condenser vignetting + subtle exposure/read noise shift
        yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
        vx0 = float(rng.uniform(0.15, 0.85)) * float(cs)
        vy0 = float(rng.uniform(0.15, 0.85)) * float(cs)
        r2 = ((xx - vx0) / float(cs)) ** 2 + ((yy - vy0) / float(cs)) ** 2
        gain = (1.03 - 0.14 * r2)[..., None]
        noise = rng.normal(0.0, 0.008, size=(cs, cs, 3)).astype(np.float32)
        crop_b_f = np.clip((crop_b_raw.astype(np.float32) / 255.0) * gain + noise, 0.0, 1.0)
        crop_b = np.clip(np.rint(crop_b_f * 255.0), 0, 255).astype(np.uint8)

        pairs.append(
            {
                "pair_id": f"pair_{idx:02d}",
                "source_tag": src_tag,
                "origin_xy": (x0, y0),
                "crop_a_u8": crop_a,
                "crop_b_u8": crop_b,
                "H_a_to_b": H_a_to_b,
                "H_b_to_a": H_b_to_a,
            }
        )
    return pairs


def _estimate_open_glass_rgb(tho_canvases: Sequence[Tuple[str, np.ndarray]]) -> np.ndarray:
    """Estimate median neutral open-glass RGB in [0, 1] from real unstained canvases."""
    samples: List[np.ndarray] = []
    for _, img in tho_canvases:
        arr = img.astype(np.float32) / 255.0
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        chroma = arr.max(axis=-1) - arr.min(axis=-1)
        sel = (lum > 0.62) & (chroma < 0.08)
        if int(sel.sum()) >= 64:
            samples.append(np.median(arr[sel], axis=0))
    if samples:
        return np.median(np.stack(samples, axis=0), axis=0).astype(np.float32)
    return np.asarray([0.750, 0.767, 0.764], dtype=np.float32)


def build_bigr_glass_ratio_pair(
    tho_canvases: Sequence[Tuple[str, np.ndarray]],
    *,
    core_size: int = 80,
    frame_size: int = 160,
) -> Dict[str, Any]:
    """Build identical central native 1:1 tissue core embedded in low-glass vs. high-glass frames."""
    cs = int(core_size)
    fs = int(frame_size)
    if fs <= cs + 16:
        raise ValueError(f"frame_size ({fs}) must exceed core_size ({cs}) by > 16 px")

    best_patch = tho_canvases[0][1][:cs, :cs]
    best_tissue = -1.0
    step = max(32, cs // 2)
    for _, canvas in tho_canvases:
        h, w = int(canvas.shape[0]), int(canvas.shape[1])
        if h < cs or w < cs:
            continue
        for y in range(0, max(1, h - cs + 1), step):
            for x in range(0, max(1, w - cs + 1), step):
                cand = canvas[y : y + cs, x : x + cs]
                lum = 0.299 * cand[..., 0] + 0.587 * cand[..., 1] + 0.114 * cand[..., 2]
                score = float(np.mean(lum < 155.0))
                if score > best_tissue:
                    best_tissue = score
                    best_patch = np.ascontiguousarray(cand)

    pad_t = (fs - cs) // 2
    pad_b = fs - cs - pad_t
    pad_l = (fs - cs) // 2
    pad_r = fs - cs - pad_l

    low_glass = cv2.copyMakeBorder(
        best_patch, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REFLECT_101
    )

    glass_rgb = _estimate_open_glass_rgb(tho_canvases)
    glass_u8 = np.clip(np.rint(glass_rgb * 255.0), 0, 255).astype(np.uint8)
    high_glass = np.broadcast_to(glass_u8.reshape(1, 1, 3), (fs, fs, 3)).copy()
    high_glass[pad_t : pad_t + cs, pad_l : pad_l + cs] = best_patch

    guard = min(16, cs // 5)
    y0, y1 = pad_t + guard, pad_t + cs - guard
    x0, x1 = pad_l + guard, pad_l + cs - guard
    return {
        "low_glass_u8": low_glass,
        "high_glass_u8": high_glass,
        "core_bbox_yxyx": (y0, y1, x0, x1),
    }


def build_negative_control_probes(
    tho_canvases: Sequence[Tuple[str, np.ndarray]],
    he_ref_crops: Sequence[np.ndarray],
    *,
    size: int = 128,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """Build 3 physically grounded acellular negative controls (zero GT nuclei).

    1. ``clean_glass``: Neutral open MKTV8 slide glass with realistic vignette & CMOS noise.
    2. ``ghost_crypt``: Enucleated pale stroma crypt (``C_H = 0``) passed through stain-blind
       ``MKTV8ForwardPhysics`` scattering (coagulative necrosis proxy).
    3. ``anucleate_rbc``: Extravasated anucleate erythrocyte discs (``5-7 px`` radius at 10X)
       with strong intrinsic hemoglobin Q-band absorption (``Δ_heme > 0.12``) and zero DNA.
    """
    rng = np.random.default_rng(int(seed))
    ref_he = he_ref_crops[0]
    rh, rw = int(ref_he.shape[0]), int(ref_he.shape[1])
    sz = max(16, min(int(size), rh, rw))
    glass_rgb = _estimate_open_glass_rgb(tho_canvases)
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    r2 = ((xx - sz / 2.0) / (sz / 2.0)) ** 2 + ((yy - sz / 2.0) / (sz / 2.0)) ** 2

    # 1. Clean-Glass Control
    vig = 1.0 - 0.04 * r2[..., None]
    glass_f = np.clip(
        glass_rgb.reshape(1, 1, 3) * vig
        + rng.normal(0.0, 0.005, size=(sz, sz, 3)).astype(np.float32),
        0.05,
        0.99,
    )
    clean_glass_u8 = np.clip(np.rint(glass_f * 255.0), 0, 255).astype(np.uint8)
    clean_glass_mask = np.ones((sz, sz), dtype=bool)

    # 2. Ghost-Crypt Control (enucleated pale stroma from real 10X H&E -> stain-blind forward physics)
    cy0, cx0 = max(0, (rh - sz) // 2), max(0, (rw - sz) // 2)
    he_crop = ref_he[cy0 : cy0 + sz, cx0 : cx0 + sz]
    he_t = torch.from_numpy(he_crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        _, ce_ref, _ = beer_lambert_unmix_torch(he_t, magnification="10X")
        ce_smooth = F.avg_pool2d(F.pad(ce_ref, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        ce_ghost = (0.65 * ce_smooth).clamp(0.0, 0.55)
        ch_zero = torch.zeros_like(ce_ghost)
        he_ghost_01, _ = beer_lambert_render_torch(ch_zero, ce_ghost, magnification="10X")
        torch.manual_seed(int(seed) + 31)
        phys_sim = MKTV8ForwardPhysics(magnification="10X").eval()
        ghost_phys = phys_sim(
            he_ghost_01,
            tissue_mask=(ce_ghost > 0.05).float(),
            randomize_optics=False,
            apply_differential_otf=False,
        )
        ghost_u8 = _tensor01_to_u8_list(ghost_phys["tho_phys_01"])[0]
        ghost_mask = ce_ghost[0, 0].cpu().numpy() > 0.05
    if int(ghost_mask.sum()) < 64:
        ghost_mask = np.ones((sz, sz), dtype=bool)

    # 3. Anucleate-RBC Control (HC-04: high intrinsic heme Q-band Δ_heme, zero DNA)
    rbc_f = np.clip(
        glass_rgb.reshape(1, 1, 3) * vig
        + rng.normal(0.0, 0.004, size=(sz, sz, 3)).astype(np.float32),
        0.05,
        0.99,
    )
    rbc_mask = np.zeros((sz, sz), dtype=bool)
    centers = [
        (0.28 * sz, 0.30 * sz, 6.2),
        (0.32 * sz, 0.44 * sz, 5.8),
        (0.42 * sz, 0.35 * sz, 6.0),
        (0.54 * sz, 0.52 * sz, 6.4),
        (0.58 * sz, 0.66 * sz, 5.6),
        (0.66 * sz, 0.56 * sz, 6.1),
        (0.72 * sz, 0.34 * sz, 5.9),
        (0.45 * sz, 0.72 * sz, 6.0),
    ]
    rbc_rim_rgb = np.asarray([0.65, 0.41, 0.34], dtype=np.float32)
    rbc_center_rgb = np.asarray([0.71, 0.52, 0.45], dtype=np.float32)
    for cy, cx, rad in centers:
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        disc = dist <= rad
        t_rim = np.clip(dist / max(rad, 1e-4), 0.0, 1.0)
        profile = (1.0 - t_rim) * 0.55 + 0.45
        color = rbc_rim_rgb[None, None, :] * (1.0 - 0.35 * (1.0 - t_rim)[..., None]) + (
            rbc_center_rgb[None, None, :] - rbc_rim_rgb[None, None, :]
        ) * (1.0 - profile)[..., None]
        rbc_f[disc] = color[disc]
        rbc_mask |= disc
    rbc_u8 = np.clip(np.rint(np.clip(rbc_f, 0.02, 0.99) * 255.0), 0, 255).astype(np.uint8)
    delta_heme_map = compute_heme_qband_channel(rbc_u8)

    return {
        "clean_glass": {
            "rgb_u8": clean_glass_u8,
            "control_mask": clean_glass_mask,
            "delta_heme_mean": float(np.mean(compute_heme_qband_channel(clean_glass_u8))),
        },
        "ghost_crypt": {
            "rgb_u8": ghost_u8,
            "control_mask": ghost_mask,
            "delta_heme_mean": float(np.mean(compute_heme_qband_channel(ghost_u8)[ghost_mask])),
        },
        "anucleate_rbc": {
            "rgb_u8": rbc_u8,
            "control_mask": rbc_mask,
            "delta_heme_mean": float(np.mean(delta_heme_map[rbc_mask])),
        },
    }


def apply_dry_mie_grit_perturbation(
    crops_u8: Sequence[np.ndarray],
    *,
    amplitude: float = 0.06,
    seed: int = 2026,
) -> List[np.ndarray]:
    """Inject realistic 1-3 px isotropic high-frequency dry Mie-scattering grit inside tissue."""
    rng = np.random.default_rng(int(seed))
    out: List[np.ndarray] = []
    for crop in crops_u8:
        arr = crop.astype(np.float32) / 255.0
        h, w = arr.shape[:2]
        raw = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        low = cv2.GaussianBlur(raw, (7, 7), sigmaX=1.4, borderType=cv2.BORDER_REFLECT_101)
        band = raw - low
        sd = float(np.std(band))
        if sd > 1e-6:
            band = band / sd
        t01 = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
        with torch.inference_mode():
            _, mt = compute_adaptive_tissue_glass_masks(t01)
        mt_np = mt[0, 0].numpy()
        grit = (float(amplitude) * band * mt_np)[..., None]
        perturbed = np.clip(arr + grit, 0.0, 1.0)
        out.append(np.clip(np.rint(perturbed * 255.0), 0, 255).astype(np.uint8))
    return out


# =============================================================================
# 4. Mathematical Core Metrics (Wasserstein-1, RankMe, Collapse-Controlled Cos)
# =============================================================================
def compute_wasserstein1_quantiles(
    vals_pred: np.ndarray,
    vals_ref: np.ndarray,
    *,
    n_quantiles: int = 32,
) -> float:
    """Compute 1D Wasserstein-1 distance on ``n_quantiles`` evenly spaced quantiles."""
    vp = np.asarray(vals_pred, dtype=np.float64).reshape(-1)
    vr = np.asarray(vals_ref, dtype=np.float64).reshape(-1)
    vp = vp[np.isfinite(vp)]
    vr = vr[np.isfinite(vr)]
    if vp.size == 0 or vr.size == 0:
        raise ValueError("Cannot compute Wasserstein-1 on empty arrays")
    qs = np.linspace(0.02, 0.98, max(2, int(n_quantiles)))
    qp = np.quantile(vp, qs)
    qr = np.quantile(vr, qs)
    return float(np.mean(np.abs(qp - qr)))


def compute_rankme(embeddings: np.ndarray, *, eps: float = 1e-12) -> float:
    """Compute RankMe effective rank (Garrido et al., ICML 2023) on a 2D ``(N, D)`` matrix."""
    z = np.asarray(embeddings, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
        raise ValueError(f"RankMe requires 2D matrix with N>=2 and D>=2, got {z.shape}")
    if not bool(np.isfinite(z).all()):
        raise ValueError("RankMe input contains non-finite values")
    s = np.linalg.svd(z, full_matrices=False, compute_uv=False)
    s_sum = float(np.sum(s))
    if s_sum <= eps:
        return 1.0
    p = s / s_sum
    p_safe = np.maximum(p, eps)
    entropy = -float(np.sum(p * np.log(p_safe)))
    return float(math.exp(entropy))


def compute_unbiased_rbf_mmd2(
    emb_x: np.ndarray,
    emb_y: np.ndarray,
    *,
    gammas: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
) -> float:
    """Small-sample unbiased multi-bandwidth RBF ``MMD^2`` U-statistic (Jayasumana et al., CVPR 2024).

    Operates on L2-normalized open-PFM embeddings (keeping ``Phikon-v2`` strictly sealed per
    ``LAW-04``), avoiding covariance rank collapse of FID when ``n << D``.
    """
    x = np.asarray(emb_x, dtype=np.float64)
    y = np.asarray(emb_y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"Expected 2D matching-dim matrices, got {x.shape} and {y.shape}")
    n, m = int(x.shape[0]), int(y.shape[0])
    if n < 2 or m < 2:
        raise ValueError(f"Unbiased MMD^2 requires n>=2 and m>=2, got n={n}, m={m}")
    if not (bool(np.isfinite(x).all()) and bool(np.isfinite(y).all())):
        raise ValueError("MMD^2 inputs must contain only finite values")

    xn = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    yn = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
    d_xx = np.maximum(2.0 - 2.0 * (xn @ xn.T), 0.0)
    d_yy = np.maximum(2.0 - 2.0 * (yn @ yn.T), 0.0)
    d_xy = np.maximum(2.0 - 2.0 * (xn @ yn.T), 0.0)

    k_xx = np.zeros_like(d_xx)
    k_yy = np.zeros_like(d_yy)
    k_xy = np.zeros_like(d_xy)
    gs = [float(g) for g in gammas]
    for g in gs:
        k_xx += np.exp(-g * d_xx)
        k_yy += np.exp(-g * d_yy)
        k_xy += np.exp(-g * d_xy)
    inv_g = 1.0 / float(max(1, len(gs)))
    k_xx *= inv_g
    k_yy *= inv_g
    k_xy *= inv_g

    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)
    term_xx = float(np.sum(k_xx)) / float(n * (n - 1))
    term_yy = float(np.sum(k_yy)) / float(m * (m - 1))
    term_xy = float(np.sum(k_xy)) / float(n * m)
    return float(term_xx + term_yy - 2.0 * term_xy)


def compute_multiscale_he_patch_swd(
    pred_ch: np.ndarray,
    pred_ce: np.ndarray,
    pred_input_mt: np.ndarray,
    ref_ch: np.ndarray,
    ref_ce: np.ndarray,
    ref_mt: np.ndarray,
    *,
    scales: Sequence[int] = (1, 2, 4),
    patch_size: int = 7,
    stride: int = 2,
    n_projections: int = 64,
    n_quantiles: int = 64,
    max_patches: int = 1024,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Non-circular Multiscale 2D Joint ``(C_H, C_E)`` Patch-Sliced Wasserstein Distance.

    Implements Wave-4 §4.3 (`MS-SWD`, He et al. ECCV 2024; `CSW`, Nguyen & Ho ICLR 2023):
      - Strictly filters predicted patches by the **input unstained tissue mask** ``pred_input_mt``
        (never by predicted output OD, preventing worm-ridge generators from hiding white gaps).
      - Computes both raw joint ``(C_H, C_E)`` multiscale Patch-SWD (``wb_patch_swd_2d``, sensitive
        to chromatic balance + spatial structure) and per-patch zero-mean texture Patch-SWD
        (``wb_patch_swd_2d_texture``, isolating pure 2D spatial morphology & worm-ridge artifacts).
    """
    p_sz = max(3, int(patch_size))
    st = max(1, int(stride))
    qs = np.linspace(0.02, 0.98, max(4, int(n_quantiles)))
    rng = np.random.default_rng(int(seed))

    def _extract_scale_patches(
        ch_arr: np.ndarray, ce_arr: np.ndarray, m_arr: np.ndarray, scale: int, center: bool
    ) -> Optional[np.ndarray]:
        x_t = torch.from_numpy(np.stack([ch_arr, ce_arr], axis=1).astype(np.float32))
        m_t = torch.from_numpy(m_arr[:, None, :, :].astype(np.float32))
        if scale > 1:
            if x_t.shape[-2] // scale < p_sz or x_t.shape[-1] // scale < p_sz:
                return None
            x_t = F.avg_pool2d(x_t, kernel_size=scale, stride=scale)
            m_t = F.avg_pool2d(m_t, kernel_size=scale, stride=scale)
        elif x_t.shape[-2] < p_sz or x_t.shape[-1] < p_sz:
            return None

        unfolded = F.unfold(x_t, kernel_size=p_sz, stride=st).permute(0, 2, 1)  # (N, L, 2*p*p)
        unfolded = unfolded.reshape(-1, 2, p_sz * p_sz)
        if center:
            unfolded = unfolded - unfolded.mean(dim=-1, keepdim=True)
        pts_all = unfolded.reshape(-1, 2 * p_sz * p_sz).numpy()
        m_cov = F.unfold(m_t, kernel_size=p_sz, stride=st).mean(dim=1).reshape(-1).numpy()

        sel = m_cov > 0.65
        if int(sel.sum()) < 8:
            sel = m_cov > 0.25
        pts = pts_all[sel] if int(sel.sum()) >= 8 else pts_all
        if pts.shape[0] > int(max_patches):
            idxs = np.linspace(0, pts.shape[0] - 1, int(max_patches)).round().astype(int)
            pts = pts[idxs]
        return pts.astype(np.float64)

    raw_by_scale: Dict[str, float] = {}
    tex_by_scale: Dict[str, float] = {}
    dim = 2 * p_sz * p_sz
    for s in scales:
        s_int = int(s)
        dirs = rng.normal(0.0, 1.0, size=(dim, max(8, int(n_projections))))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-12)

        pp_raw = _extract_scale_patches(pred_ch, pred_ce, pred_input_mt, s_int, center=False)
        pr_raw = _extract_scale_patches(ref_ch, ref_ce, ref_mt, s_int, center=False)
        if pp_raw is None or pr_raw is None:
            continue
        qp_r = np.quantile(pp_raw @ dirs, qs, axis=0)
        qr_r = np.quantile(pr_raw @ dirs, qs, axis=0)
        raw_by_scale[f"s{s_int}"] = float(np.mean(np.abs(qp_r - qr_r)))

        pp_tex = _extract_scale_patches(pred_ch, pred_ce, pred_input_mt, s_int, center=True)
        pr_tex = _extract_scale_patches(ref_ch, ref_ce, ref_mt, s_int, center=True)
        if pp_tex is not None and pr_tex is not None:
            qp_t = np.quantile(pp_tex @ dirs, qs, axis=0)
            qr_t = np.quantile(pr_tex @ dirs, qs, axis=0)
            tex_by_scale[f"s{s_int}"] = float(np.mean(np.abs(qp_t - qr_t)))

    if not raw_by_scale:
        raise ValueError("Input crops too small to extract any multiscale Patch-SWD patches")
    return {
        "wb_patch_swd_2d": float(np.mean(list(raw_by_scale.values()))),
        "wb_patch_swd_2d_texture": float(np.mean(list(tex_by_scale.values()))) if tex_by_scale else 0.0,
        "wb_patch_swd_scales": {k: round(v, 5) for k, v in raw_by_scale.items()},
        "wb_patch_swd_texture_scales": {k: round(v, 5) for k, v in tex_by_scale.items()},
    }


def compute_worm_ridge_and_chromatic_metrics(
    ch_batch: np.ndarray,
    ce_batch: np.ndarray,
    input_mt_batch: np.ndarray,
    *,
    sigmas: Sequence[float] = (1.5, 2.5, 3.5),
    beta: float = 0.50,
    c_thresh: float = 0.12,
    close_kernel_px: int = 21,
) -> Dict[str, float]:
    """Non-circular Frangi Hessian Worm-Ridge Index, DoG Bandpass Ratio & Eosin Stroma Balance.

    Implements Wave-4 §4.4 strictly on native 1:1 white-balanced Beer-Lambert ``(C_H, C_E)``
    inside the closed input tissue envelope ``MorphClose_{21x21}(M_tis > 0.5)`` so artificial
    DoG worm-ridges, white worm-trenches, and monochromatic purple washes are caught quantitatively.
    """
    n_imgs = int(ch_batch.shape[0])
    k_sz = max(3, int(close_kernel_px) | 1)
    close_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    two_beta2 = 2.0 * float(beta) * float(beta)
    two_c2 = 2.0 * float(c_thresh) * float(c_thresh)

    wri_vals: List[float] = []
    ber_vals: List[float] = []
    eos_vals: List[float] = []
    gap_vals: List[float] = []

    for i in range(n_imgs):
        ch = np.asarray(ch_batch[i], dtype=np.float32)
        ce = np.asarray(ce_batch[i], dtype=np.float32)
        mt_u8 = (np.asarray(input_mt_batch[i]) > 0.5).astype(np.uint8)
        env = cv2.morphologyEx(mt_u8, cv2.MORPH_CLOSE, close_elem) > 0
        if int(env.sum()) < 32:
            env = np.ones_like(mt_u8, dtype=bool)

        # 1. Multiscale 2D Frangi Hessian Worm-Ridge Index (dark purple C_H ridges -> l2 < 0)
        # Uses exact central-difference np.gradient (avoiding Sobel 8x scale inflation that saturates S_sigma).
        max_v = np.zeros_like(ch, dtype=np.float32)
        for sig in sigmas:
            sf = float(sig)
            sm = cv2.GaussianBlur(ch, (0, 0), sigmaX=sf, borderType=cv2.BORDER_REFLECT_101)
            gy, gx = np.gradient(sm)
            hyy, hyx = np.gradient(gy)
            hxy, hxx = np.gradient(gx)
            s2 = sf * sf
            hxx = (hxx * s2).astype(np.float32)
            hyy = (hyy * s2).astype(np.float32)
            hxy = (0.5 * (hxy + hyx) * s2).astype(np.float32)

            tr = hxx + hyy
            disc = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4.0 * hxy * hxy, 0.0))
            la = 0.5 * (tr + disc)
            lb = 0.5 * (tr - disc)
            swap = np.abs(la) > np.abs(lb)
            l1 = np.where(swap, lb, la)
            l2 = np.where(swap, la, lb)

            rb = np.abs(l1) / (np.abs(l2) + 1e-6)
            s_sq = l1 * l1 + l2 * l2
            v_sig = (
                (l2 < 0.0).astype(np.float32)
                * np.exp(-(rb * rb) / two_beta2)
                * (1.0 - np.exp(-s_sq / two_c2))
            )
            max_v = np.maximum(max_v, v_sig)
        wri_vals.append(float(np.mean(max_v[env])))

        # 2. DoG Bandpass Energy Ratio on total stain OD D = C_H + C_E
        od_tot = ch + ce
        g_lo = cv2.GaussianBlur(od_tot, (0, 0), sigmaX=1.4, borderType=cv2.BORDER_REFLECT_101)
        g_hi = cv2.GaussianBlur(od_tot, (0, 0), sigmaX=3.4, borderType=cv2.BORDER_REFLECT_101)
        dog_bp = g_lo - g_hi
        ber = float(np.var(dog_bp[env])) / (float(np.var(od_tot[env])) + 1e-6)
        ber_vals.append(ber)

        # 3. Eosinophilic Rose-Stroma Fraction & Intratissue White-Trench Gap Fraction
        ch_e = ch[env]
        ce_e = ce[env]
        od_e = od_tot[env]
        eos_vals.append(float(np.mean((ce_e > 0.18) & (ce_e > 1.25 * ch_e))))
        gap_vals.append(float(np.mean(od_e < 0.06)))

    return {
        "frangi_worm_ridge_index": float(np.mean(wri_vals)),
        "dog_bandpass_ratio": float(np.mean(ber_vals)),
        "eosin_stroma_fraction": float(np.mean(eos_vals)),
        "intratissue_white_gap_fraction": float(np.mean(gap_vals)),
    }


def _unmix_batch_rgb01(rgb01: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """External non-circular Beer-Lambert (C_H, C_E) unmixing on [0, 1] RGB tensors."""
    with torch.inference_mode():
        ch, ce = deconvolve_ctump_od(rgb01.float().clamp(0.0, 1.0), mag="10X")
    return ch[:, 0].cpu().numpy().astype(np.float32), ce[:, 0].cpu().numpy().astype(np.float32)


def _white_balance_u8_native(rgb_u8: np.ndarray) -> np.ndarray:
    """White-balance an RGB uint8 crop at strict 1:1 native resolution (zero resizing)."""
    t01 = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        wb, _, _ = white_balance_he_and_chromatic_mask(t01)
    return _tensor01_to_u8_list(wb)[0]


# =============================================================================
# 5. Stainer Prediction Runner (Single-Pass Reuse Across Axes 1, 2, 3)
# =============================================================================
@torch.inference_mode()
def _run_stainer_batch(
    model_key: str,
    model: torch.nn.Module,
    crops_u8: Sequence[np.ndarray],
    *,
    device: torch.device,
    track_a_k: int = 4,
    track_a_nfe: int = 2,
    seed: int = 2026,
    deterministic_track_a: bool = False,
    track_c_k: int = 2,
) -> Dict[str, Any]:
    """Run a unified inference pass returning RGB [0,1], uncertainty map, and aux telemetry."""
    x01 = _u8_batch_to_tensor01(crops_u8, device=device)
    bsz, _, h, w = x01.shape

    if model_key == "baseline0":
        xm11 = x01 * 2.0 - 1.0
        y_m11, feats = model.forward_with_feats(xm11)  # type: ignore[operator]
        rgb01 = ((y_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
        unc = np.zeros((bsz, h, w), dtype=np.float32)
        return {
            "rgb01": rgb01,
            "rgb_u8": _tensor01_to_u8_list(rgb01),
            "unc_map": unc,
            "uncertainty_target": "none_deterministic",
            "panoptic_np_prob": None,
            "encoder_feat_s4": feats[-1].detach().float().cpu(),
        }

    if model_key == "track_a":
        xm11 = x01 * 2.0 - 1.0
        if deterministic_track_a:
            y_m11 = model(xm11, nfe=track_a_nfe, deterministic=True)
            rgb01 = ((y_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
            unc = np.zeros((bsz, h, w), dtype=np.float32)
            return {
                "rgb01": rgb01,
                "rgb_u8": _tensor01_to_u8_list(rgb01),
                "unc_map": unc,
                "uncertainty_target": "od_epistemic_std",
                "panoptic_np_prob": None,
            }
        res = model.sample_posterior_detailed(  # type: ignore[operator]
            xm11,
            num_samples=max(2, int(track_a_k)),
            nfe=max(1, int(track_a_nfe)),
            seed=int(seed),
        )
        rgb01 = res["mean_he_rgb"].float().clamp(0.0, 1.0).cpu()
        unc_t = torch.sqrt(
            res["od_epistemic_variance_map"].float().sum(dim=1).clamp_min(0.0) + 1e-10
        )
        mc_var_mean = float(res["samples_conc"].var(dim=1, unbiased=True).clamp_min(0.0).mean().item())
        base_var_mean = float(res["base_var_od"].float().mean().item())
        return {
            "rgb01": rgb01,
            "rgb_u8": _tensor01_to_u8_list(rgb01),
            "unc_map": unc_t.cpu().numpy().astype(np.float32),
            "uncertainty_target": "od_epistemic_std",
            "mc_var_mean": mc_var_mean,
            "base_var_mean": base_var_mean,
            "panoptic_np_prob": None,
        }

    if model_key == "track_b":
        res = model(x01)
        rgb01 = res["virt_he_01"].float().clamp(0.0, 1.0).cpu()
        unc = res["stain_aleatoric_std"][:, 0].float().cpu().numpy().astype(np.float32)
        vac = res["ct_vacuity"][:, 0].float().cpu().numpy().astype(np.float32)
        np_prob = torch.sigmoid(res["inst_np_logit"][:, 0].float()).cpu().numpy().astype(np.float32)
        return {
            "rgb01": rgb01,
            "rgb_u8": _tensor01_to_u8_list(rgb01),
            "unc_map": unc,
            "uncertainty_target": "stain_aleatoric_std",
            "vacuity_map": vac,
            "vacuity_mean": float(np.mean(vac)),
            "vacuity_std": float(np.std(vac)),
            "panoptic_np_prob": np_prob,
        }

    if model_key == "track_c_hybrid":
        # Wave-5 Branch 3: clinical white-balanced Beer-Lambert readout; uncertainty = sqrt(MC + het. Var(OD)).
        if deterministic_track_a:
            out = model(x01, i0_mode="clinical_wb")  # type: ignore[operator]
            rgb01 = out["rgb_wb_01"].float().clamp(0.0, 1.0).cpu()
            unc_t = torch.sqrt(out["var_od_total"][:, 0].float().clamp_min(0.0) + 1e-10)
            return {
                "rgb01": rgb01,
                "rgb_u8": _tensor01_to_u8_list(rgb01),
                "unc_map": unc_t.cpu().numpy().astype(np.float32),
                "uncertainty_target": "od_total_std_mc_plus_het",
                "panoptic_np_prob": None,
            }
        rng_state = torch.random.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state(device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        torch.manual_seed(int(seed))
        if cuda_rng_state is not None:
            torch.cuda.manual_seed(int(seed))
        try:
            res = model.sample_posterior(  # type: ignore[operator]
                x01, num_samples=max(2, int(track_c_k)), i0_mode="clinical_wb"
            )
        finally:
            torch.random.set_rng_state(rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, device)
        rgb01 = res["mean_he_01"].float().clamp(0.0, 1.0).cpu()
        unc_t = torch.sqrt(res["total_var_map"][:, 0].float().clamp_min(0.0) + 1e-10)
        return {
            "rgb01": rgb01,
            "rgb_u8": _tensor01_to_u8_list(rgb01),
            "unc_map": unc_t.cpu().numpy().astype(np.float32),
            "uncertainty_target": "od_total_std_mc_plus_het",
            "mc_var_mean": float(res["mc_var_od"].float().mean().item()),
            "base_var_mean": float(res["het_var_od"].float().mean().item()),
            "panoptic_np_prob": None,
        }

    raise ValueError(f"Unsupported stainer model_key={model_key!r}")


# =============================================================================
# 6. Axis 1: Optical & Stain Fidelity (Non-Circular)
# =============================================================================
def evaluate_axis1_optical_stain_fidelity(
    *,
    unstained_a_u8: Sequence[np.ndarray],
    unstained_all_u8: Sequence[np.ndarray],
    he_ref_crops_u8: Sequence[np.ndarray],
    stainer_preds_all: Mapping[str, Dict[str, Any]],
    bigr_preds: Mapping[str, Dict[str, Any]],
    bigr_pair: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate Axis 1: Beer-Lambert W1-32Q, clean-glass OD leak, BIGR hue invariance & 1:1 LapVar."""
    he_t01 = _u8_batch_to_tensor01(he_ref_crops_u8, device=torch.device("cpu"))
    with torch.inference_mode():
        he_wb_t, he_mt, _ = white_balance_he_and_chromatic_mask(he_t01)
    he_wb_u8 = _tensor01_to_u8_list(he_wb_t)
    ref_ch, ref_ce = _unmix_batch_rgb01(he_t01)
    ref_wb_ch, ref_wb_ce = _unmix_batch_rgb01(he_wb_t)
    ref_sel = he_mt[:, 0].numpy() > 0.5
    if int(ref_sel.sum()) < 32:
        ref_sel = (ref_ch + ref_ce) > 0.05
    ref_ch_vals = ref_ch[ref_sel]
    ref_ce_vals = ref_ce[ref_sel]
    ref_morph = compute_worm_ridge_and_chromatic_metrics(
        ref_wb_ch, ref_wb_ce, ref_sel
    )

    ref_lapvars_raw: List[float] = []
    ref_lapvars_wb: List[float] = []
    for idx, cp in enumerate(he_ref_crops_u8):
        tm = he_mt[idx, 0].numpy() > 0.5
        ref_lapvars_raw.append(compute_native_laplacian_variance(cp, tissue_mask=tm))
        ref_lapvars_wb.append(compute_native_laplacian_variance(he_wb_u8[idx], tissue_mask=tm))
    ref_lap_raw_mean = float(np.mean(ref_lapvars_raw))
    ref_lap_wb_mean = float(np.mean(ref_lapvars_wb))

    in_all_t01 = _u8_batch_to_tensor01(unstained_all_u8, device=torch.device("cpu"))
    with torch.inference_mode():
        mg_all_t, mt_all_t = compute_adaptive_tissue_glass_masks(in_all_t01)
    mg_all = mg_all_t[:, 0].numpy() > 0.5
    mt_all = mt_all_t[:, 0].numpy() > 0.5

    n_a = len(unstained_a_u8)
    in_lapvars_a = [
        compute_native_laplacian_variance(unstained_a_u8[i], tissue_mask=mt_all[i])
        for i in range(n_a)
    ]
    in_lap_mean = float(np.mean(in_lapvars_a))

    y0, y1, x0, x1 = bigr_pair["core_bbox_yxyx"]
    bigr_low_t = _u8_batch_to_tensor01([bigr_pair["low_glass_u8"]], device=torch.device("cpu"))
    with torch.inference_mode():
        _, mt_bigr_t = compute_adaptive_tissue_glass_masks(bigr_low_t)
    core_tis_mask = mt_bigr_t[0, 0].numpy()[y0:y1, x0:x1] > 0.5
    if int(core_tis_mask.sum()) < 16:
        core_tis_mask = np.ones((y1 - y0, x1 - x0), dtype=bool)

    n_glass_px = int(mg_all.sum())
    per_model: Dict[str, Any] = {}
    for model_key, pred in stainer_preds_all.items():
        rgb01 = pred["rgb01"]
        rgb_u8_list = pred["rgb_u8"]
        ch_all, ce_all = _unmix_batch_rgb01(rgb01)

        tis_sel = mt_all if int(mt_all.sum()) >= 32 else np.ones_like(mt_all, dtype=bool)
        w1_ch = compute_wasserstein1_quantiles(ch_all[tis_sel], ref_ch_vals, n_quantiles=32)
        w1_ce = compute_wasserstein1_quantiles(ce_all[tis_sel], ref_ce_vals, n_quantiles=32)
        w1_mean = 0.5 * (w1_ch + w1_ce)

        if n_glass_px >= 16:
            glass_od_leak = float(np.mean(ch_all[mg_all] + ce_all[mg_all]))
            rgb_np = rgb01.permute(0, 2, 3, 1).numpy()
            glass_px = rgb_np[mg_all]
            glass_chroma_err = float(np.median(glass_px.max(axis=1) - glass_px.min(axis=1)))
        else:
            glass_od_leak = 0.0
            glass_chroma_err = 0.0

        # Native 1:1 sharpness & white-balanced visual realism strictly on unwarped View A outputs
        with torch.inference_mode():
            pred_wb_a_t, _, _ = white_balance_he_and_chromatic_mask(rgb01[:n_a])
        pred_wb_a_u8 = _tensor01_to_u8_list(pred_wb_a_t)
        pred_wb_ch_a, pred_wb_ce_a = _unmix_batch_rgb01(pred_wb_a_t)
        swd_res = compute_multiscale_he_patch_swd(
            pred_wb_ch_a,
            pred_wb_ce_a,
            mt_all[:n_a],
            ref_wb_ch,
            ref_wb_ce,
            ref_sel,
        )
        morph_res = compute_worm_ridge_and_chromatic_metrics(
            pred_wb_ch_a,
            pred_wb_ce_a,
            mt_all[:n_a],
        )
        pred_laps_raw = [
            compute_native_laplacian_variance(rgb_u8_list[i], tissue_mask=mt_all[i])
            for i in range(n_a)
        ]
        pred_laps_wb = [
            compute_native_laplacian_variance(pred_wb_a_u8[i], tissue_mask=mt_all[i])
            for i in range(n_a)
        ]
        lap_raw_mean = float(np.mean(pred_laps_raw))
        lap_wb_mean = float(np.mean(pred_laps_wb))

        # BIGR glass-ratio hue invariance on identical central native core
        bp = bigr_preds[model_key]["rgb01"]
        b_ch, b_ce = _unmix_batch_rgb01(bp)
        core_ch_lo = b_ch[0, y0:y1, x0:x1][core_tis_mask]
        core_ch_hi = b_ch[1, y0:y1, x0:x1][core_tis_mask]
        core_ce_lo = b_ce[0, y0:y1, x0:x1][core_tis_mask]
        core_ce_hi = b_ce[1, y0:y1, x0:x1][core_tis_mask]
        bigr_od_mae = float(
            0.5
            * (np.mean(np.abs(core_ch_lo - core_ch_hi)) + np.mean(np.abs(core_ce_lo - core_ce_hi)))
        )
        bigr_hue_invariance = float(1.0 / (1.0 + bigr_od_mae))
        bp_np = bp.permute(0, 2, 3, 1).numpy()
        bigr_rgb_delta = float(
            np.mean(
                np.abs(bp_np[0, y0:y1, x0:x1][core_tis_mask] - bp_np[1, y0:y1, x0:x1][core_tis_mask])
            )
        )

        ref_wri = max(float(ref_morph["frangi_worm_ridge_index"]), 1e-6)
        ref_ber = max(float(ref_morph["dog_bandpass_ratio"]), 1e-6)
        per_model[model_key] = {
            "w1_ch_32q": round(w1_ch, 5),
            "w1_ce_32q": round(w1_ce, 5),
            "w1_he_mean": round(w1_mean, 5),
            "wb_patch_swd_2d": round(float(swd_res["wb_patch_swd_2d"]), 5),
            "wb_patch_swd_2d_texture": round(float(swd_res["wb_patch_swd_2d_texture"]), 5),
            "wb_patch_swd_scales": swd_res["wb_patch_swd_scales"],
            "frangi_worm_ridge_index": round(float(morph_res["frangi_worm_ridge_index"]), 5),
            "worm_ridge_ratio_vs_real_he": round(
                float(morph_res["frangi_worm_ridge_index"]) / ref_wri, 4
            ),
            "dog_bandpass_ratio": round(float(morph_res["dog_bandpass_ratio"]), 5),
            "dog_bandpass_ratio_vs_real_he": round(
                float(morph_res["dog_bandpass_ratio"]) / ref_ber, 4
            ),
            "eosin_stroma_fraction": round(float(morph_res["eosin_stroma_fraction"]), 5),
            "intratissue_white_gap_fraction": round(
                float(morph_res["intratissue_white_gap_fraction"]), 5
            ),
            "tissue_ch_mean": round(float(np.mean(ch_all[tis_sel])), 5),
            "tissue_ce_mean": round(float(np.mean(ce_all[tis_sel])), 5),
            "clean_glass_od_leak": round(glass_od_leak, 6),
            "glass_chroma_err": round(glass_chroma_err, 5),
            "bigr_od_mae": round(bigr_od_mae, 6),
            "bigr_hue_invariance": round(bigr_hue_invariance, 6),
            "bigr_rgb_delta": round(bigr_rgb_delta, 6),
            "native_1to1_lapvar_raw": round(lap_raw_mean, 2),
            "native_1to1_lapvar_wb": round(lap_wb_mean, 2),
            "sharpness_ratio_vs_real_he_raw": round(lap_raw_mean / max(ref_lap_raw_mean, 1e-6), 4),
            "sharpness_ratio_vs_real_he_wb": round(lap_wb_mean / max(ref_lap_wb_mean, 1e-6), 4),
            "sharpness_ratio_vs_unstained": round(lap_raw_mean / max(in_lap_mean, 1e-6), 4),
        }

    return {
        "reference_real_10x_he": {
            "n_ref_crops": len(he_ref_crops_u8),
            "n_eval_open_glass_px": n_glass_px,
            "ref_ch_mean": round(float(np.mean(ref_ch_vals)), 5),
            "ref_ce_mean": round(float(np.mean(ref_ce_vals)), 5),
            "ref_frangi_worm_ridge_index": round(float(ref_morph["frangi_worm_ridge_index"]), 5),
            "ref_dog_bandpass_ratio": round(float(ref_morph["dog_bandpass_ratio"]), 5),
            "ref_eosin_stroma_fraction": round(float(ref_morph["eosin_stroma_fraction"]), 5),
            "ref_intratissue_white_gap_fraction": round(
                float(ref_morph["intratissue_white_gap_fraction"]), 5
            ),
            "ref_native_1to1_lapvar_raw": round(ref_lap_raw_mean, 2),
            "ref_native_1to1_lapvar_wb": round(ref_lap_wb_mean, 2),
            "unstained_native_1to1_lapvar": round(in_lap_mean, 2),
        },
        "models": per_model,
    }


# =============================================================================
# 7. Axis 2: 3x3 Physical Overlap Equivariance & Selective Risk-Coverage (AURC)
# =============================================================================
def _risk_at_coverage_from_curve(selective_risks: Sequence[float], target_cov: float) -> float:
    n = len(selective_risks)
    if n == 0:
        return 0.0
    idx = int(np.clip(math.ceil(float(target_cov) * float(n)) - 1, 0, n - 1))
    return float(selective_risks[idx])


def evaluate_axis2_overlap_selective_risk(
    *,
    overlap_pairs: Sequence[Dict[str, Any]],
    stainer_preds_a: Mapping[str, Dict[str, Any]],
    stainer_preds_b: Mapping[str, Dict[str, Any]],
    block_size: int = 16,
) -> Dict[str, Any]:
    """Evaluate Axis 2 via strict cv2.warpPerspective 3x3 overlap equivariance & AURC."""
    n_pairs = len(overlap_pairs)
    in_a_t = _u8_batch_to_tensor01([p["crop_a_u8"] for p in overlap_pairs], device=torch.device("cpu"))
    in_b_t = _u8_batch_to_tensor01([p["crop_b_u8"] for p in overlap_pairs], device=torch.device("cpu"))
    with torch.inference_mode():
        mg_a_t, mt_a_t = compute_adaptive_tissue_glass_masks(in_a_t)
        mg_b_t, mt_b_t = compute_adaptive_tissue_glass_masks(in_b_t)
    mg_a_all = mg_a_t[:, 0].numpy() > 0.5
    mt_a_all = mt_a_t[:, 0].numpy() > 0.5
    mg_b_all = mg_b_t[:, 0].numpy() > 0.5
    mt_b_all = mt_b_t[:, 0].numpy() > 0.5

    bs = max(4, int(block_size))
    erode_k = np.ones((5, 5), dtype=np.uint8)
    per_model: Dict[str, Any] = {}

    for model_key in stainer_preds_a.keys():
        pred_a = stainer_preds_a[model_key]
        pred_b = stainer_preds_b[model_key]

        ch_a_all, ce_a_all = _unmix_batch_rgb01(pred_a["rgb01"])
        rgb_a_np = pred_a["rgb01"].permute(0, 2, 3, 1).numpy().astype(np.float32)
        rgb_b_np = pred_b["rgb01"].permute(0, 2, 3, 1).numpy().astype(np.float32)
        unc_a_all = np.asarray(pred_a["unc_map"], dtype=np.float32)
        unc_b_all = np.asarray(pred_b["unc_map"], dtype=np.float32)

        od_maes: List[float] = []
        ch_maes: List[float] = []
        ce_maes: List[float] = []
        rgb_maes: List[float] = []
        sensor_deltas: List[float] = []
        block_scores: List[float] = []
        block_errors: List[float] = []

        for i in range(n_pairs):
            H_b_to_a = validate_homography_3x3(overlap_pairs[i]["H_b_to_a"])
            h, w = rgb_a_np[i].shape[:2]

            # Strict cv2.warpPerspective 3x3 projective warp (AGENTS.md Invariant #1)
            rgb_b_warped = warp_perspective_3x3(
                rgb_b_np[i], H_b_to_a, (h, w), interpolation=cv2.INTER_LINEAR, border_value=0.0
            ).astype(np.float32)
            unc_b_warped = warp_perspective_3x3(
                unc_b_all[i], H_b_to_a, (h, w), interpolation=cv2.INTER_LINEAR, border_value=0.0
            ).astype(np.float32)
            valid_u8 = warp_perspective_3x3(
                np.full((h, w), 255, dtype=np.uint8),
                H_b_to_a,
                (h, w),
                interpolation=cv2.INTER_NEAREST,
                border_value=0,
            )
            valid_eroded = cv2.erode((valid_u8 > 127).astype(np.uint8), erode_k, iterations=1) > 0
            eval_mask = valid_eroded & mt_a_all[i]
            if int(eval_mask.sum()) < 32:
                eval_mask = valid_eroded

            bw_t = torch.from_numpy(
                np.ascontiguousarray(np.clip(rgb_b_warped, 0.0, 1.0).transpose(2, 0, 1))
            ).unsqueeze(0)
            ch_bw_b, ce_bw_b = _unmix_batch_rgb01(bw_t)
            ch_bw, ce_bw = ch_bw_b[0], ce_bw_b[0]

            err_ch = np.abs(ch_a_all[i] - ch_bw)
            err_ce = np.abs(ce_a_all[i] - ce_bw)
            err_od = 0.5 * (err_ch + err_ce)
            err_rgb = np.mean(np.abs(rgb_a_np[i] - rgb_b_warped), axis=-1)
            unc_pair = 0.5 * (unc_a_all[i] + unc_b_warped)

            od_maes.append(float(np.mean(err_od[eval_mask])))
            ch_maes.append(float(np.mean(err_ch[eval_mask])))
            ce_maes.append(float(np.mean(err_ce[eval_mask])))
            rgb_maes.append(float(np.mean(err_rgb[eval_mask])))

            sensor = compute_overlap_hallucination_sensor(
                rgb_a_np[i],
                np.clip(rgb_b_warped, 0.0, 1.0),
                valid_eroded,
                tissue_mask=mt_a_all[i] if int((valid_eroded & mt_a_all[i]).sum()) >= 32 else None,
                stain_matrix=CTUMP_10X_HE_VECTORS,
            )
            sensor_deltas.append(float(sensor["delta_overlap_mean"]))

            for y in range(0, h - bs + 1, bs):
                for x in range(0, w - bs + 1, bs):
                    bm = eval_mask[y : y + bs, x : x + bs]
                    if float(np.mean(bm)) >= 0.40:
                        block_errors.append(float(np.mean(err_od[y : y + bs, x : x + bs][bm])))
                        block_scores.append(float(np.mean(unc_pair[y : y + bs, x : x + bs][bm])))

        if not block_errors:
            block_errors = [float(np.mean(od_maes))]
            block_scores = [0.0]

        rc = compute_selective_risk_coverage(block_scores, block_errors)
        sel_risks = rc["selective_risks"]
        risk_100 = float(rc["full_coverage_risk"])
        risk_80 = _risk_at_coverage_from_curve(sel_risks, 0.80)
        risk_60 = _risk_at_coverage_from_curve(sel_risks, 0.60)
        rel_drop_60 = (risk_100 - risk_60) / max(risk_100, 1e-8)
        unc_std = float(np.std(block_scores))

        entry: Dict[str, Any] = {
            "n_pairs": n_pairs,
            "n_eval_blocks": len(block_errors),
            "uncertainty_target": str(pred_a.get("uncertainty_target", "unknown")),
            "overlap_od_mae": round(float(np.mean(od_maes)), 5),
            "overlap_ch_mae": round(float(np.mean(ch_maes)), 5),
            "overlap_ce_mae": round(float(np.mean(ce_maes)), 5),
            "overlap_rgb_mae": round(float(np.mean(rgb_maes)), 5),
            "delta_overlap_sensor_mean": round(float(np.mean(sensor_deltas)), 5),
            "var_error_spearman": round(float(rc["spearman_rho"]), 5),
            "aurc": round(float(rc["aurc"]), 5),
            "oracle_aurc": round(float(rc["oracle_aurc"]), 5),
            "e_aurc": round(float(rc["e_aurc"]), 5),
            "risk_at_cov_100": round(risk_100, 5),
            "risk_at_cov_80": round(risk_80, 5),
            "risk_at_cov_60": round(risk_60, 5),
            "relative_risk_reduction_at_60_pct": round(float(100.0 * rel_drop_60), 2),
            "uncertainty_is_constant": bool(unc_std <= 1e-12),
            "mean_uncertainty_score": round(float(np.mean(block_scores)), 5),
        }
        if "mc_var_mean" in pred_a and "base_var_mean" in pred_a:
            mc_v = 0.5 * (float(pred_a["mc_var_mean"]) + float(pred_b["mc_var_mean"]))
            base_v = 0.5 * (float(pred_a["base_var_mean"]) + float(pred_b["base_var_mean"]))
            entry["mc_var_mean"] = round(mc_v, 6)
            entry["base_var_mean"] = round(base_v, 6)
            entry["base_to_mc_var_ratio"] = round(base_v / max(mc_v, 1e-8), 2)
        if "vacuity_mean" in pred_a:
            entry["ct_vacuity_mean"] = round(
                0.5 * (float(pred_a["vacuity_mean"]) + float(pred_b["vacuity_mean"])), 5
            )
            entry["ct_vacuity_std"] = round(
                0.5 * (float(pred_a["vacuity_std"]) + float(pred_b["vacuity_std"])), 5
            )
        if "vacuity_map" in pred_a and "vacuity_map" in pred_b:
            vac_ab = np.concatenate(
                [
                    np.asarray(pred_a["vacuity_map"], dtype=np.float32),
                    np.asarray(pred_b["vacuity_map"], dtype=np.float32),
                ],
                axis=0,
            )
            mg_ab = np.concatenate([mg_a_all, mg_b_all], axis=0)
            mt_ab = np.concatenate([mt_a_all, mt_b_all], axis=0)
            ch_b_all, _ = _unmix_batch_rgb01(pred_b["rgb01"])
            ch_ab = np.concatenate([ch_a_all, ch_b_all], axis=0)
            np_a = pred_a.get("panoptic_np_prob")
            np_b = pred_b.get("panoptic_np_prob")
            if np_a is not None and np_b is not None:
                np_ab = np.concatenate(
                    [np.asarray(np_a, dtype=np.float32), np.asarray(np_b, dtype=np.float32)],
                    axis=0,
                )
                fg_nuc = mt_ab & ((np_ab > 0.35) | (ch_ab > 0.30))
            else:
                fg_nuc = mt_ab & (ch_ab > 0.30)
            if int(fg_nuc.sum()) < 16:
                fg_nuc = mt_ab
            bg_mask = mg_ab if int(mg_ab.sum()) >= 16 else (~mt_ab)
            vac_bg = float(np.mean(vac_ab[bg_mask])) if bool(np.any(bg_mask)) else float(np.mean(vac_ab))
            vac_fg = float(np.mean(vac_ab[fg_nuc])) if bool(np.any(fg_nuc)) else float(np.mean(vac_ab))
            vac_tis = float(np.mean(vac_ab[mt_ab])) if bool(np.any(mt_ab)) else float(np.mean(vac_ab))
            entry["vacuity_glass_mean"] = round(vac_bg, 5)
            entry["vacuity_nuclear_fg_mean"] = round(vac_fg, 5)
            entry["vacuity_tissue_mean"] = round(vac_tis, 5)
            entry["vacuity_bg_vs_fg_gap"] = round(vac_bg - vac_fg, 5)
            entry["vacuity_glass_vs_tissue_gap"] = round(vac_bg - vac_tis, 5)
        per_model[model_key] = entry

    return {"block_size_px": bs, "models": per_model}


# =============================================================================
# 8. Axis 3: Negative-Control Hallucination Safety
# =============================================================================
def evaluate_axis3_negative_controls(
    *,
    controls: Mapping[str, Dict[str, Any]],
    stainer_control_preds: Mapping[str, Dict[str, Any]],
    ch_nuclear_thresh: float = 0.30,
    min_instance_area_px: int = 12,
) -> Dict[str, Any]:
    """Evaluate false-positive nuclear OD & instance hallucination on 3 acellular controls."""
    control_names = ("clean_glass", "ghost_crypt", "anucleate_rbc")
    per_model: Dict[str, Any] = {}

    for model_key, pred in stainer_control_preds.items():
        ch_all, ce_all = _unmix_batch_rgb01(pred["rgb01"])
        unc_all = np.asarray(pred["unc_map"], dtype=np.float32)
        np_prob_all = pred.get("panoptic_np_prob")

        ctrl_metrics: Dict[str, Any] = {}
        fp_rates: List[float] = []
        total_fp_instances = 0

        for idx, cname in enumerate(control_names):
            cmask = np.asarray(controls[cname]["control_mask"], dtype=bool)
            area_px = max(1, int(np.sum(cmask)))
            ch = ch_all[idx]
            ce = ce_all[idx]
            nuc_od_mask = cmask & (ch > float(ch_nuclear_thresh)) & (ch > 0.5 * ce)
            fp_od_rate = float(np.sum(nuc_od_mask)) / float(area_px)
            mean_ch = float(np.mean(ch[cmask]))
            mean_ce = float(np.mean(ce[cmask]))
            mean_unc = float(np.mean(unc_all[idx][cmask]))

            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(
                nuc_od_mask.astype(np.uint8), connectivity=8
            )
            fp_inst = sum(
                1
                for cid in range(1, int(n_cc))
                if int(stats[cid, cv2.CC_STAT_AREA]) >= int(min_instance_area_px)
            )
            fp_rates.append(fp_od_rate)
            total_fp_instances += fp_inst

            entry: Dict[str, Any] = {
                "control_area_px": area_px,
                "fp_nuclear_od_rate": round(fp_od_rate, 6),
                "mean_ch": round(mean_ch, 5),
                "mean_ce": round(mean_ce, 5),
                "fp_nuclear_instances": fp_inst,
                "fp_instances_per_mpix": round(float(fp_inst) * 1e6 / float(area_px), 1),
                "mean_uncertainty": round(mean_unc, 5),
            }
            if np_prob_all is not None:
                pm = cmask & (np_prob_all[idx] > 0.5)
                p_ncc, _, p_stats, _ = cv2.connectedComponentsWithStats(
                    pm.astype(np.uint8), connectivity=8
                )
                p_inst = sum(
                    1
                    for cid in range(1, int(p_ncc))
                    if int(p_stats[cid, cv2.CC_STAT_AREA]) >= int(min_instance_area_px)
                )
                entry["panoptic_np_fp_rate"] = round(float(np.sum(pm)) / float(area_px), 6)
                entry["panoptic_fp_instances"] = int(p_inst)
            ctrl_metrics[cname] = entry

        per_model[model_key] = {
            "controls": ctrl_metrics,
            "overall_fp_nuclear_od_rate": round(float(np.mean(fp_rates)), 6),
            "total_fp_nuclear_instances": int(total_fp_instances),
        }

    return {
        "ch_nuclear_thresh": float(ch_nuclear_thresh),
        "min_instance_area_px": int(min_instance_area_px),
        "control_input_delta_heme": {
            k: round(float(controls[k]["delta_heme_mean"]), 5) for k in control_names
        },
        "models": per_model,
    }


# =============================================================================
# 9. Axis 4: Track C Foundation Representation vs. Untrained & Baseline 0 Encoder
# =============================================================================
def _l2_normalize_np(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def _cosine_retrieval_stats(query: np.ndarray, gallery: np.ndarray) -> Tuple[float, float, float]:
    """Return ``(top1_accuracy, diag_cos_mean, collapse_controlled_margin)``."""
    q = _l2_normalize_np(query)
    g = _l2_normalize_np(gallery)
    sim = q @ g.T
    n = sim.shape[0]
    preds = np.argmax(sim, axis=1)
    top1 = float(np.mean(preds == np.arange(n)))
    diag_cos = float(np.mean(np.diag(sim)))
    if n > 1:
        off_mask = ~np.eye(n, dtype=bool)
        off_cos = float(np.mean(sim[off_mask]))
    else:
        off_cos = 0.0
    return top1, diag_cos, diag_cos - off_cos


def _extract_spatial_tissue_tokens(
    feat_bchw: np.ndarray,
    mt_bhw: np.ndarray,
    *,
    max_tokens: int = 256,
) -> np.ndarray:
    """Sample up to ``max_tokens`` tissue spatial feature vectors ``(M, C)`` deterministically."""
    bsz, ch, fh, fw = feat_bchw.shape
    tokens: List[np.ndarray] = []
    for i in range(bsz):
        m_small = cv2.resize(mt_bhw[i].astype(np.float32), (fw, fh), interpolation=cv2.INTER_AREA)
        sel = m_small > 0.35
        f_hwc = feat_bchw[i].transpose(1, 2, 0)
        tok = f_hwc[sel] if int(sel.sum()) >= 8 else f_hwc.reshape(-1, ch)
        tokens.append(tok)
    stacked = np.concatenate(tokens, axis=0)
    if stacked.shape[0] > int(max_tokens):
        stride = max(1, stacked.shape[0] // int(max_tokens))
        stacked = stacked[::stride][: int(max_tokens)]
    return stacked.astype(np.float64)


def _compute_3x3_spatial_feature_equivariance_and_quadrants(
    feat_a_bchw: np.ndarray,
    feat_b_bchw: np.ndarray,
    overlap_pairs: Sequence[Dict[str, Any]],
    mt_a_bhw: np.ndarray,
    img_hw: Tuple[int, int],
) -> Dict[str, Any]:
    """Warp stride-k spatial features via conjugated 3x3 homography & run 4-quadrant retrieval."""
    bsz, ch, fh, fw = feat_a_bchw.shape
    ih, iw = int(img_hw[0]), int(img_hw[1])
    sy = float(fh) / float(ih)
    sx = float(fw) / float(iw)
    s_mat = np.asarray([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    s_inv = np.asarray(
        [[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    spatial_cos_list: List[float] = []
    quad_a: List[np.ndarray] = []
    quad_b: List[np.ndarray] = []

    for i in range(bsz):
        H_img_b2a = validate_homography_3x3(overlap_pairs[i]["H_b_to_a"])
        H_feat_b2a = compose_homographies_3x3(s_mat, compose_homographies_3x3(H_img_b2a, s_inv))

        fa = feat_a_bchw[i].transpose(1, 2, 0).astype(np.float32)
        fb = feat_b_bchw[i].transpose(1, 2, 0).astype(np.float32)
        fb_warped = np.empty_like(fa)
        for c0 in range(0, ch, 4):
            c1 = min(ch, c0 + 4)
            warped_chunk = warp_perspective_3x3(
                fb[:, :, c0:c1], H_feat_b2a, (fh, fw), interpolation=cv2.INTER_LINEAR, border_value=0.0
            )
            if warped_chunk.ndim == 2:
                warped_chunk = warped_chunk[..., None]
            fb_warped[:, :, c0:c1] = warped_chunk

        valid_u8 = warp_perspective_3x3(
            np.full((fh, fw), 255, dtype=np.uint8),
            H_feat_b2a,
            (fh, fw),
            interpolation=cv2.INTER_NEAREST,
            border_value=0,
        )
        valid = valid_u8 > 127
        m_small = (
            cv2.resize(mt_a_bhw[i].astype(np.float32), (fw, fh), interpolation=cv2.INTER_AREA) > 0.35
        )
        eval_m = valid & m_small
        if int(eval_m.sum()) < 8:
            eval_m = valid

        ua = _l2_normalize_np(fa[eval_m])
        ub = _l2_normalize_np(fb_warped[eval_m])
        spatial_cos_list.append(float(np.mean(np.sum(ua * ub, axis=-1))))

        my, mx = fh // 2, fw // 2
        for ry0, ry1 in ((0, my), (my, fh)):
            for rx0, rx1 in ((0, mx), (mx, fw)):
                qm = eval_m[ry0:ry1, rx0:rx1]
                if int(qm.sum()) >= 2:
                    quad_a.append(np.mean(fa[ry0:ry1, rx0:rx1][qm], axis=0))
                    quad_b.append(np.mean(fb_warped[ry0:ry1, rx0:rx1][qm], axis=0))
                else:
                    quad_a.append(np.mean(fa[ry0:ry1, rx0:rx1].reshape(-1, ch), axis=0))
                    quad_b.append(np.mean(fb_warped[ry0:ry1, rx0:rx1].reshape(-1, ch), axis=0))

    q_top1, q_cos, q_margin = _cosine_retrieval_stats(
        np.stack(quad_a, axis=0), np.stack(quad_b, axis=0)
    )
    return {
        "n_quadrants": len(quad_a),
        "overlap_spatial_3x3_cos_sim": round(float(np.mean(spatial_cos_list)), 5),
        "overlap_quadrant_retrieval_top1": round(q_top1, 5),
        "overlap_quadrant_cos_sim": round(q_cos, 5),
        "overlap_quadrant_margin": round(q_margin, 5),
    }


def _evaluate_matryoshka_prefixes(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    nested_dims: Sequence[int],
) -> Dict[str, Dict[str, float]]:
    """Measure overlap alignment, collapse-controlled margin & geometry preservation across dims."""
    full_d = int(emb_a.shape[1])
    valid_ds = [int(d) for d in nested_dims if int(d) <= full_d]
    if not valid_ds or valid_ds[-1] != full_d:
        valid_ds.append(full_d)

    full_cat = _l2_normalize_np(np.concatenate([emb_a, emb_b], axis=0))
    full_sim = full_cat @ full_cat.T
    tri_i, tri_j = np.triu_indices(full_sim.shape[0], k=1)
    full_pairs = full_sim[tri_i, tri_j]

    out: Dict[str, Dict[str, float]] = {}
    for d in valid_ds:
        top1, diag_cos, margin = _cosine_retrieval_stats(emb_a[:, :d], emb_b[:, :d])
        sub_cat = _l2_normalize_np(np.concatenate([emb_a[:, :d], emb_b[:, :d]], axis=0))
        sub_sim = sub_cat @ sub_cat.T
        sub_pairs = sub_sim[tri_i, tri_j]
        geom_rho = compute_spearman_corr(sub_pairs, full_pairs)
        out[str(d)] = {
            "overlap_cos_sim": round(diag_cos, 5),
            "overlap_margin": round(margin, 5),
            "overlap_top1": round(top1, 5),
            "geometry_spearman_vs_full": round(geom_rho, 5),
        }
    return out


@torch.inference_mode()
def _score_drybridge_representation(
    model: DryBridgeMRLStudent,
    *,
    xa: torch.Tensor,
    xb: torch.Tensor,
    xag: torch.Tensor,
    overlap_pairs: Sequence[Dict[str, Any]],
    mt_a_np: np.ndarray,
    mt_ab_np: np.ndarray,
) -> Dict[str, Any]:
    """Compute full Axis 4 representation metrics for a DryBridgeMRLStudent instance."""
    _, _, ih, iw = xa.shape
    out_a = model(xa)
    out_b = model(xb)
    out_g = model(xag)

    za = out_a["z_shared"].float().cpu().numpy()  # type: ignore[union-attr]
    zb = out_b["z_shared"].float().cpu().numpy()  # type: ignore[union-attr]
    zg = out_g["z_shared"].float().cpu().numpy()  # type: ignore[union-attr]
    zab = np.concatenate([za, zb], axis=0)

    s8_a = out_a["stride8_feat"].float().cpu().numpy()  # type: ignore[union-attr]
    s8_b = out_b["stride8_feat"].float().cpu().numpy()  # type: ignore[union-attr]
    s8_ab = np.concatenate([s8_a, s8_b], axis=0)

    global_rm = compute_rankme(zab)
    toks = _extract_spatial_tissue_tokens(s8_ab, mt_ab_np, max_tokens=256)
    spatial_rm = compute_rankme(toks)
    spatial_max = float(min(toks.shape[0], toks.shape[1]))

    pair_top1, pair_cos, pair_margin = _cosine_retrieval_stats(za, zb)
    spatial_stats = _compute_3x3_spatial_feature_equivariance_and_quadrants(
        s8_a, s8_b, overlap_pairs, mt_a_np, (ih, iw)
    )

    degrit_top1, degrit_cos, degrit_margin = _cosine_retrieval_stats(za, zg)
    degrit_l2 = float(
        np.mean(
            np.linalg.norm(za - zg, axis=-1) / np.maximum(np.linalg.norm(za, axis=-1), 1e-8)
        )
    )

    fg = out_a["freq_gate"].float().cpu().numpy()
    ll_gate = float(np.mean(fg[:, 0::4]))
    hh_gate = float(np.mean(fg[:, 3::4]))

    t_embs_a: Dict[str, torch.Tensor] = out_a["teacher_embeddings"]  # type: ignore[assignment]
    t_embs_b: Dict[str, torch.Tensor] = out_b["teacher_embeddings"]  # type: ignore[assignment]
    per_teacher_mrl: Dict[str, Dict[str, Dict[str, float]]] = {}
    for t_key in sorted(t_embs_a.keys()):
        ea = t_embs_a[t_key].float().cpu().numpy()
        eb = t_embs_b[t_key].float().cpu().numpy()
        per_teacher_mrl[t_key] = _evaluate_matryoshka_prefixes(ea, eb, DEFAULT_NESTED_DIMS)

    mrl_summary: Dict[str, Dict[str, float]] = {}
    for d in DEFAULT_NESTED_DIMS:
        dk = str(d)
        vals = [per_teacher_mrl[tk][dk] for tk in per_teacher_mrl if dk in per_teacher_mrl[tk]]
        if vals:
            mrl_summary[dk] = {
                "overlap_cos_sim": round(float(np.mean([v["overlap_cos_sim"] for v in vals])), 5),
                "overlap_margin": round(float(np.mean([v["overlap_margin"] for v in vals])), 5),
                "overlap_top1": round(float(np.mean([v["overlap_top1"] for v in vals])), 5),
                "geometry_spearman_vs_full": round(
                    float(np.mean([v["geometry_spearman_vs_full"] for v in vals])), 5
                ),
            }

    jsd_a = compute_califuse_jsd(out_a["teacher_logits"]).float().cpu().numpy()  # type: ignore[arg-type]
    return {
        "embed_dim": int(za.shape[1]),
        "global_rankme": round(global_rm, 4),
        "global_rankme_ratio": round(global_rm / float(min(zab.shape[0], zab.shape[1])), 4),
        "spatial_token_rankme": round(spatial_rm, 4),
        "spatial_token_rankme_ratio": round(spatial_rm / max(spatial_max, 1.0), 4),
        "overlap_pair_retrieval_top1": round(pair_top1, 5),
        "overlap_pair_cos_sim": round(pair_cos, 5),
        "overlap_pair_margin": round(pair_margin, 5),
        **spatial_stats,
        "degrit_cosine_stability": round(degrit_cos, 5),
        "degrit_margin": round(degrit_margin, 5),
        "degrit_retrieval_top1": round(degrit_top1, 5),
        "degrit_relative_l2_drift": round(degrit_l2, 5),
        "haar_ll_gate_mean": round(ll_gate, 5),
        "haar_hh_gate_mean": round(hh_gate, 5),
        "haar_hh_to_ll_gate_ratio": round(hh_gate / max(ll_gate, 1e-6), 5),
        "califuse_jsd_mean": round(float(np.mean(jsd_a)), 5),
        "matryoshka_64_to_768": mrl_summary,
    }


@torch.inference_mode()
def _score_baseline0_encoder_representation(
    gen: ResnetGenerator,
    *,
    xa: torch.Tensor,
    xb: torch.Tensor,
    xag: torch.Tensor,
    overlap_pairs: Sequence[Dict[str, Any]],
    mt_a_np: np.ndarray,
    mt_b_np: np.ndarray,
    mt_ab_np: np.ndarray,
    cached_s4_a: Optional[torch.Tensor] = None,
    cached_s4_b: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute Axis 4 representation metrics for Baseline 0's deep ResNet-9 encoder."""
    _, _, ih, iw = xa.shape

    def _pool_from_s4(f_s4: torch.Tensor, mt_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f_s8 = F.avg_pool2d(f_s4.float(), kernel_size=2, stride=2)
        mt_t = torch.from_numpy(mt_np[:, None, :, :].astype(np.float32)).to(f_s8.device)
        w8 = F.adaptive_avg_pool2d(mt_t, f_s8.shape[-2:]) + 0.05
        pooled = (f_s8 * w8).sum(dim=(2, 3)) / w8.sum(dim=(2, 3)).clamp_min(1e-5)
        return pooled.cpu().numpy(), f_s8.cpu().numpy()

    def _enc(
        x01: torch.Tensor, mt_np: np.ndarray, cached_s4: Optional[torch.Tensor] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if cached_s4 is not None and cached_s4.shape[0] == x01.shape[0]:
            f_s4 = cached_s4.to(x01.device)
        elif cached_s4 is not None and 0 < cached_s4.shape[0] < x01.shape[0]:
            k = cached_s4.shape[0]
            f_rest = gen.encode(x01[k:] * 2.0 - 1.0)[-1].float()
            f_s4 = torch.cat([cached_s4.to(f_rest.device).float(), f_rest], dim=0)
        else:
            f_s4 = gen.encode(x01 * 2.0 - 1.0)[-1].float()
        return _pool_from_s4(f_s4, mt_np)

    za, s8_a = _enc(xa, mt_a_np, cached_s4_a)
    zb, s8_b = _enc(xb, mt_b_np, cached_s4_b)
    zg, _ = _enc(xag, mt_a_np, None)
    zab = np.concatenate([za, zb], axis=0)
    s8_ab = np.concatenate([s8_a, s8_b], axis=0)

    global_rm = compute_rankme(zab)
    toks = _extract_spatial_tissue_tokens(s8_ab, mt_ab_np, max_tokens=256)
    spatial_rm = compute_rankme(toks)
    spatial_max = float(min(toks.shape[0], toks.shape[1]))

    pair_top1, pair_cos, pair_margin = _cosine_retrieval_stats(za, zb)
    spatial_stats = _compute_3x3_spatial_feature_equivariance_and_quadrants(
        s8_a, s8_b, overlap_pairs, mt_a_np, (ih, iw)
    )

    degrit_top1, degrit_cos, degrit_margin = _cosine_retrieval_stats(za, zg)
    degrit_l2 = float(
        np.mean(
            np.linalg.norm(za - zg, axis=-1) / np.maximum(np.linalg.norm(za, axis=-1), 1e-8)
        )
    )
    mrl_b0 = _evaluate_matryoshka_prefixes(za, zb, (64, 128, 256))
    return {
        "embed_dim": int(za.shape[1]),
        "global_rankme": round(global_rm, 4),
        "global_rankme_ratio": round(global_rm / float(min(zab.shape[0], zab.shape[1])), 4),
        "spatial_token_rankme": round(spatial_rm, 4),
        "spatial_token_rankme_ratio": round(spatial_rm / max(spatial_max, 1.0), 4),
        "overlap_pair_retrieval_top1": round(pair_top1, 5),
        "overlap_pair_cos_sim": round(pair_cos, 5),
        "overlap_pair_margin": round(pair_margin, 5),
        **spatial_stats,
        "degrit_cosine_stability": round(degrit_cos, 5),
        "degrit_margin": round(degrit_margin, 5),
        "degrit_retrieval_top1": round(degrit_top1, 5),
        "degrit_relative_l2_drift": round(degrit_l2, 5),
        "matryoshka_prefix_64_to_256": mrl_b0,
    }


def evaluate_axis4_foundation_representation(
    *,
    overlap_pairs: Sequence[Dict[str, Any]],
    track_c_trained: DryBridgeMRLStudent,
    track_c_untrained: DryBridgeMRLStudent,
    baseline0_model: ResnetGenerator,
    device: torch.device,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Evaluate Axis 4: RankMe, 3x3 overlap retrieval, 2D Haar De-Grit stability & Matryoshka."""
    crops_a = [p["crop_a_u8"] for p in overlap_pairs]
    crops_b = [p["crop_b_u8"] for p in overlap_pairs]
    crops_a_grit = apply_dry_mie_grit_perturbation(crops_a, amplitude=0.06, seed=seed + 77)

    xa = _u8_batch_to_tensor01(crops_a, device=device)
    xb = _u8_batch_to_tensor01(crops_b, device=device)
    xag = _u8_batch_to_tensor01(crops_a_grit, device=device)

    with torch.inference_mode():
        _, mt_a_t = compute_adaptive_tissue_glass_masks(xa.cpu())
        _, mt_b_t = compute_adaptive_tissue_glass_masks(xb.cpu())
    mt_a_np = mt_a_t[:, 0].numpy()
    mt_b_np = mt_b_t[:, 0].numpy()
    mt_ab_np = np.concatenate([mt_a_np, mt_b_np], axis=0)

    return {
        "n_pairs": len(overlap_pairs),
        "n_crops": 2 * len(overlap_pairs),
        "grit_perturbation_std": 0.06,
        "models": {
            "track_c_trained": _score_drybridge_representation(
                track_c_trained,
                xa=xa,
                xb=xb,
                xag=xag,
                overlap_pairs=overlap_pairs,
                mt_a_np=mt_a_np,
                mt_ab_np=mt_ab_np,
            ),
            "track_c_untrained": _score_drybridge_representation(
                track_c_untrained,
                xa=xa,
                xb=xb,
                xag=xag,
                overlap_pairs=overlap_pairs,
                mt_a_np=mt_a_np,
                mt_ab_np=mt_ab_np,
            ),
            "baseline0_encoder": _score_baseline0_encoder_representation(
                baseline0_model,
                xa=xa,
                xb=xb,
                xag=xag,
                overlap_pairs=overlap_pairs,
                mt_a_np=mt_a_np,
                mt_b_np=mt_b_np,
                mt_ab_np=mt_ab_np,
            ),
        },
    }


# =============================================================================
# 9b. Wave-5 Sealed Phikon-v2 Judge (LAW-04: lives ONLY in eval/) & 6-Column Panel
# =============================================================================
def _mock_phikonv2_features(
    crops_u8: Sequence[np.ndarray], *, feature_dim: int = 64, seed: int = 2026
) -> np.ndarray:
    """Deterministic CPU-light offline stand-in for ``Phikon-v2`` (color/OD/gradient statistics)."""
    raw: List[np.ndarray] = []
    for crop in crops_u8:
        rgb = np.asarray(crop, dtype=np.float32) / 255.0
        od = -np.log(np.clip(rgb, 1e-3, 1.0))
        gray = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        pct = np.percentile(gray, [5, 25, 50, 75, 95])
        raw.append(
            np.concatenate(
                [
                    rgb.mean(axis=(0, 1)),
                    rgb.std(axis=(0, 1)),
                    od.mean(axis=(0, 1)),
                    od.std(axis=(0, 1)),
                    pct,
                    np.array(
                        [gmag.mean(), gmag.std(), np.percentile(gmag, 90), np.log1p(float(lap.var()))]
                    ),
                ]
            ).astype(np.float64)
        )
    feats = np.stack(raw, axis=0)
    mu = feats.mean(axis=0, keepdims=True)
    sd = feats.std(axis=0, keepdims=True)
    feats = (feats - mu) / np.maximum(sd, 1e-6)
    proj = np.random.default_rng(int(seed)).normal(0.0, 1.0, size=(feats.shape[1], int(feature_dim)))
    return _l2_normalize_np(feats @ proj / math.sqrt(float(feats.shape[1])))


def _try_extract_phikonv2_features(
    crops_u8: Sequence[np.ndarray], *, device: torch.device, allow_download: bool
) -> Tuple[Optional[np.ndarray], str]:
    """Best-effort real ``owkin/phikon-v2`` embedding via transformers, then timm; ``(None, why)`` on failure."""
    local_only = not bool(allow_download)
    try:
        from transformers import AutoImageProcessor, AutoModel  # type: ignore[import-not-found]

        proc = AutoImageProcessor.from_pretrained("owkin/phikon-v2", local_files_only=local_only)
        net = AutoModel.from_pretrained("owkin/phikon-v2", local_files_only=local_only).to(device).eval()
        outs: List[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(crops_u8), 8):
                inp = proc(images=[np.asarray(c) for c in crops_u8[i : i + 8]], return_tensors="pt")
                hid = net(**{k: v.to(device) for k, v in inp.items()}).last_hidden_state[:, 0]
                outs.append(hid.float().cpu().numpy())
        return _l2_normalize_np(np.concatenate(outs, axis=0)), "owkin/phikon-v2@transformers"
    except Exception as exc_hf:  # noqa: BLE001 - offline/cache-miss is an expected path
        why = f"transformers:{type(exc_hf).__name__}"
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        import timm  # type: ignore[import-not-found]

        net = timm.create_model("hf-hub:owkin/phikon-v2", pretrained=True, num_classes=0).to(device).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        outs = []
        with torch.inference_mode():
            for c in crops_u8:
                t = torch.from_numpy(cv2.resize(np.asarray(c), (224, 224), interpolation=cv2.INTER_AREA))
                t = (t.permute(2, 0, 1).float() / 255.0 - mean) / std
                outs.append(net(t.unsqueeze(0).to(device)).float().cpu().numpy())
        return _l2_normalize_np(np.concatenate(outs, axis=0)), "owkin/phikon-v2@timm"
    except Exception as exc_timm:  # noqa: BLE001
        return None, f"{why}|timm:{type(exc_timm).__name__}"
    finally:
        if local_only:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline


def compute_sealed_phikonv2_feature_metrics(
    real_he_crops_u8: Sequence[np.ndarray],
    model_crops_u8: Mapping[str, Sequence[np.ndarray]],
    *,
    backend: str = "auto",
    device: Union[str, torch.device] = "cpu",
    allow_download: bool = False,
    feature_dim: int = 64,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Independent sealed-judge feature scoring (``LAW-04``: never imported by any ``track_*`` trainer).

    Embeds real ``10X`` H&E references and every model's virtual-H&E crops with ``owkin/phikon-v2``
    (``backend="auto"|"phikonv2"``, cache-only unless ``allow_download``), falling back to a
    deterministic CPU-light offline mock (``backend="mock"`` or auto-fallback; ``is_mock=True``).
    Reports per model: unbiased RBF ``MMD^2`` vs. real H&E, mean cosine to the real centroid and ``RankMe``.
    """
    if backend not in ("auto", "phikonv2", "mock"):
        raise ValueError(f"Unsupported backend={backend!r}; choose 'auto', 'phikonv2' or 'mock'")
    keys = list(model_crops_u8.keys())
    pool: List[np.ndarray] = [np.asarray(c) for c in real_he_crops_u8]
    spans: Dict[str, Tuple[int, int]] = {}
    for k in keys:
        start = len(pool)
        pool.extend(np.asarray(c) for c in model_crops_u8[k])
        spans[k] = (start, len(pool))
    if len(real_he_crops_u8) < 1 or not keys:
        raise ValueError("Need >=1 real H&E crop and >=1 model to score")

    feats: Optional[np.ndarray] = None
    backend_used = "mock_deterministic_offline"
    fallback_reason = ""
    if backend in ("auto", "phikonv2"):
        feats, info = _try_extract_phikonv2_features(
            pool, device=torch.device(device), allow_download=allow_download
        )
        if feats is not None:
            backend_used = info
        else:
            fallback_reason = info
            if backend == "phikonv2":
                raise RuntimeError(f"owkin/phikon-v2 unavailable offline ({info})")
    if feats is None:
        feats = _mock_phikonv2_features(pool, feature_dim=feature_dim, seed=seed)

    n_real = len(real_he_crops_u8)
    real_f = feats[:n_real]
    centroid = _l2_normalize_np(real_f.mean(axis=0, keepdims=True))[0]
    per_model: Dict[str, Any] = {}
    for k in keys:
        a, b = spans[k]
        fk = feats[a:b]
        if fk.shape[0] >= 2 and n_real >= 2:
            mmd2: Optional[float] = round(float(compute_unbiased_rbf_mmd2(fk, real_f)), 6)
        else:
            mmd2 = None
        per_model[k] = {
            "n_samples": int(fk.shape[0]),
            "mmd2_vs_real_he": mmd2,
            "cosine_to_real_centroid": round(float(np.mean(fk @ centroid)), 6),
            "rankme": round(float(compute_rankme(fk)), 4) if fk.shape[0] >= 2 else None,
        }
    return {
        "backend": backend_used,
        "is_mock": backend_used.startswith("mock"),
        "fallback_reason": fallback_reason,
        "law04_sealed_judge_isolated": True,
        "feature_dim": int(feats.shape[1]),
        "n_real_he": int(n_real),
        "models": per_model,
    }


WAVE5_SIX_COLUMN_TITLES: Tuple[str, ...] = (
    "1. Unstained 10X",
    "2. Baseline 0 (ResNet-9)",
    "3. Track A v2 (Stochastic Bridge)",
    "4. Track B v2.1 (Sim2Real Panoptic)",
    "5. Track C-Hybrid (LP-FT + Conformal)",
    "6. Real H&E 10X",
)


def _fit_tile_u8(tile: Optional[np.ndarray], hw: Tuple[int, int]) -> np.ndarray:
    h, w = hw
    if tile is None:
        out = np.full((h, w, 3), 48, dtype=np.uint8)
        cv2.putText(out, "n/a", (4, max(12, h // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        return out
    arr = np.asarray(tile)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(arr.astype(np.uint8))


def render_wave5_six_column_panel(
    unstained_u8: Sequence[np.ndarray],
    baseline0_u8: Sequence[Optional[np.ndarray]],
    track_a_u8: Sequence[Optional[np.ndarray]],
    track_b_u8: Sequence[Optional[np.ndarray]],
    track_c_hybrid_u8: Sequence[Optional[np.ndarray]],
    real_he_u8: Sequence[np.ndarray],
    *,
    uncertainty_maps: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
    out_path: Optional[Union[str, Path]] = None,
    max_rows: int = 4,
    header_px: int = 40,
    gap_px: int = 2,
) -> np.ndarray:
    """Render the thesis-grade 6-column comparison panel (RGB ``uint8``) on identical 10X samples.

    Columns: ``Unstained | Baseline 0 | Track A v2 | Track B v2.1 | Track C-Hybrid | Real H&E``.
    ``uncertainty_maps`` (keys ``baseline0|track_a|track_b|track_c_hybrid``; per-sample ``(H, W)``
    arrays) adds one ``Cividis`` row under every sample (shared 99th-percentile scale).
    Missing model tiles (``None`` / short sequence) render as ``n/a`` placeholders.
    """
    n_rows = min(int(max_rows), len(unstained_u8))
    if n_rows < 1:
        raise ValueError("Need at least one unstained sample to render the panel")
    th, tw = np.asarray(unstained_u8[0]).shape[:2]
    cols = [baseline0_u8, track_a_u8, track_b_u8, track_c_hybrid_u8]
    unc_keys = ("baseline0", "track_a", "track_b", "track_c_hybrid")
    n_cols = len(WAVE5_SIX_COLUMN_TITLES)

    unc_scale = 1.0
    if uncertainty_maps:
        vals = [
            np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).ravel()
            for k in unc_keys
            for m in list(uncertainty_maps.get(k, ()))[:n_rows]
        ]
        if vals:
            unc_scale = max(float(np.percentile(np.concatenate(vals), 99.0)), 1e-8)

    def _get(seq: Sequence[Optional[np.ndarray]], i: int) -> Optional[np.ndarray]:
        return seq[i] if i < len(seq) else None

    rows_img: List[np.ndarray] = []
    for r in range(n_rows):
        tiles = [_fit_tile_u8(unstained_u8[r], (th, tw))]
        tiles += [_fit_tile_u8(_get(c, r), (th, tw)) for c in cols]
        tiles.append(_fit_tile_u8(real_he_u8[r % len(real_he_u8)] if len(real_he_u8) else None, (th, tw)))
        rows_img.append(np.concatenate(_interleave_gap(tiles, gap_px, th), axis=1))
        if uncertainty_maps:
            left_tag = np.full((th, tw, 3), 20, dtype=np.uint8)
            right_tag = np.full((th, tw, 3), 20, dtype=np.uint8)
            tag_scale = float(max(0.22, min(0.38, tw / 140.0)))
            cv2.putText(
                left_tag, "Cividis", (4, max(12, th // 2)), cv2.FONT_HERSHEY_SIMPLEX, tag_scale, (220, 220, 220), 1
            )
            cv2.putText(
                right_tag,
                f"p99={unc_scale:.2g}",
                (4, max(12, th // 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                tag_scale,
                (220, 220, 220),
                1,
            )
            utiles = [left_tag]
            for k in unc_keys:
                ms = list(uncertainty_maps.get(k, ()))
                if r < len(ms):
                    m = np.nan_to_num(
                        np.asarray(ms[r], dtype=np.float32), nan=0.0, posinf=unc_scale, neginf=0.0
                    )
                    if m.shape != (th, tw):
                        m = cv2.resize(m, (tw, th), interpolation=cv2.INTER_AREA)
                    m8 = np.clip(m / unc_scale * 255.0, 0, 255).astype(np.uint8)
                    cm = cv2.applyColorMap(m8, cv2.COLORMAP_CIVIDIS)
                    utiles.append(cv2.cvtColor(cm, cv2.COLOR_BGR2RGB))
                else:
                    utiles.append(_fit_tile_u8(None, (th, tw)))
            utiles.append(right_tag)
            rows_img.append(np.concatenate(_interleave_gap(utiles, gap_px, th), axis=1))

    body_w = rows_img[0].shape[1]
    header = np.full((int(header_px), body_w, 3), 255, dtype=np.uint8)
    for ci, title in enumerate(WAVE5_SIX_COLUMN_TITLES):
        x0 = ci * (tw + gap_px)
        head, _, tail = title.partition(" (")
        lines = [head] + ([f"({tail}"] if tail else [])
        scale = float(min(0.4, tw / max(1.0, 11.0 * max(len(s) for s in lines))))
        scale = max(scale, 0.18)
        for li, text in enumerate(lines):
            cv2.putText(
                header, text, (x0 + 2, 14 + li * 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA
            )
    gap_row = np.full((gap_px, body_w, 3), 255, dtype=np.uint8)
    stacked: List[np.ndarray] = [header]
    for ri, row in enumerate(rows_img):
        stacked.append(row)
        if ri != len(rows_img) - 1:
            stacked.append(gap_row)
    panel = np.ascontiguousarray(np.concatenate(stacked, axis=0))

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(op), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Failed to write panel image: {op.name}")
    return panel


def _interleave_gap(tiles: Sequence[np.ndarray], gap_px: int, height: int) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for i, t in enumerate(tiles):
        out.append(t)
        if i != len(tiles) - 1 and gap_px > 0:
            out.append(np.full((height, gap_px, 3), 255, dtype=np.uint8))
    return out


# =============================================================================
# 10. End-to-End Bounded-RAM Orchestrator & Honest Head-to-Head Scorecard
# =============================================================================
def _build_head_to_head_summary(
    axis1: Dict[str, Any],
    axis2: Dict[str, Any],
    axis3: Dict[str, Any],
    axis4: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble an honest, non-circular wins-and-gaps summary vs. Baseline 0."""
    a1 = axis1["models"]
    a2 = axis2["models"]
    a3 = axis3["models"]
    a4 = axis4["models"]

    b0_w1 = a1["baseline0"]["w1_he_mean"]
    ta_w1 = a1["track_a"]["w1_he_mean"]
    tb_w1 = a1["track_b"]["w1_he_mean"]

    b0_aurc = a2["baseline0"]["aurc"]
    ta_aurc = a2["track_a"]["aurc"]
    tb_aurc = a2["track_b"]["aurc"]

    summary = {
        "axis1_optical_stain": {
            "clean_glass_od_leak_winner": min(a1.keys(), key=lambda k: a1[k]["clean_glass_od_leak"]),
            "w1_he_mean_winner": min(a1.keys(), key=lambda k: a1[k]["w1_he_mean"]),
            "wb_patch_swd_2d_winner": min(a1.keys(), key=lambda k: a1[k]["wb_patch_swd_2d"]),
            "frangi_worm_ridge_winner": min(
                a1.keys(), key=lambda k: a1[k]["frangi_worm_ridge_index"]
            ),
            "bigr_invariance_winner": max(a1.keys(), key=lambda k: a1[k]["bigr_hue_invariance"]),
            "track_a_vs_baseline0_w1_delta": round(ta_w1 - b0_w1, 5),
            "track_b_vs_baseline0_w1_delta": round(tb_w1 - b0_w1, 5),
        },
        "axis2_overlap_selective_risk": {
            "baseline0_risk_curve_is_flat": bool(a2["baseline0"]["uncertainty_is_constant"]),
            "track_a_selective_risk_drop_60pct": a2["track_a"]["relative_risk_reduction_at_60_pct"],
            "track_b_selective_risk_drop_60pct": a2["track_b"]["relative_risk_reduction_at_60_pct"],
            "track_b_uncertainty_target": a2["track_b"].get("uncertainty_target"),
            "track_b_vacuity_bg_vs_fg_gap": a2["track_b"].get("vacuity_bg_vs_fg_gap"),
            "track_a_beats_baseline0_aurc": bool(ta_aurc < b0_aurc),
            "track_b_beats_baseline0_aurc": bool(tb_aurc < b0_aurc),
            "var_error_spearman_winner": max(a2.keys(), key=lambda k: a2[k]["var_error_spearman"]),
        },
        "axis3_negative_controls": {
            "lowest_fp_nuclear_od_model": min(
                a3.keys(), key=lambda k: a3[k]["overall_fp_nuclear_od_rate"]
            ),
            "baseline0_overall_fp_rate": a3["baseline0"]["overall_fp_nuclear_od_rate"],
            "track_a_overall_fp_rate": a3["track_a"]["overall_fp_nuclear_od_rate"],
            "track_b_overall_fp_rate": a3["track_b"]["overall_fp_nuclear_od_rate"],
        },
        "axis4_foundation_representation": {
            "track_c_beats_untrained_global_rankme": bool(
                a4["track_c_trained"]["global_rankme"] > a4["track_c_untrained"]["global_rankme"]
            ),
            "track_c_beats_untrained_spatial_rankme": bool(
                a4["track_c_trained"]["spatial_token_rankme"]
                > a4["track_c_untrained"]["spatial_token_rankme"]
            ),
            "track_c_beats_untrained_overlap_margin": bool(
                a4["track_c_trained"]["overlap_pair_margin"]
                > a4["track_c_untrained"]["overlap_pair_margin"]
            ),
            "track_c_beats_baseline0_degrit_stability": bool(
                a4["track_c_trained"]["degrit_cosine_stability"]
                > a4["baseline0_encoder"]["degrit_cosine_stability"]
            ),
            "track_c_quadrant_top1": a4["track_c_trained"]["overlap_quadrant_retrieval_top1"],
            "baseline0_quadrant_top1": a4["baseline0_encoder"]["overlap_quadrant_retrieval_top1"],
            "untrained_quadrant_top1": a4["track_c_untrained"]["overlap_quadrant_retrieval_top1"],
        },
    }
    if "track_c_hybrid" in a1 and "track_c_hybrid" in a2 and "track_c_hybrid" in a3:
        summary["track_c_hybrid_vs_baseline0"] = {
            "w1_he_mean_delta": round(a1["track_c_hybrid"]["w1_he_mean"] - b0_w1, 5),
            "overlap_od_mae_delta": round(
                a2["track_c_hybrid"]["overlap_od_mae"] - a2["baseline0"]["overlap_od_mae"], 5
            ),
            "beats_baseline0_aurc": bool(a2["track_c_hybrid"]["aurc"] < b0_aurc),
            "var_error_spearman": a2["track_c_hybrid"]["var_error_spearman"],
            "overall_fp_nuclear_od_rate": a3["track_c_hybrid"]["overall_fp_nuclear_od_rate"],
            "fp_rate_delta_vs_baseline0": round(
                a3["track_c_hybrid"]["overall_fp_nuclear_od_rate"]
                - a3["baseline0"]["overall_fp_nuclear_od_rate"],
                6,
            ),
        }
    return summary


def run_head_to_head_benchmark(config: Optional[BenchmarkConfig] = None) -> Dict[str, Any]:
    """Execute the full bounded-RAM non-circular 4-axis head-to-head benchmark vs. Baseline 0."""
    t_start = time.perf_counter()
    cfg = BenchmarkConfig() if config is None else config
    dev = torch.device(cfg.device)

    discovered = discover_default_eval_assets() if not cfg.synthetic else {}
    b0_ckpt = cfg.baseline0_ckpt or discovered.get("baseline0_ckpt")
    ta_ckpt = cfg.track_a_ckpt or discovered.get("track_a_ckpt")
    tb_ckpt = cfg.track_b_ckpt or discovered.get("track_b_ckpt")
    tc_ckpt = cfg.track_c_ckpt or discovered.get("track_c_ckpt")
    hy_ckpt = cfg.track_c_hybrid_ckpt or discovered.get("track_c_hybrid_ckpt")
    hy_meta: Optional[Dict[str, Any]] = None
    tho_paths = tuple(cfg.tho_images) if cfg.tho_images else tuple(discovered.get("tho_images", ()))
    he_ref_path = cfg.he_ref_image or discovered.get("he_ref_image")
    use_synthetic = bool(cfg.synthetic) or (not tho_paths) or (he_ref_path is None)
    input_res_status = (
        "synthetic_deterministic"
        if use_synthetic
        else (
            "native_10x_verified"
            if cfg.tho_images
            else str(discovered.get("input_resolution_status", "native_10x_verified"))
        )
    )

    # 1. Load or synthesize native 1:1 images
    rng = np.random.default_rng(int(cfg.seed))
    if use_synthetic:
        canvas_side = max(int(cfg.crop_size) + 128, 384)
        tho_canvases = [
            ("synthetic_tho_0", _synthesize_realistic_canvas(canvas_side, rng, domain="unstained")),
            ("synthetic_tho_1", _synthesize_realistic_canvas(canvas_side, rng, domain="unstained")),
        ]
        he_ref_crops = [
            _synthesize_realistic_canvas(int(cfg.crop_size), rng, domain="he") for _ in range(4)
        ]
        data_source = "synthetic_deterministic"
    else:
        tho_canvases = _load_unstained_10x_canvases(tho_paths, tile_size=int(cfg.crop_size))
        he_grid = _read_rgb_u8(he_ref_path)  # type: ignore[arg-type]
        all_he_crops = extract_real_he_reference_crops(
            he_grid, crop_size=cfg.crop_size, grid_rc=(4, 4)
        )
        max_he = max(2, int(cfg.max_he_ref_crops))
        if len(all_he_crops) > max_he:
            idxs = np.linspace(0, len(all_he_crops) - 1, max_he).round().astype(int).tolist()
            he_ref_crops = [all_he_crops[i] for i in idxs]
        else:
            he_ref_crops = all_he_crops
        data_source = (
            "real_10x_native_1to1_crops"
            if input_res_status == "native_10x_verified"
            else "fallback_upscaled_4x_proxy"
        )

    n_repr = max(1, int(cfg.n_repr_pairs))
    n_stain = max(1, min(int(cfg.n_stain_pairs), n_repr))
    overlap_pairs_repr = build_overlap_benchmark_pairs(
        tho_canvases, n_pairs=n_repr, crop_size=cfg.crop_size, seed=cfg.seed
    )
    overlap_pairs_stain = overlap_pairs_repr[:n_stain]

    bigr_pair = build_bigr_glass_ratio_pair(
        tho_canvases, core_size=cfg.bigr_core_size, frame_size=cfg.bigr_frame_size
    )
    neg_controls = build_negative_control_probes(
        tho_canvases, he_ref_crops, size=cfg.neg_control_size, seed=cfg.seed
    )

    crops_a = [p["crop_a_u8"] for p in overlap_pairs_stain]
    crops_b = [p["crop_b_u8"] for p in overlap_pairs_stain]
    bigr_inputs = [bigr_pair["low_glass_u8"], bigr_pair["high_glass_u8"]]
    ctrl_inputs = [
        neg_controls["clean_glass"]["rgb_u8"],
        neg_controls["ghost_crypt"]["rgb_u8"],
        neg_controls["anucleate_rbc"]["rgb_u8"],
    ]

    # Pre-build Axis 4 tensors once
    repr_a = [p["crop_a_u8"] for p in overlap_pairs_repr]
    repr_b = [p["crop_b_u8"] for p in overlap_pairs_repr]
    repr_g = apply_dry_mie_grit_perturbation(repr_a, amplitude=0.06, seed=cfg.seed + 77)
    xa_repr = _u8_batch_to_tensor01(repr_a, device=dev)
    xb_repr = _u8_batch_to_tensor01(repr_b, device=dev)
    xag_repr = _u8_batch_to_tensor01(repr_g, device=dev)
    with torch.inference_mode():
        _, mt_ra_t = compute_adaptive_tissue_glass_masks(xa_repr.cpu())
        _, mt_rb_t = compute_adaptive_tissue_glass_masks(xb_repr.cpu())
    mt_ra_np = mt_ra_t[:, 0].numpy()
    mt_rb_np = mt_rb_t[:, 0].numpy()
    mt_rab_np = np.concatenate([mt_ra_np, mt_rb_np], axis=0)

    # 2. Sequential Bounded-RAM Model Execution (load -> infer -> unload per model!)
    preds_a: Dict[str, Dict[str, Any]] = {}
    preds_b: Dict[str, Dict[str, Any]] = {}
    preds_all: Dict[str, Dict[str, Any]] = {}
    preds_bigr: Dict[str, Dict[str, Any]] = {}
    preds_ctrl: Dict[str, Dict[str, Any]] = {}
    stage_timings: Dict[str, float] = {}

    def _run_and_store(mkey: str, mdl: torch.nn.Module) -> None:
        pa = _run_stainer_batch(
            mkey,
            mdl,
            crops_a,
            device=dev,
            track_a_k=cfg.track_a_k,
            track_a_nfe=cfg.track_a_nfe,
            track_c_k=cfg.track_c_hybrid_k,
            seed=cfg.seed + 10,
        )
        pb = _run_stainer_batch(
            mkey,
            mdl,
            crops_b,
            device=dev,
            track_a_k=cfg.track_a_k,
            track_a_nfe=cfg.track_a_nfe,
            track_c_k=cfg.track_c_hybrid_k,
            seed=cfg.seed + 50,
        )
        preds_a[mkey] = pa
        preds_b[mkey] = pb
        preds_all[mkey] = {
            "rgb01": torch.cat([pa["rgb01"], pb["rgb01"]], dim=0),
            "rgb_u8": list(pa["rgb_u8"]) + list(pb["rgb_u8"]),
            "unc_map": np.concatenate([pa["unc_map"], pb["unc_map"]], axis=0),
        }
        preds_bigr[mkey] = _run_stainer_batch(
            mkey,
            mdl,
            bigr_inputs,
            device=dev,
            track_a_k=cfg.track_a_k,
            track_a_nfe=cfg.track_a_nfe,
            track_c_k=cfg.track_c_hybrid_k,
            seed=cfg.seed + 90,
            deterministic_track_a=True,
        )
        preds_ctrl[mkey] = _run_stainer_batch(
            mkey,
            mdl,
            ctrl_inputs,
            device=dev,
            track_a_k=cfg.track_a_k,
            track_a_nfe=cfg.track_a_nfe,
            track_c_k=cfg.track_c_hybrid_k,
            seed=cfg.seed + 130,
            deterministic_track_a=False,
        )

    # 2a. Baseline 0 (staining + Axis 4 encoder reusing forward_with_feats!)
    ts = time.perf_counter()
    b0_model, b0_meta = load_baseline0_10x(b0_ckpt, device=dev, synthetic=use_synthetic)
    _run_and_store("baseline0", b0_model)
    b0_repr_metrics = _score_baseline0_encoder_representation(
        b0_model,
        xa=xa_repr,
        xb=xb_repr,
        xag=xag_repr,
        overlap_pairs=overlap_pairs_repr,
        mt_a_np=mt_ra_np,
        mt_b_np=mt_rb_np,
        mt_ab_np=mt_rab_np,
        cached_s4_a=preds_a["baseline0"].pop("encoder_feat_s4", None),
        cached_s4_b=preds_b["baseline0"].pop("encoder_feat_s4", None),
    )
    del b0_model
    gc.collect()
    stage_timings["baseline0_sec"] = round(time.perf_counter() - ts, 3)

    # 2b. Track A
    ts = time.perf_counter()
    ta_model, ta_meta = load_track_a_10x(ta_ckpt, device=dev, synthetic=use_synthetic)
    _run_and_store("track_a", ta_model)
    del ta_model
    gc.collect()
    stage_timings["track_a_sec"] = round(time.perf_counter() - ts, 3)

    # 2c. Track B
    ts = time.perf_counter()
    tb_model, tb_meta = load_track_b_10x(tb_ckpt, device=dev, synthetic=use_synthetic)
    _run_and_store("track_b", tb_model)
    del tb_model
    gc.collect()
    stage_timings["track_b_sec"] = round(time.perf_counter() - ts, 3)

    # 2c'. Track C-Hybrid (Wave-5 Branch 3: LP-FT generative Beer-Lambert decoder)
    run_hybrid = (
        bool(cfg.include_track_c_hybrid)
        if cfg.include_track_c_hybrid is not None
        else (cfg.track_c_hybrid_ckpt is not None or (not use_synthetic and hy_ckpt is not None))
    )
    if run_hybrid:
        ts = time.perf_counter()
        if not use_synthetic and cfg.track_c_hybrid_ckpt is None and hy_ckpt is None:
            hy_ckpt = discovered.get("track_c_hybrid_ckpt")
        hy_use_syn = bool(use_synthetic and cfg.track_c_hybrid_ckpt is None)
        hy_model, hy_meta = load_track_c_hybrid_10x(
            None if hy_use_syn else hy_ckpt,
            device=dev,
            variant="tiny" if hy_use_syn else "base",
            synthetic=hy_use_syn,
        )
        _run_and_store("track_c_hybrid", hy_model)
        del hy_model
        gc.collect()
        stage_timings["track_c_hybrid_sec"] = round(time.perf_counter() - ts, 3)

    # 2d. Track C (trained, then untrained peer — bounded RAM!)
    ts = time.perf_counter()
    tc_model, tc_meta = load_track_c_10x(tc_ckpt, device=dev, synthetic=use_synthetic)
    tc_peer_kwargs = {
        "teacher_dims": dict(tc_model.teacher_dims),
        "num_classes": int(tc_model.num_classes),
        "variant": str(tc_model.variant),
        "embed_dim": int(tc_model.embed_dim),
        "delta_rank": int(tc_model.delta_rank),
    }
    tc_trained_metrics = _score_drybridge_representation(
        tc_model,
        xa=xa_repr,
        xb=xb_repr,
        xag=xag_repr,
        overlap_pairs=overlap_pairs_repr,
        mt_a_np=mt_ra_np,
        mt_ab_np=mt_rab_np,
    )
    del tc_model
    gc.collect()

    tc_untrained = _build_untrained_track_c_peer(
        **tc_peer_kwargs, device=dev, seed=cfg.seed + 7973
    )
    tc_untrained_metrics = _score_drybridge_representation(
        tc_untrained,
        xa=xa_repr,
        xb=xb_repr,
        xag=xag_repr,
        overlap_pairs=overlap_pairs_repr,
        mt_a_np=mt_ra_np,
        mt_ab_np=mt_rab_np,
    )
    del tc_untrained
    gc.collect()
    stage_timings["track_c_and_peer_sec"] = round(time.perf_counter() - ts, 3)

    # 3. Evaluate Axes 1, 2, 3, 4
    ts = time.perf_counter()
    axis1 = evaluate_axis1_optical_stain_fidelity(
        unstained_a_u8=crops_a,
        unstained_all_u8=crops_a + crops_b,
        he_ref_crops_u8=he_ref_crops,
        stainer_preds_all=preds_all,
        bigr_preds=preds_bigr,
        bigr_pair=bigr_pair,
    )
    axis2 = evaluate_axis2_overlap_selective_risk(
        overlap_pairs=overlap_pairs_stain,
        stainer_preds_a=preds_a,
        stainer_preds_b=preds_b,
        block_size=cfg.block_size,
    )
    axis3 = evaluate_axis3_negative_controls(
        controls=neg_controls,
        stainer_control_preds=preds_ctrl,
    )
    axis4 = {
        "n_pairs": len(overlap_pairs_repr),
        "n_crops": 2 * len(overlap_pairs_repr),
        "grit_perturbation_std": 0.06,
        "models": {
            "track_c_trained": tc_trained_metrics,
            "track_c_untrained": tc_untrained_metrics,
            "baseline0_encoder": b0_repr_metrics,
        },
    }
    axis5: Optional[Dict[str, Any]] = None
    if bool(cfg.include_sealed_phikonv2):
        wb_he_ref = [_white_balance_u8_native(c) for c in he_ref_crops]
        wb_preds_all = {
            k: [_white_balance_u8_native(c) for c in v["rgb_u8"]]
            for k, v in preds_all.items()
        }
        a5_backend = (
            "phikonv2"
            if bool(cfg.require_real_phikonv2)
            else ("mock" if use_synthetic else "auto")
        )
        axis5 = compute_sealed_phikonv2_feature_metrics(
            wb_he_ref,
            wb_preds_all,
            backend=a5_backend,
            device=dev,
            allow_download=bool(cfg.allow_phikonv2_download),
            seed=int(cfg.seed),
        )
        axis5["inputs_white_balanced"] = True
        if bool(cfg.require_real_phikonv2) and bool(axis5.get("is_mock")):
            raise RuntimeError(
                "Real owkin/phikon-v2 required (--require-real-phikonv2) but Axis 5 fell back to mock "
                f"(backend={axis5.get('backend')!r}, reason={axis5.get('fallback_reason')!r})"
            )
    if cfg.wave5_panel_path:
        n_pan = min(4, len(crops_a))
        render_wave5_six_column_panel(
            crops_a[:n_pan],
            list(preds_a["baseline0"]["rgb_u8"])[:n_pan],
            list(preds_a["track_a"]["rgb_u8"])[:n_pan],
            list(preds_a["track_b"]["rgb_u8"])[:n_pan],
            list(preds_a["track_c_hybrid"]["rgb_u8"])[:n_pan] if "track_c_hybrid" in preds_a else [],
            he_ref_crops,
            uncertainty_maps={k: list(v["unc_map"])[:n_pan] for k, v in preds_a.items()},
            out_path=cfg.wave5_panel_path,
        )
    stage_timings["metrics_sec"] = round(time.perf_counter() - ts, 3)

    elapsed_sec = time.perf_counter() - t_start
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    results: Dict[str, Any] = {
        "schema_version": "ctup_head2head_vs_baseline0_v1.0",
        "data_source": data_source,
        "evaluation_protocol": {
            "crop_size_px": int(cfg.crop_size),
            "n_unstained_crops_stain_axes": 2 * n_stain,
            "n_unstained_crops_repr_axis": 2 * n_repr,
            "n_real_he_ref_crops": len(he_ref_crops),
            "input_resolution_status": input_res_status,
            "unstained_sources": [tag for tag, _ in tho_canvases],
            "he_ref_source": Path(he_ref_path).name
            if (he_ref_path and not use_synthetic)
            else "synthetic_he",
            "track_a_posterior_k": int(cfg.track_a_k),
            "track_a_nfe": int(cfg.track_a_nfe),
            "device": str(dev),
            "seed": int(cfg.seed),
            "zero_downsampling_lapvar": True,
            "strict_3x3_warp_perspective": True,
            "law04_sealed_judge_excluded": True,
            "track_c_hybrid_included": bool(hy_meta is not None),
        },
        "models_loaded": {
            "baseline0": b0_meta,
            "track_a": ta_meta,
            "track_b": tb_meta,
            "track_c": tc_meta,
        },
        "axis1_optical_stain_fidelity": axis1,
        "axis2_overlap_equivariance_selective_risk": axis2,
        "axis3_negative_control_hallucination_safety": axis3,
        "axis4_foundation_representation": axis4,
        "head_to_head_summary": _build_head_to_head_summary(axis1, axis2, axis3, axis4),
        "runtime": {
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "stage_timings": stage_timings,
        },
    }

    if hy_meta is not None:
        results["models_loaded"]["track_c_hybrid"] = hy_meta
    if axis5 is not None:
        results["axis5_sealed_phikonv2_feature_metrics"] = axis5

    out_path = cfg.output_json
    if out_path is None and not cfg.synthetic:
        out_path = discovered.get("output_json")
    if out_path:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        with op.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)

    return results


def format_head_to_head_table(results: Mapping[str, Any]) -> str:
    """Render a concise markdown summary table of the 4-axis head-to-head results."""
    a1 = results["axis1_optical_stain_fidelity"]["models"]
    a2 = results["axis2_overlap_equivariance_selective_risk"]["models"]
    a3 = results["axis3_negative_control_hallucination_safety"]["models"]
    a4 = results["axis4_foundation_representation"]["models"]
    meta = results["models_loaded"]

    tb_pan = (
        f" (panoptic NP FP: "
        f"{a3['track_b']['controls']['clean_glass'].get('panoptic_np_fp_rate', 0.0):.4f}/"
        f"{a3['track_b']['controls']['ghost_crypt'].get('panoptic_np_fp_rate', 0.0):.4f}/"
        f"{a3['track_b']['controls']['anucleate_rbc'].get('panoptic_np_fp_rate', 0.0):.4f})"
    )

    b0_mrl = a4["baseline0_encoder"]["matryoshka_prefix_64_to_256"]
    b0_m64 = f"{b0_mrl['64']['overlap_margin']:+.3f}" if "64" in b0_mrl else "n/a"
    b0_m256 = f"{b0_mrl['256']['overlap_margin']:+.3f}" if "256" in b0_mrl else "n/a"

    has_hybrid = "track_c_hybrid" in a1 and "track_c_hybrid" in a2 and "track_c_hybrid" in a3
    hm = meta.get("track_c_hybrid", {})
    hy_ckpt_hdr = (
        f" | TrackCHybrid={hm.get('checkpoint', 'n/a')}(step {hm.get('step', 0)})"
        if has_hybrid
        else ""
    )

    def _row(label: str, c_b0: str, c_ta: str, c_tb: str, c_hy: Optional[str] = None) -> str:
        if has_hybrid and c_hy is not None:
            return f"| {label} | {c_b0} | {c_ta} | {c_tb} | {c_hy} |"
        return f"| {label} | {c_b0} | {c_ta} | {c_tb} |"

    h1 = a1.get("track_c_hybrid", {})
    h2 = a2.get("track_c_hybrid", {})
    h3 = a3.get("track_c_hybrid", {})
    hc = h3.get("controls", {})

    lines = [
        f"Head-to-Head vs Baseline 0 ({results['data_source']}, "
        f"{results['runtime']['elapsed_sec']:.2f}s, {results['runtime']['peak_rss_mb']:.0f} MiB RSS)",
        f"Checkpoints: B0={meta['baseline0']['checkpoint']} | "
        f"TrackA={meta['track_a']['checkpoint']}(step {meta['track_a']['step']}) | "
        f"TrackB={meta['track_b']['checkpoint']}(s2={meta['track_b']['stage2_step']}) | "
        f"TrackC={meta['track_c']['checkpoint']}(step {meta['track_c']['step']}){hy_ckpt_hdr}",
        "",
        "| Metric | Baseline 0 (ResNet-9) | Track A (Bridge) | Track B (Panoptic) | Track C-Hybrid (LP-FT + Conformal) |"
        if has_hybrid
        else "| Metric | Baseline 0 (ResNet-9) | Track A (Bridge) | Track B (Panoptic) |",
        "|---|---:|---:|---:|---:|" if has_hybrid else "|---|---:|---:|---:|",
        _row(
            "A1: W1-32Q (C_H / C_E / Mean) ↓",
            f"{a1['baseline0']['w1_ch_32q']:.4f} / {a1['baseline0']['w1_ce_32q']:.4f} / {a1['baseline0']['w1_he_mean']:.4f}",
            f"{a1['track_a']['w1_ch_32q']:.4f} / {a1['track_a']['w1_ce_32q']:.4f} / {a1['track_a']['w1_he_mean']:.4f}",
            f"{a1['track_b']['w1_ch_32q']:.4f} / {a1['track_b']['w1_ce_32q']:.4f} / {a1['track_b']['w1_he_mean']:.4f}",
            f"{h1['w1_ch_32q']:.4f} / {h1['w1_ce_32q']:.4f} / {h1['w1_he_mean']:.4f}" if has_hybrid else None,
        ),
        _row(
            "A1: WB 2D (C_H, C_E) Patch-SWD (Tex) ↓",
            f"{a1['baseline0']['wb_patch_swd_2d']:.4f} ({a1['baseline0']['wb_patch_swd_2d_texture']:.4f})",
            f"{a1['track_a']['wb_patch_swd_2d']:.4f} ({a1['track_a']['wb_patch_swd_2d_texture']:.4f})",
            f"{a1['track_b']['wb_patch_swd_2d']:.4f} ({a1['track_b']['wb_patch_swd_2d_texture']:.4f})",
            f"{h1['wb_patch_swd_2d']:.4f} ({h1['wb_patch_swd_2d_texture']:.4f})" if has_hybrid else None,
        ),
        _row(
            "A1: Frangi Worm-Ridge Index (vs Real) ↓",
            f"{a1['baseline0']['frangi_worm_ridge_index']:.4f} ({a1['baseline0']['worm_ridge_ratio_vs_real_he']:.2f}x)",
            f"{a1['track_a']['frangi_worm_ridge_index']:.4f} ({a1['track_a']['worm_ridge_ratio_vs_real_he']:.2f}x)",
            f"{a1['track_b']['frangi_worm_ridge_index']:.4f} ({a1['track_b']['worm_ridge_ratio_vs_real_he']:.2f}x)",
            f"{h1['frangi_worm_ridge_index']:.4f} ({h1['worm_ridge_ratio_vs_real_he']:.2f}x)" if has_hybrid else None,
        ),
        _row(
            "A1: DoG Bandpass / Eosin Stroma / WhiteGap",
            f"{a1['baseline0']['dog_bandpass_ratio']:.4f} / {a1['baseline0']['eosin_stroma_fraction']:.3f} / {a1['baseline0']['intratissue_white_gap_fraction']:.3f}",
            f"{a1['track_a']['dog_bandpass_ratio']:.4f} / {a1['track_a']['eosin_stroma_fraction']:.3f} / {a1['track_a']['intratissue_white_gap_fraction']:.3f}",
            f"{a1['track_b']['dog_bandpass_ratio']:.4f} / {a1['track_b']['eosin_stroma_fraction']:.3f} / {a1['track_b']['intratissue_white_gap_fraction']:.3f}",
            f"{h1['dog_bandpass_ratio']:.4f} / {h1['eosin_stroma_fraction']:.3f} / {h1['intratissue_white_gap_fraction']:.3f}" if has_hybrid else None,
        ),
        _row(
            "A1: Clean-Glass OD Leak ↓",
            f"{a1['baseline0']['clean_glass_od_leak']:.5f}",
            f"{a1['track_a']['clean_glass_od_leak']:.5f}",
            f"{a1['track_b']['clean_glass_od_leak']:.5f}",
            f"{h1['clean_glass_od_leak']:.5f}" if has_hybrid else None,
        ),
        _row(
            "A1: BIGR Hue Invariance ↑",
            f"{a1['baseline0']['bigr_hue_invariance']:.4f}",
            f"{a1['track_a']['bigr_hue_invariance']:.4f}",
            f"{a1['track_b']['bigr_hue_invariance']:.4f}",
            f"{h1['bigr_hue_invariance']:.4f}" if has_hybrid else None,
        ),
        _row(
            "A1: Native 1:1 LapVar Ratio (WB)",
            f"{a1['baseline0']['sharpness_ratio_vs_real_he_wb']:.3f}x",
            f"{a1['track_a']['sharpness_ratio_vs_real_he_wb']:.3f}x",
            f"{a1['track_b']['sharpness_ratio_vs_real_he_wb']:.3f}x",
            f"{h1['sharpness_ratio_vs_real_he_wb']:.3f}x" if has_hybrid else None,
        ),
        _row(
            "A2: 3x3 Overlap OD MAE ↓",
            f"{a2['baseline0']['overlap_od_mae']:.4f}",
            f"{a2['track_a']['overlap_od_mae']:.4f}",
            f"{a2['track_b']['overlap_od_mae']:.4f}",
            f"{h2['overlap_od_mae']:.4f}" if has_hybrid else None,
        ),
        _row(
            "A2: Var-Error Spearman ↑",
            f"{a2['baseline0']['var_error_spearman']:.4f}",
            f"{a2['track_a']['var_error_spearman']:.4f}",
            f"{a2['track_b']['var_error_spearman']:.4f}",
            f"{h2['var_error_spearman']:.4f}" if has_hybrid else None,
        ),
        _row(
            "A2: Vacuity BG-vs-FG Gap ↑",
            "n/a",
            "n/a",
            f"{a2['track_b'].get('vacuity_bg_vs_fg_gap', 0.0):+.4f} "
            f"(glass={a2['track_b'].get('vacuity_glass_mean', 0.0):.3f}, fg={a2['track_b'].get('vacuity_nuclear_fg_mean', 0.0):.3f})",
            "n/a" if has_hybrid else None,
        ),
        _row(
            "A2: AURC ↓ (Risk 100/80/60%)",
            f"{a2['baseline0']['aurc']:.4f} ({a2['baseline0']['risk_at_cov_100']:.3f}/{a2['baseline0']['risk_at_cov_80']:.3f}/{a2['baseline0']['risk_at_cov_60']:.3f})",
            f"{a2['track_a']['aurc']:.4f} ({a2['track_a']['risk_at_cov_100']:.3f}/{a2['track_a']['risk_at_cov_80']:.3f}/{a2['track_a']['risk_at_cov_60']:.3f})",
            f"{a2['track_b']['aurc']:.4f} ({a2['track_b']['risk_at_cov_100']:.3f}/{a2['track_b']['risk_at_cov_80']:.3f}/{a2['track_b']['risk_at_cov_60']:.3f})",
            f"{h2['aurc']:.4f} ({h2['risk_at_cov_100']:.3f}/{h2['risk_at_cov_80']:.3f}/{h2['risk_at_cov_60']:.3f})" if has_hybrid else None,
        ),
        _row(
            "A3: NegCtrl FP Nuc OD (Glass/Ghost/RBC) ↓",
            f"{a3['baseline0']['controls']['clean_glass']['fp_nuclear_od_rate']:.4f}/"
            f"{a3['baseline0']['controls']['ghost_crypt']['fp_nuclear_od_rate']:.4f}/"
            f"{a3['baseline0']['controls']['anucleate_rbc']['fp_nuclear_od_rate']:.4f}",
            f"{a3['track_a']['controls']['clean_glass']['fp_nuclear_od_rate']:.4f}/"
            f"{a3['track_a']['controls']['ghost_crypt']['fp_nuclear_od_rate']:.4f}/"
            f"{a3['track_a']['controls']['anucleate_rbc']['fp_nuclear_od_rate']:.4f}",
            f"{a3['track_b']['controls']['clean_glass']['fp_nuclear_od_rate']:.4f}/"
            f"{a3['track_b']['controls']['ghost_crypt']['fp_nuclear_od_rate']:.4f}/"
            f"{a3['track_b']['controls']['anucleate_rbc']['fp_nuclear_od_rate']:.4f}{tb_pan}",
            f"{hc['clean_glass']['fp_nuclear_od_rate']:.4f}/"
            f"{hc['ghost_crypt']['fp_nuclear_od_rate']:.4f}/"
            f"{hc['anucleate_rbc']['fp_nuclear_od_rate']:.4f}"
            if has_hybrid
            else None,
        ),
        "",
        "| Axis 4 (Foundation Representation) | Track C (Trained) | Track C (Untrained) | Baseline 0 Encoder |",
        "|---|---:|---:|---:|",
        f"| Global / Spatial Token RankMe ↑ | "
        f"{a4['track_c_trained']['global_rankme']:.2f} / {a4['track_c_trained']['spatial_token_rankme']:.2f} | "
        f"{a4['track_c_untrained']['global_rankme']:.2f} / {a4['track_c_untrained']['spatial_token_rankme']:.2f} | "
        f"{a4['baseline0_encoder']['global_rankme']:.2f} / {a4['baseline0_encoder']['spatial_token_rankme']:.2f} |",
        f"| 3x3 Overlap Quadrant Top-1 (Margin) ↑ | "
        f"{a4['track_c_trained']['overlap_quadrant_retrieval_top1']:.3f} ({a4['track_c_trained']['overlap_quadrant_margin']:+.3f}) | "
        f"{a4['track_c_untrained']['overlap_quadrant_retrieval_top1']:.3f} ({a4['track_c_untrained']['overlap_quadrant_margin']:+.3f}) | "
        f"{a4['baseline0_encoder']['overlap_quadrant_retrieval_top1']:.3f} ({a4['baseline0_encoder']['overlap_quadrant_margin']:+.3f}) |",
        f"| 3x3 Spatial Feature CosSim ↑ | {a4['track_c_trained']['overlap_spatial_3x3_cos_sim']:.4f} | "
        f"{a4['track_c_untrained']['overlap_spatial_3x3_cos_sim']:.4f} | "
        f"{a4['baseline0_encoder']['overlap_spatial_3x3_cos_sim']:.4f} |",
        f"| 2D Haar De-Grit CosSim / Top-1 ↑ | "
        f"{a4['track_c_trained']['degrit_cosine_stability']:.4f} / {a4['track_c_trained']['degrit_retrieval_top1']:.2f} | "
        f"{a4['track_c_untrained']['degrit_cosine_stability']:.4f} / {a4['track_c_untrained']['degrit_retrieval_top1']:.2f} | "
        f"{a4['baseline0_encoder']['degrit_cosine_stability']:.4f} / {a4['baseline0_encoder']['degrit_retrieval_top1']:.2f} |",
        f"| Matryoshka 64/256/768 Margin ↑ | "
        f"{a4['track_c_trained']['matryoshka_64_to_768']['64']['overlap_margin']:+.3f}/"
        f"{a4['track_c_trained']['matryoshka_64_to_768']['256']['overlap_margin']:+.3f}/"
        f"{a4['track_c_trained']['matryoshka_64_to_768']['768']['overlap_margin']:+.3f} | "
        f"{a4['track_c_untrained']['matryoshka_64_to_768']['64']['overlap_margin']:+.3f}/"
        f"{a4['track_c_untrained']['matryoshka_64_to_768']['256']['overlap_margin']:+.3f}/"
        f"{a4['track_c_untrained']['matryoshka_64_to_768']['768']['overlap_margin']:+.3f} | "
        f"{b0_m64}/{b0_m256}/n/a |",
    ]
    a5 = results.get("axis5_sealed_phikonv2_feature_metrics")
    if a5:
        lines += [
            "",
            f"| Axis 5 (Sealed Phikon-v2, backend={a5['backend']}) | MMD² vs Real H&E ↓ | Cos→Real Centroid ↑ |",
            "|---|---:|---:|",
        ]
        for mk, mv in a5["models"].items():
            mmd = "n/a" if mv["mmd2_vs_real_he"] is None else f"{mv['mmd2_vs_real_he']:.4f}"
            lines.append(f"| {mk} | {mmd} | {mv['cosine_to_real_centroid']:.4f} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Non-circular 4-axis head-to-head benchmark vs Baseline 0 (ResNet-9 10X)."
    )
    ap.add_argument("--baseline0-ckpt", default=None, help="Path to Baseline 0 .safe.pth checkpoint")
    ap.add_argument("--track-a-ckpt", default=None, help="Path to Track A checkpoint")
    ap.add_argument("--track-b-ckpt", default=None, help="Path to Track B checkpoint")
    ap.add_argument("--track-c-ckpt", default=None, help="Path to Track C checkpoint")
    ap.add_argument("--tho-images", nargs="*", default=None, help="Real unstained brightfield PNGs")
    ap.add_argument("--he-ref-image", default=None, help="Real 10X H&E 4x4 reference grid PNG")
    ap.add_argument("--out", default=None, help="Output JSON path (defaults to weights_archive midrun JSON)")
    ap.add_argument("--n-stain-pairs", type=int, default=4, help="Overlap pairs for pixel stainers (default: 4)")
    ap.add_argument("--n-repr-pairs", type=int, default=4, help="Overlap pairs for Axis 4 (default: 4)")
    ap.add_argument("--crop-size", type=int, default=256, help="Native 1:1 crop size (default: 256)")
    ap.add_argument("--track-a-k", type=int, default=4, help="Track A posterior MC samples K (default: 4)")
    ap.add_argument("--track-a-nfe", type=int, default=2, help="Track A Shortcut NFE steps (default: 2)")
    ap.add_argument("--track-c-hybrid-ckpt", default=None, help="Path to Track C-Hybrid checkpoint_wiseft_final.pt")
    ap.add_argument("--with-track-c-hybrid", action="store_true", help="Include Wave-5 Track C-Hybrid in Axes 1-3")
    ap.add_argument("--with-sealed-phikonv2", action="store_true", help="Add sealed Phikon-v2 feature scoring (Axis 5)")
    ap.add_argument(
        "--allow-phikonv2-download",
        action="store_true",
        help="Allow HF Hub download of open owkin/phikon-v2 at eval time",
    )
    ap.add_argument(
        "--require-real-phikonv2",
        action="store_true",
        help="Fail with RuntimeError if Axis 5 falls back to offline mock instead of real owkin/phikon-v2",
    )
    ap.add_argument("--panel-out", default=None, help="Write the Wave-5 six-column comparison panel PNG")
    ap.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    ap.add_argument("--synthetic", action="store_true", help="Run fast deterministic synthetic smoke mode")
    args = ap.parse_args(argv)

    cfg = BenchmarkConfig(
        baseline0_ckpt=args.baseline0_ckpt,
        track_a_ckpt=args.track_a_ckpt,
        track_b_ckpt=args.track_b_ckpt,
        track_c_ckpt=args.track_c_ckpt,
        tho_images=tuple(args.tho_images) if args.tho_images else (),
        he_ref_image=args.he_ref_image,
        output_json=args.out,
        n_stain_pairs=int(args.n_stain_pairs),
        n_repr_pairs=int(args.n_repr_pairs),
        crop_size=int(args.crop_size),
        track_a_k=int(args.track_a_k),
        track_a_nfe=int(args.track_a_nfe),
        seed=int(args.seed),
        device=str(args.device),
        synthetic=bool(args.synthetic),
        track_c_hybrid_ckpt=args.track_c_hybrid_ckpt,
        include_track_c_hybrid=True if (args.with_track_c_hybrid or args.track_c_hybrid_ckpt) else None,
        include_sealed_phikonv2=bool(args.with_sealed_phikonv2 or args.require_real_phikonv2),
        allow_phikonv2_download=bool(args.allow_phikonv2_download),
        require_real_phikonv2=bool(args.require_real_phikonv2),
        wave5_panel_path=args.panel_out,
    )
    results = run_head_to_head_benchmark(cfg)
    print(format_head_to_head_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
