"""Unified Slot A training runner (`@trainer-1`, `NVIDIA A100-SXM4-80GB` `ultra_a`).

Integrates:
- `models.py` & `losses.py`: `BeerLambertUOTCFM` (4-NFE GAN-Free UOT Flow Matching in `(C_H, C_E)`
  OD space) and `StegoDCLBeerLambert` (1-NFE Non-Bijective Dual-Contrastive Gland Physics GAN),
  CTUMP empirical Beer-Lambert vectors, `PixelLayerNorm2d`, zero `1:1`/`1/2` skips, and Karras
  Post-hoc EMA (`PostHocEMAManager`).
- `data_eval.py`: Zero-leakage `vs_bench` dataloader (`unpaired` + `3x3` `misaligned_paired`),
  hard `TEST` split lock (`#182`), 7 clinical veto gates `G1..G7`, `J_rank` composite score, and
  compact `1:1` visual comparison panel generation.
- `colab_job.py`: Two-phase atomic checkpoint rotation (`last`/`prev`/`best` + 8 lightweight EMA
  snapshots) into `shared_runs/<job_id>/` (`#178`, `CASE-020/030/032`), `TimeBudgetGuard`
  (`CASE-023`), and `1-Step Real-Data Framework Probe` (`CASE-022/024/034/035`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from tools.vs_bench import (
    DEFAULT_MANIFEST_PATH,
    compute_adaptive_tissue_glass_masks,
    load_patient_split_manifest,
)

from .colab_job import (
    AtomicRunCheckpointer,
    TimeBudgetGuard,
    compute_config_fingerprint,
)
from .data_eval import (
    SlotADataConfig,
    build_slot_a_dataloaders,
    evaluate_slot_a_val,
)
from .losses import (
    FrozenOpenPathologyTeacher,
    SlotALossSuite,
    UnbalancedSinkhornCoupler,
)
from .models import (
    BeerLambertUOTCFM,
    FreeODPatchNCEHeads,
    MultiScaleSpectralPatchD,
    PostHocEMAManager,
    StegoDCLBeerLambert,
    TargetEncoderAndStegoQS,
    UnshackledFreeODCUT,
    apply_nuclear_cytoplasmic_steric_exclusion,
    build_slot_a_model,
    canonicalize_real_he_exterior_glass_fp32,
    deconvolve_ctump_od,
    extract_gland_conditioning_4ch,
    simulate_stain_blind_dry_tho_fp32,
)


@dataclass
class SlotATrainConfig:
    """Configuration for Slot A training & periodic `VAL` evaluation."""

    job_id: str = "slot_a_m1_10x"
    method_name: str = "uot_cfm"
    magnification: str = "10X"
    data_roots: Tuple[str, ...] = ("/content/local_clinical_data/10X",)
    manifest_path: str = str(DEFAULT_MANIFEST_PATH)
    local_work_dir: str = "/content/ctup_work/slot_a"
    shared_run_dir: str = ""
    log_md_path: str = ""

    patch_size: int = 512
    batch_size: int = 32
    grad_accum_steps: int = 1
    auto_scale_hardware: bool = True
    base_ch: int = 64

    max_steps: int = 25000
    warmup_steps: int = 150
    lr_g: float = 1.5e-4
    lr_d: float = 1.8e-4
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0

    amp_dtype: str = "auto"  # "auto" | "bf16" | "fp32" | "fp16"
    use_checkpoint: bool = False
    use_torch_compile: bool = False

    eval_every: int = 1500
    early_vision_steps: Tuple[int, ...] = (100,)
    ckpt_every: int = 1000
    ema_snapshot_every: int = 2000
    ema_max_decay: float = 0.999

    early_stop_min_steps: int = 6000
    early_stop_patience_evals: int = 4
    total_budget_s: float = 0.0
    min_eval_reserve_s: float = 240.0

    max_val_slides: int = 12
    val_tile_size: int = 1024
    teacher_backend: str = "lunit_bt_rn50"
    allow_download: bool = False
    unpaired_ratio: float = 0.6
    num_workers: int = 0
    seed: int = 2026
    resume: bool = True
    device: str = "auto"


def _canonical_method_family(method_name: str) -> str:
    clean = method_name.strip().lower().replace("-", "_")
    if clean in ("uot_cfm", "m1", "slot_a", "beerlambert_uot_cfm", "cfm", "flow_matching"):
        return "uot_cfm"
    if clean in ("stego_dcl", "m3", "stego_dcl_beerlambert", "dclgan", "stego"):
        return "stego_dcl"
    if clean in ("free_od_cut", "pivot_p2", "p2", "unshackled_cut", "cut_od"):
        return "free_od_cut"
    raise ValueError(
        f"Unsupported Slot A method_name {method_name!r}; expected 'uot_cfm' (M1), 'stego_dcl', or 'free_od_cut' (Pivot P2)"
    )


def _resolve_device_and_precision(cfg: SlotATrainConfig) -> Tuple[torch.device, bool, torch.dtype, bool]:
    """Resolve `(device, amp_enabled, autocast_dtype, use_fp16_scaler)` enforcing CASE-024/034/035."""
    if cfg.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(cfg.device)

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    req = cfg.amp_dtype.strip().lower()
    if req == "auto":
        if dev.type == "cuda" and torch.cuda.is_bf16_supported():
            return dev, True, torch.bfloat16, False
        # CPU or Turing T4 (sm75): default to pure FP32 to eliminate non-finite gradient risks (CASE-024)
        return dev, False, torch.float32, False
    if req in ("bf16", "bfloat16"):
        if dev.type == "cuda" and torch.cuda.is_bf16_supported():
            return dev, True, torch.bfloat16, False
        if dev.type == "cpu":
            return dev, True, torch.bfloat16, False
        return dev, False, torch.float32, False
    if req in ("fp16", "float16"):
        if dev.type == "cuda":
            return dev, True, torch.float16, True
        return dev, False, torch.float32, False
    return dev, False, torch.float32, False


def _autoscale_batch_and_memory(cfg: SlotATrainConfig, dev: torch.device, family: str) -> SlotATrainConfig:
    """Adapt physical batch_size, grad_accum_steps & checkpointing to detected GPU VRAM tier."""
    if not cfg.auto_scale_hardware or dev.type != "cuda":
        return cfg

    try:
        vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3)
    except Exception:
        return cfg

    target_eff = max(1, cfg.batch_size * cfg.grad_accum_steps)
    if family == "free_od_cut":
        # Multi-lane A100-80GB safe co-existence (#221 + slot_a_p2 OOM audit: phys_bs=4 x accum=2 = B_eff 8 uses ~10 GiB VRAM!)
        if cfg.batch_size == 32 and cfg.grad_accum_steps == 1:
            target_eff = 8
        if vram_gib >= 35.0:
            phys_bs = min(target_eff, 4)
            ckpt_flag = True
        elif vram_gib >= 20.0:
            phys_bs = min(target_eff, 2)
            ckpt_flag = True
        else:
            phys_bs = min(target_eff, 2)
            ckpt_flag = True
    elif family == "uot_cfm":
        if vram_gib >= 70.0:  # A100-80GB / H100-80GB: B=8 x 4 (B_eff=32) + ckpt keeps VRAM ~19 GiB so 2 parallel jobs co-exist safely (#221)
            phys_bs = min(target_eff, 8)
            ckpt_flag = True
        elif vram_gib >= 35.0:  # A100-40GB
            phys_bs = min(target_eff, 8)
            ckpt_flag = True
        elif vram_gib >= 20.0:  # L4-23GB
            phys_bs = min(target_eff, 4)
            ckpt_flag = True
        else:  # T4-15GB fallback
            phys_bs = min(target_eff, 2)
            ckpt_flag = True
    else:  # stego_dcl
        if vram_gib >= 35.0:
            phys_bs = min(target_eff, 8)
            ckpt_flag = cfg.use_checkpoint
        elif vram_gib >= 20.0:
            phys_bs = min(target_eff, 4)
            ckpt_flag = True
        else:
            phys_bs = min(target_eff, 2)
            ckpt_flag = True

    cfg.batch_size = max(1, phys_bs)
    cfg.grad_accum_steps = max(1, math.ceil(target_eff / float(cfg.batch_size)))
    cfg.use_checkpoint = ckpt_flag
    return cfg


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_states() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def _restore_rng_states(rng_dict: Optional[Dict[str, Any]]) -> None:
    if not rng_dict:
        return
    try:
        if "python" in rng_dict:
            random.setstate(rng_dict["python"])
        if "numpy" in rng_dict:
            np.random.set_state(rng_dict["numpy"])
        if "torch_cpu" in rng_dict and isinstance(rng_dict["torch_cpu"], torch.Tensor):
            torch.set_rng_state(rng_dict["torch_cpu"].cpu().to(torch.uint8))
        if "torch_cuda" in rng_dict and torch.cuda.is_available():
            cuda_states = [s.cpu().to(torch.uint8) for s in rng_dict["torch_cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
    except Exception:
        pass


def _cosine_lr_multiplier(step: int, warmup_steps: int, max_steps: int, min_ratio: float = 0.05) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-3, float(step + 1) / float(warmup_steps))
    hold_end = max(warmup_steps, int(0.45 * max_steps))
    if step <= hold_end:
        return 1.0
    denom = max(1, max_steps - hold_end)
    prog = min(1.0, max(0.0, float(step - hold_end) / float(denom)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _infinite_batch_iterator(
    loader_bundle: Dict[str, Any],
    start_epoch: int = 1,
    start_cursor: int = 0,
) -> Iterator[Tuple[int, int, Dict[str, Any]]]:
    """Yield `(epoch, batch_cursor, batch_dict)` across epochs while updating `set_epoch`."""
    train_loader = loader_bundle["loader"]
    set_epoch_fn = loader_bundle.get("set_epoch")
    epoch = max(1, int(start_epoch))
    skip_remaining = max(0, int(start_cursor))

    while True:
        if callable(set_epoch_fn):
            set_epoch_fn(epoch)
        for cursor, batch in enumerate(train_loader):
            if skip_remaining > 0:
                skip_remaining -= 1
                continue
            yield epoch, cursor, batch
        epoch += 1


def _sample_logit_normal_t(batch_size: int, device: torch.device) -> torch.Tensor:
    """Sample `t ~ LogitNormal(0.0, 0.8)` clamped to `[1e-4, 1 - 1e-4]` in FP32."""
    z = torch.randn((batch_size,), device=device, dtype=torch.float32) * 0.8
    return torch.sigmoid(z).clamp(1e-4, 1.0 - 1e-4)


def run_framework_probe_1step(
    model: nn.Module,
    loss_suite: SlotALossSuite,
    sample_batch: Dict[str, Any],
    family: str,
    mag: str,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    ema_model: Optional[nn.Module] = None,
    coupler: Optional[UnbalancedSinkhornCoupler] = None,
    target_stego_qs: Optional[TargetEncoderAndStegoQS] = None,
    nce_heads: Optional[FreeODPatchNCEHeads] = None,
    net_d: Optional[MultiScaleSpectralPatchD] = None,
) -> Dict[str, Any]:
    """Execute 1 real-shape forward + loss + backward finite-gradient probe (CASE-022/024/035)."""
    model.train()
    model.zero_grad(set_to_none=True)
    if target_stego_qs is not None:
        target_stego_qs.train()
        target_stego_qs.zero_grad(set_to_none=True)
    if nce_heads is not None:
        nce_heads.train()
        nce_heads.zero_grad(set_to_none=True)
    if net_d is not None:
        net_d.train()
        net_d.zero_grad(set_to_none=True)

    probe_n = sample_batch["unstained"].shape[0] if device.type == "cuda" else min(2, sample_batch["unstained"].shape[0])
    x_m11 = sample_batch["unstained"][:probe_n].to(device, dtype=torch.float32)
    y_m11 = sample_batch["he"][: x_m11.shape[0]].to(device, dtype=torch.float32)
    m_glass = sample_batch["m_glass"][: x_m11.shape[0]].to(device, dtype=torch.float32)
    m_tissue = sample_batch["m_tissue"][: x_m11.shape[0]].to(device, dtype=torch.float32)
    pair_iou = torch.as_tensor(sample_batch["pair_iou"], device=device, dtype=torch.float32)[: x_m11.shape[0]]

    if family == "uot_cfm":
        assert isinstance(model, BeerLambertUOTCFM)
        loss_tensor, metrics = _forward_uot_cfm_microbatch(
            model=model,
            ema_model=ema_model if isinstance(ema_model, BeerLambertUOTCFM) else model,
            loss_suite=loss_suite,
            coupler=coupler,
            x_m11=x_m11,
            y_m11=y_m11,
            m_glass=m_glass,
            m_tissue=m_tissue,
            pair_iou=pair_iou,
            pat_x=sample_batch.get("patient_hash_unstained", ["p0"] * x_m11.shape[0])[: x_m11.shape[0]],
            pat_y=sample_batch.get("patient_hash_he", ["p0"] * x_m11.shape[0])[: x_m11.shape[0]],
            mag=mag,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            enable_shortcut=(x_m11.shape[0] >= 2),
        )
    elif family == "free_od_cut":
        assert isinstance(model, UnshackledFreeODCUT)
        assert nce_heads is not None and net_d is not None
        loss_tensor, metrics, real_5ch, fake_5ch = _forward_free_od_cut_g_microbatch(
            model=model,
            nce_heads=nce_heads,
            net_d=net_d,
            loss_suite=loss_suite,
            x_m11=x_m11,
            y_m11=y_m11,
            m_glass=m_glass,
            m_tissue=m_tissue,
            pair_iou=pair_iou,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        del real_5ch, fake_5ch
    else:
        assert isinstance(model, StegoDCLBeerLambert)
        assert target_stego_qs is not None and net_d is not None
        loss_tensor, metrics, fake_m11 = _forward_stego_dcl_g_microbatch(
            model=model,
            target_stego_qs=target_stego_qs,
            net_d=net_d,
            loss_suite=loss_suite,
            x_m11=x_m11,
            y_m11=y_m11,
            m_glass=m_glass,
            m_tissue=m_tissue,
            pair_iou=pair_iou,
            step=0,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        del fake_m11

    if not bool(torch.isfinite(loss_tensor).all().item()):
        raise FloatingPointError(f"Framework probe produced non-finite loss: {loss_tensor.item()} ({metrics})")

    loss_tensor.backward()

    checked_params = 0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            checked_params += 1
            if not bool(torch.isfinite(p.grad).all().item()):
                raise FloatingPointError(f"Non-finite gradient detected during probe in parameter {name}")

    if checked_params == 0:
        raise RuntimeError("Framework probe found 0 parameters with active gradients")

    # Verify full-inference contract [-1, 1] and non-collapsed spatial variance (CASE-035)
    with torch.no_grad():
        model.eval()
        pred_probe = model(x_m11[:1], m_glass=m_glass[:1], m_tissue=m_tissue[:1], deterministic=True)
        if not bool(torch.isfinite(pred_probe).all().item()):
            raise FloatingPointError("Framework probe inference produced non-finite output")
        spatial_std = float(pred_probe.float().std().item())
        p_min = float(pred_probe.float().min().item())
        p_max = float(pred_probe.float().max().item())

    model.zero_grad(set_to_none=True)
    if target_stego_qs is not None:
        target_stego_qs.zero_grad(set_to_none=True)
    if nce_heads is not None:
        nce_heads.zero_grad(set_to_none=True)
    if net_d is not None:
        net_d.zero_grad(set_to_none=True)
    model.train()

    return {
        "probe_ok": True,
        "loss": round(float(loss_tensor.detach().item()), 5),
        "checked_grad_tensors": checked_params,
        "pred_range": [round(p_min, 4), round(p_max, 4)],
        "pred_spatial_std": round(spatial_std, 5),
        "amp_enabled": amp_enabled,
        "amp_dtype": str(amp_dtype),
    }


def _forward_uot_cfm_microbatch(
    model: BeerLambertUOTCFM,
    ema_model: BeerLambertUOTCFM,
    loss_suite: SlotALossSuite,
    coupler: Optional[UnbalancedSinkhornCoupler],
    x_m11: torch.Tensor,
    y_m11: torch.Tensor,
    m_glass: torch.Tensor,
    m_tissue: torch.Tensor,
    pair_iou: torch.Tensor,
    pat_x: Sequence[str],
    pat_y: Sequence[str],
    mag: str,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    enable_shortcut: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute one microbatch forward & loss for `BeerLambertUOTCFM` (`METHOD_SELECTION.md` §3.2)."""
    bsz = x_m11.shape[0]
    with torch.no_grad():
        cond = extract_gland_conditioning_4ch(x_m11, m_glass=m_glass, m_tissue=m_tissue, mag=mag)
        y_01 = (y_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        c_h_gt, c_e_gt = deconvolve_ctump_od(y_01, mag=mag)
        c1_gt = torch.cat([c_h_gt, c_e_gt], dim=1)  # (B, 2, H, W) FP32

        if coupler is not None and bsz >= 2:
            x_01 = (x_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
            fx = loss_suite.teacher.encode_pool(x_01)
            fy = loss_suite.teacher.encode_pool(y_01)
            rho_tis_x = cond["m_tissue"].mean(dim=(1, 2, 3))
            rho_lum_x = cond["m_lumen_clean"].mean(dim=(1, 2, 3))
            y_lum = 0.299 * y_01[:, 0:1] + 0.587 * y_01[:, 1:2] + 0.114 * y_01[:, 2:3]
            y_chr = y_01.max(dim=1, keepdim=True).values - y_01.min(dim=1, keepdim=True).values
            rho_tis_y = ((y_lum < 0.86) | (y_chr > 0.08)).float().mean(dim=(1, 2, 3))
            rho_lum_y = ((y_lum >= 0.82) & (y_chr < 0.12)).float().mean(dim=(1, 2, 3))
            pi_idx = coupler.couple_minibatch(
                x_feat=fx,
                y_feat=fy,
                rho_tis_x=rho_tis_x,
                rho_tis_y=rho_tis_y,
                rho_lum_x=rho_lum_x,
                rho_lum_y=rho_lum_y,
                pat_x=list(pat_x),
                pat_y=list(pat_y),
                pair_iou=pair_iou,
            )
            c1_coupled = c1_gt[pi_idx]
            y01_coupled = y_01[pi_idx]
            matched_same_pat = torch.tensor(
                [1.0 if str(pat_x[i]) == str(pat_y[int(pi_idx[i].item())]) else 0.0 for i in range(bsz)],
                device=device,
                dtype=torch.float32,
            )
            eff_pair_iou = pair_iou * matched_same_pat
        else:
            c1_coupled = c1_gt
            y01_coupled = y_01
            eff_pair_iou = pair_iou

        tau_gate = cond["tau_gate"]
        c0 = cond["c0_dry"] * tau_gate
        t = _sample_logit_normal_t(bsz, device=device)
        t_view = t.view(bsz, 1, 1, 1)
        eps_noise = torch.randn_like(c0) * 1e-3 * tau_gate
        c_t = (1.0 - t_view) * c0 + t_view * c1_coupled + eps_noise
        d_base = torch.full((bsz,), 0.25, device=device, dtype=torch.float32)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        v_pred = model.forward_velocity(c_t, t, d_base, cond)

    # Shortcut self-consistency branch on 25% of batch (Frans et al. ICLR 2025)
    shortcut_v_2d: Optional[torch.Tensor] = None
    shortcut_v_target: Optional[torch.Tensor] = None
    n_sc = max(1, bsz // 4) if (enable_shortcut and bsz >= 2) else 0
    if n_sc > 0:
        d_half = torch.tensor([0.0625, 0.125, 0.25], device=device, dtype=torch.float32)
        d_sc = d_half[torch.randint(0, 3, (n_sc,), device=device)]
        t_sc = torch.rand((n_sc,), device=device, dtype=torch.float32) * (1.0 - 2.0 * d_sc)
        cond_sc = {k: v[:n_sc] for k, v in cond.items()}
        c_t_sc = (1.0 - t_sc.view(n_sc, 1, 1, 1)) * c0[:n_sc] + t_sc.view(n_sc, 1, 1, 1) * c1_coupled[:n_sc]
        with torch.no_grad():
            ema_model.eval()
            v1 = ema_model.forward_velocity(c_t_sc, t_sc, d_sc, cond_sc).float() * tau_gate[:n_sc]
            c_mid = (c_t_sc + d_sc.view(n_sc, 1, 1, 1) * v1).clamp(min=0.0)
            v2 = ema_model.forward_velocity(c_mid, t_sc + d_sc, d_sc, cond_sc).float() * tau_gate[:n_sc]
            shortcut_v_target = 0.5 * (v1 + v2)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            shortcut_v_2d = model.forward_velocity(c_t_sc, t_sc, 2.0 * d_sc, cond_sc).float() * tau_gate[:n_sc]

    # Strict FP32 Steric-Exclusion + Beer-Lambert reconstruction & loss evaluation (CASE-035, ROUND2_PLAN.md §1.1 M1.b)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        v_gated = v_pred.float() * tau_gate.float()
        c1_raw = torch.relu(c_t.float() + (1.0 - t_view.float()) * v_gated) * tau_gate.float()
        c1_hat = apply_nuclear_cytoplasmic_steric_exclusion(c1_raw) * tau_gate.float()
        pred_m11 = model.bl_head.synthesize_from_conc(
            c1_hat[:, 0:1], c1_hat[:, 1:2], m_glass=cond["m_glass"].float()
        )
        pred_01 = (pred_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)

        loss_total, loss_dict = loss_suite.compute_uot_cfm_step_loss(
            v_gated=v_gated,
            v_target=(c1_coupled.float() - c0.float()) * tau_gate.float(),
            t=t.float(),
            c1_hat=c1_hat,
            c1_target=c1_coupled.float(),
            pred_01=pred_01,
            target_01=y01_coupled.float(),
            m_tissue=cond["m_tissue"].float(),
            m_glass=cond["m_glass"].float(),
            m_lumen_clean=cond["m_lumen_clean"].float(),
            pair_iou=eff_pair_iou.float(),
            shortcut_v_2d=shortcut_v_2d,
            shortcut_v_target=shortcut_v_target,
            c0_dry=c0.float(),
        )
    return loss_total, loss_dict


def _forward_stego_dcl_g_microbatch(
    model: StegoDCLBeerLambert,
    target_stego_qs: TargetEncoderAndStegoQS,
    net_d: MultiScaleSpectralPatchD,
    loss_suite: SlotALossSuite,
    x_m11: torch.Tensor,
    y_m11: torch.Tensor,
    m_glass: torch.Tensor,
    m_tissue: torch.Tensor,
    pair_iou: torch.Tensor,
    step: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
    """Compute one microbatch Generator forward & loss for `StegoDCLBeerLambert` (`METHOD_SELECTION.md` §3.1)."""
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        aux_out = model.forward_with_aux(x_m11, m_glass=m_glass, m_tissue=m_tissue, deterministic=False)

    # StegoGAN matchability mask warmup: M_match == 1 for first 2k steps, linear ramp 2k -> 6k
    warmup_alpha = min(1.0, max(0.0, float(step - 2000) / 4000.0))

    with torch.amp.autocast(device_type=device.type, enabled=False):
        fake_m11 = aux_out["he_m11"].float()
        fake_01 = (fake_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        y_01 = (y_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)

        nce_loss = target_stego_qs.compute_dcl_stego_qs_loss(
            feat_x_1_4=aux_out["feat_1_4"].float(),
            feat_x_1_8=aux_out["feat_1_8"].float(),
            fake_he_m11=fake_m11,
            real_he_m11=y_m11.float(),
            mask_warmup_alpha=warmup_alpha,
        )
        d_fake_logits = net_d(fake_m11)
        loss_g, g_dict = loss_suite.compute_stego_dcl_g_step_loss(
            d_fake_logits=d_fake_logits,
            nce_loss=nce_loss,
            c_h_pred=aux_out["c_h"].float(),
            c_e_pred=aux_out["c_e"].float(),
            pred_01=fake_01,
            target_01=y_01,
            m_tissue=aux_out["m_tissue"].float(),
            m_glass=aux_out["m_glass"].float(),
            m_lumen_clean=aux_out["m_lumen_clean"].float(),
            pair_iou=pair_iou.float(),
        )
    return loss_g, g_dict, fake_m11.detach()


def _forward_free_od_cut_g_microbatch(
    model: UnshackledFreeODCUT,
    nce_heads: FreeODPatchNCEHeads,
    net_d: MultiScaleSpectralPatchD,
    loss_suite: SlotALossSuite,
    x_m11: torch.Tensor,
    y_m11: torch.Tensor,
    m_glass: torch.Tensor,
    m_tissue: torch.Tensor,
    pair_iou: torch.Tensor,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
    """Compute one microbatch Generator forward & loss for Pivot P2 (`UnshackledFreeODCUT`, `PIVOT_PLAN.md` §3 + `#310.3`)."""
    with torch.no_grad():
        y_01_raw = (y_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        y_clean_01, m_hull_he = canonicalize_real_he_exterior_glass_fp32(y_01_raw)
        y_clean_m11 = (y_clean_01 * 2.0 - 1.0).float()
        mg_he = (1.0 - m_hull_he).clamp(0.0, 1.0)
        ch_gt, ce_gt = deconvolve_ctump_od(y_clean_01, mag=model.mag)
        # Stain-blind achromatic synthetic THÔ (`I((C_H, C_E); x_synth | rho_dry) = 0` + 8-bit uint8 barrier, #310.3!)
        x_synth_m11 = simulate_stain_blind_dry_tho_fp32(
            ch_gt,
            ce_gt,
            m_hull_he,
            mag=model.mag,
            randomize=True,
        )
        real_5ch = torch.cat([y_clean_m11, ch_gt, ce_gt], dim=1)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        aux_x = model.forward_with_aux(x_m11, m_glass=m_glass, m_tissue=m_tissue, deterministic=False)
        feats_fake = model.encode_features(aux_x["he_m11"], m_glass=aux_x["m_glass"], m_tissue=aux_x["m_tissue"])
        # Decoupled 0.0-px achromatic PR-DegradNet x_gray branch: return_src_feats=False guarantees ZERO feature sharing with loss_nce_y (Note 3!)
        aux_syn = model.forward_with_aux(
            x_synth_m11,
            m_glass=mg_he,
            m_tissue=m_hull_he,
            deterministic=False,
            return_src_feats=False,
        )
        assert "feats_src" not in aux_syn, "PR-DegradNet x_gray branch must never expose features to loss_nce_y"
        # CUT identity contrastive branch on real H&E (used ONLY for loss_nce_y, 0 RGB L1/DISTS shortcut per #310.3!)
        aux_y = model.forward_with_aux(y_clean_m11, m_glass=mg_he, m_tissue=m_hull_he, deterministic=True)
        feats_y = model.encode_features(aux_y["he_m11"], m_glass=mg_he, m_tissue=m_hull_he)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        fake_m11 = aux_x["he_m11"].float()
        fake_01 = aux_x["rgb_01"].float()
        ch_p = aux_x["c_h"].float()
        ce_p = aux_x["c_e"].float()
        fake_5ch = torch.cat([fake_m11, ch_p, ce_p], dim=1)

        nce_x = nce_heads.compute_multiscale_nce(
            feats_fake,
            aux_x["feats_src"],
            mag=model.mag,
            tissue_mask=aux_x["m_tissue"],
        )
        nce_y = nce_heads.compute_multiscale_nce(
            feats_y,
            aux_y["feats_src"],
            mag=model.mag,
            tissue_mask=m_hull_he,
        )
        d_fake_logits = net_d(fake_5ch)
        loss_g, g_dict = loss_suite.compute_free_od_cut_g_step_loss(
            d_fake_logits=d_fake_logits,
            nce_x_loss=nce_x,
            nce_y_loss=nce_y,
            c_h_pred=ch_p,
            c_e_pred=ce_p,
            c_h_syn=aux_syn["c_h"].float(),
            c_e_syn=aux_syn["c_e"].float(),
            pred_syn_01=aux_syn["rgb_01"].float(),
            ch_gt=ch_gt,
            ce_gt=ce_gt,
            pred_01=fake_01,
            x_raw_01=aux_x["x_raw_01"].float(),
            target_clean_01=y_clean_01,
            m_tissue_pred=aux_x["m_tissue"].float(),
            m_glass_ext=aux_x["m_glass"].float(),
            pair_iou=pair_iou.float(),
            m_tissue_tgt=m_hull_he.float(),
        )
    return loss_g, g_dict, real_5ch.detach(), fake_5ch.detach()


def run_slot_a_training(cfg: SlotATrainConfig) -> Dict[str, Any]:
    """Run full fault-tolerant Slot A training + periodic `VAL` 7-gate evaluation + Post-hoc EMA."""
    family = _canonical_method_family(cfg.method_name)
    mag = cfg.magnification.strip().upper()
    if mag not in ("4X", "10X"):
        raise ValueError(f"magnification must be '4X' or '10X', got {mag!r}")

    dev, amp_enabled, amp_dtype, use_fp16_scaler = _resolve_device_and_precision(cfg)
    cfg = _autoscale_batch_and_memory(cfg, dev, family)
    _seed_everything(cfg.seed)

    local_work = Path(cfg.local_work_dir)
    local_work.mkdir(parents=True, exist_ok=True)
    shared_run = (
        Path(cfg.shared_run_dir)
        if cfg.shared_run_dir
        else Path(
            os.environ.get("CTUP_SHARED_RUN_DIR")
            or os.environ.get("CTUP_RUN_DRIVE_DIR")
            or str(local_work / "drive_run")
        )
    )
    shared_run.mkdir(parents=True, exist_ok=True)
    log_md = Path(cfg.log_md_path) if cfg.log_md_path else (shared_run / "LOG.md")

    manifest_sha = ""
    if Path(cfg.manifest_path).is_file():
        manifest_sha = load_patient_split_manifest(cfg.manifest_path, allowed_root=None).manifest_sha256

    cfg_dict = asdict(cfg)
    cfg_fingerprint = compute_config_fingerprint(
        {
            "method_family": family,
            "magnification": mag,
            "base_ch": cfg.base_ch,
            "patch_size": cfg.patch_size,
        },
        manifest_sha256=manifest_sha,
    )

    checkpointer = AtomicRunCheckpointer(
        job_id=cfg.job_id,
        local_work_dir=local_work,
        shared_run_dir=shared_run,
    )
    checkpointer.publish_json_artifact(
        "config.json",
        {
            "config": cfg_dict,
            "config_fingerprint": cfg_fingerprint,
            "manifest_sha256": manifest_sha,
            "device": str(dev),
            "amp_enabled": amp_enabled,
            "amp_dtype": str(amp_dtype),
        },
    )

    budget_guard = TimeBudgetGuard(
        total_budget_s=cfg.total_budget_s,
        min_eval_reserve_s=cfg.min_eval_reserve_s,
    )

    data_cfg = SlotADataConfig(
        data_roots=tuple(Path(p) for p in cfg.data_roots),
        manifest_path=Path(cfg.manifest_path),
        magnification=mag,
        patch_size=cfg.patch_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        unpaired_ratio=cfg.unpaired_ratio,
        seed=cfg.seed,
    )
    train_bundle = build_slot_a_dataloaders(data_cfg, split="train", coordinator_test_unlock=False)

    model = build_slot_a_model(
        method_name=family,
        mag=mag,
        base_ch=cfg.base_ch,
        use_checkpoint=cfg.use_checkpoint,
    ).to(dev)
    eff_ema_decay = 0.997 if (family == "free_od_cut" and cfg.ema_max_decay >= 0.999) else cfg.ema_max_decay
    ema_manager = PostHocEMAManager(model, max_decay=eff_ema_decay)

    teacher = FrozenOpenPathologyTeacher(
        backend=cfg.teacher_backend,
        allow_download=cfg.allow_download,
        device=dev,
    )
    loss_suite = SlotALossSuite(teacher=teacher, mag=mag).to(dev)
    coupler = UnbalancedSinkhornCoupler(eps=0.04, tau_ot=0.30, queue_size=128) if family == "uot_cfm" else None

    target_stego_qs: Optional[TargetEncoderAndStegoQS] = None
    nce_heads: Optional[FreeODPatchNCEHeads] = None
    net_d: Optional[MultiScaleSpectralPatchD] = None
    opt_d: Optional[torch.optim.Optimizer] = None

    if family == "stego_dcl":
        target_stego_qs = TargetEncoderAndStegoQS(mag=mag, base_ch=cfg.base_ch).to(dev)
        net_d = MultiScaleSpectralPatchD(in_channels=3, base_ch=cfg.base_ch).to(dev)
        g_params = list(model.parameters()) + list(target_stego_qs.parameters())
        opt_g = torch.optim.AdamW(g_params, lr=cfg.lr_g, betas=(0.0, 0.99), weight_decay=1e-4)
        opt_d = torch.optim.AdamW(net_d.parameters(), lr=cfg.lr_d, betas=(0.0, 0.99), weight_decay=1e-4)
    elif family == "free_od_cut":
        assert isinstance(model, UnshackledFreeODCUT)
        nce_heads = FreeODPatchNCEHeads(feature_dims=model.feature_dims, proj_dim=128).to(dev)
        # 5-ch Concentration-Aware 3-Scale SpectralNorm + PixelLN PatchGAN ([RGB_m11, C_H, C_E], PIVOT_PLAN.md §3.3.3)
        net_d = MultiScaleSpectralPatchD(
            in_channels=5,
            base_ch=cfg.base_ch,
            num_scales=3,
            use_pixel_ln=True,
        ).to(dev)
        g_params = list(model.parameters()) + list(nce_heads.parameters())
        opt_g = torch.optim.AdamW(g_params, lr=cfg.lr_g, betas=(0.5, 0.999), weight_decay=1e-4)
        opt_d = torch.optim.AdamW(net_d.parameters(), lr=cfg.lr_d, betas=(0.5, 0.999), weight_decay=1e-4)
        if cfg.early_vision_steps == (100,):
            cfg.early_vision_steps = (100, 200, 300, 400)
    else:
        g_params = list(model.parameters())
        opt_g = torch.optim.AdamW(g_params, lr=cfg.lr_g, betas=(0.9, 0.995), weight_decay=cfg.weight_decay)

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    # Resume state if available and verified (CASE-020, CASE-032, #178)
    global_step = 0
    current_epoch = 1
    dataset_cursor = 0
    best_j_rank = float("inf")
    best_veto_pass = False
    best_target_count = -1
    evals_since_improvement = 0
    consecutive_bad_aniso = 0
    metrics_history: List[Dict[str, Any]] = []

    if cfg.resume:
        explicit_resume = os.environ.get("CTUP_RESUME_CKPT")
        resumed = checkpointer.find_and_load_resume_checkpoint(
            expected_fingerprint=cfg_fingerprint,
            explicit_path=Path(explicit_resume) if explicit_resume else None,
        )
        if resumed is not None:
            model.load_state_dict(resumed["model"])
            ema_manager.ema_model.load_state_dict(resumed["ema_model"])
            opt_g.load_state_dict(resumed["opt_g"])
            if family in ("stego_dcl", "free_od_cut") and net_d is not None and opt_d is not None:
                if target_stego_qs is not None and "target_stego_qs" in resumed:
                    target_stego_qs.load_state_dict(resumed["target_stego_qs"])
                if nce_heads is not None and "nce_heads" in resumed:
                    nce_heads.load_state_dict(resumed["nce_heads"])
                if "net_d" in resumed:
                    net_d.load_state_dict(resumed["net_d"])
                if "opt_d" in resumed:
                    opt_d.load_state_dict(resumed["opt_d"])
            global_step = int(resumed.get("global_step", 0))
            current_epoch = int(resumed.get("epoch", 1))
            dataset_cursor = int(resumed.get("dataset_cursor", 0))
            best_j_rank = float(resumed.get("best_j_rank", float("inf")))
            best_veto_pass = bool(resumed.get("best_veto_pass", False))
            metrics_history = list(resumed.get("metrics_history", []))
            _restore_rng_states(resumed.get("rng_states"))

    # 1-Step Real-Data GPU Framework Probe before committing long training budget (CASE-024)
    first_iter = iter(train_bundle["loader"])
    probe_batch = next(first_iter)
    del first_iter
    probe_report = run_framework_probe_1step(
        model=model,
        loss_suite=loss_suite,
        sample_batch=probe_batch,
        family=family,
        mag=mag,
        device=dev,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        ema_model=ema_manager.ema_model,
        coupler=coupler,
        target_stego_qs=target_stego_qs,
        nce_heads=nce_heads,
        net_d=net_d,
    )
    checkpointer.publish_json_artifact("framework_probe.json", probe_report)

    if cfg.use_torch_compile and dev.type == "cuda" and hasattr(torch, "compile"):
        compiled_model: Any = torch.compile(model, mode="default")
    else:
        compiled_model = model

    stop_requested = {"flag": False, "signal": 0}
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_preempt_signal(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        stop_requested["signal"] = signum

    signal.signal(signal.SIGTERM, _on_preempt_signal)
    signal.signal(signal.SIGINT, _on_preempt_signal)

    def _save_state(is_best: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "format_version": "slot_a_ckpt_v1",
            "job_id": cfg.job_id,
            "method_family": family,
            "magnification": mag,
            "config_fingerprint": cfg_fingerprint,
            "global_step": global_step,
            "epoch": current_epoch,
            "dataset_cursor": dataset_cursor,
            "best_j_rank": best_j_rank,
            "best_veto_pass": best_veto_pass,
            "model": model.state_dict(),
            "ema_model": ema_manager.ema_model.state_dict(),
            "opt_g": opt_g.state_dict(),
            "metrics_history": metrics_history[-100:],
            "rng_states": _capture_rng_states(),
        }
        if family == "stego_dcl" and target_stego_qs is not None and net_d is not None and opt_d is not None:
            payload["target_stego_qs"] = target_stego_qs.state_dict()
            payload["net_d"] = net_d.state_dict()
            payload["opt_d"] = opt_d.state_dict()
        elif family == "free_od_cut" and nce_heads is not None and net_d is not None and opt_d is not None:
            payload["nce_heads"] = nce_heads.state_dict()
            payload["net_d"] = net_d.state_dict()
            payload["opt_d"] = opt_d.state_dict()
        return checkpointer.save_checkpoint(payload, step=global_step, epoch=current_epoch, is_best=is_best)

    def _run_val_milestone(tag_step: int, is_posthoc: bool = False) -> Dict[str, Any]:
        nonlocal best_j_rank, best_veto_pass, best_target_count, evals_since_improvement, consecutive_bad_aniso
        # Always persist verified last_checkpoint.pth BEFORE VAL starts so any wall-timeout preserves all trained steps!
        if not is_posthoc and tag_step > 0:
            _save_state(is_best=False)
        val_dir = local_work / "val_artifacts"
        local_preds_dir = local_work / "val_preds" / f"step_{int(tag_step):06d}"
        val_rep = evaluate_slot_a_val(
            model=ema_manager.ema_model,
            data_roots=[Path(p) for p in cfg.data_roots],
            mag=mag,
            step=tag_step,
            out_dir=val_dir,
            log_md_path=log_md,
            manifest_path=Path(cfg.manifest_path),
            max_val_slides=cfg.max_val_slides,
            tile_size=cfg.val_tile_size,
            allow_download=cfg.allow_download,
            device=dev,
            save_preds_dir=local_preds_dir,
        )
        val_rep["job_id"] = cfg.job_id
        val_rep["method_family"] = family
        val_rep["is_posthoc_ema"] = is_posthoc

        gates = val_rep.get("clinical_gates", {})
        veto_ok = bool(gates.get("all_hard_veto_pass", False))
        target_cnt = int(gates.get("num_target_passed", 0))
        j_rank = float(gates.get("j_rank_score", float("inf")))
        j_raw = float(gates.get("j_rank_raw", j_rank))
        aniso = float(val_rep.get("metrics", {}).get("spectral_anisotropy_ratio", 1.0))

        # Rank strictly by #181 Target gate count first (#242), then hard veto, then raw J_rank
        cur_tuple = (target_cnt, int(veto_ok), -j_raw)
        best_tuple = (best_target_count, int(best_veto_pass), -best_j_rank)
        improved = cur_tuple > best_tuple

        if improved:
            best_target_count = target_cnt
            best_veto_pass = veto_ok
            best_j_rank = j_raw
            evals_since_improvement = 0
        else:
            evals_since_improvement += 1

        # Always publish Full-FOV VAL PNG predictions at best milestones, final Post-hoc EMA, or standard judge checkpoints (#241/#242/#260)
        if (
            improved
            or is_posthoc
            or int(tag_step) in (10, 40, 100, 200, 300, 400)
            or (int(tag_step) % 400 == 0)
            or (int(tag_step) % 500 == 0)
        ) and local_preds_dir.is_dir():
            for pf in sorted(local_preds_dir.iterdir()):
                if pf.is_file():
                    checkpointer.publish_file_artifact(pf, f"val_preds/step_{int(tag_step):06d}/{pf.name}")

        if aniso > 6.0 or not math.isfinite(j_rank):
            consecutive_bad_aniso += 1
        else:
            consecutive_bad_aniso = 0

        metrics_history.append(
            {
                "step": tag_step,
                "epoch": current_epoch,
                "is_posthoc_ema": is_posthoc,
                "all_hard_veto_pass": veto_ok,
                "all_target_acceptance_pass": bool(gates.get("all_target_acceptance_pass", False)),
                "j_rank_score": j_rank,
                "failed_veto_gates": gates.get("failed_veto_gates", []),
                "metrics": val_rep.get("metrics", {}),
            }
        )
        checkpointer.publish_json_artifact("metrics_history.json", {"history": metrics_history})

        panel_p = val_rep.get("panel_path")
        if panel_p and Path(panel_p).is_file():
            checkpointer.publish_file_artifact(Path(panel_p), f"panels/{Path(panel_p).name}")
        json_p = val_rep.get("json_path")
        if json_p and Path(json_p).is_file():
            checkpointer.publish_file_artifact(Path(json_p), f"val_reports/{Path(json_p).name}")
        if log_md.is_file() and log_md.parent != shared_run:
            checkpointer.publish_file_artifact(log_md, "LOG.md")

        _save_state(is_best=improved)
        return val_rep

    stop_reason = "reached_max_steps"
    ema_snapshot_paths: List[Path] = []
    batch_stream = _infinite_batch_iterator(train_bundle, start_epoch=current_epoch, start_cursor=dataset_cursor)

    try:
        while global_step < cfg.max_steps:
            if stop_requested["flag"]:
                stop_reason = f"preempt_signal_{stop_requested['signal']}"
                _save_state(is_best=False)
                break

            if budget_guard.should_stop_training():
                stop_reason = "train_time_budget_reserved_for_eval"
                break

            lr_mult = _cosine_lr_multiplier(global_step, cfg.warmup_steps, cfg.max_steps)
            for pg in opt_g.param_groups:
                pg["lr"] = cfg.lr_g * lr_mult
            if opt_d is not None:
                for pg in opt_d.param_groups:
                    pg["lr"] = cfg.lr_d * lr_mult

            opt_g.zero_grad(set_to_none=True)
            has_scaled_g = False
            step_losses: Dict[str, float] = {}
            cached_fake_for_d: List[Tuple[torch.Tensor, torch.Tensor]] = []

            for _micro in range(cfg.grad_accum_steps):
                ep, cur, batch = next(batch_stream)
                current_epoch, dataset_cursor = ep, cur + 1

                x_m11 = batch["unstained"].to(dev, dtype=torch.float32, non_blocking=True)
                y_m11 = batch["he"].to(dev, dtype=torch.float32, non_blocking=True)
                if dev.type == "cuda":
                    with torch.no_grad():
                        m_glass, m_tissue = compute_adaptive_tissue_glass_masks((x_m11 * 0.5 + 0.5).clamp(0.0, 1.0))
                        m_glass = m_glass.float()
                        m_tissue = m_tissue.float()
                else:
                    m_glass = batch["m_glass"].to(dev, dtype=torch.float32, non_blocking=True)
                    m_tissue = batch["m_tissue"].to(dev, dtype=torch.float32, non_blocking=True)
                pair_iou = torch.as_tensor(batch["pair_iou"], device=dev, dtype=torch.float32)

                if family == "uot_cfm":
                    if coupler is not None:
                        # [VÁ A2-4] Cool UOT Sinkhorn temperature eps_OT: 0.04 -> 0.025 after Step 400 (ROUND2_PLAN.md §2.1.4)
                        coupler.eps = 0.025 if global_step >= 400 else 0.04
                    loss_micro, ldict = _forward_uot_cfm_microbatch(
                        model=compiled_model,
                        ema_model=ema_manager.ema_model,  # type: ignore[arg-type]
                        loss_suite=loss_suite,
                        coupler=coupler,
                        x_m11=x_m11,
                        y_m11=y_m11,
                        m_glass=m_glass,
                        m_tissue=m_tissue,
                        pair_iou=pair_iou,
                        pat_x=batch.get("patient_hash_unstained", ["p"] * x_m11.shape[0]),
                        pat_y=batch.get("patient_hash_he", ["p"] * x_m11.shape[0]),
                        mag=mag,
                        device=dev,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                        enable_shortcut=(global_step >= cfg.warmup_steps // 2),
                    )
                elif family == "free_od_cut":
                    assert isinstance(model, UnshackledFreeODCUT)
                    assert nce_heads is not None and net_d is not None
                    loss_micro, ldict, real_5ch_det, fake_5ch_det = _forward_free_od_cut_g_microbatch(
                        model=model,
                        nce_heads=nce_heads,
                        net_d=net_d,
                        loss_suite=loss_suite,
                        x_m11=x_m11,
                        y_m11=y_m11,
                        m_glass=m_glass,
                        m_tissue=m_tissue,
                        pair_iou=pair_iou,
                        device=dev,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                    )
                    cached_fake_for_d.append((real_5ch_det, fake_5ch_det))
                else:
                    assert isinstance(model, StegoDCLBeerLambert)
                    assert target_stego_qs is not None and net_d is not None
                    loss_micro, ldict, fake_det = _forward_stego_dcl_g_microbatch(
                        model=model,
                        target_stego_qs=target_stego_qs,
                        net_d=net_d,
                        loss_suite=loss_suite,
                        x_m11=x_m11,
                        y_m11=y_m11,
                        m_glass=m_glass,
                        m_tissue=m_tissue,
                        pair_iou=pair_iou,
                        step=global_step,
                        device=dev,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                    )
                    cached_fake_for_d.append((y_m11.detach(), fake_det))

                scaled_loss = loss_micro / float(cfg.grad_accum_steps)
                if not bool(torch.isfinite(scaled_loss).all().item()):
                    continue

                if use_fp16_scaler:
                    scaler.scale(scaled_loss).backward()
                    has_scaled_g = True
                else:
                    scaled_loss.backward()
                    has_scaled_g = True

                for k, v in ldict.items():
                    step_losses[k] = step_losses.get(k, 0.0) + float(v) / float(cfg.grad_accum_steps)

            # Guarded optimizer step (CASE-034)
            if has_scaled_g:
                if use_fp16_scaler:
                    scaler.unscale_(opt_g)
                    nn.utils.clip_grad_norm_(g_params, max_norm=cfg.grad_clip_norm)
                    scaler.step(opt_g)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(g_params, max_norm=cfg.grad_clip_norm)
                    opt_g.step()

            # Optional Discriminator update for Stego-DCL / Free-OD-CUT (strictly FP32 + Lazy R1 + LeCam-EMA)
            if family in ("stego_dcl", "free_od_cut") and net_d is not None and opt_d is not None and cached_fake_for_d:
                opt_d.zero_grad(set_to_none=True)
                has_d_grad = False
                for real_t, fake_t in cached_fake_for_d:
                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        if family == "free_od_cut":
                            d_loss, d_dict = loss_suite.compute_free_od_cut_d_step_loss(
                                net_d=net_d,
                                real_5ch=real_t.float(),
                                fake_5ch=fake_t.float(),
                                step=global_step,
                                r1_every=16,
                                r1_gamma=0.5,
                                lecam_weight=0.30,
                            )
                        else:
                            d_loss, d_dict = loss_suite.compute_stego_dcl_d_step_loss(
                                net_d=net_d,
                                real_he_m11=real_t.float(),
                                fake_he_m11=fake_t.float(),
                                step=global_step,
                                r1_every=16,
                            )
                        d_scaled = d_loss / float(len(cached_fake_for_d))
                    if bool(torch.isfinite(d_scaled).all().item()):
                        d_scaled.backward()
                        has_d_grad = True
                        for k, v in d_dict.items():
                            step_losses[k] = step_losses.get(k, 0.0) + float(v) / float(len(cached_fake_for_d))
                if has_d_grad:
                    nn.utils.clip_grad_norm_(net_d.parameters(), max_norm=cfg.grad_clip_norm)
                    opt_d.step()

            global_step += 1
            ema_manager.update(model, step=global_step)

            if global_step == 1 or global_step % 10 == 0:
                vram_gib = (
                    round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3), 2)
                    if dev.type == "cuda"
                    else 0.0
                )
                l_main = round(step_losses.get("loss_total", step_losses.get("loss_g_total", 0.0)), 4)
                print(
                    f"[slot_a] step={global_step}/{cfg.max_steps} ep={current_epoch} "
                    f"loss={l_main} vram_peak_gib={vram_gib} elapsed_s={round(budget_guard.elapsed_s(), 1)}",
                    flush=True,
                )

            if cfg.ema_snapshot_every > 0 and (global_step % cfg.ema_snapshot_every == 0):
                snap_dir = local_work / "ema_snapshots"
                snap_p = ema_manager.save_lightweight_snapshot(snap_dir, step=global_step, max_keep=8)
                ema_snapshot_paths.append(snap_p)
                ema_snapshot_paths = [p for p in ema_snapshot_paths if p.is_file()][-8:]
                checkpointer.publish_ema_snapshot(snap_p, max_keep=8)

            should_eval = (
                (global_step in cfg.early_vision_steps)
                or (cfg.eval_every > 0 and global_step % cfg.eval_every == 0)
            )
            if should_eval:
                _run_val_milestone(global_step, is_posthoc=False)
                if consecutive_bad_aniso >= 2 and global_step >= max(500, cfg.warmup_steps):
                    stop_reason = "emergency_stop_anisotropy_or_nonfinite"
                    break
                if (
                    global_step >= cfg.early_stop_min_steps
                    and evals_since_improvement >= cfg.early_stop_patience_evals
                ):
                    stop_reason = f"early_stop_patience_{cfg.early_stop_patience_evals}"
                    break
            elif cfg.ckpt_every > 0 and (global_step % cfg.ckpt_every == 0):
                _save_state(is_best=False)

        # Ensure at least one final VAL evaluation + panel exists if training did not preempt (CASE-023)
        if not stop_requested["flag"]:
            already_evaluated_at_end = bool(
                metrics_history and int(metrics_history[-1]["step"]) == global_step
            )
            if not already_evaluated_at_end:
                _run_val_milestone(global_step, is_posthoc=False)

            # Karras Post-hoc EMA sweep if >= 2 snapshots exist and remaining time allows
            valid_snaps = [p for p in ema_snapshot_paths if p.is_file()]
            if len(valid_snaps) >= 2 and (cfg.total_budget_s <= 0 or budget_guard.remaining_total_s() > 90.0):
                backup_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_manager.ema_model.state_dict().items()}
                best_before_ph = (best_veto_pass, best_j_rank)
                ph_sd = ema_manager.synthesize_posthoc_ema(valid_snaps, gamma_target=16.0)
                ema_manager.ema_model.load_state_dict(ph_sd, strict=True)
                _run_val_milestone(global_step, is_posthoc=True)
                if (best_veto_pass, -best_j_rank) <= (best_before_ph[0], -best_before_ph[1]):
                    ema_manager.ema_model.load_state_dict(backup_ema_sd, strict=True)

            summary = {
                "job_id": cfg.job_id,
                "method_family": family,
                "magnification": mag,
                "final_step": global_step,
                "final_epoch": current_epoch,
                "stop_reason": stop_reason,
                "best_veto_pass": best_veto_pass,
                "best_j_rank": best_j_rank,
                "validation_evaluations": len(metrics_history),
                "shared_run_dir": str(shared_run),
            }
            checkpointer.mark_completed(summary)
            return summary

        return {
            "job_id": cfg.job_id,
            "method_family": family,
            "magnification": mag,
            "final_step": global_step,
            "final_epoch": current_epoch,
            "stop_reason": stop_reason,
            "best_veto_pass": best_veto_pass,
            "best_j_rank": best_j_rank,
            "validation_evaluations": len(metrics_history),
            "shared_run_dir": str(shared_run),
        }
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CTU_P Slot A training & periodic 7-gate VAL runner.")
    p.add_argument("--job-id", default=os.environ.get("CTUP_JOB_ID", "slot_a_m1_10x"))
    p.add_argument("--method", default="uot_cfm", help="'uot_cfm' or 'stego_dcl'")
    p.add_argument("--mag", default="10X", choices=["4X", "10X"])
    p.add_argument(
        "--data-roots",
        nargs="+",
        default=None,
        help="Clinical data root(s); defaults to $CTUP_DATA_DIR/<MAG>",
    )
    p.add_argument(
        "--manifest",
        default=os.environ.get("CTUP_MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)),
    )
    p.add_argument("--local-work-dir", default=os.environ.get("CTUP_JOB_DIR", "/content/ctup_work/slot_a"))
    p.add_argument("--shared-run-dir", default=os.environ.get("CTUP_SHARED_RUN_DIR", ""))
    p.add_argument("--log-md", default="")
    p.add_argument("--patch-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--no-autoscale", action="store_true")
    p.add_argument("--base-ch", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=25000)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--lr-g", type=float, default=1.5e-4)
    p.add_argument("--lr-d", type=float, default=1.8e-4)
    p.add_argument("--amp-dtype", default=os.environ.get("VS_BENCH_AMP_DTYPE", "auto"))
    p.add_argument("--use-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--eval-every", type=int, default=1500)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--ema-snapshot-every", type=int, default=2000)
    p.add_argument("--total-budget-s", type=float, default=0.0)
    p.add_argument("--max-val-slides", type=int, default=12)
    p.add_argument("--val-tile-size", type=int, default=1024)
    p.add_argument("--teacher-backend", default="auto")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Run <=8 min E2E smoke test with VAL & atomic ckpt")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    base_data = os.environ.get("CTUP_DATA_DIR", "/content/local_clinical_data")
    roots = tuple(args.data_roots) if args.data_roots else (f"{base_data}/{args.mag}",)

    allow_dl = bool(args.allow_download or Path("/content").is_dir())
    family_cli = _canonical_method_family(args.method)
    teacher_be = args.teacher_backend
    if teacher_be == "auto":
        if family_cli == "free_od_cut" and args.mag.strip().upper() == "4X":
            # PIVOT_PLAN.md §3.3.4: native-resolution Lunit bt_rn50_ep200 (layer2, layer3) on 4X (+ CTransPath on 10X)
            teacher_be = "lunit_bt_rn50"
        else:
            teacher_be = "ctranspath" if allow_dl else "lunit_bt_rn50"
    eff_lr_g = 2.0e-4 if (family_cli == "free_od_cut" and abs(args.lr_g - 1.5e-4) < 1e-9) else args.lr_g
    eff_lr_d = 1.5e-4 if (family_cli == "free_od_cut" and abs(args.lr_d - 1.8e-4) < 1e-9) else args.lr_d
    cfg = SlotATrainConfig(
        job_id=args.job_id,
        method_name=args.method,
        magnification=args.mag,
        data_roots=roots,
        manifest_path=args.manifest,
        local_work_dir=args.local_work_dir,
        shared_run_dir=args.shared_run_dir,
        log_md_path=args.log_md,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        auto_scale_hardware=not args.no_autoscale,
        base_ch=args.base_ch,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        lr_g=eff_lr_g,
        lr_d=eff_lr_d,
        amp_dtype=args.amp_dtype,
        use_checkpoint=args.use_checkpoint,
        use_torch_compile=args.compile,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        ema_snapshot_every=args.ema_snapshot_every,
        total_budget_s=args.total_budget_s,
        max_val_slides=args.max_val_slides,
        val_tile_size=args.val_tile_size,
        teacher_backend=teacher_be,
        allow_download=allow_dl,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=not args.no_resume,
    )

    if args.smoke_test:
        if family_cli == "free_od_cut":
            cfg.max_steps = min(cfg.max_steps, 40)
            cfg.warmup_steps = min(cfg.warmup_steps, 10)
            cfg.eval_every = cfg.max_steps
            cfg.early_vision_steps = ()
            cfg.ckpt_every = 20
            cfg.ema_snapshot_every = 20
            cfg.max_val_slides = max(cfg.max_val_slides, 19)
            cfg.num_workers = 0
            if cfg.total_budget_s <= 0:
                cfg.total_budget_s = 600.0
            cfg.min_eval_reserve_s = 120.0
        else:
            cfg.max_steps = min(cfg.max_steps, 60)
            cfg.warmup_steps = min(cfg.warmup_steps, 10)
            cfg.eval_every = 30
            cfg.early_vision_steps = (10,)
            cfg.ckpt_every = 20
            cfg.ema_snapshot_every = 20
            cfg.max_val_slides = min(cfg.max_val_slides, 4)
            cfg.num_workers = 0
            if cfg.total_budget_s <= 0:
                cfg.total_budget_s = 480.0
            cfg.min_eval_reserve_s = 90.0

    t0 = time.time()
    summary = run_slot_a_training(cfg)
    summary["wall_elapsed_s"] = round(time.time() - t0, 2)
    print("SLOT_A_RUN_SUMMARY:" + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
