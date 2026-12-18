"""Unified Slot B (`@trainer-2`) Virtual Staining Training, Smoke-Test & Periodic VAL Harness.

Integrates:
- `ema_ckpt.py`: Hardware-aware AMP `bf16` + `FP32` critical guard (`CASE-024/034/035`),
  Karras Post-hoc EMA (`sigma_rel` synthesis) + live `FP32` EMA, 3-slot atomic Drive
  checkpointing into `shared_runs/<job_id>/` & fingerprinted resume (`CASE-020/030/032`),
  and wall-clock validation budget reservation (`CASE-023`).
- `common_physics.py`: CTUMP `4X` & `10X` Beer-Lambert stain physics (`FP32`) & anti-zebra losses.
- `data_eval.py`: `vs_bench` train loaders (`0%` `test` access!) & `CTU_P-EVAL v1.0` 7-gate (`G1-G7`)
  validation + `1:1` native-pixel panel export.
- `models_losses.py`: `SLOT_B_METHOD_REGISTRY` (`SynthPair-Sim2Real-Turbo` — `M2` in `METHOD_SELECTION.md` v1.0
  for Slot B `ultra_b` A100-40GB; aliases `m2_synth_sim2real_turbo` / `m3_synth_sim2real_turbo`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .common_physics import (
    detached_pair_iou_gate,
    flat_field_white_balance_01,
    project_he_to_ctump_concentrations_fp32,
)
from .ema_ckpt import (
    PostHocEMA,
    PrecisionRuntime,
    SlotBCheckpointManager,
    WallClockBudgetGuard,
    atomic_copy_verified,
    atomic_write_json,
)


@dataclass
class SlotBTrainRunConfig:
    """Complete serializable training run configuration for Slot B (`@trainer-2`)."""

    slot: str = "slot_b"
    job_id: str = "slot_b_run"
    method_id: str = "m2_synth_sim2real_turbo"
    arch_variant: str = "severed_skip_v1"
    magnification: str = "10X"
    patch_size: int = 512
    batch_size: int = 4
    grad_accum_steps: int = 2
    num_workers: int = 0
    max_steps: int = 12000
    phase0_steps: int = 400
    phase1_steps: int = 6000
    eval_every_steps: int = 500
    ckpt_every_steps: int = 500
    early_visual_steps: Tuple[int, ...] = (100, 500, 1000)
    lr_g: float = 1.5e-4
    lr_g_phase2_encoder: float = 8.0e-5
    lr_g_phase2_decoder: float = 0.0  # 0.0 = frozen ADDA lock (#185/#186)
    lr_d: float = 1.5e-4
    weight_decay: float = 1.0e-2
    warmup_steps: int = 150
    max_grad_norm: float = 1.0
    dora_rank: int = 16
    cone_warmup_steps: int = 150
    num_inference_steps: int = 8
    lr_calibrator: float = 2.0e-4
    lr_dora: float = 2.0e-5
    dvst_repo_dir: str = "/content/ctup_dvst_repo/D-VST"
    pretrained_dir: str = "/content/ctup_dvst_weights"
    drive_weights_cache: str = "/content/drive/MyDrive/CTU_P_Runs_202612/shared_weights/dvst_pretrained"
    base_channels: int = 48
    use_sd_turbo_pretrained: bool = False
    sd_turbo_repo: str = "stabilityai/sd-turbo"
    replay_ratio: float = 0.45
    num_ode_steps: int = 4
    ema_sigma_rel: float = 0.075
    precision: str = "auto"
    time_limit_sec: float = 0.0
    early_stop_patience_evals: int = 5
    max_val_unpaired: int = 24
    max_val_paired: int = 12
    allow_download: bool = False
    manifest_sha256: str = ""
    seed: int = 2026
    smoke: bool = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _infinite_loader(loader: DataLoader, dataset: Any, start_epoch: int = 1) -> Iterator[Tuple[int, Dict[str, Any]]]:
    epoch = max(1, int(start_epoch))
    while True:
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        for batch in loader:
            yield epoch, batch
        epoch += 1


def _cosine_warmup_lr_scale(step: int, warmup_steps: int, max_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps and warmup_steps > 0:
        return max(0.05, float(step + 1) / float(warmup_steps))
    denom = max(1, max_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _sync_val_preds_to_drive(local_preds_dir: Optional[str], drive_run_dir: Path, work_dir: Path, step: int) -> None:
    """Atomically copy full-FOV `VAL` PNG predictions to `shared_runs/<job>/val_preds/step_<N>/` for `@judge` (`#242`)."""
    if not local_preds_dir or drive_run_dir == work_dir:
        return
    src_root = Path(local_preds_dir)
    if not src_root.is_dir():
        return
    dst_root = drive_run_dir / "val_preds" / f"step_{int(step):06d}"
    for fpath in sorted(src_root.rglob("*")):
        if fpath.is_file():
            rel = fpath.relative_to(src_root)
            atomic_copy_verified(fpath, dst_root / rel, metadata={"step": int(step)})


def _build_phase_optimizer_g(
    generator: nn.Module,
    cfg: SlotBTrainRunConfig,
    phase: int,
) -> torch.optim.Optimizer:
    """Construct AdamW optimizer with Phase-2 differential LR / frozen decoder (`#185/#186`)."""
    if hasattr(generator, "set_sim2real_phase"):
        generator.set_sim2real_phase(phase)

    if phase <= 1 or cfg.method_id not in ("m3_synth_sim2real_turbo", "m2_synth_sim2real_turbo", "synth_sim2real_turbo"):
        backbone_params: List[nn.Parameter] = []
        head_params: List[nn.Parameter] = []
        for name, p in generator.named_parameters():
            if not p.requires_grad:
                continue
            is_fast_head = any(
                tok in name.lower()
                for tok in (
                    "dec_refine",
                    "bl_head",
                    "gland_to_latent",
                    "mid_skip_1_4",
                    "mid_skip_scale",
                    "prior_mix",
                    "input_norm",
                    "unet_res_scale",
                )
            )
            if is_fast_head:
                head_params.append(p)
            else:
                backbone_params.append(p)
        p1_groups: List[Dict[str, Any]] = []
        if backbone_params:
            p1_groups.append({"params": backbone_params, "lr": cfg.lr_g, "base_lr": cfg.lr_g})
        if head_params:
            head_lr = cfg.lr_g * (3.0 if cfg.use_sd_turbo_pretrained else 1.5)
            p1_groups.append({"params": head_params, "lr": head_lr, "base_lr": head_lr})
        if not p1_groups:
            trainable = [p for p in generator.parameters() if p.requires_grad]
            p1_groups.append({"params": trainable, "lr": cfg.lr_g, "base_lr": cfg.lr_g})
        return torch.optim.AdamW(p1_groups, betas=(0.9, 0.99), weight_decay=cfg.weight_decay)

    enc_params: List[nn.Parameter] = []
    dec_params: List[nn.Parameter] = []
    for name, p in generator.named_parameters():
        is_dec = any(tok in name.lower() for tok in ("decoder", "dec_refine", "beer_lambert", "bl_head", "up_blocks", "out_head"))
        if is_dec:
            if cfg.lr_g_phase2_decoder <= 0.0:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                dec_params.append(p)
        elif p.requires_grad:
            enc_params.append(p)

    groups: List[Dict[str, Any]] = []
    if enc_params:
        groups.append({"params": enc_params, "lr": cfg.lr_g_phase2_encoder, "base_lr": cfg.lr_g_phase2_encoder})
    if dec_params and cfg.lr_g_phase2_decoder > 0.0:
        groups.append({"params": dec_params, "lr": cfg.lr_g_phase2_decoder, "base_lr": cfg.lr_g_phase2_decoder})
    if not groups:
        # Safety fallback if parameter naming differs
        trainable = [p for p in generator.parameters() if p.requires_grad]
        groups.append({"params": trainable, "lr": cfg.lr_g_phase2_encoder, "base_lr": cfg.lr_g_phase2_encoder})
    return torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=cfg.weight_decay)


def _fallback_execute_microstep(
    *,
    method_id: str,
    phase: int,
    generator: nn.Module,
    discriminator: Optional[nn.Module],
    loss_suite: nn.Module,
    degrad_module: Optional[nn.Module],
    precision: PrecisionRuntime,
    magnification: str,
    x_real_m11: torch.Tensor,
    y_real_m11: torch.Tensor,
    x_serial_m11: torch.Tensor,
    y_serial_m11: torch.Tensor,
    pair_iou: torch.Tensor,
    replay_ratio: float,
) -> Dict[str, Optional[torch.Tensor]]:
    """Training microstep adapter for Slot B `SynthPair-Sim2Real-Turbo` (`M2` in `METHOD_SELECTION.md` v1.0)."""
    y_real_01 = (y_real_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    y_serial_01 = (y_serial_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    ch_gt, ce_gt, _, m_tissue_gt = project_he_to_ctump_concentrations_fp32(y_real_01, magnification=magnification)

    # Synthesize 0.0-px aligned anti-steganographic (tho_hyb_m11, y_canon_01) pair
    with torch.no_grad():
        if degrad_module is not None:
            deg_res = degrad_module(y_real_01)
            if isinstance(deg_res, dict):
                x_hyb_m11 = deg_res["tho_hyb_m11"]
                y_canon_01 = deg_res.get("he_canon_01", y_real_01)
            elif isinstance(deg_res, (tuple, list)):
                x_hyb_m11 = deg_res[0]
                y_canon_01 = deg_res[1] if len(deg_res) > 1 else y_real_01
            else:
                x_hyb_m11 = deg_res if float(deg_res.min().item()) < -0.05 else (deg_res * 2.0 - 1.0)
                y_canon_01 = y_real_01
        else:
            lum = 0.299 * y_real_01[:, 0:1] + 0.587 * y_real_01[:, 1:2] + 0.114 * y_real_01[:, 2:3]
            x_hyb_m11 = lum.repeat(1, 3, 1, 1) * 2.0 - 1.0
            y_canon_01 = y_real_01

    if phase == 1:
        with precision.autocast_backbone():
            pred_p1 = generator(x_hyb_m11, deterministic=False, return_dict=True)
        pred_dict = pred_p1 if isinstance(pred_p1, dict) else {"he_m11": pred_p1, "he_01": (pred_p1.float() * 0.5 + 0.5).clamp(0.0, 1.0)}
        loss_d: Optional[torch.Tensor] = None
        if discriminator is not None and hasattr(loss_suite, "compute_discriminator_loss"):
            with precision.fp32_critical_section():
                loss_d = loss_suite.compute_discriminator_loss(
                    discriminator, pred_dict["he_01"].detach(), y_canon_01
                )
        with precision.fp32_critical_section():
            if hasattr(loss_suite, "compute_phase1_loss"):
                loss_g = loss_suite.compute_phase1_loss(
                    pred_dict, y_canon_01, ch_gt, ce_gt, m_tissue_gt, discriminator=discriminator
                )
            else:
                loss_g = torch.nn.functional.l1_loss(pred_dict["he_01"], y_canon_01)
        return {"loss_g": loss_g, "loss_d": loss_d}

    # Phase 2: Replay-Anchored Sim2Real Adaptation (40-50% 0.0-px replay + 50-60% real THÔ + serial FUOT)
    with precision.autocast_backbone():
        replay_raw = generator(x_hyb_m11, deterministic=False, return_dict=True)
        real_raw = generator(x_real_m11, deterministic=False, return_dict=True)
        serial_raw = generator(x_serial_m11, deterministic=False, return_dict=True)
    replay_dict = replay_raw if isinstance(replay_raw, dict) else {"he_m11": replay_raw, "he_01": (replay_raw.float() * 0.5 + 0.5).clamp(0.0, 1.0)}
    real_dict = real_raw if isinstance(real_raw, dict) else {"he_m11": real_raw, "he_01": (real_raw.float() * 0.5 + 0.5).clamp(0.0, 1.0)}
    serial_dict = serial_raw if isinstance(serial_raw, dict) else {"he_m11": serial_raw, "he_01": (serial_raw.float() * 0.5 + 0.5).clamp(0.0, 1.0)}

    loss_d = None
    if discriminator is not None and hasattr(loss_suite, "compute_discriminator_loss"):
        with precision.fp32_critical_section():
            loss_d = loss_suite.compute_discriminator_loss(
                discriminator, real_dict["he_01"].detach(), y_real_01
            )
    with precision.fp32_critical_section():
        if hasattr(loss_suite, "compute_phase2_loss"):
            loss_g = loss_suite.compute_phase2_loss(
                replay_dict=replay_dict,
                real_dict=real_dict,
                serial_dict=serial_dict,
                target_canon_01=y_canon_01,
                target_real_01=y_real_01,
                target_serial_01=y_serial_01,
                target_ch=ch_gt,
                target_ce=ce_gt,
                m_tissue_gt=m_tissue_gt,
                pair_iou=pair_iou,
                discriminator=discriminator,
            )
        else:
            loss_g = torch.nn.functional.l1_loss(replay_dict["he_01"], y_canon_01)
    return {"loss_g": loss_g, "loss_d": None if discriminator is None else loss_d}


def run_slot_b_training(
    cfg: SlotBTrainRunConfig,
    data_roots: Sequence[Union[str, Path]],
    manifest_path: Union[str, Path],
    local_work_dir: Union[str, Path],
    drive_run_dir: Optional[Union[str, Path]] = None,
    resume_ckpt: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Execute complete Slot B training + periodic 7-gate `VAL` evaluation + atomic checkpointing."""
    from . import data_eval, models_losses, pivot_p1

    if str(cfg.method_id).strip().lower() in pivot_p1.PIVOT_P1_ALIASES:
        return pivot_p1.run_pivot_p1_slot_b_training(
            job_id=cfg.job_id,
            magnification=cfg.magnification,
            data_roots=data_roots,
            manifest_path=manifest_path,
            local_work_dir=local_work_dir,
            drive_run_dir=drive_run_dir,
            resume_ckpt=resume_ckpt,
            patch_size=cfg.patch_size,
            batch_size=cfg.batch_size,
            grad_accum_steps=cfg.grad_accum_steps,
            num_workers=cfg.num_workers,
            max_steps=cfg.max_steps,
            cone_warmup_steps=cfg.cone_warmup_steps,
            eval_every_steps=cfg.eval_every_steps,
            ckpt_every_steps=cfg.ckpt_every_steps,
            dora_rank=cfg.dora_rank,
            num_inference_steps=cfg.num_inference_steps,
            lr_calibrator=cfg.lr_calibrator,
            lr_dora=cfg.lr_dora,
            lr_disc=cfg.lr_d,
            ema_sigma_rel=cfg.ema_sigma_rel,
            precision=cfg.precision,
            time_limit_sec=cfg.time_limit_sec,
            max_val_unpaired=cfg.max_val_unpaired,
            max_val_paired=cfg.max_val_paired,
            allow_download=cfg.allow_download,
            smoke=cfg.smoke,
            seed=cfg.seed,
            dvst_repo_dir=cfg.dvst_repo_dir,
            pretrained_dir=cfg.pretrained_dir,
            drive_weights_cache=cfg.drive_weights_cache,
            device=device,
        )

    # 1. Hard guard: strictly train on split="train" and evaluate on split="val" (0% test access!)
    import cv2

    cv2.setNumThreads(0)
    if int(cfg.num_workers) == 0:
        torch.set_num_threads(max(2, min(8, os.cpu_count() or 4)))
    data_eval.guard_no_test_split("train")
    data_eval.guard_no_test_split("val")

    seed_everything(cfg.seed)
    precision = PrecisionRuntime.auto_detect(requested=cfg.precision, device=device)
    precision_d = PrecisionRuntime.auto_detect(requested=cfg.precision, device=device)
    dev = precision.device

    work_dir = Path(local_work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    panels_local_dir = work_dir / "panels"
    panels_local_dir.mkdir(parents=True, exist_ok=True)

    # 2. Build train loaders via `data_eval.py`
    train_data_cfg = data_eval.SlotBTrainDataConfig(
        data_roots=[str(Path(r)) for r in data_roots],
        manifest_path=str(manifest_path),
        magnification=cfg.magnification,
        patch_size=cfg.patch_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )
    loaders_bundle = data_eval.build_slot_b_train_loaders(train_data_cfg)
    unpaired_loader: DataLoader = loaders_bundle["unpaired_loader"]
    misaligned_loader: Optional[DataLoader] = loaders_bundle.get("misaligned_loader")
    manifest_sha = str(loaders_bundle.get("manifest_sha256", ""))
    cfg.manifest_sha256 = manifest_sha

    # 3. Build Slot B method components via `models_losses.py`
    canonical_method_id = (
        "m3_synth_sim2real_turbo"
        if cfg.method_id in ("m2_synth_sim2real_turbo", "synth_sim2real_turbo")
        else cfg.method_id
    )
    method_cfg = models_losses.SlotBMethodConfig(
        method_id=canonical_method_id,
        magnification=cfg.magnification,
        patch_size=cfg.patch_size,
        dora_rank=cfg.dora_rank,
        sd_turbo_repo=cfg.sd_turbo_repo,
        use_sd_turbo_pretrained=cfg.use_sd_turbo_pretrained,
        base_channels=cfg.base_channels,
        phase=1,
        replay_ratio=cfg.replay_ratio,
        freeze_decoder_phase2=(cfg.lr_g_phase2_decoder <= 0.0),
        num_ode_steps=cfg.num_ode_steps,
        allow_download=cfg.allow_download,
    )
    components = models_losses.build_slot_b_method(method_cfg)
    raw_generator: nn.Module = components["generator"]
    track_trainable_only = bool(cfg.use_sd_turbo_pretrained)
    # Build Post-hoc EMA BEFORE moving generator to CUDA so CPU shadow allocates 0 bytes of GPU VRAM!
    ema = PostHocEMA(
        raw_generator,
        default_sigma_rel=cfg.ema_sigma_rel,
        max_snapshots=8,
        track_trainable_only=track_trainable_only,
    )
    generator: nn.Module = raw_generator.to(dev)
    if not track_trainable_only:
        ema.ema_model.to(dev)
    discriminator: Optional[nn.Module] = components.get("discriminator")
    if discriminator is not None:
        discriminator = discriminator.to(dev)
    loss_suite: nn.Module = components["loss_suite"].to(dev)
    degrad_module: Optional[nn.Module] = components.get("degrad_module")
    if degrad_module is not None:
        degrad_module = degrad_module.to(dev)

    # 4. Initialize atomic checkpoint manager & optimizers

    ckpt_mgr = SlotBCheckpointManager(
        local_work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        config=asdict(cfg),
    )

    # Peek saved Sim2Real phase BEFORE building opt_g so Phase-2 frozen-decoder param groups match on failover resume!
    current_phase = 1
    cand_ckpt = ckpt_mgr.find_resume_candidate(explicit_path=resume_ckpt)
    if cand_ckpt is not None:
        try:
            peek_meta = torch.load(cand_ckpt, map_location="cpu", weights_only=False)
            current_phase = int(peek_meta.get("extra_state", {}).get("current_phase", 1))
        except Exception:
            current_phase = 1

    opt_g = _build_phase_optimizer_g(generator, cfg, phase=current_phase)
    optimizers: Dict[str, torch.optim.Optimizer] = {"opt_g": opt_g}
    if discriminator is not None:
        opt_d = torch.optim.AdamW(
            discriminator.parameters(),
            lr=cfg.lr_d,
            betas=(0.0, 0.99),
            weight_decay=1e-4,
        )
        optimizers["opt_d"] = opt_d
    if degrad_module is not None and any(p.requires_grad for p in degrad_module.parameters()):
        opt_deg = torch.optim.AdamW(
            [p for p in degrad_module.parameters() if p.requires_grad],
            lr=2.0e-4,
            betas=(0.9, 0.99),
            weight_decay=1e-4,
        )
        optimizers["opt_deg"] = opt_deg

    budget_guard = WallClockBudgetGuard(total_limit_sec=cfg.time_limit_sec)
    resume_info = ckpt_mgr.resume_if_available(
        model=generator,
        ema=ema,
        optimizers=optimizers,
        explicit_path=resume_ckpt,
    )
    start_step = int(resume_info["step"])
    epoch = max(1, int(resume_info["epoch"]) or 1)
    print(
        f"[slot_b] Ready job={cfg.job_id} mag={cfg.magnification} amp={precision.mode} "
        f"device={dev} start_step={start_step}/{cfg.max_steps} phase={current_phase} "
        f"num_workers={cfg.num_workers}",
        flush=True,
    )

    # 5. Framework Probe: 1 real forward+backward check before long training (CASE-022, CASE-024)
    unpaired_iter = _infinite_loader(unpaired_loader, unpaired_loader.dataset, start_epoch=epoch)
    misaligned_iter = (
        _infinite_loader(misaligned_loader, misaligned_loader.dataset, start_epoch=epoch)
        if misaligned_loader is not None and len(misaligned_loader.dataset) > 0
        else None
    )

    # Optional Phase-0 quick calibration of anti-steganographic `PRDegradNet` for M3
    phase0_audit: Dict[str, Any] = {}
    if (
        canonical_method_id == "m3_synth_sim2real_turbo"
        and degrad_module is not None
        and start_step == 0
        and cfg.phase0_steps > 0
    ):
        degrad_module.train()
        opt_deg_active = optimizers.get("opt_deg")
        p0_steps = cfg.phase0_steps
        for _ in range(p0_steps):
            if budget_guard.should_stop_training_for_final_eval():
                break
            _, b_u = next(unpaired_iter)
            x_real_01 = (b_u["unstained"].to(dev).float() * 0.5 + 0.5).clamp(0.0, 1.0)
            y_he_01 = (b_u["he"].to(dev).float() * 0.5 + 0.5).clamp(0.0, 1.0)
            if opt_deg_active is not None:
                opt_deg_active.zero_grad(set_to_none=True)
                with precision.fp32_critical_section():
                    deg_loss = degrad_module.compute_calibration_loss(y_he_01, x_real_01)
                precision.backward(deg_loss)
                precision.optimizer_step(opt_deg_active, clip_params=list(degrad_module.parameters()), max_grad_norm=1.0)
        degrad_module.eval()
        for p in degrad_module.parameters():
            p.requires_grad_(False)
        if hasattr(degrad_module, "audit_steganography"):
            _, b_audit = next(unpaired_iter)
            phase0_audit = degrad_module.audit_steganography((b_audit["he"].to(dev).float() * 0.5 + 0.5).clamp(0.0, 1.0))

    # 6. Main Training Loop with Periodic 7-Gate VAL Evaluation & Early Stopping
    no_improve_evals = 0
    consecutive_bad_aniso = 0
    stop_reason = "reached_max_steps"
    last_val_summary: Optional[Dict[str, Any]] = None
    step = start_step

    generator.train()
    if discriminator is not None:
        discriminator.train()

    opt_g.zero_grad(set_to_none=True)

    while step < cfg.max_steps:
        if budget_guard.should_stop_training_for_final_eval():
            stop_reason = "wall_clock_eval_reserve_reached"
            break

        # Phase 1 -> Phase 2 transition for SynthPair-Sim2Real-Turbo (#185/#186/#197 mandatory Phase 2!)
        target_phase = (
            2
            if (canonical_method_id == "m3_synth_sim2real_turbo" and step >= cfg.phase1_steps)
            else 1
        )
        if target_phase != current_phase:
            current_phase = target_phase
            opt_g = _build_phase_optimizer_g(generator, cfg, phase=current_phase)
            optimizers["opt_g"] = opt_g
            opt_g.zero_grad(set_to_none=True)

        epoch, batch_unp = next(unpaired_iter)
        x_real_m11 = batch_unp["unstained"].to(dev, non_blocking=True)
        y_real_m11 = batch_unp["he"].to(dev, non_blocking=True)
        if current_phase >= 2 and misaligned_iter is not None:
            batch_mis = next(misaligned_iter)[1]
            x_serial_m11: Optional[torch.Tensor] = batch_mis["unstained"].to(dev, non_blocking=True)
            y_serial_m11: Optional[torch.Tensor] = batch_mis["he"].to(dev, non_blocking=True)
            pair_iou_t: Optional[torch.Tensor] = (
                batch_mis["pair_iou"].to(dev, non_blocking=True)
                if isinstance(batch_mis["pair_iou"], torch.Tensor)
                else torch.tensor(batch_mis["pair_iou"], device=dev)
            )
        else:
            x_serial_m11 = None
            y_serial_m11 = None
            pair_iou_t = None

        # Apply cosine warmup/decay LR schedule preserving per-group differential base_lr
        lr_mult = _cosine_warmup_lr_scale(step, cfg.warmup_steps, cfg.max_steps)
        fallback_lr = cfg.lr_g if current_phase == 1 else cfg.lr_g_phase2_encoder
        for pg in opt_g.param_groups:
            group_base = float(pg.get("base_lr", fallback_lr))
            pg["lr"] = group_base * lr_mult

        # Forward + loss step (backbone under AMP bf16; Beer-Lambert & losses strictly FP32!)
        if hasattr(models_losses, "execute_training_microstep"):
            step_out = models_losses.execute_training_microstep(
                method_id=canonical_method_id,
                phase=current_phase,
                generator=generator,
                discriminator=discriminator,
                loss_suite=loss_suite,
                degrad_module=degrad_module,
                precision=precision,
                x_real_m11=x_real_m11,
                y_real_m11=y_real_m11,
                x_serial_m11=x_serial_m11,
                y_serial_m11=y_serial_m11,
                pair_iou=pair_iou_t,
                replay_ratio=cfg.replay_ratio,
                defer_d_loss=True,
            )
        else:
            step_out = _fallback_execute_microstep(
                method_id=cfg.method_id,
                phase=current_phase,
                generator=generator,
                discriminator=discriminator,
                loss_suite=loss_suite,
                degrad_module=degrad_module,
                precision=precision,
                magnification=cfg.magnification,
                x_real_m11=x_real_m11,
                y_real_m11=y_real_m11,
                x_serial_m11=x_serial_m11,
                y_serial_m11=y_serial_m11,
                pair_iou=pair_iou_t,
                replay_ratio=cfg.replay_ratio,
                defer_d_loss=True,
            )

        # 1. Generator backward FIRST (before D mutates spectral_norm / parameter versions!)
        loss_g = step_out["loss_g"] / float(max(1, cfg.grad_accum_steps))
        precision.backward(loss_g)

        step += 1
        is_opt_step = (step % max(1, cfg.grad_accum_steps) == 0) or (step == cfg.max_steps)

        # 2. Step D 1:1 with G optimizer steps (prevents 4:1 critic overpower & saves 75% D compute!)
        if discriminator is not None and is_opt_step:
            loss_d_val = step_out.get("loss_d")
            if loss_d_val is None and "d_real_m11" in step_out and "d_fake_m11" in step_out:
                with precision.fp32_critical_section():
                    loss_d_val = loss_suite.compute_discriminator_loss(
                        discriminator,
                        step_out["d_real_m11"],
                        step_out["d_fake_m11"],
                        use_lecam=bool(step_out.get("d_use_lecam", True)),
                    )
            if loss_d_val is not None:
                opt_d_active = optimizers["opt_d"]
                opt_d_active.zero_grad(set_to_none=True)
                precision_d.backward(loss_d_val)
                precision_d.optimizer_step(
                    opt_d_active,
                    clip_params=list(discriminator.parameters()),
                    max_grad_norm=cfg.max_grad_norm,
                )

        if is_opt_step:
            trainable_g = [p for p in generator.parameters() if p.requires_grad]
            precision.optimizer_step(opt_g, clip_params=trainable_g, max_grad_norm=cfg.max_grad_norm)
            opt_g.zero_grad(set_to_none=True)
            ema.update(generator)

        log_interval = 10 if cfg.smoke else 50
        if step == 1 or step % log_interval == 0 or step == cfg.max_steps:
            vram_gb = (
                round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3), 2)
                if dev.type == "cuda"
                else 0.0
            )
            lg_val = float(step_out["loss_g"].detach().item())
            print(
                f"[slot_b] step={step}/{cfg.max_steps} phase={current_phase} "
                f"loss_g={lg_val:.4f} vram_peak_gb={vram_gb:.2f} elapsed_s={budget_guard.elapsed_sec:.1f}",
                flush=True,
            )

        should_eval = (
            (cfg.eval_every_steps > 0 and step % cfg.eval_every_steps == 0)
            or (step in cfg.early_visual_steps and not cfg.smoke)
        )
        should_ckpt = cfg.ckpt_every_steps > 0 and step % cfg.ckpt_every_steps == 0

        if should_eval:
            print(f"[slot_b] Starting VAL evaluation at step={step}...", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            ema.record_snapshot()
            eval_tile = 768 if cfg.use_sd_turbo_pretrained else 1024
            oce_n = 1 if cfg.smoke else 2
            local_val_preds = None if cfg.smoke else (work_dir / "val_preds" / f"step_{step:06d}")
            if track_trainable_only:
                with ema.apply_to_model(generator, sigma_rel=cfg.ema_sigma_rel) as eval_m:
                    val_res = data_eval.evaluate_slot_b_on_val(
                        model=eval_m,
                        data_roots=data_roots,
                        manifest_path=manifest_path,
                        magnification=cfg.magnification,
                        output_dir=panels_local_dir,
                        step=step,
                        patch_size=cfg.patch_size,
                        tile_size=eval_tile,
                        overlap=max(16, eval_tile // 4),
                        oce_audit_samples=oce_n,
                        use_amp=(precision.mode == "bf16"),
                        max_val_unpaired=cfg.max_val_unpaired,
                        max_val_paired=cfg.max_val_paired,
                        allow_download=cfg.allow_download,
                        device=str(dev),
                        save_preds_dir=local_val_preds,
                    )
            else:
                ema_model, _ = ema.synthesize_into_ema_model(sigma_rel=cfg.ema_sigma_rel)
                assert ema_model is not None
                ema_model.to(dev).eval()
                val_res = data_eval.evaluate_slot_b_on_val(
                    model=ema_model,
                    data_roots=data_roots,
                    manifest_path=manifest_path,
                    magnification=cfg.magnification,
                    output_dir=panels_local_dir,
                    step=step,
                    patch_size=cfg.patch_size,
                    tile_size=eval_tile,
                    overlap=max(16, eval_tile // 4),
                    oce_audit_samples=oce_n,
                    use_amp=(precision.mode == "bf16"),
                    max_val_unpaired=cfg.max_val_unpaired,
                    max_val_paired=cfg.max_val_paired,
                    allow_download=cfg.allow_download,
                    device=str(dev),
                    save_preds_dir=local_val_preds,
                )
            print(
                f"[slot_b] VAL step={step} J_rank={val_res['j_rank']:.4f} "
                f"all_gates_pass={val_res['gates']['all_pass']}",
                flush=True,
            )
            last_val_summary = val_res
            panel_local = val_res.get("panel_path")
            if panel_local and Path(panel_local).is_file() and ckpt_mgr.drive_run_dir != work_dir:
                drive_panel = ckpt_mgr.drive_run_dir / "panels" / Path(panel_local).name
                atomic_copy_verified(panel_local, drive_panel, metadata={"step": step})

            j_rank = float(val_res["j_rank"])
            all_pass = bool(val_res["gates"]["all_pass"])
            prev_best = ckpt_mgr.best_score
            prev_passed = ckpt_mgr.best_gates_passed

            save_info = ckpt_mgr.save_checkpoint(
                step=step,
                epoch=epoch,
                model=generator,
                ema=ema,
                optimizers=optimizers,
                val_report=val_res,
                j_rank=j_rank,
                all_gates_pass=all_pass,
                extra_state={"current_phase": current_phase, "phase0_audit": phase0_audit},
                trainable_only_model=track_trainable_only,
            )
            if save_info["is_new_best"] and not cfg.smoke:
                _sync_val_preds_to_drive(val_res.get("val_preds_dir"), ckpt_mgr.drive_run_dir, work_dir, step)
            elif local_val_preds is not None and local_val_preds.is_dir():
                shutil.rmtree(local_val_preds, ignore_errors=True)

            # Emergency anti-zebra early-abort guard (METHOD_SELECTION v1.0 §4.3 G2: 10X > 5.0, 4X > 10.0)
            aniso_val = float(val_res.get("metrics_mag", {}).get("spectral_anisotropy_ratio", 1.0))
            aniso_fail_limit = 10.0 if cfg.magnification == "4X" else 5.0
            if aniso_val > aniso_fail_limit:
                consecutive_bad_aniso += 1
            else:
                consecutive_bad_aniso = 0
            if consecutive_bad_aniso >= 2 and not cfg.smoke:
                stop_reason = f"emergency_zebra_anisotropy_abort({aniso_val:.2f})"
                break

            if save_info["is_new_best"] and (all_pass or not prev_passed) and j_rank < prev_best:
                no_improve_evals = 0
            elif step >= cfg.phase1_steps:
                no_improve_evals += 1
                if cfg.early_stop_patience_evals > 0 and no_improve_evals >= cfg.early_stop_patience_evals:
                    stop_reason = "early_stopping_patience_reached"
                    break

            generator.train()
        elif should_ckpt:
            ema.record_snapshot()
            ckpt_mgr.save_checkpoint(
                step=step,
                epoch=epoch,
                model=generator,
                ema=ema,
                optimizers=optimizers,
                extra_state={"current_phase": current_phase, "phase0_audit": phase0_audit},
                trainable_only_model=track_trainable_only,
            )

    # 7. Guaranteed Final VAL Evaluation & Post-hoc EMA Sweep (`CASE-023`: validation_predictions > 0)
    if last_val_summary is None or int(last_val_summary.get("step", -1)) != step:
        ema.record_snapshot()
        best_sigma = cfg.ema_sigma_rel
        best_final_val: Optional[Dict[str, Any]] = None
        sigma_candidates = (cfg.ema_sigma_rel,) if cfg.smoke else (0.05, 0.08, 0.12)
        for cand_sr in sigma_candidates:
            print(f"[slot_b] Final VAL evaluation at step={step} (sigma_rel={cand_sr})...", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            eval_tile = 768 if cfg.use_sd_turbo_pretrained else 1024
            oce_n = 1 if cfg.smoke else 2
            cand_preds_dir = None if cfg.smoke else (work_dir / "val_preds" / f"step_{step:06d}_sr_{str(cand_sr).replace('.', '')}")
            if track_trainable_only:
                with ema.apply_to_model(generator, sigma_rel=cand_sr) as eval_m:
                    cand_val = data_eval.evaluate_slot_b_on_val(
                        model=eval_m,
                        data_roots=data_roots,
                        manifest_path=manifest_path,
                        magnification=cfg.magnification,
                        output_dir=panels_local_dir,
                        step=step,
                        patch_size=cfg.patch_size,
                        tile_size=eval_tile,
                        overlap=max(16, eval_tile // 4),
                        oce_audit_samples=oce_n,
                        use_amp=(precision.mode == "bf16"),
                        max_val_unpaired=cfg.max_val_unpaired,
                        max_val_paired=cfg.max_val_paired,
                        allow_download=cfg.allow_download,
                        device=str(dev),
                        save_preds_dir=cand_preds_dir,
                    )
            else:
                ema_model, _ = ema.synthesize_into_ema_model(sigma_rel=cand_sr)
                assert ema_model is not None
                ema_model.to(dev).eval()
                cand_val = data_eval.evaluate_slot_b_on_val(
                    model=ema_model,
                    data_roots=data_roots,
                    manifest_path=manifest_path,
                    magnification=cfg.magnification,
                    output_dir=panels_local_dir,
                    step=step,
                    patch_size=cfg.patch_size,
                    tile_size=eval_tile,
                    overlap=max(16, eval_tile // 4),
                    oce_audit_samples=oce_n,
                    use_amp=(precision.mode == "bf16"),
                    max_val_unpaired=cfg.max_val_unpaired,
                    max_val_paired=cfg.max_val_paired,
                    allow_download=cfg.allow_download,
                    device=str(dev),
                    save_preds_dir=cand_preds_dir,
                )
            if best_final_val is None:
                best_final_val = cand_val
                best_sigma = cand_sr
            else:
                cur_ok = bool(cand_val["gates"]["all_pass"])
                bst_ok = bool(best_final_val["gates"]["all_pass"])
                if (cur_ok and not bst_ok) or (cur_ok == bst_ok and float(cand_val["j_rank"]) < float(best_final_val["j_rank"])):
                    best_final_val = cand_val
                    best_sigma = cand_sr

        assert best_final_val is not None
        ema.synthesize_into_ema_model(sigma_rel=best_sigma)
        last_val_summary = best_final_val
        last_val_summary["selected_posthoc_ema_sigma_rel"] = best_sigma

        panel_local = last_val_summary.get("panel_path")
        if panel_local and Path(panel_local).is_file() and ckpt_mgr.drive_run_dir != work_dir:
            drive_panel = ckpt_mgr.drive_run_dir / "panels" / Path(panel_local).name
            atomic_copy_verified(panel_local, drive_panel, metadata={"step": step, "final": True})

        save_final = ckpt_mgr.save_checkpoint(
            step=step,
            epoch=epoch,
            model=generator,
            ema=ema,
            optimizers=optimizers,
            val_report=last_val_summary,
            j_rank=float(last_val_summary["j_rank"]),
            all_gates_pass=bool(last_val_summary["gates"]["all_pass"]),
            extra_state={
                "current_phase": current_phase,
                "phase0_audit": phase0_audit,
                "selected_posthoc_ema_sigma_rel": best_sigma,
            },
            trainable_only_model=track_trainable_only,
        )
        if not cfg.smoke and (save_final["is_new_best"] or True):
            _sync_val_preds_to_drive(last_val_summary.get("val_preds_dir"), ckpt_mgr.drive_run_dir, work_dir, step)

    summary = {
        "job_id": cfg.job_id,
        "method_id": cfg.method_id,
        "magnification": cfg.magnification,
        "final_step": step,
        "final_epoch": epoch,
        "stop_reason": stop_reason,
        "precision_mode": precision.mode,
        "elapsed_sec": round(budget_guard.elapsed_sec, 2),
        "phase0_audit": phase0_audit,
        "final_val": last_val_summary,
    }
    ckpt_mgr.publish_completed_marker(summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CTU_P Slot B (@trainer-2) Virtual Staining Trainer")
    p.add_argument("--job-id", default=os.environ.get("CTUP_JOB_ID", "slot_b_run"))
    p.add_argument(
        "--method",
        "--method-id",
        dest="method",
        default="m2_synth_sim2real_turbo",
        choices=(
            "m2_synth_sim2real_turbo",
            "m3_synth_sim2real_turbo",
            "synth_sim2real_turbo",
            "p1_dvst_ctump_guided",
            "pivot_p1",
            "ctump_guided_dvst",
        ),
    )
    p.add_argument("--magnification", default="10X", choices=("4X", "10X"))
    p.add_argument(
        "--data-dir",
        default=os.environ.get("CTUP_DATA_DIR") or os.environ.get("CTUP_LOCAL_DATA_DIR", "/content/local_clinical_data"),
    )
    p.add_argument(
        "--manifest-path",
        default=os.environ.get("CTUP_MANIFEST_PATH", "manifests/ctup_cohort_manifest.json"),
    )
    p.add_argument(
        "--work-dir",
        default=os.environ.get("CTUP_JOB_DIR", "/content/ctup_work/slot_b_local"),
    )
    p.add_argument(
        "--run-drive-dir",
        default=os.environ.get("CTUP_RUN_DRIVE_DIR") or os.environ.get("CTUP_DRIVE_OUT_DIR", ""),
    )
    p.add_argument("--resume-ckpt", default=os.environ.get("CTUP_RESUME_CKPT", ""))
    p.add_argument("--patch-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--phase0-steps", type=int, default=400)
    p.add_argument("--phase1-steps", type=int, default=6000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--lr-g", type=float, default=1.5e-4)
    p.add_argument("--lr-g-phase2", type=float, default=8.0e-5)
    p.add_argument("--lr-decoder-phase2", type=float, default=0.0)
    p.add_argument("--dora-rank", type=int, default=16)
    p.add_argument("--cone-warmup-steps", type=int, default=150)
    p.add_argument("--num-inference-steps", type=int, default=8)
    p.add_argument("--lr-calibrator", type=float, default=2.0e-4)
    p.add_argument("--lr-dora", type=float, default=2.0e-5)
    p.add_argument("--dvst-repo-dir", default="/content/ctup_dvst_repo/D-VST")
    p.add_argument("--pretrained-dir", default="/content/ctup_dvst_weights")
    p.add_argument(
        "--drive-weights-cache",
        default="/content/drive/MyDrive/CTU_P_Runs_202612/shared_weights/dvst_pretrained",
    )
    p.add_argument("--base-channels", type=int, default=48)
    p.add_argument("--use-sd-turbo", action="store_true", help="Load pretrained stabilityai/sd-turbo on Colab GPU")
    p.add_argument("--replay-ratio", type=float, default=0.45)
    p.add_argument("--num-ode-steps", type=int, default=4)
    p.add_argument("--precision", default=os.environ.get("VS_BENCH_AMP_DTYPE", "auto"))
    p.add_argument("--time-limit-sec", type=float, default=0.0)
    p.add_argument("--max-val-unpaired", type=int, default=24)
    p.add_argument("--max-val-paired", type=int, default=12)
    p.add_argument("--allow-download", action="store_true", help="Enable zero-gated foundation model downloads on Colab")
    p.add_argument("--smoke", action="store_true", help="Short <=10-min smoke run with compact steps & VAL check")
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    data_root_base = Path(args.data_dir)
    mag_sub = data_root_base / args.magnification.upper()
    roots = [mag_sub] if mag_sub.is_dir() else [data_root_base]

    is_p1 = str(args.method).strip().lower() in ("p1_dvst_ctump_guided", "pivot_p1", "ctump_guided_dvst")
    if args.smoke:
        default_max = 30 if is_p1 else 24
        max_steps = default_max if args.max_steps == 12000 else args.max_steps
        p0_steps = 4 if args.phase0_steps == 400 else args.phase0_steps
        p1_steps = max(1, max_steps // 2) if args.phase1_steps == 6000 else args.phase1_steps
        eval_every = max(4, max_steps) if args.eval_every == 500 else args.eval_every
        ckpt_every = max(4, max_steps // 2) if args.ckpt_every == 500 else args.ckpt_every
        warmup_steps = min(args.warmup_steps, max(4, max_steps // 5)) if args.warmup_steps == 150 else args.warmup_steps
        cone_warmup = min(args.cone_warmup_steps, max(4, max_steps // 3)) if args.cone_warmup_steps == 150 else args.cone_warmup_steps
        time_limit = args.time_limit_sec if args.time_limit_sec > 0 else (900.0 if is_p1 else 480.0)
        max_val_u = min(args.max_val_unpaired, 4)
        max_val_p = min(args.max_val_paired, 2)
    else:
        max_steps = (1200 if (is_p1 and args.max_steps == 12000) else args.max_steps)
        p0_steps = args.phase0_steps
        p1_steps = args.phase1_steps
        eval_every = (250 if (is_p1 and args.eval_every == 500) else args.eval_every)
        ckpt_every = (250 if (is_p1 and args.ckpt_every == 500) else args.ckpt_every)
        warmup_steps = args.warmup_steps
        cone_warmup = args.cone_warmup_steps
        time_limit = args.time_limit_sec
        max_val_u = args.max_val_unpaired
        max_val_p = args.max_val_paired

    cfg = SlotBTrainRunConfig(
        job_id=args.job_id,
        method_id=args.method,
        magnification=args.magnification.upper(),
        patch_size=args.patch_size,
        batch_size=(2 if (is_p1 and args.batch_size == 4) else args.batch_size),
        grad_accum_steps=args.grad_accum,
        num_workers=args.num_workers,
        max_steps=max_steps,
        phase0_steps=p0_steps,
        phase1_steps=p1_steps,
        eval_every_steps=eval_every,
        ckpt_every_steps=ckpt_every,
        lr_g=args.lr_g,
        lr_g_phase2_encoder=args.lr_g_phase2,
        lr_g_phase2_decoder=args.lr_decoder_phase2,
        warmup_steps=warmup_steps,
        dora_rank=args.dora_rank,
        cone_warmup_steps=cone_warmup,
        num_inference_steps=args.num_inference_steps,
        lr_calibrator=args.lr_calibrator,
        lr_dora=args.lr_dora,
        dvst_repo_dir=args.dvst_repo_dir,
        pretrained_dir=args.pretrained_dir,
        drive_weights_cache=args.drive_weights_cache,
        base_channels=args.base_channels,
        use_sd_turbo_pretrained=bool(args.use_sd_turbo),
        replay_ratio=args.replay_ratio,
        num_ode_steps=args.num_ode_steps,
        precision=args.precision,
        time_limit_sec=time_limit,
        max_val_unpaired=max_val_u,
        max_val_paired=max_val_p,
        allow_download=bool(args.allow_download),
        seed=args.seed,
        smoke=bool(args.smoke),
    )

    drive_dir = Path(args.run_drive_dir) if args.run_drive_dir else None
    resume_p = Path(args.resume_ckpt) if args.resume_ckpt else None
    summary = run_slot_b_training(
        cfg=cfg,
        data_roots=roots,
        manifest_path=Path(args.manifest_path),
        local_work_dir=Path(args.work_dir),
        drive_run_dir=drive_dir,
        resume_ckpt=resume_p,
    )
    print(json.dumps({"status": "SLOT_B_RUN_OK", "job_id": cfg.job_id, "final_step": summary["final_step"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
