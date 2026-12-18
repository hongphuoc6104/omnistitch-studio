"""Compatibility & runtime core bridge for Slot B (`ema_ckpt` unified interface)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .ema_ckpt import (
    PostHocEMA as _BasePostHocEMA,
    PrecisionRuntime as _BasePrecisionRuntime,
    SlotBCheckpointManager as _BaseSlotBCheckpointManager,
    WallClockBudgetGuard as _BaseWallClockBudgetGuard,
    atomic_copy_verified,
    atomic_write_json,
    compute_config_fingerprint,
    compute_file_sha256,
)


def resolve_precision_mode(
    requested: str = "auto",
    device: Optional[Union[str, torch.device]] = None,
) -> str:
    """Resolve hardware-safe precision mode (`'bf16'`, `'fp16'`, or `'fp32'`)."""
    rt = _BasePrecisionRuntime.auto_detect(requested=requested, device=device)
    return rt.mode


class PrecisionRuntime(_BasePrecisionRuntime):
    """Extended `PrecisionRuntime` supporting both `auto_detect` and `(mode, device)` construction."""

    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
        mode: str = "auto",
        amp_dtype: Optional[torch.dtype] = None,
        use_autocast: Optional[bool] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
    ) -> None:
        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        if amp_dtype is None or use_autocast is None:
            detected = _BasePrecisionRuntime.auto_detect(requested=mode, device=dev)
            super().__init__(
                device=detected.device,
                mode=detected.mode,
                amp_dtype=detected.amp_dtype,
                use_autocast=detected.use_autocast,
                scaler=scaler if scaler is not None else detected.scaler,
            )
        else:
            super().__init__(
                device=dev,
                mode=mode,
                amp_dtype=amp_dtype,
                use_autocast=use_autocast,
                scaler=scaler,
            )

    @contextmanager
    def autocast(self) -> Iterator[None]:
        with self.autocast_backbone():
            yield

    def step(
        self,
        optimizer: torch.optim.Optimizer,
        clip_params: Optional[Sequence[nn.Parameter]] = None,
        max_grad_norm: float = 1.0,
    ) -> float:
        return self.optimizer_step(optimizer, clip_params=clip_params, max_grad_norm=max_grad_norm)


class PostHocEMA(_BasePostHocEMA):
    """Extended `PostHocEMA` accepting optional `decay` alias and `apply_shadow` context."""

    def __init__(
        self,
        model: nn.Module,
        gammas: Tuple[float, float] = (6.94, 16.97),
        default_sigma_rel: float = 0.075,
        max_snapshots: int = 8,
        track_trainable_only: bool = False,
        decay: Optional[float] = None,
    ) -> None:
        _ = decay
        super().__init__(
            model=model,
            gammas=gammas,
            default_sigma_rel=default_sigma_rel,
            max_snapshots=max_snapshots,
            track_trainable_only=track_trainable_only,
        )

    @contextmanager
    def apply_shadow(
        self,
        model: nn.Module,
        sigma_rel: Optional[float] = None,
    ) -> Iterator[nn.Module]:
        with self.apply_to_model(model, sigma_rel=sigma_rel) as m:
            yield m


class WallClockBudgetGuard(_BaseWallClockBudgetGuard):
    """Extended `WallClockBudgetGuard` accepting `hard_timeout_sec` / `safety_margin_sec` aliases."""

    def __init__(
        self,
        total_limit_sec: float = 0.0,
        min_eval_reserve_sec: float = 180.0,
        eval_reserve_fraction: float = 0.18,
        *,
        hard_timeout_sec: Optional[float] = None,
        safety_margin_sec: Optional[float] = None,
    ) -> None:
        limit = float(hard_timeout_sec) if hard_timeout_sec is not None else float(total_limit_sec)
        reserve = float(safety_margin_sec) if safety_margin_sec is not None else float(min_eval_reserve_sec)
        super().__init__(
            total_limit_sec=limit,
            min_eval_reserve_sec=reserve,
            eval_reserve_fraction=eval_reserve_fraction,
        )

    def should_flush_and_exit(self) -> bool:
        return self.should_stop_training_for_final_eval()


class SlotBCheckpointManager(_BaseSlotBCheckpointManager):
    """Extended `SlotBCheckpointManager` supporting both `local_work_dir` and `local_ckpt_dir`."""

    def __init__(
        self,
        local_work_dir: Optional[Union[str, Path]] = None,
        drive_run_dir: Optional[Union[str, Path]] = None,
        config: Optional[Dict[str, Any]] = None,
        *,
        local_ckpt_dir: Optional[Union[str, Path]] = None,
        drive_ckpt_dir: Optional[Union[str, Path]] = None,
        config_obj: Optional[Dict[str, Any]] = None,
    ) -> None:
        if local_work_dir is None:
            if local_ckpt_dir is None:
                raise ValueError("Either local_work_dir or local_ckpt_dir must be provided")
            lw_p = Path(local_ckpt_dir)
            local_work_dir = lw_p.parent if lw_p.name == "checkpoints" else lw_p
        if drive_run_dir is None and drive_ckpt_dir is not None:
            dr_p = Path(drive_ckpt_dir)
            drive_run_dir = dr_p.parent if dr_p.name == "checkpoints" else dr_p
        super().__init__(
            local_work_dir=local_work_dir,
            drive_run_dir=drive_run_dir,
            config=config if config is not None else config_obj,
        )

    def save(
        self,
        *,
        step: int,
        epoch: int,
        model: Any,
        ema: Optional[_BasePostHocEMA],
        optimizers: Dict[str, torch.optim.Optimizer],
        precision: Optional[Any] = None,
        best_score: Optional[float] = None,
        is_best: bool = False,
        gates_passed: bool = False,
        metrics_snapshot: Optional[Dict[str, Any]] = None,
        extra_modules: Optional[Dict[str, nn.Module]] = None,
    ) -> Dict[str, Any]:
        _ = (precision, is_best)
        extra_state: Dict[str, Any] = {}
        if extra_modules:
            extra_state["extra_modules"] = {
                k: {sk: sv.detach().cpu() for sk, sv in mod.state_dict().items()}
                for k, mod in extra_modules.items()
            }
        return self.save_checkpoint(
            step=step,
            epoch=epoch,
            model=model,
            ema=ema,
            optimizers=optimizers,
            val_report=metrics_snapshot,
            j_rank=best_score,
            all_gates_pass=gates_passed,
            extra_state=extra_state,
            trainable_only_model=False,
        )

    def resume(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        *,
        model: Any,
        ema: Optional[_BasePostHocEMA] = None,
        optimizers: Optional[Dict[str, torch.optim.Optimizer]] = None,
        precision: Optional[Any] = None,
        extra_modules: Optional[Dict[str, nn.Module]] = None,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, Any]:
        _ = (precision, map_location)
        info = self.resume_if_available(
            model=model,
            ema=ema,
            optimizers=optimizers,
            explicit_path=checkpoint_path,
            strict_fingerprint=False,
        )
        saved_extra = (info.get("extra_state") or {}).get("extra_modules", {})
        if extra_modules and isinstance(saved_extra, dict):
            for name, mod in extra_modules.items():
                if name in saved_extra:
                    mod.load_state_dict(saved_extra[name], strict=False)
        info["best_score"] = self.best_score
        return info


__all__ = [
    "PostHocEMA",
    "PrecisionRuntime",
    "SlotBCheckpointManager",
    "WallClockBudgetGuard",
    "atomic_copy_verified",
    "atomic_write_json",
    "compute_config_fingerprint",
    "compute_file_sha256",
    "resolve_precision_mode",
]
