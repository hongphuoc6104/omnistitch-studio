"""AMP bf16/FP32 Precision Guard, Karras Post-hoc EMA, Atomic Checkpointing & Budget Manager.

Enforces CTU_P HANDBOOK invariants for Slot B (`@trainer-2`):
- CASE-020 / CASE-030 / CASE-032: Two-phase atomic checkpoint publishing to local SSD first,
  then SHA256-verified temp+fsync+`os.replace` into `CTUP_RUN_DRIVE_DIR`
  (`MyDrive/CTU_P_Runs_202612/shared_runs/<job_id>/checkpoints/{last,prev,best}_checkpoint.pth`)
  with `.sha256.json` sidecar for zero-loss cross-account failover (`#178`).
- CASE-023: Explicit wall-clock reservation for final `VAL` evaluation and 1:1 panel export
  so training loops never starve validation (`validation_predictions > 0`).
- CASE-024 / CASE-034 / CASE-035: Hardware-aware AMP (`torch.bfloat16` on A100/H100/L4;
  `FP32` or `has_scaled`-guarded `FP16` on T4) paired with `fp32_critical_section()` forcing
  `float32` on Beer-Lambert synthesis, ODE/Discriminator heads, and all losses.
- Post-hoc EMA (Karras et al., EDM2 CVPR 2024 `arXiv:2312.02696`): Tracks dual power-law EMA
  accumulators `(gamma_1=6.94, gamma_2=16.97)` in `float32` and analytically reconstructs
  arbitrary post-hoc relative width `sigma_rel in (0, 0.30]` at validation time.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


def compute_file_sha256(path: Union[str, Path]) -> str:
    """Compute streaming SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Union[str, Path], payload: Dict[str, Any]) -> Path:
    """Write JSON atomically via temp file + `fsync` + `os.replace` (`CASE-020`)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    return dst


def atomic_copy_verified(
    local_src: Union[str, Path],
    drive_dst: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically publish `local_src` to `drive_dst` with fsync, SHA256 verify & sidecar (`CASE-020/030`)."""
    src = Path(local_src)
    dst = Path(drive_dst)
    local_bytes = src.stat().st_size
    local_sha = compute_file_sha256(src)

    receipt: Dict[str, Any] = {
        "local_path": str(src),
        "drive_path": str(dst),
        "bytes": local_bytes,
        "sha256": local_sha,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "local_verified": True,
        "drive_backup_verified": False,
        "drive_error": None,
    }
    if metadata:
        receipt["metadata"] = metadata

    tmp_dst = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as sf, tmp_dst.open("wb") as df:
            while blk := sf.read(4 * 1024 * 1024):
                df.write(blk)
            df.flush()
            os.fsync(df.fileno())

        written_bytes = tmp_dst.stat().st_size
        written_sha = compute_file_sha256(tmp_dst)
        if written_bytes != local_bytes or written_sha != local_sha:
            raise IOError(
                f"Atomic copy SHA/size mismatch: expected ({local_bytes}, {local_sha}), "
                f"got ({written_bytes}, {written_sha})"
            )

        os.replace(tmp_dst, dst)
        receipt["drive_backup_verified"] = True
        sidecar = dst.with_name(dst.name + ".sha256.json")
        atomic_write_json(sidecar, receipt)
    except Exception as exc:
        receipt["drive_backup_verified"] = False
        receipt["drive_error"] = f"{type(exc).__name__}: {exc}"
        try:
            if tmp_dst.exists():
                tmp_dst.unlink()
        except OSError:
            pass
    return receipt


def compute_config_fingerprint(config: Dict[str, Any]) -> str:
    """Compute deterministic 16-hex SHA256 fingerprint of immutable architecture/split fields (`CASE-032`)."""
    immutable_keys = (
        "slot",
        "method_id",
        "magnification",
        "patch_size",
        "manifest_sha256",
        "arch_variant",
    )
    canonical = {k: config.get(k) for k in immutable_keys if k in config}
    if not canonical:
        canonical = dict(sorted(config.items()))
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class PrecisionRuntime:
    """Hardware-aware AMP `bf16` / `fp32` / guarded-`fp16` precision controller (`CASE-024/034/035`)."""

    device: torch.device
    mode: str  # "bf16", "fp32", or "fp16"
    amp_dtype: torch.dtype
    use_autocast: bool
    scaler: Optional[torch.amp.GradScaler] = None
    _has_scaled_in_step: bool = field(default=False, init=False, repr=False)
    _pending_backward_count: int = field(default=0, init=False, repr=False)

    @classmethod
    def auto_detect(
        cls,
        requested: str = "auto",
        device: Optional[Union[str, torch.device]] = None,
    ) -> "PrecisionRuntime":
        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        req = (requested or "auto").strip().lower()

        if dev.type == "cuda":
            bf16_ok = bool(torch.cuda.is_bf16_supported())
            if req in ("auto", "bf16", "bfloat16"):
                if bf16_ok:
                    return cls(device=dev, mode="bf16", amp_dtype=torch.bfloat16, use_autocast=True)
                # T4 (cc 7.5) fallback: default safely to FP32 per CASE-024/034 unless fp16 explicitly asked
                return cls(device=dev, mode="fp32", amp_dtype=torch.float32, use_autocast=False)
            if req in ("fp16", "float16"):
                scaler = torch.amp.GradScaler("cuda", enabled=True)
                return cls(device=dev, mode="fp16", amp_dtype=torch.float16, use_autocast=True, scaler=scaler)
            return cls(device=dev, mode="fp32", amp_dtype=torch.float32, use_autocast=False)

        # CPU execution (unit tests / smoke dry-run): allow bf16 autocast test or pure fp32
        if req in ("bf16", "bfloat16"):
            return cls(device=dev, mode="bf16", amp_dtype=torch.bfloat16, use_autocast=True)
        return cls(device=dev, mode="fp32", amp_dtype=torch.float32, use_autocast=False)

    @contextmanager
    def autocast_backbone(self) -> Iterator[None]:
        """Autocast context for heavy conv/attention backbones."""
        if not self.use_autocast:
            yield
            return
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=True):
            yield

    @contextmanager
    def fp32_critical_section(self) -> Iterator[None]:
        """Force `float32` for Beer-Lambert synthesis, ODE/Discriminator & all losses (`CASE-035`)."""
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            yield

    def backward(self, loss: torch.Tensor) -> None:
        """Finite-checked backward pass with `has_scaled` guard (`CASE-024`, `CASE-034`)."""
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss encountered ({loss.item()}); refusing to mask NaN/Inf")
        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        self._pending_backward_count += 1
        self._has_scaled_in_step = True

    def optimizer_step(
        self,
        optimizer: torch.optim.Optimizer,
        clip_params: Optional[Sequence[nn.Parameter]] = None,
        max_grad_norm: float = 1.0,
    ) -> float:
        """Step optimizer safely, supporting multiple optimizers (G + D) without starving G (`CASE-034`)."""
        has_grad = any(
            p.grad is not None
            for pg in optimizer.param_groups
            for p in pg.get("params", ())
        )
        if self._pending_backward_count <= 0 and not self._has_scaled_in_step:
            return 0.0
        if not has_grad:
            return 0.0
        grad_norm = 0.0
        try:
            if self.scaler is not None and self.scaler.is_enabled():
                self.scaler.unscale_(optimizer)
                if clip_params and max_grad_norm > 0.0:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(clip_params, max_grad_norm).item())
                self.scaler.step(optimizer)
                if self._pending_backward_count <= 1:
                    self.scaler.update()
            else:
                if clip_params and max_grad_norm > 0.0:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(clip_params, max_grad_norm).item())
                optimizer.step()
        finally:
            self._pending_backward_count = max(0, self._pending_backward_count - 1)
            self._has_scaled_in_step = self._pending_backward_count > 0
        return grad_norm


def _gamma_to_sigma_rel(gamma: float) -> float:
    """Convert Karras power-law EMA exponent `gamma` to relative width `sigma_rel` (EDM2 Eq. 9)."""
    g = float(gamma)
    return math.sqrt((g + 1.0) / ((g + 2.0) ** 2 * (g + 3.0)))


def sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Invert Karras EDM2 power-law EMA relative width `sigma_rel in (0, 0.4]` -> `gamma > 0`."""
    target = float(sigma_rel)
    if target <= 1e-4 or target >= 0.4082:
        raise ValueError(f"sigma_rel must lie in (1e-4, 0.4082), got {sigma_rel}")
    lo, hi = 0.05, 5000.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _gamma_to_sigma_rel(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_posthoc_ema_weights(
    gammas: Sequence[float],
    steps: Sequence[int],
    target_gamma: float,
    target_step: Optional[int] = None,
) -> np.ndarray:
    """Solve closed-form Karras Post-hoc EMA reconstruction weights `c_i` (`sum c_i = 1`).

    Matches the L2 inner product `<p_i, p_target>` of power-law EMA profiles
    `p_{gamma, t}(tau) = (gamma + 1) * tau^gamma / t^(gamma + 1)` on `[0, t]`
    (Karras et al., CVPR 2024 `arXiv:2312.02696`, Section 3.2).
    """
    if len(gammas) != len(steps) or len(gammas) == 0:
        raise ValueError("gammas and steps must be non-empty sequences of identical length")
    n = len(gammas)
    t_arr = np.maximum(np.asarray(steps, dtype=np.float64), 1.0)
    g_arr = np.asarray(gammas, dtype=np.float64)
    t_star = float(max(t_arr) if target_step is None else max(1, target_step))
    g_star = float(target_gamma)

    def _profile_inner(g1: float, t1: float, g2: float, t2: float) -> float:
        t_min = min(t1, t2)
        num = (g1 + 1.0) * (g2 + 1.0) * (t_min ** (g1 + g2 + 1.0))
        den = (g1 + g2 + 1.0) * (t1 ** (g1 + 1.0)) * (t2 ** (g2 + 1.0))
        return float(num / max(1e-30, den))

    p_mat = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        rhs[i] = _profile_inner(g_arr[i], t_arr[i], g_star, t_star)
        for j in range(n):
            p_mat[i, j] = _profile_inner(g_arr[i], t_arr[i], g_arr[j], t_arr[j])

    # Constrained least-squares with affine constraint sum_i w_i = 1 via KKT system
    reg = 1e-9 * np.trace(p_mat) / max(1, n)
    kkt = np.zeros((n + 1, n + 1), dtype=np.float64)
    kkt[:n, :n] = p_mat + reg * np.eye(n)
    kkt[:n, n] = 1.0
    kkt[n, :n] = 1.0
    b_kkt = np.zeros(n + 1, dtype=np.float64)
    b_kkt[:n] = rhs
    b_kkt[n] = 1.0

    sol = np.linalg.solve(kkt, b_kkt)
    return sol[:n].astype(np.float64)


class PostHocEMA:
    """Dual power-law `FP32` EMA + rolling snapshot bank for Karras Post-hoc EMA synthesis.

    Maintains:
    1. Two continuous `FP32` power-law EMA shadow state dicts (`gamma_1=6.94` ~ `sigma_rel=0.10`,
       `gamma_2=16.97` ~ `sigma_rel=0.05`) updated every step with `beta_t = (1 - 1/t)^(gamma + 1)`.
    2. Up to `max_snapshots` periodic `(gamma, step)` lightweight trainable-parameter snapshots.
    3. A live `ema_model` (`nn.Module` in `FP32` eval mode) ready for `vs_bench.infer`.
    """

    def __init__(
        self,
        model: nn.Module,
        gammas: Tuple[float, float] = (6.94, 16.97),
        default_sigma_rel: float = 0.075,
        max_snapshots: int = 8,
        track_trainable_only: bool = False,
    ) -> None:
        self.gammas = (float(gammas[0]), float(gammas[1]))
        self.default_sigma_rel = float(default_sigma_rel)
        self.max_snapshots = max(2, int(max_snapshots))
        self.track_trainable_only = bool(track_trainable_only)
        self.num_updates = 0

        self.ema_on_cpu = bool(track_trainable_only)
        if self.ema_on_cpu:
            # Zero-copy lightweight adapter EMA (#227): do NOT deepcopy 865M frozen SD-Turbo weights
            self.ema_model: Optional[nn.Module] = None
        else:
            self.ema_model = copy.deepcopy(model).float().eval()
            for p in self.ema_model.parameters():
                p.requires_grad_(False)

        self._param_keys = {name for name, _ in model.named_parameters()}
        self._buffer_keys = [name for name, _ in model.named_buffers()]
        self._tracked_keys: List[str] = self._resolve_tracked_keys(model)
        init_tensors = self._extract_fp32_tensors(model, force_cpu=self.ema_on_cpu)
        self.power_emas: Dict[float, Dict[str, torch.Tensor]] = {
            g: {k: v.clone() for k, v in init_tensors.items()} for g in self.gammas
        }
        # Rolling history of `(gamma, step, cpu_fp32_dict)` for multi-snapshot post-hoc synthesis
        self.snapshots: List[Tuple[float, int, Dict[str, torch.Tensor]]] = []

    def _resolve_tracked_keys(self, model: nn.Module) -> List[str]:
        trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
        keys: List[str] = []
        for k, v in model.state_dict().items():
            if not torch.is_floating_point(v):
                continue
            if self.track_trainable_only and k not in trainable_names:
                continue
            keys.append(k)
        return keys

    def _extract_fp32_tensors(self, model: nn.Module, force_cpu: bool = False) -> Dict[str, torch.Tensor]:
        sd = model.state_dict()
        if force_cpu:
            return {k: sd[k].detach().to(device="cpu", dtype=torch.float32).clone() for k in self._tracked_keys if k in sd}
        return {k: sd[k].detach().float().clone() for k in self._tracked_keys if k in sd}

    @torch.no_grad()
    def update(self, model: nn.Module, step: Optional[int] = None) -> None:
        """Update dual power-law `FP32` EMA accumulators at training `step >= 1`."""
        self.num_updates = int(step) if step is not None else (self.num_updates + 1)
        t = max(1, self.num_updates)
        cur_sd = model.state_dict()

        for g in self.gammas:
            beta = (1.0 - 1.0 / float(t)) ** (g + 1.0) if t > 1 else 0.0
            shadow = self.power_emas[g]
            for k in self._tracked_keys:
                if self.ema_on_cpu:
                    src = cur_sd[k].detach().to(device="cpu", dtype=torch.float32)
                    if shadow[k].device.type != "cpu":
                        shadow[k] = shadow[k].cpu()
                else:
                    src = cur_sd[k].detach().float()
                    if shadow[k].device != src.device:
                        shadow[k] = shadow[k].to(src.device)
                shadow[k].lerp_(src, 1.0 - beta)

        # Synchronize buffers only when maintaining a full ema_model
        if self.ema_model is not None:
            ema_sd = self.ema_model.state_dict()
            for k in self._buffer_keys:
                if k not in self._tracked_keys and k in cur_sd and k in ema_sd:
                    ema_sd[k].copy_(cur_sd[k].detach().to(ema_sd[k].device))
            if not self.ema_on_cpu:
                self.synthesize_into_ema_model(sigma_rel=self.default_sigma_rel)

    @torch.no_grad()
    def record_snapshot(self) -> None:
        """Record current dual-gamma states into CPU snapshot ring buffer (`<= max_snapshots`)."""
        t = max(1, self.num_updates)
        for g in self.gammas:
            cpu_copy = {k: v.detach().cpu().clone() for k, v in self.power_emas[g].items()}
            self.snapshots.append((g, t, cpu_copy))
        if len(self.snapshots) > self.max_snapshots:
            # Keep spaced snapshots + newest pair
            excess = len(self.snapshots) - self.max_snapshots
            del self.snapshots[1 : 1 + excess]

    @torch.no_grad()
    def synthesize_tracked_tensors(
        self,
        sigma_rel: Optional[float] = None,
        target_gamma: Optional[float] = None,
    ) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
        """Reconstruct post-hoc EMA tracked tensors `(Dict[str, Tensor], weights)` in `FP32`."""
        if target_gamma is None:
            sr = self.default_sigma_rel if sigma_rel is None else float(sigma_rel)
            g_star = sigma_rel_to_gamma(sr)
        else:
            g_star = float(target_gamma)

        t_now = max(1, self.num_updates)
        pool: List[Tuple[float, int, Dict[str, torch.Tensor]]] = list(self.snapshots)
        for g in self.gammas:
            if not any(sg == g and st == t_now for sg, st, _ in pool):
                pool.append((g, t_now, self.power_emas[g]))

        gammas_used = [item[0] for item in pool]
        steps_used = [item[1] for item in pool]
        weights = solve_posthoc_ema_weights(gammas_used, steps_used, target_gamma=g_star, target_step=t_now)

        synthesized: Dict[str, torch.Tensor] = {}
        for k in self._tracked_keys:
            ref_t = self.power_emas[self.gammas[0]][k]
            acc = torch.zeros_like(ref_t, dtype=torch.float32)
            for w_i, (_, _, sd_i) in zip(weights, pool):
                if abs(float(w_i)) > 1e-8:
                    acc.add_(sd_i[k].to(device=acc.device, dtype=torch.float32), alpha=float(w_i))
            synthesized[k] = acc
        return synthesized, weights

    @torch.no_grad()
    def synthesize_into_ema_model(
        self,
        sigma_rel: Optional[float] = None,
        target_gamma: Optional[float] = None,
    ) -> Tuple[Optional[nn.Module], np.ndarray]:
        """Reconstruct post-hoc EMA for `sigma_rel` (or `target_gamma`) into `self.ema_model`."""
        synthesized, weights = self.synthesize_tracked_tensors(sigma_rel=sigma_rel, target_gamma=target_gamma)
        if self.ema_model is None:
            return None, weights
        ema_sd = self.ema_model.state_dict()
        for k, acc in synthesized.items():
            if k in ema_sd:
                ema_sd[k].copy_(acc.to(device=ema_sd[k].device, dtype=ema_sd[k].dtype))
        self.ema_model.eval()
        return self.ema_model, weights

    @contextmanager
    def apply_to_model(
        self,
        model: nn.Module,
        sigma_rel: Optional[float] = None,
    ) -> Iterator[nn.Module]:
        """Temporarily load synthesized Post-hoc EMA tracked weights into `model` in-place (`0` extra VRAM)."""
        synthesized, _ = self.synthesize_tracked_tensors(sigma_rel=sigma_rel)
        live_sd = model.state_dict()
        backup_cpu = {k: live_sd[k].detach().cpu().clone() for k in self._tracked_keys if k in live_sd}
        was_training = model.training
        try:
            with torch.no_grad():
                for k, acc in synthesized.items():
                    if k in live_sd:
                        live_sd[k].copy_(acc.to(device=live_sd[k].device, dtype=live_sd[k].dtype))
            model.eval()
            yield model
        finally:
            with torch.no_grad():
                for k, v_bak in backup_cpu.items():
                    live_sd[k].copy_(v_bak.to(device=live_sd[k].device, dtype=live_sd[k].dtype))
            model.train(was_training)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "gammas": list(self.gammas),
            "default_sigma_rel": self.default_sigma_rel,
            "num_updates": self.num_updates,
            "track_trainable_only": self.track_trainable_only,
            "power_emas": {
                str(g): {k: v.detach().cpu() for k, v in sd.items()}
                for g, sd in self.power_emas.items()
            },
            "snapshots": [
                {"gamma": g, "step": st, "tensors": {k: v.detach().cpu() for k, v in sd.items()}}
                for g, st, sd in self.snapshots
            ],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.num_updates = int(state.get("num_updates", 0))
        self.default_sigma_rel = float(state.get("default_sigma_rel", self.default_sigma_rel))
        raw_pe = state.get("power_emas", {})
        for g in self.gammas:
            g_dict = raw_pe.get(str(g)) or raw_pe.get(g)
            if isinstance(g_dict, dict):
                for k in self._tracked_keys:
                    if k in g_dict:
                        dev = self.power_emas[g][k].device
                        self.power_emas[g][k] = g_dict[k].float().to(dev)
        self.snapshots.clear()
        for item in state.get("snapshots", [])[-self.max_snapshots :]:
            self.snapshots.append(
                (
                    float(item["gamma"]),
                    int(item["step"]),
                    {k: v.float().cpu() for k, v in item["tensors"].items() if k in self._tracked_keys},
                )
            )
        self.synthesize_into_ema_model(sigma_rel=self.default_sigma_rel)


@dataclass
class WallClockBudgetGuard:
    """Separates training & validation time budgets so `VAL` never gets starved (`CASE-023`)."""

    total_limit_sec: float = 0.0  # <= 0 means unlimited
    min_eval_reserve_sec: float = 180.0
    eval_reserve_fraction: float = 0.18
    started_monotonic: float = field(default_factory=time.monotonic)

    @property
    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    @property
    def eval_reserve_sec(self) -> float:
        if self.total_limit_sec <= 0.0:
            return 0.0
        # For short smoke tests (< 600s), cap reserve at 25% so training still runs meaningfully
        frac_res = self.total_limit_sec * self.eval_reserve_fraction
        if self.total_limit_sec <= 600.0:
            return max(15.0, min(self.min_eval_reserve_sec, self.total_limit_sec * 0.25))
        return max(self.min_eval_reserve_sec, frac_res)

    @property
    def train_deadline_sec(self) -> float:
        if self.total_limit_sec <= 0.0:
            return float("inf")
        return max(5.0, self.total_limit_sec - self.eval_reserve_sec)

    def should_stop_training_for_final_eval(self) -> bool:
        if self.total_limit_sec <= 0.0:
            return False
        return self.elapsed_sec >= self.train_deadline_sec


class SlotBCheckpointManager:
    """3-slot rotating atomic checkpoint manager (`last`, `prev`, `best`) for `shared_runs/<job_id>/`.

    Compatible with `drive_queue_worker.py` (`find_verified_resume_ckpt`) and
    `queue_failover_supervisor.py` (`CTUP_RESUME_CKPT`, `#178`).
    """

    def __init__(
        self,
        local_work_dir: Union[str, Path],
        drive_run_dir: Optional[Union[str, Path]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.local_work_dir = Path(local_work_dir)
        self.local_ckpt_dir = self.local_work_dir / "checkpoints"
        self.local_ckpt_dir.mkdir(parents=True, exist_ok=True)

        env_drive = os.environ.get("CTUP_RUN_DRIVE_DIR") or os.environ.get("CTUP_DRIVE_OUT_DIR")
        resolved_drive = Path(drive_run_dir) if drive_run_dir is not None else (Path(env_drive) if env_drive else self.local_work_dir)
        self.drive_run_dir = resolved_drive
        self.drive_ckpt_dir = self.drive_run_dir / "checkpoints"
        self.drive_ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.config = dict(config or {})
        self.config_fingerprint = compute_config_fingerprint(self.config)
        self.best_score: float = float("inf")  # Lower J_rank is better; gated by all_gates_pass
        self.best_gates_passed: bool = False
        self.metrics_history: List[Dict[str, Any]] = []

        # Persist immutable config.json immediately
        cfg_payload = {
            **self.config,
            "config_fingerprint": self.config_fingerprint,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_write_json(self.local_work_dir / "config.json", cfg_payload)
        if self.drive_run_dir != self.local_work_dir:
            try:
                atomic_write_json(self.drive_run_dir / "config.json", cfg_payload)
            except OSError:
                pass

    def save_checkpoint(
        self,
        *,
        step: int,
        epoch: int,
        model: nn.Module,
        ema: Optional[PostHocEMA],
        optimizers: Dict[str, torch.optim.Optimizer],
        schedulers: Optional[Dict[str, Any]] = None,
        val_report: Optional[Dict[str, Any]] = None,
        j_rank: Optional[float] = None,
        all_gates_pass: bool = False,
        extra_state: Optional[Dict[str, Any]] = None,
        trainable_only_model: bool = False,
    ) -> Dict[str, Any]:
        """Atomically save `last` (rotating `prev`) and conditionally `best` checkpoint (`CASE-020/032`)."""
        if trainable_only_model:
            trainable_keys = {n for n, p in model.named_parameters() if p.requires_grad}
            buf_keys = {n for n, _ in model.named_buffers()}
            keep = trainable_keys | buf_keys
            model_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}
        else:
            model_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        is_new_best = False
        if j_rank is not None and math.isfinite(float(j_rank)):
            score_f = float(j_rank)
            if all_gates_pass and (not self.best_gates_passed or score_f < self.best_score):
                self.best_gates_passed = True
                self.best_score = score_f
                is_new_best = True
            elif not self.best_gates_passed and score_f < self.best_score:
                self.best_score = score_f
                is_new_best = True

        payload: Dict[str, Any] = {
            "step": int(step),
            "epoch": int(epoch),
            "config": self.config,
            "config_fingerprint": self.config_fingerprint,
            "model_state_dict": model_sd,
            "trainable_only_model": bool(trainable_only_model),
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
            "schedulers": {k: sch.state_dict() for k, sch in (schedulers or {}).items()},
            "best_score": self.best_score,
            "best_gates_passed": self.best_gates_passed,
            "j_rank": j_rank,
            "all_gates_pass": bool(all_gates_pass),
            "extra_state": extra_state or {},
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        # 1. Write locally to SSD temp file + fsync + atomic replace
        local_last = self.local_ckpt_dir / "last_checkpoint.pth"
        local_prev = self.local_ckpt_dir / "prev_checkpoint.pth"
        local_tmp = self.local_ckpt_dir / f".ckpt_tmp_{os.getpid()}.pth"
        with local_tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        if local_last.is_file():
            shutil.copy2(local_last, local_prev)
        os.replace(local_tmp, local_last)

        meta = {
            "step": int(step),
            "epoch": int(epoch),
            "config_fingerprint": self.config_fingerprint,
            "j_rank": j_rank,
            "all_gates_pass": bool(all_gates_pass),
        }

        # 2. Rotate `last -> prev` on Drive if separate, then atomic publish `last_checkpoint.pth`
        drive_last = self.drive_ckpt_dir / "last_checkpoint.pth"
        drive_prev = self.drive_ckpt_dir / "prev_checkpoint.pth"
        if self.drive_ckpt_dir != self.local_ckpt_dir and drive_last.is_file():
            try:
                atomic_copy_verified(drive_last, drive_prev, metadata={"rotated_from": "last"})
            except Exception:
                pass

        last_receipt = atomic_copy_verified(local_last, drive_last, metadata=meta)

        best_receipt: Optional[Dict[str, Any]] = None
        if is_new_best:
            local_best = self.local_ckpt_dir / "best_checkpoint.pth"
            if local_best != local_last:
                shutil.copy2(local_last, local_best)
            drive_best = self.drive_ckpt_dir / "best_checkpoint.pth"
            best_receipt = atomic_copy_verified(local_best, drive_best, metadata={**meta, "is_best": True})

        if val_report is not None:
            record = {
                "step": int(step),
                "epoch": int(epoch),
                "j_rank": j_rank,
                "all_gates_pass": bool(all_gates_pass),
                "is_new_best": is_new_best,
                "timestamp_utc": payload["timestamp_utc"],
                "val_report": val_report,
            }
            self.metrics_history.append(record)
            metrics_blob = {
                "slot": "slot_b",
                "config_fingerprint": self.config_fingerprint,
                "best_score": self.best_score if math.isfinite(self.best_score) else None,
                "best_gates_passed": self.best_gates_passed,
                "latest_step": int(step),
                "history": self.metrics_history,
            }
            atomic_write_json(self.local_work_dir / "metrics.json", metrics_blob)
            if self.drive_run_dir != self.local_work_dir:
                try:
                    atomic_write_json(self.drive_run_dir / "metrics.json", metrics_blob)
                except OSError:
                    pass

        return {
            "step": int(step),
            "is_new_best": is_new_best,
            "last_receipt": last_receipt,
            "best_receipt": best_receipt,
        }

    def find_resume_candidate(self, explicit_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """Locate verified checkpoint from explicit arg, `CTUP_RESUME_CKPT`, Drive `last`/`prev`, or local."""
        candidates: List[Path] = []
        if explicit_path:
            candidates.append(Path(explicit_path))
        env_ckpt = os.environ.get("CTUP_RESUME_CKPT")
        if env_ckpt:
            candidates.append(Path(env_ckpt))
        candidates.extend(
            [
                self.drive_ckpt_dir / "last_checkpoint.pth",
                self.drive_ckpt_dir / "prev_checkpoint.pth",
                self.local_ckpt_dir / "last_checkpoint.pth",
                self.local_ckpt_dir / "prev_checkpoint.pth",
            ]
        )

        for cand in candidates:
            if not cand.is_file() or cand.stat().st_size == 0:
                continue
            sidecar = cand.with_name(cand.name + ".sha256.json")
            if sidecar.is_file():
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    if int(meta.get("bytes", -1)) != cand.stat().st_size:
                        continue
                    if compute_file_sha256(cand) != str(meta.get("sha256", "")):
                        continue
                except Exception:
                    continue
            return cand
        return None

    def resume_if_available(
        self,
        *,
        model: nn.Module,
        ema: Optional[PostHocEMA] = None,
        optimizers: Optional[Dict[str, torch.optim.Optimizer]] = None,
        schedulers: Optional[Dict[str, Any]] = None,
        explicit_path: Optional[Union[str, Path]] = None,
        strict_fingerprint: bool = True,
    ) -> Dict[str, Any]:
        """Load latest SHA256-verified checkpoint & verify `config_fingerprint` (`CASE-032`)."""
        ckpt_path = self.find_resume_candidate(explicit_path=explicit_path)
        if ckpt_path is None:
            return {"resumed": False, "step": 0, "epoch": 0, "checkpoint_path": None}

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_fp = str(payload.get("config_fingerprint", ""))
        if strict_fingerprint and saved_fp and saved_fp != self.config_fingerprint:
            raise ValueError(
                f"Checkpoint config_fingerprint mismatch ({saved_fp} != {self.config_fingerprint}) "
                f"at {ckpt_path}; refusing unsafe cross-config resume (CASE-032)."
            )

        strict_load = not bool(payload.get("trainable_only_model", False))
        model.load_state_dict(payload["model_state_dict"], strict=strict_load)
        if ema is not None and payload.get("ema_state_dict") is not None:
            ema.load_state_dict(payload["ema_state_dict"])
        if optimizers:
            saved_opts = payload.get("optimizers", {})
            for name, opt in optimizers.items():
                if name in saved_opts:
                    opt.load_state_dict(saved_opts[name])
        if schedulers:
            saved_sch = payload.get("schedulers", {})
            for name, sch in schedulers.items():
                if name in saved_sch:
                    sch.load_state_dict(saved_sch[name])

        self.best_score = float(payload.get("best_score", float("inf")))
        self.best_gates_passed = bool(payload.get("best_gates_passed", False))

        # Restore metrics history if present on Drive/local
        for m_cand in (self.drive_run_dir / "metrics.json", self.local_work_dir / "metrics.json"):
            if m_cand.is_file():
                try:
                    m_data = json.loads(m_cand.read_text(encoding="utf-8"))
                    if isinstance(m_data.get("history"), list):
                        self.metrics_history = list(m_data["history"])
                        break
                except Exception:
                    pass

        return {
            "resumed": True,
            "step": int(payload.get("step", 0)),
            "epoch": int(payload.get("epoch", 0)),
            "checkpoint_path": str(ckpt_path),
            "extra_state": payload.get("extra_state", {}),
        }

    def publish_completed_marker(self, summary: Dict[str, Any]) -> Path:
        """Write `COMPLETED.json` LAST after final checkpoint, metrics, and panels are flushed (`CASE-020`)."""
        payload = {
            "status": "COMPLETED",
            "slot": "slot_b",
            "config_fingerprint": self.config_fingerprint,
            "best_score": self.best_score if math.isfinite(self.best_score) else None,
            "best_gates_passed": self.best_gates_passed,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **summary,
        }
        local_marker = atomic_write_json(self.local_work_dir / "COMPLETED.json", payload)
        if self.drive_run_dir != self.local_work_dir:
            try:
                return atomic_write_json(self.drive_run_dir / "COMPLETED.json", payload)
            except OSError:
                return local_marker
        return local_marker
