"""Common Slot C training engine for CTU_P virtual H&E staining (L4 23GB / A100 / T4).

Implements all mandatory engineering & clinical training invariants (#181, #182, #184):
1. Hardware-aware mixed precision:
   - `torch.bfloat16` AMP on L4 (sm89) / A100 (sm80) / H100 (sm90) without GradScaler
     (eliminating FP16 underflow & CASE-034 inf-check assertions), while Beer-Lambert
     optical synthesis, Discriminators, and all loss functions execute in `float32`
     (CASE-035).
   - Safe `float32` fallback (or `has_scaled`-guarded `float16`) on T4 / CPU (CASE-024/034).
2. Online FP32 EMA + EDM2 Post-hoc Power-Function EMA (`PostHocEMASynthesizer`,
   Karras et al., CVPR 2024, arXiv:2312.02696):
   - Tracks dual power-function profiles (`gamma_1=6.94` <-> `sigma_rel=0.10`,
     `gamma_2=16.97` <-> `sigma_rel=0.05`), stores rotating lightweight generator-only
     snapshots (`<= 8` files), and solves closed-form KKT weights to synthesize any
     target relative EMA width `sigma_rel` on `val` with zero retraining.
3. Two-Phase Atomic Checkpointing & Cross-Account Failover (`TwoPhaseAtomicCheckpointer`):
   - Phase 1: GPU -> CPU -> local NVMe `.tmp` + `fsync` + SHA256 -> `os.replace()`.
   - Phase 2: Atomic copy to `shared_runs/<job_id>/checkpoints/` with `.sha256.json`
     sidecar, rotating strictly 3 full slots (`last`, `prev`, `best`) to respect
     15 GiB Google Drive quota (CASE-020, CASE-030, CASE-032, #178).
   - Deterministic `CTUP_RESUME_CKPT` resume verifying SHA256 + `config_fingerprint`,
     with automatic fallback from interrupted `last` to verified `prev`.
4. Strict train/eval time-budget partitioning (CASE-023), SIGTERM/SIGINT preemption
   emergency checkpointing, 7-gate `CTU_P-EVAL v1.0` lexicographic selection, and
   `COMPLETED.json` written strictly LAST (CASE-020).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from tools.vs_bench.data import DEFAULT_MANIFEST_PATH, WORKSPACE_ROOT

FORMAT_VERSION = "ctup_slot_c_v1"


# ---------------------------------------------------------------------------
# Atomic I/O & SHA256 Helpers (CASE-020, CASE-030, CASE-032)
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Union[str, Path]) -> str:
    """Stream-compute SHA256 digest in 4 MiB blocks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Union[str, Path], payload: Dict[str, Any]) -> Path:
    """Write JSON atomically via temp file + fsync + os.replace (CASE-020)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    return dst


def atomic_copy_verified(
    local_src: Union[str, Path],
    drive_dst: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Copy `local_src` atomically to `drive_dst` with fsync, read-back SHA256, and sidecar.

    Compatible with `docs_nckh/research/colab-ops/scripts/atomic_checkpoint.py` and
    `drive_queue_worker.py:find_verified_resume_ckpt` (#178). Never discards `local_src`
    if Drive FUSE experiences a transient outage (CASE-030).
    """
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
            while block := sf.read(4 * 1024 * 1024):
                df.write(block)
            df.flush()
            os.fsync(df.fileno())

        written_bytes = tmp_dst.stat().st_size
        written_sha = compute_file_sha256(tmp_dst)
        if written_bytes != local_bytes or written_sha != local_sha:
            raise IOError(
                f"Atomic copy SHA256 mismatch: expected ({local_bytes}, {local_sha}), "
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


def compute_config_fingerprint(
    config_dict: Dict[str, Any],
    manifest_path: Optional[Union[str, Path]] = DEFAULT_MANIFEST_PATH,
) -> str:
    """Compute deterministic SHA256-16 fingerprint of architecture/split identity (CASE-032)."""
    identity_keys = {
        "slot": config_dict.get("slot", "slot_c"),
        "method_name": config_dict.get("method_name", ""),
        "magnification": config_dict.get("magnification", "10X"),
        "patch_size": config_dict.get("patch_size", 512),
        "model_kwargs": config_dict.get("model_kwargs", {}),
    }
    manifest_sha = "no_manifest"
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest_sha = compute_file_sha256(manifest_path)[:16]
    identity_keys["manifest_sha16"] = manifest_sha
    canonical = json.dumps(identity_keys, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


# ---------------------------------------------------------------------------
# EDM2 Post-Hoc Power-Function EMA + Online FP32 EMA (Karras et al., CVPR 2024)
# ---------------------------------------------------------------------------


def sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Convert EDM2 relative EMA width `sigma_rel in (0, 0.28)` to power exponent `gamma`.

    Solves `(gamma + 1) / ((gamma + 2)^2 * (gamma + 3)) = sigma_rel^2` via Newton-Raphson.
    For `sigma_rel = 0.10`, `gamma ~= 6.94`; for `sigma_rel = 0.05`, `gamma ~= 16.97`.
    """
    s = float(sigma_rel)
    if not (0.005 <= s <= 0.285):
        raise ValueError(f"sigma_rel must be in [0.005, 0.285], got {sigma_rel}")
    target = s * s
    # Accurate initial approximation: target ~= 1 / (gamma + 2)^2 => gamma ~= 1/s - 2
    gamma = max(0.05, 1.0 / s - 2.0)
    for _ in range(32):
        g1, g2, g3 = gamma + 1.0, gamma + 2.0, gamma + 3.0
        val = g1 / (g2 * g2 * g3) - target
        # d/dg [g1 / (g2^2 * g3)] = [g2*g3 - g1*(2*g3 + g2)] / (g2^3 * g3^2)
        deriv = (g2 * g3 - g1 * (2.0 * g3 + g2)) / ((g2 ** 3) * (g3 ** 2))
        step = val / deriv
        gamma = max(1e-4, gamma - step)
        if abs(step) < 1e-10:
            break
    return float(gamma)


def gamma_to_sigma_rel(gamma: float) -> float:
    """Exact inverse: `sigma_rel(gamma) = sqrt(gamma + 1) / ((gamma + 2) * sqrt(gamma + 3))`."""
    g = float(gamma)
    return math.sqrt(g + 1.0) / ((g + 2.0) * math.sqrt(g + 3.0))


def _power_ema_inner_product(t_a: int, gamma_a: float, t_b: int, gamma_b: float) -> float:
    """Closed-form L2 inner product `<p_{t_a, gamma_a}, p_{t_b, gamma_b}>` in log-space."""
    ta = max(1.0, float(t_a))
    tb = max(1.0, float(t_b))
    ga = float(gamma_a)
    gb = float(gamma_b)
    tmin = min(ta, tb)
    log_num = (
        math.log(ga + 1.0)
        + math.log(gb + 1.0)
        + (ga + gb + 1.0) * math.log(tmin)
    )
    log_den = (
        math.log(ga + gb + 1.0)
        + (ga + 1.0) * math.log(ta)
        + (gb + 1.0) * math.log(tb)
    )
    return math.exp(log_num - log_den)


def solve_posthoc_ema_weights(
    snapshots: Sequence[Tuple[int, float]],
    target_step: int,
    target_sigma_rel: float,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Solve KKT least-squares reconstruction weights `sum_i w_i = 1` for target `(t_*, sigma_rel_*)`."""
    n = len(snapshots)
    if n == 0:
        raise ValueError("Cannot solve Post-hoc EMA weights with zero snapshots")
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    target_gamma = sigma_rel_to_gamma(target_sigma_rel)
    gram = np.zeros((n, n), dtype=np.float64)
    rhs_b = np.zeros(n, dtype=np.float64)
    for i, (ti, gi) in enumerate(snapshots):
        rhs_b[i] = _power_ema_inner_product(ti, gi, target_step, target_gamma)
        for j, (tj, gj) in enumerate(snapshots):
            gram[i, j] = _power_ema_inner_product(ti, gi, tj, gj)

    scale = max(1e-12, float(np.mean(np.diag(gram))))
    kkt = np.zeros((n + 1, n + 1), dtype=np.float64)
    kkt[:n, :n] = gram + (ridge * scale) * np.eye(n, dtype=np.float64)
    kkt[:n, n] = 1.0
    kkt[n, :n] = 1.0
    rhs = np.zeros(n + 1, dtype=np.float64)
    rhs[:n] = rhs_b
    rhs[n] = 1.0

    sol, _, _, _ = np.linalg.lstsq(kkt, rhs, rcond=None)
    weights = sol[:n]
    weights = weights / np.sum(weights)
    return weights


class PostHocEMASynthesizer:
    """Maintains online FP32 EMA + dual EDM2 power-function profiles & rotating snapshots."""

    def __init__(
        self,
        generator: nn.Module,
        gammas: Tuple[float, float] = (6.94, 16.97),
        online_ema_cap: float = 0.998,
        max_snapshots: int = 8,
        snapshot_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.gammas = tuple(float(g) for g in gammas)
        self.online_ema_cap = float(online_ema_cap)
        self.max_snapshots = int(max_snapshots)
        self.snapshot_dtype = snapshot_dtype
        self.step_offset: int = 0

        # Primary online FP32 EMA model used directly for periodic validation & tiled inference
        self.online_ema: nn.Module = copy.deepcopy(generator).float().eval()
        for p in self.online_ema.parameters():
            p.requires_grad_(False)

        # Dual power-function state dicts kept in CPU FP32 RAM (zero extra GPU VRAM!)
        self.power_profiles: Dict[float, Dict[str, torch.Tensor]] = {}
        base_sd = self._extract_fp32_cpu_state(generator)
        for g in self.gammas:
            self.power_profiles[g] = {k: v.clone() for k, v in base_sd.items()}

        # Metadata list of saved snapshot files: [{"step": int, "gamma": float, "path": str}]
        self.saved_records: List[Dict[str, Any]] = []

    @staticmethod
    def _extract_fp32_cpu_state(module: nn.Module) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in module.state_dict().items():
            if v.is_floating_point():
                out[k] = v.detach().to(device="cpu", dtype=torch.float32)
            else:
                out[k] = v.detach().to(device="cpu")
        return out

    @torch.no_grad()
    def update(self, generator: nn.Module, global_step: int) -> float:
        """Update online FP32 EMA on device and dual EDM2 power-function trackers on CPU."""
        t = max(1, int(global_step))
        t_eff = max(1, t + int(getattr(self, "step_offset", 0)))
        mu_online = min(self.online_ema_cap, (1.0 + t_eff) / (10.0 + t_eff))

        # 1. Online FP32 EMA update in-place on device
        ema_params = dict(self.online_ema.named_parameters())
        for name, param in generator.named_parameters():
            if name in ema_params:
                ep = ema_params[name]
                if ep.device != param.device:
                    self.online_ema.to(param.device)
                    ep = dict(self.online_ema.named_parameters())[name]
                ep.mul_(mu_online).add_(param.detach().float(), alpha=1.0 - mu_online)

        ema_bufs = dict(self.online_ema.named_buffers())
        for name, buf in generator.named_buffers():
            if name in ema_bufs:
                eb = ema_bufs[name]
                if buf.is_floating_point():
                    eb.copy_(buf.detach().float().to(eb.device))
                else:
                    eb.copy_(buf.detach().to(eb.device))

        # 2. EDM2 power-function EMA update on CPU: beta_t = (1 - 1/t)^(gamma + 1)
        src_sd = generator.state_dict()
        for gamma, prof in self.power_profiles.items():
            beta = 0.0 if t <= 1 else ((1.0 - 1.0 / float(t)) ** (gamma + 1.0))
            one_minus_beta = 1.0 - beta
            for k, src_v in src_sd.items():
                if src_v.is_floating_point():
                    sv_cpu = src_v.detach().to(device="cpu", dtype=torch.float32)
                    if beta == 0.0:
                        prof[k].copy_(sv_cpu)
                    else:
                        prof[k].mul_(beta).add_(sv_cpu, alpha=one_minus_beta)
                else:
                    prof[k] = src_v.detach().to(device="cpu").clone()
        return mu_online

    def save_snapshot(
        self,
        global_step: int,
        local_snap_dir: Path,
        drive_snap_dir: Optional[Path] = None,
    ) -> List[Path]:
        """Persist current dual power-function profiles and prune oldest beyond `max_snapshots`."""
        local_snap_dir.mkdir(parents=True, exist_ok=True)
        written: List[Path] = []
        step = max(1, int(global_step))

        for gamma, prof in self.power_profiles.items():
            g_tag = f"{gamma:.2f}".replace(".", "p")
            fname = f"ema_step_{step:06d}_g{g_tag}.pt"
            local_p = local_snap_dir / fname
            tmp_p = local_snap_dir / f".{fname}.tmp.{os.getpid()}"
            cast_sd = {
                k: (v.to(dtype=self.snapshot_dtype) if v.is_floating_point() else v)
                for k, v in prof.items()
            }
            payload = {"step": step, "gamma": float(gamma), "state_dict": cast_sd}
            torch.save(payload, tmp_p)
            os.replace(tmp_p, local_p)
            written.append(local_p)

            drive_path_str: Optional[str] = None
            if drive_snap_dir is not None:
                rec = atomic_copy_verified(
                    local_p,
                    drive_snap_dir / fname,
                    metadata={"step": step, "gamma": float(gamma)},
                )
                if rec.get("drive_backup_verified"):
                    drive_path_str = str(drive_snap_dir / fname)

            # Avoid duplicate (step, gamma) records
            self.saved_records = [
                r for r in self.saved_records
                if not (int(r["step"]) == step and abs(float(r["gamma"]) - float(gamma)) < 1e-4)
            ]
            self.saved_records.append(
                {
                    "step": step,
                    "gamma": float(gamma),
                    "local_path": str(local_p),
                    "drive_path": drive_path_str,
                }
            )

        # Keep at most `max_snapshots * len(gammas)` profile files (evenly spaced / newest kept)
        cap = max(2, self.max_snapshots * len(self.gammas))
        while len(self.saved_records) > cap:
            # Drop the second-oldest snapshot so earliest anchor + dense tail remain preserved
            drop_idx = 2 if len(self.saved_records) > 4 else 0
            dropped = self.saved_records.pop(drop_idx)
            for key in ("local_path", "drive_path"):
                p_str = dropped.get(key)
                if p_str:
                    p_obj = Path(p_str)
                    for cand in (p_obj, p_obj.with_name(p_obj.name + ".sha256.json")):
                        try:
                            if cand.is_file():
                                cand.unlink()
                        except OSError:
                            pass
        return written

    @torch.no_grad()
    def synthesize_into(
        self,
        target_generator: nn.Module,
        target_sigma_rel: float,
        target_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Reconstruct Post-hoc EMA weights for `target_sigma_rel` into `target_generator`."""
        loaded_entries: List[Tuple[int, float, Dict[str, torch.Tensor]]] = []
        for rec in self.saved_records:
            for key in ("local_path", "drive_path"):
                p_str = rec.get(key)
                if p_str and Path(p_str).is_file():
                    blob = torch.load(p_str, map_location="cpu", weights_only=False)
                    loaded_entries.append(
                        (int(blob["step"]), float(blob["gamma"]), blob["state_dict"])
                    )
                    break

        if not loaded_entries:
            # Fall back to live in-memory power profiles
            t_now = max(1, int(target_step or 1))
            for gamma, prof in self.power_profiles.items():
                loaded_entries.append((t_now, float(gamma), prof))

        t_star = int(target_step or max(e[0] for e in loaded_entries))
        meta_pairs = [(e[0], e[1]) for e in loaded_entries]
        weights = solve_posthoc_ema_weights(meta_pairs, target_step=t_star, target_sigma_rel=target_sigma_rel)

        ref_sd = target_generator.state_dict()
        device = next(target_generator.parameters()).device
        blended_sd: Dict[str, torch.Tensor] = {}
        for k, ref_tensor in ref_sd.items():
            if ref_tensor.is_floating_point():
                acc = torch.zeros_like(ref_tensor, device="cpu", dtype=torch.float32)
                for w_i, (_, _, sd_i) in zip(weights, loaded_entries):
                    acc.add_(sd_i[k].float(), alpha=float(w_i))
                blended_sd[k] = acc.to(device=device, dtype=ref_tensor.dtype)
            else:
                blended_sd[k] = loaded_entries[-1][2][k].to(device=device)

        target_generator.load_state_dict(blended_sd, strict=True)
        target_generator.eval()
        return {
            "target_sigma_rel": float(target_sigma_rel),
            "target_gamma": round(sigma_rel_to_gamma(target_sigma_rel), 4),
            "target_step": t_star,
            "num_snapshots_used": len(loaded_entries),
            "weights": [round(float(w), 6) for w in weights],
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "gammas": list(self.gammas),
            "online_ema_cap": self.online_ema_cap,
            "online_ema_state": self._extract_fp32_cpu_state(self.online_ema),
            "power_profiles": {str(g): sd for g, sd in self.power_profiles.items()},
            "saved_records": list(self.saved_records),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        device = next(self.online_ema.parameters()).device
        online_sd = {
            k: v.to(device=device) for k, v in state["online_ema_state"].items()
        }
        self.online_ema.load_state_dict(online_sd, strict=True)
        self.online_ema.eval()
        raw_profiles = state.get("power_profiles", {})
        for g in self.gammas:
            key = str(g)
            if key in raw_profiles:
                self.power_profiles[g] = {
                    k: v.detach().to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype)
                    for k, v in raw_profiles[key].items()
                }
        self.saved_records = list(state.get("saved_records", []))


# ---------------------------------------------------------------------------
# Two-Phase Atomic Checkpointing & Verified Cross-Account Resume (#178, CASE-020/032)
# ---------------------------------------------------------------------------


class TwoPhaseAtomicCheckpointer:
    """3-slot (`last`, `prev`, `best`) two-phase atomic checkpointer into `shared_runs/<job_id>/`."""

    def __init__(
        self,
        local_work_dir: Union[str, Path],
        drive_run_dir: Optional[Union[str, Path]],
        config_fingerprint: str,
    ) -> None:
        self.local_work_dir = Path(local_work_dir)
        self.local_ckpt_dir = self.local_work_dir / "checkpoints"
        self.local_snap_dir = self.local_work_dir / "ema_snapshots"
        self.local_ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.local_snap_dir.mkdir(parents=True, exist_ok=True)

        self.drive_run_dir = Path(drive_run_dir) if drive_run_dir is not None else None
        self.drive_ckpt_dir = (self.drive_run_dir / "checkpoints") if self.drive_run_dir else None
        self.drive_snap_dir = (self.drive_run_dir / "ema_snapshots") if self.drive_run_dir else None
        self.config_fingerprint = str(config_fingerprint)

    @staticmethod
    def _rotate_last_to_prev(ckpt_dir: Path) -> None:
        last_p = ckpt_dir / "last_checkpoint.pth"
        last_side = ckpt_dir / "last_checkpoint.pth.sha256.json"
        prev_p = ckpt_dir / "prev_checkpoint.pth"
        prev_side = ckpt_dir / "prev_checkpoint.pth.sha256.json"
        if last_p.is_file():
            shutil.copy2(last_p, prev_p)
            if last_side.is_file():
                meta = json.loads(last_side.read_text(encoding="utf-8"))
                meta["drive_path"] = str(prev_p)
                atomic_write_json(prev_side, meta)

    def save(
        self,
        payload: Dict[str, Any],
        is_best: bool = False,
        tag: str = "periodic",
    ) -> Dict[str, Any]:
        """Execute Phase 1 (local NVMe atomic save) + Phase 2 (3-slot Drive atomic publish)."""
        payload = dict(payload)
        payload["format_version"] = FORMAT_VERSION
        payload["config_fingerprint"] = self.config_fingerprint
        payload["saved_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload["save_tag"] = tag

        # Rotate existing local last -> prev before replacing last
        self._rotate_last_to_prev(self.local_ckpt_dir)

        # Phase 1: Write local temp -> fsync -> SHA256 -> atomic replace
        local_last = self.local_ckpt_dir / "last_checkpoint.pth"
        local_tmp = self.local_ckpt_dir / f".last_checkpoint.pth.tmp.{os.getpid()}"
        with local_tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        local_sha = compute_file_sha256(local_tmp)
        local_bytes = local_tmp.stat().st_size
        os.replace(local_tmp, local_last)

        meta = {
            "step": int(payload.get("global_step", 0)),
            "epoch": int(payload.get("epoch", 0)),
            "config_fingerprint": self.config_fingerprint,
            "tag": tag,
        }
        atomic_write_json(
            local_last.with_name(local_last.name + ".sha256.json"),
            {
                "local_path": str(local_last),
                "drive_path": str(local_last),
                "bytes": local_bytes,
                "sha256": local_sha,
                "local_verified": True,
                "drive_backup_verified": True,
                "metadata": meta,
            },
        )

        if is_best:
            local_best = self.local_ckpt_dir / "best_checkpoint.pth"
            atomic_copy_verified(local_last, local_best, metadata={**meta, "is_best": True})

        # Phase 2: Atomic copy to Google Drive shared_runs/<job_id>/checkpoints/
        drive_receipt: Dict[str, Any] = {"drive_backup_verified": False}
        if self.drive_ckpt_dir is not None:
            try:
                self.drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
                self._rotate_last_to_prev(self.drive_ckpt_dir)
            except OSError:
                pass
            drive_receipt = atomic_copy_verified(
                local_last,
                self.drive_ckpt_dir / "last_checkpoint.pth",
                metadata=meta,
            )
            if is_best:
                atomic_copy_verified(
                    local_last,
                    self.drive_ckpt_dir / "best_checkpoint.pth",
                    metadata={**meta, "is_best": True},
                )

        return {
            "local_path": str(local_last),
            "sha256": local_sha,
            "bytes": local_bytes,
            "drive_backup_verified": bool(drive_receipt.get("drive_backup_verified", False)),
            "drive_error": drive_receipt.get("drive_error"),
        }

    def verify_checkpoint_file(self, ckpt_path: Path) -> Tuple[bool, str]:
        """Verify checkpoint existence, SHA256 sidecar match, and `config_fingerprint`."""
        if not ckpt_path.is_file() or ckpt_path.stat().st_size <= 0:
            return False, f"missing_or_empty:{ckpt_path}"
        sidecar = ckpt_path.with_name(ckpt_path.name + ".sha256.json")
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                expected_bytes = int(meta.get("bytes", -1))
                expected_sha = str(meta.get("sha256", ""))
                if expected_bytes != ckpt_path.stat().st_size:
                    return False, f"size_mismatch:{ckpt_path.stat().st_size}!={expected_bytes}"
                actual_sha = compute_file_sha256(ckpt_path)
                if expected_sha and actual_sha != expected_sha:
                    return False, f"sha256_mismatch:{actual_sha}!={expected_sha}"
                fp = (meta.get("metadata") or {}).get("config_fingerprint")
                if fp and fp != self.config_fingerprint:
                    return False, f"fingerprint_mismatch:{fp}!={self.config_fingerprint}"
            except Exception as exc:
                return False, f"sidecar_corrupt:{exc}"
        return True, "ok"

    def resolve_and_load_resume(
        self,
        explicit_resume_path: Optional[Union[str, Path]] = None,
    ) -> Optional[Tuple[Dict[str, Any], Path]]:
        """Locate and load the newest verified checkpoint (`CTUP_RESUME_CKPT` -> `last` -> `prev`)."""
        candidates: List[Path] = []
        env_ckpt = os.environ.get("CTUP_RESUME_CKPT", "").strip()
        if explicit_resume_path:
            candidates.append(Path(explicit_resume_path))
        if env_ckpt:
            candidates.append(Path(env_ckpt))
        if self.drive_ckpt_dir is not None:
            candidates.extend(
                [
                    self.drive_ckpt_dir / "last_checkpoint.pth",
                    self.drive_ckpt_dir / "prev_checkpoint.pth",
                ]
            )
        candidates.extend(
            [
                self.local_ckpt_dir / "last_checkpoint.pth",
                self.local_ckpt_dir / "prev_checkpoint.pth",
            ]
        )

        seen: set[str] = set()
        errors: List[str] = []
        for cand in candidates:
            key = str(cand)
            if key in seen:
                continue
            seen.add(key)
            ok, reason = self.verify_checkpoint_file(cand)
            if not ok:
                errors.append(f"{cand.name}:{reason}")
                continue
            try:
                blob = torch.load(cand, map_location="cpu", weights_only=False)
            except Exception as exc:
                errors.append(f"{cand.name}:torch_load_err:{exc}")
                continue
            if blob.get("format_version") != FORMAT_VERSION:
                errors.append(f"{cand.name}:bad_format:{blob.get('format_version')}")
                continue
            if blob.get("config_fingerprint") != self.config_fingerprint:
                if explicit_resume_path and cand == Path(explicit_resume_path):
                    raise ValueError(
                        f"Resume checkpoint fingerprint mismatch (CASE-032): "
                        f"{blob.get('config_fingerprint')} != {self.config_fingerprint}"
                    )
                errors.append(f"{cand.name}:blob_fingerprint_mismatch")
                continue
            return blob, cand

        if explicit_resume_path and Path(explicit_resume_path).exists():
            raise ValueError(
                f"Explicit resume checkpoint failed verification: {explicit_resume_path} ({errors})"
            )
        return None


# ---------------------------------------------------------------------------
# Hardware-Aware LR Schedule, RNG State & Slot C Training Loop
# ---------------------------------------------------------------------------


@dataclass
class SlotCEngineConfig:
    """Unified configuration for Slot C training, periodic 7-gate eval, EMA & failover."""

    job_id: str = "slot_c_smoke"
    slot: str = "slot_c"
    method_name: str = "stego_dcl_beerlambert"
    magnification: str = "10X"  # Strictly isolated: "10X" or "4X"
    patch_size: int = 512
    batch_size: int = 4
    grad_accum_steps: int = 2
    max_steps: int = 20_000
    warmup_steps: int = 500
    lr_g: float = 1.0e-4
    lr_d: float = 1.8e-4
    min_lr_g: float = 5.0e-6
    betas_g: Tuple[float, float] = (0.0, 0.99)
    betas_d: Tuple[float, float] = (0.0, 0.99)
    weight_decay: float = 1.0e-4
    grad_clip_norm: float = 2.0
    amp_mode: str = "auto"  # "auto" | "bf16" | "fp32" | "fp16"
    eval_every_steps: int = 1_000
    early_panel_steps: Tuple[int, ...] = (50, 200, 500)
    ckpt_every_steps: int = 1_000
    ckpt_every_seconds: float = 900.0  # 15 minutes (CASE-032)
    ema_snapshot_every_steps: int = 2_000
    posthoc_sigma_sweep: Tuple[float, ...] = (0.03, 0.05, 0.08, 0.12, 0.18)
    early_stop_min_steps: int = 8_000
    early_stop_patience_evals: int = 5
    max_wall_time_sec: float = 0.0  # >0 reserves eval budget automatically (CASE-023)
    eval_reserve_fraction: float = 0.18
    min_eval_reserve_sec: float = 120.0
    local_work_dir: str = "/content/ctup_work/slot_c"
    drive_run_dir: Optional[str] = None
    manifest_path: str = str(DEFAULT_MANIFEST_PATH)
    seed: int = 2026
    model_kwargs: Dict[str, Any] = field(default_factory=dict)


def detect_precision_mode(requested: str, device: torch.device) -> Tuple[str, Optional[torch.dtype], bool]:
    """Resolve safe precision mode `(mode_name, autocast_dtype, use_grad_scaler)` (CASE-024/034)."""
    req = (requested or "auto").lower()
    if device.type != "cuda" or not torch.cuda.is_available():
        return "fp32", None, False

    bf16_ok = bool(torch.cuda.is_bf16_supported())
    if req == "auto":
        if bf16_ok:
            return "bf16", torch.bfloat16, False
        # Turing T4 (cc 7.5): default to rock-solid FP32 for physics/GAN stability (CASE-024)
        return "fp32", None, False
    if req == "bf16":
        if bf16_ok:
            return "bf16", torch.bfloat16, False
        return "fp32", None, False
    if req == "fp16":
        return "fp16", torch.float16, True
    return "fp32", None, False


def compute_scheduled_lr(
    step: int,
    max_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    flat_fraction: float = 0.50,
) -> float:
    """Linear warmup -> flat peak until `flat_fraction * max_steps` -> smooth cosine decay."""
    s = max(0, int(step))
    total = max(1, int(max_steps))
    warm = max(1, min(int(warmup_steps), total // 2 if total > 4 else 1))
    if s < warm:
        return float(base_lr) * float(s + 1) / float(warm)
    flat_end = max(warm, int(total * flat_fraction))
    if s <= flat_end or total <= flat_end:
        return float(base_lr)
    progress = min(1.0, float(s - flat_end) / float(max(1, total - flat_end)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr) + (float(base_lr) - float(min_lr)) * cosine


def _capture_rng_states() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(state: Dict[str, Any]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state["torch_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


class SlotCTrainer:
    """Method-agnostic Slot C training, checkpointing, Post-hoc EMA & 7-gate VAL runner."""

    def __init__(
        self,
        config: SlotCEngineConfig,
        model: nn.Module,
        train_loader: Iterable[Dict[str, Any]],
        val_eval_fn: Optional[Callable[[nn.Module, int, Path], Dict[str, Any]]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if str(config.magnification).upper() not in ("4X", "10X"):
            raise ValueError(f"magnification must be '4X' or '10X', got {config.magnification!r}")
        self.cfg = config
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.precision_name, self.amp_dtype, self.use_scaler = detect_precision_mode(
            config.amp_mode, self.device
        )

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_eval_fn = val_eval_fn

        # Split generator vs discriminator parameter groups cleanly
        gen_mod = (
            self.model.generator_module()
            if hasattr(self.model, "generator_module")
            else self.model
        )
        self.has_disc = bool(getattr(self.model, "has_discriminator", False))
        gen_param_ids = {id(p) for p in gen_mod.parameters()}

        if hasattr(self.model, "generator_parameters"):
            g_params = [p for p in self.model.generator_parameters() if p.requires_grad]
        else:
            g_params = [p for p in gen_mod.parameters() if p.requires_grad]

        if not g_params:
            raise ValueError("Model exposed zero trainable generator parameters")

        self.opt_g = torch.optim.AdamW(
            g_params,
            lr=self.cfg.lr_g,
            betas=self.cfg.betas_g,
            weight_decay=self.cfg.weight_decay,
        )

        self.opt_d: Optional[torch.optim.Optimizer] = None
        if self.has_disc:
            if hasattr(self.model, "discriminator_parameters"):
                d_params = [p for p in self.model.discriminator_parameters() if p.requires_grad]
            else:
                d_params = [
                    p for p in self.model.parameters()
                    if p.requires_grad and id(p) not in gen_param_ids
                ]
            if d_params:
                self.opt_d = torch.optim.AdamW(
                    d_params,
                    lr=self.cfg.lr_d,
                    betas=self.cfg.betas_d,
                    weight_decay=self.cfg.weight_decay,
                )
            else:
                self.has_disc = False

        self.scaler_g = torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        self.scaler_d = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

        self.ema = PostHocEMASynthesizer(generator=gen_mod)

        self.local_work_dir = Path(self.cfg.local_work_dir)
        self.local_work_dir.mkdir(parents=True, exist_ok=True)
        env_drive_dir = os.environ.get("CTUP_RUN_DRIVE_DIR", "").strip()
        resolved_drive = self.cfg.drive_run_dir or (env_drive_dir if env_drive_dir else None)
        self.drive_run_dir = Path(resolved_drive) if resolved_drive else None
        if self.drive_run_dir is not None:
            self.drive_run_dir.mkdir(parents=True, exist_ok=True)

        self.fingerprint = compute_config_fingerprint(
            asdict(self.cfg), manifest_path=self.cfg.manifest_path
        )
        self.checkpointer = TwoPhaseAtomicCheckpointer(
            local_work_dir=self.local_work_dir,
            drive_run_dir=self.drive_run_dir,
            config_fingerprint=self.fingerprint,
        )

        # Mutable training state
        self.global_step: int = 0
        self.epoch: int = 1
        self.dataset_cursor: int = 0
        self.best_gates_passed: int = -1
        self.best_j_rank: float = float("inf")
        self.best_step: int = 0
        self.no_improve_evals: int = 0
        self.history: Dict[str, Any] = {
            "job_id": self.cfg.job_id,
            "slot": self.cfg.slot,
            "method_name": self.cfg.method_name,
            "magnification": self.cfg.magnification,
            "precision": self.precision_name,
            "config_fingerprint": self.fingerprint,
            "train_steps": [],
            "val_evaluations": [],
            "posthoc_ema_sweep": [],
        }
        self._preempt_requested: bool = False

    def _build_checkpoint_payload(self) -> Dict[str, Any]:
        return {
            "job_id": self.cfg.job_id,
            "slot": self.cfg.slot,
            "method_name": self.cfg.method_name,
            "magnification": self.cfg.magnification,
            "precision": self.precision_name,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "dataset_cursor": self.dataset_cursor,
            "best_gates_passed": self.best_gates_passed,
            "best_j_rank": self.best_j_rank,
            "best_step": self.best_step,
            "no_improve_evals": self.no_improve_evals,
            "model_state": self.model.state_dict(),
            "opt_g_state": self.opt_g.state_dict(),
            "opt_d_state": self.opt_d.state_dict() if self.opt_d is not None else None,
            "scaler_g_state": self.scaler_g.state_dict() if self.use_scaler else None,
            "scaler_d_state": self.scaler_d.state_dict() if self.use_scaler else None,
            "ema_state": self.ema.state_dict(),
            "history": self.history,
            "rng_states": _capture_rng_states(),
        }

    def try_resume(self, explicit_resume_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """Restore full state if a verified atomic checkpoint exists."""
        res = self.checkpointer.resolve_and_load_resume(explicit_resume_path)
        if res is None:
            return None
        blob, loaded_path = res
        self.model.load_state_dict(blob["model_state"], strict=True)
        self.opt_g.load_state_dict(blob["opt_g_state"])
        if self.opt_d is not None and blob.get("opt_d_state") is not None:
            self.opt_d.load_state_dict(blob["opt_d_state"])
        if self.use_scaler and blob.get("scaler_g_state") is not None:
            self.scaler_g.load_state_dict(blob["scaler_g_state"])
        if self.use_scaler and blob.get("scaler_d_state") is not None:
            self.scaler_d.load_state_dict(blob["scaler_d_state"])
        if blob.get("ema_state") is not None:
            self.ema.load_state_dict(blob["ema_state"])

        self.epoch = int(blob.get("epoch", 1))
        self.global_step = int(blob.get("global_step", 0))
        self.dataset_cursor = int(blob.get("dataset_cursor", 0))
        self.best_gates_passed = int(blob.get("best_gates_passed", -1))
        self.best_j_rank = float(blob.get("best_j_rank", float("inf")))
        self.best_step = int(blob.get("best_step", 0))
        self.no_improve_evals = int(blob.get("no_improve_evals", 0))
        if isinstance(blob.get("history"), dict):
            self.history = blob["history"]
        _restore_rng_states(blob.get("rng_states", {}))
        return loaded_path

    def _move_batch(self, raw_batch: Dict[str, Any]) -> Dict[str, Any]:
        moved: Dict[str, Any] = {}
        for k, v in raw_batch.items():
            if isinstance(v, torch.Tensor):
                moved[k] = v.to(self.device, non_blocking=True)
            else:
                moved[k] = v
        # Hard guard: never accept a batch leaking from the sealed TEST split (#181/#182)
        b_split = moved.get("split")
        if isinstance(b_split, str) and b_split.lower() == "test":
            raise PermissionError("TEST split batch detected inside training loop (#181/#182)!")
        if isinstance(b_split, (list, tuple)) and any(str(s).lower() == "test" for s in b_split):
            raise PermissionError("TEST split batch detected inside training loop (#181/#182)!")
        return moved

    def _set_step_lrs(self) -> Tuple[float, float]:
        lr_g = compute_scheduled_lr(
            self.global_step,
            self.cfg.max_steps,
            self.cfg.lr_g,
            self.cfg.min_lr_g,
            self.cfg.warmup_steps,
        )
        for pg in self.opt_g.param_groups:
            scale = float(pg.get("lr_scale", 1.0))
            pg["lr"] = lr_g * scale

        lr_d = 0.0
        if self.opt_d is not None:
            ratio = self.cfg.lr_d / max(1e-12, self.cfg.lr_g)
            lr_d = lr_g * ratio
            for pg in self.opt_d.param_groups:
                pg["lr"] = lr_d
        return lr_g, lr_d

    def _sync_metrics_json(self) -> None:
        local_m = self.local_work_dir / "metrics.json"
        atomic_write_json(local_m, self.history)
        if self.drive_run_dir is not None:
            atomic_copy_verified(local_m, self.drive_run_dir / "metrics.json")

    def _is_better_val(self, val_report: Dict[str, Any]) -> bool:
        gates_dict = val_report.get("gates_7", {})
        gates_passed = sum(1 for v in gates_dict.values() if bool(v))
        j_rank = float(val_report.get("j_rank", float("inf")))
        if not math.isfinite(j_rank):
            j_rank = 1e9

        # Lexicographic priority: all 7 gates passed beats partial pass; among ties, lower J_rank wins
        if gates_passed > self.best_gates_passed:
            return True
        if gates_passed == self.best_gates_passed and j_rank < self.best_j_rank - 1e-6:
            return True
        return False

    def _publish_staged_val_preds(self, step: int, tag_suffix: str = "") -> Optional[Tuple[str, int]]:
        """Publish staged Full-FOV VAL prediction PNGs to `shared_runs/<job>/val_preds/step_<N>/` (#242)."""
        stage_dir = self.local_work_dir / "_val_preds_stage"
        if not stage_dir.is_dir() or self.drive_run_dir is None:
            return None
        pngs = sorted(p for p in stage_dir.rglob("*.png") if p.is_file())
        if not pngs:
            return None
        folder_name = f"step_{int(step):06d}{tag_suffix}"
        dst_root = self.drive_run_dir / "val_preds" / folder_name
        dst_root.mkdir(parents=True, exist_ok=True)
        copied = 0
        for p in pngs:
            rel = p.relative_to(stage_dir)
            dst_p = dst_root / rel
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = dst_p.parent / f".{dst_p.name}.tmp.{os.getpid()}"
            shutil.copy2(p, tmp_p)
            os.replace(tmp_p, dst_p)
            copied += 1
        man_p = stage_dir / "val_preds_manifest.json"
        if man_p.is_file():
            atomic_copy_verified(man_p, dst_root / "val_preds_manifest.json")
        print(
            f"[slot_c][VAL_PREDS] Exported {copied} Full-FOV PNGs -> {dst_root}",
            flush=True,
        )
        return str(dst_root), copied

    def run_validation(self, tag: str = "periodic") -> Dict[str, Any]:
        """Run 7-gate `CTU_P-EVAL v1.0` validation on `self.ema.online_ema` and sync artifacts."""
        if self.val_eval_fn is None:
            return {}
        panel_dir = self.local_work_dir / "panels"
        panel_dir.mkdir(parents=True, exist_ok=True)
        panel_name = f"panel_step_{self.global_step:06d}.png"
        local_panel = panel_dir / panel_name

        self.ema.online_ema.to(self.device).eval()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        lock_fp = None
        try:
            colab_jobs_root = Path("/content/ctup_jobs")
            if self.device.type == "cuda" and colab_jobs_root.is_dir():
                import fcntl

                lock_fp = (colab_jobs_root / ".slot_c_val_gpu.lock").open("a+")
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
                torch.cuda.empty_cache()
            report = dict(self.val_eval_fn(self.ema.online_ema, self.global_step, local_panel))
        finally:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if lock_fp is not None:
                try:
                    import fcntl

                    fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_fp.close()
        report["step"] = self.global_step
        report["epoch"] = self.epoch
        report["tag"] = tag
        report["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        if local_panel.is_file() and self.drive_run_dir is not None:
            atomic_copy_verified(
                local_panel,
                self.drive_run_dir / "panels" / panel_name,
                metadata={"step": self.global_step, "tag": tag},
            )

        improved = self._is_better_val(report)
        gates_dict = report.get("gates_7", {})
        gates_passed = sum(1 for v in gates_dict.values() if bool(v))
        j_rank = float(report.get("j_rank", float("inf")))
        if improved:
            self.best_gates_passed = gates_passed
            self.best_j_rank = j_rank if math.isfinite(j_rank) else self.best_j_rank
            self.best_step = self.global_step
            self.no_improve_evals = 0
        else:
            self.no_improve_evals += 1

        report["is_best"] = improved
        has_any_drive_preds = (
            self.drive_run_dir is not None
            and (self.drive_run_dir / "val_preds").is_dir()
            and any((self.drive_run_dir / "val_preds").glob("step_*"))
        )
        if improved or not has_any_drive_preds:
            pub = self._publish_staged_val_preds(self.global_step)
            if pub is not None:
                report["val_preds_drive_dir"] = pub[0]
                report["val_preds_count"] = pub[1]
        self.history["val_evaluations"].append(report)
        self._sync_metrics_json()
        self.checkpointer.save(self._build_checkpoint_payload(), is_best=improved, tag=f"val_{tag}")
        return report

    def run_posthoc_ema_sweep(self) -> Optional[Dict[str, Any]]:
        """Evaluate candidate `sigma_rel` widths on `val` using saved power-EMA snapshots (0 GPU train!)."""
        if self.val_eval_fn is None or not self.cfg.posthoc_sigma_sweep:
            return None
        gen_template = copy.deepcopy(self.ema.online_ema).to(self.device).eval()
        best_sigma_report: Optional[Dict[str, Any]] = None

        for sigma_rel in self.cfg.posthoc_sigma_sweep:
            synth_meta = self.ema.synthesize_into(
                gen_template,
                target_sigma_rel=float(sigma_rel),
                target_step=max(1, self.global_step),
            )
            panel_p = (
                self.local_work_dir
                / "panels"
                / f"panel_posthoc_s{int(round(sigma_rel * 1000)):03d}_step_{self.global_step:06d}.png"
            )
            rep = dict(self.val_eval_fn(gen_template, self.global_step, panel_p))
            rep["posthoc_ema"] = synth_meta
            self.history["posthoc_ema_sweep"].append(rep)

            if self._is_better_val(rep):
                gates_dict = rep.get("gates_7", {})
                self.best_gates_passed = sum(1 for v in gates_dict.values() if bool(v))
                self.best_j_rank = float(rep.get("j_rank", self.best_j_rank))
                self.best_step = self.global_step
                best_sigma_report = rep
                # Promote winning Post-hoc EMA weights into online_ema & best_checkpoint.pth!
                self.ema.online_ema.load_state_dict(gen_template.state_dict(), strict=True)
                pub = self._publish_staged_val_preds(self.global_step)
                if pub is not None:
                    rep["val_preds_drive_dir"] = pub[0]
                    rep["val_preds_count"] = pub[1]
                if panel_p.is_file() and self.drive_run_dir is not None:
                    atomic_copy_verified(panel_p, self.drive_run_dir / "panels" / panel_p.name)
                self.checkpointer.save(
                    self._build_checkpoint_payload(),
                    is_best=True,
                    tag=f"posthoc_ema_s{sigma_rel:.3f}",
                )

        self._sync_metrics_json()
        return best_sigma_report

    def train(self, resume_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """Execute full resumable training loop with time-budget reserve & atomic completion."""
        t_start = time.time()
        last_ckpt_wall = t_start

        # Install graceful preemption trap for SIGTERM / SIGINT
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _handle_preempt(signum: int, _frame: Any) -> None:
            self._preempt_requested = True

        try:
            signal.signal(signal.SIGTERM, _handle_preempt)
            signal.signal(signal.SIGINT, _handle_preempt)
        except ValueError:
            pass  # Non-main thread in unit tests

        try:
            resumed_from = self.try_resume(resume_path)
            if resumed_from is not None:
                self.history["resumed_from"] = str(resumed_from)

            atomic_write_json(self.local_work_dir / "config.json", asdict(self.cfg))
            if self.drive_run_dir is not None:
                atomic_copy_verified(
                    self.local_work_dir / "config.json", self.drive_run_dir / "config.json"
                )

            # Calculate train deadline leaving dedicated time reserve for final VAL + panel (CASE-023)
            train_deadline: Optional[float] = None
            if self.cfg.max_wall_time_sec > 0.0:
                reserve = max(
                    min(self.cfg.min_eval_reserve_sec, 0.40 * self.cfg.max_wall_time_sec),
                    self.cfg.eval_reserve_fraction * self.cfg.max_wall_time_sec,
                )
                train_deadline = t_start + max(5.0, self.cfg.max_wall_time_sec - reserve)

            accum = max(1, int(self.cfg.grad_accum_steps))
            stop_reason = "max_steps_reached"

            while self.global_step < self.cfg.max_steps:
                if hasattr(self.train_loader, "dataset"):
                    if hasattr(self.train_loader.dataset, "set_epoch"):
                        self.train_loader.dataset.set_epoch(self.epoch)
                    if hasattr(self.train_loader.dataset, "_skip_before_sample_idx"):
                        bs = int(getattr(self.train_loader, "batch_size", self.cfg.batch_size) or self.cfg.batch_size)
                        self.train_loader.dataset._skip_before_sample_idx = max(0, int(self.dataset_cursor) * bs)

                self.model.train()
                self.opt_g.zero_grad(set_to_none=True)
                if self.opt_d is not None:
                    self.opt_d.zero_grad(set_to_none=True)

                micro_idx = 0
                has_scaled_g = False
                has_scaled_d = False
                accum_logs: Dict[str, float] = {}

                for batch_idx, raw_batch in enumerate(self.train_loader):
                    if batch_idx < self.dataset_cursor or (
                        isinstance(raw_batch, dict) and "_skipped_cursor" in raw_batch
                    ):
                        continue

                    if self._preempt_requested:
                        stop_reason = "preempted_signal"
                        break
                    if train_deadline is not None and time.time() >= train_deadline:
                        stop_reason = "wall_time_budget_reserved_for_eval"
                        break

                    batch = self._move_batch(raw_batch)
                    lr_g, lr_d = self._set_step_lrs()

                    # 1. Optional Discriminator update (FP32 head/loss inside model, CASE-035)
                    if self.has_disc and self.opt_d is not None and hasattr(
                        self.model, "compute_discriminator_step"
                    ):
                        loss_d, d_logs = self.model.compute_discriminator_step(
                            batch, self.global_step + 1, self.amp_dtype
                        )
                        if loss_d is not None:
                            if not torch.isfinite(loss_d):
                                raise FloatingPointError(
                                    f"Non-finite discriminator loss at step {self.global_step + 1}: {loss_d.item()}"
                                )
                            scaled_d = loss_d / float(accum)
                            if self.use_scaler:
                                self.scaler_d.scale(scaled_d).backward()
                                has_scaled_d = True
                            else:
                                scaled_d.backward()
                        for k, v in d_logs.items():
                            accum_logs[k] = accum_logs.get(k, 0.0) + float(v) / float(accum)

                    # 2. Generator update (freeze discriminator params across G forward+backward as engine-level invariant!)
                    disc_params = list(self.model.discriminator_parameters()) if self.has_disc and hasattr(self.model, "discriminator_parameters") else []
                    prev_disc_req = [p.requires_grad for p in disc_params]
                    for p in disc_params:
                        p.requires_grad_(False)
                    try:
                        loss_g, g_logs = self.model.compute_generator_step(
                            batch, self.global_step + 1, self.amp_dtype
                        )
                        if not torch.isfinite(loss_g):
                            raise FloatingPointError(
                                f"Non-finite generator loss at step {self.global_step + 1}: {loss_g.item()}"
                            )
                        scaled_g = loss_g / float(accum)
                        if self.use_scaler:
                            self.scaler_g.scale(scaled_g).backward()
                            has_scaled_g = True
                        else:
                            scaled_g.backward()
                    finally:
                        for p, req in zip(disc_params, prev_disc_req):
                            p.requires_grad_(req)

                    for k, v in g_logs.items():
                        accum_logs[k] = accum_logs.get(k, 0.0) + float(v) / float(accum)

                    micro_idx += 1
                    self.dataset_cursor = batch_idx + 1

                    if micro_idx < accum:
                        continue

                    # Optimizer step across accumulated microbatches (with CASE-034 `has_scaled` guard)
                    if self.opt_d is not None and self.has_disc:
                        if self.use_scaler:
                            if has_scaled_d:
                                self.scaler_d.unscale_(self.opt_d)
                                nn.utils.clip_grad_norm_(
                                    [p for pg in self.opt_d.param_groups for p in pg["params"]],
                                    self.cfg.grad_clip_norm,
                                )
                                self.scaler_d.step(self.opt_d)
                                self.scaler_d.update()
                        else:
                            nn.utils.clip_grad_norm_(
                                [p for pg in self.opt_d.param_groups for p in pg["params"]],
                                self.cfg.grad_clip_norm,
                            )
                            self.opt_d.step()
                        self.opt_d.zero_grad(set_to_none=True)

                    if self.use_scaler:
                        if has_scaled_g:
                            self.scaler_g.unscale_(self.opt_g)
                            nn.utils.clip_grad_norm_(
                                [p for pg in self.opt_g.param_groups for p in pg["params"]],
                                self.cfg.grad_clip_norm,
                            )
                            self.scaler_g.step(self.opt_g)
                            self.scaler_g.update()
                    else:
                        nn.utils.clip_grad_norm_(
                            [p for pg in self.opt_g.param_groups for p in pg["params"]],
                            self.cfg.grad_clip_norm,
                        )
                        self.opt_g.step()
                    self.opt_g.zero_grad(set_to_none=True)

                    self.global_step += 1
                    gen_mod = (
                        self.model.generator_module()
                        if hasattr(self.model, "generator_module")
                        else self.model
                    )
                    mu_ema = self.ema.update(gen_mod, self.global_step)

                    step_rec = {
                        "step": self.global_step,
                        "epoch": self.epoch,
                        "lr_g": round(lr_g, 8),
                        "lr_d": round(lr_d, 8),
                        "ema_mu": round(mu_ema, 6),
                        **{k: round(v, 5) for k, v in accum_logs.items()},
                    }
                    self.history["train_steps"].append(step_rec)
                    if len(self.history["train_steps"]) > 2_000:
                        self.history["train_steps"] = self.history["train_steps"][-2_000:]

                    micro_idx = 0
                    has_scaled_g = False
                    has_scaled_d = False
                    accum_logs = {}

                    # Periodic Post-hoc EMA snapshot
                    if (
                        self.cfg.ema_snapshot_every_steps > 0
                        and self.global_step % self.cfg.ema_snapshot_every_steps == 0
                    ):
                        self.ema.save_snapshot(
                            self.global_step,
                            self.checkpointer.local_snap_dir,
                            self.checkpointer.drive_snap_dir,
                        )

                    # Early Vision Gate / periodic 7-gate VAL evaluation
                    should_eval = (
                        self.global_step in self.cfg.early_panel_steps
                        or (
                            self.cfg.eval_every_steps > 0
                            and self.global_step % self.cfg.eval_every_steps == 0
                        )
                    )
                    if should_eval and self.val_eval_fn is not None:
                        val_rep = self.run_validation(
                            tag="early_gate"
                            if self.global_step in self.cfg.early_panel_steps
                            else "periodic"
                        )
                        self.model.train()
                        last_ckpt_wall = time.time()

                        # Emergency stop on catastrophic Turing stripe explosion (> 4.0 x2)
                        evals = self.history["val_evaluations"]
                        if len(evals) >= 2:
                            a1 = float(evals[-1].get("spectral_anisotropy_ratio", 1.0))
                            a2 = float(evals[-2].get("spectral_anisotropy_ratio", 1.0))
                            if a1 > 6.0 and a2 > 6.0 and self.global_step >= 1_000:
                                stop_reason = "emergency_fft_anisotropy_veto"
                                break

                        if (
                            self.global_step >= self.cfg.early_stop_min_steps
                            and self.no_improve_evals >= self.cfg.early_stop_patience_evals
                        ):
                            stop_reason = "early_stopping_patience"
                            break

                    # Periodic atomic checkpoint by step or 15-min wall clock (CASE-032)
                    now = time.time()
                    if (
                        self.cfg.ckpt_every_steps > 0
                        and self.global_step % self.cfg.ckpt_every_steps == 0
                    ) or (
                        self.cfg.ckpt_every_seconds > 0
                        and (now - last_ckpt_wall) >= self.cfg.ckpt_every_seconds
                    ):
                        self._sync_metrics_json()
                        self.checkpointer.save(self._build_checkpoint_payload(), tag="periodic_ckpt")
                        last_ckpt_wall = now

                    if self.global_step >= self.cfg.max_steps:
                        stop_reason = "max_steps_reached"
                        break

                if stop_reason != "max_steps_reached" or self.global_step >= self.cfg.max_steps:
                    if stop_reason != "max_steps_reached" or self.global_step >= self.cfg.max_steps:
                        if self._preempt_requested or (
                            train_deadline is not None and time.time() >= train_deadline
                        ):
                            break
                        if stop_reason in (
                            "emergency_fft_anisotropy_veto",
                            "early_stopping_patience",
                        ):
                            break
                        if self.global_step >= self.cfg.max_steps:
                            break

                self.epoch += 1
                self.dataset_cursor = 0

            # If preempted via SIGTERM/SIGINT, flush emergency checkpoint immediately and exit
            if self._preempt_requested:
                self._sync_metrics_json()
                ckpt_rec = self.checkpointer.save(
                    self._build_checkpoint_payload(), tag="emergency_preempt"
                )
                return {
                    "status": "PREEMPTED",
                    "stop_reason": stop_reason,
                    "global_step": self.global_step,
                    "epoch": self.epoch,
                    "checkpoint": ckpt_rec,
                }

            # Save final power-EMA snapshot, run final VAL + Post-hoc EMA sweep (CASE-023)
            self.ema.save_snapshot(
                max(1, self.global_step),
                self.checkpointer.local_snap_dir,
                self.checkpointer.drive_snap_dir,
            )
            final_val: Dict[str, Any] = {}
            if self.val_eval_fn is not None:
                already_evaled = any(
                    int(e.get("step", -1)) == self.global_step
                    for e in self.history["val_evaluations"]
                )
                if not already_evaled:
                    final_val = self.run_validation(tag="final")
                elif self.history["val_evaluations"]:
                    final_val = self.history["val_evaluations"][-1]
                posthoc_best = self.run_posthoc_ema_sweep()
                if posthoc_best is not None:
                    final_val = posthoc_best

            final_ckpt = self.checkpointer.save(
                self._build_checkpoint_payload(), is_best=False, tag="final_ckpt"
            )
            self._sync_metrics_json()

            summary = {
                "status": "COMPLETED",
                "job_id": self.cfg.job_id,
                "slot": self.cfg.slot,
                "method_name": self.cfg.method_name,
                "magnification": self.cfg.magnification,
                "precision": self.precision_name,
                "stop_reason": stop_reason,
                "global_step": self.global_step,
                "epoch": self.epoch,
                "best_step": self.best_step,
                "best_gates_passed": self.best_gates_passed,
                "best_j_rank": self.best_j_rank,
                "validation_predictions": int(final_val.get("n_pred_images", len(self.history["val_evaluations"]))),
                "elapsed_sec": round(time.time() - t_start, 2),
                "last_checkpoint_sha256": final_ckpt["sha256"],
                "drive_backup_verified": final_ckpt["drive_backup_verified"],
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            # Write COMPLETED.json strictly LAST after all checkpoints & panels are flushed (CASE-020)
            atomic_write_json(self.local_work_dir / "COMPLETED.json", summary)
            if self.drive_run_dir is not None:
                atomic_copy_verified(
                    self.local_work_dir / "COMPLETED.json",
                    self.drive_run_dir / "COMPLETED.json",
                )
            return summary
        finally:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            except ValueError:
                pass
