"""Colab A100-80GB Drive queue job packager, atomic checkpointer & one-shot monitor for Slot A.

Owned exclusively by Slot A helper `ta-ops` (`#184` Rule 4, `#193`).
Enforces CTU_P operational & HANDBOOK invariants:
- Disk Rule `#29`: ZERO bytes written to `/tmp`, `~/`, or `~/.cache` on the local host.
  Every temporary archive, staging folder, or `colab exec --file` script lives strictly inside
  `docs_nckh/research/trainer/slot_a/.colab_scratch` and is unlinked in `finally`.
- No-Polling Rule `#173`: ZERO busy-wait loops or `time.sleep` polling; `check_slot_a_job_once`
  performs a single-shot inspection so callers pair it with `schedule` + `swarm_wait`.
- Cross-Account Failover `#168` & `#178`: Targets worker-independent
  `/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/<job_id>/` so `queue_failover_supervisor.py`
  migrates jobs across `ultra_a` / `ultra_b` / `ultra_c` without losing a single step.
- `CASE-005` / `CASE-019`: Deterministic PAX `.tar.gz` via `tools.vs_bench.colab_sync.build_vs_bench_bundle`.
- `CASE-006`: Preflight `mkdir -p` + OAuth/query-string redaction via `scrub_secrets`.
- `CASE-020` / `CASE-030` / `CASE-032`: Two-phase local-SSD -> Drive atomic checkpointing with
  `last_checkpoint.pth` -> `prev_checkpoint.pth` rotation, `best_checkpoint.pth`, ring buffer of
  up to 8 lightweight `ema_snapshots/`, `.sha256.json` sidecars, automatic `last` -> `prev`
  fallback on resume, and `COMPLETED.json` written LAST.
- `CASE-022`: Isolated VM `venv` without `--system-site-packages`, selectively bridging only
  stock Colab CUDA `torch` + core scientific wheels while blocking `torchao`/`diffusers`/`transformers`.
- `CASE-023`: `TimeBudgetGuard` reserving evaluation wall-clock budget for final 7-gate VAL + panel.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from tools.vs_bench.colab_sync import (
    COLAB_OPS_SCRIPTS_DIR,
    DRIVE_NCKH_SHORTCUT,
    _run_colab_profile,
    build_vs_bench_bundle,
    exec_remote_python,
    scrub_secrets,
    sha256_bytes,
    sha256_file,
    upload_bundle_to_colab,
)
from tools.vs_bench.data import DEFAULT_MANIFEST_PATH, STUDIO_ROOT, WORKSPACE_ROOT, contained_path

SLOT_A_CODE_DIR = STUDIO_ROOT / "tools" / "vs_methods" / "slot_a"
VS_METHODS_DIR = STUDIO_ROOT / "tools" / "vs_methods"
SLOT_A_RESEARCH_DIR = WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_a"
SLOT_A_SCRATCH_DIR = SLOT_A_RESEARCH_DIR / ".colab_scratch"

DEFAULT_DRIVE_QUEUE_ROOT = "/content/drive/MyDrive/CTU_P_Runs_202612"
DEFAULT_WORKER_ALIAS = "ultra_a"
DEFAULT_CONTROL_PROFILE = "ultra_a"
DEFAULT_CONTROL_SESSION = "ctup-gpu-ultra_a-l4-20261216-024827"
MAX_PULL_ARTIFACT_BYTES = 12 * 1024 * 1024  # 12 MiB cap for Full-FOV VAL PNGs/JSONs; .pth weights strictly excluded (#29)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,127}$")
_STAGE_SKIP_NAMES = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".colab_scratch",
    ".test_tmp",
}


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _validate_job_id(job_id: str) -> str:
    cleaned = str(job_id).strip()
    if not _SAFE_JOB_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Unsafe or invalid job_id: {job_id!r}")
    return cleaned


def _builtin_compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _builtin_atomic_copy_to_drive(
    local_src: Path,
    drive_dst: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Identical fallback matching `docs_nckh/research/colab-ops/scripts/atomic_checkpoint.py`."""
    local_src = Path(local_src)
    drive_dst = Path(drive_dst)
    local_bytes = local_src.stat().st_size
    local_sha = _builtin_compute_sha256(local_src)

    receipt: Dict[str, Any] = {
        "local_path": str(local_src),
        "drive_path": str(drive_dst),
        "bytes": local_bytes,
        "sha256": local_sha,
        "timestamp_utc": _utc_now(),
        "local_verified": True,
        "drive_backup_verified": False,
        "drive_error": None,
    }
    if metadata:
        receipt["metadata"] = metadata

    tmp_dst = drive_dst.parent / f".{drive_dst.name}.tmp.{os.getpid()}"
    try:
        drive_dst.parent.mkdir(parents=True, exist_ok=True)
        with local_src.open("rb") as src_f, tmp_dst.open("wb") as dst_f:
            while block := src_f.read(4 * 1024 * 1024):
                dst_f.write(block)
            dst_f.flush()
            os.fsync(dst_f.fileno())

        written_bytes = tmp_dst.stat().st_size
        written_sha = _builtin_compute_sha256(tmp_dst)
        if written_bytes != local_bytes or written_sha != local_sha:
            raise IOError(
                f"Drive copy verify failed: expected ({local_bytes}, {local_sha}), "
                f"got ({written_bytes}, {written_sha})"
            )

        os.replace(tmp_dst, drive_dst)

        sidecar_path = drive_dst.with_name(drive_dst.name + ".sha256.json")
        sidecar_tmp = sidecar_path.parent / f".{sidecar_path.name}.tmp.{os.getpid()}"
        receipt["drive_backup_verified"] = True
        with sidecar_tmp.open("w", encoding="utf-8") as sf:
            json.dump(receipt, sf, indent=2)
            sf.flush()
            os.fsync(sf.fileno())
        os.replace(sidecar_tmp, sidecar_path)
    except Exception as exc:
        receipt["drive_backup_verified"] = False
        receipt["drive_error"] = scrub_secrets(f"{type(exc).__name__}: {exc}")
        try:
            if tmp_dst.exists():
                tmp_dst.unlink()
        except OSError:
            pass

    return receipt


def _builtin_write_completed_marker(drive_run_dir: Path, summary: Dict[str, Any]) -> Path:
    marker = Path(drive_run_dir) / "COMPLETED.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    tmp = marker.parent / f".COMPLETED.tmp.{os.getpid()}"
    payload = {
        "status": "COMPLETED",
        "timestamp_utc": _utc_now(),
        **summary,
    }
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, marker)
    return marker


def _load_atomic_ckpt_primitives() -> Tuple[Callable[..., str], Callable[..., Dict[str, Any]], Callable[..., Path]]:
    """Import `colab_ops.atomic_checkpoint` or workspace script with built-in identical fallback."""
    try:
        mod = importlib.import_module("colab_ops.atomic_checkpoint")
        return mod.compute_sha256, mod.atomic_copy_to_drive, mod.write_completed_marker
    except Exception:
        pass

    script_path = COLAB_OPS_SCRIPTS_DIR / "atomic_checkpoint.py"
    if script_path.is_file():
        try:
            spec = importlib.util.spec_from_file_location("_ctup_atomic_checkpoint", script_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.compute_sha256, mod.atomic_copy_to_drive, mod.write_completed_marker
        except Exception:
            pass

    return _builtin_compute_sha256, _builtin_atomic_copy_to_drive, _builtin_write_completed_marker


_COMPUTE_SHA256, _ATOMIC_COPY_TO_DRIVE, _WRITE_COMPLETED_MARKER = _load_atomic_ckpt_primitives()


def _canonicalize_for_json(obj: Any) -> Any:
    """Normalize nested dicts, dataclasses, Paths, sets, and sequences for canonical hashing."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _canonicalize_for_json(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _canonicalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_json(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_canonicalize_for_json(v) for v in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")))
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return round(obj, 12)
    return obj


def compute_config_fingerprint(config_dict: Dict[str, Any], manifest_sha256: str = "") -> str:
    """Compute canonical sorted-JSON SHA256 fingerprint over training config + manifest (`CASE-032`)."""
    payload = {
        "config": _canonicalize_for_json(config_dict),
        "manifest_sha256": str(manifest_sha256 or "").strip().lower(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TimeBudgetGuard:
    """Wall-clock training/evaluation split budget guard (`CASE-023`).

    Reserves dedicated wall-clock budget for final 7-gate VAL evaluation, Post-hoc EMA
    synthesis, and visual panel rendering before the total run deadline expires.
    When ``total_budget_s <= 0``, operates in unbounded mode (`should_stop_training() == False`).
    """

    def __init__(
        self,
        total_budget_s: float,
        min_eval_reserve_s: float = 240.0,
        eval_reserve_frac: float = 0.18,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.total_budget_s = float(total_budget_s)
        self.min_eval_reserve_s = max(0.0, float(min_eval_reserve_s))
        self.eval_reserve_frac = min(max(0.0, float(eval_reserve_frac)), 0.95)
        self._clock_fn = clock_fn
        self._start_t = float(self._clock_fn())

        if self.total_budget_s <= 0.0:
            self.unbounded = True
            self.eval_reserve_s = 0.0
            self.train_budget_s = float("inf")
        else:
            self.unbounded = False
            frac_reserve = self.total_budget_s * self.eval_reserve_frac
            if self.min_eval_reserve_s < self.total_budget_s:
                self.eval_reserve_s = min(self.total_budget_s, max(self.min_eval_reserve_s, frac_reserve))
            else:
                self.eval_reserve_s = frac_reserve
            self.train_budget_s = max(0.0, self.total_budget_s - self.eval_reserve_s)

    def elapsed_s(self) -> float:
        return max(0.0, float(self._clock_fn()) - self._start_t)

    def remaining_total_s(self) -> float:
        if self.unbounded:
            return float("inf")
        return max(0.0, self.total_budget_s - self.elapsed_s())

    def remaining_train_s(self) -> float:
        if self.unbounded:
            return float("inf")
        return max(0.0, self.train_budget_s - self.elapsed_s())

    def should_stop_training(self) -> bool:
        if self.unbounded:
            return False
        return self.elapsed_s() >= self.train_budget_s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "unbounded": self.unbounded,
            "total_budget_s": self.total_budget_s,
            "train_budget_s": None if self.unbounded else round(self.train_budget_s, 3),
            "eval_reserve_s": round(self.eval_reserve_s, 3),
            "elapsed_s": round(self.elapsed_s(), 3),
        }


def _atomic_write_local_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _safe_rel_subpath(root: Path, rel_path: str) -> Path:
    cleaned = str(rel_path).strip().lstrip("/")
    if not cleaned:
        raise ValueError("Relative artifact path must not be empty")
    parts = Path(cleaned).parts
    if any(part in ("..", "") for part in parts):
        raise ValueError(f"Path traversal rejected in artifact relative path: {rel_path!r}")
    return root / Path(*parts)


class AtomicRunCheckpointer:
    """Two-phase local-SSD -> Drive `shared_runs/<job_id>/` atomic checkpointer (`CASE-020/030/032`).

    Layout inside `shared_runs_dir`:
    - `checkpoints/last_checkpoint.pth` (+ `.sha256.json`)
    - `checkpoints/prev_checkpoint.pth` (+ `.sha256.json`)
    - `checkpoints/best_checkpoint.pth` (+ `.sha256.json`)
    - `ema_snapshots/ema_step_*.pth` (+ `.sha256.json`, ring buffer of at most `max_ema_snapshots=8`)
    - `config.json`, `framework_probe.json`, `metrics_history.json`, `panels/`, `val_reports/`
    - `COMPLETED.json` (written LAST per `CASE-020`)
    """

    def __init__(
        self,
        shared_runs_dir: Optional[Union[str, Path]] = None,
        local_work_dir: Optional[Union[str, Path]] = None,
        max_ema_snapshots: int = 8,
        *,
        job_id: Optional[str] = None,
        shared_run_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        raw_shared = shared_runs_dir if shared_runs_dir is not None else shared_run_dir
        resolved_job_id = str(
            job_id
            or os.environ.get("CTUP_JOB_ID")
            or (Path(raw_shared).name if raw_shared else "slot_a_run")
        ).strip()
        self.job_id = _validate_job_id(resolved_job_id)
        self.max_ema_snapshots = max(1, int(max_ema_snapshots))

        if raw_shared is not None and str(raw_shared).strip():
            target_shared = Path(raw_shared)
        else:
            env_shared = os.environ.get("CTUP_SHARED_RUN_DIR", "").strip()
            env_drive = os.environ.get("CTUP_RUN_DRIVE_DIR", "").strip()
            colab_drive_root = Path(DEFAULT_DRIVE_QUEUE_ROOT)
            if env_shared:
                target_shared = Path(env_shared)
            elif colab_drive_root.parent.is_dir():
                target_shared = colab_drive_root / "shared_runs" / self.job_id
            elif env_drive:
                target_shared = Path(env_drive)
            else:
                target_shared = SLOT_A_RESEARCH_DIR / "runs" / self.job_id

        if local_work_dir is not None and str(local_work_dir).strip():
            target_local = Path(local_work_dir)
        else:
            env_job_dir = os.environ.get("CTUP_JOB_DIR", "").strip()
            if env_job_dir:
                target_local = Path(env_job_dir) / "ckpt_stage"
            elif Path("/content").is_dir() and os.access("/content", os.W_OK):
                target_local = Path("/content/ctup_jobs") / self.job_id / "ckpt_stage"
            else:
                target_local = SLOT_A_SCRATCH_DIR / f"ckpt_stage_{self.job_id}"

        # Enforce zero writes to /tmp or ~/.cache on local host (#29)
        if not Path("/content").is_dir():
            target_shared = contained_path(WORKSPACE_ROOT, target_shared)
            target_local = contained_path(WORKSPACE_ROOT, target_local)

        self.shared_runs_dir = target_shared
        self.shared_run_dir = target_shared
        self.local_work_dir = target_local
        self.checkpoints_dir = self.shared_runs_dir / "checkpoints"
        self.ema_snapshots_dir = self.shared_runs_dir / "ema_snapshots"
        self.local_work_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def verify_checkpoint_integrity(ckpt_path: Path, require_sidecar: bool = True) -> Tuple[bool, str]:
        """Verify checkpoint file size and SHA256 against its `.sha256.json` sidecar."""
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_file():
            return False, "missing_file"
        try:
            actual_bytes = ckpt_path.stat().st_size
        except OSError as exc:
            return False, f"stat_error:{exc}"
        if actual_bytes <= 0:
            return False, "empty_file"

        sidecar = ckpt_path.with_name(ckpt_path.name + ".sha256.json")
        if not sidecar.is_file():
            if require_sidecar:
                return False, "missing_sidecar"
            return True, "ok_no_sidecar"

        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"corrupt_sidecar:{exc}"

        verified_flag = bool(meta.get("drive_backup_verified") or meta.get("local_verified"))
        if not verified_flag:
            return False, "sidecar_not_verified"

        expected_bytes = int(meta.get("bytes", -1))
        expected_sha = str(meta.get("sha256", "")).strip().lower()
        if expected_bytes != actual_bytes:
            return False, f"size_mismatch:{actual_bytes}!={expected_bytes}"

        actual_sha = _COMPUTE_SHA256(ckpt_path).lower()
        if not expected_sha or actual_sha != expected_sha:
            return False, f"sha256_mismatch:{actual_sha}!={expected_sha}"

        return True, "verified"

    def save_checkpoint(
        self,
        state: Dict[str, Any],
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        is_best: bool = False,
        config_fingerprint: Optional[str] = None,
        ema_snapshot_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Two-phase atomic save: local SSD fsync -> rotate `last` to `prev` -> publish `last`/`best`."""
        resolved_step = int(
            step if step is not None else state.get("global_step", state.get("step", 0))
        )
        resolved_epoch = int(epoch if epoch is not None else state.get("epoch", 1))

        payload = dict(state)
        payload.setdefault("job_id", self.job_id)
        payload.setdefault("global_step", resolved_step)
        payload.setdefault("step", resolved_step)
        payload.setdefault("epoch", resolved_epoch)
        payload["saved_utc"] = _utc_now()
        if config_fingerprint is not None:
            payload["config_fingerprint"] = str(config_fingerprint)

        # Phase 1: Write to local SSD temp -> flush + fsync -> os.replace
        self.local_work_dir.mkdir(parents=True, exist_ok=True)
        local_tmp = self.local_work_dir / "ckpt_local.pth.tmp"
        local_final = self.local_work_dir / "ckpt_local.pth"
        with local_tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(local_tmp, local_final)

        local_bytes = local_final.stat().st_size
        local_sha = _COMPUTE_SHA256(local_final)
        _atomic_write_local_json(
            local_final.with_name(local_final.name + ".sha256.json"),
            {
                "local_path": str(local_final),
                "bytes": local_bytes,
                "sha256": local_sha,
                "timestamp_utc": _utc_now(),
                "local_verified": True,
                "drive_backup_verified": False,
                "metadata": {
                    "job_id": self.job_id,
                    "step": resolved_step,
                    "epoch": resolved_epoch,
                    "config_fingerprint": payload.get("config_fingerprint", ""),
                },
            },
        )

        # Phase 2: Rotate existing verified `last_checkpoint.pth` -> `prev_checkpoint.pth`
        last_dst = self.checkpoints_dir / "last_checkpoint.pth"
        prev_dst = self.checkpoints_dir / "prev_checkpoint.pth"
        best_dst = self.checkpoints_dir / "best_checkpoint.pth"

        prev_rotation_receipt: Optional[Dict[str, Any]] = None
        if last_dst.is_file():
            last_ok, _ = self.verify_checkpoint_integrity(last_dst, require_sidecar=True)
            if last_ok:
                prev_rotation_receipt = _ATOMIC_COPY_TO_DRIVE(
                    last_dst,
                    prev_dst,
                    metadata={
                        "job_id": self.job_id,
                        "rotated_from": "last_checkpoint.pth",
                        "rotated_at_step": resolved_step,
                    },
                )

        ckpt_meta = {
            "job_id": self.job_id,
            "step": resolved_step,
            "epoch": resolved_epoch,
            "is_best": bool(is_best),
            "config_fingerprint": str(payload.get("config_fingerprint", "")),
        }
        last_receipt = _ATOMIC_COPY_TO_DRIVE(local_final, last_dst, metadata=ckpt_meta)

        best_receipt: Optional[Dict[str, Any]] = None
        if is_best:
            best_receipt = _ATOMIC_COPY_TO_DRIVE(local_final, best_dst, metadata=ckpt_meta)

        ema_receipt: Optional[Dict[str, Any]] = None
        if ema_snapshot_state is not None:
            ema_receipt = self.save_ema_snapshot(ema_snapshot_state, step=resolved_step)

        return {
            "job_id": self.job_id,
            "step": resolved_step,
            "epoch": resolved_epoch,
            "local_path": str(local_final),
            "local_bytes": local_bytes,
            "local_sha256": local_sha,
            "local_verified": True,
            "drive_backup_verified": bool(last_receipt.get("drive_backup_verified", False)),
            "drive_error": last_receipt.get("drive_error"),
            "last_checkpoint": str(last_dst),
            "prev_rotated": bool(
                prev_rotation_receipt and prev_rotation_receipt.get("drive_backup_verified")
            ),
            "best_updated": bool(best_receipt and best_receipt.get("drive_backup_verified")),
            "last_receipt": last_receipt,
            "best_receipt": best_receipt,
            "ema_receipt": ema_receipt,
        }

    def _prune_ema_snapshots(self, max_keep: int) -> List[str]:
        keep = max(1, int(max_keep))
        if not self.ema_snapshots_dir.is_dir():
            return []
        snaps = sorted(
            p for p in self.ema_snapshots_dir.glob("*.pth") if p.is_file() and not p.name.startswith(".")
        )
        removed: List[str] = []
        if len(snaps) > keep:
            for old_p in snaps[: len(snaps) - keep]:
                sidecar = old_p.with_name(old_p.name + ".sha256.json")
                try:
                    old_p.unlink()
                    removed.append(old_p.name)
                except OSError:
                    pass
                try:
                    if sidecar.is_file():
                        sidecar.unlink()
                except OSError:
                    pass
        return removed

    def publish_ema_snapshot(
        self,
        local_snapshot_path: Union[str, Path],
        max_keep: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Atomically publish a lightweight local EMA snapshot `.pth` into `ema_snapshots/` (`<= 8`)."""
        src = Path(local_snapshot_path)
        if not src.is_file():
            raise FileNotFoundError(f"EMA snapshot file not found: {src}")
        keep = self.max_ema_snapshots if max_keep is None else max(1, int(max_keep))
        dst = _safe_rel_subpath(self.ema_snapshots_dir, src.name)
        receipt = _ATOMIC_COPY_TO_DRIVE(
            src,
            dst,
            metadata={"job_id": self.job_id, "artifact_type": "ema_snapshot"},
        )
        if receipt.get("drive_backup_verified"):
            receipt["pruned_snapshots"] = self._prune_ema_snapshots(keep)
        return receipt

    def save_ema_snapshot(
        self,
        ema_state: Dict[str, Any],
        step: int,
        max_keep: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Serialize lightweight EMA state locally and publish atomically into `ema_snapshots/`."""
        local_ema_dir = self.local_work_dir / "ema_snapshots"
        local_ema_dir.mkdir(parents=True, exist_ok=True)
        fname = f"ema_step_{int(step):07d}.pth"
        local_tmp = local_ema_dir / f".{fname}.tmp.{os.getpid()}"
        local_dst = local_ema_dir / fname
        with local_tmp.open("wb") as f:
            torch.save(ema_state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(local_tmp, local_dst)
        return self.publish_ema_snapshot(local_dst, max_keep=max_keep)

    def list_ema_snapshots(self) -> List[Path]:
        """Return sorted verified EMA snapshot paths in `shared_runs_dir / 'ema_snapshots'`."""
        if not self.ema_snapshots_dir.is_dir():
            return []
        verified: List[Path] = []
        for cand in sorted(self.ema_snapshots_dir.glob("*.pth")):
            ok, _ = self.verify_checkpoint_integrity(cand, require_sidecar=True)
            if ok:
                verified.append(cand)
        return verified

    def find_and_load_resume_checkpoint(
        self,
        expected_fingerprint: Optional[str] = None,
        explicit_path: Optional[Union[str, Path]] = None,
        map_location: Any = "cpu",
    ) -> Optional[Dict[str, Any]]:
        """Verify `.sha256.json` + SHA256 and load resume checkpoint with `last` -> `prev` fallback."""
        candidates: List[Path] = []
        if explicit_path is not None and str(explicit_path).strip():
            candidates.append(Path(explicit_path))

        for std_cand in (
            self.checkpoints_dir / "last_checkpoint.pth",
            self.checkpoints_dir / "prev_checkpoint.pth",
            self.shared_runs_dir / "last_checkpoint.pth",
            self.local_work_dir / "ckpt_local.pth",
        ):
            if std_cand not in candidates:
                candidates.append(std_cand)

        primary_failed = False
        fingerprint_mismatch_errors: List[str] = []

        for idx, cand in enumerate(candidates):
            if not cand.is_file():
                if idx == 0 and len(candidates) > 1:
                    primary_failed = True
                continue

            ok, reason = self.verify_checkpoint_integrity(cand, require_sidecar=True)
            if not ok:
                primary_failed = True
                continue

            try:
                loaded = torch.load(cand, map_location=map_location, weights_only=False)
            except Exception:
                primary_failed = True
                continue

            if not isinstance(loaded, dict):
                primary_failed = True
                continue

            if expected_fingerprint is not None:
                ckpt_fp = str(loaded.get("config_fingerprint", "")).strip()
                if ckpt_fp != str(expected_fingerprint).strip():
                    fingerprint_mismatch_errors.append(
                        f"{cand}: expected {expected_fingerprint}, got {ckpt_fp or '<missing>'}"
                    )
                    continue

            result = dict(loaded)
            result["_resumed_from"] = str(cand)
            result["_resume_fallback_used"] = bool(
                primary_failed or cand.name == "prev_checkpoint.pth"
            )
            result["_resume_verify_status"] = reason
            return result

        if fingerprint_mismatch_errors:
            raise ValueError(
                "Checkpoint config_fingerprint mismatch (`CASE-032`): "
                + "; ".join(fingerprint_mismatch_errors)
            )
        return None

    load_verified_resume_checkpoint = find_and_load_resume_checkpoint

    def publish_json_artifact(self, name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Write JSON artifact locally with fsync then publish atomically to `shared_runs_dir`."""
        rel_name = str(name).strip()
        if not rel_name.endswith(".json"):
            rel_name = f"{rel_name}.json"
        local_json = _safe_rel_subpath(self.local_work_dir / "artifacts", rel_name)
        drive_json = _safe_rel_subpath(self.shared_runs_dir, rel_name)
        _atomic_write_local_json(local_json, payload)
        return _ATOMIC_COPY_TO_DRIVE(
            local_json,
            drive_json,
            metadata={"job_id": self.job_id, "artifact_type": "json", "name": rel_name},
        )

    def publish_file_artifact(
        self,
        local_path: Union[str, Path],
        rel_drive_path: str,
    ) -> Dict[str, Any]:
        """Publish an existing local file (e.g. `panel_step_*.png` or `val_step_*.json`) to Drive."""
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local artifact does not exist: {src}")
        dst = _safe_rel_subpath(self.shared_runs_dir, rel_drive_path)
        return _ATOMIC_COPY_TO_DRIVE(
            src,
            dst,
            metadata={"job_id": self.job_id, "artifact_type": "file", "rel_path": rel_drive_path},
        )

    def mark_completed(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        """Write `COMPLETED.json` LAST after checkpoints, metrics, and panels are verified (`CASE-020`)."""
        local_marker = self.local_work_dir / "COMPLETED.json"
        completed_payload = {
            "status": "COMPLETED",
            "job_id": self.job_id,
            "timestamp_utc": _utc_now(),
            **summary,
        }
        _atomic_write_local_json(local_marker, completed_payload)
        try:
            drive_marker = _WRITE_COMPLETED_MARKER(self.shared_runs_dir, {"job_id": self.job_id, **summary})
            sidecar_receipt = _ATOMIC_COPY_TO_DRIVE(
                local_marker,
                drive_marker,
                metadata={"job_id": self.job_id, "artifact_type": "completed_marker"},
            )
            return {
                "local_completed_marker": str(local_marker),
                "drive_completed_marker": str(drive_marker),
                "drive_backup_verified": bool(sidecar_receipt.get("drive_backup_verified", False)),
                "drive_error": sidecar_receipt.get("drive_error"),
            }
        except Exception as exc:
            return {
                "local_completed_marker": str(local_marker),
                "drive_completed_marker": str(self.shared_runs_dir / "COMPLETED.json"),
                "drive_backup_verified": False,
                "drive_error": scrub_secrets(f"{type(exc).__name__}: {exc}"),
            }


@dataclass(frozen=True)
class SlotAJobSpec:
    """Queue job specification for Slot A (`NVIDIA A100-SXM4-80GB`, worker `ultra_a`)."""

    job_id: str
    worker_alias: str = DEFAULT_WORKER_ALIAS
    control_profile: str = DEFAULT_CONTROL_PROFILE
    control_session: str = DEFAULT_CONTROL_SESSION
    method_name: str = "uot_cfm"
    magnification: str = "10X"
    max_steps: int = 25000
    eval_every: int = 1500
    ckpt_every: int = 1000
    total_budget_s: float = 7200
    smoke_test: bool = False
    extra_cli_args: Tuple[str, ...] = ()
    drive_queue_root: str = DEFAULT_DRIVE_QUEUE_ROOT
    queue_priority: str = "001"
    resume_from_job_id: str = ""

    def __post_init__(self) -> None:
        _validate_job_id(self.job_id)
        _validate_job_id(self.worker_alias)
        if self.resume_from_job_id:
            _validate_job_id(self.resume_from_job_id)
        if self.magnification not in ("4X", "10X"):
            raise ValueError(f"Unsupported magnification: {self.magnification!r} (expected '4X' or '10X')")
        if not isinstance(self.extra_cli_args, tuple):
            object.__setattr__(self, "extra_cli_args", tuple(str(x) for x in self.extra_cli_args))

    @property
    def drive_job_dir(self) -> str:
        return f"{self.drive_queue_root.rstrip('/')}/jobs/{self.job_id}"

    @property
    def shared_run_dir(self) -> str:
        return f"{self.drive_queue_root.rstrip('/')}/shared_runs/{self.job_id}"

    @property
    def drive_queue_file(self) -> str:
        root = self.drive_queue_root.rstrip("/")
        return f"{root}/workers/{self.worker_alias}/queue/{self.queue_priority}_{self.job_id}.json"


def _build_train_cli_args(spec: SlotAJobSpec) -> List[str]:
    effective_budget = spec.total_budget_s
    if spec.smoke_test and float(spec.total_budget_s) >= 7200.0:
        effective_budget = 480.0
    max_wall_s = int(max(900.0, float(effective_budget) + 900.0))

    cmd_args = [
        "--job-id",
        spec.job_id,
        "--method",
        spec.method_name,
        "--mag",
        spec.magnification,
        "--max-steps",
        str(int(spec.max_steps)),
        "--eval-every",
        str(int(spec.eval_every)),
        "--ckpt-every",
        str(int(spec.ckpt_every)),
        "--total-budget-s",
        str(float(effective_budget)),
    ]
    if spec.smoke_test:
        cmd_args.append("--smoke-test")
    cmd_args.extend(str(a) for a in spec.extra_cli_args)
    return cmd_args


def render_slot_a_run_script(spec: SlotAJobSpec) -> str:
    """Render VM-side `run.sh` enforcing `CASE-022` venv isolation + stock CUDA `torch` + `#178`."""
    shared_dir = spec.shared_run_dir
    tar_path = f"{spec.drive_job_dir}/code.tar.gz"
    quoted_cli = " ".join(shlex.quote(a) for a in _build_train_cli_args(spec))
    effective_budget = 480.0 if (spec.smoke_test and float(spec.total_budget_s) >= 7200.0) else float(spec.total_budget_s)
    max_wall_s = int(max(900.0, effective_budget + 900.0))

    return f"""#!/usr/bin/env bash
# Auto-generated Slot A launcher for job_id={spec.job_id} (worker={spec.worker_alias})
# Enforces CASE-005, CASE-008, CASE-016, CASE-020, CASE-022, CASE-023, CASE-032, CASE-034, #70 & #178.
set -euo pipefail

export CTUP_JOB_ID="${{CTUP_JOB_ID:-{spec.job_id}}}"
export CTUP_JOB_DIR="${{CTUP_JOB_DIR:-/content/ctup_jobs/${{CTUP_JOB_ID}}}}"
export CODE_ROOT="${{CODE_ROOT:-${{CTUP_JOB_DIR}}/code}}"
export VENV_DIR="${{VENV_DIR:-/content/ctup_slot_a_venv}}"
export CTUP_DATA_DIR="${{CTUP_DATA_DIR:-/content/local_clinical_data}}"
export NCKH_DIR="${{NCKH_DIR:-{DRIVE_NCKH_SHORTCUT}}}"
export CTUP_SHARED_RUN_DIR="${{CTUP_SHARED_RUN_DIR:-{shared_dir}}}"
export CTUP_RUN_DRIVE_DIR="${{CTUP_SHARED_RUN_DIR}}"
export CTUP_CACHE_ROOT="${{CTUP_CACHE_ROOT:-/content/ctup_cache}}"
export PIP_CACHE_DIR="${{CTUP_CACHE_ROOT}}/pip"
export HF_HOME="${{CTUP_CACHE_ROOT}}/hf"
export TORCH_HOME="${{CTUP_CACHE_ROOT}}/torch"
export TMPDIR="${{CTUP_CACHE_ROOT}}/tmp"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
STATUS_JSON="${{CTUP_JOB_DIR}}/exit_status.json"

mkdir -p "${{CTUP_JOB_DIR}}" "${{CODE_ROOT}}" "${{CTUP_SHARED_RUN_DIR}}" "${{PIP_CACHE_DIR}}" "${{HF_HOME}}" "${{TORCH_HOME}}" "${{TMPDIR}}"

write_exit_status() {{
  local rc=$?
  python3 - "$rc" "${{STATUS_JSON}}" "${{CTUP_SHARED_RUN_DIR}}/exit_status.json" <<'PY' || true
import json, os, pathlib, sys, time
rc = int(sys.argv[1])
payload = {{
    "marker": "RUN_FINISHED",
    "job_id": os.environ.get("CTUP_JOB_ID", {spec.job_id!r}),
    "worker_alias": os.environ.get("CTUP_WORKER_ALIAS", {spec.worker_alias!r}),
    "method_name": {spec.method_name!r},
    "magnification": {spec.magnification!r},
    "exit_code": rc,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}}
for raw_dst in (sys.argv[2], sys.argv[3]):
    try:
        dst = pathlib.Path(raw_dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{{dst.name}}.tmp.{{os.getpid()}}"
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except Exception:
        pass
PY
}}
trap write_exit_status EXIT

# 0. Ensure code bundle is extracted if invoked standalone outside drive_queue_worker.py
if [[ ! -f "${{CODE_ROOT}}/tools/vs_methods/slot_a/train_runner.py" ]] && [[ -f {shlex.quote(tar_path)} ]]; then
  python3 - {shlex.quote(tar_path)} "${{CODE_ROOT}}" <<'PY'
import pathlib, tarfile, sys
tar_p = pathlib.Path(sys.argv[1])
dest = pathlib.Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
dest_real = dest.resolve()
with tarfile.open(tar_p, "r:gz") as tf:
    for m in tf.getmembers():
        if m.issym() or m.islnk():
            raise ValueError(f"Unsafe link in archive (CASE-005): {{m.name}}")
        (dest / m.name).resolve().relative_to(dest_real)
    tf.extractall(dest)
PY
fi

# 1. Isolated venv WITHOUT --system-site-packages and WITHOUT ensurepip (Colab Python 3.13 lacks ensurepip; CASE-022)
#    Protected by flock so 2 concurrent jobs on A100-80GB (#221) never race on venv initialization.
VENV_READY_MARKER="${{VENV_DIR}}/.slot_a_venv_v3_ready"
(
  flock -x 9
  if [[ ! -x "${{VENV_DIR}}/bin/python" ]] || [[ ! -f "${{VENV_READY_MARKER}}" ]]; then
    rm -rf "${{VENV_DIR}}"
    python3 -m venv --without-pip "${{VENV_DIR}}"
    if grep -q "include-system-site-packages = true" "${{VENV_DIR}}/pyvenv.cfg"; then
      echo "[slot_a] FATAL: venv violates CASE-022 (include-system-site-packages=true)" >&2
      exit 1
    fi
    # Bridge stock CUDA torch + full scientific/HF transitive stack while strictly blocking torchao/diffusers (CASE-022)
    python3 - "${{VENV_DIR}}" <<'PY'
import pathlib, site, sys

venv_dir = pathlib.Path(sys.argv[1])
py_ver = f"python{{sys.version_info.major}}.{{sys.version_info.minor}}"
venv_sp = venv_dir / "lib" / py_ver / "site-packages"
venv_sp.mkdir(parents=True, exist_ok=True)

DENY_PREFIXES = (
    "torchao", "torchtune", "diffusers",
    "tensorflow", "keras", "jax", "flax", "orbax",
)

cand_dirs = list(site.getsitepackages()) + [
    f"/usr/local/lib/{{py_ver}}/dist-packages",
    "/usr/lib/python3/dist-packages",
]
for sys_sp_raw in cand_dirs:
    sys_sp = pathlib.Path(sys_sp_raw)
    if not sys_sp.is_dir():
        continue
    for entry in sorted(sys_sp.iterdir()):
        name = entry.name
        if name in ("__pycache__", "easy-install.pth") or name.endswith(".pth"):
            continue
        if any(name == d or name.startswith((d + "-", d + "_", d + ".")) for d in DENY_PREFIXES):
            continue
        dst = venv_sp / name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(entry)
PY
    touch "${{VENV_READY_MARKER}}"
  fi
  if grep -q "include-system-site-packages = true" "${{VENV_DIR}}/pyvenv.cfg"; then
    echo "[slot_a] FATAL: venv violates CASE-022 (include-system-site-packages=true)" >&2
    exit 1
  fi
) 9>/content/.ctup_slot_a_venv.lock

MISSING_PKGS=$("${{VENV_DIR}}/bin/python" - <<'PY'
import importlib.util
spec_map = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "Pillow"),
    ("tifffile", "tifffile"),
    ("timm", "timm"),
    ("transformers", "transformers"),
]
missing = [pkg for mod, pkg in spec_map if importlib.util.find_spec(mod) is None]
print(" ".join(missing))
PY
)
if [[ -n "${{MISSING_PKGS}}" ]]; then
  echo "[slot_a] Installing missing lightweight packages into isolated venv: ${{MISSING_PKGS}}"
  if "${{VENV_DIR}}/bin/python" -m pip --version >/dev/null 2>&1; then
    "${{VENV_DIR}}/bin/python" -m pip install --no-input -q ${{MISSING_PKGS}}
  else
    curl -fsSL https://bootstrap.pypa.io/get-pip.py | "${{VENV_DIR}}/bin/python" - --no-warn-script-location -q
    "${{VENV_DIR}}/bin/python" -m pip install --no-input -q ${{MISSING_PKGS}}
  fi
fi

# 2. Verify / stage clinical data at /content/local_clinical_data/{{4X,10X}} (#70, CASE-008)
for MAG in 4X 10X; do
  DST="${{CTUP_DATA_DIR}}/${{MAG}}"
  if [[ -d "${{DST}}" ]] && [[ -n "$(ls -A "${{DST}}" 2>/dev/null || true)" ]]; then
    echo "[slot_a] Verified local clinical cohort: ${{DST}}"
  elif [[ -f "${{NCKH_DIR}}/${{MAG}}_SORTED.zip" ]]; then
    echo "[slot_a] Staging ${{NCKH_DIR}}/${{MAG}}_SORTED.zip -> ${{CTUP_DATA_DIR}} (0 /tmp copy, #70)..."
    mkdir -p "${{CTUP_DATA_DIR}}"
    unzip -q -o "${{NCKH_DIR}}/${{MAG}}_SORTED.zip" -d "${{CTUP_DATA_DIR}}"
  elif [[ "${{MAG}}" == {spec.magnification!r} ]]; then
    echo "[slot_a] FATAL: Missing required cohort ${{DST}} and ${{NCKH_DIR}}/${{MAG}}_SORTED.zip" >&2
    exit 1
  fi
done

# 3. Resolve verified resume checkpoint in shared_runs/<job_id>/ (or parent --resume-from-job) if not pre-populated (#178, CASE-032)
PARENT_RUN_DIR="{f"{spec.drive_queue_root.rstrip('/')}/shared_runs/{spec.resume_from_job_id}" if spec.resume_from_job_id else ""}"
if [[ -z "${{CTUP_RESUME_CKPT:-}}" ]]; then
  RESOLVED_CKPT=$("${{VENV_DIR}}/bin/python" - "${{CTUP_SHARED_RUN_DIR}}" "${{PARENT_RUN_DIR}}" <<'PY'
import hashlib, json, pathlib, sys
cand_dirs = [pathlib.Path(p) for p in sys.argv[1:] if p]
found = ""
for run_dir in cand_dirs:
    for name in ("last_checkpoint.pth", "prev_checkpoint.pth"):
        cand = run_dir / "checkpoints" / name
        sc = cand.with_name(cand.name + ".sha256.json")
        if not cand.is_file() or not sc.is_file():
            continue
        try:
            meta = json.loads(sc.read_text(encoding="utf-8"))
            if not meta.get("drive_backup_verified") or int(meta.get("bytes", -1)) != cand.stat().st_size:
                continue
            h = hashlib.sha256()
            with cand.open("rb") as f:
                while b := f.read(4 * 1024 * 1024):
                    h.update(b)
            if h.hexdigest() == meta.get("sha256"):
                found = str(cand)
                break
        except Exception:
            continue
    if found:
        print(found)
        break
PY
)
  if [[ -n "${{RESOLVED_CKPT}}" ]]; then
    export CTUP_RESUME_CKPT="${{RESOLVED_CKPT}}"
    echo "[slot_a] Auto-detected verified resume checkpoint: ${{CTUP_RESUME_CKPT}}"
  fi
fi

# 4. Detect hardware precision (bf16 on A100/L4 vs fp32 on T4: CASE-034) & verify CUDA + imports
export VS_BENCH_AMP_DTYPE=$("${{VENV_DIR}}/bin/python" - <<'PY'
import torch
if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    print("bf16")
else:
    print("fp32")
PY
)

export PYTHONPATH="${{CODE_ROOT}}:${{PYTHONPATH:-}}"
export CTUP_MANIFEST_PATH="${{CODE_ROOT}}/manifests/ctup_cohort_manifest.json"

cd "${{CODE_ROOT}}"
"${{VENV_DIR}}/bin/python" - <<'PY'
import torch, tools.vs_bench, tools.vs_methods.slot_a
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"[slot_a] Preflight OK | torch={{torch.__version__}} | device={{gpu}}")
PY

echo "[slot_a] Starting train_runner job_id=${{CTUP_JOB_ID}} amp=${{VS_BENCH_AMP_DTYPE}} max_wall_s={max_wall_s} shared_run=${{CTUP_SHARED_RUN_DIR}}"
timeout --signal=TERM --kill-after=45 {max_wall_s} "${{VENV_DIR}}/bin/python" -u -m tools.vs_methods.slot_a.train_runner \\
  --manifest "${{CTUP_MANIFEST_PATH}}" \\
  --local-work-dir "${{CTUP_JOB_DIR}}" \\
  --shared-run-dir "${{CTUP_SHARED_RUN_DIR}}" \\
  {quoted_cli}
"""


def _allocate_scratch_subdir(tag: str) -> Path:
    """Create an isolated per-call temp folder strictly inside `SLOT_A_SCRATCH_DIR` (`#29`)."""
    safe_base = contained_path(WORKSPACE_ROOT, SLOT_A_SCRATCH_DIR)
    safe_base.mkdir(parents=True, exist_ok=True)
    clean_tag = re.sub(r"[^A-Za-z0-9._\-]+", "_", tag)[:48]
    nonce = f"{int(time.time() * 1000)}_{os.getpid()}"
    sub = contained_path(safe_base, safe_base / f".{clean_tag}_{nonce}")
    sub.mkdir(parents=True, exist_ok=False)
    return sub


def _cleanup_scratch_subdir(sub: Path) -> None:
    """Remove per-call scratch folder and prune `SLOT_A_SCRATCH_DIR` if empty (`#29`)."""
    try:
        if sub.exists():
            shutil.rmtree(sub, ignore_errors=True)
    finally:
        try:
            if SLOT_A_SCRATCH_DIR.is_dir() and not any(SLOT_A_SCRATCH_DIR.iterdir()):
                SLOT_A_SCRATCH_DIR.rmdir()
        except OSError:
            pass


def _stage_slot_a_vs_methods_tree(stage_root: Path) -> Path:
    """Stage `vs_methods/__init__.py` + `vs_methods/slot_a/` so archive maps to `tools/vs_methods/slot_a/`."""
    vs_m_dst = stage_root / "vs_methods"
    slot_dst = vs_m_dst / "slot_a"
    slot_dst.mkdir(parents=True, exist_ok=True)

    init_src = VS_METHODS_DIR / "__init__.py"
    if init_src.is_file():
        shutil.copy2(init_src, vs_m_dst / "__init__.py")
    else:
        (vs_m_dst / "__init__.py").write_text(
            '"""CTU_P virtual staining methods package."""\n', encoding="utf-8"
        )

    for root, dirs, files in os.walk(SLOT_A_CODE_DIR, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in _STAGE_SKIP_NAMES and not d.startswith("."))
        rel_dir = Path(root).relative_to(SLOT_A_CODE_DIR)
        target_dir = slot_dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in sorted(files):
            if fname in _STAGE_SKIP_NAMES or fname.endswith((".pyc", ".pyo", ".tmp", ".swp", "~")):
                continue
            if fname.startswith("."):
                continue
            src_f = Path(root) / fname
            if src_f.is_file():
                dst_f = target_dir / fname
                dst_f.write_bytes(src_f.read_bytes())
                os.chmod(dst_f, 0o755 if os.access(src_f, os.X_OK) else 0o644)
    return vs_m_dst


def build_and_submit_slot_a_job(
    spec: SlotAJobSpec,
    dry_run: bool = False,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Build deterministic Slot A `.tar.gz` + `run.sh` and submit to Drive queue (`#168`, `#178`, `#29`)."""
    work_dir = _allocate_scratch_subdir(f"submit_{spec.job_id}")
    try:
        staged_vs_methods = _stage_slot_a_vs_methods_tree(work_dir / "stage")
        tar_local = work_dir / "code.tar.gz"
        cli_str = " ".join(shlex.quote(a) for a in _build_train_cli_args(spec))
        entrypoint = f"python3 -u -m tools.vs_methods.slot_a.train_runner {cli_str}"

        bundle_meta = build_vs_bench_bundle(
            output_tar_gz=tar_local,
            method_dir=staged_vs_methods,
            method_slug=f"slot_a_{spec.method_name}",
            manifest_path=DEFAULT_MANIFEST_PATH,
            train_entrypoint=entrypoint,
            drive_output_dir=spec.shared_run_dir,
            include_colab_ops_scripts=True,
            workspace_root=WORKSPACE_ROOT,
        )

        run_sh_text = render_slot_a_run_script(spec)
        run_sh_bytes = run_sh_text.encode("utf-8")
        run_sh_sha = sha256_bytes(run_sh_bytes)
        run_sh_local = work_dir / "run.sh"
        run_sh_local.write_bytes(run_sh_bytes)
        os.chmod(run_sh_local, 0o755)

        remote_tar = f"{spec.drive_job_dir}/code.tar.gz"
        remote_run_sh = f"{spec.drive_job_dir}/run.sh"
        effective_budget = 480.0 if (spec.smoke_test and float(spec.total_budget_s) >= 7200.0) else float(spec.total_budget_s)
        queue_payload: Dict[str, Any] = {
            "job_id": spec.job_id,
            "tar_gz": remote_tar,
            "tar_sha256": bundle_meta["sha256"],
            "script_path": remote_run_sh,
            "run_drive_dir": spec.shared_run_dir,
            "max_wall_s": int(max(900.0, effective_budget + 900.0)),
            "env": {
                "CTUP_JOB_ID": spec.job_id,
                "CTUP_SHARED_RUN_DIR": spec.shared_run_dir,
                "CTUP_RUN_DRIVE_DIR": spec.shared_run_dir,
                "SLOT_A_METHOD": spec.method_name,
                "SLOT_A_MAG": spec.magnification,
                "AMP_DTYPE": "bf16",
            },
        }

        result: Dict[str, Any] = {
            "job_id": spec.job_id,
            "worker_alias": spec.worker_alias,
            "control_profile": spec.control_profile,
            "control_session": spec.control_session,
            "dry_run": bool(dry_run),
            "drive_job_dir": spec.drive_job_dir,
            "drive_queue_file": spec.drive_queue_file,
            "shared_run_dir": spec.shared_run_dir,
            "bundle": {
                "bytes": bundle_meta["bytes"],
                "sha256": bundle_meta["sha256"],
                "manifest_sha256": bundle_meta["manifest_sha256"],
                "file_count": bundle_meta["file_count"],
            },
            "run_sh_sha256": run_sh_sha,
            "queue_payload": queue_payload,
        }
        if dry_run:
            result["submitted"] = False
            result["run_sh_preview"] = run_sh_text
            return result

        # 1. Upload & enqueue (with kernel-free Jupyter Contents API fallback when shared L4 kernel is busy)
        try:
            if runner is None and os.environ.get("CTUP_FORCE_CONTENTS_API", "").strip() == "1":
                raise RuntimeError("CTUP_FORCE_CONTENTS_API=1")
            upload_meta = upload_bundle_to_colab(
                profile=spec.control_profile,
                session=spec.control_session,
                local_archive=tar_local,
                remote_dir=spec.drive_job_dir,
                extract=False,
                scratch_dir=work_dir,
                runner=runner,
            )
            remote_run_tmp = f"{spec.drive_job_dir}/.run.sh.upload.tmp"
            _run_colab_profile(
                spec.control_profile,
                ["upload", str(run_sh_local), remote_run_tmp, "--session", spec.control_session],
                timeout=120,
                runner=runner,
            )
            enqueue_py = f"""
import hashlib, json, os
from pathlib import Path

run_tmp = Path({remote_run_tmp!r})
run_dst = Path({remote_run_sh!r})
expected_run_sha = {run_sh_sha!r}

raw = run_tmp.read_bytes()
actual_run_sha = hashlib.sha256(raw).hexdigest()
if actual_run_sha != expected_run_sha:
    raise RuntimeError(f"run.sh SHA256 mismatch: {{actual_run_sha}} != {{expected_run_sha}}")
os.chmod(run_tmp, 0o755)
os.replace(run_tmp, run_dst)

shared_dir = Path({spec.shared_run_dir!r})
shared_dir.mkdir(parents=True, exist_ok=True)

q_dst = Path({spec.drive_queue_file!r})
q_dst.parent.mkdir(parents=True, exist_ok=True)
q_tmp = q_dst.parent / f".{{q_dst.name}}.tmp.{{os.getpid()}}"
payload = {queue_payload!r}
with q_tmp.open("w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
    f.flush()
    os.fsync(f.fileno())
os.replace(q_tmp, q_dst)
print("SLOT_A_ENQUEUE_OK", str(q_dst))
"""
            enq_out = exec_remote_python(
                profile=spec.control_profile,
                session=spec.control_session,
                python_code=enqueue_py,
                timeout=35,
                scratch_dir=work_dir,
                runner=runner,
            )
            if "SLOT_A_ENQUEUE_OK" not in enq_out:
                raise RuntimeError(f"Failed to publish queue JSON on Drive: {scrub_secrets(enq_out)}")
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            if runner is not None:
                raise
            # Kernel-free Contents API fallback into pre-existing `/jobs/` & `/workers/<w>/queue/` dirs
            jobs_root = f"{spec.drive_queue_root.rstrip('/')}/jobs"
            flat_tar = f"{jobs_root}/{spec.job_id}_code.tar.gz"
            flat_run = f"{jobs_root}/{spec.job_id}_run.sh"
            _run_colab_profile(
                spec.control_profile,
                ["upload", str(tar_local), flat_tar, "--session", spec.control_session],
                timeout=180,
            )
            verify_tar_dl = work_dir / ".verify_code.tar.gz"
            _run_colab_profile(
                spec.control_profile,
                ["download", flat_tar, str(verify_tar_dl), "--session", spec.control_session],
                timeout=180,
            )
            if sha256_file(verify_tar_dl) != bundle_meta["sha256"]:
                raise RuntimeError("Contents-API code.tar.gz SHA256 verification failed") from exc

            flat_run_text = run_sh_text.replace(shlex.quote(remote_tar), shlex.quote(flat_tar))
            run_sh_local.write_text(flat_run_text, encoding="utf-8")
            _run_colab_profile(
                spec.control_profile,
                ["upload", str(run_sh_local), flat_run, "--session", spec.control_session],
                timeout=120,
            )
            queue_payload["tar_gz"] = flat_tar
            queue_payload["script_path"] = flat_run
            q_local = work_dir / "queue_job.json"
            q_local.write_text(json.dumps(queue_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            _run_colab_profile(
                spec.control_profile,
                ["upload", str(q_local), spec.drive_queue_file, "--session", spec.control_session],
                timeout=120,
            )
            upload_meta = {
                "mode": "contents_api_kernel_free_fallback",
                "remote_tar": flat_tar,
                "remote_run_sh": flat_run,
                "sha256": bundle_meta["sha256"],
                "fallback_reason": scrub_secrets(str(exc))[:240],
            }

        result["submitted"] = True
        result["upload"] = upload_meta
        return result
    finally:
        _cleanup_scratch_subdir(work_dir)


def _resolve_pull_artifacts_dir(pull_artifacts_dir: Union[str, Path]) -> Path:
    cand = Path(pull_artifacts_dir)
    if not cand.is_absolute():
        parts = cand.parts
        if parts and parts[0] == "docs_nckh":
            cand = WORKSPACE_ROOT / cand
        else:
            cand = SLOT_A_RESEARCH_DIR / cand
    return contained_path(SLOT_A_RESEARCH_DIR, cand)


def check_slot_a_job_once(
    job_id: str,
    worker_alias: str = DEFAULT_WORKER_ALIAS,
    control_profile: str = DEFAULT_CONTROL_PROFILE,
    control_session: str = DEFAULT_CONTROL_SESSION,
    pull_artifacts_dir: Optional[Path] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Single-shot remote Drive job check (ZERO loops/sleep per `#173`).

    Inspects worker heartbeat, job state (`queued | running | done | failed_over | missing`),
    redacted log tail (`scrub_secrets`), latest `metrics_history.json`, and downloads any
    new small (`< 5 MB`) `val_step_*.json` / `panel_step_*.png` artifacts into
    `pull_artifacts_dir` strictly inside `docs_nckh/research/trainer/slot_a/`.
    """
    clean_job_id = _validate_job_id(job_id)
    clean_worker = _validate_job_id(worker_alias)
    target_pull_dir: Optional[Path] = (
        _resolve_pull_artifacts_dir(pull_artifacts_dir) if pull_artifacts_dir is not None else None
    )

    work_dir = _allocate_scratch_subdir(f"check_{clean_job_id}")
    try:
        inspect_py = f"""
import hashlib, json, os
from pathlib import Path

qroot = Path({DEFAULT_DRIVE_QUEUE_ROOT!r})
job_id = {clean_job_id!r}
primary_w = {clean_worker!r}
all_workers = [primary_w] + [w for w in ("ultra_a", "ultra_b", "ultra_c") if w != primary_w]
max_bytes = {MAX_PULL_ARTIFACT_BYTES}

def read_json_safe(p):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {{"_read_error": str(exc)}}

def sha256_small(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()

w_dir = qroot / "workers" / primary_w
worker_status = read_json_safe(w_dir / "status.json")
worker_status_slot2 = read_json_safe(w_dir / "status_slot2.json")
shared_dir = qroot / "shared_runs" / job_id
exit_status_rec = read_json_safe(shared_dir / "exit_status.json")

fo_matches = sorted((w_dir / "failed_over").glob(f"*{{job_id}}*.json")) if (w_dir / "failed_over").is_dir() else []
done_rec = read_json_safe(w_dir / "done" / f"{{job_id}}.json")
running_rec = read_json_safe(w_dir / "running" / f"{{job_id}}.json")
queue_matches = sorted((w_dir / "queue").glob(f"*{{job_id}}*.json")) if (w_dir / "queue").is_dir() else []
completed_rec = read_json_safe(shared_dir / "COMPLETED.json")

active_worker = primary_w
failover_info = None

if fo_matches:
    failover_info = read_json_safe(fo_matches[-1]) or {{"file": fo_matches[-1].name}}
    for other_w in all_workers[1:]:
        ow_dir = qroot / "workers" / other_w
        if (ow_dir / "done" / f"{{job_id}}.json").is_file():
            active_worker = other_w
            done_rec = read_json_safe(ow_dir / "done" / f"{{job_id}}.json")
            break
        if (ow_dir / "running" / f"{{job_id}}.json").is_file():
            active_worker = other_w
            running_rec = read_json_safe(ow_dir / "running" / f"{{job_id}}.json")
            break
        if (ow_dir / "queue").is_dir() and list((ow_dir / "queue").glob(f"*{{job_id}}*.json")):
            active_worker = other_w
            break

if fo_matches and done_rec is None and completed_rec is None:
    job_state = "failed_over"
elif (
    running_rec is not None
    or (isinstance(worker_status, dict) and worker_status.get("current_job") == job_id)
    or (isinstance(worker_status_slot2, dict) and worker_status_slot2.get("current_job") == job_id)
):
    job_state = "running"
elif done_rec is not None or completed_rec is not None or exit_status_rec is not None:
    job_state = "done"
elif queue_matches:
    job_state = "queued"
elif fo_matches:
    job_state = "failed_over"
else:
    job_state = "missing"

log_tail = ""
log_file_used = None
log_candidates = []
for cand_w in ([active_worker, primary_w] if active_worker != primary_w else [primary_w]):
    ldir = qroot / "workers" / cand_w / "logs"
    if ldir.is_dir():
        log_candidates.extend(sorted(ldir.glob(f"{{job_id}}*.log"), key=lambda p: p.stat().st_mtime))
if (shared_dir / "live_train.log").is_file():
    log_candidates.append(shared_dir / "live_train.log")
log_candidates.sort(key=lambda p: p.stat().st_mtime)
if log_candidates:
    lp = log_candidates[-1]
    log_file_used = str(lp)
    with lp.open("rb") as lf:
        size = lp.stat().st_size
        lf.seek(max(0, size - 12288))
        log_tail = lf.read().decode("utf-8", errors="replace")[-4000:]

metrics_history = read_json_safe(shared_dir / "metrics_history.json")
framework_probe = read_json_safe(shared_dir / "framework_probe.json")
last_ckpt_sidecar = read_json_safe(shared_dir / "checkpoints" / "last_checkpoint.pth.sha256.json")
best_ckpt_sidecar = read_json_safe(shared_dir / "checkpoints" / "best_checkpoint.pth.sha256.json")

small_artifacts = []
if shared_dir.is_dir():
    patterns = [
        ("val_reports", "val_step_*.json"),
        ("panels", "panel_step_*.png"),
        ("val_preds", "step_*/manifest.json"),
        ("val_preds", "step_*/*.png"),
        ("", "val_step_*.json"),
        ("", "panel_step_*.png"),
    ]
    seen_paths = set()
    for subdir, pat in patterns:
        base = (shared_dir / subdir) if subdir else shared_dir
        if not base.is_dir():
            continue
        for fp in sorted(base.glob(pat)):
            if not fp.is_file() or str(fp) in seen_paths:
                continue
            seen_paths.add(str(fp))
            fsize = fp.stat().st_size
            if 0 < fsize < max_bytes:
                rel = fp.relative_to(shared_dir).as_posix()
                small_artifacts.append({{
                    "rel_path": rel,
                    "remote_path": str(fp),
                    "bytes": fsize,
                    "sha256": sha256_small(fp),
                }})

report = {{
    "job_id": job_id,
    "worker_alias": primary_w,
    "active_worker": active_worker,
    "job_state": job_state,
    "worker_status": worker_status,
    "running_receipt": running_rec,
    "done_receipt": done_rec,
    "completed_marker": completed_rec,
    "failover_info": failover_info,
    "log_file": log_file_used,
    "log_tail": log_tail,
    "metrics_history": metrics_history,
    "framework_probe": framework_probe,
    "last_checkpoint_sidecar": last_ckpt_sidecar,
    "best_checkpoint_sidecar": best_ckpt_sidecar,
    "small_artifacts": small_artifacts,
}}
print("SLOT_A_INSPECT_JSON_BEGIN")
print(json.dumps(report, ensure_ascii=False))
print("SLOT_A_INSPECT_JSON_END")
"""
        try:
            raw_out = exec_remote_python(
                profile=control_profile,
                session=control_session,
                python_code=inspect_py,
                timeout=25,
                scratch_dir=work_dir,
                runner=runner,
            )
            m = re.search(
                r"SLOT_A_INSPECT_JSON_BEGIN\s*(\{.*?\})\s*SLOT_A_INSPECT_JSON_END",
                raw_out,
                flags=re.DOTALL,
            )
            if not m:
                raise RuntimeError(
                    f"Unexpected remote inspect output for {clean_job_id}: {scrub_secrets(raw_out)[-1200:]}"
                )
            parsed = json.loads(m.group(1))
        except (subprocess.TimeoutExpired, RuntimeError):
            if runner is not None:
                raise
            # Kernel-free Contents API inspection fallback
            w_root = f"{DEFAULT_DRIVE_QUEUE_ROOT}/workers/{clean_worker}"
            sh_root = f"{DEFAULT_DRIVE_QUEUE_ROOT}/shared_runs/{clean_job_id}"

            def _try_dl_json(rpath: str, tag: str) -> Optional[Dict[str, Any]]:
                loc = work_dir / f".fb_{tag}.json"
                try:
                    _run_colab_profile(control_profile, ["download", rpath, str(loc), "--session", control_session], timeout=45)
                    return json.loads(loc.read_text(encoding="utf-8"))
                except Exception:
                    return None

            def _try_dl_text(rpath: str, tag: str) -> str:
                loc = work_dir / f".fb_{tag}.txt"
                try:
                    _run_colab_profile(control_profile, ["download", rpath, str(loc), "--session", control_session], timeout=45)
                    return loc.read_text(encoding="utf-8", errors="replace")[-4000:]
                except Exception:
                    return ""

            w_status = _try_dl_json(f"{w_root}/status.json", "status")
            done_rec = _try_dl_json(f"{w_root}/done/{clean_job_id}.json", "done")
            run_rec = _try_dl_json(f"{w_root}/running/{clean_job_id}.json", "running")
            comp_rec = _try_dl_json(f"{sh_root}/COMPLETED.json", "completed")
            mh_rec = _try_dl_json(f"{sh_root}/metrics_history.json", "mh")
            fp_rec = _try_dl_json(f"{sh_root}/framework_probe.json", "probe")
            last_sc = _try_dl_json(f"{sh_root}/checkpoints/last_checkpoint.pth.sha256.json", "last_sc")
            best_sc = _try_dl_json(f"{sh_root}/checkpoints/best_checkpoint.pth.sha256.json", "best_sc")
            log_tail = _try_dl_text(f"{w_root}/logs/{clean_job_id}.log", "log0") or _try_dl_text(
                f"{w_root}/logs/{clean_job_id}_att1.log", "log1"
            )

            if done_rec is not None or comp_rec is not None:
                j_state = "done"
            elif run_rec is not None or (isinstance(w_status, dict) and w_status.get("current_job") == clean_job_id):
                j_state = "running"
            else:
                j_state = "queued"

            small_arts: List[Dict[str, Any]] = []
            for sub_d in ("panels", "val_reports"):
                try:
                    ls_out = _run_colab_profile(
                        control_profile, ["ls", f"{sh_root}/{sub_d}", "--session", control_session], timeout=30
                    )
                    for tok in ls_out.splitlines():
                        fn = tok.strip().rstrip("/")
                        if fn.startswith(("panel_step_", "val_step_")) and fn.endswith((".png", ".json")):
                            small_arts.append(
                                {
                                    "rel_path": f"{sub_d}/{fn}",
                                    "remote_path": f"{sh_root}/{sub_d}/{fn}",
                                    "bytes": 1024,
                                    "sha256": "",
                                }
                            )
                except Exception:
                    pass

            parsed = {
                "job_id": clean_job_id,
                "worker_alias": clean_worker,
                "active_worker": clean_worker,
                "job_state": j_state,
                "worker_status": w_status,
                "running_receipt": run_rec,
                "done_receipt": done_rec,
                "completed_marker": comp_rec,
                "failover_info": None,
                "log_file": f"{w_root}/logs/{clean_job_id}.log",
                "log_tail": log_tail,
                "metrics_history": mh_rec,
                "framework_probe": fp_rec,
                "last_checkpoint_sidecar": last_sc,
                "best_checkpoint_sidecar": best_sc,
                "small_artifacts": small_arts,
                "inspect_mode": "contents_api_fallback",
            }
        parsed["log_tail"] = scrub_secrets(str(parsed.get("log_tail") or ""))

        downloaded_files: List[str] = []
        if target_pull_dir is not None:
            target_pull_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(parsed.get("metrics_history"), dict):
                _atomic_write_local_json(
                    target_pull_dir / "metrics_history.json",
                    parsed["metrics_history"],
                )

            for item in parsed.get("small_artifacts") or []:
                fbytes = int(item.get("bytes", 0))
                if fbytes <= 0 or fbytes >= MAX_PULL_ARTIFACT_BYTES:
                    continue
                rel_p = str(item["rel_path"])
                expected_sha = str(item["sha256"]).lower()
                dst_local = _safe_rel_subpath(target_pull_dir, rel_p)
                if dst_local.is_file() and sha256_file(dst_local).lower() == expected_sha:
                    continue

                dst_local.parent.mkdir(parents=True, exist_ok=True)
                dl_tmp = work_dir / f".dl_{len(downloaded_files)}_{dst_local.name}"
                _run_colab_profile(
                    control_profile,
                    [
                        "download",
                        str(item["remote_path"]),
                        str(dl_tmp),
                        "--session",
                        control_session,
                    ],
                    timeout=120,
                    runner=runner,
                )
                actual_sha = sha256_file(dl_tmp).lower()
                if expected_sha and actual_sha != expected_sha:
                    raise IOError(
                        f"Downloaded artifact SHA256 mismatch for {rel_p}: {actual_sha} != {expected_sha}"
                    )
                os.replace(dl_tmp, dst_local)
                downloaded_files.append(str(dst_local))

        parsed["downloaded_files"] = downloaded_files
        return parsed
    finally:
        _cleanup_scratch_subdir(work_dir)


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CTU_P Slot A Colab A100-80GB job submitter & one-shot Drive queue inspector."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit", help="Package PAX .tar.gz + run.sh and enqueue Slot A job")
    p_sub.add_argument("--job-id", required=True)
    p_sub.add_argument("--worker", default=DEFAULT_WORKER_ALIAS)
    p_sub.add_argument("--profile", default=DEFAULT_CONTROL_PROFILE)
    p_sub.add_argument("--session", default=DEFAULT_CONTROL_SESSION)
    p_sub.add_argument("--method", default="uot_cfm")
    p_sub.add_argument("--mag", default="10X", choices=["4X", "10X"])
    p_sub.add_argument("--max-steps", type=int, default=25000)
    p_sub.add_argument("--eval-every", type=int, default=1500)
    p_sub.add_argument("--ckpt-every", type=int, default=1000)
    p_sub.add_argument("--total-budget-s", type=float, default=7200.0)
    p_sub.add_argument("--smoke-test", action="store_true")
    p_sub.add_argument("--dry-run", action="store_true")
    p_sub.add_argument("--queue-priority", default="001")
    p_sub.add_argument("--resume-from-job", default="")
    p_sub.add_argument("--extra-arg", action="append", default=[])

    p_chk = sub.add_parser("check-once", help="Single-shot Drive queue check (no polling #173)")
    p_chk.add_argument("--job-id", required=True)
    p_chk.add_argument("--worker", default=DEFAULT_WORKER_ALIAS)
    p_chk.add_argument("--profile", default=DEFAULT_CONTROL_PROFILE)
    p_chk.add_argument("--session", default=DEFAULT_CONTROL_SESSION)
    p_chk.add_argument("--pull-dir", type=Path, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_cli_parser().parse_args(argv)
    if args.cmd == "submit":
        spec = SlotAJobSpec(
            job_id=args.job_id,
            worker_alias=args.worker,
            control_profile=args.profile,
            control_session=args.session,
            method_name=args.method,
            magnification=args.mag,
            max_steps=args.max_steps,
            eval_every=args.eval_every,
            ckpt_every=args.ckpt_every,
            total_budget_s=args.total_budget_s,
            smoke_test=args.smoke_test,
            extra_cli_args=tuple(args.extra_arg),
            queue_priority=args.queue_priority,
            resume_from_job_id=args.resume_from_job,
        )
        rep = build_and_submit_slot_a_job(spec, dry_run=args.dry_run)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "check-once":
        rep = check_slot_a_job_once(
            job_id=args.job_id,
            worker_alias=args.worker,
            control_profile=args.profile,
            control_session=args.session,
            pull_artifacts_dir=args.pull_dir,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
