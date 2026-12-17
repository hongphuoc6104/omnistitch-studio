"""Slot C (L4 23GB) Colab Job Dispatcher, Packager & One-Shot Monitor.

Implements `SPEC_CONTRACT.md` §2.4 for `@trainer-3` (Slot C — `ultra_c` L4 23GB,
with automatic fallback to CLI L4 `ctup-gpu-ultra_a-l4-20261216-024827` on `ultra_a`).

Engineering & Safety Invariants:
- Disk Rule (#29): ZERO writes to `/tmp`, `~/`, or `~/.cache`. All temporary bundles,
  staging trees, and `colab exec --file` scripts live strictly inside
  `docs_nckh/research/trainer/slot_c/.colab_scratch` (on `the project workspace`) and are
  removed unconditionally in `finally:`.
- Secret Hygiene (CASE-006): Every CLI stdout/stderr, log tail, and error message is
  redacted via `tools.vs_bench.colab_sync.scrub_secrets`.
- Deterministic Packaging (CASE-005/019): Reuses `build_vs_bench_bundle` (PAX `.tar.gz`,
  `mtime=0`, `uid=0`, `gid=0`, external symlinks rejected) while placing Slot C code
  under `tools/vs_methods/slot_c/` so `python3 -m tools.vs_methods.slot_c.train_cli`
  imports cleanly on Colab.
- Unified Failover Layout (#168, #178, CASE-016/020/032): Both `drive_queue` and
  `cli_l4_fallback` write checkpoints/metrics/panels to `shared_runs/<job_id>/`,
  auto-detect verified `CTUP_RESUME_CKPT` (`.sha256.json` sidecar), and emit matching
  `running/<job_id>.json`, `logs/<job_id>_att<N>.log`, and `done/<job_id>.json`.
- Non-Polling Monitor (#173): `check_slot_c_job_once` performs strictly ONE remote
  inspection and downloads only lightweight `metrics.json` and the latest `panel_*.png`
  to `docs_nckh/research/trainer/slot_c/runs/<job_id>/` (ZERO `while/sleep` loops).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

_STUDIO_ROOT = Path(__file__).resolve().parents[2]
if str(_STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(_STUDIO_ROOT))

from tools.vs_bench.colab_sync import (  # noqa: E402
    DEFAULT_EXCLUDES,
    DRIVE_NCKH_SHORTCUT,
    _run_colab_profile,
    build_vs_bench_bundle,
    exec_remote_python,
    scrub_secrets,
    sha256_bytes,
    sha256_file,
    upload_bundle_to_colab,
)
from tools.vs_bench.data import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    STUDIO_ROOT,
    WORKSPACE_ROOT,
    contained_path,
)

# Canonical Slot C infrastructure constants (#168, #178, #182, SPEC_CONTRACT.md §2.4)
CONTROL_PROFILE = "ultra_a"
CONTROL_SESSION = "ctup-gpu-ultra_a-l4-20261216-024827"
PRIMARY_WORKER_ALIAS = "ultra_c"
FALLBACK_WORKER_ALIAS = "cli_l4_ultra_a"
KNOWN_WORKERS: Tuple[str, ...] = (
    PRIMARY_WORKER_ALIAS,
    FALLBACK_WORKER_ALIAS,
    "ultra_a",
    "ultra_b",
)

QUEUE_ROOT = "/content/drive/MyDrive/CTU_P_Runs_202612"
DEFAULT_LOCAL_DATA_DIR = "/content/local_clinical_data"
MIN_DISK_FREE_GB = 15.0
STALE_HEARTBEAT_S = 300.0
DEFAULT_MAX_PANEL_BYTES = 16 * 1024 * 1024  # 16 MiB cap for local panel sync (#29)

SLOT_C_CODE_DIR = STUDIO_ROOT / "tools" / "vs_methods" / "slot_c"
SLOT_C_RESEARCH_DIR = WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_c"
SLOT_C_SCRATCH_DIR = SLOT_C_RESEARCH_DIR / ".colab_scratch"
SLOT_C_RUNS_DIR = SLOT_C_RESEARCH_DIR / "runs"

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_PRIORITY_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
_EXTRA_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def scrub_text(text: str) -> str:
    """Apply `vs_bench.colab_sync.scrub_secrets` plus Bearer header redaction (CASE-006)."""
    cleaned = scrub_secrets(text)
    cleaned = _EXTRA_BEARER_RE.sub(r"\1[redacted_bearer]", cleaned)
    return cleaned


def _scrub_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, list):
        return [_scrub_obj(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _scrub_obj(v) for k, v in obj.items()}
    return obj


def _validate_job_id(job_id: str) -> str:
    if not job_id or not _JOB_ID_RE.fullmatch(job_id) or ".." in job_id:
        raise ValueError(
            f"Invalid job_id {job_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,95}}$ without '..'"
        )
    return job_id


def _validate_priority_prefix(prefix: str) -> str:
    if not prefix or not _PRIORITY_RE.fullmatch(prefix):
        raise ValueError(f"Invalid priority_prefix {prefix!r}")
    return prefix


def _ensure_safe_scratch(
    scratch_dir: Union[str, Path],
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
) -> Path:
    """Enforce #29: scratch directory must stay inside workspace on `the project workspace`."""
    ws_root = Path(os.path.realpath(str(workspace_root)))
    safe = contained_path(ws_root, scratch_dir)
    safe.mkdir(parents=True, exist_ok=True)
    return safe


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(path, raw)


def _extract_marked_json(output: str, marker: str) -> Dict[str, Any]:
    for line in reversed(output.splitlines()):
        if marker in line:
            raw_json = line.split(marker, 1)[1].strip()
            return json.loads(raw_json)
    raise RuntimeError(
        f"Missing expected marker {marker!r} in remote output:\n{scrub_text(output)[-1200:]}"
    )


def _copy_safe_method_tree(
    src_dir: Path,
    dst_dir: Path,
    workspace_root: Path,
    excludes: Iterable[str] = DEFAULT_EXCLUDES,
) -> None:
    """Copy clean method source files into staging tree, rejecting external symlinks (CASE-005)."""
    exclude_set = set(excludes)
    ws_real = Path(os.path.realpath(str(workspace_root)))
    src_real = Path(os.path.realpath(str(src_dir)))
    try:
        src_real.relative_to(ws_real)
    except ValueError as exc:
        raise ValueError(f"method_dir escapes workspace root: {src_dir}") from exc

    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in exclude_set and not d.startswith(".vs_wsi_mmap_"))
        for fname in sorted(files):
            if fname in exclude_set or fname.endswith((".pyc", ".pyo", ".tar.gz")):
                continue
            if any(bad in fname.lower() for bad in ("token.json", "storage_state", ".env")):
                continue
            fpath = Path(root) / fname
            rel = fpath.relative_to(src_dir)
            resolved = Path(os.path.realpath(str(fpath)))
            try:
                resolved.relative_to(ws_real)
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe symlink escaping workspace root (CASE-005): {rel.as_posix()} -> {resolved}"
                ) from exc
            if not resolved.is_file():
                continue
            out_file = dst_dir / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved, out_file)


def build_slot_c_bundle(
    output_tar_gz: Union[str, Path],
    job_id: str = "slot_c_bundle",
    method_dir: Union[str, Path] = SLOT_C_CODE_DIR,
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    train_entrypoint: str = "python3 -u -m tools.vs_methods.slot_c.train_cli",
    drive_output_dir: Optional[str] = None,
    scratch_dir: Union[str, Path] = SLOT_C_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
) -> Dict[str, Any]:
    """Build deterministic PAX `.tar.gz` via `build_vs_bench_bundle` with `tools/vs_methods/slot_c/` layout.

    `build_vs_bench_bundle` mounts `method_dir` at `tools/<method_dir.name>/`. To ensure
    `tools.vs_methods.slot_c` is importable without bundling unrelated `slot_a`/`slot_b` trees,
    we mirror `slot_c` cleanly into `<scratch_dir>/.stage_.../vs_methods/<slot_name>/` and clean
    up the staging tree in `finally:`.
    """
    clean_job_id = _validate_job_id(job_id)
    ws_root = Path(os.path.realpath(str(workspace_root)))
    safe_out = contained_path(ws_root, output_tar_gz)
    safe_method = contained_path(ws_root, method_dir)
    if not safe_method.is_dir():
        raise FileNotFoundError(f"Slot C method_dir does not exist: {safe_method}")
    safe_scratch = _ensure_safe_scratch(scratch_dir, ws_root)
    run_drive_dir = drive_output_dir or f"{QUEUE_ROOT}/shared_runs/{clean_job_id}"

    if safe_method.name == "vs_methods":
        return build_vs_bench_bundle(
            output_tar_gz=safe_out,
            method_dir=safe_method,
            method_slug=f"slot_c_{clean_job_id}",
            manifest_path=manifest_path,
            train_entrypoint=train_entrypoint,
            drive_output_dir=run_drive_dir,
            include_colab_ops_scripts=True,
            workspace_root=ws_root,
        )

    stage_root = Path(tempfile.mkdtemp(prefix=f".stage_{clean_job_id}_", dir=str(safe_scratch)))
    try:
        staged_vs_methods = stage_root / "vs_methods"
        staged_slot = staged_vs_methods / safe_method.name
        _copy_safe_method_tree(safe_method, staged_slot, ws_root)
        return build_vs_bench_bundle(
            output_tar_gz=safe_out,
            method_dir=staged_vs_methods,
            method_slug=f"slot_c_{clean_job_id}",
            manifest_path=manifest_path,
            train_entrypoint=train_entrypoint,
            drive_output_dir=run_drive_dir,
            include_colab_ops_scripts=True,
            workspace_root=ws_root,
        )
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def render_slot_c_run_script(
    job_id: str,
    train_cmd: str,
    queue_root: str = QUEUE_ROOT,
    tar_remote_path: Optional[str] = None,
    tar_sha256: str = "",
    stage_10x: bool = True,
    skip_stage: bool = False,
    allow_existing_resume: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
) -> str:
    """Render VM-side `run.sh` shared by both `drive_queue` and `cli_l4_fallback`."""
    clean_job_id = _validate_job_id(job_id)
    qroot = queue_root.rstrip("/")
    shared_run_dir = f"{qroot}/shared_runs/{clean_job_id}"
    remote_tar = tar_remote_path or f"{qroot}/jobs/{clean_job_id}/code.tar.gz"

    extra_exports: List[str] = []
    for k, v in sorted((extra_env or {}).items()):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)):
            raise ValueError(f"Invalid environment variable name: {k!r}")
        extra_exports.append(f"export {k}=${{{k}:-{shlex.quote(str(v))}}}")
    extra_exports_block = "\n".join(extra_exports)

    cohorts_list = "4X 10X" if stage_10x else "4X"
    skip_flag = "1" if skip_stage else "0"
    resume_flag = "1" if allow_existing_resume else "0"

    return f"""#!/usr/bin/env bash
# Auto-generated by tools.vs_methods.slot_c.colab_job for job: {clean_job_id}
# Enforces #29, #55, #70, #168, #178, CASE-005, CASE-008, CASE-016, CASE-020, CASE-032, CASE-034.
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${{PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"
export CTUP_JOB_ID="${{CTUP_JOB_ID:-{shlex.quote(clean_job_id)}}}"
export CTUP_QUEUE_ROOT="${{CTUP_QUEUE_ROOT:-{shlex.quote(qroot)}}}"
export CTUP_RUN_DRIVE_DIR="${{CTUP_RUN_DRIVE_DIR:-{shlex.quote(shared_run_dir)}}}"
export CTUP_DRIVE_OUT_DIR="${{CTUP_RUN_DRIVE_DIR}}"
export CTUP_DATA_DIR="${{CTUP_DATA_DIR:-{shlex.quote(DEFAULT_LOCAL_DATA_DIR)}}}"
export CTUP_LOCAL_DATA_DIR="${{CTUP_DATA_DIR}}"
export CTUP_JOB_DIR="${{CTUP_JOB_DIR:-/content/ctup_jobs/${{CTUP_JOB_ID}}}}"
export CODE_ROOT="${{CODE_ROOT:-${{CTUP_JOB_DIR}}/code}}"
export NCKH_DIR="${{NCKH_DIR:-{shlex.quote(DRIVE_NCKH_SHORTCUT)}}}"
export SKIP_STAGE="${{SKIP_STAGE:-{skip_flag}}}"
export CTUP_AUTO_RESUME="${{CTUP_AUTO_RESUME:-{resume_flag}}}"
{extra_exports_block}

mkdir -p "${{CTUP_RUN_DRIVE_DIR}}" "${{CTUP_RUN_DRIVE_DIR}}/checkpoints" "${{CTUP_JOB_DIR}}" "${{CTUP_DATA_DIR}}"

# 1. Verify / extract code bundle if not already extracted by drive_queue_worker
if [[ ! -d "${{CODE_ROOT}}/tools/vs_methods/slot_c" ]]; then
  python3 - {shlex.quote(remote_tar)} "${{CODE_ROOT}}" {shlex.quote(tar_sha256)} <<'PY'
import hashlib, sys, tarfile
from pathlib import Path

tar_path = Path(sys.argv[1])
dest_dir = Path(sys.argv[2])
expected_sha = sys.argv[3]
if expected_sha:
    h = hashlib.sha256()
    with tar_path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != expected_sha:
        raise ValueError(f"Bundle SHA256 mismatch: {{h.hexdigest()}} != {{expected_sha}}")
dest_dir.mkdir(parents=True, exist_ok=True)
dest_resolved = dest_dir.resolve()
with tarfile.open(tar_path, "r:*") as tf:
    for m in tf.getmembers():
        if m.issym() or m.islnk():
            raise ValueError(f"Unsafe link in archive (CASE-005): {{m.name}}")
        (dest_dir / m.name).resolve().relative_to(dest_resolved)
    tf.extractall(dest_dir)
print("[slot_c] Extracted verified bundle into", dest_dir, flush=True)
PY
fi

# 2. Direct stream-staging from Drive ZIPs into local SSD (zero /tmp copy, #55/#70/CASE-008)
if [[ "${{SKIP_STAGE}}" != "1" ]]; then
  for MAG in {cohorts_list}; do
    DST="${{CTUP_DATA_DIR}}/${{MAG}}"
    ZIP_SRC="${{NCKH_DIR}}/${{MAG}}_SORTED.zip"
    if [[ -d "${{DST}}" ]] && [[ -n "$(ls -A "${{DST}}" 2>/dev/null || true)" ]]; then
      echo "[slot_c] Data ${{MAG}} already staged at ${{DST}}"
    elif [[ -f "${{ZIP_SRC}}" ]]; then
      echo "[slot_c] Streaming ${{ZIP_SRC}} -> ${{CTUP_DATA_DIR}} (zero /tmp copy)..."
      unzip -q -o "${{ZIP_SRC}}" -d "${{CTUP_DATA_DIR}}"
    elif [[ -d "${{NCKH_DIR}}/${{MAG}}" ]]; then
      mkdir -p "${{DST}}"
      cp -a "${{NCKH_DIR}}/${{MAG}}/." "${{DST}}/"
    else
      echo "[slot_c] WARNING: Neither ${{DST}} nor ${{ZIP_SRC}} found" >&2
    fi
  done
fi

# 3. Auto-detect verified CTUP_RESUME_CKPT from shared_runs/<job_id>/ (#178, CASE-020/032)
if [[ "${{CTUP_AUTO_RESUME}}" == "1" ]] && [[ -z "${{CTUP_RESUME_CKPT:-}}" ]]; then
  FOUND_CKPT="$(python3 - "${{CTUP_RUN_DRIVE_DIR}}" <<'PY'
import json, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
candidates = (
    run_dir / "checkpoints" / "last_checkpoint.pth",
    run_dir / "checkpoints" / "prev_checkpoint.pth",
    run_dir / "last_checkpoint.pth",
)
for cand in candidates:
    if not cand.is_file() or cand.stat().st_size <= 0:
        continue
    sidecar = cand.with_name(cand.name + ".sha256.json")
    if sidecar.is_file():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            if meta.get("drive_backup_verified") and meta.get("bytes") == cand.stat().st_size:
                print(str(cand))
                raise SystemExit(0)
        except Exception:
            continue
    else:
        print(str(cand))
        raise SystemExit(0)
PY
)"
  if [[ -n "${{FOUND_CKPT}}" ]]; then
    export CTUP_RESUME_CKPT="${{FOUND_CKPT}}"
    echo "[slot_c] Auto-detected verified resume checkpoint: ${{CTUP_RESUME_CKPT}}"
  fi
fi

# 4. Select Python binary (prefer CTUP_PYTHON or torch-ready venv, else Colab CUDA python3)
if [[ -n "${{CTUP_PYTHON:-}}" ]] && [[ -x "${{CTUP_PYTHON}}" ]]; then
  PYTHON_BIN="${{CTUP_PYTHON}}"
elif [[ -x "/content/ctup_venv/bin/python" ]] && "/content/ctup_venv/bin/python" -c "import torch" >/dev/null 2>&1; then
  PYTHON_BIN="/content/ctup_venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi
export PYTHON_BIN

# 5. Hardware precision guard (bf16 on L4/A100/H100 vs fp32 on T4 cc 7.5: CASE-034)
export VS_BENCH_AMP_DTYPE="$("${{PYTHON_BIN}}" -c "
import torch
print('bf16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'fp32')
" 2>/dev/null || echo "fp32")"
export AMP_DTYPE="${{AMP_DTYPE:-${{VS_BENCH_AMP_DTYPE}}}}"

export PYTHONPATH="${{CODE_ROOT}}:${{CODE_ROOT}}/colab_ops:${{PYTHONPATH:-}}"
export CTUP_MANIFEST_PATH="${{CODE_ROOT}}/manifests/ctup_cohort_manifest.json"

cd "${{CODE_ROOT}}"
echo "[slot_c] Launching job=${{CTUP_JOB_ID}} precision=${{AMP_DTYPE}} run_dir=${{CTUP_RUN_DRIVE_DIR}}"
{train_cmd}
"""


def _render_fallback_runner_py(
    job_spec: Dict[str, Any],
    queue_root: str,
    worker_alias: str = FALLBACK_WORKER_ALIAS,
    min_free_gb: float = MIN_DISK_FREE_GB,
) -> str:
    """Render VM-side detached file-child job wrapper matching `drive_queue_worker.py` layout (CASE-016)."""
    job_spec_json = json.dumps(job_spec, ensure_ascii=False)
    return f'''#!/usr/bin/env python3
"""Detached CLI L4 fallback runner mirroring drive_queue_worker.py layout (CASE-016/#178)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

QUEUE_ROOT = Path({queue_root!r})
WORKER_ALIAS = {worker_alias!r}
MIN_FREE_GB = {float(min_free_gb)!r}
JOB_SPEC = json.loads({job_spec_json!r})


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{{path.name}}.tmp.{{os.getpid()}}"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def disk_free_gb(path: str = "/content") -> float:
    try:
        return round(shutil.disk_usage(path).free / (1024.0 ** 3), 2)
    except OSError:
        return -1.0


def run_capture(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return r.stdout.strip()
    except Exception as exc:
        return f"err:{{exc}}"


def collect_hw_info() -> dict:
    return {{
        "gpu": run_capture([
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version,compute_cap",
            "--format=csv,noheader",
        ]),
        "disk_free_gb": disk_free_gb("/content"),
        "python": sys.version.split()[0],
    }}


def find_verified_resume_ckpt(run_drive_dir: Path) -> str | None:
    for cand in (
        run_drive_dir / "checkpoints" / "last_checkpoint.pth",
        run_drive_dir / "checkpoints" / "prev_checkpoint.pth",
        run_drive_dir / "last_checkpoint.pth",
    ):
        if not cand.is_file() or cand.stat().st_size <= 0:
            continue
        sidecar = cand.with_name(cand.name + ".sha256.json")
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                if meta.get("drive_backup_verified") and meta.get("bytes") == cand.stat().st_size:
                    return str(cand)
            except Exception:
                continue
        else:
            return str(cand)
    return None


def safe_extract_tar(tar_path: Path, dest_dir: Path, expected_sha256: str | None) -> None:
    if expected_sha256:
        h = hashlib.sha256()
        with tar_path.open("rb") as f:
            while b := f.read(4 * 1024 * 1024):
                h.update(b)
        if h.hexdigest() != expected_sha256:
            raise ValueError(f"Tar SHA256 mismatch: {{h.hexdigest()}} != {{expected_sha256}}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if m.issym() or m.islnk():
                raise ValueError(f"Unsafe link member (CASE-005): {{m.name}}")
            (dest_dir / m.name).resolve().relative_to(dest_resolved)
        tf.extractall(dest_dir)


def main() -> int:
    job = dict(JOB_SPEC)
    job_id = str(job["job_id"])
    attempt = int(job.get("attempt", 1))
    worker_dir = QUEUE_ROOT / "workers" / WORKER_ALIAS
    for sub in ("queue", "running", "done", "logs", "runs", "failed_over"):
        (worker_dir / sub).mkdir(parents=True, exist_ok=True)
    run_drive_dir = Path(job.get("run_drive_dir") or (QUEUE_ROOT / "shared_runs" / job_id))
    run_drive_dir.mkdir(parents=True, exist_ok=True)

    status_path = worker_dir / "status.json"
    running_file = worker_dir / "running" / f"{{job_id}}.json"
    done_file = worker_dir / "done" / f"{{job_id}}.json"
    shared_done_file = run_drive_dir / "done_receipt.json"
    drive_log = worker_dir / "logs" / f"{{job_id}}_att{{attempt}}.log"

    local_job_dir = Path("/content/ctup_jobs") / job_id
    local_job_dir.mkdir(parents=True, exist_ok=True)
    local_log = local_job_dir / f"job_att{{attempt}}.log"

    state = {{
        "worker_alias": WORKER_ALIAS,
        "state": "running_job",
        "started_utc": utc_now(),
        "heartbeat_utc": utc_now(),
        "queue_root": str(QUEUE_ROOT),
        "hw": collect_hw_info(),
        "current_job": job_id,
    }}
    job["attempt"] = attempt
    job["run_drive_dir"] = str(run_drive_dir)
    job["assigned_worker"] = WORKER_ALIAS
    job["pid"] = os.getpid()
    job["started_utc"] = utc_now()
    job["heartbeat_utc"] = utc_now()
    atomic_write_json(running_file, job)
    atomic_write_json(status_path, state)

    child_proc: list[subprocess.Popen | None] = [None]

    def _forward_sig(signum, _frame):
        p = child_proc[0]
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signum)
            except OSError:
                try:
                    p.send_signal(signum)
                except OSError:
                    pass

    signal.signal(signal.SIGTERM, _forward_sig)
    signal.signal(signal.SIGINT, _forward_sig)

    t0 = time.time()
    rc = -1
    error_msg = None
    try:
        if disk_free_gb("/content") < MIN_FREE_GB:
            raise RuntimeError(f"Insufficient disk on /content: {{disk_free_gb('/content')}} GiB < {{MIN_FREE_GB}} GiB")

        if job.get("tar_gz"):
            safe_extract_tar(Path(job["tar_gz"]), local_job_dir / "code", job.get("tar_sha256"))

        env = os.environ.copy()
        env.update({{str(k): str(v) for k, v in (job.get("env") or {{}}).items()}})
        env["CTUP_JOB_ID"] = job_id
        env["CTUP_JOB_ATTEMPT"] = str(attempt)
        env["CTUP_WORKER_ALIAS"] = WORKER_ALIAS
        env["CTUP_JOB_DIR"] = str(local_job_dir)
        env["CTUP_DATA_DIR"] = "/content/local_clinical_data"
        env["CTUP_RUN_DRIVE_DIR"] = str(run_drive_dir)

        if env.get("CTUP_AUTO_RESUME", "1") == "1" and not env.get("CTUP_RESUME_CKPT"):
            ckpt = find_verified_resume_ckpt(run_drive_dir)
            if ckpt:
                env["CTUP_RESUME_CKPT"] = ckpt

        cmd = ["bash", str(job["script_path"])]
        cwd = str(local_job_dir / "code") if (local_job_dir / "code").is_dir() else str(local_job_dir)
        with local_log.open("wb") as lf:
            proc = subprocess.Popen(
                cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
            )
            child_proc[0] = proc
            last_sync = 0.0
            while proc.poll() is None:
                now = time.time()
                if now - last_sync >= 20.0:
                    last_sync = now
                    try:
                        tmp_log = drive_log.with_suffix(".log.tmp")
                        shutil.copy2(local_log, tmp_log)
                        os.replace(tmp_log, drive_log)
                    except OSError:
                        pass
                    hb = utc_now()
                    job["heartbeat_utc"] = hb
                    atomic_write_json(running_file, job)
                    state["heartbeat_utc"] = hb
                    state["hw"] = collect_hw_info()
                    atomic_write_json(status_path, state)
                time.sleep(3.0)
            rc = proc.returncode
    except Exception as exc:
        error_msg = f"{{type(exc).__name__}}: {{exc}}"
        with local_log.open("ab") as lf:
            lf.write(f"\\n[FALLBACK_RUNNER_ERROR] {{error_msg}}\\n".encode("utf-8"))
    finally:
        try:
            if local_log.is_file():
                tmp_log = drive_log.with_suffix(".log.tmp")
                shutil.copy2(local_log, tmp_log)
                os.replace(tmp_log, drive_log)
        except OSError:
            pass
        last_ckpt = find_verified_resume_ckpt(run_drive_dir)
        receipt = {{
            "job_id": job_id,
            "attempt": attempt,
            "worker_alias": WORKER_ALIAS,
            "returncode": rc,
            "retryable": rc != 0 and (
                disk_free_gb("/content") < MIN_FREE_GB
                or rc in (-15, -9, 137, 143)
                or last_ckpt is not None
            ),
            "error": error_msg,
            "elapsed_s": round(time.time() - t0, 1),
            "finished_utc": utc_now(),
            "drive_log": str(drive_log),
            "run_drive_dir": str(run_drive_dir),
            "last_verified_ckpt": last_ckpt,
            "job_spec": job,
        }}
        atomic_write_json(done_file, receipt)
        atomic_write_json(shared_done_file, receipt)
        try:
            running_file.unlink()
        except OSError:
            pass
        state["state"] = "disk_low" if disk_free_gb("/content") < MIN_FREE_GB else "idle"
        state["current_job"] = None
        state["last_job"] = {{k: v for k, v in receipt.items() if k != "job_spec"}}
        state["heartbeat_utc"] = utc_now()
        atomic_write_json(status_path, state)
    return 0 if rc == 0 else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def probe_slot_c_target(
    control_profile: str = CONTROL_PROFILE,
    control_session: str = CONTROL_SESSION,
    primary_worker: str = PRIMARY_WORKER_ALIAS,
    queue_root: str = QUEUE_ROOT,
    stale_seconds: float = STALE_HEARTBEAT_S,
    min_free_gb: float = MIN_DISK_FREE_GB,
    timeout: int = 60,
    scratch_dir: Union[str, Path] = SLOT_C_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Probe primary Slot C Drive worker (`ultra_c`) AND CLI L4 fallback VM in one pass.

    Selects:
    - `dispatch_mode = "drive_queue"` when `workers/<primary_worker>/status.json` is online
      (`heartbeat_age_s < stale_seconds`, state not stopped/disk_low) AND `disk_free_gb >= min_free_gb`.
    - `dispatch_mode = "cli_l4_fallback"` otherwise, reporting CLI L4 VRAM, disk, and staging status.
    """
    safe_scratch = _ensure_safe_scratch(scratch_dir, workspace_root)
    qroot = queue_root.rstrip("/")

    probe_py = f"""
import json, os, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

QUEUE_ROOT = Path({qroot!r})
PRIMARY = {primary_worker!r}
FALLBACK = {FALLBACK_WORKER_ALIAS!r}
STALE_S = {float(stale_seconds)!r}
MIN_FREE_GB = {float(min_free_gb)!r}
NCKH_DIR = Path({DRIVE_NCKH_SHORTCUT!r})
LOCAL_DATA = Path({DEFAULT_LOCAL_DATA_DIR!r})
IMAGE_EXTS = {{".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}}

def parse_utc(ts):
    if not ts:
        return 0.0
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return 0.0

def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def disk_free(p="/content"):
    try:
        return round(shutil.disk_usage(p).free / (1024.0 ** 3), 2)
    except OSError:
        return -1.0

def inspect_stage(mag):
    d = LOCAL_DATA / mag
    marker = LOCAL_DATA / f".{{mag}}_SORTED.staged_dedup.json"
    exists = d.is_dir()
    img_count = 0
    if exists:
        for f in d.rglob("*"):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                img_count += 1
    marker_data = None
    if marker.is_file():
        try:
            marker_data = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            marker_data = {{"corrupt": True}}
    return {{"dir": str(d), "exists": exists, "image_count": img_count, "marker": marker_data}}

now = time.time()
wdir = QUEUE_ROOT / "workers" / PRIMARY
sp = wdir / "status.json"
primary_info = {{
    "alias": PRIMARY,
    "status_path": str(sp),
    "status_exists": sp.is_file(),
    "online": False,
    "state": "unknown",
    "heartbeat_utc": None,
    "heartbeat_age_s": None,
    "disk_free_gb": None,
    "gpu": "",
    "queue_len": len(list((wdir / "queue").glob("*.json"))) if (wdir / "queue").is_dir() else 0,
    "running_jobs": [p.stem for p in sorted((wdir / "running").glob("*.json"))] if (wdir / "running").is_dir() else [],
    "staged": {{}},
    "current_job": None,
    "reason": "no_status_json",
}}

if sp.is_file():
    try:
        st = json.loads(sp.read_text(encoding="utf-8"))
        hb_utc = st.get("heartbeat_utc")
        age = round(now - parse_utc(hb_utc), 1) if hb_utc else 999999.0
        hw = st.get("hw") or {{}}
        free_gb = float(hw.get("disk_free_gb", -1.0))
        state = str(st.get("state", "unknown"))
        healthy_state = state not in ("stopped", "disk_low", "offline")
        online = (age < STALE_S) and healthy_state
        disk_ok = free_gb >= MIN_FREE_GB
        reason = "online_and_healthy" if (online and disk_ok) else (
            f"state_{{state}}" if not healthy_state else (
                f"stale_heartbeat_{{int(age)}}s" if age >= STALE_S else f"disk_low_{{free_gb}}gb"
            )
        )
        primary_info.update({{
            "online": online,
            "state": state,
            "heartbeat_utc": hb_utc,
            "heartbeat_age_s": age,
            "disk_free_gb": free_gb,
            "gpu": str(hw.get("gpu", "")),
            "staged": st.get("staged") or {{}},
            "current_job": st.get("current_job"),
            "reason": reason,
        }})
    except Exception as exc:
        primary_info["reason"] = f"corrupt_status:{{type(exc).__name__}}:{{exc}}"

gpu_raw = ""
gpu_name = ""
vram_total = None
vram_used = None
vram_free = None
gpu_util = None
compute_cap = ""
try:
    r = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    gpu_raw = r.stdout.strip()
    if gpu_raw:
        parts = [p.strip() for p in gpu_raw.splitlines()[0].split(",")]
        if len(parts) >= 6:
            gpu_name = parts[0]
            vram_total = int(float(parts[1]))
            vram_used = int(float(parts[2]))
            vram_free = int(float(parts[3]))
            gpu_util = int(float(parts[4]))
            compute_cap = parts[5]
except Exception as exc:
    gpu_raw = f"nvidia_smi_err:{{exc}}"

torch_info = "not_checked"
try:
    import torch
    bf16 = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    torch_info = f"torch={{torch.__version__}} cuda={{torch.cuda.is_available()}} bf16={{bf16}}"
except Exception as exc:
    torch_info = f"torch_err:{{exc}}"

cli_disk = disk_free("/content")
drive_mounted = QUEUE_ROOT.is_dir()
nckh_mounted = NCKH_DIR.is_dir()
fb_running_dir = QUEUE_ROOT / "workers" / FALLBACK / "running"
active_fb = [p.stem for p in sorted(fb_running_dir.glob("*.json"))] if fb_running_dir.is_dir() else []

cli_info = {{
    "ready": bool(gpu_name and drive_mounted and cli_disk >= MIN_FREE_GB),
    "gpu_raw": gpu_raw,
    "gpu_name": gpu_name,
    "vram_total_mib": vram_total,
    "vram_used_mib": vram_used,
    "vram_free_mib": vram_free,
    "gpu_util_pct": gpu_util,
    "compute_cap": compute_cap,
    "disk_free_gb": cli_disk,
    "drive_mounted": drive_mounted,
    "nckh_mounted": nckh_mounted,
    "torch": torch_info,
    "staged_4x": inspect_stage("4X"),
    "staged_10x": inspect_stage("10X"),
    "active_fallback_jobs": active_fb,
}}

primary_ready = bool(
    primary_info["online"]
    and primary_info["heartbeat_age_s"] is not None
    and primary_info["heartbeat_age_s"] < STALE_S
    and primary_info["disk_free_gb"] is not None
    and primary_info["disk_free_gb"] >= MIN_FREE_GB
)

if primary_ready:
    dispatch_mode = "drive_queue"
    target_worker = PRIMARY
    decision_reason = "primary_worker_online_and_healthy"
else:
    dispatch_mode = "cli_l4_fallback"
    target_worker = FALLBACK
    decision_reason = f"primary_unavailable:{{primary_info['reason']}}"

payload = {{
    "probed_utc": utc_now(),
    "queue_root": str(QUEUE_ROOT),
    "dispatch_mode": dispatch_mode,
    "target_worker": target_worker,
    "reason": decision_reason,
    "primary_worker": primary_info,
    "cli_l4": cli_info,
}}
print("SLOT_C_PROBE_JSON:" + json.dumps(payload, ensure_ascii=False))
"""
    raw_out = exec_remote_python(
        profile=control_profile,
        session=control_session,
        python_code=probe_py,
        timeout=timeout,
        scratch_dir=safe_scratch,
        runner=runner,
    )
    result = _extract_marked_json(raw_out, "SLOT_C_PROBE_JSON:")
    result["control_profile"] = control_profile
    result["control_session"] = control_session
    return _scrub_obj(result)


def submit_slot_c_job(
    job_id: str,
    train_cmd: str = "python3 -u -m tools.vs_methods.slot_c.train_cli",
    dispatch_mode: str = "auto",
    control_profile: str = CONTROL_PROFILE,
    control_session: str = CONTROL_SESSION,
    primary_worker: str = PRIMARY_WORKER_ALIAS,
    queue_root: str = QUEUE_ROOT,
    method_dir: Union[str, Path] = SLOT_C_CODE_DIR,
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    env_vars: Optional[Dict[str, str]] = None,
    priority_prefix: str = "001",
    attempt: int = 1,
    stage_10x: bool = True,
    skip_stage: bool = False,
    allow_existing_resume: bool = True,
    dry_run: bool = False,
    timeout: int = 180,
    scratch_dir: Union[str, Path] = SLOT_C_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Pack deterministic PAX `.tar.gz`, upload to Drive `jobs/<job_id>/`, and dispatch Slot C job.

    - In `"auto"` mode, calls `probe_slot_c_target` to pick `"drive_queue"` vs `"cli_l4_fallback"`.
    - In `"drive_queue"` mode, atomically writes `workers/<primary_worker>/queue/<prefix>_<job_id>.json`.
    - In `"cli_l4_fallback"` mode, writes a real `fallback_runner.py` file and launches it via
      detached `subprocess.Popen` (`file-child`, CASE-016) on `control_session`, mirroring the exact
      `shared_runs/<job_id>/`, `running/<job_id>.json`, `logs/`, and `done/<job_id>.json` layout.
    """
    clean_job_id = _validate_job_id(job_id)
    clean_prefix = _validate_priority_prefix(priority_prefix)
    if dispatch_mode not in ("auto", "drive_queue", "cli_l4_fallback"):
        raise ValueError(f"Unsupported dispatch_mode: {dispatch_mode!r}")

    ws_root = Path(os.path.realpath(str(workspace_root)))
    safe_scratch = _ensure_safe_scratch(scratch_dir, ws_root)
    qroot = queue_root.rstrip("/")
    remote_job_dir = f"{qroot}/jobs/{clean_job_id}"
    remote_tar_path = f"{remote_job_dir}/code.tar.gz"
    remote_script_path = f"{remote_job_dir}/run.sh"
    shared_run_dir = f"{qroot}/shared_runs/{clean_job_id}"

    probe_result: Optional[Dict[str, Any]] = None
    selected_mode = dispatch_mode
    target_worker = primary_worker if dispatch_mode == "drive_queue" else FALLBACK_WORKER_ALIAS
    if dispatch_mode == "auto":
        if dry_run:
            selected_mode = "drive_queue"
            target_worker = primary_worker
        else:
            probe_result = probe_slot_c_target(
                control_profile=control_profile,
                control_session=control_session,
                primary_worker=primary_worker,
                queue_root=qroot,
                scratch_dir=safe_scratch,
                workspace_root=ws_root,
                runner=runner,
            )
            selected_mode = str(probe_result["dispatch_mode"])
            target_worker = str(probe_result["target_worker"])
    elif dispatch_mode == "drive_queue":
        target_worker = primary_worker
    else:
        target_worker = FALLBACK_WORKER_ALIAS

    job_tmp_dir = Path(tempfile.mkdtemp(prefix=f".submit_{clean_job_id}_", dir=str(safe_scratch)))
    try:
        local_tar = job_tmp_dir / "code.tar.gz"
        bundle_meta = build_slot_c_bundle(
            output_tar_gz=local_tar,
            job_id=clean_job_id,
            method_dir=method_dir,
            manifest_path=manifest_path,
            train_entrypoint=train_cmd,
            drive_output_dir=shared_run_dir,
            scratch_dir=safe_scratch,
            workspace_root=ws_root,
        )
        tar_sha256 = str(bundle_meta["sha256"])

        merged_env: Dict[str, str] = {
            "CTUP_JOB_ID": clean_job_id,
            "CTUP_RUN_DRIVE_DIR": shared_run_dir,
            "CTUP_DATA_DIR": DEFAULT_LOCAL_DATA_DIR,
            "CTUP_AUTO_RESUME": "1" if allow_existing_resume else "0",
            "SKIP_STAGE": "1" if skip_stage else "0",
        }
        for k, v in (env_vars or {}).items():
            merged_env[str(k)] = str(v)

        run_sh_content = render_slot_c_run_script(
            job_id=clean_job_id,
            train_cmd=train_cmd,
            queue_root=qroot,
            tar_remote_path=remote_tar_path,
            tar_sha256=tar_sha256,
            stage_10x=stage_10x,
            skip_stage=skip_stage,
            allow_existing_resume=allow_existing_resume,
            extra_env=env_vars,
        )
        run_sh_bytes = run_sh_content.encode("utf-8")
        run_sh_sha256 = sha256_bytes(run_sh_bytes)

        job_spec: Dict[str, Any] = {
            "job_id": clean_job_id,
            "slot": "slot_c",
            "attempt": int(attempt),
            "dispatch_mode": selected_mode,
            "target_worker": target_worker,
            "tar_gz": remote_tar_path,
            "tar_sha256": tar_sha256,
            "script_path": remote_script_path,
            "script_sha256": run_sh_sha256,
            "run_drive_dir": shared_run_dir,
            "max_wall_s": int(merged_env.get("CTUP_MAX_WALL_S", "2400")),
            "env": merged_env,
            "submitted_utc": _utc_now(),
        }

        queue_json_path = (
            f"{qroot}/workers/{target_worker}/queue/{clean_prefix}_{clean_job_id}.json"
            if selected_mode == "drive_queue"
            else None
        )

        if dry_run:
            return _scrub_obj(
                {
                    "dry_run": True,
                    "job_id": clean_job_id,
                    "dispatch_mode": selected_mode,
                    "target_worker": target_worker,
                    "control_profile": control_profile,
                    "control_session": control_session,
                    "remote_job_dir": remote_job_dir,
                    "remote_tar_path": remote_tar_path,
                    "remote_script_path": remote_script_path,
                    "shared_run_dir": shared_run_dir,
                    "queue_json_path": queue_json_path,
                    "bundle": bundle_meta,
                    "run_sh_sha256": run_sh_sha256,
                    "job_spec": job_spec,
                }
            )

        # 1. Upload deterministic bundle to MyDrive/CTU_P_Runs_202612/jobs/<job_id>/code.tar.gz via REST upload (0 WebSocket base64 stall)
        upload_meta = upload_bundle_to_colab(
            profile=control_profile,
            session=control_session,
            local_archive=local_tar,
            remote_dir=remote_job_dir,
            extract=False,
            scratch_dir=safe_scratch,
            runner=runner,
        )

        # 2. Atomically publish run.sh AND either enqueue JSON or spawn detached file-child fallback
        if selected_mode == "drive_queue":
            dispatch_py = f"""
import hashlib, json, os
from pathlib import Path

def atomic_write(p: Path, data: bytes, mode: int | None = None):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{{p.name}}.tmp.{{os.getpid()}}"
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, p)

script_p = Path({remote_script_path!r})
script_bytes = {run_sh_content!r}.encode("utf-8")
atomic_write(script_p, script_bytes, mode=0o755)
assert hashlib.sha256(script_p.read_bytes()).hexdigest() == {run_sh_sha256!r}, "run.sh SHA mismatch"

wdir = Path({qroot!r}) / "workers" / {target_worker!r}
for sub in ("queue", "running", "done", "logs", "runs", "failed_over"):
    (wdir / sub).mkdir(parents=True, exist_ok=True)
(Path({shared_run_dir!r}) / "checkpoints").mkdir(parents=True, exist_ok=True)

q_path = Path({queue_json_path!r})
q_bytes = json.dumps({job_spec!r}, indent=2, ensure_ascii=False).encode("utf-8")
atomic_write(q_path, q_bytes, mode=0o644)

print("SLOT_C_SUBMIT_JSON:" + json.dumps({{
    "dispatched": True,
    "dispatch_mode": "drive_queue",
    "script_path": str(script_p),
    "queue_json_path": str(q_path),
    "shared_run_dir": {shared_run_dir!r},
}}, ensure_ascii=False))
"""
        else:
            fallback_runner_src = _render_fallback_runner_py(
                job_spec=job_spec,
                queue_root=qroot,
                worker_alias=FALLBACK_WORKER_ALIAS,
                min_free_gb=MIN_DISK_FREE_GB,
            )
            fallback_runner_sha = sha256_bytes(fallback_runner_src.encode("utf-8"))
            remote_wrapper_path = f"/content/ctup_jobs/{clean_job_id}/fallback_runner.py"
            remote_boot_log = f"/content/ctup_jobs/{clean_job_id}/fallback_boot_att{int(attempt)}.log"
            dispatch_py = f"""
import hashlib, json, os, subprocess, sys
from pathlib import Path

def atomic_write(p: Path, data: bytes, mode: int | None = None):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{{p.name}}.tmp.{{os.getpid()}}"
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, p)

script_p = Path({remote_script_path!r})
atomic_write(script_p, {run_sh_content!r}.encode("utf-8"), mode=0o755)
assert hashlib.sha256(script_p.read_bytes()).hexdigest() == {run_sh_sha256!r}, "run.sh SHA mismatch"

wdir = Path({qroot!r}) / "workers" / {FALLBACK_WORKER_ALIAS!r}
for sub in ("queue", "running", "done", "logs", "runs", "failed_over"):
    (wdir / sub).mkdir(parents=True, exist_ok=True)
(Path({shared_run_dir!r}) / "checkpoints").mkdir(parents=True, exist_ok=True)

wrapper_p = Path({remote_wrapper_path!r})
atomic_write(wrapper_p, {fallback_runner_src!r}.encode("utf-8"), mode=0o755)
assert hashlib.sha256(wrapper_p.read_bytes()).hexdigest() == {fallback_runner_sha!r}, "wrapper SHA mismatch"

boot_log = Path({remote_boot_log!r})
boot_log.parent.mkdir(parents=True, exist_ok=True)
with boot_log.open("ab") as bf:
    proc = subprocess.Popen(
        [sys.executable, "-u", str(wrapper_p)],
        cwd=str(wrapper_p.parent),
        stdout=bf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
pid_p = wrapper_p.with_suffix(".pid")
pid_p.write_text(str(proc.pid), encoding="utf-8")

print("SLOT_C_SUBMIT_JSON:" + json.dumps({{
    "dispatched": True,
    "dispatch_mode": "cli_l4_fallback",
    "script_path": str(script_p),
    "wrapper_path": str(wrapper_p),
    "boot_log": str(boot_log),
    "pid": proc.pid,
    "shared_run_dir": {shared_run_dir!r},
}}, ensure_ascii=False))
"""

        raw_dispatch = exec_remote_python(
            profile=control_profile,
            session=control_session,
            python_code=dispatch_py,
            timeout=timeout,
            scratch_dir=safe_scratch,
            runner=runner,
        )
        dispatch_receipt = _extract_marked_json(raw_dispatch, "SLOT_C_SUBMIT_JSON:")
        return _scrub_obj(
            {
                "dry_run": False,
                "job_id": clean_job_id,
                "dispatch_mode": selected_mode,
                "target_worker": target_worker,
                "control_profile": control_profile,
                "control_session": control_session,
                "probe": probe_result,
                "bundle": bundle_meta,
                "upload": upload_meta,
                "run_sh_sha256": run_sh_sha256,
                "dispatch": dispatch_receipt,
                "job_spec": job_spec,
            }
        )
    finally:
        # #29: unconditionally clean up local scratch archive & temp files
        shutil.rmtree(job_tmp_dir, ignore_errors=True)


def _download_remote_file_atomic(
    profile: str,
    session: str,
    remote_path: str,
    local_dest: Path,
    timeout: int = 120,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> bool:
    """Download a single small remote file via `colab-profile download` using atomic replace."""
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_local = local_dest.parent / f".{local_dest.name}.dl.{os.getpid()}"
    try:
        _run_colab_profile(
            profile,
            ["download", remote_path, str(tmp_local), "--session", session],
            timeout=timeout,
            runner=runner,
        )
        if not tmp_local.is_file() or tmp_local.stat().st_size == 0:
            return False
        os.replace(tmp_local, local_dest)
        return True
    finally:
        try:
            if tmp_local.exists():
                tmp_local.unlink()
        except OSError:
            pass


def check_slot_c_job_once(
    job_id: str,
    worker_alias: Optional[str] = None,
    control_profile: str = CONTROL_PROFILE,
    control_session: str = CONTROL_SESSION,
    queue_root: str = QUEUE_ROOT,
    local_runs_dir: Union[str, Path] = SLOT_C_RUNS_DIR,
    tail_lines: int = 40,
    sync_artifacts: bool = True,
    max_panel_bytes: int = DEFAULT_MAX_PANEL_BYTES,
    stale_seconds: float = STALE_HEARTBEAT_S,
    timeout: int = 90,
    scratch_dir: Union[str, Path] = SLOT_C_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Perform ONE non-polling check of a Slot C job (#173) and sync lightweight VAL outputs.

    Reads worker heartbeat (`status.json`), latest `tail_lines` (default 40) of the job log,
    `shared_runs/<job_id>/metrics.json`, `COMPLETED.json`, and `done/<job_id>.json`.
    When `sync_artifacts=True`, downloads ONLY `metrics.json` and the latest `panel_*.png`
    (capped at `max_panel_bytes`, NEVER checkpoints) into
    `docs_nckh/research/trainer/slot_c/runs/<job_id>/`.
    """
    clean_job_id = _validate_job_id(job_id)
    if tail_lines < 0:
        raise ValueError(f"tail_lines must be >= 0, got {tail_lines}")

    ws_root = Path(os.path.realpath(str(workspace_root)))
    safe_scratch = _ensure_safe_scratch(scratch_dir, ws_root)
    safe_runs_root = contained_path(ws_root, local_runs_dir)
    local_job_dir = contained_path(ws_root, safe_runs_root / clean_job_id)

    qroot = queue_root.rstrip("/")
    worker_order: List[str] = []
    if worker_alias:
        worker_order.append(worker_alias)
    for w in KNOWN_WORKERS:
        if w not in worker_order:
            worker_order.append(w)

    check_py = f"""
import json, os, time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

QUEUE_ROOT = Path({qroot!r})
JOB_ID = {clean_job_id!r}
WORKERS = {worker_order!r}
TAIL_LINES = {int(tail_lines)!r}
STALE_S = {float(stale_seconds)!r}
SHARED_RUN = QUEUE_ROOT / "shared_runs" / JOB_ID

def parse_utc(ts):
    if not ts:
        return 0.0
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return 0.0

def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def read_json_safe(p: Path):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {{"_parse_error": f"{{type(exc).__name__}}:{{exc}}"}}

def read_tail(p: Path, n: int):
    if n <= 0 or not p.is_file():
        return []
    dq = deque(maxlen=n)
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            dq.append(line.rstrip("\\r\\n"))
    return list(dq)

now = time.time()
chosen_worker = WORKERS[0] if WORKERS else None
queue_file = None
running_data = None
done_data = None
log_file = None

# Locate active/completed worker owning this job_id (supports failover across workers #178)
for w in WORKERS:
    wdir = QUEUE_ROOT / "workers" / w
    if not wdir.is_dir():
        continue
    rf = wdir / "running" / f"{{JOB_ID}}.json"
    df = wdir / "done" / f"{{JOB_ID}}.json"
    q_matches = sorted((wdir / "queue").glob(f"*{{JOB_ID}}*.json")) if (wdir / "queue").is_dir() else []
    l_matches = sorted((wdir / "logs").glob(f"{{JOB_ID}}*.log"), key=lambda p: p.stat().st_mtime, reverse=True) if (wdir / "logs").is_dir() else []
    if rf.is_file() or df.is_file() or q_matches or l_matches:
        chosen_worker = w
        if rf.is_file():
            running_data = read_json_safe(rf)
        if df.is_file():
            done_data = read_json_safe(df)
        if q_matches:
            queue_file = str(q_matches[0])
        if l_matches:
            log_file = l_matches[0]
        if rf.is_file() or df.is_file():
            break

if done_data is None:
    shared_done = SHARED_RUN / "done_receipt.json"
    if shared_done.is_file():
        done_data = read_json_safe(shared_done)

worker_status = None
if chosen_worker:
    sp = QUEUE_ROOT / "workers" / chosen_worker / "status.json"
    st = read_json_safe(sp)
    if st is not None and "_parse_error" not in st:
        hb = st.get("heartbeat_utc")
        age = round(now - parse_utc(hb), 1) if hb else None
        hw = st.get("hw") or {{}}
        state = str(st.get("state", "unknown"))
        worker_status = {{
            "worker_alias": chosen_worker,
            "state": state,
            "heartbeat_utc": hb,
            "heartbeat_age_s": age,
            "online": bool(age is not None and age < STALE_S and state not in ("stopped", "offline")),
            "disk_free_gb": hw.get("disk_free_gb"),
            "gpu": hw.get("gpu", ""),
            "current_job": st.get("current_job"),
        }}
    else:
        worker_status = {{"worker_alias": chosen_worker, "online": False, "status_raw": st}}

running_hb_age = None
if isinstance(running_data, dict) and running_data.get("heartbeat_utc"):
    running_hb_age = round(now - parse_utc(running_data.get("heartbeat_utc")), 1)

completed_marker = read_json_safe(SHARED_RUN / "COMPLETED.json")

metrics_path = None
metrics_data = None
for cand in (SHARED_RUN / "metrics.json", SHARED_RUN / "val_metrics.json"):
    if cand.is_file():
        metrics_path = cand
        metrics_data = read_json_safe(cand)
        break

checkpoints = []
ckpt_dir = SHARED_RUN / "checkpoints"
if ckpt_dir.is_dir():
    for ck in sorted(ckpt_dir.glob("*.pth")):
        sc = read_json_safe(ck.with_name(ck.name + ".sha256.json"))
        checkpoints.append({{
            "name": ck.name,
            "path": str(ck),
            "bytes": ck.stat().st_size,
            "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ck.stat().st_mtime)),
            "verified": bool(isinstance(sc, dict) and sc.get("drive_backup_verified")),
            "sha256": sc.get("sha256") if isinstance(sc, dict) else None,
        }})

panel_candidates = []
for base in (SHARED_RUN, SHARED_RUN / "panels"):
    if base.is_dir():
        for pf in base.glob("panel_*.png"):
            if pf.is_file():
                panel_candidates.append(pf)
panel_candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
latest_panel = None
if panel_candidates:
    lp = panel_candidates[0]
    latest_panel = {{
        "name": lp.name,
        "path": str(lp),
        "bytes": lp.stat().st_size,
        "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(lp.stat().st_mtime)),
    }}

if completed_marker is not None or (isinstance(done_data, dict) and done_data.get("returncode") == 0):
    job_status = "completed"
elif isinstance(done_data, dict) and done_data.get("returncode") is not None:
    job_status = "failed"
elif running_data is not None:
    if running_hb_age is not None and running_hb_age > STALE_S:
        job_status = "running_stale"
    else:
        job_status = "running"
elif queue_file is not None:
    job_status = "queued"
else:
    job_status = "not_found"

payload = {{
    "checked_utc": utc_now(),
    "job_id": JOB_ID,
    "worker_alias": chosen_worker,
    "job_status": job_status,
    "queue_file": queue_file,
    "worker_status": worker_status,
    "running": running_data,
    "running_heartbeat_age_s": running_hb_age,
    "done": done_data,
    "completed_marker": completed_marker,
    "shared_run_dir": str(SHARED_RUN),
    "metrics_path": str(metrics_path) if metrics_path else None,
    "metrics": metrics_data,
    "checkpoints": checkpoints,
    "latest_panel": latest_panel,
    "log_path": str(log_file) if log_file else None,
    "log_tail": read_tail(log_file, TAIL_LINES) if log_file else [],
}}
print("SLOT_C_CHECK_JSON:" + json.dumps(payload, ensure_ascii=False))
"""
    raw_out = exec_remote_python(
        profile=control_profile,
        session=control_session,
        python_code=check_py,
        timeout=timeout,
        scratch_dir=safe_scratch,
        runner=runner,
    )
    report = _scrub_obj(_extract_marked_json(raw_out, "SLOT_C_CHECK_JSON:"))
    report["control_profile"] = control_profile
    report["control_session"] = control_session

    synced_files: Dict[str, Optional[str]] = {
        "metrics_json": None,
        "panel_png": None,
        "status_json": None,
    }
    sync_warnings: List[str] = []

    if sync_artifacts:
        local_job_dir.mkdir(parents=True, exist_ok=True)

        # 1. Sync lightweight metrics.json
        remote_metrics = report.get("metrics_path")
        metrics_data = report.get("metrics")
        if remote_metrics:
            local_metrics = contained_path(ws_root, local_job_dir / "metrics.json")
            try:
                ok = _download_remote_file_atomic(
                    profile=control_profile,
                    session=control_session,
                    remote_path=str(remote_metrics),
                    local_dest=local_metrics,
                    timeout=60,
                    runner=runner,
                )
                if ok:
                    synced_files["metrics_json"] = str(local_metrics)
                elif isinstance(metrics_data, dict):
                    _atomic_write_json(local_metrics, metrics_data)
                    synced_files["metrics_json"] = str(local_metrics)
            except Exception as exc:
                sync_warnings.append(f"metrics_download_fallback:{scrub_text(str(exc))}")
                if isinstance(metrics_data, dict):
                    _atomic_write_json(local_metrics, metrics_data)
                    synced_files["metrics_json"] = str(local_metrics)

        # 2. Sync latest lightweight panel_*.png (skip if already synced with same size or over cap)
        latest_panel = report.get("latest_panel")
        if isinstance(latest_panel, dict) and latest_panel.get("path") and latest_panel.get("name"):
            panel_name = Path(str(latest_panel["name"])).name
            panel_bytes = int(latest_panel.get("bytes") or 0)
            if panel_bytes > max_panel_bytes:
                sync_warnings.append(
                    f"panel_skipped_size_cap:{panel_name} ({panel_bytes} > {max_panel_bytes})"
                )
            elif panel_bytes > 0:
                local_panel = contained_path(ws_root, local_job_dir / panel_name)
                if local_panel.is_file() and local_panel.stat().st_size == panel_bytes:
                    synced_files["panel_png"] = str(local_panel)
                else:
                    try:
                        if _download_remote_file_atomic(
                            profile=control_profile,
                            session=control_session,
                            remote_path=str(latest_panel["path"]),
                            local_dest=local_panel,
                            timeout=120,
                            runner=runner,
                        ):
                            synced_files["panel_png"] = str(local_panel)
                    except Exception as exc:
                        sync_warnings.append(f"panel_download_err:{scrub_text(str(exc))}")

        status_out = contained_path(ws_root, local_job_dir / "last_check.json")
        report["synced_files"] = synced_files
        report["sync_warnings"] = sync_warnings
        _atomic_write_json(status_out, report)
        synced_files["status_json"] = str(status_out)
    else:
        report["synced_files"] = synced_files
        report["sync_warnings"] = sync_warnings

    status_val = report.get("job_status")
    if status_val == "completed":
        report["suggested_next_action"] = "inspect_final_metrics_and_cancel_schedule"
    elif status_val == "failed":
        retryable = bool((report.get("done") or {}).get("retryable"))
        report["suggested_next_action"] = "trigger_failover_or_resume" if retryable else "inspect_failure_log"
    elif status_val == "running_stale":
        report["suggested_next_action"] = "trigger_failover_supervisor"
    elif status_val in ("running", "queued"):
        report["suggested_next_action"] = "wait_for_next_schedule_tick"
    else:
        report["suggested_next_action"] = "verify_job_id_or_submit"

    return _scrub_obj(report)


def _parse_env_pairs(pairs: Optional[Sequence[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in pairs or ():
        if "=" not in item:
            raise ValueError(f"Expected --env KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Slot C (L4 23GB) Colab job packager, Drive-queue/CLI-L4 dispatcher & "
            "one-shot non-polling monitor (#168, #173, #178, #29)."
        )
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser(
        "probe",
        help="Probe ultra_c worker status.json & CLI L4 fallback VRAM/staging.",
    )
    p_probe.add_argument("--control-profile", default=CONTROL_PROFILE)
    p_probe.add_argument("--control-session", default=CONTROL_SESSION)
    p_probe.add_argument("--primary-worker", default=PRIMARY_WORKER_ALIAS)
    p_probe.add_argument("--queue-root", default=QUEUE_ROOT)
    p_probe.add_argument("--stale-seconds", type=float, default=STALE_HEARTBEAT_S)
    p_probe.add_argument("--min-free-gb", type=float, default=MIN_DISK_FREE_GB)
    p_probe.add_argument("--timeout", type=int, default=60)

    p_pack = sub.add_parser(
        "pack",
        help="Build deterministic PAX .tar.gz bundle locally (inside workspace) without uploading.",
    )
    p_pack.add_argument("--output", required=True, type=Path)
    p_pack.add_argument("--job-id", default="slot_c_bundle")
    p_pack.add_argument("--method-dir", type=Path, default=SLOT_C_CODE_DIR)
    p_pack.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_pack.add_argument("--train-cmd", default="python3 -u -m tools.vs_methods.slot_c.train_cli")

    p_submit = sub.add_parser(
        "submit",
        help="Pack, upload to Drive jobs/<job_id>/, and dispatch via drive_queue or cli_l4_fallback.",
    )
    p_submit.add_argument("--job-id", required=True)
    p_submit.add_argument("--train-cmd", default="python3 -u -m tools.vs_methods.slot_c.train_cli")
    p_submit.add_argument(
        "--dispatch-mode",
        choices=("auto", "drive_queue", "cli_l4_fallback"),
        default="auto",
    )
    p_submit.add_argument("--control-profile", default=CONTROL_PROFILE)
    p_submit.add_argument("--control-session", default=CONTROL_SESSION)
    p_submit.add_argument("--primary-worker", default=PRIMARY_WORKER_ALIAS)
    p_submit.add_argument("--queue-root", default=QUEUE_ROOT)
    p_submit.add_argument("--method-dir", type=Path, default=SLOT_C_CODE_DIR)
    p_submit.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_submit.add_argument("--env", action="append", default=[], help="Extra env KEY=VALUE (repeatable)")
    p_submit.add_argument("--priority-prefix", default="001")
    p_submit.add_argument("--attempt", type=int, default=1)
    p_submit.add_argument("--no-stage-10x", action="store_true")
    p_submit.add_argument("--skip-stage", action="store_true")
    p_submit.add_argument("--no-resume", action="store_true")
    p_submit.add_argument("--dry-run", action="store_true")
    p_submit.add_argument("--timeout", type=int, default=180)

    p_check = sub.add_parser(
        "check",
        help="One-shot non-polling check (#173): read heartbeat/log/metrics/done & sync panel.",
    )
    p_check.add_argument("--job-id", required=True)
    p_check.add_argument("--worker", default=None, help="Override worker alias (default: auto-detect)")
    p_check.add_argument("--control-profile", default=CONTROL_PROFILE)
    p_check.add_argument("--control-session", default=CONTROL_SESSION)
    p_check.add_argument("--queue-root", default=QUEUE_ROOT)
    p_check.add_argument("--local-runs-dir", type=Path, default=SLOT_C_RUNS_DIR)
    p_check.add_argument("--tail-lines", type=int, default=40)
    p_check.add_argument("--no-sync", action="store_true")
    p_check.add_argument("--max-panel-bytes", type=int, default=DEFAULT_MAX_PANEL_BYTES)
    p_check.add_argument("--stale-seconds", type=float, default=STALE_HEARTBEAT_S)
    p_check.add_argument("--timeout", type=int, default=90)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.cmd == "probe":
        res = probe_slot_c_target(
            control_profile=args.control_profile,
            control_session=args.control_session,
            primary_worker=args.primary_worker,
            queue_root=args.queue_root,
            stale_seconds=args.stale_seconds,
            min_free_gb=args.min_free_gb,
            timeout=args.timeout,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "pack":
        meta = build_slot_c_bundle(
            output_tar_gz=args.output,
            job_id=args.job_id,
            method_dir=args.method_dir,
            manifest_path=args.manifest,
            train_entrypoint=args.train_cmd,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "submit":
        res = submit_slot_c_job(
            job_id=args.job_id,
            train_cmd=args.train_cmd,
            dispatch_mode=args.dispatch_mode,
            control_profile=args.control_profile,
            control_session=args.control_session,
            primary_worker=args.primary_worker,
            queue_root=args.queue_root,
            method_dir=args.method_dir,
            manifest_path=args.manifest,
            env_vars=_parse_env_pairs(args.env),
            priority_prefix=args.priority_prefix,
            attempt=args.attempt,
            stage_10x=not args.no_stage_10x,
            skip_stage=args.skip_stage,
            allow_existing_resume=not args.no_resume,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "check":
        res = check_slot_c_job_once(
            job_id=args.job_id,
            worker_alias=args.worker,
            control_profile=args.control_profile,
            control_session=args.control_session,
            queue_root=args.queue_root,
            local_runs_dir=args.local_runs_dir,
            tail_lines=args.tail_lines,
            sync_artifacts=not args.no_sync,
            max_panel_bytes=args.max_panel_bytes,
            stale_seconds=args.stale_seconds,
            timeout=args.timeout,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
