"""Slot B (`@trainer-2`) Deterministic Colab Bundle Packager & One-Shot Queue/Failover Runner.

Strictly enforces CTU_P engineering rules (`#29`, `#168`, `#173`, `#178`, `#182`, `#184`, `#195`)
and `HANDBOOK.md` invariants (`CASE-005`, `CASE-006`, `CASE-011`, `CASE-016`, `CASE-019`,
`CASE-020`, `CASE-022`, `CASE-024`, `CASE-030`, `CASE-032`, `CASE-034`):
- ZERO bytes written to `/tmp`, `~/`, or `~/.cache` on the local host: all temporary chunks and
  `colab-profile exec --file` scripts reside inside `docs_nckh/research/trainer/slot_b/.scratch/`
  and are cleaned up in `finally`.
- ZERO busy-polling or `sleep` loops (`#173`): every probe, submit, and inspect operation executes
  in a single atomic one-shot pass over the CLI control-plane session
  (`ultra_a` / `ctup-gpu-ultra_a-l4-20261216-024827`).
- ZERO cross-slot interference: refuses to submit or mutate non-Slot-B jobs and never stops shared
  Colab runtimes.
- Seamless cross-account checkpoint continuity (`#178`, `#182`): regardless of whether the job is
  dispatched to `ultra_b` (primary A100-40GB), `ultra_a` (failover A100-80GB queue), or
  `cli_l4_direct` (failover file-child background process on CLI L4), atomic checkpoints are
  persisted under `/content/drive/MyDrive/CTU_P_Runs_202612/shared_runs/<job_id>/` and resumed
  automatically via `CTUP_RESUME_CKPT`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

SLOT_B_DIR = Path(__file__).resolve().parent
STUDIO_ROOT = SLOT_B_DIR.parents[2]
WORKSPACE_ROOT = STUDIO_ROOT.parent

VS_BENCH_DIR = STUDIO_ROOT / "tools" / "vs_bench"
VS_METHODS_DIR = STUDIO_ROOT / "tools" / "vs_methods"
SYNTH_PAIR_PIPELINE_DIR = WORKSPACE_ROOT / "docs_nckh" / "research" / "synth-pair" / "pipeline"
COLAB_OPS_SCRIPTS_DIR = WORKSPACE_ROOT / "docs_nckh" / "research" / "colab-ops" / "scripts"
DEFAULT_MANIFEST_PATH = (
    WORKSPACE_ROOT / "docs_nckh" / "research" / "data-miner" / "ctup_cohort_manifest.json"
)

DEFAULT_SLOT_B_TRAINER_DIR = WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_b"
DEFAULT_SLOT_B_SCRATCH_DIR = DEFAULT_SLOT_B_TRAINER_DIR / ".scratch"
DEFAULT_SLOT_B_RUNS_DIR = DEFAULT_SLOT_B_TRAINER_DIR / "runs"

DEFAULT_CONTROL_PROFILE = "ultra_a"
DEFAULT_CONTROL_SESSION = "ctup-gpu-ultra_a-l4-20261216-024827"
DEFAULT_DRIVE_QUEUE_ROOT = "/content/drive/MyDrive/CTU_P_Runs_202612"
DEFAULT_LOCAL_DATA_DIR = "/content/local_clinical_data"

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB (CASE-011)
KNOWN_WORKERS: Tuple[str, ...] = ("ultra_b", "ultra_a", "ultra_c")
SYNTH_PAIR_REQUIRED_FILES: Tuple[str, ...] = (
    "physics_simulator.py",
    "hybrid_degrad_net.py",
    "sim2real_trainer_spec.py",
)

DEFAULT_EXCLUDES = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        ".env",
        "storage_state.json",
        ".colab_scratch",
        ".scratch",
    }
)

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,127}$")
_OTHER_SLOT_PREFIX_RE = re.compile(r"^(?:slot[_\-]?[ac]|t[ac][_\-])", re.IGNORECASE)
_LIGHTWEIGHT_TEXT_EXTS = frozenset({".json", ".jsonl", ".md", ".txt", ".csv", ".log"})
_LIGHTWEIGHT_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg"})
_FORBIDDEN_HEAVY_EXTS = frozenset(
    {".pth", ".pt", ".ckpt", ".safetensors", ".bin", ".onnx", ".zip", ".tar", ".gz", ".tif", ".tiff"}
)

_PROBE_JSON_BEGIN = "SLOT_B_PROBE_JSON_BEGIN"
_PROBE_JSON_END = "SLOT_B_PROBE_JSON_END"
_SUBMIT_JSON_BEGIN = "SLOT_B_SUBMIT_JSON_BEGIN"
_SUBMIT_JSON_END = "SLOT_B_SUBMIT_JSON_END"
_INSPECT_JSON_BEGIN = "SLOT_B_INSPECT_JSON_BEGIN"
_INSPECT_JSON_END = "SLOT_B_INSPECT_JSON_END"


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 `Z` format."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def contained_path(root: Union[str, Path], candidate: Union[str, Path]) -> Path:
    """Resolve `candidate` and enforce strict containment inside `root` (AGENTS.md §4.1)."""
    root_real = os.path.realpath(str(root))
    cand_real = os.path.realpath(str(candidate))
    try:
        inside = os.path.commonpath([root_real, cand_real]) == root_real
    except ValueError:
        inside = False
    if not inside:
        raise ValueError(f"Path escapes allowed root ({root}): {candidate}")
    return Path(cand_real)


def validate_slot_b_job_id(job_id: str) -> str:
    """Validate `job_id` syntax and forbid cross-slot collision with Slot A / Slot C."""
    cleaned = str(job_id).strip()
    if not _JOB_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid job_id (must match [A-Za-z0-9._-], no '..'): {job_id!r}")
    if _OTHER_SLOT_PREFIX_RE.match(cleaned):
        raise ValueError(
            f"Slot B runner refuses to touch job belonging to another slot: {cleaned!r}"
        )
    return cleaned


def scrub_secrets(text: str) -> str:
    """Redact URL query strings, OAuth access/refresh tokens, and Bearer secrets (CASE-006)."""
    if not text:
        return ""
    out = re.sub(r"(https?://[^\s?\"'<>]+)\?[^\s\"'<>]+", r"\1?[redacted]", text)
    out = re.sub(r"(ya29\.[A-Za-z0-9\-_\.]+)", "[redacted_oauth_token]", out)
    out = re.sub(r"(1//[0-9A-Za-z\-_]{20,})", "[redacted_refresh_token]", out)
    out = re.sub(r"(?i)(Authorization:\s*Bearer\s+)[^\s\"']+", r"\1[redacted_bearer]", out)
    out = re.sub(
        r'(?i)("(?:access_token|refresh_token|id_token)"\s*:\s*)"[^"]+"',
        r'\1"[redacted]"',
        out,
    )
    out = re.sub(
        r"(?i)((?:access_token|refresh_token|token|authuser)=)[^&\s\"']+",
        r"\1[redacted]",
        out,
    )
    return out


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA256 digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, Path]) -> str:
    """Return streaming hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _extract_marked_json(raw_output: str, begin_marker: str, end_marker: str) -> Dict[str, Any]:
    """Parse JSON payload framed between `begin_marker` and `end_marker` from CLI stdout."""
    i_start = raw_output.find(begin_marker)
    i_end = raw_output.find(end_marker)
    if i_start == -1 or i_end == -1 or i_end <= i_start:
        raise RuntimeError(
            f"Missing {begin_marker}..{end_marker} in remote output:\n"
            f"{scrub_secrets(raw_output)[-1200:]}"
        )
    payload_str = raw_output[i_start + len(begin_marker) : i_end].strip()
    return json.loads(payload_str)


def _collect_safe_dir_entries(
    source_dir: Path,
    arc_prefix: str,
    workspace_root: Path,
    excludes: Iterable[str] = DEFAULT_EXCLUDES,
) -> List[Tuple[Path, str, bool]]:
    """Collect regular files & materialize internal symlinks deterministically (CASE-005/019)."""
    exclude_set = set(excludes)
    ws_real = Path(os.path.realpath(str(workspace_root)))
    src_real = Path(os.path.realpath(str(source_dir)))
    try:
        src_real.relative_to(ws_real)
    except ValueError as exc:
        raise ValueError(f"Source directory escapes workspace root: {source_dir}") from exc

    collected: List[Tuple[Path, str, bool]] = []
    prefix_clean = arc_prefix.strip("/")

    for root, dirs, files in os.walk(source_dir, followlinks=False):
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in exclude_set
            and not d.startswith(".vs_wsi_mmap_")
            and not d.startswith(".scratch")
        )
        for fname in sorted(files):
            if fname in exclude_set or fname.endswith((".pyc", ".pyo", ".tar.gz")):
                continue
            if ".tmp." in fname or fname.startswith(".colab_exec_"):
                continue
            low = fname.lower()
            if any(bad in low for bad in ("token.json", "storage_state", ".env")):
                continue
            fpath = Path(root) / fname
            rel = fpath.relative_to(source_dir).as_posix()
            arcname = f"{prefix_clean}/{rel}" if prefix_clean else rel
            was_symlink = fpath.is_symlink()
            resolved = Path(os.path.realpath(str(fpath)))
            try:
                resolved.relative_to(ws_real)
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe symlink escaping workspace root (CASE-005): {rel} -> {resolved}"
                ) from exc
            if not resolved.is_file():
                continue
            collected.append((resolved, arcname, was_symlink))
    return collected


def render_slot_b_job_script(
    job_id: str = "slot_b_job",
    train_entrypoint: Optional[str] = None,
    train_args: Sequence[str] = (),
    queue_root: str = DEFAULT_DRIVE_QUEUE_ROOT,
    local_data_dir: str = DEFAULT_LOCAL_DATA_DIR,
) -> str:
    """Render `run_slot_b_job.sh` enforcing isolated venv/probe (CASE-022/024) & atomic trap."""
    safe_job_id = validate_slot_b_job_id(job_id)
    shared_run_default = f"{queue_root.rstrip('/')}/shared_runs/{safe_job_id}"
    quoted_extra_args = " ".join(shlex.quote(str(a)) for a in train_args)
    if train_entrypoint is not None:
        launch_line = train_entrypoint
    elif quoted_extra_args:
        launch_line = (
            f'"${{PY_BIN}}" -u -m tools.vs_methods.slot_b.train '
            f'{quoted_extra_args} ${{CTUP_TRAIN_ARGS:-}}'
        )
    else:
        launch_line = '"${PY_BIN}" -u -m tools.vs_methods.slot_b.train ${CTUP_TRAIN_ARGS:-}'

    return f"""#!/usr/bin/env bash
# Auto-generated by tools.vs_methods.slot_b.colab_runner for job: {safe_job_id}
# Enforces CASE-016, CASE-020, CASE-022, CASE-023, CASE-024, CASE-032, CASE-034 & #178.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
CODE_ROOT="${{CTUP_CODE_ROOT:-${{SCRIPT_DIR}}}}"
JOB_ROOT="${{CTUP_JOB_DIR:-$(dirname "${{CODE_ROOT}}")}}"
export CTUP_SLOT="slot_b"
export CTUP_JOB_ID="${{CTUP_JOB_ID:-{safe_job_id}}}"
QUEUE_ROOT="${{CTUP_QUEUE_ROOT:-{queue_root.rstrip('/')}}}"

export CTUP_DATA_DIR="${{CTUP_DATA_DIR:-{local_data_dir}}}"
export CTUP_LOCAL_DATA_DIR="${{CTUP_DATA_DIR}}"

# Force account-independent shared_runs/<job_id> even on legacy worker wrappers (#178/#195)
DEFAULT_SHARED_RUN_DIR="${{QUEUE_ROOT}}/shared_runs/${{CTUP_JOB_ID}}"
if [[ -z "${{CTUP_RUN_DRIVE_DIR:-}}" ]] || [[ "${{CTUP_RUN_DRIVE_DIR}}" == *"/workers/"*"/runs/"* ]]; then
  export CTUP_RUN_DRIVE_DIR="${{CTUP_SHARED_RUN_DIR:-${{DEFAULT_SHARED_RUN_DIR}}}}"
fi
export CTUP_DRIVE_OUT_DIR="${{CTUP_RUN_DRIVE_DIR}}"
STATUS_JSON="${{JOB_ROOT}}/exit_status.json"

write_exit_status() {{
  local rc=$?
  python3 - "$rc" "${{STATUS_JSON}}" "${{CTUP_RUN_DRIVE_DIR}}" "${{CTUP_JOB_ID}}" "${{JOB_ROOT}}" <<'PY' || true
import json, os, pathlib, shutil, sys, time
rc = int(sys.argv[1])
local_out = pathlib.Path(sys.argv[2])
drive_dir = pathlib.Path(sys.argv[3])
job_id = sys.argv[4]
job_root = pathlib.Path(sys.argv[5])
payload = {{
    "marker": "RUN_FINISHED",
    "slot": "slot_b",
    "job_id": job_id,
    "worker_alias": os.environ.get("CTUP_WORKER_ALIAS", "cli_l4_direct"),
    "exit_code": rc,
    "amp_dtype": os.environ.get("VS_BENCH_AMP_DTYPE", "unknown"),
    "run_drive_dir": str(drive_dir),
    "resume_ckpt": os.environ.get("CTUP_RESUME_CKPT", ""),
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}}
local_out.parent.mkdir(parents=True, exist_ok=True)
local_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
try:
    drive_dir.mkdir(parents=True, exist_ok=True)
    dst = drive_dir / "exit_status.json"
    tmp = drive_dir / f".exit_status.json.tmp.{{os.getpid()}}"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    cli_log = job_root / "job_cli_l4.log"
    if cli_log.is_file():
        tmp_log = drive_dir / f".job_cli_l4.log.tmp.{{os.getpid()}}"
        shutil.copy2(cli_log, tmp_log)
        os.replace(tmp_log, drive_dir / "job_cli_l4.log")
    cli_running = drive_dir / "cli_l4_running.json"
    if cli_running.is_file():
        cli_running.unlink()
except OSError:
    pass
PY
}}
trap write_exit_status EXIT

mkdir -p "${{JOB_ROOT}}" "${{CTUP_RUN_DRIVE_DIR}}"

# 1. Isolated venv creation/validation without --system-site-packages (CASE-022: blocks stock torchao)
VENV_DIR="${{CTUP_VENV_DIR:-/content/ctup_slot_b_venv}}"
if [[ "${{CTUP_ISOLATE_VENV:-1}}" == "1" ]]; then
  if [[ ! -x "${{VENV_DIR}}/bin/python" ]]; then
    python3 -m venv "${{VENV_DIR}}" 2>/dev/null || python3 -m venv --without-pip "${{VENV_DIR}}"
  fi
  if [[ -f "${{VENV_DIR}}/pyvenv.cfg" ]] && grep -qi "include-system-site-packages[[:space:]]*=[[:space:]]*true" "${{VENV_DIR}}/pyvenv.cfg"; then
    echo "[slot_b] ERROR: venv at ${{VENV_DIR}} violates CASE-022 (system-site-packages=true)" >&2
    exit 1
  fi
  # Selective CUDA/scientific package bridge excluding broken optional quantizers (torchao: CASE-022)
  python3 - "${{VENV_DIR}}/bin/python" <<'PY'
import os, pathlib, subprocess, sys
v_py = sys.argv[1]
v_sp = pathlib.Path(
    subprocess.check_output([v_py, "-c", "import site; print(site.getsitepackages()[0])"], text=True).strip()
)
v_sp.mkdir(parents=True, exist_ok=True)
deny = ("torchao", "torchtune", "bitsandbytes")
for p_str in sys.path:
    sp = pathlib.Path(p_str)
    if not sp.is_dir() or ("site-packages" not in sp.name and "dist-packages" not in sp.name):
        continue
    for item in sp.iterdir():
        low = item.name.lower()
        if any(low == d or low.startswith((d + "-", d + ".", d + "_")) for d in deny):
            continue
        if item.name in ("__pycache__", "easy-install.pth", "distutils-precedence.pth") or item.suffix == ".pth":
            continue
        dst = v_sp / item.name
        if not dst.exists() and not dst.is_symlink():
            try:
                os.symlink(item, dst)
            except OSError:
                pass
PY
  if [[ -n "${{CTUP_PIP_PACKAGES:-}}" ]] && [[ -x "${{VENV_DIR}}/bin/pip" ]]; then
    "${{VENV_DIR}}/bin/pip" install ${{CTUP_PIP_PACKAGES}} -q
  fi
  PY_BIN="${{VENV_DIR}}/bin/python"
else
  PY_BIN="$(command -v python3)"
fi

# 2. Required package verification + 1-step CUDA/bf16 finite-gradient Framework Probe (CASE-022/024/034)
PROBE_OUT=$("${{PY_BIN}}" - "${{JOB_ROOT}}/framework_probe.json" <<'PY'
import json, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
import numpy as np
import cv2
import PIL
import tifffile
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
selected_dtype = "fp32"
grad_finite = False

# 1-step forward + FP32 loss + backward probe (CASE-024 / CASE-034 / CASE-035)
torch.manual_seed(0)
probe_layer = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1).to(device)
x = torch.randn(2, 3, 16, 16, device=device)
target = torch.zeros_like(x)

for cand in (["bf16", "fp32"] if bf16_ok else ["fp32"]):
    probe_layer.zero_grad(set_to_none=True)
    if cand == "bf16" and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = probe_layer(x)
        with torch.amp.autocast("cuda", enabled=False):
            loss = (y.float() - target.float()).pow(2).mean()
    else:
        y = probe_layer(x.float())
        loss = (y.float() - target.float()).pow(2).mean()
    loss.backward()
    grads_ok = bool(
        torch.isfinite(loss).item()
        and all(p.grad is not None and bool(torch.isfinite(p.grad).all().item()) for p in probe_layer.parameters())
    )
    if grads_ok:
        selected_dtype = cand
        grad_finite = True
        break

if not grad_finite:
    raise RuntimeError("Framework probe failed: non-finite gradients even in FP32 (CASE-024)")

report = {{
    "python": sys.executable,
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "bf16_supported": bf16_ok,
    "selected_amp_dtype": selected_dtype,
    "probe_grad_finite": grad_finite,
}}
out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
print(selected_dtype)
PY
)
export VS_BENCH_AMP_DTYPE="$(echo "${{PROBE_OUT}}" | tail -n 1 | tr -d '[:space:]')"
export CTUP_AMP_DTYPE="${{CTUP_AMP_DTYPE:-${{VS_BENCH_AMP_DTYPE}}}}"

# 3. Auto-discover verified atomic resume checkpoint (last -> prev fallback, CASE-020/032)
if [[ -z "${{CTUP_RESUME_CKPT:-}}" ]] || [[ ! -f "${{CTUP_RESUME_CKPT}}" ]]; then
  FOUND_CKPT=$("${{PY_BIN}}" - "${{CTUP_RUN_DRIVE_DIR}}" <<'PY'
import json, pathlib, sys
run_dir = pathlib.Path(sys.argv[1])
candidates = [
    run_dir / "checkpoints" / "last_checkpoint.pth",
    run_dir / "checkpoints" / "prev_checkpoint.pth",
    run_dir / "last_checkpoint.pth",
    run_dir / "prev_checkpoint.pth",
]
for cand in candidates:
    if not cand.is_file() or cand.stat().st_size <= 0:
        continue
    sidecar = cand.with_name(cand.name + ".sha256.json")
    if sidecar.is_file():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            if meta.get("drive_backup_verified") and int(meta.get("bytes", -1)) == cand.stat().st_size:
                print(str(cand))
                raise SystemExit(0)
        except Exception:
            continue
    else:
        print(str(cand))
        raise SystemExit(0)
PY
  )
  if [[ -n "${{FOUND_CKPT}}" ]]; then
    export CTUP_RESUME_CKPT="${{FOUND_CKPT}}"
  else
    unset CTUP_RESUME_CKPT || true
  fi
fi

# 4. Materialize workspace-relative synth-pair & manifest layout for WORKSPACE_ROOT consumers
mkdir -p "${{JOB_ROOT}}/docs_nckh/research/synth-pair" "${{JOB_ROOT}}/docs_nckh/research/data-miner"
if [[ -d "${{CODE_ROOT}}/synth_pair_pipeline" ]] && [[ ! -d "${{JOB_ROOT}}/docs_nckh/research/synth-pair/pipeline" ]]; then
  cp -rf "${{CODE_ROOT}}/synth_pair_pipeline" "${{JOB_ROOT}}/docs_nckh/research/synth-pair/pipeline"
fi
if [[ -f "${{CODE_ROOT}}/manifests/ctup_cohort_manifest.json" ]] && [[ ! -f "${{JOB_ROOT}}/docs_nckh/research/data-miner/ctup_cohort_manifest.json" ]]; then
  cp -f "${{CODE_ROOT}}/manifests/ctup_cohort_manifest.json" "${{JOB_ROOT}}/docs_nckh/research/data-miner/ctup_cohort_manifest.json"
fi

export PYTHONPATH="${{CODE_ROOT}}:${{CODE_ROOT}}/synth_pair_pipeline:${{PYTHONPATH:-}}"
export CTUP_MANIFEST_PATH="${{CTUP_MANIFEST_PATH:-${{CODE_ROOT}}/manifests/ctup_cohort_manifest.json}}"
export CTUP_SYNTH_PAIR_DIR="${{CODE_ROOT}}/synth_pair_pipeline"
export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-4}}"
export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-2}}"
export MKL_NUM_THREADS="${{MKL_NUM_THREADS:-2}}"
export OPENCV_FOR_THREADS_NUM="${{OPENCV_FOR_THREADS_NUM:-1}}"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="${{PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"

cd "${{CODE_ROOT}}"
echo "[slot_b] job=${{CTUP_JOB_ID}} python=${{PY_BIN}} amp=${{CTUP_AMP_DTYPE}} data=${{CTUP_DATA_DIR}} out=${{CTUP_RUN_DRIVE_DIR}} resume=${{CTUP_RESUME_CKPT:-none}} hard_timeout=${{CTUP_HARD_TIMEOUT_SEC:-0}}"
if [[ -n "${{CTUP_HARD_TIMEOUT_SEC:-}}" ]] && [[ "${{CTUP_HARD_TIMEOUT_SEC}}" =~ ^[0-9]+$ ]] && (( CTUP_HARD_TIMEOUT_SEC > 0 )); then
  timeout --signal=TERM --kill-after=30 "${{CTUP_HARD_TIMEOUT_SEC}}" {launch_line}
else
  {launch_line}
fi
"""


def build_slot_b_job_bundle(
    output_tar_gz: Union[str, Path],
    job_id: str = "slot_b_job",
    train_entrypoint: Optional[str] = None,
    train_args: Sequence[str] = (),
    slot_b_dir: Union[str, Path] = SLOT_B_DIR,
    vs_bench_dir: Union[str, Path] = VS_BENCH_DIR,
    synth_pair_dir: Union[str, Path] = SYNTH_PAIR_PIPELINE_DIR,
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    colab_ops_dir: Union[str, Path] = COLAB_OPS_SCRIPTS_DIR,
    queue_root: str = DEFAULT_DRIVE_QUEUE_ROOT,
    local_data_dir: str = DEFAULT_LOCAL_DATA_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    scratch_dir: Union[str, Path] = DEFAULT_SLOT_B_SCRATCH_DIR,
) -> Dict[str, Any]:
    """Build deterministic PAX `.tar.gz` bundle for Slot B (`mtime=0`, `uid=0`, `gid=0`, 0 `/tmp`).

    Includes:
    - `tools/__init__.py`, `tools/vs_methods/__init__.py`
    - `tools/vs_bench/*`
    - `tools/vs_methods/slot_b/*` + thin alias `tools/slot_b/*`
    - `synth_pair_pipeline/*` (`physics_simulator.py`, `hybrid_degrad_net.py`, `sim2real_trainer_spec.py`)
    - `manifests/ctup_cohort_manifest.json` & `colab_ops/atomic_checkpoint.py`
    - `run_slot_b_job.sh`
    """
    safe_job_id = validate_slot_b_job_id(job_id)
    ws_root = Path(os.path.realpath(str(workspace_root)))
    out_p = contained_path(ws_root, output_tar_gz)
    safe_scratch = contained_path(ws_root, scratch_dir)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    safe_scratch.mkdir(parents=True, exist_ok=True)

    sb_dir = contained_path(ws_root, slot_b_dir)
    vb_dir = contained_path(ws_root, vs_bench_dir)
    sp_dir = contained_path(ws_root, synth_pair_dir)
    co_dir = contained_path(ws_root, colab_ops_dir)
    mf_file = contained_path(ws_root, manifest_path)

    for label, d_path in (
        ("slot_b_dir", sb_dir),
        ("vs_bench_dir", vb_dir),
        ("synth_pair_dir", sp_dir),
    ):
        if not d_path.is_dir():
            raise FileNotFoundError(f"Missing required directory {label}: {d_path}")
    if not mf_file.is_file():
        raise FileNotFoundError(f"Missing required cohort manifest: {mf_file}")

    for req_sp in SYNTH_PAIR_REQUIRED_FILES:
        if not (sp_dir / req_sp).exists():
            raise FileNotFoundError(f"Missing required synth-pair module {req_sp} in {sp_dir}")

    atomic_ckpt_file = co_dir / "atomic_checkpoint.py"
    if not atomic_ckpt_file.is_file():
        raise FileNotFoundError(f"Missing required colab_ops script: {atomic_ckpt_file}")

    entries: List[Tuple[Path, str, bool]] = []
    entries.extend(_collect_safe_dir_entries(vb_dir, "tools/vs_bench", ws_root))
    entries.extend(_collect_safe_dir_entries(sb_dir, "tools/vs_methods/slot_b", ws_root))
    p1_dir_cand = sb_dir.parent / "pivot_p1"
    if p1_dir_cand.is_dir():
        p1_dir = contained_path(ws_root, p1_dir_cand)
        entries.extend(_collect_safe_dir_entries(p1_dir, "tools/vs_methods/pivot_p1", ws_root))
    entries.extend(_collect_safe_dir_entries(sp_dir, "synth_pair_pipeline", ws_root))

    manifest_sha = sha256_file(mf_file)
    entries.append((mf_file, "manifests/ctup_cohort_manifest.json", Path(manifest_path).is_symlink()))
    entries.append(
        (
            contained_path(ws_root, atomic_ckpt_file),
            "colab_ops/atomic_checkpoint.py",
            atomic_ckpt_file.is_symlink(),
        )
    )

    tools_init_disk = STUDIO_ROOT / "tools" / "__init__.py"
    vs_methods_init_disk = VS_METHODS_DIR / "__init__.py"
    tools_init_bytes = (
        contained_path(ws_root, tools_init_disk).read_bytes()
        if tools_init_disk.exists() and str(tools_init_disk.resolve()).startswith(str(ws_root))
        else b'"""CTU_P tools namespace."""\n'
    )
    vs_methods_init_bytes = (
        contained_path(ws_root, vs_methods_init_disk).read_bytes()
        if vs_methods_init_disk.exists()
        and str(vs_methods_init_disk.resolve()).startswith(str(ws_root))
        else b'"""CTU_P orthogonal virtual staining training methods (`slot_a`, `slot_b`, `slot_c`)."""\n'
    )

    slot_b_alias_init = (
        b'"""Thin compatibility alias forwarding `tools.slot_b` -> `tools.vs_methods.slot_b`."""\n'
        b"from tools.vs_methods.slot_b import __all__, __getattr__  # noqa: F401\n"
    )
    slot_b_alias_train = (
        b'"""Thin CLI alias forwarding `python3 -m tools.slot_b.train` -> `tools.vs_methods.slot_b.train`."""\n'
        b"from tools.vs_methods.slot_b.train import main\n\n"
        b'if __name__ == "__main__":\n'
        b"    raise SystemExit(main())\n"
    )

    runner_sh = render_slot_b_job_script(
        job_id=safe_job_id,
        train_entrypoint=train_entrypoint,
        train_args=train_args,
        queue_root=queue_root,
        local_data_dir=local_data_dir,
    ).encode("utf-8")

    synthetic_files: List[Tuple[str, bytes, int]] = [
        ("tools/__init__.py", tools_init_bytes, 0o644),
        ("tools/vs_methods/__init__.py", vs_methods_init_bytes, 0o644),
        ("tools/slot_b/__init__.py", slot_b_alias_init, 0o644),
        ("tools/slot_b/train.py", slot_b_alias_train, 0o644),
        ("colab_ops/__init__.py", b'"""Colab operations atomic helpers."""\n', 0o644),
        ("run_slot_b_job.sh", runner_sh, 0o755),
    ]
    if not any(arc == "synth_pair_pipeline/__init__.py" for _, arc, _ in entries):
        synthetic_files.append(
            ("synth_pair_pipeline/__init__.py", b'"""Synth-pair pipeline package."""\n', 0o644)
        )

    entries.sort(key=lambda item: item[1])
    materialized_symlinks = sorted({arc for _, arc, was_sym in entries if was_sym})

    dedup_map: Dict[str, Tuple[bytes, int]] = {}
    for disk_p, arc, _ in entries:
        mode = 0o755 if os.access(disk_p, os.X_OK) else 0o644
        dedup_map[arc] = (disk_p.read_bytes(), mode)
    for arc, raw_b, mode in synthetic_files:
        dedup_map[arc] = (raw_b, mode)

    shared_run_dir = f"{queue_root.rstrip('/')}/shared_runs/{safe_job_id}"
    bundle_manifest = {
        "slot": "slot_b",
        "job_id": safe_job_id,
        "manifest_sha256": manifest_sha,
        "shared_run_dir": shared_run_dir,
        "files": sorted([*dedup_map.keys(), "bundle_manifest.json"]),
    }
    dedup_map["bundle_manifest.json"] = (
        json.dumps(bundle_manifest, indent=2, sort_keys=True).encode("utf-8"),
        0o644,
    )

    tmp_tar = safe_scratch / f".{out_p.name}.tmp.{os.getpid()}"
    try:
        with tmp_tar.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
                with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.PAX_FORMAT) as tf:
                    for arc in sorted(dedup_map.keys()):
                        data, mode = dedup_map[arc]
                        info = tarfile.TarInfo(name=arc)
                        info.size = len(data)
                        info.mtime = 0
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.mode = mode
                        tf.addfile(info, io.BytesIO(data))
            raw_f.flush()
            os.fsync(raw_f.fileno())
        os.replace(tmp_tar, out_p)
    finally:
        if tmp_tar.exists():
            try:
                tmp_tar.unlink()
            except OSError:
                pass

    return {
        "slot": "slot_b",
        "job_id": safe_job_id,
        "archive": str(out_p),
        "bytes": out_p.stat().st_size,
        "sha256": sha256_file(out_p),
        "manifest_sha256": manifest_sha,
        "shared_run_dir": shared_run_dir,
        "file_count": len(dedup_map),
        "materialized_symlinks": materialized_symlinks,
    }


def _run_colab_profile(
    profile: str,
    cli_args: Sequence[str],
    timeout: int = 120,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> str:
    """Invoke `colab-profile` once and scrub all OAuth/query tokens from output (CASE-006)."""
    if cli_args and cli_args[0] == "stop":
        raise PermissionError(
            "Slot B colab_runner is strictly forbidden from stopping shared Colab sessions."
        )
    exec_fn = runner if runner is not None else subprocess.run
    res = exec_fn(
        ["colab-profile", profile, *cli_args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = scrub_secrets((res.stdout or "") + (res.stderr or ""))
    if res.returncode != 0:
        raise RuntimeError(
            f"colab-profile {profile} {' '.join(cli_args[:2])} failed "
            f"(rc={res.returncode}):\n{out[-1500:]}"
        )
    return out


def exec_remote_python(
    profile: str,
    session: str,
    python_code: str,
    timeout: int = 120,
    scratch_dir: Union[str, Path] = DEFAULT_SLOT_B_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> str:
    """Execute Python code once on Colab VM via `--file`, keeping temp script in `.scratch/`."""
    ws_root = Path(os.path.realpath(str(workspace_root)))
    safe_scratch = contained_path(ws_root, scratch_dir)
    safe_scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix=".slot_b_exec_",
        suffix=".py",
        dir=str(safe_scratch),
        delete=False,
        encoding="utf-8",
    ) as tf:
        tf.write(python_code)
        script_path = Path(tf.name)
    try:
        return _run_colab_profile(
            profile=profile,
            cli_args=[
                "exec",
                "--session",
                session,
                "--file",
                str(script_path),
                "--timeout",
                str(timeout),
            ],
            timeout=timeout + 30,
            runner=runner,
        )
    finally:
        try:
            script_path.unlink()
        except OSError:
            pass


def exec_remote_file_child(
    profile: str,
    session: str,
    remote_cmd: Sequence[str],
    remote_cwd: str,
    env_overrides: Optional[Mapping[str, str]] = None,
    timeout: int = 180,
    background_log: Optional[str] = None,
    scratch_dir: Union[str, Path] = DEFAULT_SLOT_B_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> str:
    """Execute command on Colab VM in a true file-child subprocess context (CASE-016)."""
    env_dict = {str(k): str(v) for k, v in (env_overrides or {}).items()}
    cmd_list = [str(x) for x in remote_cmd]
    if background_log:
        launcher_code = f"""
import os, pathlib, subprocess
env = os.environ.copy()
env.update({env_dict!r})
log_p = pathlib.Path({background_log!r})
log_p.parent.mkdir(parents=True, exist_ok=True)
with log_p.open("ab") as lf:
    proc = subprocess.Popen(
        {cmd_list!r},
        cwd={remote_cwd!r},
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
pid_p = log_p.with_suffix(".pid")
pid_p.write_text(str(proc.pid), encoding="utf-8")
print("FILE_CHILD_BG_PID", proc.pid)
"""
    else:
        launcher_code = f"""
import os, subprocess, sys
env = os.environ.copy()
env.update({env_dict!r})
res = subprocess.run({cmd_list!r}, cwd={remote_cwd!r}, env=env, capture_output=True, text=True)
sys.stdout.write(res.stdout)
sys.stderr.write(res.stderr)
print("FILE_CHILD_RC", res.returncode)
if res.returncode != 0:
    raise SystemExit(res.returncode)
"""
    return exec_remote_python(
        profile=profile,
        session=session,
        python_code=launcher_code,
        timeout=timeout,
        scratch_dir=scratch_dir,
        workspace_root=workspace_root,
        runner=runner,
    )


def upload_job_archive_chunked(
    local_archive: Union[str, Path],
    remote_drive_tar_gz: str,
    control_profile: str = DEFAULT_CONTROL_PROFILE,
    control_session: str = DEFAULT_CONTROL_SESSION,
    chunk_bytes: int = CHUNK_BYTES,
    scratch_dir: Union[str, Path] = DEFAULT_SLOT_B_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Upload `code.tar.gz` in 16 MiB chunks with SHA256 verification & atomic Drive publish.

    Enforces CASE-006 (preflight `mkdir -p` + OAuth scrubbing), CASE-011 (16 MiB chunked
    transport + per-part & end-to-end SHA256), and CASE-020 (VM SSD staging -> temp + `fsync`
    + `os.replace` onto Drive).
    """
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    ws_root = Path(os.path.realpath(str(workspace_root)))
    local_p = contained_path(ws_root, local_archive)
    safe_scratch = contained_path(ws_root, scratch_dir)
    safe_scratch.mkdir(parents=True, exist_ok=True)

    expected_sha = sha256_file(local_p)
    total_bytes = local_p.stat().st_size
    remote_drive_dir = os.path.dirname(remote_drive_tar_gz.rstrip("/"))
    remote_filename = os.path.basename(remote_drive_tar_gz.rstrip("/"))
    vm_stage_dir = f"/content/ctup_slot_b_upload_stage/{expected_sha[:16]}_{os.getpid()}"
    vm_stage_tar = f"{vm_stage_dir}/{remote_filename}"

    # CASE-006: preflight remote mkdir on both VM SSD staging dir and Drive job dir
    preflight_code = f"""
from pathlib import Path
Path({vm_stage_dir!r}).mkdir(parents=True, exist_ok=True)
Path({remote_drive_dir!r}).mkdir(parents=True, exist_ok=True)
print("SLOT_B_MKDIR_OK")
"""
    mk_out = exec_remote_python(
        profile=control_profile,
        session=control_session,
        python_code=preflight_code,
        timeout=180,
        scratch_dir=safe_scratch,
        workspace_root=ws_root,
        runner=runner,
    )
    if "SLOT_B_MKDIR_OK" not in mk_out:
        raise RuntimeError(f"Remote mkdir preflight failed (CASE-006): {mk_out}")

    parts_meta: List[Dict[str, Any]] = []
    if total_bytes <= chunk_bytes:
        _run_colab_profile(
            profile=control_profile,
            cli_args=["upload", str(local_p), vm_stage_tar, "--session", control_session],
            timeout=180,
            runner=runner,
        )
        num_chunks = 1
    else:
        with tempfile.TemporaryDirectory(
            prefix=".slot_b_parts_", dir=str(safe_scratch)
        ) as part_dir:
            with local_p.open("rb") as src:
                idx = 0
                while block := src.read(chunk_bytes):
                    part_name = f"{remote_filename}.part{idx:03d}"
                    part_local = Path(part_dir) / part_name
                    part_local.write_bytes(block)
                    part_sha = sha256_bytes(block)
                    _run_colab_profile(
                        profile=control_profile,
                        cli_args=[
                            "upload",
                            str(part_local),
                            f"{vm_stage_dir}/{part_name}",
                            "--session",
                            control_session,
                        ],
                        timeout=180,
                        runner=runner,
                    )
                    parts_meta.append(
                        {"name": part_name, "bytes": len(block), "sha256": part_sha}
                    )
                    idx += 1
        num_chunks = len(parts_meta)

    finalize_py = f"""
import hashlib, os, shutil, tarfile
from pathlib import Path

stage_dir = Path({vm_stage_dir!r})
stage_tar = Path({vm_stage_tar!r})
parts = {parts_meta!r}
expected_sha = {expected_sha!r}
expected_bytes = {total_bytes!r}
drive_dst = Path({remote_drive_tar_gz!r})

try:
    if parts:
        h_asm = hashlib.sha256()
        with stage_tar.open("wb") as out_f:
            for p in parts:
                pf = stage_dir / p["name"]
                raw = pf.read_bytes()
                assert len(raw) == p["bytes"], f"Chunk size mismatch: {{p['name']}}"
                assert hashlib.sha256(raw).hexdigest() == p["sha256"], f"Chunk SHA mismatch: {{p['name']}}"
                out_f.write(raw)
                h_asm.update(raw)
                pf.unlink()
        assert h_asm.hexdigest() == expected_sha, "Reassembled archive SHA256 mismatch"

    # Verify archive integrity & zero symlink/link members (CASE-005)
    h_stage = hashlib.sha256()
    with stage_tar.open("rb") as f:
        while blk := f.read(4 * 1024 * 1024):
            h_stage.update(blk)
    assert stage_tar.stat().st_size == expected_bytes, "Staged tar byte-count mismatch"
    assert h_stage.hexdigest() == expected_sha, f"Staged tar SHA256 mismatch: {{h_stage.hexdigest()}}"

    with tarfile.open(stage_tar, "r:gz") as tf:
        for m in tf.getmembers():
            assert not m.issym() and not m.islnk(), f"Unsafe link in archive (CASE-005): {{m.name}}"

    # Atomic publish onto Drive via temp + fsync + SHA256 verify + os.replace (CASE-020)
    drive_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_drive = drive_dst.parent / f".{{drive_dst.name}}.tmp.{{os.getpid()}}"
    with stage_tar.open("rb") as sf, tmp_drive.open("wb") as df:
        while blk := sf.read(4 * 1024 * 1024):
            df.write(blk)
        df.flush()
        os.fsync(df.fileno())

    h_drive = hashlib.sha256()
    with tmp_drive.open("rb") as vf:
        while blk := vf.read(4 * 1024 * 1024):
            h_drive.update(blk)
    assert h_drive.hexdigest() == expected_sha, "Drive temp copy SHA256 mismatch"
    os.replace(tmp_drive, drive_dst)
    print("SLOT_B_UPLOAD_VERIFIED", h_drive.hexdigest())
finally:
    shutil.rmtree(stage_dir, ignore_errors=True)
"""
    fin_out = exec_remote_python(
        profile=control_profile,
        session=control_session,
        python_code=finalize_py,
        timeout=180,
        scratch_dir=safe_scratch,
        workspace_root=ws_root,
        runner=runner,
    )
    if "SLOT_B_UPLOAD_VERIFIED" not in fin_out:
        raise RuntimeError(f"Chunked archive verification failed (CASE-011/020): {fin_out}")

    return {
        "control_profile": control_profile,
        "control_session": control_session,
        "remote_tar_gz": remote_drive_tar_gz,
        "bytes": total_bytes,
        "chunks": num_chunks,
        "sha256": expected_sha,
    }


def probe_workers(
    control_profile: str = DEFAULT_CONTROL_PROFILE,
    control_session: str = DEFAULT_CONTROL_SESSION,
    queue_root: str = DEFAULT_DRIVE_QUEUE_ROOT,
    workers: Sequence[str] = KNOWN_WORKERS,
    local_data_dir: str = DEFAULT_LOCAL_DATA_DIR,
    stale_seconds: float = 300.0,
    min_free_gb: float = 15.0,
    timeout: int = 90,
    scratch_dir: Union[str, Path] = DEFAULT_SLOT_B_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Read Web-worker `status.json` files on Drive & CLI L4 `/content/local_clinical_data` once."""
    worker_list = [str(w) for w in workers]
    probe_py = f"""
import json, os, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

qroot = Path({queue_root!r})
workers = {worker_list!r}
data_root = Path({local_data_dir!r})
stale_s = float({float(stale_seconds)!r})
min_free = float({float(min_free_gb)!r})
now = time.time()

def parse_utc(ts):
    if not ts:
        return 0.0
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return 0.0

worker_map = {{}}
for w in workers:
    wdir = qroot / "workers" / w
    sp = wdir / "status.json"
    if not sp.is_file():
        worker_map[w] = {{
            "worker_alias": w,
            "exists": False,
            "online": False,
            "healthy": False,
            "state": "missing",
            "reason": "no_status_json",
            "heartbeat_age_s": None,
            "disk_free_gb": None,
            "gpu": "",
            "queue_len": len(list((wdir / "queue").glob("*.json"))) if (wdir / "queue").is_dir() else 0,
            "current_job": None,
            "running_jobs": [],
        }}
        continue
    try:
        st = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        worker_map[w] = {{
            "worker_alias": w,
            "exists": True,
            "online": False,
            "healthy": False,
            "state": "corrupt_status",
            "reason": f"corrupt_status:{{type(exc).__name__}}",
            "heartbeat_age_s": None,
            "disk_free_gb": None,
            "gpu": "",
            "queue_len": 0,
            "current_job": None,
            "running_jobs": [],
        }}
        continue

    hb_ts = parse_utc(st.get("heartbeat_utc"))
    age = round(now - hb_ts, 1) if hb_ts > 0 else 1e9
    hw = st.get("hw") or {{}}
    free_gb = float(hw.get("disk_free_gb", 999.0))
    state = str(st.get("state", "unknown"))
    online = bool(age <= stale_s and state not in ("stopped", "offline"))
    healthy = bool(online and state != "disk_low" and free_gb >= min_free)
    q_len = len(list((wdir / "queue").glob("*.json"))) if (wdir / "queue").is_dir() else 0
    r_jobs = sorted(p.stem for p in (wdir / "running").glob("*.json")) if (wdir / "running").is_dir() else []
    worker_map[w] = {{
        "worker_alias": w,
        "exists": True,
        "online": online,
        "healthy": healthy,
        "state": state,
        "heartbeat_utc": st.get("heartbeat_utc"),
        "heartbeat_age_s": age,
        "disk_free_gb": free_gb,
        "gpu": str(hw.get("gpu", "")),
        "torch": str(hw.get("torch", "")),
        "queue_len": q_len,
        "current_job": st.get("current_job"),
        "running_jobs": r_jobs,
    }}

def dir_nonempty(p):
    if not p.is_dir():
        return False
    try:
        return any(True for _ in p.iterdir())
    except OSError:
        return False

staged_markers = {{}}
for cohort in ("4X_SORTED", "10X_SORTED"):
    mp = data_root / f".{{cohort}}.staged_dedup.json"
    if mp.is_file():
        try:
            staged_markers[cohort] = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            staged_markers[cohort] = {{"marker_corrupt": True}}

try:
    cli_free_gb = round(shutil.disk_usage("/content").free / (1024.0 ** 3), 2)
except OSError:
    cli_free_gb = -1.0

try:
    gpu_out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
except Exception:
    gpu_out = ""

report = {{
    "probed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "queue_root": str(qroot),
    "drive_mounted": qroot.is_dir(),
    "workers": worker_map,
    "cli_l4": {{
        "profile": {control_profile!r},
        "session": {control_session!r},
        "online": True,
        "state": "disk_low" if (0 <= cli_free_gb < min_free) else "ready",
        "disk_free_gb": cli_free_gb,
        "gpu": gpu_out,
        "local_data_dir": str(data_root),
        "data_4x_ready": dir_nonempty(data_root / "4X"),
        "data_10x_ready": dir_nonempty(data_root / "10X"),
        "staged_markers": staged_markers,
    }},
}}
print({_PROBE_JSON_BEGIN!r})
print(json.dumps(report))
print({_PROBE_JSON_END!r})
"""
    raw = exec_remote_python(
        profile=control_profile,
        session=control_session,
        python_code=probe_py,
        timeout=timeout,
        scratch_dir=scratch_dir,
        workspace_root=workspace_root,
        runner=runner,
    )
    parsed = _extract_marked_json(raw, _PROBE_JSON_BEGIN, _PROBE_JSON_END)
    parsed["control_profile"] = control_profile
    parsed["control_session"] = control_session
    return parsed


def _is_worker_eligible(
    info: Optional[Mapping[str, Any]],
    stale_seconds: float = 300.0,
    min_free_gb: float = 15.0,
) -> Tuple[bool, str]:
    """Evaluate whether a Drive-queue GPU worker satisfies heartbeat & disk invariants."""
    if not info or not isinstance(info, Mapping):
        return False, "missing_status"
    if info.get("exists") is False:
        return False, "no_status_json"
    state = str(info.get("state", "unknown"))
    if state == "disk_low":
        return False, "state_disk_low"
    if state in ("stopped", "offline", "missing", "corrupt_status", "error"):
        return False, f"state_{state}"

    free_raw = info.get("disk_free_gb")
    if free_raw is not None and float(free_raw) < min_free_gb:
        return False, f"disk_free_below_{min_free_gb}gb"

    age_raw = info.get("heartbeat_age_s", info.get("heartbeat_age"))
    if age_raw is not None:
        if float(age_raw) > stale_seconds:
            return False, f"stale_heartbeat_{age_raw}s"
    elif not bool(info.get("online", False)):
        return False, "offline"

    if info.get("online") is False:
        return False, "offline"
    return True, "healthy"


def select_slot_b_target(
    worker_statuses: Mapping[str, Any],
    prefer_worker: str = "ultra_b",
    allow_cli_l4_fallback: bool = True,
    stale_seconds: float = 300.0,
    min_free_gb: float = 15.0,
    prefer_cli_l4_if_ua_busy: bool = False,
) -> Dict[str, Any]:
    """Select execution target for Slot B following `#182` & `#195` failover chain.

    Priority order:
    1. `prefer_worker` (`ultra_b`, A100-40GB) when online (`heartbeat_age <= 300s`,
       `state != "disk_low"`, `disk_free_gb >= 15`).
    2. `ultra_a` Drive queue (A100-80GB) when online & healthy (unless
       `prefer_cli_l4_if_ua_busy=True` and `ultra_a` is actively busy).
    3. `cli_l4_direct` (`exec_remote_file_child` on `ctup-gpu-ultra_a-l4-20261216-024827`)
       when `allow_cli_l4_fallback=True` and CLI L4 has sufficient disk.
    """
    if "workers" in worker_statuses and isinstance(worker_statuses["workers"], Mapping):
        w_map: Mapping[str, Any] = worker_statuses["workers"]
        cli_info: Mapping[str, Any] = (
            worker_statuses.get("cli_l4")
            if isinstance(worker_statuses.get("cli_l4"), Mapping)
            else {}
        )
    else:
        w_map = worker_statuses
        cli_info = (
            worker_statuses.get("cli_l4")
            if isinstance(worker_statuses.get("cli_l4"), Mapping)
            else {}
        )

    pref_ok, pref_reason = _is_worker_eligible(
        w_map.get(prefer_worker), stale_seconds=stale_seconds, min_free_gb=min_free_gb
    )
    if pref_ok:
        return {
            "mode": "drive_queue",
            "target_worker": prefer_worker,
            "is_failover": False,
            "reason": f"primary_{prefer_worker}_healthy",
            "worker_status": dict(w_map[prefer_worker]),
        }

    ua_info = w_map.get("ultra_a") if prefer_worker != "ultra_a" else None
    ua_ok, ua_reason = _is_worker_eligible(
        ua_info, stale_seconds=stale_seconds, min_free_gb=min_free_gb
    )
    if ua_ok and ua_info is not None:
        ua_busy = str(ua_info.get("state", "")) == "running_job" or int(
            ua_info.get("queue_len", 0) or 0
        ) > 0
        if not (prefer_cli_l4_if_ua_busy and ua_busy and allow_cli_l4_fallback):
            return {
                "mode": "drive_queue",
                "target_worker": "ultra_a",
                "is_failover": True,
                "reason": (
                    f"{prefer_worker}_{pref_reason}_failover_to_ultra_a_queue"
                ),
                "worker_status": dict(ua_info),
            }

    if allow_cli_l4_fallback:
        cli_online = cli_info.get("online", True) is not False
        cli_state = str(cli_info.get("state", "ready"))
        cli_free = float(cli_info.get("disk_free_gb", 999.0))
        if cli_online and cli_state != "disk_low" and (cli_free < 0 or cli_free >= min_free_gb):
            return {
                "mode": "cli_l4_direct",
                "target_worker": "cli_l4_direct",
                "control_profile": str(cli_info.get("profile") or DEFAULT_CONTROL_PROFILE),
                "control_session": str(cli_info.get("session") or DEFAULT_CONTROL_SESSION),
                "is_failover": True,
                "reason": (
                    f"{prefer_worker}_{pref_reason}_ultra_a_{ua_reason}_"
                    f"failover_to_cli_l4_direct"
                ),
                "cli_l4_status": dict(cli_info),
            }

    raise RuntimeError(
        f"No healthy GPU target available for Slot B "
        f"({prefer_worker}={pref_reason}, ultra_a={ua_reason}, "
        f"allow_cli_l4_fallback={allow_cli_l4_fallback})"
    )


def submit_slot_b_job(
    job_id: str,
    bundle_tar_gz: Optional[Union[str, Path]] = None,
    train_entrypoint: Optional[str] = None,
    train_args: Sequence[str] = (),
    env: Optional[Mapping[str, str]] = None,
    priority: int = 10,
    max_wall_s: int = 10800,
    prefer_worker: str = "ultra_b",
    allow_cli_l4_fallback: bool = True,
    prefer_cli_l4_if_ua_busy: bool = False,
    target_selection: Optional[Mapping[str, Any]] = None,
    control_profile: str = DEFAULT_CONTROL_PROFILE,
    control_session: str = DEFAULT_CONTROL_SESSION,
    queue_root: str = DEFAULT_DRIVE_QUEUE_ROOT,
    chunk_bytes: int = CHUNK_BYTES,
    scratch_dir: Union[str, Path] = DEFAULT_SLOT_B_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Package (if needed), chunk-upload `code.tar.gz`, and dispatch Slot B job one-shot."""
    safe_job_id = validate_slot_b_job_id(job_id)
    if priority < 0 or priority > 999:
        raise ValueError(f"priority must be in [0, 999], got {priority}")
    ws_root = Path(os.path.realpath(str(workspace_root)))
    safe_scratch = contained_path(ws_root, scratch_dir)
    safe_scratch.mkdir(parents=True, exist_ok=True)

    auto_built_tar: Optional[Path] = None
    pack_meta: Optional[Dict[str, Any]] = None
    try:
        if bundle_tar_gz is None:
            auto_built_tar = safe_scratch / f"{safe_job_id}_code.tar.gz"
            pack_meta = build_slot_b_job_bundle(
                output_tar_gz=auto_built_tar,
                job_id=safe_job_id,
                train_entrypoint=train_entrypoint,
                train_args=train_args,
                queue_root=queue_root,
                workspace_root=ws_root,
                scratch_dir=safe_scratch,
            )
            local_tar = auto_built_tar
        else:
            local_tar = contained_path(ws_root, bundle_tar_gz)

        if target_selection is None:
            probe_report = probe_workers(
                control_profile=control_profile,
                control_session=control_session,
                queue_root=queue_root,
                scratch_dir=safe_scratch,
                workspace_root=ws_root,
                runner=runner,
            )
            selected = select_slot_b_target(
                probe_report,
                prefer_worker=prefer_worker,
                allow_cli_l4_fallback=allow_cli_l4_fallback,
                prefer_cli_l4_if_ua_busy=prefer_cli_l4_if_ua_busy,
            )
        else:
            selected = dict(target_selection)

        qroot = queue_root.rstrip("/")
        remote_job_dir = f"{qroot}/jobs/{safe_job_id}"
        remote_tar_gz = f"{remote_job_dir}/code.tar.gz"
        shared_run_dir = f"{qroot}/shared_runs/{safe_job_id}"

        upload_meta = upload_job_archive_chunked(
            local_archive=local_tar,
            remote_drive_tar_gz=remote_tar_gz,
            control_profile=control_profile,
            control_session=control_session,
            chunk_bytes=chunk_bytes,
            scratch_dir=safe_scratch,
            workspace_root=ws_root,
            runner=runner,
        )

        merged_env: Dict[str, str] = {
            "CTUP_SLOT": "slot_b",
            "CTUP_JOB_ID": safe_job_id,
            "CTUP_RUN_DRIVE_DIR": shared_run_dir,
            "CTUP_SHARED_RUN_DIR": shared_run_dir,
        }
        if env:
            for k, v in env.items():
                merged_env[str(k)] = str(v)

        mode = str(selected["mode"])
        target_worker = str(selected["target_worker"])
        prio_prefix = f"{int(priority):03d}"

        if mode == "drive_queue":
            queue_file = f"{qroot}/workers/{target_worker}/queue/{prio_prefix}_{safe_job_id}.json"
            enqueue_py = f"""
import json, os, time
from pathlib import Path

shared_dir = Path({shared_run_dir!r})
shared_dir.mkdir(parents=True, exist_ok=True)
q_file = Path({queue_file!r})
q_file.parent.mkdir(parents=True, exist_ok=True)

env_map = dict({merged_env!r})
if not env_map.get("CTUP_RESUME_CKPT"):
    for cand in (
        shared_dir / "checkpoints" / "last_checkpoint.pth",
        shared_dir / "checkpoints" / "prev_checkpoint.pth",
        shared_dir / "last_checkpoint.pth",
        shared_dir / "prev_checkpoint.pth",
    ):
        if not cand.is_file() or cand.stat().st_size <= 0:
            continue
        sc = cand.with_name(cand.name + ".sha256.json")
        if sc.is_file():
            try:
                m = json.loads(sc.read_text(encoding="utf-8"))
                if m.get("drive_backup_verified") and int(m.get("bytes", -1)) == cand.stat().st_size:
                    env_map["CTUP_RESUME_CKPT"] = str(cand)
                    break
            except Exception:
                continue
        else:
            env_map["CTUP_RESUME_CKPT"] = str(cand)
            break

job_doc = {{
    "job_id": {safe_job_id!r},
    "slot": "slot_b",
    "owner": "trainer-2",
    "attempt": 1,
    "max_wall_s": {int(max_wall_s)},
    "tar_gz": {remote_tar_gz!r},
    "tar_sha256": {upload_meta["sha256"]!r},
    "cmd": ["bash", "run_slot_b_job.sh"],
    "run_drive_dir": str(shared_dir),
    "submitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "env": env_map,
}}
tmp_q = q_file.parent / f".{{q_file.name}}.tmp.{{os.getpid()}}"
with tmp_q.open("w", encoding="utf-8") as f:
    json.dump(job_doc, f, indent=2, ensure_ascii=False, sort_keys=True)
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp_q, q_file)
print({_SUBMIT_JSON_BEGIN!r})
print(json.dumps({{"queue_file": str(q_file), "resume_ckpt": env_map.get("CTUP_RESUME_CKPT")}}))
print({_SUBMIT_JSON_END!r})
"""
            enq_out = exec_remote_python(
                profile=control_profile,
                session=control_session,
                python_code=enqueue_py,
                timeout=60,
                scratch_dir=safe_scratch,
                workspace_root=ws_root,
                runner=runner,
            )
            enq_meta = _extract_marked_json(enq_out, _SUBMIT_JSON_BEGIN, _SUBMIT_JSON_END)
            return {
                "slot": "slot_b",
                "job_id": safe_job_id,
                "mode": "drive_queue",
                "target_worker": target_worker,
                "is_failover": bool(selected.get("is_failover", False)),
                "reason": selected.get("reason", ""),
                "queue_file": enq_meta["queue_file"],
                "shared_run_dir": shared_run_dir,
                "resume_ckpt": enq_meta.get("resume_ckpt"),
                "upload": upload_meta,
                "pack": pack_meta,
            }

        if mode == "cli_l4_direct":
            local_vm_job_dir = f"/content/ctup_jobs/{safe_job_id}"
            local_vm_code_dir = f"{local_vm_job_dir}/code"
            bg_log_path = f"{local_vm_job_dir}/job_cli_l4.log"

            prepare_cli_py = f"""
import hashlib, json, os, tarfile, time
from pathlib import Path

tar_p = Path({remote_tar_gz!r})
expected_sha = {upload_meta["sha256"]!r}
code_dir = Path({local_vm_code_dir!r})
shared_dir = Path({shared_run_dir!r})
shared_dir.mkdir(parents=True, exist_ok=True)
code_dir.mkdir(parents=True, exist_ok=True)

h = hashlib.sha256()
with tar_p.open("rb") as f:
    while blk := f.read(4 * 1024 * 1024):
        h.update(blk)
assert h.hexdigest() == expected_sha, f"Tar SHA256 mismatch on CLI L4: {{h.hexdigest()}}"

code_resolved = code_dir.resolve()
with tarfile.open(tar_p, "r:gz") as tf:
    for m in tf.getmembers():
        assert not m.issym() and not m.islnk(), f"Unsafe link in archive (CASE-005): {{m.name}}"
        (code_dir / m.name).resolve().relative_to(code_resolved)
    tf.extractall(code_dir)

resume_ckpt = ""
for cand in (
    shared_dir / "checkpoints" / "last_checkpoint.pth",
    shared_dir / "checkpoints" / "prev_checkpoint.pth",
    shared_dir / "last_checkpoint.pth",
    shared_dir / "prev_checkpoint.pth",
):
    if not cand.is_file() or cand.stat().st_size <= 0:
        continue
    sc = cand.with_name(cand.name + ".sha256.json")
    if sc.is_file():
        try:
            m = json.loads(sc.read_text(encoding="utf-8"))
            if m.get("drive_backup_verified") and int(m.get("bytes", -1)) == cand.stat().st_size:
                resume_ckpt = str(cand)
                break
        except Exception:
            continue
    else:
        resume_ckpt = str(cand)
        break

lease_doc = {{
    "job_id": {safe_job_id!r},
    "slot": "slot_b",
    "worker_alias": "cli_l4_direct",
    "session": {control_session!r},
    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "run_drive_dir": str(shared_dir),
    "log_path": {bg_log_path!r},
    "resume_ckpt": resume_ckpt or None,
}}
lease_p = shared_dir / "cli_l4_running.json"
tmp_l = shared_dir / f".cli_l4_running.json.tmp.{{os.getpid()}}"
with tmp_l.open("w", encoding="utf-8") as f:
    json.dump(lease_doc, f, indent=2, sort_keys=True)
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp_l, lease_p)

print({_SUBMIT_JSON_BEGIN!r})
print(json.dumps({{"code_dir": str(code_dir), "resume_ckpt": resume_ckpt or None}}))
print({_SUBMIT_JSON_END!r})
"""
            prep_out = exec_remote_python(
                profile=control_profile,
                session=control_session,
                python_code=prepare_cli_py,
                timeout=120,
                scratch_dir=safe_scratch,
                workspace_root=ws_root,
                runner=runner,
            )
            prep_meta = _extract_marked_json(prep_out, _SUBMIT_JSON_BEGIN, _SUBMIT_JSON_END)

            cli_env = dict(merged_env)
            cli_env["CTUP_WORKER_ALIAS"] = "cli_l4_direct"
            cli_env["CTUP_JOB_DIR"] = local_vm_job_dir
            cli_env["CTUP_CODE_ROOT"] = local_vm_code_dir
            if prep_meta.get("resume_ckpt") and not cli_env.get("CTUP_RESUME_CKPT"):
                cli_env["CTUP_RESUME_CKPT"] = str(prep_meta["resume_ckpt"])

            bg_out = exec_remote_file_child(
                profile=control_profile,
                session=control_session,
                remote_cmd=["bash", "run_slot_b_job.sh"],
                remote_cwd=local_vm_code_dir,
                env_overrides=cli_env,
                timeout=60,
                background_log=bg_log_path,
                scratch_dir=safe_scratch,
                workspace_root=ws_root,
                runner=runner,
            )
            m_pid = re.search(r"FILE_CHILD_BG_PID\s+(\d+)", bg_out)
            if not m_pid:
                raise RuntimeError(
                    f"Failed to start CLI L4 file-child background job (CASE-016): {bg_out}"
                )
            return {
                "slot": "slot_b",
                "job_id": safe_job_id,
                "mode": "cli_l4_direct",
                "target_worker": "cli_l4_direct",
                "is_failover": True,
                "reason": selected.get("reason", ""),
                "bg_pid": int(m_pid.group(1)),
                "background_log": bg_log_path,
                "shared_run_dir": shared_run_dir,
                "resume_ckpt": cli_env.get("CTUP_RESUME_CKPT"),
                "upload": upload_meta,
                "pack": pack_meta,
            }

        raise ValueError(f"Unsupported target selection mode: {mode!r}")
    finally:
        if auto_built_tar is not None and auto_built_tar.exists():
            try:
                auto_built_tar.unlink()
            except OSError:
                pass


def inspect_and_pull_job(
    job_id: str,
    control_profile: str = DEFAULT_CONTROL_PROFILE,
    control_session: str = DEFAULT_CONTROL_SESSION,
    queue_root: str = DEFAULT_DRIVE_QUEUE_ROOT,
    workers: Sequence[str] = KNOWN_WORKERS,
    tail_lines: int = 80,
    pull_artifacts: bool = True,
    max_panel_files: int = 16,
    max_artifact_bytes: int = 10 * 1024 * 1024,
    local_runs_root: Union[str, Path] = DEFAULT_SLOT_B_RUNS_DIR,
    scratch_dir: Union[str, Path] = DEFAULT_SLOT_B_SCRATCH_DIR,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Inspect Slot B job status one-shot (`0` loops `#173`) & pull lightweight VAL artifacts.

    Reads `queue/`, `running/`, `done/`, log tail, and `shared_runs/<job_id>/metrics.json`,
    scrubs all OAuth/query secrets (`CASE-006`), and downloads lightweight artifacts
    (`metrics.json`, `panels/*.png`) into `docs_nckh/research/trainer/slot_b/runs/<job_id>/`
    while strictly blocking heavy `.pth`/dataset downloads (`#29`).
    """
    safe_job_id = validate_slot_b_job_id(job_id)
    ws_root = Path(os.path.realpath(str(workspace_root)))
    local_job_dir = contained_path(ws_root, Path(local_runs_root) / safe_job_id)
    safe_scratch = contained_path(ws_root, scratch_dir)
    safe_scratch.mkdir(parents=True, exist_ok=True)
    worker_list = [str(w) for w in workers]

    inspect_py = f"""
import hashlib, json, os
from pathlib import Path

qroot = Path({queue_root!r})
job_id = {safe_job_id!r}
workers = {worker_list!r}
tail_n = max(1, int({int(tail_lines)!r}))
max_panels = max(0, int({int(max_panel_files)!r}))
max_bytes = int({int(max_artifact_bytes)!r})
shared_dir = qroot / "shared_runs" / job_id
vm_job_dir = Path("/content/ctup_jobs") / job_id

queued_records = []
running_records = []
done_records = []
log_candidates = []

for w in workers:
    wdir = qroot / "workers" / w
    qdir = wdir / "queue"
    if qdir.is_dir():
        for qp in sorted(qdir.glob(f"*_{{job_id}}.json")):
            try:
                queued_records.append({{"worker": w, "file": str(qp), "spec": json.loads(qp.read_text(encoding="utf-8"))}})
            except Exception:
                queued_records.append({{"worker": w, "file": str(qp)}})
    rp = wdir / "running" / f"{{job_id}}.json"
    if rp.is_file():
        try:
            running_records.append({{"worker": w, "file": str(rp), **json.loads(rp.read_text(encoding="utf-8"))}})
        except Exception:
            running_records.append({{"worker": w, "file": str(rp)}})
    dp = wdir / "done" / f"{{job_id}}.json"
    if dp.is_file():
        try:
            done_records.append({{"worker": w, "file": str(dp), **json.loads(dp.read_text(encoding="utf-8"))}})
        except Exception:
            done_records.append({{"worker": w, "file": str(dp)}})
    ldir = wdir / "logs"
    if ldir.is_dir():
        for lp in ldir.glob(f"{{job_id}}*.log"):
            try:
                log_candidates.append((lp.stat().st_mtime, str(lp)))
            except OSError:
                pass

# Check CLI L4 direct execution status
cli_pid_path = vm_job_dir / "job_cli_l4.pid"
cli_pid_alive = False
cli_pid = None
if cli_pid_path.is_file():
    try:
        cli_pid = int(cli_pid_path.read_text(encoding="utf-8").strip())
        os.kill(cli_pid, 0)
        cli_pid_alive = True
    except Exception:
        cli_pid_alive = False

if cli_pid_alive or (shared_dir / "cli_l4_running.json").is_file():
    if cli_pid_alive:
        running_records.append({{"worker": "cli_l4_direct", "pid": cli_pid}})

for extra_log in (vm_job_dir / "job_cli_l4.log", shared_dir / "job_cli_l4.log"):
    if extra_log.is_file():
        try:
            log_candidates.append((extra_log.stat().st_mtime, str(extra_log)))
        except OSError:
            pass

log_tail = ""
active_log_path = None
if log_candidates:
    log_candidates.sort(key=lambda x: x[0], reverse=True)
    active_log_path = log_candidates[0][1]
    try:
        with open(active_log_path, "rb") as lf:
            lf.seek(0, os.SEEK_END)
            sz = lf.tell()
            lf.seek(max(0, sz - 32768), os.SEEK_SET)
            raw_tail = lf.read().decode("utf-8", errors="replace")
        log_tail = "\\n".join(raw_tail.splitlines()[-tail_n:])
    except OSError:
        log_tail = ""

def read_opt_json(p):
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {{"_parse_error": str(exc)}}
    return None

metrics_data = read_opt_json(shared_dir / "metrics.json")
completed_data = read_opt_json(shared_dir / "COMPLETED.json")
exit_status_data = read_opt_json(shared_dir / "exit_status.json") or read_opt_json(vm_job_dir / "exit_status.json")

checkpoints_meta = []
ckpt_dir = shared_dir / "checkpoints"
if ckpt_dir.is_dir():
    for cp in sorted(ckpt_dir.glob("*.pth")):
        sc = read_opt_json(cp.with_name(cp.name + ".sha256.json"))
        try:
            st = cp.stat()
            checkpoints_meta.append({{
                "name": cp.name,
                "bytes": st.st_size,
                "verified": bool(sc and sc.get("drive_backup_verified")),
                "sha256": sc.get("sha256") if isinstance(sc, dict) else None,
            }})
        except OSError:
            pass

def sha256_small(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()

artifacts = []
if shared_dir.is_dir():
    for json_name in ("metrics.json", "val_metrics.json", "COMPLETED.json", "exit_status.json"):
        jp = shared_dir / json_name
        if jp.is_file() and 0 < jp.stat().st_size <= max_bytes:
            artifacts.append({{
                "rel_path": json_name,
                "remote_path": str(jp),
                "bytes": jp.stat().st_size,
                "sha256": sha256_small(jp),
            }})
    panels_dir = shared_dir / "panels"
    if panels_dir.is_dir() and max_panels > 0:
        panel_files = sorted(
            [p for p in panels_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")],
            key=lambda p: p.name,
        )
        for pp in panel_files[-max_panels:]:
            if 0 < pp.stat().st_size <= max_bytes:
                artifacts.append({{
                    "rel_path": f"panels/{{pp.name}}",
                    "remote_path": str(pp),
                    "bytes": pp.stat().st_size,
                    "sha256": sha256_small(pp),
                }})

if running_records:
    job_state = "running"
elif queued_records:
    job_state = "queued"
elif completed_data is not None:
    job_state = "done"
elif done_records:
    latest_done = sorted(done_records, key=lambda d: int(d.get("attempt", 1)))[-1]
    job_state = "done" if int(latest_done.get("returncode", -1)) == 0 else "failed"
elif isinstance(exit_status_data, dict) and "exit_code" in exit_status_data:
    job_state = "done" if int(exit_status_data["exit_code"]) == 0 else "failed"
else:
    job_state = "not_found"

out = {{
    "job_id": job_id,
    "slot": "slot_b",
    "job_state": job_state,
    "shared_run_dir": str(shared_dir),
    "queued": queued_records,
    "running": running_records,
    "done": done_records,
    "exit_status": exit_status_data,
    "completed": completed_data,
    "metrics": metrics_data,
    "checkpoints": checkpoints_meta,
    "active_log_path": active_log_path,
    "log_tail": log_tail,
    "remote_artifacts": artifacts,
}}
print({_INSPECT_JSON_BEGIN!r})
print(json.dumps(out))
print({_INSPECT_JSON_END!r})
"""
    raw = exec_remote_python(
        profile=control_profile,
        session=control_session,
        python_code=inspect_py,
        timeout=90,
        scratch_dir=safe_scratch,
        workspace_root=ws_root,
        runner=runner,
    )
    report = _extract_marked_json(raw, _INSPECT_JSON_BEGIN, _INSPECT_JSON_END)
    report["log_tail"] = scrub_secrets(str(report.get("log_tail") or ""))

    pulled_files: List[Dict[str, Any]] = []
    if pull_artifacts:
        for art in report.get("remote_artifacts") or []:
            rel_path = str(art.get("rel_path") or "")
            remote_p = str(art.get("remote_path") or "")
            art_bytes = int(art.get("bytes", 0))
            exp_sha = str(art.get("sha256") or "")
            if not rel_path or not remote_p or art_bytes <= 0 or art_bytes > max_artifact_bytes:
                continue
            ext = Path(rel_path).suffix.lower()
            if ext in _FORBIDDEN_HEAVY_EXTS or (
                ext not in _LIGHTWEIGHT_TEXT_EXTS and ext not in _LIGHTWEIGHT_IMAGE_EXTS
            ):
                continue

            dst_local = contained_path(local_job_dir, local_job_dir / rel_path)
            if dst_local.is_file() and exp_sha and sha256_file(dst_local) == exp_sha:
                pulled_files.append(
                    {
                        "rel_path": rel_path,
                        "local_path": str(dst_local),
                        "bytes": dst_local.stat().st_size,
                        "sha256": exp_sha,
                        "cached": True,
                    }
                )
                continue

            dst_local.parent.mkdir(parents=True, exist_ok=True)
            tmp_local = dst_local.parent / f".{dst_local.name}.tmp.{os.getpid()}"
            try:
                _run_colab_profile(
                    profile=control_profile,
                    cli_args=[
                        "download",
                        remote_p,
                        str(tmp_local),
                        "--session",
                        control_session,
                    ],
                    timeout=120,
                    runner=runner,
                )
                if not tmp_local.is_file():
                    raise RuntimeError(f"Download produced no local file for {rel_path}")
                got_sha = sha256_file(tmp_local)
                if exp_sha and got_sha != exp_sha:
                    raise ValueError(
                        f"Downloaded artifact SHA256 mismatch for {rel_path}: "
                        f"{got_sha} != {exp_sha}"
                    )
                os.replace(tmp_local, dst_local)
                pulled_files.append(
                    {
                        "rel_path": rel_path,
                        "local_path": str(dst_local),
                        "bytes": dst_local.stat().st_size,
                        "sha256": got_sha,
                        "cached": False,
                    }
                )
            finally:
                if tmp_local.exists():
                    try:
                        tmp_local.unlink()
                    except OSError:
                        pass

        if report.get("log_tail"):
            local_job_dir.mkdir(parents=True, exist_ok=True)
            tail_dst = contained_path(local_job_dir, local_job_dir / "latest_tail.log")
            tmp_tail = local_job_dir / f".latest_tail.log.tmp.{os.getpid()}"
            tmp_tail.write_text(report["log_tail"] + "\n", encoding="utf-8")
            os.replace(tmp_tail, tail_dst)

    report["local_run_dir"] = str(local_job_dir)
    report["pulled_artifacts"] = pulled_files
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """One-shot CLI for Slot B bundle creation, worker probing, job submission & artifact pull."""
    parser = argparse.ArgumentParser(
        description="CTU_P Slot B deterministic Colab job packager & one-shot failover dispatcher."
    )
    parser.add_argument("--control-profile", default=DEFAULT_CONTROL_PROFILE)
    parser.add_argument("--control-session", default=DEFAULT_CONTROL_SESSION)
    parser.add_argument("--queue-root", default=DEFAULT_DRIVE_QUEUE_ROOT)

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Build deterministic PAX .tar.gz bundle for Slot B")
    p_pack.add_argument("--output", required=True, type=Path)
    p_pack.add_argument("--job-id", default="slot_b_smoke")
    p_pack.add_argument("--entrypoint", default=None)
    p_pack.add_argument("--train-arg", action="append", default=[])

    p_probe = sub.add_parser("probe", help="Probe Drive GPU worker statuses & CLI L4 data once")
    p_probe.add_argument("--prefer-worker", default="ultra_b")
    p_probe.add_argument("--no-cli-l4-fallback", action="store_true")

    p_sub = sub.add_parser("submit", help="Pack, chunk-upload & submit Slot B job with failover")
    p_sub.add_argument("--job-id", required=True)
    p_sub.add_argument("--bundle", type=Path, default=None)
    p_sub.add_argument("--entrypoint", default=None)
    p_sub.add_argument("--train-arg", action="append", default=[])
    p_sub.add_argument("--env", action="append", default=[], help="KEY=VALUE environment pair")
    p_sub.add_argument("--priority", type=int, default=10)
    p_sub.add_argument("--max-wall-s", type=int, default=10800)
    p_sub.add_argument("--prefer-worker", default="ultra_b")
    p_sub.add_argument("--no-cli-l4-fallback", action="store_true")
    p_sub.add_argument("--prefer-cli-l4-if-ua-busy", action="store_true")

    p_ins = sub.add_parser("inspect", help="Inspect Slot B job status once & pull light artifacts")
    p_ins.add_argument("--job-id", required=True)
    p_ins.add_argument("--tail-lines", type=int, default=80)
    p_ins.add_argument("--no-pull", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "pack":
        meta = build_slot_b_job_bundle(
            output_tar_gz=args.output,
            job_id=args.job_id,
            train_entrypoint=args.entrypoint,
            train_args=args.train_arg,
            queue_root=args.queue_root,
        )
        print(json.dumps(meta, indent=2, sort_keys=True))
        return 0

    if args.cmd == "probe":
        probe_rep = probe_workers(
            control_profile=args.control_profile,
            control_session=args.control_session,
            queue_root=args.queue_root,
        )
        try:
            target = select_slot_b_target(
                probe_rep,
                prefer_worker=args.prefer_worker,
                allow_cli_l4_fallback=not args.no_cli_l4_fallback,
            )
        except RuntimeError as exc:
            target = {"mode": "none", "error": str(exc)}
        print(json.dumps({"probe": probe_rep, "recommended_target": target}, indent=2))
        return 0

    if args.cmd == "submit":
        env_map: Dict[str, str] = {}
        for kv in args.env:
            if "=" not in kv:
                raise ValueError(f"Expected KEY=VALUE for --env, got {kv!r}")
            k, v = kv.split("=", 1)
            env_map[k.strip()] = v
        sub_rep = submit_slot_b_job(
            job_id=args.job_id,
            bundle_tar_gz=args.bundle,
            train_entrypoint=args.entrypoint,
            train_args=args.train_arg,
            env=env_map,
            priority=args.priority,
            max_wall_s=args.max_wall_s,
            prefer_worker=args.prefer_worker,
            allow_cli_l4_fallback=not args.no_cli_l4_fallback,
            prefer_cli_l4_if_ua_busy=args.prefer_cli_l4_if_ua_busy,
            control_profile=args.control_profile,
            control_session=args.control_session,
            queue_root=args.queue_root,
        )
        print(json.dumps(sub_rep, indent=2))
        return 0

    if args.cmd == "inspect":
        ins_rep = inspect_and_pull_job(
            job_id=args.job_id,
            control_profile=args.control_profile,
            control_session=args.control_session,
            queue_root=args.queue_root,
            tail_lines=args.tail_lines,
            pull_artifacts=not args.no_pull,
        )
        print(json.dumps(ins_rep, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
