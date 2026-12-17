"""Deterministic Colab packager, chunked SHA256 uploader & 3-slot launcher for `vs_bench`.

Strictly follows `docs_nckh/research/colab-ops/COLAB_RUNBOOK.md`, HANDBOOK CASE-005..034,
and Disk Rule #29:
- ZERO writes to `/tmp`, `~/`, or `~/.cache` on the local host: all temporary chunks and
  `colab exec --file` scripts live inside a workspace-contained scratch directory
  and are unlinked in `finally`.
- Deterministic PAX `.tar.gz` (`mtime=0`, `uid=0`, `gid=0`, `uname=""`, `gname=""`,
  gzip `mtime=0`, materialized internal symlinks, rejected external symlinks: CASE-005/019).
- 16 MiB chunked transport + preflight `mkdir -p` + per-part & full SHA256 verification
  + OAuth query-string redaction (CASE-006, CASE-011).
- Generates VM-side `run_colab_slot.sh` enforcing isolated venv (CASE-022), direct Drive
  `.zip` staging into `4X/` and `10X/` without `/tmp` overflow (#55, #70, CASE-008),
  `bf16` vs `T4` `FP32` auto-detection (CASE-024, CASE-034), file-child `subprocess`
  execution (`__file__` defined: CASE-016), and atomic checkpointing (CASE-020/030/032).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .data import DEFAULT_MANIFEST_PATH, STUDIO_ROOT, WORKSPACE_ROOT, contained_path

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB (CASE-011)
DEFAULT_SCRATCH_DIR = WORKSPACE_ROOT / "docs_nckh" / "research" / "bench-builder" / ".colab_scratch"
COLAB_OPS_SCRIPTS_DIR = WORKSPACE_ROOT / "docs_nckh" / "research" / "colab-ops" / "scripts"
DRIVE_NCKH_SHORTCUT = os.environ.get("CTUP_DRIVE_NCKH", "/content/drive/MyDrive/Nckh")

DEFAULT_EXCLUDES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    ".env",
    "storage_state.json",
    ".colab_scratch",
}


@dataclass(frozen=True)
class ColabSlotSpec:
    """Canonical parallel Colab Ultra slot definition from `COLAB_RUNBOOK.md` §5."""

    slot_id: int
    profile: str
    email_hint: str
    drive_runs_root: str = "/content/drive/MyDrive/CTU_P_Runs_202612"

    def session_name(self, method_slug: str, timestamp_tag: str) -> str:
        clean_slug = re.sub(r"[^a-z0-9\-]+", "-", method_slug.lower()).strip("-") or "method"
        clean_ts = re.sub(r"[^0-9\-]+", "", timestamp_tag) or "20261216"
        return f"ctup-{clean_slug}-{self.profile}-{clean_ts}"

    def drive_output_dir(self, method_slug: str) -> str:
        clean_slug = re.sub(r"[^a-z0-9_]+", "_", method_slug.lower()).strip("_") or "method"
        return f"{self.drive_runs_root}/{clean_slug}_{self.profile}"


ACTIVE_PARALLEL_SLOTS: Tuple[ColabSlotSpec, ...] = (
    ColabSlotSpec(slot_id=1, profile="ultra_a", email_hint=""),
    ColabSlotSpec(slot_id=2, profile="ultra_b", email_hint=""),
    ColabSlotSpec(slot_id=3, profile="ultra_c", email_hint=""),
)
PARALLEL_SLOTS: Tuple[ColabSlotSpec, ...] = ACTIVE_PARALLEL_SLOTS


def scrub_secrets(text: str) -> str:
    """Redact URL query parameters and bearer/OAuth tokens before logging (CASE-006)."""
    out = re.sub(r"(https?://[^\s?\"']+)\?[^\s\"']+", r"\1?[redacted]", text)
    out = re.sub(r"(ya29\.[A-Za-z0-9\-_]+)", "[redacted_oauth_token]", out)
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _collect_safe_dir_entries(
    source_dir: Path,
    arc_prefix: str,
    workspace_root: Path,
    excludes: Iterable[str] = DEFAULT_EXCLUDES,
) -> List[Tuple[Path, str, bool]]:
    """Collect regular files and internal-only symlinks sorted deterministically (CASE-005)."""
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
        dirs[:] = sorted(d for d in dirs if d not in exclude_set and not d.startswith(".vs_wsi_mmap_"))
        for fname in sorted(files):
            if fname in exclude_set or fname.endswith((".pyc", ".pyo", ".tar.gz")):
                continue
            if any(bad in fname.lower() for bad in ("token.json", "storage_state", ".env")):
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


def render_vm_slot_runner_script(
    method_slug: str,
    train_entrypoint: str = "python3 -m tools.vs_bench.metrics --help",
    drive_output_dir: str = "/content/drive/MyDrive/CTU_P_Runs_202612/smoke_vs_bench",
) -> str:
    """Generate VM-side bash launcher enforcing COLAB_RUNBOOK Steps 3, 5, 6, 7 & #70."""
    return f"""#!/usr/bin/env bash
# Auto-generated by tools.vs_bench.colab_sync for method: {method_slug}
# Enforces CASE-008, CASE-010, CASE-016, CASE-020, CASE-022, CASE-023, CASE-031, CASE-034 & #70.
set -euo pipefail

WORK_ROOT="${{WORK_ROOT:-/content/ctup_work}}"
CODE_ROOT="${{CODE_ROOT:-${{WORK_ROOT}}/code}}"
VENV_DIR="${{VENV_DIR:-/content/ctup_venv}}"
NCKH_DIR="${{NCKH_DIR:-{DRIVE_NCKH_SHORTCUT}}}"
LOCAL_DATA_DIR="${{LOCAL_DATA_DIR:-/content/local_clinical_data}}"
DRIVE_OUT_DIR="${{DRIVE_OUT_DIR:-{drive_output_dir}}}"
STATUS_JSON="${{WORK_ROOT}}/exit_status.json"

write_exit_status() {{
  local rc=$?
  python3 - "$rc" "${{STATUS_JSON}}" <<'PY' || true
import json, pathlib, sys, time
rc = int(sys.argv[1])
out = pathlib.Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({{
    "marker": "RUN_FINISHED",
    "exit_code": rc,
    "method_slug": {method_slug!r},
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}}, indent=2))
PY
}}
trap write_exit_status EXIT

mkdir -p "${{WORK_ROOT}}" "${{LOCAL_DATA_DIR}}"

# 1. Isolated venv without --system-site-packages (CASE-010, CASE-022)
if [[ ! -x "${{VENV_DIR}}/bin/python" ]]; then
  python3 -m venv "${{VENV_DIR}}"
  "${{VENV_DIR}}/bin/pip" install --upgrade pip wheel setuptools -q
fi
if grep -q "include-system-site-packages = true" "${{VENV_DIR}}/pyvenv.cfg"; then
  echo "[vs_bench] ERROR: venv violates CASE-022 (system-site-packages enabled)" >&2
  exit 1
fi

# 2. Sequential staging straight from Drive .zip into 4X/ and 10X/ (#55, #70, CASE-008)
if [[ "${{SKIP_STAGE:-0}}" != "1" ]]; then
  if [[ ! -d "${{NCKH_DIR}}" ]]; then
    echo "[vs_bench] ERROR: Nckh shortcut not mounted at ${{NCKH_DIR}} (CASE-031)" >&2
    exit 1
  fi
  for MAG in 4X 10X; do
    DST="${{LOCAL_DATA_DIR}}/${{MAG}}"
    ZIP_SRC="${{NCKH_DIR}}/${{MAG}}_SORTED.zip"
    if [[ -d "${{DST}}" ]] && [[ -n "$(ls -A "${{DST}}" 2>/dev/null || true)" ]]; then
      echo "[stage] ${{MAG}} already staged at ${{DST}}"
    elif [[ -f "${{ZIP_SRC}}" ]]; then
      echo "[stage] Extracting ${{ZIP_SRC}} directly into ${{LOCAL_DATA_DIR}} (zero /tmp copy, #70)..."
      unzip -q -o "${{ZIP_SRC}}" -d "${{LOCAL_DATA_DIR}}"
    elif [[ -d "${{NCKH_DIR}}/${{MAG}}" ]]; then
      mkdir -p "${{DST}}"
      cp -a "${{NCKH_DIR}}/${{MAG}}/." "${{DST}}/"
    fi
  done
fi

# 3. Auto-detect precision support (bf16 on A100/H100/L4 vs FP32 on T4 cc 7.5: CASE-034)
export VS_BENCH_AMP_DTYPE=$("${{VENV_DIR}}/bin/python" -c "
import torch
if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    print('bf16')
else:
    print('fp32')
" 2>/dev/null || echo "fp32")

export PYTHONPATH="${{CODE_ROOT}}:${{PYTHONPATH:-}}"
export CTUP_MANIFEST_PATH="${{CODE_ROOT}}/manifests/ctup_cohort_manifest.json"
export CTUP_LOCAL_DATA_DIR="${{LOCAL_DATA_DIR}}"
export CTUP_DRIVE_OUT_DIR="${{DRIVE_OUT_DIR}}"

cd "${{CODE_ROOT}}"
echo "[vs_bench] Launching method={method_slug} precision=${{VS_BENCH_AMP_DTYPE}}"
{train_entrypoint}
"""


def build_vs_bench_bundle(
    output_tar_gz: Union[str, Path],
    method_dir: Optional[Union[str, Path]] = None,
    method_slug: str = "vs_bench_shared",
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    train_entrypoint: str = "python3 -m tools.vs_bench.metrics --help",
    drive_output_dir: str = "/content/drive/MyDrive/CTU_P_Runs_202612/vs_bench_shared",
    include_colab_ops_scripts: bool = True,
    workspace_root: Union[str, Path] = WORKSPACE_ROOT,
) -> Dict[str, Any]:
    """Build a deterministic, reproducible `.tar.gz` bundle containing `vs_bench` + method + manifest.

    Guarantees identical SHA256 across repeated invocations when file contents do not
    change (CASE-019) and rejects any symlink escaping `workspace_root` (CASE-005).
    """
    ws_root = Path(os.path.realpath(str(workspace_root)))
    out_p = contained_path(ws_root, output_tar_gz)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    vs_bench_dir = contained_path(ws_root, Path(__file__).resolve().parent)
    entries: List[Tuple[Path, str, bool]] = []

    # Always ensure `tools/__init__.py` placeholder exists inside bundle for `python3 -m tools.vs_bench...`
    synthetic_files: List[Tuple[str, bytes, int]] = [
        ("tools/__init__.py", b'"""CTU_P tools namespace."""\n', 0o644),
    ]

    entries.extend(_collect_safe_dir_entries(vs_bench_dir, "tools/vs_bench", ws_root))

    if method_dir is not None:
        m_dir = contained_path(ws_root, method_dir)
        if not m_dir.is_dir():
            raise FileNotFoundError(f"method_dir does not exist: {m_dir}")
        if m_dir != vs_bench_dir:
            entries.extend(_collect_safe_dir_entries(m_dir, f"tools/{m_dir.name}", ws_root))

    manifest_sha = ""
    if manifest_path is not None and Path(manifest_path).is_file():
        m_file = contained_path(ws_root, manifest_path)
        manifest_sha = sha256_file(m_file)
        entries.append((m_file, "manifests/ctup_cohort_manifest.json", m_file.is_symlink()))

    if include_colab_ops_scripts and COLAB_OPS_SCRIPTS_DIR.is_dir():
        for helper_name in ("atomic_checkpoint.py", "bootstrap_and_stage.sh"):
            hp = COLAB_OPS_SCRIPTS_DIR / helper_name
            if hp.is_file():
                hp_safe = contained_path(ws_root, hp)
                entries.append((hp_safe, f"colab_ops/{helper_name}", hp.is_symlink()))

    runner_sh = render_vm_slot_runner_script(
        method_slug=method_slug,
        train_entrypoint=train_entrypoint,
        drive_output_dir=drive_output_dir,
    ).encode("utf-8")
    synthetic_files.append(("run_colab_slot.sh", runner_sh, 0o755))

    entries.sort(key=lambda item: item[1])
    materialized_symlinks = [arc for _, arc, was_sym in entries if was_sym]

    bundle_meta_preview = {
        "method_slug": method_slug,
        "manifest_sha256": manifest_sha,
        "drive_output_dir": drive_output_dir,
        "files": sorted([arc for _, arc, _ in entries] + [arc for arc, _, _ in synthetic_files]),
    }
    synthetic_files.append(
        (
            "bundle_manifest.json",
            json.dumps(bundle_meta_preview, indent=2, sort_keys=True).encode("utf-8"),
            0o644,
        )
    )
    synthetic_files.sort(key=lambda item: item[0])

    # Merge disk entries & synthetic files in strict lexicographic order of archive path
    combined: List[Tuple[str, bytes, int]] = []
    for disk_p, arc, _ in entries:
        mode = 0o755 if os.access(disk_p, os.X_OK) else 0o644
        combined.append((arc, disk_p.read_bytes(), mode))
    for arc, raw_b, mode in synthetic_files:
        combined.append((arc, raw_b, mode))
    combined.sort(key=lambda item: item[0])

    # Deduplicate archive names keeping last synthetic override if any
    dedup_map: Dict[str, Tuple[bytes, int]] = {}
    for arc, raw_b, mode in combined:
        dedup_map[arc] = (raw_b, mode)

    with out_p.open("wb") as raw_f:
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

    return {
        "archive": str(out_p),
        "bytes": out_p.stat().st_size,
        "sha256": sha256_file(out_p),
        "manifest_sha256": manifest_sha,
        "file_count": len(dedup_map),
        "materialized_symlinks": materialized_symlinks,
    }


def resolve_profile_alias(alias: str) -> str:
    """Map a public neutral alias (e.g. ``ultra_a``) to the private local Colab profile name.

    The mapping is read from the JSON in env ``CTUP_COLAB_PROFILE_MAP`` or from the untracked
    file ``~/.config/ctup/colab_profiles.json``; real account names never live in the repository.
    Unknown aliases are returned unchanged.
    """
    raw = os.environ.get("CTUP_COLAB_PROFILE_MAP", "")
    mapping: Dict[str, str] = {}
    try:
        if raw.strip():
            mapping = json.loads(raw)
        else:
            cfg = Path.home() / ".config" / "ctup" / "colab_profiles.json"
            if cfg.is_file():
                mapping = json.loads(cfg.read_text())
    except (ValueError, OSError):
        mapping = {}
    return str(mapping.get(alias, alias))


def _run_colab_profile(
    profile: str,
    cli_args: Sequence[str],
    timeout: int = 120,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> str:
    exec_fn = runner if runner is not None else subprocess.run
    res = exec_fn(
        ["colab-profile", resolve_profile_alias(profile), *cli_args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = scrub_secrets((res.stdout or "") + (res.stderr or ""))
    if res.returncode != 0:
        raise RuntimeError(
            f"colab-profile {profile} {' '.join(cli_args[:2])} failed (rc={res.returncode}):\n{out[-1500:]}"
        )
    return out


def exec_remote_python(
    profile: str,
    session: str,
    python_code: str,
    timeout: int = 120,
    scratch_dir: Union[str, Path] = DEFAULT_SCRATCH_DIR,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> str:
    """Execute Python snippet on Colab VM via `--file` keeping temp script strictly inside workspace."""
    safe_scratch = contained_path(WORKSPACE_ROOT, scratch_dir)
    safe_scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix=".colab_exec_",
        suffix=".py",
        dir=str(safe_scratch),
        delete=False,
        encoding="utf-8",
    ) as tf:
        tf.write(python_code)
        script_path = Path(tf.name)
    try:
        return _run_colab_profile(
            profile,
            ["exec", "--session", session, "--file", str(script_path), "--timeout", str(timeout)],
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
    remote_cwd: str = "/content/ctup_work/code",
    timeout: int = 300,
    background_log: Optional[str] = None,
    scratch_dir: Union[str, Path] = DEFAULT_SCRATCH_DIR,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> str:
    """Execute a command on Colab VM via `subprocess` file-child context (`__file__` defined, CASE-016)."""
    if background_log:
        launcher_code = f"""
import pathlib, subprocess
log_p = pathlib.Path({background_log!r})
log_p.parent.mkdir(parents=True, exist_ok=True)
with log_p.open("ab") as lf:
    p = subprocess.Popen({list(remote_cmd)!r}, cwd={remote_cwd!r}, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
pid_p = log_p.with_suffix(".pid")
pid_p.write_text(str(p.pid))
print("FILE_CHILD_BG_PID", p.pid)
"""
    else:
        launcher_code = f"""
import subprocess, sys
r = subprocess.run({list(remote_cmd)!r}, cwd={remote_cwd!r}, capture_output=True, text=True)
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr)
print("FILE_CHILD_RC", r.returncode)
if r.returncode != 0:
    raise SystemExit(r.returncode)
"""
    return exec_remote_python(
        profile=profile,
        session=session,
        python_code=launcher_code,
        timeout=timeout,
        scratch_dir=scratch_dir,
        runner=runner,
    )


def upload_bundle_to_colab(
    profile: str,
    session: str,
    local_archive: Union[str, Path],
    remote_dir: str = "/content/ctup_work/code",
    extract: bool = True,
    chunk_bytes: int = CHUNK_BYTES,
    scratch_dir: Union[str, Path] = DEFAULT_SCRATCH_DIR,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Upload bundle to Colab VM (16 MiB chunked if large) with SHA256 & safe extraction verification."""
    local_p = contained_path(WORKSPACE_ROOT, local_archive)
    safe_scratch = contained_path(WORKSPACE_ROOT, scratch_dir)
    safe_scratch.mkdir(parents=True, exist_ok=True)

    remote_dir = remote_dir.rstrip("/")
    remote_filename = local_p.name
    remote_path = f"{remote_dir}/{remote_filename}"
    expected_sha = sha256_file(local_p)
    total_bytes = local_p.stat().st_size

    # CASE-006: preflight remote mkdir
    mk_out = exec_remote_python(
        profile,
        session,
        f"from pathlib import Path\nPath({remote_dir!r}).mkdir(parents=True, exist_ok=True)\nprint('MKDIR_OK')\n",
        timeout=30,
        scratch_dir=safe_scratch,
        runner=runner,
    )
    if "MKDIR_OK" not in mk_out:
        raise RuntimeError(f"Remote mkdir preflight failed: {mk_out}")

    num_chunks = 1
    if total_bytes <= chunk_bytes:
        _run_colab_profile(
            profile,
            ["upload", str(local_p), remote_path, "--session", session],
            timeout=180,
            runner=runner,
        )
    else:
        parts_meta: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix=".vs_parts_", dir=str(safe_scratch)) as part_dir:
            with local_p.open("rb") as src:
                idx = 0
                while block := src.read(chunk_bytes):
                    part_name = f"{remote_filename}.part{idx:03d}"
                    part_local = Path(part_dir) / part_name
                    part_local.write_bytes(block)
                    part_sha = sha256_bytes(block)
                    _run_colab_profile(
                        profile,
                        ["upload", str(part_local), f"{remote_dir}/{part_name}", "--session", session],
                        timeout=180,
                        runner=runner,
                    )
                    parts_meta.append({"name": part_name, "bytes": len(block), "sha256": part_sha})
                    idx += 1
        num_chunks = len(parts_meta)

        assemble_py = f"""
import hashlib
from pathlib import Path
root = Path({remote_dir!r})
parts = {parts_meta!r}
dst_path = root / {remote_filename!r}
h = hashlib.sha256()
with dst_path.open("wb") as out_f:
    for p in parts:
        pf = root / p["name"]
        b = pf.read_bytes()
        assert len(b) == p["bytes"], f"Size mismatch {{p['name']}}"
        assert hashlib.sha256(b).hexdigest() == p["sha256"], f"SHA mismatch {{p['name']}}"
        out_f.write(b)
        h.update(b)
        pf.unlink()
assert h.hexdigest() == {expected_sha!r}, "Reassembled SHA mismatch"
print("ASSEMBLE_VERIFIED", h.hexdigest())
"""
        asm_out = exec_remote_python(
            profile, session, assemble_py, timeout=120, scratch_dir=safe_scratch, runner=runner
        )
        if "ASSEMBLE_VERIFIED" not in asm_out:
            raise RuntimeError(f"Chunked assembly failed: {asm_out}")

    verify_py = f"""
import hashlib, tarfile
from pathlib import Path
p = Path({remote_path!r})
h = hashlib.sha256()
with p.open("rb") as f:
    while chunk := f.read(4 * 1024 * 1024):
        h.update(chunk)
assert h.hexdigest() == {expected_sha!r}, f"Remote SHA mismatch: {{h.hexdigest()}}"
if {extract!r}:
    dest = Path({remote_dir!r})
    with tarfile.open(p, "r:gz") as tf:
        for m in tf.getmembers():
            assert not m.issym() and not m.islnk(), f"Unsafe link in archive: {{m.name}}"
            resolved = (dest / m.name).resolve()
            resolved.relative_to(dest.resolve())
        tf.extractall(dest)
print("REMOTE_BUNDLE_VERIFIED", h.hexdigest())
"""
    ver_out = exec_remote_python(
        profile, session, verify_py, timeout=120, scratch_dir=safe_scratch, runner=runner
    )
    if "REMOTE_BUNDLE_VERIFIED" not in ver_out:
        raise RuntimeError(f"Remote bundle verification failed: {ver_out}")

    return {
        "profile": profile,
        "session": session,
        "remote_path": remote_path,
        "remote_dir": remote_dir,
        "bytes": total_bytes,
        "chunks": num_chunks,
        "sha256": expected_sha,
        "extracted": extract,
    }


def plan_parallel_3slots(
    method_slugs: Sequence[str] = ("m1", "m2", "m3"),
    timestamp_tag: str = "20261216",
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    active_slots: Sequence[ColabSlotSpec] = ACTIVE_PARALLEL_SLOTS,
) -> Dict[str, Any]:
    """Build the 3-method Colab dispatch plan across active authorized profiles (#105/#107).

    With 2 active Colab Ultra accounts (`ultra_a`, `ultra_b` after `ultra_c`
    was released), Methods 1 & 2 run in parallel (`wave=1`) and Method 3 runs sequentially
    on the first freed account (`wave=2`), all sharing identical `manifest_sha256` and isolated
    Drive output directories.
    """
    if len(method_slugs) != 3:
        raise ValueError(f"Expected exactly 3 method slugs for 3 methods, got {method_slugs}")
    if not active_slots:
        raise ValueError("active_slots must contain at least 1 ColabSlotSpec")
    m_sha = sha256_file(manifest_path) if Path(manifest_path).is_file() else ""

    slots_out = []
    for idx, slug in enumerate(method_slugs):
        spec = active_slots[idx % len(active_slots)]
        wave = (idx // len(active_slots)) + 1
        sess = spec.session_name(slug, f"{timestamp_tag}-w{wave}")
        d_out = spec.drive_output_dir(slug)
        slots_out.append(
            {
                "method_order": idx + 1,
                "wave": wave,
                "slot": spec.slot_id,
                "profile": spec.profile,
                "gmail": spec.email_hint,
                "method_slug": slug,
                "session": sess,
                "drive_output_dir": d_out,
                "local_audit_dir": f"audit/runs_202612/{slug}_{spec.profile}",
                "pack_and_sync_cmd": (
                    f"python3 -m tools.vs_bench.colab_sync sync "
                    f"--profile {spec.profile} --session {sess} --method-slug {slug}"
                ),
            }
        )
    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": m_sha,
        "drive_nckh_source": DRIVE_NCKH_SHORTCUT,
        "active_profiles": [s.profile for s in active_slots],
        "slots": slots_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CTU_P vs_bench Colab packager & 3-slot sync CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Build deterministic .tar.gz bundle for Colab")
    p_pack.add_argument("--output", required=True, type=Path)
    p_pack.add_argument("--method-dir", type=Path, default=None)
    p_pack.add_argument("--method-slug", default="vs_bench_shared")
    p_pack.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_pack.add_argument("--entrypoint", default="python3 -m tools.vs_bench.metrics --help")
    p_pack.add_argument(
        "--drive-out", default="/content/drive/MyDrive/CTU_P_Runs_202612/vs_bench_shared"
    )

    p_sync = sub.add_parser("sync", help="Pack, upload, extract & SHA256-verify bundle on Colab")
    p_sync.add_argument("--profile", required=True)
    p_sync.add_argument("--session", required=True)
    p_sync.add_argument("--method-dir", type=Path, default=None)
    p_sync.add_argument("--method-slug", default="vs_bench_shared")
    p_sync.add_argument("--remote-dir", default="/content/ctup_work/code")
    p_sync.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_sync.add_argument("--entrypoint", default="python3 -m tools.vs_bench.metrics --help")

    p_plan = sub.add_parser("plan-3slots", help="Print 3-account parallel Colab dispatch matrix")
    p_plan.add_argument("--methods", nargs=3, default=["m1", "m2", "m3"])
    p_plan.add_argument("--timestamp", default="20261216")

    args = parser.parse_args(argv)
    if args.cmd == "pack":
        meta = build_vs_bench_bundle(
            output_tar_gz=args.output,
            method_dir=args.method_dir,
            method_slug=args.method_slug,
            manifest_path=args.manifest,
            train_entrypoint=args.entrypoint,
            drive_output_dir=args.drive_out,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "sync":
        DEFAULT_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        archive_p = DEFAULT_SCRATCH_DIR / f"{args.method_slug}_bundle.tar.gz"
        try:
            pack_meta = build_vs_bench_bundle(
                output_tar_gz=archive_p,
                method_dir=args.method_dir,
                method_slug=args.method_slug,
                manifest_path=args.manifest,
                train_entrypoint=args.entrypoint,
                drive_output_dir=f"/content/drive/MyDrive/CTU_P_Runs_202612/{args.method_slug}_{args.profile}",
            )
            up_meta = upload_bundle_to_colab(
                profile=args.profile,
                session=args.session,
                local_archive=archive_p,
                remote_dir=args.remote_dir,
                extract=True,
            )
            print(json.dumps({"pack": pack_meta, "upload": up_meta}, indent=2))
        finally:
            if archive_p.exists():
                archive_p.unlink()
        return 0

    if args.cmd == "plan-3slots":
        plan = plan_parallel_3slots(method_slugs=args.methods, timestamp_tag=args.timestamp)
        print(json.dumps(plan, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
