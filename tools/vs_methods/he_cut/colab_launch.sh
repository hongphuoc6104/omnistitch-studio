#!/usr/bin/env bash
# Idempotent, resumable Colab launcher for HE-CUT (THÔ -> H&E) training.
#
# Runs VM-side on a Google Colab GPU runtime (ctup-gpu-*).
# Stages:
#   data     : unzip Drive Nckh/{4X,10X}_SORTED.zip -> /content/local_clinical_data,
#              ensure Python deps without clobbering CUDA torch (no bank build yet).
#   prepare  : data + untar code bundle (omnistitch-studio/tools + ctup_cohort_manifest.json)
#              + build memmap patch bank.
#   pairbank : data + untar code bundle + build Phase-2 registered serial-pair bank
#              (`python -m tools.vs_methods.he_cut.paired_bank`) once per mag into BANK_DIR.
#   train    : untar code bundle (if present), verify patch bank & Drive output dir,
#              launch `python3 -u -m <ENTRY>` via nohup with auto-resume, Drive lock,
#              and atomic log mirroring to Google Drive.
#   all      : prepare + train (default; pass --with-pairbank to also build pairbank).
#
# Safety invariants:
# - Never uses pkill/killall; duplicate launch guard inspects only RUN_DIR/train.pid.
# - Never modifies Drive Nckh source data (read-only unzip directly from Drive zip).
# - Never prints tokens, cookies, emails, or OAuth URLs.

set -euo pipefail

MAG=""
RUN_NAME=""
ENTRY="tools.vs_methods.he_cut.train"
STAGE="all"
DRIVE_NCKH="${CTUP_DRIVE_NCKH:-}"
NCKH_FOLDER_ID="${CTUP_NCKH_FOLDER_ID:-}"
NCKH_ZIP_ID_4X="${CTUP_NCKH_ZIP_ID_4X:-}"
NCKH_ZIP_ID_10X="${CTUP_NCKH_ZIP_ID_10X:-}"
LOCAL_DATA="/content/local_clinical_data"
CODE_ROOT="/content/ctup_he_cut"
BUNDLE="/content/ctup_he_cut_bundle.tar.gz"
BANK_DIR=""
RUN_DIR=""
DRIVE_ROOT="/content/drive/MyDrive/CTU_P_Runs_202612/he_cut"
DRIVE_DIR=""
DRIVE_MOUNTED="0"
BATCH="auto"
ITERS="100000"
MILESTONE_EVERY="5000"
PANEL_EVERY="1000"
CKPT_EVERY="1000"
EVAL_EVERY="5000"
WORKERS="4"
CROP=""
BANK_CROP=""
TRAIN_TARGET="20000"
VAL_TARGET="600"
PAIR_TARGET="12000"
WITH_PAIRBANK="0"
CLEANUP_RAW="0"
REBUILD_BANK="0"
REBUILD_PAIRBANK="0"
FORCE_LOCK="0"
LOCK_TTL="600"
EXTRA_BANK_ARGS=""
EXTRA_PAIRBANK_ARGS=""
EXTRA_TRAIN_ARGS=""
PASSTHROUGH_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash colab_launch.sh --mag {4X|10X} [options] [-- extra trainer flags...]

Options:
  --mag <4X|10X>          Magnification cohort (required)
  --run-name <name>       Run name (default: he_cut_4x_v1 or he_cut_10x_v1)
  --entry <module>        Python entry module (default: tools.vs_methods.he_cut.train;
                          e.g. tools.vs_methods.he_cut.train_unsb)
  --stage <data|prepare|pairbank|train|all>  Pipeline stage (default: all)
  --drive-nckh <dir>      Mounted Drive Nckh shortcut dir
  --local-data <dir>      Local SSD data staging root (default: /content/local_clinical_data)
  --code-root <dir>       Code extraction root (default: /content/ctup_he_cut)
  --bundle <tar.gz>       Code+manifest tarball path (default: /content/ctup_he_cut_bundle.tar.gz)
  --bank-dir <dir>        Patch bank directory (default: /content/he_cut_bank/<MAG>)
  --run-dir <dir>         Local SSD run directory (default: /content/he_cut_runs/<RUN_NAME>)
  --drive-dir <dir>       Drive run output dir (default: /content/drive/MyDrive/CTU_P_Runs_202612/he_cut/<RUN_NAME>)
  --batch <auto|int>      Batch size (default: auto -> 16 H100/A100-80G, 12 A100-40G, 8 L4)
  --iters <int>           Total iterations (default: 100000)
  --milestone-every <int> Save g_ema_XXXXXX.pth milestone every N iters (default: 5000 per #44)
  --panel-every <int>     Save visual panel every N iters (default: 1000 per #135)
  --ckpt-every <int>      Save last.pth checkpoint every N iters (default: 1000 per #135)
  --eval-every <int>      Run KID evaluation every N iters (default: 5000)
  --workers <int>         DataLoader workers (default: 4)
  --crop <int>            Training crop size (default: 384 for 4X, 256 for 10X)
  --bank-crop <int>       Patch bank native crop size (default: 512 for 4X, 384 for 10X)
  --train-target <int>    Target train crops per domain (default: 20000)
  --val-target <int>      Target val crops per domain (default: 600)
  --pair-target <int>     Target registered pair crops for pairbank (default: 12000)
  --with-pairbank         Also build Phase-2 registered pair bank during prepare/all
  --cleanup-raw           Remove /content/local_clinical_data/<MAG> after bank(s) built to free disk
  --rebuild-bank          Force rebuilding patch bank even if sentinel exists
  --rebuild-pairbank      Force rebuilding paired bank even if sentinel exists
  --force-lock            Override an active Drive .run_lock.json (use only if prior VM is confirmed dead)
  --lock-ttl <sec>        Stale timeout for Drive .run_lock.json (default: 600s)
  --extra-bank-args <str> Extra space-separated CLI flags passed to patch_bank.py
  --extra-pairbank-args <str> Extra space-separated CLI flags passed to paired_bank.py
  --extra-train-args <str> Extra space-separated CLI flags passed to entry module
  -- ...                  Additional passthrough flags forwarded verbatim to entry module
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mag) MAG="${2^^}"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --entry) ENTRY="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --drive-nckh) DRIVE_NCKH="$2"; shift 2 ;;
    --local-data) LOCAL_DATA="$2"; shift 2 ;;
    --code-root) CODE_ROOT="$2"; shift 2 ;;
    --bundle) BUNDLE="$2"; shift 2 ;;
    --bank-dir) BANK_DIR="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --drive-dir) DRIVE_DIR="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --milestone-every) MILESTONE_EVERY="$2"; shift 2 ;;
    --panel-every) PANEL_EVERY="$2"; shift 2 ;;
    --ckpt-every) CKPT_EVERY="$2"; shift 2 ;;
    --eval-every) EVAL_EVERY="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --crop) CROP="$2"; shift 2 ;;
    --bank-crop) BANK_CROP="$2"; shift 2 ;;
    --train-target) TRAIN_TARGET="$2"; shift 2 ;;
    --val-target) VAL_TARGET="$2"; shift 2 ;;
    --pair-target) PAIR_TARGET="$2"; shift 2 ;;
    --with-pairbank) WITH_PAIRBANK="1"; shift 1 ;;
    --cleanup-raw) CLEANUP_RAW="1"; shift 1 ;;
    --rebuild-bank) REBUILD_BANK="1"; shift 1 ;;
    --rebuild-pairbank) REBUILD_PAIRBANK="1"; shift 1 ;;
    --force-lock) FORCE_LOCK="1"; shift 1 ;;
    --lock-ttl) LOCK_TTL="$2"; shift 2 ;;
    --extra-bank-args) EXTRA_BANK_ARGS="$2"; shift 2 ;;
    --extra-pairbank-args) EXTRA_PAIRBANK_ARGS="$2"; shift 2 ;;
    --extra-train-args) EXTRA_TRAIN_ARGS="$2"; shift 2 ;;
    --) shift; PASSTHROUGH_ARGS+=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[error] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$MAG" != "4X" && "$MAG" != "10X" ]]; then
  echo "[error] --mag must be 4X or 10X (got: '${MAG}')" >&2
  exit 2
fi
if [[ "$STAGE" != "data" && "$STAGE" != "prepare" && "$STAGE" != "pairbank" && "$STAGE" != "train" && "$STAGE" != "all" ]]; then
  echo "[error] --stage must be data, prepare, pairbank, train, or all (got: '${STAGE}')" >&2
  exit 2
fi

MAG_LOWER="${MAG,,}"
if [[ -z "$RUN_NAME" ]]; then
  RUN_NAME="he_cut_${MAG_LOWER}_v1"
fi
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "[error] Unsafe --run-name: '${RUN_NAME}'" >&2
  exit 2
fi
if [[ ! "$ENTRY" =~ ^tools\.vs_methods\.he_cut\.[A-Za-z0-9_]+$ ]]; then
  echo "[error] --entry must be under tools.vs_methods.he_cut.* (got: '${ENTRY}')" >&2
  exit 2
fi

if [[ "$MAG" == "4X" ]]; then
  [[ -z "$CROP" ]] && CROP="384"
  [[ -z "$BANK_CROP" ]] && BANK_CROP="512"
else
  [[ -z "$CROP" ]] && CROP="256"
  [[ -z "$BANK_CROP" ]] && BANK_CROP="384"
fi

[[ -z "$BANK_DIR" ]] && BANK_DIR="/content/he_cut_bank/${MAG}"
[[ -z "$RUN_DIR" ]] && RUN_DIR="/content/he_cut_runs/${RUN_NAME}"
if [[ -d "/content/drive/MyDrive" ]]; then
  DRIVE_MOUNTED="1"
  [[ -z "$DRIVE_DIR" ]] && DRIVE_DIR="${DRIVE_ROOT}/${RUN_NAME}"
else
  DRIVE_MOUNTED="0"
  DRIVE_DIR=""
fi

MANIFEST_PATH="${CODE_ROOT}/docs_nckh/research/data-miner/ctup_cohort_manifest.json"
STUDIO_DIR="${CODE_ROOT}/omnistitch-studio"

log() {
  printf '[he_cut %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

detect_batch_size() {
  if [[ "$BATCH" != "auto" ]]; then
    echo "$BATCH"
    return
  fi
  local mem_mib="0"
  if command -v nvidia-smi >/dev/null 2>&1; then
    mem_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9' || echo 0)"
  fi
  if [[ "${mem_mib:-0}" -ge 70000 ]]; then
    echo "16"
  elif [[ "${mem_mib:-0}" -ge 38000 ]]; then
    echo "12"
  else
    echo "8"
  fi
}

extract_code_bundle() {
  local entry_rel="${ENTRY//./\/}.py"
  if [[ -f "$BUNDLE" ]]; then
    local cur_sha prev_sha=""
    cur_sha="$(sha256sum "$BUNDLE" | awk '{print $1}')"
    if [[ -f "${CODE_ROOT}/.bundle_sha256" ]]; then
      prev_sha="$(cat "${CODE_ROOT}/.bundle_sha256" 2>/dev/null || true)"
    fi
    if [[ "$cur_sha" == "$prev_sha" ]] \
      && [[ -f "${STUDIO_DIR}/tools/vs_methods/he_cut/patch_bank.py" ]] \
      && [[ -f "${STUDIO_DIR}/${entry_rel}" ]] \
      && [[ -f "${MANIFEST_PATH}" ]]; then
      log "Code bundle already extracted at ${CODE_ROOT} (sha=${cur_sha:0:12}); skipping re-extract"
    else
      log "Extracting code bundle ${BUNDLE} -> ${CODE_ROOT} (sha=${cur_sha:0:12})"
      mkdir -p "$CODE_ROOT"
      tar -xzf "$BUNDLE" -C "$CODE_ROOT"
      rm -rf "${STUDIO_DIR}/tools/vs_methods/he_cut/__pycache__" "${STUDIO_DIR}/tools/vs_bench/__pycache__"
      printf '%s\n' "$cur_sha" > "${CODE_ROOT}/.bundle_sha256"
    fi
  else
    log "Bundle ${BUNDLE} not present; using existing code tree at ${CODE_ROOT}"
  fi
  for req in \
    "${STUDIO_DIR}/tools/vs_methods/he_cut/patch_bank.py" \
    "${STUDIO_DIR}/${entry_rel}" \
    "${MANIFEST_PATH}"; do
    if [[ ! -f "$req" ]]; then
      echo "[error] Required code/manifest file missing: ${req}" >&2
      exit 1
    fi
  done
}

ensure_python_deps() {
  log "Checking Python dependencies (preserving existing CUDA PyTorch)"
  local missing
  missing="$(python3 - <<'PY'
import importlib.util
pkgs = [
    ("numpy", "numpy"),
    ("PIL", "Pillow"),
    ("cv2", "opencv-python-headless"),
    ("tifffile", "tifffile"),
    ("torchvision", "torchvision"),
    ("gdown", "gdown"),
]
need = [pip_name for mod, pip_name in pkgs if importlib.util.find_spec(mod) is None]
print(" ".join(need))
PY
)"
  if [[ -n "$missing" ]]; then
    log "Installing missing packages: ${missing}"
    # shellcheck disable=SC2086
    python3 -m pip install --quiet --no-cache-dir $missing
  else
    log "All required Python packages already installed"
  fi

  python3 - <<'PY'
import torch, torchvision, cv2, tifffile, PIL, numpy
print(
    f"[env] torch={torch.__version__} torchvision={torchvision.__version__} "
    f"cuda={torch.cuda.is_available()} "
    f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
    f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}"
)
PY
}

stage_drive_data() {
  local sentinel="${LOCAL_DATA}/.unzip_${MAG}_ok"
  if [[ -z "$DRIVE_NCKH" ]]; then
    for cand_dir in /content/drive/MyDrive/Nckh /content/drive/.shortcut-targets-by-id/*/Nckh; do
      if [[ -d "$cand_dir" ]]; then
        DRIVE_NCKH="$cand_dir"
        break
      fi
    done
  fi
  local zip_path="${DRIVE_NCKH:-/content/drive/MyDrive/Nckh}/${MAG}_SORTED.zip"
  local downloaded_zip=""
  mkdir -p "$LOCAL_DATA"

  if [[ -f "$sentinel" ]] && { [[ -d "${LOCAL_DATA}/${MAG}" && -n "$(ls -A "${LOCAL_DATA}/${MAG}" 2>/dev/null)" ]] || [[ -d "${LOCAL_DATA}/${MAG}_SORTED" && -n "$(ls -A "${LOCAL_DATA}/${MAG}_SORTED" 2>/dev/null)" ]]; }; then
    log "Data already staged for ${MAG} at ${LOCAL_DATA} (sentinel present); skipping unzip"
    return 0
  fi

  log "Disk space before staging ${MAG}:"
  df -h /content

  if [[ -f "$zip_path" ]]; then
    log "Unzipping directly from mounted Drive ${zip_path} -> ${LOCAL_DATA} (zero /tmp copy)"
    unzip -q -o "$zip_path" -d "$LOCAL_DATA"
  else
    downloaded_zip="${LOCAL_DATA}/${MAG}_SORTED.zip"
    local file_id=""
    if [[ "$MAG" == "4X" ]]; then
      file_id="$NCKH_ZIP_ID_4X"
    else
      file_id="$NCKH_ZIP_ID_10X"
    fi
    log "Drive mount/shortcut unavailable; downloading ${MAG}_SORTED.zip via gdown (id=${file_id}) -> ${downloaded_zip}"
    python3 - "$file_id" "$NCKH_FOLDER_ID" "${MAG}_SORTED.zip" "$downloaded_zip" <<'PY'
import re, sys, urllib.request
from pathlib import Path
import gdown

file_id, folder_id, fname, out_path = sys.argv[1:5]
if not file_id:
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    html = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read().decode("utf-8", errors="ignore")
    for m in re.finditer(re.escape(fname), html):
        chunk = html[max(0, m.start() - 500):m.end() + 200]
        m_id = re.search(r'data-id="([A-Za-z0-9_-]{20,})"', chunk)
        if m_id:
            file_id = m_id.group(1)
            break
if not file_id:
    raise SystemExit(f"[error] Could not resolve Drive file id for {fname}")
out = gdown.download(id=file_id, output=out_path, quiet=False, fuzzy=True, resume=True)
if not out or not Path(out_path).is_file() or Path(out_path).stat().st_size < 1024 * 1024:
    raise SystemExit(f"[error] gdown download failed or file too small: {out_path}")
print(f"[gdown] downloaded {out_path} ({Path(out_path).stat().st_size / 1e9:.2f} GB)", flush=True)
PY
    log "Unzipping downloaded ${downloaded_zip} -> ${LOCAL_DATA}"
    unzip -q -o "$downloaded_zip" -d "$LOCAL_DATA"
    rm -f "$downloaded_zip"
    log "Removed temporary zip ${downloaded_zip}; disk space now:"
    df -h /content
  fi

  if [[ -d "${LOCAL_DATA}/${MAG}" && -n "$(ls -A "${LOCAL_DATA}/${MAG}" 2>/dev/null)" ]]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$sentinel"
    log "Staged ${MAG} into ${LOCAL_DATA}/${MAG}"
  elif [[ -d "${LOCAL_DATA}/${MAG}_SORTED" && -n "$(ls -A "${LOCAL_DATA}/${MAG}_SORTED" 2>/dev/null)" ]]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$sentinel"
    log "Staged ${MAG} into ${LOCAL_DATA}/${MAG}_SORTED"
  else
    echo "[error] Unzip completed but neither ${LOCAL_DATA}/${MAG} nor ${LOCAL_DATA}/${MAG}_SORTED has files" >&2
    exit 1
  fi
}

resolve_data_subdir() {
  if [[ -d "${LOCAL_DATA}/${MAG}" && -n "$(ls -A "${LOCAL_DATA}/${MAG}" 2>/dev/null)" ]]; then
    echo "${LOCAL_DATA}/${MAG}"
  elif [[ -d "${LOCAL_DATA}/${MAG}_SORTED" && -n "$(ls -A "${LOCAL_DATA}/${MAG}_SORTED" 2>/dev/null)" ]]; then
    echo "${LOCAL_DATA}/${MAG}_SORTED"
  else
    echo ""
  fi
}

bank_is_ready() {
  [[ -f "${BANK_DIR}/.bank_ready" ]] || return 1
  for f in train_tho.npy train_he.npy val_tho.npy val_he.npy train_meta.json val_meta.json; do
    [[ -s "${BANK_DIR}/${f}" ]] || return 1
  done
  return 0
}

build_patch_bank() {
  if [[ "$REBUILD_BANK" != "1" ]] && bank_is_ready; then
    log "Patch bank already ready at ${BANK_DIR}; skipping build"
    return 0
  fi

  local data_subdir
  data_subdir="$(resolve_data_subdir)"
  if [[ -z "$data_subdir" ]]; then
    echo "[error] Staged data directory missing for ${MAG} under ${LOCAL_DATA}" >&2
    exit 1
  fi

  mkdir -p "$BANK_DIR"
  rm -f "${BANK_DIR}/.bank_ready"
  log "Building ${MAG} patch bank from ${data_subdir} -> ${BANK_DIR} (crop=${BANK_CROP}, train=${TRAIN_TARGET}, val=${VAL_TARGET})"
  (
    cd "$STUDIO_DIR"
    BANK_CMD=(
      python3 -u -m tools.vs_methods.he_cut.patch_bank
      --data-root "$data_subdir"
      --out-dir "$BANK_DIR"
      --mag "$MAG"
      --crop "$BANK_CROP"
      --train-target "$TRAIN_TARGET"
      --val-target "$VAL_TARGET"
      --manifest "$MANIFEST_PATH"
    )
    if [[ -n "$EXTRA_BANK_ARGS" ]]; then
      # shellcheck disable=SC2206
      EXTRA_BANK_ARR=( $EXTRA_BANK_ARGS )
      BANK_CMD+=( "${EXTRA_BANK_ARR[@]}" )
    fi
    "${BANK_CMD[@]}"
  )

  for f in train_tho.npy train_he.npy val_tho.npy val_he.npy train_meta.json val_meta.json; do
    if [[ ! -s "${BANK_DIR}/${f}" ]]; then
      echo "[error] Expected patch bank artifact missing or empty: ${BANK_DIR}/${f}" >&2
      exit 1
    fi
  done
  date -u +%Y-%m-%dT%H:%M:%SZ > "${BANK_DIR}/.bank_ready"
  log "Patch bank ready at ${BANK_DIR}"

  if [[ "$DRIVE_MOUNTED" == "1" && -n "$DRIVE_DIR" ]]; then
    mkdir -p "${DRIVE_DIR}/bank_meta"
    cp -f "${BANK_DIR}/train_meta.json" "${DRIVE_DIR}/bank_meta/train_meta.json" || true
    cp -f "${BANK_DIR}/val_meta.json" "${DRIVE_DIR}/bank_meta/val_meta.json" || true
  fi
}

pairbank_is_ready() {
  [[ -f "${BANK_DIR}/.pairbank_ready" ]] || return 1
  for f in train_pair_tho.npy train_pair_he.npy train_pair_iou.npy train_pair_meta.json; do
    [[ -s "${BANK_DIR}/${f}" ]] || return 1
  done
  return 0
}

build_paired_bank() {
  if [[ "$REBUILD_PAIRBANK" != "1" ]] && pairbank_is_ready; then
    log "Phase-2 paired bank already ready at ${BANK_DIR}; skipping build"
    return 0
  fi

  if [[ ! -f "${STUDIO_DIR}/tools/vs_methods/he_cut/paired_bank.py" ]]; then
    echo "[error] paired_bank.py missing under ${STUDIO_DIR}/tools/vs_methods/he_cut/" >&2
    exit 1
  fi

  local data_subdir
  data_subdir="$(resolve_data_subdir)"
  if [[ -z "$data_subdir" ]]; then
    echo "[error] Staged data directory missing for ${MAG} under ${LOCAL_DATA}" >&2
    exit 1
  fi

  mkdir -p "$BANK_DIR"
  rm -f "${BANK_DIR}/.pairbank_ready"
  log "Building ${MAG} Phase-2 paired bank from ${data_subdir} -> ${BANK_DIR} (crop=${BANK_CROP}, target=${PAIR_TARGET})"
  (
    cd "$STUDIO_DIR"
    PAIR_CMD=(
      python3 -u -m tools.vs_methods.he_cut.paired_bank
      --data-root "$data_subdir"
      --out-dir "$BANK_DIR"
      --mag "$MAG"
      --split train
      --crop "$BANK_CROP"
      --target-crops "$PAIR_TARGET"
      --manifest "$MANIFEST_PATH"
    )
    if [[ -n "$EXTRA_PAIRBANK_ARGS" ]]; then
      # shellcheck disable=SC2206
      EXTRA_PAIR_ARR=( $EXTRA_PAIRBANK_ARGS )
      PAIR_CMD+=( "${EXTRA_PAIR_ARR[@]}" )
    fi
    "${PAIR_CMD[@]}"
  )

  for f in train_pair_tho.npy train_pair_he.npy train_pair_iou.npy train_pair_meta.json; do
    if [[ ! -s "${BANK_DIR}/${f}" ]]; then
      echo "[error] Expected paired bank artifact missing or empty: ${BANK_DIR}/${f}" >&2
      exit 1
    fi
  done
  date -u +%Y-%m-%dT%H:%M:%SZ > "${BANK_DIR}/.pairbank_ready"
  log "Phase-2 paired bank ready at ${BANK_DIR}"

  if [[ "$DRIVE_MOUNTED" == "1" && -n "$DRIVE_DIR" ]]; then
    mkdir -p "${DRIVE_DIR}/bank_meta"
    cp -f "${BANK_DIR}/train_pair_meta.json" "${DRIVE_DIR}/bank_meta/train_pair_meta.json" || true
  fi
}

is_train_running() {
  local pid_file="${RUN_DIR}/train.pid"
  [[ -f "$pid_file" ]] || return 1
  local pid
  pid="$(tr -dc '0-9' < "$pid_file" || true)"
  [[ -n "$pid" ]] || return 1
  if kill -0 "$pid" 2>/dev/null; then
    if [[ -r "/proc/${pid}/cmdline" ]]; then
      local cmdline
      cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
      if [[ "$cmdline" == *"${ENTRY}"* || "$cmdline" == *"_run_train_worker.sh"* ]] && [[ "$cmdline" == *"${RUN_DIR}"* ]]; then
        echo "$pid"
        return 0
      fi
    fi
  fi
  return 1
}

verify_drive_writable() {
  if [[ ! -d "/content/drive/MyDrive" ]]; then
    echo "[error] Google Drive is not mounted at /content/drive/MyDrive" >&2
    exit 1
  fi
  mkdir -p "${DRIVE_DIR}/panels"
  local probe="${DRIVE_DIR}/.write_probe.$$"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$probe"
  rm -f "$probe"
}

check_drive_lock() {
  local lock_file="${DRIVE_DIR}/.run_lock.json"
  if [[ "$FORCE_LOCK" == "1" ]]; then
    log "Lock check bypassed (--force-lock set) for ${RUN_NAME}"
    return 0
  fi
  if [[ ! -f "$lock_file" ]]; then
    return 0
  fi
  python3 - "$lock_file" "$LOCK_TTL" <<'PY'
import json, os, socket, sys, time
from pathlib import Path

lock_path = Path(sys.argv[1])
ttl = float(sys.argv[2])
try:
    data = json.loads(lock_path.read_text(encoding="utf-8"))
except Exception:
    # Corrupt or partial lock: fall back to file mtime
    age = time.time() - lock_path.stat().st_mtime
    if age < ttl:
        print(f"[lock] Unreadable recent lock ({age:.0f}s < {ttl:.0f}s): {lock_path}")
        sys.exit(10)
    print(f"[lock] Stale unreadable lock ({age:.0f}s >= {ttl:.0f}s); taking over.")
    sys.exit(0)

now = time.time()
hb = float(data.get("heartbeat_epoch") or lock_path.stat().st_mtime)
age = max(0.0, now - hb)
holder_host = str(data.get("host", ""))
holder_pid = int(data.get("pid") or 0)
my_host = socket.gethostname()

if holder_host == my_host and holder_pid > 0:
    try:
        os.kill(holder_pid, 0)
        print(f"[lock] Active local lock held by pid={holder_pid} on {holder_host} (age={age:.0f}s); skipping duplicate launch.")
        sys.exit(10)
    except ProcessLookupError:
        print(f"[lock] Dead local lock pid={holder_pid} on {holder_host}; taking over.")
        sys.exit(0)
    except PermissionError:
        print(f"[lock] Active local lock pid={holder_pid} on {holder_host}; skipping duplicate launch.")
        sys.exit(10)

if age < ttl:
    print(f"[lock] Active remote lock held by host={holder_host} pid={holder_pid} heartbeat={data.get('heartbeat_utc')} (age={age:.0f}s < {ttl:.0f}s); skipping duplicate launch.")
    sys.exit(10)

print(f"[lock] Stale lock from host={holder_host} (age={age:.0f}s >= {ttl:.0f}s); taking over and resuming.")
sys.exit(0)
PY
}

write_drive_lock() {
  local pid="$1"
  local lock_file="${DRIVE_DIR}/.run_lock.json"
  local tmp_file="${lock_file}.part.$$"
  python3 - "$tmp_file" "$RUN_NAME" "$MAG" "$ENTRY" "$pid" "$LOCK_TTL" <<'PY'
import json, socket, sys, time
from pathlib import Path
tmp, run_name, mag, entry, pid_s, ttl_s = sys.argv[1:7]
now = time.time()
payload = {
    "run": run_name,
    "mag": mag,
    "entry": entry,
    "host": socket.gethostname(),
    "pid": int(pid_s),
    "heartbeat_epoch": round(now, 3),
    "heartbeat_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
    "stale_after_s": int(ttl_s),
}
Path(tmp).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
  mv -f "$tmp_file" "$lock_file"
}

launch_training() {
  if ! bank_is_ready; then
    echo "[error] Patch bank not ready at ${BANK_DIR}; run --stage prepare or --stage all first" >&2
    exit 1
  fi
  mkdir -p "$RUN_DIR"

  local existing_pid=""
  if existing_pid="$(is_train_running)"; then
    log "Training already running for ${RUN_NAME} (pid=${existing_pid}); skipping duplicate launch"
    return 0
  fi

  if [[ "$DRIVE_MOUNTED" == "1" && -n "$DRIVE_DIR" ]]; then
    verify_drive_writable
    local lock_rc=0
    check_drive_lock || lock_rc=$?
    if [[ "$lock_rc" -eq 10 ]]; then
      log "Drive lock active for ${RUN_NAME}; refusing duplicate launch (use --force-lock only if prior VM is confirmed dead)."
      return 0
    elif [[ "$lock_rc" -ne 0 ]]; then
      echo "[error] Drive lock check failed with rc=${lock_rc}" >&2
      exit "$lock_rc"
    fi
    write_drive_lock "$$"
  else
    log "Google Drive not mounted (DRIVE_MOUNTED=0); saving checkpoints/logs locally under ${RUN_DIR}"
  fi

  local resolved_batch
  resolved_batch="$(detect_batch_size)"
  local worker_sh="${RUN_DIR}/_run_train_worker.sh"
  local stdout_log="${RUN_DIR}/train_stdout.log"

  local passthrough_quoted=""
  if [[ ${#PASSTHROUGH_ARGS[@]} -gt 0 ]]; then
    passthrough_quoted="$(printf ' %q' "${PASSTHROUGH_ARGS[@]}")"
  fi

  cat > "$worker_sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR=$(printf '%q' "$STUDIO_DIR")
RUN_DIR=$(printf '%q' "$RUN_DIR")
DRIVE_DIR=$(printf '%q' "$DRIVE_DIR")
DRIVE_MOUNTED=$(printf '%q' "$DRIVE_MOUNTED")
BANK_DIR=$(printf '%q' "$BANK_DIR")
MAG=$(printf '%q' "$MAG")
RUN_NAME=$(printf '%q' "$RUN_NAME")
ENTRY=$(printf '%q' "$ENTRY")
BATCH=$(printf '%q' "$resolved_batch")
ITERS=$(printf '%q' "$ITERS")
MILESTONE_EVERY=$(printf '%q' "$MILESTONE_EVERY")
PANEL_EVERY=$(printf '%q' "$PANEL_EVERY")
CKPT_EVERY=$(printf '%q' "$CKPT_EVERY")
EVAL_EVERY=$(printf '%q' "$EVAL_EVERY")
WORKERS=$(printf '%q' "$WORKERS")
CROP=$(printf '%q' "$CROP")
LOCK_TTL=$(printf '%q' "$LOCK_TTL")
EXTRA_ARGS=$(printf '%q' "$EXTRA_TRAIN_ARGS")
PASSTHROUGH_ARR=(${passthrough_quoted})

atomic_mirror() {
  local src="\$1"
  local dst="\$2"
  if [[ -f "\$src" ]]; then
    local tmp="\${dst}.part.\$\$"
    if cp -f "\$src" "\$tmp" 2>/dev/null; then
      mv -f "\$tmp" "\$dst" 2>/dev/null || rm -f "\$tmp"
    fi
  fi
}

refresh_drive_lock() {
  [[ "\$DRIVE_MOUNTED" == "1" && -n "\$DRIVE_DIR" ]] || return 0
  local pid="\${1:-0}"
  local lock_file="\${DRIVE_DIR}/.run_lock.json"
  local tmp_file="\${lock_file}.part.\$\$"
  python3 - "\$tmp_file" "\$RUN_NAME" "\$MAG" "\$ENTRY" "\$pid" "\$LOCK_TTL" 2>/dev/null <<'PY' || return 0
import json, socket, sys, time
from pathlib import Path
tmp, run_name, mag, entry, pid_s, ttl_s = sys.argv[1:7]
now = time.time()
payload = {
    "run": run_name,
    "mag": mag,
    "entry": entry,
    "host": socket.gethostname(),
    "pid": int(pid_s),
    "heartbeat_epoch": round(now, 3),
    "heartbeat_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
    "stale_after_s": int(ttl_s),
}
Path(tmp).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
  mv -f "\$tmp_file" "\$lock_file" 2>/dev/null || rm -f "\$tmp_file"
}

release_drive_lock() {
  [[ "\$DRIVE_MOUNTED" == "1" && -n "\$DRIVE_DIR" ]] || return 0
  local pid="\${1:-0}"
  local lock_file="\${DRIVE_DIR}/.run_lock.json"
  [[ -f "\$lock_file" ]] || return 0
  python3 - "\$lock_file" "\$pid" 2>/dev/null <<'PY' || true
import json, socket, sys
from pathlib import Path
lp = Path(sys.argv[1])
my_pid = int(sys.argv[2])
try:
    d = json.loads(lp.read_text(encoding="utf-8"))
except Exception:
    sys.exit(0)
if str(d.get("host", "")) == socket.gethostname() and int(d.get("pid") or -1) == my_pid:
    lp.unlink(missing_ok=True)
PY
}

sync_logs() {
  [[ "\$DRIVE_MOUNTED" == "1" && -n "\$DRIVE_DIR" ]] || return 0
  local pid="\${1:-0}"
  mkdir -p "\$DRIVE_DIR" 2>/dev/null || true
  for fname in log.jsonl eval.jsonl eval_ref.json train_stdout.log; do
    atomic_mirror "\${RUN_DIR}/\${fname}" "\${DRIVE_DIR}/\${fname}"
  done
  if [[ "\$pid" -gt 0 ]]; then
    refresh_drive_lock "\$pid"
  fi
}

cd "\$STUDIO_DIR"
export PYTHONUNBUFFERED=1

CMD=(
  python3 -u -m "\$ENTRY"
  --mag "\$MAG"
  --bank-dir "\$BANK_DIR"
  --run-dir "\$RUN_DIR"
  --drive-dir "\$DRIVE_DIR"
  --batch "\$BATCH"
  --iters "\$ITERS"
  --milestone-every "\$MILESTONE_EVERY"
  --panel-every "\$PANEL_EVERY"
  --ckpt-every "\$CKPT_EVERY"
  --eval-every "\$EVAL_EVERY"
  --crop "\$CROP"
  --workers "\$WORKERS"
)
if [[ -n "\$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=( \$EXTRA_ARGS )
  CMD+=( "\${EXTRA_ARR[@]}" )
fi
if [[ \${#PASSTHROUGH_ARR[@]} -gt 0 ]]; then
  CMD+=( "\${PASSTHROUGH_ARR[@]}" )
fi

printf '[worker %s] starting: %s\n' "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" "\${CMD[*]}"
"\${CMD[@]}" &
PY_PID=\$!
echo "\$PY_PID" > "\${RUN_DIR}/train_python.pid"
refresh_drive_lock "\$PY_PID"

# Periodic atomic log mirror & Drive lock heartbeat while training process is alive
(
  while kill -0 "\$PY_PID" 2>/dev/null; do
    sleep 60
    sync_logs "\$PY_PID"
  done
) &
SYNC_PID=\$!

set +e
wait "\$PY_PID"
RC=\$?
set -e

kill "\$SYNC_PID" 2>/dev/null || true
wait "\$SYNC_PID" 2>/dev/null || true
sync_logs 0
release_drive_lock "\$PY_PID"

EXIT_JSON="{\"run\":\"\${RUN_NAME}\",\"mag\":\"\${MAG}\",\"exit_code\":\${RC},\"finished_utc\":\"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}"
printf '%s\n' "\$EXIT_JSON" > "\${RUN_DIR}/exit_status.json"
if [[ "\$DRIVE_MOUNTED" == "1" && -n "\$DRIVE_DIR" ]]; then
  atomic_mirror "\${RUN_DIR}/exit_status.json" "\${DRIVE_DIR}/exit_status.json"
fi
printf '[worker %s] finished rc=%s\n' "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" "\$RC"
exit "\$RC"
EOF
  chmod +x "$worker_sh"

  log "Launching training via nohup (run=${RUN_NAME}, mag=${MAG}, batch=${resolved_batch}, iters=${ITERS}, drive_mounted=${DRIVE_MOUNTED})"
  nohup bash "$worker_sh" >> "$stdout_log" 2>&1 < /dev/null &
  local launcher_pid=$!
  echo "$launcher_pid" > "${RUN_DIR}/train.pid"

  sleep 2
  if ! kill -0 "$launcher_pid" 2>/dev/null; then
    echo "[error] Training worker exited immediately; tail of ${stdout_log}:" >&2
    tail -n 40 "$stdout_log" >&2 || true
    exit 1
  fi

  if [[ "$DRIVE_MOUNTED" == "1" && -n "$DRIVE_DIR" ]]; then
    cp -f "$stdout_log" "${DRIVE_DIR}/train_stdout.log" 2>/dev/null || true
  fi
  log "LAUNCHED run=${RUN_NAME} mag=${MAG} batch=${resolved_batch} pid=${launcher_pid} run_dir=${RUN_DIR} drive_dir=${DRIVE_DIR:-none}"
}

# --- Main flow ---
ensure_python_deps

if [[ "$STAGE" != "data" ]]; then
  extract_code_bundle
fi

if [[ "$STAGE" == "data" ]]; then
  stage_drive_data
fi

if [[ "$STAGE" == "pairbank" ]]; then
  stage_drive_data
  build_paired_bank
fi

if [[ "$STAGE" == "prepare" || "$STAGE" == "all" ]]; then
  stage_drive_data
  build_patch_bank
  if [[ "$WITH_PAIRBANK" == "1" ]]; then
    build_paired_bank
  fi
  if [[ "$CLEANUP_RAW" == "1" ]]; then
    raw_dir="$(resolve_data_subdir)"
    if [[ -n "$raw_dir" && "$raw_dir" == "${LOCAL_DATA}/"* ]]; then
      log "Cleaning up raw staged directory ${raw_dir} (--cleanup-raw)"
      rm -rf "$raw_dir" "${LOCAL_DATA}/.unzip_${MAG}_ok"
      df -h /content
    fi
  fi
fi

if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  launch_training
fi

log "Stage '${STAGE}' finished cleanly for ${RUN_NAME} (${MAG})."
