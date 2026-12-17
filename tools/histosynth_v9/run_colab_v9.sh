#!/usr/bin/env bash
# ==============================================================================
# CTU-HistoSynth v9.0 — Clean-Slate Google Colab A100 Launcher
#
# Mounts/verifies /content/drive/MyDrive/CTU_P_HistoSynth_v90 (isolated from any
# legacy v70/v80 directories), stages 4X_SORTED & 10X_SORTED onto local Colab
# SSD (/content/local_clinical_data), and launches python3 -u trainer.py.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DRIVE_MOUNT="${DRIVE_MOUNT:-/content/drive}"
DRIVE_ROOT="${DRIVE_ROOT:-${DRIVE_MOUNT}/MyDrive}"
DRIVE_V9_DIR="${DRIVE_V9_DIR:-${DRIVE_ROOT}/CTU_P_HistoSynth_v90}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/local_clinical_data}"
OUTPUT_DIR="${OUTPUT_DIR:-${DRIVE_V9_DIR}/runs/histosynth_v90_native}"

# 1. Mount Google Drive if running inside Colab and not yet mounted
if [[ ! -d "${DRIVE_ROOT}" ]]; then
    if python3 -c "import google.colab" >/dev/null 2>&1; then
        echo "[HistoSynth v9.0] Mounting Google Drive at ${DRIVE_MOUNT}..."
        python3 -c "from google.colab import drive; drive.mount('${DRIVE_MOUNT}')"
    else
        echo "[HistoSynth v9.0] ERROR: Drive directory not found: ${DRIVE_ROOT}" >&2
        exit 1
    fi
fi

# 2. Verify isolated v9.0 workspace on Drive (never touches v70/v80)
mkdir -p "${DRIVE_V9_DIR}" "${OUTPUT_DIR}" "${LOCAL_DATA_DIR}"
echo "[HistoSynth v9.0] Verified isolated v9.0 Drive root: ${DRIVE_V9_DIR}"

# 3. Stage 4X_SORTED and 10X_SORTED to local SSD for fast 1:1 patch I/O
stage_cohort() {
    local cohort="$1"
    local dst="${LOCAL_DATA_DIR}/${cohort}"
    if [[ -d "${dst}" ]] && [[ -n "$(ls -A "${dst}" 2>/dev/null || true)" ]]; then
        echo "[HistoSynth v9.0] Cohort ${cohort} already staged at ${dst}"
        return 0
    fi

    local candidates=(
        "${DRIVE_V9_DIR}/data/${cohort}"
        "${DRIVE_V9_DIR}/${cohort}"
        "${DRIVE_ROOT}/Nckh/${cohort}"
        "${DRIVE_ROOT}/CTU_P_DATA/${cohort}"
        "${DRIVE_ROOT}/CTU_P/${cohort}"
        "${DRIVE_ROOT}/${cohort}"
    )
    for sc in "${DRIVE_MOUNT}"/.shortcut-targets-by-id/*/Nckh/"${cohort}"; do
        [[ -d "${sc}" ]] && candidates=("${sc}" "${candidates[@]}")
    done

    local src=""
    for cand in "${candidates[@]}"; do
        if [[ -d "${cand}" ]]; then
            src="${cand}"
            break
        fi
    done

    if [[ -n "${src}" ]]; then
        echo "[HistoSynth v9.0] Staging directory ${src} -> ${dst}..."
        mkdir -p "${dst}"
        if command -v rsync >/dev/null 2>&1; then
            rsync -a --info=progress2 "${src}/" "${dst}/"
        else
            cp -a "${src}/." "${dst}/"
        fi
        return 0
    fi

    local zip_candidates=(
        "${DRIVE_ROOT}/Nckh/${cohort}.zip"
        "${DRIVE_V9_DIR}/${cohort}.zip"
        "${DRIVE_ROOT}/${cohort}.zip"
    )
    for zsc in "${DRIVE_MOUNT}"/.shortcut-targets-by-id/*/Nckh/"${cohort}.zip"; do
        [[ -f "${zsc}" ]] && zip_candidates=("${zsc}" "${zip_candidates[@]}")
    done
    local zip_src=""
    for zcand in "${zip_candidates[@]}"; do
        if [[ -f "${zcand}" ]]; then
            zip_src="${zcand}"
            break
        fi
    done

    if [[ -z "${zip_src}" ]]; then
        echo "[HistoSynth v9.0] ERROR: Could not locate ${cohort} (dir or .zip) on Drive." >&2
        exit 1
    fi

    echo "[HistoSynth v9.0] Extracting ${zip_src} -> ${LOCAL_DATA_DIR}..."
    mkdir -p "${LOCAL_DATA_DIR}"
    unzip -q -o "${zip_src}" -d "${LOCAL_DATA_DIR}"
    if [[ ! -d "${dst}" ]]; then
        mkdir -p "${dst}"
    fi
}

stage_cohort "4X_SORTED"
stage_cohort "10X_SORTED"

# 4. Locate Barlow Twins ResNet50 pathology teacher weights (optional)
TEACHER_ARG=()
for w_cand in \
    "${TEACHER_WEIGHTS:-}" \
    "${DRIVE_V9_DIR}/external_weights/bt_rn50_ep200.torch" \
    "${STUDIO_ROOT}/data/external_weights/bt_rn50_ep200.torch"
do
    if [[ -n "${w_cand}" && -f "${w_cand}" ]]; then
        TEACHER_ARG=(--teacher_weights "${w_cand}")
        echo "[HistoSynth v9.0] Using pathology teacher weights: ${w_cand}"
        break
    fi
done

# 5. Resume strictly from v9.0 checkpoint if already present
RESUME_ARG=()
if [[ -f "${OUTPUT_DIR}/last_checkpoint.pth" ]]; then
    RESUME_ARG=(--resume_ckpt "${OUTPUT_DIR}/last_checkpoint.pth")
    echo "[HistoSynth v9.0] Resuming from v9 checkpoint: ${OUTPUT_DIR}/last_checkpoint.pth"
fi

# 6. Launch clean-slate v9.0 trainer (Full-FOV 3840x2144 by default: train_patch_size=0, tile_size=4096)
cd "${SCRIPT_DIR}"
exec python3 -u trainer.py \
    --data_root "${LOCAL_DATA_DIR}/4X_SORTED" "${LOCAL_DATA_DIR}/10X_SORTED" \
    --output_dir "${OUTPUT_DIR}" \
    --epochs "${EPOCHS:-15}" \
    --train_patch_size "${TRAIN_PATCH_SIZE:-0}" \
    --batch_size "${BATCH_SIZE:-1}" \
    --num_workers "${NUM_WORKERS:-4}" \
    --lr_G "${LR_G:-2e-4}" \
    --lr_D "${LR_D:-2e-4}" \
    --r1_every "${R1_EVERY:-4}" \
    --w_gan 3.0 \
    --w_fm 5.0 \
    --w_teacher 3.0 \
    --w_stain 3.5 \
    --w_nce 0.45 \
    --w_envelope 2.0 \
    --w_r1 2.5 \
    --tile_size "${TILE_SIZE:-4096}" \
    --overlap "${OVERLAP:-128}" \
    --val_max_slides "${VAL_MAX_SLIDES:-4}" \
    --amp \
    --amp_dtype "${AMP_DTYPE:-bf16}" \
    --use_checkpoint \
    "${TEACHER_ARG[@]}" \
    "${RESUME_ARG[@]}" \
    "$@"
