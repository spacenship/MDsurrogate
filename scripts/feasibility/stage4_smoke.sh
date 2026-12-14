#!/usr/bin/env bash
# Run the bounded Stage 4 four-arm smoke with explicitly selected artifacts.
# This script never downloads data, chooses a checkpoint, or starts long
# training. All artifact paths are required so contract-ready cannot be
# mistaken for training-ready.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${STAGE4_PYTHON:-/home/ubuntu/miniforge3/envs/md/bin/python3.11}"

: "${STAGE4_CHECKPOINT:?set STAGE4_CHECKPOINT to the finalized common Stage-3 checkpoint}"
: "${STAGE4_DATA_DIR:?set STAGE4_DATA_DIR to the mdCATH data directory}"
: "${STAGE4_SPLIT_MANIFEST:?set STAGE4_SPLIT_MANIFEST to the fixed physics split manifest}"
: "${STAGE4_CALIBRATION_MANIFEST:?set STAGE4_CALIBRATION_MANIFEST to the train normalizer calibration manifest}"
: "${STAGE4_NORMALIZER:?set STAGE4_NORMALIZER to the immutable train-only normalizer artifact}"
: "${STAGE4_QUARANTINE_PATH:?set STAGE4_QUARANTINE_PATH to the sample quarantine jsonl}"
: "${STAGE4_COORD_QUARANTINE_PATH:?set STAGE4_COORD_QUARANTINE_PATH to the coordinate quarantine jsonl}"

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

args=(
  -m feasibility.actual_force.run_stage4
  --config "${STAGE4_CONFIG:-configs/feasibility/actual_force_stage4.yaml}"
  --checkpoint "${STAGE4_CHECKPOINT}"
  --data-dir "${STAGE4_DATA_DIR}"
  --split-manifest "${STAGE4_SPLIT_MANIFEST}"
  --calibration-manifest "${STAGE4_CALIBRATION_MANIFEST}"
  --normalizer "${STAGE4_NORMALIZER}"
  --quarantine-path "${STAGE4_QUARANTINE_PATH}"
  --coord-quarantine-path "${STAGE4_COORD_QUARANTINE_PATH}"
  --split "${STAGE4_SPLIT:-train}"
  --arms ${STAGE4_ARMS:-geo zero actual shuffled}
  --max-samples "${STAGE4_MAX_SAMPLES:-1}"
  --updates "${STAGE4_UPDATES:-1}"
  --sampling-steps "${STAGE4_SAMPLING_STEPS:-1}"
  --device "${STAGE4_DEVICE:-cpu}"
)
if [[ "${STAGE4_ALLOW_LOCAL_SHUFFLE_SMOKE:-0}" == "1" ]]; then
  args+=(--allow-local-shuffle-smoke)
fi

exec "${PYTHON_BIN}" "${args[@]}"
