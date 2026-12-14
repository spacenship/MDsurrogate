#!/usr/bin/env bash
# Prepare and start an explicit Stage 4 four-arm trainer in detached tmux.
# The trainer command is supplied by the caller so this wrapper cannot
# accidentally start a long run with an unfinalized checkpoint/artifact set.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SESSION="${STAGE4_TMUX_SESSION:-mdsurrogate-stage4}"
LOG_DIR="${STAGE4_LOG_DIR:-${REPO_ROOT}/outputs/feasibility/stage4}"
TRAIN_CMD="${STAGE4_TRAIN_CMD:-}"

if [[ -z "${TRAIN_CMD}" ]]; then
  echo "STAGE4_TRAIN_CMD is required; use the existing RF/Heun trainer with --resume or an explicit stage4 entrypoint." >&2
  echo "Example: export STAGE4_TRAIN_CMD='python -m experiments.heavy_flow.train_stage4 --config configs/feasibility/actual_force_stage4.yaml ...'" >&2
  exit 2
fi

mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_DIR}/train.log"
if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}"
  echo "attach: tmux attach -t ${SESSION}"
  exit 0
fi

tmux new-session -d -s "${SESSION}" \
  "cd '${REPO_ROOT}' && export PYTHONPATH='${REPO_ROOT}:${PYTHONPATH:-}' && echo '[stage4] \$(date -Is)' | tee -a '${LOG_PATH}' && echo '[stage4] command: ${TRAIN_CMD}' | tee -a '${LOG_PATH}' && exec bash -lc '${TRAIN_CMD}' 2>&1 | tee -a '${LOG_PATH}'"

echo "started tmux session: ${SESSION}"
echo "attach: tmux attach -t ${SESSION}"
echo "log: ${LOG_PATH}"
