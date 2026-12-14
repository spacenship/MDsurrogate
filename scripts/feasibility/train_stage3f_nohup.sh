#!/usr/bin/env bash
# Compatibility nohup wrapper for the Stage 4 transition command.  It uses
# the same explicit STAGE3F_TRAIN_CMD and never substitutes a legacy force-AE loss.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${STAGE3F_LOG_DIR:-${REPO_ROOT}/outputs/feasibility/stage3f}"
TRAIN_CMD="${STAGE3F_TRAIN_CMD:-}"
if [[ -z "${TRAIN_CMD}" ]]; then
  echo "STAGE3F_TRAIN_CMD is required; see train_stage3f_tmux.sh" >&2
  exit 2
fi
mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
nohup bash -lc "${TRAIN_CMD}" > "${LOG_DIR}/train.nohup.log" 2>&1 < /dev/null &
echo "started nohup pid=$!"
echo "log: ${LOG_DIR}/train.nohup.log"
