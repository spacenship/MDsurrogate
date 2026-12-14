#!/usr/bin/env bash
# nohup companion to train_stage4_tmux.sh.  It never substitutes a legacy
# force-AE objective and never chooses artifacts on behalf of the caller.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${STAGE4_LOG_DIR:-${REPO_ROOT}/outputs/feasibility/stage4}"
TRAIN_CMD="${STAGE4_TRAIN_CMD:-}"
if [[ -z "${TRAIN_CMD}" ]]; then
  echo "STAGE4_TRAIN_CMD is required; see train_stage4_tmux.sh" >&2
  exit 2
fi
mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
nohup bash -lc "${TRAIN_CMD}" > "${LOG_DIR}/train.nohup.log" 2>&1 < /dev/null &
echo "started nohup pid=$!"
echo "log: ${LOG_DIR}/train.nohup.log"
