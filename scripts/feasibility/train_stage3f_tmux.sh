#!/usr/bin/env bash
# Prepare (but do not start automatically from the assistant) a Stage 4
# transition training run in a detached tmux session.  Stage 3F is a
# trainable component of Stage 4, not a standalone force-AE objective.
#
# The actual transition trainer is deliberately supplied by the caller because
# the Stage 3F feasibility contract is not a standalone force-AE objective.
# Example:
#   export STAGE3F_TRAIN_CMD='python -m feasibility.actual_force.run_stage4 ...'
#   ./scripts/feasibility/train_stage3f_tmux.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SESSION="${STAGE3F_TMUX_SESSION:-mdsurrogate-stage3f}"
LOG_DIR="${STAGE3F_LOG_DIR:-${REPO_ROOT}/outputs/feasibility/stage3f}"
TRAIN_CMD="${STAGE3F_TRAIN_CMD:-}"

if [[ -z "${TRAIN_CMD}" ]]; then
  echo "STAGE3F_TRAIN_CMD is required: Stage 3F is trained through the Stage-4 transition loss." >&2
  echo "Example: export STAGE3F_TRAIN_CMD='python -m feasibility.actual_force.run_stage4 --config configs/feasibility/actual_force_stage4.yaml ...'" >&2
  exit 2
fi

mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_DIR}/train.log"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}"
  echo "attach: tmux attach -t ${SESSION}"
  exit 0
fi

# Readiness is an explicit gate.  The transition trainer should also call
# feasibility.actual_force.readiness.FeasibilityArtifacts.assert_training_ready
# before consuming a selected checkpoint/split/normalizer artifact.
tmux new-session -d -s "${SESSION}" \
  "cd '${REPO_ROOT}' && export PYTHONPATH='${REPO_ROOT}:${PYTHONPATH:-}' && echo '[stage3f] $(date -Is)' | tee -a '${LOG_PATH}' && echo '[stage3f] command: ${TRAIN_CMD}' | tee -a '${LOG_PATH}' && exec bash -lc '${TRAIN_CMD}' 2>&1 | tee -a '${LOG_PATH}'"

echo "started tmux session: ${SESSION}"
echo "attach: tmux attach -t ${SESSION}"
echo "log: ${LOG_PATH}"
