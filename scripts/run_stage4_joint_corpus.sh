#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniforge3/envs/esm3/bin/python}"
export PYTHON_BIN
export CUDA_VISIBLE_DEVICES="${GPU:-5}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec "$PYTHON_BIN" scripts/run_stage4_joint_corpus.py "$@"
