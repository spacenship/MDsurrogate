#!/usr/bin/env bash
# Fresh Stage 3 run: 2 ranks x 4 samples x 4 accumulation steps; retains the existing 0..5 limit.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniforge3/envs/esm3/bin/python}"
export PYTHON_BIN

# Rotation progress lives in work-dir/state.json, independently of output-dir.
rotation_work_dir=data_rotation_v2_batch32
remaining_args=("$@")
for ((i=0; i<${#remaining_args[@]}; i++)); do
  case "${remaining_args[i]}" in
    --work-dir) rotation_work_dir="${remaining_args[i+1]:?--work-dir requires a path}" ;;
    --work-dir=*) rotation_work_dir="${remaining_args[i]#--work-dir=}" ;;
  esac
done

# Optional existing preparation process: wait before reusing its completed files.
"$PYTHON_BIN" - "${WAIT_PREPARE_PID:-}" "$rotation_work_dir" <<'PY'
import os
import sys
import time
from pathlib import Path

pid = sys.argv[1]
if pid:
    if not pid.isdecimal():
        raise ValueError('WAIT_PREPARE_PID must be a PID')
    cmdline = Path('/proc') / pid / 'cmdline'
    while cmdline.exists():
        try:
            command = cmdline.read_bytes()
        except FileNotFoundError:
            break
        if b'run_stage3_corpus' not in command or b'prepare(args, plan, 0)' not in command:
            break
        print(f'Waiting for existing chunk 0 preparation PID {pid}', flush=True)
        time.sleep(60)

source = Path('data_rotation_v2/chunk_0000')
target = Path(sys.argv[2]) / 'chunk_0000'
target.mkdir(parents=True, exist_ok=True)
for shard in source.glob('*.h5'):
    destination = target / shard.name
    if not destination.exists():
        os.link(shard, destination)
print(f'Reusing completed chunk 0 shards in {target}; existing work-dir state will resume if present', flush=True)
PY

exec bash scripts/run_stage3_corpus.sh \
  --config configs/heavy_flow/stage3.yaml \
  --plan outputs/heavy_flow/stage3_v2/corpus_plan.json \
  --work-dir data_rotation_v2_batch32 \
  --output-dir outputs/heavy_flow/stage3_v2_batch32/corpus \
  --reuse-normalizer outputs/heavy_flow/stage3/chunk_rotation_normalizer.json \
  --batch-size 4 --accumulation-steps 4 --chunk-size 500 --stop-after-chunk 5 \
  --frames-per-trajectory 4 --epochs-per-chunk 1 \
  --download-interval 5 --download-retries 8 \
  --download-backoff 30 --download-backoff-max 600 "$@"
