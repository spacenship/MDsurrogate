#!/usr/bin/env bash
# Run a tiny joint Stage 4 smoke on selected physical GPUs, one at a time.
# This is a path/memory check, not a production training run.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniforge3/envs/esm3/bin/python}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
GPU_LIST="${GPU_LIST:-5,6}"
MIN_FREE_GIB="${MIN_FREE_GIB:-60}"
MAX_DOMAINS="${MAX_DOMAINS:-32}"
STEPS="${STEPS:-3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/heavy_flow/stage4_joint_memory_probe_${RUN_TAG}}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python executable not found: ${PYTHON_BIN}" >&2
  exit 2
fi

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
failed_or_skipped=0
passed=0

for gpu in "${GPUS[@]}"; do
  gpu="${gpu//[[:space:]]/}"
  [[ -n "${gpu}" ]] || continue
  out_dir="${OUT_ROOT}/gpu${gpu}"
  echo "=== GPU ${gpu}: preflight ==="
  if ! preflight="$(CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -c '
import sys, torch
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    print("CUDA is not visible to PyTorch", file=sys.stderr)
    raise SystemExit(10)
free, total = torch.cuda.mem_get_info(0)
free_gib, total_gib = free / 1024**3, total / 1024**3
print(f"device={torch.cuda.get_device_name(0)} free_gib={free_gib:.2f} total_gib={total_gib:.2f}")
if free_gib < float(sys.argv[1]):
    print(f"free VRAM is below required {sys.argv[1]} GiB", file=sys.stderr)
    raise SystemExit(11)
' "${MIN_FREE_GIB}" 2>&1)"; then
    echo "GPU ${gpu} skipped: ${preflight}"
    failed_or_skipped=$((failed_or_skipped + 1))
    continue
  fi
  echo "GPU ${gpu}: ${preflight}"
  echo "GPU ${gpu}: batch_size=${BATCH_SIZE}, steps=${STEPS}, max_domains=${MAX_DOMAINS}"
  echo "GPU ${gpu}: output=${out_dir}"

  if CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" experiments/heavy_flow/train_joint_force_flow.py \
      --config configs/heavy_flow/stage4_joint.yaml \
      --upstream-config configs/heavy_flow/stage3.yaml \
      --data-dir data \
      --max-domains "${MAX_DOMAINS}" \
      --steps "${STEPS}" \
      --batch-size "${BATCH_SIZE}" \
      --output-dir "${out_dir}" \
      --device cuda:0; then
    echo "GPU ${gpu}: smoke completed"
    passed=$((passed + 1))
  else
    status=$?
    echo "GPU ${gpu}: smoke failed (exit=${status})"
    failed_or_skipped=$((failed_or_skipped + 1))
  fi
done

echo "GPU smoke summary: passed=${passed} failed_or_skipped=${failed_or_skipped} output_root=${OUT_ROOT}"
if (( passed == 0 || failed_or_skipped != 0 )); then
  exit 1
fi
