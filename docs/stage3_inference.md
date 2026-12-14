# Stage 3 force inference

The current batch-32 run completed chunks 0–5. Its final checkpoint is
`outputs/heavy_flow/stage3_v2_batch32/corpus/corpus_0005_latest.pt`
(7,505 optimizer steps). This predicts current heavy-atom force mean and isotropic
log-variance from sequence, temperature, current geometry and past history.
It does not generate future coordinates; that requires a trained Stage 4 decoder.
GT force is used only for evaluation metrics.

Run from the repository root with the training `esm3` environment. The checkpoint
supplies the architecture, projection/upstream weights, history definition and
force normalizer. Loading is strict and requires a force-optimized checkpoint.
ESM-C uses the existing configured local model/cache; no normalizer fit is run.

```bash
cd /data1/miplab/wjyang/MDsurrogate
PYTHONPATH=.:src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/ubuntu/miniforge3/envs/esm3/bin/python -m experiments.heavy_flow.evaluate_physics \
  outputs/heavy_flow/stage3_v2_batch32/corpus/corpus_0005_latest.pt \
  --data-dir data_rotation_v2/chunk_0000 \
  --corpus-manifest outputs/heavy_flow/stage3_v2/corpus_plan.json \
  --split validation --max-frames 32 --batch-size 1 --device cpu \
  --output outputs/heavy_flow/stage3_v2_batch32/inference/validation_metrics.json \
  --prediction-dir outputs/heavy_flow/stage3_v2_batch32/inference/predictions
```

`--device cuda:0` can select an available GPU (CUDA_VISIBLE_DEVICES determines
its physical mapping). CPU is supported. `--max-frames 0` evaluates all eligible
frames in the selected local split. The default 32 frames is a bounded smoke
sample, not a representative full evaluation. `--split test` explicitly selects
the held-out test role; `--split train` is a training diagnostic. `--batch-size`
uses dense padding for variable-size structures. It defaults to 1: this is the
fastest observed setting for the current graph/pooling implementation on the
real corpus. Batch 8 reproduced the three-frame batch-1 result to numerical
precision, but was slower on an eight-frame real batch and should not be used
for this checkpoint without a new throughput measurement.

The original chunk-0 shards are locally retained at the path above. New rotation
shards are deleted on completion, so the checkpoint's own chunk-5 data may be
absent. With `--corpus-manifest`, evaluation uses the same fixed global domain
roles (including legacy held-out frames) on locally available shards and rejects
a plan whose digest differs from the checkpoint. Without it, evaluation uses
exactly the checkpoint's saved frame keys and errors when selected domains are
absent. No random re-splitting or automatic download occurs. Validation/test are
the two saved split slots; their original semantics are recorded in
`split_metadata` (older non-corpus runs use same/unseen-domain validation).

Force and coordinate quarantine files in the data directory are picked up when
present; alternate files can be supplied with `--quarantine-path` and
`--coord-quarantine-path`. History uses the checkpoint's raw-frame stride and
missing-history policy. The result records evaluated keys and history exclusions.

Evaluation streams variable-size frames and intersects atom/force masks. Top-level
RMSE and MAE are atom/component-weighted in kcal/mol/angstrom; `zero_force_rmse`
is a zero-prediction control on identical labels. `mean_frame_metrics` are explicitly
macro averages, including training-scale `normalized_nll` and physical-unit NLL.
Training NLL omits the Gaussian constant. Prediction means/log-variances are already
in physical units: the normalizer must not be applied a second time. Calibration
compares actual squared residuals with predicted variance. The same aggregation is
also written under `by_temperature` and `by_domain`; these support slice analysis
without retaining every prediction tensor.

Optional `frame_XXXXXX.pt` files contain force mean/log-variance, GT, masks, current
positions, residue mapping and frame provenance. The JSON contains checkpoint,
step, normalizer, history and split provenance. Reusing an output directory
replaces matching filenames; use a fresh directory for a distinct evaluation.

Validation on 2026-09-22: 12 evaluation/Stage-3 tests passed. A CPU inference
using the real 7,505-step checkpoint and one local validation frame (3,191 active
atoms) completed in the `esm3` environment with strict weight loading and tensor
export. Results are in
`outputs/heavy_flow/stage3_v2_batch32/inference_smoke/metrics.json`:
physical RMSE 24.50278, zero-force RMSE 24.60185, normalized NLL 5.15562.
This is an execution check on one frame, not evidence of generalization quality.
A full held-out evaluation has not been run.

GPU follow-up validation on 2026-09-22: physical GPUs 6 and 7 (H100 80GB)
each completed independent inference over the same three validation frames
(`1iduA02`, 320 K, replica 0, frames 0/146/293; 3,191 atoms per frame).
Each run used the real 7,505-step checkpoint and saved predictions and metrics.
There were no OOMs, tracebacks or non-finite predictions. Peak allocated memory
was 1.774 GiB per GPU (reserved 1.939 GiB); model loading plus inference took
14.8 seconds per process. CPU versus GPU-6 force maximum absolute difference
on frame 0 was 9.30e-6; GPU-6 versus GPU-7 differences across all three frames
were at most 3.22e-5. Force and log-variance passed atol=rtol=3e-4.
Artifacts: `outputs/heavy_flow/stage3_v2_batch32/inference_gpu{6,7}/`;
comparison report: `outputs/heavy_flow/stage3_v2_batch32/inference_gpu_validation.json`.
These are frame-at-a-time inference checks, not batch-32 training or DDP validation.

Batch-32 training smoke validation was also run on physical GPUs 6 and 7. It used
two DDP ranks, rank micro-batch 4, accumulation 4 (effective global batch 32),
the reused train normalizer, and 64 local chunk-0 frames for three optimizer
steps. All three Gaussian NLL values were finite: 7566.1035, 58.3996, and
85.8601. The run reached step 3 and passed strict checkpoint validation. Its
transient checkpoint (`outputs/heavy_flow/stage3_v2_batch32/training_smoke/corpus_0000_chunk_000.pt`)
was removed after validation; the metrics and validation record remain.
Peak allocated VRAM was 12.664 GiB (rank 0) and 12.665 GiB (rank 1), with no OOM
or non-finite-gradient abort. This is a schedule/gradient/memory smoke check,
not evidence that three steps are sufficient training or that the loss has
converged. The first attempt against `data_rotation_v2_batch32/chunk_0000`
stopped before training because that rotated directory had zero H5 shards; the
successful check used the identical, locally retained `data_rotation_v2/chunk_0000`
shards and matching manifest.
