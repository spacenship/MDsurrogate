# Stage 3 scalar and variance stability (v3 historical record)

The v3 scalar/variance fixes remain in the current model. Since this replay,
Stage 2 changed again to the Cα residue backbone in architecture v4; the v3
replay values and restart command below describe the intermediate atom-refiner
architecture only. Current architecture and migration details are in
[heavy_flow_ca_backbone.md](heavy_flow_ca_backbone.md).

This note documents the v3 fix for the Stage 3 failure seen in the legacy
`heavy_flow_v2_geometry_context_pair_messages` checkpoint. The saved v2
diagnostics and checkpoint remain historical evidence; they are not v3
checkpoints and cannot be resumed as though their variance semantics matched.

## Root cause

The saved checkpoint `outputs/heavy_flow/stage3_v2_batch32_mse1000/corpus/corpus_0001_latest.pt`
was replayed on the local validation frame `1ccwB02/320/replica0/frame0`
(548 atoms). The first recorded even-scalar growth was at geometry block 0:
`geometry.node_init` RMS 0.712 → block 0 RMS 2.179. Its four geometry block
outputs then grew to 6.119, 14.518, and 26.436; the atom refinement output
reached 80.741; physics blocks reached 1,985, 43,163, and 553,377; and the
physics atom-scalar RMS presented to the force head reached 612,089. The
maximum absolute force-head input was 2,839,090. The old blocks applied
pointwise SiLU to even scalar channels after residual/message updates, without
normalizing the scalar channel axis. The evidence identifies repeated scalar
activation/residual growth as the amplification path; it does not establish
that one optimizer update or an individual edge caused the checkpoint's
learned scale.

The old raw log-variance RMS was 888,237, every atom in the frame hit the
`+10` clamp, and the variance Linear weight and bias gradient norms were both
zero. Thus the physical variance was pinned at `exp(10) ≈ 22,026` and its
normalized value at approximately 30.26 (normalized sigma ≈ 5.50). The same
frame's physical force-mean RMS was 1.984 kcal/mol/Å, GT RMS was 24.002
kcal/mol/Å, normalized residual RMS was 0.880, and NLL was 5.153.

The graph audit found 16,605 directed typed edges, no duplicate full typed
edges, a maximum combined degree of 35, and existing aggregation divided by
the square root of each node's actual incoming degree. Endpoint pairs that
appear under more than one edge type are distinct typed records. These checks
did not support missing degree normalization or duplicate typed edges as the
cause; aggregation was left unchanged.

## Changes

At the time of this diagnostic, the architecture version was
`heavy_flow_v3_scalar_norm_normalized_softplus_variance`; the current version is
`heavy_flow_v4_ca_backbone_normalized_softplus_variance`.

- Geometry, atom-refinement, and physics blocks normalize only even scalar
  (`0e`) channels per atom before SiLU. Odd scalars retain parity using a
  bounded invariant norm activation; vector and tensor irreps retain their
  equivariant norm activation. Zero-irrep sqrt stabilization remains in place.
- The variance branch applies a per-atom `LayerNorm` over scalar channels,
  then `softplus(raw) + variance_floor`; the old raw-logvar hard clamp is
  removed. The default normalized variance starts at 1 with a small nonzero
  Linear initialization. This restores variance-head gradient flow when the
  upstream scalar channels have large magnitudes.
- Force mean remains physical force in kcal/mol/Å. Public force log-variance
  remains physical log-variance in `log((kcal/mol/Å)^2)`. Internally,
  normalized variance is in normalized-force-squared units and uses the same
  train-only force RMS as the normalized force target. The loss transforms the
  physical mean, target, and log-variance once; it does not clamp or divide
  normalized variance a second time. The configured variance floor must equal
  the loss epsilon.
- Checkpoints record and validate the architecture, history, normalizer,
  variance parameterization, units, and floor. Stage 4 handoff preserves that
  contract. Legacy or incompatible checkpoints fail strict resume/loading and
  require explicit Stage 3 warm-start migration.
- The opt-in diagnostic script traces irreps, block outputs, edge audit, raw
  variance, loss, and gradients without adding hooks or CPU synchronization
  to normal training.

## Replay result after the fix

On the same local frame, with the v2 checkpoint used only as an explicit
warm-start and the existing train-only normalizer (scale `26.9798449521
kcal/mol/Å`, artifact count 67,470,557):

| Measurement | Legacy v2 replay | v3 forward replay |
| --- | ---: | ---: |
| Geometry block 0 even-scalar RMS | 2.179 | 0.622 |
| Geometry block 3 even-scalar RMS | 26.436 | 0.686 |
| Refined atom-context even-scalar RMS | 80.741 | 0.723 |
| Physics block 0 even-scalar RMS | 1,985.372 | 0.692 |
| Physics block 2 even-scalar RMS | 553,376.875 | 0.647 |
| Physics atom-scalar RMS | 612,088.9 | 0.682 |
| Variance head raw-parameter RMS | 888,237 (raw logvar) | 0.541 (softplus parameter) |
| Normalized variance RMS | 30.26 (clamped) | 1.000 |
| Normalized force MSE | 0.775 (legacy replay) | 0.788 |
| Gaussian NLL | 5.153 | 1.182 |

The loss and force MSE are measurements of one replay frame, not validation
claims. The v3 mean-force RMS on this replay was 3.183 kcal/mol/Å. In the v3
forward replay, variance gradients are no longer suppressed by a clamp; the
short optimizer smoke below records their actual norms and parameter changes.

## Verification

Focused tests:

```bash
PYTHONPATH=.:src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/ubuntu/miniforge3/envs/esm3/bin/python -m pytest \
  tests/heavy_flow/test_stage3_physics.py \
  tests/heavy_flow/test_stage3_stage4_handoff.py \
  tests/heavy_flow/test_final_architecture.py \
  tests/heavy_flow/test_force_warmup.py -q
```

Trace only, using data already present locally:

```bash
PYTHONPATH=.:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /home/ubuntu/miniforge3/envs/esm3/bin/python -m experiments.heavy_flow.diagnose_stage3_stability \
  outputs/heavy_flow/stage3_v2_batch32_mse1000/corpus/corpus_0001_latest.pt \
  --config configs/heavy_flow/stage3_mse_warmup.yaml \
  --data-dir data_rotation_v2_batch32_mse1000/chunk_0001 \
  --steps 0 --device cpu --threads 2 \
  --output outputs/heavy_flow/stage3_v2_batch32_mse1000/diagnostics/stage3_stability_trace_v3.json
```

Twenty optimizer updates on one already-local **training** frame (no checkpoint
write and no download):

```bash
PYTHONPATH=.:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/ubuntu/miniforge3/envs/esm3/bin/python -m experiments.heavy_flow.diagnose_stage3_stability \
  outputs/heavy_flow/stage3_v2_batch32_mse1000/corpus/corpus_0001_latest.pt \
  --config configs/heavy_flow/stage3_mse_warmup.yaml \
  --data-dir data_rotation_v2_batch32_mse1000/chunk_0001 \
  --steps 20 --diagnostic-split train --train-frames 1 --device cpu --threads 2 \
  --output outputs/heavy_flow/stage3_v2_batch32_mse1000/diagnostics/stage3_stability_smoke_v3.json
```

## Restarting Stage 3 from chunk 0

The v2 checkpoint is a **weights-only warm start**: shape-compatible upstream
and force-mean parameters initialize v3, while the old variance Linear and new
variance normalization are reinitialized. Optimizer state is not reused. All
Stage 3 force parameters must be retrained before the checkpoint is suitable
for Stage 4. The old train-only normalizer is reused because its force unit
and definition match; it is not refit. Use a new work/output directory so the
runner starts at chunk 0 and does not resume a previous rotation state. This
command trains inclusive chunks 0–5 and does not prefetch chunk 6:

```bash
mkdir -p outputs/heavy_flow/stage3_v3_batch32_mse1000
set -o pipefail
bash scripts/run_stage3_corpus.sh \
  --plan outputs/heavy_flow/stage3_v2/corpus_plan.json \
  --work-dir data_rotation_v3_batch32_mse1000 \
  --output-dir outputs/heavy_flow/stage3_v3_batch32_mse1000/corpus \
  --warm-start outputs/heavy_flow/stage3_v2_batch32_mse1000/corpus/corpus_0001_latest.pt \
  --reuse-normalizer outputs/heavy_flow/stage3_v2_batch32_mse1000/corpus/corpus_0001_normalizer.json \
  --config configs/heavy_flow/stage3_mse_warmup.yaml \
  --batch-size 32 --accumulation-steps 1 \
  --frames-per-trajectory 4 --epochs-per-chunk 1 --stop-after-chunk 5 \
  2>&1 | tee outputs/heavy_flow/stage3_v3_batch32_mse1000/corpus_rotation.log
```

The wrapper runs two distributed workers on physical GPUs 6 and 7, uses 500
step logging/checkpoint intervals, and keeps the existing chunk-rotation
download/prefetch behavior. It does not run here; this is a launch command for
after the short validation is complete. Use a resulting v3 checkpoint for
Stage 4 only after the corresponding Stage 3 training has actually completed.
