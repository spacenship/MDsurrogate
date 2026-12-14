# Stage 4 actual-current-force rectified-flow handoff

## Scope and status

This handoff implements the Stage 4 feasibility contract from
`hf_feasibility_04_stage_4_prompt.md`.  It is **contract-ready**, not
`training-ready`: no real Stage-3 checkpoint, split exposure audit, or
train-only normalizer is selected by default.  A long corpus run is therefore
not started automatically.

Stage 4 keeps the existing e3nn `FlowDecoder` (six message blocks with
conditioning at layers 0, 2, and 4) and the existing Heun ODE sampler.  The
new adapter is `feasibility.actual_force.stage4.Stage4Model`.

The attached prompt is the implementation and validation contract.  The user
request is handled here by adding the adapter, bounded runner, tests, and
detached execution templates.  No full training sweep, corpus download, or
upstream retraining was started.

## Condition bus

`ConditionBus` is target-free and contains:

- frozen Stage 1/2 geometry `G_t` and residue context `C_res`;
- fused Stage 3F `z_cond_atom` (`64x0e + 8x1o + 4x1e`) and `z_cond_pair`
  (`32x0e`), generated from the current graph only;
- directed pair IDs `(batch, src_atom, dst_atom, edge_kind, bond_type)`,
  current pair availability, the canonical padded-to-packed map, temperature,
  physical lag, and current positions.

Predicted `mu_pred`/`logvar_pred` are not on the main bus.  The adapter builds a
`PhysicsState` from the fused latent with no force-distribution fields.  New
spatial edges in the decoder graph receive zero pair latent plus an unavailable
flag through the existing `attach_physics_edges` path; covalent edges remain
strictly typed and directed.

The four arms (`geo`, `zero`, `actual`, `shuffled`) instantiate the same
Stage3F/fusion/decoder structure.  `geo` bypasses force conditioning inside
Stage3F; the other arms use the selected normalized force input.  Raw force
integrity is validated before control selection and is never overwritten.

## Flow and sampling

`rectified_flow_train_step` uses the existing path construction: future
coordinates are used only for current-gauge target alignment, `X_s`, and the
masked RF target.  They never reach Stage 1/2, Stage 3F, the condition bus, or
the decoder.  The geometry penalty is computed from the endpoint estimate
`X_s + (1-s)v_theta`, not from the noisy intermediate state.  One fixed bus is
used throughout each Heun sample; `sample_stage4` records a sample at the
requested NFE (`2 * steps` for Heun) without replacing the solver.

## Rotation, artifacts, and resume

The existing `rotation_plan` remains the 500-domain rotation authority.  The
Stage 4 checkpoint helpers require one common arm label, split-manifest hash,
normalizer-artifact hash, upstream hashes, model/optimizer/scheduler/scaler
states, RNG state, and `ChunkProgress`.  Hash or arm mismatches fail before
loading; there is no silent fresh-start fallback.  The normalizer reference is
immutable across chunk swaps.  The checkpoint should only be created after
`FeasibilityArtifacts.assert_training_ready()` succeeds.

The required provenance record is the common Stage-3 checkpoint hash, fixed
train/same-domain/unseen-domain split hash, explicit test-exposure-audit hash,
and immutable train normalizer hash (including unit, heavy-atom selection,
calibration scope, and normalizer algorithm version).  Until those hashes are
selected and recorded, the configuration remains `contract-ready` and
`training_ready: false`.

## Bounded smoke command

The smoke command performs at most one update and one tiny Heun sample per arm
and checks future-bus invariance.  It requires explicit real artifacts:

```bash
PYTHONPATH="$PWD" /home/ubuntu/miniforge3/envs/md/bin/python3.11 -m feasibility.actual_force.run_stage4 \
  --config configs/feasibility/actual_force_stage4.yaml \
  --checkpoint /path/to/final_stage3_checkpoint.pt \
  --data-dir /path/to/mdcath \
  --split-manifest /path/to/physics_split.json \
  --calibration-manifest /path/to/normalizer_calibration.json \
  --normalizer /path/to/train_only_normalizer.json \
  --quarantine-path outputs/quarantine.jsonl \
  --coord-quarantine-path outputs/coord_quarantine.jsonl \
  --arms geo zero actual shuffled --allow-local-shuffle-smoke \
  --max-samples 1 --updates 1 --sampling-steps 1
```

`--allow-local-shuffle-smoke` is only a bounded control fixture.  A real
shuffled arm must supply a donor-manifest overlay through
`ActualForceBatch.with_force_input_tensor(..., mode="shuffled", provenance=...)`;
the training command must not manufacture donors or refit a normalizer.

The same command is available as `scripts/feasibility/stage4_smoke.sh` after
exporting the `STAGE4_*` artifact variables.  It performs at most the values
given by `STAGE4_UPDATES` and `STAGE4_MAX_SAMPLES` (defaults are one), then
exits; it is not a long-running trainer.

```bash
export STAGE4_CHECKPOINT=/path/to/final_stage3_checkpoint.pt
export STAGE4_DATA_DIR=/path/to/mdcath
export STAGE4_SPLIT_MANIFEST=/path/to/physics_split.json
export STAGE4_CALIBRATION_MANIFEST=/path/to/normalizer_calibration.json
export STAGE4_NORMALIZER=/path/to/train_only_normalizer.json
export STAGE4_QUARANTINE_PATH=outputs/quarantine.jsonl
export STAGE4_COORD_QUARANTINE_PATH=outputs/coord_quarantine.jsonl
STAGE4_ALLOW_LOCAL_SHUFFLE_SMOKE=1 scripts/feasibility/stage4_smoke.sh
```

## Trainable/frozen and tensor contract

| component | Stage 4 status | contract |
|---|---|---|
| Stage 1/2 projection, geometry graph, Stage 3G trunk | frozen/eval | `G_t`, `C_res`; common checkpoint |
| Stage 3F force encoder and fusion | trainable | selected `F_t` only; atom `64x0e + 8x1o + 4x1e`, pair `32x0e` |
| e3nn flow decoder | trainable | six blocks, conditioning at 0/2/4, existing decoder |
| ODE sampler | fixed | existing Heun; `steps` is not NFE (`NFE=2*steps`) |

`force_current [B,N,3]` and all atom latents use the `AtomPacking` map.  Pair
rows are looked up by directed `(batch, src, dst, edge_kind, bond_type)` IDs;
new noisy-graph edges are zero/unavailable.  The bus has no predicted
`mu/logvar` and never receives `X_future`.

## Verification record

| check | result |
|---|---|
| four-arm target-free bus and future mutation invariance | PASS (fixture) |
| RF backward, finite gradient, frozen upstream | PASS (fixture) |
| Heun sampling with fixed condition bus | PASS (fixture) |
| strict checkpoint/hash guard | PASS (fixture) |
| Stage 0--3G and HeavyFlow regression suite | PASS (one environment skip) |
| real mdCATH four-arm smoke | NOT RUN: finalized real artifacts/data not selected |
| long chunk-rotation training/evaluation | NOT RUN: requires user approval and a reviewed trainer command |

The fixture results verify wiring only; they are not a feasibility or
performance claim.  Evaluation must be anchored one-step held-out generation
with fixed noise/targets and report RF loss, globally aligned heavy-atom and
backbone RMSD, torsion/geometry validity, diversity, and a fixed-feature energy
score by domain, temperature, and lag.

## Detached execution templates

For a separately reviewed, training-ready entrypoint, set the complete command
explicitly and then launch one of:

```bash
export STAGE4_TRAIN_CMD='python -m <reviewed_stage4_trainer> --config configs/feasibility/actual_force_stage4.yaml --resume /path/to/stage4.pt'
scripts/feasibility/train_stage4_tmux.sh
# or
scripts/feasibility/train_stage4_nohup.sh
```

The wrappers do not select checkpoints, start a full run, or replace the RF
objective.  Use the same command, seed streams, lag set `{1,2,4,8}`, domain
order, batch/atom budget, and validation noise IDs for all four arms.
