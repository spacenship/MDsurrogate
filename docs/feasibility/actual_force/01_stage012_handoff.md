# Actual-current-force feasibility: Stage 0--2 handoff

## Scope and status

This handoff implements only the feasibility foundation requested here:

- Stage 0: actual current heavy-atom force adapter and train-only scalar RMS
  normalizer artifact.
- Stage 1--2: a frozen, target-free adapter over the existing HeavyFlow
  geometry/context backbone.

It does not add a force head, loss, optimizer, training loop, Stage 3 decoder,
or Stage 4 flow integration.  In particular, no corpus training, checkpoint
overwrite, or data download was performed while adding this harness.

## Files and contracts

The standalone implementation lives under `feasibility/actual_force/`:

| File | Responsibility |
| --- | --- |
| `contracts.py` | `ActualForceBatch`, explicit history mask, stable per-atom identity and transform metadata. |
| `dataset.py` | Reuses `HeavyFlowTemporalPairDataset` and mdCATH topology verification. |
| `normalizer.py` | Streaming, train-only direct-force component RMS plus provenance guard. |
| `upstream.py` | Frozen Stage 1--2 geometry/context adapter and `GeometryCondition`. |
| `fit_normalizer.py` | Explicit full-train calibration command. |
| `run_stage012.py` | One-batch frozen checkpoint connectivity/dimension check. |

`ActualForceBatch` keeps the dense existing layout: `x_history [B,H,N,3]`,
`force_current_raw [B,N,3]`, normalized `force_current [B,N,3]`, and future
coordinates `x_future [B,N,3]`.  Current force comes directly from
`HeavyFlowTargets.force_current`; it is neither an energy gradient nor a
hydrogen-aggregated target.  The direct-force and coordinate sides carry the
same ordered `(chain, resid, insertion code, residue name, atom name,
topology index)` tuple.  A mismatch fails before use.

Stage 1--2 receives only `batch.geometry_input()`, which is the existing
`HeavyFlowCondition`.  That type has no current-force or future-coordinate
field.  `GeometryCondition` likewise exposes only atom/residue features,
mapping, masks, graph, temperature, lag and provenance.

## Data and transform decisions

- The existing mdCATH reader remains the authoritative source for domain,
  temperature, replica, raw frame, heavy-atom selection, residue ordering,
  coordinate units and force units.
- Existing temporal-pair checks enforce same trajectory, `t + Δ`, future
  availability, quarantine exclusions, and per-frame atom-order agreement.
  Feasibility lags are restricted to 1, 2, 4, or 8 ns (default 1 ns).
- History defaults to three frames with one-frame stride and
  `repeat_earliest`.  `history_mask` marks repeated pre-trajectory slots false
  rather than silently treating them as observed frames.
- Coordinates are treated as Å and centered in the existing geometry encoder;
  `TransformMeta` records the gauge.  Rigid translation affects coordinates,
  never force. Rotation is applied to force and coordinate vectors together.
- The normalizer is one global scalar component RMS over all valid direct heavy
  atom force components in the declared train split. It stores no per-axis
  mean, and it rejects a changed split/calibration manifest hash.

The fixed split must be created and saved before chunk rotation.  The adapter
uses the existing 500-domain `build_domain_chunks` policy, which retains a
non-empty remainder exactly once.  Stage 0 calibration is deliberately a
separate global streaming pass: it must cover every declared train chunk,
never validation or test data.

## Frozen upstream

`configs/feasibility/actual_force_stage012.yaml` declares the required reused
backbone shape: ESM-C-300M projected to 64, geometry
`96x0e + 24x1o + 8x1e + 8x2e`, 6 Å / 32-neighbor graph, 384-wide residue
context with four fusion blocks and eight heads, and two atom-refinement
blocks. Runtime assertions check the loaded irreps dimension and residue
context width.

`load_frozen_geometry_checkpoint` requires a real compatible HeavyFlow Stage-3
checkpoint (`model_state` and `config`) and freezes/evaluates the extracted
`context_encoder`.  A Stage-3 source is reported as a **force-pretrained
backbone**; it is not described as a force-supervision-free foundation. A
random or fixture checkpoint is not accepted by the loader contract.

## Commands

First create an immutable calibration JSON that identifies the exact corpus,
reader configuration, and audits to use; it is intentionally user-supplied so
the artifact cannot silently inherit an ambiguous data selection.

```bash
python -m feasibility.actual_force.fit_normalizer \
  --data-dir /path/to/mdcath \
  --split-manifest /path/to/physics_split.json \
  --calibration-manifest /path/to/actual_force_calibration.json \
  --quarantine-path /path/to/force_quarantine.json \
  --coord-quarantine-path /path/to/coord_quarantine.json \
  --output outputs/feasibility/actual_force_normalizer.json
```

Then check one fixed-split sample against an existing trained HeavyFlow
checkpoint without training a downstream head:

```bash
python -m feasibility.actual_force.run_stage012 \
  --checkpoint outputs/heavy_flow/stage3/<trained-checkpoint>.pt \
  --data-dir /path/to/mdcath \
  --split-manifest /path/to/physics_split.json \
  --calibration-manifest /path/to/actual_force_calibration.json \
  --normalizer outputs/feasibility/actual_force_normalizer.json \
  --quarantine-path /path/to/force_quarantine.json \
  --coord-quarantine-path /path/to/coord_quarantine.json
```

Neither command starts downstream force-head optimization. The first is only
the required data-wide normalizer fit; the second is a bounded Stage 0--2
forward check.

## Test evidence

`tests/feasibility/test_actual_force_stage012.py` covers:

1. dense shapes, masks, sample provenance, and heavy-atom identities;
2. early-frame repeat policy and explicit history mask;
3. same-trajectory future offsets at every allowed lag;
4. force/coordinate atom-order mismatch rejection;
5. rotation/translation behavior for force and coordinates;
6. target exclusion from Stage 1--2;
7. frozen-upstream invariance, fixture rejection, and dimension checks;
8. train-only scalar RMS, artifact round-trip and provenance mismatch failure;
   and
9. 500-domain chunk coverage with a retained remainder.

Run with the project environment:

```bash
/home/ubuntu/miniforge3/envs/md/bin/python -m pytest -q tests/feasibility/test_actual_force_stage012.py
```

## Readiness and blockers for Stage 3G

The Stage 0--2 boundary is ready for a new actual-current-force head only
after these external artifacts are selected and verified: a fixed production
split manifest, force and coordinate quarantine audits, immutable calibration
manifest, its resulting all-train RMS artifact, and a real compatible frozen
checkpoint.  The repository contains existing Stage-3 checkpoint artifacts,
but this handoff does not claim any one of them has been independently
validated as the chosen feasibility source.  The Stage-3G owner must record
the selected checkpoint hash, its upstream training provenance, the normalizer
artifact hash, and the output of the connectivity command before fitting the
new head.
