# Actual-current-force feasibility: Stage 3G handoff

## Status

Stage 3G is implemented as **HF-Geo: geometry-input, common pretrained
backbone**.  This label is deliberate: its source checkpoint may have been
optimized with force supervision, so it is not a force-supervision-free
baseline.

The implementation is a refactor and compatibility adapter only.  It does
not add Stage 3F, a flow decoder, an optimizer, corpus training, or a data
download.

## Boundary and reused computation

```text
ActualForceBatch --geometry_input()--> frozen Stage 1/2 --> GeometryCondition
GeometryCondition --> frozen GeometryPhysicsTrunk --> GeometryLatents
GeometryLatents --> LegacyForceReadout (explicit diagnostic opt-in only)
```

`GeometryPhysicsTrunk` in `feasibility/actual_force/stage3g.py` directly
wraps the existing `force_md.heavy_flow.PhysicsPredictor`.  Its only inputs are
the existing target-free `HeavyFlowCondition`, frozen Stage 1/2 atom context,
and the graph made from the current `X_t` coordinate frame.  It does not
accept `force_current`, an energy gradient, `x_future`, or a neighbor graph
made from future coordinates.

The reused ordering is exact:

1. Existing `PhysicsPredictor._pair_latent` forms `Z_geo_pair` from `C_atom`,
   current-graph radius/type/bond features, and endpoint invariants.
2. That same pair tensor is appended to the existing edge features used by
   all three equivariant message blocks; it was not moved across a block.
3. The existing scalar/polar/axial projections after the blocks are joined,
   without another learned projection, as `Z_geo_atom`.
4. The old `ForceHead` is available only through `LegacyForceReadout` and
   receives the original `PhysicsState` reconstructed by the adapter.

Thus `Z_geo_pair` is a learned interaction representation, not an actual
pair-force decomposition; `Z_geo_atom` is likewise a geometry-derived latent,
not a force target or prediction.

## Actual dimensions and layout

The repository configuration `configs/heavy_flow/stage3.yaml` declares, and
the strict Stage 3G loader requires, these actual dimensions:

| Output | Existing source | Irreps/layout | Width |
| --- | --- | --- | --- |
| `Z_geo_atom` | scalar/vector/axial projections after 3 blocks | `64x0e + 8x1o + 4x1e`; packed `[M, 64 | 8×3 | 4×3]` | 100 |
| `Z_geo_pair` | `_pair_latent` before the blocks and supplied to their messages | `32x0e`, `[E,32]` invariant scalar | 32 |
| legacy diagnostic | existing `ForceHead` only | dense `mu [B,N,3]`, `logvar [B,N,1]` | not part of `GeometryLatents` |

The polar `1o` and axial `1e` fields both use a Cartesian width of three, but
have their respective parity in the declared `atom_irreps`.  The pair latent
is invariant/even (`0e`), rather than an equivariant vector.  Pair rows are
directed source-to-destination rows of the current graph.

## Typed output and Stage 4 lookup contract

`GeometryLatents` includes packed atom latent/mapping, atom and sample IDs
from Stage 0, `pair_latent`, `pair_edge_index [E,3]` as `(batch, src_local,
dst_local)`, pair mask/type metadata, the source graph, and coordinate-gauge
provenance.  `GeometryCondition` keeps the Stage 1/2 atom/residue context,
masks, atom-to-residue mapping, temperature, lag, and target-free source
condition; it has no `mu_pred` or `logvar_pred` field.

`PairLatentLookup` is the sparse Stage 4 bridge.  A source graph can contain
both spatial and covalent rows for the same endpoint triple, so its unique key
is `(batch, src_local, dst_local, edge_kind, bond_type)`.  The endpoint triple
remains exposed as required, while kind/bond fields prevent an arbitrary
choice between overlapping rows.  Lookup is order-independent and directed:

- a current matching edge returns its latent and `available=True`;
- a new nonbonded `X_s` edge returns a zero 32-vector and `available=False`;
- a missing covalent query raises instead of silently using another edge;
- batch is part of the key, so cross-protein endpoints cannot leak; and
- no dense atom-pair (`N²`) tensor is created.

## Checkpoint and freeze behavior

`load_frozen_geometry_physics_checkpoint()` loads the existing full Stage-3
model once, strictly, then extracts the frozen Stage 1/2 adapter, Stage 3G
predictor, and optional legacy head from those same weights.  The shared
`load_trained_stage3_model()` requires a `stage3_atom_physics` checkpoint with
`force_optimized` provenance and at least one optimizer step.  It applies the
explicit (currently empty) `STAGE3_CHECKPOINT_KEY_MIGRATIONS` map and rejects
every missing or unexpected key; it does not use `strict=False`.

Loader metadata records the resolved checkpoint path, upstream training
record, content SHA-256 over the loaded state mapping, migration map, key
results, and parameter counts.  It also records the 100D/32D contract and
reports `training_ready: false`: Stage 3G itself is frozen feasibility input,
not a new upstream training run.  `FrozenGeometryAdapter`,
`GeometryPhysicsTrunk`, and `LegacyForceReadout` override `.train()` so an
outer training module cannot put frozen dropout/normalization layers into
train mode.  Their parameters have `requires_grad=False` and must not enter a
downstream optimizer.

No concrete compatible checkpoint was selected by this implementation: the
checked output tree has corpus normalizer/progress artifacts but no discovered
`.pt`, `.pth`, or `.ckpt` checkpoint.  Therefore there is no recorded source
weight hash or formal held-out feasibility result yet.  A selected checkpoint
must also be audited against the fixed production split before reporting a
held-out result; missing split provenance or any test-domain pre-exposure is a
blocker, not an assumption of validity.  Without such a checkpoint the code
supports contract dry runs only and must not be called training-ready.

## Tests run

`tests/feasibility/test_actual_force_stage3g.py` covers:

1. exact latent and legacy mean/log-variance equality against the pre-refactor
   predictor/head path (`float32`, `atol=rtol=1e-6`);
2. invariance when direct current force or future target is changed;
3. atom polar/axial rotation equivariance and scalar/pair invariance;
4. stable sparse lookup across graph row reorder, new/reversed/cross-batch
   queries, including required bond behavior;
5. empty edge, padded layout, finite backward behavior;
6. frozen gradient/value and train/eval behavior; and
7. one smoke through the existing 500-domain rotation-plan harness, without a
   replacement chunk implementation.

Run the Stage 0--3G feasibility contracts with:

```bash
/home/ubuntu/miniforge3/envs/md/bin/python -m pytest -q \
  tests/feasibility/test_actual_force_stage012.py \
  tests/feasibility/test_actual_force_stage3g.py
```

Stage 3F can now consume `GeometryCondition` and `GeometryLatents` directly.
