# HeavyFlow v4 joint force and flow training

## Current implementation

The regular `experiments.heavy_flow.train_flow` path remains the frozen-upstream Stage 4 trainer. The new `experiments.heavy_flow.train_joint_force_flow` entry point implements a separate v4 joint mode. Its architecture contract is `heavy_flow_v4_ca_backbone_normalized_softplus_variance`; it does not migrate v2 atom-refinement checkpoints.

For each source condition, joint training runs the history-aware context encoder and physics predictor once. That shared `h_t, Z_t` graph feeds both the source-frame force mean and the flow decoder. The decoder continues to consume residue/atom context, atom scalar/vector/axial physics features, edge scalar pair features, the predicted force mean, and a fixed force log-variance input. Recomputed geometry at each flow state remains in the existing e3nn decoder path. The frozen ESM-C body has no gradients; its sequence projection remains trainable. The variance-only `LayerNorm` and linear branch are frozen and omitted from the optimizer.

Each optimizer update combines:

```text
L = lambda_force * masked_normalized_component_MSE
  + lambda_flow * existing_rectified_flow_MSE
  + geometry_scale * existing_endpoint_geometry_regularizer
```

The force term uses the existing physical force mean and GT in `kcal/mol/angstrom`, divides both by the one scalar component-RMS normalizer, computes the mean of the three squared Cartesian residuals per atom, then averages valid atoms per protein and valid proteins equally. The normalizer is fitted on training source-frame force arrays only. It is not fitted on validation or future-frame targets. In MSE mode, the decoder receives normalized variance `1` (normalized log-variance `0`), represented at its existing physical-log-variance API boundary by `2 log(force_scale)`. This is a fixed compatibility input, not a calibrated uncertainty prediction.

The flow target still comes from the existing source/future RF path: the future coordinates are Kabsch-aligned to the current frame for target construction, noise and interpolation remain unchanged, and `s` is sampled as flow time. Physical prediction lag remains a separate condition used in the existing base-noise scale and decoder features. Future coordinates and source GT forces do not enter the condition encoder or become decoder inputs as labels.

`HeavyFlowTemporalPairDataset` obtains the source force, source geometry, history, and future coordinates from one `(domain, temperature, replica)` trajectory. It checks atom and residue mapping against the current frame. Pair construction drops histories/futures that cross a temporal split block, drops force-quarantined trajectories, and requires a future frame. The train-only force normalizer streams force arrays in the same represented heavy-atom order as the model. The checkpoint records the pair-key hash, split manifest, history/lag, architecture/config, normalizer contract, source checkpoint provenance, optimizer, step, and RNG states.

| Parameter path | Optimizer | Force MSE gradient | Flow gradient |
|---|---:|---:|---:|
| Frozen ESM-C body | No | No | No |
| ESM-C projection and geometry/context encoder | Yes | Yes | Yes |
| Physics predictor atom features used by force mean | Yes | Yes | Yes |
| Decoder-consumed atom and pair physics features | Yes | Atom mean path; pair latent is not a direct force-head input | Yes, including pair latent |
| Force mean head | Yes | Yes | Yes, because decoder consumes predicted mean |
| Variance-only normalization/linear branch | No; frozen | No | No; decoder gets fixed normalized variance 1 |
| Flow decoder | Yes | No | Yes |

The pair latent participates in decoder edge-message computation; it is not a detached reporting head. A flow-only backward test checks nonzero finite gradients on the decoder-consumed pair latent and its physics predictor, and separately checks the force-mean route used by the decoder. The force loss has no decoder gradient. This mode does not train or calibrate uncertainty.

## Training paths

The defaults live in [stage4_joint.yaml](../configs/heavy_flow/stage4_joint.yaml). Both objectives are active from update one (`lambda_force=1`, `lambda_flow=1`); these are initial values, not tuned loss balancing. Upstream and decoder use separate nonzero learning rates. The trainer checks finite nonzero gradients for context, physics, force mean, and decoder before every optimizer update, logs their norms, and rejects missing source force labels or incompatible initialization.

Three paths are implemented:

1. **Scratch:** initialize v4 upstream and decoder, fit the train-split normalizer, then jointly optimize both. A Stage 3 checkpoint is not required.
2. **Stage 3 initialization:** load a strictly compatible, force-trained v4 Stage 3 checkpoint and its normalizer; initialize decoder and joint optimizer fresh. Upstream remains trainable from the first joint update.
3. **Joint resume:** strictly restore model, optimizer, normalizer, split/pair identity, global step, and random generator state. Resume rejects a changed config, architecture, split, or pair list.

The existing frozen Stage 4 loader accepts a completed joint checkpoint as an upstream source. It loads the upstream weights and freezes them for ordinary decoder-only training. A v2 or metadata-incomplete checkpoint is rejected; use scratch for a new v4 run.

## Commands

Run from the repository root after the local mdCATH shards and strict ESM-C embedding cache are present. The config points to `data/` and `outputs/heavy_flow/esmc_cache`; cache misses fail rather than triggering a download. `CUDA_VISIBLE_DEVICES=6` exposes physical GPU 6 as process-local `cuda:0`; change `6` to a free GPU if needed.

Joint scratch:

```bash
cd /data1/miplab/wjyang/MDsurrogate
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. conda run -n md python -m experiments.heavy_flow.train_joint_force_flow \
  --config configs/heavy_flow/stage4_joint.yaml \
  --upstream-config configs/heavy_flow/stage3.yaml \
  --data-dir data \
  --output-dir outputs/heavy_flow/stage4_joint_v4 \
  --device cuda:0
```

Initialize from a compatible v4 Stage 3 checkpoint (replace the example path):

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. conda run -n md python -m experiments.heavy_flow.train_joint_force_flow \
  --config configs/heavy_flow/stage4_joint.yaml \
  --upstream-config configs/heavy_flow/stage3.yaml \
  --data-dir data \
  --init-upstream-checkpoint outputs/heavy_flow/stage3_v4/checkpoint.pt \
  --output-dir outputs/heavy_flow/stage4_joint_v4_from_stage3 \
  --device cuda:0
```

Resume adds the configured number of optimizer updates (default 1,000) to the saved global step; use the same config and output directory:

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. conda run -n md python -m experiments.heavy_flow.train_joint_force_flow \
  --config configs/heavy_flow/stage4_joint.yaml \
  --upstream-config configs/heavy_flow/stage3.yaml \
  --data-dir data \
  --resume-joint-checkpoint outputs/heavy_flow/stage4_joint_v4/checkpoint.pt \
  --output-dir outputs/heavy_flow/stage4_joint_v4 \
  --device cuda:0
```

After joint training, continue with the preserved frozen-upstream Stage 4 path if desired:

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. conda run -n md python -m experiments.heavy_flow.train_flow \
  --config configs/heavy_flow/stage4.yaml \
  --stage3-checkpoint outputs/heavy_flow/stage4_joint_v4/checkpoint.pt \
  --data-dir data \
  --output outputs/heavy_flow/stage4_frozen_from_joint/checkpoint.pt \
  --device cuda:0 \
  --max-domains 1 --max-samples 2 --steps 4
```

That last command is only the existing trainer's small smoke path: its CLI defaults to one domain, two pairs, and four updates. It is not a full Stage 4 schedule. The frozen baseline remains available with a compatible force-optimized v4 Stage 3 checkpoint passed through `--stage3-checkpoint`.

The joint commands run the full trainer; by default they perform the configured 1,000 updates over the leakage-safe training pair set. Scratch first streams source-force arrays to fit the train-split normalizer. Init and resume reuse the checkpoint normalizer and do not refit it. ESM-C is cache-only, so cache misses fail rather than downloading model weights or embeddings. No full dataset scan, download, or production training run was started while implementing this change.

## Verification and limits

The CPU fixture tests check normalized MSE reduction and scale invariance, force-only gradients through context/physics/mean but not decoder/variance, flow-only gradients through decoder-consumed pair latent and its physics predictor/context/force-mean paths, two joint optimizer updates, frozen ESM body and variance branch, strict checkpoint round-trip with identical upstream outputs, a compatible Stage 3 initialization fixture, and rejection of a v2 checkpoint. Proper rotations and reflections plus translation are checked across joint history, force/physics outputs, and generated velocity. Existing Stage 2 geometry, Stage 3/4 handoff, frozen-flow, temporal-pair, and equivariance regressions are also run.

One local mdCATH sample was separately checked through the temporal-pair loader: domain `1a0rP01`, 320 K, replica `0`, source frame 146, history `(144, 145, 146)`, future frame 147, 1,017 represented heavy atoms. Its loaded source-force array exactly matched the reader's force rows in that atom order. This validates the data contract only; no ESM/model forward or real-data optimizer update was performed.

These fixtures demonstrate that code paths and checkpoint transfer work; they are not a trained model or evidence of convergence. This environment has no available CUDA device (`torch.cuda.is_available() == False`, device count 0); no real mdCATH joint forward/backward, GPU memory run, or long training was run. Validate ESM cache coverage and GPU memory with a short run before scheduling full training; inspect the logged component losses and per-group gradient norms to tune the initial coefficients if needed.

The previously used `heavy_flow_v2_geometry_context_pair_messages` checkpoint cannot initialize this architecture: its atom-refinement architecture and strict state/config contract differ from v4 C-alpha backbone. Joint scratch therefore needs no Stage 3 checkpoint and is the compatible path when only that v2 artifact is available. A force-optimized Stage 3 checkpoint can initialize joint training only when its architecture and serialized model/history config exactly match v4; then upstream weights and its normalizer are reused while decoder and joint optimizer start fresh. No trained joint checkpoint exists yet.
