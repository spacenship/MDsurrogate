# Stage 4 joint corpus rotation

`run_stage4_joint_corpus.sh` trains the v4 joint force and rectified-flow model over the pinned mdCATH plan in `outputs/heavy_flow/stage3_v2/corpus_plan.json`. The default stop is inclusive chunk 5 (chunks 0–5, 500 domains each). The runner resumes from its own state and the full joint checkpoint in `outputs/heavy_flow/stage4_joint_v4_corpus/`.

The runner reuses the Stage 3 rotation downloader, retry pacing, force/coordinate audits, and ESM-C precompute cache. It keeps the active chunk and downloads the next chunk in a background preparation thread while Stage 4 trains. It evicts a chunk only after the Stage 4 checkpoint and rotation state are committed. At the end of chunk 5 it removes the speculative chunk 6, prepares chunk 0 for the next cycle, and sets the next cycle to start at chunk 0. A cycle boundary resumes the same model, optimizer, force normalizer, RNG state, and global optimizer step from the previous cycle's checkpoint.

The stop limit can be changed only at a fully committed cycle boundary. For example, after completing the initial 0–5 run, a later run may use `--stop-after-chunk -1` to continue from the same checkpoint through the rest of the pinned corpus; changing the limit in the middle of a cycle is rejected.

The joint checkpoint stores the corpus-plan digest, chunk and cycle position, optimizer state, upstream and decoder weights, normalizer, data provenance, and split manifest. Every chunk uses the immutable train/validation/test roles from the global corpus plan; the runner rejects a chunk whose domain set differs from the plan. Mid-chunk resume also checks its pair-index digest and split manifest.

The existing `outputs/heavy_flow/stage3/chunk_rotation_normalizer.json` is reused after validating that it represents direct heavy-atom force RMS in kcal/mol/angstrom. The runner does not scan the corpus to refit the normalizer. `training.steps` in `stage4_joint.yaml` is applied per chunk by this runner; its current value is 1000, so a complete 0–5 cycle performs 6000 optimizer updates unless overridden with `--steps-per-chunk`.

At initial setup, verified chunk 0 from `data_rotation_v2_batch32/chunk_0000` was hard-linked into the Stage 4 work directory. After the active rotation moved to its own `data_rotation_stage4_joint_v4` directory, the 314 GB legacy `data_rotation_v2_batch32` directory was removed. A later fresh setup can omit `--chunk0-source`; if chunk 0 is absent from the Stage 4 work directory, the runner downloads it. The chunk-0 quarantine record, ESM-C cache, and training checkpoints remain in their Stage 4/output locations.

```bash
GPU=5 bash scripts/run_stage4_joint_corpus.sh
```

Useful overrides include `GPU=6`, `--batch-size 1`, `--steps-per-chunk 1000`, `--stop-after-chunk 5`, and paths for `--work-dir`, `--output-dir`, `--plan`, and `--chunk0-source`. The runner defaults to one visible GPU (`GPU=5`) and the joint config's batch size and steps.
