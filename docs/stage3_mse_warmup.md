# Stage 3 force MSE warm-up

Use `configs/heavy_flow/stage3_mse_warmup.yaml` for a fresh run. Its
`loss.mse_warmup_steps: 1000` is an initial experimental choice, not a validated
optimum. The original `stage3.yaml` retains NLL-only behavior; omitting the field
or setting it to zero disables warm-up.

Optimizer updates 1–1000 minimize `mean_xyz(((predicted_force - GT_force) / scale)^2)`.
As with NLL, the reduction averages valid atoms within each protein, then active
proteins. The existing training force RMS normalizer is reused. During this phase
the log-variance head receives no gradient or AdamW weight decay; the mean and its
upstream atom/pair message path are trained. Update 1001 switches to the existing
Gaussian NLL and trains the variance head as well. No force-head architecture or
normalizer definition changes.

The schedule uses completed global optimizer updates, not microbatches, frames,
epochs, or chunk-local steps. All accumulation microbatches use the same phase.
Chunk handoff and exact resume retain the global step and loss config. Checkpoints
also record `loss_schedule` with the next phase. `force_loss_phase` log events mark
the starting phase and transitions. MSE and NLL have different scales: a jump at
the transition is expected and their loss values should not be compared directly.
Inference/diagnostic calls without a training step continue to evaluate NLL.

Example fresh batch32 run (GPU 6,7 are selected by the existing corpus launcher):

```bash
cd /data1/miplab/wjyang/MDsurrogate
bash scripts/run_stage3_batch32_restart.sh \
  --config configs/heavy_flow/stage3_mse_warmup.yaml \
  --work-dir data_rotation_v2_batch32_mse1000 \
  --output-dir outputs/heavy_flow/stage3_v2_batch32_mse1000/corpus
```

This retains effective batch 32 (two ranks × four samples × four accumulation
steps), normalizer reuse, chunk 0 start for a fresh output directory, and the
existing stop after chunk 5. Progress is stored in `work-dir/state.json`, so both
work and output directories must be separate for a fresh experiment. Re-running
the same command resumes that work directory's checkpoints; warm-up does not
restart at each chunk. Do not use the existing
NLL-only output directory with this config: strict resume correctly rejects a
changed loss config. A fresh run tests prevention of the initial variance-driven
loss collapse; adding warm-up does not retroactively repair an old checkpoint.

Warm-up removes variance-based downweighting of mean errors during the initial
phase. It does not prove the cause of the plateau or guarantee improved held-out
accuracy. Compare force RMSE, correlation and variance calibration after training.

Validation: 35 CPU tests passed across `test_force_warmup.py`,
`test_physics_runtime.py`, `test_stage3_physics.py`, and `test_evaluate_physics.py`.
These cover normalized/masked MSE, mean and pair gradients, unchanged variance-head
weights during warm-up, finite updates across the NLL transition, and two-process
Gloo checkpoint resume across the phase boundary. No GPU training or long training
run was started for this change.
