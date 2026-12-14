"""Bounded Stage 3 input pipeline and DDP loss/update utilities."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import random
import os
import sys
import json
import traceback
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from force_md.heavy_flow import collate_heavy_flow, force_loss


def report_training_failure(*, phase: str, step=None) -> None:
    """Report the active exception before cleanup; failed DDP workers exit now.

    Do not call any collective or CUDA API here: a peer may already be waiting
    in NCCL. os._exit lets torchrun observe failure and terminate the peers,
    without hanging in process-group or reader-thread destructors.
    """
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    try:
        print(json.dumps({"event": "training_failed", "rank": os.environ.get("RANK", "0"),
                          "local_rank": os.environ.get("LOCAL_RANK", "0"),
                          "phase": phase, "global_step": step}), file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
    finally:
        if distributed:
            os._exit(1)


def rank_world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def rank_zero_call(function):
    """Propagate rank-zero I/O failures, rather than leaving peers waiting."""
    rank, world = rank_world()
    result = [None, None]
    if rank == 0:
        try:
            result[0] = function()
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(result[1])
    return result[0]


def capture_rng() -> list[dict[str, Any]]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}
    _, world = rank_world()
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, state)
    else:
        states[0] = state
    return states


def restore_rng(states: list[dict[str, Any]]) -> None:
    rank, world = rank_world()
    if len(states) != world:
        raise ValueError("exact RNG resume requires the saved world size")
    state = states[rank]
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"].cpu())


def batch_indices(size: int, batch_size: int, rank: int, world: int, step: int) -> list[int]:
    """Exact epoch coverage without DistributedSampler's duplicate padding."""
    width = batch_size * world
    epoch_steps = (size + width - 1) // width
    start = (step % epoch_steps) * width + rank * batch_size
    return list(range(start, min(start + batch_size, size)))


def batches(dataset, *, batch_size: int, start_step: int, steps: int, prefetch: int, accumulation_steps: int = 1):
    """One HDF5 reader thread; bounded CPU batches, no forked HDF5/CUDA state.

    Stage 3 frame construction is deterministic and does not consume RNG.
    Always join before the caller closes the reader, including on exceptions.
    """
    rank, world = rank_world()

    def read(step):
        indices = batch_indices(len(dataset), batch_size * accumulation_steps, rank, world, step)
        group = []
        for micro in range(accumulation_steps):
            selected = indices[micro * batch_size:(micro + 1) * batch_size]
            sample = collate_heavy_flow([dataset[i] for i in (selected or [0])])
            mask = sample.targets.force_mask
            if mask is None:
                mask = sample.condition.atom_mask
            active = int(mask.any(dim=-1).sum()) if selected else 0
            group.append((sample, active))
        return group[0] if accumulation_steps == 1 else group

    if not prefetch:
        for step in range(start_step, steps):
            yield read(step)
        return
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage3-input")
    pending = deque()
    iterator = iter(range(start_step, steps))
    try:
        for _ in range(prefetch):
            step = next(iterator, None)
            if step is not None:
                pending.append(executor.submit(read, step))
        while pending:
            batch = pending.popleft().result()
            step = next(iterator, None)
            if step is not None:
                pending.append(executor.submit(read, step))
            yield batch
    except (Exception, KeyboardInterrupt):
        report_training_failure(phase="input_prefetch")
        raise
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


class PhysicsObjective(torch.nn.Module):
    """Return only the scalar loss to DDP's unused-parameter traversal.

    Traverse actual loss dependencies, including force-message pair latents
    and axial invariants used by variance. Empty graphs and irrep selection
    can still leave individual parameters unused.
    """
    def __init__(self, model, normalizer, loss_config):
        super().__init__()
        self.model = model
        self.normalizer = normalizer
        self.loss_config = loss_config

    def forward(self, sample, global_step=None):
        output = self.model(sample.condition)
        return force_loss(output.force_distribution, sample.targets, sample.condition,
                          normalizer=self.normalizer, config=self.loss_config, global_step=global_step)


def train_stream(model, dataset, optimizer, *, normalizer, steps, batch_size,
                 loss_config, step_offset, progress_callback, start_step=0,
                 prefetch=1, accumulation_steps=1):
    if accumulation_steps < 1 or steps < 1 or batch_size < 1 or not 0 <= start_step < steps or prefetch < 0:
        raise ValueError("invalid steps, batch size, start step or prefetch depth")
    if not len(dataset) or step_offset < 0:
        raise ValueError("empty dataset or negative step offset")
    rank, world = rank_world()
    device = next(model.parameters()).device
    model.train()
    objective_model = PhysicsObjective(model, normalizer, loss_config)
    if world > 1:
        objective_model = DistributedDataParallel(
            objective_model, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True, broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    losses = []
    from force_md.heavy_flow.force_losses import ForceLossConfig
    schedule = loss_config or ForceLossConfig()
    previous_phase = None
    stream = batches(dataset, batch_size=batch_size, start_step=start_step,
                     steps=steps, prefetch=prefetch, accumulation_steps=accumulation_steps)
    local_step = start_step
    try:
        for local_step, group in enumerate(stream, start=start_step):
            global_step = step_offset + local_step
            phase = schedule.phase(global_step)
            if phase != previous_phase and rank == 0:
                print(json.dumps({"event": "force_loss_phase", "loss_phase": phase,
                                  "global_step": global_step + 1,
                                  "mse_warmup_steps": schedule.mse_warmup_steps}), flush=True)
            previous_phase = phase
            if accumulation_steps == 1:
                group = [group]
            optimizer.zero_grad(set_to_none=True)
            count = torch.tensor(float(sum(active for _, active in group)), device=device)
            if world > 1:
                dist.all_reduce(count)
            mean_loss = torch.zeros((), device=device)
            for sample, active in group:
                sample = sample.to(device)
                objective = objective_model(sample, global_step)
                finite = torch.isfinite(objective).to(torch.int32)
                if world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not bool(finite):
                    raise FloatingPointError(f"non-finite Stage 3 loss at step {step_offset + local_step}")
                # Every microbatch synchronizes DDP, including empty tail ranks.
                # Normalize across the full accumulation group by active proteins.
                weighted = objective * (world * active / count.clamp_min(1))
                weighted.backward()
                mean_loss += objective.detach() * active / count.clamp_min(1)
                del weighted, objective, sample
            grad_finite = torch.ones((), dtype=torch.int32, device=device)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    grad_finite.mul_(torch.isfinite(parameter.grad).all().to(torch.int32))
            if world > 1:
                dist.all_reduce(grad_finite, op=dist.ReduceOp.MIN)
            if not bool(grad_finite):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"non-finite Stage 3 gradient at step {step_offset + local_step}; optimizer not updated")
            optimizer.step()
            if world > 1:
                dist.all_reduce(mean_loss)
            losses.append(float(mean_loss))
            # Release large autograd outputs before checkpoint I/O.
            del group
            if progress_callback is not None:
                progress_callback(local_step + 1, losses[-1])
    except (Exception, KeyboardInterrupt):
        report_training_failure(phase="train_stream", step=step_offset + local_step + 1)
        raise
    finally:
        stream.close()
    return losses
