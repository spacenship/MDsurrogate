"""Separate, bounded real-data force accuracy/calibration experiment.

Run from repository root with PYTHONPATH=.:src. Default head scope caches
frozen upstream PhysicsStates; full scope updates all originally trainable
upstream weights too. Validation labels never enter optimizer updates.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.heavy_flow.train_physics import build_stage3_model
from experiments.heavy_flow.calibrated_force import (
    CalibratedForceHead, calibrated_objective, force_diagnostics, valid_mask, save_experiment,
)
from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow.physics_dataset import HeavyFlowPhysicsFrameDataset
from force_md.heavy_flow.history import HistoryConfig


def choose_keys(keys, count):
    # One nonzero frame per domain, excluding repeated frame-zero histories.
    selected, domains = [], set()
    for key in keys:
        if key['frame'] >= 2 and key['domain'] not in domains:
            selected.append(key)
            domains.add(key['domain'])
            if len(selected) == count:
                return selected
    raise ValueError(f'not enough distinct-domain nonzero frames for count={count}')


def summary(rows):
    values = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    values['rmse'] = math.sqrt(values['mse'])
    values['mse_ratio_zero'] = values['mse'] / values['zero_mse']
    values['sigma_rms'] = math.sqrt(sum(r['sigma_rms']**2 for r in rows) / len(rows))
    values['physical_logvar_min'] = min(r['physical_logvar_min'] for r in rows)
    values['physical_logvar_max'] = max(r['physical_logvar_max'] for r in rows)
    values['frames'] = len(rows)
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default='outputs/heavy_flow/stage3_v2/corpus/corpus_0004_latest.pt')
    p.add_argument('--output', required=True, help='new output directory; existing paths are rejected')
    p.add_argument('--data-dir', help='defaults to checkpoint data identity')
    p.add_argument('--scope', choices=['head', 'full'], default='head')
    p.add_argument('--device', default='cpu')
    p.add_argument('--steps', type=int, help='default: head 200, full 20')
    p.add_argument('--train-frames', type=int, default=2)
    p.add_argument('--val-frames', type=int, default=1, help='frames for EACH validation split')
    p.add_argument('--lr', type=float, help='default: head 3e-3, full 1e-4')
    p.add_argument('--mse-warmup', type=int, default=0,
                   help='optional mean-only first updates; default directly tests corrected NLL')
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if args.steps is None:
        args.steps = 200 if args.scope == 'head' else 20
    if args.lr is None:
        args.lr = 3e-3 if args.scope == 'head' else 1e-4
    if min(args.steps, args.train_frames, args.val_frames, args.eval_every, args.threads) < 1:
        p.error('counts must be positive')
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.mse_warmup < args.steps:
        p.error('invalid lr or warmup')
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    events = output / 'events.jsonl'
    started = time.monotonic()

    def emit(event, **data):
        record = {'event': event, 'elapsed_seconds': round(time.monotonic()-started, 3), **data}
        encoded = json.dumps(record, allow_nan=False)
        print(encoded, flush=True)
        with events.open('a') as handle:
            handle.write(encoded + '\n')

    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    scale = float(payload['normalizer']['scale'])
    model_config = payload['config']
    identity = payload['chunk_rotation']['normalizer_fit_identity']
    data_dir = Path(args.data_dir or identity['data_dir'])
    selected = {split: choose_keys(payload['split_manifest'][split], count)
                for split, count in [('train', args.train_frames),
                                     ('same_domain_validation', args.val_frames),
                                     ('unseen_domain_validation', args.val_frames)]}
    metadata = {'arguments': vars(args), 'base_checkpoint': str(Path(args.checkpoint).resolve()),
                'base_step': payload['step'], 'normalizer': payload['normalizer'],
                'selected_frames': selected, 'parameterization': 'softplus_normalized_variance_v1',
                'scope': args.scope, 'fresh_optimizer': True,
                'metric_weighting': 'equal frame/protein; RMSE=sqrt(mean frame MSE)',
                'coverage_definition': 'marginal xyz coverage; nominal 0.682689 and 0.95',
                'validation_used_for_optimization': False,
                'split_labels': 'Inherited from source corpus; same_domain_validation need not share a domain with the tiny train panel.'}
    (output / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    emit('loading', scope=args.scope, selected_frames=selected)
    model = build_stage3_model(payload['config'], device=args.device)
    model.load_state_dict(payload['model_state'], strict=True)
    model.eval()
    panels, legacy = {}, {}
    for split, keys in selected.items():
        panels[split], legacy[split] = [], []
        for key in keys:
            reader = MdCathDataset(MdCathConfig(
                data_dir=str(data_dir), represented_scope='heavy_atom', load_plm=False,
                frames_per_trajectory=4,
                quarantine_path=str(data_dir/'mdcath_force_quarantine.json'),
                coord_quarantine_path=str(data_dir/'mdcath_coord_quarantine.json')),
                domains=[key['domain']])
            try:
                ds = HeavyFlowPhysicsFrameDataset(reader, [key],
                    history_config=HistoryConfig.from_config(payload['config']))
                if len(ds) != 1:
                    raise ValueError(f'selected frame excluded by history quarantine: {key}')
                sample = ds[0].to(args.device)
                if not bool(valid_mask(sample).any()):
                    raise ValueError(f'no valid force labels: {key}')
                with torch.no_grad():
                    original = model(sample.condition)
                    legacy[split].append(force_diagnostics(original.force_distribution, sample, scale))
                    # Remove force enrichments; only upstream target-free latents are reused.
                    state = dataclasses.replace(original.physics_state, force_mean=None, force_logvar=None)
                panels[split].append((sample, state))
                emit('frame_loaded', split=split, key=key, atoms=int(valid_mask(sample).sum()))
            finally:
                reader.close()
    old_head = model.force_head
    model.force_head = CalibratedForceHead(old_head.scalar_dim,
        vector_channels=old_head.vector_channels, force_scale=scale).to(args.device)
    with torch.no_grad():
        model.force_head.vector_weight.copy_(old_head.vector_weight)
    del old_head, original, payload
    if args.scope == 'head':
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.force_head.requires_grad_(True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    # Old variance moments are intentionally not restored.
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
    emit('legacy_baseline', metrics={split: summary(rows) for split, rows in legacy.items()})

    def predict(sample, state):
        return (model.force_head(state) if args.scope == 'head'
                else model(sample.condition).force_distribution)

    def evaluate(step):
        model.eval()
        rows = {}
        with torch.no_grad():
            for split, panel in panels.items():
                rows[split] = [force_diagnostics(predict(sample, state), sample, scale)
                               for sample, state in panel]
        result = {'step': step, 'summary': {split: summary(r) for split, r in rows.items()},
                  'per_frame': rows}
        emit('evaluation', step=step, metrics=result['summary'])
        return result

    evaluations = [evaluate(0)]
    # Default NLL-only makes before/after mean and calibration changes interpretable.
    order, gradient_log = [], []
    for step in range(1, args.steps + 1):
        if not order:
            order = torch.randperm(len(panels['train'])).tolist()
        sample, state = panels['train'][order.pop()]
        model.train(args.scope == 'full')
        optimizer.zero_grad(set_to_none=True)
        prediction = predict(sample, state)
        loss = calibrated_objective(prediction, sample, scale, mse_only=step <= args.mse_warmup)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at {step}')
        loss.backward()
        for parameter in parameters:
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                raise FloatingPointError(f'non-finite gradient at {step}')
        vg = model.force_head.logvar.weight.grad
        variance_gradient = float(vg.norm()) if vg is not None else 0.
        preclip = float(torch.nn.utils.clip_grad_norm_(parameters, 10.0))
        optimizer.step()
        gradient_log.append({'step': step, 'loss': float(loss.detach()),
                             'variance_weight_gradient_norm': variance_gradient,
                             'gradient_norm_before_clip': preclip})
        if args.scope == 'full' or step == 1 or step % 10 == 0:
            emit('train', **gradient_log[-1])
        if step % args.eval_every == 0 or step == args.steps:
            evaluations.append(evaluate(step))
    results = {'metadata': metadata, 'legacy': legacy, 'evaluations': evaluations,
               'gradients': gradient_log,
               'limitations': 'Tiny fixed panel; head scope freezes upstream. Not a corpus-scale calibration guarantee.'}
    (output/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    save_experiment(output/'experiment_model.pt', model, config=model_config,
                    metadata=metadata, optimizer=optimizer, step=args.steps)
    emit('complete', results=str(output/'results.json'))


if __name__ == '__main__':
    main()
