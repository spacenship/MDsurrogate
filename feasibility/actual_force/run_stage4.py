#!/usr/bin/env python
"""Bounded Stage 4 smoke: one RF update and one Heun sample per arm.

This command is intentionally not a corpus trainer.  It requires explicit
real Stage-3/checkpoint, split, calibration, normalizer, and quarantine paths;
it performs at most ``--updates`` updates on ``--max-samples`` samples.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow import FlowDecoderConfig, HistoryConfig
from force_md.heavy_flow.flow_decoder import FlowDecoder

from .dataset import ActualForceTemporalDataset
from .normalizer import load_normalizer
from .stage3f import Stage3FModel
from .stage3g import load_frozen_geometry_physics_checkpoint
from .stage4 import STAGE4_ARMS, Stage4Config, Stage4Model, Stage4RNGStreams, rectified_flow_train_step, sample_stage4
from force_md.heavy_flow import PhysicsSplitManifest


def _decoder_config(flow: dict) -> FlowDecoderConfig:
    names = {
        "flow_blocks", "lmax", "hidden_irreps", "conditioning_layers", "radial_basis",
        "edge_embedding_dim", "spatial_cutoff_angstrom", "max_spatial_neighbors",
        "spatial_recompute_every", "time_embedding_dim", "atom_identity_dim", "max_atomic_number",
    }
    return FlowDecoderConfig(**{key: flow[key] for key in names if key in flow})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/feasibility/actual_force_stage4.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--calibration-manifest", required=True)
    parser.add_argument("--normalizer", required=True)
    parser.add_argument("--quarantine-path", required=True)
    parser.add_argument("--coord-quarantine-path", required=True)
    parser.add_argument("--split", choices=("train", "same_domain_validation", "unseen_domain_validation"), default="train")
    parser.add_argument("--arms", nargs="+", choices=STAGE4_ARMS, default=list(STAGE4_ARMS))
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--sampling-steps", type=int, default=1)
    parser.add_argument("--allow-local-shuffle-smoke", action="store_true",
                        help="use a deterministic within-sample permutation for smoke only; not a donor manifest")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.updates < 1 or args.max_samples < 1 or args.sampling_steps < 1:
        raise SystemExit("updates, max-samples, and sampling-steps must be positive")
    config = yaml.safe_load(Path(args.config).read_text())
    manifest = PhysicsSplitManifest.load(args.split_manifest)
    calibration = json.loads(Path(args.calibration_manifest).read_text())
    normalizer = load_normalizer(args.normalizer, split_manifest=manifest.to_dict(), calibration_manifest=calibration)
    keys = getattr(manifest, args.split)[:args.max_samples]
    reader = MdCathDataset(MdCathConfig(
        data_dir=args.data_dir, represented_scope="heavy_atom", load_plm=False,
        ps_per_frame=1000.0, frames_per_trajectory=4,
        quarantine_path=args.quarantine_path, coord_quarantine_path=args.coord_quarantine_path,
    ))
    try:
        history_cfg = HistoryConfig(**config.get("history", {"length": 3, "stride_frames": 1, "missing_policy": "repeat_earliest"}))
        dataset = ActualForceTemporalDataset(reader, keys, lag_ns=1.0, normalizer=normalizer,
                                              split=args.split, history_config=history_cfg)
        if not len(dataset):
            raise RuntimeError("no valid samples after history/future quarantine checks")
        adapter, trunk, _readout, upstream_meta = load_frozen_geometry_physics_checkpoint(args.checkpoint, device=args.device)
        stage3f = Stage3FModel(trunk).to(args.device)
        flow = dict(config.get("flow", {}))
        decoder = FlowDecoder(
            adapter.backbone.output_irreps,
            adapter.backbone.context_config.joint_scalar_dim,
            64, physics_vector_channels=8, physics_axial_channels=4,
            physics_pair_dim=32, config=_decoder_config(flow),
        )
        stage4_cfg = Stage4Config(
            arms=tuple(STAGE4_ARMS), geometry_scale=float(flow.get("geometry_scale", 1.0)),
            sigma_scale=float(flow.get("sigma_scale", 0.1)),
            remove_center_of_mass_noise=bool(flow.get("remove_center_of_mass_noise", True)),
            sampling_steps=int(args.sampling_steps),
        )
        base = Stage4Model(adapter, stage3f, decoder, config=stage4_cfg).to(args.device)
        source = dataset[0]
        results = []
        for arm in args.arms:
            if arm == "shuffled":
                if not args.allow_local_shuffle_smoke and source.force_input_mode != "shuffled":
                    raise RuntimeError("shuffled arm requires a donor overlay; pass --allow-local-shuffle-smoke only for bounded smoke")
                batch = source if source.force_input_mode == "shuffled" else source.with_force_input("shuffled", seed=1729)
            else:
                batch = source.with_force_input(arm) if arm in {"zero", "actual"} else source
            model = copy.deepcopy(base)
            optimizer = torch.optim.AdamW(model.trainable_parameters, lr=1e-4)
            metrics = []
            for update in range(args.updates):
                streams = Stage4RNGStreams.from_seed(9001 + update)
                metrics.append(rectified_flow_train_step(model, batch, optimizer, arm=arm, rng_streams=streams))
            bus = model.encode_condition(batch, arm=arm)
            samples = sample_stage4(model, bus, num_samples=1, seed=90210, steps=args.sampling_steps)
            changed = replace(batch, sample=replace(batch.sample, targets=replace(batch.sample.targets, x_future=batch.x_future + 123.0)))
            changed_bus = model.encode_condition(changed, arm=arm)
            future_invariant = torch.equal(bus.z_cond_atom, changed_bus.z_cond_atom) and torch.equal(bus.z_cond_pair, changed_bus.z_cond_pair)
            results.append({"arm": arm, "updates": metrics, "sample_shape": list(samples.shape), "future_bus_invariant": future_invariant,
                            "trainable_parameter_count": sum(p.numel() for p in model.trainable_parameters),
                            "upstream_frozen": model.upstream_is_frozen})
        print(json.dumps({"status": "stage4_smoke_passed", "arms": results, "upstream": upstream_meta}, indent=2, default=str))
    finally:
        reader.close()


if __name__ == "__main__":
    main()
