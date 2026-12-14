#!/usr/bin/env python
"""Bounded Stage 3F wiring smoke; this command never performs long training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow import HistoryConfig, PhysicsSplitManifest

from .dataset import ActualForceTemporalDataset
from .normalizer import load_normalizer
from .stage3f import Stage3FModel
from .stage3g import load_frozen_geometry_physics_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/feasibility/actual_force_stage3f.yaml")
    parser.add_argument("--checkpoint", required=True, help="one strict force-optimized Stage-3 checkpoint")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--calibration-manifest", required=True)
    parser.add_argument("--normalizer", required=True)
    parser.add_argument("--quarantine-path", required=True)
    parser.add_argument("--coord-quarantine-path", required=True)
    parser.add_argument("--split", choices=("train", "same_domain_validation", "unseen_domain_validation"), default="train")
    parser.add_argument("--mode", choices=("geo", "zero", "actual"), default="actual")
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    manifest = PhysicsSplitManifest.load(args.split_manifest)
    calibration = json.loads(Path(args.calibration_manifest).read_text())
    normalizer = load_normalizer(args.normalizer, split_manifest=manifest.to_dict(), calibration_manifest=calibration)
    keys = getattr(manifest, args.split)[:args.max_samples]
    reader = MdCathDataset(MdCathConfig(data_dir=args.data_dir, represented_scope="heavy_atom", load_plm=False,
                                        ps_per_frame=1000.0, frames_per_trajectory=4,
                                        quarantine_path=args.quarantine_path, coord_quarantine_path=args.coord_quarantine_path))
    try:
        dataset = ActualForceTemporalDataset(reader, keys, lag_ns=1.0, normalizer=normalizer,
                                              split=args.split, history_config=HistoryConfig(**config.get("history", {"length": 3, "stride_frames": 1, "missing_policy": "repeat_earliest"})))
        if not len(dataset):
            raise RuntimeError("no valid samples after history/future quarantine checks")
        adapter, trunk, _readout, metadata = load_frozen_geometry_physics_checkpoint(args.checkpoint, device=args.device)
        model = Stage3FModel(trunk).to(args.device).eval()
        batch = dataset[0]
        output = model.forward_batch(batch, adapter, mode=args.mode)
        print(json.dumps({"status": "stage3f_smoke_passed", "mode": args.mode,
                          "atom_latent": list(output.atom_latent.shape), "pair_latent": list(output.pair_latent.shape),
                          "trainable_parameter_count": model.trainable_parameter_count,
                          "upstream": metadata}, indent=2, default=str))
    finally:
        reader.close()


if __name__ == "__main__":
    main()

