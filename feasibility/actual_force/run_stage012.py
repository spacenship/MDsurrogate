#!/usr/bin/env python
"""Validate the Stage 0--2 feasibility wiring without training a downstream head."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow import HistoryConfig, PhysicsSplitManifest

from feasibility.actual_force.dataset import ActualForceTemporalDataset
from feasibility.actual_force.normalizer import load_normalizer
from feasibility.actual_force.upstream import load_frozen_geometry_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/feasibility/actual_force_stage012.yaml")
    parser.add_argument("--checkpoint", required=True, help="existing trained HeavyFlow Stage-3 checkpoint")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--calibration-manifest", required=True)
    parser.add_argument("--normalizer", required=True,
                        help="train-only actual-force normalizer artifact from fit_normalizer.py")
    parser.add_argument("--quarantine-path", required=True)
    parser.add_argument("--coord-quarantine-path", required=True)
    parser.add_argument("--split", choices=("train", "same_domain_validation", "unseen_domain_validation"), default="train")
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    manifest = PhysicsSplitManifest.load(args.split_manifest)
    calibration_manifest = json.loads(Path(args.calibration_manifest).read_text())
    normalizer = load_normalizer(args.normalizer, split_manifest=manifest.to_dict(),
                                 calibration_manifest=calibration_manifest)
    keys = getattr(manifest, args.split)[:args.max_samples]
    reader = MdCathDataset(MdCathConfig(
        data_dir=args.data_dir, represented_scope="heavy_atom", load_plm=False,
        ps_per_frame=1000.0, frames_per_trajectory=4,
        quarantine_path=args.quarantine_path, coord_quarantine_path=args.coord_quarantine_path,
    ))
    try:
        dataset = ActualForceTemporalDataset(reader, keys, lag_ns=float(config["lag_ns"]), normalizer=normalizer, split=args.split,
                                              history_config=HistoryConfig(**config["history"]))
        if not len(dataset):
            raise RuntimeError("no valid samples after history/future quarantine checks")
        adapter, metadata = load_frozen_geometry_checkpoint(args.checkpoint, device=args.device)
        condition = adapter(dataset[0])
        print(json.dumps({"status": "stage012_connected", "geometry": {"atom_state": list(condition.atom_state.shape), "residue_context": list(condition.residue_context.shape), "irreps": str(condition.irreps)}, "checkpoint": metadata}, indent=2))
    finally:
        reader.close()


if __name__ == "__main__":
    main()
