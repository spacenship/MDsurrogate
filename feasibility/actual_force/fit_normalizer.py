#!/usr/bin/env python
"""Fit the one scalar actual-force normalizer over every fixed train key.

This is intentionally a separate, explicit command: Stage 0--2 connectivity
checks never start a corpus-wide calibration pass by accident.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow import HistoryConfig, PhysicsSplitManifest

from feasibility.actual_force.dataset import ActualForceTemporalDataset
from feasibility.actual_force.normalizer import fit_train_normalizer, save_normalizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/feasibility/actual_force_stage012.yaml")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--calibration-manifest", required=True,
                        help="immutable JSON declaring the exact corpus/calibration inputs")
    parser.add_argument("--quarantine-path", required=True)
    parser.add_argument("--coord-quarantine-path", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    manifest = PhysicsSplitManifest.load(args.split_manifest)
    calibration_manifest = json.loads(Path(args.calibration_manifest).read_text())
    scope = calibration_manifest.get("scope")
    if scope == "all_train":
        calibration_keys = manifest.train
    elif scope == "fixed_train_calibration_subset":
        requested = calibration_manifest.get("sample_keys")
        if not isinstance(requested, list):
            raise ValueError("fixed_train_calibration_subset requires sample_keys")
        train_by_key = {tuple(key.as_tuple()): key for key in manifest.train}
        requested_keys = [
            (str(row["domain"]), str(row.get("temperature", row.get("temp"))),
             str(row["replica"]), int(row["frame"]))
            for row in requested
        ]
        if len(set(requested_keys)) != len(requested_keys) or any(key not in train_by_key for key in requested_keys):
            raise ValueError("calibration sample_keys must be unique declared train frame keys")
        calibration_keys = [train_by_key[key] for key in requested_keys]
    else:
        raise ValueError("calibration manifest must explicitly use all_train or fixed_train_calibration_subset")
    reader = MdCathDataset(MdCathConfig(
        data_dir=args.data_dir, represented_scope="heavy_atom", load_plm=False,
        ps_per_frame=1000.0, frames_per_trajectory=4,
        quarantine_path=args.quarantine_path, coord_quarantine_path=args.coord_quarantine_path,
    ))
    try:
        dataset = ActualForceTemporalDataset(
            reader, calibration_keys, lag_ns=float(config["lag_ns"]), split="train",
            history_config=HistoryConfig(**config["history"]),
        )
        normalizer, provenance = fit_train_normalizer(
            (dataset[index] for index in range(len(dataset))),
            split_manifest=manifest.to_dict(), calibration_manifest=calibration_manifest,
        )
        save_normalizer(args.output, normalizer, provenance)
        print(json.dumps({"output": str(Path(args.output).resolve()), "scale": normalizer.scale,
                          "valid_heavy_atoms": normalizer.count,
                          "provenance": provenance.__dict__}, indent=2, sort_keys=True))
    finally:
        reader.close()


if __name__ == "__main__":
    main()
