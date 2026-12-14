"""Streaming Stage 3 force inference on saved mdCATH evaluation splits."""
from __future__ import annotations

import argparse
import dataclasses
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path

import torch

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow.checkpoint import validate_checkpoint
from force_md.heavy_flow.corpus_plan import fixed_frame_split, load_plan
from force_md.heavy_flow.data import collate_heavy_flow
from force_md.heavy_flow.force_losses import heteroscedastic_force_nll
from force_md.heavy_flow.checkpoint import validate_normalizer
from force_md.heavy_flow.history import HistoryConfig
from force_md.heavy_flow.physics_dataset import HeavyFlowPhysicsFrameDataset, PhysicsSplitManifest
from force_md.heavy_flow.physics_metrics import compute_force_metrics
from .train_physics import build_stage3_model


def _new_accumulator():
    return {"frames": 0, "atoms": 0, "squared": 0., "absolute": 0., "zero_squared": 0., "sums": {}}


def _add_frame(accumulator, metrics, *, mean, target, mask):
    """Add one unpadded frame, preserving macro and atom-weighted semantics."""
    error = (mean - target)[mask].double()
    accumulator["squared"] += float(error.square().sum())
    accumulator["absolute"] += float(error.abs().sum())
    accumulator["zero_squared"] += float(target[mask].double().square().sum())
    accumulator["atoms"] += int(mask.sum())
    accumulator["frames"] += 1
    for key, value in metrics.items():
        if key not in {"num_atoms", "num_proteins"}:
            accumulator["sums"][key] = accumulator["sums"].get(key, 0.) + value


def _finalize_accumulator(accumulator, *, force_unit):
    frames, atoms = accumulator["frames"], accumulator["atoms"]
    if not frames:
        raise ValueError("cannot finalize an empty Stage 3 metric accumulator")
    return {
        "num_frames": frames,
        "num_atoms": atoms,
        "force_unit": force_unit,
        "rmse": (accumulator["squared"] / (3 * atoms)) ** .5,
        "mae": accumulator["absolute"] / (3 * atoms),
        "zero_force_rmse": (accumulator["zero_squared"] / (3 * atoms)) ** .5,
        "mean_frame_metrics": {key: value / frames for key, value in accumulator["sums"].items()},
    }


def _provenance_value(sample, field, default="unknown"):
    provenance = sample.condition.provenance
    values = getattr(provenance, field, ()) if provenance is not None else ()
    return str(values[0]) if values else default


def _temperature_value(sample):
    """Use the numeric condition value; provenance intentionally stores only its unit."""
    return f"{float(sample.condition.temperature[0]):g}"


@torch.inference_mode()
def evaluate_model(model, dataset, *, normalizer, device="cpu", prediction_dir=None, batch_size=1):
    """Stream variable-size frames; report physical units and training-scale NLL.

    Per-frame metrics are macro averages, except explicitly atom-weighted RMSE/MAE.
    Predictions are already in physical force units: never multiply by the scale.
    """
    model.eval()
    destination = Path(prediction_dir) if prediction_dir else None
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    overall = _new_accumulator()
    by_temperature, by_domain = {}, {}
    iterator, index = iter(dataset), 0
    while samples := list(islice(iterator, batch_size)):
        source_samples = samples
        invalid_labels = [index + local_index for local_index, source in enumerate(source_samples)
                          if not bool(torch.isfinite(source.targets.force_current).all())]
        if invalid_labels:
            raise FloatingPointError(f"non-finite force label in frames {invalid_labels}")
        sample = collate_heavy_flow(source_samples).to(device)
        condition, target = sample.condition, sample.targets
        output = model(condition)
        mean, logvar = output.force_mean, output.force_logvar
        mask = condition.atom_mask.clone()
        if target.force_mask is not None:
            mask &= target.force_mask
        if not bool(mask.any(dim=1).all()):
            empty = torch.where(~mask.any(dim=1))[0].tolist()
            raise ValueError(f"frames {[index + i for i in empty]} have no valid force labels")
        if not all(torch.isfinite(value[mask]).all() for value in (mean, logvar, target.force_current)):
            raise FloatingPointError(f"non-finite prediction/label in batch starting at frame {index}")
        for local_index, source in enumerate(source_samples):
            local = slice(local_index, local_index + 1)
            local_mask = mask[local]
            metrics = compute_force_metrics(mean[local], target.force_current[local], force_logvar=logvar[local],
                atom_mask=local_mask, positions=condition.current_positions[local],
                atom_to_residue=condition.atom_to_residue[local], residue_mask=condition.residue_mask[local])
            metrics["normalized_nll"] = float(heteroscedastic_force_nll(
                mean[local], logvar[local], target.force_current[local], local_mask, normalizer=normalizer))
            _add_frame(overall, metrics, mean=mean[local], target=target.force_current[local], mask=local_mask)
            domain = _provenance_value(source, "domain")
            temperature = _temperature_value(source)
            _add_frame(by_domain.setdefault(domain, _new_accumulator()), metrics,
                       mean=mean[local], target=target.force_current[local], mask=local_mask)
            _add_frame(by_temperature.setdefault(temperature, _new_accumulator()), metrics,
                       mean=mean[local], target=target.force_current[local], mask=local_mask)
            if destination:
                n, l = source.condition.max_atoms, source.condition.sequence_length
                provenance = dataclasses.asdict(source.condition.provenance) if source.condition.provenance else None
                torch.save({"force_mean": mean[local, :n].cpu(), "force_logvar": logvar[local, :n].cpu(),
                    "force_gt": target.force_current[local, :n].cpu(), "force_mask": local_mask[:, :n].cpu(),
                    "atom_mask": condition.atom_mask[local, :n].cpu(),
                    "atom_to_residue": condition.atom_to_residue[local, :n].cpu(),
                    "current_positions": condition.current_positions[local, :n].cpu(),
                    "residue_mask": condition.residue_mask[local, :l].cpu(), "provenance": provenance,
                    "force_unit": normalizer.force_unit, "metrics": metrics}, destination / f"frame_{index + local_index:06d}.pt")
        index += len(source_samples)
        print(json.dumps({"evaluated_frames": overall["frames"], "atoms": overall["atoms"],
                          "batch_size": len(source_samples), "normalized_nll": metrics["normalized_nll"]}), flush=True)
    if not overall["frames"]:
        raise ValueError("cannot evaluate an empty Stage 3 split")
    result = _finalize_accumulator(overall, force_unit=normalizer.force_unit)
    result["by_temperature"] = {key: _finalize_accumulator(value, force_unit=normalizer.force_unit)
                                for key, value in sorted(by_temperature.items())}
    result["by_domain"] = {key: _finalize_accumulator(value, force_unit=normalizer.force_unit)
                            for key, value in sorted(by_domain.items())}
    return result


def select_manifest(checkpoint, reader, corpus_manifest=None):
    saved = PhysicsSplitManifest(**checkpoint["split_manifest"])
    if corpus_manifest is None:
        return saved
    plan = load_plan(corpus_manifest)
    if saved.metadata.get("corpus_plan_digest") != plan["digest"]:
        raise ValueError("evaluation corpus plan differs from checkpoint split provenance")
    return fixed_frame_split(reader.index, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--corpus-manifest", help="Use matching fixed corpus roles for locally available shards")
    parser.add_argument("--split", choices=["validation", "test", "train"], default="validation")
    parser.add_argument("--max-frames", type=int, default=32, help="0 evaluates the entire selected split")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Number of variable-size frames per padded model forward")
    parser.add_argument("--quarantine-path")
    parser.add_argument("--coord-quarantine-path")
    parser.add_argument("--prediction-dir", help="Optional per-frame physical-force tensors and GT")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.max_frames < 0 or args.batch_size < 1:
        parser.error("--max-frames must be nonnegative and --batch-size must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = validate_checkpoint(checkpoint, require_trained=True)
    normalizer = validate_normalizer(checkpoint["normalizer"])
    rotation = checkpoint.get("chunk_rotation", {})
    def quarantine(explicit, name):
        path = Path(args.data_dir) / name
        return explicit or (str(path) if path.exists() else None)
    reader = MdCathDataset(MdCathConfig(data_dir=args.data_dir, load_plm=False,
        frames_per_trajectory=int(rotation.get("frames_per_trajectory", 4)),
        quarantine_path=quarantine(args.quarantine_path, "mdcath_force_quarantine.json"),
        coord_quarantine_path=quarantine(args.coord_quarantine_path, "mdcath_coord_quarantine.json")))
    try:
        manifest = select_manifest(checkpoint, reader, args.corpus_manifest)
        keys = {"validation": manifest.same_domain_validation, "test": manifest.unseen_domain_validation,
                "train": manifest.train}[args.split]
        if args.max_frames:
            keys = keys[:args.max_frames]
        missing = sorted({key.domain for key in keys} - set(reader.available_domains))
        if missing:
            raise ValueError(f"selected checkpoint domains are absent: {missing[:10]}; supply their shards or a matching --corpus-manifest for local shards")
        dataset = HeavyFlowPhysicsFrameDataset(reader, keys, history_config=HistoryConfig.from_config(config))
        if not len(dataset):
            raise ValueError("no eligible evaluation frames in the selected local split")
        runtime_config = deepcopy(config)
        runtime_config.setdefault("sequence_encoder", {})["device"] = args.device
        print(json.dumps({"status": "loading_model", "eligible_frames": len(dataset), "device": args.device}), flush=True)
        model = build_stage3_model(runtime_config, device=args.device, force_scale=normalizer.scale)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        print(json.dumps({"status": "model_loaded", "checkpoint_step": checkpoint.get("step")}), flush=True)
        metrics = evaluate_model(model, dataset, normalizer=normalizer, device=args.device,
                                 prediction_dir=args.prediction_dir, batch_size=args.batch_size)
        result = {"checkpoint": str(Path(args.checkpoint).resolve()), "step": checkpoint.get("step"),
            "architecture_version": checkpoint["architecture_version"], "history": checkpoint["history"],
            "normalizer": checkpoint["normalizer"],
            "normalizer_definition": checkpoint["normalizer_definition"],
            "provenance": checkpoint.get("provenance"),
            "upstream_training": checkpoint.get("upstream_training"),
            "split": args.split, "split_metadata": manifest.metadata,
            "evaluated_keys": [key.as_dict() for key in dataset.keys],
            "excluded_keys": [key.as_dict() for key in dataset.excluded_keys], "metrics": metrics}
        path = Path(args.output or Path(args.checkpoint).with_name(f"stage3_{args.split}_metrics.json"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps({"output": str(path), "metrics": metrics}), flush=True)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
