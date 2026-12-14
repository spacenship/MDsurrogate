"""Trace Stage 3 latent/variance scales and optionally run a tiny force smoke.

This opt-in tool reads an existing local mdCATH shard and checkpoint. It never
downloads data, writes a checkpoint, or restores optimizer state. Set
``--steps 0`` for a forward-only diagnostic; a positive value performs a
short warm-start smoke on local training frames and writes measurements only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import torch
from e3nn import o3

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow.checkpoint import (
    finite_optimizer_gradients,
    validate_normalizer,
    warm_start_stage3,
)
from force_md.heavy_flow.data import collate_heavy_flow
from force_md.heavy_flow.force_losses import ForceLossConfig, force_loss
from force_md.heavy_flow.history import HistoryConfig
from force_md.heavy_flow.physics_dataset import HeavyFlowPhysicsFrameDataset
from .evaluate_physics import select_manifest
from .train_physics import build_stage3_model, load_yaml


def _stat(value: torch.Tensor) -> dict[str, Any]:
    value = value.detach().float()
    if value.numel() == 0:
        return {"shape": list(value.shape), "empty": True, "finite": True}
    return {
        "shape": list(value.shape),
        "rms": float(value.square().mean().sqrt()),
        "absmax": float(value.abs().max()),
        "finite": bool(torch.isfinite(value).all()),
    }


def _irrep_stats(value: torch.Tensor, irreps: o3.Irreps) -> list[dict[str, Any]]:
    offset = 0
    result = []
    for multiplicity, irrep in irreps:
        width = multiplicity * irrep.dim
        result.append({"irrep": f"{multiplicity}x{irrep}", **_stat(value[..., offset:offset + width])})
        offset += width
    return result


def _typed_edge_audit(graph) -> dict[str, Any]:
    edges = graph.edge_index.detach().cpu().t().tolist()
    kinds = graph.edge_kind.detach().cpu().tolist()
    bonds = graph.bond_type.detach().cpu().tolist()
    full = Counter((int(a), int(b), int(kind), int(bond)) for (a, b), kind, bond in zip(edges, kinds, bonds))
    endpoint = Counter((int(a), int(b)) for a, b in edges)
    degree = torch.bincount(graph.edge_index[1], minlength=graph.num_nodes).detach().cpu()
    return {
        "graph_stats": graph.stats.as_dict(),
        "degree_mean": float(degree.float().mean()) if degree.numel() else 0.0,
        "degree_max": int(degree.max()) if degree.numel() else 0,
        "duplicate_typed_edges": int(sum(count - 1 for count in full.values() if count > 1)),
        "endpoint_pairs_with_multiple_edge_types": int(sum(count > 1 for count in endpoint.values())),
        "edges_by_kind": {str(kind): int((graph.edge_kind == kind).sum()) for kind in torch.unique(graph.edge_kind).tolist()},
    }


def _trace_forward(model, sample, *, normalizer, loss_config, global_step) -> dict[str, Any]:
    import force_md.heavy_flow.geometry_encoder as geometry_module
    import force_md.heavy_flow.physics_predictor as physics_module

    rows: dict[str, Any] = {}
    hooks = []
    aggregate_calls = 0

    def add(name: str, module: torch.nn.Module, irreps: o3.Irreps | None = None):
        def hook(_module, inputs, output):
            if isinstance(output, torch.Tensor):
                out = _irrep_stats(output, irreps) if irreps is not None else _stat(output)
            else:
                out = {"type": type(output).__name__}
            row = {"output": out}
            if inputs and isinstance(inputs[0], torch.Tensor):
                row["input"] = _irrep_stats(inputs[0], irreps) if irreps is not None else _stat(inputs[0])
            rows[name] = row
        hooks.append(module.register_forward_hook(hook))

    def add_blocks(prefix: str, blocks, irreps):
        for index, block in enumerate(blocks):
            add(f"{prefix}.block{index}.node_linear", block.node_linear, irreps)
            add(f"{prefix}.block{index}.message_linear", block.message_linear, irreps)
            add(f"{prefix}.block{index}.edge_mlp_output", block.edge_mlp[-1])
            add(f"{prefix}.block{index}.norm", block.norm, irreps)
            add(f"{prefix}.block{index}.out", block, irreps)

    encoder = model.context_encoder
    geometry = encoder.geometry_encoder
    add("geometry.node_init", geometry.node_init, geometry.hidden_irreps)
    add_blocks("geometry", geometry.blocks, geometry.hidden_irreps)
    add("residue.geometry_projection", encoder.fusion.geometry_projection)
    for index, block in enumerate(encoder.fusion.blocks):
        add(f"residue.global_context_block{index}", block)
    refiner = encoder.refiner
    add("refiner.node_init", refiner.node_init, refiner.output_irreps)
    add("refiner.local_skip", refiner.local_skip, refiner.output_irreps)
    add_blocks("refiner", refiner.blocks, refiner.output_irreps)
    predictor = model.predictor
    add_blocks("physics", predictor.blocks, predictor.atom_irreps)
    add("physics.scalar_projection", predictor.scalar_projection,
        o3.Irreps(f"{predictor.config.scalar_dim}x0e"))
    add("physics.vector_projection", predictor.vector_projection,
        o3.Irreps(f"{predictor.config.vector_channels}x1o"))
    add("physics.axial_projection", predictor.axial_projection,
        o3.Irreps(f"{predictor.config.axial_channels}x1e"))
    if predictor.config.use_pair_latent:
        add("physics.pair_projection", predictor.pair_projection)
    add("variance_head.channel_norm", model.force_head.variance_norm)
    add("variance_head.linear", model.force_head.logvar)

    original_geometry_aggregate = geometry_module._tensor_product_aggregate
    original_physics_aggregate = physics_module._tensor_product_aggregate

    def aggregate_wrapper(*args, **kwargs):
        nonlocal aggregate_calls
        result = original_physics_aggregate(*args, **kwargs)
        aggregate_calls += 1
        tensor_product = kwargs["tensor_product"]
        rows[f"tensor_product_aggregate_{aggregate_calls}"] = {
            "output": _irrep_stats(result, tensor_product.irreps_out)
        }
        return result

    geometry_module._tensor_product_aggregate = aggregate_wrapper
    physics_module._tensor_product_aggregate = aggregate_wrapper
    try:
        model.eval()
        with torch.no_grad():
            output = model(sample.condition)
            raw, variance, logvar_norm, logvar_physical = model.force_head.variance_components(
                output.physics_state.atom_scalar
            )
            trace_loss = force_loss(output.force_distribution, sample.targets, sample.condition,
                                    normalizer=normalizer, config=loss_config, global_step=global_step)
            trace_mse = _normalized_mse(output, sample, normalizer.scale)
        context = output.context
        rows["geometry.atom_features"] = {"output": _irrep_stats(
            context.geometry.atom_features, context.geometry.irreps)}
        rows["residue.pool_features"] = {"output": _stat(context.pooling.residue_features),
                                          "attention_weights": _stat(context.pooling.attention_weights)}
        rows["residue.global_context"] = {"output": _stat(context.residue_context.joint_scalar)}
        rows["C_atom"] = {"output": _irrep_stats(context.atom_context.atom_features, context.atom_context.irreps)}
        rows["Z_phys.atom_scalar"] = {"output": _stat(output.physics_state.atom_scalar)}
        rows["Z_phys.atom_vector"] = {"output": _stat(output.physics_state.atom_vector)}
        rows["Z_phys.atom_axial"] = {"output": _stat(output.physics_state.atom_axial)}
        rows["Z_phys.edge_scalar"] = {"output": _stat(output.physics_state.edge_scalar)}
        rows["variance.raw_parameter"] = {"output": _stat(raw)}
        rows["variance.normalized"] = {"output": _stat(variance)}
        rows["variance.log_normalized"] = {"output": _stat(logvar_norm)}
        rows["variance.log_physical"] = {"output": _stat(logvar_physical)}
        rows["force.mean_physical"] = {"output": _stat(output.force_mean)}
        rows["force.logvar_physical"] = {"output": _stat(output.force_logvar)}
        rows["normalized_force_mse"] = {"value": float(trace_mse)}
        rows["force_loss"] = {"phase": loss_config.phase(global_step), "value": float(trace_loss)}
        graph = context.geometry.graph
        return {"rows": rows, "edge_audit": _typed_edge_audit(graph),
                "num_atoms": int(output.physics_state.atom_scalar.shape[0]),
                "num_edges": int(output.physics_state.edge_index.shape[1])}
    finally:
        geometry_module._tensor_product_aggregate = original_geometry_aggregate
        physics_module._tensor_product_aggregate = original_physics_aggregate
        for hook in hooks:
            hook.remove()


def _normalized_mse(output, sample, scale: float) -> torch.Tensor:
    mask = sample.condition.atom_mask
    if sample.targets.force_mask is not None:
        mask = mask & sample.targets.force_mask
    error = (output.force_mean.float() - sample.targets.force_current.float()) / float(scale)
    return error.square().mean(dim=-1)[mask].mean()


def _grad_norm(model, prefix: str) -> float:
    squares = [parameter.grad.detach().float().square().sum()
               for name, parameter in model.named_parameters()
               if name.startswith(prefix) and parameter.grad is not None]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0


def _variance_parameter_snapshot(model) -> dict[str, dict[str, Any]]:
    return {
        "norm_weight": _stat(model.force_head.variance_norm.weight),
        "norm_bias": _stat(model.force_head.variance_norm.bias),
        "linear_weight": _stat(model.force_head.logvar.weight),
        "linear_bias": _stat(model.force_head.logvar.bias),
    }


def _eval_raw_variance(model, sample) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(sample.condition)
            raw, _, _, _ = model.force_head.variance_components(output.physics_state.atom_scalar)
        return _stat(raw)
    finally:
        model.train(was_training)


def _smoke_train(model, samples, *, normalizer, loss_config, steps, step_offset, learning_rate):
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                  lr=learning_rate)
    optimizer_names = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    variance_parameters = [model.force_head.variance_norm.weight, model.force_head.variance_norm.bias,
                           model.force_head.logvar.weight, model.force_head.logvar.bias]
    if not all(id(parameter) in optimizer_names for parameter in variance_parameters):
        raise RuntimeError("optimizer omits trainable variance-head parameters")
    history = []
    model.train()
    for index in range(steps):
        sample = samples[index % len(samples)].to(next(model.parameters()).device)
        global_step = step_offset + index
        before_update_parameters = _variance_parameter_snapshot(model)
        eval_raw_before = _eval_raw_variance(model, sample) if index == 0 else None
        optimizer.zero_grad(set_to_none=True)
        output = model(sample.condition)
        loss = force_loss(output.force_distribution, sample.targets, sample.condition,
                          normalizer=normalizer, config=loss_config, global_step=global_step)
        mse = _normalized_mse(output, sample, normalizer.scale)
        variance = torch.exp(output.force_logvar.float() - 2.0 * math.log(normalizer.scale))
        raw, _, _, _ = model.force_head.variance_components(output.physics_state.atom_scalar)
        if not all(torch.isfinite(value).all() for value in (loss, mse, variance, raw)):
            raise FloatingPointError(f"non-finite Stage 3 smoke output at global step {global_step}")
        loss.backward()
        finite_optimizer_gradients(model.parameters())
        gradient_norms = {
            "variance_norm": _grad_norm(model, "force_head.variance_norm."),
            "variance_linear": _grad_norm(model, "force_head.logvar."),
            "physics_predictor": _grad_norm(model, "predictor."),
            "pair_projection": _grad_norm(model, "predictor.pair_projection."),
            "geometry_encoder": _grad_norm(model, "context_encoder.geometry_encoder."),
            "force_mean_vector": _grad_norm(model, "force_head.vector_weight"),
        }
        row = {
            "global_step": global_step,
            "phase": loss_config.phase(global_step),
            "loss": float(loss.detach()),
            "normalized_force_mse": float(mse.detach()),
            "normalized_variance_mean": float(variance.detach().mean()),
            "physics_scalar_rms": float(output.physics_state.atom_scalar.detach().float().square().mean().sqrt()),
            "physics_edge_rms": float(output.physics_state.edge_scalar.detach().float().square().mean().sqrt())
            if output.physics_state.edge_scalar.numel() else 0.0,
            "variance_raw_rms": float(raw.detach().float().square().mean().sqrt()),
            "variance_raw_absmax": float(raw.detach().float().abs().max()),
            "gradient_norms": gradient_norms,
        }
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError(f"non-finite Stage 3 parameter after optimizer step {global_step}")
        row["parameters_finite_after_update"] = True
        row["variance_head_parameters_before_update"] = before_update_parameters
        row["variance_head_parameters_after_update"] = _variance_parameter_snapshot(model)
        if index == 0:
            row["eval_variance_raw_before_update"] = eval_raw_before
            row["eval_variance_raw_after_update"] = _eval_raw_variance(model, sample)
        history.append(row)
    return history


def _dataset(reader, keys, history_config):
    local_keys = [key for key in keys if key.domain in set(reader.available_domains)]
    if not local_keys:
        return None
    return HeavyFlowPhysicsFrameDataset(reader, local_keys, history_config=history_config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Existing Stage 3 checkpoint; never modified")
    parser.add_argument("--config", default="configs/heavy_flow/stage3_mse_warmup.yaml",
                        help="Target architecture config used for explicit warm-start migration")
    parser.add_argument("--data-dir", required=True, help="Already downloaded local mdCATH shard")
    parser.add_argument("--steps", type=int, default=0, help="0 traces only; positive runs this many CPU/GPU smoke updates")
    parser.add_argument("--diagnostic-split", choices=["same_domain_validation", "train"],
                        default="same_domain_validation")
    parser.add_argument("--train-frames", type=int, default=1)
    parser.add_argument("--step-offset", type=int, help="Defaults to the checkpoint optimizer step")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.steps < 0 or args.train_frames < 1 or args.threads < 1 or args.learning_rate <= 0:
        parser.error("steps must be nonnegative; train-frames, threads, and learning-rate must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    checkpoint_path = Path(args.checkpoint)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    normalizer = validate_normalizer(payload["normalizer"])
    source_step = int(payload.get("step") or 0)
    step_offset = source_step if args.step_offset is None else args.step_offset
    config = load_yaml(args.config)
    config.setdefault("sequence_encoder", {})["device"] = args.device
    model = build_stage3_model(config, device=args.device, force_scale=normalizer.scale)
    migration = warm_start_stage3(model, checkpoint_path)
    loss_config = ForceLossConfig(**config.get("loss", {}))
    history_config = HistoryConfig.from_config(config)

    rotation = payload.get("chunk_rotation", {})
    data_path = Path(args.data_dir)
    reader = MdCathDataset(MdCathConfig(
        data_dir=str(data_path), load_plm=False,
        frames_per_trajectory=int(rotation.get("frames_per_trajectory", 4)),
        quarantine_path=str(data_path / "mdcath_force_quarantine.json"),
        coord_quarantine_path=str(data_path / "mdcath_coord_quarantine.json"),
    ))
    try:
        manifest = select_manifest(payload, reader)
        diagnostic_keys = getattr(manifest, args.diagnostic_split)
        diagnostic_dataset = _dataset(reader, diagnostic_keys, history_config)
        if diagnostic_dataset is None or len(diagnostic_dataset) == 0:
            raise ValueError(f"no locally available frame for diagnostic split {args.diagnostic_split}")
        diagnostic_sample = collate_heavy_flow([diagnostic_dataset[0]]).to(args.device)
        trace = _trace_forward(model, diagnostic_sample, normalizer=normalizer,
                               loss_config=loss_config, global_step=step_offset)

        train_summary = None
        if args.steps:
            train_dataset = _dataset(reader, manifest.train, history_config)
            if train_dataset is None or len(train_dataset) == 0:
                raise ValueError("no locally available training frames; smoke run will not use validation data")
            samples = [collate_heavy_flow([train_dataset[index]]).to(args.device)
                       for index in range(min(args.train_frames, len(train_dataset)))]
            train_summary = _smoke_train(model, samples, normalizer=normalizer, loss_config=loss_config,
                                         steps=args.steps, step_offset=step_offset,
                                         learning_rate=args.learning_rate)

        result = {
            "checkpoint": str(checkpoint_path.resolve()),
            "source_architecture": payload.get("architecture_version", "legacy"),
            "target_architecture": config.get("architecture_version"),
            "source_step": source_step,
            "optimizer_state_reused": False,
            "normalizer": normalizer.as_dict(),
            "force_distribution_contract": {
                "mean": "physical_force_kcal_per_mol_angstrom",
                "force_logvar": "physical_log_variance_kcal_per_mol_angstrom_squared",
                "internal_variance": "normalized_force_rms_squared",
                "variance_parameterization": model.force_head.variance_parameterization,
                "variance_floor": float(model.force_head.variance_floor),
            },
            "warm_start": migration,
            "diagnostic_key": diagnostic_dataset.keys[0].as_dict(),
            "trace": trace,
            "smoke": {"steps": args.steps, "train_frames": len(samples) if args.steps else 0,
                      "records": train_summary} if args.steps else None,
        }
        output = Path(args.output) if args.output else checkpoint_path.parent / "diagnostics" / "stage3_stability_smoke.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps({"output": str(output), "diagnostic_key": result["diagnostic_key"],
                          "atoms": trace["num_atoms"], "edges": trace["num_edges"],
                          "steps": args.steps, "last_loss": train_summary[-1]["loss"] if train_summary else None,
                          "variance_head_reinitialized": migration["variance_head_reinitialized"]}), flush=True)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
