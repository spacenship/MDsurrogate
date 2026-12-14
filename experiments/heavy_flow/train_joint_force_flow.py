"""Joint v4 force-MSE and rectified-flow training.

The existing ``train_flow`` entry point remains the frozen-upstream Stage 4
baseline.  This module provides a separate optimizer path in which the source
condition is encoded once and the same trainable upstream graph serves both
the source-force mean and the flow decoder.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow.checkpoint import (
    ARCHITECTURE_VERSION,
    FORCE_LOGVAR_UNIT,
    FORCE_MEAN_UNIT,
    NORMALIZED_VARIANCE_UNIT,
    NORMALIZER_DEFINITION,
    VARIANCE_PARAMETERIZATION,
    architecture_config,
    finite_optimizer_gradients,
    load_normalizer_artifact,
    validate_checkpoint,
    validate_normalizer,
)
from force_md.heavy_flow.corpus_plan import chunk_entries, fixed_frame_split, load_plan
from force_md.heavy_flow.flow_decoder import FlowDecoder, FlowDecoderConfig
from force_md.heavy_flow.force_losses import ForceNormalizer, masked_normalized_force_mse
from force_md.heavy_flow.geometry_losses import (
    GeometryLossConfig,
    GeometryLossBreakdown,
    compute_geometry_regularization,
)
from force_md.heavy_flow.history import HistoryConfig
from force_md.heavy_flow.physics_dataset import (
    HeavyFlowTemporalPairDataset,
    PhysicsFrameKey,
    PhysicsSplitManifest,
    build_physics_splits,
)
from force_md.heavy_flow.rectified_flow import (
    build_flow_path,
    endpoint_from_velocity,
    rectified_flow_loss,
)
from force_md.heavy_flow.sampler import HeavyAtomFlowModel

from experiments.heavy_flow.train_physics import build_stage3_model, load_yaml


_ROOT_KEYS = {
    "architecture_version", "stage", "training", "flow", "data", "history",
    "initialization", "output",
}
_TRAINING_KEYS = {
    "training_mode", "freeze_upstream", "esm_body_frozen",
    "trainable_sequence_projection", "force_objective", "flow_objective",
    "lambda_force", "lambda_flow", "upstream_lr", "decoder_lr",
    "weight_decay", "gradient_clip_norm", "accumulation_steps", "precision",
    "steps", "batch_size", "log_every", "save_every", "diagnostic_interval",
    "seed", "require_source_force",
}
_FLOW_KEYS = {
    "flow_blocks", "lmax", "hidden_irreps", "conditioning_layers", "radial_basis",
    "edge_embedding_dim", "spatial_cutoff_angstrom", "max_spatial_neighbors",
    "spatial_recompute_every", "time_embedding_dim", "atom_identity_dim",
    "max_atomic_number", "use_physics_conditioning", "sigma_scale", "remove_center_of_mass_noise",
    "geometry_scale", "geometry",
}
_DATA_KEYS = {
    "data_dir", "represented_scope", "frames_per_trajectory", "max_domains",
    "max_residues", "temperatures", "replicas", "quarantine_path",
    "coord_quarantine_path", "future_lag_frames", "temporal_block_size",
    "same_domain_validation_fraction", "unseen_domain_validation_fraction", "split_seed",
}


def _reject_unknown(values: Mapping[str, Any], allowed: set[str], name: str) -> None:
    extra = sorted(set(values) - allowed)
    if extra:
        raise ValueError(f"unknown {name} config key(s): {', '.join(extra)}")


def validate_joint_config(config: Mapping[str, Any], upstream_config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate every consumed joint option and its upstream history contract."""
    if not isinstance(config, Mapping):
        raise TypeError("joint config must be a mapping")
    _reject_unknown(config, _ROOT_KEYS, "root")
    result = copy.deepcopy(dict(config))
    configured_architecture = result.get("architecture_version", ARCHITECTURE_VERSION)
    if configured_architecture != ARCHITECTURE_VERSION:
        raise ValueError(
            f"joint config architecture_version {configured_architecture!r} does not match "
            f"{ARCHITECTURE_VERSION!r}"
        )
    if result.get("stage") != "stage4_joint_force_flow":
        raise ValueError("joint config stage must be 'stage4_joint_force_flow'")
    for required in ("training", "flow", "data", "history", "initialization", "output"):
        if not isinstance(result.get(required), Mapping):
            raise ValueError(f"joint config requires a {required} mapping")
    training = result["training"]
    _reject_unknown(training, _TRAINING_KEYS, "training")
    if training.get("training_mode") != "joint_force_mse_flow":
        raise ValueError("training.training_mode must be joint_force_mse_flow")
    if training.get("freeze_upstream") is not False:
        raise ValueError("joint training requires freeze_upstream: false")
    if training.get("esm_body_frozen") is not True or training.get("trainable_sequence_projection") is not True:
        raise ValueError("joint mode requires a frozen ESM body and trainable sequence projection")
    if training.get("force_objective") != "masked_normalized_component_mse":
        raise ValueError("joint force objective must be masked_normalized_component_mse")
    if training.get("flow_objective") != "existing_rectified_flow_mse":
        raise ValueError("joint flow objective must use the existing rectified-flow MSE")
    if not bool(training.get("require_source_force", False)):
        raise ValueError("joint mode must require source-frame force supervision")
    for key in ("lambda_force", "lambda_flow", "upstream_lr", "decoder_lr", "gradient_clip_norm"):
        value = float(training[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"training.{key} must be finite and positive")
    if float(training.get("weight_decay", 0.0)) < 0:
        raise ValueError("training.weight_decay cannot be negative")
    for key in ("accumulation_steps", "steps", "batch_size", "log_every", "save_every"):
        if int(training[key]) < 1:
            raise ValueError(f"training.{key} must be positive")
    if int(training.get("diagnostic_interval", 0)) < 0:
        raise ValueError("training.diagnostic_interval cannot be negative")
    if training.get("precision") != "fp32":
        raise ValueError("this joint trainer currently supports precision: fp32 only")

    flow = dict(result["flow"])
    flow.setdefault("use_physics_conditioning", True)
    result["flow"] = flow
    _reject_unknown(flow, _FLOW_KEYS, "flow")
    decoder_fields = set(FlowDecoderConfig.__dataclass_fields__)
    FlowDecoderConfig(**{key: flow[key] for key in decoder_fields if key in flow})
    if float(flow.get("sigma_scale", 0.1)) < 0:
        raise ValueError("flow.sigma_scale cannot be negative")
    if float(flow.get("geometry_scale", 1.0)) < 0:
        raise ValueError("flow.geometry_scale cannot be negative")
    geometry = flow.get("geometry", {})
    if not isinstance(geometry, Mapping):
        raise ValueError("flow.geometry must be a mapping")
    _reject_unknown(geometry, set(GeometryLossConfig.__dataclass_fields__), "flow.geometry")
    GeometryLossConfig(**dict(geometry))

    data = result["data"]
    _reject_unknown(data, _DATA_KEYS, "data")
    if data.get("represented_scope") != "heavy_atom":
        raise ValueError("joint force-flow training requires represented_scope: heavy_atom")
    if int(data.get("frames_per_trajectory", 0)) < 1 or int(data.get("future_lag_frames", 0)) < 1:
        raise ValueError("frames_per_trajectory and future_lag_frames must be positive")
    if int(data.get("temporal_block_size", 0)) < 2:
        raise ValueError("temporal_block_size must be >=2 for leakage-safe temporal pairs")
    for name in ("same_domain_validation_fraction", "unseen_domain_validation_fraction"):
        fraction = float(data[name])
        if not 0.0 <= fraction < 1.0:
            raise ValueError(f"data.{name} must be in [0,1)")
    for key in ("max_domains", "max_residues"):
        if data.get(key) is not None and int(data[key]) < 1:
            raise ValueError(f"data.{key} must be null or positive")
    for key in ("temperatures", "replicas"):
        if data.get(key) is not None and not isinstance(data[key], (list, tuple)):
            raise ValueError(f"data.{key} must be null or a sequence")

    initialization = result["initialization"]
    _reject_unknown(initialization, {"init_upstream_checkpoint", "resume_joint_checkpoint"}, "initialization")
    output = result["output"]
    _reject_unknown(output, {"directory", "checkpoint_name", "metrics_name"}, "output")
    if not output.get("directory") or not output.get("checkpoint_name") or not output.get("metrics_name"):
        raise ValueError("output.directory, checkpoint_name, and metrics_name are required")
    joint_history = HistoryConfig.from_config(result)
    upstream = architecture_config(upstream_config)
    if joint_history != HistoryConfig.from_config(upstream):
        raise ValueError("joint history length/stride/missing policy must match the upstream config")
    if int(upstream["context"].get("backbone_history_length", joint_history.length)) != joint_history.length:
        raise ValueError("upstream C-alpha refiner history length disagrees with joint history")
    result["history"] = joint_history.as_dict()
    return result


def _config_for_device(config: Mapping[str, Any], device: str) -> dict[str, Any]:
    result = architecture_config(config)
    sequence = dict(result.get("sequence_encoder", {}))
    sequence["device"] = device
    result["sequence_encoder"] = sequence
    return result


def build_joint_model(
    upstream_config: Mapping[str, Any],
    joint_config: Mapping[str, Any],
    *,
    normalizer: ForceNormalizer,
    device: str = "cpu",
    upstream_provenance: Optional[Mapping[str, Any]] = None,
) -> HeavyAtomFlowModel:
    """Construct a trainable v4 upstream plus a fresh decoder."""
    upstream_cfg = architecture_config(upstream_config)
    joint_cfg = validate_joint_config(joint_config, upstream_cfg)
    validate_normalizer(normalizer.as_dict())
    upstream = build_stage3_model(
        _config_for_device(upstream_cfg, device),
        device=device,
        force_scale=normalizer.scale,
    )
    context, predictor, force_head = upstream.context_encoder, upstream.predictor, upstream.force_head
    flow = dict(joint_cfg["flow"])
    decoder_config = FlowDecoderConfig(**{
        key: flow[key] for key in FlowDecoderConfig.__dataclass_fields__ if key in flow
    })
    decoder = FlowDecoder(
        context.output_irreps,
        context.context_config.joint_scalar_dim,
        predictor.config.scalar_dim,
        physics_vector_channels=predictor.config.vector_channels,
        physics_axial_channels=predictor.config.axial_channels,
        physics_pair_dim=predictor.config.pair_dim if predictor.config.use_pair_latent else 0,
        config=decoder_config,
    )
    model = HeavyAtomFlowModel(
        context,
        predictor,
        force_head,
        decoder,
        freeze_upstream=False,
        sigma_scale=float(flow.get("sigma_scale", 0.1)),
        remove_center_of_mass_noise=bool(flow.get("remove_center_of_mass_noise", True)),
        uncertainty_mode="fixed",
        upstream_config=upstream_cfg,
        upstream_provenance=dict(upstream_provenance or {"stage": "joint_scratch"}),
    )
    model.to(device)
    model.train()
    if model.upstream_is_frozen:
        raise RuntimeError("joint model unexpectedly froze its upstream")
    sequence = model.context_encoder.geometry_encoder.sequence_encoder
    if any(parameter.requires_grad for parameter in sequence.backend.parameters()):
        raise RuntimeError("frozen ESM-C body has a trainable parameter")
    if not sequence.projection.weight.requires_grad:
        raise RuntimeError("ESM-C projection must be trainable in joint mode")
    if any(parameter.requires_grad for module in (force_head.variance_norm, force_head.logvar) for parameter in module.parameters()):
        raise RuntimeError("variance-only parameters must be frozen in joint MSE mode")
    return model


def _unique_parameters(parameters: Iterable[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
    result: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for parameter in parameters:
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        result.append(parameter)
    return result


def joint_parameter_groups(model: HeavyAtomFlowModel) -> dict[str, list[torch.nn.Parameter]]:
    groups = {
        "context": _unique_parameters(model.context_encoder.parameters()),
        "physics": _unique_parameters(model.predictor.parameters()),
        "force_mean": _unique_parameters([model.force_head.vector_weight]),
        "decoder": _unique_parameters(model.decoder.parameters()),
    }
    all_parameters = [parameter for values in groups.values() for parameter in values]
    if len({id(parameter) for parameter in all_parameters}) != len(all_parameters):
        raise RuntimeError("joint parameter groups contain duplicate parameters")
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    actual = {id(parameter) for parameter in all_parameters}
    if actual != expected:
        missing = len(expected - actual)
        extra = len(actual - expected)
        raise RuntimeError(f"joint optimizer parameter contract mismatch (missing={missing}, extra={extra})")
    if any(not groups[name] for name in groups):
        raise RuntimeError("a required joint parameter group is empty")
    return groups


def build_joint_optimizer(model: HeavyAtomFlowModel, joint_config: Mapping[str, Any]) -> torch.optim.Optimizer:
    training = joint_config["training"]
    groups = joint_parameter_groups(model)
    upstream = groups["context"] + groups["physics"] + groups["force_mean"]
    if len({id(parameter) for parameter in upstream + groups["decoder"]}) != len(upstream) + len(groups["decoder"]):
        raise RuntimeError("joint optimizer groups contain a duplicate parameter")
    optimizer = torch.optim.AdamW(
        [
            {"params": upstream, "lr": float(training["upstream_lr"]), "group_name": "upstream"},
            {"params": groups["decoder"], "lr": float(training["decoder_lr"]), "group_name": "decoder"},
        ],
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    included = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if len({id(parameter) for parameter in included}) != len(included):
        raise RuntimeError("optimizer contains duplicate parameter identities")
    if {id(parameter) for parameter in included} != {id(parameter) for parameter in model.trainable_parameters}:
        raise RuntimeError("optimizer does not contain every and only trainable joint parameter")
    return optimizer


def _group_gradient_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    squares = [parameter.grad.detach().float().square().sum() for parameter in parameters if parameter.grad is not None]
    if not squares:
        return 0.0
    return float(torch.stack(squares).sum().sqrt())


def _diagnostic_gradients(
    force_loss: torch.Tensor,
    flow_loss: torch.Tensor,
    model: HeavyAtomFlowModel,
    groups: Mapping[str, list[torch.nn.Parameter]],
    *,
    lambda_force: float,
    lambda_flow: float,
) -> dict[str, float]:
    parameters = [parameter for values in groups.values() for parameter in values]
    result: dict[str, float] = {}
    for label, loss in (("force", lambda_force * force_loss), ("flow", lambda_flow * flow_loss)):
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        for name, values in groups.items():
            ids = {id(parameter) for parameter in values}
            selected = [gradient for parameter, gradient in zip(parameters, gradients) if id(parameter) in ids and gradient is not None]
            norm = torch.stack([gradient.detach().float().square().sum() for gradient in selected]).sum().sqrt() if selected else loss.new_zeros(())
            result[f"{label}_grad_{name}"] = float(norm)
    return result


def _validate_sample(sample: Any, *, require_provenance: bool) -> None:
    sample.validate()
    condition, target = sample.condition, sample.targets
    mask = target.force_mask if target.force_mask is not None else condition.atom_mask
    mask = mask & condition.atom_mask
    if mask.shape != condition.atom_mask.shape or not bool(mask.any()):
        raise ValueError("joint batch requires at least one valid source-frame force label")
    if require_provenance and condition.provenance is None:
        raise ValueError("joint mdCATH samples must retain source/history/future provenance")
    provenance = condition.provenance
    if provenance is None:
        return
    if provenance.force_unit != "kcal/mol/angstrom" or provenance.length_unit != "angstrom":
        raise ValueError("joint data must use kcal/mol/angstrom forces and angstrom coordinates")
    if provenance.force_scope != "direct_heavy_atom":
        raise ValueError("joint force supervision must be the direct force on represented heavy atoms")
    if require_provenance:
        if len(provenance.domain) != 1 or len(provenance.replica) != 1 or len(provenance.frame) != 1:
            raise ValueError("each raw joint sample must identify one domain/replica/source frame")
        if len(provenance.history_frames) != 1 or len(provenance.future_frame) != 1:
            raise ValueError("each raw joint sample must identify history and future frames")
        source = int(provenance.frame[0])
        history = tuple(int(frame) for frame in provenance.history_frames[0])
        future = int(provenance.future_frame[0])
        lag = int(round(float(condition.lag[0])))
        if not history or history[-1] != source or future != source + lag:
            raise ValueError("history/source/future frame mapping is inconsistent")
        if target.force_current.shape != condition.current_positions.shape:
            raise ValueError("source force atom mapping does not match source coordinates")
        if target.x_future.shape != condition.current_positions.shape:
            raise ValueError("future coordinates do not match the source atom mapping")


def sample_indices_within_residue_limit(
    samples: Any, max_sample_residues: Optional[int]
) -> tuple[list[int], Optional[dict[str, int]]]:
    """Filter batch indices by domain length without changing the pair dataset."""
    all_indices = list(range(len(samples)))
    if max_sample_residues is None:
        return all_indices, None
    if max_sample_residues < 1:
        raise ValueError("max_sample_residues must be positive")
    keys = getattr(samples, "keys", None)
    reader = getattr(samples, "reader", None)
    if keys is None or reader is None or len(keys) != len(all_indices):
        raise TypeError("residue-limited sampling requires a keyed mdCATH pair dataset")

    domains = sorted({key.domain for key in keys})
    residue_count: dict[str, int] = {}
    for domain in domains:
        with reader._h5py.File(reader._files[domain], "r") as shard:
            residue_count[domain] = int(shard[domain].attrs["numResidues"])
    allowed = [
        index for index, key in enumerate(keys)
        if residue_count[key.domain] <= max_sample_residues
    ]
    if not allowed:
        raise ValueError(
            f"no training pairs remain at max_sample_residues={max_sample_residues}"
        )
    included_domains = {keys[index].domain for index in allowed}
    skipped_domains = set(domains) - included_domains
    summary = {
        "max_sample_residues": int(max_sample_residues),
        "eligible_pair_count": len(allowed),
        "skipped_pair_count": len(all_indices) - len(allowed),
        "eligible_domain_count": len(included_domains),
        "skipped_domain_count": len(skipped_domains),
        "largest_included_domain_residues": max(
            residue_count[domain] for domain in included_domains
        ),
        "largest_skipped_domain_residues": max(
            (residue_count[domain] for domain in skipped_domains), default=0
        ),
    }
    return allowed, summary


def train_joint_steps(
    model: HeavyAtomFlowModel,
    samples: Any,
    optimizer: torch.optim.Optimizer,
    *,
    normalizer: ForceNormalizer,
    joint_config: Mapping[str, Any],
    steps: int,
    step_offset: int = 0,
    seed: Optional[int] = None,
    flow_generator: Optional[torch.Generator] = None,
    batch_size: Optional[int] = None,
    microbatch_size: Optional[int] = None,
    sample_indices: Optional[list[int]] = None,
    progress_callback=None,
    require_provenance: bool = False,
) -> list[dict[str, float]]:
    """Apply force and flow losses in one optimizer update per global step."""
    if not hasattr(samples, "__getitem__") or not hasattr(samples, "__len__"):
        raise TypeError("joint datasets must support lazy indexed access")
    if len(samples) < 1 or steps < 1 or step_offset < 0:
        raise ValueError("joint training needs samples and positive optimizer-step count")
    validate_normalizer(normalizer.as_dict())
    cfg = joint_config["training"]
    flow_cfg = joint_config["flow"]
    device = next(model.parameters()).device
    generator = flow_generator
    if generator is None:
        generator = torch.Generator(device=device)
        if seed is None:
            seed = int(torch.initial_seed())
        generator.manual_seed(int(seed))
    elif torch.device(generator.device).type != device.type:
        raise ValueError("flow generator and model must use the same device type")
    accumulation = int(cfg["accumulation_steps"])
    batch_size = int(cfg["batch_size"] if batch_size is None else batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    microbatch_size = batch_size if microbatch_size is None else int(microbatch_size)
    if not 1 <= microbatch_size <= batch_size:
        raise ValueError("microbatch_size must be between 1 and batch_size")
    batch_indices = list(range(len(samples))) if sample_indices is None else list(sample_indices)
    if not batch_indices or any(index < 0 or index >= len(samples) for index in batch_indices):
        raise ValueError("sample_indices must contain valid indices into the joint dataset")
    geometry_config = GeometryLossConfig(**dict(flow_cfg.get("geometry", {})))
    geometry_scale = float(flow_cfg.get("geometry_scale", 1.0))
    groups = joint_parameter_groups(model)
    history: list[dict[str, float]] = []
    model.train()
    for update in range(steps):
        global_step = step_offset + update
        optimizer.zero_grad(set_to_none=True)
        accumulated: dict[str, float] = {}
        first_diagnostics: dict[str, float] = {}
        first_z_rms: dict[str, float] = {}
        total_samples = min(batch_size, len(batch_indices))
        for micro in range(accumulation):
            micro_step = global_step * accumulation + micro
            start = (micro_step * batch_size) % len(batch_indices)
            raw_batch = [
                samples[batch_indices[(start + offset) % len(batch_indices)]]
                for offset in range(total_samples)
            ]
            for sample in raw_batch:
                _validate_sample(sample, require_provenance=require_provenance)
            from force_md.heavy_flow.data import collate_heavy_flow

            for batch_start in range(0, total_samples, microbatch_size):
                micro_batch = raw_batch[batch_start:batch_start + microbatch_size]
                batch_weight = len(micro_batch) / (total_samples * accumulation)
                batch = collate_heavy_flow(micro_batch).to(device)
                condition, target = batch.condition, batch.targets

                # One target-free source encoding is shared by both objectives.
                bundle = model.encode_condition(condition)
                force_mask = (target.force_mask if target.force_mask is not None else condition.atom_mask) & condition.atom_mask
                force, force_metrics = masked_normalized_force_mse(
                    bundle.force_mean,
                    target.force_current,
                    force_mask,
                    normalizer,
                )

                future_mask = target.future_mask if target.future_mask is not None else condition.atom_mask
                path = build_flow_path(
                    condition.current_positions,
                    target.x_future,
                    atom_mask=condition.atom_mask,
                    future_mask=future_mask,
                    lag=condition.lag,
                    sigma_scale=model.sigma_scale,
                    remove_center_of_mass_noise=model.remove_center_of_mass_noise,
                    generator=generator,
                )
                velocity = model.velocity(bundle, path.x_s, path.flow_time, recompute_spatial=True)
                flow = rectified_flow_loss(velocity, path.target_velocity, path.mask)
                endpoint = endpoint_from_velocity(path.x_s, path.flow_time, velocity)
                endpoint = torch.where(path.mask[..., None], endpoint, condition.current_positions)
                if geometry_scale > 0:
                    geometry = compute_geometry_regularization(
                        endpoint, path.x1, bundle.atom_topology, config=geometry_config
                    )
                else:
                    zero = endpoint.new_zeros(())
                    geometry = GeometryLossBreakdown(
                        bond=zero, angle=zero, peptide=zero,
                        backbone_torsion=zero, sidechain_torsion=zero,
                        chirality=zero, clash=zero,
                    )
                weighted_force = float(cfg["lambda_force"]) * force
                weighted_flow = float(cfg["lambda_flow"]) * flow
                weighted_geometry = geometry_scale * geometry.total
                objective = weighted_force + weighted_flow + weighted_geometry
                for name, value in (("force_mse_normalized", force), ("flow_loss", flow),
                                    ("geometry_loss", geometry.total), ("loss", objective)):
                    if not bool(torch.isfinite(value)):
                        raise FloatingPointError(f"non-finite joint {name} at optimizer step {global_step + 1}")

                if (
                    microbatch_size == batch_size
                    and micro == 0
                    and batch_start == 0
                    and int(cfg.get("diagnostic_interval", 0)) > 0
                    and ((global_step + 1) % int(cfg["diagnostic_interval"]) == 0)
                ):
                    first_diagnostics = _diagnostic_gradients(
                        force, flow, model, groups,
                        lambda_force=float(cfg["lambda_force"]),
                        lambda_flow=float(cfg["lambda_flow"]),
                    )
                    state = bundle.physics_state
                    first_z_rms = {
                        "z_atom_scalar_rms": float(state.atom_scalar.detach().float().square().mean().sqrt()),
                        "z_atom_vector_rms": float(state.atom_vector.detach().float().square().mean().sqrt()),
                        "z_atom_axial_rms": float(state.atom_axial.detach().float().square().mean().sqrt()),
                        "z_pair_scalar_rms": float(state.edge_scalar.detach().float().square().mean().sqrt()) if state.edge_scalar.numel() else 0.0,
                    }
                (objective * batch_weight).backward()

                values = {
                    "force_mse_normalized": float(force.detach()),
                    "flow_loss": float(flow.detach()),
                    "geometry_loss": float(geometry.total.detach()),
                    "weighted_force_loss": float(weighted_force.detach()),
                    "weighted_flow_loss": float(weighted_flow.detach()),
                    "weighted_geometry_loss": float(weighted_geometry.detach()),
                    "loss": float(objective.detach()),
                    "force_rmse_normalized": float(force_metrics["force_rmse_normalized"]),
                    "force_mae_normalized": float(force_metrics["force_mae_normalized"]),
                    "force_rmse_kcal_mol_angstrom": float(force_metrics["force_rmse_kcal_mol_angstrom"]),
                    "force_mae_kcal_mol_angstrom": float(force_metrics["force_mae_kcal_mol_angstrom"]),
                    **{f"geometry_{key}": value for key, value in geometry.as_dict().items()},
                }
                for name, value in values.items():
                    accumulated[name] = accumulated.get(name, 0.0) + value * batch_weight

        # The force objective is an equal mean over proteins, so the exact
        # batch RMSE is recovered from the accumulated per-protein MSE.
        accumulated["force_rmse_normalized"] = math.sqrt(accumulated["force_mse_normalized"])
        accumulated["force_rmse_kcal_mol_angstrom"] = (
            accumulated["force_rmse_normalized"] * float(normalizer.scale)
        )

        trainable = model.trainable_parameters
        finite_optimizer_gradients(trainable)
        grad_norms = {name: _group_gradient_norm(values) for name, values in groups.items()}
        for required_group in ("context", "physics", "force_mean", "decoder"):
            if not math.isfinite(grad_norms[required_group]) or grad_norms[required_group] <= 0.0:
                raise FloatingPointError(
                    f"joint optimizer step {global_step + 1} has no finite nonzero gradient for {required_group}"
                )
        clip_norm = torch.nn.utils.clip_grad_norm_(
            trainable, float(cfg["gradient_clip_norm"]), error_if_nonfinite=True
        )
        if not bool(torch.isfinite(clip_norm)):
            raise FloatingPointError(f"non-finite joint gradient norm at step {global_step + 1}")
        optimizer.step()
        metrics = {
            "step": float(global_step + 1),
            **accumulated,
            **{f"grad_{name}": value for name, value in grad_norms.items()},
            "grad_norm_preclip": float(clip_norm),
            "lr_upstream": float(optimizer.param_groups[0]["lr"]),
            "lr_decoder": float(optimizer.param_groups[1]["lr"]),
            "nonfinite": 0.0,
            "uncertainty_mode_fixed": 1.0,
            **first_diagnostics,
            **first_z_rms,
        }
        history.append(metrics)
        if progress_callback is not None:
            progress_callback(metrics)
    return history


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_joint_training_pairs(
    reader: MdCathDataset,
    upstream_config: Mapping[str, Any],
    joint_config: Mapping[str, Any],
    *,
    corpus_plan: Optional[Mapping[str, Any]] = None,
    corpus_chunk_index: Optional[int] = None,
) -> tuple[HeavyFlowTemporalPairDataset, PhysicsSplitManifest, dict[str, Any]]:
    """Build same-trajectory pairs and enforce source/future block boundaries."""
    joint_cfg = validate_joint_config(joint_config, upstream_config)
    data = joint_cfg["data"]
    history = HistoryConfig.from_config(upstream_config)
    if (corpus_plan is None) != (corpus_chunk_index is None):
        raise ValueError("corpus plan and chunk index must be provided together")
    if corpus_plan is None:
        manifest = build_physics_splits(
            reader,
            same_domain_fraction=float(data["same_domain_validation_fraction"]),
            unseen_domain_fraction=float(data["unseen_domain_validation_fraction"]),
            temporal_block_size=int(data["temporal_block_size"]),
            seed=int(data["split_seed"]),
        )
        chunk_domains = None
    else:
        entries = chunk_entries(corpus_plan, int(corpus_chunk_index))
        if not entries:
            raise ValueError(f"corpus chunk {corpus_chunk_index} is outside the plan")
        chunk_domains = {str(entry["domain"]) for entry in entries}
        indexed_domains = {PhysicsFrameKey.from_value(key).domain for key in reader.index}
        if indexed_domains != chunk_domains:
            missing = sorted(chunk_domains - indexed_domains)[:5]
            extra = sorted(indexed_domains - chunk_domains)[:5]
            raise ValueError(
                "corpus chunk domain set differs from the pinned plan "
                f"(missing={missing}, extra={extra})"
            )
        manifest = fixed_frame_split(
            reader.index, corpus_plan, seed=int(data["split_seed"])
        )
        manifest.temporal_block_size = int(data["temporal_block_size"])
    block_size = manifest.temporal_block_size
    lag = int(data["future_lag_frames"])
    eligible: list[PhysicsFrameKey] = []
    excluded_force = 0
    excluded_cross_block = 0
    for key in manifest.train:
        if f"{key.temperature}/{key.replica}" in reader.quarantine.get(key.domain, set()):
            excluded_force += 1
            continue
        history_frames = history.frames(key.frame)
        all_frames = (*history_frames, key.frame, key.frame + lag)
        if len({frame // block_size for frame in all_frames}) != 1:
            excluded_cross_block += 1
            continue
        eligible.append(key)
    dataset = HeavyFlowTemporalPairDataset(
        reader,
        eligible,
        history_config=history,
        future_lag_frames=lag,
    )
    if not dataset:
        raise ValueError("joint training split contains no leakage-safe source/future pairs with force labels")
    keys = [key.as_dict() for key in dataset.keys]
    summary = {
        "index_count": len(reader.index),
        "manifest_train_count": len(manifest.train),
        "eligible_pair_count": len(dataset),
        "excluded_force_quarantine": excluded_force,
        "excluded_temporal_block_boundary": excluded_cross_block,
        "dataset_excluded_coordinate_or_future": len(dataset.excluded_keys),
        "future_lag_frames": lag,
        "history": history.as_dict(),
        "pair_key_sha256": _sha256_json(keys),
    }
    if corpus_plan is not None:
        summary.update({
            "corpus_plan_digest": str(corpus_plan["digest"]),
            "corpus_chunk_index": int(corpus_chunk_index),
            "corpus_chunk_domain_count": len(chunk_domains),
            "corpus_chunk_domains_sha256": _sha256_json(sorted(chunk_domains)),
            "fixed_split_type": "corpus_plan_domains",
        })
    manifest.metadata = dict(manifest.metadata) | {"joint_source_force_flow": summary}
    return dataset, manifest, summary


def fit_joint_normalizer(reader: MdCathDataset, dataset: HeavyFlowTemporalPairDataset) -> ForceNormalizer:
    """Reuse the reader's force-only heavy-atom streaming normalization path."""
    normalizer = ForceNormalizer.fit_from_force_arrays(
        (reader.load_force_arrays(*key.as_tuple()) for key in dataset.keys),
        force_unit="kcal/mol/angstrom",
    )
    return validate_normalizer(normalizer.as_dict())


def _rng_state(flow_generator: torch.Generator) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "flow_generator": flow_generator.get_state(),
    }


def _restore_rng_state(state: Mapping[str, Any], flow_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    flow_generator.set_state(state["flow_generator"].cpu())


def save_joint_checkpoint(
    path: str | Path,
    model: HeavyAtomFlowModel,
    optimizer: torch.optim.Optimizer,
    *,
    normalizer: ForceNormalizer,
    upstream_config: Mapping[str, Any],
    joint_config: Mapping[str, Any],
    split_manifest: PhysicsSplitManifest,
    data_provenance: Mapping[str, Any],
    init_provenance: Mapping[str, Any],
    global_step: int,
    flow_generator: torch.Generator,
    metrics: Optional[Mapping[str, Any]] = None,
    corpus_rotation: Optional[Mapping[str, Any]] = None,
) -> None:
    """Atomically write a strict v4 joint checkpoint after optimizer updates."""
    if global_step < 1:
        raise ValueError("a joint training checkpoint requires at least one completed optimizer step")
    if model.upstream_is_frozen or model.uncertainty_mode != "fixed":
        raise ValueError("joint checkpoint requires trainable upstream and fixed uncertainty mode")
    upstream_cfg = architecture_config(upstream_config)
    joint_cfg = validate_joint_config(joint_config, upstream_cfg)
    validate_normalizer(normalizer.as_dict())
    state = model.state_dict()
    upstream = {
        key: value.detach().cpu()
        for key, value in state.items()
        if key.startswith(("context_encoder.", "predictor.", "force_head."))
    }
    model_state = {key: value.detach().cpu() for key, value in state.items()}
    if not upstream:
        raise RuntimeError("joint checkpoint would have no upstream state")
    scale = float(normalizer.scale)
    contract = {
        "mean": FORCE_MEAN_UNIT,
        "force_logvar": FORCE_LOGVAR_UNIT,
        "variance_parameterization": VARIANCE_PARAMETERIZATION,
        "internal_variance": NORMALIZED_VARIANCE_UNIT,
        "variance_floor": float(upstream_cfg["force_head"]["variance_floor"]),
    }
    joint_training = {
        "training_mode": "joint_force_mse_flow",
        "optimizer_steps": int(global_step),
        "force_mse_optimizer_updates": int(global_step),
        "flow_optimizer_updates": int(global_step),
        "uncertainty_mode": "fixed",
        "fixed_normalized_variance": 1.0,
        "fixed_normalized_log_variance": 0.0,
        "force_objective": "masked_normalized_component_mse",
        "flow_objective": "existing_rectified_flow_mse",
        "lambda_force": float(joint_cfg["training"]["lambda_force"]),
        "lambda_flow": float(joint_cfg["training"]["lambda_flow"]),
        "force_normalizer_scale": scale,
        "force_normalizer_unit": normalizer.force_unit,
        "precision": joint_cfg["training"]["precision"],
    }
    payload = {
        "stage": "stage4_joint_force_flow",
        "architecture_version": ARCHITECTURE_VERSION,
        "history": HistoryConfig.from_config(upstream_cfg).as_dict(),
        "config": upstream_cfg,
        "joint_config": joint_cfg,
        "normalizer": normalizer.as_dict(),
        "normalizer_definition": NORMALIZER_DEFINITION,
        "force_distribution_contract": contract,
        "upstream_training": {
            "status": "joint_force_mse_flow_optimized",
            "optimizer_steps": int(global_step),
            "force_mse_optimizer_updates": int(global_step),
            "flow_optimizer_updates": int(global_step),
            "is_stage3_force_only_checkpoint": False,
        },
        "training_mode": "joint_force_mse_flow",
        "force_objective": "masked_normalized_component_mse",
        "flow_objective": "existing_rectified_flow_mse",
        "joint_training": joint_training,
        "model_state": model_state,
        "upstream": upstream,
        "upstream_config": upstream_cfg,
        "upstream_source_stage": "stage4_joint_force_flow",
        "upstream_frozen": False,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None,
        "amp_state": None,
        "step": int(global_step),
        "rng_state": _rng_state(flow_generator),
        "split_manifest": split_manifest.to_dict(),
        "data_provenance": dict(data_provenance),
        "init_provenance": dict(init_provenance),
        "provenance": {
            "esmc": dict(model.context_encoder.geometry_encoder.sequence_encoder.provenance),
            "normalizer_definition": NORMALIZER_DEFINITION,
            "data_pair_summary": dict(data_provenance),
            "init": dict(init_provenance),
            "training_precision": "fp32",
        },
        "metrics": dict(metrics or {}),
    }
    if corpus_rotation is not None:
        payload["corpus_rotation"] = dict(corpus_rotation)
    validate_checkpoint(payload, require_trained=True)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_joint_checkpoint(
    path: str | Path,
    *,
    joint_config: Mapping[str, Any],
    upstream_config: Mapping[str, Any],
    device: str = "cpu",
    allow_objective_change: bool = False,
) -> tuple[HeavyAtomFlowModel, torch.optim.Optimizer, ForceNormalizer, dict[str, Any]]:
    """Strictly restore a complete joint model and optimizer state."""
    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("joint checkpoint must contain a mapping")
    if payload.get("stage") != "stage4_joint_force_flow":
        raise ValueError("--resume-joint-checkpoint requires a stage4_joint_force_flow checkpoint")
    validate_checkpoint(payload, require_trained=True)
    saved_config = validate_joint_config(payload.get("joint_config", {}), payload["config"])
    requested_config = validate_joint_config(joint_config, upstream_config)
    if saved_config != requested_config:
        if allow_objective_change:
            comparable_saved = copy.deepcopy(saved_config)
            comparable_requested = copy.deepcopy(requested_config)
            for root, key in (("training", "lambda_force"), ("training", "lambda_flow"), ("flow", "geometry_scale")):
                comparable_saved[root][key] = comparable_requested[root][key]
            if comparable_saved != comparable_requested:
                raise ValueError(
                    "joint resume config differs beyond lambda_force, lambda_flow, and geometry_scale"
                )
        else:
            raise ValueError("joint resume config differs from the checkpoint's objective/model configuration")
    expected_upstream = architecture_config(upstream_config)
    if expected_upstream != architecture_config(payload["config"]):
        raise ValueError("joint resume upstream config differs from the saved architecture config")
    normalizer = validate_normalizer(payload["normalizer"])
    model = build_joint_model(
        expected_upstream,
        requested_config,
        normalizer=normalizer,
        device=device,
        upstream_provenance=payload.get("init_provenance", {}),
    )
    try:
        model.load_state_dict(payload["model_state"], strict=True)
    except RuntimeError as exc:
        raise ValueError("joint model state does not strictly match the v4 architecture") from exc
    model.train()
    optimizer = build_joint_optimizer(model, requested_config)
    if not isinstance(payload.get("optimizer_state"), Mapping):
        raise ValueError("joint resume checkpoint is missing optimizer state")
    optimizer.load_state_dict(payload["optimizer_state"])
    return model, optimizer, normalizer, dict(payload)


def _load_init_checkpoint(
    path: str | Path,
    *,
    upstream_config: Mapping[str, Any],
    model: HeavyAtomFlowModel,
) -> tuple[ForceNormalizer, dict[str, Any]]:
    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("upstream initialization checkpoint must contain a mapping")
    if payload.get("stage") != "stage3_atom_physics":
        raise ValueError("--init-upstream-checkpoint accepts only a v4 Stage 3 checkpoint")
    validate_checkpoint(payload, require_trained=True)
    expected = architecture_config(upstream_config)
    if architecture_config(payload["config"]) != expected:
        raise ValueError("Stage 3 init checkpoint config does not match --upstream-config")
    normalizer = validate_normalizer(payload["normalizer"])
    model.context_encoder.load_state_dict(
        {key.removeprefix("context_encoder."): value for key, value in payload["upstream"].items() if key.startswith("context_encoder.")},
        strict=True,
    )
    model.predictor.load_state_dict(
        {key.removeprefix("predictor."): value for key, value in payload["upstream"].items() if key.startswith("predictor.")},
        strict=True,
    )
    model.force_head.load_state_dict(
        {key.removeprefix("force_head."): value for key, value in payload["upstream"].items() if key.startswith("force_head.")},
        strict=True,
    )
    model.force_head.force_scale.fill_(normalizer.scale)
    model.train()
    if model.upstream_is_frozen:
        raise RuntimeError("loading a Stage 3 init unexpectedly froze joint upstream weights")
    provenance = {
        "kind": "compatible_v4_stage3_weight_init",
        "source": str(source.resolve()),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "step": int(payload.get("step", 0)),
        "source_training": dict(payload.get("upstream_training", {})),
        "optimizer_state_reused": False,
        "decoder_initialized_fresh": True,
        "joint_optimizer_initialized_fresh": True,
    }
    return normalizer, provenance


def _load_reader(data: Mapping[str, Any], *, data_dir: Optional[str] = None,
                 frames_per_trajectory: Optional[int] = None,
                 max_domains: Optional[int] = None,
                 quarantine_path: Optional[str] = None,
                 coord_quarantine_path: Optional[str] = None) -> MdCathDataset:
    return MdCathDataset(MdCathConfig(
        data_dir=data_dir or data.get("data_dir", "data"),
        represented_scope="heavy_atom",
        frames_per_trajectory=frames_per_trajectory or int(data["frames_per_trajectory"]),
        max_domains=max_domains if max_domains is not None else data.get("max_domains"),
        max_residues=data.get("max_residues"),
        temperatures=tuple(data["temperatures"]) if data.get("temperatures") is not None else None,
        replicas=tuple(data["replicas"]) if data.get("replicas") is not None else None,
        quarantine_path=quarantine_path or data.get("quarantine_path"),
        coord_quarantine_path=coord_quarantine_path or data.get("coord_quarantine_path"),
        # HeavyFlow computes sequence features through its own frozen ESM-C
        # backend/cache. Do not load the legacy ESM2 feature branch.
        load_plm=False,
        allow_fake_plm=False,
        check_pbc=True,
    ))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_normalizer(path: Path, normalizer: ForceNormalizer,
                      fit_spec: Mapping[str, Any], source: Mapping[str, Any]) -> None:
    artifact = {
        "definition": NORMALIZER_DEFINITION,
        "normalizer": normalizer.as_dict(),
        "fit_spec": dict(fit_spec),
        "source": dict(source),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(value), sort_keys=True) + "\n")
        handle.flush()


def _corpus_rotation_payload(
    plan: Mapping[str, Any], chunk_index: int, step_in_chunk: int,
    steps_per_chunk: int, *, cycle: int, stop_after_chunk: int,
) -> dict[str, Any]:
    total = math.ceil(len(plan["shards"]) / int(plan["chunk_size"]))
    if not 0 <= chunk_index < total or not 0 <= step_in_chunk <= steps_per_chunk:
        raise ValueError("invalid corpus rotation checkpoint position")
    complete = step_in_chunk == steps_per_chunk
    cycle_complete = complete and chunk_index == stop_after_chunk
    return {
        "schema_version": 1,
        "corpus_plan_digest": str(plan["digest"]),
        "corpus_chunk_index": int(chunk_index),
        "cycle": int(cycle),
        "total_chunks": total,
        "chunk_size": int(plan["chunk_size"]),
        "steps_per_chunk": int(steps_per_chunk),
        "step_in_chunk": int(step_in_chunk),
        "chunk_complete": complete,
        "stop_after_chunk": int(stop_after_chunk),
        "cycle_complete": cycle_complete,
        "next_chunk": int(0 if cycle_complete else chunk_index + 1 if complete else chunk_index),
        "next_cycle": int(cycle + 1 if cycle_complete else cycle),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/heavy_flow/stage4_joint.yaml")
    parser.add_argument("--upstream-config", default="configs/heavy_flow/stage3.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--frames-per-trajectory", type=int, default=None)
    parser.add_argument("--max-domains", type=int, default=None)
    parser.add_argument("--quarantine-path", default=None)
    parser.add_argument("--coord-quarantine-path", default=None)
    parser.add_argument("--init-upstream-checkpoint", default=None)
    parser.add_argument("--resume-joint-checkpoint", default=None)
    parser.add_argument(
        "--allow-objective-change-on-resume", action="store_true",
        help="allow only lambda_force, lambda_flow, and geometry_scale to differ from a joint checkpoint",
    )
    parser.add_argument("--reuse-normalizer", default=None,
                        help="Reuse a compatible force-normalizer JSON without rescanning the corpus")
    parser.add_argument("--corpus-manifest", default=None,
                        help="Pinned corpus plan; enables fixed global domain splits for rotation")
    parser.add_argument("--corpus-chunk-index", type=int, default=None)
    parser.add_argument("--corpus-cycle", type=int, default=0)
    parser.add_argument("--corpus-stop-after-chunk", type=int, default=5)
    parser.add_argument("--steps", type=int, default=None, help="additional optimizer updates")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--max-sample-residues", type=int, default=None,
        help="skip pair samples from domains longer than this many residues at batch selection",
    )
    parser.add_argument(
        "--microbatch-size", type=int, default=None,
        help="maximum proteins per forward pass; accumulate gradients over batch-size",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    joint_file = load_yaml(args.config)
    upstream_file = architecture_config(load_yaml(args.upstream_config))
    joint_config = validate_joint_config(joint_file, upstream_file)
    initialization = joint_config["initialization"]
    init_path = args.init_upstream_checkpoint or initialization.get("init_upstream_checkpoint")
    resume_path = args.resume_joint_checkpoint or initialization.get("resume_joint_checkpoint")
    if init_path and resume_path:
        raise ValueError("choose either --init-upstream-checkpoint or --resume-joint-checkpoint")
    if args.init_upstream_checkpoint and initialization.get("resume_joint_checkpoint"):
        raise ValueError("CLI upstream init conflicts with configured joint resume")
    if args.resume_joint_checkpoint and initialization.get("init_upstream_checkpoint"):
        raise ValueError("CLI joint resume conflicts with configured Stage 3 init")
    steps = int(args.steps if args.steps is not None else joint_config["training"]["steps"])
    batch_size = int(args.batch_size if args.batch_size is not None else joint_config["training"]["batch_size"])
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch size must be positive")
    if (args.corpus_manifest is None) != (args.corpus_chunk_index is None):
        raise ValueError("--corpus-manifest and --corpus-chunk-index must be provided together")
    if args.corpus_cycle < 0 or args.corpus_stop_after_chunk < -1:
        raise ValueError("corpus cycle must be nonnegative and stop-after-chunk must be -1 or nonnegative")
    corpus_plan = load_plan(args.corpus_manifest) if args.corpus_manifest else None
    if corpus_plan is not None:
        chunk_entries(corpus_plan, args.corpus_chunk_index)
        if not chunk_entries(corpus_plan, args.corpus_chunk_index):
            raise ValueError("--corpus-chunk-index is outside the pinned plan")
    seed = int(joint_config["training"]["seed"])
    output_dir = Path(args.output_dir or joint_config["output"]["directory"])
    checkpoint_path = output_dir / joint_config["output"]["checkpoint_name"]
    metrics_path = output_dir / joint_config["output"]["metrics_name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if not resume_path and (checkpoint_path.exists() or metrics_path.exists()):
        raise FileExistsError(f"output already exists; choose a fresh output-dir or resume: {output_dir}")

    _seed_everything(seed)
    reader = _load_reader(
        joint_config["data"], data_dir=args.data_dir,
        frames_per_trajectory=args.frames_per_trajectory,
        max_domains=args.max_domains,
        quarantine_path=args.quarantine_path,
        coord_quarantine_path=args.coord_quarantine_path,
    )
    try:
        dataset, split_manifest, pair_summary = build_joint_training_pairs(
            reader, upstream_file, joint_config,
            corpus_plan=corpus_plan,
            corpus_chunk_index=args.corpus_chunk_index,
        )
        sample_indices, batch_filter_summary = sample_indices_within_residue_limit(
            dataset, args.max_sample_residues
        )
        data_provenance = dict(pair_summary)
        if batch_filter_summary is not None:
            data_provenance["batch_sample_filter"] = batch_filter_summary
            print(json.dumps({"event": "batch_sample_filter", **batch_filter_summary}, sort_keys=True), flush=True)
        start_step = 0
        step_in_chunk_start = 0
        init_provenance: dict[str, Any]
        if resume_path:
            model, optimizer, normalizer, previous = load_joint_checkpoint(
                resume_path, joint_config=joint_config, upstream_config=upstream_file,
                device=args.device,
                allow_objective_change=args.allow_objective_change_on_resume,
            )
            start_step = int(previous["step"])
            init_provenance = dict(previous.get("init_provenance", {}))
            saved_rotation = previous.get("corpus_rotation")
            if corpus_plan is None:
                if saved_rotation is not None:
                    raise ValueError("a corpus-rotation checkpoint requires --corpus-manifest and --corpus-chunk-index")
                if previous.get("data_provenance", {}).get("pair_key_sha256") != pair_summary["pair_key_sha256"]:
                    raise ValueError("joint resume data pair index differs from the saved split; refusing silent data change")
                if previous.get("split_manifest") != split_manifest.to_dict():
                    raise ValueError("joint resume split manifest differs from the saved split")
            else:
                if not isinstance(saved_rotation, Mapping):
                    raise ValueError("corpus rotation requires a checkpoint with corpus_rotation metadata")
                if saved_rotation.get("corpus_plan_digest") != corpus_plan["digest"]:
                    raise ValueError("joint checkpoint belongs to a different corpus plan")
                previous_index = int(saved_rotation.get("corpus_chunk_index", -1))
                requested_index = int(args.corpus_chunk_index)
                previous_cycle = int(saved_rotation.get("cycle", -1))
                if previous_cycle == args.corpus_cycle and previous_index == requested_index and not saved_rotation.get("chunk_complete", False):
                    if previous.get("data_provenance", {}).get("pair_key_sha256") != pair_summary["pair_key_sha256"]:
                        raise ValueError("mid-chunk resume pair index differs from the saved chunk")
                    if previous.get("split_manifest") != split_manifest.to_dict():
                        raise ValueError("mid-chunk resume split differs from the saved chunk")
                    step_in_chunk_start = int(saved_rotation.get("step_in_chunk", 0))
                    if int(saved_rotation.get("steps_per_chunk", -1)) != steps:
                        raise ValueError("steps-per-chunk changed during an interrupted chunk")
                    if step_in_chunk_start >= steps:
                        raise ValueError("checkpoint marks this chunk complete; advance to its next chunk")
                elif (previous_cycle == args.corpus_cycle and previous_index + 1 == requested_index
                      and saved_rotation.get("chunk_complete") is True
                      and int(saved_rotation.get("next_chunk", -1)) == requested_index):
                    step_in_chunk_start = 0
                elif (previous_cycle + 1 == args.corpus_cycle and requested_index == 0
                      and saved_rotation.get("cycle_complete") is True
                      and int(saved_rotation.get("next_cycle", -1)) == args.corpus_cycle):
                    step_in_chunk_start = 0
                else:
                    raise ValueError(
                        "joint checkpoint chunk position does not hand off to the requested corpus chunk"
                    )
            flow_generator = torch.Generator(device=args.device)
            flow_generator.manual_seed(seed)
            _restore_rng_state(previous["rng_state"], flow_generator)
        else:
            if init_path:
                init_payload = torch.load(init_path, map_location="cpu", weights_only=False)
                if not isinstance(init_payload, Mapping):
                    raise ValueError("Stage 3 init checkpoint must contain a mapping")
                if init_payload.get("stage") != "stage3_atom_physics":
                    raise ValueError("joint init accepts only a compatible v4 Stage 3 checkpoint; v2 requires joint scratch")
                normalizer = validate_normalizer(init_payload["normalizer"])
                source_provenance = {"stage": "stage3_atom_physics", "source": str(init_path)}
            elif args.reuse_normalizer:
                normalizer, reused_normalizer_provenance = load_normalizer_artifact(args.reuse_normalizer)
                source_provenance = {
                    "stage": "joint_scratch",
                    "normalizer_source": reused_normalizer_provenance,
                }
            else:
                normalizer = fit_joint_normalizer(reader, dataset)
                source_provenance = {"stage": "joint_scratch"}
            model = build_joint_model(
                upstream_file, joint_config, normalizer=normalizer,
                device=args.device, upstream_provenance=source_provenance,
            )
            if init_path:
                loaded_normalizer, init_provenance = _load_init_checkpoint(
                    init_path, upstream_config=upstream_file, model=model
                )
                if loaded_normalizer != normalizer:
                    raise ValueError("Stage 3 init normalizer changed while loading")
            else:
                init_provenance = {
                    "kind": "v4_joint_scratch",
                    "source": None,
                    "upstream_training_required": False,
                    "esmc_body_frozen": True,
                    "normalizer_source": source_provenance.get("normalizer_source"),
                }
            optimizer = build_joint_optimizer(model, joint_config)
            flow_generator = torch.Generator(device=args.device)
            flow_generator.manual_seed(seed)

        normalizer_source = (
            {"kind": "restored_joint_checkpoint", "source": str(resume_path)} if resume_path
            else {"kind": "compatible_v4_stage3_checkpoint", "source": str(init_path)} if init_path
            else {"kind": "reused_normalizer_artifact", "provenance": init_provenance.get("normalizer_source")}
            if args.reuse_normalizer
            else {"kind": "train_pair_source_forces", "source": "streaming force arrays"}
        )
        normalizer_fit_spec = {
            "represented_scope": "heavy_atom",
            "force_unit": normalizer.force_unit,
            "definition": NORMALIZER_DEFINITION,
            "training_pair_count": len(dataset),
            "pair_key_sha256": pair_summary["pair_key_sha256"],
        }
        normalizer_artifact = output_dir / "normalizer.json"
        if resume_path and normalizer_artifact.exists():
            saved_normalizer, _ = load_normalizer_artifact(normalizer_artifact)
            if saved_normalizer != normalizer:
                raise ValueError("output normalizer artifact disagrees with the resumed checkpoint")
        else:
            _write_normalizer(normalizer_artifact, normalizer, normalizer_fit_spec, normalizer_source)
        split_manifest.save(output_dir / "split_manifest.json")
        if resume_path and not metrics_path.exists():
            _append_jsonl(metrics_path, {"event": "resume", "step": start_step, "checkpoint": str(resume_path)})

        def report(metrics: dict[str, float]) -> None:
            global_step = int(metrics["step"])
            rotation = (
                _corpus_rotation_payload(
                    corpus_plan, int(args.corpus_chunk_index),
                    step_in_chunk_start + global_step - start_step, steps,
                    cycle=args.corpus_cycle, stop_after_chunk=args.corpus_stop_after_chunk,
                ) if corpus_plan is not None else None
            )
            if global_step % int(joint_config["training"]["log_every"]) == 0:
                _append_jsonl(metrics_path, metrics)
                print(json.dumps(metrics, sort_keys=True), flush=True)
            if global_step % int(joint_config["training"]["save_every"]) == 0:
                save_joint_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    normalizer=normalizer,
                    upstream_config=upstream_file,
                    joint_config=joint_config,
                    split_manifest=split_manifest,
                    data_provenance=data_provenance,
                    init_provenance=init_provenance,
                    global_step=global_step,
                    flow_generator=flow_generator,
                    metrics=metrics,
                    corpus_rotation=rotation,
                )

        device = torch.device(args.device)
        if device.type == "cuda":
            # Reset after model/optimizer setup so the reported peak includes
            # their resident memory plus the full forward/backward step.
            torch.cuda.reset_peak_memory_stats(device)

        steps_to_run = steps - step_in_chunk_start
        logs = train_joint_steps(
            model,
            dataset,
            optimizer,
            normalizer=normalizer,
            joint_config=joint_config,
            steps=steps_to_run,
            step_offset=start_step,
            seed=seed,
            flow_generator=flow_generator,
            batch_size=batch_size,
            microbatch_size=args.microbatch_size,
            sample_indices=sample_indices,
            progress_callback=report,
            require_provenance=True,
        )
        final_step = start_step + len(logs)
        final_metrics = logs[-1]
        save_joint_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            normalizer=normalizer,
            upstream_config=upstream_file,
            joint_config=joint_config,
            split_manifest=split_manifest,
            data_provenance=data_provenance,
            init_provenance=init_provenance,
            global_step=final_step,
            flow_generator=flow_generator,
            metrics=final_metrics,
            corpus_rotation=(
                _corpus_rotation_payload(
                    corpus_plan, int(args.corpus_chunk_index),
                    step_in_chunk_start + len(logs), steps,
                    cycle=args.corpus_cycle, stop_after_chunk=args.corpus_stop_after_chunk,
                ) if corpus_plan is not None else None
            ),
        )
        if final_step % int(joint_config["training"]["log_every"]) != 0:
            _append_jsonl(metrics_path, final_metrics)
            print(json.dumps(final_metrics, sort_keys=True), flush=True)
        result = {
            "checkpoint": str(checkpoint_path),
            "metrics": str(metrics_path),
            "normalizer": str(normalizer_artifact),
            "steps_this_run": len(logs),
            "global_step": final_step,
            "samples": len(dataset),
            "loss_first": logs[0]["loss"],
            "loss_last": logs[-1]["loss"],
            "batch_size": batch_size,
            "batch_sample_filter": batch_filter_summary,
            "steps_per_chunk": steps if corpus_plan is not None else None,
            "corpus_chunk_index": args.corpus_chunk_index,
        }
        if device.type == "cuda":
            gib = float(1024 ** 3)
            result["peak_vram_allocated_gib"] = torch.cuda.max_memory_allocated(device) / gib
            result["peak_vram_reserved_gib"] = torch.cuda.max_memory_reserved(device) / gib
        print(json.dumps(result, indent=2), flush=True)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
