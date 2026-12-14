"""Train a force-free sequence/geometry conditioned rectified-flow model.

The context encoder is built directly from the sequence, geometry, and context
sections of a Stage 3 architecture file.  Stage 3 force modules and checkpoints
are never constructed or loaded.  Training reads coordinates only and optimizes
the future-coordinate rectified-flow objective (plus optional geometry terms).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from force_md.data.adapters.mdcath import MdCathConfig, MdCathDataset
from force_md.heavy_flow.context_encoder import HeavyFlowContextConfig, HeavyFlowContextEncoder
from force_md.heavy_flow.corpus_plan import chunk_entries, fixed_frame_split, load_plan
from force_md.heavy_flow.data import bonds_from_topology
from force_md.heavy_flow.esmc_encoder import ESMCConfig
from force_md.heavy_flow.flow_decoder import FlowDecoder, FlowDecoderConfig
from force_md.heavy_flow.geometry_encoder import HeavyFlowGeometryConfig
from force_md.heavy_flow.atom_graph import HeavyFlowGraphConfig
from force_md.heavy_flow.geometry_losses import (
    GeometryLossConfig,
    combined_flow_loss,
    compute_geometry_regularization,
)
from force_md.heavy_flow.history import HistoryConfig
from force_md.heavy_flow.physics_dataset import (
    PhysicsFrameKey,
    PhysicsSplitManifest,
    build_physics_splits,
)
from force_md.data.adapters.lag_pairs import exact_lag_frames
from force_md.data.units import MDCATH_PS_PER_FRAME
from force_md.heavy_flow.rectified_flow import (
    build_flow_path,
    endpoint_from_velocity,
    rectified_flow_loss,
)
from force_md.heavy_flow.seqgeo_flow_only import SeqGeoFlowOnlyModel
from force_md.heavy_flow.types import HeavyFlowCondition
from force_md.heavy.domain_topology import load_domain_topology


_TRAIN_KEYS = {
    "flow_objective", "esm_body_frozen", "trainable_sequence_projection",
    "context_lr", "decoder_lr", "weight_decay", "gradient_clip_norm",
    "steps", "batch_size", "microbatch_size", "log_every", "save_every",
    "seed", "precision",
}
_DATA_KEYS = {
    "data_dir", "represented_scope", "frames_per_trajectory", "max_domains",
    "max_residues", "temperatures", "replicas", "coord_quarantine_path",
    "future_lag_frames", "temporal_block_size", "same_domain_validation_fraction",
    "unseen_domain_validation_fraction", "split_seed",
}
_FLOW_EXTRA_KEYS = {"sigma_scale", "remove_center_of_mass_noise", "geometry_scale", "geometry"}
_FLOW_KEYS = set(FlowDecoderConfig.__dataclass_fields__) | _FLOW_EXTRA_KEYS


def _reject_unknown(values: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(set(values) - allowed)
    if extra:
        raise ValueError(f"unknown {where} config key(s): {', '.join(extra)}")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load YAML without importing the Stage 3 force-training stack."""
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    return value


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or config.get("stage") != "stage4_seqgeo_flow_only":
        raise ValueError("config stage must be 'stage4_seqgeo_flow_only'")
    for name in ("training", "flow", "data", "output"):
        if not isinstance(config.get(name), Mapping):
            raise ValueError(f"config requires a {name} mapping")
    result = json.loads(json.dumps(config))
    _reject_unknown(result, {"stage", "training", "flow", "data", "output"}, "root")

    training = result["training"]
    _reject_unknown(training, _TRAIN_KEYS, "training")
    if training.get("flow_objective") != "rectified_flow_mse":
        raise ValueError("training.flow_objective must be rectified_flow_mse")
    if training.get("esm_body_frozen") is not True:
        raise ValueError("training.esm_body_frozen must be true")
    if training.get("trainable_sequence_projection") is not True:
        raise ValueError("training.trainable_sequence_projection must be true")
    if training.get("precision") != "fp32":
        raise ValueError("this trainer currently supports precision: fp32 only")
    for key in ("context_lr", "decoder_lr", "gradient_clip_norm"):
        value = float(training[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"training.{key} must be finite and positive")
    if float(training.get("weight_decay", 0.0)) < 0:
        raise ValueError("training.weight_decay cannot be negative")
    for key in ("steps", "batch_size", "microbatch_size", "log_every", "save_every"):
        if int(training[key]) < 1:
            raise ValueError(f"training.{key} must be positive")

    flow = result["flow"]
    _reject_unknown(flow, _FLOW_KEYS, "flow")
    if flow.get("use_physics_conditioning") is not False:
        raise ValueError("force-free flow requires flow.use_physics_conditioning: false")
    FlowDecoderConfig(**{key: flow[key] for key in FlowDecoderConfig.__dataclass_fields__ if key in flow})
    for key in ("sigma_scale", "geometry_scale"):
        if float(flow.get(key, 0.1 if key == "sigma_scale" else 0.0)) < 0:
            raise ValueError(f"flow.{key} cannot be negative")
    geometry = flow.get("geometry", {})
    if not isinstance(geometry, Mapping):
        raise ValueError("flow.geometry must be a mapping")
    _reject_unknown(geometry, set(GeometryLossConfig.__dataclass_fields__), "flow.geometry")

    data = result["data"]
    _reject_unknown(data, _DATA_KEYS, "data")
    if data.get("represented_scope") != "heavy_atom":
        raise ValueError("this model is configured for heavy atoms")
    if "quarantine_path" in data:
        raise ValueError("force quarantine is not part of the force-free data path")
    if int(data["frames_per_trajectory"]) < 1 or int(data["future_lag_frames"]) < 1:
        raise ValueError("frames_per_trajectory and future_lag_frames must be positive")
    if int(data["temporal_block_size"]) < 1:
        raise ValueError("data.temporal_block_size must be positive")
    output = result["output"]
    _reject_unknown(output, {"directory", "checkpoint_name", "metrics_name"}, "output")
    for key in ("directory", "checkpoint_name", "metrics_name"):
        if not output.get(key):
            raise ValueError(f"output.{key} is required")
    return result


def _kwargs(values: Mapping[str, Any], cls: type) -> dict[str, Any]:
    allowed = {field.name for field in fields(cls)}
    return {key: values[key] for key in allowed if key in values}


def _context_architecture(source: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the parts of the template used by the force-free encoder."""
    result: dict[str, Any] = {}
    for key in ("sequence_encoder", "geometry", "graph", "context"):
        if not isinstance(source.get(key), Mapping):
            raise ValueError(f"sequence/geometry template requires a {key} mapping")
        result[key] = dict(source[key])
    result["history"] = HistoryConfig.from_config(dict(source)).as_dict()
    result["sequence_encoder"].pop("device", None)
    return result


def build_model(
    trainer_config: Mapping[str, Any],
    encoder_template: Mapping[str, Any],
    *,
    device: str,
) -> tuple[SeqGeoFlowOnlyModel, dict[str, Any]]:
    architecture = _context_architecture(encoder_template)
    sequence_values = dict(architecture["sequence_encoder"])
    if "family" in sequence_values:
        sequence_values["model_family"] = sequence_values.pop("family")
    sequence_values["device"] = device
    esm_config = ESMCConfig(**_kwargs(sequence_values, ESMCConfig))
    geometry_config = HeavyFlowGeometryConfig(**_kwargs(architecture["geometry"], HeavyFlowGeometryConfig))
    graph_config = HeavyFlowGraphConfig(**_kwargs(architecture["graph"], HeavyFlowGraphConfig))
    context_config = HeavyFlowContextConfig(**_kwargs(architecture["context"], HeavyFlowContextConfig))
    context_encoder = HeavyFlowContextEncoder(
        geometry_config=geometry_config,
        graph_config=graph_config,
        esmc_config=esm_config,
        context_config=context_config,
    )
    history = HistoryConfig.from_config(architecture)
    if context_config.backbone_history_length != history.length:
        raise ValueError("context backbone history length differs from input history")
    context_encoder.required_history = history

    flow_values = dict(trainer_config["flow"])
    decoder_config = FlowDecoderConfig(**{
        key: flow_values[key]
        for key in FlowDecoderConfig.__dataclass_fields__
        if key in flow_values
    })
    decoder = FlowDecoder(
        context_encoder.output_irreps,
        context_config.joint_scalar_dim,
        physics_scalar_dim=1,
        physics_vector_channels=1,
        physics_axial_channels=1,
        physics_pair_dim=0,
        config=decoder_config,
    )
    model = SeqGeoFlowOnlyModel(
        context_encoder,
        decoder,
        sigma_scale=float(flow_values.get("sigma_scale", 0.1)),
        remove_center_of_mass_noise=bool(flow_values.get("remove_center_of_mass_noise", True)),
    ).to(device)
    sequence_encoder = model.context_encoder.geometry_encoder.sequence_encoder
    if any(parameter.requires_grad for parameter in sequence_encoder.backend.parameters()):
        raise RuntimeError("ESM-C body must remain frozen")
    if not any(parameter.requires_grad for parameter in sequence_encoder.projection.parameters()):
        raise RuntimeError("ESM-C projection must be trainable")
    forbidden = ("predictor.", "force_head.", "force_adapter.", "force_gate.", "physics_tensor_product.", "physics_gate.")
    if any(name.startswith(forbidden) for name, _ in model.named_parameters()):
        raise RuntimeError("force or physics parameters unexpectedly exist in the flow-only model")
    resolved = {
        "context_encoder": architecture,
        "flow_decoder": {
            key: getattr(decoder_config, key)
            for key in FlowDecoderConfig.__dataclass_fields__
        },
        "sigma_scale": model.sigma_scale,
        "remove_center_of_mass_noise": model.remove_center_of_mass_noise,
    }
    return model, resolved


@dataclass(frozen=True)
class CoordinateFlowTargets:
    """Future-coordinate targets; this contract has no force field."""

    x_future: torch.Tensor
    future_mask: torch.Tensor


@dataclass(frozen=True)
class CoordinateFlowSample:
    condition: HeavyFlowCondition
    targets: CoordinateFlowTargets

    def validate(self) -> None:
        self.condition.validate()
        current = self.condition.current_positions
        if self.targets.x_future.shape != current.shape:
            raise ValueError("x_future must match current_positions [B,N,3]")
        if self.targets.future_mask.shape != current.shape[:2] or self.targets.future_mask.dtype != torch.bool:
            raise ValueError("future_mask must be [B,N] bool")
        if not bool(self.targets.x_future.isfinite().all()):
            raise ValueError("x_future contains non-finite coordinates")
        if not bool((~self.targets.future_mask | self.condition.atom_mask).all()):
            raise ValueError("future_mask cannot activate padded atoms")
        if self.targets.x_future.device != current.device or self.targets.future_mask.device != current.device:
            raise ValueError("coordinate sample tensors must share a device")

    def to(self, device: torch.device | str) -> "CoordinateFlowSample":
        result = CoordinateFlowSample(
            condition=self.condition.to(device),
            targets=CoordinateFlowTargets(
                x_future=self.targets.x_future.to(device),
                future_mask=self.targets.future_mask.to(device),
            ),
        )
        result.validate()
        return result


def collate_coordinate_flow(samples: list[CoordinateFlowSample]) -> CoordinateFlowSample:
    """Pad force-free coordinate samples into a dense batch."""
    if not samples:
        raise ValueError("cannot collate an empty coordinate sample list")
    for sample in samples:
        sample.validate()
    batch_size = len(samples)
    history_length = samples[0].condition.history_length
    if any(sample.condition.history_length != history_length for sample in samples):
        raise ValueError("all coordinate samples must have the same history length")
    max_residues = max(sample.condition.sequence_length for sample in samples)
    max_atoms = max(sample.condition.max_atoms for sample in samples)
    max_bonds = max(sample.condition.bond_index.shape[-1] for sample in samples)
    exemplar = samples[0].condition
    device = exemplar.sequence_tokens.device
    dtype = exemplar.x_history.dtype

    sequence_tokens = torch.zeros((batch_size, max_residues), dtype=torch.int64, device=device)
    residue_mask = torch.zeros((batch_size, max_residues), dtype=torch.bool, device=device)
    atom_type = torch.zeros((batch_size, max_atoms), dtype=torch.int64, device=device)
    atom_name = torch.zeros_like(atom_type)
    atom_to_residue = torch.zeros_like(atom_type)
    atom_mask = torch.zeros((batch_size, max_atoms), dtype=torch.bool, device=device)
    x_history = torch.zeros((batch_size, history_length, max_atoms, 3), dtype=dtype, device=device)
    x_future = torch.zeros((batch_size, max_atoms, 3), dtype=dtype, device=device)
    future_mask = torch.zeros((batch_size, max_atoms), dtype=torch.bool, device=device)
    bond_index = torch.full((batch_size, 2, max_bonds), -1, dtype=torch.int64, device=device)
    bond_type = torch.zeros((batch_size, max_bonds), dtype=torch.int64, device=device)
    temperature = torch.zeros((batch_size,), dtype=exemplar.temperature.dtype, device=device)
    lag = torch.zeros((batch_size,), dtype=exemplar.lag.dtype, device=device)
    is_backbone = torch.zeros((batch_size, max_atoms), dtype=torch.bool, device=device)
    is_sidechain = torch.zeros_like(is_backbone)
    terminal_residue = torch.zeros((batch_size, max_residues), dtype=torch.bool, device=device)
    chain_break = torch.zeros((batch_size, max(max_residues - 1, 0)), dtype=torch.bool, device=device)

    for batch_index, sample in enumerate(samples):
        condition = sample.condition
        residues, atoms = condition.sequence_length, condition.max_atoms
        bonds = condition.bond_index.shape[-1]
        sequence_tokens[batch_index, :residues] = condition.sequence_tokens[0]
        residue_mask[batch_index, :residues] = condition.residue_mask[0]
        atom_type[batch_index, :atoms] = condition.atom_type[0]
        atom_name[batch_index, :atoms] = condition.atom_name[0]
        atom_to_residue[batch_index, :atoms] = condition.atom_to_residue[0]
        atom_mask[batch_index, :atoms] = condition.atom_mask[0]
        x_history[batch_index, :, :atoms] = condition.x_history[0]
        x_future[batch_index, :atoms] = sample.targets.x_future[0]
        future_mask[batch_index, :atoms] = sample.targets.future_mask[0]
        if bonds:
            bond_index[batch_index, :, :bonds] = condition.bond_index[0]
            bond_type[batch_index, :bonds] = condition.bond_type[0]
        temperature[batch_index] = condition.temperature[0]
        lag[batch_index] = condition.lag[0]
        if condition.is_backbone is not None:
            is_backbone[batch_index, :atoms] = condition.is_backbone[0]
        if condition.is_sidechain is not None:
            is_sidechain[batch_index, :atoms] = condition.is_sidechain[0]
        if condition.terminal_residue is not None:
            terminal_residue[batch_index, :residues] = condition.terminal_residue[0]
        if condition.chain_break is not None and residues > 1:
            chain_break[batch_index, :residues - 1] = condition.chain_break[0]

    condition = HeavyFlowCondition(
        sequence_tokens=sequence_tokens,
        residue_mask=residue_mask,
        atom_type=atom_type,
        atom_name=atom_name,
        atom_to_residue=atom_to_residue,
        atom_mask=atom_mask,
        x_history=x_history,
        bond_index=bond_index,
        bond_type=bond_type,
        temperature=temperature,
        lag=lag,
        is_backbone=is_backbone,
        is_sidechain=is_sidechain,
        terminal_residue=terminal_residue,
        chain_break=chain_break,
    )
    result = CoordinateFlowSample(
        condition=condition,
        targets=CoordinateFlowTargets(x_future=x_future, future_mask=future_mask),
    )
    result.validate()
    return result


class CoordinateOnlyTemporalPairDataset(torch.utils.data.Dataset):
    """Temporal pairs backed only by coordinates; no force frame is read."""

    def __init__(self, reader, keys, *, history_config: HistoryConfig, future_lag_frames: int):
        self.reader = reader
        self.history_config = history_config
        spacing = float(
            reader.config.ps_per_frame
            if reader.config.ps_per_frame is not None
            else MDCATH_PS_PER_FRAME
        )
        self.future_lag_frames = exact_lag_frames(float(future_lag_frames) * spacing, spacing)
        self.keys: list[PhysicsFrameKey] = []
        self.excluded_keys: list[PhysicsFrameKey] = []
        frame_counts: dict[tuple[str, str, str], int] = {}
        for value in keys:
            key = PhysicsFrameKey.from_value(value)
            trajectory = (key.domain, key.temperature, key.replica)
            if trajectory not in frame_counts:
                group = reader._open(key.domain)[key.domain][key.temperature][key.replica]
                frame_counts[trajectory] = int(group.attrs["numFrames"])
            future = key.frame + self.future_lag_frames
            try:
                history_frames = history_config.frames(key.frame)
                self._check_frames(key, (*history_frames, key.frame, future))
            except ValueError:
                self.excluded_keys.append(key)
                continue
            if future >= frame_counts[trajectory]:
                self.excluded_keys.append(key)
                continue
            self.keys.append(key)

    def _check_frames(self, key: PhysicsFrameKey, frames: tuple[int, ...]) -> None:
        bad = getattr(self.reader, "coord_quarantine", {}).get(key.domain, {}).get(
            f"{key.temperature}/{key.replica}", set()
        )
        if any(frame in bad for frame in frames):
            raise ValueError("history/current/future touches a coordinate-quarantined frame")

    def __len__(self) -> int:
        return len(self.keys)

    def _condition_for_frame(
        self, key: PhysicsFrameKey, frame: int, history: torch.Tensor, bond_index, bond_type
    ) -> HeavyFlowCondition:
        self._check_frames(key, (frame,))
        adapter_topology = self.reader.topology_for(key.domain)
        keep = np.flatnonzero(adapter_topology.represented)
        current = history[-1]
        atom_type = torch.as_tensor(adapter_topology.atomic_number[keep], dtype=torch.int64).unsqueeze(0)
        atom_name = torch.as_tensor(adapter_topology.atom_name_ids[keep], dtype=torch.int64).unsqueeze(0)
        atom_to_residue = torch.as_tensor(adapter_topology.atom_to_residue[keep], dtype=torch.int64).unsqueeze(0)
        residue_mask = torch.as_tensor(adapter_topology.frame_atoms_complete, dtype=torch.bool).unsqueeze(0)
        atom_mask = torch.ones_like(atom_type, dtype=torch.bool)
        chain_index = torch.as_tensor(adapter_topology.chain_index, dtype=torch.int64)
        complete = torch.as_tensor(adapter_topology.frame_atoms_complete, dtype=torch.bool)
        terminal = torch.zeros_like(chain_index, dtype=torch.bool)
        for residue_index in range(chain_index.numel()):
            if not bool(complete[residue_index]):
                continue
            before = (
                residue_index == 0
                or not bool(complete[residue_index - 1])
                or chain_index[residue_index] != chain_index[residue_index - 1]
            )
            after = (
                residue_index == chain_index.numel() - 1
                or not bool(complete[residue_index + 1])
                or chain_index[residue_index] != chain_index[residue_index + 1]
            )
            terminal[residue_index] = before or after
        chain_break = (
            (chain_index[1:] != chain_index[:-1]) | (~complete[1:]) | (~complete[:-1])
        )
        return HeavyFlowCondition(
            sequence_tokens=torch.as_tensor(adapter_topology.residue_type, dtype=torch.int64).unsqueeze(0),
            residue_mask=residue_mask,
            atom_type=atom_type,
            atom_name=atom_name,
            atom_to_residue=atom_to_residue,
            atom_mask=atom_mask,
            x_history=history.unsqueeze(0),
            bond_index=bond_index.unsqueeze(0),
            bond_type=bond_type.unsqueeze(0),
            temperature=torch.tensor([float(key.temperature)], dtype=current.dtype),
            lag=torch.tensor([float(self.future_lag_frames)], dtype=current.dtype),
            is_backbone=torch.as_tensor(adapter_topology.is_backbone[keep], dtype=torch.bool).unsqueeze(0),
            is_sidechain=torch.as_tensor(
                (~adapter_topology.is_backbone[keep] & ~adapter_topology.is_cap[keep]
                 & (adapter_topology.atomic_number[keep] != 1)), dtype=torch.bool
            ).unsqueeze(0),
            terminal_residue=terminal.unsqueeze(0),
            chain_break=chain_break.unsqueeze(0),
        )

    def __getitem__(self, index: int) -> CoordinateFlowSample:
        key = self.keys[index]
        self._check_frames(key, (key.frame,))
        adapter_topology = self.reader.topology_for(key.domain)
        keep = np.flatnonzero(adapter_topology.represented)
        history_frames = self.history_config.frames(key.frame)
        history_positions = []
        for frame in history_frames:
            self._check_frames(key, (frame,))
            coords = self.reader.load_coordinate_array(key.domain, key.temperature, key.replica, frame)
            history_positions.append(torch.as_tensor(coords[keep], dtype=self.reader.config.dtype))
        history = torch.stack(history_positions)

        domain_topology = load_domain_topology(
            self.reader.config.data_dir,
            key.domain,
            represented_scope=self.reader.config.represented_scope,
            want_dssp=False,
            want_rmsf=False,
        )
        domain_topology.verify_against(
            torch.as_tensor(adapter_topology.atomic_number[keep], dtype=torch.int64),
            torch.as_tensor(adapter_topology.atom_name_ids[keep], dtype=torch.int64),
        )
        bond_index, bond_type = bonds_from_topology(
            domain_topology, domain_topology.raw_to_batch
        )
        condition = self._condition_for_frame(key, key.frame, history, bond_index, bond_type)
        future_frame = key.frame + self.future_lag_frames
        self._check_frames(key, (future_frame,))
        future_coords = self.reader.load_coordinate_array(
            key.domain, key.temperature, key.replica, future_frame
        )
        future = torch.as_tensor(future_coords[keep], dtype=self.reader.config.dtype).unsqueeze(0)
        sample = CoordinateFlowSample(
            condition=condition,
            targets=CoordinateFlowTargets(
                x_future=future,
                future_mask=condition.atom_mask.clone(),
            ),
        )
        sample.validate()
        return sample


def _digest_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_training_pairs(
    reader: MdCathDataset,
    config: Mapping[str, Any],
    *,
    history_config: HistoryConfig,
    corpus_plan: Optional[Mapping[str, Any]] = None,
    corpus_chunk_index: Optional[int] = None,
) -> tuple[CoordinateOnlyTemporalPairDataset, PhysicsSplitManifest, dict[str, Any]]:
    data = config["data"]
    if (corpus_plan is None) != (corpus_chunk_index is None):
        raise ValueError("corpus plan and chunk index must be provided together")
    if corpus_plan is None:
        manifest = build_physics_splits(
            reader,
            same_domain_fraction=float(data.get("same_domain_validation_fraction", 0.2)),
            unseen_domain_fraction=float(data.get("unseen_domain_validation_fraction", 0.2)),
            temporal_block_size=int(data["temporal_block_size"]),
            seed=int(data.get("split_seed", 0)),
        )
        chunk_domains = None
    else:
        entries = chunk_entries(corpus_plan, int(corpus_chunk_index))
        if not entries:
            raise ValueError(f"corpus chunk {corpus_chunk_index} is outside the pinned plan")
        chunk_domains = {str(entry["domain"]) for entry in entries}
        indexed_domains = {PhysicsFrameKey.from_value(value).domain for value in reader.index}
        if indexed_domains != chunk_domains:
            raise ValueError(
                "corpus chunk domain set differs from the pinned plan "
                f"(missing={sorted(chunk_domains - indexed_domains)[:5]}, "
                f"extra={sorted(indexed_domains - chunk_domains)[:5]})"
            )
        manifest = fixed_frame_split(
            reader.index, corpus_plan, seed=int(data.get("split_seed", 0))
        )
        manifest.temporal_block_size = int(data["temporal_block_size"])

    history = history_config
    lag = int(data["future_lag_frames"])
    block_size = int(manifest.temporal_block_size)
    eligible: list[PhysicsFrameKey] = []
    excluded_cross_block = 0
    for key in manifest.train:
        all_frames = (*history.frames(key.frame), key.frame, key.frame + lag)
        if len({frame // block_size for frame in all_frames}) != 1:
            excluded_cross_block += 1
            continue
        eligible.append(key)
    dataset = CoordinateOnlyTemporalPairDataset(
        reader,
        eligible,
        history_config=history,
        future_lag_frames=lag,
    )
    if not dataset:
        raise ValueError("coordinate-only split contains no leakage-safe source/future pairs")
    keys = [key.as_dict() for key in dataset.keys]
    summary: dict[str, Any] = {
        "index_count": len(reader.index),
        "manifest_train_count": len(manifest.train),
        "eligible_pair_count": len(dataset),
        "excluded_temporal_block_boundary": excluded_cross_block,
        "excluded_coordinate_or_future": len(dataset.excluded_keys),
        "future_lag_frames": lag,
        "history": history.as_dict(),
        "pair_key_sha256": _digest_json(keys),
        "coordinate_only_reader": True,
        "source_force_labels_used": False,
    }
    if corpus_plan is not None:
        summary.update({
            "corpus_plan_digest": str(corpus_plan["digest"]),
            "corpus_chunk_index": int(corpus_chunk_index),
            "corpus_chunk_domain_count": len(chunk_domains or ()),
            "corpus_chunk_domains_sha256": _digest_json(sorted(chunk_domains or ())),
            "fixed_split_type": "corpus_plan_domains",
        })
    manifest.metadata = dict(manifest.metadata) | {"seqgeo_flow_only": summary}
    return dataset, manifest, summary


def sample_indices_within_residue_limit(
    dataset: CoordinateOnlyTemporalPairDataset,
    max_sample_residues: Optional[int],
) -> tuple[list[int], Optional[dict[str, int]]]:
    indices = list(range(len(dataset)))
    if max_sample_residues is None:
        return indices, None
    if max_sample_residues < 1:
        raise ValueError("max_sample_residues must be positive")
    residue_count: dict[str, int] = {}
    for domain in sorted({key.domain for key in dataset.keys}):
        with dataset.reader._h5py.File(dataset.reader._files[domain], "r") as shard:
            residue_count[domain] = int(shard[domain].attrs["numResidues"])
    selected = [i for i, key in enumerate(dataset.keys) if residue_count[key.domain] <= max_sample_residues]
    if not selected:
        raise ValueError(f"no coordinate pairs remain at max_sample_residues={max_sample_residues}")
    included = {dataset.keys[i].domain for i in selected}
    skipped = set(residue_count) - included
    return selected, {
        "max_sample_residues": int(max_sample_residues),
        "eligible_pair_count": len(selected),
        "skipped_pair_count": len(indices) - len(selected),
        "eligible_domain_count": len(included),
        "skipped_domain_count": len(skipped),
        "largest_included_domain_residues": max(residue_count[d] for d in included),
        "largest_skipped_domain_residues": max((residue_count[d] for d in skipped), default=0),
    }


def train_flow_steps(
    model: SeqGeoFlowOnlyModel,
    dataset: CoordinateOnlyTemporalPairDataset,
    optimizer: torch.optim.Optimizer,
    *,
    steps: int,
    batch_size: int,
    microbatch_size: int,
    sample_indices: list[int],
    geometry_config: GeometryLossConfig,
    geometry_scale: float,
    gradient_clip_norm: float,
    sigma_scale: float,
    remove_center_of_mass_noise: bool,
    flow_generator: torch.Generator,
    step_offset: int = 0,
    sample_step_offset: int = 0,
    progress_callback=None,
) -> list[dict[str, float]]:
    if not sample_indices:
        raise ValueError("training requires at least one coordinate pair")
    if steps < 1 or batch_size < 1 or microbatch_size < 1:
        raise ValueError("steps, batch_size, and microbatch_size must be positive")
    device = next(model.parameters()).device
    model.train()
    history: list[dict[str, float]] = []
    for local_step in range(steps):
        selected = [
            sample_indices[((sample_step_offset + local_step) * batch_size + offset) % len(sample_indices)]
            for offset in range(batch_size)
        ]
        optimizer.zero_grad(set_to_none=True)
        flow_total = 0.0
        geometry_total = 0.0
        for begin in range(0, len(selected), microbatch_size):
            indices = selected[begin:begin + microbatch_size]
            sample = collate_coordinate_flow([dataset[index] for index in indices]).to(device)
            condition = sample.condition
            target = sample.targets
            path = build_flow_path(
                condition.current_positions,
                target.x_future,
                atom_mask=condition.atom_mask,
                future_mask=target.future_mask,
                lag=condition.lag,
                sigma_scale=sigma_scale,
                remove_center_of_mass_noise=remove_center_of_mass_noise,
                generator=flow_generator,
            )
            encoded = model.encode_condition(condition)
            velocity = model.velocity(encoded, path.x_s, path.flow_time, recompute_spatial=True)
            flow_loss = rectified_flow_loss(velocity, path.target_velocity, path.mask)
            if geometry_scale > 0:
                endpoint = endpoint_from_velocity(path.x_s, path.flow_time, velocity)
                endpoint = torch.where(path.mask[..., None], endpoint, condition.current_positions)
                geometry = compute_geometry_regularization(
                    endpoint, path.x1, encoded.atom_topology, config=geometry_config
                )
                objective = combined_flow_loss(flow_loss, geometry, geometry_scale=geometry_scale)
                geometry_value = float(geometry.total.detach())
            else:
                objective = flow_loss
                geometry_value = 0.0
            weight = len(indices) / len(selected)
            (objective * weight).backward()
            flow_total += float(flow_loss.detach()) * weight
            geometry_total += geometry_value * weight

        parameters = model.trainable_parameters
        if not parameters or any(
            parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
            for parameter in parameters
        ):
            raise FloatingPointError("flow-only optimizer has no parameters or a non-finite gradient")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            parameters, gradient_clip_norm, error_if_nonfinite=True
        )
        optimizer.step()
        metrics = {
            "step": float(step_offset + local_step + 1),
            "loss": flow_total + geometry_scale * geometry_total,
            "flow_loss": flow_total,
            "geometry_loss": geometry_total,
            "geometry_scale": float(geometry_scale),
            "grad_norm_preclip": float(grad_norm),
        }
        history.append(metrics)
        if progress_callback is not None:
            progress_callback(metrics, sample_step_offset + local_step + 1)
    return history


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _assert_force_free_state(state: Mapping[str, Any]) -> None:
    forbidden = (
        "predictor.", "force_head.", "force_adapter.", "force_gate.",
        "physics_tensor_product.", "physics_gate.",
    )
    found = [str(key) for key in state if str(key).startswith(forbidden)]
    if found:
        raise ValueError(f"force or physics model weights found in flow-only checkpoint: {found[:5]}")


def _rotation_payload(
    plan: Mapping[str, Any],
    chunk_index: int,
    step_in_chunk: int,
    steps_per_chunk: int,
    *,
    cycle: int,
    stop_after_chunk: int,
) -> dict[str, Any]:
    total = math.ceil(len(plan["shards"]) / int(plan["chunk_size"]))
    if not 0 <= chunk_index < total or not 0 <= step_in_chunk <= steps_per_chunk:
        raise ValueError("invalid corpus rotation checkpoint position")
    complete = step_in_chunk == steps_per_chunk
    cycle_complete = complete and chunk_index == stop_after_chunk
    return {
        "corpus_plan_digest": str(plan["digest"]),
        "corpus_chunk_index": int(chunk_index),
        "cycle": int(cycle),
        "total_chunks": total,
        "steps_per_chunk": int(steps_per_chunk),
        "step_in_chunk": int(step_in_chunk),
        "chunk_complete": complete,
        "stop_after_chunk": int(stop_after_chunk),
        "cycle_complete": cycle_complete,
        "next_chunk": int(0 if cycle_complete else chunk_index + 1 if complete else chunk_index),
        "next_cycle": int(cycle + 1 if cycle_complete else cycle),
    }


def save_checkpoint(
    path: Path,
    model: SeqGeoFlowOnlyModel,
    optimizer: torch.optim.Optimizer,
    *,
    trainer_config: Mapping[str, Any],
    model_config: Mapping[str, Any],
    step: int,
    flow_generator: torch.Generator,
    data_provenance: Mapping[str, Any],
    split_manifest: PhysicsSplitManifest,
    corpus_rotation: Optional[Mapping[str, Any]],
    metrics: Optional[Mapping[str, Any]],
) -> None:
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    _assert_force_free_state(state)
    payload = {
        "stage": "stage4_seqgeo_flow_only",
        "force_free_model": True,
        "objective": "rectified_flow_mse_with_optional_geometry_regularization",
        "model_state": state,
        "model_config": dict(model_config),
        "trainer_config": dict(trainer_config),
        "optimizer_state": optimizer.state_dict(),
        "step": int(step),
        "rng_state": _rng_state(flow_generator),
        "data_provenance": dict(data_provenance),
        "split_manifest": split_manifest.to_dict(),
        "corpus_rotation": dict(corpus_rotation) if corpus_rotation is not None else None,
        "sequence_encoder_provenance": dict(model.context_encoder.geometry_encoder.sequence_encoder.provenance),
        "metrics": dict(metrics or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _resume_position(
    payload: Mapping[str, Any],
    *,
    plan: Optional[Mapping[str, Any]],
    requested_chunk: Optional[int],
    requested_cycle: int,
    steps_per_chunk: int,
    pair_summary: Mapping[str, Any],
    split_manifest: PhysicsSplitManifest,
) -> int:
    saved = payload.get("corpus_rotation")
    if plan is None:
        if saved is not None:
            raise ValueError("corpus-rotation checkpoint requires --corpus-manifest and --corpus-chunk-index")
        if payload.get("data_provenance", {}).get("pair_key_sha256") != pair_summary["pair_key_sha256"]:
            raise ValueError("resume coordinate-pair index differs from checkpoint")
        if payload.get("split_manifest") != split_manifest.to_dict():
            raise ValueError("resume split differs from checkpoint")
        return 0
    if not isinstance(saved, Mapping):
        raise ValueError("corpus rotation requires a checkpoint with corpus_rotation metadata")
    if saved.get("corpus_plan_digest") != plan["digest"]:
        raise ValueError("checkpoint belongs to a different corpus plan")
    previous_index = int(saved.get("corpus_chunk_index", -1))
    previous_cycle = int(saved.get("cycle", -1))
    if previous_cycle == requested_cycle and previous_index == requested_chunk and not saved.get("chunk_complete", False):
        if payload.get("data_provenance", {}).get("pair_key_sha256") != pair_summary["pair_key_sha256"]:
            raise ValueError("mid-chunk resume coordinate-pair index differs from checkpoint")
        if payload.get("split_manifest") != split_manifest.to_dict():
            raise ValueError("mid-chunk resume split differs from checkpoint")
        offset = int(saved.get("step_in_chunk", 0))
        if int(saved.get("steps_per_chunk", -1)) != steps_per_chunk or offset >= steps_per_chunk:
            raise ValueError("checkpoint chunk step range disagrees with this run")
        return offset
    if (
        previous_cycle == requested_cycle
        and previous_index + 1 == requested_chunk
        and saved.get("chunk_complete") is True
        and int(saved.get("next_chunk", -1)) == requested_chunk
    ):
        return 0
    if (
        previous_cycle + 1 == requested_cycle
        and requested_chunk == 0
        and saved.get("cycle_complete") is True
        and int(saved.get("next_cycle", -1)) == requested_cycle
    ):
        return 0
    raise ValueError("checkpoint corpus position does not hand off to the requested chunk")


def _reader(config: Mapping[str, Any], *, data_dir: Optional[str], frames: Optional[int],
            max_domains: Optional[int], coord_quarantine_path: Optional[str]) -> MdCathDataset:
    data = config["data"]
    return MdCathDataset(MdCathConfig(
        data_dir=data_dir or data.get("data_dir", "data"),
        represented_scope="heavy_atom",
        frames_per_trajectory=frames or int(data["frames_per_trajectory"]),
        max_domains=max_domains if max_domains is not None else data.get("max_domains"),
        max_residues=data.get("max_residues"),
        temperatures=tuple(data["temperatures"]) if data.get("temperatures") is not None else None,
        replicas=tuple(data["replicas"]) if data.get("replicas") is not None else None,
        quarantine_path=None,
        coord_quarantine_path=coord_quarantine_path or data.get("coord_quarantine_path"),
        load_plm=False,
        allow_fake_plm=False,
        check_pbc=True,
    ))


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(value), sort_keys=True) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/heavy_flow/stage4_seqgeo_flow_only.yaml")
    parser.add_argument("--seqgeo-config", default="configs/heavy_flow/stage3.yaml",
                        help="template; only sequence, geometry, graph, context, and history are read")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--frames-per-trajectory", type=int, default=None)
    parser.add_argument("--max-domains", type=int, default=None)
    parser.add_argument("--coord-quarantine-path", default=None)
    parser.add_argument("--corpus-manifest", default=None)
    parser.add_argument("--corpus-chunk-index", type=int, default=None)
    parser.add_argument("--corpus-cycle", type=int, default=0)
    parser.add_argument("--corpus-stop-after-chunk", type=int, default=5)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--microbatch-size", type=int, default=None)
    parser.add_argument("--max-sample-residues", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = validate_config(load_yaml(args.config))
    encoder_template = load_yaml(args.seqgeo_config)
    steps = int(args.steps if args.steps is not None else config["training"]["steps"])
    batch_size = int(args.batch_size if args.batch_size is not None else config["training"]["batch_size"])
    microbatch_size = int(args.microbatch_size if args.microbatch_size is not None else config["training"]["microbatch_size"])
    if min(steps, batch_size, microbatch_size) < 1:
        raise ValueError("steps, batch size, and microbatch size must be positive")
    if microbatch_size > batch_size:
        microbatch_size = batch_size
    if (args.corpus_manifest is None) != (args.corpus_chunk_index is None):
        raise ValueError("--corpus-manifest and --corpus-chunk-index must be provided together")
    corpus_plan = load_plan(args.corpus_manifest) if args.corpus_manifest else None
    if corpus_plan is not None and not chunk_entries(corpus_plan, args.corpus_chunk_index):
        raise ValueError("--corpus-chunk-index is outside the pinned corpus plan")

    output_dir = Path(args.output_dir or config["output"]["directory"])
    checkpoint_path = output_dir / config["output"]["checkpoint_name"]
    metrics_path = output_dir / config["output"]["metrics_name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_checkpoint is None and (checkpoint_path.exists() or metrics_path.exists()):
        raise FileExistsError(f"output already exists; choose a new output-dir or resume: {output_dir}")
    if args.corpus_cycle < 0 or args.corpus_stop_after_chunk < -1:
        raise ValueError("corpus cycle must be nonnegative and stop-after-chunk must be >= -1")

    seed = int(config["training"]["seed"])
    _seed_everything(seed)
    model, model_config = build_model(config, encoder_template, device=args.device)
    training = config["training"]
    context_parameters = [parameter for parameter in model.context_encoder.parameters() if parameter.requires_grad]
    decoder_parameters = [parameter for parameter in model.decoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": context_parameters, "lr": float(training["context_lr"]), "group_name": "seqgeo"},
            {"params": decoder_parameters, "lr": float(training["decoder_lr"]), "group_name": "decoder"},
        ],
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    included_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if {id(parameter) for parameter in included_parameters} != {id(parameter) for parameter in model.trainable_parameters}:
        raise RuntimeError("optimizer must contain every and only trainable sequence/geometry and decoder parameter")

    history = HistoryConfig.from_config(model_config["context_encoder"])
    reader = _reader(
        config, data_dir=args.data_dir,
        frames=args.frames_per_trajectory,
        max_domains=args.max_domains,
        coord_quarantine_path=args.coord_quarantine_path,
    )
    flow_generator = torch.Generator(device=args.device)
    flow_generator.manual_seed(seed)
    start_step = 0
    step_in_chunk_start = 0
    previous: Optional[Mapping[str, Any]] = None
    try:
        dataset, split_manifest, pair_summary = build_training_pairs(
            reader,
            config,
            history_config=history,
            corpus_plan=corpus_plan,
            corpus_chunk_index=args.corpus_chunk_index,
        )
        sample_indices, batch_filter_summary = sample_indices_within_residue_limit(
            dataset, args.max_sample_residues
        )
        data_provenance = dict(pair_summary)
        if batch_filter_summary is not None:
            data_provenance["batch_sample_filter"] = batch_filter_summary

        if args.resume_checkpoint is not None:
            checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
            if not isinstance(checkpoint, Mapping) or checkpoint.get("stage") != "stage4_seqgeo_flow_only":
                raise ValueError("resume checkpoint is not a force-free seqgeo flow checkpoint")
            if checkpoint.get("force_free_model") is not True:
                raise ValueError("resume checkpoint is not marked force_free_model")
            if checkpoint.get("model_config") != model_config:
                raise ValueError("resume model architecture differs from the checkpoint")
            if checkpoint.get("trainer_config") != config:
                raise ValueError("resume trainer config differs from the checkpoint")
            _assert_force_free_state(checkpoint.get("model_state", {}))
            model.load_state_dict(checkpoint["model_state"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            previous = checkpoint
            start_step = int(checkpoint.get("step", 0))
            step_in_chunk_start = _resume_position(
                checkpoint,
                plan=corpus_plan,
                requested_chunk=args.corpus_chunk_index,
                requested_cycle=args.corpus_cycle,
                steps_per_chunk=steps,
                pair_summary=pair_summary,
                split_manifest=split_manifest,
            )
            _restore_rng_state(checkpoint["rng_state"], flow_generator)
            if checkpoint_path.resolve() != Path(args.resume_checkpoint).resolve():
                raise ValueError("resume checkpoint must be the checkpoint in this output directory")
        elif checkpoint_path.exists() or metrics_path.exists():
            raise FileExistsError(f"refusing to overwrite existing output without resume: {output_dir}")

        if corpus_plan is None:
            steps_to_run = steps
        else:
            steps_to_run = steps - step_in_chunk_start
            if steps_to_run < 1:
                raise ValueError("checkpoint already completed the requested corpus chunk")
        if previous is not None and not metrics_path.exists():
            _append_jsonl(metrics_path, {"event": "resume", "step": start_step, "checkpoint": args.resume_checkpoint})
        split_manifest.save(output_dir / "split_manifest.json")

        def current_rotation(completed_in_chunk: int) -> Optional[dict[str, Any]]:
            if corpus_plan is None:
                return None
            return _rotation_payload(
                corpus_plan,
                int(args.corpus_chunk_index),
                completed_in_chunk,
                steps,
                cycle=args.corpus_cycle,
                stop_after_chunk=args.corpus_stop_after_chunk,
            )

        def report(metrics: dict[str, float], completed_in_chunk: int) -> None:
            global_step = int(metrics["step"])
            if global_step % int(training["log_every"]) == 0:
                _append_jsonl(metrics_path, metrics)
                print(json.dumps(metrics, sort_keys=True), flush=True)
            if completed_in_chunk % int(training["save_every"]) == 0:
                save_checkpoint(
                    checkpoint_path, model, optimizer,
                    trainer_config=config,
                    model_config=model_config,
                    step=global_step,
                    flow_generator=flow_generator,
                    data_provenance=data_provenance,
                    split_manifest=split_manifest,
                    corpus_rotation=current_rotation(completed_in_chunk),
                    metrics=metrics,
                )

        logs = train_flow_steps(
            model,
            dataset,
            optimizer,
            steps=steps_to_run,
            batch_size=batch_size,
            microbatch_size=microbatch_size,
            sample_indices=sample_indices,
            geometry_config=GeometryLossConfig(**_kwargs(config["flow"].get("geometry", {}), GeometryLossConfig)),
            geometry_scale=float(config["flow"].get("geometry_scale", 0.0)),
            gradient_clip_norm=float(training["gradient_clip_norm"]),
            sigma_scale=float(config["flow"].get("sigma_scale", 0.1)),
            remove_center_of_mass_noise=bool(config["flow"].get("remove_center_of_mass_noise", True)),
            flow_generator=flow_generator,
            step_offset=start_step,
            sample_step_offset=step_in_chunk_start,
            progress_callback=report,
        )
        final_step = start_step + len(logs)
        final_metrics = logs[-1]
        completed_in_chunk = step_in_chunk_start + len(logs)
        save_checkpoint(
            checkpoint_path, model, optimizer,
            trainer_config=config,
            model_config=model_config,
            step=final_step,
            flow_generator=flow_generator,
            data_provenance=data_provenance,
            split_manifest=split_manifest,
            corpus_rotation=current_rotation(completed_in_chunk),
            metrics=final_metrics,
        )
        if final_step % int(training["log_every"]) != 0:
            _append_jsonl(metrics_path, final_metrics)
            print(json.dumps(final_metrics, sort_keys=True), flush=True)
        result = {
            "stage": "stage4_seqgeo_flow_only",
            "checkpoint": str(checkpoint_path),
            "metrics": str(metrics_path),
            "steps_this_run": len(logs),
            "global_step": final_step,
            "samples": len(dataset),
            "flow_loss_first": logs[0]["flow_loss"],
            "flow_loss_last": logs[-1]["flow_loss"],
            "force_labels_used": False,
            "force_modules_present": False,
            "batch_size": batch_size,
            "microbatch_size": microbatch_size,
            "corpus_chunk_index": args.corpus_chunk_index,
        }
        if args.device.startswith("cuda"):
            gib = float(1024 ** 3)
            result["peak_vram_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / gib
            result["peak_vram_reserved_gib"] = torch.cuda.max_memory_reserved(args.device) / gib
        print(json.dumps(result, indent=2), flush=True)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
