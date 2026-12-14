"""Frozen Stage 1/2 adapter with a force- and target-free output object."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
from typing import Any, Mapping

import torch
from e3nn import o3
from torch import Tensor, nn

from force_md.heavy_flow import HeavyFlowContextEncoder

from .contracts import ActualForceBatch, AtomPacking, TransformMeta


REQUIRED_GEOMETRY_IRREPS = o3.Irreps("96x0e + 24x1o + 8x1e + 8x2e")
REQUIRED_RESIDUE_CONTEXT_DIM = 384


@dataclass(frozen=True)
class GeometryCondition:
    atom_state: Tensor
    residue_context: Tensor
    local_atom_features: Tensor
    atom_mask: Tensor
    residue_mask: Tensor
    atom_to_residue: Tensor
    graph: Any
    irreps: o3.Irreps
    temperature: Tensor
    lag: Tensor
    atom_ids: tuple[tuple[Any, ...], ...]
    sample_ids: tuple[dict[str, Any], ...]
    transform_meta: TransformMeta
    atom_packing: AtomPacking
    # This is the existing target-free HeavyFlowCondition.  Keeping it allows
    # Stage 3G to reuse the graph/mask validation path without reconstructing
    # a second condition object from padded features.
    source_condition: Any


class FrozenGeometryAdapter(nn.Module):
    """Expose only the pre-Stage-3 geometry/global-context outputs."""

    def __init__(self, backbone: HeavyFlowContextEncoder):
        super().__init__()
        self.backbone = backbone
        self.freeze()

    def freeze(self) -> None:
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):  # type: ignore[override]
        """A parent ``.train()`` must never wake the frozen backbone."""
        super().train(False)
        self.backbone.eval()
        return self

    def forward(self, batch: ActualForceBatch) -> GeometryCondition:
        batch.validate()
        self.freeze()  # preserve frozen ESM-C/backbone after lazy materialization
        with torch.no_grad():
            encoded = self.backbone(batch.geometry_input())
        packing = batch.atom_packing()
        graph_state = encoded.geometry.graph.state
        # Do not rely on boolean indexing being incidentally equivalent.  This
        # assertion joins the dense force contract to the graph's canonical
        # packed node order at the Stage 1 boundary.
        if not (torch.equal(graph_state.packed_index, packing.index)
                and torch.equal(graph_state.batch, packing.batch)
                and torch.equal(graph_state.local_atom, packing.local_atom)):
            raise ValueError("current graph and actual-force tensors disagree on padded-to-packed atom mapping")
        irreps = o3.Irreps(encoded.atom_context.irreps)
        if encoded.padded_atom_features.shape[-1] != irreps.dim:
            raise AssertionError("atom_state width disagrees with irreps.dim")
        if encoded.residue_context.joint_scalar.shape[-1] != self.backbone.context_config.joint_scalar_dim:
            raise AssertionError("residue context width disagrees with the loaded configuration")
        return GeometryCondition(
            atom_state=encoded.padded_atom_features,
            residue_context=encoded.residue_context.joint_scalar,
            local_atom_features=encoded.geometry.padded_features,
            atom_mask=batch.atom_mask,
            residue_mask=batch.sample.condition.residue_mask,
            atom_to_residue=batch.sample.condition.atom_to_residue,
            graph=encoded.geometry.graph,
            irreps=irreps,
            temperature=batch.sample.condition.temperature,
            lag=batch.sample.condition.lag,
            atom_ids=batch.atom_identities,
            sample_ids=batch.sample_ids,
            transform_meta=batch.transform_meta,
            atom_packing=packing,
            source_condition=batch.geometry_input(),
        )


STAGE3_CHECKPOINT_KEY_MIGRATIONS: dict[str, str] = {}
"""Explicit legacy-to-current checkpoint-key migration map.

The current HeavyFlow checkpoint format already uses the current key names.
Keeping the empty map public makes any future migration reviewable instead of
silently falling back to ``strict=False``.
"""


def _migrate_stage3_state_dict(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    migrated: dict[str, Tensor] = {}
    for old_key, value in state.items():
        new_key = STAGE3_CHECKPOINT_KEY_MIGRATIONS.get(old_key, old_key)
        if new_key in migrated:
            raise ValueError(f"checkpoint migration maps multiple values to {new_key!r}")
        migrated[new_key] = value
    return migrated


def _state_sha256(state: Mapping[str, Tensor]) -> str:
    """Stable content hash of loaded weights, including names and dtypes."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_trained_stage3_model(path: str | Path, *, device: str = "cpu") -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """Strictly load one force-optimized Stage-3 checkpoint.

    This internal shared loader is intentionally all-or-nothing: Stage 3G
    reuses the context, predictor, and optional legacy force readout from the
    same source weights.  It never treats missing latent keys as optional.
    """
    from experiments.heavy_flow.train_physics import build_stage3_model

    checkpoint_path = Path(path).resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    training = payload.get("upstream_training", {}) if isinstance(payload, dict) else {}
    if (not isinstance(payload, dict) or payload.get("stage") != "stage3_atom_physics"
            or "model_state" not in payload or "config" not in payload
            or training.get("status") != "force_optimized"
            or int(training.get("optimizer_steps", 0)) <= 0):
        raise ValueError("a compatible trained HeavyFlow checkpoint is required")
    if not isinstance(payload["model_state"], Mapping):
        raise ValueError("checkpoint model_state must be a tensor mapping")
    state = _migrate_stage3_state_dict(payload["model_state"])
    model = build_stage3_model(payload["config"], device=device)
    expected, actual = set(model.state_dict()), set(state)
    missing, unexpected = sorted(expected - actual), sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            "strict Stage-3 checkpoint key mismatch: "
            f"missing={missing}, unexpected={unexpected}, "
            f"migrations={STAGE3_CHECKPOINT_KEY_MIGRATIONS}"
        )
    model.load_state_dict(state, strict=True)
    model.to(device)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "upstream_training": training,
        "force_pretrained_backbone": True,
        "state_sha256": _state_sha256(state),
        "checkpoint_key_migrations": dict(STAGE3_CHECKPOINT_KEY_MIGRATIONS),
        "missing_keys": [],
        "unexpected_keys": [],
        "loaded_parameter_count": sum(value.numel() for value in state.values()),
        "trainable_parameter_count_before_freeze": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    return model, payload, metadata


def load_frozen_geometry_checkpoint(path: str | Path, *, device: str = "cpu") -> tuple[FrozenGeometryAdapter, dict[str, Any]]:
    """Load existing Stage-3 checkpoint weights, but expose only Stage 1/2.

    A force-trained source is labelled as such in metadata; it is *not* claimed
    to be force-supervision-free.  No random checkpoint is accepted.
    """
    model, _payload, metadata = load_trained_stage3_model(path, device=device)
    adapter = FrozenGeometryAdapter(model.context_encoder).to(device)
    if adapter.backbone.output_irreps != REQUIRED_GEOMETRY_IRREPS:
        raise ValueError(
            "checkpoint geometry irreps do not match the actual-force Stage 1 contract: "
            f"expected {REQUIRED_GEOMETRY_IRREPS}, got {adapter.backbone.output_irreps}"
        )
    if adapter.backbone.context_config.joint_scalar_dim != REQUIRED_RESIDUE_CONTEXT_DIM:
        raise ValueError(
            "checkpoint residue context width does not match the actual-force Stage 2 contract: "
            f"expected {REQUIRED_RESIDUE_CONTEXT_DIM}, got "
            f"{adapter.backbone.context_config.joint_scalar_dim}"
        )
    metadata.update({
        "irreps": str(adapter.backbone.output_irreps),
        "atom_dim": adapter.backbone.output_irreps.dim,
        "residue_dim": adapter.backbone.context_config.joint_scalar_dim,
        "esm": adapter.backbone.geometry_encoder.sequence_encoder.provenance,
        "frozen_parameter_count": sum(parameter.numel() for parameter in adapter.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in adapter.parameters() if parameter.requires_grad),
    })
    return adapter, metadata
