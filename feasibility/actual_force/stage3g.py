"""Stage 3G: geometry-derived atom and pair latents.

This module is a narrow adapter over HeavyFlow's existing
``PhysicsPredictor``.  It deliberately retains the original ordering:
the pair interaction latent is formed from ``C_atom`` and is then supplied to
every equivariant message block; the atom latent is projected after those
blocks.  No current force, future target, or future-geometry graph is an
input to this API.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from e3nn import o3
from torch import Tensor, nn

from force_md.heavy_flow.atom_graph import COVALENT_EDGE
from force_md.heavy_flow.force_head import ForceDistribution, ForceHead
from force_md.heavy_flow.physics_predictor import PhysicsPredictor
from force_md.heavy_flow.physics_types import PhysicsState

from .upstream import (
    FrozenGeometryAdapter,
    GeometryCondition,
    load_trained_stage3_model,
)
from .contracts import AtomPacking


ATOM_LATENT_IRREPS = o3.Irreps("64x0e + 8x1o + 4x1e")
PAIR_LATENT_IRREPS = o3.Irreps("32x0e")
ATOM_LAYOUT = "packed [M, 64 scalar | 8 polar-vector x 3 | 4 axial-vector x 3]"
PAIR_EDGE_ID_FIELDS = ("batch", "src_atom", "dst_atom", "edge_kind", "bond_type")


@dataclass(frozen=True)
class SourceGraphProvenance:
    """Gauge and stable-key convention of the current ``X_t`` graph."""

    coordinate_frame: str
    directed: bool
    edge_id_fields: tuple[str, ...]
    coordinate_unit: str
    centered_per_frame: bool
    rotation_applied: bool


@dataclass(frozen=True)
class GeometryLatents:
    """Typed Stage 3G output, containing no predicted-force fields.

    ``atom_latent`` is packed in the deterministic row order described by
    ``atom_batch`` and ``atom_local``.  The separate component tensors retain
    the exact layout expected by the reused legacy ``ForceHead``; they are not
    an additional learned projection.
    """

    atom_latent: Tensor
    atom_irreps: o3.Irreps
    pair_latent: Tensor
    pair_edge_index: Tensor
    pair_irreps: o3.Irreps
    pair_mask: Tensor
    pair_edge_kind: Tensor
    pair_bond_type: Tensor
    atom_ids: tuple[tuple[Any, ...], ...]
    sample_ids: tuple[dict[str, Any], ...]
    source_graph: Any
    graph_provenance: SourceGraphProvenance
    atom_batch: Tensor
    atom_local: Tensor
    atom_mask: Tensor
    atom_packing: AtomPacking
    atom_scalar: Tensor
    atom_vector: Tensor
    atom_axial: Tensor
    _physics_state: PhysicsState

    def validate(self) -> None:
        state = self._physics_state
        state.validate()
        if self.atom_irreps.dim != self.atom_latent.shape[-1] or self.atom_latent.ndim != 2:
            raise ValueError("atom_latent must be packed [M, atom_irreps.dim]")
        if self.atom_irreps != ATOM_LATENT_IRREPS:
            raise ValueError(f"unexpected Stage 3G atom irreps: {self.atom_irreps}")
        if self.pair_irreps != PAIR_LATENT_IRREPS:
            raise ValueError(f"unexpected Stage 3G pair irreps: {self.pair_irreps}")
        if self.pair_latent.ndim != 2 or self.pair_latent.shape[-1] != self.pair_irreps.dim:
            raise ValueError("pair_latent must be [E, pair_irreps.dim]")
        if self.pair_edge_index.shape != (self.pair_latent.shape[0], 3):
            raise ValueError("pair_edge_index must be [E, (batch,src_atom,dst_atom)]")
        for value, name in ((self.pair_mask, "pair_mask"), (self.pair_edge_kind, "pair_edge_kind"),
                            (self.pair_bond_type, "pair_bond_type")):
            if value.shape != (self.pair_latent.shape[0],):
                raise ValueError(f"{name} must align with pair_latent")
        if self.pair_mask.dtype != torch.bool:
            raise ValueError("pair_mask must be boolean")
        if not torch.equal(self.pair_latent, state.edge_scalar):
            raise ValueError("pair_latent must be the unmodified predictor pair tensor")
        expected_atom = torch.cat((
            self.atom_scalar,
            self.atom_vector.reshape(self.atom_vector.shape[0], -1),
            self.atom_axial.reshape(self.atom_axial.shape[0], -1),
        ), dim=-1)
        if not torch.equal(self.atom_latent, expected_atom):
            raise ValueError("atom_latent layout must preserve the predictor projections exactly")
        if not torch.equal(self.atom_batch, state.atom_batch) or not torch.equal(self.atom_local, state.atom_local):
            raise ValueError("atom mapping must preserve the source graph packing")
        self.atom_packing.validate(self.atom_mask)
        if not (torch.equal(self.atom_packing.batch, self.atom_batch)
                and torch.equal(self.atom_packing.local_atom, self.atom_local)):
            raise ValueError("atom latents must retain the shared force/graph packing index")
        if len(self.atom_ids) != len(self.sample_ids) or len(self.atom_ids) != self.atom_mask.shape[0]:
            raise ValueError("atom/sample identities must have one entry per batch item")
        for row, identities in enumerate(self.atom_ids):
            if len(identities) != int(self.atom_mask[row].sum()):
                raise ValueError("atom identities must cover active atom rows")
        if self.pair_edge_index.numel():
            if (self.pair_edge_index[:, 0] < 0).any():
                raise ValueError("pair batch IDs must be non-negative")
            if not torch.equal(self.pair_edge_index[:, 0], self.atom_batch[state.edge_index[0]]):
                raise ValueError("pair stable keys must use source edge rows")
            if not torch.equal(self.pair_edge_index[:, 1], self.atom_local[state.edge_index[0]]):
                raise ValueError("pair source local IDs disagree")
            if not torch.equal(self.pair_edge_index[:, 2], self.atom_local[state.edge_index[1]]):
                raise ValueError("pair destination local IDs disagree")

    @property
    def pair_is_bond(self) -> Tensor:
        return self.pair_edge_kind == COVALENT_EDGE

    def as_physics_state(self) -> PhysicsState:
        """Compatibility bridge used only by :class:`LegacyForceReadout`."""
        self.validate()
        return self._physics_state


@dataclass(frozen=True)
class PairLookupResult:
    latent: Tensor
    available: Tensor


class PairLatentLookup:
    """Sparse directed current-graph pair lookup for a future Stage 4 graph.

    HeavyFlow can legitimately have a covalent and a spatial edge for the same
    directed atom pair.  Therefore the stable endpoint triple is exposed in
    ``GeometryLatents.pair_edge_index``, while the lookup key additionally
    includes edge kind and bond type.  This avoids silently choosing one row.
    No dense ``N²`` representation is made.
    """

    def __init__(self, latents: GeometryLatents):
        latents.validate()
        self.latents = latents
        self._rows: dict[tuple[int, int, int, int, int], int] = {}
        for row in range(latents.pair_latent.shape[0]):
            if not bool(latents.pair_mask[row]):
                continue
            key = self._key_at(row)
            if key in self._rows:
                raise ValueError(f"duplicate current graph edge identity: {key}")
            self._rows[key] = row

    def _key_at(self, row: int) -> tuple[int, int, int, int, int]:
        endpoint = self.latents.pair_edge_index[row].detach().cpu().tolist()
        return (*map(int, endpoint), int(self.latents.pair_edge_kind[row]), int(self.latents.pair_bond_type[row]))

    def lookup(
        self,
        pair_edge_index: Tensor,
        pair_edge_kind: Tensor,
        pair_bond_type: Tensor,
    ) -> PairLookupResult:
        """Return source latent or zero plus availability for each query edge.

        Bond queries must have their exact current-graph directed bond row; a
        missing bond is a topology error, whereas a new nonbonded Stage-4 edge
        intentionally returns zero and ``available=False``.
        """
        if pair_edge_index.ndim != 2 or pair_edge_index.shape[1] != 3:
            raise ValueError("pair_edge_index must be [E,3] batch/src/dst")
        count = pair_edge_index.shape[0]
        if pair_edge_kind.shape != (count,) or pair_bond_type.shape != (count,):
            raise ValueError("query pair metadata must align with pair_edge_index")
        values = self.latents.pair_latent.new_zeros((count, self.latents.pair_latent.shape[-1]))
        available = torch.zeros(count, dtype=torch.bool, device=values.device)
        for row in range(count):
            endpoint = pair_edge_index[row].detach().cpu().tolist()
            key = (*map(int, endpoint), int(pair_edge_kind[row]), int(pair_bond_type[row]))
            source = self._rows.get(key)
            if source is not None:
                values[row] = self.latents.pair_latent[source]
                available[row] = True
            elif int(pair_edge_kind[row]) == COVALENT_EDGE:
                raise ValueError(f"current graph is missing required directed bond edge {key}")
        return PairLookupResult(values, available)


class GeometryPhysicsTrunk(nn.Module):
    """Frozen default wrapper around the existing 3-block equivariant trunk."""

    def __init__(self, predictor: PhysicsPredictor, *, frozen: bool = True):
        super().__init__()
        self.predictor = predictor
        self.frozen = bool(frozen)
        if self.frozen:
            self.freeze()

    def freeze(self) -> None:
        self.predictor.eval()
        for parameter in self.predictor.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):  # type: ignore[override]
        if self.frozen:
            super().train(False)
            self.predictor.eval()
            return self
        return super().train(mode)

    def forward(self, geometry_condition: GeometryCondition) -> GeometryLatents:
        """Produce current-geometry latents without inspecting force targets."""
        packing = geometry_condition.atom_packing
        packing.validate(geometry_condition.atom_mask)
        packed = packing.pack(geometry_condition.atom_state)
        graph = geometry_condition.graph
        if packed.shape[0] != graph.num_nodes:
            raise ValueError("GeometryCondition atom packing disagrees with its current graph")
        context = torch.no_grad() if self.frozen else torch.enable_grad()
        with context:
            state = self.predictor(packed, graph, geometry_condition.source_condition)
        if state.atom_batch is None or state.atom_local is None or state.edge_index is None:
            raise AssertionError("reused PhysicsPredictor must emit packed graph mapping")
        if not (torch.equal(state.atom_batch, packing.batch)
                and torch.equal(state.atom_local, packing.local_atom)):
            raise ValueError("PhysicsPredictor changed the shared current atom packing")
        pair_edge_index = torch.stack((
            state.atom_batch[state.edge_index[0]],
            state.atom_local[state.edge_index[0]],
            state.atom_local[state.edge_index[1]],
        ), dim=-1)
        latents = GeometryLatents(
            atom_latent=torch.cat((state.atom_scalar, state.atom_vector.flatten(1), state.atom_axial.flatten(1)), dim=-1),
            atom_irreps=ATOM_LATENT_IRREPS,
            pair_latent=state.edge_scalar,
            pair_edge_index=pair_edge_index,
            pair_irreps=PAIR_LATENT_IRREPS,
            pair_mask=state.edge_mask if state.edge_mask is not None else torch.ones(state.edge_scalar.shape[0], dtype=torch.bool, device=state.edge_scalar.device),
            pair_edge_kind=state.edge_kind if state.edge_kind is not None else torch.empty(0, dtype=torch.long, device=state.edge_scalar.device),
            pair_bond_type=state.bond_type if state.bond_type is not None else torch.empty(0, dtype=torch.long, device=state.edge_scalar.device),
            atom_ids=geometry_condition.atom_ids,
            sample_ids=geometry_condition.sample_ids,
            source_graph=graph,
            graph_provenance=SourceGraphProvenance(
                coordinate_frame="current_X_t",
                directed=True,
                edge_id_fields=PAIR_EDGE_ID_FIELDS,
                coordinate_unit=geometry_condition.transform_meta.coordinate_unit,
                centered_per_frame=geometry_condition.transform_meta.centered_per_frame,
                rotation_applied=geometry_condition.transform_meta.rotation_applied,
            ),
            atom_batch=state.atom_batch,
            atom_local=state.atom_local,
            atom_mask=state.atom_mask,
            atom_packing=packing,
            atom_scalar=state.atom_scalar,
            atom_vector=state.atom_vector,
            atom_axial=state.atom_axial,
            _physics_state=state,
        )
        latents.validate()
        return latents


class LegacyForceReadout(nn.Module):
    """Opt-in diagnostic compatibility readout; not part of Stage 3G output."""

    def __init__(self, force_head: ForceHead, *, frozen: bool = True):
        super().__init__()
        self.force_head = force_head
        self.frozen = bool(frozen)
        if self.frozen:
            self.freeze()

    def freeze(self) -> None:
        self.force_head.eval()
        for parameter in self.force_head.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):  # type: ignore[override]
        if self.frozen:
            super().train(False)
            self.force_head.eval()
            return self
        return super().train(mode)

    def forward(self, geometry_latents: GeometryLatents) -> ForceDistribution:
        context = torch.no_grad() if self.frozen else torch.enable_grad()
        with context:
            return self.force_head(geometry_latents.as_physics_state())


def load_frozen_geometry_physics_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
) -> tuple[FrozenGeometryAdapter, GeometryPhysicsTrunk, LegacyForceReadout, dict[str, Any]]:
    """Extract all Stage 1--3G weights from one strict source checkpoint."""
    model, payload, metadata = load_trained_stage3_model(path, device=device)
    adapter = FrozenGeometryAdapter(model.context_encoder).to(device)
    trunk = GeometryPhysicsTrunk(model.predictor, frozen=True).to(device)
    readout = LegacyForceReadout(model.force_head, frozen=True).to(device)
    if trunk.predictor.config.physics_blocks != 3:
        raise ValueError("Stage 3G requires the existing three-block PhysicsPredictor")
    actual_atom_irreps = o3.Irreps(
        f"{trunk.predictor.config.scalar_dim}x0e + "
        f"{trunk.predictor.config.vector_channels}x1o + "
        f"{trunk.predictor.config.axial_channels}x1e"
    )
    if actual_atom_irreps != ATOM_LATENT_IRREPS or trunk.predictor.config.pair_dim != PAIR_LATENT_IRREPS.dim:
        raise ValueError(
            "checkpoint Stage 3 latent dimensions do not match the feasibility contract: "
            f"atom={actual_atom_irreps}, pair={trunk.predictor.config.pair_dim}x0e"
        )
    metadata.update({
        "stage": "HF-Geo: geometry-input, common pretrained backbone",
        "source_stage": payload.get("stage"),
        "atom_latent_irreps": str(actual_atom_irreps),
        "atom_latent_dim": actual_atom_irreps.dim,
        "pair_latent_irreps": str(PAIR_LATENT_IRREPS),
        "pair_latent_dim": PAIR_LATENT_IRREPS.dim,
        "pair_directed": True,
        "pair_edge_id_fields": PAIR_EDGE_ID_FIELDS,
        "frozen_parameter_count": sum(parameter.numel() for module in (adapter, trunk, readout) for parameter in module.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for module in (adapter, trunk, readout) for parameter in module.parameters() if parameter.requires_grad),
        "training_ready": False,
    })
    return adapter, trunk, readout, metadata


__all__ = [
    "ATOM_LATENT_IRREPS", "PAIR_LATENT_IRREPS", "PAIR_EDGE_ID_FIELDS",
    "SourceGraphProvenance", "GeometryLatents", "PairLookupResult", "PairLatentLookup",
    "GeometryPhysicsTrunk", "LegacyForceReadout", "load_frozen_geometry_physics_checkpoint",
]
