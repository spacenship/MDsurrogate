"""Stage 3F: current-force atom/pair conditioning and fusion.

Stage 3F is intentionally a conditional representation, not a force
reconstruction model.  Stage 1/2 and the geometry-only Stage 3G trunk are
frozen; the force branch and the geometry/force fusion are the only trainable
parameters.  The force branch consumes the selected, normalized current force
(``actual``, ``zero`` or a manifest-selected ``shuffled`` donor) and never a
future coordinate or a predicted force distribution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from e3nn import o3
from torch import Tensor, nn

from force_md.heavy_flow.physics_predictor import PhysicsPredictor, PhysicsPredictorConfig
from force_md.heavy_flow.physics_types import PhysicsState
from force_md.heavy_flow.seq_geo_fusion import equivariant_to_invariant, invariant_width

from .contracts import ActualForceBatch, AtomPacking
from .stage3g import ATOM_LATENT_IRREPS, PAIR_EDGE_ID_FIELDS, PAIR_LATENT_IRREPS, GeometryLatents
from .upstream import GeometryCondition

__all__ = [
    "Stage3FConfig", "ForceLatents", "ConditionLatents", "Stage3FForceEncoder",
    "ForceCondition", "ForceFusionAdapter", "ActualForceEncoder", "Stage3FFusion",
    "Stage3FModel", "Stage3F", "force_input_for_mode",
]


def _edge_key(edge_index: Tensor, edge_kind: Tensor, bond_type: Tensor, row: int) -> tuple[int, int, int, int, int]:
    b, src, dst = (int(value) for value in edge_index[row].detach().cpu().tolist())
    return b, src, dst, int(edge_kind[row]), int(bond_type[row])


@dataclass(frozen=True)
class Stage3FConfig:
    """Small Stage 3F configuration with the contract dimensions fixed."""

    physics_blocks: int = 2
    lmax: int = 2
    gate_initial: float = 0.1
    radial_basis: int = 16
    edge_embedding_dim: int = 8
    edge_chunk_size: int = 2048
    activation_checkpoint: bool = True

    def __post_init__(self) -> None:
        if self.physics_blocks < 1 or self.lmax < 0:
            raise ValueError("Stage3F physics_blocks must be positive and lmax non-negative")
        if not 0.0 < self.gate_initial < 1.0:
            raise ValueError("gate_initial must be strictly between zero and one")


@dataclass(frozen=True)
class ForceLatents:
    """Packed Stage 3F output with the same irreps as geometry Stage 3G."""

    atom_latent: Tensor
    pair_latent: Tensor
    pair_edge_index: Tensor
    pair_edge_kind: Tensor
    pair_bond_type: Tensor
    pair_mask: Tensor
    atom_batch: Tensor
    atom_local: Tensor
    atom_mask: Tensor
    atom_packing: AtomPacking
    force_magnitude: Tensor
    force_mode: str
    _physics_state: PhysicsState
    atom_ids: tuple[tuple[Any, ...], ...] = ()
    sample_ids: tuple[dict[str, Any], ...] = ()
    source_graph: Any = None
    graph_provenance: Any = None

    atom_irreps: o3.Irreps = ATOM_LATENT_IRREPS
    pair_irreps: o3.Irreps = PAIR_LATENT_IRREPS

    # Contract-name aliases used by downstream Stage-4 adapters.
    @property
    def force_atom_latent(self) -> Tensor:
        return self.atom_latent

    @property
    def force_pair_latent(self) -> Tensor:
        return self.pair_latent

    @property
    def available_mask(self) -> Tensor:
        return self.pair_mask

    def validate(self) -> None:
        state = self._physics_state
        state.validate()
        if self.atom_latent.ndim != 2 or self.atom_latent.shape[-1] != ATOM_LATENT_IRREPS.dim:
            raise ValueError("Stage3F atom_latent must be packed [M,100]")
        if self.pair_latent.ndim != 2 or self.pair_latent.shape[-1] != PAIR_LATENT_IRREPS.dim:
            raise ValueError("Stage3F pair_latent must be [E,32]")
        if self.pair_edge_index.shape != (self.pair_latent.shape[0], 3):
            raise ValueError("pair_edge_index must be [E,3] stable batch/src/dst IDs")
        if any(value.shape != (self.pair_latent.shape[0],) for value in
               (self.pair_edge_kind, self.pair_bond_type, self.pair_mask)):
            raise ValueError("pair metadata must align with pair_latent")
        if self.pair_mask.dtype != torch.bool:
            raise ValueError("pair_mask must be boolean")
        if not torch.equal(self.atom_latent, torch.cat((state.atom_scalar, state.atom_vector.flatten(1), state.atom_axial.flatten(1)), dim=-1)):
            raise ValueError("force atom latent must preserve predictor layout")
        # Pair rows may be stably reordered by a downstream adapter before
        # fusion; the directed metadata below, rather than the private
        # PhysicsState row order, is the authoritative alignment contract.
        if state.atom_batch is None or state.atom_local is None or state.edge_index is None:
            raise ValueError("force predictor must expose packed atom and edge mappings")
        if not (torch.equal(self.atom_batch, state.atom_batch) and torch.equal(self.atom_local, state.atom_local)):
            raise ValueError("force predictor changed the shared atom packing")
        if self.force_magnitude.shape != (self.atom_latent.shape[0],):
            raise ValueError("packed force magnitude must align with atoms")
        if not torch.isfinite(self.atom_latent).all() or not torch.isfinite(self.pair_latent).all():
            raise ValueError("Stage3F latents must be finite")
        self.atom_packing.validate(self.atom_mask)
        if not torch.equal(self.atom_packing.batch, self.atom_batch) or not torch.equal(self.atom_packing.local_atom, self.atom_local):
            raise ValueError("force latent packing does not match the canonical map")
        if self.atom_ids and len(self.atom_ids) != self.atom_mask.shape[0]:
            raise ValueError("force atom IDs must have one row per sample")
        if self.sample_ids and len(self.sample_ids) != self.atom_mask.shape[0]:
            raise ValueError("force sample IDs must have one row per sample")


@dataclass(frozen=True)
class ConditionLatents:
    """Geometry/force fused condition consumed by the next flow stage."""

    atom_latent: Tensor
    pair_latent: Tensor
    pair_edge_index: Tensor
    pair_edge_kind: Tensor
    pair_bond_type: Tensor
    pair_mask: Tensor
    atom_irreps: o3.Irreps
    pair_irreps: o3.Irreps
    atom_batch: Tensor
    atom_local: Tensor
    atom_mask: Tensor
    atom_packing: AtomPacking
    mode: str
    force_enabled: bool
    geometry_latent: GeometryLatents
    force_latent: Optional[ForceLatents]

    @property
    def z_cond_atom(self) -> Tensor:
        return self.atom_latent

    @property
    def z_cond_pair(self) -> Tensor:
        return self.pair_latent

    def validate(self) -> None:
        self.geometry_latent.validate()
        if self.atom_irreps != ATOM_LATENT_IRREPS or self.pair_irreps != PAIR_LATENT_IRREPS:
            raise ValueError("Stage3F output irreps must equal the Stage3G contract")
        if self.atom_latent.shape != self.geometry_latent.atom_latent.shape:
            raise ValueError("fused atom latent shape disagrees with geometry latent")
        if self.pair_latent.shape != self.geometry_latent.pair_latent.shape:
            raise ValueError("fused pair latent shape disagrees with geometry latent")
        if self.pair_edge_index.shape != self.pair_latent.shape[:1] + (3,):
            raise ValueError("fused pair edge IDs must be [E,3]")
        if self.atom_batch.shape != self.atom_local.shape or self.atom_batch.shape[0] != self.atom_latent.shape[0]:
            raise ValueError("fused atom mapping does not align with atom latent")
        if self.mode not in {"geo", "zero", "actual", "shuffled"}:
            raise ValueError("invalid Stage3F mode")
        self.atom_packing.validate(self.atom_mask)


def force_input_for_mode(batch: ActualForceBatch, mode: str) -> Tensor:
    """Select a control only after raw-force validation has completed."""
    batch.validate()
    if mode == "geo":
        raise ValueError("geo mode has no force input")
    if mode == "actual":
        return batch.force_current
    if mode == "zero":
        return torch.zeros_like(batch.force_current)
    if mode == "shuffled":
        if batch.force_input_mode != "shuffled":
            raise ValueError("shuffled mode requires a donor/permutation force overlay")
        return batch.force_input_tensor
    raise ValueError("mode must be geo, zero, actual, or shuffled")


class Stage3FForceEncoder(nn.Module):
    """Trainable equivariant force branch using the safe HeavyFlow blocks."""

    def __init__(self, geometry_irreps: o3.Irreps | str, config: Optional[Stage3FConfig] = None):
        super().__init__()
        self.config = config or Stage3FConfig()
        self.geometry_irreps = o3.Irreps(geometry_irreps)
        self.input_irreps = o3.Irreps(f"{self.geometry_irreps} + 1x1o + 1x0e")
        self.input_projection = o3.Linear(self.input_irreps, self.geometry_irreps)
        predictor_config = PhysicsPredictorConfig(
            physics_blocks=self.config.physics_blocks,
            lmax=self.config.lmax,
            scalar_dim=64,
            vector_channels=8,
            axial_channels=4,
            pair_dim=32,
            radial_basis=self.config.radial_basis,
            edge_embedding_dim=self.config.edge_embedding_dim,
            edge_chunk_size=self.config.edge_chunk_size,
            activation_checkpoint=self.config.activation_checkpoint,
            predict_force_mean=False,
            predict_isotropic_force_variance=False,
        )
        self.predictor = PhysicsPredictor(self.geometry_irreps, config=predictor_config)

    def forward(
        self,
        geometry: GeometryCondition,
        force_input: Tensor,
        *,
        force_mask: Optional[Tensor] = None,
        mode: str = "actual",
    ) -> ForceLatents:
        geometry.atom_packing.validate(geometry.atom_mask)
        if not bool(geometry.atom_mask.any()):
            raise ValueError("Stage3F requires at least one valid heavy atom")
        if force_input.ndim != 3 or force_input.shape[:2] != geometry.atom_mask.shape or force_input.shape[-1] != 3:
            raise ValueError("force_input must be dense [B,N,3] aligned with geometry")
        if not torch.isfinite(force_input).all():
            raise ValueError("force_input must be finite")
        if mode not in {"zero", "actual", "shuffled"}:
            raise ValueError("force encoder mode must be zero, actual, or shuffled")
        mask = geometry.atom_mask if force_mask is None else torch.as_tensor(force_mask, dtype=torch.bool, device=force_input.device)
        if mask.shape != geometry.atom_mask.shape or (mask & ~geometry.atom_mask).any():
            raise ValueError("force_mask must be a subset of geometry.atom_mask")
        selected = force_input.masked_fill(~mask[..., None], 0)
        packed_geometry = geometry.atom_packing.pack(geometry.atom_state)
        packed_force = geometry.atom_packing.pack(selected)
        magnitude = packed_force.norm(dim=-1)
        node_input = torch.cat((packed_geometry, packed_force, magnitude[:, None]), dim=-1)
        node = self.input_projection(node_input)
        state = self.predictor(node, geometry.graph, geometry.source_condition)
        if state.atom_batch is None or state.atom_local is None or state.edge_index is None:
            raise AssertionError("Stage3F predictor must preserve packed graph metadata")
        if not (torch.equal(state.atom_batch, geometry.atom_packing.batch)
                and torch.equal(state.atom_local, geometry.atom_packing.local_atom)):
            raise ValueError("Stage3F force and geometry branches use different atom packing")
        pair_edge_index = torch.stack((
            state.atom_batch[state.edge_index[0]],
            state.atom_local[state.edge_index[0]],
            state.atom_local[state.edge_index[1]],
        ), dim=-1)
        latent = ForceLatents(
            atom_latent=torch.cat((state.atom_scalar, state.atom_vector.flatten(1), state.atom_axial.flatten(1)), dim=-1),
            pair_latent=state.edge_scalar,
            pair_edge_index=pair_edge_index,
            pair_edge_kind=state.edge_kind if state.edge_kind is not None else geometry.graph.edge_kind,
            pair_bond_type=state.bond_type if state.bond_type is not None else geometry.graph.bond_type,
            pair_mask=state.edge_mask if state.edge_mask is not None else torch.ones(state.edge_scalar.shape[0], dtype=torch.bool, device=state.edge_scalar.device),
            atom_batch=state.atom_batch,
            atom_local=state.atom_local,
            atom_mask=geometry.atom_mask,
            atom_packing=geometry.atom_packing,
            force_magnitude=magnitude,
            force_mode=mode,
            _physics_state=state,
            atom_ids=geometry.atom_ids,
            sample_ids=geometry.sample_ids,
            source_graph=geometry.graph,
            graph_provenance={
                "coordinate_frame": "current_X_t",
                "directed": True,
                "edge_id_fields": PAIR_EDGE_ID_FIELDS,
                "coordinate_unit": geometry.transform_meta.coordinate_unit,
                "centered_per_frame": geometry.transform_meta.centered_per_frame,
                "rotation_applied": geometry.transform_meta.rotation_applied,
            },
        )
        latent.validate()
        return latent


class Stage3FFusion(nn.Module):
    """Irreps-aware gated fusion with directed stable-ID pair alignment."""

    def __init__(self, config: Optional[Stage3FConfig] = None):
        super().__init__()
        self.config = config or Stage3FConfig()
        self.atom_projection = o3.Linear(ATOM_LATENT_IRREPS, ATOM_LATENT_IRREPS)
        self.pair_projection = nn.Sequential(nn.Linear(PAIR_LATENT_IRREPS.dim, 64), nn.SiLU(), nn.Linear(64, PAIR_LATENT_IRREPS.dim))
        atom_gate_width = invariant_width(ATOM_LATENT_IRREPS) + 1
        self.atom_gate = nn.Sequential(nn.Linear(atom_gate_width, 32), nn.SiLU(), nn.Linear(32, 1))
        self.pair_gate = nn.Sequential(nn.Linear(PAIR_LATENT_IRREPS.dim, 32), nn.SiLU(), nn.Linear(32, 1))
        self._initialize_gates(self.config.gate_initial)

    def _initialize_gates(self, initial: float) -> None:
        logit = torch.logit(torch.tensor(initial)).item()
        for network in (self.atom_gate, self.pair_gate):
            last = network[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, logit)

    @staticmethod
    def _pair_rows(latents: ForceLatents) -> dict[tuple[int, int, int, int, int], int]:
        rows: dict[tuple[int, int, int, int, int], int] = {}
        for row in range(latents.pair_latent.shape[0]):
            if not bool(latents.pair_mask[row]):
                continue
            key = _edge_key(latents.pair_edge_index, latents.pair_edge_kind, latents.pair_bond_type, row)
            if key in rows:
                raise ValueError(f"duplicate Stage3F directed pair ID: {key}")
            rows[key] = row
        return rows

    def forward(self, geometry: GeometryLatents, force: ForceLatents) -> tuple[Tensor, Tensor]:
        geometry.validate()
        force.validate()
        if not (torch.equal(geometry.atom_batch, force.atom_batch)
                and torch.equal(geometry.atom_local, force.atom_local)):
            raise ValueError("geometry and force atom mappings disagree")
        invariant = equivariant_to_invariant(force.atom_latent, ATOM_LATENT_IRREPS)
        atom_gate = torch.sigmoid(self.atom_gate(torch.cat((invariant, force.force_magnitude[:, None]), dim=-1)))
        atom_delta = self.atom_projection(force.atom_latent) * atom_gate
        fused_atom = geometry.atom_latent + atom_delta

        rows = self._pair_rows(force)
        aligned_force: list[Tensor] = []
        for row in range(geometry.pair_latent.shape[0]):
            if not bool(geometry.pair_mask[row]):
                aligned_force.append(geometry.pair_latent.new_zeros(PAIR_LATENT_IRREPS.dim))
                continue
            key = _edge_key(geometry.pair_edge_index, geometry.pair_edge_kind, geometry.pair_bond_type, row)
            source = rows.get(key)
            if source is None:
                raise ValueError(f"Stage3F force pair is missing geometry edge {key}")
            aligned_force.append(force.pair_latent[source])
        force_pair = torch.stack(aligned_force, dim=0) if aligned_force else geometry.pair_latent.new_empty((0, PAIR_LATENT_IRREPS.dim))
        pair_gate = torch.sigmoid(self.pair_gate(force_pair))
        fused_pair = geometry.pair_latent + self.pair_projection(force_pair) * pair_gate
        return fused_atom, fused_pair


class Stage3FModel(nn.Module):
    """Compose frozen geometry Stage 3G, trainable Stage 3F, and fusion."""

    def __init__(self, geometry_trunk: nn.Module, config: Optional[Stage3FConfig] = None):
        super().__init__()
        self.geometry_trunk = geometry_trunk
        self.config = config or Stage3FConfig()
        if not hasattr(geometry_trunk, "predictor"):
            raise TypeError("geometry_trunk must be a GeometryPhysicsTrunk")
        self._freeze_geometry()
        geometry_irreps = getattr(geometry_trunk.predictor, "atom_irreps", None)
        if geometry_irreps is None:
            raise ValueError("geometry trunk must expose the Stage 1/2 atom irreps")
        self.force_encoder = Stage3FForceEncoder(geometry_irreps, self.config)
        self.fusion = Stage3FFusion(self.config)

    def _freeze_geometry(self) -> None:
        self.geometry_trunk.eval()
        for parameter in self.geometry_trunk.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        self._freeze_geometry()
        self.force_encoder.train(mode)
        self.fusion.train(mode)
        return self

    @property
    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @staticmethod
    def _geometry_only(geometry_latents: GeometryLatents, mode: str = "geo") -> ConditionLatents:
        result = ConditionLatents(
            atom_latent=geometry_latents.atom_latent,
            pair_latent=geometry_latents.pair_latent,
            pair_edge_index=geometry_latents.pair_edge_index,
            pair_edge_kind=geometry_latents.pair_edge_kind,
            pair_bond_type=geometry_latents.pair_bond_type,
            pair_mask=geometry_latents.pair_mask,
            atom_irreps=geometry_latents.atom_irreps,
            pair_irreps=geometry_latents.pair_irreps,
            atom_batch=geometry_latents.atom_batch,
            atom_local=geometry_latents.atom_local,
            atom_mask=geometry_latents.atom_mask,
            atom_packing=geometry_latents.atom_packing,
            mode=mode,
            force_enabled=False,
            geometry_latent=geometry_latents,
            force_latent=None,
        )
        result.validate()
        return result

    def forward(
        self,
        geometry: GeometryCondition,
        force_input: Optional[Tensor] = None,
        *,
        geometry_latents: Optional[GeometryLatents] = None,
        force_mask: Optional[Tensor] = None,
        mode: str = "actual",
        force_enabled: bool = True,
    ) -> ConditionLatents:
        if isinstance(force_input, ActualForceBatch):
            raise TypeError("pass ActualForceBatch through forward_batch so the frozen geometry adapter is explicit")
        if mode not in {"geo", "zero", "actual", "shuffled"}:
            raise ValueError("mode must be geo, zero, actual, or shuffled")
        self._freeze_geometry()
        if geometry_latents is None:
            with torch.no_grad():
                geometry_latents = self.geometry_trunk(geometry)
        if mode == "geo" or not force_enabled:
            return self._geometry_only(geometry_latents, mode="geo")
        if force_input is None:
            raise ValueError(f"force_input is required for Stage3F mode={mode!r}")
        force_latents = self.force_encoder(geometry, force_input, force_mask=force_mask, mode=mode)
        fused_atom, fused_pair = self.fusion(geometry_latents, force_latents)
        result = ConditionLatents(
            atom_latent=fused_atom,
            pair_latent=fused_pair,
            pair_edge_index=geometry_latents.pair_edge_index,
            pair_edge_kind=geometry_latents.pair_edge_kind,
            pair_bond_type=geometry_latents.pair_bond_type,
            pair_mask=geometry_latents.pair_mask,
            atom_irreps=geometry_latents.atom_irreps,
            pair_irreps=geometry_latents.pair_irreps,
            atom_batch=geometry_latents.atom_batch,
            atom_local=geometry_latents.atom_local,
            atom_mask=geometry_latents.atom_mask,
            atom_packing=geometry_latents.atom_packing,
            mode=mode,
            force_enabled=True,
            geometry_latent=geometry_latents,
            force_latent=force_latents,
        )
        result.validate()
        return result

    def forward_batch(
        self,
        batch: ActualForceBatch,
        adapter: nn.Module,
        *,
        mode: str = "actual",
        force_enabled: bool = True,
    ) -> ConditionLatents:
        batch.validate()
        geometry = adapter(batch)
        selected = None if mode == "geo" else force_input_for_mode(batch, mode)
        return self(geometry, selected, mode=mode, force_enabled=force_enabled)


Stage3F = Stage3FModel
ForceCondition = ForceLatents
ForceFusionAdapter = Stage3FFusion
ActualForceEncoder = Stage3FForceEncoder
