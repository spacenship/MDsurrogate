"""C-alpha residue-level equivariant refinement before atom broadcast.

The Stage 1 encoder still operates on the complete heavy-atom graph. This
module then builds a residue graph whose nodes are anchored at the actual
``CA`` atom, performs e3nn message passing at residue level, and broadcasts
those refined residue features back to atoms while preserving the original
atom feature skip. The earlier atom-level refiner remains available as an
optional second pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from e3nn import o3
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..data.residue_constants import ATOM_NAME_TO_ID
from .atom_context import AtomContextOutput
from .atom_graph import CHAIN_ADJACENT_EDGE, SPATIAL_EDGE, HeavyFlowAtomGraph
from .equivariant_pooling import EquivariantResiduePoolingOutput
from .geometry_encoder import _EquivariantNormActivation, _RadialBasis, _tensor_product_aggregate
from .types import HeavyFlowCondition

__all__ = [
    "CAlphaBackboneGraph",
    "extract_ca_history",
    "build_ca_backbone_graph",
    "CAlphaBackboneRefiner",
]


@dataclass(frozen=True)
class CAlphaBackboneGraph:
    """Packed residue graph; node indices align with active residues."""

    edge_index: Tensor
    edge_kind: Tensor
    node_batch: Tensor
    local_residue: Tensor
    residue_lookup: Tensor  # [B, L], -1 for masked residues
    history_positions: Tensor  # [R, K, 3]

    @property
    def current_positions(self) -> Tensor:
        return self.history_positions[:, -1]


def extract_ca_history(condition: HeavyFlowCondition) -> tuple[Tensor, Tensor]:
    """Return ``(atom_index[B,L], CA_history[B,K,L,3])`` with strict mapping.

    Each active residue must have exactly one atom named ``CA``. Atom type or
    element is deliberately not used: terminal caps contain other carbons.
    """

    condition.validate()
    bsz, length = condition.residue_mask.shape
    atom_count = condition.max_atoms
    active_ca = condition.atom_mask & condition.atom_name.eq(ATOM_NAME_TO_ID["CA"])
    batch_ids = torch.arange(bsz, device=active_ca.device)[:, None].expand_as(active_ca)[active_ca]
    atom_ids = torch.arange(atom_count, device=active_ca.device)[None, :].expand_as(active_ca)[active_ca]
    residue_ids = condition.atom_to_residue[active_ca]

    counts = torch.zeros((bsz, length), dtype=torch.int64, device=active_ca.device)
    if residue_ids.numel():
        counts.index_put_((batch_ids, residue_ids), torch.ones_like(residue_ids), accumulate=True)
    invalid = condition.residue_mask & counts.ne(1)
    if bool(invalid.any()):
        locations = torch.nonzero(invalid, as_tuple=False).detach().cpu().tolist()
        raise ValueError(
            "C-alpha backbone refinement requires exactly one active atom named CA "
            f"per active residue; invalid (batch,residue) entries: {locations[:8]}"
        )

    atom_index = torch.full((bsz, length), -1, dtype=torch.int64, device=active_ca.device)
    if residue_ids.numel():
        atom_index[batch_ids, residue_ids] = atom_ids
    safe_index = atom_index.clamp_min(0)
    gather_index = safe_index[:, None, :, None].expand(bsz, condition.history_length, length, 3)
    history = condition.x_history.gather(dim=2, index=gather_index)
    history = history * condition.residue_mask[:, None, :, None].to(history.dtype)
    return atom_index, history


def _top_k_directed_edges(positions: Tensor, *, cutoff: float, max_neighbors: int) -> list[tuple[int, int]]:
    count = int(positions.shape[0])
    if count <= 1:
        return []
    mode = "use_mm_for_euclid_dist" if count > 25 else "donot_use_mm_for_euclid_dist"
    with torch.no_grad():
        distances = torch.cdist(positions.detach(), positions.detach(), compute_mode=mode)
        valid = distances <= cutoff
        valid.fill_diagonal_(False)
        source_ids = torch.arange(count, device=positions.device)[:, None]
        # Stable sort makes exact-distance ties deterministic by local residue
        # order, just like the atom graph builder.
        ranked = distances.masked_fill(~valid, float("inf")).argsort(dim=0, stable=True)
        selected = ranked[:max_neighbors]
        keep = valid.gather(0, selected)
        pairs = torch.stack((selected, torch.arange(count, device=positions.device)[None, :].expand_as(selected)), dim=-1)
        return [tuple(pair) for pair in pairs[keep].detach().cpu().tolist()]


def build_ca_backbone_graph(
    condition: HeavyFlowCondition,
    ca_history: Tensor,
    *,
    spatial_cutoff: float = 12.0,
    max_spatial_neighbors: int = 16,
) -> CAlphaBackboneGraph:
    """Build directed CA spatial edges and chain-adjacent peptide edges.

    Spatial neighbors are chosen from the current frame. Edge attributes later
    include distance bases at every history frame. Sequential edges respect
    the explicit chain-break mask and never jump over a masked residue.
    """

    if ca_history.shape != (condition.batch_size, condition.history_length, condition.sequence_length, 3):
        raise ValueError("ca_history must align with condition as [B,K,L,3]")
    if spatial_cutoff <= 0 or max_spatial_neighbors < 1:
        raise ValueError("backbone cutoff and max_spatial_neighbors must be positive")

    residue_mask_cpu = condition.residue_mask.detach().cpu().tolist()
    chain_break_cpu = (
        condition.chain_break.detach().cpu().tolist()
        if condition.chain_break is not None
        else [[False] * max(condition.sequence_length - 1, 0) for _ in range(condition.batch_size)]
    )
    node_batch_parts: list[Tensor] = []
    local_residue_parts: list[Tensor] = []
    history_parts: list[Tensor] = []
    edge_rows: dict[tuple[int, int], int] = {}
    residue_lookup = torch.full(
        condition.residue_mask.shape, -1, dtype=torch.int64, device=condition.residue_mask.device
    )
    offset = 0
    for batch in range(condition.batch_size):
        local_residues = torch.nonzero(condition.residue_mask[batch], as_tuple=False).flatten()
        count = int(local_residues.numel())
        if not count:
            continue
        residue_lookup[batch, local_residues] = torch.arange(offset, offset + count, device=residue_lookup.device)
        node_batch_parts.append(torch.full((count,), batch, dtype=torch.int64, device=residue_lookup.device))
        local_residue_parts.append(local_residues)
        history_parts.append(ca_history[batch, :, local_residues].transpose(0, 1))

        local_list = [int(value) for value in local_residues.detach().cpu().tolist()]
        packed_by_residue = {residue: offset + index for index, residue in enumerate(local_list)}
        # The current frame defines a stable spatial neighborhood. History
        # distances modulate messages but do not cause edges to jump frames.
        spatial = _top_k_directed_edges(
            ca_history[batch, -1, local_residues],
            cutoff=spatial_cutoff,
            max_neighbors=max_spatial_neighbors,
        )
        for source_local, target_local in spatial:
            source = packed_by_residue[local_list[source_local]]
            target = packed_by_residue[local_list[target_local]]
            edge_rows[(source, target)] = SPATIAL_EDGE

        for residue in range(max(condition.sequence_length - 1, 0)):
            if not residue_mask_cpu[batch][residue] or not residue_mask_cpu[batch][residue + 1]:
                continue
            if chain_break_cpu[batch][residue]:
                continue
            left, right = packed_by_residue[residue], packed_by_residue[residue + 1]
            edge_rows[(left, right)] = CHAIN_ADJACENT_EDGE
            edge_rows[(right, left)] = CHAIN_ADJACENT_EDGE
        offset += count

    if node_batch_parts:
        node_batch = torch.cat(node_batch_parts)
        local_residue = torch.cat(local_residue_parts)
        history_positions = torch.cat(history_parts)
    else:
        node_batch = torch.empty((0,), dtype=torch.int64, device=condition.residue_mask.device)
        local_residue = torch.empty_like(node_batch)
        history_positions = ca_history.new_empty((0, condition.history_length, 3))
    rows = sorted(edge_rows.items(), key=lambda row: (row[0][1], row[0][0], row[1]))
    if rows:
        edge_index = torch.tensor([edge for edge, _ in rows], dtype=torch.int64, device=condition.residue_mask.device).t()
        edge_kind = torch.tensor([kind for _, kind in rows], dtype=torch.int64, device=condition.residue_mask.device)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.int64, device=condition.residue_mask.device)
        edge_kind = torch.empty((0,), dtype=torch.int64, device=condition.residue_mask.device)
    return CAlphaBackboneGraph(edge_index, edge_kind, node_batch, local_residue, residue_lookup, history_positions)


class _CAlphaRefinementBlock(nn.Module):
    def __init__(
        self,
        irreps: o3.Irreps,
        sh_irreps: o3.Irreps,
        edge_width: int,
        *,
        edge_chunk_size: int,
        activation_checkpoint: bool,
    ):
        super().__init__()
        self.edge_chunk_size = int(edge_chunk_size)
        self.activation_checkpoint = bool(activation_checkpoint)
        self.tensor_product = o3.FullyConnectedTensorProduct(
            irreps, sh_irreps, irreps, shared_weights=False, internal_weights=False
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_width, max(64, irreps.dim // 2)),
            nn.SiLU(),
            nn.Linear(max(64, irreps.dim // 2), self.tensor_product.weight_numel),
        )
        self.node_linear = o3.Linear(irreps, irreps)
        self.message_linear = o3.Linear(irreps, irreps)
        self.norm = _EquivariantNormActivation(irreps)

    def _forward_impl(self, node: Tensor, edge_index: Tensor, edge_sh: Tensor, edge_features: Tensor) -> Tensor:
        aggregate = _tensor_product_aggregate(
            node,
            edge_index,
            edge_sh,
            edge_features,
            tensor_product=self.tensor_product,
            edge_mlp=self.edge_mlp,
            edge_chunk_size=self.edge_chunk_size,
        )
        degree = torch.bincount(edge_index[1], minlength=node.shape[0]).to(node.dtype).clamp_min(1.0)
        aggregate = aggregate / degree.sqrt()[:, None]
        return self.norm(node + self.node_linear(node) + self.message_linear(aggregate))

    def forward(self, node: Tensor, edge_index: Tensor, edge_sh: Tensor, edge_features: Tensor) -> Tensor:
        args = (node, edge_index, edge_sh, edge_features)
        if self.activation_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward_impl, *args, use_reentrant=False)
        return self._forward_impl(*args)


class CAlphaBackboneRefiner(nn.Module):
    """Refine residue features on a C-alpha graph, then broadcast to atoms."""

    def __init__(
        self,
        *,
        local_irreps: o3.Irreps | str,
        joint_scalar_dim: int,
        identity_dim: int,
        output_irreps: Optional[o3.Irreps | str] = None,
        num_blocks: int = 2,
        lmax: int = 2,
        radial_basis: int = 16,
        edge_embedding_dim: int = 8,
        history_length: int = 3,
        spatial_cutoff: float = 12.0,
        max_spatial_neighbors: int = 16,
        edge_chunk_size: int = 2048,
        activation_checkpoint: bool = True,
    ):
        super().__init__()
        if min(joint_scalar_dim, identity_dim, num_blocks, radial_basis, edge_embedding_dim, history_length,
               max_spatial_neighbors) < 1:
            raise ValueError("backbone dimensions, block count, and neighbor count must be positive")
        if lmax < 0 or spatial_cutoff <= 0 or edge_chunk_size < 1:
            raise ValueError("invalid C-alpha backbone graph/refinement configuration")
        self.local_irreps = o3.Irreps(local_irreps)
        self.output_irreps = o3.Irreps(output_irreps or local_irreps)
        self.joint_scalar_dim = int(joint_scalar_dim)
        self.identity_dim = int(identity_dim)
        self.history_length = int(history_length)
        self.spatial_cutoff = float(spatial_cutoff)
        self.max_spatial_neighbors = int(max_spatial_neighbors)
        self.sh_irreps = o3.Irreps.spherical_harmonics(lmax)
        self.radial = _RadialBasis(radial_basis, spatial_cutoff)
        self.edge_kind_embedding = nn.Embedding(3, edge_embedding_dim)
        input_residue_irreps = o3.Irreps(f"{joint_scalar_dim}x0e") + self.local_irreps
        self.residue_init = o3.Linear(input_residue_irreps, self.output_irreps)
        self.residue_skip = o3.Linear(self.local_irreps, self.output_irreps)
        self.blocks = nn.ModuleList(
            _CAlphaRefinementBlock(
                self.output_irreps,
                self.sh_irreps,
                radial_basis * self.history_length + edge_embedding_dim,
                edge_chunk_size=edge_chunk_size,
                activation_checkpoint=activation_checkpoint,
            )
            for _ in range(num_blocks)
        )
        atom_input_irreps = self.local_irreps + self.output_irreps + o3.Irreps(f"{identity_dim}x0e")
        self.atom_broadcast = o3.Linear(atom_input_irreps, self.output_irreps)
        self.atom_skip = o3.Linear(self.local_irreps, self.output_irreps)

    @property
    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _edge_features(self, graph: CAlphaBackboneGraph, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        edge_index = graph.edge_index
        if edge_index.shape[1] == 0:
            width = self.radial.centers.numel() * graph.history_positions.shape[1] + self.edge_kind_embedding.embedding_dim
            return (
                torch.empty((0, width), dtype=dtype, device=graph.history_positions.device),
                torch.empty((0, self.sh_irreps.dim), dtype=dtype, device=graph.history_positions.device),
            )
        vectors = graph.history_positions[edge_index[1]] - graph.history_positions[edge_index[0]]
        distances = vectors.norm(dim=-1)
        history_length = distances.shape[1]
        radial = self.radial(
            distances.reshape(-1), graph.edge_kind.repeat_interleave(history_length)
        ).reshape(edge_index.shape[1], history_length * self.radial.centers.numel())
        edge_kind = self.edge_kind_embedding(graph.edge_kind)
        edge_features = torch.cat((radial, edge_kind), dim=-1).to(dtype)
        edge_sh = o3.spherical_harmonics(
            list(range(self.sh_irreps.lmax + 1)),
            vectors[:, -1],
            normalize=True,
            normalization="component",
        ).to(dtype)
        return edge_features, edge_sh

    def forward(
        self,
        local_atom_features: Tensor,
        local_residue_features: Tensor,
        joint_scalar: Tensor,
        condition: HeavyFlowCondition,
        atom_graph: HeavyFlowAtomGraph,
        atom_identity_features: Tensor,
        ca_history: Tensor,
        ca_atom_index: Tensor,
    ) -> AtomContextOutput:
        condition.validate()
        atom_state = atom_graph.state
        if local_atom_features.shape != (atom_state.current.shape[0], self.local_irreps.dim):
            raise ValueError("local atom features do not align with Stage 1 packed atoms/irreps")
        if local_residue_features.shape != (*condition.residue_mask.shape, self.local_irreps.dim):
            raise ValueError("local residue features must be the padded pooled features")
        if joint_scalar.shape != (*condition.residue_mask.shape, self.joint_scalar_dim):
            raise ValueError("joint_scalar must align with residues and configured width")
        if atom_identity_features.shape != (atom_state.current.shape[0], self.identity_dim):
            raise ValueError("atom_identity_features has an invalid shape")
        if ca_history.shape[1] != self.history_length:
            raise ValueError(
                f"C-alpha history length {ca_history.shape[1]} does not match configured {self.history_length}"
            )

        residue_graph = build_ca_backbone_graph(
            condition,
            ca_history,
            spatial_cutoff=self.spatial_cutoff,
            max_spatial_neighbors=self.max_spatial_neighbors,
        )
        batch, local_residue = residue_graph.node_batch, residue_graph.local_residue
        pooled = local_residue_features[batch, local_residue]
        scalar = joint_scalar[batch, local_residue]
        node = self.residue_init(torch.cat((scalar, pooled), dim=-1)) + self.residue_skip(pooled)
        edge_features, edge_sh = self._edge_features(residue_graph, node.dtype)
        for block in self.blocks:
            node = block(node, residue_graph.edge_index, edge_sh, edge_features)

        residue_features = node.new_zeros((*condition.residue_mask.shape, self.output_irreps.dim))
        if node.shape[0]:
            residue_features[batch, local_residue] = node
        atom_residue = condition.atom_to_residue[atom_state.batch, atom_state.local_atom]
        backbone_at_atom = residue_features[atom_state.batch, atom_residue]
        atom_node = self.atom_broadcast(
            torch.cat((local_atom_features, backbone_at_atom, atom_identity_features), dim=-1)
        ) + self.atom_skip(local_atom_features)

        padded = atom_node.new_zeros((condition.batch_size, condition.max_atoms, atom_node.shape[-1]))
        for batch_id in range(condition.batch_size):
            local_atoms = torch.nonzero(condition.atom_mask[batch_id], as_tuple=False).flatten()
            if local_atoms.numel():
                packed = atom_state.packed_index[batch_id, local_atoms]
                padded[batch_id, local_atoms] = atom_node[packed]
        broadcast = joint_scalar[atom_state.batch, atom_residue]
        return AtomContextOutput(
            atom_features=atom_node,
            padded_features=padded,
            irreps=self.output_irreps,
            broadcast_residue=broadcast,
            atom_mask=condition.atom_mask,
            atom_batch=atom_state.batch,
            local_atom=atom_state.local_atom,
            residue_backbone_features=residue_features,
            residue_backbone_mask=condition.residue_mask,
            ca_atom_index=ca_atom_index,
        )
