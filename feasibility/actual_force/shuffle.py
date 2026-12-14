"""Deterministic donor-force controls for Stage 3F shuffled mode."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor

from .contracts import ActualForceBatch

__all__ = [
    "ForceDonorRecord", "ShuffledForceManifest", "frame_from_ncac",
    "transport_donor_force", "build_shuffled_force_batch",
]


@dataclass(frozen=True)
class ForceDonorRecord:
    """One precomputed, split-safe current-to-donor assignment."""

    current_id: str
    donor_id: str
    split: str
    domain: str
    temperature: str
    topology_id: str
    current_frame: int
    donor_frame: int
    time_gap: int
    min_gap: int
    current_replica: str = ""
    donor_replica: str = ""
    current_history_frames: tuple[int, ...] = ()
    current_target_frame: Optional[int] = None
    donor_history_frames: tuple[int, ...] = ()
    donor_target_frame: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.current_id or not self.donor_id or self.current_id == self.donor_id:
            raise ValueError("current and donor IDs must be non-empty and distinct")
        if not self.split or self.min_gap < 0 or self.time_gap < self.min_gap:
            raise ValueError("donor split and time-gap policy are invalid")
        if abs(self.donor_frame - self.current_frame) != self.time_gap:
            raise ValueError("recorded donor time_gap disagrees with frame IDs")
        if self.current_frame in self.donor_history_frames or self.current_frame == self.donor_target_frame:
            raise ValueError("current frame overlaps donor history/target")
        if self.donor_frame in self.current_history_frames or self.donor_frame == self.current_target_frame:
            raise ValueError("donor frame overlaps current history/target")

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["source"] = "donor"
        result["donor_ids"] = (self.donor_id,)
        return result


class ShuffledForceManifest:
    """Immutable validation/resume manifest; no donor is selected silently."""

    def __init__(self, records: Sequence[ForceDonorRecord], *, prefer_different_replica: bool = True):
        self.records = tuple(records)
        self.prefer_different_replica = bool(prefer_different_replica)
        self._by_current = {}
        for record in self.records:
            if record.current_id in self._by_current:
                raise ValueError(f"duplicate shuffled donor current ID: {record.current_id}")
            if self.prefer_different_replica and record.current_replica and record.donor_replica and record.current_replica == record.donor_replica:
                raise ValueError("manifest requires a different replica for shuffled donors")
            self._by_current[record.current_id] = record

    def resolve(self, current_id: str, *, split: str, domain: str, temperature: str, topology_id: str) -> ForceDonorRecord:
        record = self._by_current.get(current_id)
        if record is None:
            raise KeyError(f"no deterministic shuffled donor for {current_id!r}; controls must be excluded")
        if (record.split, record.domain, record.temperature, record.topology_id) != (split, domain, temperature, topology_id):
            raise ValueError("donor manifest crosses split/domain/temperature/topology boundary")
        return record

    def as_dict(self) -> dict[str, Any]:
        return {"prefer_different_replica": self.prefer_different_replica,
                "records": [record.as_dict() for record in self.records]}

    @property
    def manifest_hash(self) -> str:
        """Stable resume/audit key for the fixed donor assignment."""
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), default=str).encode()
        return hashlib.sha256(payload).hexdigest()


def _normalize(vector: Tensor, name: str) -> Tensor:
    norm = vector.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm <= 1e-8).any():
        raise ValueError(f"degenerate N-CA-C frame vector: {name}")
    return vector / norm


def frame_from_ncac(n: Tensor, ca: Tensor, c: Tensor, *, degeneracy_tolerance: float = 1e-8) -> Tensor:
    """Build right-handed residue frames from N--CA--C coordinates.

    The returned matrices have local basis vectors as columns in the global
    coordinate frame.  Missing/collinear residues fail explicitly instead of
    falling back to an arbitrary rotation.
    """
    n, ca, c = (torch.as_tensor(value) for value in (n, ca, c))
    if n.shape != ca.shape or n.shape != c.shape or n.shape[-1] != 3:
        raise ValueError("N, CA, C coordinates must share [...,3] shape")
    e1 = ca - n
    e1_norm = e1.norm(dim=-1, keepdim=True)
    if (e1_norm <= degeneracy_tolerance).any() or not torch.isfinite(e1_norm).all():
        raise ValueError("degenerate N-CA bond; cannot construct residue frame")
    e1 = e1 / e1_norm
    c_vector = c - ca
    e2 = c_vector - (c_vector * e1).sum(dim=-1, keepdim=True) * e1
    e2_norm = e2.norm(dim=-1, keepdim=True)
    if (e2_norm <= degeneracy_tolerance).any() or not torch.isfinite(e2_norm).all():
        raise ValueError("collinear N-CA-C atoms; cannot construct residue frame")
    e2 = e2 / e2_norm
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack((e1, e2, e3), dim=-1)


def transport_donor_force(
    donor_force: Tensor,
    current_frames: Tensor,
    donor_frames: Tensor,
    *,
    current_residue: Optional[Tensor] = None,
    donor_residue: Optional[Tensor] = None,
) -> Tensor:
    """Transport donor-frame vectors by ``R_current R_donorᵀ`` per atom."""
    donor_force = torch.as_tensor(donor_force)
    current_frames = torch.as_tensor(current_frames, dtype=donor_force.dtype, device=donor_force.device)
    donor_frames = torch.as_tensor(donor_frames, dtype=donor_force.dtype, device=donor_force.device)
    if donor_force.ndim != 2 or donor_force.shape[-1] != 3:
        raise ValueError("donor_force must be [N,3]")
    if current_frames.ndim != 3 or donor_frames.ndim != 3 or current_frames.shape[-2:] != (3, 3) or donor_frames.shape[-2:] != (3, 3):
        raise ValueError("current_frames and donor_frames must be [R,3,3] or [N,3,3]")
    if current_frames.shape[0] != donor_frames.shape[0] and (current_residue is None or donor_residue is None):
        raise ValueError("frame counts differ; residue indices are required")
    if current_residue is None:
        current_residue = torch.arange(donor_force.shape[0], device=donor_force.device)
    if donor_residue is None:
        donor_residue = current_residue
    current_residue = torch.as_tensor(current_residue, dtype=torch.long, device=donor_force.device)
    donor_residue = torch.as_tensor(donor_residue, dtype=torch.long, device=donor_force.device)
    if current_residue.shape != donor_force.shape[:1] or donor_residue.shape != donor_force.shape[:1]:
        raise ValueError("residue index arrays must align with donor_force")
    if current_residue.min() < 0 or donor_residue.min() < 0 or current_residue.max() >= current_frames.shape[0] or donor_residue.max() >= donor_frames.shape[0]:
        raise ValueError("residue index outside supplied frame arrays")
    rotation = current_frames[current_residue] @ donor_frames[donor_residue].transpose(-1, -2)
    return torch.einsum("nij,nj->ni", rotation, donor_force)


def build_shuffled_force_batch(
    current: ActualForceBatch,
    donor: ActualForceBatch,
    record: ForceDonorRecord,
    *,
    current_frames: Tensor,
    donor_frames: Tensor,
    current_residue: Optional[Tensor] = None,
    donor_residue: Optional[Tensor] = None,
) -> ActualForceBatch:
    """Create a donor control after strict provenance and frame checks."""
    current.validate(); donor.validate()
    if current.normalizer_scale != donor.normalizer_scale:
        raise ValueError("current and donor must use the same normalizer artifact")
    current_meta = current.sample_ids[0] if len(current.sample_ids) == 1 else {}
    donor_meta = donor.sample_ids[0] if len(donor.sample_ids) == 1 else {}
    for key, expected in (("split", record.split), ("domain", record.domain), ("temperature", record.temperature), ("topology_id", record.topology_id)):
        if key not in current_meta or key not in donor_meta:
            raise ValueError(f"current/donor sample provenance is missing required {key!r}")
        if str(current_meta[key]) != str(expected):
            raise ValueError(f"current sample {key} disagrees with donor manifest")
        if str(donor_meta[key]) != str(expected):
            raise ValueError(f"donor sample {key} disagrees with donor manifest")
    if current.atom_mask.shape != donor.atom_mask.shape:
        raise ValueError("donor and current atom padding must be aligned")
    current_active = torch.nonzero(current.atom_mask[0], as_tuple=False).flatten().tolist()
    donor_active = torch.nonzero(donor.atom_mask[0], as_tuple=False).flatten().tolist()
    current_ids = {item.topology_index: int(current_active[index]) for index, item in enumerate(current.atom_identities[0])}
    donor_ids = {item.topology_index: int(donor_active[index]) for index, item in enumerate(donor.atom_identities[0])}
    if set(current_ids) != set(donor_ids):
        raise ValueError("donor and current atom selection/topology do not match")
    donor_force = donor.force_current[0]
    selected = torch.zeros_like(current.force_current)
    donor_ordered = donor_force.new_zeros((len(current_ids), 3))
    for position, identity in enumerate(current.atom_identities[0]):
        donor_ordered[position] = donor_force[donor_ids[identity.topology_index]]
    if current_residue is None and current_frames.shape[0] == current.atom_mask.shape[1]:
        current_frames = current_frames[torch.tensor(current_active, dtype=torch.long, device=current_frames.device)]
        current_residue = torch.arange(len(current_active), dtype=torch.long, device=donor_force.device)
    if donor_residue is None and donor_frames.shape[0] == donor.atom_mask.shape[1]:
        # Reorder donor frames with the same topology map used for donor force.
        ordered_local = [donor_ids[item.topology_index] for item in current.atom_identities[0]]
        donor_frames = donor_frames[torch.tensor(ordered_local, dtype=torch.long, device=donor_frames.device)]
        donor_residue = torch.arange(len(ordered_local), dtype=torch.long, device=donor_force.device)
    elif donor_residue is None and donor_frames.shape[0] == len(donor_active):
        local_to_active = {local: index for index, local in enumerate(donor_active)}
        ordered_active = [local_to_active[donor_ids[item.topology_index]] for item in current.atom_identities[0]]
        donor_frames = donor_frames[torch.tensor(ordered_active, dtype=torch.long, device=donor_frames.device)]
        donor_residue = torch.arange(len(ordered_active), dtype=torch.long, device=donor_force.device)
    transported = transport_donor_force(donor_ordered, current_frames, donor_frames,
                                        current_residue=current_residue, donor_residue=donor_residue)
    for position, identity in enumerate(current.atom_identities[0]):
        selected[0, current_ids[identity.topology_index]] = transported[position]
    return current.with_force_input_tensor(selected, mode="shuffled", provenance=record.as_dict())
