"""Leakage-safe Stage 0 contract for oracle-current-force feasibility.

This is deliberately an adapter around HeavyFlow's dense padded contract.  It
does not replace the reader, atom ordering, topology, or collation code.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

import torch
from torch import Tensor

from force_md.heavy_flow import ForceNormalizer, HeavyFlowSample


@dataclass(frozen=True)
class AtomIdentity:
    """Stable heavy-atom identity; ``topology_index`` is unique per domain."""

    chain: str
    resid: str
    insertion_code: str
    residue_name: str
    atom_name: str
    topology_index: int


@dataclass(frozen=True)
class TransformMeta:
    """The coordinate gauge applied before this batch crossed the boundary."""

    coordinate_unit: str = "angstrom"
    force_unit: str = "kcal/mol/angstrom"
    centered_per_frame: bool = True
    rotation_applied: bool = False
    coordinate_scale: float = 1.0


@dataclass(frozen=True)
class AtomPacking:
    """The single padded-to-packed map shared by force, graph, and latents.

    ``index[b, n]`` is the packed row for a valid atom and ``-1`` for padding.
    The rows are ordered by batch then increasing padded atom index, exactly as
    HeavyFlow's current-geometry graph builder orders its nodes.
    """

    index: Tensor
    batch: Tensor
    local_atom: Tensor

    @classmethod
    def from_mask(cls, atom_mask: Tensor) -> "AtomPacking":
        mask = torch.as_tensor(atom_mask, dtype=torch.bool)
        if mask.ndim != 2:
            raise ValueError("atom_mask must be [B,N] for atom packing")
        index = torch.full(mask.shape, -1, dtype=torch.long, device=mask.device)
        batches: list[Tensor] = []
        locals_: list[Tensor] = []
        offset = 0
        for row in range(mask.shape[0]):
            local = torch.nonzero(mask[row], as_tuple=False).flatten()
            index[row, local] = torch.arange(offset, offset + local.numel(), device=mask.device)
            batches.append(torch.full_like(local, row))
            locals_.append(local)
            offset += local.numel()
        return cls(index, torch.cat(batches) if batches else index.new_empty(0),
                   torch.cat(locals_) if locals_ else index.new_empty(0))

    def validate(self, atom_mask: Tensor) -> None:
        mask = torch.as_tensor(atom_mask, dtype=torch.bool, device=self.index.device)
        if self.index.shape != mask.shape or self.index.dtype != torch.long:
            raise ValueError("atom packing index must be long [B,N]")
        if self.batch.ndim != 1 or self.local_atom.ndim != 1 or self.batch.shape != self.local_atom.shape:
            raise ValueError("atom packing rows must be matching one-dimensional tensors")
        if self.batch.dtype != torch.long or self.local_atom.dtype != torch.long:
            raise ValueError("atom packing rows must be long")
        if self.batch.numel() != int(mask.sum()):
            raise ValueError("atom packing must contain every and only valid atom")
        expected = AtomPacking.from_mask(mask)
        if not (torch.equal(self.index, expected.index) and torch.equal(self.batch, expected.batch)
                and torch.equal(self.local_atom, expected.local_atom)):
            raise ValueError("atom packing must use canonical batch/local atom order")

    def pack(self, dense: Tensor) -> Tensor:
        self.validate(self.index >= 0)
        if dense.ndim < 2 or tuple(dense.shape[:2]) != tuple(self.index.shape):
            raise ValueError("dense tensor must start with the atom packing [B,N] shape")
        return dense[self.batch, self.local_atom]


@dataclass(frozen=True)
class ActualForceBatch:
    """Dense oracle-feasibility batch.

    ``sample.targets.x_future`` remains a target-only field.  Consumers of
    Stage 1/2 must call :meth:`geometry_input`, which returns only the existing
    target-free HeavyFlow condition.
    """

    sample: HeavyFlowSample
    force_current_raw: Tensor
    force_current: Tensor
    normalizer_scale: float
    history_mask: Tensor
    atom_identities: tuple[tuple[AtomIdentity, ...], ...]
    force_atom_identities: tuple[tuple[AtomIdentity, ...], ...]
    sample_ids: tuple[dict[str, Any], ...]
    transform_meta: TransformMeta
    # Controls are intentionally an overlay: source force remains immutable in
    # ``force_current_raw`` and is always validated before this is consumed.
    force_input: Optional[Tensor] = None
    force_input_mode: str = "actual"
    force_input_permutation: Optional[Tensor] = None
    # A shuffled control can be a local atom permutation or an explicitly
    # selected donor.  Donor provenance is metadata; source force stays raw
    # and immutable.
    force_input_provenance: Optional[dict[str, Any]] = None

    @property
    def x_history(self) -> Tensor:
        return self.sample.condition.x_history

    @property
    def x_future(self) -> Tensor:
        return self.sample.targets.x_future

    @property
    def atom_mask(self) -> Tensor:
        return self.sample.condition.atom_mask

    def atom_packing(self) -> AtomPacking:
        """Return the canonical map used for force, graph nodes, and Stage 3G."""
        packing = AtomPacking.from_mask(self.atom_mask)
        packing.validate(self.atom_mask)
        return packing

    @property
    def force_input_tensor(self) -> Tensor:
        """Normalized actual/zero/shuffled signal selected after raw validation."""
        return self.force_current if self.force_input is None else self.force_input

    def packed_force_current(self, *, raw: bool = False, selected_input: bool = False) -> Tensor:
        if raw and selected_input:
            raise ValueError("raw and selected_input cannot both be requested")
        self.validate()
        value = self.force_current_raw if raw else (self.force_input_tensor if selected_input else self.force_current)
        return self.atom_packing().pack(value)

    def force_magnitude(self) -> Tensor:
        """Derived features must be computed from the selected control input."""
        self.validate()
        return self.force_input_tensor.norm(dim=-1)

    def geometry_input(self):
        """Return the sole legal Stage 1/2 input (no force or future tensor)."""
        return self.sample.condition

    def validate(self) -> None:
        self.sample.validate()
        b, h, n, _ = self.sample.condition.x_history.shape
        expected = (b, n, 3)
        if self.force_current_raw.shape != expected or self.force_current.shape != expected:
            raise ValueError("actual-force tensors must be [B,N,3] aligned with x_history")
        if self.history_mask.shape != (b, h) or self.history_mask.dtype is not torch.bool:
            raise ValueError("history_mask must be boolean [B,H]")
        if not torch.equal(self.force_current_raw, self.sample.targets.force_current):
            raise ValueError("force_current_raw must be the direct current heavy-atom force target")
        if not torch.isfinite(self.force_current).all() or not torch.isfinite(self.force_current_raw).all():
            raise ValueError("force tensors must be finite")
        if self.normalizer_scale <= 0:
            raise ValueError("normalizer_scale must be positive")
        if not torch.allclose(self.force_current, self.force_current_raw / self.normalizer_scale):
            raise ValueError("force_current must be raw force divided by the scalar normalizer")
        if self.force_input_mode not in {"actual", "zero", "shuffled"}:
            raise ValueError("force_input_mode must be actual, zero, or shuffled")
        selected = self.force_input_tensor
        if selected.shape != expected or not torch.isfinite(selected).all():
            raise ValueError("force_input must be finite [B,N,3]")
        if self.force_input_mode == "actual":
            if self.force_input_permutation is not None:
                raise ValueError("actual force input cannot have a permutation")
            if self.force_input is not None and not torch.equal(selected, self.force_current):
                raise ValueError("actual force_input must equal normalized force_current")
        elif self.force_input_mode == "zero":
            if self.force_input_permutation is not None or not torch.equal(selected, torch.zeros_like(selected)):
                raise ValueError("zero force input must be explicit zeros without a permutation")
        else:
            permutation = self.force_input_permutation
            if permutation is not None:
                if permutation.shape != (b, n) or permutation.dtype != torch.long:
                    raise ValueError("shuffled force input requires long [B,N] permutation")
                expected_shuffled = torch.zeros_like(self.force_current)
                for row in range(b):
                    active = torch.nonzero(self.atom_mask[row], as_tuple=False).flatten()
                    source = permutation[row, active]
                    if not torch.equal(torch.sort(source).values, active):
                        raise ValueError("shuffled force permutation must permute valid atoms within each sample")
                    expected_shuffled[row, active] = self.force_current[row, source]
                if not torch.equal(selected, expected_shuffled):
                    raise ValueError("shuffled force_input does not match its declared permutation")
            else:
                provenance = self.force_input_provenance
                if not isinstance(provenance, dict) or provenance.get("source") != "donor":
                    raise ValueError("donor shuffled force input requires source=donor provenance")
                for required in ("donor_ids", "split", "min_gap"):
                    if required not in provenance:
                        raise ValueError(f"donor shuffled force provenance missing {required!r}")
                if not torch.equal(selected.masked_fill(~self.atom_mask[..., None], 0), selected):
                    raise ValueError("donor shuffled force input must be zero on padded atoms")
        if len(self.atom_identities) != b or len(self.force_atom_identities) != b or len(self.sample_ids) != b:
            raise ValueError("identity and sample provenance must have one entry per batch item")
        for row, identities in enumerate(self.atom_identities):
            active = int(self.atom_mask[row].sum())
            if len(identities) != active:
                raise ValueError("atom identities must cover each active heavy atom exactly once")
            unique = {item.topology_index for item in identities}
            if len(unique) != active:
                raise ValueError("topology indices must be unique within each protein")
            if self.force_atom_identities[row] != identities:
                raise ValueError("force/coordinate atom identity mapping differs")
        if self.transform_meta.coordinate_scale <= 0:
            raise ValueError("coordinate_scale must be positive")

    @classmethod
    def from_sample(
        cls,
        sample: HeavyFlowSample,
        *,
        normalizer: ForceNormalizer,
        history_mask: Optional[Tensor] = None,
        atom_identities: Optional[tuple[tuple[AtomIdentity, ...], ...]] = None,
        sample_ids: Optional[tuple[dict[str, Any], ...]] = None,
        transform_meta: Optional[TransformMeta] = None,
    ) -> "ActualForceBatch":
        sample.validate()
        c = sample.condition
        b, h, n, _ = c.x_history.shape
        mask = history_mask
        if mask is None:
            # A generic HeavyFlowSample has no raw frame list.  The concrete
            # temporal adapter provides the repeat-earliest flags below.
            mask = torch.ones((b, h), dtype=torch.bool, device=c.x_history.device)
        raw = sample.targets.force_current
        if atom_identities is None:
            atom_identities = tuple(
                tuple(AtomIdentity("", str(int(c.atom_to_residue[row, atom])), "", "", str(int(c.atom_name[row, atom])), atom)
                      for atom in torch.nonzero(c.atom_mask[row], as_tuple=False).flatten().tolist())
                for row in range(b)
            )
        if sample_ids is None:
            provenance = c.provenance
            sample_ids = tuple({
                "domain": provenance.domain[row] if provenance and row < len(provenance.domain) else "",
                "replica": provenance.replica[row] if provenance and row < len(provenance.replica) else "",
                "frame": provenance.frame[row] if provenance and row < len(provenance.frame) else -1,
                "split": "unspecified",
            } for row in range(b))
        result = cls(sample, raw, normalizer.transform(raw), float(normalizer.scale), mask, atom_identities, atom_identities, sample_ids,
                     transform_meta or TransformMeta())
        result.validate()
        return result

    def with_force_input(self, mode: str, *, seed: int = 0) -> "ActualForceBatch":
        """Choose a feasibility control without mutating source-force fields."""
        self.validate()
        if mode == "actual":
            result = replace(self, force_input=None, force_input_mode="actual", force_input_permutation=None,
                             force_input_provenance=None)
        elif mode == "zero":
            result = replace(self, force_input=torch.zeros_like(self.force_current), force_input_mode="zero",
                             force_input_permutation=None, force_input_provenance=None)
        elif mode == "shuffled":
            permutation = torch.arange(self.atom_mask.shape[1], dtype=torch.long, device=self.atom_mask.device).repeat(self.atom_mask.shape[0], 1)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            for row in range(self.atom_mask.shape[0]):
                active = torch.nonzero(self.atom_mask[row], as_tuple=False).flatten()
                if active.numel():
                    order = torch.randperm(active.numel(), generator=generator, device="cpu").to(active.device)
                    permutation[row, active] = active[order]
            selected = torch.zeros_like(self.force_current)
            for row in range(self.atom_mask.shape[0]):
                active = torch.nonzero(self.atom_mask[row], as_tuple=False).flatten()
                selected[row, active] = self.force_current[row, permutation[row, active]]
            result = replace(self, force_input=selected, force_input_mode="shuffled",
                             force_input_permutation=permutation, force_input_provenance=None)
        else:
            raise ValueError("force input mode must be actual, zero, or shuffled")
        result.validate()
        return result

    @classmethod
    def collate(cls, batches: list["ActualForceBatch"]) -> "ActualForceBatch":
        """Collate variable-size samples while retaining the common map.

        This is deliberately a thin wrapper around HeavyFlow's authoritative
        padding code; it never invents an alternate force ordering.
        """
        if not batches:
            raise ValueError("cannot collate an empty actual-force batch list")
        from force_md.heavy_flow.data import collate_heavy_flow
        for batch in batches:
            batch.validate()
        scales = {batch.normalizer_scale for batch in batches}
        if len(scales) != 1:
            raise ValueError("collated actual-force batches must share one normalizer artifact")
        modes = {batch.force_input_mode for batch in batches}
        if len(modes) != 1:
            raise ValueError("collated controls must use one force_input_mode")
        sample = collate_heavy_flow([batch.sample for batch in batches])
        b, _, n, _ = sample.condition.x_history.shape
        history_mask = torch.cat([batch.history_mask for batch in batches], dim=0)
        raw = sample.targets.force_current
        result = cls(
            sample=sample, force_current_raw=raw, force_current=raw / next(iter(scales)),
            normalizer_scale=next(iter(scales)), history_mask=history_mask,
            atom_identities=tuple(item for batch in batches for item in batch.atom_identities),
            force_atom_identities=tuple(item for batch in batches for item in batch.force_atom_identities),
            sample_ids=tuple(item for batch in batches for item in batch.sample_ids),
            transform_meta=batches[0].transform_meta,
        )
        # Choose the control after normalizing the newly padded source tensor;
        # this makes padded components harmless and prevents raw overwrites.
        mode = next(iter(modes))
        if mode == "actual":
            result.validate()
            return result
        if mode == "zero":
            return result.with_force_input("zero")
        if all(source.force_input_permutation is None for source in batches):
            selected = torch.zeros_like(result.force_current)
            provenance = {"source": "donor", "donor_ids": [], "split": [], "min_gap": []}
            for row, source in enumerate(batches):
                width = source.atom_mask.shape[1]
                selected[row, :width] = source.force_input_tensor[0]
                metadata = source.force_input_provenance or {}
                provenance["donor_ids"].append(metadata.get("donor_ids", ()))
                provenance["split"].append(metadata.get("split", ""))
                provenance["min_gap"].append(metadata.get("min_gap", 0))
            return replace(result, force_input=selected, force_input_mode="shuffled",
                           force_input_permutation=None, force_input_provenance=provenance)
        # Preserve each source sample's declared local shuffle, offset-free.
        permutation = torch.arange(n, dtype=torch.long, device=raw.device).repeat(b, 1)
        selected = torch.zeros_like(result.force_current)
        offset = 0
        for source in batches:
            source_perm = source.force_input_permutation
            if source_perm is None:
                raise ValueError("shuffled source batch lacks permutation")
            width = source.atom_mask.shape[1]
            active = torch.nonzero(result.atom_mask[offset], as_tuple=False).flatten()
            permutation[offset, active] = source_perm[0, :width][active]
            selected[offset, active] = result.force_current[offset, permutation[offset, active]]
            offset += 1
        return replace(result, force_input=selected, force_input_mode="shuffled",
                       force_input_permutation=permutation)

    def rotated(self, rotation: Tensor, translation: Optional[Tensor] = None) -> "ActualForceBatch":
        """Rigidly augment coordinates and forces in the same coordinate gauge."""
        self.validate()
        rotation = torch.as_tensor(rotation, dtype=self.x_history.dtype, device=self.x_history.device)
        if rotation.shape != (3, 3):
            raise ValueError("rotation must be [3,3]")
        translation = torch.zeros(3, dtype=rotation.dtype, device=rotation.device) if translation is None else torch.as_tensor(translation, dtype=rotation.dtype, device=rotation.device)
        if translation.shape != (3,):
            raise ValueError("translation must be [3]")
        condition = replace(self.sample.condition, x_history=self.x_history @ rotation.T + translation)
        targets = replace(self.sample.targets, x_future=self.x_future @ rotation.T + translation,
                          force_current=self.force_current_raw @ rotation.T)
        selected = None if self.force_input is None else self.force_input @ rotation.T
        return replace(self, sample=replace(self.sample, condition=condition, targets=targets),
                       force_current_raw=targets.force_current,
                       force_current=self.force_current @ rotation.T,
                       force_input=selected,
                       transform_meta=replace(self.transform_meta, rotation_applied=True))

    def with_force_input_tensor(
        self,
        force_input: Tensor,
        *,
        mode: str = "shuffled",
        provenance: Optional[dict[str, Any]] = None,
    ) -> "ActualForceBatch":
        """Attach an external (normally donor) control force safely.

        The immutable raw target is validated first and is never overwritten.
        A donor shuffled input therefore needs explicit manifest provenance;
        it is not silently treated as a local permutation.
        """
        self.validate()
        if mode not in {"actual", "zero", "shuffled"}:
            raise ValueError("force input mode must be actual, zero, or shuffled")
        value = torch.as_tensor(force_input, dtype=self.force_current.dtype, device=self.force_current.device)
        if value.shape != self.force_current.shape or not torch.isfinite(value).all():
            raise ValueError("external force_input must be finite [B,N,3]")
        if not torch.equal(value.masked_fill(~self.atom_mask[..., None], 0), value):
            raise ValueError("external force_input must be zero on padded atoms")
        if mode == "actual" and not torch.equal(value, self.force_current):
            raise ValueError("actual external force_input must equal normalized force_current")
        if mode == "zero" and not torch.equal(value, torch.zeros_like(value)):
            raise ValueError("zero external force_input must be all zeros")
        result = replace(self, force_input=value, force_input_mode=mode,
                         force_input_permutation=None, force_input_provenance=provenance)
        result.validate()
        return result
