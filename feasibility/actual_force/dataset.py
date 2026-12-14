"""Adapter from existing mdCATH temporal pairs to :mod:`actual_force` batches."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from force_md.data.residue_order import pdb_insertion_codes
from force_md.heavy_flow import ForceNormalizer, HeavyFlowTemporalPairDataset, HistoryConfig

from .contracts import ActualForceBatch, AtomIdentity, TransformMeta


class ActualForceTemporalDataset(HeavyFlowTemporalPairDataset):
    """Use HeavyFlow's verified history/topology path, then add Stage 0 metadata.

    ``lag_ns`` is explicitly converted through the reader's stored-frame
    spacing by the inherited ``HeavyFlowTemporalPairDataset`` implementation.
    """

    def __init__(self, reader: Any, keys: Sequence[Any], *, lag_ns: float = 1.0,
                 history_config: HistoryConfig | None = None,
                 normalizer: ForceNormalizer | None = None, split: str = "train"):
        if lag_ns not in {1.0, 2.0, 4.0, 8.0}:
            raise ValueError("lag_ns must be one of 1, 2, 4, or 8")
        self.lag_ns = float(lag_ns)
        self.normalizer = normalizer or ForceNormalizer()
        self.split = split
        super().__init__(reader, keys, history_config=history_config or HistoryConfig(),
                         future_lag_frames=self.lag_ns)

    def _identities(self, domain: str) -> tuple[AtomIdentity, ...]:
        # Reuse the reader's authoritative topology/order.  The extra PDB
        # fields make each represented force row auditable beyond element/name.
        topo = self.reader.topology_for(domain)
        group = self.reader._open(domain)[domain]
        resid = np.asarray(group["resid"][:])
        chain = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in group["chain"][:]])
        resname = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in group["resname"][:]])
        pdb = group["pdbProteinAtoms"][()]
        codes = pdb_insertion_codes(pdb, len(resid))
        names = np.asarray([
            line[12:16].strip()
            for line in (pdb.decode() if isinstance(pdb, bytes) else str(pdb)).splitlines()
            if line.startswith(("ATOM", "HETATM"))
        ])
        if topo.atom_order is not None:
            order = topo.atom_order
            resid, chain, resname, codes, names = resid[order], chain[order], resname[order], codes[order], names[order]
            source_indices = order
        else:
            source_indices = np.arange(len(resid))
        keep = np.nonzero(topo.represented)[0]
        identities = tuple(AtomIdentity(str(chain[i]), str(resid[i]), str(codes[i]), str(resname[i]), str(names[i]), int(source_indices[i])) for i in keep)
        if len({item.topology_index for item in identities}) != len(identities):
            raise ValueError(f"{domain}: non-unique heavy-atom topology identities")
        return identities

    def __getitem__(self, index: int) -> ActualForceBatch:
        sample = super().__getitem__(index)
        key = self.keys[index]
        topology = self.reader.topology_for(key.domain)
        topology.verify_against(sample.condition.atom_type[0], sample.condition.atom_name[0])
        raw_frames = tuple(key.frame - offset * self.history_config.stride_frames
                           for offset in reversed(range(self.history_config.length)))
        history_mask = torch.tensor([[frame >= 0 for frame in raw_frames]], dtype=torch.bool,
                                    device=sample.condition.x_history.device)
        sample_id = ({"domain": key.domain, "temperature": key.temperature, "replica": key.replica,
                      "frame": key.frame, "target_frame": key.frame + self.future_lag_frames,
                      "history_frames": list(self.history_config.frames(key.frame)),
                      "split": self.split, "lag_ns": self.lag_ns},)
        return ActualForceBatch.from_sample(
            sample, normalizer=self.normalizer, history_mask=history_mask,
            atom_identities=(self._identities(key.domain),), sample_ids=sample_id,
            transform_meta=TransformMeta(coordinate_unit=sample.condition.provenance.length_unit,
                                         force_unit=sample.condition.provenance.force_unit,
                                         centered_per_frame=True),
        )
