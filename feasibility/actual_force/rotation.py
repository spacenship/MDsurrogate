"""Thin provenance wrapper around HeavyFlow's existing domain chunk code."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from force_md.heavy_flow import DomainChunk, build_domain_chunks


@dataclass(frozen=True)
class RotationPlan:
    chunks: tuple[DomainChunk, ...]
    domain_order_hash: str
    chunk_size_domains: int
    normalizer_artifact: str | None = None
    normalizer_artifact_hash: str | None = None
    normalizer_provenance_hash: str | None = None


def rotation_plan(
    train_domains: Sequence[str], *, chunk_size_domains: int = 500,
    normalizer_artifact: str | Path | None = None,
    split_manifest: object | None = None,
    calibration_manifest: object | None = None,
    units: str = "kcal/mol/angstrom",
    atom_selection: str = "heavy_atom",
    algorithm_version: str = "direct_heavy_atom_component_rms_v2",
) -> RotationPlan:
    """Delegate chunks and bind one already-fitted normalizer, never refit it."""
    chunks = tuple(build_domain_chunks(train_domains, chunk_size=chunk_size_domains))
    digest = hashlib.sha256("\n".join(train_domains).encode()).hexdigest()
    artifact = None if normalizer_artifact is None else str(Path(normalizer_artifact).resolve())
    artifact_hash = None
    provenance_hash = None
    if artifact is not None:
        if split_manifest is None or calibration_manifest is None:
            raise ValueError("normalizer reuse needs split and calibration manifests to verify unit/atom/version provenance")
        from .normalizer import _digest, load_normalizer, normalizer_artifact_hash
        # This validates units, heavy-atom selection, implementation version,
        # split and scope before any chunk can consume the artifact.
        load_normalizer(artifact, split_manifest=split_manifest, calibration_manifest=calibration_manifest,
                        units=units, atom_selection=atom_selection, algorithm_version=algorithm_version)
        artifact_hash = normalizer_artifact_hash(artifact)
        provenance_hash = _digest(json.loads(Path(artifact).read_text())["provenance"])
    return RotationPlan(chunks, digest, chunk_size_domains, artifact, artifact_hash, provenance_hash)


def normalizer_for_chunk(plan: RotationPlan, chunk_index: int) -> tuple[str, str]:
    """Return the same immutable normalizer reference for each valid chunk."""
    if not 0 <= chunk_index < len(plan.chunks):
        raise IndexError("chunk index is outside the rotation plan")
    if plan.normalizer_artifact is None or plan.normalizer_artifact_hash is None:
        raise ValueError("rotation plan has no finalized normalizer artifact")
    return plan.normalizer_artifact, plan.normalizer_artifact_hash
