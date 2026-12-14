"""Train-calibration force normalizer with reusable, auditable provenance."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import torch

from force_md.heavy_flow import ForceNormalizer

from .contracts import ActualForceBatch


NORMALIZER_ALGORITHM_VERSION = "direct_heavy_atom_component_rms_v2"
ATOM_SELECTION = "heavy_atom"
ALL_TRAIN = "all_train"
FIXED_TRAIN_CALIBRATION_SUBSET = "fixed_train_calibration_subset"


@dataclass(frozen=True)
class NormalizerProvenance:
    split: str
    split_hash: str
    calibration_manifest_hash: str
    calibration_scope: str
    calibration_scope_hash: str
    units: str
    atom_selection: str = ATOM_SELECTION
    algorithm_version: str = NORMALIZER_ALGORITHM_VERSION
    zero_force_policy: str = "unit_scale_if_all_valid_forces_are_zero"


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def normalizer_artifact_hash(path: str | Path) -> str:
    """Content hash used to prove every rotation chunk consumed one artifact."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sample_key(sample_id: Mapping[str, object]) -> dict[str, object]:
    return {key: sample_id.get(key) for key in ("domain", "temperature", "replica", "frame")}


def _calibration_contract(calibration_manifest: object) -> tuple[str, str, set[str] | None]:
    if not isinstance(calibration_manifest, Mapping):
        raise ValueError("calibration_manifest must explicitly declare its train calibration scope")
    scope = calibration_manifest.get("scope")
    if scope not in {ALL_TRAIN, FIXED_TRAIN_CALIBRATION_SUBSET}:
        raise ValueError("calibration_manifest.scope must be 'all_train' or 'fixed_train_calibration_subset'")
    keys = calibration_manifest.get("sample_keys")
    if scope == FIXED_TRAIN_CALIBRATION_SUBSET:
        if not isinstance(keys, list) or not keys or not all(isinstance(value, Mapping) for value in keys):
            raise ValueError("fixed train calibration subset requires non-empty mapping sample_keys")
        canonical = {_digest(_sample_key(value)) for value in keys}
    else:
        if keys is not None:
            raise ValueError("all_train calibration must not silently narrow sample_keys")
        canonical = None
    scope_payload = {"scope": scope, "sample_keys": sorted(canonical) if canonical is not None else None}
    return str(scope), _digest(scope_payload), canonical


def _declared_train_keys(split_manifest: object) -> set[str] | None:
    """Return auditable train keys when the manifest exposes frame mappings."""
    if not isinstance(split_manifest, Mapping) or not isinstance(split_manifest.get("train"), list):
        return None
    train = split_manifest["train"]
    if not train or not all(isinstance(row, Mapping) for row in train):
        return None
    return {_digest(_sample_key(row)) for row in train}


def fit_train_normalizer(
    batches: Iterable[ActualForceBatch], *, split_manifest: object,
    calibration_manifest: object, units: str = "kcal/mol/angstrom",
    atom_selection: str = ATOM_SELECTION,
    algorithm_version: str = NORMALIZER_ALGORITHM_VERSION,
) -> tuple[ForceNormalizer, NormalizerProvenance]:
    """Fit only a declared train scope; zero force gets a documented scale 1."""
    if atom_selection != ATOM_SELECTION:
        raise ValueError(f"unsupported atom_selection {atom_selection!r}; expected heavy atoms")
    if algorithm_version != NORMALIZER_ALGORITHM_VERSION:
        raise ValueError("normalizer algorithm version must match the implementation")
    scope, scope_hash, allowed_keys = _calibration_contract(calibration_manifest)
    declared_train_keys = _declared_train_keys(split_manifest)
    if allowed_keys is not None and declared_train_keys is not None and not allowed_keys <= declared_train_keys:
        raise ValueError("fixed calibration subset includes a key outside declared train split")
    seen_keys: set[str] = set()
    sum_squares = 0.0
    component_count = 0
    atom_count = 0
    for batch in batches:
        batch.validate()
        if any(row.get("split") != "train" for row in batch.sample_ids):
            raise ValueError("normalizer fitting accepts train batches only")
        for sample_id in batch.sample_ids:
            key = _digest(_sample_key(sample_id))
            if allowed_keys is not None and key not in allowed_keys:
                raise ValueError("normalizer batch is outside the fixed train calibration subset")
            seen_keys.add(key)
        mask = batch.sample.targets.force_mask
        mask = batch.atom_mask if mask is None else mask
        for row in range(batch.force_current_raw.shape[0]):
            values = batch.force_current_raw[row][mask[row]]
            values = values[torch.isfinite(values).all(dim=-1)].float()
            if values.numel():
                sum_squares += float(values.square().sum())
                component_count += int(values.numel())
                atom_count += int(values.shape[0])
    if atom_count == 0 or component_count == 0:
        raise ValueError("cannot fit force normalizer: no finite valid heavy atoms")
    if allowed_keys is not None and seen_keys != allowed_keys:
        raise ValueError("fixed train calibration subset was not covered exactly by fitted batches")
    if scope == ALL_TRAIN and declared_train_keys is not None and seen_keys != declared_train_keys:
        raise ValueError("all_train calibration was not covered exactly by fitted batches")
    rms = math.sqrt(sum_squares / component_count)
    normalizer = ForceNormalizer(
        scale=1.0 if rms == 0.0 else rms,
        count=atom_count,
        force_unit=units,
        fit_source="train_calibration",
    )
    return normalizer, NormalizerProvenance(
        "train", _digest(split_manifest), _digest(calibration_manifest), scope,
        scope_hash, units, atom_selection, algorithm_version,
    )


def save_normalizer(path: str | Path, normalizer: ForceNormalizer, provenance: NormalizerProvenance) -> None:
    payload = {"normalizer": normalizer.as_dict(), "provenance": asdict(provenance)}
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_normalizer(
    path: str | Path, *, split_manifest: object, calibration_manifest: object,
    units: str = "kcal/mol/angstrom", atom_selection: str = ATOM_SELECTION,
    algorithm_version: str = NORMALIZER_ALGORITHM_VERSION,
) -> ForceNormalizer:
    payload = json.loads(Path(path).read_text())
    try:
        provenance = NormalizerProvenance(**payload["provenance"])
    except (KeyError, TypeError) as exc:
        raise ValueError("normalizer artifact lacks required provenance fields") from exc
    scope, scope_hash, _ = _calibration_contract(calibration_manifest)
    expected = NormalizerProvenance(
        "train", _digest(split_manifest), _digest(calibration_manifest), scope,
        scope_hash, units, atom_selection, algorithm_version,
    )
    if provenance != expected:
        raise ValueError("normalizer provenance differs from declared calibration scope, unit, atoms, or version")
    normalizer = ForceNormalizer.from_dict(payload["normalizer"])
    if normalizer.force_unit != units:
        raise ValueError("normalizer payload force unit differs from its provenance")
    return normalizer
