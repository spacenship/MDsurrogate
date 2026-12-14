"""Explicit gate between contract validation and a real feasibility run."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .normalizer import normalizer_artifact_hash


def _hash_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class FeasibilityArtifacts:
    """Hashes that must be frozen before status can become training-ready."""

    status: str
    stage3_checkpoint: str | None = None
    stage3_checkpoint_hash: str | None = None
    stage3_state_hash: str | None = None
    split_manifest_hash: str | None = None
    test_exposure_audit_hash: str | None = None
    normalizer_artifact: str | None = None
    normalizer_artifact_hash: str | None = None

    def assert_training_ready(self) -> None:
        if self.status != "training-ready":
            raise ValueError("feasibility artifacts are contract-ready, not training-ready")
        missing = [name for name in (
            "stage3_checkpoint", "stage3_checkpoint_hash", "stage3_state_hash", "split_manifest_hash",
            "test_exposure_audit_hash", "normalizer_artifact", "normalizer_artifact_hash",
        ) if getattr(self, name) is None]
        if missing:
            raise ValueError(f"training-ready artifact record is incomplete: {missing}")
        if _file_hash(self.stage3_checkpoint) != self.stage3_checkpoint_hash:
            raise ValueError("selected Stage-3 checkpoint changed after artifact finalization")
        if normalizer_artifact_hash(self.normalizer_artifact) != self.normalizer_artifact_hash:
            raise ValueError("selected normalizer changed after artifact finalization")


def contract_ready() -> FeasibilityArtifacts:
    """The only safe default until real artifacts have been selected and audited."""
    return FeasibilityArtifacts(status="contract-ready")


def finalize_training_artifacts(
    *, stage3_checkpoint: str | Path, split_manifest: object,
    test_exposure_audit: Mapping[str, Any], normalizer_artifact: str | Path,
) -> FeasibilityArtifacts:
    """Freeze exact artifacts after a clear no-test-exposure audit.

    This function deliberately does not pick a checkpoint or a split for the
    caller.  Those decisions are experiment governance, not an implementation
    default.
    """
    checkpoint = Path(stage3_checkpoint).resolve()
    normalizer = Path(normalizer_artifact).resolve()
    if not checkpoint.is_file() or not normalizer.is_file():
        raise ValueError("training-ready artifacts require existing checkpoint and normalizer files")
    if test_exposure_audit.get("status") != "clear" or test_exposure_audit.get("test_exposed") is not False:
        raise ValueError("a clear test-exposure audit with test_exposed=false is required")
    # Reuse the exact strict loader used by Stage 1--3G.  A path-shaped file
    # or a fixture checkpoint cannot be promoted merely because it has a hash.
    from .upstream import load_trained_stage3_model
    try:
        _model, _payload, checkpoint_metadata = load_trained_stage3_model(checkpoint)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("a compatible trained Stage-3 checkpoint is required for training-ready") from exc
    return FeasibilityArtifacts(
        status="training-ready",
        stage3_checkpoint=str(checkpoint),
        stage3_checkpoint_hash=_file_hash(checkpoint),
        stage3_state_hash=str(checkpoint_metadata["state_sha256"]),
        split_manifest_hash=_hash_json(split_manifest),
        test_exposure_audit_hash=_hash_json(test_exposure_audit),
        normalizer_artifact=str(normalizer),
        normalizer_artifact_hash=normalizer_artifact_hash(normalizer),
    )


def save_artifact_record(path: str | Path, record: FeasibilityArtifacts) -> None:
    Path(path).write_text(json.dumps(asdict(record), indent=2, sort_keys=True) + "\n")
