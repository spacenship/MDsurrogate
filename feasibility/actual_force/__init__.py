"""Stage 0--2 contracts for the actual-current-force feasibility experiment."""

from .contracts import ActualForceBatch, AtomIdentity, AtomPacking, TransformMeta
from .dataset import ActualForceTemporalDataset
from .normalizer import NormalizerProvenance, fit_train_normalizer, load_normalizer, normalizer_artifact_hash
from .rotation import normalizer_for_chunk, rotation_plan
from .readiness import FeasibilityArtifacts, contract_ready, finalize_training_artifacts
from .upstream import GeometryCondition, FrozenGeometryAdapter, load_frozen_geometry_checkpoint
from .stage3g import (
    GeometryLatents, GeometryPhysicsTrunk, LegacyForceReadout, PairLatentLookup,
    load_frozen_geometry_physics_checkpoint,
)
from .stage3f import (
    Stage3FConfig, ForceLatents, ConditionLatents, Stage3FForceEncoder,
    ForceCondition, ForceFusionAdapter, ActualForceEncoder, Stage3FFusion,
    Stage3FModel, Stage3F, force_input_for_mode,
)
from .shuffle import ForceDonorRecord, ShuffledForceManifest, frame_from_ncac, transport_donor_force, build_shuffled_force_batch
from .stage4 import (
    STAGE4_VERSION, STAGE4_ARMS, Stage4Config, ConditionBus, Stage4RNGStreams,
    Stage4Model, ActualForceStage4, build_condition_bus, rectified_flow_train_step,
    sample_stage4, stage4_state_hash, save_stage4_checkpoint, load_stage4_checkpoint,
    ChunkProgress,
)

__all__ = [
    "ActualForceBatch", "AtomIdentity", "AtomPacking", "TransformMeta", "ActualForceTemporalDataset",
    "NormalizerProvenance", "fit_train_normalizer", "load_normalizer", "normalizer_artifact_hash", "rotation_plan", "normalizer_for_chunk",
    "FeasibilityArtifacts", "contract_ready", "finalize_training_artifacts",
    "GeometryCondition", "FrozenGeometryAdapter", "load_frozen_geometry_checkpoint",
    "GeometryLatents", "GeometryPhysicsTrunk", "LegacyForceReadout", "PairLatentLookup",
    "load_frozen_geometry_physics_checkpoint",
    "Stage3FConfig", "ForceLatents", "ConditionLatents", "Stage3FForceEncoder",
    "ForceCondition", "ForceFusionAdapter", "ActualForceEncoder", "Stage3FFusion",
    "Stage3FModel", "Stage3F", "force_input_for_mode",
    "ForceDonorRecord", "ShuffledForceManifest", "frame_from_ncac",
    "transport_donor_force", "build_shuffled_force_batch",
    "STAGE4_VERSION", "STAGE4_ARMS", "Stage4Config", "ConditionBus", "Stage4RNGStreams",
    "Stage4Model", "ActualForceStage4", "build_condition_bus", "rectified_flow_train_step",
    "sample_stage4", "stage4_state_hash", "save_stage4_checkpoint", "load_stage4_checkpoint",
    "ChunkProgress",
]
