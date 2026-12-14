"""Versioned architecture/normalizer handoff. Legacy reuse is explicit warm start."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping
import torch
from .force_losses import ForceNormalizer
from .history import HistoryConfig

ARCHITECTURE_VERSION = "heavy_flow_v4_ca_backbone_normalized_softplus_variance"
NORMALIZER_DEFINITION = "direct_heavy_atom_component_rms"
VARIANCE_PARAMETERIZATION = "normalized_softplus_v1"
FORCE_MEAN_UNIT = "physical_force_kcal_per_mol_angstrom"
FORCE_LOGVAR_UNIT = "physical_log_variance_kcal_per_mol_angstrom_squared"
NORMALIZED_VARIANCE_UNIT = "normalized_force_rms_squared"


def architecture_config(config):
    result = deepcopy(dict(config))
    version = result.setdefault("architecture_version", ARCHITECTURE_VERSION)
    if version != ARCHITECTURE_VERSION:
        raise ValueError(f"incompatible architecture version: {version}")
    if "sequence_modality_dropout" in result.get("context", {}):
        raise ValueError("Stage 2 sequence fusion/dropout was removed; update the config")
    context = result.setdefault("context", {})
    context.setdefault("refinement_mode", "ca_backbone")
    if context["refinement_mode"] not in {"ca_backbone", "ca_backbone_then_atom"}:
        raise ValueError("context.refinement_mode must be ca_backbone or ca_backbone_then_atom")
    history = HistoryConfig.from_config(result)
    context.setdefault("backbone_history_length", history.length)
    if int(context["backbone_history_length"]) != history.length:
        raise ValueError("context.backbone_history_length must equal history.length")
    head = result.setdefault("force_head", {})
    if "logvar_min" in head or "logvar_max" in head:
        raise ValueError("hard log-variance clamp settings are obsolete; use normalized variance settings")
    head.setdefault("variance_parameterization", VARIANCE_PARAMETERIZATION)
    head.setdefault("variance_floor", 1e-6)
    head.setdefault("initial_variance", 1.0)
    head.setdefault("variance_init_std", 1e-3)
    if head["variance_parameterization"] != VARIANCE_PARAMETERIZATION:
        raise ValueError("unsupported force variance parameterization")
    if head["variance_floor"] <= 0 or head["initial_variance"] <= head["variance_floor"]:
        raise ValueError("initial_variance must be greater than positive variance_floor")
    loss = result.setdefault("loss", {})
    loss.setdefault("epsilon", head["variance_floor"])
    if abs(float(loss["epsilon"]) - float(head["variance_floor"])) > 1e-12:
        raise ValueError("loss.epsilon must equal force_head.variance_floor in normalized variance units")
    result["history"] = history.as_dict()
    return result


def validate_normalizer(values):
    normalizer = ForceNormalizer.from_dict(values)
    if normalizer.force_unit != "kcal/mol/angstrom" or normalizer.fit_source != "train":
        raise ValueError("normalizer must be a train-split direct heavy-atom RMS in kcal/mol/angstrom")
    return normalizer


def load_normalizer_artifact(path):
    """Reuse a scalar, retaining its original fit provenance; never scan data."""
    path = Path(path)
    payload = json.loads(path.read_text())
    definition = payload.get("definition", NORMALIZER_DEFINITION)
    if definition != NORMALIZER_DEFINITION:
        raise ValueError("incompatible force normalizer definition")
    spec = payload.get("fit_spec", {})
    scope = spec.get("represented_scope", spec.get("config", {}).get("data", {}).get("represented_scope", "heavy_atom"))
    if scope != "heavy_atom":
        raise ValueError("normalizer was not fit on direct heavy atoms")
    normalizer = validate_normalizer(payload.get("normalizer", payload))
    if normalizer.count <= 0:
        raise ValueError("reused normalizer must have fitted observations")
    provenance = {"source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "definition": definition, "original_artifact": payload}
    return normalizer, provenance


def validate_checkpoint(payload, *, allow_untrained_fixture=False, require_trained=False):
    if payload.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("incompatible architecture checkpoint; use explicit warm start and retrain Stage 3")
    config = payload.get("config")
    if not isinstance(config, Mapping) or config.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("checkpoint config is missing its architecture version")
    architecture_config(config)
    history = payload.get("history")
    if history != HistoryConfig.from_config(config).as_dict() or "history" not in config:
        raise ValueError("checkpoint history definition disagrees with config")
    normalizer = validate_normalizer(payload["normalizer"])
    if payload.get("normalizer_definition") != NORMALIZER_DEFINITION:
        raise ValueError("checkpoint normalizer definition is missing or incompatible")
    contract = payload.get("force_distribution_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("checkpoint force distribution units/parameterization are missing")
    expected_contract = {
        "mean": FORCE_MEAN_UNIT,
        "force_logvar": FORCE_LOGVAR_UNIT,
        "internal_variance": NORMALIZED_VARIANCE_UNIT,
        "variance_parameterization": VARIANCE_PARAMETERIZATION,
        "variance_floor": float(config["force_head"]["variance_floor"]),
    }
    for name, expected in expected_contract.items():
        actual = contract.get(name)
        if name == "variance_floor":
            try:
                matches = math.isclose(float(actual), expected, rel_tol=1e-7, abs_tol=1e-10)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = actual == expected
        if not matches:
            raise ValueError(f"checkpoint force distribution contract mismatch for {name}")
    state = payload.get("upstream", payload.get("model_state"))
    if isinstance(state, Mapping):
        scale = state.get("force_head.force_scale")
        floor = state.get("force_head.variance_floor")
        if scale is None or floor is None:
            raise ValueError("checkpoint is missing normalized-variance scale/floor buffers; use explicit warm start")
        if not torch.isclose(torch.as_tensor(scale).float(), torch.tensor(normalizer.scale), rtol=1e-6, atol=1e-7):
            raise ValueError("checkpoint force-head scale disagrees with its stored normalizer")
        if not torch.isclose(torch.as_tensor(floor).float(), torch.tensor(float(config["force_head"]["variance_floor"])), rtol=1e-6, atol=1e-9):
            raise ValueError("checkpoint force-head variance floor disagrees with its config")
    training = payload.get("upstream_training", {})
    if require_trained:
        trained = training.get("status") == "force_optimized" and int(training.get("optimizer_steps", 0)) > 0
        joint = payload.get("joint_training", {})
        joint_origin = payload.get("stage") == "stage4_joint_force_flow" or payload.get("upstream_source_stage") == "stage4_joint_force_flow"
        joint_trained = (
            joint_origin
            and payload.get("training_mode", joint.get("training_mode")) == "joint_force_mse_flow"
            and payload.get("force_objective") == "masked_normalized_component_mse"
            and joint.get("uncertainty_mode") == "fixed"
            and int(joint.get("optimizer_steps", 0)) > 0
            and int(joint.get("force_mse_optimizer_updates", 0)) > 0
            and int(joint.get("flow_optimizer_updates", 0)) > 0
        )
        fixture = training.get("status") == "fixture" and allow_untrained_fixture
        if not (trained or joint_trained or fixture):
            raise ValueError(
                "checkpoint has no completed force objective compatible with this architecture; "
                "Stage 4 requires force_optimized Stage 3 weights or a joint checkpoint with "
                "recorded force-MSE and flow optimizer updates. Three-step verification "
                "fixtures require allow_untrained_fixture=True"
            )
    return config


def warm_start_stage3(model, path):
    """Shape-compatible weights only; no optimizer reuse, no freezing."""
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    source = payload.get("upstream", payload.get("model_state"))
    if not isinstance(source, Mapping):
        raise ValueError("warm-start checkpoint has no upstream/model_state")
    target = model.state_dict()
    source_config = payload.get("config", {})
    source_head = source_config.get("force_head", {}) if isinstance(source_config, Mapping) else {}
    source_parameterization = source_head.get("variance_parameterization")
    target_parameterization = getattr(model.force_head, "variance_parameterization", None)
    source_normalizer = payload.get("normalizer", {})
    source_scale = source_normalizer.get("scale") if isinstance(source_normalizer, Mapping) else None
    target_scale = float(model.force_head.force_scale)
    reset_variance = (
        payload.get("architecture_version") != ARCHITECTURE_VERSION
        or
        source_parameterization != VARIANCE_PARAMETERIZATION
        or source_parameterization != target_parameterization
        or source_scale is None
        or not math.isclose(float(source_scale), target_scale, rel_tol=1e-6, abs_tol=1e-7)
    )
    reset_keys = {"force_head.force_scale", "force_head.variance_floor"}
    if reset_variance:
        reset_keys.update(key for key in target if key.startswith(("force_head.logvar.", "force_head.variance_norm.")))
    compatible = {key: value for key, value in source.items()
                  if key in target and key not in reset_keys and value.shape == target[key].shape}
    missing = sorted(set(target) - set(compatible))
    unused = sorted(set(source) - set(compatible))
    model.load_state_dict(compatible, strict=False)
    report = {"source": str(path), "source_architecture": payload.get("architecture_version", "legacy"),
              "loaded": sorted(compatible), "not_loaded": missing, "unused_source": unused,
              "variance_head_reinitialized": reset_variance,
              "variance_parameterization": target_parameterization,
              "reset_variance_keys": sorted(key for key in reset_keys if key.startswith(("force_head.logvar.", "force_head.variance_norm."))),
              "optimizer_state_reused": False,
              "requires_stage3_force_training": True}
    model.training_provenance = {"warm_start": report, "source_provenance": payload.get("provenance", {}),
                                 "source_step": payload.get("step")}
    return report


def finite_optimizer_gradients(parameters):
    parameters = [p for p in parameters if p.grad is not None]
    if any(not torch.isfinite(p.grad).all() for p in parameters):
        raise FloatingPointError("non-finite gradient: optimizer step was not applied")
