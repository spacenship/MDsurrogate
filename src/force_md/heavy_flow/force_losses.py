"""Stage 3 force likelihoods and train-split normalization.

Ground-truth force tensors are intentionally referenced only in this module
(and metrics/audit code).  The predictor and force head are target-free.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import torch
from torch import Tensor

from .force_head import ForceDistribution
from .types import HeavyFlowCondition, HeavyFlowSample, HeavyFlowTargets

__all__ = [
    "ForceLossConfig", "ForceNormalizer", "heteroscedastic_force_nll",
    "masked_heteroscedastic_gaussian_nll", "force_nll", "masked_force_nll",
    "force_loss", "loss_with_diagnostics", "variance_inflation_diagnostic",
    "masked_normalized_force_mse",
]


@dataclass(frozen=True)
class ForceLossConfig:
    # Kept as a normalized-variance floor and kept in sync with ForceHead.
    epsilon: float = 1e-6
    include_constant: bool = False
    mse_warmup_steps: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.mse_warmup_steps, bool) or not isinstance(self.mse_warmup_steps, int) or self.mse_warmup_steps < 0:
            raise ValueError("mse_warmup_steps must be a non-negative integer")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")

    def phase(self, global_step: Optional[int] = None) -> str:
        """Step is the number of completed optimizer updates; None evaluates NLL."""
        if global_step is not None and global_step < 0:
            raise ValueError("global_step must be non-negative")
        return "mse_warmup" if global_step is not None and global_step < self.mse_warmup_steps else "gaussian_nll"


@dataclass(frozen=True)
class ForceNormalizer:
    """One scalar force RMS fitted on the training split only."""

    scale: float = 1.0
    count: int = 0
    force_unit: str = "kcal/mol/angstrom"
    fit_source: str = "train"
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.scale)) or self.scale <= 0:
            raise ValueError("normalizer scale must be finite and positive")
        if self.count < 0:
            raise ValueError("normalizer count cannot be negative")

    @classmethod
    def fit(cls, force: Tensor, mask: Optional[Tensor] = None, *, force_unit: str = "kcal/mol/angstrom") -> "ForceNormalizer":
        if not isinstance(force, Tensor) or force.shape[-1] != 3:
            raise ValueError("force must be a tensor ending in width 3")
        values = force.reshape(-1, 3)
        if mask is not None:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=force.device).reshape(-1)
            if mask.numel() != values.shape[0]:
                raise ValueError("normalizer mask must cover the force leading dimensions")
            values = values[mask]
        values = values[torch.isfinite(values).all(dim=-1)]
        if values.numel() == 0:
            raise ValueError("cannot fit force normalizer with no finite valid atoms")
        rms = values.float().square().mean().sqrt().clamp_min(1e-8)
        return cls(float(rms), int(values.shape[0]), force_unit, "train")

    @classmethod
    def fit_from_samples(cls, samples: Iterable[HeavyFlowSample], *, force_unit: Optional[str] = None) -> "ForceNormalizer":
        # Keep this pass streaming.  A 500-domain chunk can contain tens of
        # thousands of frames, so retaining every force tensor just to fit one
        # scalar normalizer would defeat chunk rotation's memory boundary.
        sum_squares = 0.0
        component_count = 0
        atom_count = 0
        unit = force_unit
        for sample in samples:
            sample.validate()
            target = sample.targets
            values = target.force_current.detach().reshape(-1, 3)
            mask = target.force_mask if target.force_mask is not None else sample.condition.atom_mask
            values = values[torch.as_tensor(mask, dtype=torch.bool, device=values.device).reshape(-1)]
            values = values[torch.isfinite(values).all(dim=-1)]
            if values.numel():
                sum_squares += float(values.float().square().sum())
                component_count += int(values.numel())
                atom_count += int(values.shape[0])
            if unit is None and sample.condition.provenance is not None:
                unit = sample.condition.provenance.force_unit
        if atom_count == 0 or component_count == 0:
            raise ValueError("cannot fit force normalizer from an empty sample iterable")
        rms = math.sqrt(max(sum_squares / component_count, 1e-16))
        return cls(rms, atom_count, unit or "kcal/mol/angstrom", "train")

    @classmethod
    def fit_from_force_arrays(
        cls,
        samples: Iterable[tuple[Any, Any]],
        *,
        force_unit: str = "kcal/mol/angstrom",
    ) -> "ForceNormalizer":
        """Fit from ``(force, force_mask)`` without constructing full samples.

        The mdCATH normalizer path uses this method so that coordinates,
        residue semantics, and PLM embeddings are not read merely to compute a
        scalar force RMS.  ``force`` is ``[N,3]`` and ``force_mask`` is
        ``[N]``; masked or non-finite rows do not contribute.
        """
        sum_squares = 0.0
        component_count = 0
        atom_count = 0
        for force, mask in samples:
            values = torch.as_tensor(force)
            if values.ndim != 2 or values.shape[-1] != 3:
                raise ValueError(
                    "force arrays must have shape [N,3], "
                    f"got {tuple(values.shape)}"
                )
            valid = torch.as_tensor(mask, dtype=torch.bool, device=values.device)
            if valid.shape != (values.shape[0],):
                raise ValueError(
                    "force masks must have shape [N], "
                    f"got {tuple(valid.shape)} for {tuple(values.shape)}"
                )
            values = values[valid]
            values = values[torch.isfinite(values).all(dim=-1)]
            if values.numel():
                values = values.float()
                sum_squares += float(values.square().sum())
                component_count += int(values.numel())
                atom_count += int(values.shape[0])
        if atom_count == 0 or component_count == 0:
            raise ValueError("cannot fit force normalizer from empty force arrays")
        rms = math.sqrt(max(sum_squares / component_count, 1e-16))
        return cls(rms, atom_count, force_unit, "train")

    def transform(self, force: Tensor) -> Tensor:
        return force / force.new_tensor(self.scale)

    def inverse_transform(self, force: Tensor) -> Tensor:
        return force * force.new_tensor(self.scale)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def state_dict(self) -> dict[str, Any]:
        return self.as_dict()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ForceNormalizer":
        return cls(**{key: value[key] for key in ("scale", "count", "force_unit", "fit_source", "epsilon") if key in value})

    @classmethod
    def from_state_dict(cls, value: dict[str, Any]) -> "ForceNormalizer":
        return cls.from_dict(value)


def masked_normalized_force_mse(
    force_mean_physical: Tensor,
    target_force_physical: Tensor,
    mask: Tensor,
    normalizer: ForceNormalizer,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Component-normalized force MSE, averaging atoms then samples.

    Both inputs are in physical ``kcal/mol/angstrom`` units.  This function
    applies the scalar train-split component RMS exactly once, computes
    ``mean_xyz((mu/a - F/a)**2)``, averages valid atoms within each sample,
    and then weights each non-empty sample equally.  Non-finite valid labels,
    predictions, or an entirely empty batch are errors rather than silent
    zero-loss cases.
    """
    if force_mean_physical.shape != target_force_physical.shape or force_mean_physical.ndim != 3 or force_mean_physical.shape[-1] != 3:
        raise ValueError("force mean and target must have matching shape [B,N,3]")
    if not isinstance(normalizer, ForceNormalizer) or normalizer.force_unit != "kcal/mol/angstrom":
        raise ValueError("joint force MSE requires a kcal/mol/angstrom ForceNormalizer")
    valid = torch.as_tensor(mask, dtype=torch.bool, device=force_mean_physical.device)
    if valid.shape != force_mean_physical.shape[:2]:
        raise ValueError("force mask must have shape [B,N]")
    active = valid.any(dim=-1)
    if not bool(active.any()):
        raise ValueError("joint force batch has no valid source-frame force labels")
    with torch.autocast(device_type=force_mean_physical.device.type, enabled=False):
        mean = force_mean_physical.float()
        target = target_force_physical.to(device=mean.device, dtype=torch.float32)
        if not bool(torch.isfinite(mean[valid]).all()):
            raise FloatingPointError("force mean is non-finite on a valid force atom")
        if not bool(torch.isfinite(target[valid]).all()):
            raise ValueError("source-frame GT force is non-finite on a valid force atom")
        scale = mean.new_tensor(float(normalizer.scale))
        residual = mean / scale - target / scale
        squared_component = residual.square()
        atom_mse = squared_component.mean(dim=-1)
        counts = valid.sum(dim=-1).clamp_min(1).to(atom_mse.dtype)
        per_sample_mse = (atom_mse * valid.to(atom_mse.dtype)).sum(dim=-1) / counts
        loss = per_sample_mse[active].mean()

        atom_mae = residual.abs().mean(dim=-1)
        per_sample_mae = (atom_mae * valid.to(atom_mae.dtype)).sum(dim=-1) / counts
        mae_norm = per_sample_mae[active].mean()
        metrics = {
            "force_mse_normalized": loss.detach(),
            "force_rmse_normalized": loss.detach().sqrt(),
            "force_mae_normalized": mae_norm.detach(),
            "force_rmse_kcal_mol_angstrom": loss.detach().sqrt() * scale,
            "force_mae_kcal_mol_angstrom": mae_norm.detach() * scale,
        }
    return loss, metrics


def _check_force_shapes(force_mean: Tensor, force_logvar: Tensor, target: Tensor) -> None:
    if force_mean.shape != target.shape or force_mean.ndim != 3 or force_mean.shape[-1] != 3:
        raise ValueError("force_mean and target must both have shape [B,N,3]")
    if force_logvar.ndim != 3 or force_logvar.shape[:2] != target.shape[:2] or force_logvar.shape[-1] not in (1, 3):
        raise ValueError("force_logvar must have shape [B,N,1] or [B,N,3]")


def _safe_atom_batch(values: Tensor, mask: Tensor) -> Tensor:
    # Protein-level averaging prevents a long protein from dominating the
    # objective.  Empty proteins contribute a finite zero.
    numerator = (values * mask.to(values.dtype)).sum(dim=-1)
    denominator = mask.sum(dim=-1).clamp_min(1).to(values.dtype)
    per_protein = numerator / denominator
    active = mask.any(dim=-1)
    if active.any():
        return per_protein[active].mean()
    return values.sum() * 0.0


def heteroscedastic_force_nll(
    force_mean: Tensor,
    force_logvar: Tensor,
    target_force: Tensor,
    mask: Optional[Tensor] = None,
    *,
    normalizer: Optional[ForceNormalizer] = None,
    epsilon: float = 1e-6,
    include_constant: bool = False,
) -> Tensor:
    """Masked isotropic/per-component Gaussian NLL with atom then protein mean."""
    _check_force_shapes(force_mean, force_logvar, target_force)
    if mask is None:
        mask = torch.ones(target_force.shape[:2], dtype=torch.bool, device=target_force.device)
    else:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=target_force.device)
        if mask.shape != target_force.shape[:2]:
            raise ValueError("force mask must have shape [B,N]")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    # The head guarantees var_norm >= epsilon. No log-variance clamp is used:
    # it previously saturated every atom and removed variance-head gradients.
    # Force means, targets, and Gaussian arithmetic are kept in FP32 under AMP.
    with torch.autocast(device_type=force_mean.device.type, enabled=False):
        mean = force_mean.float()
        target = target_force.float()
        logvar = force_logvar.float()
        if normalizer is not None:
            scale = mean.new_tensor(normalizer.scale)
            mean, target = mean / scale, target / scale
            # Public logvar is physical; convert it exactly once to normalized
            # force-squared units, matching the normalized mean and target.
            logvar = logvar - 2.0 * torch.log(scale)
        variance = torch.exp(logvar)
        squared = (target - mean).square()
        if logvar.shape[-1] == 1:
            # One isotropic scalar variance with a joint xyz Gaussian score.
            per_atom = squared.sum(dim=-1) / (2.0 * variance[..., 0]) + 1.5 * logvar[..., 0]
            if include_constant:
                per_atom = per_atom + 1.5 * math.log(2.0 * math.pi)
        else:
            per_atom = (squared / (2.0 * variance)).sum(dim=-1) + 0.5 * logvar.sum(dim=-1)
            if include_constant:
                per_atom = per_atom + 1.5 * math.log(2.0 * math.pi)
    return _safe_atom_batch(per_atom, mask)


masked_heteroscedastic_gaussian_nll = heteroscedastic_force_nll
force_nll = heteroscedastic_force_nll
masked_force_nll = heteroscedastic_force_nll


def _prediction_fields(prediction: ForceDistribution | Any) -> tuple[Tensor, Tensor]:
    if isinstance(prediction, ForceDistribution):
        return prediction.force_mean, prediction.force_logvar
    for mean_name, logvar_name in (("force_mean", "force_logvar"), ("mean", "logvar")):
        if hasattr(prediction, mean_name) and hasattr(prediction, logvar_name):
            return getattr(prediction, mean_name), getattr(prediction, logvar_name)
    raise TypeError("prediction must expose force_mean/force_logvar")


def force_loss(
    prediction: ForceDistribution | Any,
    targets: HeavyFlowTargets,
    condition: HeavyFlowCondition,
    *,
    normalizer: Optional[ForceNormalizer] = None,
    config: Optional[ForceLossConfig] = None,
    global_step: Optional[int] = None,
) -> Tensor:
    """Compute the only Stage 3 training loss that consumes GT force."""
    condition.validate()
    targets.validate(condition)
    mean, logvar = _prediction_fields(prediction)
    mask = targets.force_mask if targets.force_mask is not None else condition.atom_mask
    config = config or ForceLossConfig()
    if config.phase(global_step) == "mse_warmup":
        # Match NLL's atom-then-protein reduction, averaging Cartesian components.
        # No variance dependency: unused logvar parameters receive no gradient
        # (and AdamW does not decay parameters whose gradient is None).
        dtype = torch.float32 if mean.dtype in (torch.float16, torch.bfloat16) else mean.dtype
        residual = mean.to(dtype) - targets.force_current.to(dtype)
        if normalizer is not None:
            residual = normalizer.transform(residual)
        residual = residual.masked_fill(~mask[..., None], 0.0)
        return _safe_atom_batch(residual.square().mean(dim=-1), mask)
    nll_config = dataclasses.asdict(config)
    nll_config.pop("mse_warmup_steps")
    return heteroscedastic_force_nll(
        mean, logvar, targets.force_current, mask,
        normalizer=normalizer,
        **nll_config,
    )


def loss_with_diagnostics(
    prediction: ForceDistribution | Any,
    targets: HeavyFlowTargets,
    condition: HeavyFlowCondition,
    *,
    normalizer: Optional[ForceNormalizer] = None,
    config: Optional[ForceLossConfig] = None,
) -> dict[str, Tensor]:
    mean, logvar = _prediction_fields(prediction)
    mask = targets.force_mask if targets.force_mask is not None else condition.atom_mask
    objective = force_loss(prediction, targets, condition, normalizer=normalizer, config=config)
    values = logvar.detach().float()[mask]
    return {
        "loss": objective,
        "mean_logvar": values.mean() if values.numel() else logvar.sum() * 0.0,
        "std_logvar": values.std(unbiased=False) if values.numel() else logvar.sum() * 0.0,
        "mean_abs_force": mean.detach().float()[mask].abs().mean() if bool(mask.any()) else mean.sum() * 0.0,
    }


def variance_inflation_diagnostic(
    force_mean: Tensor,
    force_logvar: Tensor,
    target_force: Tensor,
    mask: Optional[Tensor] = None,
    *,
    normalizer: Optional[ForceNormalizer] = None,
) -> dict[str, float]:
    """Report whether a lower NLL is coming mostly from variance inflation."""
    base = heteroscedastic_force_nll(force_mean, force_logvar, target_force, mask, normalizer=normalizer)
    shifted = heteroscedastic_force_nll(force_mean, force_logvar + 1.0, target_force, mask, normalizer=normalizer)
    logvar_values = force_logvar.detach().float()
    if mask is not None:
        logvar_values = logvar_values[mask]
    return {
        "nll": float(base.detach()),
        "nll_logvar_plus_one": float(shifted.detach()),
        "mean_logvar": float(logvar_values.mean()) if logvar_values.numel() else 0.0,
        "variance_inflation_worsens_nll": float(shifted > base),
    }
