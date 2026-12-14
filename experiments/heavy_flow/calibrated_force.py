"""Experimental force head/loss. Production Stage 3 files are unchanged.

Mean and public log variance retain physical units. Internally the variance
is relative to the checkpoint's train-only force RMS squared. Use this module's
NLL: the production loss would reintroduce the physical-logvar hard clamp.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from force_md.heavy_flow.force_head import ForceHead, ForceDistribution


class CalibratedForceHead(ForceHead):
    def __init__(self, scalar_dim: int, *, vector_channels: int, force_scale: float,
                 variance_floor: float = 1e-4):
        if not math.isfinite(force_scale) or force_scale <= 0:
            raise ValueError('force_scale must be finite and positive')
        if not 0 < variance_floor < 1:
            raise ValueError('variance_floor must be between zero and one')
        super().__init__(scalar_dim, vector_channels=vector_channels)
        self.register_buffer('force_scale', torch.tensor(force_scale, dtype=torch.float32))
        self.register_buffer('variance_floor', torch.tensor(variance_floor, dtype=torch.float32))
        self.scalar_norm = nn.LayerNorm(scalar_dim, elementwise_affine=False)
        nn.init.zeros_(self.logvar.weight)
        nn.init.constant_(self.logvar.bias, math.log(math.expm1(1 - variance_floor)))

    def normalized_variance(self, raw):
        # No upper clipping; derivative remains available for large positive raw.
        return F.softplus(raw.float()) + self.variance_floor

    def forward(self, state):
        state.validate()
        dense = state.atom_scalar.ndim == 3
        mean = self._mean(state.atom_vector, dense=dense)
        raw = self.logvar(self.scalar_norm(state.atom_scalar.float()))
        logvar = self.normalized_variance(raw).log() + 2 * self.force_scale.log()
        if not dense:
            mean = self._dense_from_packed(mean, state)
            logvar = self._dense_from_packed(logvar, state)
        result = ForceDistribution(mean, logvar, state)
        result.validate()
        return result


def valid_mask(sample):
    mask = sample.condition.atom_mask.bool()
    if sample.targets.force_mask is not None:
        mask = mask & sample.targets.force_mask.bool()
    return mask


def normalized_fields(prediction, sample, scale):
    """Select valid atoms before arithmetic (masked NaNs must not contaminate loss)."""
    mask = valid_mask(sample)
    for batch in range(mask.shape[0]):
        active = mask[batch]
        if not bool(active.any()):
            continue
        residual = (prediction.force_mean[batch, active].float()
                    - sample.targets.force_current[batch, active].float()) / scale
        logvar = prediction.force_logvar[batch, active].float() - 2 * math.log(scale)
        yield residual, logvar


def calibrated_objective(prediction, sample, scale, *, mse_only=False):
    """Atom mean then protein mean; xyz-summed NLL, no Gaussian constant/clamp."""
    terms = []
    for residual, logvar in normalized_fields(prediction, sample, scale):
        if mse_only:
            terms.append(residual.square().mean())
        else:
            variance = logvar.exp()
            terms.append((0.5 * (residual.square() / variance).sum(-1)
                          + 0.5 * logvar.expand_as(residual).sum(-1)).mean())
    if not terms:
        raise ValueError('batch has no valid force labels')
    return torch.stack(terms).mean()


def force_diagnostics(prediction, sample, scale):
    """Metrics for one protein/frame; coverage is marginal Cartesian coverage."""
    fields = list(normalized_fields(prediction, sample, scale))
    if len(fields) != 1:
        raise ValueError('diagnostics expects exactly one active protein')
    residual, logvar = fields[0]
    variance = logvar.exp().expand_as(residual)
    z = residual / variance.sqrt()
    mask = valid_mask(sample)
    y = sample.targets.force_current[mask].float()
    mu = prediction.force_mean[mask].float()
    mse = residual.square().mean() * scale**2
    zero_mse = y.square().mean()
    quadratic = 0.5 * (residual.square() / variance).sum(-1).mean()
    log_term = 0.5 * logvar.expand_as(residual).sum(-1).mean()
    return {k: float(v.detach()) for k, v in {
        'mse': mse, 'rmse': mse.sqrt(), 'mae': residual.abs().mean() * scale,
        'zero_mse': zero_mse, 'mse_ratio_zero': mse / zero_mse,
        'cosine': F.cosine_similarity(mu, y, dim=-1).mean(),
        'nll': quadratic + log_term, 'nll_quadratic': quadratic,
        'nll_logvar': log_term, 'z_mean': z.mean(), 'z2_mean': z.square().mean(),
        'coverage_68': (z.abs() <= 1).float().mean(),
        'coverage_95': (z.abs() <= 1.95996398454).float().mean(),
        'sigma_rms': (variance.mean() * scale**2).sqrt(),
        'normalized_variance_mean': variance.mean(),
        'physical_logvar_min': prediction.force_logvar[mask].min(),
        'physical_logvar_max': prediction.force_logvar[mask].max(),
    }.items()}


_FROZEN_ESMC_PREFIX = 'context_encoder.geometry_encoder.sequence_encoder.backend.'


def save_experiment(path, model, *, config, metadata, optimizer, step):
    """Store complete upstream + experimental head, omitting only frozen ESM-C.

    The local ESM-C model and strict embedding cache in config remain required;
    the mutable production latest checkpoint is NOT required to reload this file.
    """
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()
             if not k.startswith(_FROZEN_ESMC_PREFIX)}
    torch.save({'stage': 'experimental_calibrated_force_v1', 'config': config,
                'metadata': metadata, 'model_state_without_frozen_esmc': state,
                'optimizer_state': optimizer.state_dict(), 'step': step}, path)


def load_experiment(path, *, device='cpu'):
    from experiments.heavy_flow.train_physics import build_stage3_model
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('stage') != 'experimental_calibrated_force_v1':
        raise ValueError('not a calibrated-force experiment checkpoint')
    model = build_stage3_model(payload['config'], device=device)
    old = model.force_head
    model.force_head = CalibratedForceHead(old.scalar_dim, vector_channels=old.vector_channels,
        force_scale=payload['metadata']['normalizer']['scale']).to(device)
    state = payload['model_state_without_frozen_esmc']
    expected = {k for k in model.state_dict() if not k.startswith(_FROZEN_ESMC_PREFIX)}
    if set(state) != expected:
        raise ValueError('experimental checkpoint model keys differ')
    model.load_state_dict(state, strict=False)  # only locally loaded frozen ESM-C is omitted
    return model.eval(), payload
