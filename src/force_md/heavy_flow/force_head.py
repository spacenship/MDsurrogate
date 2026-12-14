"""Direct atom-force distribution head for Stage 3.

The head is a narrow boundary over :class:`PhysicsState`: the mean is a
channel-mixing map of polar ``1o`` atom features and the isotropic log-variance
is a scalar ``0e`` map.  It accepts no coordinates, target, or teacher input.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .physics_types import PhysicsState

__all__ = ["ForceDistribution", "ForceHeadOutput", "AtomForceDistribution", "ForceHead", "AtomForceHead"]


@dataclass(frozen=True)
class ForceDistribution:
    """Dense per-atom output: mean ``[B,N,3]`` and logvar ``[B,N,1]``."""

    force_mean: Tensor
    force_logvar: Tensor
    state: Optional[PhysicsState] = None

    @property
    def mean(self) -> Tensor:
        return self.force_mean

    @property
    def logvar(self) -> Tensor:
        return self.force_logvar

    def validate(self) -> None:
        if not isinstance(self.force_mean, Tensor) or not isinstance(self.force_logvar, Tensor):
            raise ValueError("force distribution fields must be tensors")
        if self.force_mean.ndim != 3 or self.force_mean.shape[-1] != 3:
            raise ValueError("force_mean must have shape [B,N,3]")
        if self.force_logvar.ndim != 3 or self.force_logvar.shape[:2] != self.force_mean.shape[:2]:
            raise ValueError("force_logvar must have shape [B,N,1] or [B,N,3]")
        if self.force_logvar.shape[-1] not in (1, 3):
            raise ValueError("force_logvar must have one isotropic or three component channels")


ForceHeadOutput = ForceDistribution
AtomForceDistribution = ForceDistribution


class ForceHead(nn.Module):
    """Read a PhysicsState into a physical mean and isotropic log-variance.

    The variance branch predicts a variance normalized by the train-only force
    RMS.  ``ForceDistribution.force_logvar`` remains in physical force units
    (kcal/mol/angstrom squared in log space) for the Stage 4 handoff.
    """

    def __init__(
        self,
        scalar_dim: int,
        *,
        vector_channels: int = 1,
        predict_force_mean: bool = True,
        predict_isotropic_force_variance: bool = True,
        force_scale: float = 1.0,
        variance_floor: float = 1e-6,
        initial_variance: float = 1.0,
        variance_init_std: float = 1e-3,
    ):
        super().__init__()
        if scalar_dim < 1 or vector_channels < 1:
            raise ValueError("scalar_dim and vector_channels must be positive")
        if not predict_force_mean or not predict_isotropic_force_variance:
            raise ValueError("Stage 3 requires force mean and isotropic variance outputs")
        if not math.isfinite(force_scale) or force_scale <= 0:
            raise ValueError("force_scale must be finite and positive")
        if not math.isfinite(variance_floor) or variance_floor <= 0:
            raise ValueError("variance_floor must be finite and positive")
        if not math.isfinite(initial_variance) or initial_variance <= variance_floor:
            raise ValueError("initial_variance must be finite and greater than variance_floor")
        if not math.isfinite(variance_init_std) or variance_init_std <= 0:
            raise ValueError("variance_init_std must be finite and positive")
        self.scalar_dim = int(scalar_dim)
        self.vector_channels = int(vector_channels)
        self.predict_force_mean = bool(predict_force_mean)
        self.predict_isotropic_force_variance = bool(predict_isotropic_force_variance)
        self.variance_parameterization = "normalized_softplus_v1"
        self.variance_init_std = float(variance_init_std)
        self.register_buffer("force_scale", torch.tensor(float(force_scale), dtype=torch.float32))
        self.register_buffer("variance_floor", torch.tensor(float(variance_floor), dtype=torch.float32))
        self.variance_norm = nn.LayerNorm(self.scalar_dim)
        # Polar vector channels are mixed into one polar output.  There is no
        # Cartesian bias or scalar-to-vector shortcut.
        self.vector_weight = nn.Parameter(torch.empty(self.vector_channels))
        nn.init.normal_(self.vector_weight, mean=0.0, std=self.vector_channels ** -0.5)
        # Keep this state-dict name so migration reports can explicitly identify
        # and omit the old raw-logvar parameters. Their old semantic meaning is
        # incompatible with the normalized-variance output below.
        self.logvar = nn.Linear(self.scalar_dim, 1)
        nn.init.normal_(self.logvar.weight, mean=0.0, std=self.variance_init_std)
        target = float(initial_variance - variance_floor)
        # Stable inverse softplus: log(expm1(x)) for small x, approximately x
        # for large x.  The configured default starts at normalized variance 1.
        inverse_softplus = target + math.log(-math.expm1(-target))
        nn.init.constant_(self.logvar.bias, inverse_softplus)

    def variance_components(self, atom_scalar: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return ``raw, var_norm, logvar_norm, logvar_physical`` in FP32.

        Normalization is per atom over scalar channels.  Disabling autocast
        here prevents reduced-precision softplus/log from changing the
        variance contract; gradients still flow to the module parameters.
        """
        if atom_scalar.shape[-1] != self.scalar_dim:
            raise ValueError("atom_scalar shape disagrees with ForceHead scalar_dim")
        device_type = atom_scalar.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            scalar = atom_scalar.float()
            normalized = self.variance_norm(scalar)
            raw = F.linear(normalized, self.logvar.weight.float(), self.logvar.bias.float())
            floor = self.variance_floor.float().to(device=raw.device)
            scale = self.force_scale.float().to(device=raw.device)
            var_norm = F.softplus(raw) + floor
            logvar_norm = torch.log(var_norm)
            logvar_physical = logvar_norm + 2.0 * torch.log(scale)
        return raw, var_norm, logvar_norm, logvar_physical

    def _mean(self, vector: Tensor, *, dense: bool) -> Tensor:
        if dense:
            if vector.ndim == 3 and vector.shape[-1] == 3:
                return vector * self.vector_weight[0]
            if vector.ndim == 4 and vector.shape[2:] == (self.vector_channels, 3):
                return torch.einsum("bnvc,v->bnc", vector, self.vector_weight)
            raise ValueError("dense atom_vector must be [B,N,3] or [B,N,V,3]")
        if vector.ndim == 2 and vector.shape[-1] == 3:
            if self.vector_channels != 1:
                raise ValueError("a packed [M,3] vector requires vector_channels=1")
            return vector * self.vector_weight[0]
        if vector.ndim == 3 and vector.shape[1:] == (self.vector_channels, 3):
            return torch.einsum("mvc,v->mc", vector, self.vector_weight)
        raise ValueError("packed atom_vector must be [M,3] or [M,V,3]")

    def _dense_from_packed(self, value: Tensor, state: PhysicsState) -> Tensor:
        if state.atom_batch is None or state.atom_local is None:
            raise ValueError("packed PhysicsState requires atom_batch/atom_local for dense outputs")
        if state.batch_size is None or state.max_atoms is None:
            raise ValueError("packed PhysicsState requires batch_size/max_atoms for dense outputs")
        dense = value.new_zeros((state.batch_size, state.max_atoms) + tuple(value.shape[1:]))
        dense[state.atom_batch, state.atom_local] = value
        return dense

    def mean_from_state(self, state: PhysicsState) -> Tensor:
        """Return the physical force mean without evaluating variance layers."""
        if not isinstance(state, PhysicsState):
            raise TypeError("ForceHead.mean_from_state accepts only PhysicsState")
        state.validate()
        mean = self._mean(state.atom_vector, dense=state.atom_scalar.ndim == 3)
        if state.atom_scalar.shape[-1] != self.scalar_dim:
            raise ValueError("atom_scalar shape disagrees with ForceHead scalar_dim")
        if state.atom_scalar.ndim != 3:
            mean = self._dense_from_packed(mean, state)
        return mean

    def forward(self, state: PhysicsState) -> ForceDistribution:
        """Return dense ``[B,N,3]`` mean and ``[B,N,1]`` log-variance."""
        if not isinstance(state, PhysicsState):
            raise TypeError("ForceHead.forward accepts only PhysicsState")
        state.validate()
        dense = state.atom_scalar.ndim == 3
        mean = self.mean_from_state(state)
        _, _, _, logvar = self.variance_components(state.atom_scalar)
        if not dense:
            logvar = self._dense_from_packed(logvar, state)
        result = ForceDistribution(mean, logvar, state)
        result.validate()
        return result


AtomForceHead = ForceHead
