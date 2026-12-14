"""Force-free sequence/geometry conditioned Cartesian rectified flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

from .context_encoder import HeavyFlowContextEncoder
from .flow_decoder import FlowDecoder
from .flow_types import FlowAtomTopology
from .rectified_flow import sample_flow_base
from .solver import integrate_flow
from .types import HeavyFlowCondition

__all__ = ["SeqGeoFlowContext", "SeqGeoFlowOnlyModel"]


@dataclass(frozen=True)
class SeqGeoFlowContext:
    """The complete decoder condition, with no physics or force fields."""

    atom_context: Tensor
    residue_context: Tensor
    atom_topology: FlowAtomTopology
    temperature: Tensor
    lag: Tensor
    current_positions: Tensor


class SeqGeoFlowOnlyModel(nn.Module):
    """Predict future Cartesian flow from sequence and geometry alone.

    The registered model contains only the sequence/geometry context encoder
    and a flow decoder constructed with ``use_physics_conditioning=False``.
    There is no physics predictor, force head, force adapter, or force loss
    interface in this class.
    """

    def __init__(
        self,
        context_encoder: HeavyFlowContextEncoder,
        decoder: FlowDecoder,
        *,
        sigma_scale: float = 0.1,
        remove_center_of_mass_noise: bool = True,
    ):
        super().__init__()
        if decoder.config.use_physics_conditioning:
            raise ValueError("SeqGeoFlowOnlyModel requires physics conditioning to be disabled")
        if sigma_scale < 0:
            raise ValueError("sigma_scale must be non-negative")
        self.context_encoder = context_encoder
        self.decoder = decoder
        self.sigma_scale = float(sigma_scale)
        self.remove_center_of_mass_noise = bool(remove_center_of_mass_noise)

    @property
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def encode_condition(self, condition: HeavyFlowCondition) -> SeqGeoFlowContext:
        """Encode only the source sequence/history and fixed atom topology."""
        condition.validate()
        context = self.context_encoder(condition)
        topology = FlowAtomTopology.from_graph(
            context.geometry.graph,
            atom_mask=condition.atom_mask,
            atom_to_residue=condition.atom_to_residue,
            atom_type=condition.atom_type,
            atom_name=condition.atom_name,
            residue_mask=condition.residue_mask,
            chain_break=condition.chain_break,
            spatial_cutoff_angstrom=self.decoder.config.spatial_cutoff_angstrom,
            max_spatial_neighbors=self.decoder.config.max_spatial_neighbors,
        )
        return SeqGeoFlowContext(
            atom_context=context.atom_context.atom_features,
            residue_context=context.residue_context.joint_scalar,
            atom_topology=topology,
            temperature=condition.temperature,
            lag=condition.lag,
            current_positions=condition.current_positions,
        )

    def velocity(
        self,
        context: SeqGeoFlowContext,
        x_s: Tensor,
        flow_time: Tensor,
        *,
        recompute_spatial: bool = True,
    ) -> Tensor:
        return self.decoder(
            x_s,
            flow_time,
            context.atom_context,
            context.residue_context,
            None,
            context.atom_topology,
            context.temperature,
            context.lag,
            recompute_spatial=recompute_spatial,
        )

    def forward(
        self,
        condition: HeavyFlowCondition | SeqGeoFlowContext,
        x_s: Tensor,
        flow_time: Tensor,
    ) -> Tensor:
        context = condition if isinstance(condition, SeqGeoFlowContext) else self.encode_condition(condition)
        return self.velocity(context, x_s, flow_time)

    @torch.no_grad()
    def sample(
        self,
        condition: HeavyFlowCondition | SeqGeoFlowContext,
        *,
        num_samples: int = 1,
        seed: Optional[int] = None,
        solver: str = "heun",
        steps: int = 20,
    ) -> Tensor:
        """Generate ``[K,B,N,3]`` coordinates without force conditioning."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        context = condition if isinstance(condition, SeqGeoFlowContext) else self.encode_condition(condition)
        device = context.current_positions.device
        generator = torch.Generator(device=device) if seed is not None else None
        if generator is not None:
            generator.manual_seed(int(seed))
        outputs = []
        for _ in range(num_samples):
            x0, _, _ = sample_flow_base(
                context.current_positions,
                atom_mask=context.atom_topology.atom_mask,
                lag=context.lag,
                sigma_scale=self.sigma_scale,
                remove_center_of_mass=self.remove_center_of_mass_noise,
                generator=generator,
            )
            self.decoder.reset_graph_cache()
            def velocity_fn(x: Tensor, time: Tensor, recompute: bool) -> Tensor:
                return self.velocity(context, x, time, recompute_spatial=recompute)
            outputs.append(
                integrate_flow(
                    x0,
                    velocity_fn,
                    solver=solver,
                    steps=steps,
                    spatial_recompute_every=self.decoder.config.spatial_recompute_every,
                )
            )
        return torch.stack(outputs, dim=0)
