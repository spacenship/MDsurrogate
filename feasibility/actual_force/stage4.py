"""Stage 4 adapter: frozen Stage 0--3G plus trainable Stage 3F/RF decoder.

The public object in this module is deliberately smaller than the legacy
``FlowConditionBundle``.  ``ConditionBus`` contains the geometry context and
the fused Stage 3F atom/pair latents, but no predicted force mean or
log-variance.  The existing :class:`~force_md.heavy_flow.flow_decoder.FlowDecoder`
and :func:`~force_md.heavy_flow.solver.integrate_flow` are still used for the
Cartesian rectified-flow field and Heun sampling.

Future coordinates are accepted only by :func:`rectified_flow_train_step` to
construct the RF target.  They are never passed to the geometry adapter,
Stage 3F, the condition bus, or the decoder.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from e3nn import o3
from torch import Tensor, nn

from force_md.heavy_flow.checkpoint import finite_optimizer_gradients
from force_md.heavy_flow.flow_decoder import FlowDecoder
from force_md.heavy_flow.flow_types import FlowAtomTopology
from force_md.heavy_flow.geometry_losses import GeometryLossConfig, combined_flow_loss, compute_geometry_regularization
from force_md.heavy_flow.rectified_flow import (
    build_flow_path,
    endpoint_from_velocity,
    rectified_flow_loss,
    sample_flow_base,
)
from force_md.heavy_flow.solver import integrate_flow
from force_md.heavy_flow.physics_types import PhysicsState

from .contracts import ActualForceBatch, AtomPacking
from .stage3f import ConditionLatents, Stage3FModel, force_input_for_mode
from .stage3g import ATOM_LATENT_IRREPS, PAIR_LATENT_IRREPS
from .upstream import FrozenGeometryAdapter, GeometryCondition

__all__ = [
    "STAGE4_VERSION", "STAGE4_ARMS", "Stage4Config", "ConditionBus",
    "Stage4RNGStreams", "Stage4Model", "ActualForceStage4", "build_condition_bus",
    "rectified_flow_train_step", "sample_stage4", "stage4_state_hash",
    "save_stage4_checkpoint", "load_stage4_checkpoint", "ChunkProgress",
]


STAGE4_VERSION = "actual_force_stage4_rf_v1"
STAGE4_ARMS = ("geo", "zero", "actual", "shuffled")


@dataclass(frozen=True)
class Stage4Config:
    """Shared experiment settings; all four arms use one configuration."""

    arms: tuple[str, ...] = STAGE4_ARMS
    geometry_scale: float = 1.0
    sigma_scale: float = 0.1
    remove_center_of_mass_noise: bool = True
    solver: str = "heun"
    sampling_steps: int = 20
    pilot_num_samples: int = 16
    chunk_size_domains: int = 500
    freeze_upstream: bool = True
    predicted_force_legacy_opt_in: bool = False

    def __post_init__(self) -> None:
        arms = tuple(self.arms)
        if arms != STAGE4_ARMS or len(set(arms)) != len(arms):
            raise ValueError(f"Stage 4 requires the common arm order {STAGE4_ARMS}")
        if self.geometry_scale < 0 or self.sigma_scale < 0:
            raise ValueError("geometry_scale and sigma_scale must be non-negative")
        if self.solver.lower() != "heun":
            raise ValueError("Stage 4 sampling must use the existing Heun sampler")
        if self.sampling_steps < 1 or self.pilot_num_samples < 1 or self.chunk_size_domains < 1:
            raise ValueError("sampling, pilot, and chunk budgets must be positive")
        if not self.freeze_upstream:
            raise ValueError("Stage 4 freezes Stage 0--3G upstream modules")
        if self.predicted_force_legacy_opt_in:
            raise ValueError("predicted-force legacy conditioning is opt-in only and is not in this adapter")


def _packed_index_for_pairs(pair_ids: Tensor, packing: AtomPacking) -> Tensor:
    if pair_ids.ndim != 2 or pair_ids.shape[-1] != 3:
        raise ValueError("pair IDs must be [E,3] as (batch,src_atom,dst_atom)")
    if pair_ids.dtype != torch.long:
        raise ValueError("pair IDs must use torch.long")
    if pair_ids.device != packing.index.device:
        raise ValueError("pair IDs and atom packing must be on the same device")
    if pair_ids.numel() == 0:
        return pair_ids.new_empty((2, 0))
    batch, source, destination = pair_ids.unbind(dim=-1)
    if (batch < 0).any() or (batch >= packing.index.shape[0]).any():
        raise ValueError("pair batch ID is outside the atom packing")
    if (source < 0).any() or (destination < 0).any():
        raise ValueError("pair endpoint ID is negative")
    if (source >= packing.index.shape[1]).any() or (destination >= packing.index.shape[1]).any():
        raise ValueError("pair endpoint ID is outside the atom packing")
    src = packing.index[batch, source]
    dst = packing.index[batch, destination]
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("pair endpoint points to padded atom")
    return torch.stack((src, dst), dim=0)


def _physics_state_from_condition(latents: ConditionLatents) -> PhysicsState:
    """Convert the fused fixed-current latent into the decoder's typed state."""
    if latents.atom_irreps != ATOM_LATENT_IRREPS or latents.pair_irreps != PAIR_LATENT_IRREPS:
        raise ValueError("Stage 4 requires the fixed Stage 3F irreps")
    atom = latents.atom_latent
    scalar = atom[:, :64]
    vector = atom[:, 64:64 + 8 * 3].reshape(-1, 8, 3)
    axial = atom[:, 64 + 8 * 3:].reshape(-1, 4, 3)
    edge_index = _packed_index_for_pairs(latents.pair_edge_index, latents.atom_packing)
    state = PhysicsState(
        atom_scalar=scalar,
        atom_vector=vector,
        atom_axial=axial,
        edge_scalar=latents.pair_latent,
        atom_batch=latents.atom_batch,
        atom_local=latents.atom_local,
        atom_mask=latents.atom_mask,
        edge_index=edge_index,
        edge_kind=latents.pair_edge_kind,
        bond_type=latents.pair_bond_type,
        edge_mask=latents.pair_mask,
        batch_size=latents.atom_mask.shape[0],
        max_atoms=latents.atom_mask.shape[1],
    )
    state.validate()
    return state


@dataclass(frozen=True)
class ConditionBus:
    """Target-free Stage 4 conditioning bus.

    ``geometry_atom`` is ``G_t`` (dense or packed Stage 1/2 output),
    ``residue_context`` is ``C_res``, and ``z_cond_*`` are the Stage 3F fused
    current-graph latents.  Pair rows retain stable directed IDs and an
    availability mask; the decoder is free to add new ``X_s`` spatial edges.
    """

    geometry_atom: Tensor
    residue_context: Tensor
    z_cond_atom: Tensor
    z_cond_pair: Tensor
    pair_edge_index: Tensor
    pair_edge_kind: Tensor
    pair_bond_type: Tensor
    pair_available: Tensor
    atom_batch: Tensor
    atom_local: Tensor
    atom_mask: Tensor
    atom_packing: AtomPacking
    atom_topology: FlowAtomTopology
    physics_state: PhysicsState
    temperature: Tensor
    lag: Tensor
    current_positions: Tensor
    arm: str

    @property
    def z_cond_atom_irreps(self) -> o3.Irreps:
        return ATOM_LATENT_IRREPS

    @property
    def z_cond_pair_irreps(self) -> o3.Irreps:
        return PAIR_LATENT_IRREPS

    def validate(self) -> None:
        if self.arm not in STAGE4_ARMS:
            raise ValueError("invalid Stage 4 arm")
        b, n = self.atom_mask.shape
        self.atom_packing.validate(self.atom_mask)
        if self.geometry_atom.ndim == 2:
            if self.geometry_atom.shape[0] != self.atom_batch.shape[0]:
                raise ValueError("packed G_t does not follow the canonical atom packing")
        elif self.geometry_atom.ndim == 3:
            if self.geometry_atom.shape[:2] != (b, n):
                raise ValueError("dense G_t must be [B,N,D]")
        else:
            raise ValueError("G_t must be packed [M,D] or dense [B,N,D]")
        if self.residue_context.ndim != 3 or self.residue_context.shape[0] != b:
            raise ValueError("C_res must be [B,L,D]")
        if self.z_cond_atom.shape != (self.atom_batch.shape[0], ATOM_LATENT_IRREPS.dim):
            raise ValueError("z_cond_atom must be packed [M,100]")
        e = self.z_cond_pair.shape[0]
        if self.z_cond_pair.shape != (e, PAIR_LATENT_IRREPS.dim):
            raise ValueError("z_cond_pair must be [E,32]")
        if self.pair_edge_index.shape != (e, 3):
            raise ValueError("pair IDs must be [E,3]")
        for value, name in ((self.pair_edge_kind, "pair_edge_kind"), (self.pair_bond_type, "pair_bond_type"),
                            (self.pair_available, "pair_available")):
            if value.shape != (e,):
                raise ValueError(f"{name} must align with z_cond_pair")
        if self.pair_available.dtype != torch.bool:
            raise ValueError("pair_available must be bool")
        if (self.physics_state.edge_index is None or self.physics_state.edge_kind is None
                or self.physics_state.bond_type is None or self.physics_state.edge_mask is None
                or self.physics_state.atom_batch is None or self.physics_state.atom_local is None):
            raise ValueError("Stage 4 PhysicsState must carry complete packed edge and atom mappings")
        packed_edges = _packed_index_for_pairs(self.pair_edge_index, self.atom_packing)
        if not torch.equal(packed_edges, self.physics_state.edge_index):
            raise ValueError("pair IDs and PhysicsState edge endpoints use different packed rows")
        if not torch.equal(self.pair_edge_kind, self.physics_state.edge_kind):
            raise ValueError("pair edge kinds disagree with PhysicsState")
        if not torch.equal(self.pair_bond_type, self.physics_state.bond_type):
            raise ValueError("pair bond types disagree with PhysicsState")
        if not torch.equal(self.pair_available, self.physics_state.edge_mask):
            raise ValueError("pair availability disagrees with PhysicsState edge mask")
        if not torch.equal(self.atom_batch, self.physics_state.atom_batch) or not torch.equal(self.atom_local, self.physics_state.atom_local):
            raise ValueError("condition atom mapping disagrees with PhysicsState mapping")
        if self.current_positions.shape != (b, n, 3):
            raise ValueError("current_positions must be [B,N,3]")
        if self.temperature.shape != (b,) or self.lag.shape != (b,):
            raise ValueError("temperature and lag must be [B]")
        if self.physics_state.force_mean is not None or self.physics_state.force_logvar is not None:
            raise ValueError("predicted mu/logvar are not part of the Stage 4 main condition bus")
        self.physics_state.validate()
        if not torch.isfinite(self.z_cond_atom).all() or not torch.isfinite(self.z_cond_pair).all():
            raise ValueError("condition bus contains non-finite Stage 3F latents")

    def to(self, device: torch.device | str) -> "ConditionBus":
        values = {
            name: (getattr(self, name).to(device) if isinstance(getattr(self, name), Tensor)
                   else getattr(self, name))
            for name in self.__dataclass_fields__
        }
        values["atom_packing"] = replace(
            self.atom_packing,
            index=self.atom_packing.index.to(device),
            batch=self.atom_packing.batch.to(device),
            local_atom=self.atom_packing.local_atom.to(device),
        )
        values["atom_topology"] = self.atom_topology.to(device)
        values["physics_state"] = self.physics_state.to(device)
        result = replace(self, **values)
        result.validate()
        return result


def build_condition_bus(
    geometry_adapter: FrozenGeometryAdapter,
    stage3f: Stage3FModel,
    batch: ActualForceBatch,
    *,
    arm: str,
    geometry_latents: Optional[Any] = None,
) -> ConditionBus:
    """Encode a target-free condition for one arm."""
    if arm not in STAGE4_ARMS:
        raise ValueError(f"arm must be one of {STAGE4_ARMS}")
    batch.validate()  # raw-force integrity is checked before any control overlay
    geometry: GeometryCondition = geometry_adapter(batch)
    selected = None if arm == "geo" else force_input_for_mode(batch, arm)
    fused = stage3f(
        geometry,
        selected,
        geometry_latents=geometry_latents,
        mode=arm,
        force_enabled=arm != "geo",
    )
    topology = FlowAtomTopology.from_graph(
        geometry.graph,
        atom_mask=batch.atom_mask,
        atom_to_residue=batch.sample.condition.atom_to_residue,
        atom_type=batch.sample.condition.atom_type,
        atom_name=batch.sample.condition.atom_name,
        residue_mask=batch.sample.condition.residue_mask,
        chain_break=batch.sample.condition.chain_break,
        # The predictor config owns the representation widths, while graph
        # construction limits live on the frozen backbone graph config.  Do
        # not reach through the predictor here: that config intentionally does
        # not duplicate graph-neighbour settings.
        spatial_cutoff_angstrom=geometry_adapter.backbone.graph_config.spatial_cutoff_angstrom,
        max_spatial_neighbors=geometry_adapter.backbone.graph_config.max_spatial_neighbors,
    )
    state = _physics_state_from_condition(fused)
    bus = ConditionBus(
        geometry_atom=geometry.local_atom_features,
        residue_context=geometry.residue_context,
        z_cond_atom=fused.z_cond_atom,
        z_cond_pair=fused.z_cond_pair,
        pair_edge_index=fused.pair_edge_index,
        pair_edge_kind=fused.pair_edge_kind,
        pair_bond_type=fused.pair_bond_type,
        pair_available=fused.pair_mask,
        atom_batch=fused.atom_batch,
        atom_local=fused.atom_local,
        atom_mask=fused.atom_mask,
        atom_packing=fused.atom_packing,
        atom_topology=topology,
        physics_state=state,
        temperature=geometry.temperature,
        lag=geometry.lag,
        current_positions=batch.sample.condition.current_positions,
        arm=arm,
    )
    bus.validate()
    return bus


class Stage4Model(nn.Module):
    """Frozen geometry/Stage3G + trainable Stage3F/fusion + existing decoder."""

    def __init__(
        self,
        geometry_adapter: FrozenGeometryAdapter,
        stage3f: Stage3FModel,
        decoder: FlowDecoder,
        *,
        config: Optional[Stage4Config] = None,
    ):
        super().__init__()
        self.geometry_adapter = geometry_adapter
        self.stage3f = stage3f
        self.decoder = decoder
        self.config = config or Stage4Config()
        if decoder.physics_scalar_dim != 64 or decoder.physics_vector_channels != 8 or decoder.physics_axial_channels != 4:
            raise ValueError("Stage 4 decoder physics widths must match the Stage 3F contract")
        if decoder.physics_pair_dim != PAIR_LATENT_IRREPS.dim:
            raise ValueError("Stage 4 decoder pair width must be 32")
        self._freeze_upstream()

    def _freeze_upstream(self) -> None:
        self.geometry_adapter.eval()
        self.stage3f.geometry_trunk.eval()
        for module in (self.geometry_adapter, self.stage3f.geometry_trunk):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "Stage4Model":  # type: ignore[override]
        super().train(mode)
        self._freeze_upstream()
        self.stage3f.force_encoder.train(mode)
        self.stage3f.fusion.train(mode)
        self.decoder.train(mode)
        return self

    @property
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    @property
    def upstream_is_frozen(self) -> bool:
        return all(not p.requires_grad for module in (self.geometry_adapter, self.stage3f.geometry_trunk) for p in module.parameters())

    def encode_condition(self, batch: ActualForceBatch, *, arm: str = "actual") -> ConditionBus:
        # GeometryAdapter is explicitly no-grad.  Stage3F's frozen trunk is
        # also no-grad, while its force encoder/fusion remain differentiable.
        with torch.no_grad():
            geometry = self.geometry_adapter(batch)
        selected = None if arm == "geo" else force_input_for_mode(batch, arm)
        with torch.no_grad():
            geometry_latents = self.stage3f.geometry_trunk(geometry)
        return build_condition_bus(
            self.geometry_adapter, self.stage3f, batch, arm=arm,
            geometry_latents=geometry_latents,
        )

    def velocity(self, bus: ConditionBus, x_s: Tensor, flow_time: Tensor, *, recompute_spatial: bool = True) -> Tensor:
        bus.validate()
        return self.decoder(
            x_s, flow_time, bus.geometry_atom, bus.residue_context, bus.physics_state,
            bus.atom_topology, bus.temperature, bus.lag,
            recompute_spatial=recompute_spatial,
        )

    def forward(self, bus: ConditionBus, x_s: Tensor, flow_time: Tensor) -> Tensor:
        return self.velocity(bus, x_s, flow_time)

    @torch.no_grad()
    def sample(
        self,
        bus: ConditionBus,
        *,
        num_samples: int = 1,
        seed: Optional[int] = None,
        steps: Optional[int] = None,
    ) -> Tensor:
        return sample_stage4(self, bus, num_samples=num_samples, seed=seed, steps=steps)


ActualForceStage4 = Stage4Model


def _generator(device: torch.device, seed: Optional[int]) -> Optional[torch.Generator]:
    if seed is None:
        return None
    try:
        result = torch.Generator(device=device)
    except (RuntimeError, TypeError):
        result = torch.Generator()
    result.manual_seed(int(seed))
    return result


@torch.no_grad()
def sample_stage4(
    model: Stage4Model,
    bus: ConditionBus,
    *,
    num_samples: int = 1,
    seed: Optional[int] = None,
    steps: Optional[int] = None,
) -> Tensor:
    """Sample with one fixed bus per sample and the existing Heun solver."""
    bus.validate()
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    steps = model.config.sampling_steps if steps is None else int(steps)
    if steps < 1:
        raise ValueError("steps must be positive")
    generator = _generator(bus.current_positions.device, seed)
    result: list[Tensor] = []
    model.eval()
    for _ in range(num_samples):
        x0, _, _ = sample_flow_base(
            bus.current_positions, atom_mask=bus.atom_mask, lag=bus.lag,
            sigma_scale=model.config.sigma_scale,
            remove_center_of_mass=model.config.remove_center_of_mass_noise,
            generator=generator,
        )
        model.decoder.reset_graph_cache()

        def velocity_fn(x: Tensor, time: Tensor, refresh: bool) -> Tensor:
            return model.velocity(bus, x, time, recompute_spatial=refresh)

        result.append(integrate_flow(x0, velocity_fn, solver=model.config.solver, steps=steps))
    return torch.stack(result, dim=0)


def rectified_flow_train_step(
    model: Stage4Model,
    batch: ActualForceBatch,
    optimizer: torch.optim.Optimizer,
    *,
    arm: str,
    flow_time: Optional[Tensor] = None,
    noise: Optional[Tensor] = None,
    seed: Optional[int] = None,
    rng_streams: Optional[Stage4RNGStreams] = None,
    geometry_config: Optional[GeometryLossConfig] = None,
    geometry_scale: Optional[float] = None,
) -> dict[str, float]:
    """One bounded RF update; target is used only to build the path/loss."""
    batch.validate()
    if arm not in STAGE4_ARMS:
        raise ValueError(f"arm must be one of {STAGE4_ARMS}")
    model.train()
    bus = model.encode_condition(batch, arm=arm)
    device = bus.current_positions.device
    if rng_streams is None and seed is not None:
        rng_streams = Stage4RNGStreams.from_seed(seed)
    noise_value = noise
    flow_time_value = flow_time
    if noise_value is None and rng_streams is not None:
        noise_generator = _generator(device, rng_streams.noise)
        noise_value = torch.randn(
            bus.current_positions.shape, dtype=bus.current_positions.dtype,
            device=device, generator=noise_generator,
        )
    if flow_time_value is None and rng_streams is not None:
        flow_generator = _generator(device, rng_streams.flow_time)
        flow_time_value = torch.rand(
            (bus.current_positions.shape[0],), dtype=bus.current_positions.dtype,
            device=device, generator=flow_generator,
        )
    path = build_flow_path(
        bus.current_positions, batch.x_future,
        atom_mask=bus.atom_mask,
        future_mask=batch.sample.targets.future_mask,
        lag=bus.lag,
        flow_time=flow_time_value,
        noise=noise_value,
        sigma_scale=model.config.sigma_scale,
        remove_center_of_mass_noise=model.config.remove_center_of_mass_noise,
        generator=None,
    )
    optimizer.zero_grad(set_to_none=True)
    velocity = model.velocity(bus, path.x_s, path.flow_time, recompute_spatial=True)
    flow = rectified_flow_loss(velocity, path.target_velocity, path.mask)
    endpoint = endpoint_from_velocity(path.x_s, path.flow_time, velocity)
    endpoint = torch.where(path.mask[..., None], endpoint, bus.current_positions)
    geometry = compute_geometry_regularization(endpoint, path.x1, bus.atom_topology, config=geometry_config)
    scale = model.config.geometry_scale if geometry_scale is None else float(geometry_scale)
    objective = combined_flow_loss(flow, geometry, geometry_scale=scale)
    if not torch.isfinite(objective):
        raise FloatingPointError("non-finite Stage 4 RF objective")
    objective.backward()
    finite_optimizer_gradients(model.trainable_parameters)
    optimizer.step()
    if not model.upstream_is_frozen:
        raise AssertionError("Stage 0--3G parameters must remain frozen")
    return {
        "loss": float(objective.detach()),
        "rf_loss": float(flow.detach()),
        "geometry_loss": float(geometry.total.detach()),
        "flow_time_mean": float(path.flow_time.detach().mean()),
        "pair_coverage": float(bus.pair_available.float().mean()) if bus.pair_available.numel() else 1.0,
    }


@dataclass(frozen=True)
class Stage4RNGStreams:
    """Named seeds keep data/noise/flow/donor/model streams independent."""

    data: int
    noise: int
    flow_time: int
    donor: int
    model_init: int

    @classmethod
    def from_seed(cls, seed: int) -> "Stage4RNGStreams":
        seed = int(seed)
        return cls(seed + 11, seed + 23, seed + 37, seed + 53, seed + 71)

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkProgress:
    """Serializable continuation state for 500-domain rotation."""

    cycle: int = 0
    chunk_index: int = 0
    global_step: int = 0
    optimizer_updates: int = 0
    samples_seen: int = 0

    def validate(self) -> None:
        if min(self.cycle, self.chunk_index, self.global_step, self.optimizer_updates, self.samples_seen) < 0:
            raise ValueError("chunk progress counters cannot be negative")


def stage4_state_hash(state: Mapping[str, Tensor]) -> str:
    """Stable hash for an exact model state (names, dtype, shape, bytes)."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _rng_state() -> dict[str, Any]:
    result: dict[str, Any] = {"torch_cpu": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        result["torch_cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np
        result["numpy"] = np.random.get_state()
    except ImportError:  # pragma: no cover - numpy is an optional runtime dependency
        pass
    return result


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore every process-local RNG captured by a Stage 4 checkpoint."""
    if not isinstance(state, Mapping) or "torch_cpu" not in state or "python" not in state:
        raise ValueError("Stage 4 checkpoint is missing required RNG state")
    torch.set_rng_state(state["torch_cpu"])
    random.setstate(state["python"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    try:
        import numpy as np
        if "numpy" in state:
            np.random.set_state(state["numpy"])
    except ImportError:  # pragma: no cover - numpy is an optional runtime dependency
        pass


def save_stage4_checkpoint(
    path: str | Path,
    model: Stage4Model,
    *,
    optimizer: torch.optim.Optimizer,
    arm: str,
    config: Mapping[str, Any],
    progress: ChunkProgress,
    split_manifest_hash: str,
    normalizer_artifact_hash: str,
    upstream_hashes: Mapping[str, str],
    test_exposure_audit_hash: Optional[str] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    rng_streams: Optional[Stage4RNGStreams] = None,
) -> None:
    """Write an explicit, resumable Stage 4 artifact; no implicit fresh run."""
    if arm not in STAGE4_ARMS:
        raise ValueError("checkpoint arm is invalid")
    progress.validate()
    audit_hash = test_exposure_audit_hash or upstream_hashes.get("test_exposure_audit_hash")
    if not split_manifest_hash or not normalizer_artifact_hash or not upstream_hashes or not audit_hash:
        raise ValueError("checkpoint requires split, normalizer, upstream, and test-exposure-audit hashes")
    model_hash = stage4_state_hash(model.state_dict())
    payload = {
        "stage": "stage4_actual_force_rectified_flow",
        "stage4_version": STAGE4_VERSION,
        "arm": arm,
        "config": dict(config),
        "model_state": model.state_dict(),
        "model_state_hash": model_hash,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
        "scaler_state": None if scaler is None else scaler.state_dict(),
        "rng_state": _rng_state(),
        "rng_streams": None if rng_streams is None else rng_streams.as_dict(),
        "chunk_progress": asdict(progress),
        "split_manifest_hash": str(split_manifest_hash),
        "normalizer_artifact_hash": str(normalizer_artifact_hash),
        "test_exposure_audit_hash": str(audit_hash),
        "upstream_hashes": dict(upstream_hashes),
        "arms": list(STAGE4_ARMS),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)


def load_stage4_checkpoint(
    path: str | Path,
    model: Stage4Model,
    *,
    optimizer: torch.optim.Optimizer,
    expected_arm: str,
    expected_split_manifest_hash: str,
    expected_normalizer_artifact_hash: str,
    expected_upstream_hashes: Mapping[str, str],
    expected_test_exposure_audit_hash: Optional[str] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
) -> dict[str, Any]:
    """Strictly restore model/optimizer/chunk/RNG metadata and fail on mismatch."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or payload.get("stage4_version") != STAGE4_VERSION:
        raise ValueError("incompatible Stage 4 checkpoint version")
    if payload.get("arm") != expected_arm or tuple(payload.get("arms", ())) != STAGE4_ARMS:
        raise ValueError("checkpoint arm/common-arm contract mismatch")
    for key, expected in (("split_manifest_hash", expected_split_manifest_hash),
                          ("normalizer_artifact_hash", expected_normalizer_artifact_hash)):
        if payload.get(key) != expected:
            raise ValueError(f"checkpoint {key} mismatch")
    if dict(payload.get("upstream_hashes", {})) != dict(expected_upstream_hashes):
        raise ValueError("checkpoint upstream hash mismatch")
    expected_audit_hash = expected_test_exposure_audit_hash or expected_upstream_hashes.get("test_exposure_audit_hash")
    if not expected_audit_hash or payload.get("test_exposure_audit_hash") != expected_audit_hash:
        raise ValueError("checkpoint test_exposure_audit_hash mismatch")
    state = payload.get("model_state")
    if not isinstance(state, Mapping) or payload.get("model_state_hash") != stage4_state_hash(state):
        raise ValueError("checkpoint model-state hash mismatch")
    model.load_state_dict(state, strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None:
        if payload.get("scheduler_state") is None:
            raise ValueError("checkpoint is missing scheduler state")
        scheduler.load_state_dict(payload["scheduler_state"])
    elif payload.get("scheduler_state") is not None:
        raise ValueError("checkpoint contains scheduler state but no scheduler was supplied")
    if scaler is not None:
        if payload.get("scaler_state") is None:
            raise ValueError("checkpoint is missing GradScaler state")
        scaler.load_state_dict(payload["scaler_state"])
    elif payload.get("scaler_state") is not None:
        raise ValueError("checkpoint contains GradScaler state but no scaler was supplied")
    _restore_rng_state(payload.get("rng_state", {}))
    progress = ChunkProgress(**payload["chunk_progress"])
    progress.validate()
    return dict(payload)
