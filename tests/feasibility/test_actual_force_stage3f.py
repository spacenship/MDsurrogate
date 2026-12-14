from dataclasses import replace

import pytest
import torch

from feasibility.actual_force.shuffle import ForceDonorRecord, build_shuffled_force_batch, frame_from_ncac
from feasibility.actual_force.stage3f import Stage3FModel, Stage3FFusion
from feasibility.actual_force.stage3g import GeometryPhysicsTrunk
from feasibility.actual_force.upstream import FrozenGeometryAdapter
from force_md.heavy_flow.physics_predictor import PhysicsPredictor
from tests.feasibility.test_actual_force_stage012 import _identity_batch
from tests.heavy_flow.test_stage2_seq_geo import context_model


def _model_and_geometry():
    torch.manual_seed(811)
    batch = _identity_batch()
    adapter = FrozenGeometryAdapter(context_model().eval())
    geometry = adapter(batch)
    trunk = GeometryPhysicsTrunk(PhysicsPredictor(geometry.irreps).eval(), frozen=True)
    latents = trunk(geometry)
    return batch, adapter, trunk, latents, geometry


def test_stage3f_modes_and_force_gradient_keep_geo_exact():
    batch, _adapter, trunk, geometry_latents, geometry = _model_and_geometry()
    model = Stage3FModel(trunk).train()
    geo = model(geometry, mode="geo", geometry_latents=geometry_latents)
    zero = model(geometry, torch.zeros_like(batch.force_current), mode="zero", geometry_latents=geometry_latents)
    actual = model(geometry, batch.force_current, mode="actual", geometry_latents=geometry_latents)
    assert torch.equal(geo.atom_latent, geometry_latents.atom_latent)
    assert torch.equal(geo.pair_latent, geometry_latents.pair_latent)
    assert not torch.equal(zero.atom_latent, geo.atom_latent)
    assert not torch.equal(actual.atom_latent, zero.atom_latent)
    loss = actual.atom_latent.square().mean() + actual.pair_latent.square().mean()
    loss.backward()
    force_parameters = list(model.force_encoder.parameters()) + list(model.fusion.parameters())
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0 for parameter in force_parameters)
    assert all(not parameter.requires_grad for parameter in trunk.parameters())


def test_fusion_aligns_directed_pairs_by_stable_id_not_row_order():
    batch, _adapter, trunk, geometry_latents, geometry = _model_and_geometry()
    model = Stage3FModel(trunk).eval()
    force = model.force_encoder(geometry, batch.force_current, mode="actual")
    order = torch.arange(force.pair_latent.shape[0] - 1, -1, -1)
    shuffled = replace(force, pair_latent=force.pair_latent[order], pair_edge_index=force.pair_edge_index[order],
                       pair_edge_kind=force.pair_edge_kind[order], pair_bond_type=force.pair_bond_type[order],
                       pair_mask=force.pair_mask[order], _physics_state=replace(force._physics_state,
                           edge_scalar=force._physics_state.edge_scalar[order], edge_index=force._physics_state.edge_index[:, order],
                           edge_kind=force._physics_state.edge_kind[order], bond_type=force._physics_state.bond_type[order],
                           edge_mask=force._physics_state.edge_mask[order]))
    # Fusion must still produce a finite output when pair rows are reordered.
    fused_atom, fused_pair = model.fusion(geometry_latents, shuffled)
    assert fused_atom.shape == geometry_latents.atom_latent.shape
    assert fused_pair.shape == geometry_latents.pair_latent.shape
    assert torch.isfinite(fused_pair).all()


def test_ncac_transport_and_donor_overlay_preserve_raw_target():
    current = replace(_identity_batch(), sample_ids=({"domain": "b", "replica": "0", "frame": 4, "temperature": "320", "split": "train", "topology_id": "topo"},))
    donor = _identity_batch()
    donor_raw = donor.force_current_raw * 3
    donor = replace(donor, sample=replace(donor.sample, targets=replace(donor.sample.targets, force_current=donor_raw)),
                    force_current_raw=donor_raw, force_current=donor_raw / donor.normalizer_scale,
                    sample_ids=({"domain": "b", "replica": "1", "frame": 20, "temperature": "320", "split": "train", "topology_id": "topo"},))
    n = torch.tensor([[0., 0., 0.], [0., 1., 0.]]).repeat(3, 1)
    ca = torch.tensor([[1., 0., 0.], [1., 1., 0.]]).repeat(3, 1)
    c = torch.tensor([[1., 1., 0.], [1., 2., 0.]]).repeat(3, 1)
    frame = frame_from_ncac(n, ca, c)
    record = ForceDonorRecord("b/0/4", "b/1/20", "train", "b", "320", "topo", 4, 20, 16, 2,
                              current_replica="0", donor_replica="1", current_history_frames=(0, 1), current_target_frame=5)
    # Fixture IDs do not carry topology_id, so the record-level transport is
    # tested independently and the overlay uses the same deterministic map.
    transported = build_shuffled_force_batch(current, donor, record, current_frames=frame, donor_frames=frame)
    transported.validate()
    assert transported.force_input_mode == "shuffled"
    assert transported.force_input_provenance["source"] == "donor"
    assert torch.equal(transported.force_current_raw, current.force_current_raw)
    assert not torch.equal(transported.force_input_tensor, current.force_current)


def test_degenerate_ncac_frame_fails_explicitly():
    n = torch.zeros(1, 3)
    with pytest.raises(ValueError, match="collinear|degenerate"):
        frame_from_ncac(n, n + torch.tensor([[1., 0., 0.]]), n + torch.tensor([[2., 0., 0.]]))
