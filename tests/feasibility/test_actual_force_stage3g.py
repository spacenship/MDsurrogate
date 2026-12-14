"""Stage 3G contracts over the existing HeavyFlow physics implementation."""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from e3nn import o3

from feasibility.actual_force.stage3g import (
    ATOM_LATENT_IRREPS,
    PAIR_LATENT_IRREPS,
    GeometryLatents,
    GeometryPhysicsTrunk,
    LegacyForceReadout,
    PairLatentLookup,
    SourceGraphProvenance,
    load_frozen_geometry_physics_checkpoint,
)
from feasibility.actual_force.upstream import FrozenGeometryAdapter
from feasibility.actual_force.contracts import AtomPacking
from force_md.heavy_flow.atom_graph import COVALENT_EDGE, SPATIAL_EDGE
from force_md.heavy_flow.force_head import ForceHead
from force_md.heavy_flow.physics_predictor import PhysicsPredictor
from force_md.heavy_flow.physics_types import PhysicsState
from tests.feasibility.test_actual_force_stage012 import (
    ActualForceTemporalDatasetForTest, _identity_batch, _reader,
)
from tests.heavy_flow.test_final_architecture import prepared_dataset
from tests.heavy_flow.test_stage2_seq_geo import context_model


def _modules():
    torch.manual_seed(301)
    adapter = FrozenGeometryAdapter(context_model().eval())
    batch = _identity_batch()
    geometry = adapter(batch)
    predictor = PhysicsPredictor(geometry.irreps).eval()
    head = ForceHead(64, vector_channels=8).eval()
    return batch, adapter, predictor, head


def _latents():
    batch, adapter, predictor, head = _modules()
    trunk = GeometryPhysicsTrunk(predictor, frozen=True)
    return batch, adapter, trunk, LegacyForceReadout(head, frozen=True), trunk(adapter(batch))


def test_refactor_preserves_predictor_latents_and_legacy_force_readout():
    batch, adapter, predictor, head = _modules()
    geometry = adapter(batch)
    # This is the pre-refactor predictor/head path using the same modules.
    direct = predictor(geometry.atom_state[geometry.atom_mask], geometry.graph, geometry.source_condition)
    direct_force = head(direct)
    trunk = GeometryPhysicsTrunk(predictor, frozen=True)
    latent = trunk(geometry)
    diagnostic = LegacyForceReadout(head, frozen=True)(latent)
    torch.testing.assert_close(latent.atom_scalar, direct.atom_scalar, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(latent.pair_latent, direct.edge_scalar, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(diagnostic.mean, direct_force.mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(diagnostic.logvar, direct_force.logvar, atol=1e-6, rtol=1e-6)
    assert latent.atom_latent.shape[-1] == 100
    assert latent.atom_irreps == ATOM_LATENT_IRREPS
    assert latent.pair_irreps == PAIR_LATENT_IRREPS


def test_force_and_future_values_cannot_change_geometry_latents():
    batch, adapter, trunk, _readout, first = _latents()
    new_force = batch.force_current_raw + 37.0
    changed_force = replace(
        batch,
        force_current_raw=new_force,
        force_current=new_force / batch.normalizer_scale,
        sample=replace(batch.sample, targets=replace(batch.sample.targets, force_current=new_force)),
    )
    changed_future = replace(
        batch,
        sample=replace(batch.sample, targets=replace(batch.sample.targets, x_future=batch.x_future + 91.0)),
    )
    for changed in (changed_force, changed_future):
        changed.validate()
        result = trunk(adapter(changed))
        torch.testing.assert_close(result.atom_latent, first.atom_latent, atol=0, rtol=0)
        torch.testing.assert_close(result.pair_latent, first.pair_latent, atol=0, rtol=0)


def test_rotation_equivariance_and_pair_scalar_invariance():
    batch, adapter, trunk, _readout, first = _latents()
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    second = trunk(adapter(batch.rotated(rotation)))
    torch.testing.assert_close(second.atom_scalar, first.atom_scalar, atol=4e-4, rtol=4e-4)
    torch.testing.assert_close(second.atom_vector, first.atom_vector @ rotation.T, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(second.atom_axial, first.atom_axial @ rotation.T, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(second.pair_latent, first.pair_latent, atol=5e-4, rtol=5e-4)


def test_sparse_pair_lookup_handles_reordering_new_reversed_and_cross_batch_edges():
    _batch, _adapter, _trunk, _readout, latent = _latents()
    lookup = PairLatentLookup(latent)
    # Reordering is immaterial because rows are looked up by stable directed IDs
    # plus the semantic edge fields that disambiguate covalent/spatial overlap.
    query = torch.flip(latent.pair_edge_index[:3], dims=[0])
    kinds = torch.flip(latent.pair_edge_kind[:3], dims=[0])
    bonds = torch.flip(latent.pair_bond_type[:3], dims=[0])
    found = lookup.lookup(query, kinds, bonds)
    assert found.available.all()
    for row in range(3):
        original = 2 - row
        torch.testing.assert_close(found.latent[row], latent.pair_latent[original])
    # A new spatial edge (including a cross-batch ID) is unavailable and zero.
    new_edges = torch.tensor([[0, 99, 100], [1, 0, 1]], dtype=torch.long)
    missing = lookup.lookup(new_edges, torch.tensor([SPATIAL_EDGE, SPATIAL_EDGE]), torch.zeros(2, dtype=torch.long))
    assert not missing.available.any() and torch.equal(missing.latent, torch.zeros_like(missing.latent))
    # A reversed direction is matched only if that directed source row exists.
    reverse = latent.pair_edge_index[0].clone()
    reverse[1], reverse[2] = reverse[2].clone(), reverse[1].clone()
    reversed_result = lookup.lookup(reverse[None], latent.pair_edge_kind[:1], latent.pair_bond_type[:1])
    assert reversed_result.available.shape == (1,)
    with pytest.raises(ValueError, match="missing required directed bond"):
        lookup.lookup(torch.tensor([[0, 999, 1000]]), torch.tensor([COVALENT_EDGE]), torch.tensor([1]))


def test_empty_edge_padding_is_finite_and_nonfrozen_readout_is_backward_safe():
    scalar = torch.zeros((2, 64), requires_grad=True)
    vector = torch.zeros((2, 8, 3), requires_grad=True)
    axial = torch.zeros((2, 4, 3), requires_grad=True)
    state = PhysicsState(
        scalar, vector, axial, torch.empty((0, 32)),
        atom_batch=torch.zeros(2, dtype=torch.long), atom_local=torch.arange(2),
        atom_mask=torch.tensor([[True, True, False]]), edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_kind=torch.empty(0, dtype=torch.long), bond_type=torch.empty(0, dtype=torch.long),
        edge_mask=torch.empty(0, dtype=torch.bool), batch_size=1, max_atoms=3,
    )
    latent = GeometryLatents(
        atom_latent=torch.cat((scalar, vector.flatten(1), axial.flatten(1)), dim=-1), atom_irreps=ATOM_LATENT_IRREPS,
        pair_latent=state.edge_scalar, pair_edge_index=torch.empty((0, 3), dtype=torch.long), pair_irreps=PAIR_LATENT_IRREPS,
        pair_mask=torch.empty(0, dtype=torch.bool), pair_edge_kind=torch.empty(0, dtype=torch.long), pair_bond_type=torch.empty(0, dtype=torch.long),
        atom_ids=(("a", "b"),), sample_ids=({"domain": "fixture"},), source_graph=None,
        graph_provenance=SourceGraphProvenance("current_X_t", True, ("batch", "src_atom", "dst_atom", "edge_kind", "bond_type"), "angstrom", True, False),
        atom_batch=state.atom_batch, atom_local=state.atom_local, atom_mask=state.atom_mask,
        atom_packing=AtomPacking.from_mask(state.atom_mask),
        atom_scalar=scalar, atom_vector=vector, atom_axial=axial, _physics_state=state,
    )
    output = LegacyForceReadout(ForceHead(64, vector_channels=8), frozen=False)(latent)
    loss = output.mean.square().mean() + output.logvar.square().mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(vector.grad).all() and torch.isfinite(scalar.grad).all()


def test_frozen_modules_remain_eval_and_are_absent_from_optimizer_parameters():
    _batch, adapter, trunk, readout, latent = _latents()
    before = {name: value.detach().clone() for name, value in trunk.state_dict().items()}
    adapter.train(); trunk.train(); readout.train()
    assert not adapter.training and not trunk.training and not readout.training
    assert not adapter.backbone.training and not trunk.predictor.training and not readout.force_head.training
    assert all(not parameter.requires_grad for module in (adapter, trunk, readout) for parameter in module.parameters())
    _ = readout(latent)
    assert all(torch.equal(value, trunk.state_dict()[name]) for name, value in before.items())


def test_existing_rotation_chunk_plan_has_a_stage3g_smoke_without_new_chunk_code():
    # A single normal Stage-3G forward is deliberately the only chunk-harness
    # integration here; chunk enumeration stays in the Stage 0 rotation module.
    from feasibility.actual_force.rotation import rotation_plan
    plan = rotation_plan(["d000", "d001"])
    assert plan.chunks[0].domains == ("d000", "d001")
    _batch, _adapter, _trunk, _readout, latent = _latents()
    assert torch.isfinite(latent.atom_latent).all() and torch.isfinite(latent.pair_latent).all()


def _shortened(batch):
    """A real single-item sample shortened before authoritative collation."""
    condition = batch.sample.condition
    targets = batch.sample.targets
    keep = 4
    bonds = condition.bond_index.clone()
    invalid = (bonds >= keep).any(dim=1)
    bonds[:, :, invalid[0]] = -1
    shortened_condition = replace(
        condition, atom_type=condition.atom_type[:, :keep], atom_name=condition.atom_name[:, :keep],
        atom_to_residue=condition.atom_to_residue[:, :keep], atom_mask=condition.atom_mask[:, :keep],
        x_history=condition.x_history[:, :, :keep], bond_index=bonds,
        is_backbone=condition.is_backbone[:, :keep], is_sidechain=condition.is_sidechain[:, :keep],
    )
    shortened_targets = replace(
        targets, force_current=targets.force_current[:, :keep], x_future=targets.x_future[:, :keep],
        force_mask=targets.force_mask[:, :keep], future_mask=targets.future_mask[:, :keep],
    )
    return replace(
        batch, sample=replace(batch.sample, condition=shortened_condition, targets=shortened_targets),
        force_current_raw=batch.force_current_raw[:, :keep], force_current=batch.force_current[:, :keep],
        atom_identities=(batch.atom_identities[0][:keep],), force_atom_identities=(batch.force_atom_identities[0][:keep],),
    )


def test_mixed_padding_uses_one_force_latent_and_edge_packing_map():
    full = _identity_batch()
    mixed = full.collate([full, _shortened(_identity_batch())])
    mixed.validate()
    packing = mixed.atom_packing()
    assert packing.index.tolist() == [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, -1, -1]]
    torch.testing.assert_close(mixed.packed_force_current(raw=True), mixed.force_current_raw[packing.batch, packing.local_atom])
    adapter = FrozenGeometryAdapter(context_model().eval())
    geometry = adapter(mixed)
    latents = GeometryPhysicsTrunk(PhysicsPredictor(geometry.irreps).eval(), frozen=True)(geometry)
    assert torch.equal(geometry.atom_packing.index, packing.index)
    assert torch.equal(latents.atom_packing.index, packing.index)
    assert torch.equal(latents.atom_batch, packing.batch)
    assert torch.equal(latents.atom_local, packing.local_atom)
    for edge in latents.pair_edge_index:
        batch, source, destination = edge.tolist()
        assert packing.index[batch, source] >= 0 and packing.index[batch, destination] >= 0


def test_future_mutation_rebuilds_preprocessing_without_changing_condition_or_stage3g():
    class FutureMutatingReader(type(_reader())):
        def load_frame_arrays(self, domain, temp, replica, frame):
            positions, forces, valid = super().load_frame_arrays(domain, temp, replica, frame)
            return (positions + 123.0 if frame == 5 else positions), forces, valid

    key = [("b", "320", "0", 4)]
    baseline = prepared_dataset(ActualForceTemporalDatasetForTest, _reader(), key)[0]
    mutating_reader = FutureMutatingReader()
    mutating_reader.topology_for = lambda _domain: type("Topology", (), {
        "verify_against": staticmethod(lambda _z, _name: None),
    })()
    changed = prepared_dataset(ActualForceTemporalDatasetForTest, mutating_reader, key)[0]
    assert not torch.equal(baseline.x_future, changed.x_future)
    for left, right in ((baseline.x_history, changed.x_history), (baseline.force_current_raw, changed.force_current_raw),
                        (baseline.force_current, changed.force_current), (baseline.atom_mask, changed.atom_mask)):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    adapter = FrozenGeometryAdapter(context_model().eval())
    first, second = adapter(baseline), adapter(changed)
    torch.testing.assert_close(first.atom_state, second.atom_state, atol=0, rtol=0)
    assert torch.equal(first.graph.edge_index, second.graph.edge_index)
    torch.manual_seed(77)
    trunk = GeometryPhysicsTrunk(PhysicsPredictor(first.irreps).eval(), frozen=True)
    left, right = trunk(first), trunk(second)
    torch.testing.assert_close(left.atom_latent, right.atom_latent, atol=0, rtol=0)
    torch.testing.assert_close(left.pair_latent, right.pair_latent, atol=0, rtol=0)


def test_stage3g_loader_rejects_a_checkpoint_without_trained_provenance(tmp_path):
    checkpoint = tmp_path / "fixture.pt"
    torch.save({"stage": "stage3_atom_physics", "model_state": {}, "config": {},
                "upstream_training": {"status": "fixture", "optimizer_steps": 0}}, checkpoint)
    with pytest.raises(ValueError, match="trained"):
        load_frozen_geometry_physics_checkpoint(checkpoint)
