from dataclasses import replace

import pytest
import torch

from feasibility.actual_force.stage3f import Stage3FModel
from feasibility.actual_force.stage3g import GeometryPhysicsTrunk
from feasibility.actual_force.stage4 import (
    STAGE4_ARMS,
    ChunkProgress,
    Stage4Config,
    Stage4Model,
    load_stage4_checkpoint,
    rectified_flow_train_step,
    sample_stage4,
    save_stage4_checkpoint,
    stage4_state_hash,
)
from feasibility.actual_force.upstream import FrozenGeometryAdapter
from force_md.heavy_flow.flow_decoder import FlowDecoder, FlowDecoderConfig
from force_md.heavy_flow.physics_predictor import PhysicsPredictor
from tests.feasibility.test_actual_force_stage012 import _identity_batch
from tests.heavy_flow.test_stage2_seq_geo import context_model


def _model() -> tuple[Stage4Model, object]:
    torch.manual_seed(901)
    batch = _identity_batch()
    adapter = FrozenGeometryAdapter(context_model().eval())
    with torch.no_grad():
        geometry = adapter(batch)
    trunk = GeometryPhysicsTrunk(PhysicsPredictor(geometry.irreps).eval(), frozen=True)
    stage3f = Stage3FModel(trunk)
    decoder = FlowDecoder(
        adapter.backbone.output_irreps,
        adapter.backbone.context_config.joint_scalar_dim,
        64,
        physics_vector_channels=8,
        physics_axial_channels=4,
        physics_pair_dim=32,
        config=FlowDecoderConfig(
            flow_blocks=1,
            lmax=1,
            hidden_irreps="8x0e + 2x1o + 1x1e",
            radial_basis=4,
            edge_embedding_dim=8,
            max_spatial_neighbors=3,
            conditioning_layers=(0,),
            time_embedding_dim=8,
            atom_identity_dim=4,
            max_atomic_number=20,
        ),
    )
    return Stage4Model(adapter, stage3f, decoder, config=Stage4Config(sampling_steps=1)), batch


def test_stage4_bus_is_target_free_and_keeps_common_packed_contract():
    model, batch = _model()
    changed = replace(
        batch,
        sample=replace(
            batch.sample,
            targets=replace(batch.sample.targets, x_future=batch.x_future + 123.0),
        ),
    )
    reference = None
    for arm in STAGE4_ARMS:
        source = batch.with_force_input("shuffled", seed=1729) if arm == "shuffled" else (
            batch.with_force_input(arm) if arm in {"zero", "actual"} else batch
        )
        mutated = changed.with_force_input("shuffled", seed=1729) if arm == "shuffled" else (
            changed.with_force_input(arm) if arm in {"zero", "actual"} else changed
        )
        bus = model.encode_condition(source, arm=arm)
        changed_bus = model.encode_condition(mutated, arm=arm)
        bus.validate()
        assert bus.physics_state.force_mean is None
        assert bus.physics_state.force_logvar is None
        assert torch.equal(bus.atom_packing.index, source.atom_packing().index)
        assert torch.equal(bus.z_cond_atom, changed_bus.z_cond_atom)
        assert torch.equal(bus.z_cond_pair, changed_bus.z_cond_pair)
        assert torch.equal(bus.pair_edge_index, changed_bus.pair_edge_index)
        if reference is None:
            reference = bus.atom_packing.index
        else:
            assert torch.equal(reference, bus.atom_packing.index)


def test_stage4_rf_update_and_heun_sampling_freeze_upstream():
    model, batch = _model()
    optimizer = torch.optim.AdamW(model.trainable_parameters, lr=1e-4)
    before = {name: value.detach().clone() for name, value in model.stage3f.geometry_trunk.state_dict().items()}
    metrics = rectified_flow_train_step(model, batch.with_force_input("actual"), optimizer, arm="actual", seed=41)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert model.upstream_is_frozen
    assert all(torch.equal(value, model.stage3f.geometry_trunk.state_dict()[name]) for name, value in before.items())
    bus = model.encode_condition(batch, arm="actual")
    sample = sample_stage4(model, bus, seed=43, steps=1)
    assert sample.shape == (1, *batch.x_future.shape)
    assert torch.isfinite(sample).all()


def test_stage4_checkpoint_roundtrip_and_hash_guard(tmp_path):
    model, _batch = _model()
    optimizer = torch.optim.AdamW(model.trainable_parameters, lr=1e-4)
    path = tmp_path / "stage4.pt"
    save_stage4_checkpoint(
        path,
        model,
        optimizer=optimizer,
        arm="actual",
        config={"stage4_version": "test"},
        progress=ChunkProgress(chunk_index=1, global_step=2, optimizer_updates=2, samples_seen=3),
        split_manifest_hash="split-hash",
        normalizer_artifact_hash="normalizer-hash",
        upstream_hashes={"stage3": "upstream-hash", "test_exposure_audit_hash": "audit-hash"},
    )
    payload = load_stage4_checkpoint(
        path,
        model,
        optimizer=optimizer,
        expected_arm="actual",
        expected_split_manifest_hash="split-hash",
        expected_normalizer_artifact_hash="normalizer-hash",
        expected_upstream_hashes={"stage3": "upstream-hash", "test_exposure_audit_hash": "audit-hash"},
    )
    assert payload["chunk_progress"]["chunk_index"] == 1
    assert payload["model_state_hash"] == stage4_state_hash(model.state_dict())
    with pytest.raises(ValueError, match="normalizer_artifact_hash mismatch"):
        load_stage4_checkpoint(
            path,
            model,
            optimizer=optimizer,
            expected_arm="actual",
            expected_split_manifest_hash="split-hash",
            expected_normalizer_artifact_hash="wrong",
            expected_upstream_hashes={"stage3": "upstream-hash"},
        )
