"""Contract tests for the isolated actual-current-force Stage 0--2 harness."""
from __future__ import annotations

import inspect
from dataclasses import fields, replace

import pytest
import torch

from feasibility.actual_force.contracts import ActualForceBatch, AtomIdentity
from feasibility.actual_force.dataset import ActualForceTemporalDataset
from feasibility.actual_force.normalizer import fit_train_normalizer, load_normalizer, save_normalizer
from feasibility.actual_force.rotation import normalizer_for_chunk, rotation_plan
from feasibility.actual_force.readiness import contract_ready, finalize_training_artifacts
from feasibility.actual_force.upstream import FrozenGeometryAdapter, load_frozen_geometry_checkpoint
from force_md.heavy_flow import ForceNormalizer, HeavyFlowSample, HeavyFlowTargets, HistoryConfig
from tests.heavy_flow.test_final_architecture import TrajectoryReader, prepared_dataset
from tests.heavy_flow.test_stage2_seq_geo import context_model


def _sample() -> HeavyFlowSample:
    reader = _reader()
    return prepared_dataset(ActualForceTemporalDatasetForTest, reader, [("b", "320", "0", 4)])[0].sample


def _reader():
    reader = TrajectoryReader()
    reader.topology_for = lambda _domain: type("Topology", (), {
        "verify_against": staticmethod(lambda _z, _name: None),
    })()
    return reader


def _identity_batch(*, split: str = "train") -> ActualForceBatch:
    sample = _sample()
    atom_count = int(sample.condition.atom_mask.sum())
    identities = tuple(AtomIdentity("A", str(index // 2 + 1), "", "ALA", f"X{index}", index)
                       for index in range(atom_count))
    return ActualForceBatch.from_sample(
        sample, normalizer=ForceNormalizer(scale=2.0, count=atom_count),
        atom_identities=(identities,), sample_ids=({"domain": "b", "replica": "0", "frame": 4,
                                                     "temperature": "320", "split": split},),
    )


class ActualForceTemporalDatasetForTest(ActualForceTemporalDataset):
    """Avoid an HDF5 dependency while exercising the inherited temporal path."""

    def _identities(self, domain):
        return tuple(AtomIdentity("A", str(i // 2 + 1), "", "ALA", f"X{i}", i) for i in range(6))


def test_stage0_shapes_masks_and_identity_are_aligned():
    batch = _identity_batch()
    batch.validate()
    assert batch.x_history.shape == (1, 3, 6, 3)
    assert batch.force_current_raw.shape == (1, 6, 3)
    assert batch.history_mask.shape == (1, 3)
    assert batch.sample_ids[0]["domain"] == "b"
    assert [item.topology_index for item in batch.atom_identities[0]] == list(range(6))
    torch.testing.assert_close(batch.force_current, batch.force_current_raw / 2)


def test_history_edge_repeat_policy_is_explicitly_masked():
    reader = _reader()
    dataset = prepared_dataset(ActualForceTemporalDatasetForTest, reader, [("b", "320", "0", 1)],
                               history_config=HistoryConfig(length=3, stride_frames=2))
    batch = dataset[0]
    assert batch.sample_ids[0]["history_frames"] == [0, 0, 1]
    assert torch.equal(batch.history_mask, torch.tensor([[False, False, True]]))
    assert torch.equal(batch.x_history[:, 0], batch.x_history[:, 1])


@pytest.mark.parametrize("lag", [1.0, 2.0, 4.0, 8.0])
def test_future_is_same_trajectory_at_the_declared_lag(lag):
    reader = _reader()
    dataset = prepared_dataset(ActualForceTemporalDatasetForTest, reader, [("b", "320", "0", 1)], lag_ns=lag)
    batch = dataset[0]
    assert batch.sample.condition.lag.item() == lag
    assert batch.sample_ids[0]["target_frame"] == 1 + int(lag)
    assert not torch.equal(batch.x_future, batch.x_history[:, -1])


def test_permuted_atom_identity_is_rejected_before_force_use():
    batch = _identity_batch()
    wrong = tuple(reversed(batch.atom_identities[0]))
    # The current direct-force tensor cannot contain its own atom labels; the
    # adapter's identity/topology check is the authoritative pairing guard.
    broken = replace(batch, force_atom_identities=(wrong,))
    with pytest.raises(ValueError, match="force/coordinate atom identity"):
        broken.validate()


def test_actual_force_never_enters_stage12():
    batch = _identity_batch()
    assert "force_current" not in {field.name for field in fields(type(batch.geometry_input()))}
    assert "x_future" not in {field.name for field in fields(type(batch.geometry_input()))}
    assert list(inspect.signature(FrozenGeometryAdapter.forward).parameters) == ["self", "batch"]


def test_frozen_adapter_is_stable_and_checks_declared_dimensions():
    batch = _identity_batch()
    backbone = context_model().eval()
    adapter = FrozenGeometryAdapter(backbone)
    before = {key: value.detach().clone() for key, value in adapter.backbone.state_dict().items()}
    result = adapter(batch)
    assert not result.atom_state.requires_grad
    assert all(not parameter.requires_grad for parameter in adapter.backbone.parameters())
    assert all(torch.equal(value, adapter.backbone.state_dict()[key]) for key, value in before.items())
    assert result.atom_state.shape[-1] == result.irreps.dim
    assert result.residue_context.shape[-1] == backbone.context_config.joint_scalar_dim


def test_train_only_scalar_rms_artifact_and_provenance_guard(tmp_path):
    first = _identity_batch(split="train")
    second = _identity_batch(split="train")
    first = replace(first, force_current_raw=torch.ones_like(first.force_current_raw),
                    force_current=torch.ones_like(first.force_current), normalizer_scale=1.0)
    second = replace(second, force_current_raw=torch.full_like(second.force_current_raw, 3.0),
                     force_current=torch.full_like(second.force_current, 3.0), normalizer_scale=1.0)
    # Keep the direct target identical to the raw force under the contract.
    first = replace(first, sample=replace(first.sample, targets=replace(first.sample.targets, force_current=first.force_current_raw)))
    second = replace(second, sample=replace(second.sample, targets=replace(second.sample.targets, force_current=second.force_current_raw)))
    split_manifest, calibration = {"train": ["a", "b"]}, {"scope": "all_train", "audit": "frozen"}
    normalizer, provenance = fit_train_normalizer([first, second], split_manifest=split_manifest,
                                                   calibration_manifest=calibration)
    assert normalizer.scale == pytest.approx((5.0) ** 0.5)
    path = tmp_path / "actual_force_normalizer.json"
    save_normalizer(path, normalizer, provenance)
    assert load_normalizer(path, split_manifest=split_manifest, calibration_manifest=calibration) == normalizer
    with pytest.raises(ValueError, match="provenance"):
        load_normalizer(path, split_manifest={"train": ["other"]}, calibration_manifest=calibration)
    with pytest.raises(ValueError, match="provenance"):
        load_normalizer(path, split_manifest=split_manifest, calibration_manifest=calibration,
                        units="newton")
    with pytest.raises(ValueError, match="provenance"):
        load_normalizer(path, split_manifest=split_manifest, calibration_manifest=calibration,
                        algorithm_version="direct_heavy_atom_component_rms_v1")
    with pytest.raises(ValueError, match="provenance"):
        load_normalizer(path, split_manifest=split_manifest, calibration_manifest=calibration,
                        atom_selection="all_atom")
    with pytest.raises(ValueError, match="train batches"):
        fit_train_normalizer([_identity_batch(split="same_domain_validation")],
                             split_manifest=split_manifest, calibration_manifest=calibration)


def test_rotation_and_translation_preserve_force_pairing_and_normalized_equivariance():
    batch = _identity_batch()
    quarter_turn = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = batch.rotated(quarter_turn, torch.tensor([3.0, -2.0, 1.0]))
    torch.testing.assert_close(moved.x_history, batch.x_history @ quarter_turn.T + torch.tensor([3.0, -2.0, 1.0]))
    torch.testing.assert_close(moved.force_current_raw, batch.force_current_raw @ quarter_turn.T)
    torch.testing.assert_close(moved.force_current, batch.force_current @ quarter_turn.T)
    assert moved.atom_identities == batch.atom_identities


def test_rotation_plan_keeps_all_domains_exactly_once_and_retains_remainder():
    plan = rotation_plan([f"d{i:04d}" for i in range(1001)])
    assert [chunk.num_domains for chunk in plan.chunks] == [500, 500, 1]
    assert [domain for chunk in plan.chunks for domain in chunk.domains] == [f"d{i:04d}" for i in range(1001)]


def test_rotation_binds_one_fitted_artifact_without_chunk_refit(tmp_path):
    batch = _identity_batch()
    normalizer, provenance = fit_train_normalizer(
        [batch], split_manifest={"train": ["b"]}, calibration_manifest={"scope": "all_train"},
    )
    artifact = tmp_path / "normalizer.json"
    save_normalizer(artifact, normalizer, provenance)
    plan = rotation_plan(
        ["d0", "d1", "d2"], chunk_size_domains=1, normalizer_artifact=artifact,
        split_manifest={"train": ["b"]}, calibration_manifest={"scope": "all_train"},
    )
    references = [normalizer_for_chunk(plan, index) for index in range(len(plan.chunks))]
    assert len(set(references)) == 1
    assert references[0][0] == str(artifact.resolve())


def test_training_stays_contract_ready_until_all_artifacts_and_audit_are_finalized(tmp_path):
    with pytest.raises(ValueError, match="contract-ready"):
        contract_ready().assert_training_ready()
    checkpoint = tmp_path / "stage3.pt"
    checkpoint.write_bytes(b"frozen checkpoint identity")
    batch = _identity_batch()
    normalizer, provenance = fit_train_normalizer(
        [batch], split_manifest={"train": ["b"]}, calibration_manifest={"scope": "all_train"},
    )
    artifact = tmp_path / "normalizer.json"
    save_normalizer(artifact, normalizer, provenance)
    with pytest.raises(ValueError, match="trained"):
        finalize_training_artifacts(
            stage3_checkpoint=checkpoint, split_manifest={"train": ["b"]},
            test_exposure_audit={"status": "clear", "test_exposed": False}, normalizer_artifact=artifact,
        )


def test_force_controls_preserve_raw_integrity_and_derive_from_selected_input():
    batch = _identity_batch()
    raw = batch.force_current_raw.clone()
    actual = batch.with_force_input("actual")
    zero = batch.with_force_input("zero")
    shuffled = batch.with_force_input("shuffled", seed=8)
    for candidate in (actual, zero, shuffled):
        candidate.validate()
        assert torch.equal(candidate.force_current_raw, raw)
        assert torch.equal(candidate.force_current_raw, candidate.sample.targets.force_current)
    assert torch.equal(zero.force_magnitude(), torch.zeros_like(zero.force_magnitude()))
    torch.testing.assert_close(actual.force_magnitude(), actual.force_current.norm(dim=-1))
    # Values can coincide (the fixture uses uniform force), but the declared
    # source mapping must still be a nontrivial within-sample permutation.
    assert not torch.equal(shuffled.force_input_permutation, torch.arange(batch.atom_mask.shape[1])[None])


def test_normalizer_zero_force_and_empty_atom_failures_are_explicit():
    source = _identity_batch()
    zero_raw = torch.zeros_like(source.force_current_raw)
    zero = replace(source, force_current_raw=zero_raw, force_current=zero_raw,
                   normalizer_scale=1.0,
                   sample=replace(source.sample, targets=replace(source.sample.targets, force_current=zero_raw)))
    normalizer, provenance = fit_train_normalizer(
        [zero], split_manifest={"train": ["b"]}, calibration_manifest={"scope": "all_train"},
    )
    assert normalizer.scale == 1.0 and provenance.zero_force_policy.startswith("unit_scale")
    empty_mask = torch.zeros_like(zero.atom_mask)
    empty = replace(zero, sample=replace(zero.sample, targets=replace(zero.sample.targets, force_mask=empty_mask)))
    with pytest.raises(ValueError, match="no finite valid heavy atoms"):
        fit_train_normalizer([empty], split_manifest={"train": ["b"]}, calibration_manifest={"scope": "all_train"})


def test_fixture_checkpoint_is_not_mistaken_for_a_trained_upstream(tmp_path):
    checkpoint = tmp_path / "fixture.pt"
    torch.save({"stage": "stage3_atom_physics", "model_state": {}, "config": {},
                "upstream_training": {"status": "fixture", "optimizer_steps": 0}}, checkpoint)
    with pytest.raises(ValueError, match="trained"):
        load_frozen_geometry_checkpoint(checkpoint)
