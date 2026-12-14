from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from e3nn import o3

import experiments.heavy_flow.train_joint_force_flow as joint_trainer
from experiments.heavy_flow.train_joint_force_flow import (
    _load_init_checkpoint,
    build_joint_model,
    build_joint_optimizer,
    build_joint_training_pairs,
    joint_parameter_groups,
    load_joint_checkpoint,
    save_joint_checkpoint,
    train_joint_steps,
    validate_joint_config,
)
from experiments.heavy_flow.train_physics import build_stage3_model, save_stage3_checkpoint, train_physics_steps
from force_md.heavy_flow.force_losses import ForceNormalizer, masked_normalized_force_mse
from force_md.heavy_flow.corpus_plan import build_plan, chunk_entries
from force_md.heavy_flow.history import HistoryConfig
from force_md.heavy_flow.physics_dataset import PhysicsFrameKey, PhysicsSplitManifest
from force_md.heavy_flow.rectified_flow import build_flow_path, rectified_flow_loss
from force_md.heavy_flow.types import HeavyFlowProvenance, HeavyFlowSample, HeavyFlowTargets

from tests.heavy_flow.test_stage2_seq_geo import condition
from tests.heavy_flow.test_stage3_stage4_handoff import _stage3_config


def tiny_joint_config(upstream: dict) -> dict:
    return validate_joint_config(
        {
            "stage": "stage4_joint_force_flow",
            "history": HistoryConfig.from_config(upstream).as_dict(),
            "training": {
                "training_mode": "joint_force_mse_flow",
                "freeze_upstream": False,
                "esm_body_frozen": True,
                "trainable_sequence_projection": True,
                "force_objective": "masked_normalized_component_mse",
                "flow_objective": "existing_rectified_flow_mse",
                "lambda_force": 1.0,
                "lambda_flow": 1.0,
                "upstream_lr": 1.0e-4,
                "decoder_lr": 1.0e-3,
                "weight_decay": 0.0,
                "gradient_clip_norm": 10.0,
                "accumulation_steps": 1,
                "precision": "fp32",
                "steps": 2,
                "batch_size": 1,
                "log_every": 1,
                "save_every": 2,
                "diagnostic_interval": 1,
                "seed": 23,
                "require_source_force": True,
            },
            "flow": {
                "flow_blocks": 2,
                "hidden_irreps": "8x0e + 2x1o + 1x1e + 1x2e",
                "conditioning_layers": [0, 1],
                "radial_basis": 4,
                "edge_embedding_dim": 3,
                "time_embedding_dim": 8,
                "atom_identity_dim": 4,
                "max_spatial_neighbors": 3,
                "spatial_cutoff_angstrom": 6.0,
                "sigma_scale": 0.1,
                "remove_center_of_mass_noise": True,
                "geometry_scale": 1.0,
                "geometry": {
                    "bond_weight": 1.0,
                    "angle_weight": 0.1,
                    "peptide_weight": 0.1,
                    "backbone_torsion_weight": 0.05,
                    "sidechain_torsion_weight": 0.05,
                    "chirality_weight": 0.05,
                    "clash_weight": 0.02,
                    "clash_min_distance": 1.5,
                },
            },
            "data": {
                "data_dir": "unused-in-unit-test",
                "represented_scope": "heavy_atom",
                "frames_per_trajectory": 4,
                "max_domains": None,
                "max_residues": None,
                "temperatures": None,
                "replicas": None,
                "quarantine_path": None,
                "coord_quarantine_path": None,
                "future_lag_frames": 1,
                "temporal_block_size": 16,
                "same_domain_validation_fraction": 0.2,
                "unseen_domain_validation_fraction": 0.2,
                "split_seed": 23,
            },
            "initialization": {"init_upstream_checkpoint": None, "resume_joint_checkpoint": None},
            "output": {
                "directory": "unused-in-unit-test",
                "checkpoint_name": "checkpoint.pt",
                "metrics_name": "metrics.jsonl",
            },
        },
        upstream,
    )


def tiny_sample() -> HeavyFlowSample:
    c = condition()
    c.provenance = HeavyFlowProvenance(
        replica=("0",), domain=("fixture",), frame=(1,),
        history_frames=((0, 0, 1),), future_frame=(2,),
    )
    force = torch.tensor(
        [[[0.7, -0.2, 0.4], [-0.4, 0.9, 0.1], [0.3, 0.2, -0.5],
          [-0.8, 0.1, 0.6], [0.5, -0.7, 0.3], [0.2, 0.4, 0.8]]],
        dtype=torch.float32,
    )
    displacement = torch.tensor(
        [[[0.02, -0.01, 0.03], [-0.03, 0.04, 0.02], [0.01, 0.03, -0.02],
          [0.04, -0.02, 0.01], [-0.01, 0.02, 0.03], [0.03, 0.01, -0.04]]],
    )
    target = HeavyFlowTargets(
        force_current=force,
        x_future=c.current_positions + displacement,
        force_mask=c.atom_mask.clone(),
        future_mask=c.atom_mask.clone(),
        provenance=c.provenance,
    )
    return HeavyFlowSample(c, target)


def make_model():
    torch.manual_seed(37)
    upstream = _stage3_config()
    joint = tiny_joint_config(upstream)
    normalizer = ForceNormalizer(scale=1.7, count=18)
    model = build_joint_model(upstream, joint, normalizer=normalizer, device="cpu")
    return upstream, joint, normalizer, model


def _finite_nonzero(grads) -> bool:
    present = [grad for grad in grads if grad is not None]
    return bool(present) and all(bool(torch.isfinite(grad).all()) for grad in present) and sum(
        float(grad.detach().float().square().sum()) for grad in present
    ) > 0.0


def test_normalized_component_mse_uses_sample_and_component_means_and_scale_invariant():
    mean = torch.tensor([[[3.0, 3.0, 3.0], [0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    target = torch.zeros_like(mean)
    mask = torch.tensor([[True, False], [True, True]])
    scale = ForceNormalizer(scale=1.0, count=4)
    loss, _ = masked_normalized_force_mse(mean, target, mask, scale)
    expected = (9.0 + (1.0 / 3.0)) / 2.0
    assert torch.allclose(loss, torch.tensor(expected))
    scaled, _ = masked_normalized_force_mse(mean * 8.0, target, mask, ForceNormalizer(scale=8.0, count=4))
    assert torch.allclose(loss, scaled)


def test_force_only_gradient_reaches_mean_path_but_not_decoder_or_variance():
    _, joint, normalizer, model = make_model()
    c = tiny_sample().condition
    bundle = model.encode_condition(c)
    sample = tiny_sample()
    force_loss, _ = masked_normalized_force_mse(
        bundle.force_mean, sample.targets.force_current, sample.targets.force_mask, normalizer
    )
    groups = joint_parameter_groups(model)
    params = [p for values in groups.values() for p in values]
    gradients = torch.autograd.grad(force_loss, params, allow_unused=True)
    by_group = {}
    offset = 0
    for name, values in groups.items():
        by_group[name] = gradients[offset:offset + len(values)]
        offset += len(values)
    assert _finite_nonzero(by_group["context"])
    assert _finite_nonzero(by_group["physics"])
    assert _finite_nonzero(by_group["force_mean"])
    assert all(g is None for g in by_group["decoder"])
    assert all(p.grad is None for m in (model.force_head.variance_norm, model.force_head.logvar) for p in m.parameters())


def test_flow_only_gradient_reaches_consumed_pair_latent_physics_and_context():
    _, _, _, model = make_model()
    sample = tiny_sample()
    bundle = model.encode_condition(sample.condition)
    bundle.physics_state.edge_scalar.retain_grad()
    noise = torch.arange(sample.targets.x_future.numel(), dtype=sample.targets.x_future.dtype).reshape_as(
        sample.targets.x_future
    ) * 0.01
    path = build_flow_path(
        sample.condition.current_positions, sample.targets.x_future,
        atom_mask=sample.condition.atom_mask, future_mask=sample.targets.future_mask,
        lag=sample.condition.lag, flow_time=torch.tensor([0.43]),
        noise=noise,
    )
    velocity = model.velocity(bundle, path.x_s, path.flow_time, recompute_spatial=True)
    loss = rectified_flow_loss(velocity, path.target_velocity, path.mask)
    physics_parameters = list(model.predictor.parameters())
    context_parameters = [p for p in model.context_encoder.parameters() if p.requires_grad]
    physics_grads = torch.autograd.grad(loss, physics_parameters, allow_unused=True, retain_graph=True)
    context_grads = torch.autograd.grad(loss, context_parameters, allow_unused=True, retain_graph=True)
    force_mean_grads = torch.autograd.grad(
        loss, model.force_head.vector_weight, allow_unused=True, retain_graph=True
    )
    pair_grad = torch.autograd.grad(loss, bundle.physics_state.edge_scalar, allow_unused=True)[0]
    assert _finite_nonzero(physics_grads)
    assert _finite_nonzero(context_grads)
    assert _finite_nonzero(force_mean_grads)
    assert pair_grad is not None and torch.isfinite(pair_grad).all() and pair_grad.norm() > 0
    assert all(p.grad is None for p in model.context_encoder.geometry_encoder.sequence_encoder.backend.parameters())
    assert all(p.grad is None for m in (model.force_head.variance_norm, model.force_head.logvar) for p in m.parameters())


@pytest.mark.parametrize("reflection", [False, True])
def test_joint_current_history_and_generated_path_equivariance(reflection):
    _, _, _, model = make_model()
    model.eval()
    c = tiny_sample().condition
    q = o3.rand_matrix()
    if reflection:
        q = -q
    translation = torch.tensor([1.2, -2.1, 0.7])
    rotate = lambda value: value @ q.T
    moved_condition = replace(c, x_history=rotate(c.x_history) + translation)

    base = model.encode_condition(c)
    moved = model.encode_condition(moved_condition)
    torch.testing.assert_close(
        moved.atom_context,
        base.atom_context @ model.context_encoder.output_irreps.D_from_matrix(q).T,
        atol=3e-4, rtol=3e-4,
    )
    torch.testing.assert_close(moved.residue_context, base.residue_context, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(moved.force_mean, rotate(base.force_mean), atol=3e-4, rtol=3e-4)
    for field in ("atom_scalar", "edge_scalar", "force_logvar"):
        torch.testing.assert_close(
            getattr(moved.physics_state, field), getattr(base.physics_state, field), atol=3e-4, rtol=3e-4
        )
    torch.testing.assert_close(
        moved.physics_state.atom_vector,
        rotate(base.physics_state.atom_vector), atol=3e-4, rtol=3e-4,
    )
    torch.testing.assert_close(
        moved.physics_state.atom_axial,
        rotate(base.physics_state.atom_axial) * torch.det(q), atol=3e-4, rtol=3e-4,
    )

    x = c.current_positions + torch.randn_like(c.current_positions) * 0.03
    time = torch.tensor([0.42])
    velocity = model.velocity(base, x, time)
    moved_velocity = model.velocity(moved, rotate(x) + translation, time)
    torch.testing.assert_close(moved_velocity, rotate(velocity), atol=3e-4, rtol=3e-4)


def test_joint_updates_checkpoint_resume_and_v4_stage3_init(tmp_path):
    upstream, joint, normalizer, model = make_model()
    sample = tiny_sample()
    optimizer = build_joint_optimizer(model, joint)
    groups = joint_parameter_groups(model)
    before = {name: [p.detach().clone() for p in values] for name, values in groups.items()}
    body_before = [p.detach().clone() for p in model.context_encoder.geometry_encoder.sequence_encoder.backend.parameters()]
    variance_before = [p.detach().clone() for m in (model.force_head.variance_norm, model.force_head.logvar) for p in m.parameters()]
    flow_generator = torch.Generator(device="cpu").manual_seed(31)
    metrics = train_joint_steps(
        model, [sample], optimizer, normalizer=normalizer, joint_config=joint,
        steps=2, flow_generator=flow_generator, require_provenance=True,
    )
    assert len(metrics) == 2
    assert all(torch.isfinite(torch.tensor(m["loss"])) for m in metrics)
    assert metrics[0]["flow_grad_physics"] > 0 and metrics[0]["force_grad_context"] > 0
    for name, params in groups.items():
        assert any(not torch.equal(old, p) for old, p in zip(before[name], params)), name
    assert all(torch.equal(old, p) for old, p in zip(body_before, model.context_encoder.geometry_encoder.sequence_encoder.backend.parameters()))
    assert all(torch.equal(old, p) for old, p in zip(variance_before, (p for m in (model.force_head.variance_norm, model.force_head.logvar) for p in m.parameters())))
    assert all(not p.requires_grad for m in (model.force_head.variance_norm, model.force_head.logvar) for p in m.parameters())

    manifest = PhysicsSplitManifest(
        train=[PhysicsFrameKey("fixture", "320", "0", 1)],
        same_domain_validation=[], unseen_domain_validation=[], temporal_block_size=16,
    )
    checkpoint = tmp_path / "joint.pt"
    save_joint_checkpoint(
        checkpoint, model, optimizer, normalizer=normalizer,
        upstream_config=upstream, joint_config=joint, split_manifest=manifest,
        data_provenance={"pair_key_sha256": "fixture"},
        init_provenance={"kind": "v4_joint_scratch"}, global_step=2,
        flow_generator=flow_generator, metrics=metrics[-1],
    )
    resumed, resumed_optimizer, resumed_normalizer, payload = load_joint_checkpoint(
        checkpoint, joint_config=joint, upstream_config=upstream, device="cpu",
    )
    assert payload["step"] == 2 and resumed_normalizer == normalizer
    assert resumed_optimizer.state_dict()["state"]
    model.eval()
    resumed.eval()
    first = model.encode_condition(sample.condition)
    second = resumed.encode_condition(sample.condition)
    assert torch.equal(first.force_mean, second.force_mean)
    assert torch.equal(first.physics_state.atom_scalar, second.physics_state.atom_scalar)
    assert torch.equal(first.physics_state.edge_scalar, second.physics_state.edge_scalar)

    changed_objective = {
        **joint,
        "training": {**joint["training"], "lambda_force": 3.0, "lambda_flow": 6.0},
        "flow": {**joint["flow"], "geometry_scale": 0.0},
    }
    with pytest.raises(ValueError, match="resume config differs"):
        load_joint_checkpoint(checkpoint, joint_config=changed_objective, upstream_config=upstream)
    changed_resume, _, _, _ = load_joint_checkpoint(
        checkpoint, joint_config=changed_objective, upstream_config=upstream,
        allow_objective_change=True,
    )
    assert torch.equal(first.force_mean, changed_resume.encode_condition(sample.condition).force_mean)

    # Exercise the compatible Stage 3 weight-init route with one actual tiny
    # force-supervised update; the new joint optimizer must start fresh.
    stage3 = build_stage3_model(upstream, device="cpu", force_scale=normalizer.scale)
    stage3_optimizer = torch.optim.AdamW(stage3.parameters(), lr=1e-4)
    train_physics_steps(stage3, [sample], stage3_optimizer, normalizer=normalizer, steps=1)
    stage3_path = tmp_path / "stage3-trained-fixture.pt"
    save_stage3_checkpoint(
        stage3_path, stage3, normalizer=normalizer, split_manifest=manifest,
        config=upstream, optimizer=stage3_optimizer, step=1,
    )
    joint_init = build_joint_model(upstream, joint, normalizer=normalizer, device="cpu")
    loaded_normalizer, provenance = _load_init_checkpoint(
        stage3_path, upstream_config=upstream, model=joint_init,
    )
    assert loaded_normalizer == normalizer
    assert provenance["optimizer_state_reused"] is False
    assert not joint_init.upstream_is_frozen
    assert not joint_init.force_head.vector_weight.detach().eq(0).all()
    assert all(not p.requires_grad for p in joint_init.context_encoder.geometry_encoder.sequence_encoder.backend.parameters())


def test_joint_steps_accumulate_microbatches_into_one_update():
    upstream, joint, normalizer, model = make_model()
    joint["training"]["diagnostic_interval"] = 0
    samples = [tiny_sample(), tiny_sample()]
    optimizer = build_joint_optimizer(model, joint)
    generator = torch.Generator(device="cpu").manual_seed(43)
    metrics = train_joint_steps(
        model, samples, optimizer, normalizer=normalizer, joint_config=joint,
        steps=1, flow_generator=generator, batch_size=2, microbatch_size=1,
        require_provenance=True,
    )
    assert len(metrics) == 1
    assert torch.isfinite(torch.tensor(metrics[0]["loss"]))
    assert metrics[0]["grad_norm_preclip"] > 0


def test_zero_geometry_scale_skips_geometry_calculation(monkeypatch):
    upstream, joint, normalizer, model = make_model()
    joint["flow"]["geometry_scale"] = 0.0
    joint["training"]["diagnostic_interval"] = 0
    monkeypatch.setattr(
        joint_trainer,
        "compute_geometry_regularization",
        lambda *args, **kwargs: pytest.fail("geometry calculation should be skipped"),
    )
    optimizer = build_joint_optimizer(model, joint)
    metrics = train_joint_steps(
        model, [tiny_sample()], optimizer, normalizer=normalizer,
        joint_config=joint, steps=1,
        flow_generator=torch.Generator(device="cpu").manual_seed(47),
        require_provenance=True,
    )
    assert metrics[0]["geometry_loss"] == 0.0
    assert metrics[0]["weighted_geometry_loss"] == 0.0
    assert metrics[0]["loss"] == pytest.approx(
        metrics[0]["weighted_flow_loss"] + metrics[0]["weighted_force_loss"],
        rel=1e-6,
    )


def test_joint_resume_rejects_missing_v4_architecture(tmp_path):
    upstream = _stage3_config()
    joint = tiny_joint_config(upstream)
    bad = tmp_path / "legacy-v2.pt"
    torch.save({"stage": "stage4_joint_force_flow", "architecture_version": "heavy_flow_v2_geometry_context_pair_messages"}, bad)
    with pytest.raises(ValueError, match="architecture checkpoint"):
        load_joint_checkpoint(bad, joint_config=joint, upstream_config=upstream)


def test_joint_corpus_pairs_use_pinned_global_roles_and_exact_chunk_domains(monkeypatch):
    upstream = _stage3_config()
    joint = tiny_joint_config(upstream)
    corpus = build_plan(
        [(f"data/mdcath_dataset_d{i}.h5", 100 + i) for i in range(20)],
        repo_id="test/data", revision="fixed-sha", chunk_size=10,
    )
    domains = {entry["domain"] for entry in chunk_entries(corpus, 0)}
    index = [PhysicsFrameKey(domain, "320", "0", frame) for domain in domains for frame in range(4)]

    class FakeReader:
        quarantine = {}

        def __init__(self, values):
            self.index = values

    class FakePairs:
        def __init__(self, reader, keys, **kwargs):
            self.keys = list(keys)
            self.excluded_keys = []

        def __len__(self):
            return len(self.keys)

    monkeypatch.setattr(
        "experiments.heavy_flow.train_joint_force_flow.HeavyFlowTemporalPairDataset", FakePairs
    )
    dataset, manifest, summary = build_joint_training_pairs(
        FakeReader(index), upstream, joint, corpus_plan=corpus, corpus_chunk_index=0,
    )
    train_domains = set(corpus["splits"]["train"])
    assert set(key.domain for key in dataset.keys) <= train_domains
    assert manifest.metadata["split_type"] == "fixed_corpus_domains"
    assert summary["corpus_plan_digest"] == corpus["digest"]
    assert summary["corpus_chunk_domain_count"] == len(domains)
    assert summary["eligible_pair_count"] == len(dataset)

    with pytest.raises(ValueError, match="domain set differs"):
        build_joint_training_pairs(
            FakeReader(index + [PhysicsFrameKey("not-in-plan", "320", "0", 1)]),
            upstream, joint, corpus_plan=corpus, corpus_chunk_index=0,
        )
