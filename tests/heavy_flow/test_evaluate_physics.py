from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from experiments.heavy_flow.evaluate_physics import evaluate_model, select_manifest
from force_md.heavy_flow.force_losses import ForceNormalizer
from force_md.heavy_flow.physics_metrics import compute_force_metrics
from force_md.heavy_flow.types import HeavyFlowSample, HeavyFlowTargets
from tests.heavy_flow.test_stage2_seq_geo import condition


class FixedModel(torch.nn.Module):
    def forward(self, cond):
        assert not self.training
        assert not torch.is_grad_enabled()
        return SimpleNamespace(force_mean=torch.ones_like(cond.current_positions),
                               force_logvar=torch.zeros_like(cond.current_positions[..., :1]))


def sample(n):
    c = condition()
    keep_bonds = (c.bond_index < n).all(dim=1)
    c = replace(c, x_history=c.x_history[:, :, :n], atom_type=c.atom_type[:, :n],
                atom_name=c.atom_name[:, :n], atom_mask=c.atom_mask[:, :n],
                atom_to_residue=c.atom_to_residue[:, :n], bond_index=c.bond_index[:, :, keep_bonds[0]],
                bond_type=c.bond_type[:, keep_bonds[0]], is_backbone=c.is_backbone[:, :n],
                is_sidechain=c.is_sidechain[:, :n])
    target = torch.full_like(c.current_positions, 3.)
    mask = c.atom_mask.clone()
    mask[:, -1] = False
    target[:, -1] = 999.  # masked labels must not affect aggregation
    return HeavyFlowSample(c, HeavyFlowTargets(target, c.current_positions, force_mask=mask))


def test_streaming_variable_atoms_units_masks_and_export(tmp_path):
    result = evaluate_model(FixedModel(), (sample(n) for n in (3, 6)),
                            normalizer=ForceNormalizer(scale=2.), prediction_dir=tmp_path)
    assert result['num_frames'] == 2
    assert result['num_atoms'] == 7
    assert result['rmse'] == pytest.approx(2.)
    assert result['mae'] == pytest.approx(2.)
    assert result['zero_force_rmse'] == pytest.approx(3.)
    assert result['mean_frame_metrics']['variance_calibration_ratio'] == pytest.approx(4.)
    assert result['mean_frame_metrics']['normalized_nll'] == pytest.approx(6. - 3. * torch.log(torch.tensor(2.)).item())
    saved = torch.load(tmp_path / 'frame_000001.pt', weights_only=False)
    assert saved['force_mean'].shape == (1, 6, 3)
    assert torch.equal(saved['force_mean'], torch.ones(1, 6, 3))
    assert 'atom_to_residue' in saved and 'provenance' in saved


def test_padded_batches_match_framewise_metrics_and_trim_exports(tmp_path):
    framewise = evaluate_model(FixedModel(), (sample(n) for n in (3, 6)),
                               normalizer=ForceNormalizer(scale=2.))
    batched = evaluate_model(FixedModel(), (sample(n) for n in (3, 6)),
                             normalizer=ForceNormalizer(scale=2.), batch_size=2, prediction_dir=tmp_path)
    for key in ("num_frames", "num_atoms", "force_unit", "rmse", "mae", "zero_force_rmse"):
        assert batched[key] == pytest.approx(framewise[key])
    assert batched["mean_frame_metrics"] == pytest.approx(framewise["mean_frame_metrics"])
    saved = torch.load(tmp_path / 'frame_000000.pt', weights_only=False)
    assert saved['force_mean'].shape == (1, 3, 3)


def test_empty_and_nonfinite_fail():
    with pytest.raises(ValueError, match='empty'):
        evaluate_model(FixedModel(), [], normalizer=ForceNormalizer(scale=1.))
    s = sample(3)
    s.targets.force_current[0, 0, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        evaluate_model(FixedModel(), [s], normalizer=ForceNormalizer(scale=1.))


def test_calibration_uses_squared_residual():
    result = compute_force_metrics(torch.zeros(1, 2, 3), torch.full((1, 2, 3), 4.),
                                  force_logvar=torch.zeros(1, 2, 1))
    assert result['variance_calibration_ratio'] == pytest.approx(16.)


def test_saved_split_not_resampled():
    checkpoint = {'split_manifest': {'train': [('a', '320', '0', 0)],
        'same_domain_validation': [('a', '320', '0', 8)], 'unseen_domain_validation': []}}
    result = select_manifest(checkpoint, None)
    assert result.same_domain_validation[0].frame == 8


def test_mismatched_corpus_plan_rejected(monkeypatch):
    monkeypatch.setattr('experiments.heavy_flow.evaluate_physics.load_plan', lambda path: {'digest': 'other'})
    checkpoint = {'split_manifest': {'train': [], 'same_domain_validation': [],
        'unseen_domain_validation': [], 'metadata': {'corpus_plan_digest': 'trained'}}}
    with pytest.raises(ValueError, match='provenance'):
        select_manifest(checkpoint, None, 'plan.json')
