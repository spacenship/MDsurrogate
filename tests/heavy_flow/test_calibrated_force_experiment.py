"""Regression tests for the separate variance experiment, not production loss."""
import math
from types import SimpleNamespace

import pytest
import torch

from experiments.heavy_flow.calibrated_force import (
    CalibratedForceHead, calibrated_objective, force_diagnostics,
)
from force_md.heavy_flow.force_head import ForceDistribution
from force_md.heavy_flow.physics_types import PhysicsState


def state(n=4):
    return PhysicsState(atom_scalar=torch.randn(n, 4), atom_vector=torch.randn(n, 2, 3),
                        atom_axial=torch.zeros(n, 1, 3), edge_scalar=torch.zeros(0, 1),
                        atom_batch=torch.zeros(n, dtype=torch.long), atom_local=torch.arange(n),
                        batch_size=1, max_atoms=n)


def sample(y, mask=None):
    if mask is None:
        mask = torch.ones(y.shape[:2], dtype=torch.bool)
    return SimpleNamespace(condition=SimpleNamespace(atom_mask=mask),
                           targets=SimpleNamespace(force_current=y, force_mask=mask))


def test_initial_variance_matches_train_reference_and_preserves_mean():
    torch.manual_seed(4)
    h = CalibratedForceHead(4, vector_channels=2, force_scale=27)
    s = state()
    out = h(s)
    torch.testing.assert_close(out.force_logvar, torch.full((1, 4, 1), 2*math.log(27)))
    torch.testing.assert_close(out.force_mean[0], torch.einsum('nvc,v->nc', s.atom_vector, h.vector_weight))


def test_large_positive_raw_still_has_corrective_gradient_above_old_cap():
    h = CalibratedForceHead(4, vector_channels=2, force_scale=27)
    with torch.no_grad():
        h.logvar.bias.fill_(67)
    out = h(state())
    assert out.force_logvar.min() > 10  # old loss would silently clamp this
    loss = calibrated_objective(out, sample(torch.zeros_like(out.force_mean)), 27)
    loss.backward()
    assert torch.isfinite(h.logvar.bias.grad).all()
    assert h.logvar.bias.grad.item() > 0  # gradient descent must reduce excessive variance


def test_nll_units_masks_and_no_reintroduced_clamp():
    scale = 27.
    mu = torch.tensor([[[1., 2., 3.], [float('nan')]*3]])
    y = torch.zeros_like(mu)
    lv = torch.tensor([[[12.], [float('nan')]]])
    mask = torch.tensor([[True, False]])
    pred = ForceDistribution(mu, lv)
    actual = calibrated_objective(pred, sample(y, mask), scale)
    expected = 14/(2*math.exp(12)) + 1.5*(12-2*math.log(scale))
    assert actual.item() == pytest.approx(expected, abs=2e-6)
    # Unit conversion changes both scale and outputs, leaving normalized NLL unchanged.
    converted = ForceDistribution(mu*10, lv+2*math.log(10))
    torch.testing.assert_close(actual, calibrated_objective(converted, sample(y*10, mask), scale*10))


def test_gaussian_calibration_metrics_have_expected_reference():
    torch.manual_seed(9)
    y = torch.randn(1, 20000, 3)*3
    pred = ForceDistribution(torch.zeros_like(y), torch.full((1, 20000, 1), math.log(9)))
    metrics = force_diagnostics(pred, sample(y), 3)
    assert metrics['z2_mean'] == pytest.approx(1, abs=.025)
    assert metrics['coverage_68'] == pytest.approx(.682689, abs=.01)
    assert metrics['coverage_95'] == pytest.approx(.95, abs=.006)


def test_equal_protein_weighting_and_empty_rejected():
    mu = torch.zeros(2, 2, 3)
    y = torch.tensor([[[1., 1., 1.], [float('nan')]*3], [[2., 2., 2.], [2., 2., 2.]]])
    mask = torch.tensor([[True, False], [True, True]])
    pred = ForceDistribution(mu, torch.zeros(2, 2, 1))
    assert calibrated_objective(pred, sample(y, mask), 1).item() == pytest.approx((1.5+6)/2)
    with pytest.raises(ValueError, match='no valid'):
        calibrated_objective(pred, sample(y, torch.zeros_like(mask)), 1)


def test_experimental_checkpoint_reloads_without_production_latest(tmp_path, monkeypatch):
    from experiments.heavy_flow import train_physics
    from experiments.heavy_flow.calibrated_force import save_experiment, load_experiment
    from force_md.heavy_flow.force_head import ForceHead

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.upstream = torch.nn.Linear(4, 4)
            self.force_head = ForceHead(4, vector_channels=2)

    monkeypatch.setattr(train_physics, 'build_stage3_model', lambda config, device: Model().to(device))
    model = Model()
    model.force_head = CalibratedForceHead(4, vector_channels=2, force_scale=27)
    optimizer = torch.optim.AdamW(model.parameters())
    fixture = state()
    expected = model.force_head(fixture)
    path = tmp_path / 'experiment.pt'
    save_experiment(path, model, config={}, metadata={'normalizer': {'scale': 27}},
                    optimizer=optimizer, step=0)
    restored, payload = load_experiment(path)
    actual = restored.force_head(fixture)
    torch.testing.assert_close(expected.force_mean, actual.force_mean)
    torch.testing.assert_close(expected.force_logvar, actual.force_logvar)
    torch.testing.assert_close(model.upstream.weight, restored.upstream.weight)
    assert payload['stage'] == 'experimental_calibrated_force_v1'
