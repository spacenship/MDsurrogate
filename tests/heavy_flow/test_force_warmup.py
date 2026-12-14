from dataclasses import replace

import pytest
import torch

from force_md.heavy_flow import ForceNormalizer, ForceLossConfig, force_loss
from force_md.heavy_flow.force_head import ForceDistribution
from experiments.heavy_flow.physics_runtime import PhysicsObjective
from experiments.heavy_flow.train_physics import build_stage3_model
from tests.heavy_flow.test_physics_runtime import runtime_config, samples


def test_normalized_mse_gradient_and_nll_boundary():
    sample = samples(1)[0]
    mean = torch.zeros_like(sample.targets.force_current, requires_grad=True)
    logvar = torch.zeros_like(mean[..., :1], requires_grad=True)
    prediction = ForceDistribution(mean, logvar)
    config = ForceLossConfig(mse_warmup_steps=2)
    normalizer = ForceNormalizer(scale=2.)
    def loss(step):
        return force_loss(prediction, sample.targets, sample.condition,
                          config=config, normalizer=normalizer, global_step=step)
    torch.testing.assert_close(loss(0), mean.new_tensor(0.0025))
    assert loss(1).item() == loss(0).item()
    loss(1).backward()
    assert mean.grad.abs().sum() > 0
    assert logvar.grad is None
    nll = force_loss(prediction, sample.targets, sample.condition, normalizer=normalizer)
    torch.testing.assert_close(loss(2), nll)
    torch.testing.assert_close(loss(None), nll)  # inference remains NLL
    loss(2).backward()
    assert logvar.grad.abs().sum() > 0


def test_mask_excludes_large_residual():
    sample = samples(1)[0]
    mask = sample.targets.force_mask.clone()
    mask[:, -1] = False
    target = sample.targets.force_current.clone()
    target[:, -1] = 1e10
    targets = replace(sample.targets, force_current=target, force_mask=mask)
    mean = torch.zeros_like(target, requires_grad=True)
    loss = force_loss(ForceDistribution(mean, mean[..., :1]), targets, sample.condition,
                      config=ForceLossConfig(mse_warmup_steps=1), global_step=0)
    torch.testing.assert_close(loss, mean.new_tensor(0.01))
    loss.backward()
    assert mean.grad[:, -1].count_nonzero() == 0


def test_warmup_trains_pair_path_then_variance():
    torch.manual_seed(73)
    model = build_stage3_model(runtime_config(), device="cpu")
    objective = PhysicsObjective(model, ForceNormalizer(scale=2.), ForceLossConfig(mse_warmup_steps=2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    variance = {k: p.detach().clone() for k, p in model.named_parameters() if "force_head.logvar" in k}
    assert variance
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(samples(1)[0], step)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for k, p in model.named_parameters() if "pair" in k)
        optimizer.step()
        if step < 2:
            for k, before in variance.items():
                torch.testing.assert_close(model.state_dict()[k], before, rtol=0, atol=0)
    assert any(not torch.equal(model.state_dict()[k], before) for k, before in variance.items())


@pytest.mark.parametrize("steps", [-1, 1.5, True])
def test_invalid_schedule(steps):
    with pytest.raises(ValueError, match="mse_warmup_steps"):
        ForceLossConfig(mse_warmup_steps=steps)
