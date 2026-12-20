"""Actor + Critic shape and action-bounding unit tests."""
from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from src.agent.policy import Actor, ActorCriticConfig, Critic, squash_action


def _cfg() -> ActorCriticConfig:
    return ActorCriticConfig(feat_dim=64, mlp_hidden=32, mlp_layers=2)


def test_squash_action_steer_in_minus_one_to_one() -> None:
    raw = torch.tensor([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]])
    out = squash_action(raw)
    assert out[0, 0].item() == pytest.approx(1.0, abs=1e-3)
    assert out[1, 0].item() == pytest.approx(-1.0, abs=1e-3)


def test_squash_action_throttle_and_brake_in_zero_to_one() -> None:
    raw = torch.tensor([[0.0, 10.0, -10.0]])
    out = squash_action(raw)
    assert out[0, 1].item() == pytest.approx(1.0, abs=1e-3)  # throttle high
    assert out[0, 2].item() == pytest.approx(0.0, abs=1e-3)  # brake low


def test_squash_action_zero_raw_gives_neutral_action() -> None:
    raw = torch.zeros(1, 3)
    out = squash_action(raw)
    # tanh(0) = 0 → steer 0, throttle 0.5, brake 0.5
    assert out[0, 0].item() == pytest.approx(0.0)
    assert out[0, 1].item() == pytest.approx(0.5)
    assert out[0, 2].item() == pytest.approx(0.5)


def test_squash_action_rejects_wrong_action_dim() -> None:
    with pytest.raises(ValueError):
        squash_action(torch.zeros(1, 5))


def test_actor_sample_returns_action_in_env_box() -> None:
    cfg = _cfg()
    actor = Actor(cfg)
    feat = torch.randn(8, cfg.feat_dim)
    action, log_prob = actor.sample(feat)
    assert action.shape == (8, cfg.action_dim)
    assert log_prob.shape == (8,)
    # Steer in [-1, 1]
    assert (action[:, 0] >= -1.0 - 1e-6).all()
    assert (action[:, 0] <= 1.0 + 1e-6).all()
    # Throttle/brake in [0, 1]
    for col in (1, 2):
        assert (action[:, col] >= 0.0 - 1e-6).all()
        assert (action[:, col] <= 1.0 + 1e-6).all()


def test_actor_deterministic_uses_mean_only() -> None:
    cfg = _cfg()
    actor = Actor(cfg)
    feat = torch.randn(4, cfg.feat_dim)
    a1 = actor.deterministic(feat)
    a2 = actor.deterministic(feat)
    # Deterministic call must be reproducible
    torch.testing.assert_close(a1, a2)
    assert a1.shape == (4, cfg.action_dim)


def test_actor_sample_grad_flows_to_params() -> None:
    cfg = _cfg()
    actor = Actor(cfg)
    feat = torch.randn(4, cfg.feat_dim, requires_grad=True)
    action, _ = actor.sample(feat)
    action.sum().backward()
    assert all(p.grad is not None for p in actor.parameters())


def test_critic_returns_scalar_per_input() -> None:
    cfg = _cfg()
    critic = Critic(cfg)
    feat = torch.randn(3, 7, cfg.feat_dim)  # (B, T, D)
    v = critic(feat)
    assert v.shape == (3, 7)


def test_actor_works_on_3d_tensor_for_imagination_rollouts() -> None:
    """Actor must accept (B, H, feat) — used during imagination unroll."""
    cfg = _cfg()
    actor = Actor(cfg)
    feat = torch.randn(2, 5, cfg.feat_dim)
    action, log_prob = actor.sample(feat)
    assert action.shape == (2, 5, cfg.action_dim)
    assert log_prob.shape == (2, 5)


def test_config_rejects_non_positive_feat_dim() -> None:
    with pytest.raises(ValidationError):
        ActorCriticConfig(feat_dim=0)
    with pytest.raises(ValidationError):
        ActorCriticConfig(feat_dim=64, action_dim=0)
