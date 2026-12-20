"""imagine_with_actor — shape and gradient flow."""
from __future__ import annotations

import torch

from src.agent.policy import Actor, ActorCriticConfig
from src.agent.world_model import RSSMConfig, WorldModel
from src.training.dreamer_imagine import imagine_with_actor


def _small_setup() -> tuple[WorldModel, Actor, dict[str, torch.Tensor]]:
    rssm_cfg = RSSMConfig(
        deter_dim=16, stoch_dim=4, embed_dim=16, mlp_hidden=16, mlp_layers=2,
        sequence_length=4, batch_size=2,
    )
    wm = WorldModel(rssm_cfg)
    for p in wm.parameters():
        p.requires_grad = False
    ac_cfg = ActorCriticConfig(
        feat_dim=rssm_cfg.feat_dim, action_dim=rssm_cfg.action_dim,
        mlp_hidden=16, mlp_layers=2,
    )
    actor = Actor(ac_cfg)
    init = wm.rssm.initial_state(batch_size=4, device=torch.device("cpu"))
    return wm, actor, init


def test_imagine_with_actor_returns_horizon_length_tensors() -> None:
    wm, actor, init = _small_setup()
    horizon = 7
    out = imagine_with_actor(wm, actor, init, horizon)
    feat_dim = wm.cfg.feat_dim
    action_dim = wm.cfg.action_dim
    assert out["feat"].shape == (4, horizon, feat_dim)
    assert out["actions"].shape == (4, horizon, action_dim)
    assert out["log_probs"].shape == (4, horizon)
    assert out["reward_pred"].shape == (4, horizon)
    assert out["continue_logits"].shape == (4, horizon)


def test_imagine_with_actor_actions_are_in_env_box() -> None:
    wm, actor, init = _small_setup()
    out = imagine_with_actor(wm, actor, init, horizon=5)
    a = out["actions"]
    assert (a[..., 0] >= -1.0 - 1e-5).all() and (a[..., 0] <= 1.0 + 1e-5).all()
    for col in (1, 2):
        assert (a[..., col] >= 0.0 - 1e-5).all()
        assert (a[..., col] <= 1.0 + 1e-5).all()


def test_imagine_with_actor_gradient_reaches_actor_only() -> None:
    """Backprop on the imagined reward should update actor params; WM is frozen."""
    wm, actor, init = _small_setup()
    out = imagine_with_actor(wm, actor, init, horizon=4)
    out["reward_pred"].sum().backward()
    actor_grads = [p.grad for p in actor.parameters()]
    assert all(g is not None for g in actor_grads)
    # WM params are frozen, so should have no .grad accumulated
    for p in wm.parameters():
        assert p.grad is None or torch.all(p.grad == 0)
