"""WorldModel.imagine_from — burn-in + open-loop imagination shapes."""
from __future__ import annotations

import torch

from src.agent.world_model import RSSMConfig, WorldModel


def _small_cfg() -> RSSMConfig:
    return RSSMConfig(
        deter_dim=16, stoch_dim=4, embed_dim=16, mlp_hidden=16, mlp_layers=2,
        sequence_length=8, batch_size=4,
    )


def test_imagine_from_returns_horizon_length_predictions() -> None:
    cfg = _small_cfg()
    wm = WorldModel(cfg)
    batch, ctx, horizon = 2, 6, 10
    ctx_obs = {
        "raycast": torch.rand(batch, ctx, cfg.obs_raycast_dim),
        "ego_state": torch.randn(batch, ctx, cfg.obs_ego_dim),
        "goal_relative": torch.randn(batch, ctx, cfg.obs_goal_dim),
        "lane_sense": torch.randn(batch, ctx, cfg.obs_lane_sense_dim),
    }
    ctx_actions = torch.randn(batch, ctx, cfg.action_dim)
    future_actions = torch.randn(batch, horizon, cfg.action_dim)
    out = wm.imagine_from(ctx_obs, ctx_actions, future_actions)
    assert out["feat"].shape == (batch, horizon, cfg.feat_dim)
    assert out["reward_pred"].shape == (batch, horizon)
    assert out["continue_logits"].shape == (batch, horizon)
    assert out["recon"]["raycast"].shape == (batch, horizon, cfg.obs_raycast_dim)
    assert out["recon"]["ego_state"].shape == (batch, horizon, cfg.obs_ego_dim)


def test_imagine_from_runs_under_no_grad() -> None:
    """Ensure no gradient is built up during diagnostic rollout."""
    cfg = _small_cfg()
    wm = WorldModel(cfg)
    ctx_obs = {
        "raycast": torch.rand(1, 4, cfg.obs_raycast_dim),
        "ego_state": torch.randn(1, 4, cfg.obs_ego_dim),
        "goal_relative": torch.randn(1, 4, cfg.obs_goal_dim),
        "lane_sense": torch.randn(1, 4, cfg.obs_lane_sense_dim),
    }
    out = wm.imagine_from(
        ctx_obs,
        torch.randn(1, 4, cfg.action_dim),
        torch.randn(1, 5, cfg.action_dim),
    )
    assert not out["feat"].requires_grad
    assert not out["reward_pred"].requires_grad
