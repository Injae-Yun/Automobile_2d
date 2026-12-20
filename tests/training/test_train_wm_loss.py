"""Tests for train_wm._compute_loss toggle branching (Phase 8.1 Stage 1)."""
from __future__ import annotations

import torch

from src.agent.world_model.types import RSSMConfig
from src.training.train_wm import _compute_loss
from src.training.wm_config import WMTrainConfig


def _fake_forward_output(B: int = 2, T: int = 4) -> dict[str, object]:
    rssm = RSSMConfig()
    return {
        "recon": {
            "raycast": torch.randn(B, T, rssm.obs_raycast_dim),
            "ego_state": torch.randn(B, T, rssm.obs_ego_dim),
            "goal_relative": torch.randn(B, T, rssm.obs_goal_dim),
            "lane_sense": torch.randn(B, T, rssm.obs_lane_sense_dim),
        },
        "post_mean": torch.randn(B, T, rssm.stoch_dim),
        "post_std": torch.ones(B, T, rssm.stoch_dim) * 0.5,
        "prior_mean": torch.randn(B, T, rssm.stoch_dim),
        "prior_std": torch.ones(B, T, rssm.stoch_dim) * 0.5,
        "reward_pred": torch.randn(B, T),
        "continue_logits": torch.randn(B, T),
    }


def _fake_batch(B: int = 2, T: int = 4) -> dict[str, object]:
    rssm = RSSMConfig()
    return {
        "obs_seq": {
            "raycast": torch.randn(B, T, rssm.obs_raycast_dim),
            "ego_state": torch.randn(B, T, rssm.obs_ego_dim),
            "goal_relative": torch.randn(B, T, rssm.obs_goal_dim),
            "lane_sense": torch.randn(B, T, rssm.obs_lane_sense_dim),
        },
        "reward": torch.randn(B, T),
        "done": torch.zeros(B, T, dtype=torch.bool),
    }


def test_compute_loss_v2_default() -> None:
    cfg = WMTrainConfig()
    out = _fake_forward_output()
    batch = _fake_batch()
    losses = _compute_loss(out, batch, cfg)
    for k in ("total", "recon", "reward", "continue", "kl"):
        assert k in losses
        assert torch.isfinite(losses[k])


def test_compute_loss_v3_toggles_run() -> None:
    cfg = WMTrainConfig(
        rssm=RSSMConfig(use_balanced_kl=True, use_symlog_reward=True, kl_alpha=0.8)
    )
    out = _fake_forward_output()
    batch = _fake_batch()
    losses = _compute_loss(out, batch, cfg)
    for k in ("total", "recon", "reward", "continue", "kl"):
        assert torch.isfinite(losses[k])


def test_symlog_reward_branch_changes_reward_loss() -> None:
    """Same forward output + batch — symlog branch yields different reward loss
    than V2 (mse on raw reward)."""
    out = _fake_forward_output()
    batch = _fake_batch()
    # Make rewards heavy-tailed so symlog actually changes the value.
    batch["reward"] = torch.tensor([[10.0, -10.0, 1.0, 0.0], [5.0, 100.0, -1.0, 2.0]])
    cfg_v2 = WMTrainConfig()
    cfg_v3 = WMTrainConfig(rssm=RSSMConfig(use_symlog_reward=True))
    rew_v2 = _compute_loss(out, batch, cfg_v2)["reward"].item()
    rew_v3 = _compute_loss(out, batch, cfg_v3)["reward"].item()
    assert rew_v2 != rew_v3
