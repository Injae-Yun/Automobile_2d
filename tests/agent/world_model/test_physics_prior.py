"""Phase 10 P4 tests: differentiable bicycle physics prior inside RSSM WorldModel."""
from __future__ import annotations

import math

import torch

from src.agent.world_model.rssm import WorldModel, bicycle_prior_step
from src.agent.world_model.types import RSSMConfig


def _dummy_obs(batch: int, seq_len: int, cfg: RSSMConfig) -> dict[str, torch.Tensor]:
    ego = torch.zeros(batch, seq_len, cfg.obs_ego_dim)
    ego[..., 0] = 10.0 / cfg.physics_max_speed  # 10 m/s
    ego[..., 2] = 1.0  # cos(0)
    return {
        "raycast": torch.full((batch, seq_len, cfg.obs_raycast_dim), 0.5),
        "ego_state": ego,
        "goal_relative": torch.zeros(batch, seq_len, cfg.obs_goal_dim),
        "lane_sense": torch.zeros(batch, seq_len, cfg.obs_lane_sense_dim),
    }


def test_bicycle_prior_step_matches_analytical_straight_accel() -> None:
    cfg = RSSMConfig(
        physics_prior=True,
        physics_dt=0.1,
        physics_max_speed=30.0,
        physics_throttle_force=3.5,
        physics_drag_coeff=0.0,
    )
    ego = torch.tensor([[10.0 / 30.0, 0.0, 1.0, 0.0, 0.1, 0.5]])
    action = torch.tensor([[0.0, 1.0, 0.0]])  # full throttle
    nxt = bicycle_prior_step(ego, action, cfg)
    assert math.isclose(float(nxt[0, 0] * 30.0), 10.35, rel_tol=1e-5)
    assert math.isclose(float(nxt[0, 4]), 0.1, abs_tol=1e-6)  # lane_offset persists
    assert math.isclose(float(nxt[0, 5]), 0.5, abs_tol=1e-6)  # speed_limit persists


def test_world_model_physics_prior_zero_residual_equals_exact_physics() -> None:
    cfg = RSSMConfig(physics_prior=True, deter_dim=32, stoch_dim=8, embed_dim=32, mlp_hidden=32)
    wm = WorldModel(cfg)
    # Zero out ego residual head so output is purely the physics prior.
    for p in wm.decoder.ego_head.parameters():
        torch.nn.init.zeros_(p)

    obs = _dummy_obs(2, 6, cfg)
    act = torch.zeros(2, 6, cfg.action_dim)
    act[..., 1] = 0.5  # half throttle
    out = wm(obs, act)
    expected_t1 = bicycle_prior_step(obs["ego_state"][:, 0], act[:, 0], cfg)
    torch.testing.assert_close(out["recon"]["ego_state"][:, 1], expected_t1, atol=1e-5, rtol=1e-5)

    # Open-loop imagination rollout (ctx=3, horizon=4) matches recursive physics.
    ctx_obs = {k: v[:, :3] for k, v in obs.items()}
    imag = wm.imagine_from(ctx_obs, act[:, :3], act[:, 3:6])
    assert imag["recon"]["ego_state"].shape == (2, 3, cfg.obs_ego_dim)
    cur = ctx_obs["ego_state"][:, -1]
    for t in range(3):
        cur = bicycle_prior_step(cur, act[:, 3 + t], cfg)
        torch.testing.assert_close(imag["recon"]["ego_state"][:, t], cur, atol=1e-5, rtol=1e-5)
