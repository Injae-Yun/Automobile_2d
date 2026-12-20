"""Smoke test: highway-env factory returns a working `gymnasium.Env`."""
from __future__ import annotations

import numpy as np

from src.env.gym_env import make_highway_env
from src.env.types import HighwayEnvConfig


def test_make_highway_env_observation_and_action_shapes() -> None:
    env = make_highway_env(HighwayEnvConfig(n_lidar_cells=16), seed=0)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (16, 2)
        assert obs.dtype == np.float32
        assert env.action_space.shape == (2,)

        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        assert next_obs.shape == (16, 2)
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_lidar_cells_setting_propagates() -> None:
    env = make_highway_env(HighwayEnvConfig(n_lidar_cells=8), seed=0)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (8, 2)
    finally:
        env.close()


def test_episode_length_matches_policy_freq_times_duration() -> None:
    """policy_frequency=5, duration=4 → episode terminates at 20 policy steps
    (assuming the agent doesn't crash earlier)."""
    cfg = HighwayEnvConfig(
        policy_frequency=5,
        simulation_frequency=15,
        duration=4,
        vehicles_count=0,  # remove other cars to avoid early collision
    )
    env = make_highway_env(cfg, seed=0)
    try:
        env.reset(seed=0)
        # Idle action (zero throttle, zero steering) — should run to truncation
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(action)
            steps += 1
        assert steps == cfg.steps_per_episode == 20
        assert truncated and not terminated
    finally:
        env.close()
