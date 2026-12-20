"""highway-env factory used as Phase 1 baseline (PLAN.md §1).

This module is intentionally narrow: it builds a vanilla `gymnasium.Env` with
LidarObservation + ContinuousAction. Phase 2 will replace highway-env with the
self-built simulator while preserving the same observation/action contract.
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import highway_env  # noqa: F401  (registers highway-* env IDs)

from src.env.types import HighwayEnvConfig


def make_highway_env(
    env_cfg: HighwayEnvConfig,
    seed: int | None = None,
    render_mode: str | None = None,
) -> gym.Env[Any, Any]:
    """Build a highway-env `gymnasium.Env` with the project's standard config.

    Args:
        env_cfg: Resolved env settings.
        seed: If given, ``reset(seed=...)`` is called once.
        render_mode: ``None`` for training, ``"rgb_array"`` for video capture.

    Returns:
        A ready-to-use `gymnasium.Env`.
    """
    config = {
        "observation": {
            "type": "LidarObservation",
            "cells": env_cfg.n_lidar_cells,
            "maximum_range": env_cfg.lidar_max_range,
            "normalise": True,
        },
        "action": {"type": "ContinuousAction"},
        "lanes_count": env_cfg.lanes_count,
        "vehicles_count": env_cfg.vehicles_count,
        "duration": env_cfg.duration,
        "policy_frequency": env_cfg.policy_frequency,
        "simulation_frequency": env_cfg.simulation_frequency,
        "reward_speed_range": list(env_cfg.reward_speed_range),
    }
    env = gym.make(env_cfg.env_id, render_mode=render_mode, config=config)
    if seed is not None:
        env.reset(seed=seed)
    return env
