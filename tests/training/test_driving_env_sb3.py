"""SB3 PPO + DrivingEnv integration tests.

Direct env_checker + tiny manual training (sanity), plus a smoke test that
goes through the full ``train_ppo`` path with ``scenario_name`` set.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from src.env.driving_env import DrivingEnv
from src.env.scenarios.lane_follow import make_lane_follow_scenario
from src.training.config import PPOConfig
from src.training.train_ppo import train_ppo


def test_sb3_env_checker_passes() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    check_env(env)  # raises on contract violations
    env.close()


@pytest.mark.slow
def test_sb3_ppo_trains_for_a_few_steps() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    model = PPO(
        "MultiInputPolicy",
        env,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        verbose=0,
        device="cpu",
        seed=0,
    )
    model.learn(total_timesteps=128)
    env.close()


@pytest.mark.slow
def test_train_ppo_scenario_mode_smoke(tmp_path: Path) -> None:
    """End-to-end: ``PPOConfig(scenario_name=...)`` → ``train_ppo`` writes a
    checkpoint into ``run_dir``. Tiny budget."""
    cfg = PPOConfig.model_validate(
        {
            "scenario_name": "lane_follow",
            "run_name": "smoke_scenario",
            "log_dir": str(tmp_path),
            "n_envs": 1,
            "total_timesteps": 128,
            "n_steps": 64,
            "batch_size": 32,
            "n_epochs": 1,
            "save_freq": 64,
            "eval_freq": 64,
            "eval_episodes": 1,
            "device": "cpu",
        }
    )
    best = train_ppo(cfg)
    assert best.exists()
    # Either best_model.zip (if eval improved) or final.zip should exist.
    assert (cfg.run_dir / "config.yaml").exists()
