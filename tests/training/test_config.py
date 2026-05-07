"""PPOConfig schema and YAML round-trip."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.training.config import PPOConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_YAML = REPO_ROOT / "configs" / "training" / "ppo_highway_baseline.yaml"


def test_baseline_yaml_loads_into_pydantic() -> None:
    data = yaml.safe_load(BASELINE_YAML.read_text(encoding="utf-8"))
    cfg = PPOConfig.model_validate(data)
    assert cfg.env.env_id == "highway-fast-v0"
    assert cfg.env.n_lidar_cells == 16
    assert cfg.env.lanes_count == 3
    assert cfg.env.policy_frequency == 10
    assert cfg.env.simulation_frequency == 30
    assert cfg.env.duration == 51.2
    assert cfg.env.steps_per_episode == 512
    assert cfg.n_steps == cfg.env.steps_per_episode  # 1 rollout = 1 episode
    assert cfg.total_timesteps > 0
    assert cfg.run_dir == cfg.log_dir / cfg.run_name


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate({"unknown_field": 1})


def test_invalid_gamma_rejected() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate({"gamma": 1.5})


def test_simulation_must_be_multiple_of_policy_freq() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate(
            {"env": {"policy_frequency": 10, "simulation_frequency": 25}}
        )


def test_reward_speed_range_low_must_be_less_than_high() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate({"env": {"reward_speed_range": [30.0, 20.0]}})
