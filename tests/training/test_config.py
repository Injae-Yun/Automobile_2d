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


# --- Scenario backend (Phase 3 iter 2) --------------------------------------


def test_scenario_mode_disabled_by_default() -> None:
    cfg = PPOConfig()
    assert cfg.scenario_name is None
    assert cfg.is_scenario_mode is False


def test_known_scenario_name_accepted() -> None:
    cfg = PPOConfig.model_validate({"scenario_name": "lane_follow"})
    assert cfg.is_scenario_mode is True
    assert cfg.scenario_name == "lane_follow"


def test_unknown_scenario_name_raises() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate({"scenario_name": "no_such_scenario"})


def test_self_built_default_yaml_loads() -> None:
    p = REPO_ROOT / "configs" / "training" / "ppo_self_built_default.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg = PPOConfig.model_validate(data)
    assert cfg.is_scenario_mode is True
    assert cfg.scenario_name == "lane_follow"
    assert cfg.device == "cpu"


# --- reward_weights resolution (Chunk A) ------------------------------------


def test_reward_weights_default_loaded_from_yaml() -> None:
    """When no override is given, resolve_reward_weights returns the YAML."""
    cfg = PPOConfig.model_validate({"scenario_name": "overtaking"})
    rw = cfg.resolve_reward_weights()
    assert rw is not None
    assert rw.speed == pytest.approx(0.15)  # overtaking-specific default
    assert rw.collision == pytest.approx(-15.0)


def test_reward_weights_partial_override_merges_with_default() -> None:
    cfg = PPOConfig.model_validate(
        {
            "scenario_name": "overtaking",
            "reward_weights": {"speed": 0.5},
        }
    )
    rw = cfg.resolve_reward_weights()
    assert rw is not None
    assert rw.speed == pytest.approx(0.5)
    # Other fields retain their per-scenario defaults
    assert rw.collision == pytest.approx(-15.0)


def test_reward_weights_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate(
            {
                "scenario_name": "overtaking",
                "reward_weights": {"bogus_key": 1.0},
            }
        )


def test_reward_weights_in_highway_mode_rejected() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate({"reward_weights": {"speed": 0.1}})


def test_resolve_scenario_attaches_resolved_rewards() -> None:
    cfg = PPOConfig.model_validate(
        {
            "scenario_name": "lane_follow",
            "reward_weights": {"jerk": -0.5},
        }
    )
    sc = cfg.resolve_scenario()
    assert sc.rewards.jerk == pytest.approx(-0.5)
    assert sc.rewards.progress == pytest.approx(1.0)  # default


def test_resolve_scenario_in_highway_mode_raises() -> None:
    cfg = PPOConfig()
    with pytest.raises(ValueError):
        cfg.resolve_scenario()


# --- Chunk B: VehicleParams + HumanControl ----------------------------------


def test_vehicle_params_default_values() -> None:
    cfg = PPOConfig()
    assert cfg.vehicle_params.wheelbase == pytest.approx(2.5)
    assert cfg.vehicle_params.max_steer_rate == pytest.approx(1.0)


def test_vehicle_params_partial_yaml_override() -> None:
    cfg = PPOConfig.model_validate(
        {"vehicle_params": {"max_steer_rate": 0.5, "throttle_force": 4.0}}
    )
    assert cfg.vehicle_params.max_steer_rate == pytest.approx(0.5)
    assert cfg.vehicle_params.throttle_force == pytest.approx(4.0)
    # Untouched fields keep their schema defaults
    assert cfg.vehicle_params.brake_force == pytest.approx(8.0)


def test_human_control_default_values() -> None:
    cfg = PPOConfig()
    assert cfg.human_control.steer_scale == pytest.approx(0.2)
    assert cfg.human_control.auto_center_steering is True


def test_human_control_partial_yaml_override() -> None:
    cfg = PPOConfig.model_validate(
        {"human_control": {"steer_scale": 0.4, "auto_center_steering": False}}
    )
    assert cfg.human_control.steer_scale == pytest.approx(0.4)
    assert cfg.human_control.auto_center_steering is False


def test_human_control_steer_scale_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        PPOConfig.model_validate({"human_control": {"steer_scale": 1.5}})
