"""Smoke-test every registered scenario for env contract + sane initial state."""
from __future__ import annotations

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_factory_produces_named_config(name: str) -> None:
    sc = make_scenario(name)
    assert sc.name == name


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_initial_state_is_on_road_and_no_collision(name: str) -> None:
    sc = make_scenario(name)
    env = DrivingEnv(sc)
    try:
        env.reset(seed=0)
        assert not env.world.is_off_road(env.vehicle.state, env.ego_size)
        assert not env.world.collides_with_obstacle(env.vehicle.state, env.ego_size)
    finally:
        env.close()


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_passes_sb3_env_checker(name: str) -> None:
    env = DrivingEnv(make_scenario(name))
    try:
        check_env(env)
    finally:
        env.close()


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_short_rollout_does_not_crash(name: str) -> None:
    env = DrivingEnv(make_scenario(name))
    try:
        env.reset(seed=0)
        action = np.array([0.0, 0.5, 0.0], dtype=np.float32)
        for _ in range(5):
            env.step(action)
    finally:
        env.close()


def test_unknown_scenario_raises() -> None:
    with pytest.raises(ValueError):
        make_scenario("nonexistent_scenario_xyz")


# --- per-scenario sanity checks ---------------------------------------------


def test_static_avoidance_has_obstacles_in_outer_lanes() -> None:
    sc = make_scenario("static_avoidance")
    assert len(sc.static_obstacles) > 0
    lane_indices = {round(o.center_y / sc.road.lane_width - 0.5) for o in sc.static_obstacles}
    # Should hit at least one outer lane (0 or n_lanes-1)
    assert 0 in lane_indices or (sc.road.n_lanes - 1) in lane_indices


def test_lane_change_goal_in_different_lane_from_start() -> None:
    sc = make_scenario("lane_change")
    start_lane = round(sc.start.y / sc.road.lane_width - 0.5)
    goal_lane = round(sc.goal_y / sc.road.lane_width - 0.5)
    assert start_lane != goal_lane


def test_overtaking_has_slow_lead_in_same_lane_as_ego() -> None:
    sc = make_scenario("overtaking")
    assert len(sc.dynamic_specs) >= 1
    start_lane = round(sc.start.y / sc.road.lane_width - 0.5)
    lead = sc.dynamic_specs[0]
    assert lead.lane_index == start_lane
    assert lead.initial_v < sc.start.v  # slower than ego
