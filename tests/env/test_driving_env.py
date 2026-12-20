"""DrivingEnv (Phase 2.4) — gym API + reward + termination tests."""
from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from src.env.driving_env import DrivingEnv
from src.env.scenarios.lane_follow import make_lane_follow_scenario
from src.env.scenarios.types import ScenarioConfig
from src.env.types import RoadConfig, StaticObstacle, VehicleState

# --- Spaces ------------------------------------------------------------------


def test_observation_space_has_expected_dict_keys() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    assert isinstance(env.observation_space, spaces.Dict)
    assert set(env.observation_space.spaces.keys()) == {
        "raycast",
        "ego_state",
        "goal_relative",
        "lane_sense",
    }
    assert env.observation_space.spaces["ego_state"].shape == (6,)
    assert env.observation_space.spaces["goal_relative"].shape == (3,)
    assert env.observation_space.spaces["raycast"].shape == (28,)
    assert env.observation_space.spaces["lane_sense"].shape == (5,)
    env.close()


def test_action_space_is_3d_with_correct_bounds() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    assert env.action_space.shape == (3,)
    assert np.all(env.action_space.low == np.array([-1.0, 0.0, 0.0], dtype=np.float32))
    assert np.all(env.action_space.high == np.array([1.0, 1.0, 1.0], dtype=np.float32))
    env.close()


# --- reset / step ------------------------------------------------------------


def test_reset_returns_in_space_observation() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info == {}
    env.close()


def test_step_returns_tuple_with_correct_shapes() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    env.reset(seed=0)
    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "step" in info
    assert "termination" in info
    env.close()


def test_full_throttle_increases_velocity_in_info() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    env.reset(seed=0)
    action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    last_speed = 0.0
    for _ in range(5):
        _, _, _, _, info = env.step(action)
        last_speed = info["speed"]
    assert last_speed > 10.0  # started at 10 m/s, should have grown
    env.close()


# --- Termination conditions --------------------------------------------------


def _scenario_with_obstacle_in_front() -> ScenarioConfig:
    """Place a static obstacle right where the ego starts so collision triggers."""
    road = RoadConfig(length=200.0, n_lanes=3, lane_width=3.5)
    return ScenarioConfig(
        name="collision_test",
        road=road,
        static_obstacles=[
            StaticObstacle(
                center_x=10.0,
                center_y=road.lane_center_y(1),
                length=4.0,
                width=2.0,
            )
        ],
        start=VehicleState(x=10.0, y=road.lane_center_y(1), v=0.0),
        goal_x=190.0,
        goal_y=road.lane_center_y(1),
    )


def test_collision_triggers_termination() -> None:
    env = DrivingEnv(_scenario_with_obstacle_in_front())
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
    assert terminated
    assert not truncated
    assert info["termination"] == "collision"
    assert reward < 0.0  # collision penalty dominates
    env.close()


def test_off_road_triggers_termination() -> None:
    road = RoadConfig(length=100.0, n_lanes=3, lane_width=3.5)
    sc = ScenarioConfig(
        name="offroad_test",
        road=road,
        start=VehicleState(x=50.0, y=-10.0, v=0.0),  # already outside
        goal_x=90.0,
        goal_y=road.lane_center_y(1),
    )
    env = DrivingEnv(sc)
    env.reset(seed=0)
    _, _, terminated, _, info = env.step(np.zeros(3, dtype=np.float32))
    assert terminated
    assert info["termination"] == "off_road"
    env.close()


def test_arrival_triggers_termination_and_positive_reward() -> None:
    road = RoadConfig(length=50.0)
    sc = ScenarioConfig(
        name="arrive_test",
        road=road,
        start=VehicleState(x=20.0, y=road.lane_center_y(1), v=5.0),
        goal_x=22.0,
        goal_y=road.lane_center_y(1),
        goal_radius=5.0,
    )
    env = DrivingEnv(sc)
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))
    assert terminated
    assert info["termination"] == "arrived"
    assert reward > 0.0  # arrival bonus dominates
    env.close()


def test_truncation_at_max_steps() -> None:
    """Stationary ego with no progress; reaches max_steps without arriving."""
    road = RoadConfig(length=200.0)
    sc = ScenarioConfig(
        name="trunc_test",
        road=road,
        start=VehicleState(x=10.0, y=road.lane_center_y(1), v=0.0),
        goal_x=190.0,
        goal_y=road.lane_center_y(1),
        max_steps=3,
    )
    env = DrivingEnv(sc)
    env.reset(seed=0)
    truncated = False
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(np.zeros(3, dtype=np.float32))
        if terminated:
            break
    assert truncated
    env.close()


# --- Reward components -------------------------------------------------------


def test_progress_reward_positive_when_moving_toward_goal() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    env.reset(seed=0)
    # Full throttle, no steer/brake → ego moves +x toward goal at far end
    action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert info["progress"] > 0.0
    env.close()


def test_dist_to_goal_decreases_under_forward_motion() -> None:
    env = DrivingEnv(make_lane_follow_scenario())
    env.reset(seed=0)
    action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    _, _, _, _, info1 = env.step(action)
    _, _, _, _, info2 = env.step(action)
    assert info2["dist_to_goal"] < info1["dist_to_goal"]
    env.close()


def test_speed_limit_range_samples_per_reset() -> None:
    """With speed_limit_range set, the active limit varies across resets and
    is exposed via ``info['speed_limit_mps']`` + ``ego_state[5]``."""
    sc = make_lane_follow_scenario()
    sc = sc.model_copy(
        update={
            "speed_limit_range": (8.0, 25.0),
            "rewards": sc.rewards.model_copy(update={"speed_limit": -1.0}),
        }
    )
    env = DrivingEnv(sc, max_speed=30.0)
    limits = []
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        _, _, _, _, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))
        limits.append(info["speed_limit_mps"])
        # ego_state[5] = speed_limit / max_speed
        assert obs["ego_state"][5] == pytest.approx(
            info["speed_limit_mps"] / 30.0, abs=1e-3
        )
    # Different seeds must produce at least two distinct limits.
    assert len(set(limits)) >= 2
    # All sampled limits within [8, 25].
    for lim in limits:
        assert 8.0 <= lim <= 25.0
    env.close()


def test_start_speed_from_limit_scales_initial_velocity() -> None:
    """When ``start_speed_from_limit=True``, ego spawns at 0.3-0.7 × limit."""
    sc = make_lane_follow_scenario()
    sc = sc.model_copy(
        update={
            "speed_limit_range": (8.0, 25.0),
            "start_speed_from_limit": True,
            # Scenario default start.v=10; override to verify it's ignored.
            "start": sc.start.model_copy(update={"v": 20.0}),
        }
    )
    env = DrivingEnv(sc, max_speed=30.0)
    for seed in range(8):
        env.reset(seed=seed)
        v0 = env.vehicle.state.v
        limit = env._active_speed_limit_mps
        # Within [0.3, 0.7] × limit (allow small numerical slack).
        assert 0.3 * limit - 1e-3 <= v0 <= 0.7 * limit + 1e-3
        # And independent of scenario.start.v=20 (none of the 8 should be 20).
        assert v0 != pytest.approx(20.0, abs=0.5)
    env.close()


def test_speed_reward_clipped_at_active_limit() -> None:
    """Going *above* the active limit gives no extra speed-bonus reward (only
    speed_limit penalty bites)."""
    sc = make_lane_follow_scenario()
    sc = sc.model_copy(
        update={
            "speed_limit_mps": 10.0,
            "rewards": sc.rewards.model_copy(
                update={"speed": 0.1, "speed_limit": 0.0, "progress": 0.0, "time": 0.0}
            ),
        }
    )
    env = DrivingEnv(sc, max_speed=30.0)
    # Seed two episodes with ego pinned at v=10 (at limit) and v=20 (above).
    # Speed-bonus term ``w.speed * v_norm`` should be identical because v is
    # clipped at the limit when computing v_for_reward.
    env.reset(seed=0)
    env.vehicle.reset(env.vehicle.state.model_copy(update={"v": 10.0}))
    _, r_at, _, _, _ = env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    env.reset(seed=0)
    env.vehicle.reset(env.vehicle.state.model_copy(update={"v": 20.0}))
    _, r_over, _, _, _ = env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    assert abs(r_at - r_over) < 1e-3
    env.close()
