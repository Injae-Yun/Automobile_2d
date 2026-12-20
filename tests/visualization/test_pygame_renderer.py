"""Pygame renderer offscreen smoke tests (rgb_array mode only)."""
from __future__ import annotations

import numpy as np

from src.env.driving_env import DrivingEnv
from src.env.scenarios.lane_follow import make_lane_follow_scenario
from src.env.scenarios.types import ScenarioConfig
from src.env.types import (
    StaticObstacle,
    VehicleSize,
    VehicleState,
)
from src.env.world import World
from src.visualization.pygame_renderer import PygameRenderer


def test_renderer_offscreen_returns_rgb_array_with_expected_shape() -> None:
    sc = make_lane_follow_scenario()
    world = World(sc.road, sc.static_obstacles, sc.dynamic_specs)
    sensor = sc.sensor_suite  # None → renderer must accept the env's default suite
    if sensor is None:
        from src.env.sensors import default_adas_suite

        sensor = default_adas_suite()

    r = PygameRenderer(
        sc, VehicleSize(), sensor, mode="rgb_array", window_size=(640, 200)
    )
    try:
        ego = VehicleState(x=10.0, y=sc.road.lane_center_y(1), v=10.0)
        frame = r.render(ego, world.idm_vehicles, ray_distances=None, reward=0.0)
        assert frame.shape == (200, 640, 3)
        assert frame.dtype == np.uint8
    finally:
        r.close()


def test_renderer_with_raycast_overlay_runs() -> None:
    """Provide a raycast vector matching the suite's total_beams; renderer
    should consume it without error."""
    sc = make_lane_follow_scenario()
    world = World(sc.road, sc.static_obstacles, sc.dynamic_specs)
    from src.env.sensors import cast_suite, default_adas_suite

    suite = default_adas_suite()
    r = PygameRenderer(sc, VehicleSize(), suite, mode="rgb_array")
    try:
        ego = VehicleState(x=50.0, y=sc.road.lane_center_y(1))
        rays = cast_suite(suite, ego, world.collision_polygons())
        frame = r.render(ego, world.idm_vehicles, ray_distances=rays, reward=-0.1)
        assert frame.shape[2] == 3
    finally:
        r.close()


def test_renderer_handles_static_obstacles() -> None:
    sc = ScenarioConfig(
        name="rt",
        static_obstacles=[
            StaticObstacle(center_x=20.0, center_y=5.25, length=4.0, width=2.0)
        ],
        goal_x=900.0,
        goal_y=5.25,
    )
    world = World(sc.road, sc.static_obstacles, sc.dynamic_specs)
    from src.env.sensors import default_adas_suite

    suite = default_adas_suite()
    r = PygameRenderer(sc, VehicleSize(), suite, mode="rgb_array")
    try:
        ego = VehicleState(x=10.0, y=sc.road.lane_center_y(1))
        frame = r.render(ego, world.idm_vehicles)
        assert frame is not None
    finally:
        r.close()


def test_driving_env_render_returns_array_in_rgb_array_mode() -> None:
    """Integration: DrivingEnv.render() with render_mode='rgb_array' returns RGB."""
    env = DrivingEnv(make_lane_follow_scenario(), render_mode="rgb_array")
    env.reset(seed=0)
    env.step(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    frame = env.render()
    assert frame is not None
    assert isinstance(frame, np.ndarray)
    assert frame.ndim == 3 and frame.shape[2] == 3
    env.close()


def test_driving_env_render_returns_none_when_render_mode_unset() -> None:
    env = DrivingEnv(make_lane_follow_scenario(), render_mode=None)
    env.reset(seed=0)
    assert env.render() is None
    env.close()
