"""Unit tests for raycast sensors and observation vectors."""
from __future__ import annotations

import math

import numpy as np
import pytest
from shapely import Polygon

from src.env.sensors import (
    cast_ray,
    cast_sensor,
    cast_suite,
    default_adas_suite,
    default_uniform360_suite,
    ego_state_vector,
    goal_relative_vector,
    lane_sense_vector,
)
from src.env.types import (
    RaySensorConfig,
    RoadConfig,
    SensorSuite,
    VehicleParams,
    VehicleState,
)
from src.env.world import World

# --- cast_ray ----------------------------------------------------------------


def test_cast_ray_returns_max_when_no_obstacles() -> None:
    d = cast_ray((0.0, 0.0), (1.0, 0.0), max_range=50.0, polygons=[])
    assert d == 50.0


def test_cast_ray_hits_axis_aligned_wall_at_known_distance() -> None:
    """Wall at x ∈ [10, 11], y ∈ [-5, 5]. Ray from origin along +x hits at x=10."""
    wall = Polygon([(10.0, -5.0), (11.0, -5.0), (11.0, 5.0), (10.0, 5.0)])
    d = cast_ray((0.0, 0.0), (1.0, 0.0), max_range=50.0, polygons=[wall])
    assert d == pytest.approx(10.0)


def test_cast_ray_misses_when_pointing_away() -> None:
    wall = Polygon([(10.0, -5.0), (11.0, -5.0), (11.0, 5.0), (10.0, 5.0)])
    d = cast_ray((0.0, 0.0), (-1.0, 0.0), max_range=50.0, polygons=[wall])
    assert d == 50.0


def test_cast_ray_picks_closest_of_two_obstacles() -> None:
    near = Polygon([(5.0, -1.0), (6.0, -1.0), (6.0, 1.0), (5.0, 1.0)])
    far = Polygon([(20.0, -1.0), (21.0, -1.0), (21.0, 1.0), (20.0, 1.0)])
    d = cast_ray((0.0, 0.0), (1.0, 0.0), max_range=50.0, polygons=[far, near])
    assert d == pytest.approx(5.0)


# --- cast_sensor -------------------------------------------------------------


def test_cast_sensor_normalizes_distance() -> None:
    """Single forward beam, sensor at origin, wall 20 m ahead, range 50 m → 0.4."""
    wall = Polygon([(20.0, -5.0), (21.0, -5.0), (21.0, 5.0), (20.0, 5.0)])
    sensor = RaySensorConfig(
        name="t",
        fov_half=math.radians(0.001),
        n_beams=1,
        max_range=50.0,
    )
    state = VehicleState()  # at origin, theta=0
    out = cast_sensor(sensor, state, [wall])
    assert out.shape == (1,)
    assert out[0] == pytest.approx(0.4, abs=1e-3)


def test_cast_sensor_respects_heading_offset() -> None:
    """A rear-facing sensor with one beam should detect a wall *behind* the car."""
    wall_behind = Polygon([(-15.0, -5.0), (-14.0, -5.0), (-14.0, 5.0), (-15.0, 5.0)])
    sensor = RaySensorConfig(
        name="rear",
        heading_offset=math.pi,
        fov_half=math.radians(0.001),
        n_beams=1,
        max_range=50.0,
    )
    out = cast_sensor(sensor, VehicleState(), [wall_behind])
    assert out[0] == pytest.approx(14.0 / 50.0, abs=1e-3)


def test_cast_sensor_respects_ego_heading() -> None:
    """Ego facing +y. Sensor heading_offset=0 (forward). Wall above at y=10."""
    wall = Polygon([(-5.0, 10.0), (5.0, 10.0), (5.0, 11.0), (-5.0, 11.0)])
    sensor = RaySensorConfig(
        name="t",
        fov_half=math.radians(0.001),
        n_beams=1,
        max_range=50.0,
    )
    state = VehicleState(theta=math.pi / 2)
    out = cast_sensor(sensor, state, [wall])
    assert out[0] == pytest.approx(10.0 / 50.0, abs=1e-3)


def test_cast_sensor_origin_offset_in_body_frame() -> None:
    """Sensor mounted 2 m forward of car center, both at world origin.
    Wall 10 m from car center → 8 m from sensor → normalized 8/50 = 0.16."""
    wall = Polygon([(10.0, -5.0), (11.0, -5.0), (11.0, 5.0), (10.0, 5.0)])
    sensor = RaySensorConfig(
        name="t",
        origin_forward=2.0,
        fov_half=math.radians(0.001),
        n_beams=1,
        max_range=50.0,
    )
    out = cast_sensor(sensor, VehicleState(), [wall])
    assert out[0] == pytest.approx(8.0 / 50.0, abs=1e-3)


# --- cast_suite & presets ----------------------------------------------------


def test_default_adas_suite_total_beams_is_28() -> None:
    suite = default_adas_suite()
    assert suite.total_beams == 28
    assert [s.n_beams for s in suite.sensors] == [8, 6, 6, 8]
    assert [s.name for s in suite.sensors] == [
        "front_long",
        "front_left_corner",
        "front_right_corner",
        "rear_center",
    ]


def test_default_uniform360_suite_total_beams() -> None:
    suite = default_uniform360_suite(n_beams=32)
    assert suite.total_beams == 32


def test_cast_suite_concatenates_in_declared_order() -> None:
    s1 = RaySensorConfig(name="a", fov_half=0.1, n_beams=2, max_range=10.0)
    s2 = RaySensorConfig(name="b", fov_half=0.1, n_beams=3, max_range=10.0)
    suite = SensorSuite(sensors=[s1, s2])
    out = cast_suite(suite, VehicleState(), [])
    assert out.shape == (5,)
    assert np.all(out == 1.0)  # no obstacles → all max-range


def test_cast_suite_in_real_world_finds_road_walls() -> None:
    """Ego in middle lane facing +x, ADAS suite. Side beams should hit road walls
    so corner sensors return distances < max_range."""
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    world = World(road=road)
    ego = VehicleState(x=50.0, y=road.lane_center_y(1), theta=0.0)
    polys = world.collision_polygons()
    suite = default_adas_suite()
    out = cast_suite(suite, ego, polys)
    assert out.shape == (28,)
    assert np.all((out >= 0.0) & (out <= 1.0))
    # Corner sensors must see the road walls before max_range (since walls are
    # within 60 m to the sides).
    fl_start = 8
    fl_end = 14
    assert np.any(out[fl_start:fl_end] < 1.0)


# --- ego_state_vector --------------------------------------------------------


def test_ego_state_vector_at_lane_center_zero_offset() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(v=15.0, theta=0.0, delta=0.0, y=road.lane_center_y(1))
    out = ego_state_vector(state, VehicleParams(), road, max_speed=30.0)
    assert out.shape == (6,)
    assert out[0] == pytest.approx(0.5)
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(1.0)
    assert out[3] == pytest.approx(0.0)
    assert out[4] == pytest.approx(0.0, abs=1e-6)
    assert out[5] == pytest.approx(0.0)  # no speed limit passed → norm = 0


def test_ego_state_vector_lane_offset_signed() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    # Ego shifted 0.5 m right of lane 1 center → negative offset (smaller y).
    state = VehicleState(y=road.lane_center_y(1) - 0.5)
    out = ego_state_vector(state, VehicleParams(), road)
    assert out[4] == pytest.approx(-0.5 / (3.5 / 2), rel=1e-3)


def test_ego_state_vector_clips_velocity() -> None:
    road = RoadConfig()
    state = VehicleState(v=999.0)
    out = ego_state_vector(state, VehicleParams(), road, max_speed=30.0)
    assert out[0] == 1.0


def test_ego_state_vector_rejects_zero_max_speed() -> None:
    with pytest.raises(ValueError):
        ego_state_vector(VehicleState(), VehicleParams(), RoadConfig(), max_speed=0.0)


def test_ego_state_vector_speed_limit_norm() -> None:
    """Last channel is speed_limit / max_speed, clipped to [0, 1]."""
    state = VehicleState(v=10.0)
    out = ego_state_vector(
        state, VehicleParams(), RoadConfig(), max_speed=30.0, speed_limit_mps=15.0
    )
    assert out[5] == pytest.approx(0.5)  # 15 / 30
    out_over = ego_state_vector(
        state, VehicleParams(), RoadConfig(), max_speed=30.0, speed_limit_mps=999.0
    )
    assert out_over[5] == 1.0  # clipped


# --- goal_relative_vector ----------------------------------------------------


def test_goal_relative_vector_forward_goal() -> None:
    state = VehicleState(x=0.0, y=0.0, theta=0.0)
    out = goal_relative_vector(state, goal=(50.0, 0.0, 0.0), pos_norm=100.0)
    assert out.shape == (3,)
    assert out[0] == pytest.approx(0.5)
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(0.0)


def test_goal_relative_vector_rotates_into_ego_frame() -> None:
    """Ego facing +y (theta=π/2). Goal at world (0, 50) → forward in ego frame."""
    state = VehicleState(theta=math.pi / 2)
    out = goal_relative_vector(state, goal=(0.0, 50.0, math.pi / 2), pos_norm=100.0)
    assert out[0] == pytest.approx(0.5, abs=1e-6)
    assert out[1] == pytest.approx(0.0, abs=1e-6)
    assert out[2] == pytest.approx(0.0, abs=1e-6)


def test_goal_relative_vector_dtheta_wraps_to_minus_pi_pi() -> None:
    state = VehicleState(theta=0.0)
    # Goal heading 3π/2 ≡ -π/2  → wrapped to -π/2 → norm = -0.5.
    out = goal_relative_vector(state, goal=(0.0, 0.0, 3 * math.pi / 2))
    assert out[2] == pytest.approx(-0.5, abs=1e-6)


def test_goal_relative_vector_rejects_zero_pos_norm() -> None:
    with pytest.raises(ValueError):
        goal_relative_vector(VehicleState(), (0.0, 0.0, 0.0), pos_norm=0.0)


# --- lane_sense_vector ------------------------------------------------------


def test_lane_sense_centered_in_middle_lane_returns_balanced_distances() -> None:
    """Ego at the exact middle of lane 1 of a 3-lane road → both markings half a
    lane width away → 0.5 each (after normalisation)."""
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(1), theta=0.0, v=0.0)
    out = lane_sense_vector(state, road)
    assert out.shape == (5,)
    assert out[0] == pytest.approx(0.5, abs=1e-6)  # left
    assert out[1] == pytest.approx(0.5, abs=1e-6)  # right
    assert out[2] == pytest.approx(0.0, abs=1e-6)  # heading aligned
    assert out[3] == pytest.approx(0.0, abs=1e-6)  # straight road
    assert out[4] == pytest.approx(0.0, abs=1e-6)  # middle of 3 lanes


def test_lane_sense_rightmost_lane_index_is_minus_one() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(0))
    out = lane_sense_vector(state, road)
    assert out[4] == pytest.approx(-1.0, abs=1e-6)


def test_lane_sense_leftmost_lane_index_is_plus_one() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(2))
    out = lane_sense_vector(state, road)
    assert out[4] == pytest.approx(1.0, abs=1e-6)


def test_lane_sense_single_lane_index_is_zero() -> None:
    road = RoadConfig(n_lanes=1, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(0))
    out = lane_sense_vector(state, road)
    assert out[4] == pytest.approx(0.0)


def test_lane_sense_heading_misalignment_normalized_by_pi() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(1), theta=math.pi / 2)
    out = lane_sense_vector(state, road, centerline_tangent_rad=0.0)
    assert out[2] == pytest.approx(0.5, abs=1e-6)  # +π/2 → 0.5


def test_lane_sense_heading_wraps_through_pi_boundary() -> None:
    """A near-π misalignment should wrap to ~+1 (or -1) cleanly."""
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(1), theta=math.pi - 1e-6)
    out = lane_sense_vector(state, road, centerline_tangent_rad=0.0)
    assert abs(out[2]) <= 1.0


def test_lane_sense_curvature_sign_propagates() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(1))
    out_pos = lane_sense_vector(
        state, road, centerline_curvature=0.01, max_curvature=0.03
    )
    out_neg = lane_sense_vector(
        state, road, centerline_curvature=-0.01, max_curvature=0.03
    )
    assert out_pos[3] > 0
    assert out_neg[3] < 0
    assert abs(out_pos[3]) == pytest.approx(abs(out_neg[3]), abs=1e-6)


def test_lane_sense_curvature_clipped_to_pm_one() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(1))
    out = lane_sense_vector(
        state, road, centerline_curvature=10.0, max_curvature=0.03
    )
    assert out[3] == pytest.approx(1.0)


def test_lane_sense_curvature_zero_max_rejected() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    state = VehicleState(x=0.0, y=road.lane_center_y(1))
    with pytest.raises(ValueError):
        lane_sense_vector(state, road, max_curvature=0.0)


def test_lane_sense_offset_y_shifts_distances() -> None:
    """A non-zero centerline_offset_y should make both distances still bracket
    the ego in lane 1 (treated in the straight frame)."""
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    # Ego at world y = lane1 + 2m offset; with curvature offset 2m, the lane-
    # frame y is back at lane 1 center, so distances should still be ~0.5.
    state = VehicleState(x=0.0, y=road.lane_center_y(1) + 2.0)
    out = lane_sense_vector(state, road, centerline_offset_y=2.0)
    assert out[0] == pytest.approx(0.5, abs=1e-6)
    assert out[1] == pytest.approx(0.5, abs=1e-6)
