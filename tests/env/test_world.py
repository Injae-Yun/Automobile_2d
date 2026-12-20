"""Unit tests for World, IDM dynamics, geometry helpers."""
from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from src.env.types import (
    BrakeEvent,
    DynamicVehicleSpec,
    IDMParams,
    LaneChangeEvent,
    RoadConfig,
    RoadCurvature,
    StaticObstacle,
    VehicleSize,
    VehicleState,
)
from src.env.world import (
    LATERAL_LANE_CHANGE_SPEED,
    MAX_IDM_DECEL,
    World,
    idm_acceleration,
    oriented_box,
)

# --- RoadConfig --------------------------------------------------------------


def test_road_total_width() -> None:
    r = RoadConfig(n_lanes=3, lane_width=3.5)
    assert r.total_width == pytest.approx(10.5)


def test_road_lane_center_y() -> None:
    r = RoadConfig(n_lanes=3, lane_width=3.5)
    assert r.lane_center_y(0) == pytest.approx(1.75)
    assert r.lane_center_y(1) == pytest.approx(5.25)
    assert r.lane_center_y(2) == pytest.approx(8.75)


def test_road_lane_center_y_out_of_range_raises() -> None:
    r = RoadConfig(n_lanes=3, lane_width=3.5)
    with pytest.raises(ValueError):
        r.lane_center_y(3)
    with pytest.raises(ValueError):
        r.lane_center_y(-1)


# --- oriented_box ------------------------------------------------------------


def test_oriented_box_axis_aligned_at_origin() -> None:
    box = oriented_box(0.0, 0.0, 0.0, length=4.0, width=2.0)
    minx, miny, maxx, maxy = box.bounds
    assert minx == pytest.approx(-2.0)
    assert maxx == pytest.approx(2.0)
    assert miny == pytest.approx(-1.0)
    assert maxy == pytest.approx(1.0)


def test_oriented_box_rotated_90deg_swaps_extents() -> None:
    box = oriented_box(0.0, 0.0, math.pi / 2, length=4.0, width=2.0)
    minx, miny, maxx, maxy = box.bounds
    assert minx == pytest.approx(-1.0)
    assert maxx == pytest.approx(1.0)
    assert miny == pytest.approx(-2.0)
    assert maxy == pytest.approx(2.0)


def test_oriented_box_translated() -> None:
    box = oriented_box(10.0, 5.0, 0.0, length=2.0, width=2.0)
    minx, _, maxx, _ = box.bounds
    assert minx == pytest.approx(9.0)
    assert maxx == pytest.approx(11.0)


# --- World static collision --------------------------------------------------


def test_collides_with_static_obstacle_when_overlapping() -> None:
    w = World(
        road=RoadConfig(),
        static_obstacles=[
            StaticObstacle(center_x=50.0, center_y=5.25, length=4.0, width=2.0)
        ],
    )
    ego = VehicleState(x=50.0, y=5.25, theta=0.0)
    assert w.collides_with_obstacle(ego, VehicleSize())


def test_no_collision_when_far_from_obstacle() -> None:
    w = World(
        road=RoadConfig(),
        static_obstacles=[
            StaticObstacle(center_x=50.0, center_y=5.25, length=4.0, width=2.0)
        ],
    )
    ego = VehicleState(x=200.0, y=5.25)
    assert not w.collides_with_obstacle(ego, VehicleSize())


def test_collides_with_dynamic_idm_vehicle() -> None:
    spec = DynamicVehicleSpec(initial_x=100.0, lane_index=1, initial_v=20.0)
    w = World(road=RoadConfig(), dynamic_specs=[spec])
    ego = VehicleState(x=100.0, y=w.road.lane_center_y(1))
    assert w.collides_with_obstacle(ego, VehicleSize())


# --- Off-road ----------------------------------------------------------------


def test_is_off_road_below_zero_y() -> None:
    w = World(road=RoadConfig(n_lanes=3, lane_width=3.5))
    ego = VehicleState(x=50.0, y=-1.0)
    assert w.is_off_road(ego, VehicleSize())


def test_is_off_road_above_road_top() -> None:
    w = World(road=RoadConfig(n_lanes=3, lane_width=3.5))
    ego = VehicleState(x=50.0, y=12.0)
    assert w.is_off_road(ego, VehicleSize())


def test_on_road_when_centered_in_lane() -> None:
    w = World(road=RoadConfig(n_lanes=3, lane_width=3.5))
    ego = VehicleState(x=50.0, y=5.25)
    assert not w.is_off_road(ego, VehicleSize())


# --- IDM dynamics ------------------------------------------------------------


def test_idm_free_flow_accelerates_toward_desired_speed() -> None:
    p = IDMParams(v_desired=25.0, a_max=1.5, accel_exp=4.0)
    v = 0.0
    dt = 0.05
    for _ in range(2000):  # 100 s of simulation
        v = max(0.0, v + idm_acceleration(v, None, None, p) * dt)
    assert v == pytest.approx(p.v_desired, rel=1e-2)


def test_idm_brakes_when_following_slower_lead_at_close_distance() -> None:
    p = IDMParams()
    a_free = idm_acceleration(20.0, None, None, p)
    a_close = idm_acceleration(20.0, 10.0, 2.0, p)
    assert a_close < a_free


def test_idm_acceleration_decreases_as_gap_shrinks() -> None:
    p = IDMParams()
    a_far = idm_acceleration(20.0, 18.0, 100.0, p)
    a_near = idm_acceleration(20.0, 18.0, 5.0, p)
    assert a_near < a_far


# --- World.step --------------------------------------------------------------


def test_world_step_advances_idm_vehicle_position() -> None:
    spec = DynamicVehicleSpec(initial_x=0.0, lane_index=0, initial_v=10.0)
    w = World(road=RoadConfig(), dynamic_specs=[spec])
    x0 = w.idm_vehicles[0].x
    w.step(dt=0.1)
    assert w.idm_vehicles[0].x > x0


def test_world_step_dt_must_be_positive() -> None:
    w = World(road=RoadConfig())
    with pytest.raises(ValueError):
        w.step(dt=0.0)


def test_world_reset_restores_initial_state() -> None:
    spec = DynamicVehicleSpec(initial_x=10.0, lane_index=1, initial_v=15.0)
    w = World(road=RoadConfig(), dynamic_specs=[spec])
    for _ in range(10):
        w.step(0.1)
    w.reset()
    assert w.idm_vehicles[0].x == pytest.approx(10.0)
    assert w.idm_vehicles[0].v == pytest.approx(15.0)


def test_world_step_two_idm_vehicles_back_decelerates_when_lead_slower() -> None:
    """Same lane; back vehicle starts faster than front. After one step the
    back vehicle's velocity should drop (IDM braking)."""
    front = DynamicVehicleSpec(initial_x=20.0, lane_index=0, initial_v=10.0)
    back = DynamicVehicleSpec(initial_x=0.0, lane_index=0, initial_v=25.0)
    w = World(road=RoadConfig(), dynamic_specs=[front, back])
    v_back_initial = w.idm_vehicles[1].v
    w.step(dt=0.1)
    assert w.idm_vehicles[1].v < v_back_initial


def test_world_idm_vehicles_in_different_lanes_do_not_interact() -> None:
    """IDM follower model only considers the same lane (Phase 2.A)."""
    front = DynamicVehicleSpec(
        initial_x=20.0, lane_index=0, initial_v=0.0  # stationary in lane 0
    )
    back = DynamicVehicleSpec(initial_x=0.0, lane_index=1, initial_v=20.0)  # lane 1
    w = World(road=RoadConfig(), dynamic_specs=[front, back])
    v_back_initial = w.idm_vehicles[1].v
    w.step(dt=0.1)
    # Different lane → no interaction → continues toward v_desired (still ≥ initial).
    assert w.idm_vehicles[1].v >= v_back_initial


# --- Phase 3: time-triggered events -----------------------------------------


def test_world_sim_time_starts_at_zero_and_advances() -> None:
    w = World(road=RoadConfig())
    assert w.sim_time == 0.0
    w.step(0.1)
    assert w.sim_time == pytest.approx(0.1)
    w.step(0.05)
    assert w.sim_time == pytest.approx(0.15)


def test_world_reset_zeros_sim_time() -> None:
    w = World(road=RoadConfig())
    w.step(0.1)
    w.reset()
    assert w.sim_time == 0.0


def test_brake_event_lowers_velocity_after_trigger() -> None:
    spec = DynamicVehicleSpec(
        initial_x=0.0,
        lane_index=0,
        initial_v=20.0,
        idm=IDMParams(v_desired=20.0),
        brake_events=[BrakeEvent(at_t=1.0, v_desired=0.5)],
    )
    w = World(road=RoadConfig(), dynamic_specs=[spec])
    # Before trigger: vehicle holds ~20 m/s
    for _ in range(5):
        w.step(0.1)
    v_before = w.idm_vehicles[0].v
    assert v_before == pytest.approx(20.0, rel=0.05)
    # After trigger: vehicle decelerates
    for _ in range(20):
        w.step(0.1)
    v_after = w.idm_vehicles[0].v
    assert v_after < v_before


def test_brake_event_decel_is_clamped_to_physical_limit() -> None:
    spec = DynamicVehicleSpec(
        initial_x=0.0,
        lane_index=0,
        initial_v=20.0,
        idm=IDMParams(v_desired=20.0),
        brake_events=[BrakeEvent(at_t=0.0, v_desired=0.0)],  # immediate panic
    )
    w = World(road=RoadConfig(), dynamic_specs=[spec])
    v0 = w.idm_vehicles[0].v
    w.step(0.1)
    v1 = w.idm_vehicles[0].v
    # Decel per step ≤ MAX_IDM_DECEL * dt + small numeric slack
    assert (v0 - v1) <= MAX_IDM_DECEL * 0.1 + 1e-6


def test_lane_change_event_moves_vehicle_to_target_lane() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    spec = DynamicVehicleSpec(
        initial_x=0.0,
        lane_index=0,
        initial_v=10.0,
        lane_change_events=[LaneChangeEvent(at_t=0.5, target_lane=2)],
    )
    w = World(road=road, dynamic_specs=[spec])
    initial_y = w.idm_vehicles[0].y
    assert initial_y == pytest.approx(road.lane_center_y(0))
    # Run long enough for full traversal (3.5 m * 2 lanes / 1.5 m/s ≈ 4.7 s)
    for _ in range(60):
        w.step(0.1)
    final = w.idm_vehicles[0]
    assert final.current_lane_index == 2
    assert final.y == pytest.approx(road.lane_center_y(2), abs=0.05)


def test_lane_change_lateral_speed_respects_constant() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    spec = DynamicVehicleSpec(
        initial_x=0.0,
        lane_index=0,
        initial_v=10.0,
        lane_change_events=[LaneChangeEvent(at_t=0.0, target_lane=1)],
    )
    w = World(road=road, dynamic_specs=[spec])
    y0 = w.idm_vehicles[0].y
    w.step(0.1)
    y1 = w.idm_vehicles[0].y
    assert (y1 - y0) == pytest.approx(LATERAL_LANE_CHANGE_SPEED * 0.1, abs=1e-6)


def test_world_reset_restores_lane_state_after_lane_change() -> None:
    road = RoadConfig(n_lanes=3, lane_width=3.5)
    spec = DynamicVehicleSpec(
        initial_x=0.0,
        lane_index=0,
        initial_v=10.0,
        lane_change_events=[LaneChangeEvent(at_t=0.0, target_lane=2)],
    )
    w = World(road=road, dynamic_specs=[spec])
    for _ in range(60):
        w.step(0.1)
    assert w.idm_vehicles[0].current_lane_index == 2
    w.reset()
    veh = w.idm_vehicles[0]
    assert veh.current_lane_index == 0
    assert veh.y == pytest.approx(road.lane_center_y(0))
    assert veh.target_y == pytest.approx(road.lane_center_y(0))


# --- Phase 3 iter 4: RoadCurvature ------------------------------------------


def test_road_curvature_defaults_to_straight() -> None:
    rc = RoadCurvature()
    assert rc.is_straight is True
    assert rc.amplitude_range == (0.0, 0.0)


def test_road_curvature_rejects_negative_amplitude() -> None:
    with pytest.raises(ValidationError):
        RoadCurvature(amplitude_range=(-1.0, 1.0))


def test_road_curvature_rejects_inverted_range() -> None:
    with pytest.raises(ValidationError):
        RoadCurvature(amplitude_range=(2.0, 1.0))
    with pytest.raises(ValidationError):
        RoadCurvature(wavelength_range=(0.0, 100.0))


def test_world_centerline_offset_zero_when_straight() -> None:
    w = World(road=RoadConfig())
    for x in (0.0, 100.0, 500.0, w.road.length):
        assert w.centerline_offset(x) == 0.0


def test_world_curvature_sample_is_seeded() -> None:
    """Two World instances reset with the same numpy seed must produce
    identical curvature samples."""
    road = RoadConfig(
        length=400.0,
        curvature=RoadCurvature(
            amplitude_range=(0.5, 3.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    w1, w2 = World(road=road), World(road=road)
    w1.reset(rng=np.random.default_rng(42))
    w2.reset(rng=np.random.default_rng(42))
    assert w1.curvature_sample == w2.curvature_sample
    a, lam, _ = w1.curvature_sample
    assert 0.5 <= a <= 3.0
    assert 80.0 <= lam <= 200.0


def test_world_curvature_sample_varies_with_seed() -> None:
    road = RoadConfig(
        curvature=RoadCurvature(
            amplitude_range=(0.5, 3.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    w = World(road=road)
    samples = []
    for s in (1, 2, 3, 4, 5):
        w.reset(rng=np.random.default_rng(s))
        samples.append(w.curvature_sample)
    # Different seeds produce different curvatures (probabilistic but ~certain).
    assert len({tuple(round(x, 3) for x in s) for s in samples}) >= 4


def test_lane_center_y_at_shifts_with_curvature() -> None:
    road = RoadConfig(
        length=400.0,
        curvature=RoadCurvature(
            amplitude_range=(2.0, 2.0),
            wavelength_range=(100.0, 100.0),
            randomize_phase=False,
        ),
    )
    w = World(road=road)
    w.reset(rng=np.random.default_rng(0))
    # phase=0, A=2, λ=100 → offset(25) = 2*sin(π/2) = 2.0
    assert w.centerline_offset(25.0) == pytest.approx(2.0, abs=1e-6)
    assert w.centerline_offset(75.0) == pytest.approx(-2.0, abs=1e-6)
    # All lanes shift identically
    delta_lane0 = w.lane_center_y_at(0, 25.0) - road.lane_center_y(0)
    delta_lane2 = w.lane_center_y_at(2, 25.0) - road.lane_center_y(2)
    assert delta_lane0 == pytest.approx(delta_lane2)


def test_curved_road_off_road_check_follows_curve() -> None:
    """An ego at the *base* lane center on a curved road should be off-road,
    while the same ego shifted by the local centerline offset is on-road."""
    road = RoadConfig(
        length=400.0,
        n_lanes=3,
        lane_width=3.5,
        curvature=RoadCurvature(
            amplitude_range=(2.5, 2.5),
            wavelength_range=(100.0, 100.0),
            randomize_phase=False,
        ),
    )
    w = World(road=road)
    w.reset(rng=np.random.default_rng(0))
    # At x=25 the road is shifted +2.5m; base middle-lane y=5.25 should now be
    # comfortably inside (below the actual centerline+width/2).
    on = VehicleState(x=25.0, y=w.lane_center_y_at(1, 25.0))
    off = VehicleState(x=25.0, y=road.lane_center_y(1) - 4.0)
    assert not w.is_off_road(on, VehicleSize())
    assert w.is_off_road(off, VehicleSize())


def test_idm_world_y_adds_curvature_offset() -> None:
    road = RoadConfig(
        length=400.0,
        curvature=RoadCurvature(
            amplitude_range=(2.0, 2.0),
            wavelength_range=(100.0, 100.0),
            randomize_phase=False,
        ),
    )
    spec = DynamicVehicleSpec(initial_x=25.0, lane_index=1, initial_v=10.0)
    w = World(road=road, dynamic_specs=[spec])
    w.reset(rng=np.random.default_rng(0))
    veh = w.idm_vehicles[0]
    # base y is unaffected by curvature
    assert veh.y == pytest.approx(road.lane_center_y(1))
    # world y adds the local centerline offset
    assert w.idm_world_y(veh) == pytest.approx(
        road.lane_center_y(1) + 2.0, abs=1e-6
    )
