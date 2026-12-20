"""Unit tests for the kinematic bicycle vehicle (ARCHITECTURE.md §3.1.1)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.env.types import VehicleParams, VehicleState
from src.env.vehicle import Vehicle, kinematic_bicycle_step


@pytest.fixture
def params() -> VehicleParams:
    return VehicleParams()


def _step(state: VehicleState, a: tuple[float, float, float], params: VehicleParams,
          dt: float = 0.05) -> VehicleState:
    return kinematic_bicycle_step(state, a[0], a[1], a[2], params, dt)


def test_zero_action_at_rest_is_idempotent(params: VehicleParams) -> None:
    s = VehicleState()
    s2 = _step(s, (0.0, 0.0, 0.0), params)
    assert s2 == s


def test_full_throttle_accelerates(params: VehicleParams) -> None:
    s = VehicleState(x=0.0, y=0.0, theta=0.0, v=0.0, delta=0.0)
    s = _step(s, (0.0, 1.0, 0.0), params, dt=0.05)
    assert s.v == pytest.approx(params.throttle_force * 0.05)
    assert s.x == 0.0  # pre-step velocity was 0
    assert s.y == 0.0
    assert s.theta == 0.0
    assert s.delta == 0.0


def test_straight_motion_is_along_x_when_theta_zero(params: VehicleParams) -> None:
    s = VehicleState(v=10.0)
    s = _step(s, (0.0, 0.0, 0.0), params, dt=0.05)
    assert s.x == pytest.approx(10.0 * 0.05)
    assert s.y == pytest.approx(0.0)
    assert s.theta == pytest.approx(0.0)


def test_full_brake_drops_velocity_to_zero_and_no_negative(params: VehicleParams) -> None:
    s = VehicleState(v=0.1)
    s = _step(s, (0.0, 0.0, 1.0), params, dt=0.5)
    assert s.v == 0.0


def test_drag_decelerates_when_coasting(params: VehicleParams) -> None:
    s = VehicleState(v=20.0)
    s2 = _step(s, (0.0, 0.0, 0.0), params, dt=0.05)
    assert s2.v < s.v


def test_positive_steering_turns_left(params: VehicleParams) -> None:
    """Convention: positive δ + positive v produces positive Δθ (CCW = left)."""
    s = VehicleState(v=10.0, delta=0.1)
    s2 = _step(s, (0.0, 0.0, 0.0), params, dt=0.1)
    assert s2.theta > s.theta


def test_steering_angle_clipped_to_max(params: VehicleParams) -> None:
    s = VehicleState(delta=params.max_steer_angle - 1e-3)
    # Push hard for many steps; δ must never exceed max_steer_angle.
    for _ in range(200):
        s = _step(s, (1.0, 0.0, 0.0), params, dt=0.05)
        assert s.delta <= params.max_steer_angle + 1e-9


def test_steering_rate_limit(params: VehicleParams) -> None:
    """In a single dt, |δ change| ≤ max_steer_rate · dt."""
    dt = 0.05
    s = VehicleState(delta=0.0)
    s2 = _step(s, (1.0, 0.0, 0.0), params, dt=dt)
    assert abs(s2.delta - s.delta) <= params.max_steer_rate * dt + 1e-12


def test_action_extreme_values_are_clipped(params: VehicleParams) -> None:
    """Out-of-range action components must not blow up the integrator."""
    s = VehicleState(v=5.0)
    s2 = _step(s, (10.0, 5.0, -3.0), params, dt=0.05)  # all out of range
    assert s2.v >= 0.0
    assert -params.max_steer_angle <= s2.delta <= params.max_steer_angle


def test_circular_motion_radius_matches_bicycle_geometry(params: VehicleParams) -> None:
    """At fixed v and δ, |dθ/dt| ≈ v/L · tan(δ); over many small dt we should
    sweep approximately a circular arc of radius R = L / tan(δ)."""
    delta = math.radians(10.0)
    v = 5.0
    state = VehicleState(v=v, delta=delta)
    dt = 0.01
    n = 200  # 2 s
    expected_radius = params.wheelbase / math.tan(delta)
    expected_omega = v / expected_radius
    expected_theta = expected_omega * (n * dt)

    for _ in range(n):
        state = kinematic_bicycle_step(state, 0.0, 0.0, 0.0, params, dt)

    assert state.theta == pytest.approx(expected_theta, rel=0.05)


def test_vehicle_class_step_updates_state_in_place(params: VehicleParams) -> None:
    veh = Vehicle(params, VehicleState(v=10.0))
    a = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    s2 = veh.step(a, dt=0.05)
    assert veh.state is s2
    assert veh.state.x == pytest.approx(10.0 * 0.05)


def test_vehicle_class_rejects_wrong_action_shape(params: VehicleParams) -> None:
    veh = Vehicle(params)
    with pytest.raises(ValueError):
        veh.step(np.zeros(2, dtype=np.float32), dt=0.05)


def test_dt_must_be_positive(params: VehicleParams) -> None:
    s = VehicleState()
    with pytest.raises(ValueError):
        kinematic_bicycle_step(s, 0.0, 0.0, 0.0, params, dt=0.0)
    with pytest.raises(ValueError):
        kinematic_bicycle_step(s, 0.0, 0.0, 0.0, params, dt=-0.05)


def test_vehicle_state_rejects_negative_speed() -> None:
    """v ≥ 0 is invariant of the bicycle model — Pydantic enforces it."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        VehicleState(v=-1.0)
