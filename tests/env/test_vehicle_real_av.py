"""Phase 10 P1 tests: steering delay queue + understeer gradient."""
from __future__ import annotations

import math

import numpy as np
import yaml
from pathlib import Path

from src.env.types import VehicleParams, VehicleSize, VehicleState
from src.env.vehicle import Vehicle, kinematic_bicycle_step


def test_default_zero_delay_and_understeer_matches_ackermann() -> None:
    params = VehicleParams()
    assert params.steer_delay_s == 0.0
    assert params.understeer_k == 0.0
    st = VehicleState(x=0.0, y=0.0, theta=0.0, v=10.0, delta=0.1)
    dt = 0.05
    nxt = kinematic_bicycle_step(st, 0.0, 0.0, 0.0, params, dt)
    expected_theta = (st.v / params.wheelbase) * math.tan(st.delta) * dt
    assert math.isclose(nxt.theta, expected_theta, rel_tol=1e-9, abs_tol=1e-9)


def test_understeer_yaw_gain_decreases_monotonically_with_speed() -> None:
    params = VehicleParams(wheelbase=4.1, understeer_k=0.012)
    delta = 0.1
    dt = 0.05
    yaw_gains = []
    for v in (5.0, 10.0, 15.0, 20.0, 25.0):
        st = VehicleState(x=0.0, y=0.0, theta=0.0, v=v, delta=delta)
        nxt = kinematic_bicycle_step(st, 0.0, 0.0, 0.0, params, dt)
        yaw_rate = (nxt.theta - st.theta) / dt
        yaw_gain = yaw_rate / (v * math.tan(delta))
        yaw_gains.append(yaw_gain)
    assert all(yaw_gains[i] > yaw_gains[i + 1] for i in range(len(yaw_gains) - 1))


def test_steer_delay_queue_exact_integer_steps() -> None:
    dt = 0.05
    delay_steps = 4  # 0.20 s / 0.05 s
    params = VehicleParams(
        wheelbase=4.1,
        steer_delay_s=delay_steps * dt,
        understeer_k=0.0,
        max_steer_rate=1.0,
    )
    veh = Vehicle(params, VehicleState(x=0.0, y=0.0, theta=0.0, v=10.0, delta=0.0))
    thetas = []
    for _ in range(delay_steps + 2):
        st = veh.step(np.array([1.0, 0.0, 0.0], dtype=np.float32), dt)
        thetas.append(st.theta)
    # First delay_steps calls still see initial delta=0.0 → zero yaw change.
    for i in range(delay_steps):
        assert math.isclose(thetas[i], 0.0, abs_tol=1e-12), f"step {i} moved early: {thetas[i]}"
    # Step delay_steps (first non-zero delayed steer) begins turning.
    assert thetas[delay_steps] > 0.0
    assert thetas[delay_steps + 1] > thetas[delay_steps]


def test_bus_sejong_yaml_loads_into_pydantic_models() -> None:
    cfg = yaml.safe_load(Path("configs/vehicle/bus_sejong.yaml").read_text(encoding="utf-8"))
    vp = VehicleParams(**cfg["vehicle_params"])
    vs = VehicleSize(**cfg["vehicle_size"])
    assert vp.wheelbase == 4.1
    assert vp.steer_delay_s == 0.2
    assert vp.understeer_k == 0.012
    assert vp.steer_ratio == 21.7
    assert vs.length == 7.71
    assert vs.width == 2.04
