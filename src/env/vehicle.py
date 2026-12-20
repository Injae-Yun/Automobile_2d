"""Kinematic bicycle vehicle model (ARCHITECTURE.md §3.1.1, PLAN.md §2.1).

The math (per architecture spec, integrated at fixed `dt`):
    δ_new = clip(δ + a_δ · max_steer_rate · dt, -δ_max, +δ_max)
    a     = throttle_force · a_throttle  -  brake_force · a_brake  -  drag · v²
    v_new = max(0, v + a · dt)
    θ_new = θ + (v / L) · tan(δ) · dt          # uses pre-step v for stability
    x_new = x + v · cos(θ) · dt
    y_new = y + v · sin(θ) · dt

Action layout (matches CLAUDE.md §11):
    action[0] ∈ [-1, +1]  — normalized steering rate command (a_δ)
    action[1] ∈ [ 0,  1]  — throttle
    action[2] ∈ [ 0,  1]  — brake
"""
from __future__ import annotations

import math

import numpy as np

from src.env.types import VehicleParams, VehicleState

ACTION_DIM = 3
_STEER_IDX = 0
_THROTTLE_IDX = 1
_BRAKE_IDX = 2


def kinematic_bicycle_step(
    state: VehicleState,
    a_delta: float,
    a_throttle: float,
    a_brake: float,
    params: VehicleParams,
    dt: float,
) -> VehicleState:
    """Pure-function single-step integration of the kinematic bicycle model.

    Inputs are expected pre-clipped to their valid ranges; this function
    additionally clips for safety so callers can pass policy outputs directly.
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")

    a_delta = float(np.clip(a_delta, -1.0, 1.0))
    a_throttle = float(np.clip(a_throttle, 0.0, 1.0))
    a_brake = float(np.clip(a_brake, 0.0, 1.0))

    delta_new = float(
        np.clip(
            state.delta + a_delta * params.max_steer_rate * dt,
            -params.max_steer_angle,
            params.max_steer_angle,
        )
    )

    accel = (
        params.throttle_force * a_throttle
        - params.brake_force * a_brake
        - params.drag_coeff * state.v * state.v
    )
    v_new = max(0.0, state.v + accel * dt)

    theta_new = state.theta + (state.v / params.wheelbase) * math.tan(state.delta) * dt
    x_new = state.x + state.v * math.cos(state.theta) * dt
    y_new = state.y + state.v * math.sin(state.theta) * dt

    return VehicleState(
        x=x_new,
        y=y_new,
        theta=theta_new,
        v=v_new,
        delta=delta_new,
    )


class Vehicle:
    """Stateful wrapper over `kinematic_bicycle_step`.

    The Vehicle owns the current `VehicleState` and applies actions in place.
    The world layer (Phase 2.2) calls `step` once per simulation substep.
    """

    def __init__(
        self,
        params: VehicleParams,
        initial_state: VehicleState | None = None,
    ) -> None:
        self.params = params
        self.state: VehicleState = initial_state or VehicleState()

    def reset(self, state: VehicleState) -> None:
        self.state = state

    def step(self, action: np.ndarray, dt: float) -> VehicleState:
        if action.shape != (ACTION_DIM,):
            raise ValueError(
                f"action must have shape ({ACTION_DIM},), got {action.shape}"
            )
        self.state = kinematic_bicycle_step(
            self.state,
            a_delta=float(action[_STEER_IDX]),
            a_throttle=float(action[_THROTTLE_IDX]),
            a_brake=float(action[_BRAKE_IDX]),
            params=self.params,
            dt=dt,
        )
        return self.state
