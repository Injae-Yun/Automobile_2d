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

from collections import deque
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
    effective_delta: float | None = None,
) -> VehicleState:
    """Pure-function single-step integration of the kinematic bicycle model.

    Inputs are expected pre-clipped to their valid ranges; this function
    additionally clips for safety so callers can pass policy outputs directly.

    ``effective_delta`` allows stateful callers (e.g. :class:`Vehicle`) to
    supply a delayed steering angle without changing the pure-function
    contract. When ``None``, ``state.delta`` is used (zero delay).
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

    steer_for_yaw = state.delta if effective_delta is None else float(effective_delta)
    l_eff = params.wheelbase + params.understeer_k * state.v * state.v
    theta_new = state.theta + (state.v / l_eff) * math.tan(steer_for_yaw) * dt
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

    The Vehicle owns the current `VehicleState` (plus an optional steering
    delay queue when ``params.steer_delay_s > 0``) and applies actions in
    place. The world layer (Phase 2.2) calls `step` once per simulation substep.
    """

    def __init__(
        self,
        params: VehicleParams,
        initial_state: VehicleState | None = None,
    ) -> None:
        self.params = params
        self.state: VehicleState = initial_state or VehicleState()
        self._delay_queue: deque[float] = deque()
        self._delay_steps: int = 0

    def reset(self, state: VehicleState) -> None:
        self.state = state
        self._delay_queue.clear()
        self._delay_steps = 0

    def _pop_delayed_delta(self, current_delta: float, dt: float) -> float | None:
        if self.params.steer_delay_s <= 0.0:
            return None
        target_len = max(0, int(round(self.params.steer_delay_s / dt)))
        if target_len == 0:
            return None
        if self._delay_steps != target_len:
            self._delay_steps = target_len
            self._delay_queue = deque([current_delta] * target_len, maxlen=target_len)
        return self._delay_queue[0]

    def step(self, action: np.ndarray, dt: float) -> VehicleState:
        if action.shape != (ACTION_DIM,):
            raise ValueError(
                f"action must have shape ({ACTION_DIM},), got {action.shape}"
            )
        eff_delta = self._pop_delayed_delta(self.state.delta, dt)
        self.state = kinematic_bicycle_step(
            self.state,
            a_delta=float(action[_STEER_IDX]),
            a_throttle=float(action[_THROTTLE_IDX]),
            a_brake=float(action[_BRAKE_IDX]),
            params=self.params,
            dt=dt,
            effective_delta=eff_delta,
        )
        if self._delay_steps > 0:
            self._delay_queue.append(self.state.delta)
        return self.state
