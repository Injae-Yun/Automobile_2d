"""Sudden brake ahead — lead car in same lane suddenly drops to near-zero speed.

Skill tested: emergency braking + smooth deceleration.
Reward weights live in ``configs/rewards/sudden_brake_ahead.yaml``.
"""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import (
    BrakeEvent,
    DynamicVehicleSpec,
    IDMParams,
    RoadConfig,
    RoadCurvature,
    VehicleState,
)


def make_sudden_brake_ahead_scenario() -> ScenarioConfig:
    road = RoadConfig(
        length=200.0,
        n_lanes=3,
        lane_width=3.5,
        curvature=RoadCurvature(
            amplitude_range=(0.5, 2.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    middle = road.lane_center_y(1)
    lead = DynamicVehicleSpec(
        initial_x=50.0,
        lane_index=1,
        initial_v=15.0,
        idm=IDMParams(v_desired=15.0),
        brake_events=[BrakeEvent(at_t=2.0, v_desired=0.5)],
    )
    return ScenarioConfig(
        name="sudden_brake_ahead",
        road=road,
        static_obstacles=[],
        dynamic_specs=[lead],
        start=VehicleState(x=10.0, y=middle, theta=0.0, v=15.0),
        goal_x=road.length - 10.0,
        goal_y=middle,
        max_steps=100,
        sim_frequency=30,
        policy_frequency=10,
    )
