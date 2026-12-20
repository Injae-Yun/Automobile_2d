"""Overtaking — slow IDM directly ahead in the same lane, side lanes free.

Optimal policy: switch to an adjacent lane, pass the slower car, then return.
Reward weights live in ``configs/rewards/overtaking.yaml``.
"""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import DynamicVehicleSpec, IDMParams, RoadConfig, RoadCurvature, VehicleState


def make_overtaking_scenario() -> ScenarioConfig:
    road = RoadConfig(
        length=300.0,
        n_lanes=3,
        lane_width=3.5,
        curvature=RoadCurvature(
            amplitude_range=(0.5, 2.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    middle = road.lane_center_y(1)
    slow_lead = DynamicVehicleSpec(
        initial_x=60.0,
        lane_index=1,
        initial_v=8.0,
        idm=IDMParams(v_desired=8.0),
    )
    return ScenarioConfig(
        name="overtaking",
        road=road,
        static_obstacles=[],
        dynamic_specs=[slow_lead],
        start=VehicleState(x=10.0, y=middle, theta=0.0, v=10.0),
        goal_x=road.length - 10.0,
        goal_y=middle,
        max_steps=200,
        sim_frequency=30,
        policy_frequency=10,
    )
