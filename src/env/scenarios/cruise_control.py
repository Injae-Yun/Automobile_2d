"""Cruise control — empty straight road, focus on holding a steady speed.

Reward weights live in ``configs/rewards/cruise_control.yaml``.
"""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import DynamicVehicleSpec, RoadConfig, RoadCurvature, VehicleState


def make_cruise_control_scenario() -> ScenarioConfig:
    # Mild curvature so steady-state holding is non-trivial — without it the
    # agent could solve the task with throttle alone.
    road = RoadConfig(
        length=600.0,
        n_lanes=3,
        lane_width=3.5,
        curvature=RoadCurvature(
            amplitude_range=(0.5, 3.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    middle = road.lane_center_y(1)
    return ScenarioConfig(
        name="cruise_control",
        road=road,
        static_obstacles=[],
        dynamic_specs=[
            # One companion car well ahead in another lane → not a real obstacle
            DynamicVehicleSpec(initial_x=200.0, lane_index=0, initial_v=22.0),
        ],
        start=VehicleState(x=10.0, y=middle, theta=0.0, v=15.0),
        goal_x=road.length - 10.0,
        goal_y=middle,
        max_steps=300,
        sim_frequency=30,
        policy_frequency=10,
    )
