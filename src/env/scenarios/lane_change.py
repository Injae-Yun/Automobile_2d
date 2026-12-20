"""Lane change — start in lane 0, mid-road obstacle blocks lane 0,
goal sits in lane 2 so the policy must commit to the leftmost lane.

Reward weights live in ``configs/rewards/lane_change.yaml``.
"""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import RoadConfig, RoadCurvature, StaticObstacle, VehicleState


def make_lane_change_scenario() -> ScenarioConfig:
    road = RoadConfig(
        length=200.0,
        n_lanes=3,
        lane_width=3.5,
        curvature=RoadCurvature(
            amplitude_range=(0.5, 2.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    return ScenarioConfig(
        name="lane_change",
        road=road,
        static_obstacles=[
            # Forces ego to leave lane 0 by ~100 m
            StaticObstacle(
                center_x=100.0,
                center_y=road.lane_center_y(0),
                length=10.0,
                width=2.0,
            ),
        ],
        dynamic_specs=[],
        start=VehicleState(x=10.0, y=road.lane_center_y(0), theta=0.0, v=10.0),
        goal_x=road.length - 10.0,
        goal_y=road.lane_center_y(2),  # goal in the leftmost lane
        max_steps=150,
        sim_frequency=30,
        policy_frequency=10,
    )
