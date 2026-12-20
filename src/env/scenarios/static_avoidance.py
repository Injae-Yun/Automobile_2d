"""Static avoidance — alternating obstacles that force lateral swerves.

Reward weights live in ``configs/rewards/static_avoidance.yaml``.
"""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import RoadConfig, RoadCurvature, StaticObstacle, VehicleState


def make_static_avoidance_scenario() -> ScenarioConfig:
    road = RoadConfig(
        length=400.0,
        n_lanes=3,
        lane_width=3.5,
        curvature=RoadCurvature(
            amplitude_range=(0.5, 2.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    middle = road.lane_center_y(1)
    obstacles = [
        StaticObstacle(center_x=80.0, center_y=road.lane_center_y(0), length=4.0, width=2.0),
        StaticObstacle(center_x=160.0, center_y=road.lane_center_y(2), length=4.0, width=2.0),
        StaticObstacle(center_x=240.0, center_y=road.lane_center_y(0), length=4.0, width=2.0),
        StaticObstacle(center_x=320.0, center_y=road.lane_center_y(2), length=4.0, width=2.0),
    ]
    return ScenarioConfig(
        name="static_avoidance",
        road=road,
        static_obstacles=obstacles,
        dynamic_specs=[],
        start=VehicleState(x=10.0, y=middle, theta=0.0, v=12.0),
        goal_x=road.length - 10.0,
        goal_y=middle,
        max_steps=300,
        sim_frequency=30,
        policy_frequency=10,
    )
