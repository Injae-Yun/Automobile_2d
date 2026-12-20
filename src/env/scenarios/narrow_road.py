"""1-lane narrow city road scenario — Phase 7 retrofit.

Trains a policy for the case ITS revealed: 1-lane road segments where the
multi-lane-trained policies all go off-road. Uses lane_width 3.5 m
(matching our standard) and 1 lane only, so total road width is 3.5 m.
"""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import DynamicVehicleSpec, RoadConfig, RoadCurvature, VehicleState


def make_narrow_road_scenario() -> ScenarioConfig:
    """Single-lane road with mild curvature, occasional on-coming-but-stopped IDM.

    Curvature range matches lane_follow — the new variable is the geometry
    (one lane → tight road poly), not the curve magnitude.
    """
    road = RoadConfig(
        length=600.0,
        n_lanes=1,
        lane_width=3.5,
        curvature=RoadCurvature(
            amplitude_range=(0.5, 3.0),
            wavelength_range=(80.0, 200.0),
        ),
    )
    middle = road.lane_center_y(0)
    return ScenarioConfig(
        name="narrow_road",
        road=road,
        static_obstacles=[],
        dynamic_specs=[
            # A slow car at 200 m, ego must follow / brake (no overtake — only 1 lane)
            DynamicVehicleSpec(initial_x=200.0, lane_index=0, initial_v=8.0),
        ],
        start=VehicleState(x=10.0, y=middle, theta=0.0, v=8.0),
        goal_x=road.length - 10.0,
        goal_y=middle,
        goal_theta=0.0,
        max_steps=400,
        sim_frequency=30,
        policy_frequency=10,
    )
