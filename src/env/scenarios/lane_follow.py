"""Default lane-follow scenario — Phase 2 baseline driving task."""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import DynamicVehicleSpec, RoadConfig, RoadCurvature, VehicleState


def make_lane_follow_scenario() -> ScenarioConfig:
    """3-lane road with mild per-episode curvature, ego starts in middle lane.

    A handful of slower IDM cars in adjacent lanes act as moving traffic. The
    road centerline is a sine wave with amplitude 0.5–3 m and wavelength
    80–200 m, sampled fresh at every reset, so the agent must actively steer.
    """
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
        name="lane_follow",
        road=road,
        static_obstacles=[],
        dynamic_specs=[
            DynamicVehicleSpec(initial_x=80.0, lane_index=0, initial_v=15.0),
            DynamicVehicleSpec(initial_x=160.0, lane_index=2, initial_v=18.0),
            DynamicVehicleSpec(initial_x=260.0, lane_index=1, initial_v=20.0),
        ],
        start=VehicleState(x=10.0, y=middle, theta=0.0, v=10.0),
        goal_x=road.length - 10.0,
        goal_y=middle,
        goal_theta=0.0,
        max_steps=300,
        sim_frequency=30,
        policy_frequency=10,
    )
