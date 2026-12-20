"""Cut-in — adjacent-lane car merges into ego's lane in front, then decelerates.

Skill tested: detection of laterally-moving traffic + reactive braking or
counter-lane-change. Reward weights live in ``configs/rewards/cut_in.yaml``.
"""
from __future__ import annotations

from src.env.scenarios.types import ScenarioConfig
from src.env.types import (
    BrakeEvent,
    DynamicVehicleSpec,
    IDMParams,
    LaneChangeEvent,
    RoadConfig,
    RoadCurvature,
    VehicleState,
)


def make_cut_in_scenario() -> ScenarioConfig:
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
    cutter = DynamicVehicleSpec(
        initial_x=30.0,
        lane_index=2,                              # 옆 차선에서 시작
        initial_v=12.0,
        idm=IDMParams(v_desired=12.0),
        lane_change_events=[
            LaneChangeEvent(at_t=1.0, target_lane=1),  # ego 차선으로 끼어듦
        ],
        brake_events=[
            BrakeEvent(at_t=3.0, v_desired=8.0),       # 끼어든 후 감속
        ],
    )
    return ScenarioConfig(
        name="cut_in",
        road=road,
        static_obstacles=[],
        dynamic_specs=[cutter],
        start=VehicleState(x=10.0, y=middle, theta=0.0, v=12.0),
        goal_x=road.length - 10.0,
        goal_y=middle,
        max_steps=100,
        sim_frequency=30,
        policy_frequency=10,
    )
