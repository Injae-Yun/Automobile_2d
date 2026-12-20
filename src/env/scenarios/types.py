"""Scenario schema (ARCHITECTURE.md §3.1.4, PLAN.md §3).

A `ScenarioConfig` fully specifies a single driving task: road, traffic,
start/goal, time bounds, sensor suite, and reward weights. Loadable from YAML.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from src.env.types import (
    DynamicVehicleSpec,
    RoadConfig,
    SensorSuite,
    StaticObstacle,
    VehicleState,
)


class RewardWeights(BaseModel):
    """Per-component weights for the reward function.

    Reward = w_progress·Δd_to_goal + w_speed·v_norm + w_collision·1[collision]
           + w_lane_dev·|lane_offset_norm| + w_arrival·1[arrived]
           + w_time + w_jerk·||a_t - a_{t-1}||
           + w_speed_limit·max(0, v - speed_limit_mps)/speed_limit_mps
    """

    model_config = ConfigDict(extra="forbid")

    progress: float = 1.0
    speed: float = 0.1
    collision: float = -10.0
    lane_dev: float = -0.05
    arrival: float = 10.0
    time: float = -0.01
    jerk: float = -0.01
    # Phase 8.2: penalize speed overshoot relative to scenario.speed_limit_mps.
    # 0 by default keeps the legacy 7 scenarios' rewards bit-identical.
    speed_limit: float = 0.0


class ScenarioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    road: RoadConfig = RoadConfig()
    static_obstacles: list[StaticObstacle] = []
    dynamic_specs: list[DynamicVehicleSpec] = []

    # Phase 7-A: optional per-episode road geometry randomization. When set,
    # DrivingEnv re-samples ``road.length`` from this range on every reset,
    # widening the distribution to better cover ITS-style real-road variation
    # (50~600m). The amplitude/wavelength inside RoadCurvature is already
    # per-episode random; ``length_range`` adds longitudinal extent variability.
    length_range: tuple[float, float] | None = None

    # Phase 8.2: speed limit (m/s) for legality / training penalty. None means
    # no limit (legacy behavior). DrivingEnv exposes per-step violation flags
    # in ``info`` and applies ``rewards.speed_limit`` penalty when set.
    speed_limit_mps: float | None = None

    # Phase 8.2-v2: optional per-episode speed-limit randomization. When set,
    # DrivingEnv re-samples the active limit from ``Uniform(*speed_limit_range)``
    # on every reset and exposes it via ``ego_state[5]`` so a single policy
    # can learn to track variable limits at deploy time.
    speed_limit_range: tuple[float, float] | None = None

    # Phase 8.2-v2 (iter 2): start ego at a speed proportional to the active
    # limit (``v_init ~ U(0.3, 0.7) * active_limit``) so the policy actually
    # *experiences* low-speed initial conditions on low-limit episodes. With
    # the default fixed start.v=10~15 m/s, the policy never spawns below the
    # 8.3 m/s Sejong narrow-road limit and the obs-aware penalty never gets
    # a chance to teach "stay slow from the start".
    start_speed_from_limit: bool = False

    start: VehicleState = VehicleState()
    goal_x: float
    goal_y: float
    goal_theta: float = 0.0
    goal_radius: float = Field(5.0, gt=0, description="m, arrival threshold")

    max_steps: int = Field(512, gt=0)
    sim_frequency: int = Field(30, gt=0)
    policy_frequency: int = Field(10, gt=0)

    rewards: RewardWeights = RewardWeights()
    sensor_suite: SensorSuite | None = None  # None → DrivingEnv uses default ADAS

    @model_validator(mode="after")
    def _check_freqs(self) -> Self:
        if self.sim_frequency < self.policy_frequency:
            raise ValueError(
                f"sim_frequency ({self.sim_frequency}) must be ≥ "
                f"policy_frequency ({self.policy_frequency})"
            )
        if self.sim_frequency % self.policy_frequency != 0:
            raise ValueError(
                f"sim_frequency ({self.sim_frequency}) must be an integer multiple "
                f"of policy_frequency ({self.policy_frequency})"
            )
        return self

    @property
    def sim_dt(self) -> float:
        return 1.0 / self.sim_frequency

    @property
    def sub_steps(self) -> int:
        return self.sim_frequency // self.policy_frequency

    @property
    def goal_xyz(self) -> tuple[float, float, float]:
        return self.goal_x, self.goal_y, self.goal_theta
