"""Pydantic types shared across the env layer.

Phase 1 added `HighwayEnvConfig`; Phase 2.1 adds `VehicleState` and
`VehicleParams` for the kinematic bicycle model
(see ARCHITECTURE.md §3.1.1, PLAN.md §2.1).
"""
from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self


class HighwayEnvConfig(BaseModel):
    """highway-env scenario settings used by `make_highway_env`.

    Episode length in policy steps = ``policy_frequency * duration``.
    e.g. ``policy_frequency=10`` and ``duration=60`` give 600 steps/episode.

    `simulation_frequency` should be a multiple of `policy_frequency` so that
    each policy decision maps to a clean number of physics substeps.
    """

    model_config = ConfigDict(extra="forbid")

    env_id: str = "highway-fast-v0"

    # Sensor
    n_lidar_cells: int = Field(16, gt=0)
    lidar_max_range: float = Field(60.0, gt=0)

    # Scenario layout
    lanes_count: int = Field(3, gt=0)
    vehicles_count: int = Field(20, ge=0)

    # Time — episode length in steps = round(policy_frequency * duration)
    duration: float = Field(51.2, gt=0, description="episode length in seconds")
    policy_frequency: int = Field(10, gt=0, description="agent decision rate (Hz)")
    simulation_frequency: int = Field(30, gt=0, description="physics step rate (Hz)")

    # Reward shaping (highway-env)
    reward_speed_range: tuple[float, float] = (20.0, 30.0)

    @model_validator(mode="after")
    def _check_freq_relation(self) -> Self:
        if self.simulation_frequency < self.policy_frequency:
            raise ValueError(
                f"simulation_frequency ({self.simulation_frequency} Hz) must be >= "
                f"policy_frequency ({self.policy_frequency} Hz)"
            )
        if self.simulation_frequency % self.policy_frequency != 0:
            raise ValueError(
                f"simulation_frequency ({self.simulation_frequency}) should be an "
                f"integer multiple of policy_frequency ({self.policy_frequency})"
            )
        lo, hi = self.reward_speed_range
        if lo >= hi:
            raise ValueError(
                f"reward_speed_range must satisfy low < high; got [{lo}, {hi}]"
            )
        return self

    @property
    def steps_per_episode(self) -> int:
        return int(round(self.policy_frequency * self.duration))


class VehicleState(BaseModel):
    """Kinematic bicycle model state (ARCHITECTURE.md §3.1.1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = 0.0  # m, world x
    y: float = 0.0  # m, world y
    theta: float = 0.0  # rad, heading
    v: float = Field(0.0, ge=0.0, description="m/s, longitudinal speed (>=0)")
    delta: float = 0.0  # rad, steering angle


class VehicleParams(BaseModel):
    """Physical parameters of the bicycle vehicle (ARCHITECTURE.md §3.1.1).

    Defaults roughly match a passenger car:
      - 0–100 km/h ≈ 0–27.8 m/s in ~8 s under full throttle (ignoring drag)
      - Top speed under full throttle ≈ √(throttle_force / drag_coeff) ≈ 26 m/s
      - Max steering ≈ 35° turn lock
    """

    model_config = ConfigDict(extra="forbid")

    wheelbase: float = Field(2.5, gt=0, description="L (m), front-rear axle distance")
    max_steer_angle: float = Field(
        math.radians(35.0), gt=0, description="δ_max (rad)"
    )
    max_steer_rate: float = Field(
        1.0, gt=0, description="|δ̇| upper bound (rad/s) when |a_δ|=1"
    )
    throttle_force: float = Field(
        3.5, gt=0, description="acceleration per unit throttle (m/s²)"
    )
    brake_force: float = Field(
        8.0, gt=0, description="deceleration per unit brake (m/s²)"
    )
    drag_coeff: float = Field(
        0.005, ge=0, description="quadratic drag: a_drag = drag_coeff · v²"
    )
    steer_delay_s: float = Field(
        0.0,
        ge=0.0,
        description="steering command → yaw response pure delay (s); "
        "0.0 keeps legacy zero-delay behavior (real_AV bus fit ≈ 0.2 s)",
    )
    understeer_k: float = Field(
        0.0,
        ge=0.0,
        description="understeer gradient K_us (s²/m) in L_eff = L + K_us·v²; "
        "0.0 keeps pure Ackermann (real_AV bus fit ≈ 0.012 s²/m)",
    )
    steer_ratio: float | None = Field(
        default=None,
        gt=0,
        description="optional steering-wheel to road-wheel ratio metadata "
        "(e.g. real_AV bus ≈ 21.7)",
    )


class VehicleSize(BaseModel):
    """Bounding box of a vehicle, used for collision and rendering."""

    model_config = ConfigDict(extra="forbid")

    length: float = Field(4.5, gt=0, description="m, longitudinal extent")
    width: float = Field(1.8, gt=0, description="m, lateral extent")


class RoadCurvature(BaseModel):
    """Per-episode sinusoidal centerline perturbation.

    The road is a strip whose lateral midline is shifted by
    ``y_shift(x) = amplitude * sin(2π x / wavelength + phase)``.
    On every ``World.reset(rng)`` the active ``(amplitude, wavelength, phase)``
    are sampled uniformly from the configured ranges; this gives every episode a
    different road geometry while leaving the lane *index* semantics unchanged
    (lanes shift together as a rigid strip).

    The default ``amplitude_range=(0, 0)`` produces a perfectly straight road,
    so existing scenarios are byte-for-byte unaffected.
    """

    model_config = ConfigDict(extra="forbid")

    amplitude_range: tuple[float, float] = Field(
        default=(0.0, 0.0),
        description="m, lo/hi bounds for the per-episode amplitude (>=0)",
    )
    wavelength_range: tuple[float, float] = Field(
        default=(200.0, 200.0),
        description="m, lo/hi bounds for the per-episode wavelength (>0)",
    )
    randomize_phase: bool = Field(
        default=True,
        description="if true, phase is sampled in [0, 2π); else phase=0",
    )

    @model_validator(mode="after")
    def _check_ranges(self) -> Self:
        a_lo, a_hi = self.amplitude_range
        if a_lo < 0 or a_hi < a_lo:
            raise ValueError(
                f"amplitude_range must satisfy 0 <= lo <= hi; got [{a_lo}, {a_hi}]"
            )
        w_lo, w_hi = self.wavelength_range
        if w_lo <= 0 or w_hi < w_lo:
            raise ValueError(
                f"wavelength_range must satisfy 0 < lo <= hi; got [{w_lo}, {w_hi}]"
            )
        return self

    @property
    def is_straight(self) -> bool:
        """True iff every sample produces a straight road (max amplitude = 0)."""
        return self.amplitude_range[1] == 0.0


class RoadConfig(BaseModel):
    """Phase 2 simple N-lane road; Phase 3 iter 4 adds optional sinusoidal
    curvature via ``RoadCurvature`` (see :class:`RoadCurvature`).

    Lane index 0 is the lane with the smallest *base* y; the road occupies
    a strip of width ``n_lanes * lane_width`` whose midline may shift laterally
    as a function of x. ``lane_center_y(lane)`` returns the **base** (straight)
    lane center; the curvature offset is owned by ``World`` and added at query
    time (see ``World.lane_center_y_at``).
    """

    model_config = ConfigDict(extra="forbid")

    length: float = Field(1000.0, gt=0, description="m")
    n_lanes: int = Field(3, gt=0)
    lane_width: float = Field(3.5, gt=0, description="m")
    curvature: RoadCurvature = RoadCurvature()
    roadside_clutter_density: float = Field(
        0.0,
        ge=0.0,
        description="static roadside clutter obstacles (curbs/trees/signs) per "
        "meter per road side, placed 1–3 m outside lane edges for realistic "
        "raycast hit rates; 0.0 keeps legacy boundary-only roads",
    )

    @property
    def total_width(self) -> float:
        return self.n_lanes * self.lane_width

    def lane_center_y(self, lane_index: int) -> float:
        """Base (straight-road) lane center y. For curved roads, add
        ``World.centerline_offset(x)`` to get the world-frame y at a given x."""
        if not 0 <= lane_index < self.n_lanes:
            raise ValueError(
                f"lane_index {lane_index} out of range [0, {self.n_lanes})"
            )
        return self.lane_width * (lane_index + 0.5)


class StaticObstacle(BaseModel):
    """Oriented rectangular static obstacle."""

    model_config = ConfigDict(extra="forbid")

    center_x: float
    center_y: float
    length: float = Field(gt=0)
    width: float = Field(gt=0)
    yaw: float = 0.0  # rad


class IDMParams(BaseModel):
    """Treiber et al. (2000) Intelligent Driver Model parameters."""

    model_config = ConfigDict(extra="forbid")

    a_max: float = Field(1.5, gt=0, description="max acceleration (m/s²)")
    b_comfort: float = Field(2.0, gt=0, description="comfortable deceleration (m/s²)")
    time_gap: float = Field(1.5, gt=0, description="desired time gap T (s)")
    min_gap: float = Field(2.0, ge=0, description="minimum bumper gap s_0 (m)")
    accel_exp: float = Field(4.0, gt=0, description="acceleration exponent δ (-)")
    v_desired: float = Field(25.0, gt=0, description="desired speed (m/s)")


class BrakeEvent(BaseModel):
    """At simulation time ``at_t`` (s), the vehicle's IDM ``v_desired`` is
    overridden to ``v_desired``. Last-triggered event wins."""

    model_config = ConfigDict(extra="forbid")

    at_t: float = Field(ge=0.0, description="seconds since reset")
    v_desired: float = Field(ge=0.0)


class LaneChangeEvent(BaseModel):
    """At simulation time ``at_t``, vehicle's ``current_lane_index`` becomes
    ``target_lane`` and it starts drifting laterally toward the new lane."""

    model_config = ConfigDict(extra="forbid")

    at_t: float = Field(ge=0.0)
    target_lane: int = Field(ge=0)


class DynamicVehicleSpec(BaseModel):
    """Initial state + behavior parameters for an IDM-controlled traffic car.

    Phase 3 adds time-triggered scripting (``brake_events``,
    ``lane_change_events``) for reactive scenarios (sudden_brake_ahead, cut_in).
    """

    model_config = ConfigDict(extra="forbid")

    initial_x: float
    lane_index: int = Field(ge=0)
    initial_v: float = Field(20.0, ge=0)
    size: VehicleSize = VehicleSize()
    idm: IDMParams = IDMParams()
    brake_events: list[BrakeEvent] = []
    lane_change_events: list[LaneChangeEvent] = []


class RaySensorConfig(BaseModel):
    """One ray-cast 'station' (e.g. a single radar mounted on the car).

    Coordinates are in the body frame: ``+forward`` is along the heading,
    ``+lateral`` is to the car's left (so origin_lateral > 0 means the sensor
    sits to the left of the longitudinal axis).
    Beams are spaced uniformly across ``[-fov_half, +fov_half]`` around
    ``heading_offset`` (e.g. heading_offset=π for a rear-facing sensor).
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    origin_forward: float = 0.0
    origin_lateral: float = 0.0
    heading_offset: float = 0.0  # rad, sensor pointing direction in body frame
    fov_half: float = Field(gt=0, description="rad, half-angle of beam fan")
    n_beams: int = Field(gt=0)
    max_range: float = Field(gt=0, description="m")


class SensorSuite(BaseModel):
    """Ordered collection of ``RaySensorConfig`` stations.

    The full raycast observation is the concatenation of each station's beam
    distances in declared order, normalized by each station's max_range.

    Phase 7-B noise model:
    - ``range_noise_std`` adds Gaussian noise (in normalized units) to every
      beam, mimicking LIDAR range accuracy (~2~5 cm absolute on a 60~150 m
      max_range gives ~0.0001~0.0008 std; we default to 0).
    - ``dropout_prob`` randomly replaces a beam's reading with max_range
      (i.e. "no hit"), modelling per-pulse drop-outs from black surfaces or
      proximity returns.
    """

    model_config = ConfigDict(extra="forbid")

    sensors: list[RaySensorConfig]
    include_road_boundary: bool = True
    range_noise_std: float = Field(
        0.0,
        ge=0.0,
        description="Gaussian std added to normalized beam distances (default 0)",
    )
    dropout_prob: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Per-beam probability of replacing the reading with 1.0 "
        "(i.e. max_range / no-hit). Default 0.",
    )

    @property
    def total_beams(self) -> int:
        return sum(s.n_beams for s in self.sensors)
