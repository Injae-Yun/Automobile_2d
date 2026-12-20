"""Phase 2.3 — sensors and observation construction.

Provides:
  - `cast_ray` / `cast_sensor` / `cast_suite`  : raycast measurement
  - `default_adas_suite` / `default_uniform360_suite` : preset factories
  - `ego_state_vector` / `goal_relative_vector`        : auxiliary observations

Per CLAUDE.md §4, this module depends only on numpy / shapely / pydantic.
"""
from __future__ import annotations

import math

import numpy as np
from shapely import LineString, Polygon

from src.env.types import (
    RaySensorConfig,
    RoadConfig,
    SensorSuite,
    VehicleParams,
    VehicleState,
)

# --- Raycast -----------------------------------------------------------------


def cast_ray(
    origin: tuple[float, float],
    direction: tuple[float, float],
    max_range: float,
    polygons: list[Polygon],
) -> float:
    """Distance from ``origin`` to the nearest polygon along unit ``direction``,
    capped at ``max_range``."""
    end = (
        origin[0] + direction[0] * max_range,
        origin[1] + direction[1] * max_range,
    )
    ray = LineString([origin, end])
    closest = max_range
    for poly in polygons:
        if not ray.intersects(poly):
            continue
        inter = ray.intersection(poly)
        if inter.is_empty:
            continue
        for px, py in _coords_of(inter):
            d = math.hypot(px - origin[0], py - origin[1])
            if d < closest:
                closest = d
    return closest


def _coords_of(geom: object) -> list[tuple[float, float]]:
    """Flatten a Shapely intersection result into a list of (x, y) tuples."""
    out: list[tuple[float, float]] = []
    if hasattr(geom, "geoms"):
        for sub in geom.geoms:
            out.extend(_coords_of(sub))
    elif hasattr(geom, "coords"):
        out.extend((float(x), float(y)) for x, y in geom.coords)
    return out


def _sensor_origin_world(
    state: VehicleState, sensor: RaySensorConfig
) -> tuple[float, float]:
    """Sensor position in world frame (rotates the body-frame offset by ego θ)."""
    cos_t = math.cos(state.theta)
    sin_t = math.sin(state.theta)
    wx = state.x + cos_t * sensor.origin_forward - sin_t * sensor.origin_lateral
    wy = state.y + sin_t * sensor.origin_forward + cos_t * sensor.origin_lateral
    return wx, wy


def _beam_angles(sensor: RaySensorConfig) -> np.ndarray:
    if sensor.n_beams == 1:
        return np.array([0.0], dtype=np.float64)
    return np.linspace(-sensor.fov_half, sensor.fov_half, sensor.n_beams, dtype=np.float64)


def cast_sensor(
    sensor: RaySensorConfig,
    state: VehicleState,
    polygons: list[Polygon],
) -> np.ndarray:
    """Returns ``(n_beams,)`` normalized distances ∈ [0, 1] for one sensor."""
    origin = _sensor_origin_world(state, sensor)
    base_angle = state.theta + sensor.heading_offset
    out = np.empty(sensor.n_beams, dtype=np.float32)
    for i, off in enumerate(_beam_angles(sensor)):
        ang = base_angle + off
        direction = (math.cos(ang), math.sin(ang))
        d = cast_ray(origin, direction, sensor.max_range, polygons)
        out[i] = d / sensor.max_range
    return out


def cast_suite(
    suite: SensorSuite,
    state: VehicleState,
    polygons: list[Polygon],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Concatenate all sensors' normalized distances into one ``(total_beams,)``.

    Optional Phase 7-B noise model: applies ``suite.range_noise_std`` Gaussian
    perturbation and ``suite.dropout_prob`` per-beam dropout (sets the beam to
    1.0 = max_range = no hit). When both are 0 (default) the output is
    bit-identical to the noise-free version.
    """
    if not suite.sensors:
        return np.zeros(0, dtype=np.float32)
    parts = [cast_sensor(s, state, polygons) for s in suite.sensors]
    out = np.concatenate(parts).astype(np.float32, copy=False)

    needs_noise = suite.range_noise_std > 0.0 or suite.dropout_prob > 0.0
    if needs_noise and rng is not None:
        if suite.range_noise_std > 0.0:
            out = out + rng.normal(0.0, suite.range_noise_std, size=out.shape).astype(
                np.float32
            )
        if suite.dropout_prob > 0.0:
            mask = rng.random(size=out.shape) < suite.dropout_prob
            out = np.where(mask, np.float32(1.0), out)
        out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)
    return out


# --- Sensor presets ---------------------------------------------------------


def default_adas_suite(vehicle_length: float = 4.5, vehicle_width: float = 1.8) -> SensorSuite:
    """ADAS-inspired layout: front long-range narrow + two front corners + rear wide.

    Total = 28 beams (8 + 6 + 6 + 8).
    """
    half_l = vehicle_length / 2.0
    half_w = vehicle_width / 2.0
    return SensorSuite(
        sensors=[
            RaySensorConfig(
                name="front_long",
                origin_forward=half_l,
                origin_lateral=0.0,
                heading_offset=0.0,
                fov_half=math.radians(15.0),
                n_beams=8,
                max_range=150.0,
            ),
            RaySensorConfig(
                name="front_left_corner",
                origin_forward=half_l,
                origin_lateral=half_w,
                heading_offset=math.radians(45.0),
                fov_half=math.radians(45.0),
                n_beams=6,
                max_range=60.0,
            ),
            RaySensorConfig(
                name="front_right_corner",
                origin_forward=half_l,
                origin_lateral=-half_w,
                heading_offset=math.radians(-45.0),
                fov_half=math.radians(45.0),
                n_beams=6,
                max_range=60.0,
            ),
            RaySensorConfig(
                name="rear_center",
                origin_forward=-half_l,
                origin_lateral=0.0,
                heading_offset=math.pi,
                fov_half=math.radians(75.0),
                n_beams=8,
                max_range=50.0,
            ),
        ]
    )


def default_uniform360_suite(n_beams: int = 32, max_range: float = 60.0) -> SensorSuite:
    """Lidar-like uniform 360° single sensor at the car center."""
    if n_beams <= 1:
        raise ValueError("uniform360 needs at least 2 beams")
    # Beam angles span [-(180 - 360/n_beams/2), +180 - 360/n_beams/2] roughly,
    # implemented by a single sensor with fov_half slightly below π so beams
    # don't double up at exactly ±π.
    fov_half = math.pi * (1.0 - 1.0 / n_beams)
    return SensorSuite(
        sensors=[
            RaySensorConfig(
                name="uniform360",
                origin_forward=0.0,
                origin_lateral=0.0,
                heading_offset=0.0,
                fov_half=fov_half,
                n_beams=n_beams,
                max_range=max_range,
            )
        ]
    )


# --- Auxiliary observations -------------------------------------------------


def ego_state_vector(
    state: VehicleState,
    params: VehicleParams,
    road: RoadConfig,
    max_speed: float = 30.0,
    *,
    curvature_offset_y: float = 0.0,
    speed_limit_mps: float = 0.0,
) -> np.ndarray:
    """6-dim ego vector: ``[v_norm, sin(θ), cos(θ), δ_norm, lane_offset_norm,
    speed_limit_norm]``.

    `lane_offset_norm` is the signed lateral offset from the *nearest* lane
    center, normalized by half the lane width so ±1 means "at the lane edge".
    On a curved road, callers pass ``curvature_offset_y =
    World.centerline_offset(state.x)`` so the lane snap is computed in the
    "as-if-straight" frame.

    `speed_limit_norm` = ``speed_limit_mps / max_speed`` clipped to [0, 1].
    Pass 0.0 to disable (training without speed-limit awareness). When
    randomly sampled per reset, this channel lets a single policy adapt to
    the active limit at deploy time (Phase 8.2-v2).
    """
    if max_speed <= 0:
        raise ValueError(f"max_speed must be positive, got {max_speed}")

    v_norm = float(np.clip(state.v / max_speed, -1.0, 1.0))
    sin_t = math.sin(state.theta)
    cos_t = math.cos(state.theta)
    delta_norm = float(np.clip(state.delta / params.max_steer_angle, -1.0, 1.0))

    shifted_y = state.y - curvature_offset_y
    nearest_lane = max(
        0,
        min(road.n_lanes - 1, int(round(shifted_y / road.lane_width - 0.5))),
    )
    lane_offset = shifted_y - road.lane_center_y(nearest_lane)
    lane_offset_norm = float(
        np.clip(lane_offset / (road.lane_width / 2.0), -1.0, 1.0)
    )
    speed_limit_norm = float(np.clip(speed_limit_mps / max_speed, 0.0, 1.0))

    return np.array(
        [v_norm, sin_t, cos_t, delta_norm, lane_offset_norm, speed_limit_norm],
        dtype=np.float32,
    )


def lane_sense_vector(
    state: VehicleState,
    road: RoadConfig,
    *,
    centerline_offset_y: float = 0.0,
    centerline_tangent_rad: float = 0.0,
    centerline_curvature: float = 0.0,
    max_curvature: float = 0.03,
) -> np.ndarray:
    """5-dim lane-perception vector. The first 4 dims mimic a forward camera +
    CV pipeline (real LDW-style relative measurements); the 5th dim mimics an
    HD-map / GPS lookup providing the ego's *absolute* lane index.

    Layout: ``[dist_left_marking, dist_right_marking, heading_vs_lane,
              curvature, lane_index_norm]``

    - ``dist_left_marking``  (camera): signed lateral distance to the nearest
      lane separator on the ego's *left* (world +y), normalized by lane width.
    - ``dist_right_marking`` (camera): same for the right (world −y). When the
      ego is perfectly centered both ≈ +0.5; the pair brackets the ego inside
      its current lane.
    - ``heading_vs_lane``    (camera): ``(ego.θ − road tangent) / π`` ∈ [−1, +1].
    - ``curvature``          (camera): κ at ego.x clipped to ``±max_curvature``
      and divided by it. ±1 ⇒ tight bend.
    - ``lane_index_norm``    (HD-map / GPS): ego's lane index mapped to
      [-1, +1] so ``-1 = rightmost``, ``+1 = leftmost``. With ``n_lanes==1``
      always 0. *Not derivable from raycast in real time*; we treat it as a
      separate sensor channel mirroring the way real ADAS stacks combine
      camera-LDW with HD-map localisation.
    """
    if max_curvature <= 0:
        raise ValueError(f"max_curvature must be positive, got {max_curvature}")

    # Work in the road's straight-frame coordinates so lane separators sit at
    # constant y values regardless of curvature.
    y_local = state.y - centerline_offset_y

    # Lane separator y values include the road outer edges (so the ego's
    # "left/right marking" is well-defined even in the leftmost/rightmost lane).
    sep_ys = [i * road.lane_width for i in range(road.n_lanes + 1)]
    above = [s for s in sep_ys if s >= y_local]
    below = [s for s in sep_ys if s <= y_local]
    left_y = above[0] if above else sep_ys[-1]
    right_y = below[-1] if below else sep_ys[0]

    dist_left_norm = float(np.clip((left_y - y_local) / road.lane_width, -1.0, 1.0))
    dist_right_norm = float(np.clip((y_local - right_y) / road.lane_width, -1.0, 1.0))

    raw = state.theta - centerline_tangent_rad
    wrapped = math.atan2(math.sin(raw), math.cos(raw))
    heading_vs_lane = wrapped / math.pi

    curvature_norm = float(
        np.clip(centerline_curvature / max_curvature, -1.0, 1.0)
    )

    if road.n_lanes <= 1:
        lane_index_norm = 0.0
    else:
        # int(round(...)) snaps; clamp to valid range in case the ego is briefly
        # past the road edge (e.g. mid-collision frame).
        lane_idx = int(
            np.clip(
                round(y_local / road.lane_width - 0.5),
                0,
                road.n_lanes - 1,
            )
        )
        lane_index_norm = (lane_idx / (road.n_lanes - 1)) * 2.0 - 1.0

    return np.array(
        [
            dist_left_norm,
            dist_right_norm,
            heading_vs_lane,
            curvature_norm,
            lane_index_norm,
        ],
        dtype=np.float32,
    )


def goal_relative_vector(
    state: VehicleState,
    goal: tuple[float, float, float],
    pos_norm: float = 100.0,
) -> np.ndarray:
    """3-dim goal vector in *ego frame*: ``[Δx_norm, Δy_norm, Δθ_norm]``.

    - Position is rotated by ``-ego.theta`` so +x points forward, +y left.
    - Distance components are clipped to ±1 after dividing by ``pos_norm``.
    - ``Δθ`` is wrapped to ``[-π, π]`` then divided by π.
    """
    if pos_norm <= 0:
        raise ValueError(f"pos_norm must be positive, got {pos_norm}")

    dx = goal[0] - state.x
    dy = goal[1] - state.y
    cos_t = math.cos(-state.theta)
    sin_t = math.sin(-state.theta)
    rel_x = cos_t * dx - sin_t * dy
    rel_y = sin_t * dx + cos_t * dy

    dtheta = math.atan2(math.sin(goal[2] - state.theta), math.cos(goal[2] - state.theta))

    return np.array(
        [
            float(np.clip(rel_x / pos_norm, -1.0, 1.0)),
            float(np.clip(rel_y / pos_norm, -1.0, 1.0)),
            float(dtheta / math.pi),
        ],
        dtype=np.float32,
    )
