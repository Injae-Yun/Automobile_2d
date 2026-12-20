"""Phase 7 — ITS Sejong route scenarios.

Each ITS LINK along the 세종시청 → 정부청사 A* path becomes one driving
episode. Short connector links (< 50 m) are merged into the next link so the
ego always gets a meaningful run. Random traffic + obstacle injection
produces the "다양한 시나리오" variation per reset.

Caveats / known mismatches with our trained policies:
- ITS road max speeds are 30~50 kph (8.3~13.9 m/s); our PPO policies were
  trained for cruise_speed_range = (20, 30) m/s (72~108 kph). The policy will
  drive faster than the legal limit; the env doesn't penalize that yet.
- City lanes are 3.0 m wide; we keep our trained lane_width=3.5 m so the
  vehicle dynamics match the policies. The policy's lane-keeping will look
  loose relative to what a real-road sim would expect.
- The ITS LINK is a polyline; we approximate each link as our straight-line
  road with a sinusoidal sagitta-fit. Curved links with high sagitta (>5 m)
  will not be perfectly tracked.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.env.scenarios.types import ScenarioConfig
from src.env.sensors import default_adas_suite
from src.env.types import (
    DynamicVehicleSpec,
    RoadConfig,
    RoadCurvature,
    StaticObstacle,
    VehicleState,
)

ROUTE_JSON = Path("data/sejong_route.json")
MIN_LINK_LENGTH_M = 50.0  # short connectors below this get merged into successors
LANE_WIDTH_M = 3.5
DEFAULT_LANES = 2
KPH_TO_MPS = 1.0 / 3.6


def _load_raw_links() -> list[dict]:
    if not ROUTE_JSON.exists():
        raise FileNotFoundError(
            f"Route data not found at {ROUTE_JSON}. "
            "Run `python scripts/build_sejong_route.py` first."
        )
    return json.loads(ROUTE_JSON.read_text())["links"]


def _merge_short_links(links: list[dict]) -> list[dict]:
    """Fold consecutive short connector links (< MIN_LINK_LENGTH_M) into the
    next normal-length link. The merged link inherits the *first* link's
    starting (x, y, heading) and the *last* link's end + lane/speed metadata.
    """
    merged: list[dict] = []
    pending: list[dict] = []
    for lk in links:
        if lk["length_m"] < MIN_LINK_LENGTH_M and lk is not links[-1]:
            pending.append(lk)
            continue
        if pending:
            head = pending[0]
            total_length = sum(p["length_m"] for p in pending) + lk["length_m"]
            total_chord = sum(p["chord_m"] for p in pending) + lk["chord_m"]
            sag = max((p["sagitta_m"] for p in pending), default=0.0)
            sag = max(sag, lk["sagitta_m"])
            merged.append(
                {
                    "link_id": "+".join(p["link_id"] for p in pending) + "+" + lk["link_id"],
                    "f_node": head["f_node"],
                    "t_node": lk["t_node"],
                    "start_xy": head["start_xy"],
                    "end_xy": lk["end_xy"],
                    "length_m": total_length,
                    "chord_m": total_chord,
                    "sagitta_m": sag,
                    "heading_rad": head["heading_rad"],
                    "lanes": max(p["lanes"] for p in pending + [lk]),
                    "road_rank": lk["road_rank"],
                    "max_spd_kph": lk["max_spd_kph"],
                    "n_vertices": sum(p["n_vertices"] for p in pending) + lk["n_vertices"],
                    "merged_from_n": len(pending) + 1,
                }
            )
            pending = []
        else:
            merged.append({**lk, "merged_from_n": 1})
    return merged


def list_sejong_links() -> list[dict]:
    """Return the merged-link list (one entry per scenario factory)."""
    return _merge_short_links(_load_raw_links())


def _curvature_from_sagitta(sagitta_m: float, chord_m: float) -> RoadCurvature:
    """Approximate the link's curve as a sinusoid over half a wavelength.
    sagitta = max lateral deviation from chord; chord ~ link length.

    For y(s) = A·sin(2π s / λ + π/2) over s ∈ [0, λ/2], peak |y| = A. So we
    take wavelength = 2·chord and amplitude = sagitta.
    """
    if sagitta_m < 0.5 or chord_m < 1.0:
        return RoadCurvature(amplitude_range=(0.0, 0.0), wavelength_range=(50.0, 50.0))
    return RoadCurvature(
        amplitude_range=(sagitta_m, sagitta_m),
        wavelength_range=(2.0 * chord_m, 2.0 * chord_m),
        randomize_phase=False,
    )


def _random_traffic(
    rng,
    lanes: int,
    length: float,
    speed_limit_mps: float,
) -> list[DynamicVehicleSpec]:
    """0~3 IDM cars in adjacent lanes, randomly placed along the link."""
    n = int(rng.integers(0, 4))
    specs: list[DynamicVehicleSpec] = []
    for _ in range(n):
        lane = int(rng.integers(0, lanes))
        x = float(rng.uniform(20.0, max(30.0, length - 20.0)))
        v = float(rng.uniform(0.5 * speed_limit_mps, speed_limit_mps))
        specs.append(DynamicVehicleSpec(initial_x=x, lane_index=lane, initial_v=v))
    return specs


def _random_obstacles(rng, lanes: int, length: float) -> list[StaticObstacle]:
    """30% chance of a single static obstacle on a random lane shoulder."""
    if rng.random() > 0.3:
        return []
    # Need a placement window with margin from start (to give the policy
    # reaction distance) and from goal (so obstacle doesn't sit at the goal).
    margin_low, margin_high = 30.0, 20.0
    if length - margin_low - margin_high < 10.0:
        return []
    lane = int(rng.integers(0, lanes))
    cy = LANE_WIDTH_M * (lane + 0.5)
    cx = float(rng.uniform(margin_low, length - margin_high))
    return [StaticObstacle(center_x=cx, center_y=cy, length=2.0, width=1.5, yaw=0.0)]


def make_sejong_link_scenario(
    link_idx: int,
    *,
    seed: int = 0,
    with_random_traffic: bool = True,
    with_random_obstacles: bool = True,
    include_road_boundary: bool = True,
) -> ScenarioConfig:
    """Build a `ScenarioConfig` for the merged-link at index `link_idx`.

    Random elements (traffic / static obstacles) are seeded by `seed` so
    callers can reproduce a specific layout when debugging.
    """
    import numpy as np

    links = list_sejong_links()
    if not 0 <= link_idx < len(links):
        raise IndexError(f"link_idx {link_idx} out of range [0, {len(links)})")
    lk = links[link_idx]
    rng = np.random.default_rng(seed)

    lanes = max(1, lk["lanes"])
    length = max(50.0, lk["length_m"])
    speed_limit_mps = lk["max_spd_kph"] * KPH_TO_MPS

    road = RoadConfig(
        length=length,
        n_lanes=lanes,
        lane_width=LANE_WIDTH_M,
        curvature=_curvature_from_sagitta(lk["sagitta_m"], lk["chord_m"]),
    )

    # Ego starts in the rightmost lane (Korean RHD road centerline = lane 0)
    middle_lane = max(0, lanes // 2)
    start_y = road.lane_center_y(middle_lane)
    start_v = max(5.0, 0.5 * speed_limit_mps)

    # When include_road_boundary=False, raycast no longer hits the road edge
    # walls — closer to real LIDAR on city roads where curbs/sidewalks are
    # below the beam. Other params (FOV, beam count, max_range) unchanged.
    sensor_suite = default_adas_suite()
    if not include_road_boundary:
        sensor_suite = sensor_suite.model_copy(update={"include_road_boundary": False})

    return ScenarioConfig(
        name=f"sejong_link_{link_idx:02d}",
        road=road,
        static_obstacles=(
            _random_obstacles(rng, lanes, length) if with_random_obstacles else []
        ),
        dynamic_specs=(
            _random_traffic(rng, lanes, length, speed_limit_mps)
            if with_random_traffic
            else []
        ),
        start=VehicleState(x=10.0, y=start_y, theta=0.0, v=start_v),
        goal_x=length - 10.0,
        goal_y=start_y,
        goal_theta=0.0,
        max_steps=int(length / start_v / (1.0 / 10.0)) + 200,  # generous timeout
        sim_frequency=30,
        policy_frequency=10,
        sensor_suite=sensor_suite,
        # Phase 8.2: pass the ITS link's max_spd_kph through so DrivingEnv can
        # both apply a per-step speed-limit penalty (when scenario rewards
        # enable it) and surface speed_violation flags for eval.
        speed_limit_mps=speed_limit_mps,
    )
