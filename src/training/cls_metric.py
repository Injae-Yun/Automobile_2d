"""NuPlan-style Closed-Loop Score (CLS) metric collector (Phase 8.3).

Five components, all computed from the standard `DrivingEnv` observation +
info dict, no extra env hooks needed:

    1. Route Completion (RC): cumulative ``info["progress"]`` ÷ initial
       ``info["dist_to_goal"]`` (clamped to [0, 1]).
    2. Infraction Count (IC): per-episode counts of {collision, off_road,
       speed_violation_steps, lane_departure_steps}. Lane departure =
       ``info["lane_dev"] >= 1.0`` (ego beyond half a lane width from lane
       center for that step).
    3. Time-To-Collision (TTC): ``min(front_long_beams) * max_range / speed``
       per step, infinity when stationary. Aggregated as ``ttc_min`` and
       ``ttc_p10`` (10th-percentile, more robust than min in noisy obs).
    4. Comfort: jerk RMS in m/s³ from finite-difference of ``info["speed"]``.
    5. CLS overall: weighted product of normalized sub-scores (NuPlan-style)
       so that any single failure (collision / off-road) zeroes the trip.

The collector is policy-agnostic — it consumes whatever ``obs / info`` the env
returns. CLS is not a *training* signal; it is for comparing different
policies on the same evaluation route.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CLSResult:
    route_completion: float
    collisions: int
    off_road: int
    speed_violation_steps: int
    lane_departure_steps: int
    ttc_violation_steps: int
    ttc_min: float
    ttc_p10: float
    jerk_rms: float
    cls_score: float
    cls_routing_quality: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "route_completion": round(self.route_completion, 4),
            "collisions": int(self.collisions),
            "off_road": int(self.off_road),
            "speed_violation_steps": int(self.speed_violation_steps),
            "lane_departure_steps": int(self.lane_departure_steps),
            "ttc_violation_steps": int(self.ttc_violation_steps),
            "ttc_min": round(self.ttc_min, 3) if np.isfinite(self.ttc_min) else float("inf"),
            "ttc_p10": round(self.ttc_p10, 3) if np.isfinite(self.ttc_p10) else float("inf"),
            "jerk_rms": round(self.jerk_rms, 4),
            "cls_score": round(self.cls_score, 4),
            "cls_routing_quality": round(self.cls_routing_quality, 4),
        }


class CLSCollector:
    """Accumulate per-step state for one episode then call ``finalize()``.

    Args:
        dt: env step duration in seconds (typically 1/policy_frequency).
        front_long_max_range_m: physical range of the ``front_long`` sensor;
            used to denormalize the raycast value.
        n_front_long_beams: how many leading entries of the raycast vector
            are the ``front_long`` fan (default ADAS suite = 8).
        lane_dep_threshold: ``info["lane_dev"]`` is normalized to [0, 1]
            against half a lane width; 1.0 means the ego is *at* the lane
            edge. Sustaining ≥ this threshold counts as a lane departure
            step.
        ttc_safety_floor: minimum speed (m/s) at which TTC is computed;
            avoids 0-speed division.
    """

    def __init__(
        self,
        dt: float,
        front_long_max_range_m: float = 150.0,
        n_front_long_beams: int = 8,
        lane_dep_threshold: float = 1.0,
        ttc_safety_floor_mps: float = 0.5,
        ttc_infraction_threshold_s: float = 1.5,
    ) -> None:
        self.dt = dt
        self.front_long_max_range_m = front_long_max_range_m
        self.n_front_long_beams = n_front_long_beams
        self.lane_dep_threshold = lane_dep_threshold
        self.ttc_safety_floor_mps = ttc_safety_floor_mps
        self.ttc_infraction_threshold_s = ttc_infraction_threshold_s

        self._initial_dist: float | None = None
        self._cum_progress: float = 0.0
        self._collisions: int = 0
        self._off_road: int = 0
        self._speed_viol: int = 0
        self._lane_dep: int = 0
        self._ttc_viol: int = 0
        self._ttcs: list[float] = []
        self._speeds: list[float] = []

    def step(self, obs: dict[str, np.ndarray], info: dict[str, float | str]) -> None:
        """Record one (obs, info) pair after env.step()."""
        if self._initial_dist is None:
            self._initial_dist = float(info.get("dist_to_goal", 0.0)) + float(info.get("progress", 0.0))
        self._cum_progress += float(info.get("progress", 0.0))

        speed = float(info.get("speed", 0.0))
        self._speeds.append(speed)

        # Front-long min over the leading raycast beams.
        ray = np.asarray(obs["raycast"], dtype=np.float32)
        if ray.size >= self.n_front_long_beams and speed > self.ttc_safety_floor_mps:
            front_min_norm = float(ray[: self.n_front_long_beams].min())
            front_dist_m = front_min_norm * self.front_long_max_range_m
            ttc = front_dist_m / speed
            self._ttcs.append(ttc)
            if ttc < self.ttc_infraction_threshold_s:
                self._ttc_viol += 1

        if float(info.get("speed_violation", 0.0)) > 0:
            self._speed_viol += 1
        if float(info.get("lane_dev", 0.0)) >= self.lane_dep_threshold:
            self._lane_dep += 1
        term = info.get("termination", "")
        if term == "collision":
            self._collisions = 1
        elif term == "off_road":
            self._off_road = 1

    def finalize(self) -> CLSResult:
        rc = (
            float(np.clip(self._cum_progress / self._initial_dist, 0.0, 1.0))
            if self._initial_dist and self._initial_dist > 0.0
            else 0.0
        )

        ttc_min = float(min(self._ttcs)) if self._ttcs else float("inf")
        ttc_p10 = float(np.percentile(self._ttcs, 10)) if self._ttcs else float("inf")

        # Jerk = d(accel)/dt; accel = d(speed)/dt. Compute via second
        # finite-difference of the speed trace.
        speed_arr = np.asarray(self._speeds, dtype=np.float64)
        if speed_arr.size >= 3:
            accel = np.diff(speed_arr) / self.dt
            jerk = np.diff(accel) / self.dt
            jerk_rms = float(np.sqrt(np.mean(jerk**2)))
        else:
            jerk_rms = 0.0

        # CLS overall — NuPlan-style weighted product. Hard failure (collision
        # / off-road) zeroes the trip. Soft infractions (speed violation, lane
        # departure, TTC drop below threshold) apply multiplicative penalties
        # equal to ``1 - rate``. Comfort scales linearly with jerk RMS.
        steps = max(1, len(self._speeds))
        speed_viol_rate = self._speed_viol / steps
        lane_dep_rate = self._lane_dep / steps
        ttc_viol_rate = self._ttc_viol / steps
        infraction_score = float(
            np.clip(
                1.0 - speed_viol_rate - 0.5 * lane_dep_rate - ttc_viol_rate,
                0.0,
                1.0,
            )
        )
        # Routing-quality score: same product but drops the speed-violation
        # term. Used when no policy in the comparison has been trained on
        # speed limits (Phase 8.2 abandoned with `obs` missing the limit) —
        # speed_viol_rate is then a constant ~0.6-0.7 across all models and
        # drowns out routing / safety differences in cls_score. Reinstate
        # cls_score as the primary metric once an obs-aware speed-limit fix
        # ships.
        routing_infraction_score = float(
            np.clip(1.0 - 0.5 * lane_dep_rate - ttc_viol_rate, 0.0, 1.0)
        )
        comfort_score = float(np.clip(1.0 - jerk_rms / 50.0, 0.0, 1.0))
        no_terminal_failure = 1.0 if (self._collisions + self._off_road) == 0 else 0.0
        cls = rc * no_terminal_failure * infraction_score * comfort_score
        cls_routing = (
            rc * no_terminal_failure * routing_infraction_score * comfort_score
        )

        return CLSResult(
            route_completion=rc,
            collisions=self._collisions,
            off_road=self._off_road,
            speed_violation_steps=self._speed_viol,
            lane_departure_steps=self._lane_dep,
            ttc_violation_steps=self._ttc_viol,
            ttc_min=ttc_min,
            ttc_p10=ttc_p10,
            jerk_rms=jerk_rms,
            cls_score=float(cls),
            cls_routing_quality=float(cls_routing),
        )


def aggregate_cls(results: list[CLSResult]) -> dict[str, float | int]:
    """Aggregate per-episode CLSResult into mean/total fields for a route."""
    if not results:
        return {}
    finite_ttc = [r.ttc_p10 for r in results if np.isfinite(r.ttc_p10)]
    return {
        "n_episodes": len(results),
        "route_completion_mean": float(np.mean([r.route_completion for r in results])),
        "collisions_total": int(sum(r.collisions for r in results)),
        "off_road_total": int(sum(r.off_road for r in results)),
        "speed_violation_steps_total": int(sum(r.speed_violation_steps for r in results)),
        "lane_departure_steps_total": int(sum(r.lane_departure_steps for r in results)),
        "ttc_violation_steps_total": int(sum(r.ttc_violation_steps for r in results)),
        "ttc_p10_mean": float(np.mean(finite_ttc)) if finite_ttc else float("inf"),
        "jerk_rms_mean": float(np.mean([r.jerk_rms for r in results])),
        "cls_score_mean": float(np.mean([r.cls_score for r in results])),
        "cls_routing_quality_mean": float(np.mean([r.cls_routing_quality for r in results])),
    }
