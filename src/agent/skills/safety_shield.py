"""TTC-based hard safety shield (Phase 9).

Policy-agnostic control filter placed between any learned policy / SkillRunner
and ``DrivingEnv.step()``. Inspects only the standard 4-key observation dict:

    - ``obs["raycast"][0:8]``: ``front_long`` beams (default range 150 m)
    - ``obs["ego_state"][0]``: normalized ego speed (``v / max_speed``)
    - ``obs["ego_state"][5]``: normalized speed limit (optional, Phase 8.2-v2)

Action contract: ``[steer_rate, throttle, brake]`` in ``[-1, 1] x [0, 1] x [0, 1]``.

Design goals:
    1. Zero coupling to env internals or policy weights.
    2. Hard emergency braking when front TTC or clearance drops below floor.
    3. Optional gentle speed-limit throttle guard (respects active limit).
    4. Full intervention telemetry so before/after CLS comparisons can report
       exact intervention rate and trigger reasons.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SafetyShieldConfig:
    front_long_max_range_m: float = 150.0
    n_front_long_beams: int = 8
    max_speed_mps: float = 30.0
    min_speed_mps: float = 0.5
    ttc_brake_threshold_s: float = 2.0
    ttc_full_brake_s: float = 1.0
    emergency_dist_m: float = 4.0
    enable_speed_limit_guard: bool = True
    speed_limit_margin: float = 1.02
    speed_limit_brake: float = 0.35


@dataclass(frozen=True)
class ShieldDecision:
    action: np.ndarray
    intervened: bool
    reason: str
    ttc_s: float
    front_dist_m: float
    speed_mps: float


class TTCSafetyShield:
    """Stateless safety filter that overrides throttle/brake when unsafe."""

    def __init__(self, config: SafetyShieldConfig | None = None) -> None:
        self.config = config or SafetyShieldConfig()

    def filter(
        self,
        obs: dict[str, np.ndarray],
        action: np.ndarray,
    ) -> ShieldDecision:
        cfg = self.config
        safe = np.asarray(action, dtype=np.float32).copy()
        ray = np.asarray(obs["raycast"], dtype=np.float32)
        ego = np.asarray(obs["ego_state"], dtype=np.float32)

        speed_mps = max(0.0, float(ego[0]) * cfg.max_speed_mps)
        if ray.size >= cfg.n_front_long_beams:
            front_dist_m = float(ray[: cfg.n_front_long_beams].min()) * cfg.front_long_max_range_m
        else:
            front_dist_m = float("inf")

        ttc_s = (
            front_dist_m / speed_mps
            if speed_mps > cfg.min_speed_mps and np.isfinite(front_dist_m)
            else float("inf")
        )

        # 1. Hard clearance floor: immediate full brake.
        if front_dist_m < cfg.emergency_dist_m and speed_mps > cfg.min_speed_mps:
            safe[1] = 0.0
            safe[2] = 1.0
            return ShieldDecision(
                action=safe,
                intervened=True,
                reason="emergency_distance",
                ttc_s=ttc_s,
                front_dist_m=front_dist_m,
                speed_mps=speed_mps,
            )

        # 2. Front TTC floor: cut throttle and apply progressive-to-full brake.
        if ttc_s < cfg.ttc_brake_threshold_s:
            span = max(1e-6, cfg.ttc_brake_threshold_s - cfg.ttc_full_brake_s)
            urgency = float(np.clip((cfg.ttc_brake_threshold_s - ttc_s) / span, 0.0, 1.0))
            target_brake = 0.4 + 0.6 * urgency
            safe[1] = 0.0
            safe[2] = float(max(safe[2], target_brake))
            return ShieldDecision(
                action=safe,
                intervened=True,
                reason="ttc_brake",
                ttc_s=ttc_s,
                front_dist_m=front_dist_m,
                speed_mps=speed_mps,
            )

        # 3. Soft speed-limit guard when obs carries active limit (ego_state[5]).
        if cfg.enable_speed_limit_guard and ego.size >= 6:
            limit_mps = float(ego[5]) * cfg.max_speed_mps
            if limit_mps > 0.0 and speed_mps > limit_mps * cfg.speed_limit_margin:
                safe[1] = 0.0
                safe[2] = float(max(safe[2], cfg.speed_limit_brake))
                return ShieldDecision(
                    action=safe,
                    intervened=True,
                    reason="speed_limit",
                    ttc_s=ttc_s,
                    front_dist_m=front_dist_m,
                    speed_mps=speed_mps,
                )

        return ShieldDecision(
            action=safe,
            intervened=False,
            reason="none",
            ttc_s=ttc_s,
            front_dist_m=front_dist_m,
            speed_mps=speed_mps,
        )
