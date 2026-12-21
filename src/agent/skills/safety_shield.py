"""TTC-based hard safety shield (Phase 9 static + Phase 10 P2 relative).

Policy-agnostic control filter placed between any learned policy / SkillRunner
and ``DrivingEnv.step()``. Inspects only the standard 4-key observation dict:

    - ``obs["raycast"][0:8]``: ``front_long`` beams (default range 150 m)
    - ``obs["ego_state"][0]``: normalized ego speed (``v / max_speed``)
    - ``obs["ego_state"][5]``: normalized speed limit (optional, Phase 8.2-v2)

Action contract: ``[steer_rate, throttle, brake]`` in ``[-1, 1] x [0, 1] x [0, 1]``.

Modes:
    - ``"static"`` (default, backward compatible): assumes stationary obstacle,
      ``TTC = d_front / v_ego``.
    - ``"relative"`` (Phase 10 P2, real_AV F2): estimates closing speed from
      EMA-smoothed time derivative of ``d_front``, sets
      ``TTC = d_front / max(closing_speed, eps)`` (``inf`` when separating),
      and applies hysteresis (enter 2.0 s / release 2.5 s) plus a brake rate
      limiter to reduce jerk spikes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class SafetyShieldConfig:
    mode: Literal["static", "relative"] = "static"
    dt: float = 0.1
    front_long_max_range_m: float = 150.0
    n_front_long_beams: int = 8
    max_speed_mps: float = 30.0
    min_speed_mps: float = 0.5
    ttc_brake_threshold_s: float = 2.0
    ttc_release_threshold_s: float = 2.5
    ttc_full_brake_s: float = 1.0
    closing_ema_alpha: float = 0.35
    closing_speed_clip_mps: float = 30.0
    max_brake_rate_per_s: float = 3.0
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
    closing_speed_mps: float = 0.0


class TTCSafetyShield:
    """Safety filter that overrides throttle/brake when unsafe.

    Call :meth:`reset` at the start of every episode when using
    ``mode="relative"`` so closing-speed, hysteresis, and rate-limiter state
    do not leak across episodes.
    """

    def __init__(self, config: SafetyShieldConfig | None = None) -> None:
        self.config = config or SafetyShieldConfig()
        self._prev_front_dist_m: float | None = None
        self._closing_ema_mps: float = 0.0
        self._ttc_active: bool = False
        self._prev_brake_cmd: float = 0.0

    def reset(self) -> None:
        self._prev_front_dist_m = None
        self._closing_ema_mps = 0.0
        self._ttc_active = False
        self._prev_brake_cmd = 0.0

    def _estimate_closing_speed(self, front_dist_m: float) -> float:
        cfg = self.config
        if self._prev_front_dist_m is None or not np.isfinite(front_dist_m):
            self._prev_front_dist_m = front_dist_m if np.isfinite(front_dist_m) else None
            return self._closing_ema_mps
        dt = max(1e-6, cfg.dt)
        raw = (self._prev_front_dist_m - front_dist_m) / dt
        raw = float(np.clip(raw, -cfg.closing_speed_clip_mps, cfg.closing_speed_clip_mps))
        alpha = float(np.clip(cfg.closing_ema_alpha, 0.0, 1.0))
        self._closing_ema_mps = alpha * raw + (1.0 - alpha) * self._closing_ema_mps
        self._prev_front_dist_m = front_dist_m
        return self._closing_ema_mps

    def _rate_limit_brake(self, target_brake: float) -> float:
        cfg = self.config
        if cfg.mode != "relative" or cfg.max_brake_rate_per_s <= 0.0:
            self._prev_brake_cmd = target_brake
            return target_brake
        max_step = cfg.max_brake_rate_per_s * max(1e-6, cfg.dt)
        limited = float(
            np.clip(
                target_brake,
                self._prev_brake_cmd - max_step,
                self._prev_brake_cmd + max_step,
            )
        )
        self._prev_brake_cmd = limited
        return limited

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

        if cfg.mode == "relative":
            closing_mps = self._estimate_closing_speed(front_dist_m)
            ttc_s = (
                front_dist_m / closing_mps
                if closing_mps > 1e-3 and np.isfinite(front_dist_m)
                else float("inf")
            )
        else:
            closing_mps = speed_mps
            ttc_s = (
                front_dist_m / speed_mps
                if speed_mps > cfg.min_speed_mps and np.isfinite(front_dist_m)
                else float("inf")
            )

        # 1. Hard clearance floor: immediate full brake (bypasses rate limiter).
        if front_dist_m < cfg.emergency_dist_m and speed_mps > cfg.min_speed_mps:
            safe[1] = 0.0
            safe[2] = 1.0
            self._ttc_active = True
            self._prev_brake_cmd = 1.0
            return ShieldDecision(
                action=safe,
                intervened=True,
                reason="emergency_distance",
                ttc_s=ttc_s,
                front_dist_m=front_dist_m,
                speed_mps=speed_mps,
                closing_speed_mps=closing_mps,
            )

        # 2. Front TTC floor (with hysteresis in relative mode).
        if cfg.mode == "relative":
            if self._ttc_active:
                ttc_trigger = ttc_s < cfg.ttc_release_threshold_s
            else:
                ttc_trigger = ttc_s < cfg.ttc_brake_threshold_s
            self._ttc_active = ttc_trigger
        else:
            ttc_trigger = ttc_s < cfg.ttc_brake_threshold_s

        if ttc_trigger:
            span = max(1e-6, cfg.ttc_brake_threshold_s - cfg.ttc_full_brake_s)
            urgency = float(np.clip((cfg.ttc_brake_threshold_s - ttc_s) / span, 0.0, 1.0))
            raw_brake = float(max(safe[2], 0.4 + 0.6 * urgency))
            safe[1] = 0.0
            safe[2] = self._rate_limit_brake(raw_brake)
            return ShieldDecision(
                action=safe,
                intervened=True,
                reason="ttc_brake",
                ttc_s=ttc_s,
                front_dist_m=front_dist_m,
                speed_mps=speed_mps,
                closing_speed_mps=closing_mps,
            )

        # 3. Soft speed-limit guard when obs carries active limit (ego_state[5]).
        if cfg.enable_speed_limit_guard and ego.size >= 6:
            limit_mps = float(ego[5]) * cfg.max_speed_mps
            if limit_mps > 0.0 and speed_mps > limit_mps * cfg.speed_limit_margin:
                safe[1] = 0.0
                target = float(max(safe[2], cfg.speed_limit_brake))
                safe[2] = self._rate_limit_brake(target)
                return ShieldDecision(
                    action=safe,
                    intervened=True,
                    reason="speed_limit",
                    ttc_s=ttc_s,
                    front_dist_m=front_dist_m,
                    speed_mps=speed_mps,
                    closing_speed_mps=closing_mps,
                )

        self._prev_brake_cmd = float(safe[2])
        return ShieldDecision(
            action=safe,
            intervened=False,
            reason="none",
            ttc_s=ttc_s,
            front_dist_m=front_dist_m,
            speed_mps=speed_mps,
            closing_speed_mps=closing_mps,
        )
