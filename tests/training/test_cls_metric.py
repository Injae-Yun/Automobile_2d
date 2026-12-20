"""Unit tests for the NuPlan-style CLS metric collector (Phase 8.3)."""
from __future__ import annotations

import numpy as np

from src.training.cls_metric import CLSCollector, CLSResult, aggregate_cls


def _empty_obs(n_beams: int = 28) -> dict[str, np.ndarray]:
    return {"raycast": np.ones(n_beams, dtype=np.float32)}


def test_clean_arrival_gives_full_route_completion() -> None:
    """Vehicle starts 100m from goal, makes 10m progress for 10 steps, arrives."""
    coll = CLSCollector(dt=0.1)
    for i in range(10):
        info = {
            "progress": 10.0,
            "speed": 10.0,
            "lane_dev": 0.0,
            "dist_to_goal": 90.0 - 10.0 * i,
            "termination": "" if i < 9 else "arrived",
            "speed_violation": 0.0,
        }
        coll.step(_empty_obs(), info)
    res = coll.finalize()
    assert res.route_completion == 1.0
    assert res.collisions == 0
    assert res.off_road == 0
    assert res.cls_score > 0.0


def test_collision_zeros_cls() -> None:
    coll = CLSCollector(dt=0.1)
    for i in range(5):
        info = {
            "progress": 10.0,
            "speed": 10.0,
            "lane_dev": 0.0,
            "dist_to_goal": 50.0 - 10.0 * i,
            "termination": "" if i < 4 else "collision",
            "speed_violation": 0.0,
        }
        coll.step(_empty_obs(), info)
    res = coll.finalize()
    assert res.collisions == 1
    assert res.cls_score == 0.0  # terminal failure → CLS=0


def test_off_road_zeros_cls() -> None:
    coll = CLSCollector(dt=0.1)
    info = {
        "progress": 5.0,
        "speed": 10.0,
        "lane_dev": 0.0,
        "dist_to_goal": 100.0,
        "termination": "off_road",
        "speed_violation": 0.0,
    }
    coll.step(_empty_obs(), info)
    res = coll.finalize()
    assert res.off_road == 1
    assert res.cls_score == 0.0


def test_speed_violation_counted_per_step() -> None:
    coll = CLSCollector(dt=0.1)
    for i in range(10):
        info = {
            "progress": 10.0,
            "speed": 20.0,
            "lane_dev": 0.0,
            "dist_to_goal": 90.0 - 10.0 * i,
            "termination": "" if i < 9 else "arrived",
            "speed_violation": 1.0 if i >= 5 else 0.0,
        }
        coll.step(_empty_obs(), info)
    res = coll.finalize()
    assert res.speed_violation_steps == 5


def test_lane_departure_counted_when_dev_at_threshold() -> None:
    coll = CLSCollector(dt=0.1, lane_dep_threshold=1.0)
    for i in range(10):
        info = {
            "progress": 10.0,
            "speed": 10.0,
            "lane_dev": 1.0 if i % 2 == 0 else 0.5,  # 5 departure steps
            "dist_to_goal": 90.0 - 10.0 * i,
            "termination": "" if i < 9 else "arrived",
            "speed_violation": 0.0,
        }
        coll.step(_empty_obs(), info)
    res = coll.finalize()
    assert res.lane_departure_steps == 5


def test_ttc_uses_front_beams_and_speed() -> None:
    """Front beam at 0.1 normalized × 150m / 10 m/s = 1.5s TTC."""
    coll = CLSCollector(dt=0.1, front_long_max_range_m=150.0, n_front_long_beams=8)
    obs = {"raycast": np.full(28, 1.0, dtype=np.float32)}
    obs["raycast"][:8] = 0.1  # front-long fan: 15m
    for i in range(5):
        info = {
            "progress": 5.0,
            "speed": 10.0,
            "lane_dev": 0.0,
            "dist_to_goal": 100.0 - 5.0 * i,
            "termination": "" if i < 4 else "arrived",
            "speed_violation": 0.0,
        }
        coll.step(obs, info)
    res = coll.finalize()
    assert abs(res.ttc_min - 1.5) < 1e-3
    assert abs(res.ttc_p10 - 1.5) < 1e-3


def test_ttc_skipped_when_speed_below_floor() -> None:
    """Stationary vehicle → no TTC samples → ttc=inf."""
    coll = CLSCollector(dt=0.1, ttc_safety_floor_mps=0.5)
    obs = {"raycast": np.full(28, 0.1, dtype=np.float32)}
    for i in range(5):
        info = {
            "progress": 0.0,
            "speed": 0.0,  # stationary
            "lane_dev": 0.0,
            "dist_to_goal": 100.0,
            "termination": "" if i < 4 else "arrived",
            "speed_violation": 0.0,
        }
        coll.step(obs, info)
    res = coll.finalize()
    assert np.isinf(res.ttc_min)


def test_jerk_rms_zero_when_speed_constant() -> None:
    coll = CLSCollector(dt=0.1)
    for i in range(20):
        info = {
            "progress": 1.0,
            "speed": 10.0,  # constant
            "lane_dev": 0.0,
            "dist_to_goal": 100.0 - i,
            "termination": "" if i < 19 else "arrived",
            "speed_violation": 0.0,
        }
        coll.step(_empty_obs(), info)
    res = coll.finalize()
    assert res.jerk_rms < 1e-6


def test_ttc_violation_counted_per_step() -> None:
    """Front beams at 0.05 normalized × 150m / 10m/s = 0.75s — below 1.5s threshold."""
    coll = CLSCollector(dt=0.1, ttc_infraction_threshold_s=1.5)
    obs = {"raycast": np.full(28, 1.0, dtype=np.float32)}
    obs["raycast"][:8] = 0.05  # 7.5m / 10 m/s = 0.75s TTC
    for i in range(10):
        info = {
            "progress": 5.0,
            "speed": 10.0,
            "lane_dev": 0.0,
            "dist_to_goal": 95.0 - 5.0 * i,
            "termination": "" if i < 9 else "arrived",
            "speed_violation": 0.0,
        }
        coll.step(obs, info)
    res = coll.finalize()
    assert res.ttc_violation_steps == 10


def test_routing_quality_excludes_speed_violation() -> None:
    """High speed_violation alone tanks cls_score but not cls_routing_quality."""
    coll = CLSCollector(dt=0.1)
    for i in range(10):
        info = {
            "progress": 10.0,
            "speed": 20.0,
            "lane_dev": 0.0,
            "dist_to_goal": 90.0 - 10.0 * i,
            "termination": "" if i < 9 else "arrived",
            "speed_violation": 1.0,  # every step violates
        }
        coll.step(_empty_obs(), info)
    res = coll.finalize()
    assert res.speed_violation_steps == 10
    # cls_score is suppressed by speed_violation; cls_routing_quality isn't.
    assert res.cls_routing_quality > res.cls_score
    assert res.cls_routing_quality > 0.9  # only the comfort term ≈ 1.0


def test_aggregate_cls_handles_empty_and_mixed() -> None:
    assert aggregate_cls([]) == {}
    res = [
        CLSResult(0.5, 0, 0, 3, 1, 2, 1.5, 1.5, 2.0, 0.4, 0.4),
        CLSResult(1.0, 0, 0, 0, 0, 0, 5.0, 5.0, 1.0, 0.95, 0.95),
    ]
    agg = aggregate_cls(res)
    assert agg["n_episodes"] == 2
    assert abs(agg["route_completion_mean"] - 0.75) < 1e-6
    assert agg["speed_violation_steps_total"] == 3
    assert agg["ttc_violation_steps_total"] == 2
    assert abs(agg["cls_score_mean"] - 0.675) < 1e-6
    assert abs(agg["cls_routing_quality_mean"] - 0.675) < 1e-6
