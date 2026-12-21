"""Unit tests for the TTC-based hard safety shield."""
from __future__ import annotations

import numpy as np

from src.agent.skills.safety_shield import SafetyShieldConfig, TTCSafetyShield


def _make_obs(
    front_dist_m: float,
    speed_mps: float,
    speed_limit_mps: float = 15.0,
    max_speed_mps: float = 30.0,
    max_range_m: float = 150.0,
) -> dict[str, np.ndarray]:
    ray = np.ones(28, dtype=np.float32)
    ray[3] = np.clip(front_dist_m / max_range_m, 0.0, 1.0)
    ego = np.zeros(6, dtype=np.float32)
    ego[0] = speed_mps / max_speed_mps
    ego[5] = speed_limit_mps / max_speed_mps
    return {"raycast": ray, "ego_state": ego}


def test_pass_through_when_safe() -> None:
    shield = TTCSafetyShield()
    obs = _make_obs(front_dist_m=80.0, speed_mps=10.0, speed_limit_mps=15.0)
    action = np.array([0.2, 0.7, 0.0], dtype=np.float32)
    dec = shield.filter(obs, action)
    assert not dec.intervened
    assert dec.reason == "none"
    np.testing.assert_allclose(dec.action, action)


def test_ttc_brake_triggers_below_threshold() -> None:
    shield = TTCSafetyShield(SafetyShieldConfig(ttc_brake_threshold_s=2.0, ttc_full_brake_s=1.0))
    # TTC = 15m / 10m/s = 1.5s -> halfway between 2.0 and 1.0 -> brake >= 0.7
    obs = _make_obs(front_dist_m=15.0, speed_mps=10.0, speed_limit_mps=15.0)
    action = np.array([-0.3, 0.9, 0.0], dtype=np.float32)
    dec = shield.filter(obs, action)
    assert dec.intervened
    assert dec.reason == "ttc_brake"
    assert dec.action[0] == action[0]  # steer unchanged
    assert dec.action[1] == 0.0
    assert 0.69 <= dec.action[2] <= 0.71


def test_emergency_distance_applies_full_brake() -> None:
    shield = TTCSafetyShield(SafetyShieldConfig(emergency_dist_m=4.0))
    obs = _make_obs(front_dist_m=3.0, speed_mps=2.0, speed_limit_mps=15.0)
    action = np.array([0.1, 0.5, 0.0], dtype=np.float32)
    dec = shield.filter(obs, action)
    assert dec.intervened
    assert dec.reason == "emergency_distance"
    assert dec.action[1] == 0.0
    assert dec.action[2] == 1.0


def test_speed_limit_guard_cuts_throttle() -> None:
    shield = TTCSafetyShield(SafetyShieldConfig(enable_speed_limit_guard=True, speed_limit_brake=0.35))
    obs = _make_obs(front_dist_m=100.0, speed_mps=12.0, speed_limit_mps=8.3)
    action = np.array([0.0, 0.8, 0.0], dtype=np.float32)
    dec = shield.filter(obs, action)
    assert dec.intervened
    assert dec.reason == "speed_limit"
    assert dec.action[1] == 0.0
    assert dec.action[2] >= 0.35


def test_stationary_ego_does_not_divide_by_zero() -> None:
    shield = TTCSafetyShield()
    obs = _make_obs(front_dist_m=1.0, speed_mps=0.0, speed_limit_mps=10.0)
    action = np.array([0.0, 0.4, 0.0], dtype=np.float32)
    dec = shield.filter(obs, action)
    assert not dec.intervened
    assert np.isinf(dec.ttc_s)


def test_relative_mode_no_false_brake_when_following_constant_gap() -> None:
    # Real_AV F2: 5 m gap at steady speed (closing_speed ≈ 0) must NOT trigger TTC brake.
    shield = TTCSafetyShield(
        SafetyShieldConfig(
            mode="relative",
            dt=0.1,
            emergency_dist_m=4.0,
            enable_speed_limit_guard=False,
        )
    )
    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)
    for _ in range(10):
        obs = _make_obs(front_dist_m=5.0, speed_mps=10.0, speed_limit_mps=15.0)
        dec = shield.filter(obs, action)
        assert not dec.intervened
        assert np.isinf(dec.ttc_s)


def test_relative_mode_hysteresis_and_rate_limiter() -> None:
    shield = TTCSafetyShield(
        SafetyShieldConfig(
            mode="relative",
            dt=0.1,
            closing_ema_alpha=1.0,
            ttc_brake_threshold_s=2.0,
            ttc_release_threshold_s=2.5,
            max_brake_rate_per_s=2.0,  # max +0.2 brake per 0.1 s step
            enable_speed_limit_guard=False,
        )
    )
    act = np.array([0.0, 0.8, 0.0], dtype=np.float32)
    shield.filter(_make_obs(20.0, 10.0), act)  # seed prev_dist=20
    # closing = (20 - 18.5)/0.1 = 15 m/s → TTC = 1.23 s (< 2.0)
    d1 = shield.filter(_make_obs(18.5, 10.0), act)
    assert d1.intervened and d1.reason == "ttc_brake"
    assert d1.action[2] <= 0.21  # rate-limited from 0.0
    # closing = 7.5 m/s → TTC = 2.37 s (between 2.0 and 2.5 → stays active!)
    d2 = shield.filter(_make_obs(17.75, 10.0), act)
    assert d2.intervened and d2.reason == "ttc_brake"
    # separating → TTC = inf → released
    d3 = shield.filter(_make_obs(18.0, 10.0), act)
    assert not d3.intervened

