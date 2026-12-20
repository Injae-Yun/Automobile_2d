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
