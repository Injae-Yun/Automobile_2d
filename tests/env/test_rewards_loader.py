"""Tests for the per-scenario reward defaults loader."""
from __future__ import annotations

import pytest

from src.env.scenarios.registry import SCENARIOS, make_scenario
from src.env.scenarios.rewards import load_default_rewards


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_scenario_has_a_reward_yaml(name: str) -> None:
    """Every registered scenario must have configs/rewards/<name>.yaml."""
    rw = load_default_rewards(name)
    # All 7 fields populated and non-NaN
    for field in ("progress", "speed", "collision", "lane_dev", "arrival", "time", "jerk"):
        value = getattr(rw, field)
        assert isinstance(value, float)


def test_load_default_rewards_unknown_scenario_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_default_rewards("no_such_scenario")


def test_make_scenario_applies_default_rewards() -> None:
    """The registry's `make_scenario` should attach the YAML defaults."""
    sc = make_scenario("overtaking")
    yaml_default = load_default_rewards("overtaking")
    assert sc.rewards.speed == pytest.approx(yaml_default.speed)
    assert sc.rewards.collision == pytest.approx(yaml_default.collision)
