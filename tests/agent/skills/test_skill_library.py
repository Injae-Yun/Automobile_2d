"""SkillLibrary + Skill base + ScenarioSkill behaviour."""
from __future__ import annotations

import numpy as np
import pytest

from src.agent.skills import (
    PolicyAgent,
    ScenarioSkill,
    SkillContext,
    SkillLibrary,
)


class _DummyAgent:
    """Minimal PolicyAgent that records reset/act calls."""

    def __init__(self, fixed_action: np.ndarray) -> None:
        self.fixed_action = fixed_action
        self.reset_calls = 0
        self.act_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.act_calls += 1
        return self.fixed_action


def _obs() -> dict[str, np.ndarray]:
    return {
        "raycast": np.ones(28, dtype=np.float32),
        "ego_state": np.zeros(5, dtype=np.float32),
        "goal_relative": np.zeros(3, dtype=np.float32),
        "lane_sense": np.zeros(5, dtype=np.float32),
    }


def test_dummy_agent_satisfies_policy_agent_protocol() -> None:
    a = _DummyAgent(np.zeros(3, dtype=np.float32))
    assert isinstance(a, PolicyAgent)


def test_scenario_skill_forwards_reset_and_act() -> None:
    agent = _DummyAgent(np.array([0.1, 0.5, 0.0], dtype=np.float32))
    skill = ScenarioSkill("lane_follow", agent)
    skill.reset()
    out = skill.act(_obs())
    assert agent.reset_calls == 1
    assert agent.act_calls == 1
    np.testing.assert_array_equal(out, agent.fixed_action)


def test_skill_default_predicates_allow_activation_and_never_complete() -> None:
    skill = ScenarioSkill("x", _DummyAgent(np.zeros(3, dtype=np.float32)))
    ctx = SkillContext()
    assert skill.can_activate(_obs(), ctx) is True
    assert skill.is_complete(_obs(), ctx) is False


def test_library_register_and_get() -> None:
    lib = SkillLibrary()
    s1 = ScenarioSkill("a", _DummyAgent(np.zeros(3, dtype=np.float32)))
    s2 = ScenarioSkill("b", _DummyAgent(np.ones(3, dtype=np.float32)))
    lib.register(s1)
    lib.register(s2)
    assert lib.names() == ["a", "b"]
    assert lib.get("a") is s1
    assert lib.get("b") is s2
    assert "a" in lib
    assert len(lib) == 2


def test_library_rejects_duplicate_name() -> None:
    lib = SkillLibrary([
        ScenarioSkill("a", _DummyAgent(np.zeros(3, dtype=np.float32)))
    ])
    with pytest.raises(ValueError):
        lib.register(
            ScenarioSkill("a", _DummyAgent(np.zeros(3, dtype=np.float32)))
        )


def test_library_get_unknown_raises() -> None:
    lib = SkillLibrary()
    with pytest.raises(KeyError):
        lib.get("missing")


def test_library_reset_all_resets_every_skill() -> None:
    a, b = (
        _DummyAgent(np.zeros(3, dtype=np.float32)),
        _DummyAgent(np.zeros(3, dtype=np.float32)),
    )
    lib = SkillLibrary([
        ScenarioSkill("a", a),
        ScenarioSkill("b", b),
    ])
    lib.reset_all()
    assert a.reset_calls == 1
    assert b.reset_calls == 1
