"""SkillRunner — selector + library + handoff bookkeeping."""
from __future__ import annotations

import numpy as np

from src.agent.skills import (
    ScenarioSkill,
    SkillContext,
    SkillLibrary,
    SkillRunner,
    SkillSelector,
)


class _CountingAgent:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.act_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.act_calls += 1
        return np.zeros(3, dtype=np.float32)


class _ManualSelector(SkillSelector):
    """Returns successive names from a list — handy for handoff tests."""

    def __init__(self, sequence: list[str]) -> None:
        self.sequence = sequence
        self.idx = 0

    def select(
        self,
        obs: dict[str, np.ndarray],
        ctx: SkillContext,
        library: SkillLibrary,
    ) -> str:
        name = self.sequence[min(self.idx, len(self.sequence) - 1)]
        self.idx += 1
        return name


def _obs() -> dict[str, np.ndarray]:
    return {
        "raycast": np.ones(28, dtype=np.float32),
        "ego_state": np.zeros(5, dtype=np.float32),
        "goal_relative": np.zeros(3, dtype=np.float32),
        "lane_sense": np.zeros(5, dtype=np.float32),
    }


def test_runner_resets_skill_only_on_handoff() -> None:
    agent_a = _CountingAgent()
    agent_b = _CountingAgent()
    lib = SkillLibrary([
        ScenarioSkill("a", agent_a),
        ScenarioSkill("b", agent_b),
    ])
    sel = _ManualSelector(["a", "a", "a", "b", "b"])
    runner = SkillRunner(lib, sel)

    for _ in range(5):
        runner.act(_obs())

    # a was active for 3 steps (1 reset + 3 acts), then b for 2 (1 reset + 2 acts).
    assert agent_a.reset_calls == 1
    assert agent_a.act_calls == 3
    assert agent_b.reset_calls == 1
    assert agent_b.act_calls == 2


def test_runner_returns_active_skill_name() -> None:
    lib = SkillLibrary([
        ScenarioSkill("a", _CountingAgent()),
        ScenarioSkill("b", _CountingAgent()),
    ])
    sel = _ManualSelector(["a", "b"])
    runner = SkillRunner(lib, sel)
    _, name1 = runner.act(_obs())
    _, name2 = runner.act(_obs())
    assert name1 == "a"
    assert name2 == "b"
    assert runner.active_skill_name == "b"


def test_runner_reset_clears_active_skill_state() -> None:
    agent = _CountingAgent()
    lib = SkillLibrary([ScenarioSkill("a", agent)])
    runner = SkillRunner(lib, _ManualSelector(["a"]))
    runner.act(_obs())
    runner.reset()
    assert runner.active_skill_name is None
    # After reset, calling act selects again and resets the skill once more.
    runner.act(_obs())
    # Skill itself was reset twice (once on first activation, once after runner.reset
    # via the next act; reset_all doesn't apply since we don't call it here)
    # Actually runner.reset() calls library.reset_all() which resets agent too.
    # So agent.reset_calls = 1 (first act) + 1 (library.reset_all) + 1 (second act) = 3.
    assert agent.reset_calls == 3
