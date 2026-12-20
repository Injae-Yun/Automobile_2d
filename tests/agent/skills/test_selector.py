"""RuleBasedSelector dispatch tests."""
from __future__ import annotations

import numpy as np

from src.agent.skills import (
    RuleBasedSelector,
    ScenarioSkill,
    SkillContext,
    SkillLibrary,
)


class _Stub:
    def reset(self) -> None: ...
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.zeros(3, dtype=np.float32)


def _full_library() -> SkillLibrary:
    return SkillLibrary([
        ScenarioSkill(name, _Stub())
        for name in (
            "cruise_control",
            "lane_follow",
            "lane_change",
            "static_avoidance",
            "overtaking",
            "cut_in",
            "sudden_brake_ahead",
        )
    ])


def _free_obs(v_norm: float = 0.5) -> dict[str, np.ndarray]:
    return {
        "raycast": np.ones(28, dtype=np.float32),
        "ego_state": np.array([v_norm, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "goal_relative": np.zeros(3, dtype=np.float32),
        "lane_sense": np.array([0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float32),
    }


def test_default_selects_lane_follow_when_clear_road_and_below_cruise() -> None:
    sel = RuleBasedSelector()
    lib = _full_library()
    name = sel.select(_free_obs(v_norm=0.5), SkillContext(), lib)
    assert name == "lane_follow"


def test_high_speed_clear_road_selects_cruise_control() -> None:
    sel = RuleBasedSelector(cruise_speed_norm=0.65)
    lib = _full_library()
    name = sel.select(_free_obs(v_norm=0.8), SkillContext(), lib)
    assert name == "cruise_control"


def test_imminent_front_obstacle_triggers_sudden_brake() -> None:
    sel = RuleBasedSelector(front_close_norm=0.15)
    lib = _full_library()
    obs = _free_obs(v_norm=0.5)
    obs["raycast"][:8] = 0.05  # ~7.5 m ahead
    name = sel.select(obs, SkillContext(), lib)
    assert name == "sudden_brake_ahead"


def test_side_encroachment_triggers_cut_in() -> None:
    sel = RuleBasedSelector(front_close_norm=0.15, side_close_norm=0.30)
    lib = _full_library()
    obs = _free_obs(v_norm=0.5)
    obs["raycast"][8:14] = 0.20  # close on left corner
    obs["raycast"][:8] = 0.95   # front still clear-ish
    name = sel.select(obs, SkillContext(), lib)
    assert name == "cut_in"


def test_lateral_goal_triggers_lane_change() -> None:
    sel = RuleBasedSelector(goal_lateral_threshold=0.20)
    lib = _full_library()
    obs = _free_obs(v_norm=0.5)
    obs["goal_relative"][1] = 0.5  # goal off to the side
    name = sel.select(obs, SkillContext(), lib)
    assert name == "lane_change"


def test_slow_front_with_clear_sides_triggers_overtaking() -> None:
    sel = RuleBasedSelector()
    lib = _full_library()
    obs = _free_obs(v_norm=0.5)
    obs["raycast"][:8] = 0.18    # close-ish front, but above front_close_norm*0.6
    obs["raycast"][8:14] = 0.95  # left clear
    obs["raycast"][14:20] = 0.95 # right clear
    name = sel.select(obs, SkillContext(), lib)
    # could be lane_change if goal_lateral triggers; here goal is centered.
    # Front is 0.18 < 0.225 (= 0.15*1.5) AND sides clear → overtaking.
    assert name == "overtaking"


def test_static_avoidance_when_front_close_and_slow() -> None:
    sel = RuleBasedSelector(front_close_norm=0.15, slow_speed_norm=0.30)
    lib = _full_library()
    obs = _free_obs(v_norm=0.20)  # slow
    # 0.10 is below front_close_norm but not below front_close_norm*0.6 (=0.09)
    # so sudden_brake doesn't trigger.
    obs["raycast"][:8] = 0.10
    obs["raycast"][8:14] = 0.20  # blocked sides → not cut_in
    obs["raycast"][14:20] = 0.20
    name = sel.select(obs, SkillContext(), lib)
    assert name == "static_avoidance"


def test_falls_back_to_first_skill_when_only_one_registered() -> None:
    sel = RuleBasedSelector()
    lib = SkillLibrary([ScenarioSkill("only", _Stub())])
    name = sel.select(_free_obs(), SkillContext(), lib)
    assert name == "only"
