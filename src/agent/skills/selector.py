"""Phase 6.A — rule-based skill selection.

Real selection is the Phase 6.B (learning-based) work. For now we ship a
deterministic ``RuleBasedSelector`` that consults the four-key obs to pick
one of the registered skills. The rules are intentionally simple and
auditable; each branch corresponds to a concrete project scenario.

Heuristic logic (in priority order, top wins):

1. **Front object very close** in the same lane → ``sudden_brake_ahead``.
2. **Adjacent-lane vehicle accelerating into ego's lane** (cut_in pattern):
   front-corner raycast tightens fast → ``cut_in``.
3. **Lane blocked ahead by static obstacle** (front_long min < threshold +
   ego speed slow) → ``static_avoidance``.
4. **Need to reach a goal in a different lane**: goal lateral offset
   substantial → ``lane_change``.
5. **Slower car directly ahead, side lanes free** → ``overtaking``.
6. **Otherwise default**: ``cruise_control`` or ``lane_follow`` depending on
   speed-vs-target gap.

The selector intentionally does *not* know each skill's internal state —
it only sees obs, action history, and step count. This keeps the rule layer
honest about what high-level signals would also be available to a learned
selector in Phase 6.B.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.agent.skills.base import SkillContext
from src.agent.skills.library import SkillLibrary

# Raycast layout under default_adas_suite (28 beams):
#   front_long       : indices [0..8)   — 8 beams over a 30° front arc, 150 m max
#   front_left_corner: indices [8..14)  — 6 beams over a 90° L-corner, 60 m max
#   front_right_corner: indices [14..20) — 6 beams over a 90° R-corner, 60 m max
#   rear_center      : indices [20..28) — 8 beams over a 150° rear arc, 50 m max
FRONT_LONG = slice(0, 8)
FRONT_LEFT = slice(8, 14)
FRONT_RIGHT = slice(14, 20)
REAR = slice(20, 28)


class SkillSelector(ABC):
    """Choose which skill in ``library`` should issue the next action."""

    @abstractmethod
    def select(
        self,
        obs: dict[str, np.ndarray],
        ctx: SkillContext,
        library: SkillLibrary,
    ) -> str:
        """Return the name of the chosen skill (must be registered)."""

    def reset(self) -> None:
        """Wipe selector-side state at episode start. Default: no-op (rule-based
        selectors are stateless). Stateful learned selectors override."""
        return None


class RuleBasedSelector(SkillSelector):
    """Hand-coded rule cascade. Uses ``front_long`` raycast min distance and
    ``lane_sense`` markers to dispatch to one of the seven trained skills."""

    def __init__(
        self,
        *,
        front_close_norm: float = 0.15,   # front_long min < 0.15 ⇒ ~22 m at 150 m range
        side_close_norm: float = 0.30,    # front-corner min < 0.30 ⇒ ~18 m at 60 m range
        slow_speed_norm: float = 0.30,    # ego_state[0] < 0.3 ⇒ <9 m/s on max=30
        goal_lateral_threshold: float = 0.20,  # |goal_relative[1]| > 0.2 ⇒ off lane
        cruise_speed_norm: float = 0.65,  # default cruise target
    ) -> None:
        self.front_close_norm = front_close_norm
        self.side_close_norm = side_close_norm
        self.slow_speed_norm = slow_speed_norm
        self.goal_lateral_threshold = goal_lateral_threshold
        self.cruise_speed_norm = cruise_speed_norm

    def select(
        self,
        obs: dict[str, np.ndarray],
        ctx: SkillContext,
        library: SkillLibrary,
    ) -> str:
        ray = obs["raycast"]
        ego = obs["ego_state"]
        goal = obs["goal_relative"]

        front_min = float(ray[FRONT_LONG].min())
        left_min = float(ray[FRONT_LEFT].min())
        right_min = float(ray[FRONT_RIGHT].min())
        v_norm = float(ego[0])
        goal_lateral = float(goal[1])

        # 1. Imminent obstacle directly ahead → emergency brake.
        if front_min < self.front_close_norm * 0.6 and "sudden_brake_ahead" in library:
            return "sudden_brake_ahead"

        # 2. Side encroachment (cut-in pattern) — corner raycast tight while
        # front not yet that close. Requires the cut_in skill to exist.
        if (
            min(left_min, right_min) < self.side_close_norm
            and front_min > self.front_close_norm
            and "cut_in" in library
        ):
            return "cut_in"

        # 3. Static obstacle blocking the lane (slow ego, very close front).
        if (
            front_min < self.front_close_norm
            and v_norm < self.slow_speed_norm
            and "static_avoidance" in library
        ):
            return "static_avoidance"

        # 4. Goal off to the side → lane change.
        if (
            abs(goal_lateral) > self.goal_lateral_threshold
            and "lane_change" in library
        ):
            return "lane_change"

        # 5. Slower car directly ahead, side lanes free → overtake.
        if (
            front_min < self.front_close_norm * 1.5
            and left_min > self.side_close_norm * 1.5
            and right_min > self.side_close_norm * 1.5
            and "overtaking" in library
        ):
            return "overtaking"

        # 6. Default — cruise (hold speed) when at target, else follow lane.
        if (
            v_norm > self.cruise_speed_norm
            and "cruise_control" in library
        ):
            return "cruise_control"
        if "lane_follow" in library:
            return "lane_follow"

        # Last resort: any registered skill.
        return library.names()[0]
