"""Skill abstraction for Phase 6 (Skill Library + Selector).

A *Skill* is a self-contained driving behavior (e.g. lane-keep, overtake) that
exposes the same ``reset / act`` contract as a single agent. Several skills
live side by side in a :class:`~src.agent.skills.library.SkillLibrary`; a
:class:`~src.agent.skills.selector.SkillSelector` decides which one is in
charge at each step.

Two protocols are intentional:

- :class:`PolicyAgent` — duck-typed wrapper around any concrete policy
  (Dreamer's actor, SB3's PPO, even a hand-coded controller). Already
  satisfied by ``DreamerPolicyAgent`` and the upcoming ``PPOPolicyAgent``.
- :class:`Skill` — composes a ``PolicyAgent`` with skill metadata
  (name, optional activation / completion predicates).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class PolicyAgent(Protocol):
    """Anything that owns its own internal state and produces actions."""

    def reset(self) -> None: ...

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray: ...


@dataclass
class SkillContext:
    """Per-episode state visible to ``can_activate`` / ``is_complete``.

    The selector fills this in; skills inspect it to decide whether they want
    the floor. ``last_action`` is what the *previous* skill (or default) just
    issued, so a hand-off skill can smooth out the transition.
    """

    step: int = 0
    elapsed_steps_in_skill: int = 0
    last_action: np.ndarray | None = None
    metadata: dict[str, float] = field(default_factory=dict)


class Skill(ABC):
    """Abstract base for a single driving behavior."""

    name: str

    @abstractmethod
    def reset(self) -> None:
        """Wipe any internal state at the start of an episode (or hand-off)."""

    @abstractmethod
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Produce a 3-d action ``[steer, throttle, brake]`` for the env."""

    def can_activate(
        self, obs: dict[str, np.ndarray], ctx: SkillContext
    ) -> bool:
        """Return True if this skill is willing to take over now. Default: yes,
        always available — selectors usually filter by name first."""
        return True

    def is_complete(
        self, obs: dict[str, np.ndarray], ctx: SkillContext
    ) -> bool:
        """Return True if the skill considers its job done and the selector
        should switch. Default: never (skill runs until pre-empted)."""
        return False


class ScenarioSkill(Skill):
    """Concrete skill that delegates to a trained ``PolicyAgent``.

    Used to wrap an existing Dreamer or PPO checkpoint as a skill module
    without changes to the underlying training code.
    """

    def __init__(self, name: str, agent: PolicyAgent) -> None:
        self.name = name
        self.agent = agent

    def reset(self) -> None:
        self.agent.reset()

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.agent.act(obs)
