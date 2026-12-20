"""Mission-level runner: drive an env using a SkillLibrary + Selector.

Calls :meth:`SkillSelector.select` every step (cheap), tracks the current
skill, calls ``reset`` on the selected skill on a hand-off, then forwards
``act`` to the env. Independent of the env class — anything matching the
gymnasium ``reset/step`` signature with a Dict observation works.
"""
from __future__ import annotations

import numpy as np

from src.agent.skills.base import Skill, SkillContext
from src.agent.skills.library import SkillLibrary
from src.agent.skills.selector import SkillSelector


class SkillRunner:
    """Glue between an env, a ``SkillLibrary``, and a ``SkillSelector``."""

    def __init__(
        self, library: SkillLibrary, selector: SkillSelector
    ) -> None:
        self.library = library
        self.selector = selector
        self._active: Skill | None = None
        self._ctx = SkillContext()

    @property
    def active_skill_name(self) -> str | None:
        return self._active.name if self._active is not None else None

    def reset(self) -> None:
        self._ctx = SkillContext()
        self._active = None
        self.library.reset_all()
        self.selector.reset()

    def act(self, obs: dict[str, np.ndarray]) -> tuple[np.ndarray, str]:
        """Returns ``(action, active_skill_name)``. The selected skill is
        reset on every hand-off so e.g. Dreamer's RSSM state restarts."""
        choice = self.selector.select(obs, self._ctx, self.library)
        if self._active is None or self._active.name != choice:
            self._active = self.library.get(choice)
            self._active.reset()
            self._ctx.elapsed_steps_in_skill = 0

        action = self._active.act(obs)
        self._ctx.last_action = action
        self._ctx.step += 1
        self._ctx.elapsed_steps_in_skill += 1
        return action, self._active.name
