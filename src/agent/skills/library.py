"""Registry of named skills. Phase 6.A keeps it dead simple — a dict + helpers."""
from __future__ import annotations

from collections.abc import Iterable

from src.agent.skills.base import Skill


class SkillLibrary:
    """Insertion-ordered registry of :class:`Skill` instances keyed by name.

    The selector consults the library to dispatch; downstream code never
    instantiates a skill directly so checkpoint-loading details (Dreamer vs
    PPO vs rules) stay encapsulated.
    """

    def __init__(self, skills: Iterable[Skill] = ()) -> None:
        self._skills: dict[str, Skill] = {}
        for s in skills:
            self.register(s)

    def register(self, skill: Skill) -> None:
        if skill.name in self._skills:
            raise ValueError(f"skill {skill.name!r} already registered")
        self._skills[skill.name] = skill

    def get(self, name: str) -> Skill:
        if name not in self._skills:
            raise KeyError(
                f"unknown skill {name!r}; registered = {list(self._skills)}"
            )
        return self._skills[name]

    def names(self) -> list[str]:
        return list(self._skills)

    def reset_all(self) -> None:
        for s in self._skills.values():
            s.reset()

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._skills

    def __len__(self) -> int:
        return len(self._skills)
