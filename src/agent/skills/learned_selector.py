"""Learned skill selector — wraps an SB3 PPO checkpoint trained on
``SelectorTrainEnv``. Per-episode state (frame buffer + prev_skill_idx)
lives inside the selector, mirroring how ``SelectorTrainEnv`` builds its
observation, so a single ``select()`` call per step is enough.

Use:
    selector = LearnedSelector.from_checkpoint(
        Path("runs/04_phase5_ppo_curved_4key/learned_selector_v1/best_model.zip"),
        skill_names=library.names(),
    )
    runner = SkillRunner(library, selector)
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from src.agent.skills.base import SkillContext
from src.agent.skills.library import SkillLibrary
from src.agent.skills.selector import SkillSelector
from src.agent.skills.selector_train_env import OBS_PER_STEP, _flatten_obs


class LearnedSelector(SkillSelector):
    """SB3 PPO model emitting Discrete(7) skill choices from a frame-stack obs."""

    def __init__(
        self,
        model: PPO,
        skill_names: list[str],
        *,
        frame_stack: int = 10,
        deterministic: bool = True,
    ) -> None:
        self._model = model
        self.skill_names = list(skill_names)
        self.frame_stack = frame_stack
        self.deterministic = deterministic
        self._frame_buf: deque[np.ndarray] = deque(maxlen=frame_stack)
        self._prev_skill_idx: int = 0

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: Path,
        skill_names: list[str],
        *,
        frame_stack: int = 10,
        deterministic: bool = True,
        device: str = "cpu",
    ) -> LearnedSelector:
        return cls(
            PPO.load(ckpt, device=device),
            skill_names,
            frame_stack=frame_stack,
            deterministic=deterministic,
        )

    def reset(self) -> None:
        self._frame_buf.clear()
        self._prev_skill_idx = 0

    def _build_input(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        flat = _flatten_obs(obs)
        self._frame_buf.append(flat)
        frames = list(self._frame_buf)
        while len(frames) < self.frame_stack:
            frames.insert(0, frames[0])
        n_skills = len(self.skill_names)
        prev_one_hot = np.zeros(n_skills, dtype=np.float32)
        prev_one_hot[self._prev_skill_idx] = 1.0
        return np.concatenate(
            [np.concatenate(frames, dtype=np.float32), prev_one_hot],
            dtype=np.float32,
        )

    def select(
        self,
        obs: dict[str, np.ndarray],
        ctx: SkillContext,
        library: SkillLibrary,
    ) -> str:
        x = self._build_input(obs)
        action, _ = self._model.predict(x, deterministic=self.deterministic)
        idx = int(np.asarray(action).item())
        self._prev_skill_idx = idx
        return self.skill_names[idx]
