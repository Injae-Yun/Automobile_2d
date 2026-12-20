"""Gym wrapper that overlays the SkillRunner's active skill name onto
each rendered frame. Designed to compose with ``gym.wrappers.RecordVideo``.

Usage:
    env = DrivingEnv(...)
    env = SkillLabelWrapper(env)
    env = gym.wrappers.RecordVideo(env, ...)
    # main loop:
    action, skill = runner.act(obs)
    env.set_active_skill(skill)        # before step → next render() picks it up
    obs, r, ... = env.step(action)
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

# Color per skill — keeps the overlay glanceable across hand-offs.
SKILL_COLORS: dict[str, tuple[int, int, int]] = {
    "lane_follow":        (120, 200, 255),
    "cruise_control":     (120, 255, 160),
    "lane_change":        (255, 200, 100),
    "static_avoidance":   (255, 140, 200),
    "overtaking":         (180, 140, 255),
    "cut_in":             (255, 100, 100),
    "sudden_brake_ahead": (255, 50, 50),
}
DEFAULT_COLOR = (220, 220, 220)


class SkillLabelWrapper(gym.Wrapper[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray]):
    """Overlay current skill name + handoff event on rgb_array frames."""

    def __init__(self, env: gym.Env[dict[str, np.ndarray], np.ndarray]) -> None:
        super().__init__(env)
        self._active_skill: str | None = None
        self._previous_skill: str | None = None
        self._steps_since_handoff: int = 0
        self._handoff_flash_steps: int = 6

    def set_active_skill(self, name: str) -> None:
        if name != self._active_skill:
            self._previous_skill = self._active_skill
            self._steps_since_handoff = 0
        else:
            self._steps_since_handoff += 1
        self._active_skill = name

    def reset(self, **kwargs: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self._active_skill = None
        self._previous_skill = None
        self._steps_since_handoff = 0
        return self.env.reset(**kwargs)

    def render(self) -> Any:
        frame = self.env.render()
        if frame is None or self._active_skill is None:
            return frame
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return frame
        return self._overlay(frame)

    def _overlay(self, frame: np.ndarray) -> np.ndarray:
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        color = SKILL_COLORS.get(self._active_skill or "", DEFAULT_COLOR)

        # Top-left: bold skill name on a contrasting backdrop.
        label = f"SKILL: {self._active_skill}"
        pad = 6
        text_xy = (10, 10)
        bbox = draw.textbbox(text_xy, label)
        draw.rectangle(
            (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
            fill=(0, 0, 0, 180),
        )
        draw.text(text_xy, label, fill=color)

        # Below: last hand-off as a small breadcrumb (fades after N steps).
        if (
            self._previous_skill is not None
            and self._steps_since_handoff < self._handoff_flash_steps
        ):
            sub = f"<- {self._previous_skill}"
            sub_xy = (10, bbox[3] + pad + 4)
            sub_bbox = draw.textbbox(sub_xy, sub)
            draw.rectangle(
                (sub_bbox[0] - pad, sub_bbox[1] - 2, sub_bbox[2] + pad, sub_bbox[3] + 2),
                fill=(0, 0, 0, 160),
            )
            draw.text(sub_xy, sub, fill=(255, 255, 100))

        return np.asarray(img)
