"""Adapter that lets a Stable-Baselines3 PPO checkpoint satisfy the
:class:`~src.agent.skills.base.PolicyAgent` protocol.

The Dreamer policy is already stateful (RSSM posterior over time), so it
needs ``reset`` between episodes. SB3 PPO ``predict`` is stateless w.r.t.
recurrent state when using ``MultiInputPolicy``, so this wrapper's ``reset``
is a no-op kept only for the protocol.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO


class PPOPolicyAgent:
    """Thin wrapper around an SB3 ``PPO`` model. Deterministic by default."""

    def __init__(self, model: PPO, *, deterministic: bool = True) -> None:
        self._model = model
        self.deterministic = deterministic

    @classmethod
    def from_checkpoint(
        cls, ckpt: Path, *, deterministic: bool = True, device: str = "cpu"
    ) -> PPOPolicyAgent:
        return cls(PPO.load(ckpt, device=device), deterministic=deterministic)

    def reset(self) -> None:
        # SB3 MultiInputPolicy here is feed-forward; nothing to reset.
        return None

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        action, _ = self._model.predict(obs, deterministic=self.deterministic)
        return np.asarray(action, dtype=np.float32)
