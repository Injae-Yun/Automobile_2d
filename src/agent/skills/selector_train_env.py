"""Gym env that turns SkillRunner into an RL playground for a learned selector.

Action: ``Discrete(7)`` — index into the SkillLibrary, which forwards to one
of the 7 frozen single-scenario PPO policies.

Observation: a flat float32 vector consisting of
    [ obs_t-K+1, ..., obs_t,  prev_skill_one_hot ]

where each ``obs_τ`` is the 4-key DrivingEnv obs concatenated to a
``RAY_DIM + EGO_DIM + GOAL_DIM + LANE_DIM = 41`` vector. The selector
therefore has K time-steps of history, which is what lets it pick up
*rates of change* (the signal the rule selector misses on
``sudden_brake_ahead``).

Reward: ``r = env_reward - λ · I[skill_t ≠ skill_{t-1}]`` — the switching
penalty turns hand-off cost into a learned hysteresis instead of a
hand-tuned rule.

Per-episode reset randomly picks one of the 7 scenarios (round-robin or
uniform random — see ``scenario_strategy``). DrivingEnv's per-episode
curvature randomization gives the selector additional variability.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.agent.skills.library import SkillLibrary
from src.env.driving_env import EGO_STATE_DIM, GOAL_DIM, LANE_SENSE_DIM, DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario
from src.env.sensors import default_adas_suite

RAYCAST_DIM = 28
OBS_PER_STEP = RAYCAST_DIM + EGO_STATE_DIM + GOAL_DIM + LANE_SENSE_DIM  # 41

# Standalone PPO 4-key per-step reward means (from
# runs/04_phase5_ppo_curved_4key/batch_summary_curved_v2_baseline.yaml ÷
# mean episode length). Used to normalize the env reward so dynamic
# scenarios (cut_in, sudden_brake_ahead) get a per-step learning signal
# comparable to cruise_control / lane_follow during selector training —
# without this, cruise scenarios dominate by ~3× per-step reward and the
# selector mode-collapses to "always cruise_control".
SCENARIO_PER_STEP_REWARD = {
    "cruise_control":     2.34,
    "lane_follow":        2.13,
    "static_avoidance":   2.24,
    "lane_change":        1.98,
    "overtaking":         1.17,
    "sudden_brake_ahead": 2.04,
    "cut_in":             0.90,
    "narrow_road":        2.08,  # 597 reward / ~287 mean ep length
}


def _flatten_obs(obs: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [obs["raycast"], obs["ego_state"], obs["goal_relative"], obs["lane_sense"]],
        dtype=np.float32,
    )


class SelectorTrainEnv(gym.Env[np.ndarray, np.int64]):
    """gym.Env wrapping SkillLibrary + DrivingEnv for selector RL training."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        library: SkillLibrary,
        *,
        frame_stack: int = 10,
        switch_penalty: float = 0.5,
        scenario_strategy: str = "round_robin",
        scenarios: list[str] | None = None,
        render_mode: str | None = None,
        seed: int | None = None,
        normalize_reward: bool = False,
        include_road_boundary: bool = True,
    ) -> None:
        super().__init__()
        self.library = library
        self.frame_stack = frame_stack
        self.switch_penalty = switch_penalty
        self.scenario_strategy = scenario_strategy
        self.normalize_reward = normalize_reward
        self.include_road_boundary = include_road_boundary
        self.scenarios = scenarios or list(SCENARIOS.keys())
        self.skill_names = library.names()
        if not all(s in self.skill_names for s in self.scenarios):
            # selector can still pick a non-matching skill; we just need every
            # registered library skill to be addressable.
            pass
        self._n_skills = len(self.skill_names)
        self._rng = np.random.default_rng(seed)
        self._scenario_idx = 0
        self.render_mode = render_mode

        # Action: Discrete(7) — index into library.names()
        self.action_space = spaces.Discrete(self._n_skills)
        # Observation: K × 41 + n_skills (prev skill one-hot)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(frame_stack * OBS_PER_STEP + self._n_skills,),
            dtype=np.float32,
        )

        self._frame_buf: deque[np.ndarray] = deque(maxlen=frame_stack)
        self._prev_skill_idx: int = 0
        self._inner_env: DrivingEnv | None = None
        self._current_scenario: str | None = None

    # ---------- internal helpers ----------
    def _pick_scenario(self) -> str:
        if self.scenario_strategy == "round_robin":
            sc = self.scenarios[self._scenario_idx % len(self.scenarios)]
            self._scenario_idx += 1
            return sc
        # uniform random
        return str(self._rng.choice(self.scenarios))

    def _build_obs(self) -> np.ndarray:
        # Pad frame_buf with the oldest frame if we have fewer than K frames yet.
        frames = list(self._frame_buf)
        while len(frames) < self.frame_stack:
            frames.insert(0, frames[0])
        flat = np.concatenate(frames, dtype=np.float32)
        prev_one_hot = np.zeros(self._n_skills, dtype=np.float32)
        prev_one_hot[self._prev_skill_idx] = 1.0
        return np.concatenate([flat, prev_one_hot], dtype=np.float32)

    # ---------- gym API ----------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self._inner_env is not None:
            self._inner_env.close()

        self._current_scenario = self._pick_scenario()
        sc = make_scenario(self._current_scenario)
        if not self.include_road_boundary:
            base_suite = sc.sensor_suite or default_adas_suite()
            sc = sc.model_copy(
                update={
                    "sensor_suite": base_suite.model_copy(
                        update={"include_road_boundary": False}
                    )
                }
            )
        self._inner_env = DrivingEnv(sc, render_mode=self.render_mode)
        raw_obs, info = self._inner_env.reset(seed=seed)

        self.library.reset_all()
        self._frame_buf.clear()
        self._frame_buf.append(_flatten_obs(raw_obs))
        self._prev_skill_idx = 0
        info = dict(info)
        info["scenario"] = self._current_scenario
        return self._build_obs(), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._inner_env is not None, "call reset() first"
        skill_idx = int(action)
        skill_name = self.skill_names[skill_idx]
        skill = self.library.get(skill_name)
        if skill_idx != self._prev_skill_idx:
            skill.reset()  # hand-off — give the chosen policy a clean slate

        # Build raw obs (DrivingEnv expects the 4-key dict — that's the most
        # recent frame in our buffer, but the library expects the dict form,
        # so query the env directly).
        raw_obs_dict = self._inner_env._observation()  # type: ignore[attr-defined]
        env_action = skill.act(raw_obs_dict)
        next_raw, env_reward, terminated, truncated, info = self._inner_env.step(
            env_action
        )

        switched = skill_idx != self._prev_skill_idx
        scaled_env_reward = float(env_reward)
        if self.normalize_reward and self._current_scenario is not None:
            scale = SCENARIO_PER_STEP_REWARD.get(self._current_scenario, 1.0)
            scaled_env_reward = scaled_env_reward / scale
        reward = scaled_env_reward - (self.switch_penalty if switched else 0.0)

        self._frame_buf.append(_flatten_obs(next_raw))
        self._prev_skill_idx = skill_idx

        info = dict(info)
        info["skill"] = skill_name
        info["env_reward"] = float(env_reward)
        info["switched"] = switched
        info["scenario"] = self._current_scenario
        return self._build_obs(), reward, terminated, truncated, info

    def render(self) -> Any:
        if self._inner_env is None:
            return None
        return self._inner_env.render()

    def close(self) -> None:
        if self._inner_env is not None:
            self._inner_env.close()
            self._inner_env = None
