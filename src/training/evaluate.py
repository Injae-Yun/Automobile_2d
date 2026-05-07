"""Evaluation + video recording for trained PPO checkpoints."""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from src.env.gym_env import make_highway_env
from src.env.types import HighwayEnvConfig


def evaluate_and_record(
    checkpoint: Path,
    env_cfg: HighwayEnvConfig,
    video_dir: Path,
    episodes: int = 5,
    seed: int = 42,
) -> dict[str, float | list[float]]:
    """Run deterministic eval rollouts, save MP4 per episode under ``video_dir``."""
    video_dir.mkdir(parents=True, exist_ok=True)

    env = make_highway_env(env_cfg, seed=seed, render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(video_dir),
        episode_trigger=lambda _: True,
        name_prefix="eval",
    )
    model = PPO.load(checkpoint)

    rewards: list[float] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
        rewards.append(ep_reward)

    env.close()  # type: ignore[no-untyped-call]

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "rewards": rewards,
    }
