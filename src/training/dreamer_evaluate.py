"""Online Dreamer policy evaluation in DrivingEnv (Phase 5 iter 3).

Wraps a frozen ``WorldModel`` + a trained ``Actor`` into a stateful agent that
can step through ``DrivingEnv`` like any other gym policy. Each call to
``act`` runs one posterior RSSM step using the most recent action and the
current observation, then queries the actor's deterministic mode.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from src.agent.policy import Actor, ActorCriticConfig
from src.agent.world_model import RSSMConfig, WorldModel
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import make_scenario


class DreamerPolicyAgent:
    """Stateful one-batch agent. Maintains the posterior RSSM state across
    successive ``act`` calls within an episode; ``reset`` zeros it."""

    def __init__(
        self, wm: WorldModel, actor: Actor, device: torch.device
    ) -> None:
        self.wm = wm
        self.actor = actor
        self.device = device
        self.state: dict[str, Tensor] | None = None
        self.last_action: Tensor | None = None

    def reset(self) -> None:
        self.state = self.wm.rssm.initial_state(batch_size=1, device=self.device)
        self.last_action = torch.zeros(
            1, self.wm.cfg.action_dim, device=self.device
        )

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self.state is None or self.last_action is None:
            raise RuntimeError("call reset() before act()")
        obs_t = {
            "raycast": torch.from_numpy(obs["raycast"]).unsqueeze(0).to(self.device),
            "ego_state": torch.from_numpy(obs["ego_state"]).unsqueeze(0).to(self.device),
            "goal_relative": torch.from_numpy(obs["goal_relative"]).unsqueeze(0).to(self.device),
            "lane_sense": torch.from_numpy(obs["lane_sense"]).unsqueeze(0).to(self.device),
        }
        embed = self.wm.encoder(obs_t)
        new_h, _, _ = self.wm.rssm._step(self.state, self.last_action)
        post_in = torch.cat([new_h, embed], dim=-1)
        q_mean, _ = self.wm.rssm._split_dist(self.wm.rssm.post_net(post_in))
        # Deterministic posterior mode for evaluation.
        self.state = {"h": new_h, "z": q_mean}
        feat = torch.cat([new_h, q_mean], dim=-1)
        action = self.actor.deterministic(feat)
        self.last_action = action
        result: np.ndarray = action.cpu().numpy()[0].astype(np.float32)
        return result


def _load_wm(ckpt_path: Path, device: torch.device) -> WorldModel:
    data = torch.load(ckpt_path, weights_only=False, map_location=device)
    cfg = RSSMConfig(**data["rssm_config"])
    wm = WorldModel(cfg).to(device)
    wm.load_state_dict(data["model_state_dict"])
    wm.eval()
    return wm


def _load_actor(ckpt_path: Path, device: torch.device) -> Actor:
    data = torch.load(ckpt_path, weights_only=False, map_location=device)
    cfg = ActorCriticConfig(**data["actor_critic_config"])
    actor = Actor(cfg).to(device)
    actor.load_state_dict(data["actor_state_dict"])
    actor.eval()
    return actor


def evaluate_dreamer(
    wm_checkpoint: Path,
    actor_checkpoint: Path,
    scenario_name: str,
    video_dir: Path,
    episodes: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run ``episodes`` deterministic eval rollouts; save MP4 per episode."""
    video_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    wm = _load_wm(wm_checkpoint, dev)
    actor = _load_actor(actor_checkpoint, dev)

    scenario = make_scenario(scenario_name)
    base_env = DrivingEnv(scenario, render_mode="rgb_array")
    env: gym.Env[Any, Any] = gym.wrappers.RecordVideo(
        base_env,
        video_folder=str(video_dir),
        episode_trigger=lambda _: True,
        name_prefix="eval",
    )

    agent = DreamerPolicyAgent(wm, actor, dev)
    rewards: list[float] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        agent.reset()
        ep_reward = 0.0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.act(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_reward += float(r)
        rewards.append(ep_reward)

    env.close()
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "rewards": rewards,
    }
