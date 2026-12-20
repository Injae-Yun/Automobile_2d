"""Smoke test for Phase 6 SkillRunner — load 7 PPO 4-key checkpoints into a
SkillLibrary and roll out RuleBasedSelector on a given scenario, reporting
per-step skill choices and episode reward.

Example:
    python scripts/run_skill_runner.py --scenario overtaking --episodes 3
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.agent.skills import (
    PPOPolicyAgent,
    RuleBasedSelector,
    ScenarioSkill,
    SkillLibrary,
    SkillRunner,
)
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario

SKILL_NAMES = list(SCENARIOS.keys())
CHECKPOINT_ROOT = Path("runs/04_phase5_ppo_curved_4key")


def build_library(deterministic: bool = True) -> SkillLibrary:
    lib = SkillLibrary()
    for name in SKILL_NAMES:
        ckpt = CHECKPOINT_ROOT / f"{name}_curved_v2_baseline" / "best_model.zip"
        if not ckpt.exists():
            raise FileNotFoundError(f"missing checkpoint: {ckpt}")
        agent = PPOPolicyAgent.from_checkpoint(ckpt, deterministic=deterministic)
        lib.register(ScenarioSkill(name, agent))
    return lib


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="overtaking", choices=SKILL_NAMES)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    library = build_library()
    selector = RuleBasedSelector()
    runner = SkillRunner(library, selector)

    env = DrivingEnv(make_scenario(args.scenario))

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        runner.reset()
        ep_reward = 0.0
        skill_counts: Counter[str] = Counter()
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action, active = runner.act(obs)
            skill_counts[active] += 1
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            steps += 1

        dist = ", ".join(
            f"{n}={c}" for n, c in skill_counts.most_common()
        )
        print(
            f"ep {ep} | steps={steps} | reward={ep_reward:.2f} | "
            f"skills: {dist}"
        )

    env.close()


if __name__ == "__main__":
    main()
