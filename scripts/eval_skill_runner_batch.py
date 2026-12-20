"""Batch eval: SkillRunner vs single-policy baseline across 7 scenarios.

Loads the 4-key (lane_sense) PPO checkpoints from
``runs/04_phase5_ppo_curved_4key/<scenario>_curved_v2_baseline/best_model.zip``
into a SkillLibrary, evaluates RuleBasedSelector + SkillRunner on each
scenario for N episodes, and contrasts against the standalone policy
results recorded in ``batch_summary_curved_v2_baseline.yaml``.

Output:
    1. Console table — runner vs standalone mean reward, delta, skill dispatch
    2. ``runs/04_phase5_ppo_curved_4key/skill_runner_eval.yaml``
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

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
CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
STANDALONE_SUMMARY = CKPT_ROOT / "batch_summary_curved_v2_baseline.yaml"
OUT_PATH = CKPT_ROOT / "skill_runner_eval.yaml"


def build_library() -> SkillLibrary:
    lib = SkillLibrary()
    for name in SKILL_NAMES:
        ckpt = CKPT_ROOT / f"{name}_curved_v2_baseline" / "best_model.zip"
        agent = PPOPolicyAgent.from_checkpoint(ckpt, deterministic=True)
        lib.register(ScenarioSkill(name, agent))
    return lib


def eval_runner(
    runner: SkillRunner, scenario: str, episodes: int, base_seed: int
) -> dict[str, object]:
    env = DrivingEnv(make_scenario(scenario))
    rewards: list[float] = []
    step_totals: list[int] = []
    skill_counts: Counter[str] = Counter()
    for ep in range(episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        runner.reset()
        ep_reward = 0.0
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action, active = runner.act(obs)
            skill_counts[active] += 1
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            steps += 1
        rewards.append(ep_reward)
        step_totals.append(steps)
    env.close()

    total_steps = sum(step_totals)
    return {
        "rewards": rewards,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(step_totals)),
        "skill_dispatch_pct": {
            n: round(100 * c / total_steps, 1) for n, c in skill_counts.most_common()
        },
    }


def load_standalone_means() -> dict[str, dict[str, float]]:
    data = yaml.safe_load(STANDALONE_SUMMARY.read_text(encoding="utf-8"))
    return {
        r["scenario"]: {
            "mean_reward": float(r["mean_reward"]),
            "std_reward": float(r["std_reward"]),
        }
        for r in data["results"]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Building library from {CKPT_ROOT} ...")
    library = build_library()
    selector = RuleBasedSelector()
    runner = SkillRunner(library, selector)

    standalone = load_standalone_means()

    rows: list[dict[str, object]] = []
    print(
        f"\n{'scenario':<20} {'runner':>10} {'standalone':>11} "
        f"{'delta':>8} {'pct':>6}  skills"
    )
    print("-" * 100)
    for scenario in SKILL_NAMES:
        stats = eval_runner(runner, scenario, args.episodes, args.seed)
        std_mean = standalone[scenario]["mean_reward"]
        rmean = float(stats["mean_reward"])
        delta = rmean - std_mean
        pct = 100 * delta / std_mean if std_mean else 0.0
        dispatch = ", ".join(
            f"{k}:{v}%" for k, v in stats["skill_dispatch_pct"].items()
        )
        print(
            f"{scenario:<20} {rmean:>10.2f} {std_mean:>11.2f} "
            f"{delta:>+8.2f} {pct:>+5.1f}%  {dispatch}"
        )
        rows.append(
            {
                "scenario": scenario,
                "runner_mean_reward": rmean,
                "runner_std_reward": float(stats["std_reward"]),
                "runner_rewards": stats["rewards"],
                "runner_mean_steps": stats["mean_steps"],
                "skill_dispatch_pct": stats["skill_dispatch_pct"],
                "standalone_mean_reward": std_mean,
                "standalone_std_reward": standalone[scenario]["std_reward"],
                "delta": delta,
                "pct_delta": round(pct, 2),
            }
        )

    OUT_PATH.write_text(
        yaml.safe_dump(
            {"episodes": args.episodes, "seed": args.seed, "results": rows},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
