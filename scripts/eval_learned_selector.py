"""Phase 6.B-3 — evaluate a learned selector across the 7 scenarios and
compare against the rule-based selector + standalone single-policy baseline.

Output:
    - console table (learned vs rule vs standalone, mean reward + dispatch %)
    - runs/04_phase5_ppo_curved_4key/learned_selector_v1/eval_compare.yaml
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from src.agent.skills import (
    LearnedSelector,
    PPOPolicyAgent,
    RuleBasedSelector,
    ScenarioSkill,
    SkillLibrary,
    SkillRunner,
    SkillSelector,
)
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario

SKILL_NAMES = list(SCENARIOS.keys())
CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
LEARNED_DIR = CKPT_ROOT / "learned_selector_v1"
STANDALONE_SUMMARY = CKPT_ROOT / "batch_summary_curved_v2_baseline.yaml"
RULE_EVAL = CKPT_ROOT / "skill_runner_eval.yaml"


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
    skill_counts: Counter[str] = Counter()
    step_totals: list[int] = []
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
            n: round(100 * c / total_steps, 1)
            for n, c in skill_counts.most_common()
        },
    }


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=LEARNED_DIR / "best_model.zip",
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading library from {CKPT_ROOT} ...")
    library = build_library()

    print(f"Loading learned selector from {args.checkpoint}")
    learned = LearnedSelector.from_checkpoint(
        args.checkpoint, skill_names=library.names(), deterministic=True
    )
    rule = RuleBasedSelector()

    standalone = {
        r["scenario"]: r["mean_reward"]
        for r in load_yaml(STANDALONE_SUMMARY)["results"]
    }
    rule_results = {
        r["scenario"]: r["runner_mean_reward"]
        for r in load_yaml(RULE_EVAL)["results"]
    }

    rows: list[dict[str, object]] = []
    print(
        f"\n{'scenario':<20} {'learned':>9} {'rule':>9} {'standalone':>11} "
        f"{'L vs R':>8} {'L vs S':>8}  skills"
    )
    print("-" * 110)
    for scenario in SKILL_NAMES:
        runner_l = SkillRunner(library, learned)
        stats_l = eval_runner(runner_l, scenario, args.episodes, args.seed)
        l_mean = float(stats_l["mean_reward"])
        std_mean = standalone[scenario]
        rule_mean = rule_results[scenario]
        d_l_r = l_mean - rule_mean
        d_l_s = l_mean - std_mean
        dispatch = ", ".join(
            f"{k}:{v}%" for k, v in stats_l["skill_dispatch_pct"].items()
        )
        print(
            f"{scenario:<20} {l_mean:>9.2f} {rule_mean:>9.2f} {std_mean:>11.2f} "
            f"{d_l_r:>+8.2f} {d_l_s:>+8.2f}  {dispatch}"
        )
        rows.append(
            {
                "scenario": scenario,
                "learned_mean_reward": l_mean,
                "learned_std_reward": float(stats_l["std_reward"]),
                "learned_rewards": stats_l["rewards"],
                "learned_mean_steps": stats_l["mean_steps"],
                "skill_dispatch_pct": stats_l["skill_dispatch_pct"],
                "rule_mean_reward": rule_mean,
                "standalone_mean_reward": std_mean,
                "delta_vs_rule": d_l_r,
                "delta_vs_standalone": d_l_s,
            }
        )

    out_path = LEARNED_DIR / "eval_compare.yaml"
    out_path.write_text(
        yaml.safe_dump(
            {
                "checkpoint": str(args.checkpoint),
                "episodes": args.episodes,
                "seed": args.seed,
                "results": rows,
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
