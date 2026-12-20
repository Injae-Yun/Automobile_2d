"""Re-evaluate the 8 4-key PPO checkpoints under runs/04_phase5_ppo_curved_4key/
to repopulate batch_summary_curved_v2_baseline.yaml after the
train_all_scenarios.py overwrote it with a single narrow_road entry.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario

CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
SUMMARY = CKPT_ROOT / "batch_summary_curved_v2_baseline.yaml"


def eval_one(scenario_name: str, episodes: int = 5, seed: int = 42) -> dict:
    ckpt = CKPT_ROOT / f"{scenario_name}_curved_v2_baseline" / "best_model.zip"
    model = PPO.load(ckpt, device="cpu")
    env = DrivingEnv(make_scenario(scenario_name))
    rewards: list[float] = []
    t0 = time.time()
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_r = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_r += float(r)
        rewards.append(ep_r)
    env.close()
    return {
        "scenario": scenario_name,
        "checkpoint": str(ckpt),
        "train_seconds": 0,  # unknown post-hoc
        "eval_seconds": round(time.time() - t0, 1),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "rewards": rewards,
    }


def main() -> None:
    rows = []
    for name in SCENARIOS:
        ckpt = CKPT_ROOT / f"{name}_curved_v2_baseline" / "best_model.zip"
        if not ckpt.exists():
            print(f"  skip {name}: no checkpoint")
            continue
        print(f"  eval {name}")
        rows.append(eval_one(name))
        print(
            f"    mean_reward={rows[-1]['mean_reward']:.2f} "
            f"+/- {rows[-1]['std_reward']:.2f}"
        )

    SUMMARY.write_text(
        yaml.safe_dump(
            {"results": rows, "failures": []},
            default_flow_style=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {SUMMARY}")


if __name__ == "__main__":
    main()
