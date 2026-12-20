"""Record SkillRunner rollouts as MP4 with active-skill overlay + per-step
skill log. Useful for inspecting *when* the rule selector dispatches.

Default: records 1 episode per scenario into
``runs/04_phase5_ppo_curved_4key/skill_runner_videos/<scenario>/``

Each run also writes ``skill_trace.csv`` with one row per step:
    step, skill, action_steer, action_throttle, action_brake, reward
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym

from src.agent.skills import (
    LearnedSelector,
    PPOPolicyAgent,
    RuleBasedSelector,
    ScenarioSkill,
    SkillLabelWrapper,
    SkillLibrary,
    SkillRunner,
    SkillSelector,
)
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario

SKILL_NAMES = list(SCENARIOS.keys())
CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
VIDEO_ROOT = CKPT_ROOT / "skill_runner_videos"


def build_library() -> SkillLibrary:
    lib = SkillLibrary()
    for name in SKILL_NAMES:
        ckpt = CKPT_ROOT / f"{name}_curved_v2_baseline" / "best_model.zip"
        agent = PPOPolicyAgent.from_checkpoint(ckpt, deterministic=True)
        lib.register(ScenarioSkill(name, agent))
    return lib


def record(
    scenario: str,
    runner: SkillRunner,
    episodes: int,
    base_seed: int,
    suffix: str = "",
) -> tuple[float, dict[str, int]]:
    sub = scenario + (f"_{suffix}" if suffix else "")
    out_dir = VIDEO_ROOT / sub
    out_dir.mkdir(parents=True, exist_ok=True)

    env_raw = DrivingEnv(make_scenario(scenario), render_mode="rgb_array")
    env = SkillLabelWrapper(env_raw)
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(out_dir),
        episode_trigger=lambda _: True,
        name_prefix=f"{sub}_skillrunner",
    )

    total_reward = 0.0
    skill_counts: dict[str, int] = {}
    for ep in range(episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        runner.reset()
        ep_reward = 0.0
        rows: list[dict[str, float | int | str]] = []
        terminated = truncated = False
        step = 0
        while not (terminated or truncated):
            action, skill = runner.act(obs)
            # SkillLabelWrapper sits underneath RecordVideo, so we need to walk
            # down through the wrapper chain to set the active skill.
            inner: gym.Env = env
            while isinstance(inner, gym.Wrapper) and not isinstance(
                inner, SkillLabelWrapper
            ):
                inner = inner.env
            if isinstance(inner, SkillLabelWrapper):
                inner.set_active_skill(skill)

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
            rows.append(
                {
                    "step": step,
                    "skill": skill,
                    "action_steer": float(action[0]),
                    "action_throttle": float(action[1]),
                    "action_brake": float(action[2]),
                    "reward": float(reward),
                }
            )
            step += 1

        trace_path = out_dir / f"{sub}_ep{ep}_trace.csv"
        with trace_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        total_reward += ep_reward
        print(
            f"  ep{ep}: steps={step} reward={ep_reward:.2f} -> "
            f"{trace_path.name}"
        )

    env.close()
    return total_reward / max(episodes, 1), skill_counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=SKILL_NAMES,
        choices=SKILL_NAMES,
        help="subset of scenarios to record (default: all 7)",
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--suffix",
        default="",
        help="appended to scenario dir name to keep multiple runs side-by-side",
    )
    parser.add_argument(
        "--selector-checkpoint",
        type=Path,
        default=None,
        help="path to a LearnedSelector .zip; if omitted, uses RuleBasedSelector",
    )
    args = parser.parse_args()

    library = build_library()
    selector: SkillSelector
    if args.selector_checkpoint is not None:
        print(f"Using LearnedSelector from {args.selector_checkpoint}")
        selector = LearnedSelector.from_checkpoint(
            args.selector_checkpoint, skill_names=library.names(), deterministic=True
        )
    else:
        print("Using RuleBasedSelector")
        selector = RuleBasedSelector()
    runner = SkillRunner(library, selector)

    print(f"Recording into {VIDEO_ROOT}/")
    for scenario in args.scenarios:
        print(f"\n[{scenario}]")
        avg_r, counts = record(
            scenario, runner, args.episodes, args.seed, suffix=args.suffix
        )
        dispatch = ", ".join(
            f"{n}={c}" for n, c in sorted(counts.items(), key=lambda kv: -kv[1])
        )
        print(f"  avg_reward={avg_r:.2f}  dispatch: {dispatch}")

    print(f"\nDone. Videos under {VIDEO_ROOT}/")


if __name__ == "__main__":
    main()
