"""Phase 6.B-5 — collect (frame_stack_obs, target_skill_idx) pairs by rolling
out the RuleBasedSelector across all 7 scenarios. Output is a single
``selector_supervised_data.npz`` consumed by the supervised pre-training script.

Why bother: the v1/v2 RL training mode-collapses to a single skill because no
gradient signal pushes for diverse dispatch. The rule selector — although
imperfect on sudden_brake_ahead — produces a *diverse* dispatch that becomes
a much better RL initialization than random.
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from src.agent.skills import (
    PPOPolicyAgent,
    RuleBasedSelector,
    ScenarioSkill,
    SkillContext,
    SkillLibrary,
)
from src.agent.skills.selector_train_env import OBS_PER_STEP, _flatten_obs
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario

CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
OUT_PATH = CKPT_ROOT / "selector_supervised_data.npz"


def build_library() -> SkillLibrary:
    lib = SkillLibrary()
    for name in SCENARIOS:
        ckpt = CKPT_ROOT / f"{name}_curved_v2_baseline" / "best_model.zip"
        agent = PPOPolicyAgent.from_checkpoint(ckpt, deterministic=True)
        lib.register(ScenarioSkill(name, agent))
    return lib


def rollout(
    library: SkillLibrary,
    scenario: str,
    episodes: int,
    base_seed: int,
    frame_stack: int,
) -> tuple[list[np.ndarray], list[int]]:
    selector = RuleBasedSelector()
    skill_names = library.names()
    n_skills = len(skill_names)
    obs_records: list[np.ndarray] = []
    action_records: list[int] = []

    for ep in range(episodes):
        env = DrivingEnv(make_scenario(scenario))
        obs, _ = env.reset(seed=base_seed + ep)
        library.reset_all()
        ctx = SkillContext()
        prev_skill_idx = 0
        frame_buf: deque[np.ndarray] = deque(maxlen=frame_stack)
        frame_buf.append(_flatten_obs(obs))
        terminated = truncated = False

        while not (terminated or truncated):
            # Build the same flat obs the SelectorTrainEnv would have shown.
            frames = list(frame_buf)
            while len(frames) < frame_stack:
                frames.insert(0, frames[0])
            prev_one_hot = np.zeros(n_skills, dtype=np.float32)
            prev_one_hot[prev_skill_idx] = 1.0
            x = np.concatenate(
                [np.concatenate(frames, dtype=np.float32), prev_one_hot],
                dtype=np.float32,
            )

            chosen = selector.select(obs, ctx, library)
            chosen_idx = skill_names.index(chosen)
            obs_records.append(x)
            action_records.append(chosen_idx)

            # Apply the action through the chosen skill so the rollout matches
            # what the rule selector actually does at runtime (avoids label /
            # state distribution mismatch).
            skill = library.get(chosen)
            if chosen_idx != prev_skill_idx:
                skill.reset()
            env_action = skill.act(obs)
            obs, _, terminated, truncated, _ = env.step(env_action)

            frame_buf.append(_flatten_obs(obs))
            ctx.last_action = env_action
            ctx.step += 1
            ctx.elapsed_steps_in_skill = (
                ctx.elapsed_steps_in_skill + 1 if chosen_idx == prev_skill_idx else 0
            )
            prev_skill_idx = chosen_idx

        env.close()

    return obs_records, action_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-per-scenario", type=int, default=50)
    parser.add_argument("--frame-stack", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    library = build_library()

    all_obs: list[np.ndarray] = []
    all_actions: list[int] = []
    print(
        f"Collecting {args.episodes_per_scenario} ep x 7 scenarios with "
        f"rule selector. Output: {OUT_PATH}"
    )
    for scenario in SCENARIOS:
        obs_list, act_list = rollout(
            library,
            scenario,
            args.episodes_per_scenario,
            args.seed,
            args.frame_stack,
        )
        n_steps = len(obs_list)
        unique_actions = sorted(set(act_list))
        action_dist = {
            library.names()[a]: act_list.count(a) for a in unique_actions
        }
        print(
            f"  [{scenario:<20}] {len(obs_list):>5} steps, "
            f"actions: {action_dist}"
        )
        all_obs.extend(obs_list)
        all_actions.extend(act_list)

    obs_arr = np.stack(all_obs).astype(np.float32)
    act_arr = np.array(all_actions, dtype=np.int64)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        obs=obs_arr,
        action=act_arr,
        skill_names=np.array(library.names()),
    )
    print(
        f"\nSaved {len(obs_arr)} steps (~{obs_arr.nbytes/1e6:.1f} MB) -> "
        f"{OUT_PATH}"
    )


if __name__ == "__main__":
    main()
