"""Roll out trained PPO policies and save trajectories for WM training.

Phase 4 iter 2: per the architecture decision, the World Model is shared
across all 7 scenarios. This script reads each scenario's curved-baseline
checkpoint (``runs/<scenario>_curved_baseline/best_model.zip``), rolls out N
episodes with a stochastic policy on a fresh seed each time, and saves each
episode as a compressed NPZ under ``<out-dir>/<scenario>/<idx>.npz``.

Stochastic predict (``deterministic=False``) is intentional — we want some
on-policy variance to give the WM coverage beyond the greedy trajectory.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from src.agent.world_model.replay import WMTrajectory
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario


def _rollout_one(
    env: DrivingEnv,
    model: PPO | None,
    seed: int,
    deterministic: bool,
    rng: np.random.Generator | None = None,
) -> WMTrajectory:
    """Roll out one episode. If ``model`` is ``None``, sample actions uniformly
    from the env's action space (random policy — used to populate the replay
    with off-road / collision examples)."""
    obs, _ = env.reset(seed=seed)
    raycasts: list[np.ndarray] = []
    egos: list[np.ndarray] = []
    goals: list[np.ndarray] = []
    lanes: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    rewards: list[float] = []
    dones: list[bool] = []

    terminated = False
    truncated = False
    rng = rng if rng is not None else np.random.default_rng(seed)
    action_space = env.action_space
    assert isinstance(action_space, gym.spaces.Box)
    low_arr = action_space.low
    high_arr = action_space.high
    while not (terminated or truncated):
        if model is None:
            action = rng.uniform(low_arr, high_arr).astype(np.float32)
        else:
            pred, _ = model.predict(obs, deterministic=deterministic)
            action = np.asarray(pred, dtype=np.float32)
        # Record observation **before** the step (the WM models s_t given a_t).
        raycasts.append(np.asarray(obs["raycast"], dtype=np.float32))
        egos.append(np.asarray(obs["ego_state"], dtype=np.float32))
        goals.append(np.asarray(obs["goal_relative"], dtype=np.float32))
        lanes.append(np.asarray(obs["lane_sense"], dtype=np.float32))
        actions.append(np.asarray(action, dtype=np.float32))
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        dones.append(bool(terminated))

    return WMTrajectory(
        obs_raycast=np.stack(raycasts, axis=0),
        obs_ego=np.stack(egos, axis=0),
        obs_goal=np.stack(goals, axis=0),
        obs_lane_sense=np.stack(lanes, axis=0),
        action=np.stack(actions, axis=0),
        reward=np.asarray(rewards, dtype=np.float32),
        done=np.asarray(dones, dtype=np.bool_),
        scenario_name=env.scenario.name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-suffix",
        type=str,
        default="curved_baseline",
        help="checkpoint dir = <ckpt-root>/<scenario>_<suffix>/best_model.zip",
    )
    parser.add_argument(
        "--ckpt-root",
        type=Path,
        default=Path("runs"),
        help="root directory containing <scenario>_<suffix>/ subdirs; defaults "
        "to 'runs' for legacy paths, override for nested layouts like "
        "runs/04_phase5_ppo_curved_4key",
    )
    parser.add_argument(
        "--episodes-per-scenario",
        type=int,
        default=30,
        help="rollouts per scenario; total = N x len(scenarios)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=sorted(SCENARIOS),
        help="subset of scenarios to roll out (default: all 7)",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=10000,
        help="per-scenario seed = seed_base + 1000*scenario_idx + ep",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="if set, model.predict deterministic=True (less variety)",
    )
    parser.add_argument(
        "--random-actions",
        action="store_true",
        help="ignore PPO checkpoints and roll out a uniform-random policy "
        "(used to populate the replay with off-road / collision examples)",
    )
    parser.add_argument(
        "--filename-prefix",
        type=str,
        default="ep",
        help="NPZ filename prefix; use 'rand' when collecting random rollouts so "
        "they don't overwrite PPO ones",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/wm_data"),
        help="root directory for NPZ shards",
    )
    args = parser.parse_args()

    unknown = set(args.scenarios) - set(SCENARIOS)
    if unknown:
        raise SystemExit(f"unknown scenario(s): {sorted(unknown)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overall_t0 = time.time()
    total_steps = 0
    per_scenario_steps: dict[str, int] = {}

    for s_idx, name in enumerate(args.scenarios):
        if args.random_actions:
            print(f"\n[{s_idx + 1}/{len(args.scenarios)}] {name} <- RANDOM policy")
            model: PPO | None = None
        else:
            ckpt = args.ckpt_root / f"{name}_{args.checkpoint_suffix}" / "best_model.zip"
            if not ckpt.exists():
                raise SystemExit(f"missing checkpoint for {name}: {ckpt}")
            print(f"\n[{s_idx + 1}/{len(args.scenarios)}] {name} <- {ckpt}")
            model = PPO.load(ckpt)

        scenario_dir = args.out_dir / name
        scenario_dir.mkdir(parents=True, exist_ok=True)

        scenario = make_scenario(name)
        env = DrivingEnv(scenario)

        scen_steps = 0
        scen_t0 = time.time()
        for ep in range(args.episodes_per_scenario):
            seed = args.seed_base + 1000 * s_idx + ep
            traj = _rollout_one(
                env, model, seed=seed, deterministic=args.deterministic
            )
            fname = f"{args.filename_prefix}_{ep:04d}_seed{seed}.npz"
            traj.save_npz(scenario_dir / fname)
            scen_steps += traj.length
        scen_secs = time.time() - scen_t0
        per_scenario_steps[name] = scen_steps
        total_steps += scen_steps
        print(
            f"    {args.episodes_per_scenario} eps -> {scen_steps} steps in "
            f"{scen_secs:.1f}s ({scen_steps / max(scen_secs, 1e-6):.0f} steps/s)"
        )
        env.close()

    overall_secs = time.time() - overall_t0
    print("\n" + "=" * 60)
    print(f"Total: {total_steps} steps from {len(args.scenarios)} scenarios "
          f"in {overall_secs:.0f}s")
    print("Per-scenario steps:")
    for name, n in per_scenario_steps.items():
        print(f"  {name:<22} {n:>6}")
    print(f"Saved under: {args.out_dir}")


if __name__ == "__main__":
    main()
