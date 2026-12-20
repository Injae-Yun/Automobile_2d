"""Phase 6.B-1 — RL training of a learned skill selector (B route).

Trains a Discrete(7)-action PPO policy on top of a frozen 7-skill library
and a SelectorTrainEnv wrapper. The selector sees a frame-stack obs window
and emits a skill index per step; the chosen skill produces the actual
3-d action that drives the env.

This is the *bandit B* approach (RL on the hand-off distribution itself),
not supervised pre-training — the trade-off rationale is in
``runs/04_phase5_ppo_curved_4key/REPORT.md`` and the conversation history.

Output:
    runs/04_phase5_ppo_curved_4key/learned_selector_v1/
        best_model.zip / final.zip / checkpoints / tb / config.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.agent.skills import (
    PPOPolicyAgent,
    ScenarioSkill,
    SelectorTrainEnv,
    SkillLibrary,
)
from src.env.scenarios.registry import SCENARIOS

CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
CKPT_ROOT_NB = Path("runs/08_phase7_realistic_lidar")


def build_library(
    deterministic: bool = False,
    ckpt_suffix: str = "curved_v2_baseline",
    ckpt_root: Path = CKPT_ROOT,
) -> SkillLibrary:
    lib = SkillLibrary()
    for name in SCENARIOS:
        ckpt = ckpt_root / f"{name}_{ckpt_suffix}" / "best_model.zip"
        if not ckpt.exists():
            continue
        agent = PPOPolicyAgent.from_checkpoint(ckpt, deterministic=deterministic)
        lib.register(ScenarioSkill(name, agent))
    return lib


def make_env(
    rank: int,
    frame_stack: int,
    switch_penalty: float,
    normalize_reward: bool,
    include_road_boundary: bool = True,
    ckpt_suffix: str = "curved_v2_baseline",
    ckpt_root: Path = CKPT_ROOT,
):
    def _init():
        # Build an independent library per worker so the SB3 PPO models held
        # by ScenarioSkills don't get shared across subprocesses (avoids
        # cuda fork issues on Windows).
        lib = build_library(
            deterministic=False, ckpt_suffix=ckpt_suffix, ckpt_root=ckpt_root
        )
        env = SelectorTrainEnv(
            lib,
            frame_stack=frame_stack,
            switch_penalty=switch_penalty,
            scenario_strategy="round_robin",
            normalize_reward=normalize_reward,
            include_road_boundary=include_road_boundary,
            seed=42 + rank,
        )
        return Monitor(env)
    return _init


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--frame-stack", type=int, default=10)
    parser.add_argument("--switch-penalty", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument(
        "--normalize-reward",
        action="store_true",
        help="divide per-step env reward by per-scenario standalone mean — "
        "fixes cruise_control bias / mode collapse",
    )
    parser.add_argument(
        "--run-name",
        default="learned_selector_v1",
        help="dir under runs/04_phase5_ppo_curved_4key/",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="path to a saved SB3 PPO model (e.g. supervised pretrain) "
        "whose weights warm-start the run",
    )
    parser.add_argument(
        "--ckpt-suffix",
        default="curved_v2_baseline",
        help="library checkpoint dir suffix (e.g. nb_v1 for no-boundary library)",
    )
    parser.add_argument(
        "--ckpt-root",
        type=Path,
        default=CKPT_ROOT,
        help="library checkpoint root dir",
    )
    parser.add_argument(
        "--no-road-boundary",
        action="store_true",
        help="train env raycast no longer hits road-edge walls (matches "
        "no-boundary policy distribution)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="single-env, 5k steps, no eval — fast sanity check",
    )
    args = parser.parse_args()

    if args.smoke:
        args.n_envs = 1
        args.steps = 5_000

    run_dir = CKPT_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg_dict, sort_keys=False),
        encoding="utf-8",
    )

    env_kwargs = dict(
        frame_stack=args.frame_stack,
        switch_penalty=args.switch_penalty,
        normalize_reward=args.normalize_reward,
        include_road_boundary=not args.no_road_boundary,
        ckpt_suffix=args.ckpt_suffix,
        ckpt_root=args.ckpt_root,
    )
    if args.n_envs == 1:
        from stable_baselines3.common.vec_env import DummyVecEnv
        vec = DummyVecEnv([make_env(0, **env_kwargs)])
    else:
        vec = SubprocVecEnv(
            [make_env(r, **env_kwargs) for r in range(args.n_envs)]
        )

    if args.init_from is not None:
        print(f"Warm-starting from {args.init_from}")
        model = PPO.load(
            str(args.init_from),
            env=vec,
            device=args.device,
            tensorboard_log=str(run_dir / "tb"),
            # PPO.load preserves policy weights but resets the optimizer; that's
            # exactly what we want for SFT->RL fine-tune.
            custom_objects={
                "learning_rate": args.lr,
                "lr_schedule": lambda _: args.lr,
                "clip_range": lambda _: 0.2,
                "ent_coef": args.ent_coef,
                "n_steps": args.n_steps,
                "batch_size": args.batch_size,
            },
        )
        # Verbose level isn't carried by PPO.load.
        model.verbose = 1
    else:
        model = PPO(
            "MlpPolicy",
            vec,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            device=args.device,
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
            seed=42,
        )

    print(f"Training learned selector for {args.steps} steps on {args.device}")
    print(f"Output: {run_dir}")

    callbacks = []
    callbacks.append(
        CheckpointCallback(
            save_freq=max(args.steps // 10, 1) // args.n_envs,
            save_path=str(run_dir / "checkpoints"),
            name_prefix="selector",
        )
    )
    if not args.smoke:
        eval_lib = build_library(
            deterministic=False,
            ckpt_suffix=args.ckpt_suffix,
            ckpt_root=args.ckpt_root,
        )
        eval_env = Monitor(
            SelectorTrainEnv(
                eval_lib,
                frame_stack=args.frame_stack,
                switch_penalty=args.switch_penalty,
                scenario_strategy="round_robin",
                normalize_reward=args.normalize_reward,
                include_road_boundary=not args.no_road_boundary,
                seed=999,
            )
        )
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(run_dir),
                log_path=str(run_dir),
                eval_freq=max(args.steps // 20, 1) // args.n_envs,
                n_eval_episodes=7,
                deterministic=True,
                verbose=0,
            )
        )

    model.learn(total_timesteps=args.steps, callback=callbacks, progress_bar=False)
    model.save(str(run_dir / "final"))
    print(f"Done. Saved final + best to {run_dir}")


if __name__ == "__main__":
    main()
