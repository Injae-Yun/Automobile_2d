"""SB3 PPO training loop — supports highway-env (Phase 1) and self-built (Phase 2+)."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from src.env.gym_env import make_highway_env
from src.training.config import PPOConfig


def _env_factory(cfg: PPOConfig, seed: int) -> Callable[[], gym.Env[Any, Any]]:
    """Return a 0-arg callable that constructs a fresh env per call.

    Dispatches on `cfg.scenario_name` so both backends share this trainer.
    """
    if cfg.is_scenario_mode:
        # Local imports keep config-only consumers (e.g. tests) lightweight.
        from src.env.driving_env import DrivingEnv

        scenario = cfg.resolve_scenario()  # default rewards + override merged
        vehicle_params = cfg.vehicle_params

        def _make_self_built() -> gym.Env[Any, Any]:
            return DrivingEnv(scenario, vehicle_params=vehicle_params)

        return _make_self_built

    env_cfg = cfg.env

    def _make_highway() -> gym.Env[Any, Any]:
        return make_highway_env(env_cfg, seed=seed)

    return _make_highway


def _save_resolved_config(cfg: PPOConfig, run_dir: Path) -> None:
    """Write ``run_dir/config.yaml`` with the *effective* config so re-running
    produces the same experiment, regardless of whether ``reward_weights`` was
    a partial override or relied on the per-scenario default YAML."""
    if cfg.is_scenario_mode:
        resolved_rewards = cfg.resolve_reward_weights()
        assert resolved_rewards is not None
        snapshot = cfg.model_copy(
            update={"reward_weights": resolved_rewards.model_dump()}
        )
    else:
        snapshot = cfg
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            snapshot.model_dump(mode="json"),
            default_flow_style=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _policy_for(cfg: PPOConfig) -> str:
    return "MultiInputPolicy" if cfg.is_scenario_mode else "MlpPolicy"


def train_ppo(cfg: PPOConfig) -> Path:
    """Train PPO and return the path to the best checkpoint.

    Side effects:
        - Creates ``cfg.run_dir`` and writes the resolved config + tensorboard
          logs + periodic and best-model checkpoints into it.
    """
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(cfg, run_dir)

    train_env = make_vec_env(
        _env_factory(cfg, seed=cfg.seed),
        n_envs=cfg.n_envs,
        seed=cfg.seed,
    )
    eval_env = make_vec_env(
        _env_factory(cfg, seed=cfg.seed + 10_000),
        n_envs=1,
        seed=cfg.seed + 10_000,
    )

    model = PPO(
        _policy_for(cfg),
        train_env,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        verbose=1,
        seed=cfg.seed,
        tensorboard_log=str(run_dir),
        device=cfg.device,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir),
        log_path=str(run_dir),
        eval_freq=max(cfg.eval_freq // cfg.n_envs, 1),
        n_eval_episodes=cfg.eval_episodes,
        deterministic=True,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(cfg.save_freq // cfg.n_envs, 1),
        save_path=str(run_dir),
        name_prefix="ppo",
    )

    model.learn(total_timesteps=cfg.total_timesteps, callback=[eval_cb, ckpt_cb])

    final_path = run_dir / "final.zip"
    model.save(final_path)
    train_env.close()
    eval_env.close()

    best = run_dir / "best_model.zip"
    return best if best.exists() else final_path
