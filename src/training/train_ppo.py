"""SB3 PPO training loop for the Phase 1 highway-env baseline."""
from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from src.env.gym_env import make_highway_env
from src.training.config import PPOConfig


def train_ppo(cfg: PPOConfig) -> Path:
    """Train PPO and return the path to the best checkpoint.

    Side effects:
        - Creates ``cfg.run_dir`` and writes the resolved config + tensorboard
          logs + periodic and best-model checkpoints into it.
    """
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    train_env = make_vec_env(
        lambda: make_highway_env(cfg.env, seed=cfg.seed),
        n_envs=cfg.n_envs,
        seed=cfg.seed,
    )
    eval_env = make_vec_env(
        lambda: make_highway_env(cfg.env, seed=cfg.seed + 10_000),
        n_envs=1,
        seed=cfg.seed + 10_000,
    )

    model = PPO(
        "MlpPolicy",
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
