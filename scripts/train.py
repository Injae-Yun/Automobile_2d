"""CLI entry — load a YAML config and run PPO training."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.training.config import PPOConfig
from src.training.train_ppo import train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on highway-env")
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--steps", type=int, default=None, help="override total_timesteps")
    parser.add_argument("--run-name", type=str, default=None, help="override run_name")
    parser.add_argument("--device", type=str, default=None, help="auto | cpu | cuda")
    args = parser.parse_args()

    cfg_data = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = PPOConfig.model_validate(cfg_data)
    if args.steps is not None:
        cfg.total_timesteps = args.steps
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.device is not None:
        cfg.device = args.device

    best = train_ppo(cfg)
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
