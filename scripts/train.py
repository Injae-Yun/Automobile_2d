"""CLI entry — load a YAML config and run PPO training (highway or scenario)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.env.scenarios.registry import SCENARIOS
from src.training.config import PPOConfig
from src.training.train_ppo import train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO (highway or self-built)")
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--steps", type=int, default=None, help="override total_timesteps")
    parser.add_argument("--run-name", type=str, default=None, help="override run_name")
    parser.add_argument("--device", type=str, default=None, help="auto | cpu | cuda")
    parser.add_argument(
        "--scenario-name",
        type=str,
        default=None,
        choices=sorted(SCENARIOS),
        help="override scenario_name (self-built backend); takes precedence over YAML",
    )
    args = parser.parse_args()

    cfg_data = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.scenario_name is not None:
        cfg_data["scenario_name"] = args.scenario_name
    cfg = PPOConfig.model_validate(cfg_data)
    if args.steps is not None:
        cfg.total_timesteps = args.steps
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.device is not None:
        cfg.device = args.device

    backend_label = (
        f"scenario:{cfg.scenario_name}"
        if cfg.scenario_name is not None
        else f"highway-env:{cfg.env.env_id}"
    )
    print(f"[train] backend = {backend_label}")
    best = train_ppo(cfg)
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
