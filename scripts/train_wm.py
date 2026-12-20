"""CLI entry point for World Model training (Phase 4 iter 4).

Usage:
    python scripts/train_wm.py --replay-dir runs/wm_data
    python scripts/train_wm.py --config configs/training/wm_default.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.training.train_wm import train_world_model
from src.training.wm_config import WMTrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="optional YAML; CLI flags override matching keys",
    )
    parser.add_argument("--replay-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    base: dict[str, object] = {}
    if args.config is not None:
        base = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}

    overrides = {
        "replay_dir": args.replay_dir,
        "output_dir": args.output_dir,
        "run_name": args.run_name,
        "total_steps": args.total_steps,
        "device": args.device,
        "seed": args.seed,
    }
    for k, v in overrides.items():
        if v is not None:
            base[k] = v

    cfg = WMTrainConfig.model_validate(base)
    train_world_model(cfg)


if __name__ == "__main__":
    main()
