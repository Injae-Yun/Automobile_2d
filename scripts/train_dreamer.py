"""CLI entry point for Dreamer training (Phase 5 iter 2).

One run = one scenario. Loop over scenarios externally to populate the skill
library, e.g.:

    for s in cruise_control lane_follow ...; do
        python scripts/train_dreamer.py --scenario-name $s
    done
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.training.dreamer_config import DreamerTrainConfig
from src.training.train_dreamer import train_dreamer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--wm-checkpoint", type=Path, default=None)
    parser.add_argument("--replay-dir", type=Path, default=None)
    parser.add_argument("--scenario-name", type=str, default=None)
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
        "wm_checkpoint": args.wm_checkpoint,
        "replay_dir": args.replay_dir,
        "scenario_name": args.scenario_name,
        "output_dir": args.output_dir,
        "run_name": args.run_name,
        "total_steps": args.total_steps,
        "device": args.device,
        "seed": args.seed,
    }
    for k, v in overrides.items():
        if v is not None:
            base[k] = v

    cfg = DreamerTrainConfig.model_validate(base)
    train_dreamer(cfg)


if __name__ == "__main__":
    main()
