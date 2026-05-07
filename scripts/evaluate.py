"""CLI entry — load a checkpoint and run deterministic evaluation with video."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.training.config import PPOConfig
from src.training.evaluate import evaluate_and_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PPO and record video")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="YAML config used at train time")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=None,
        help="Defaults to <log_dir>/<run_name>/videos",
    )
    args = parser.parse_args()

    cfg_data = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = PPOConfig.model_validate(cfg_data)
    video_dir = args.video_dir or (cfg.run_dir / "videos")

    metrics = evaluate_and_record(
        args.checkpoint,
        cfg.env,
        video_dir,
        episodes=args.episodes,
        seed=cfg.seed,
    )
    print(f"mean_reward: {metrics['mean_reward']:.3f} +/- {metrics['std_reward']:.3f}")
    print(f"per-episode: {metrics['rewards']}")
    print(f"videos: {video_dir}")


if __name__ == "__main__":
    main()
