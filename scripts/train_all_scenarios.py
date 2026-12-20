"""Batch-train PPO on every registered self-built scenario.

For each scenario:
    1. Build a PPOConfig from a base YAML, with ``scenario_name`` and
       ``run_name`` overridden per scenario.
    2. Train via ``train_ppo``.
    3. Evaluate the best checkpoint with N episodes and record videos.
    4. Append a row to ``<out_dir>/batch_summary.yaml``.

Failures in one scenario are logged and the loop continues to the next.
Run in the background — total time is roughly N × per-scenario training time
(50k steps ≈ 8 min on CPU; 7 scenarios ≈ 60–80 min).
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from src.env.scenarios.registry import SCENARIOS
from src.training.config import PPOConfig
from src.training.evaluate import evaluate_and_record
from src.training.train_ppo import train_ppo


def _train_one(
    scenario_name: str,
    base_cfg_data: dict[str, Any],
    out_dir: Path,
    eval_episodes: int,
    run_suffix: str,
) -> dict[str, Any]:
    cfg_data = {
        **base_cfg_data,
        "scenario_name": scenario_name,
        "run_name": f"{scenario_name}_{run_suffix}",
        "log_dir": str(out_dir),
    }
    cfg = PPOConfig.model_validate(cfg_data)

    train_t0 = time.time()
    ckpt = train_ppo(cfg)
    train_seconds = time.time() - train_t0

    eval_t0 = time.time()
    metrics = evaluate_and_record(
        ckpt,
        cfg,
        video_dir=cfg.run_dir / "videos",
        episodes=eval_episodes,
        seed=cfg.seed,
    )
    eval_seconds = time.time() - eval_t0

    return {
        "scenario": scenario_name,
        "checkpoint": str(ckpt),
        "train_seconds": round(train_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "mean_reward": float(metrics["mean_reward"]),  # type: ignore[arg-type]
        "std_reward": float(metrics["std_reward"]),  # type: ignore[arg-type]
        "rewards": list(metrics["rewards"]),  # type: ignore[arg-type]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-train PPO on all scenarios")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training/ppo_self_built_default.yaml"),
        help="base PPO YAML; scenario_name/run_name will be overridden per scenario",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="override total_timesteps (defaults to YAML value)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=sorted(SCENARIOS),
        help="subset of scenarios to train (default: all)",
    )
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--run-suffix",
        type=str,
        default="baseline",
        help="run_name = '<scenario>_<suffix>'; summary = 'batch_summary_<suffix>.yaml'",
    )
    parser.add_argument(
        "--no-road-boundary",
        action="store_true",
        help="set PPOConfig.include_road_boundary=False (closer to real LIDAR)",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.0,
        help="Gaussian range noise std in normalized units (Phase 7-B)",
    )
    parser.add_argument(
        "--dropout-prob",
        type=float,
        default=0.0,
        help="Per-beam dropout probability (Phase 7-B)",
    )
    parser.add_argument(
        "--speed-limit",
        type=float,
        default=None,
        help="Speed limit in m/s for Phase 8.2 penalty (e.g. 15 for ~54 kph)",
    )
    parser.add_argument(
        "--speed-limit-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help=(
            "Phase 8.2-v2: per-episode random speed-limit range (m/s). "
            "Example: --speed-limit-range 8 25 covers 30~90 kph. Exposes "
            "active limit via ego_state[5]; supersedes --speed-limit."
        ),
    )
    parser.add_argument(
        "--speed-limit-penalty",
        type=float,
        default=None,
        help="Reward weight on speed-limit overshoot (negative; e.g. -2.0)",
    )
    parser.add_argument(
        "--start-speed-from-limit",
        action="store_true",
        help=(
            "Phase 8.2-v2 iter 2: ego spawns at U(0.3, 0.7) × active_limit so "
            "low-limit episodes train low-speed behavior from t=0."
        ),
    )
    args = parser.parse_args()

    unknown = set(args.scenarios) - set(SCENARIOS)
    if unknown:
        raise SystemExit(f"unknown scenario(s): {sorted(unknown)}")

    base_cfg_data = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.steps is not None:
        base_cfg_data["total_timesteps"] = args.steps
    if args.no_road_boundary:
        base_cfg_data["include_road_boundary"] = False
    if args.noise_std > 0.0:
        base_cfg_data["sensor_noise_std"] = args.noise_std
    if args.dropout_prob > 0.0:
        base_cfg_data["sensor_dropout_prob"] = args.dropout_prob
    if args.speed_limit is not None:
        base_cfg_data["speed_limit_mps"] = args.speed_limit
    if args.speed_limit_range is not None:
        base_cfg_data["speed_limit_range"] = list(args.speed_limit_range)
    if args.start_speed_from_limit:
        base_cfg_data["start_speed_from_limit"] = True
    if args.speed_limit_penalty is not None:
        base_cfg_data.setdefault("reward_weights", {})
        base_cfg_data["reward_weights"]["speed_limit"] = args.speed_limit_penalty

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / f"batch_summary_{args.run_suffix}.yaml"
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    overall_t0 = time.time()
    for i, name in enumerate(args.scenarios, 1):
        print(f"\n{'=' * 70}")
        print(f"[batch {i}/{len(args.scenarios)}] training scenario: {name}")
        print(f"{'=' * 70}")
        try:
            row = _train_one(
                name, base_cfg_data, args.out_dir, args.eval_episodes, args.run_suffix
            )
            rows.append(row)
            # Persist incrementally so a crash doesn't lose prior results.
            summary_path.write_text(
                yaml.safe_dump(
                    {"results": rows, "failures": failures},
                    default_flow_style=False,
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            print(
                f"[batch {i}/{len(args.scenarios)}] {name} done -- "
                f"train {row['train_seconds']:.0f}s, "
                f"eval mean_reward={row['mean_reward']:.2f} +/- {row['std_reward']:.2f}"
            )
        except Exception as e:  # noqa: BLE001 — keep going
            print(f"[batch] {name} FAILED: {e}")
            traceback.print_exc()
            failures.append({"scenario": name, "error": str(e)})
            summary_path.write_text(
                yaml.safe_dump(
                    {"results": rows, "failures": failures},
                    default_flow_style=False,
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

    overall_seconds = time.time() - overall_t0
    print(f"\n{'=' * 70}")
    print(f"[batch] all done in {overall_seconds:.0f}s")
    print(f"  successes: {len(rows)} / {len(args.scenarios)}")
    print(f"  failures:  {len(failures)}")
    print(f"  summary:   {summary_path}")
    if rows:
        print("\nResults table (mean_reward ± std):")
        print(f"  {'scenario':<22} {'train_s':>8} {'mean_r':>10} {'std_r':>8}")
        for row in rows:
            print(
                f"  {row['scenario']:<22} {row['train_seconds']:>8.0f} "
                f"{row['mean_reward']:>10.2f} {row['std_reward']:>8.2f}"
            )


if __name__ == "__main__":
    main()
