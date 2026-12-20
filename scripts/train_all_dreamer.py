"""Batch-train Dreamer policies on every registered scenario (Phase 5 iter 3).

For each scenario:
    1. Train Actor + Critic for ``--total-steps`` inside the frozen WM.
    2. Run deterministic evaluation in DrivingEnv with video recording.
    3. Append a row to ``<out-dir>/batch_summary_dreamer.yaml``.

Mirrors ``scripts/train_all_scenarios.py`` so the result tables are directly
comparable to the PPO curved baseline.
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from src.env.scenarios.registry import SCENARIOS
from src.training.dreamer_config import DreamerTrainConfig
from src.training.dreamer_evaluate import evaluate_dreamer
from src.training.train_dreamer import train_dreamer


def _train_and_eval(
    scenario_name: str,
    base_cfg_data: dict[str, Any],
    out_dir: Path,
    eval_episodes: int,
) -> dict[str, Any]:
    cfg_data = {
        **base_cfg_data,
        "scenario_name": scenario_name,
        "output_dir": str(out_dir),
    }
    cfg = DreamerTrainConfig.model_validate(cfg_data)

    train_t0 = time.time()
    actor_ckpt = train_dreamer(cfg)
    train_seconds = time.time() - train_t0

    eval_t0 = time.time()
    metrics = evaluate_dreamer(
        wm_checkpoint=cfg.wm_checkpoint,
        actor_checkpoint=actor_ckpt,
        scenario_name=scenario_name,
        video_dir=cfg.run_dir / "videos",
        episodes=eval_episodes,
        seed=cfg.seed,
        device=cfg.device,
    )
    eval_seconds = time.time() - eval_t0

    return {
        "scenario": scenario_name,
        "checkpoint": str(actor_ckpt),
        "train_seconds": round(train_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "mean_reward": float(metrics["mean_reward"]),
        "std_reward": float(metrics["std_reward"]),
        "rewards": list(metrics["rewards"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-train Dreamer policies")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training/dreamer_default.yaml"),
        help="base Dreamer YAML; scenario_name overridden per scenario",
    )
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=sorted(SCENARIOS),
        help="subset of scenarios to train (default: all)",
    )
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/dreamer"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--wm-checkpoint", type=Path, default=None)
    parser.add_argument("--replay-dir", type=Path, default=None)
    args = parser.parse_args()

    unknown = set(args.scenarios) - set(SCENARIOS)
    if unknown:
        raise SystemExit(f"unknown scenario(s): {sorted(unknown)}")

    base: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.total_steps is not None:
        base["total_steps"] = args.total_steps
    if args.device is not None:
        base["device"] = args.device
    if args.wm_checkpoint is not None:
        base["wm_checkpoint"] = str(args.wm_checkpoint)
    if args.replay_dir is not None:
        base["replay_dir"] = str(args.replay_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "batch_summary_dreamer.yaml"
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    overall_t0 = time.time()
    for i, name in enumerate(args.scenarios, 1):
        print(f"\n{'=' * 70}")
        print(f"[batch {i}/{len(args.scenarios)}] dreamer scenario: {name}")
        print(f"{'=' * 70}")
        try:
            row = _train_and_eval(name, base, args.out_dir, args.eval_episodes)
            rows.append(row)
            summary_path.write_text(
                yaml.safe_dump(
                    {"results": rows, "failures": failures},
                    default_flow_style=False, sort_keys=False,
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
                    default_flow_style=False, sort_keys=False,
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
        print("\nResults table (mean_reward +/- std):")
        print(f"  {'scenario':<22} {'train_s':>8} {'mean_r':>10} {'std_r':>8}")
        for row in rows:
            print(
                f"  {row['scenario']:<22} {row['train_seconds']:>8.0f} "
                f"{row['mean_reward']:>10.2f} {row['std_reward']:>8.2f}"
            )


if __name__ == "__main__":
    main()
