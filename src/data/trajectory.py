"""Trajectory persistence — Parquet rows for BC and replay (PLAN.md §2.6).

Schema (one row per policy step):
    episode_id (int), step (int),
    x, y, theta, v, delta (float, vehicle state),
    action_steer, action_throttle, action_brake (float, ∈ [-1, 1] / [0, 1] / [0, 1]),
    reward (float), terminated (bool), truncated (bool),
    dist_to_goal (float)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

TRAJECTORY_COLUMNS: tuple[str, ...] = (
    "episode_id",
    "step",
    "x",
    "y",
    "theta",
    "v",
    "delta",
    "action_steer",
    "action_throttle",
    "action_brake",
    "reward",
    "terminated",
    "truncated",
    "dist_to_goal",
)


def save_trajectory(
    rows: list[dict[str, Any]],
    output_dir: Path,
    filename: str | None = None,
) -> Path | None:
    """Write trajectory rows to a Parquet file under ``output_dir``.

    Returns the file path on success or ``None`` if ``rows`` is empty.
    """
    if not rows:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    missing = [c for c in TRAJECTORY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"trajectory rows missing columns: {missing}")
    if filename is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"episode_{ts}_{len(rows)}steps.parquet"
    path = output_dir / filename
    df.to_parquet(path)
    return path
