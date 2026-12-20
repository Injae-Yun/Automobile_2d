"""Trajectory parquet persistence tests."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.trajectory import TRAJECTORY_COLUMNS, save_trajectory


def _row(step: int, episode: int = 0) -> dict[str, object]:
    return {
        "episode_id": episode,
        "step": step,
        "x": float(step),
        "y": 5.25,
        "theta": 0.0,
        "v": 10.0,
        "delta": 0.0,
        "action_steer": 0.0,
        "action_throttle": 0.5,
        "action_brake": 0.0,
        "reward": -0.01,
        "terminated": False,
        "truncated": False,
        "dist_to_goal": 100.0 - step,
    }


def test_empty_rows_returns_none(tmp_path: Path) -> None:
    assert save_trajectory([], tmp_path) is None


def test_save_creates_parquet_with_expected_schema(tmp_path: Path) -> None:
    rows = [_row(i) for i in range(5)]
    p = save_trajectory(rows, tmp_path, filename="ep.parquet")
    assert p is not None and p.exists()
    df = pd.read_parquet(p)
    assert len(df) == 5
    for col in TRAJECTORY_COLUMNS:
        assert col in df.columns


def test_missing_columns_raise(tmp_path: Path) -> None:
    bad = [{"step": 0, "x": 0.0}]
    with pytest.raises(ValueError):
        save_trajectory(bad, tmp_path)


def test_filename_default_includes_step_count(tmp_path: Path) -> None:
    rows = [_row(i) for i in range(3)]
    p = save_trajectory(rows, tmp_path)
    assert p is not None
    assert "3steps" in p.name
