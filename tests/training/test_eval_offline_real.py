"""Synthetic schema tests for scripts/eval_offline_real.py (Phase 10 P5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eval_offline_real import load_vehicle_norm, run_offline_eval


def test_offline_eval_synthetic_schema() -> None:
    n = 20
    data: dict[str, object] = {
        "bag_ns": np.arange(n, dtype=np.int64) * 50_000_000,
        "v": np.full(n, 8.0),
        "speed_can": np.full(n, 8.0),
        "swa_cmd_deg": np.linspace(-20.0, 20.0, n),
        "ax_cmd": np.linspace(-0.8, 0.8, n),
    }
    for i in range(28):
        data[f"beam{i:02d}"] = np.full(n, 0.6)
    df = pd.DataFrame(data)
    norm = load_vehicle_norm(Path("configs/vehicle/bus_sejong.yaml"))

    def fake_policy(obs: dict[str, np.ndarray]) -> np.ndarray:
        steer = float(np.sign(obs["ego_state"][3]))
        return np.array([steer, 0.5, 0.0], dtype=np.float32)

    metrics = run_offline_eval(df, fake_policy, norm, ego_dim=6, shield_mode="relative")
    assert metrics["n_frames"] == n
    assert metrics["steer_sign_agreement"] == 1.0
    assert 0.0 <= metrics["shield_intervention_pct"] <= 100.0
