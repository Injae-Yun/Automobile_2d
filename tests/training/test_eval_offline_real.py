"""Synthetic schema tests for scripts/eval_offline_real.py (Phase 10 P5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eval_offline_real import (
    compute_physical_alignment_metrics,
    load_vehicle_norm,
    run_offline_eval,
)


def test_offline_eval_synthetic_schema() -> None:
    n = 20
    data: dict[str, object] = {
        "bag_ns": np.arange(n, dtype=np.int64) * 50_000_000,
        "v": np.full(n, 8.0),
        "speed_can": np.full(n, 8.0),
        "swa_cmd_deg": np.linspace(-20.0, 20.0, n),
        "swa_can_deg": np.linspace(-20.0, 20.0, n),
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
    assert "dswa_sign_agreement" in metrics
    assert "swa_int_mae_deg" in metrics
    assert "ax_moving_pearson_r" in metrics
    assert 0.0 <= metrics["shield_intervention_pct"] <= 100.0


def test_physical_alignment_metrics_rate_vs_delta_swa() -> None:
    n = 40
    # Increasing steering angle -> positive Δswa everywhere; policy gives positive a_delta
    swa_can = np.linspace(-10.0, 30.0, n)
    pred_actions = np.zeros((n, 3), dtype=np.float32)
    pred_actions[:, 0] = 0.5
    pred_actions[:, 1] = 0.4
    ax_cmd = np.full(n, 0.4)
    speed_can = np.concatenate([np.zeros(10), np.full(30, 5.0)])
    norm = load_vehicle_norm(Path("configs/vehicle/bus_sejong.yaml"))
    m = compute_physical_alignment_metrics(pred_actions, swa_can, swa_can, ax_cmd, speed_can, norm)
    assert m["dswa_sign_agreement"] == 1.0
    assert np.isfinite(m["swa_int_mae_deg"])
    assert np.isclose(m["ax_mae_mps2"], 0.0, atol=1e-6)
    assert np.isclose(m["ax_moving_mae_mps2"], 0.0, atol=1e-6)
