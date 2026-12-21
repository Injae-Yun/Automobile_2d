"""Phase 10 P5 — Offline policy evaluation against private real_AV logs.

Raw driving logs are NEVER stored in this repository. Pass paths as CLI args:
    python scripts/eval_offline_real.py \
        --lidar path/to/lidar_features.parquet \
        --controls path/to/controls_20hz.csv \
        --checkpoint runs/12_phase8_speed_limit_v2/lane_follow_v2_iter3/best_model.zip \
        --vehicle-config configs/vehicle/bus_sejong.yaml \
        --out-md runs/13_phase10_offline/summary.md

Temporary goal assumption:
    Because real_AV logs do not store a lane-goal observation, this script
    constructs a synthetic goal 20 m ahead along the vehicle's current heading
    (i.e. ``goal_relative = [20 / goal_pos_norm, 0.0, 0.0]``). This assumption
    is always stated in the generated Markdown report.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.agent.skills.safety_shield import SafetyShieldConfig, TTCSafetyShield


def load_vehicle_norm(cfg_path: Path) -> dict[str, float]:
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    vp = raw["vehicle_params"]
    return {
        "max_speed_mps": float(vp.get("max_speed", 30.0)),
        "max_steer_angle": float(vp.get("max_steer_angle", 0.4363)),
        "max_steer_rate": float(vp.get("max_steer_rate", 0.6)),
        "steer_ratio": float(vp.get("steer_ratio", 21.7)),
        "throttle_force": float(vp.get("throttle_force", 1.0)),
        "brake_force": float(vp.get("brake_force", 1.6)),
        "goal_pos_norm": 100.0,
        "goal_ahead_m": 20.0,
    }


def _wrap_angle(rad: float) -> float:
    return float(np.arctan2(np.sin(rad), np.cos(rad)))


def build_obs_dict(
    row: pd.Series,
    norm: dict[str, float],
    *,
    ego_dim: int = 6,
    speed_limit_mps: float = 0.0,
    lane_width_m: float = 3.5,
    max_curvature: float = 0.03,
) -> dict[str, np.ndarray]:
    beams = np.array([float(row[f"beam{i:02d}"]) for i in range(28)], dtype=np.float32)
    beams = np.clip(beams, 0.0, 1.0)

    speed = float(row.get("speed_can", row.get("v", 0.0)))
    if not np.isfinite(speed):
        speed = 0.0
    swa_deg = float(row.get("swa_cmd_deg", 0.0))
    if not np.isfinite(swa_deg):
        swa_deg = 0.0
    delta_rad = np.radians(swa_deg) / max(norm["steer_ratio"], 1e-6)

    has_v2 = (
        "goal_x_m" in row.index
        and "goal_y_m" in row.index
        and "goal_theta_rad" in row.index
        and "lane_offset_m" in row.index
    )

    ego = np.zeros(ego_dim, dtype=np.float32)
    ego[0] = np.clip(speed / norm["max_speed_mps"], -1.0, 1.0)
    ego[1] = 0.0  # sin(0) in ego-local heading frame
    ego[2] = 1.0  # cos(0)
    ego[3] = np.clip(delta_rad / norm["max_steer_angle"], -1.0, 1.0)
    if has_v2 and np.isfinite(float(row["lane_offset_m"])):
        lane_off_m = float(row["lane_offset_m"])
        ego[4] = np.clip(lane_off_m / (lane_width_m / 2.0), -1.0, 1.0)
    else:
        lane_off_m = 0.0
        ego[4] = 0.0
    if ego_dim >= 6:
        ego[5] = np.clip(speed_limit_mps / norm["max_speed_mps"], 0.0, 1.0)

    if has_v2:
        gx = float(row["goal_x_m"]) if np.isfinite(float(row["goal_x_m"])) else norm["goal_ahead_m"]
        gy = float(row["goal_y_m"]) if np.isfinite(float(row["goal_y_m"])) else 0.0
        gt = float(row["goal_theta_rad"]) if np.isfinite(float(row["goal_theta_rad"])) else 0.0
        goal = np.array(
            [
                np.clip(gx / norm["goal_pos_norm"], -1.0, 1.0),
                np.clip(gy / norm["goal_pos_norm"], -1.0, 1.0),
                _wrap_angle(gt) / np.pi,
            ],
            dtype=np.float32,
        )
        road_h = float(row.get("road_heading_rad", 0.0))
        if not np.isfinite(road_h):
            road_h = 0.0
        curv = float(row.get("curvature_1pm", 0.0))
        if not np.isfinite(curv):
            curv = 0.0
        # Match src/env/sensors.py::lane_sense_vector conventions:
        # left (+y) distance = (lane_width/2 - lane_off_m) / lane_width
        # right (-y) distance = (lane_width/2 + lane_off_m) / lane_width
        # heading_vs_lane = wrap(ego.theta - road_tangent)/pi = wrap(-road_heading_rad)/pi
        # lane_index_norm = 0.0 (not present in controls_20hz_v2.csv)
        lane_sense = np.array(
            [
                np.clip((0.5 * lane_width_m - lane_off_m) / lane_width_m, -1.0, 1.0),
                np.clip((0.5 * lane_width_m + lane_off_m) / lane_width_m, -1.0, 1.0),
                _wrap_angle(-road_h) / np.pi,
                np.clip(curv / max_curvature, -1.0, 1.0),
                0.0,
            ],
            dtype=np.float32,
        )
    else:
        goal = np.array([norm["goal_ahead_m"] / norm["goal_pos_norm"], 0.0, 0.0], dtype=np.float32)
        lane_sense = np.zeros(5, dtype=np.float32)

    return {
        "raycast": beams,
        "ego_state": ego,
        "goal_relative": goal,
        "lane_sense": lane_sense,
    }


def compute_alignment_metrics(
    pred_actions: np.ndarray,
    swa_cmd_deg: np.ndarray,
    ax_cmd: np.ndarray,
    norm: dict[str, float],
) -> dict[str, float]:
    """Compare policy actions [steer_rate, throttle, brake] vs real commands."""
    pred_steer = pred_actions[:, 0]
    pred_ax = pred_actions[:, 1] * norm["throttle_force"] - pred_actions[:, 2] * norm["brake_force"]

    valid_s = np.isfinite(swa_cmd_deg) & (np.abs(swa_cmd_deg) > 1.0)
    steer_sign_acc = (
        float(np.mean(np.sign(pred_steer[valid_s]) == np.sign(swa_cmd_deg[valid_s])))
        if np.any(valid_s)
        else float("nan")
    )

    valid_a = np.isfinite(ax_cmd)
    if np.sum(valid_a) >= 2 and np.std(pred_ax[valid_a]) > 1e-8 and np.std(ax_cmd[valid_a]) > 1e-8:
        ax_corr = float(np.corrcoef(pred_ax[valid_a], ax_cmd[valid_a])[0, 1])
    else:
        ax_corr = float("nan")
    ax_mae = float(np.mean(np.abs(pred_ax[valid_a] - ax_cmd[valid_a]))) if np.any(valid_a) else float("nan")

    return {
        "steer_sign_agreement": steer_sign_acc,
        "ax_pearson_r": ax_corr,
        "ax_mae_mps2": ax_mae,
    }


def compute_physical_alignment_metrics(
    pred_actions: np.ndarray,
    swa_cmd_deg: np.ndarray,
    swa_can_deg: np.ndarray,
    ax_cmd: np.ndarray,
    speed_can: np.ndarray,
    norm: dict[str, float],
    *,
    dt: float = 0.05,
    reset_window_s: float = 1.0,
    delta_swa_thresh_deg: float = 0.5,
    moving_speed_mps: float = 1.0,
) -> dict[str, float]:
    """Physically aligned offline evaluation metrics (Phase 10 P5 v2).

    Compares steering *rate* action ``a_delta`` against ``Δswa_can`` (not raw
    angle), integrates ``a_delta`` over 1 s windows anchored at measured ``δ``
    to compare predicted vs actual steering-wheel angle, and reports
    longitudinal acceleration alignment on both full and moving-only frames.
    """
    pred_steer = pred_actions[:, 0].astype(np.float64)
    pred_ax = (
        pred_actions[:, 1].astype(np.float64) * norm["throttle_force"]
        - pred_actions[:, 2].astype(np.float64) * norm["brake_force"]
    )
    n = len(pred_steer)

    def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
        if x.size < 2 or np.std(x) <= 1e-8 or np.std(y) <= 1e-8:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    # (a) Steering rate action vs Δswa_can (t+1 - t)
    if n >= 2:
        d_swa = np.diff(swa_can_deg.astype(np.float64))
        a_del = pred_steer[:-1]
        valid_ds = np.isfinite(d_swa) & (np.abs(d_swa) > delta_swa_thresh_deg)
        dswa_sign_acc = (
            float(np.mean(np.sign(a_del[valid_ds]) == np.sign(d_swa[valid_ds])))
            if np.any(valid_ds)
            else float("nan")
        )
        valid_ds_all = np.isfinite(d_swa)
        dswa_corr = _safe_corr(a_del[valid_ds_all], d_swa[valid_ds_all])
    else:
        dswa_sign_acc = float("nan")
        dswa_corr = float("nan")

    # (b) Integrate a_delta -> δ_pred -> swa_pred_deg (reset to measured δ every 1 s)
    ratio = max(norm["steer_ratio"], 1e-6)
    max_angle = norm["max_steer_angle"]
    max_rate = norm.get("max_steer_rate", 0.6)
    win_steps = max(1, int(round(reset_window_s / max(dt, 1e-6))))
    swa_pred_deg = np.full(n, np.nan, dtype=np.float64)
    delta_pred = 0.0
    for t in range(n):
        meas_swa = float(swa_can_deg[t])
        if (t % win_steps == 0) or not np.isfinite(delta_pred):
            delta_pred = np.radians(meas_swa) / ratio if np.isfinite(meas_swa) else 0.0
        swa_pred_deg[t] = np.degrees(delta_pred * ratio)
        delta_pred = float(np.clip(delta_pred + pred_steer[t] * max_rate * dt, -max_angle, max_angle))
    valid_ang = np.isfinite(swa_pred_deg) & np.isfinite(swa_can_deg)
    swa_int_mae_deg = (
        float(np.mean(np.abs(swa_pred_deg[valid_ang] - swa_can_deg[valid_ang])))
        if np.any(valid_ang)
        else float("nan")
    )
    swa_int_corr = _safe_corr(swa_pred_deg[valid_ang], swa_can_deg[valid_ang])

    # (c) Longitudinal acceleration: full stream & moving-only (speed_can > 1 m/s)
    valid_a = np.isfinite(ax_cmd)
    ax_corr_all = _safe_corr(pred_ax[valid_a], ax_cmd[valid_a])
    ax_mae_all = float(np.mean(np.abs(pred_ax[valid_a] - ax_cmd[valid_a]))) if np.any(valid_a) else float("nan")
    moving = valid_a & np.isfinite(speed_can) & (speed_can > moving_speed_mps)
    ax_corr_mov = _safe_corr(pred_ax[moving], ax_cmd[moving])
    ax_mae_mov = float(np.mean(np.abs(pred_ax[moving] - ax_cmd[moving]))) if np.any(moving) else float("nan")

    return {
        "dswa_sign_agreement": dswa_sign_acc,
        "dswa_pearson_r": dswa_corr,
        "swa_int_mae_deg": swa_int_mae_deg,
        "swa_int_pearson_r": swa_int_corr,
        "ax_pearson_r": ax_corr_all,
        "ax_mae_mps2": ax_mae_all,
        "ax_moving_pearson_r": ax_corr_mov,
        "ax_moving_mae_mps2": ax_mae_mov,
        "legacy_steer_sign_vs_cmd_deg": compute_alignment_metrics(
            pred_actions, swa_cmd_deg, ax_cmd, norm
        )["steer_sign_agreement"],
    }


def run_offline_eval(
    merged: pd.DataFrame,
    predict_fn: Any,
    norm: dict[str, float],
    *,
    ego_dim: int = 6,
    shield_mode: str = "relative",
) -> dict[str, float]:
    shield = TTCSafetyShield(
        SafetyShieldConfig(
            mode="relative" if shield_mode == "relative" else "static",
            dt=0.05,  # 20 Hz real_AV LiDAR/control stream
            max_speed_mps=norm["max_speed_mps"],
            enable_speed_limit_guard=False,
        )
    )
    preds = []
    interventions = 0
    for _, row in merged.iterrows():
        obs = build_obs_dict(row, norm, ego_dim=ego_dim)
        act = np.asarray(predict_fn(obs), dtype=np.float32)
        dec = shield.filter(obs, act)
        if dec.intervened:
            interventions += 1
        preds.append(dec.action)

    pred_arr = np.asarray(preds, dtype=np.float32)
    swa = merged["swa_cmd_deg"].to_numpy(dtype=np.float64)
    swa_can = (
        merged["swa_can_deg"].to_numpy(dtype=np.float64)
        if "swa_can_deg" in merged.columns
        else swa
    )
    ax = merged["ax_cmd"].to_numpy(dtype=np.float64)
    spd = (
        merged["speed_can"].to_numpy(dtype=np.float64)
        if "speed_can" in merged.columns
        else merged["v"].to_numpy(dtype=np.float64)
    )
    metrics = compute_physical_alignment_metrics(pred_arr, swa, swa_can, ax, spd, norm)
    metrics["steer_sign_agreement"] = metrics["legacy_steer_sign_vs_cmd_deg"]
    metrics["n_frames"] = float(len(merged))
    metrics["shield_intervention_pct"] = 100.0 * interventions / max(len(merged), 1)
    return metrics


def format_report_md(metrics: dict[str, float], checkpoint: str, shield_mode: str) -> str:
    return (
        "# Offline Policy Evaluation on real_AV Logs\n\n"
        f"- **Checkpoint**: `{checkpoint}`\n"
        f"- **Frames evaluated**: {int(metrics['n_frames'])}\n"
        f"- **Safety shield mode**: `{shield_mode}` (20 Hz, `dt=0.05 s`)\n"
        "- **Goal assumption**: `goal_relative = [20/100, 0, 0]` "
        "(synthetic point 20 m ahead along current heading; raw goal not logged).\n\n"
        "| Metric | Value |\n"
        "|---|---:|\n"
        f"| `a_delta` vs `Δswa_can` sign (`|Δswa| > 0.5°`) | {metrics['dswa_sign_agreement']:.3f} |\n"
        f"| `a_delta` vs `Δswa_can` Pearson `r` | {metrics['dswa_pearson_r']:.3f} |\n"
        f"| Integrated `swa_pred` vs `swa_can` MAE (deg, 1 s win) | {metrics['swa_int_mae_deg']:.2f} |\n"
        f"| Integrated `swa_pred` vs `swa_can` Pearson `r` | {metrics['swa_int_pearson_r']:.3f} |\n"
        f"| Longitudinal accel Pearson `r` (all / moving >1 m/s) | {metrics['ax_pearson_r']:.3f} / {metrics['ax_moving_pearson_r']:.3f} |\n"
        f"| Longitudinal accel MAE m/s² (all / moving >1 m/s) | {metrics['ax_mae_mps2']:.3f} / {metrics['ax_moving_mae_mps2']:.3f} |\n"
        f"| Safety shield intervention rate (`{shield_mode}`) | {metrics['shield_intervention_pct']:.2f}% |\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lidar", type=Path, required=True, help="lidar_features.parquet")
    parser.add_argument("--controls", type=Path, required=True, help="20 Hz controls CSV")
    parser.add_argument("--checkpoint", type=Path, required=True, help="SB3 PPO .zip")
    parser.add_argument("--vehicle-config", type=Path, default=Path("configs/vehicle/bus_sejong.yaml"))
    parser.add_argument("--shield-mode", choices=["static", "relative"], default="relative")
    parser.add_argument("--out-md", type=Path, default=Path("offline_real_summary.md"))
    parser.add_argument("--out-png", type=Path, default=None, help="optional scatter plot PNG")
    args = parser.parse_args()

    from stable_baselines3 import PPO

    lidar_df = pd.read_parquet(args.lidar)
    ctrl_df = pd.read_csv(args.controls)
    merged = pd.merge(lidar_df, ctrl_df, on="bag_ns", how="inner").sort_values("bag_ns").reset_index(drop=True)
    if merged.empty:
        raise ValueError("No overlapping bag_ns timestamps between lidar and controls.")

    norm = load_vehicle_norm(args.vehicle_config)
    model = PPO.load(args.checkpoint, device="cpu")
    ego_dim = int(model.observation_space["ego_state"].shape[0])

    def predict_fn(obs: dict[str, np.ndarray]) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    metrics = run_offline_eval(merged, predict_fn, norm, ego_dim=ego_dim, shield_mode=args.shield_mode)
    report = format_report_md(metrics, str(args.checkpoint), args.shield_mode)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(report, encoding="utf-8")
    print(report)

    if args.out_png is not None:
        import matplotlib.pyplot as plt

        preds = np.asarray([predict_fn(build_obs_dict(r, norm, ego_dim=ego_dim)) for _, r in merged.iterrows()])
        pred_ax = preds[:, 1] * norm["throttle_force"] - preds[:, 2] * norm["brake_force"]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(merged["ax_cmd"], pred_ax, s=4, alpha=0.35)
        ax.set_xlabel("Actual Ax_cmd (m/s²)")
        ax.set_ylabel("Policy Ax (m/s²)")
        ax.set_title(f"Offline policy vs real_AV (r={metrics['ax_pearson_r']:.2f})")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out_png, dpi=120)


if __name__ == "__main__":
    main()
