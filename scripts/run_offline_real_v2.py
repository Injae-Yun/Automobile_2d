"""Phase 10 P5 v2 — Offline policy evaluation with real path-based goal & lane features.

Reads data/private/lidar_features.parquet + data/private/controls_20hz_v2.csv,
runs all 7 scenario PPO checkpoints + Phase 6.A SkillRunner (RuleBasedSelector)
+ 2 simple steering baselines under shield_mode='relative', breaks down steering
alignment by road curvature bucket, and writes runs/13_phase10_offline/SUMMARY_v2.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.eval_offline_real import (
    build_obs_dict,
    compute_physical_alignment_metrics,
    load_vehicle_norm,
)
from src.agent.skills import PPOPolicyAgent, RuleBasedSelector, ScenarioSkill, SkillLibrary, SkillRunner
from src.agent.skills.safety_shield import SafetyShieldConfig, TTCSafetyShield

SCENARIOS = [
    "lane_follow",
    "cruise_control",
    "static_avoidance",
    "lane_change",
    "overtaking",
    "sudden_brake_ahead",
    "cut_in",
]

# v1 relative-mode metrics from runs/13_phase10_offline/SUMMARY.md for delta comparison
V1_REL: dict[str, dict[str, float]] = {
    "lane_follow": {"dswa_sign": 0.508, "swa_r": -0.340, "swa_mae": 71.63, "ax_mae_mov": 0.535},
    "cruise_control": {"dswa_sign": 0.515, "swa_r": -0.253, "swa_mae": 42.83, "ax_mae_mov": 0.465},
    "static_avoidance": {"dswa_sign": 0.500, "swa_r": 0.461, "swa_mae": 27.48, "ax_mae_mov": 0.436},
    "lane_change": {"dswa_sign": 0.519, "swa_r": -0.324, "swa_mae": 52.38, "ax_mae_mov": 0.432},
    "overtaking": {"dswa_sign": 0.532, "swa_r": -0.259, "swa_mae": 60.00, "ax_mae_mov": 0.450},
    "sudden_brake_ahead": {"dswa_sign": 0.513, "swa_r": -0.273, "swa_mae": 49.81, "ax_mae_mov": 0.450},
    "cut_in": {"dswa_sign": 0.516, "swa_r": -0.332, "swa_mae": 62.62, "ax_mae_mov": 0.441},
    "skill_runner (Rule)": {"dswa_sign": 0.512, "swa_r": -0.112, "swa_mae": 49.22, "ax_mae_mov": 0.462},
}


def _evaluate_predictions(
    merged: pd.DataFrame,
    raw_actions: np.ndarray,
    norm: dict[str, float],
    obs_list: list[dict[str, np.ndarray]],
) -> tuple[dict[str, float], np.ndarray]:
    shield = TTCSafetyShield(
        SafetyShieldConfig(
            mode="relative",
            dt=0.05,
            max_speed_mps=norm["max_speed_mps"],
            enable_speed_limit_guard=False,
        )
    )
    filtered = np.empty_like(raw_actions, dtype=np.float32)
    interventions = 0
    for i, (obs, act) in enumerate(zip(obs_list, raw_actions)):
        dec = shield.filter(obs, act)
        if dec.intervened:
            interventions += 1
        filtered[i] = dec.action

    swa_cmd = merged["swa_cmd_deg"].to_numpy(dtype=np.float64)
    swa_can = merged["swa_can_deg"].to_numpy(dtype=np.float64)
    ax_cmd = merged["ax_cmd"].to_numpy(dtype=np.float64)
    spd = merged["speed_can"].to_numpy(dtype=np.float64)

    metrics = compute_physical_alignment_metrics(filtered, swa_cmd, swa_can, ax_cmd, spd, norm)
    metrics["shield_intervention_pct"] = 100.0 * interventions / max(len(merged), 1)
    return metrics, filtered


def _curvature_breakdown(
    merged: pd.DataFrame,
    filtered_actions: np.ndarray,
    norm: dict[str, float],
) -> dict[str, tuple[int, float, float]]:
    curv = np.abs(merged["curvature_1pm"].to_numpy(dtype=np.float64))
    swa_cmd = merged["swa_cmd_deg"].to_numpy(dtype=np.float64)
    swa_can = merged["swa_can_deg"].to_numpy(dtype=np.float64)
    ax_cmd = merged["ax_cmd"].to_numpy(dtype=np.float64)
    spd = merged["speed_can"].to_numpy(dtype=np.float64)

    buckets = {
        "straight": np.isfinite(curv) & (curv < 0.005),
        "mild": np.isfinite(curv) & (curv >= 0.005) & (curv <= 0.02),
        "turn": np.isfinite(curv) & (curv > 0.02),
    }
    out: dict[str, tuple[int, float, float]] = {}
    for name, mask in buckets.items():
        n = int(np.sum(mask))
        if n < 5:
            out[name] = (n, float("nan"), float("nan"))
            continue
        m = compute_physical_alignment_metrics(
            filtered_actions[mask], swa_cmd[mask], swa_can[mask], ax_cmd[mask], spd[mask], norm
        )
        out[name] = (n, m["dswa_sign_agreement"], m["swa_int_pearson_r"])
    return out


def _fit_prop_baseline(
    signal: np.ndarray,
    swa_cmd: np.ndarray,
    swa_can: np.ndarray,
    ax_cmd: np.ndarray,
    spd: np.ndarray,
    norm: dict[str, float],
    grid: np.ndarray,
) -> tuple[float, np.ndarray]:
    best_k = 0.0
    best_mae = float("inf")
    best_act = np.zeros((len(signal), 3), dtype=np.float32)
    sig = np.nan_to_num(signal, nan=0.0)
    for k in grid:
        act = np.zeros((len(signal), 3), dtype=np.float32)
        act[:, 0] = np.clip(k * sig, -1.0, 1.0)
        m = compute_physical_alignment_metrics(act, swa_cmd, swa_can, ax_cmd, spd, norm)
        if np.isfinite(m["swa_int_mae_deg"]) and m["swa_int_mae_deg"] < best_mae:
            best_mae = m["swa_int_mae_deg"]
            best_k = float(k)
            best_act = act
    return best_k, best_act


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lidar", type=Path, default=Path("data/private/lidar_features.parquet"))
    parser.add_argument("--controls", type=Path, default=Path("data/private/controls_20hz_v2.csv"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("runs/12_phase8_speed_limit_v2"))
    parser.add_argument("--ckpt-suffix", default="v2_iter3")
    parser.add_argument("--vehicle-config", type=Path, default=Path("configs/vehicle/bus_sejong.yaml"))
    parser.add_argument("--out-md", type=Path, default=Path("runs/13_phase10_offline/SUMMARY_v2.md"))
    args = parser.parse_args()

    from stable_baselines3 import PPO

    lidar_df = pd.read_parquet(args.lidar)
    ctrl_df = pd.read_csv(args.controls)
    merged = pd.merge(lidar_df, ctrl_df, on="bag_ns", how="inner").sort_values("bag_ns").reset_index(drop=True)
    if merged.empty:
        raise ValueError("No overlapping bag_ns timestamps between lidar and controls.")

    norm = load_vehicle_norm(args.vehicle_config)
    obs_list = [build_obs_dict(row, norm, ego_dim=6) for _, row in merged.iterrows()]

    main_rows: list[str] = []
    curv_rows: list[str] = []
    lib = SkillLibrary()

    def record(label: str, metrics: dict[str, float], filtered: np.ndarray) -> None:
        v1 = V1_REL.get(label)
        v1_str = f"{v1['swa_r']:+.3f} → {metrics['swa_int_pearson_r']:+.3f}" if v1 else "—"
        mae_str = f"{v1['swa_mae']:.1f} → {metrics['swa_int_mae_deg']:.1f}" if v1 else f"{metrics['swa_int_mae_deg']:.1f}"
        main_rows.append(
            f"| `{label}` | {metrics['dswa_sign_agreement']:.3f} | {metrics['dswa_pearson_r']:+.3f} | "
            f"{mae_str} | {v1_str} | "
            f"{metrics['ax_pearson_r']:+.3f} / {metrics['ax_moving_pearson_r']:+.3f} | "
            f"{metrics['ax_mae_mps2']:.3f} / {metrics['ax_moving_mae_mps2']:.3f} | "
            f"{metrics['shield_intervention_pct']:.1f}% |"
        )
        cb = _curvature_breakdown(merged, filtered, norm)
        curv_rows.append(
            f"| `{label}` | "
            f"{cb['straight'][1]:.3f} / {cb['straight'][2]:+.3f} | "
            f"{cb['mild'][1]:.3f} / {cb['mild'][2]:+.3f} | "
            f"{cb['turn'][1]:.3f} / {cb['turn'][2]:+.3f} |"
        )

    for sc in SCENARIOS:
        ckpt = args.ckpt_root / f"{sc}_{args.ckpt_suffix}" / "best_model.zip"
        if not ckpt.exists():
            continue
        model = PPO.load(ckpt, device="cpu")
        lib.register(ScenarioSkill(sc, PPOPolicyAgent.from_checkpoint(ckpt, deterministic=True)))
        raw_acts = np.asarray(
            [model.predict(obs, deterministic=True)[0] for obs in obs_list],
            dtype=np.float32,
        )
        metrics, filtered = _evaluate_predictions(merged, raw_acts, norm, obs_list)
        record(sc, metrics, filtered)

    if len(lib) > 0:
        runner = SkillRunner(lib, RuleBasedSelector())
        runner.reset()
        raw_acts = np.asarray([runner.act(obs)[0] for obs in obs_list], dtype=np.float32)
        metrics, filtered = _evaluate_predictions(merged, raw_acts, norm, obs_list)
        record("skill_runner (Rule)", metrics, filtered)

    # Baselines: (i) goal_y proportional, (ii) goal_theta pure pursuit
    swa_cmd = merged["swa_cmd_deg"].to_numpy(dtype=np.float64)
    swa_can = merged["swa_can_deg"].to_numpy(dtype=np.float64)
    ax_cmd = merged["ax_cmd"].to_numpy(dtype=np.float64)
    spd = merged["speed_can"].to_numpy(dtype=np.float64)
    grid_y = np.linspace(-0.5, 0.5, 41)
    grid_t = np.linspace(-3.0, 3.0, 41)

    ky, act_y = _fit_prop_baseline(merged["goal_y_m"].to_numpy(), swa_cmd, swa_can, ax_cmd, spd, norm, grid_y)
    my, fy = _evaluate_predictions(merged, act_y, norm, obs_list)
    record(f"baseline_goal_y (k={ky:+.3f})", my, fy)

    kt, act_t = _fit_prop_baseline(merged["goal_theta_rad"].to_numpy(), swa_cmd, swa_can, ax_cmd, spd, norm, grid_t)
    mt, ft = _evaluate_predictions(merged, act_t, norm, obs_list)
    record(f"baseline_goal_theta (k={kt:+.2f})", mt, ft)

    # Bucket counts
    curv_abs = np.abs(merged["curvature_1pm"].to_numpy(dtype=np.float64))
    n_s = int(np.sum(np.isfinite(curv_abs) & (curv_abs < 0.005)))
    n_m = int(np.sum(np.isfinite(curv_abs) & (curv_abs >= 0.005) & (curv_abs <= 0.02)))
    n_t = int(np.sum(np.isfinite(curv_abs) & (curv_abs > 0.02)))

    md = (
        "# Phase 10 P5 v2 — 실제 경로 기반 오프라인 정책 실증 (real_AV)\n\n"
        f"- **병합 프레임 수**: {len(merged)} (20 Hz), **Shield 모드**: `relative` (개입률 참고: `real_AV` 기대 `4.3%`)\n"
        "- **관측 규약**: `src/env/sensors.py` 그대로 매핑\n"
        "  - `goal_relative = [goal_x_m/100, goal_y_m/100, wrap(goal_theta_rad)/π]`\n"
        "  - `ego_state[4] = lane_offset_m / 1.75` (`lane_width=3.5 m`)\n"
        "  - `lane_sense = [dist_left, dist_right, wrap(-road_heading_rad)/π, curvature_1pm/0.03, 0.0]` "
        "(`lane_index_norm`만 미제공으로 `0.0`)\n\n"
        "## 1. 전체 지표 (v1 → v2 변화 포함)\n\n"
        "| 정책 | `Δswa` 부호 | `Δswa` `r` | 적분 `swa` MAE(°) (v1→v2) | 적분 `swa` `r` (v1→v2) | `ax` `r` (all/mov) | `ax` MAE (all/mov) | 개입률 |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(main_rows)
        + "\n\n## 2. 곡률 구간별 조향 일치도 (`Δswa` 부호 / 적분 `swa` `r`)\n"
        f"- 직선 `|κ|<0.005`: **{n_s}**프레임 · 완만 `0.005≤|κ|≤0.02`: **{n_m}**프레임 · 교차로 회전 `|κ|>0.02`: **{n_t}**프레임\n\n"
        "| 정책 | 직선 (`|κ|<0.005`) | 완만 (`0.005~0.02`) | 회전 (`|κ|>0.02`) |\n"
        "|---|---:|---:|---:|\n"
        + "\n".join(curv_rows)
        + "\n"
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
