"""Batch offline policy evaluation on private real_AV logs (Phase 10 P5 v2).

Runs 7 scenario PPO checkpoints + Phase 6.A SkillRunner (RuleBasedSelector)
across both ``static`` and ``relative`` safety-shield modes and writes:
    runs/13_phase10_offline/<policy>_<mode>.md
    runs/13_phase10_offline/<policy>_<mode>.png
    runs/13_phase10_offline/SUMMARY.md

Usage (once private files are placed in data/private/):
    python scripts/run_offline_real_batch.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eval_offline_real import (
    build_obs_dict,
    format_report_md,
    load_vehicle_norm,
    run_offline_eval,
)
from src.agent.skills import PPOPolicyAgent, RuleBasedSelector, ScenarioSkill, SkillLibrary, SkillRunner

SCENARIOS = [
    "lane_follow",
    "cruise_control",
    "static_avoidance",
    "lane_change",
    "overtaking",
    "sudden_brake_ahead",
    "cut_in",
]


def _save_scatter(
    merged: pd.DataFrame,
    predict_fn,
    norm: dict[str, float],
    ego_dim: int,
    out_png: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    preds = np.asarray([predict_fn(build_obs_dict(r, norm, ego_dim=ego_dim)) for _, r in merged.iterrows()])
    pred_ax = preds[:, 1] * norm["throttle_force"] - preds[:, 2] * norm["brake_force"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(merged["ax_cmd"], pred_ax, s=4, alpha=0.35)
    ax.set_xlabel("Actual Ax_cmd (m/s²)")
    ax.set_ylabel("Policy Ax (m/s²)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lidar", type=Path, default=Path("data/private/lidar_features.parquet"))
    parser.add_argument("--controls", type=Path, default=Path("data/private/controls_20hz.csv"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("runs/12_phase8_speed_limit_v2"))
    parser.add_argument("--ckpt-suffix", default="v2_iter3")
    parser.add_argument("--vehicle-config", type=Path, default=Path("configs/vehicle/bus_sejong.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/13_phase10_offline"))
    args = parser.parse_args()

    from stable_baselines3 import PPO

    lidar_df = pd.read_parquet(args.lidar)
    ctrl_df = pd.read_csv(args.controls)
    merged = pd.merge(lidar_df, ctrl_df, on="bag_ns", how="inner").sort_values("bag_ns").reset_index(drop=True)
    if merged.empty:
        raise ValueError("No overlapping bag_ns timestamps between lidar and controls.")

    norm = load_vehicle_norm(args.vehicle_config)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[str] = []
    missing: list[str] = []
    lib = SkillLibrary()

    for sc in SCENARIOS:
        ckpt = args.ckpt_root / f"{sc}_{args.ckpt_suffix}" / "best_model.zip"
        if not ckpt.exists():
            missing.append(f"`{sc}` (`{ckpt}`)")
            continue
        model = PPO.load(ckpt, device="cpu")
        ego_dim = int(model.observation_space["ego_state"].shape[0])
        lib.register(ScenarioSkill(sc, PPOPolicyAgent.from_checkpoint(ckpt, deterministic=True)))

        def predict_fn(obs: dict[str, np.ndarray], _m=model) -> np.ndarray:
            act, _ = _m.predict(obs, deterministic=True)
            return np.asarray(act, dtype=np.float32)

        for mode in ("static", "relative"):
            metrics = run_offline_eval(merged, predict_fn, norm, ego_dim=ego_dim, shield_mode=mode)
            md = format_report_md(metrics, str(ckpt), mode)
            (args.out_dir / f"{sc}_{mode}.md").write_text(md, encoding="utf-8")
            _save_scatter(
                merged,
                predict_fn,
                norm,
                ego_dim,
                args.out_dir / f"{sc}_{mode}.png",
                f"{sc} ({mode}) — r={metrics['ax_pearson_r']:.2f}",
            )
            rows.append(
                f"| `{sc}` | `{mode}` | {metrics['dswa_sign_agreement']:.3f} | "
                f"{metrics['dswa_pearson_r']:.3f} | {metrics['swa_int_mae_deg']:.2f} | "
                f"{metrics['swa_int_pearson_r']:.3f} | {metrics['ax_pearson_r']:.3f} / {metrics['ax_moving_pearson_r']:.3f} | "
                f"{metrics['ax_mae_mps2']:.3f} / {metrics['ax_moving_mae_mps2']:.3f} | "
                f"{metrics['shield_intervention_pct']:.1f}% |"
            )

    if len(lib) > 0:
        runner = SkillRunner(lib, RuleBasedSelector())
        for mode in ("static", "relative"):
            runner.reset()

            def runner_fn(obs: dict[str, np.ndarray], _r=runner) -> np.ndarray:
                act, _ = _r.act(obs)
                return np.asarray(act, dtype=np.float32)

            metrics = run_offline_eval(merged, runner_fn, norm, ego_dim=6, shield_mode=mode)
            md = format_report_md(metrics, f"SkillRunner(RuleBasedSelector, n={len(lib)})", mode)
            (args.out_dir / f"skill_runner_{mode}.md").write_text(md, encoding="utf-8")
            rows.append(
                f"| `skill_runner (Rule)` | `{mode}` | {metrics['dswa_sign_agreement']:.3f} | "
                f"{metrics['dswa_pearson_r']:.3f} | {metrics['swa_int_mae_deg']:.2f} | "
                f"{metrics['swa_int_pearson_r']:.3f} | {metrics['ax_pearson_r']:.3f} / {metrics['ax_moving_pearson_r']:.3f} | "
                f"{metrics['ax_mae_mps2']:.3f} / {metrics['ax_moving_mae_mps2']:.3f} | "
                f"{metrics['shield_intervention_pct']:.1f}% |"
            )

    missing_note = (
        "\n- **누락된 체크포인트**: " + ", ".join(missing) if missing else "\n- **누락된 체크포인트**: 없음"
    )
    summary = (
        "# Phase 10 P5 — 오프라인 정책 실증 요약 (real_AV)\n\n"
        f"- **병합 프레임 수**: {len(merged)} (20 Hz)\n"
        f"- **차량 설정**: `{args.vehicle_config}`\n"
        "- **실주행 기준 기대 개입률 (real_AV F2)**: 정지 가정 `TTC < 2 s` **`48.6%`** / 상대속도 기준 **`4.3%`**"
        f"{missing_note}\n\n"
        "| 정책 | Shield | `Δswa` 부호 | `Δswa` `r` | 적분 `swa` MAE(°) | 적분 `swa` `r` | `ax` `r` (all/mov) | `ax` MAE (all/mov) | 개입률 |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(rows)
        + "\n\n## 해석 메모 및 한계\n"
        "- **관측 분포 차이**: 실주행 LiDAR 28빔은 전방 83%, 측면 87~98%, 후방 93%가 적중하는 밀집 분포로, "
        "경계 벽 위주 시뮬레이터와 차이가 크다(P3 `roadside_clutter_density`로 완화 가능).\n"
        "- **합성/결측 관측 가정**: `goal_relative`는 전방 20 m 임시 점, `lane_offset`/`lane_sense`는 0으로 고정되어 "
        "차선 유지·조향 반응의 정확도를 과소평가할 수 있다.\n"
        "- **Open-loop 한계**: 본 평가는 실주행 명령과의 1-step 일치도이며 closed-loop 주행 안전성·도착률을 직접 대체하지 않는다.\n"
    )
    out_summary = args.out_dir / "SUMMARY.md"
    out_summary.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
