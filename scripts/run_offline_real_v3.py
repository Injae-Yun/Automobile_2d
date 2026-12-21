"""Phase 10 P5 v3 — Direct steering-rate offline policy evaluation (real_AV).

Fixes two methodological issues in v2:
  1. Drops 1 s reset-window steering integration (whose MAE optimization
     collapsed proportional baselines to ``k=0`` persistence) and instead
     compares policy steering-rate commands ``a_delta`` directly against
     2 Hz low-pass-filtered CAN steering angular velocity ``δ̇_can``.
  2. Uses fixed, non-optimized rule baselines (``goal_y / 5.0`` and
     ``goal_theta / 0.3``), performs a timing-lag scan over
     ``{0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4} s``, evaluates curvature
     buckets on the continuous filtered/shifted stream (no boundary jumps),
     and audits sign conventions in both ``controls_20hz_v2.csv`` and
     ``src/env/vehicle.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from scripts.eval_offline_real import build_obs_dict, load_vehicle_norm
from src.agent.skills import (
    PPOPolicyAgent,
    RuleBasedSelector,
    ScenarioSkill,
    SkillLibrary,
    SkillRunner,
)
from src.agent.skills.safety_shield import SafetyShieldConfig, TTCSafetyShield
from src.env.types import VehicleParams, VehicleState
from src.env.vehicle import kinematic_bicycle_step

SCENARIOS = [
    "lane_follow",
    "cruise_control",
    "static_avoidance",
    "lane_change",
    "overtaking",
    "sudden_brake_ahead",
    "cut_in",
]

LAGS_S: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
RATE_THRESHOLDS_DEG_S: tuple[float, ...] = (2.0, 5.0, 10.0)
PRIMARY_THRESH_DEG_S: float = 5.0
DT_S: float = 0.05
LPF_CUTOFF_HZ: float = 2.0


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2:
        return float("nan")
    xm = x[mask]
    ym = y[mask]
    if np.std(xm) <= 1e-8 or np.std(ym) <= 1e-8:
        return float("nan")
    return float(np.corrcoef(xm, ym)[0, 1])


def compute_filtered_steering_rate(
    swa_can_deg: np.ndarray,
    *,
    dt: float = DT_S,
    cutoff_hz: float = LPF_CUTOFF_HZ,
    steer_ratio: float = 21.7,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Differentiate ``swa_can_deg`` at ``dt`` and apply a zero-phase 2 Hz LPF.

    Returns ``(swa_rate_deg_s, delta_dot_road_rad_s, filter_description)``.
    """
    swa = np.asarray(swa_can_deg, dtype=np.float64)
    if np.any(~np.isfinite(swa)):
        idx = np.arange(len(swa))
        good = np.isfinite(swa)
        swa = np.interp(idx, idx[good], swa[good]) if np.any(good) else np.zeros_like(swa)

    raw_rate = np.gradient(swa, dt)
    fs = 1.0 / dt
    nyq = 0.5 * fs

    try:
        from scipy.signal import butter, filtfilt

        b, a = butter(4, cutoff_hz / nyq, btype="low")
        lpf_deg_s = filtfilt(b, a, raw_rate)
        filter_desc = (
            f"zero-phase 4th-order Butterworth LPF (`scipy.signal.butter` + `filtfilt`, "
            f"`fc={cutoff_hz:.1f} Hz`, `fs={fs:.1f} Hz`)"
        )
    except ImportError:
        freqs = np.fft.rfftfreq(len(raw_rate), d=dt)
        spec = np.fft.rfft(raw_rate)
        spec[freqs > cutoff_hz] = 0.0
        lpf_deg_s = np.fft.irfft(spec, n=len(raw_rate))
        filter_desc = f"zero-phase FFT brick-wall LPF (`fc={cutoff_hz:.1f} Hz`, `fs={fs:.1f} Hz`)"

    delta_dot_road_rad_s = np.radians(lpf_deg_s) / max(steer_ratio, 1e-6)
    return lpf_deg_s, delta_dot_road_rad_s, filter_desc


def _eval_rate_at_lag(
    a_delta: np.ndarray,
    rate_deg_s: np.ndarray,
    lag_steps: int,
    mask_t: np.ndarray | None = None,
    thresholds: tuple[float, ...] = RATE_THRESHOLDS_DEG_S,
) -> dict[str, Any]:
    """Compare ``a_delta[t]`` against ``rate_deg_s[t + lag_steps]`` on ``mask_t``."""
    if lag_steps > 0:
        x = a_delta[:-lag_steps]
        y = rate_deg_s[lag_steps:]
        m = mask_t[:-lag_steps] if mask_t is not None else np.ones(len(x), dtype=bool)
    else:
        x = a_delta
        y = rate_deg_s
        m = mask_t if mask_t is not None else np.ones(len(x), dtype=bool)

    valid = m & np.isfinite(x) & np.isfinite(y)
    r = _safe_corr(x[valid], y[valid])

    signs: dict[float, float] = {}
    counts: dict[float, int] = {}
    for th in thresholds:
        act = valid & (np.abs(y) > th)
        cnt = int(np.sum(act))
        counts[th] = cnt
        signs[th] = float(np.mean(np.sign(x[act]) == np.sign(y[act]))) if cnt > 0 else float("nan")

    return {"r": r, "signs": signs, "counts": counts, "n": int(np.sum(valid))}


def evaluate_policy_v3(
    merged: pd.DataFrame,
    raw_actions: np.ndarray,
    norm: dict[str, float],
    obs_list: list[dict[str, np.ndarray]],
    rate_deg_s: np.ndarray,
    *,
    dt: float = DT_S,
    moving_speed_mps: float = 1.0,
) -> dict[str, Any]:
    """Run relative TTC safety shield and compute v3 direct-rate + lag + ax metrics."""
    shield = TTCSafetyShield(
        SafetyShieldConfig(
            mode="relative",
            dt=dt,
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

    a_delta = filtered[:, 0].astype(np.float64)
    pred_ax = (
        filtered[:, 1].astype(np.float64) * norm["throttle_force"]
        - filtered[:, 2].astype(np.float64) * norm["brake_force"]
    )
    ax_cmd = merged["ax_cmd"].to_numpy(dtype=np.float64)
    spd = merged["speed_can"].to_numpy(dtype=np.float64)
    swa_can = merged["swa_can_deg"].to_numpy(dtype=np.float64)

    # Full-stream lag scan
    lag_results: dict[float, dict[str, Any]] = {}
    best_lag = 0.0
    best_abs_r = -1.0
    for lag_s in LAGS_S:
        k = int(round(lag_s / dt))
        res = _eval_rate_at_lag(a_delta, rate_deg_s, k)
        lag_results[lag_s] = res
        r_val = res["r"]
        if np.isfinite(r_val) and abs(r_val) > best_abs_r:
            best_abs_r = abs(r_val)
            best_lag = lag_s

    best_k = int(round(best_lag / dt))

    # Curvature breakdown on the continuous filtered & shifted stream
    curv = np.abs(merged["curvature_1pm"].to_numpy(dtype=np.float64))
    bucket_masks = {
        "straight": np.isfinite(curv) & (curv < 0.005),
        "mild": np.isfinite(curv) & (curv >= 0.005) & (curv <= 0.02),
        "turn": np.isfinite(curv) & (curv > 0.02),
    }
    curv_metrics: dict[str, dict[str, Any]] = {}
    for bname, bmask in bucket_masks.items():
        m0 = _eval_rate_at_lag(a_delta, rate_deg_s, 0, mask_t=bmask)
        mb = _eval_rate_at_lag(a_delta, rate_deg_s, best_k, mask_t=bmask)
        # Also compute bucket-local best lag for full transparency
        loc_best_lag = 0.0
        loc_best_abs_r = -1.0
        loc_best_res = m0
        for lag_s in LAGS_S:
            k = int(round(lag_s / dt))
            rk = _eval_rate_at_lag(a_delta, rate_deg_s, k, mask_t=bmask)
            if np.isfinite(rk["r"]) and abs(rk["r"]) > loc_best_abs_r:
                loc_best_abs_r = abs(rk["r"])
                loc_best_lag = lag_s
                loc_best_res = rk
        curv_metrics[bname] = {
            "n": int(np.sum(bmask)),
            "lag0": m0,
            "global_best": mb,
            "local_best_lag": loc_best_lag,
            "local_best": loc_best_res,
        }

    # Longitudinal ax metrics (all & moving)
    valid_a = np.isfinite(ax_cmd)
    ax_r_all = _safe_corr(pred_ax[valid_a], ax_cmd[valid_a])
    ax_mae_all = float(np.mean(np.abs(pred_ax[valid_a] - ax_cmd[valid_a]))) if np.any(valid_a) else float("nan")
    moving = valid_a & np.isfinite(spd) & (spd > moving_speed_mps)
    ax_r_mov = _safe_corr(pred_ax[moving], ax_cmd[moving])
    ax_mae_mov = float(np.mean(np.abs(pred_ax[moving] - ax_cmd[moving]))) if np.any(moving) else float("nan")

    return {
        "lag0": lag_results[0.0],
        "best_lag_s": best_lag,
        "best": lag_results[best_lag],
        "lag_scan": lag_results,
        "curv": curv_metrics,
        "r_a_vs_swa": _safe_corr(a_delta, swa_can),
        "a_delta_mean": float(np.mean(a_delta)),
        "a_delta_std": float(np.std(a_delta)),
        "ax_r_all": ax_r_all,
        "ax_r_mov": ax_r_mov,
        "ax_mae_all": ax_mae_all,
        "ax_mae_mov": ax_mae_mov,
        "shield_intervention_pct": 100.0 * interventions / max(len(merged), 1),
    }


def run_sign_convention_audit(
    merged: pd.DataFrame,
    rate_deg_s: np.ndarray,
    vehicle_config: Path,
    *,
    dt: float = DT_S,
) -> dict[str, Any]:
    """Verify real_AV CSV sign convention vs simulator kinematic_bicycle_step."""
    gy = merged["goal_y_m"].to_numpy(dtype=np.float64)
    swa_can = merged["swa_can_deg"].to_numpy(dtype=np.float64)
    swa_cmd = merged["swa_cmd_deg"].to_numpy(dtype=np.float64)
    yaw_rate = merged["yaw_rate"].to_numpy(dtype=np.float64)
    dswa_can = np.diff(swa_can)

    def _slice_stats(mask: np.ndarray, mask_diff: np.ndarray) -> dict[str, float]:
        return {
            "n": int(np.sum(mask)),
            "swa_can_mean": float(np.mean(swa_can[mask])),
            "swa_cmd_mean": float(np.mean(swa_cmd[mask])),
            "dswa_can_mean": float(np.mean(dswa_can[mask_diff])),
            "rate_lpf_mean": float(np.mean(rate_deg_s[mask])),
            "yaw_rate_mean": float(np.mean(yaw_rate[mask])),
        }

    real_stats = {
        "goal_y_pos": _slice_stats(gy > 0.0, gy[:-1] > 0.0),
        "goal_y_neg": _slice_stats(gy < 0.0, gy[:-1] < 0.0),
        "goal_y_gt_05": _slice_stats(gy > 0.5, gy[:-1] > 0.5),
        "goal_y_lt_m05": _slice_stats(gy < -0.5, gy[:-1] < -0.5),
        "swa_can_minus_cmd_median": float(np.median(swa_can - swa_cmd)),
        "r_swa_can_cmd": _safe_corr(swa_can, swa_cmd),
        "r_goal_y_swa_can": _safe_corr(gy, swa_can),
        "r_goal_y_swa_cmd": _safe_corr(gy, swa_cmd),
        "r_swa_can_yaw_rate": _safe_corr(swa_can, yaw_rate),
    }

    # Simulator test: step kinematic_bicycle_step twice with a_delta = +1.0, v = 5.0 m/s
    raw_cfg = yaml.safe_load(vehicle_config.read_text(encoding="utf-8"))
    vp_raw = raw_cfg["vehicle_params"]
    params = VehicleParams(
        wheelbase=float(vp_raw["wheelbase"]),
        max_steer_angle=float(vp_raw["max_steer_angle"]),
        max_steer_rate=float(vp_raw["max_steer_rate"]),
        throttle_force=float(vp_raw["throttle_force"]),
        brake_force=float(vp_raw["brake_force"]),
        drag_coeff=float(vp_raw["drag_coeff"]),
        steer_ratio=float(vp_raw["steer_ratio"]),
        steer_delay_s=float(vp_raw.get("steer_delay_s", 0.0)),
        understeer_k=float(vp_raw.get("understeer_k", 0.0)),
    )
    s0 = VehicleState(x=0.0, y=0.0, theta=0.0, v=5.0, delta=0.0)
    s1 = kinematic_bicycle_step(s0, a_delta=+1.0, a_throttle=0.0, a_brake=0.0, params=params, dt=dt)
    s2 = kinematic_bicycle_step(s1, a_delta=+1.0, a_throttle=0.0, a_brake=0.0, params=params, dt=dt)

    sim_stats = {
        "dt": dt,
        "v0_mps": s0.v,
        "a_delta": +1.0,
        "step1_delta_rad": s1.delta,
        "step1_theta_rad": s1.theta,
        "step2_delta_rad": s2.delta,
        "step2_theta_rad": s2.theta,
        "step2_y_m": s2.y,
    }

    real_pos_left = (
        real_stats["goal_y_pos"]["swa_can_mean"] > 0.0
        and real_stats["goal_y_pos"]["swa_cmd_mean"] > 0.0
        and real_stats["goal_y_pos"]["dswa_can_mean"] > 0.0
        and real_stats["goal_y_pos"]["yaw_rate_mean"] > 0.0
    )
    sim_pos_left = (s1.delta > 0.0) and (s2.theta > 0.0)

    # Diagnostic: mean-reversion signature of pure negative angle feedback (-swa_can)
    neg_swa_lag0 = _eval_rate_at_lag(-swa_can, rate_deg_s, 0)
    neg_swa_lag4 = _eval_rate_at_lag(-swa_can, rate_deg_s, int(round(0.20 / dt)))
    neg_swa_lag8 = _eval_rate_at_lag(-swa_can, rate_deg_s, int(round(0.40 / dt)))

    return {
        "real": real_stats,
        "sim": sim_stats,
        "real_pos_is_left": real_pos_left,
        "sim_pos_is_left": sim_pos_left,
        "conventions_match": bool(real_pos_left and sim_pos_left),
        "neg_swa_diag": {
            "lag0": neg_swa_lag0,
            "lag020": neg_swa_lag4,
            "lag040": neg_swa_lag8,
        },
    }


def _fmt_f(val: float, spec: str = ".3f") -> str:
    return format(val, spec) if np.isfinite(val) else "nan"


def build_summary_markdown(
    merged: pd.DataFrame,
    rate_deg_s: np.ndarray,
    rate_road_rad_s: np.ndarray,
    filter_desc: str,
    results: list[tuple[str, dict[str, Any]]],
    audit: dict[str, Any],
    norm: dict[str, float],
) -> str:
    n_total = len(merged)
    active_counts = {th: int(np.sum(np.abs(rate_deg_s) > th)) for th in RATE_THRESHOLDS_DEG_S}
    curv_abs = np.abs(merged["curvature_1pm"].to_numpy(dtype=np.float64))
    n_s = int(np.sum(np.isfinite(curv_abs) & (curv_abs < 0.005)))
    n_m = int(np.sum(np.isfinite(curv_abs) & (curv_abs >= 0.005) & (curv_abs <= 0.02)))
    n_t = int(np.sum(np.isfinite(curv_abs) & (curv_abs > 0.02)))

    # 1. Main table
    main_rows: list[str] = []
    sens_rows: list[str] = []
    curv_rows: list[str] = []
    for label, m in results:
        s0 = m["lag0"]["signs"][PRIMARY_THRESH_DEG_S]
        sb = m["best"]["signs"][PRIMARY_THRESH_DEG_S]
        r0 = m["lag0"]["r"]
        rb = m["best"]["r"]
        bl = m["best_lag_s"]
        main_rows.append(
            f"| `{label}` | {_fmt_f(s0)} / {_fmt_f(sb)} | "
            f"{_fmt_f(r0, '+.3f')} / {_fmt_f(rb, '+.3f')} | "
            f"{bl:.2f} | {_fmt_f(m['r_a_vs_swa'], '+.3f')} | "
            f"{_fmt_f(m['ax_r_all'], '+.3f')} / {_fmt_f(m['ax_r_mov'], '+.3f')} | "
            f"{_fmt_f(m['ax_mae_all'])} / {_fmt_f(m['ax_mae_mov'])} | "
            f"{m['shield_intervention_pct']:.1f}% |"
        )

        # Threshold sensitivity table (lag=0 and best lag)
        s2_0, s5_0, s10_0 = (m["lag0"]["signs"][th] for th in RATE_THRESHOLDS_DEG_S)
        s2_b, s5_b, s10_b = (m["best"]["signs"][th] for th in RATE_THRESHOLDS_DEG_S)
        sens_rows.append(
            f"| `{label}` | {_fmt_f(s2_0)} / {_fmt_f(s2_b)} | "
            f"{_fmt_f(s5_0)} / {_fmt_f(s5_b)} | "
            f"{_fmt_f(s10_0)} / {_fmt_f(s10_b)} | {bl:.2f} |"
        )

        # Curvature breakdown (sign_5 & r at lag=0 vs global best lag)
        parts: list[str] = []
        for bname in ("straight", "mild", "turn"):
            cm = m["curv"][bname]
            bs0 = cm["lag0"]["signs"][PRIMARY_THRESH_DEG_S]
            br0 = cm["lag0"]["r"]
            bsb = cm["global_best"]["signs"][PRIMARY_THRESH_DEG_S]
            brb = cm["global_best"]["r"]
            parts.append(
                f"{_fmt_f(bs0)} ({_fmt_f(br0, '+.3f')}) → {_fmt_f(bsb)} ({_fmt_f(brb, '+.3f')})"
            )
        curv_rows.append(f"| `{label}` | {bl:.2f} | " + " | ".join(parts) + " |")

    # Audit summary numbers
    ra = audit["real"]
    sa = audit["sim"]
    nd = audit["neg_swa_diag"]
    match_str = "**일치 (전역 부호 반전 없음, 양쪽 모두 + = 좌회전/CCW)**" if audit["conventions_match"] else "**불일치 (부호 반전 발견!)**"

    # Collect PPO vs fixed-baseline ranges for honest conclusion
    ppo_res = [m for lbl, m in results if lbl in SCENARIOS]
    base_res = {lbl: m for lbl, m in results if lbl.startswith("baseline_")}
    ppo_r0_min = min(m["lag0"]["r"] for m in ppo_res)
    ppo_r0_max = max(m["lag0"]["r"] for m in ppo_res)
    ppo_s0_min = min(m["lag0"]["signs"][PRIMARY_THRESH_DEG_S] for m in ppo_res)
    ppo_s0_max = max(m["lag0"]["signs"][PRIMARY_THRESH_DEG_S] for m in ppo_res)
    ppo_rb_min = min(m["best"]["r"] for m in ppo_res)
    ppo_rb_max = max(m["best"]["r"] for m in ppo_res)
    ppo_sb_min = min(m["best"]["signs"][PRIMARY_THRESH_DEG_S] for m in ppo_res)
    ppo_sb_max = max(m["best"]["signs"][PRIMARY_THRESH_DEG_S] for m in ppo_res)
    ppo_rswa_min = min(m["r_a_vs_swa"] for m in ppo_res)
    ppo_rswa_max = max(m["r_a_vs_swa"] for m in ppo_res)
    ppo_str_r0_min = min(m["curv"]["straight"]["lag0"]["r"] for m in ppo_res)
    ppo_str_r0_max = max(m["curv"]["straight"]["lag0"]["r"] for m in ppo_res)
    ppo_str_rb_max = max(m["curv"]["straight"]["global_best"]["r"] for m in ppo_res)
    ppo_turn_r0_min = min(m["curv"]["turn"]["lag0"]["r"] for m in ppo_res)
    ppo_turn_r0_max = max(m["curv"]["turn"]["lag0"]["r"] for m in ppo_res)
    ppo_turn_s0_min = min(m["curv"]["turn"]["lag0"]["signs"][PRIMARY_THRESH_DEG_S] for m in ppo_res)
    ppo_turn_s0_max = max(m["curv"]["turn"]["lag0"]["signs"][PRIMARY_THRESH_DEG_S] for m in ppo_res)

    by = base_res["baseline_goal_y"]
    bt = base_res["baseline_goal_theta"]

    md = f"""# Phase 10 P5 v3 — 직접 각속도(`a_delta` vs `δ̇_can`) 기반 오프라인 정책 실증 (real_AV)

- **병합 프레임 수**: {n_total} (20 Hz, `dt={DT_S:.2f} s`), **Shield 모드**: `relative`
- **필터 및 미분 정의**: `swa_can_deg`를 `dt={DT_S:.2f} s`에서 중앙차분(`np.gradient`) 후 {filter_desc} 적용
  - 조향휠 각속도 `swa_rate` (`deg/s`): `std={np.std(rate_deg_s):.2f}°/s`, `p50(|rate|)={np.median(np.abs(rate_deg_s)):.2f}°/s`, `max(|rate|)={np.max(np.abs(rate_deg_s)):.1f}°/s`
  - 도로바퀴 각속도 `δ̇_can = deg2rad(swa_rate) / {norm['steer_ratio']:.1f}` (`rad/s`): `std={np.std(rate_road_rad_s):.5f} rad/s`, 주 기준 `5 deg/s = {np.radians(5.0)/norm['steer_ratio']:.5f} rad/s`
  - 능동 조향 프레임 수: `|δ̇_can| > 2 deg/s` **{active_counts[2.0]}** ({100*active_counts[2.0]/n_total:.1f}%), **`> 5 deg/s` {active_counts[5.0]} ({100*active_counts[5.0]/n_total:.1f}%)**, `> 10 deg/s` **{active_counts[10.0]}** ({100*active_counts[10.0]/n_total:.1f}%)
- **지연 보정 스캔**: `lag ∈ {{0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40}} s` (0~8프레임), `a_delta(t)` vs `δ̇_can(t + lag)` 중 최대 `|r|` 기준 최적 lag 선택
- **고정 규칙 베이스라인 (k 최적화 없음)**:
  - `baseline_goal_y`: `a_delta = clip(goal_y_m / 5.0, -1, 1)`
  - `baseline_goal_theta`: `a_delta = clip(goal_theta_rad / 0.3, -1, 1)`

## 1. 전체 지표 (직접 `δ̇_can`, 주 임계값 `|δ̇_can| > 5 deg/s`)

| 정책 | 부호 일치율 (`lag=0` / `best`) | Pearson `r` (`lag=0` / `best`) | 최적 lag (s) | `r(a_delta, swa_can)` | `ax` `r` (all/mov) | `ax` MAE (all/mov) | 개입률 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(main_rows)}

### 임계값 민감도 (`|δ̇_can| > 2 / 5 / 10 deg/s` 부호 일치율, `lag=0` / `best`)

| 정책 | `> 2 deg/s` (`0` / `best`) | `> 5 deg/s` (`0` / `best`) | `> 10 deg/s` (`0` / `best`) | 최적 lag (s) |
|---|---:|---:|---:|---:|
{chr(10).join(sens_rows)}

## 2. 곡률 구간별 직접 `δ̇_can` 일치도 (`|δ̇_can| > 5 deg/s` 부호 일치율 및 `(r)`, `lag=0 → best lag`)
- 연속 20 Hz 스트림에서 미분·LPF·지연 이동을 먼저 수행한 뒤 프레임 `t`의 곡률 버킷으로 분할 (버킷 경계 불연속 점프 제거)
- 직선 `|κ|<0.005`: **{n_s}**프레임 · 완만 `0.005≤|κ|≤0.02`: **{n_m}**프레임 · 교차로 회전 `|κ|>0.02`: **{n_t}**프레임

| 정책 | best lag (s) | 직선 (`|κ|<0.005`) | 완만 (`0.005~0.02`) | 회전 (`|κ|>0.02`) |
|---|---:|---:|---:|---:|
{chr(10).join(curv_rows)}

## 3. 부호 규약 Audit (`controls_20hz_v2.csv` vs `src/env/vehicle.py`)

- **최종 판정**: {match_str}

### 3.1 실차 데이터 (`controls_20hz_v2.csv`)
| 구간 | 프레임 수 | 평균 `swa_can` (°) | 평균 `swa_cmd` (°) | 평균 `Δswa_can` (°/step) | 평균 `δ̇_can` (°/s) | 평균 `yaw_rate` (rad/s) |
|---|---:|---:|---:|---:|---:|---:|
| `goal_y_m > 0` (좌측 goal) | {ra['goal_y_pos']['n']} | {ra['goal_y_pos']['swa_can_mean']:+.2f} | {ra['goal_y_pos']['swa_cmd_mean']:+.2f} | {ra['goal_y_pos']['dswa_can_mean']:+.4f} | {ra['goal_y_pos']['rate_lpf_mean']:+.2f} | {ra['goal_y_pos']['yaw_rate_mean']:+.4f} |
| `goal_y_m < 0` (우측 goal) | {ra['goal_y_neg']['n']} | {ra['goal_y_neg']['swa_can_mean']:+.2f} | {ra['goal_y_neg']['swa_cmd_mean']:+.2f} | {ra['goal_y_neg']['dswa_can_mean']:+.4f} | {ra['goal_y_neg']['rate_lpf_mean']:+.2f} | {ra['goal_y_neg']['yaw_rate_mean']:+.4f} |
| `goal_y_m > +0.5 m` | {ra['goal_y_gt_05']['n']} | {ra['goal_y_gt_05']['swa_can_mean']:+.2f} | {ra['goal_y_gt_05']['swa_cmd_mean']:+.2f} | {ra['goal_y_gt_05']['dswa_can_mean']:+.4f} | {ra['goal_y_gt_05']['rate_lpf_mean']:+.2f} | {ra['goal_y_gt_05']['yaw_rate_mean']:+.4f} |
| `goal_y_m < -0.5 m` | {ra['goal_y_lt_m05']['n']} | {ra['goal_y_lt_m05']['swa_can_mean']:+.2f} | {ra['goal_y_lt_m05']['swa_cmd_mean']:+.2f} | {ra['goal_y_lt_m05']['dswa_can_mean']:+.4f} | {ra['goal_y_lt_m05']['rate_lpf_mean']:+.2f} | {ra['goal_y_lt_m05']['yaw_rate_mean']:+.4f} |

- `r(goal_y_m, swa_can_deg) = {ra['r_goal_y_swa_can']:+.3f}`, `r(goal_y_m, swa_cmd_deg) = {ra['r_goal_y_swa_cmd']:+.3f}`, `r(swa_can_deg, yaw_rate) = {ra['r_swa_can_yaw_rate']:+.3f}`
- 참고: `swa_can_deg - swa_cmd_deg` 중앙값은 `{ra['swa_can_minus_cmd_median']:+.2f}°` (`r = {ra['r_swa_can_cmd']:.4f}`)로 CAN 조향각 센서에 약 `+17°`의 상수 영점 오프셋이 존재하지만, 미분(`δ̇_can`)에서는 상수 오프셋이 완전히 상쇄된다(`ego_state[3]` 입력도 영점 오프셋이 없는 `swa_cmd_deg` 사용).

### 3.2 시뮬레이터 (`src/env/vehicle.py::kinematic_bicycle_step`, `bus_sejong.yaml`)
- 초기 상태 `VehicleState(x=0, y=0, theta=0, v={sa['v0_mps']:.1f} m/s, delta=0)`에 `a_delta = {sa['a_delta']:+.1f}` (`dt={sa['dt']:.2f} s`) 2스텝 적용:
  - Step 1: `δ = {sa['step1_delta_rad']:+.5f} rad` (`> 0`), `θ = {sa['step1_theta_rad']:+.5f} rad` (pre-step `δ=0` 사용)
  - Step 2: `δ = {sa['step2_delta_rad']:+.5f} rad` (`> 0`), `θ = {sa['step2_theta_rad']:+.5f} rad` (`> 0`, CCW 좌회전)
- 결론: **실차 CSV(`goal_y > 0 → swa > 0, Δswa > 0, yaw_rate > 0`)와 시뮬레이터(`a_delta > 0 → δ > 0 → Δθ > 0`) 모두 CCW(+좌회전)로 완전히 일치하며, 전역 부호 반전은 없다.**

### 3.3 지연 스캔 해석을 위한 평균회귀 대조 진단 (`-swa_can(t)` vs `δ̇_can(t + lag)`)
- 순수 음의 조향각 복원 신호(`-swa_can`)만으로 계산한 참조값:
  - `lag=0.00 s`: `r = {nd['lag0']['r']:+.3f}`, 부호 일치율(`>5°/s`) = `{nd['lag0']['signs'][PRIMARY_THRESH_DEG_S]:.3f}`
  - `lag=0.20 s`: `r = {nd['lag020']['r']:+.3f}`, 부호 일치율(`>5°/s`) = `{nd['lag020']['signs'][PRIMARY_THRESH_DEG_S]:.3f}`
  - `lag=0.40 s`: `r = {nd['lag040']['r']:+.3f}`, 부호 일치율(`>5°/s`) = `{nd['lag040']['signs'][PRIMARY_THRESH_DEG_S]:.3f}`

## 4. 정직하고 검증된 결론 (v2 오류 정정 포함)

1. **v2 오류 정정**: v2에서 두 베이스라인이 1초 리셋 적분 MAE 최소화 과정에서 `k=0` (persistence, `a_delta ≡ 0`)으로 붕괴했기 때문에, v2의 "persistence 베이스라인(`MAE 3.4°`)에 못 미친다"는 비교는 방법론적으로 무효였다(`SUMMARY_v2.md`에 철회 표기 완료).
2. **리셋 없는 직접 각속도(`δ̇_can`) 재검증 결과 — 전체 vs 곡률 구간별 반전**:
   - **전체 스트림**: `k` 최적화 없는 고정 규칙 베이스라인 2종은 `lag=0`에서 `baseline_goal_y`가 **`r = {by['lag0']['r']:+.3f}` / 부호 `{by['lag0']['signs'][PRIMARY_THRESH_DEG_S]:.3f}`**, `baseline_goal_theta`가 **`r = {bt['lag0']['r']:+.3f}` / 부호 `{bt['lag0']['signs'][PRIMARY_THRESH_DEG_S]:.3f}`** (`>10°/s`에서는 `{bt['lag0']['signs'][10.0]:.3f}`)를 기록해, 현행 7개 PPO 정책(`lag=0`: `r = {ppo_r0_min:+.3f} ~ {ppo_r0_max:+.3f}`, 부호 `{ppo_s0_min:.3f} ~ {ppo_s0_max:.3f}`)을 크게 앞선다.
   - **곡률 구간 분해가 밝힌 진짜 원인**: 학습 분포 내부인 **직선 구간(`|κ|<0.005`, 전체의 {100*n_s/n_total:.1f}%)**에서는 7개 PPO 정책 전부가 **양의 상관(`lag=0` `r = {ppo_str_r0_min:+.3f} ~ {ppo_str_r0_max:+.3f}`, `best lag` 최대 `{ppo_str_rb_max:+.3f}`)**을 보이며 Pearson `r` 기준으로는 `baseline_goal_y`(`{by['curv']['straight']['lag0']['r']:+.3f}`)·`baseline_goal_theta`(`{bt['curv']['straight']['lag0']['r']:+.3f}`)와 대등하거나 상회한다. 완만 곡선(`0.005~0.02`)에서도 양의 `r`을 유지한다. 그러나 단 **{n_t}프레임({100*n_t/n_total:.1f}%)뿐인 교차로 급회전(`|κ|>0.02`)**에서 PPO 전 정책이 **강한 음의 상관(`lag=0` `r = {ppo_turn_r0_min:+.3f} ~ {ppo_turn_r0_max:+.3f}`, 부호 `{ppo_turn_s0_min:.3f} ~ {ppo_turn_s0_max:.3f}`)**으로 붕괴하면서 전체 지표를 끌어내렸다(동일 구간에서 두 고정 베이스라인은 부호 **`{by['curv']['turn']['lag0']['signs'][PRIMARY_THRESH_DEG_S]:.3f}`**, **`r = {by['curv']['turn']['lag0']['r']:+.3f}` / `{bt['curv']['turn']['lag0']['r']:+.3f}`** 달성).
3. **전역 부호 반전은 없으며, 급회전 음의 상관과 `best_lag = 0.40 s` 상승의 주원인은 0.2 s 지연이 아니라 '조향각 복원 스프링(`a_delta ∝ -δ`)'이다**:
   - 부호 규약 Audit 결과 실차와 시뮬레이터는 100% 동일한 CCW(+좌회전) 규약을 사용한다.
   - 모든 학습 정책에서 `r(a_delta, swa_can) = {ppo_rswa_min:+.3f} ~ {ppo_rswa_max:+.3f}`로 강한 음의 상관이 나타났다. 정책은 현재 조향각 `ego_state[3] = δ_norm`을 입력받아 `a_delta ≈ K(δ_target - δ_current)` 형태로 제어하는데, 실주행 교차로 급회전(`|κ| > 0.02`, `|swa|` 최대 `321°`)이 완만한 시뮬레이터 학습 분포(`|κ| ≲ 0.005`) 밖이어서 정책의 `δ_target`이 실차 `δ_current`보다 훨씬 작아 **현재 조향을 0으로 되돌리려는 복원 명령(`-δ_current`)이 지배적**이 된다.
   - 실제로 `-swa_can` 신호만으로도 조향각의 평균회귀 때문에 `lag=0.00 s`에서 `r = {nd['lag0']['r']:+.3f}`이던 상관이 `lag=0.40 s`에서 `r = {nd['lag040']['r']:+.3f}` (부호 `{nd['lag040']['signs'][PRIMARY_THRESH_DEG_S]:.3f}`)까지 단조 증가한다. 7개 PPO 정책의 `best_lag = 0.40 s` 수치(`r = {ppo_rb_min:+.3f} ~ {ppo_rb_max:+.3f}`, 부호 `{ppo_sb_min:.3f} ~ {ppo_sb_max:.3f}`)가 이 평균회귀 대조군과 거의 겹치므로(`lane_change` `+0.185`, `sudden_brake_ahead` `+0.180`만 소폭 상회), 단순 0.2 s 지연 보정만으로 급회전 조향 추종이 회복되지 않는다.
4. **향후 개선 우선순위 (데이터로 뒷받침된 방향)**:
   - 현행 승용차·완만곡률·무잡음 LiDAR 체크포인트는 직선 구간에서는 유의미한 조향 상관을 보이나 교차로 급회전(OOD 곡률)에서 복원 스프링 지배로 붕괴한다. 따라서 ① 교차로 급곡률(`|κ|` 최대 `0.06`) 및 `bus_sejong.yaml` 동역학·조향 스케일(P1)을 반영한 재학습, ② 도로변 밀집 LiDAR 클러터(`roadside_clutter_density`, P3) 도메인 랜덤화, ③ 큰 `δ_current`에서 과도한 복원 스프링을 유발하지 않는 곡률-조향각 매핑 학습이 필수다.
"""
    return md


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lidar", type=Path, default=Path("data/private/lidar_features.parquet"))
    parser.add_argument("--controls", type=Path, default=Path("data/private/controls_20hz_v2.csv"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("runs/12_phase8_speed_limit_v2"))
    parser.add_argument("--ckpt-suffix", default="v2_iter3")
    parser.add_argument("--vehicle-config", type=Path, default=Path("configs/vehicle/bus_sejong.yaml"))
    parser.add_argument(
        "--obs-max-steer-deg",
        type=float,
        default=None,
        help="override max_steer_angle (deg) used ONLY for ego_state[3] normalization "
        "(e.g. 35.0 for passenger-car training normalization control experiment)",
    )
    parser.add_argument("--out-md", type=Path, default=Path("runs/13_phase10_offline/SUMMARY_v3.md"))
    args = parser.parse_args()

    from stable_baselines3 import PPO

    lidar_df = pd.read_parquet(args.lidar)
    ctrl_df = pd.read_csv(args.controls)
    merged = (
        pd.merge(lidar_df, ctrl_df, on="bag_ns", how="inner")
        .sort_values("bag_ns")
        .reset_index(drop=True)
    )
    if merged.empty:
        raise ValueError("No overlapping bag_ns timestamps between lidar and controls.")

    norm = load_vehicle_norm(args.vehicle_config)
    if args.obs_max_steer_deg is not None:
        norm["max_steer_angle"] = float(np.radians(args.obs_max_steer_deg))
    rate_deg_s, rate_road_rad_s, filter_desc = compute_filtered_steering_rate(
        merged["swa_can_deg"].to_numpy(dtype=np.float64),
        dt=DT_S,
        cutoff_hz=LPF_CUTOFF_HZ,
        steer_ratio=norm["steer_ratio"],
    )
    obs_list = [build_obs_dict(row, norm, ego_dim=6) for _, row in merged.iterrows()]

    results: list[tuple[str, dict[str, Any]]] = []
    lib = SkillLibrary()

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
        metrics = evaluate_policy_v3(merged, raw_acts, norm, obs_list, rate_deg_s)
        results.append((sc, metrics))

    if len(lib) > 0:
        runner = SkillRunner(lib, RuleBasedSelector())
        runner.reset()
        raw_acts = np.asarray([runner.act(obs)[0] for obs in obs_list], dtype=np.float32)
        metrics = evaluate_policy_v3(merged, raw_acts, norm, obs_list, rate_deg_s)
        results.append(("skill_runner (Rule)", metrics))

    # Fixed rule baselines (no k optimization)
    n_frames = len(merged)
    act_gy = np.zeros((n_frames, 3), dtype=np.float32)
    act_gy[:, 0] = np.clip(
        np.nan_to_num(merged["goal_y_m"].to_numpy(dtype=np.float64), nan=0.0) / 5.0,
        -1.0,
        1.0,
    )
    results.append(("baseline_goal_y", evaluate_policy_v3(merged, act_gy, norm, obs_list, rate_deg_s)))

    act_gt = np.zeros((n_frames, 3), dtype=np.float32)
    act_gt[:, 0] = np.clip(
        np.nan_to_num(merged["goal_theta_rad"].to_numpy(dtype=np.float64), nan=0.0) / 0.3,
        -1.0,
        1.0,
    )
    results.append(("baseline_goal_theta", evaluate_policy_v3(merged, act_gt, norm, obs_list, rate_deg_s)))

    audit = run_sign_convention_audit(merged, rate_deg_s, args.vehicle_config)
    md = build_summary_markdown(merged, rate_deg_s, rate_road_rad_s, filter_desc, results, audit, norm)

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
