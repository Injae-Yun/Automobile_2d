"""Imagination-rollout diagnostics for a trained World Model (Phase 4 iter 5).

For each scenario, sample N episodes from the replay, burn in the WM with
``ctx_len`` real observations + actions, then *imagine* the next ``horizon``
steps using only the real *actions* (no further observations). Compare against
ground-truth obs / reward to measure how fast the model diverges.

Outputs per run dir under ``<wm_run>/eval/``:
  - ``imagination_error_per_scenario.png``: per-step MSE vs horizon, one line/scenario
  - ``metrics.yaml``: numeric summary (mean error per horizon step per scenario)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.agent.world_model import RSSMConfig, WMReplay, WorldModel
from src.agent.world_model.losses import symexp


def _episodes_by_scenario(replay: WMReplay) -> dict[str, list[int]]:
    by: dict[str, list[int]] = {}
    for i, t in enumerate(replay.trajectories):
        by.setdefault(t.scenario_name, []).append(i)
    return by


def _eval_scenario(
    model: WorldModel,
    replay: WMReplay,
    ep_indices: list[int],
    ctx_len: int,
    horizon: int,
    n_episodes: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Returns per-step recon/reward errors aggregated over up to ``n_episodes``
    sampled windows. Shapes: ``recon_per_step (horizon,)`` averaged over chosen
    components, ``reward_per_step (horizon,)``."""
    needed = ctx_len + horizon
    chosen: list[tuple[int, int]] = []
    for ep_idx in ep_indices:
        traj = replay.trajectories[ep_idx]
        if traj.length < needed:
            continue
        # take a deterministic window from the start of each eligible episode
        chosen.append((ep_idx, 0))
        if len(chosen) >= n_episodes:
            break
    if not chosen:
        return {
            "recon": np.full(horizon, np.nan, dtype=np.float32),
            "reward": np.full(horizon, np.nan, dtype=np.float32),
            "n_used": np.array(0),
        }

    # Build a (B, T, ·) batch
    ctx_obs: dict[str, list[np.ndarray]] = {
        "raycast": [], "ego": [], "goal": [], "lane": [],
    }
    ctx_actions: list[np.ndarray] = []
    fut_actions: list[np.ndarray] = []
    fut_obs: dict[str, list[np.ndarray]] = {
        "raycast": [], "ego": [], "goal": [], "lane": [],
    }
    fut_reward: list[np.ndarray] = []
    for ep_idx, start in chosen:
        traj = replay.trajectories[ep_idx]
        c_end = start + ctx_len
        f_end = c_end + horizon
        ctx_obs["raycast"].append(traj.obs_raycast[start:c_end])
        ctx_obs["ego"].append(traj.obs_ego[start:c_end])
        ctx_obs["goal"].append(traj.obs_goal[start:c_end])
        ctx_obs["lane"].append(traj.obs_lane_sense[start:c_end])
        ctx_actions.append(traj.action[start:c_end])
        fut_actions.append(traj.action[c_end:f_end])
        fut_obs["raycast"].append(traj.obs_raycast[c_end:f_end])
        fut_obs["ego"].append(traj.obs_ego[c_end:f_end])
        fut_obs["goal"].append(traj.obs_goal[c_end:f_end])
        fut_obs["lane"].append(traj.obs_lane_sense[c_end:f_end])
        fut_reward.append(traj.reward[c_end:f_end])

    def stack_to_tensor(lst: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.stack(lst, axis=0)).to(device)

    ctx_obs_t = {
        "raycast": stack_to_tensor(ctx_obs["raycast"]),
        "ego_state": stack_to_tensor(ctx_obs["ego"]),
        "goal_relative": stack_to_tensor(ctx_obs["goal"]),
        "lane_sense": stack_to_tensor(ctx_obs["lane"]),
    }
    ctx_act_t = stack_to_tensor(ctx_actions)
    fut_act_t = stack_to_tensor(fut_actions)
    fut_rew_t = stack_to_tensor(fut_reward)
    fut_obs_t = {
        "raycast": stack_to_tensor(fut_obs["raycast"]),
        "ego_state": stack_to_tensor(fut_obs["ego"]),
        "goal_relative": stack_to_tensor(fut_obs["goal"]),
        "lane_sense": stack_to_tensor(fut_obs["lane"]),
    }

    out = model.imagine_from(ctx_obs_t, ctx_act_t, fut_act_t)
    recon_dict = cast(dict[str, torch.Tensor], out["recon"])
    reward_pred = cast(torch.Tensor, out["reward_pred"])
    if model.cfg.use_symlog_reward:
        reward_pred = symexp(reward_pred)
    # MSE per step, averaged over components and batch
    recon_err = []
    for k in ("raycast", "ego_state", "goal_relative", "lane_sense"):
        diff = (recon_dict[k] - fut_obs_t[k]).pow(2).mean(dim=(0, 2))  # (H,)
        recon_err.append(diff)
    recon_per_step = torch.stack(recon_err).mean(dim=0)
    reward_per_step = (reward_pred - fut_rew_t).pow(2).mean(dim=0)

    return {
        "recon": recon_per_step.cpu().numpy().astype(np.float32),
        "reward": reward_per_step.cpu().numpy().astype(np.float32),
        "n_used": np.array(len(chosen)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, default=Path("runs/wm_data"))
    parser.add_argument("--ctx-len", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--episodes-per-scenario", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    cfg = RSSMConfig(**ckpt["rssm_config"])
    device = torch.device(args.device)
    model = WorldModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    replay = WMReplay.from_directory(args.replay_dir)
    by_scen = _episodes_by_scenario(replay)
    out_dir = args.checkpoint.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eval] checkpoint={args.checkpoint}, ctx_len={args.ctx_len}, "
          f"horizon={args.horizon}")
    metrics: dict[str, dict[str, Any]] = {}
    fig, ax = plt.subplots(figsize=(9, 5))
    horizon_x = np.arange(1, args.horizon + 1)

    for scen in sorted(by_scen):
        result = _eval_scenario(
            model,
            replay,
            by_scen[scen],
            ctx_len=args.ctx_len,
            horizon=args.horizon,
            n_episodes=args.episodes_per_scenario,
            device=device,
        )
        n_used = int(result["n_used"])
        recon = result["recon"]
        reward = result["reward"]
        metrics[scen] = {
            "n_episodes_used": n_used,
            "recon_mse_step1": float(recon[0]),
            "recon_mse_step10": float(recon[min(9, args.horizon - 1)]),
            "recon_mse_step_last": float(recon[-1]),
            "reward_mse_step_last": float(reward[-1]),
            "recon_per_step": [float(x) for x in recon.tolist()],
        }
        if n_used > 0:
            ax.plot(horizon_x, recon, label=f"{scen} (n={n_used})")
        print(
            f"  {scen:<22} n={n_used:>2}  "
            f"recon @1={recon[0]:.4f}  @10={recon[min(9, args.horizon - 1)]:.4f}  "
            f"@{args.horizon}={recon[-1]:.4f}"
        )

    ax.set_xlabel("imagination horizon (steps after burn-in)")
    ax.set_ylabel("recon MSE (averaged over obs components)")
    ax.set_title(
        f"Imagination divergence per scenario\n"
        f"(ctx_len={args.ctx_len}, horizon={args.horizon})"
    )
    ax.set_yscale("log")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "imagination_error_per_scenario.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"\n[eval] plot saved: {plot_path}")

    metrics_path = out_dir / "metrics.yaml"
    metrics_path.write_text(
        yaml.safe_dump(metrics, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    print(f"[eval] metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()
