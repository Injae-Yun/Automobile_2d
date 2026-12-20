"""World Model training loop (Phase 4 iter 4).

Reads NPZ episodes produced by ``scripts/collect_wm_data.py``, samples
fixed-length sequence batches, runs RSSM forward, computes the four-component
loss (recon + reward + continue + KL with free-nats clip) and updates with
AdamW. TensorBoard logs land under ``run_dir``.

Per the Phase 4 architecture decision the model is *unified* across all 7
scenarios — the replay loader picks up every NPZ under ``replay_dir`` and the
sampler weights episodes by length, so longer scenarios contribute more
windows. Per-scenario diagnostics are deferred to iter 5 (eval notebook).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard.writer import SummaryWriter

from src.agent.world_model import (
    SequenceSampler,
    WMReplay,
    WorldModel,
)
from src.agent.world_model.losses import (
    balanced_categorical_kl_loss,
    balanced_kl_loss,
    categorical_kl_loss,
    continue_loss,
    kl_loss,
    reconstruction_loss,
    reward_loss,
    symlog_reward_loss,
)
from src.training.wm_config import WMTrainConfig


def _batch_to_torch(
    batch_np: dict[str, np.ndarray], device: torch.device
) -> dict[str, Any]:
    """Convert numpy batch into torch tensors on the target device."""
    obs_seq = {
        "raycast": torch.from_numpy(batch_np["obs_raycast"]).to(device),
        "ego_state": torch.from_numpy(batch_np["obs_ego"]).to(device),
        "goal_relative": torch.from_numpy(batch_np["obs_goal"]).to(device),
        "lane_sense": torch.from_numpy(batch_np["obs_lane_sense"]).to(device),
    }
    return {
        "obs_seq": obs_seq,
        "action_seq": torch.from_numpy(batch_np["action"]).to(device),
        "reward": torch.from_numpy(batch_np["reward"]).to(device),
        "done": torch.from_numpy(batch_np["done"]).to(device),
    }


def _compute_loss(
    out: dict[str, Any], batch: dict[str, Any], cfg: WMTrainConfig
) -> dict[str, torch.Tensor]:
    rec = reconstruction_loss(out["recon"], batch["obs_seq"])
    if cfg.rssm.use_symlog_reward:
        rew = symlog_reward_loss(out["reward_pred"], batch["reward"])
    else:
        rew = reward_loss(out["reward_pred"], batch["reward"])
    cont = continue_loss(
        out["continue_logits"], batch["done"], done_weight=cfg.rssm.continue_done_weight
    )
    if cfg.rssm.use_discrete_latent:
        if cfg.rssm.use_balanced_kl:
            kl = balanced_categorical_kl_loss(
                out["post_logits"],
                out["prior_logits"],
                free_nats=cfg.rssm.free_nats,
                alpha=cfg.rssm.kl_alpha,
                uniform_mix=cfg.rssm.discrete_uniform_mix,
            )
        else:
            kl = categorical_kl_loss(
                out["post_logits"],
                out["prior_logits"],
                cfg.rssm.free_nats,
                uniform_mix=cfg.rssm.discrete_uniform_mix,
            )
    elif cfg.rssm.use_balanced_kl:
        kl = balanced_kl_loss(
            out["post_mean"],
            out["post_std"],
            out["prior_mean"],
            out["prior_std"],
            free_nats=cfg.rssm.free_nats,
            alpha=cfg.rssm.kl_alpha,
        )
    else:
        kl = kl_loss(
            out["post_mean"],
            out["post_std"],
            out["prior_mean"],
            out["prior_std"],
            cfg.rssm.free_nats,
        )
    total = (
        cfg.rssm.recon_weight * rec
        + cfg.rssm.reward_weight * rew
        + cfg.rssm.continue_weight * cont
        + cfg.rssm.kl_weight * kl
    )
    return {"total": total, "recon": rec, "reward": rew, "continue": cont, "kl": kl}


def train_world_model(cfg: WMTrainConfig) -> Path:
    """Run training loop; returns the path of the final checkpoint."""
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)

    replay = WMReplay.from_directory(cfg.replay_dir)
    sampler = SequenceSampler(
        replay, cfg.rssm.sequence_length, rng=np.random.default_rng(cfg.seed)
    )
    print(
        f"[wm] {len(replay)} episodes, {replay.total_steps()} steps, "
        f"per-scenario={replay.per_scenario_counts()}"
    )

    model = WorldModel(cfg.rssm).to(device)
    optim = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    writer = SummaryWriter(log_dir=str(cfg.run_dir / "tb"))
    last_ckpt = cfg.run_dir / "model.pt"

    t0 = time.time()
    for step in range(1, cfg.total_steps + 1):
        batch_np = sampler.sample_batch(cfg.rssm.batch_size)
        batch = _batch_to_torch(batch_np, device)
        out = model(batch["obs_seq"], batch["action_seq"])
        losses = _compute_loss(out, batch, cfg)

        optim.zero_grad(set_to_none=True)
        losses["total"].backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optim.step()

        if step % cfg.log_every == 0 or step == 1:
            elapsed = time.time() - t0
            rate = step / max(elapsed, 1e-6)
            scalars = {k: float(v.detach().cpu()) for k, v in losses.items()}
            for k, val in scalars.items():
                writer.add_scalar(f"loss/{k}", val, step)
            writer.add_scalar("time/steps_per_s", rate, step)
            print(
                f"[wm] step {step:>6}/{cfg.total_steps}  "
                f"total={scalars['total']:.3f}  "
                f"recon={scalars['recon']:.3f}  "
                f"reward={scalars['reward']:.3f}  "
                f"cont={scalars['continue']:.3f}  "
                f"kl={scalars['kl']:.3f}  "
                f"({rate:.1f} steps/s)"
            )

        if step % cfg.ckpt_every == 0 or step == cfg.total_steps:
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optim_state_dict": optim.state_dict(),
                    "rssm_config": cfg.rssm.model_dump(),
                },
                last_ckpt,
            )

    writer.close()
    print(f"[wm] done in {time.time() - t0:.0f}s, checkpoint: {last_ckpt}")
    return last_ckpt
