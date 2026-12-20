"""Dreamer-style joint training loop (Phase 5 iter 2).

Per-scenario Actor + Critic trained inside a frozen World Model's imagination.
Per the Phase 4 architecture decision the WM is shared (one checkpoint, all
scenarios) while policies stay per-scenario.

Pipeline per optimizer step:
    1. Sample real sequences for this scenario (length ``burn_in_length``).
    2. With WM frozen, encode + observe to obtain a posterior state at the
       *last* burn-in step → batch of init RSSM states.
    3. ``imagine_with_actor``: roll the actor forward ``imagination_horizon``
       steps using the WM's prior dynamics. Gradients flow through the actor's
       reparameterized samples (and through the GRU + heads which are frozen).
    4. Compute λ-returns from imagined rewards / continues / critic values.
    5. Critic loss = MSE(V(feat), λ-return.detach()).
       Actor loss  = -λ-return.mean() (REINFORCE via reparameterization).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard.writer import SummaryWriter

from src.agent.policy import Actor, ActorCriticConfig, Critic, lambda_return
from src.agent.world_model import (
    RSSMConfig,
    SequenceSampler,
    WMReplay,
    WorldModel,
)
from src.training.dreamer_config import DreamerTrainConfig
from src.training.dreamer_imagine import imagine_with_actor


def _batch_to_torch(
    batch_np: dict[str, np.ndarray], device: torch.device
) -> dict[str, Any]:
    obs_seq = {
        "raycast": torch.from_numpy(batch_np["obs_raycast"]).to(device),
        "ego_state": torch.from_numpy(batch_np["obs_ego"]).to(device),
        "goal_relative": torch.from_numpy(batch_np["obs_goal"]).to(device),
        "lane_sense": torch.from_numpy(batch_np["obs_lane_sense"]).to(device),
    }
    return {
        "obs_seq": obs_seq,
        "action_seq": torch.from_numpy(batch_np["action"]).to(device),
    }


def _load_frozen_wm(
    ckpt_path: Path, device: torch.device
) -> tuple[WorldModel, RSSMConfig]:
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
    rssm_cfg = RSSMConfig(**ckpt["rssm_config"])
    wm = WorldModel(rssm_cfg).to(device)
    wm.load_state_dict(ckpt["model_state_dict"])
    wm.eval()
    for p in wm.parameters():
        p.requires_grad = False
    return wm, rssm_cfg


def _encode_init_state(
    wm: WorldModel, batch: dict[str, Any]
) -> dict[str, torch.Tensor]:
    """Run posterior-observe over the burn-in window; return last state."""
    with torch.no_grad():
        embed = wm.encoder(batch["obs_seq"])
        rollout = wm.rssm.observe(batch["action_seq"], embed)
    return {
        "h": rollout["h"][:, -1].detach(),
        "z": rollout["z"][:, -1].detach(),
    }


def train_dreamer(cfg: DreamerTrainConfig) -> Path:
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)

    # Frozen WM
    wm, rssm_cfg = _load_frozen_wm(cfg.wm_checkpoint, device)

    # Actor / Critic with feat_dim derived from the loaded WM
    ac_cfg = ActorCriticConfig(
        feat_dim=rssm_cfg.feat_dim,
        action_dim=rssm_cfg.action_dim,
        mlp_hidden=cfg.actor_critic.mlp_hidden,
        mlp_layers=cfg.actor_critic.mlp_layers,
        min_std=cfg.actor_critic.min_std,
    )
    actor = Actor(ac_cfg).to(device)
    critic = Critic(ac_cfg).to(device)

    # Per-scenario replay
    scen_replay_dir = cfg.replay_dir / cfg.scenario_name
    replay = WMReplay.from_directory(scen_replay_dir)
    sampler = SequenceSampler(
        replay, cfg.burn_in_length, rng=np.random.default_rng(cfg.seed)
    )
    print(
        f"[dreamer:{cfg.scenario_name}] {len(replay)} eps, "
        f"{replay.total_steps()} steps, burn_in={cfg.burn_in_length}, "
        f"H={cfg.imagination_horizon}"
    )

    actor_opt = torch.optim.AdamW(
        actor.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay
    )
    critic_opt = torch.optim.AdamW(
        critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay
    )
    writer = SummaryWriter(log_dir=str(cfg.run_dir / "tb"))
    last_ckpt = cfg.run_dir / "actor_critic.pt"

    t0 = time.time()
    for step in range(1, cfg.total_steps + 1):
        batch_np = sampler.sample_batch(cfg.batch_size)
        batch = _batch_to_torch(batch_np, device)
        init_state = _encode_init_state(wm, batch)

        # Imagine forward (gradients flow through actor + WM heads).
        imag = imagine_with_actor(wm, actor, init_state, cfg.imagination_horizon)
        feats = imag["feat"]                           # (B, H, F)
        rewards = imag["reward_pred"]                  # (B, H)
        continues = torch.sigmoid(imag["continue_logits"])  # (B, H)
        log_probs = imag["log_probs"]                  # (B, H)

        # Critic operates on detached feats so critic_loss never updates actor;
        # values inside λ-return are also detached so the actor objective is
        # purely the imagined reward/continue stream + entropy.
        values = critic(feats.detach())                # (B, H), grad → critic
        bootstrap = values[:, -1].detach()
        targets = lambda_return(
            rewards=rewards,
            values_next=values.detach(),
            continues=continues,
            bootstrap=bootstrap,
            gamma=cfg.gamma,
            lam=cfg.lam,
        )

        critic_loss = (values - targets.detach()).pow(2).mean()
        actor_loss = -targets.mean() - cfg.entropy_coef * (-log_probs).mean()
        total = actor_loss + critic_loss

        actor_opt.zero_grad(set_to_none=True)
        critic_opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip)
        actor_opt.step()
        critic_opt.step()

        if step % cfg.log_every == 0 or step == 1:
            elapsed = time.time() - t0
            rate = step / max(elapsed, 1e-6)
            scalars = {
                "actor": float(actor_loss.detach().cpu()),
                "critic": float(critic_loss.detach().cpu()),
                "imagined_reward_mean": float(rewards.detach().mean().cpu()),
                "lambda_return_mean": float(targets.detach().mean().cpu()),
                "value_mean": float(values.detach().mean().cpu()),
                "log_prob_mean": float(log_probs.detach().mean().cpu()),
            }
            for k, v in scalars.items():
                writer.add_scalar(f"loss/{k}", v, step)
            writer.add_scalar("time/steps_per_s", rate, step)
            print(
                f"[dreamer:{cfg.scenario_name}] step {step:>5}/{cfg.total_steps}  "
                f"actor={scalars['actor']:+.3f}  critic={scalars['critic']:.3f}  "
                f"r_hat={scalars['imagined_reward_mean']:+.3f}  "
                f"lambdaG={scalars['lambda_return_mean']:+.3f}  "
                f"V={scalars['value_mean']:+.3f}  "
                f"({rate:.1f} steps/s)"
            )

        if step % cfg.ckpt_every == 0 or step == cfg.total_steps:
            torch.save(
                {
                    "step": step,
                    "actor_state_dict": actor.state_dict(),
                    "critic_state_dict": critic.state_dict(),
                    "actor_critic_config": ac_cfg.model_dump(),
                    "scenario_name": cfg.scenario_name,
                    "wm_checkpoint": str(cfg.wm_checkpoint),
                },
                last_ckpt,
            )

    writer.close()
    print(
        f"[dreamer:{cfg.scenario_name}] done in {time.time() - t0:.0f}s, "
        f"checkpoint: {last_ckpt}"
    )
    return last_ckpt
