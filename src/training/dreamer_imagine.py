"""Imagination-rollout helper for Dreamer-style joint training (Phase 5).

Given a *frozen* WM, an Actor, and an initial RSSM state derived from real
observations, roll the actor forward inside the WM's prior dynamics for
``horizon`` steps. Gradients flow through the actor's reparameterized samples
into the GRU and the heads (which are frozen so their weights don't update,
but they still pass gradient).
"""
from __future__ import annotations

import torch
from torch import Tensor

from src.agent.policy import Actor
from src.agent.world_model import WorldModel
from src.agent.world_model.losses import symexp


def imagine_with_actor(
    wm: WorldModel,
    actor: Actor,
    init_state: dict[str, Tensor],
    horizon: int,
) -> dict[str, Tensor]:
    """Roll ``actor`` forward ``horizon`` steps in WM's prior dynamics.

    ``init_state`` carries ``h, z`` of shape ``(B, deter_dim)`` /
    ``(B, stoch_dim)`` — typically the *last* state of a posterior burn-in.

    Returns:
        feat            : ``(B, H, feat_dim)`` ``[h_{t+1} | z_{t+1}]`` (post-action)
        actions         : ``(B, H, action_dim)`` squashed actions taken
        log_probs       : ``(B, H)`` raw-Gaussian log probabilities
        reward_pred     : ``(B, H)`` predicted reward at each imagined feat
        continue_logits : ``(B, H)`` raw logits from continue head
    """
    state = {"h": init_state["h"], "z": init_state["z"]}
    feats: list[Tensor] = []
    actions: list[Tensor] = []
    log_probs: list[Tensor] = []
    for _ in range(horizon):
        feat_now = torch.cat([state["h"], state["z"]], dim=-1)
        action, log_prob = actor.sample(feat_now)
        cell_in = torch.cat([state["z"], action], dim=-1)
        new_h = wm.rssm.cell(cell_in, state["h"])
        prior_params = wm.rssm.prior_net(new_h)
        if wm.cfg.use_discrete_latent:
            new_z, _ = wm.rssm._sample_discrete(prior_params)
        else:
            prior_mean, prior_std = wm.rssm._split_dist(prior_params)
            eps = torch.randn_like(prior_mean)
            new_z = prior_mean + prior_std * eps
        state = {"h": new_h, "z": new_z}
        feats.append(torch.cat([new_h, new_z], dim=-1))
        actions.append(action)
        log_probs.append(log_prob)

    feat_seq = torch.stack(feats, dim=1)
    reward_pred = wm.reward_head(feat_seq)
    if wm.cfg.use_symlog_reward:
        reward_pred = symexp(reward_pred)
    return {
        "feat": feat_seq,
        "actions": torch.stack(actions, dim=1),
        "log_probs": torch.stack(log_probs, dim=1),
        "reward_pred": reward_pred,
        "continue_logits": wm.continue_head(feat_seq),
    }
