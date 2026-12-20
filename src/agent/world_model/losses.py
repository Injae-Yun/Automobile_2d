"""Loss components for RSSM training (Phase 4 iter 4 + Phase 8.1 DreamerV3 bits)."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.functional import (
    binary_cross_entropy_with_logits,
    mse_loss,
    softmax,
)

__all__ = [
    "balanced_categorical_kl_loss",
    "balanced_kl_loss",
    "categorical_kl",
    "categorical_kl_loss",
    "continue_loss",
    "gaussian_kl",
    "kl_loss",
    "reconstruction_loss",
    "reward_loss",
    "symlog",
    "symexp",
    "symlog_reward_loss",
]


# ----- DreamerV3 helpers (Phase 8.1) -----------------------------------------

def symlog(x: Tensor) -> Tensor:
    """DreamerV3 symlog transform: signed log compresses heavy-tailed rewards.

    ``symlog(x) = sign(x) * log(|x| + 1)``  →  inverse via :func:`symexp`.
    """
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)


def symexp(x: Tensor) -> Tensor:
    """Inverse of :func:`symlog`."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


def symlog_reward_loss(predicted: Tensor, target: Tensor) -> Tensor:
    """MSE in symlog space — reduces gradient blow-up on rare large rewards
    (e.g. arrival bonus +10 vs. step rewards <2). The reward head therefore
    predicts ``symlog(r)``; downstream consumers apply :func:`symexp` to
    recover the real-scale reward.
    """
    return mse_loss(predicted, symlog(target))


def balanced_kl_loss(
    post_mean: Tensor,
    post_std: Tensor,
    prior_mean: Tensor,
    prior_std: Tensor,
    *,
    free_nats: float,
    alpha: float = 0.2,
) -> Tensor:
    """DreamerV3 KL balancing: split KL into a *representation* term (post
    tracking the prior, weight ``alpha``) and a *dynamics* term (prior
    tracking the post, weight ``1 - alpha``).

    DreamerV3 paper Eq. 6 sets β_rep=0.1 and β_dyn=0.5 (ratio 1:5), i.e. the
    prior is pushed toward the post much more aggressively than vice versa.
    Mapped onto this single-α convention that's ``alpha = 0.1/(0.1+0.5) ≈
    0.17``; we default to ``0.2`` for a round number close to the paper.
    Higher alpha (>0.5) encourages posterior collapse — z stops carrying
    information beyond what's already in h.

    Implementation note: for each term the *other* side is ``.detach()``-ed so
    gradients only flow into the intended distribution.
    """
    kl_post = gaussian_kl(
        post_mean, post_std, prior_mean.detach(), prior_std.detach()
    ).sum(dim=-1).mean().clamp(min=free_nats)
    kl_prior = gaussian_kl(
        post_mean.detach(), post_std.detach(), prior_mean, prior_std
    ).sum(dim=-1).mean().clamp(min=free_nats)
    return alpha * kl_post + (1.0 - alpha) * kl_prior


def gaussian_kl(
    post_mean: Tensor, post_std: Tensor, prior_mean: Tensor, prior_std: Tensor
) -> Tensor:
    """KL(N(post_mean, post_std²) || N(prior_mean, prior_std²)) per element.

    Output keeps the input shape; sum over the last (stoch_dim) axis to get
    a per-timestep KL.
    """
    var_p = prior_std.pow(2)
    var_q = post_std.pow(2)
    return 0.5 * (
        (var_q + (post_mean - prior_mean).pow(2)) / var_p
        + torch.log(var_p) - torch.log(var_q)
        - 1.0
    )


def kl_loss(
    post_mean: Tensor,
    post_std: Tensor,
    prior_mean: Tensor,
    prior_std: Tensor,
    free_nats: float,
) -> Tensor:
    """Per-step KL summed over stoch_dim, mean over batch+time, clamped to
    ``free_nats`` from below (Dreamer free-nats trick)."""
    kl_per_step = gaussian_kl(post_mean, post_std, prior_mean, prior_std).sum(dim=-1)
    return kl_per_step.mean().clamp(min=free_nats)


# ----- DreamerV3 categorical latent (Phase 8.1 Stage 2) ----------------------

def categorical_kl(
    post_logits: Tensor,
    prior_logits: Tensor,
    *,
    uniform_mix: float = 0.01,
) -> Tensor:
    """KL(post || prior) summed over the G categorical groups.

    ``post_logits`` / ``prior_logits``: ``(..., G, C)`` where the last two
    axes are (groups, classes). Returns ``(...)`` — the leading axes (batch,
    time) are preserved.

    Both posteriors and priors are mixed with a uniform distribution
    (DreamerV3 ``uniform_mix=0.01``) before computing log-probs, which
    prevents collapse to a degenerate one-hot prior that has zero density on
    the posterior sample.
    """
    classes = post_logits.shape[-1]
    post_p = (1.0 - uniform_mix) * softmax(post_logits, dim=-1) + uniform_mix / classes
    prior_p = (1.0 - uniform_mix) * softmax(prior_logits, dim=-1) + uniform_mix / classes
    kl_per_group = (post_p * (torch.log(post_p) - torch.log(prior_p))).sum(dim=-1)
    return kl_per_group.sum(dim=-1)


def categorical_kl_loss(
    post_logits: Tensor,
    prior_logits: Tensor,
    free_nats: float,
    *,
    uniform_mix: float = 0.01,
) -> Tensor:
    """Mean over batch+time of summed categorical KL, clamped at ``free_nats``."""
    return (
        categorical_kl(post_logits, prior_logits, uniform_mix=uniform_mix)
        .mean()
        .clamp(min=free_nats)
    )


def balanced_categorical_kl_loss(
    post_logits: Tensor,
    prior_logits: Tensor,
    *,
    free_nats: float,
    alpha: float = 0.2,
    uniform_mix: float = 0.01,
) -> Tensor:
    """DreamerV3 KL α-balancing for categorical latent — same structure as
    :func:`balanced_kl_loss` but on the categorical KL. Default ``alpha=0.2``
    matches DreamerV3's β_rep=0.1, β_dyn=0.5 ratio."""
    kl_post = (
        categorical_kl(post_logits, prior_logits.detach(), uniform_mix=uniform_mix)
        .mean()
        .clamp(min=free_nats)
    )
    kl_prior = (
        categorical_kl(post_logits.detach(), prior_logits, uniform_mix=uniform_mix)
        .mean()
        .clamp(min=free_nats)
    )
    return alpha * kl_post + (1.0 - alpha) * kl_prior


_RECON_KEYS: tuple[str, ...] = ("raycast", "ego_state", "goal_relative", "lane_sense")


def reconstruction_loss(
    recon: dict[str, Tensor], target: dict[str, Tensor]
) -> Tensor:
    """Sum of MSE over the four observation components (raycast / ego_state /
    goal_relative / lane_sense)."""
    parts = [mse_loss(recon[k], target[k]) for k in _RECON_KEYS]
    return torch.stack(parts).sum()


def reward_loss(predicted: Tensor, target: Tensor) -> Tensor:
    return mse_loss(predicted, target)


def continue_loss(
    logits: Tensor,
    done: Tensor,
    done_weight: float = 1.0,
) -> Tensor:
    """BCE-with-logits where target = 1 - done (probability of *continuing*).

    ``done_weight`` is an extra multiplier applied per-element when
    ``done == True``. The naive (uniform) BCE collapses to "always predict
    continue" because done frequencies are <1%; setting ``done_weight`` to e.g.
    50–200 makes a missed terminal step cost as much as 50–200 correct
    continuing predictions, which forces the model to actually identify
    off-road / collision endings.
    """
    target = (1.0 - done.float())
    per_elem = binary_cross_entropy_with_logits(logits, target, reduction="none")
    if done_weight == 1.0:
        return per_elem.mean()
    weights = torch.where(
        done,
        torch.full_like(per_elem, float(done_weight)),
        torch.ones_like(per_elem),
    )
    return (weights * per_elem).mean()
