"""Loss-component unit tests."""
from __future__ import annotations

import torch

from src.agent.world_model.losses import (
    balanced_categorical_kl_loss,
    balanced_kl_loss,
    categorical_kl,
    categorical_kl_loss,
    continue_loss,
    gaussian_kl,
    kl_loss,
    reconstruction_loss,
    reward_loss,
    symexp,
    symlog,
    symlog_reward_loss,
)


def test_gaussian_kl_zero_when_distributions_match() -> None:
    mean = torch.zeros(2, 4, 8)
    std = torch.ones(2, 4, 8)
    out = gaussian_kl(mean, std, mean.clone(), std.clone())
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


def test_gaussian_kl_positive_when_distributions_differ() -> None:
    post_mean = torch.full((2, 4, 8), 0.5)
    post_std = torch.full((2, 4, 8), 0.7)
    prior_mean = torch.zeros(2, 4, 8)
    prior_std = torch.ones(2, 4, 8)
    out = gaussian_kl(post_mean, post_std, prior_mean, prior_std)
    assert (out > 0).all()


def test_kl_loss_clamped_at_free_nats() -> None:
    mean = torch.zeros(4, 8, 16)
    std = torch.ones(4, 8, 16)
    # post == prior → raw KL = 0; loss must equal free_nats
    loss = kl_loss(mean, std, mean.clone(), std.clone(), free_nats=2.5)
    assert loss.item() == 2.5


def test_reconstruction_loss_zero_when_recon_matches_target() -> None:
    target = {
        "raycast": torch.rand(2, 5, 28),
        "ego_state": torch.rand(2, 5, 5),
        "goal_relative": torch.rand(2, 5, 3),
        "lane_sense": torch.rand(2, 5, 5),
    }
    recon = {k: v.clone() for k, v in target.items()}
    loss = reconstruction_loss(recon, target)
    assert loss.item() == 0.0


def test_reward_loss_is_mse() -> None:
    pred = torch.zeros(4, 8)
    tgt = torch.ones(4, 8)
    assert reward_loss(pred, tgt).item() == 1.0


def test_continue_loss_low_when_logits_match_done_pattern() -> None:
    """Large positive logits → continue=1 → matches done=False."""
    done = torch.zeros(2, 8, dtype=torch.bool)
    big_pos = torch.full((2, 8), 10.0)
    loss_match = continue_loss(big_pos, done)
    big_neg = torch.full((2, 8), -10.0)
    loss_mismatch = continue_loss(big_neg, done)
    assert loss_match.item() < loss_mismatch.item()


def test_symlog_symexp_round_trip() -> None:
    x = torch.tensor([-100.0, -1.0, 0.0, 1.0, 100.0])
    assert torch.allclose(symexp(symlog(x)), x, atol=1e-5)


def test_symlog_compresses_large_values() -> None:
    big = torch.tensor([1000.0])
    small = torch.tensor([1.0])
    # symlog(1000) ≈ log(1001) ≈ 6.9, symlog(1) ≈ log(2) ≈ 0.69
    # ratio collapses from 1000× to ~10×
    assert (symlog(big) / symlog(small)).item() < 12.0


def test_symlog_reward_loss_zero_at_match() -> None:
    target = torch.tensor([10.0, -5.0, 0.0, 100.0])
    pred = symlog(target)
    assert symlog_reward_loss(pred, target).item() == 0.0


def test_balanced_kl_loss_clamped_at_free_nats() -> None:
    mean = torch.zeros(4, 8, 16)
    std = torch.ones(4, 8, 16)
    # post == prior → both KL terms = 0; both clamped to free_nats; sum = free_nats
    loss = balanced_kl_loss(
        mean, std, mean.clone(), std.clone(), free_nats=1.0, alpha=0.8
    )
    assert torch.isclose(loss, torch.tensor(1.0), atol=1e-6)


def test_balanced_kl_loss_alpha_weights_post_term() -> None:
    """alpha=1.0 → only post-side gradient contributes."""
    post_mean = torch.full((2, 4, 8), 0.5, requires_grad=True)
    post_std = torch.full((2, 4, 8), 0.7, requires_grad=True)
    prior_mean = torch.zeros(2, 4, 8, requires_grad=True)
    prior_std = torch.ones(2, 4, 8, requires_grad=True)
    loss = balanced_kl_loss(
        post_mean, post_std, prior_mean, prior_std, free_nats=0.0, alpha=1.0
    )
    loss.backward()
    # alpha=1.0 means prior-side term has weight 0, but its inputs are also
    # detached. Prior tensors should have zero gradient.
    assert prior_mean.grad is None or torch.allclose(
        prior_mean.grad, torch.zeros_like(prior_mean)
    )
    assert post_mean.grad is not None and (post_mean.grad.abs() > 0).any()


# ----- Categorical KL (Stage 2) ----------------------------------------------

def test_categorical_kl_zero_when_logits_match() -> None:
    """Identical logits → KL ≈ 0 (uniform mixture leaves a tiny residual)."""
    logits = torch.randn(2, 4, 32, 32)
    out = categorical_kl(logits, logits.clone(), uniform_mix=0.01)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-5)


def test_categorical_kl_positive_when_distributions_differ() -> None:
    post = torch.randn(2, 4, 32, 32)
    prior = torch.randn(2, 4, 32, 32)
    out = categorical_kl(post, prior)
    assert (out > 0).all()


def test_categorical_kl_loss_clamped_at_free_nats() -> None:
    logits = torch.randn(2, 4, 32, 32)
    loss = categorical_kl_loss(logits, logits.clone(), free_nats=2.5)
    assert loss.item() == 2.5


def test_balanced_categorical_kl_loss_runs() -> None:
    post = torch.randn(2, 4, 32, 32, requires_grad=True)
    prior = torch.randn(2, 4, 32, 32, requires_grad=True)
    loss = balanced_categorical_kl_loss(post, prior, free_nats=0.0, alpha=0.8)
    assert torch.isfinite(loss)
    loss.backward()
    assert post.grad is not None
    assert prior.grad is not None


def test_categorical_kl_sums_over_groups() -> None:
    """Per-group KL should be additive across the G axis."""
    G, C = 4, 8
    post = torch.randn(G, C)
    prior = torch.randn(G, C)
    total = categorical_kl(post, prior).item()
    per_group = sum(
        categorical_kl(post[i : i + 1], prior[i : i + 1]).item() for i in range(G)
    )
    assert abs(total - per_group) < 1e-5
