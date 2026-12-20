"""λ-return computation for Dreamer-style joint training (Phase 5 iter 2).

Given an imagined trajectory of length H, the λ-return at step t mixes a
1-step bootstrap (V_{t+1}) with the full Monte-Carlo return:

    G_t = r_t + γ · c_t · ((1 - λ) · V_{t+1} + λ · G_{t+1})

with terminal bootstrap ``G_H = V_H``. ``c_t`` is the continue probability
from the WM's continue head (sigmoid of logits)."""
from __future__ import annotations

import torch
from torch import Tensor


def lambda_return(
    rewards: Tensor,
    values_next: Tensor,
    continues: Tensor,
    bootstrap: Tensor,
    gamma: float,
    lam: float,
) -> Tensor:
    """λ-returns over an imagined horizon.

    Shapes (all per imagined step ``t = 0..H-1``):
        rewards      : ``(B, H)`` predicted reward at step ``t+1``
        values_next  : ``(B, H)`` ``V(feat_{t+1})`` (next-state value)
        continues    : ``(B, H)`` continue probability ``c_{t+1}``
        bootstrap    : ``(B,)``   value at step ``H+1`` to terminate the recursion

    Returns ``(B, H)`` with ``G_t`` at index ``t``.
    """
    if not (rewards.shape == values_next.shape == continues.shape):
        raise ValueError(
            "rewards, values_next, continues must share shape (B, H); got "
            f"{rewards.shape}, {values_next.shape}, {continues.shape}"
        )
    horizon = rewards.shape[1]
    g_next = bootstrap
    out: list[Tensor] = []
    for t in range(horizon - 1, -1, -1):
        g_t = rewards[:, t] + gamma * continues[:, t] * (
            (1.0 - lam) * values_next[:, t] + lam * g_next
        )
        out.append(g_t)
        g_next = g_t
    return torch.stack(list(reversed(out)), dim=1)
