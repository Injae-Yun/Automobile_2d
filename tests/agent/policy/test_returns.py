"""λ-return correctness on analytically-solvable cases."""
from __future__ import annotations

import pytest
import torch

from src.agent.policy import lambda_return


def test_lambda_return_lambda_zero_equals_one_step_td() -> None:
    """λ=0 → G_t = r_t + γ·c_t·V_{t+1} (pure TD(0))."""
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    values_next = torch.tensor([[10.0, 20.0, 30.0]])
    continues = torch.ones_like(rewards)
    bootstrap = torch.tensor([0.0])  # ignored when lambda=0 (still in last term but multiplied 0)
    out = lambda_return(rewards, values_next, continues, bootstrap, gamma=1.0, lam=0.0)
    expected = rewards + values_next  # γ=1, c=1
    torch.testing.assert_close(out, expected)


def test_lambda_return_lambda_one_equals_full_monte_carlo() -> None:
    """λ=1, γ=1, c=1 → G_t = sum r_{t..H-1} + bootstrap."""
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    values_next = torch.tensor([[10.0, 20.0, 30.0]])  # ignored at λ=1
    continues = torch.ones_like(rewards)
    bootstrap = torch.tensor([100.0])
    out = lambda_return(rewards, values_next, continues, bootstrap, gamma=1.0, lam=1.0)
    # G_2 = r_2 + 1*1*(0*V + 1*B) = 3 + 100 = 103
    # G_1 = r_1 + 1*1*(0*V + 1*G_2) = 2 + 103 = 105
    # G_0 = r_0 + 1*1*(0*V + 1*G_1) = 1 + 105 = 106
    expected = torch.tensor([[106.0, 105.0, 103.0]])
    torch.testing.assert_close(out, expected)


def test_lambda_return_continue_zero_terminates_propagation() -> None:
    """c=0 stops the recursion; G_t collapses to r_t."""
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    values_next = torch.zeros_like(rewards)
    continues = torch.zeros_like(rewards)
    bootstrap = torch.tensor([999.0])
    out = lambda_return(rewards, values_next, continues, bootstrap, gamma=1.0, lam=0.5)
    torch.testing.assert_close(out, rewards)


def test_lambda_return_gamma_zero_collapses_to_immediate_reward() -> None:
    rewards = torch.tensor([[5.0, 4.0]])
    values_next = torch.tensor([[100.0, 200.0]])
    continues = torch.ones_like(rewards)
    bootstrap = torch.tensor([0.0])
    out = lambda_return(rewards, values_next, continues, bootstrap, gamma=0.0, lam=0.5)
    torch.testing.assert_close(out, rewards)


def test_lambda_return_shape_validation() -> None:
    bad_next = torch.zeros(1, 4)  # wrong horizon
    with pytest.raises(ValueError):
        lambda_return(
            rewards=torch.zeros(1, 3),
            values_next=bad_next,
            continues=torch.ones(1, 3),
            bootstrap=torch.zeros(1),
            gamma=0.99,
            lam=0.95,
        )


def test_lambda_return_general_shape_and_grad() -> None:
    rewards = torch.randn(4, 8, requires_grad=True)
    values_next = torch.randn(4, 8, requires_grad=True)
    continues = torch.sigmoid(torch.randn(4, 8))
    bootstrap = torch.randn(4)
    out = lambda_return(rewards, values_next, continues, bootstrap, gamma=0.99, lam=0.95)
    assert out.shape == (4, 8)
    out.sum().backward()
    assert rewards.grad is not None
    assert values_next.grad is not None
