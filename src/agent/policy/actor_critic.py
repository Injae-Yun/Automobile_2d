"""Per-scenario continuous-action Actor + state-value Critic (Phase 5 iter 1).

Both networks consume the World Model's ``feat = [h | z]`` (shape
``(..., feat_dim)``) so they live downstream of a *frozen* trained WM during
Dreamer-style joint training. Per the architecture decision (memory:
``phase4_arch.md``) one Actor/Critic pair is trained per scenario; the WM is
shared.

Action geometry matches ``DrivingEnv``:
    [steer ∈ [-1, +1], throttle ∈ [0, 1], brake ∈ [0, 1]]

The actor outputs an unconstrained Normal over a "raw" 3-vector and squashes:
    raw[0] → tanh           (steer)
    raw[1] → 0.5*(tanh + 1) (throttle)
    raw[2] → 0.5*(tanh + 1) (brake)
"""
from __future__ import annotations

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn


class ActorCriticConfig(BaseModel):
    """Hyperparameters shared by Actor and Critic.

    ``feat_dim`` must match the trained WM's ``RSSMConfig.feat_dim`` so the
    networks can consume its ``[h | z]`` output directly.
    """

    model_config = ConfigDict(extra="forbid")

    feat_dim: int = Field(gt=0, description="WM feat (= deter + stoch) dim")
    action_dim: int = Field(3, gt=0)
    mlp_hidden: int = Field(200, gt=0)
    mlp_layers: int = Field(3, ge=1)
    min_std: float = Field(0.1, gt=0, description="softplus floor on action std")


def _mlp(in_dim: int, hidden: int, n_layers: int, out_dim: int) -> nn.Sequential:
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    layers: list[nn.Module] = []
    last = in_dim
    for _ in range(n_layers - 1):
        layers.extend([nn.Linear(last, hidden), nn.SiLU()])
        last = hidden
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


def squash_action(raw: Tensor) -> Tensor:
    """Map an unconstrained 3-vector to ``DrivingEnv``'s action box.

    ``raw`` shape: ``(..., 3)``. Returns same shape with
    ``[steer, throttle, brake]`` in ``[-1, 1] x [0, 1] x [0, 1]``.
    """
    if raw.shape[-1] != 3:
        raise ValueError(f"squash_action expects last dim 3, got {raw.shape[-1]}")
    t = torch.tanh(raw)
    steer = t[..., 0:1]
    throttle = 0.5 * (t[..., 1:2] + 1.0)
    brake = 0.5 * (t[..., 2:3] + 1.0)
    return torch.cat([steer, throttle, brake], dim=-1)


class Actor(nn.Module):
    """Stochastic actor: ``feat → Normal(mean, std)`` over unconstrained raw
    actions; the public ``sample`` / ``deterministic`` methods squash to the
    env's action box."""

    def __init__(self, cfg: ActorCriticConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = _mlp(
            cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, 2 * cfg.action_dim
        )

    def _params(self, feat: Tensor) -> tuple[Tensor, Tensor]:
        params = self.net(feat)
        mean, raw_std = params.chunk(2, dim=-1)
        std = torch.nn.functional.softplus(raw_std) + self.cfg.min_std
        return mean, std

    def sample(self, feat: Tensor) -> tuple[Tensor, Tensor]:
        """Reparameterized stochastic action.

        Returns ``(action, log_prob)`` where ``action`` is in the env box and
        ``log_prob`` is the per-step joint log probability of the *raw*
        Gaussian (the squash correction is omitted for iter 1; revisit when
        the policy gradient becomes the dominant loss in iter 2)."""
        mean, std = self._params(feat)
        eps = torch.randn_like(mean)
        raw = mean + std * eps
        action = squash_action(raw)
        log_prob = (
            -0.5 * ((raw - mean) / std).pow(2)
            - torch.log(std)
            - 0.5 * torch.log(torch.tensor(2.0 * torch.pi, device=feat.device))
        ).sum(dim=-1)
        return action, log_prob

    def deterministic(self, feat: Tensor) -> Tensor:
        """Greedy (mean) action, squashed."""
        mean, _ = self._params(feat)
        return squash_action(mean)


class Critic(nn.Module):
    """State-value V(feat). Returns scalar ``(..., )``."""

    def __init__(self, cfg: ActorCriticConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = _mlp(cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, 1)

    def forward(self, feat: Tensor) -> Tensor:
        out: Tensor = self.net(feat)
        return out.squeeze(-1)
