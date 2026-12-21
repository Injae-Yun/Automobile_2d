"""RSSM (Recurrent State-Space Model) — Phase 4 iter 3.

Dreamer-style RSSM with Gaussian latent ``z_t`` and deterministic ``h_t``::

    h_t = GRUCell([z_{t-1}, a_{t-1}], h_{t-1})
    p(z_t | h_t)              prior          (used for imagination)
    q(z_t | h_t, e_t)         posterior      (used during observation)
    e_t = encoder(obs_t)
    feat_t = [h_t, z_t]
    obs_hat_t = decoder(feat_t)
    reward_t  = reward_head(feat_t)
    cont_t    = sigmoid(continue_head(feat_t))    (1 - done)

Per the architecture decision the WM is shared across all 7 scenarios; the
encoder accepts the project's Dict observation directly so sequences from any
scenario can be batched together.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.functional import softmax

from src.agent.world_model.types import RSSMConfig


def _mlp(in_dim: int, hidden: int, n_layers: int, out_dim: int) -> nn.Sequential:
    """``n_layers`` total Linear layers with SiLU between every pair."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    layers: list[nn.Module] = []
    last = in_dim
    for _ in range(n_layers - 1):
        layers.extend([nn.Linear(last, hidden), nn.SiLU()])
        last = hidden
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """Concatenated MLP encoder for the project's Dict observation."""

    def __init__(self, cfg: RSSMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = nn.Sequential(
            nn.Linear(cfg.obs_total_dim, cfg.mlp_hidden),
            nn.SiLU(),
            nn.Linear(cfg.mlp_hidden, cfg.embed_dim),
            nn.SiLU(),
        )

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        x = torch.cat(
            [
                obs["raycast"],
                obs["ego_state"],
                obs["goal_relative"],
                obs["lane_sense"],
            ],
            dim=-1,
        )
        out: Tensor = self.net(x)
        return out


class RSSMCore(nn.Module):
    """Prior, posterior, and recurrent dynamics around a GRU cell."""

    MIN_STD: float = 0.1

    def __init__(self, cfg: RSSMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.cell = nn.GRUCell(cfg.stoch_dim + cfg.action_dim, cfg.deter_dim)
        # Discrete latent emits raw logits (one head); Gaussian emits mean+std.
        prior_out = cfg.stoch_dim if cfg.use_discrete_latent else 2 * cfg.stoch_dim
        post_out = prior_out
        self.prior_net = _mlp(
            cfg.deter_dim, cfg.mlp_hidden, cfg.mlp_layers, prior_out
        )
        self.post_net = _mlp(
            cfg.deter_dim + cfg.embed_dim,
            cfg.mlp_hidden,
            cfg.mlp_layers,
            post_out,
        )

    def _split_dist(self, params: Tensor) -> tuple[Tensor, Tensor]:
        mean, raw_std = params.chunk(2, dim=-1)
        std = torch.nn.functional.softplus(raw_std) + self.MIN_STD
        return mean, std

    def _sample_discrete(self, logits_flat: Tensor) -> tuple[Tensor, Tensor]:
        """Straight-through one-hot sample.

        ``logits_flat``: ``(..., G*C)``. Returns:
            sample_flat: ``(..., G*C)`` — one-hot per group, gradient flows
                through softmax probs (DreamerV3 straight-through).
            logits_grouped: ``(..., G, C)`` — same logits reshaped for KL.
        """
        cfg = self.cfg
        G, C = cfg.discrete_groups, cfg.discrete_classes
        leading = logits_flat.shape[:-1]
        grouped = logits_flat.reshape(*leading, G, C)
        probs = softmax(grouped, dim=-1)
        # Argmax one-hot, gradient routed through probs (straight-through).
        idx = probs.argmax(dim=-1, keepdim=True)
        one_hot = torch.zeros_like(probs).scatter_(-1, idx, 1.0)
        sample = one_hot + probs - probs.detach()
        return sample.reshape(*leading, G * C), grouped

    def initial_state(self, batch_size: int, device: torch.device) -> dict[str, Tensor]:
        return {
            "h": torch.zeros(batch_size, self.cfg.deter_dim, device=device),
            "z": torch.zeros(batch_size, self.cfg.stoch_dim, device=device),
        }

    def _advance_h(self, prev: dict[str, Tensor], action: Tensor) -> Tensor:
        """h_{t+1} = GRU([z_t, a_t], h_t)."""
        cell_in = torch.cat([prev["z"], action], dim=-1)
        return self.cell(cell_in, prev["h"])

    def observe(
        self,
        action_seq: Tensor,
        embed_seq: Tensor,
        init_state: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Roll the posterior over a length-T sequence.

        ``action_seq``: ``(B, T, action_dim)`` — action *taken at* time t.
        ``embed_seq``:  ``(B, T, embed_dim)`` — encoded observation *at* time t.

        Returns dict with stacked ``(B, T, ·)`` tensors. For Gaussian latent:
        h, z, prior_mean, prior_std, post_mean, post_std. For discrete latent:
        h, z, prior_logits, post_logits — both ``(B, T, G, C)``.
        """
        if self.cfg.use_discrete_latent:
            return self._observe_discrete(action_seq, embed_seq, init_state)
        batch, t_steps, _ = action_seq.shape
        state = (
            init_state
            if init_state is not None
            else self.initial_state(batch, action_seq.device)
        )
        h_list, z_list = [], []
        prior_m, prior_s = [], []
        post_m, post_s = [], []
        for t in range(t_steps):
            new_h = self._advance_h(state, action_seq[:, t])
            p_mean, p_std = self._split_dist(self.prior_net(new_h))
            post_in = torch.cat([new_h, embed_seq[:, t]], dim=-1)
            q_mean, q_std = self._split_dist(self.post_net(post_in))
            new_z = q_mean + q_std * torch.randn_like(q_mean)
            state = {"h": new_h, "z": new_z}
            h_list.append(new_h)
            z_list.append(new_z)
            prior_m.append(p_mean)
            prior_s.append(p_std)
            post_m.append(q_mean)
            post_s.append(q_std)
        return {
            "h": torch.stack(h_list, dim=1),
            "z": torch.stack(z_list, dim=1),
            "prior_mean": torch.stack(prior_m, dim=1),
            "prior_std": torch.stack(prior_s, dim=1),
            "post_mean": torch.stack(post_m, dim=1),
            "post_std": torch.stack(post_s, dim=1),
        }

    def _observe_discrete(
        self,
        action_seq: Tensor,
        embed_seq: Tensor,
        init_state: dict[str, Tensor] | None,
    ) -> dict[str, Tensor]:
        batch, t_steps, _ = action_seq.shape
        state = (
            init_state
            if init_state is not None
            else self.initial_state(batch, action_seq.device)
        )
        h_list, z_list = [], []
        prior_logits_list, post_logits_list = [], []
        for t in range(t_steps):
            new_h = self._advance_h(state, action_seq[:, t])
            _, prior_grouped = self._sample_discrete(self.prior_net(new_h))
            post_flat, post_grouped = self._sample_discrete(
                self.post_net(torch.cat([new_h, embed_seq[:, t]], dim=-1))
            )
            new_z = post_flat
            state = {"h": new_h, "z": new_z}
            h_list.append(new_h)
            z_list.append(new_z)
            prior_logits_list.append(prior_grouped)
            post_logits_list.append(post_grouped)
        return {
            "h": torch.stack(h_list, dim=1),
            "z": torch.stack(z_list, dim=1),
            "prior_logits": torch.stack(prior_logits_list, dim=1),
            "post_logits": torch.stack(post_logits_list, dim=1),
        }

    def imagine(
        self, action_seq: Tensor, init_state: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Open-loop rollout using only the prior (no observations).

        Returns ``(B, T, ·)`` tensors. Gaussian: h, z, prior_mean, prior_std.
        Discrete: h, z, prior_logits ``(B, T, G, C)``.
        """
        if self.cfg.use_discrete_latent:
            return self._imagine_discrete(action_seq, init_state)
        batch, t_steps, _ = action_seq.shape
        state = init_state
        h_list, z_list, prior_m, prior_s = [], [], [], []
        for t in range(t_steps):
            new_h = self._advance_h(state, action_seq[:, t])
            p_mean, p_std = self._split_dist(self.prior_net(new_h))
            new_z = p_mean + p_std * torch.randn_like(p_mean)
            state = {"h": new_h, "z": new_z}
            h_list.append(new_h)
            z_list.append(new_z)
            prior_m.append(p_mean)
            prior_s.append(p_std)
        return {
            "h": torch.stack(h_list, dim=1),
            "z": torch.stack(z_list, dim=1),
            "prior_mean": torch.stack(prior_m, dim=1),
            "prior_std": torch.stack(prior_s, dim=1),
        }

    def _imagine_discrete(
        self, action_seq: Tensor, init_state: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        batch, t_steps, _ = action_seq.shape
        state = init_state
        h_list, z_list, prior_logits_list = [], [], []
        for t in range(t_steps):
            new_h = self._advance_h(state, action_seq[:, t])
            prior_flat, prior_grouped = self._sample_discrete(self.prior_net(new_h))
            new_z = prior_flat
            state = {"h": new_h, "z": new_z}
            h_list.append(new_h)
            z_list.append(new_z)
            prior_logits_list.append(prior_grouped)
        return {
            "h": torch.stack(h_list, dim=1),
            "z": torch.stack(z_list, dim=1),
            "prior_logits": torch.stack(prior_logits_list, dim=1),
        }


class Decoder(nn.Module):
    """Per-component reconstruction heads (Gaussian, unit-var → MSE later)."""

    def __init__(self, cfg: RSSMConfig) -> None:
        super().__init__()
        self.raycast_head = _mlp(
            cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, cfg.obs_raycast_dim
        )
        self.ego_head = _mlp(
            cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, cfg.obs_ego_dim
        )
        self.goal_head = _mlp(
            cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, cfg.obs_goal_dim
        )
        self.lane_sense_head = _mlp(
            cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, cfg.obs_lane_sense_dim
        )

    def forward(self, feat: Tensor) -> dict[str, Tensor]:
        return {
            "raycast": self.raycast_head(feat),
            "ego_state": self.ego_head(feat),
            "goal_relative": self.goal_head(feat),
            "lane_sense": self.lane_sense_head(feat),
        }


class RewardHead(nn.Module):
    def __init__(self, cfg: RSSMConfig) -> None:
        super().__init__()
        self.net = _mlp(cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, 1)

    def forward(self, feat: Tensor) -> Tensor:
        out: Tensor = self.net(feat)
        return out.squeeze(-1)


class ContinueHead(nn.Module):
    """Returns *logits*; BCE-with-logits is applied in the trainer."""

    def __init__(self, cfg: RSSMConfig) -> None:
        super().__init__()
        self.net = _mlp(cfg.feat_dim, cfg.mlp_hidden, cfg.mlp_layers, 1)

    def forward(self, feat: Tensor) -> Tensor:
        out: Tensor = self.net(feat)
        return out.squeeze(-1)


def bicycle_prior_step(
    ego_norm: Tensor,
    action: Tensor,
    cfg: RSSMConfig,
) -> Tensor:
    """Differentiable 1-step kinematic bicycle prior on normalized ego_state.

    ``ego_norm`` layout (matches ``src/env/sensors.py::ego_state_vector``):
        ``[v_norm, sin(θ), cos(θ), δ_norm, lane_offset_norm, speed_limit_norm]``
    Only ``(v, sinθ, cosθ, δ)`` are propagated by physics; remaining channels
    (``lane_offset_norm``, ``speed_limit_norm``) persist for the residual head
    to correct.
    """
    a_delta = action[..., 0].clamp(-1.0, 1.0)
    a_thr = action[..., 1].clamp(0.0, 1.0)
    a_brk = action[..., 2].clamp(0.0, 1.0)

    v = ego_norm[..., 0] * cfg.physics_max_speed
    theta = torch.atan2(ego_norm[..., 1], ego_norm[..., 2])
    delta = ego_norm[..., 3] * cfg.physics_max_steer_angle
    dt = cfg.physics_dt

    delta_next = (delta + a_delta * cfg.physics_max_steer_rate * dt).clamp(
        -cfg.physics_max_steer_angle, cfg.physics_max_steer_angle
    )
    accel = (
        cfg.physics_throttle_force * a_thr
        - cfg.physics_brake_force * a_brk
        - cfg.physics_drag_coeff * v * v
    )
    v_next = (v + accel * dt).clamp(0.0, cfg.physics_max_speed)
    l_eff = cfg.physics_wheelbase + cfg.physics_understeer_k * v * v
    theta_next = theta + (v / l_eff) * torch.tan(delta) * dt

    parts = [
        (v_next / cfg.physics_max_speed).clamp(-1.0, 1.0),
        torch.sin(theta_next),
        torch.cos(theta_next),
        (delta_next / cfg.physics_max_steer_angle).clamp(-1.0, 1.0),
    ]
    if ego_norm.shape[-1] > 4:
        return torch.cat([torch.stack(parts, dim=-1), ego_norm[..., 4:]], dim=-1)
    return torch.stack(parts, dim=-1)


class WorldModel(nn.Module):
    """Top-level container: encoder + RSSM core + decoder + reward + continue."""

    def __init__(self, cfg: RSSMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.rssm = RSSMCore(cfg)
        self.decoder = Decoder(cfg)
        self.reward_head = RewardHead(cfg)
        self.continue_head = ContinueHead(cfg)

    def forward(
        self,
        obs_seq: dict[str, Tensor],
        action_seq: Tensor,
        init_state: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        """One full observation pass over a length-T sequence.

        Returns dict with: ``h, z, prior_mean, prior_std, post_mean, post_std``,
        ``feat = [h | z]`` ``(B, T, feat_dim)``, ``recon`` (dict of decoded obs),
        ``reward_pred`` ``(B, T)``, ``continue_logits`` ``(B, T)``.
        """
        embed_seq = self.encoder(obs_seq)
        rollout = self.rssm.observe(action_seq, embed_seq, init_state=init_state)
        feat = torch.cat([rollout["h"], rollout["z"]], dim=-1)
        recon = self.decoder(feat)
        if self.cfg.physics_prior:
            ego_seq = obs_seq["ego_state"]
            ego_prior = ego_seq.clone()
            if ego_seq.shape[1] > 1:
                ego_prior[:, 1:] = bicycle_prior_step(
                    ego_seq[:, :-1], action_seq[:, :-1], self.cfg
                )
            recon["ego_state"] = ego_prior + recon["ego_state"]
        return {
            **rollout,
            "feat": feat,
            "recon": recon,
            "reward_pred": self.reward_head(feat),
            "continue_logits": self.continue_head(feat),
        }

    def imagine_from(
        self,
        ctx_obs: dict[str, Tensor],
        ctx_actions: Tensor,
        future_actions: Tensor,
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        """Burn in over ``ctx_obs`` + ``ctx_actions`` (length C), then open-loop
        imagine for ``future_actions`` (length H). Returns the imagined feat,
        recon obs, reward, and continue logits, all of shape ``(B, H, ·)``.

        Used for diagnostics — given real observations for the first C steps,
        how well does the model predict the next H without further obs?
        """
        with torch.no_grad():
            embed_ctx = self.encoder(ctx_obs)
            obs_rollout = self.rssm.observe(ctx_actions, embed_ctx)
            init_state = {
                "h": obs_rollout["h"][:, -1],
                "z": obs_rollout["z"][:, -1],
            }
            imag = self.rssm.imagine(future_actions, init_state)
            feat = torch.cat([imag["h"], imag["z"]], dim=-1)
            recon = self.decoder(feat)
            if self.cfg.physics_prior:
                cur_ego = ctx_obs["ego_state"][:, -1]
                ego_preds = []
                horizon = future_actions.shape[1]
                for t in range(horizon):
                    prior_ego = bicycle_prior_step(cur_ego, future_actions[:, t], self.cfg)
                    pred_ego = prior_ego + recon["ego_state"][:, t]
                    ego_preds.append(pred_ego)
                    cur_ego = pred_ego
                recon["ego_state"] = torch.stack(ego_preds, dim=1)
            return {
                "feat": feat,
                "recon": recon,
                "reward_pred": self.reward_head(feat),
                "continue_logits": self.continue_head(feat),
            }
