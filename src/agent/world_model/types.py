"""Pydantic config for the RSSM World Model (Phase 4).

The architecture follows Dreamer-style RSSM (Hafner et al., 2019):

    h_t = f_GRU(h_{t-1}, [z_{t-1}, a_{t-1}])     # deterministic state
    p(z_t | h_t)         = N(prior_mean(h_t), prior_std(h_t))
    q(z_t | h_t, x_t)    = N(post_mean(h_t, e_t), post_std(h_t, e_t))
    e_t = encoder(x_t)
    x̂_t = decoder(h_t, z_t)
    r̂_t = reward_head(h_t, z_t)
    ĉ_t = continue_head(h_t, z_t)        # done = 1 - ĉ_t

Per the Phase 4 architecture decision, this WM is **shared across all 7
scenarios** (one model trained on a mixed replay), while policies remain
per-scenario. See ARCHITECTURE.md and `memory/phase4_arch.md`.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self


class RSSMConfig(BaseModel):
    """Hyperparameters for an RSSM. All sizes are integers; loss weights are
    floats. The defaults roughly match the small Dreamer-V2 setting and are
    suitable for the project's 36-dim Dict observation."""

    model_config = ConfigDict(extra="forbid")

    # Observation / action geometry. Must match `DrivingEnv` at training time;
    # validated on first `forward` so a config mismatch fails loudly.
    obs_raycast_dim: int = Field(28, gt=0)
    obs_ego_dim: int = Field(6, gt=0)
    obs_goal_dim: int = Field(3, gt=0)
    obs_lane_sense_dim: int = Field(5, gt=0)
    action_dim: int = Field(3, gt=0)

    # Latent geometry.
    deter_dim: int = Field(200, gt=0, description="GRU hidden size (h_t)")
    stoch_dim: int = Field(30, gt=0, description="z_t dim (Gaussian)")
    embed_dim: int = Field(200, gt=0, description="encoder output e_t dim")
    mlp_hidden: int = Field(200, gt=0, description="hidden dim for all MLP heads")
    mlp_layers: int = Field(2, ge=1, description="layer count for each MLP head")

    # Loss weights.
    kl_weight: float = Field(1.0, ge=0.0)
    recon_weight: float = Field(1.0, ge=0.0)
    reward_weight: float = Field(1.0, ge=0.0)
    continue_weight: float = Field(1.0, ge=0.0)
    continue_done_weight: float = Field(
        1.0,
        ge=1.0,
        description="per-element multiplier on continue BCE for done=True "
        "steps; raise to 50–200 when terminations are <1% of steps so the "
        "model actually learns to predict them",
    )
    free_nats: float = Field(
        1.0,
        ge=0.0,
        description="KL is clipped from below by this many nats (Dreamer trick)",
    )
    # Phase 8.1 — DreamerV3 minimal upgrade toggles. Default False keeps
    # legacy V2 training bit-identical.
    use_balanced_kl: bool = Field(
        False,
        description="Use DreamerV3 KL α-balancing (post-side α=kl_alpha, "
        "prior-side 1-α). When False, falls back to free-nats KL.",
    )
    kl_alpha: float = Field(
        0.2,
        ge=0.0,
        le=1.0,
        description="Weight on the representation (posterior-side) KL term "
        "when use_balanced_kl=True. DreamerV3 paper uses β_rep=0.1, β_dyn=0.5 "
        "(ratio 1:5) → α≈0.17; default 0.2 rounds for clarity. α>0.5 risks "
        "posterior collapse with categorical latents.",
    )
    use_symlog_reward: bool = Field(
        False,
        description="If True, reward head learns symlog(reward) (DreamerV3 "
        "transform). Downstream consumers must symexp the head output.",
    )
    use_discrete_latent: bool = Field(
        False,
        description="If True, z_t is a flattened one-hot of "
        "discrete_groups categoricals each with discrete_classes classes "
        "(DreamerV3). When True, stoch_dim must equal groups*classes.",
    )
    discrete_groups: int = Field(
        32,
        gt=0,
        description="Number of categorical groups when use_discrete_latent=True.",
    )
    discrete_classes: int = Field(
        32,
        gt=0,
        description="Number of classes per categorical when use_discrete_latent=True.",
    )
    discrete_uniform_mix: float = Field(
        0.01,
        ge=0.0,
        lt=1.0,
        description="DreamerV3 1% uniform mixture for both prior and posterior "
        "(prevents one-hot collapse).",
    )
    # Phase 10 P4 — opt-in differentiable kinematic bicycle physics prior
    # for ego_state (real_AV F4). Default False keeps existing WM identical.
    physics_prior: bool = Field(
        False,
        description="If True, WorldModel predicts next ego_state as "
        "bicycle_prior(ego_t, a_t) + decoder_residual(feat_t).",
    )
    physics_dt: float = Field(0.1, gt=0.0, description="policy step duration (s)")
    physics_wheelbase: float = Field(2.5, gt=0.0, description="L (m)")
    physics_understeer_k: float = Field(0.0, ge=0.0, description="K_us (s²/m)")
    physics_max_speed: float = Field(30.0, gt=0.0, description="m/s normalization")
    physics_max_steer_angle: float = Field(0.610865238, gt=0.0, description="35 deg in rad")
    physics_max_steer_rate: float = Field(1.0, gt=0.0, description="rad/s")
    physics_throttle_force: float = Field(3.5, gt=0.0, description="m/s²")
    physics_brake_force: float = Field(8.0, gt=0.0, description="m/s²")
    physics_drag_coeff: float = Field(0.005, ge=0.0, description="drag coeff")

    # Training.
    sequence_length: int = Field(50, gt=1, description="time steps per replay sequence")
    batch_size: int = Field(32, gt=0)

    @property
    def obs_total_dim(self) -> int:
        """Flat dim of concatenated [raycast, ego, goal, lane_sense] vector."""
        return (
            self.obs_raycast_dim
            + self.obs_ego_dim
            + self.obs_goal_dim
            + self.obs_lane_sense_dim
        )

    @property
    def feat_dim(self) -> int:
        """Concatenated [h_t, z_t] dim used as input to all decoder heads."""
        return self.deter_dim + self.stoch_dim

    @model_validator(mode="after")
    def _check_dims_positive(self) -> Self:
        if self.deter_dim + self.stoch_dim <= 0:
            raise ValueError("deter_dim + stoch_dim must be positive")
        if self.use_discrete_latent:
            expected = self.discrete_groups * self.discrete_classes
            if self.stoch_dim != expected:
                raise ValueError(
                    f"with use_discrete_latent=True, stoch_dim must equal "
                    f"discrete_groups*discrete_classes ({expected}), got "
                    f"{self.stoch_dim}"
                )
        return self
