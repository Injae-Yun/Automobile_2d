"""Pydantic config for Dreamer-style joint training (Phase 5)."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from src.agent.policy import ActorCriticConfig
from src.env.scenarios.registry import SCENARIOS


class DreamerTrainConfig(BaseModel):
    """Per-scenario Dreamer training settings.

    A single shared World Model checkpoint is consumed; one Actor + Critic pair
    is trained per scenario. Run multiple times with different
    ``scenario_name`` to populate the skill library.
    """

    model_config = ConfigDict(extra="forbid")

    # Required pointers
    wm_checkpoint: Path = Field(
        Path("runs/wm_train/wm_v3/model.pt"),
        description="trained WorldModel checkpoint to freeze",
    )
    replay_dir: Path = Field(
        Path("runs/wm_data"),
        description="root that contains <scenario>/*.npz; only the chosen "
        "scenario's NPZs are loaded for training",
    )
    scenario_name: str = Field(
        "lane_follow", description="which DrivingEnv scenario to train on"
    )

    # Architecture (feat_dim is filled in from WM at runtime so don't set
    # action_dim/feat_dim here; that's overwritten on load).
    actor_critic: ActorCriticConfig = ActorCriticConfig(feat_dim=464)

    # Imagination geometry
    burn_in_length: int = Field(
        20, gt=1, description="real-data steps used to seed the RSSM"
    )
    imagination_horizon: int = Field(
        15, gt=1, description="H step actor rollout inside the prior dynamics"
    )

    # Discount + λ
    gamma: float = Field(0.99, gt=0, le=1.0)
    lam: float = Field(0.95, ge=0.0, le=1.0)

    # Optimizer
    actor_lr: float = Field(8e-5, gt=0)
    critic_lr: float = Field(8e-5, gt=0)
    weight_decay: float = Field(1e-6, ge=0)
    grad_clip: float = Field(100.0, gt=0)
    entropy_coef: float = Field(
        1e-3,
        ge=0.0,
        description="bonus on raw-Gaussian entropy proxy via -log_prob.mean()",
    )

    # Schedule
    total_steps: int = Field(5000, gt=0)
    batch_size: int = Field(32, gt=0)
    log_every: int = Field(100, gt=0)
    ckpt_every: int = Field(1000, gt=0)

    # Output
    output_dir: Path = Field(Path("runs/dreamer"))
    run_name: str | None = None  # defaults to scenario_name on load
    device: str = "cpu"
    seed: int = 42

    @property
    def run_dir(self) -> Path:
        name = self.run_name or self.scenario_name
        return self.output_dir / name

    @model_validator(mode="after")
    def _check_scenario(self) -> Self:
        if self.scenario_name not in SCENARIOS:
            raise ValueError(
                f"unknown scenario_name: {self.scenario_name!r}; "
                f"choices = {sorted(SCENARIOS)}"
            )
        return self
