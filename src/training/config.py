"""Pydantic config schemas for training entry points."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.env.types import HighwayEnvConfig


class PPOConfig(BaseModel):
    """Hyperparameters and runtime settings for PPO training.

    Loaded from YAML; reward weights and other tunables stay out of code per
    CLAUDE.md §5.5.
    """

    model_config = ConfigDict(extra="forbid")

    env: HighwayEnvConfig = HighwayEnvConfig()
    n_envs: int = Field(4, gt=0)

    total_timesteps: int = Field(50_000, gt=0)
    learning_rate: float = Field(3.0e-4, gt=0)
    n_steps: int = Field(1024, gt=0)
    batch_size: int = Field(64, gt=0)
    n_epochs: int = Field(10, gt=0)
    gamma: float = Field(0.99, ge=0, le=1)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    clip_range: float = Field(0.2, gt=0)
    ent_coef: float = Field(0.01, ge=0)
    vf_coef: float = Field(0.5, ge=0)
    max_grad_norm: float = Field(0.5, gt=0)

    run_name: str = "highway_ppo"
    log_dir: Path = Path("runs")
    save_freq: int = Field(10_000, gt=0)
    eval_freq: int = Field(5_000, gt=0)
    eval_episodes: int = Field(5, gt=0)

    seed: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"

    @property
    def run_dir(self) -> Path:
        return self.log_dir / self.run_name
