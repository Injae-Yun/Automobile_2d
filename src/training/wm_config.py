"""Pydantic config for World Model training entry point (Phase 4 iter 4)."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.agent.world_model import RSSMConfig


class WMTrainConfig(BaseModel):
    """Bundles RSSM hyperparams + training-specific knobs.

    Layout matches PPOConfig: ``run_dir = output_dir / run_name`` is where
    checkpoints + tensorboard logs land.
    """

    model_config = ConfigDict(extra="forbid")

    rssm: RSSMConfig = RSSMConfig()

    # Optimization
    learning_rate: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-6, ge=0)
    grad_clip: float = Field(100.0, gt=0, description="L2 norm clip on all params")

    # Training schedule (counted in optimizer steps, not env steps)
    total_steps: int = Field(10000, gt=0)
    log_every: int = Field(100, gt=0)
    ckpt_every: int = Field(2000, gt=0)

    # Data + output
    replay_dir: Path = Path("runs/wm_data")
    output_dir: Path = Path("runs/wm_train")
    run_name: str = "wm_default"
    device: str = "cpu"
    seed: int = 42

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_name
