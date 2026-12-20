"""Pydantic config schemas for training entry points."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from src.env.scenarios.types import RewardWeights
from src.env.types import HighwayEnvConfig, VehicleParams

if TYPE_CHECKING:
    from src.env.scenarios.types import ScenarioConfig


class HumanControl(BaseModel):
    """Keyboard-playback knobs (used by ``scripts/play_human.py``).

    Lives in PPOConfig so a single experiment YAML covers training, eval, and
    manual driving for the same scenario/dynamics.
    """

    model_config = ConfigDict(extra="forbid")

    steer_scale: float = Field(
        0.2,
        ge=0.0,
        le=1.0,
        description="multiplier on A/D keyboard steer command (0..1)",
    )
    auto_center_steering: bool = Field(
        True,
        description="when no steer key is pressed, push δ back toward 0",
    )


class PPOConfig(BaseModel):
    """Hyperparameters and runtime settings for PPO training.

    Backend selection:
        - ``scenario_name`` set → self-built ``DrivingEnv`` + MultiInputPolicy
          (Phase 2.4+, the project's primary path).
        - ``scenario_name`` is ``None`` → highway-env wrapper + MlpPolicy
          (Phase 1 baseline; preserved for back-compat / curve comparison).

    Reward weights flow (CLAUDE.md §5.5):
        ``configs/rewards/<scenario>.yaml`` → scenario default
        ``self.reward_weights``           → partial override (any subset of fields)
        ``self.resolve_reward_weights()`` → fully merged + validated RewardWeights
    """

    model_config = ConfigDict(extra="forbid")

    env: HighwayEnvConfig = HighwayEnvConfig()  # used iff scenario_name is None
    scenario_name: str | None = None
    reward_weights: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Partial override of the scenario's default reward weights. Any "
            "subset of RewardWeights fields. Only valid in scenario mode."
        ),
    )
    vehicle_params: VehicleParams = VehicleParams()
    human_control: HumanControl = HumanControl()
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

    include_road_boundary: bool = Field(
        True,
        description=(
            "If False, raycast no longer hits the road-edge walls — closer to "
            "real LIDAR on city roads where curbs/sidewalks fall below the beam. "
            "Phase 7 retrofit; default True keeps prior trained policies' "
            "training distribution unchanged."
        ),
    )
    sensor_noise_std: float = Field(
        0.0,
        ge=0.0,
        description=(
            "Gaussian std (in normalized beam units, 0..1) added to every "
            "raycast reading at training time. Mimics LIDAR range jitter."
        ),
    )
    sensor_dropout_prob: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Per-beam probability the reading is replaced with 1.0 (max_range, "
            "no-hit). Mimics random dropouts on dark / proximate surfaces."
        ),
    )
    speed_limit_mps: float | None = Field(
        None,
        description=(
            "Phase 8.2: per-scenario speed limit (m/s). When set, DrivingEnv "
            "applies the rewards.speed_limit penalty to v > speed_limit_mps "
            "and surfaces speed_violation flags in info."
        ),
    )
    speed_limit_range: tuple[float, float] | None = Field(
        None,
        description=(
            "Phase 8.2-v2: per-episode random speed-limit range (m/s). "
            "DrivingEnv resamples the active limit on every reset within this "
            "range and exposes it via ``ego_state[5]`` so a single policy "
            "learns to track variable limits. Overrides speed_limit_mps."
        ),
    )
    start_speed_from_limit: bool = Field(
        False,
        description=(
            "Phase 8.2-v2 iter 2: when True, DrivingEnv overrides the "
            "scenario's fixed start.v with ``U(0.3, 0.7) * active_limit`` so "
            "low-limit episodes actually spawn at low speed and the policy "
            "experiences the limit from t=0."
        ),
    )

    @model_validator(mode="after")
    def _check_scenario_known(self) -> Self:
        if self.scenario_name is not None:
            # Local import to avoid pulling SCENARIOS at module-import time.
            from src.env.scenarios.registry import SCENARIOS

            if self.scenario_name not in SCENARIOS:
                raise ValueError(
                    f"unknown scenario_name {self.scenario_name!r}; "
                    f"choose from {sorted(SCENARIOS)}"
                )
        return self

    @model_validator(mode="after")
    def _check_reward_weights(self) -> Self:
        if not self.reward_weights:
            return self
        if self.scenario_name is None:
            raise ValueError(
                "reward_weights override only applies when scenario_name is set"
            )
        valid = set(RewardWeights.model_fields.keys())
        bad = set(self.reward_weights) - valid
        if bad:
            raise ValueError(
                f"unknown reward_weights keys: {sorted(bad)}; "
                f"valid keys are {sorted(valid)}"
            )
        return self

    @property
    def is_scenario_mode(self) -> bool:
        return self.scenario_name is not None

    @property
    def run_dir(self) -> Path:
        return self.log_dir / self.run_name

    def resolve_reward_weights(self) -> RewardWeights | None:
        """Final merged ``RewardWeights`` for scenario mode (None otherwise).

        Reads ``configs/rewards/<scenario>.yaml`` for the baseline, then
        layers ``self.reward_weights`` on top. Always re-validates via the
        Pydantic model.
        """
        if not self.is_scenario_mode:
            return None
        from src.env.scenarios.rewards import load_default_rewards

        assert self.scenario_name is not None
        defaults = load_default_rewards(self.scenario_name)
        if not self.reward_weights:
            return defaults
        merged = {**defaults.model_dump(), **self.reward_weights}
        return RewardWeights.model_validate(merged)

    def resolve_scenario(self) -> ScenarioConfig:
        """Build the final ScenarioConfig with overrides applied."""
        if not self.is_scenario_mode:
            raise ValueError(
                "resolve_scenario() is only valid in scenario mode "
                "(scenario_name is set)"
            )
        from src.env.scenarios.registry import make_scenario

        assert self.scenario_name is not None
        sc = make_scenario(self.scenario_name)
        if self.reward_weights:
            resolved = self.resolve_reward_weights()
            assert resolved is not None
            sc = sc.model_copy(update={"rewards": resolved})
        if self.speed_limit_mps is not None and self.speed_limit_mps > 0:
            sc = sc.model_copy(update={"speed_limit_mps": float(self.speed_limit_mps)})
        if self.speed_limit_range is not None:
            lo, hi = self.speed_limit_range
            if not (0.0 < lo < hi):
                raise ValueError(
                    f"speed_limit_range must satisfy 0 < lo < hi, got {self.speed_limit_range}"
                )
            sc = sc.model_copy(update={"speed_limit_range": (float(lo), float(hi))})
        if self.start_speed_from_limit:
            sc = sc.model_copy(update={"start_speed_from_limit": True})
        needs_suite_override = (
            not self.include_road_boundary
            or self.sensor_noise_std > 0.0
            or self.sensor_dropout_prob > 0.0
        )
        if needs_suite_override:
            from src.env.sensors import default_adas_suite

            base_suite = sc.sensor_suite or default_adas_suite()
            sc = sc.model_copy(
                update={
                    "sensor_suite": base_suite.model_copy(
                        update={
                            "include_road_boundary": self.include_road_boundary,
                            "range_noise_std": self.sensor_noise_std,
                            "dropout_prob": self.sensor_dropout_prob,
                        }
                    )
                }
            )
        return sc
