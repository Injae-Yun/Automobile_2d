"""RSSMConfig schema and derived properties."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.agent.world_model import RSSMConfig


def test_default_values_match_drivingenv_obs() -> None:
    cfg = RSSMConfig()
    assert cfg.obs_raycast_dim == 28
    assert cfg.obs_ego_dim == 6  # Phase 8.2-v2: ego_state has speed_limit_norm channel
    assert cfg.obs_goal_dim == 3
    assert cfg.obs_lane_sense_dim == 5
    assert cfg.action_dim == 3
    assert cfg.obs_total_dim == 42


def test_feat_dim_equals_deter_plus_stoch() -> None:
    cfg = RSSMConfig(deter_dim=128, stoch_dim=24)
    assert cfg.feat_dim == 152


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        RSSMConfig.model_validate({"unknown_key": 1})


def test_negative_loss_weight_rejected() -> None:
    with pytest.raises(ValidationError):
        RSSMConfig(kl_weight=-0.1)


def test_zero_dim_rejected() -> None:
    with pytest.raises(ValidationError):
        RSSMConfig(deter_dim=0)
    with pytest.raises(ValidationError):
        RSSMConfig(action_dim=0)


def test_sequence_length_must_be_greater_than_one() -> None:
    with pytest.raises(ValidationError):
        RSSMConfig(sequence_length=1)


def test_discrete_latent_requires_consistent_stoch_dim() -> None:
    # 32 groups * 32 classes = 1024 — stoch_dim must match
    with pytest.raises(ValidationError):
        RSSMConfig(use_discrete_latent=True, stoch_dim=64)
    # Correct case: 32*32 = 1024
    cfg = RSSMConfig(use_discrete_latent=True, stoch_dim=1024)
    assert cfg.discrete_groups * cfg.discrete_classes == cfg.stoch_dim
