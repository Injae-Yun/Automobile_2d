"""Phase 4 World Model package — Dreamer-style RSSM.

Public surface: config (`RSSMConfig`), replay (`WMTrajectory`, `WMReplay`,
`SequenceSampler`), and the network module (`WorldModel`, `RSSMCore`,
`Encoder`, `Decoder`, `RewardHead`, `ContinueHead`).
"""
from src.agent.world_model.replay import SequenceSampler, WMReplay, WMTrajectory
from src.agent.world_model.rssm import (
    ContinueHead,
    Decoder,
    Encoder,
    RewardHead,
    RSSMCore,
    WorldModel,
)
from src.agent.world_model.types import RSSMConfig

__all__ = [
    "ContinueHead",
    "Decoder",
    "Encoder",
    "RewardHead",
    "RSSMConfig",
    "RSSMCore",
    "SequenceSampler",
    "WMReplay",
    "WMTrajectory",
    "WorldModel",
]
