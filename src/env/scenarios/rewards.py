"""Per-scenario default reward weights — sourced from ``configs/rewards/``.

CLAUDE.md §5.5: reward weights live in YAML, not Python. Each scenario has a
sibling YAML keyed by its registry name; ``load_default_rewards(name)`` is the
canonical loader used by the registry and `PPOConfig.resolve_scenario`.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.env.scenarios.types import RewardWeights

# Repo root: this file is src/env/scenarios/rewards.py → 3 levels up to ./
_REPO_ROOT = Path(__file__).resolve().parents[3]
REWARDS_DIR = _REPO_ROOT / "configs" / "rewards"


def load_default_rewards(scenario_name: str) -> RewardWeights:
    """Load the canonical default ``RewardWeights`` for a scenario.

    For Phase 7-A ``_extended`` variants we fall back to the base scenario's
    yaml (e.g. ``lane_follow_extended`` → ``lane_follow.yaml``).

    Raises:
        FileNotFoundError: if neither the requested nor the base yaml exists.
    """
    path = REWARDS_DIR / f"{scenario_name}.yaml"
    if not path.exists() and scenario_name.endswith("_extended"):
        path = REWARDS_DIR / f"{scenario_name.removesuffix('_extended')}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"No default rewards for scenario {scenario_name!r}: expected at "
            f"{path}. Add a YAML with the 7 RewardWeights fields."
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return RewardWeights.model_validate(data)
