"""Central scenario registry — single source of truth for ``--scenario`` flags.

Adding a new scenario:
    1. Drop a ``make_<name>_scenario`` factory in this package (no ``rewards=``).
    2. Register it here under a stable string key.
    3. Add ``configs/rewards/<name>.yaml`` with the 7 RewardWeights fields.
"""
from __future__ import annotations

from collections.abc import Callable

from src.env.scenarios.cruise_control import make_cruise_control_scenario
from src.env.scenarios.cut_in import make_cut_in_scenario
from src.env.scenarios.lane_change import make_lane_change_scenario
from src.env.scenarios.lane_follow import make_lane_follow_scenario
from src.env.scenarios.narrow_road import make_narrow_road_scenario
from src.env.scenarios.overtaking import make_overtaking_scenario
from src.env.scenarios.rewards import load_default_rewards
from src.env.scenarios.static_avoidance import make_static_avoidance_scenario
from src.env.scenarios.sudden_brake_ahead import make_sudden_brake_ahead_scenario
from src.env.scenarios.types import ScenarioConfig

_BASE_SCENARIOS: dict[str, Callable[[], ScenarioConfig]] = {
    "lane_follow": make_lane_follow_scenario,
    "cruise_control": make_cruise_control_scenario,
    "static_avoidance": make_static_avoidance_scenario,
    "lane_change": make_lane_change_scenario,
    "overtaking": make_overtaking_scenario,
    "sudden_brake_ahead": make_sudden_brake_ahead_scenario,
    "cut_in": make_cut_in_scenario,
    "narrow_road": make_narrow_road_scenario,
}

# Phase 7-A "extended" variants: per-episode road length + wider sagitta
# range, to better match ITS-style real-road variation. Built by wrapping
# each base factory; the policy must therefore handle anything from a 80m
# narrow-curve link up to a 600m near-straight one.
_EXT_LENGTH_RANGE = (80.0, 600.0)
_EXT_AMPLITUDE_RANGE = (0.5, 8.0)


def _extend(base: Callable[[], ScenarioConfig]) -> Callable[[], ScenarioConfig]:
    def _maker() -> ScenarioConfig:
        sc = base()
        new_curv = sc.road.curvature.model_copy(
            update={"amplitude_range": _EXT_AMPLITUDE_RANGE}
        )
        new_road = sc.road.model_copy(update={"curvature": new_curv})
        return sc.model_copy(
            update={
                "name": f"{sc.name}_extended",
                "road": new_road,
                "length_range": _EXT_LENGTH_RANGE,
            }
        )
    return _maker


SCENARIOS: dict[str, Callable[[], ScenarioConfig]] = {
    **_BASE_SCENARIOS,
    **{f"{n}_extended": _extend(f) for n, f in _BASE_SCENARIOS.items()},
}


def make_scenario(name: str) -> ScenarioConfig:
    """Build a scenario with its canonical default reward weights applied.

    Topology comes from the Python factory; reward weights come from
    ``configs/rewards/<name>.yaml`` (CLAUDE.md §5.5). For ``_extended``
    variants the base scenario's rewards are reused.
    """
    if name not in SCENARIOS:
        raise ValueError(
            f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}"
        )
    sc = SCENARIOS[name]()
    base_name = name.removesuffix("_extended") if name.endswith("_extended") else name
    rewards = load_default_rewards(base_name)
    return sc.model_copy(update={"rewards": rewards})
