"""Phase 7 — first eval of trained skills on the Sejong city-road route.

Runs each ITS link as a single episode with the chosen selector + the 7
frozen 4-key PPO skills. Reports arrival rate, mean reward, and per-link
outcomes so we can see *which segments* the trained policies fail on.

Output:
    runs/04_phase5_ppo_curved_4key/sejong_eval_<selector>.yaml
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from src.agent.skills import (
    LearnedSelector,
    PPOPolicyAgent,
    RuleBasedSelector,
    ScenarioSkill,
    SkillLibrary,
    SkillRunner,
    SkillSelector,
    SafetyShieldConfig,
    TTCSafetyShield,
)
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS
from src.env.scenarios.sejong import list_sejong_links, make_sejong_link_scenario
from src.training.cls_metric import CLSCollector, CLSResult, aggregate_cls

CKPT_ROOT = Path("runs/04_phase5_ppo_curved_4key")
CKPT_ROOT_NB = Path("runs/08_phase7_realistic_lidar")


def build_library(
    ckpt_suffix: str = "curved_v2_baseline",
    ckpt_root: Path = CKPT_ROOT,
) -> SkillLibrary:
    lib = SkillLibrary()
    for name in SCENARIOS:
        # Skip the _extended variants; they share weights with the base
        # scenario when serving as a SkillLibrary entry.
        if name.endswith("_extended"):
            continue
        ckpt = ckpt_root / f"{name}_{ckpt_suffix}" / "best_model.zip"
        if not ckpt.exists():
            continue
        agent = PPOPolicyAgent.from_checkpoint(ckpt, deterministic=True)
        lib.register(ScenarioSkill(name, agent))
    return lib


# Original v2 selector (trained 04/learned_selector_v2) was learned over the
# 7 base skills. The Phase 7-D selector_nb_v2 includes narrow_road (8-class).
# Pick the right skill_names list by inspecting the selector's input shape.
SEVEN_SKILLS = [
    "lane_follow",
    "cruise_control",
    "static_avoidance",
    "lane_change",
    "overtaking",
    "sudden_brake_ahead",
    "cut_in",
]
EIGHT_SKILLS = SEVEN_SKILLS + ["narrow_road"]


def _detect_selector_skill_names(ckpt_path: Path) -> list[str]:
    from stable_baselines3 import PPO

    model = PPO.load(ckpt_path, device="cpu")
    obs_dim = int(model.observation_space.shape[0])
    # obs_dim = K * 41 + n_skills, K = 10 frames
    n_skills = obs_dim - 10 * 41
    if n_skills == 7:
        return SEVEN_SKILLS
    if n_skills == 8:
        return EIGHT_SKILLS
    raise ValueError(
        f"can't detect selector skill count from obs_dim={obs_dim}; "
        "expected 417 (7) or 418 (8)"
    )


def make_selector(kind: str, library: SkillLibrary) -> SkillSelector:
    if kind == "rule":
        return RuleBasedSelector()
    skill_names = _detect_selector_skill_names(Path(kind))
    return LearnedSelector.from_checkpoint(
        Path(kind),
        skill_names=skill_names,
        deterministic=True,
    )


def eval_one(
    runner: SkillRunner,
    link_idx: int,
    seed: int,
    library: SkillLibrary,
    include_road_boundary: bool = True,
    safety_shield: TTCSafetyShield | None = None,
) -> dict[str, object]:
    sc = make_sejong_link_scenario(
        link_idx, seed=seed, include_road_boundary=include_road_boundary
    )
    speed_limit_mps = sc.speed_limit_mps or 0.0
    # Phase 7-A retrofit: narrow_road policy is dedicated to 1-lane city roads.
    # The trained selectors are 7-class so they can't pick it; route 1-lane
    # links to narrow_road directly and reserve the selector for 2+ lane links.
    bypass_selector = sc.road.n_lanes == 1 and "narrow_road" in library
    env = DrivingEnv(sc)
    obs, info = env.reset(seed=seed)
    runner.reset()
    skill_counts: Counter[str] = Counter()
    ep_reward = 0.0
    steps = 0
    arrived = False
    collided = False
    off_road = False
    terminated = truncated = False
    last_info: dict = {}
    speed_violation_steps = 0
    sum_over_pct = 0.0
    shield_interventions = 0
    shield_reasons: Counter[str] = Counter()
    cls = CLSCollector(dt=1.0 / sc.policy_frequency)
    if safety_shield is not None:
        safety_shield.reset()
    if bypass_selector:
        skill = library.get("narrow_road")
        skill.reset()
    while not (terminated or truncated):
        if bypass_selector:
            action = skill.act(obs)
            active = "narrow_road"
        else:
            action, active = runner.act(obs)
        if safety_shield is not None:
            dec = safety_shield.filter(obs, action)
            action = dec.action
            if dec.intervened:
                shield_interventions += 1
                shield_reasons[dec.reason] += 1
        skill_counts[active] += 1
        obs, r, terminated, truncated, last_info = env.step(action)
        ep_reward += float(r)
        steps += 1
        if last_info.get("speed_violation", 0.0) > 0:
            speed_violation_steps += 1
            sum_over_pct += float(last_info.get("speed_over_limit_pct", 0.0))
        cls.step(obs, last_info)
    cls_result = cls.finalize()
    term = last_info.get("termination", "")
    arrived = term == "arrived"
    collided = term == "collision"
    off_road = term == "off_road"
    env.close()
    return {
        "link_idx": link_idx,
        "scenario": sc.name,
        "length_m": sc.road.length,
        "lanes": sc.road.n_lanes,
        "speed_limit_mps": float(speed_limit_mps),
        "steps": steps,
        "reward": ep_reward,
        "arrived": arrived,
        "collided": collided,
        "off_road": off_road,
        "speed_violation_steps": speed_violation_steps,
        "speed_violation_pct": round(100 * speed_violation_steps / max(steps, 1), 1),
        "mean_over_limit_pct": round(sum_over_pct / max(speed_violation_steps, 1), 1) if speed_violation_steps else 0.0,
        "shield_interventions": shield_interventions,
        "shield_intervention_pct": round(100 * shield_interventions / max(steps, 1), 1),
        "shield_reasons": dict(shield_reasons),
        "skill_dispatch_pct": {
            k: round(100 * v / max(steps, 1), 1)
            for k, v in skill_counts.most_common()
        },
        "cls": cls_result.to_dict(),
        "_cls_obj": cls_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selector",
        default="rule",
        help="'rule' or path to a LearnedSelector .zip",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default=None, help="output filename suffix")
    parser.add_argument(
        "--no-road-boundary",
        action="store_true",
        help="raycast no longer hits the road-edge walls (closer to real "
        "LIDAR on city roads)",
    )
    parser.add_argument(
        "--ckpt-suffix",
        default="curved_v2_baseline",
        help="checkpoint dir suffix (default boundary-trained; use 'nb_v1' "
        "after no-boundary retrain)",
    )
    parser.add_argument(
        "--ckpt-root",
        type=Path,
        default=CKPT_ROOT,
        help="checkpoint root dir (default 04; use 08 for nb_v1 etc.)",
    )
    parser.add_argument(
        "--safety-shield",
        action="store_true",
        help="wrap policy actions with TTCSafetyShield hard safety filter",
    )
    parser.add_argument(
        "--shield-mode",
        choices=["static", "relative"],
        default="static",
        help="TTC mode for --safety-shield (default: static)",
    )
    args = parser.parse_args()

    lib = build_library(ckpt_suffix=args.ckpt_suffix, ckpt_root=args.ckpt_root)
    print(f"Library: {len(lib)} skills loaded from suffix={args.ckpt_suffix}")
    selector = make_selector(args.selector, lib)
    runner = SkillRunner(lib, selector)
    shield = (
        TTCSafetyShield(SafetyShieldConfig(mode=args.shield_mode))
        if args.safety_shield
        else None
    )
    if shield is not None:
        print(f"SafetyShield: ENABLED ({shield.config})")

    links = list_sejong_links()
    print(f"Evaluating {len(links)} merged links with selector={args.selector}")
    print(f"{'idx':>3} {'len':>6} {'lanes':>5} {'spd_kph':>7}  {'steps':>6} {'reward':>9}  {'arrived':>7}  {'spd_viol':>9}  {'top skills'}")
    print("-" * 110)
    rows = []
    arrivals = 0
    collisions = 0
    off_roads = 0
    total_reward = 0.0
    for idx in range(len(links)):
        out = eval_one(
            runner,
            idx,
            seed=args.seed + idx,
            library=lib,
            include_road_boundary=not args.no_road_boundary,
            safety_shield=shield,
        )
        rows.append(out)
        if out["arrived"]:
            arrivals += 1
        if out["collided"]:
            collisions += 1
        if out["off_road"]:
            off_roads += 1
        total_reward += float(out["reward"])
        top_skills = ", ".join(
            f"{k}:{v}%" for k, v in list(out["skill_dispatch_pct"].items())[:3]
        )
        flag = "OK" if out["arrived"] else ("collide" if out["collided"] else ("off-road" if out["off_road"] else "timeout"))
        spd = links[idx]["max_spd_kph"]
        viol = f"{out['speed_violation_pct']:.0f}%@+{out['mean_over_limit_pct']:.0f}%"
        print(
            f"{idx:>3} {out['length_m']:>6.0f} {out['lanes']:>5} {spd:>7}  "
            f"{out['steps']:>6} {out['reward']:>9.2f}  {flag:>7}  {viol:>9}  {top_skills}"
        )

    total_steps = sum(int(r["steps"]) for r in rows)
    total_viol_steps = sum(int(r["speed_violation_steps"]) for r in rows)
    total_shield_steps = sum(int(r["shield_interventions"]) for r in rows)
    cls_results: list[CLSResult] = [r.pop("_cls_obj") for r in rows]
    cls_agg = aggregate_cls(cls_results)
    summary = {
        "selector": args.selector,
        "safety_shield": bool(args.safety_shield),
        "shield_mode": args.shield_mode if args.safety_shield else None,
        "n_links": len(links),
        "arrivals": arrivals,
        "collisions": collisions,
        "off_roads": off_roads,
        "arrival_rate_pct": round(100 * arrivals / len(links), 1),
        "mean_reward": total_reward / len(links),
        "total_reward": total_reward,
        "speed_violation_pct_overall": round(
            100 * total_viol_steps / max(total_steps, 1), 1
        ),
        "shield_intervention_pct_overall": round(
            100 * total_shield_steps / max(total_steps, 1), 1
        ),
        "cls": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cls_agg.items()},
        "results": rows,
    }
    label = args.label or (
        "rule" if args.selector == "rule" else Path(args.selector).parent.name
    )
    out_path = CKPT_ROOT / f"sejong_eval_{label}.yaml"
    out_path.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
    print(
        f"\nSummary: arrived {arrivals}/{len(links)} ({summary['arrival_rate_pct']}%), "
        f"collided {collisions}, off-road {off_roads}, "
        f"mean reward {summary['mean_reward']:.2f}, "
        f"speed_violation {summary['speed_violation_pct_overall']:.1f}% of all steps"
    )
    print(
        f"CLS: route_completion={cls_agg['route_completion_mean']:.3f} "
        f"ttc_p10_mean={cls_agg['ttc_p10_mean']:.2f}s "
        f"jerk_rms_mean={cls_agg['jerk_rms_mean']:.2f}m/s^3 "
        f"cls_score={cls_agg['cls_score_mean']:.3f} "
        f"cls_routing_quality={cls_agg['cls_routing_quality_mean']:.3f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
