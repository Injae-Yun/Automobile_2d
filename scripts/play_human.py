"""Keyboard-driven episode runner — collects BC trajectory data (PLAN.md §2.6).

Controls:
    W / ↑      throttle
    S / ↓      brake
    A / ←      steer left   (positive δ command)
    D / →      steer right  (negative δ command)
    R          reset (start a new episode; saves the previous one if any steps)
    Q / ESC    quit (saves the current episode)

Configuration sources (CLI > YAML > built-in default):
    --config <yaml>     a PPOConfig YAML; reads scenario_name, human_control,
                        and vehicle_params blocks
    --scenario <name>   override scenario name
    --steer-scale <x>   override keyboard steer scale
    --auto-center / --no-auto-center  override auto-centering

Each session writes a sidecar ``<output_dir>/session_<ts>.yaml`` so the
recorded trajectories are linked to the exact (scenario, human_control,
vehicle_params) used.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pygame
import yaml

from src.data.trajectory import save_trajectory
from src.env.driving_env import DrivingEnv
from src.env.scenarios.registry import SCENARIOS, make_scenario
from src.env.types import VehicleParams
from src.training.config import HumanControl, PPOConfig


def keyboard_action(keys: Any, steer_scale: float = 0.3) -> np.ndarray:
    """Build a 3-D action from currently pressed keys.

    `steer_scale` clamps how aggressively the binary keyboard input translates
    into the [-1, +1] steering-rate command — a full RL action of 1.0 is too
    twitchy for a human driver.
    """
    steer = 0.0
    throttle = 0.0
    brake = 0.0
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        throttle = 1.0
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        brake = 1.0
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        steer = +steer_scale
    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        steer = -steer_scale
    return np.array([steer, throttle, brake], dtype=np.float32)


def auto_center_steering(action: np.ndarray, current_delta: float, max_delta: float) -> None:
    """If no steering key is pressed, push δ back toward 0 proportionally."""
    if action[0] != 0.0:
        return
    if max_delta <= 0:
        return
    correction = float(np.clip(-current_delta / max_delta * 2.0, -0.5, 0.5))
    action[0] = correction


def write_session_sidecar(
    output_dir: Path,
    scenario_name: str,
    human_control: HumanControl,
    vehicle_params: VehicleParams,
    seed: int,
    timestamp: str,
) -> Path:
    """Persist the effective session config next to the trajectory parquets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "scenario_name": scenario_name,
        "human_control": human_control.model_dump(),
        "vehicle_params": vehicle_params.model_dump(),
        "seed": seed,
        "timestamp": timestamp,
    }
    path = output_dir / f"session_{timestamp}.yaml"
    path.write_text(
        yaml.safe_dump(payload, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _load_cfg_if_given(path: Path | None) -> PPOConfig | None:
    if path is None:
        return None
    return PPOConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual driver + trajectory recorder")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="optional PPOConfig YAML for scenario/human_control/vehicle_params",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        choices=sorted(SCENARIOS),
        help="override scenario name (CLI > YAML > 'lane_follow')",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/trajectories")
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--steer-scale",
        type=float,
        default=None,
        help="override keyboard steer scale (CLI > YAML > 0.2)",
    )
    parser.add_argument(
        "--auto-center",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override auto-center behavior (CLI > YAML > True)",
    )
    args = parser.parse_args()

    cfg = _load_cfg_if_given(args.config)

    # Resolve effective values: CLI > YAML > built-in default.
    scenario_name = args.scenario or (cfg.scenario_name if cfg else None) or "lane_follow"
    if scenario_name not in SCENARIOS:
        raise SystemExit(f"unknown scenario {scenario_name!r}")

    yaml_human = cfg.human_control if cfg else HumanControl()
    steer_scale = (
        args.steer_scale if args.steer_scale is not None else yaml_human.steer_scale
    )
    auto_center = (
        args.auto_center
        if args.auto_center is not None
        else yaml_human.auto_center_steering
    )
    effective_human = HumanControl(steer_scale=steer_scale, auto_center_steering=auto_center)

    vehicle_params = cfg.vehicle_params if cfg else VehicleParams()
    seed = args.seed if args.seed is not None else int(time.time())
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    session_path = write_session_sidecar(
        args.output_dir, scenario_name, effective_human, vehicle_params, seed, timestamp
    )
    print(f"[play_human] session config → {session_path}")

    scenario = make_scenario(scenario_name)
    env = DrivingEnv(scenario, vehicle_params=vehicle_params, render_mode="human")
    env.reset(seed=seed)
    env.render()  # init pygame display before any event polling

    rows: list[dict[str, Any]] = []
    episode_id = 0
    saved_paths: list[Path] = []
    running = True

    print(
        f"[play_human] scenario={scenario_name} steer_scale={steer_scale} "
        f"auto_center={auto_center}"
    )
    print("[play_human] WASD/arrows = drive, R = reset, Q/ESC = quit")
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_r:
                    p = save_trajectory(rows, args.output_dir)
                    if p is not None:
                        saved_paths.append(p)
                        print(f"[play_human] saved {len(rows)} rows → {p}")
                    rows = []
                    episode_id += 1
                    env.reset(seed=int(time.time()))
                    env.render()

        if not running:
            break

        keys = pygame.key.get_pressed()
        action = keyboard_action(keys, steer_scale=steer_scale)
        if auto_center:
            auto_center_steering(
                action,
                current_delta=env.vehicle.state.delta,
                max_delta=env.vehicle.params.max_steer_angle,
            )
        _, reward, terminated, truncated, info = env.step(action)
        s = env.vehicle.state
        rows.append(
            {
                "episode_id": episode_id,
                "step": int(info["step"]),
                "x": s.x,
                "y": s.y,
                "theta": s.theta,
                "v": s.v,
                "delta": s.delta,
                "action_steer": float(action[0]),
                "action_throttle": float(action[1]),
                "action_brake": float(action[2]),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "dist_to_goal": float(info["dist_to_goal"]),
            }
        )
        env.render()

        if terminated or truncated:
            p = save_trajectory(rows, args.output_dir)
            if p is not None:
                saved_paths.append(p)
                print(
                    f"[play_human] episode {episode_id} ended "
                    f"({info.get('termination', 'truncated')}) → {p}"
                )
            rows = []
            episode_id += 1
            env.reset(seed=int(time.time()))
            env.render()

    p = save_trajectory(rows, args.output_dir)
    if p is not None:
        saved_paths.append(p)
        print(f"[play_human] saved final {len(rows)} rows → {p}")

    env.close()
    pygame.quit()

    print(f"[play_human] {len(saved_paths)} episode(s) saved under {args.output_dir}")


if __name__ == "__main__":
    main()
