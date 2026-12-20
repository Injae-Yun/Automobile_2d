"""Self-built 2D driving env (Phase 2.4 — replaces highway-env wrapper).

Implements the project's intended observation/action contract:
    obs = {
        "raycast":       Box(0, 1, (suite.total_beams,)),  # ADAS default = 28
        "ego_state":     Box(-1, 1, (5,)),
        "goal_relative": Box(-1, 1, (3,)),
    }
    action = Box([-1, 0, 0], [1, 1, 1])  # (steer rate cmd, throttle, brake)

The env composes Vehicle (Phase 2.1) + World (Phase 2.2) + sensors (Phase 2.3)
and exposes a standard `gymnasium.Env` so SB3's MultiInputPolicy works
unchanged.
"""
from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.scenarios.types import ScenarioConfig
from src.env.sensors import (
    cast_suite,
    default_adas_suite,
    ego_state_vector,
    goal_relative_vector,
    lane_sense_vector,
)
from src.env.types import VehicleParams, VehicleSize, VehicleState
from src.env.vehicle import Vehicle
from src.env.world import World

EGO_STATE_DIM = 6
GOAL_DIM = 3
LANE_SENSE_DIM = 5
ACTION_LOW = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
ACTION_HIGH = np.array([1.0, 1.0, 1.0], dtype=np.float32)


class DrivingEnv(gym.Env[dict[str, np.ndarray], np.ndarray]):
    """2D driving environment with raycast + ego_state + goal_relative obs."""

    # Match the policy decision rate so eval videos play at real time (1 env
    # step = 1/policy_frequency seconds in the recording).
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        scenario: ScenarioConfig,
        vehicle_params: VehicleParams | None = None,
        ego_size: VehicleSize | None = None,
        max_speed: float = 30.0,
        goal_pos_norm: float = 100.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.scenario = scenario
        self.vehicle_params = vehicle_params or VehicleParams()
        self.ego_size = ego_size or VehicleSize()
        self.max_speed = max_speed
        self.goal_pos_norm = goal_pos_norm
        self.render_mode = render_mode

        self.sensor_suite = scenario.sensor_suite or default_adas_suite(
            self.ego_size.length, self.ego_size.width
        )

        self.world = World(
            road=scenario.road,
            static_obstacles=scenario.static_obstacles,
            dynamic_specs=scenario.dynamic_specs,
        )
        self.vehicle = Vehicle(self.vehicle_params, scenario.start)

        self.observation_space = spaces.Dict(
            {
                "raycast": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.sensor_suite.total_beams,),
                    dtype=np.float32,
                ),
                "ego_state": spaces.Box(
                    low=-1.0, high=1.0, shape=(EGO_STATE_DIM,), dtype=np.float32
                ),
                "goal_relative": spaces.Box(
                    low=-1.0, high=1.0, shape=(GOAL_DIM,), dtype=np.float32
                ),
                "lane_sense": spaces.Box(
                    low=-1.0, high=1.0, shape=(LANE_SENSE_DIM,), dtype=np.float32
                ),
            }
        )
        self.action_space = spaces.Box(
            low=ACTION_LOW, high=ACTION_HIGH, dtype=np.float32
        )

        self._step_count: int = 0
        self._prev_action: np.ndarray = np.zeros(3, dtype=np.float32)
        # Curvature-shifted goal for the *current* episode (set on every reset).
        self._world_goal_x: float = scenario.goal_x
        self._world_goal_y: float = scenario.goal_y
        self._world_goal_theta: float = scenario.goal_theta
        self._prev_dist_to_goal: float = self._distance_to_goal()
        self._last_reward: float = 0.0
        # Active speed limit for the *current* episode. Re-sampled in reset()
        # when ``scenario.speed_limit_range`` is set; otherwise pinned to
        # ``scenario.speed_limit_mps`` (which may be ``None`` for "no limit").
        self._active_speed_limit_mps: float = float(scenario.speed_limit_mps or 0.0)
        self._renderer: Any = None  # lazy-init PygameRenderer

    # -- gymnasium.Env API -------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)

        # Phase 7-A: per-episode road length randomization (only when the
        # scenario opted in). We rebuild ``self.world`` with a fresh
        # RoadConfig so the road poly + walls regenerate at the new length.
        if self.scenario.length_range is not None:
            lo, hi = self.scenario.length_range
            new_length = float(self.np_random.uniform(lo, hi))
            new_road = self.scenario.road.model_copy(update={"length": new_length})
            self.world = World(
                road=new_road,
                static_obstacles=self.scenario.static_obstacles,
                dynamic_specs=self.scenario.dynamic_specs,
            )

        # Use gym's seeded RNG so curvature sampling is reproducible per seed.
        self.world.reset(rng=self.np_random)

        # Phase 8.2-v2: per-episode speed-limit sampling. ``speed_limit_range``
        # overrides any static ``speed_limit_mps``; downstream consumers see
        # the resampled value via ``_active_speed_limit_mps``.
        if self.scenario.speed_limit_range is not None:
            lo, hi = self.scenario.speed_limit_range
            self._active_speed_limit_mps = float(self.np_random.uniform(lo, hi))
        else:
            self._active_speed_limit_mps = float(
                self.scenario.speed_limit_mps or 0.0
            )

        # Scenario coords are in *lane frame*; shift onto the curved road.
        start = self.scenario.start
        # Phase 8.2-v2 iter 2: optional start.v scaling to the active limit so
        # low-limit episodes actually train low-speed behavior from t=0.
        if (
            self.scenario.start_speed_from_limit
            and self._active_speed_limit_mps > 0.0
        ):
            v_factor = float(self.np_random.uniform(0.3, 0.7))
            start_v = v_factor * self._active_speed_limit_mps
        else:
            start_v = start.v
        start_world = VehicleState(
            x=start.x,
            y=start.y + self.world.centerline_offset(start.x),
            theta=start.theta + self.world.centerline_tangent_angle(start.x),
            v=start_v,
            delta=start.delta,
        )
        self.vehicle.reset(start_world)

        # Goal x is interpreted relative to the (possibly randomized) road
        # length: scenarios set goal_x = road.length - 10, so when the road
        # shrinks we slide the goal back to keep it on the strip.
        if self.scenario.length_range is not None:
            goal_x = self.world.road.length - 10.0
        else:
            goal_x = self.scenario.goal_x
        self._world_goal_x = goal_x
        self._world_goal_y = self.scenario.goal_y + self.world.centerline_offset(
            goal_x
        )
        self._world_goal_theta = (
            self.scenario.goal_theta
            + self.world.centerline_tangent_angle(goal_x)
        )

        self._step_count = 0
        self._prev_action = np.zeros(3, dtype=np.float32)
        self._prev_dist_to_goal = self._distance_to_goal()
        self._last_reward = 0.0
        return self._observation(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(3)
        sim_dt = self.scenario.sim_dt
        for _ in range(self.scenario.sub_steps):
            self.vehicle.step(action, sim_dt)
            self.world.step(sim_dt)
        self._step_count += 1

        terminated, term_reason = self._termination_reason()
        truncated = (
            (not terminated) and self._step_count >= self.scenario.max_steps
        )
        reward, info = self._reward_and_info(action, term_reason)
        info["step"] = self._step_count
        info["truncated"] = truncated

        self._prev_action = action.copy()
        self._last_reward = reward
        return self._observation(), reward, terminated, truncated, info

    def render(self) -> Any:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            # Lazy import keeps env/ free of pygame for non-render uses.
            from src.visualization.pygame_renderer import PygameRenderer

            self._renderer = PygameRenderer(
                self.scenario,
                self.ego_size,
                self.sensor_suite,
                mode=self.render_mode,
                world=self.world,
            )
        polys = self.world.collision_polygons(
            include_road_boundary=self.sensor_suite.include_road_boundary
        )
        rays = cast_suite(self.sensor_suite, self.vehicle.state, polys)
        hud = {
            "speed": self.vehicle.state.v,
            "step": self._step_count,
            "dist_to_goal": self._distance_to_goal(),
        }
        return self._renderer.render(
            self.vehicle.state,
            self.world.idm_vehicles,
            ray_distances=rays,
            reward=self._last_reward,
            hud=hud,
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # -- internals ---------------------------------------------------------

    def _observation(self) -> dict[str, np.ndarray]:
        polys = self.world.collision_polygons(
            include_road_boundary=self.sensor_suite.include_road_boundary
        )
        s = self.vehicle.state
        cl_offset = self.world.centerline_offset(s.x)
        cl_tangent = self.world.centerline_tangent_angle(s.x)
        cl_curv = self.world.centerline_curvature(s.x)
        return {
            "raycast": cast_suite(self.sensor_suite, s, polys, rng=self.np_random),
            "ego_state": ego_state_vector(
                s,
                self.vehicle_params,
                self.scenario.road,
                self.max_speed,
                curvature_offset_y=cl_offset,
                speed_limit_mps=self._active_speed_limit_mps,
            ),
            "goal_relative": goal_relative_vector(
                s,
                (self._world_goal_x, self._world_goal_y, self._world_goal_theta),
                self.goal_pos_norm,
            ),
            "lane_sense": lane_sense_vector(
                s,
                self.scenario.road,
                centerline_offset_y=cl_offset,
                centerline_tangent_rad=cl_tangent,
                centerline_curvature=cl_curv,
            ),
        }

    def _distance_to_goal(self) -> float:
        s = self.vehicle.state
        return math.hypot(self._world_goal_x - s.x, self._world_goal_y - s.y)

    def _termination_reason(self) -> tuple[bool, str]:
        if self.world.collides_with_obstacle(self.vehicle.state, self.ego_size):
            return True, "collision"
        if self.world.is_off_road(self.vehicle.state, self.ego_size):
            return True, "off_road"
        if self._distance_to_goal() < self.scenario.goal_radius:
            return True, "arrived"
        return False, ""

    def _reward_and_info(
        self, action: np.ndarray, term_reason: str
    ) -> tuple[float, dict[str, Any]]:
        w = self.scenario.rewards
        s = self.vehicle.state

        dist = self._distance_to_goal()
        progress = self._prev_dist_to_goal - dist
        self._prev_dist_to_goal = dist

        # Phase 8.2-v2 iter 2: when a speed limit is active, the speed-reward
        # term is clipped at the limit so going *over* the limit doesn't earn
        # more "speed bonus". Combined with ``w.speed_limit * over`` penalty,
        # this removes the perverse incentive where ``+0.1 * v_norm`` rewards
        # speeding faster than the penalty discourages it. Legacy (no limit)
        # branch keeps the original unclipped speed-norm.
        if self._active_speed_limit_mps > 0:
            v_for_reward = min(s.v, self._active_speed_limit_mps)
        else:
            v_for_reward = s.v
        speed_norm = float(np.clip(v_for_reward / self.max_speed, -1.0, 1.0))

        # Lane geometry on a curved road: shift ego's y by the local centerline
        # offset to recover the "as if the road were straight" coordinate.
        shifted_y = s.y - self.world.centerline_offset(s.x)
        nearest_lane = max(
            0,
            min(
                self.scenario.road.n_lanes - 1,
                int(round(shifted_y / self.scenario.road.lane_width - 0.5)),
            ),
        )
        lane_offset = abs(shifted_y - self.scenario.road.lane_center_y(nearest_lane))
        lane_dev_norm = float(
            np.clip(lane_offset / (self.scenario.road.lane_width / 2.0), 0.0, 1.0)
        )

        collision = 1.0 if term_reason == "collision" else 0.0
        arrived = 1.0 if term_reason == "arrived" else 0.0
        jerk = float(np.linalg.norm(action - self._prev_action))

        # Phase 8.2: speed-limit overshoot penalty.
        # `over` is the fractional excess over the limit (0 if at/under). The
        # penalty is then `w.speed_limit * over`, allowing scenario rewards to
        # tune how strict the policy must respect the legal limit.
        # Phase 8.2-v2: uses the *active* (possibly per-reset-sampled) limit
        # rather than the static scenario value, so a single policy can learn
        # to track whatever limit the obs is signalling.
        speed_limit_mps = self._active_speed_limit_mps
        if speed_limit_mps > 0:
            over = max(0.0, (s.v - speed_limit_mps) / speed_limit_mps)
            speed_violation = 1.0 if s.v > speed_limit_mps else 0.0
        else:
            over = 0.0
            speed_violation = 0.0

        reward = (
            w.progress * progress
            + w.speed * speed_norm
            + w.collision * collision
            + w.lane_dev * lane_dev_norm
            + w.arrival * arrived
            + w.time
            + w.jerk * jerk
            + w.speed_limit * over
        )

        info: dict[str, Any] = {
            "progress": progress,
            "speed": s.v,
            "lane_dev": lane_dev_norm,
            "dist_to_goal": dist,
            "termination": term_reason,
            "speed_limit_mps": float(speed_limit_mps),
            "speed_over_limit_pct": float(over * 100.0),
            "speed_violation": float(speed_violation),
        }
        return float(reward), info
