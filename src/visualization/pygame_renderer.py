"""Pygame-based 2D renderer for `DrivingEnv` (Phase 2.5).

Modes:
    - "rgb_array" : offscreen draw → returns ``(H, W, 3)`` uint8 array
    - "human"     : opens a window, also returns the array

Screen orientation: vehicle forward (world +x) maps to screen *up*; the road
is drawn vertically so the ego's heading in straight cruise points to 12 o'clock.
Vehicle's left side (world +y) maps to screen left so positive steering (δ > 0)
visually rotates the car counter-clockwise on screen.

The renderer keeps its own state (Surface, font, clock) and is initialized
lazily on first call so importing the module is cheap.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pygame

from src.env.scenarios.types import ScenarioConfig
from src.env.types import (
    SensorSuite,
    StaticObstacle,
    VehicleSize,
    VehicleState,
)
from src.env.world import IDMVehicle, World, oriented_box

# Color palette --------------------------------------------------------------
_GRASS = (90, 110, 90)
_ASPHALT = (60, 60, 60)
_LANE_LINE = (220, 220, 220)
_EGO = (60, 200, 80)
_TRAFFIC = (60, 100, 200)
_OBSTACLE = (200, 60, 60)
_RAY_HIT = (255, 220, 0)
_RAY_MISS = (255, 255, 200)
_TEXT = (255, 255, 255)
_NOSE = (255, 255, 255)


class PygameRenderer:
    def __init__(
        self,
        scenario: ScenarioConfig,
        ego_size: VehicleSize,
        sensor_suite: SensorSuite,
        mode: str = "rgb_array",
        window_size: tuple[int, int] = (400, 800),
        meters_per_pixel: float = 0.2,
        target_fps: int = 30,
        world: World | None = None,
    ) -> None:
        if mode not in ("rgb_array", "human"):
            raise ValueError(f"unsupported render mode: {mode}")
        self.scenario = scenario
        self.ego_size = ego_size
        self.sensor_suite = sensor_suite
        self.mode = mode
        self.window_size = window_size
        self.mpp = meters_per_pixel
        self.target_fps = target_fps
        # Optional World reference so lane lines / IDM positions follow
        # any per-episode road curvature. ``None`` ⇒ render as straight.
        self.world = world

        self._initialized = False
        self._surface: pygame.Surface | None = None
        self._font: pygame.font.Font | None = None
        self._clock: pygame.time.Clock | None = None

    # --- public API ----------------------------------------------------------

    def render(
        self,
        ego_state: VehicleState,
        idm_vehicles: list[IDMVehicle],
        ray_distances: np.ndarray | None = None,
        reward: float = 0.0,
        hud: dict[str, Any] | None = None,
    ) -> np.ndarray:
        self._init_pygame()
        assert self._surface is not None
        assert self._font is not None

        cam_x = ego_state.x
        cam_y = self.scenario.road.total_width / 2.0

        def w2s(x: float, y: float) -> tuple[int, int]:
            # World +x → screen up (-y), world +y → screen left (-x).
            sx = int(-(y - cam_y) / self.mpp + self.window_size[0] / 2)
            sy = int(-(x - cam_x) / self.mpp + self.window_size[1] / 2)
            return sx, sy

        self._surface.fill(_GRASS)
        self._draw_road(w2s)
        self._draw_static_obstacles(self.scenario.static_obstacles, w2s)
        self._draw_idm_vehicles(idm_vehicles, w2s)
        self._draw_ego(ego_state, w2s)
        if ray_distances is not None:
            self._draw_raycast(ego_state, ray_distances, w2s)
        self._draw_hud(reward, hud or {})

        if self.mode == "human":
            pygame.display.flip()
            assert self._clock is not None
            self._clock.tick(self.target_fps)

        # surfarray.array3d returns (W, H, 3); transpose to gymnasium's (H, W, 3).
        arr = pygame.surfarray.array3d(self._surface)
        return np.transpose(arr, (1, 0, 2))

    def pump_events(self) -> list[pygame.event.Event]:
        """Drain the OS event queue (only meaningful in 'human' mode)."""
        self._init_pygame()
        return list(pygame.event.get())

    def close(self) -> None:
        if not self._initialized:
            return
        if self.mode == "human":
            pygame.display.quit()
        pygame.font.quit()
        self._initialized = False

    # --- internals -----------------------------------------------------------

    def _init_pygame(self) -> None:
        if self._initialized:
            return
        if self.mode == "rgb_array":
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.display.init()
        pygame.font.init()
        if self.mode == "human":
            self._surface = pygame.display.set_mode(self.window_size)
            pygame.display.set_caption("Automobile 2D")
        else:
            self._surface = pygame.Surface(self.window_size)
        self._font = pygame.font.SysFont("Consolas", 14)
        self._clock = pygame.time.Clock()
        self._initialized = True

    def _centerline_offset(self, x: float) -> float:
        if self.world is None:
            return 0.0
        return self.world.centerline_offset(x)

    def _draw_road(self, w2s: Any) -> None:
        assert self._surface is not None
        rd = self.scenario.road

        # Tessellated road polygon — stays a rectangle when curvature is zero.
        if self.world is None or rd.curvature.is_straight or self.world.curvature_sample[0] == 0.0:
            xs = [0.0, rd.length]
        else:
            n = max(2, int(rd.length / 5.0) + 1)
            xs = [rd.length * i / (n - 1) for i in range(n)]

        bottom = [w2s(x, self._centerline_offset(x)) for x in xs]
        top = [w2s(x, self._centerline_offset(x) + rd.total_width) for x in xs]
        pygame.draw.polygon(self._surface, _ASPHALT, bottom + list(reversed(top)))

        # Solid white edges
        if len(xs) >= 2:
            pygame.draw.lines(self._surface, _LANE_LINE, False, bottom, 2)
            pygame.draw.lines(self._surface, _LANE_LINE, False, top, 2)

        # Dashed lane separators (curve-aware): draw 5m dash + 5m gap segments
        dash = 5.0
        gap = 5.0
        for li in range(1, rd.n_lanes):
            base_y = li * rd.lane_width
            x = 0.0
            while x < rd.length:
                x_end = min(x + dash, rd.length)
                pygame.draw.line(
                    self._surface,
                    _LANE_LINE,
                    w2s(x, base_y + self._centerline_offset(x)),
                    w2s(x_end, base_y + self._centerline_offset(x_end)),
                    1,
                )
                x += dash + gap

    def _draw_static_obstacles(
        self, obstacles: list[StaticObstacle], w2s: Any
    ) -> None:
        assert self._surface is not None
        for obs in obstacles:
            box = oriented_box(obs.center_x, obs.center_y, obs.yaw, obs.length, obs.width)
            pts = [w2s(x, y) for x, y in box.exterior.coords[:-1]]
            pygame.draw.polygon(self._surface, _OBSTACLE, pts)

    def _draw_idm_vehicles(
        self, vehicles: list[IDMVehicle], w2s: Any
    ) -> None:
        assert self._surface is not None
        for veh in vehicles:
            world_y = veh.y + self._centerline_offset(veh.x)
            box = oriented_box(
                veh.x, world_y, 0.0, veh.spec.size.length, veh.spec.size.width
            )
            pts = [w2s(x, y) for x, y in box.exterior.coords[:-1]]
            pygame.draw.polygon(self._surface, _TRAFFIC, pts)

    def _draw_ego(self, ego: VehicleState, w2s: Any) -> None:
        assert self._surface is not None
        box = oriented_box(
            ego.x, ego.y, ego.theta, self.ego_size.length, self.ego_size.width
        )
        pts = [w2s(x, y) for x, y in box.exterior.coords[:-1]]
        pygame.draw.polygon(self._surface, _EGO, pts)
        # nose direction line
        nose_x = ego.x + math.cos(ego.theta) * self.ego_size.length / 2
        nose_y = ego.y + math.sin(ego.theta) * self.ego_size.length / 2
        pygame.draw.line(
            self._surface, _NOSE, w2s(ego.x, ego.y), w2s(nose_x, nose_y), 2
        )

    def _draw_raycast(
        self,
        ego: VehicleState,
        ray_distances: np.ndarray,
        w2s: Any,
    ) -> None:
        assert self._surface is not None
        idx = 0
        for sensor in self.sensor_suite.sensors:
            cos_t = math.cos(ego.theta)
            sin_t = math.sin(ego.theta)
            sw_x = ego.x + cos_t * sensor.origin_forward - sin_t * sensor.origin_lateral
            sw_y = ego.y + sin_t * sensor.origin_forward + cos_t * sensor.origin_lateral
            base_angle = ego.theta + sensor.heading_offset
            if sensor.n_beams == 1:
                offsets = [0.0]
            else:
                offsets = list(
                    np.linspace(-sensor.fov_half, sensor.fov_half, sensor.n_beams)
                )
            for off in offsets:
                d_norm = float(ray_distances[idx])
                idx += 1
                d = d_norm * sensor.max_range
                ang = base_angle + off
                end_x = sw_x + math.cos(ang) * d
                end_y = sw_y + math.sin(ang) * d
                color = _RAY_MISS if d_norm >= 0.999 else _RAY_HIT
                pygame.draw.line(self._surface, color, w2s(sw_x, sw_y), w2s(end_x, end_y), 1)

    def _draw_hud(self, reward: float, hud: dict[str, Any]) -> None:
        assert self._surface is not None
        assert self._font is not None
        lines = [
            f"speed:    {hud.get('speed', 0.0):6.2f} m/s",
            f"reward:   {reward:+.3f}",
            f"step:     {hud.get('step', 0)}",
            f"d2goal:   {hud.get('dist_to_goal', 0.0):7.1f} m",
        ]
        for i, line in enumerate(lines):
            text = self._font.render(line, True, _TEXT)
            self._surface.blit(text, (8, 8 + i * 18))
