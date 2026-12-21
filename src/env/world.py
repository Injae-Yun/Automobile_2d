"""World layer (Phase 2.A straight road + Phase 3 iter 4 sinusoidal curvature).

Holds road geometry, static obstacles, and IDM-controlled traffic vehicles;
provides collision and off-road queries for the ego vehicle.

The road is conceptually a strip of width ``n_lanes * lane_width`` whose
midline is laterally shifted by ``y_shift(x) = A · sin(2π x/λ + φ)``. On every
``reset(rng)`` a fresh ``(A, λ, φ)`` is sampled from ``RoadCurvature`` so that
each episode is geometrically different. With ``amplitude_range=(0, 0)`` the
shift is identically zero and the road is a plain straight rectangle.

IDMVehicle.y is stored in **base coordinates** (no curvature added); the
world-frame lateral position is ``y + centerline_offset(x)`` and is exposed via
:meth:`World.idm_world_y`. This keeps lane-change kinematics simple and
backward-compatible with Phase 2 tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely import Polygon
from shapely.affinity import rotate, translate

from src.env.types import (
    DynamicVehicleSpec,
    IDMParams,
    RoadConfig,
    StaticObstacle,
    VehicleSize,
    VehicleState,
)


def oriented_box(
    cx: float, cy: float, theta: float, length: float, width: float
) -> Polygon:
    """Axis-aligned rectangle (length along x) rotated by `theta` (rad) and
    translated so its center sits at (cx, cy)."""
    half_l = length / 2.0
    half_w = width / 2.0
    box = Polygon(
        [
            (-half_l, -half_w),
            (half_l, -half_w),
            (half_l, half_w),
            (-half_l, half_w),
        ]
    )
    box = rotate(box, theta, origin=(0.0, 0.0), use_radians=True)
    box = translate(box, xoff=cx, yoff=cy)
    return box


def idm_acceleration(
    v: float,
    v_lead: float | None,
    s_to_lead: float | None,
    params: IDMParams,
) -> float:
    """Treiber IDM longitudinal acceleration (m/s²).

    `v_lead` and `s_to_lead` are both `None` for free-flow (no leader).
    `s_to_lead` is the bumper-to-bumper gap to the leader (m, > 0).
    """
    free_term = 1.0 - (v / params.v_desired) ** params.accel_exp

    if v_lead is None or s_to_lead is None:
        interaction_term = 0.0
    else:
        delta_v = v - v_lead
        s_star = params.min_gap + max(
            0.0,
            v * params.time_gap
            + (v * delta_v) / (2.0 * math.sqrt(params.a_max * params.b_comfort)),
        )
        s_eff = max(s_to_lead, 1e-6)
        interaction_term = (s_star / s_eff) ** 2

    return float(params.a_max * (free_term - interaction_term))


# Physical envelope for IDM longitudinal acceleration (m/s²).
# Without these clamps a sudden ``v_desired`` drop produces unrealistic decel.
MAX_IDM_ACCEL = 5.0
MAX_IDM_DECEL = 8.0
# Lateral lane-change speed (m/s); ~2.3 s to traverse a 3.5 m lane.
LATERAL_LANE_CHANGE_SPEED = 1.5
# Resolution at which the curved road / boundary walls are tessellated (m).
# Smaller → smoother walls but more polygon vertices for raycast.
ROAD_SAMPLE_DX = 5.0


@dataclass
class IDMVehicle:
    """Mutable runtime state for an IDM traffic car.

    ``current_lane_index`` may drift away from ``spec.lane_index`` after a
    ``LaneChangeEvent`` fires; ``target_y`` is the destination lane center the
    vehicle is laterally interpolating toward.
    """

    spec: DynamicVehicleSpec
    x: float
    y: float
    v: float
    target_y: float
    current_lane_index: int


class World:
    """Phase 2.A simple world: straight road + static obstacles + IDM traffic.

    The world owns only the *environment*; the ego Vehicle is owned and stepped
    by the higher gym_env layer. The world exposes collision/off-road queries
    that take an ego ``VehicleState`` + ``VehicleSize`` so it stays decoupled.
    """

    def __init__(
        self,
        road: RoadConfig,
        static_obstacles: list[StaticObstacle] | None = None,
        dynamic_specs: list[DynamicVehicleSpec] | None = None,
    ) -> None:
        self.road = road
        self.static_obstacles: list[StaticObstacle] = list(static_obstacles or [])
        self.dynamic_specs: list[DynamicVehicleSpec] = list(dynamic_specs or [])

        # Active curvature sample (set every reset; defaults to "straight").
        self._curv_amplitude: float = 0.0
        self._curv_wavelength: float = max(road.curvature.wavelength_range[0], 1e-3)
        self._curv_phase: float = 0.0

        # Curvature-aware geometry, rebuilt on every reset.
        self._road_poly: Polygon = self._build_road_poly()
        self._static_polys: list[Polygon] = self._build_static_polys()
        self._clutter_polys: list[Polygon] = []
        self._idm_vehicles: list[IDMVehicle] = []
        self._sim_time: float = 0.0
        self.reset()

    @property
    def idm_vehicles(self) -> list[IDMVehicle]:
        return list(self._idm_vehicles)

    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def curvature_sample(self) -> tuple[float, float, float]:
        """Active ``(amplitude, wavelength, phase)`` for the current episode."""
        return self._curv_amplitude, self._curv_wavelength, self._curv_phase

    def reset(self, rng: np.random.Generator | None = None) -> None:
        rng = rng if rng is not None else np.random.default_rng()
        self._sample_curvature(rng)
        self._road_poly = self._build_road_poly()
        self._static_polys = self._build_static_polys()
        self._clutter_polys = self._build_roadside_clutter(rng)
        self._sim_time = 0.0
        self._idm_vehicles = [
            IDMVehicle(
                spec=spec,
                x=spec.initial_x,
                y=self.road.lane_center_y(spec.lane_index),
                v=spec.initial_v,
                target_y=self.road.lane_center_y(spec.lane_index),
                current_lane_index=spec.lane_index,
            )
            for spec in self.dynamic_specs
        ]

    # -- Curvature ---------------------------------------------------------

    def _sample_curvature(self, rng: np.random.Generator) -> None:
        c = self.road.curvature
        a_lo, a_hi = c.amplitude_range
        w_lo, w_hi = c.wavelength_range
        self._curv_amplitude = float(rng.uniform(a_lo, a_hi)) if a_hi > a_lo else a_lo
        self._curv_wavelength = (
            float(rng.uniform(w_lo, w_hi)) if w_hi > w_lo else w_lo
        )
        self._curv_phase = (
            float(rng.uniform(0.0, 2.0 * math.pi)) if c.randomize_phase else 0.0
        )

    def centerline_offset(self, x: float) -> float:
        """Lateral shift applied to every lane's base y at longitudinal x."""
        if self._curv_amplitude == 0.0:
            return 0.0
        return self._curv_amplitude * math.sin(
            2.0 * math.pi * x / self._curv_wavelength + self._curv_phase
        )

    def centerline_tangent_angle(self, x: float) -> float:
        """Angle (rad) of the curve's tangent at ``x`` — i.e. the heading the
        ego must hold to track the lane straight along its longitudinal axis.
        ``atan2(dy/dx, 1)`` of the sinusoid."""
        if self._curv_amplitude == 0.0:
            return 0.0
        slope = (
            self._curv_amplitude
            * (2.0 * math.pi / self._curv_wavelength)
            * math.cos(2.0 * math.pi * x / self._curv_wavelength + self._curv_phase)
        )
        return math.atan2(slope, 1.0)

    def centerline_curvature(self, x: float) -> float:
        """Signed curvature κ (1/m) of the centerline at ``x``.

        For y(x) = A·sin(kx+φ), κ = y'' / (1 + y'²)^{3/2}, where
        y' = A·k·cos(kx+φ), y'' = −A·k²·sin(kx+φ), with k = 2π/λ. Sign convention:
        positive κ ⇒ road bends toward +y (left). On a straight road κ=0.
        """
        if self._curv_amplitude == 0.0:
            return 0.0
        k = 2.0 * math.pi / self._curv_wavelength
        phase = k * x + self._curv_phase
        y_prime = self._curv_amplitude * k * math.cos(phase)
        y_double_prime = -self._curv_amplitude * k * k * math.sin(phase)
        return float(y_double_prime / (1.0 + y_prime * y_prime) ** 1.5)

    def lane_to_world(self, x: float, y: float) -> tuple[float, float]:
        """Convert lane-frame coords to world frame by adding curvature offset.
        Use this for any "described in lane coords" objects (start, goal,
        static obstacles)."""
        return x, y + self.centerline_offset(x)

    def lane_center_y_at(self, lane_index: int, x: float) -> float:
        """World-frame y of ``lane_index``'s center at longitudinal ``x``."""
        return self.road.lane_center_y(lane_index) + self.centerline_offset(x)

    def idm_world_y(self, veh: IDMVehicle) -> float:
        """World-frame y of an IDM car (base ``veh.y`` shifted by curvature)."""
        return veh.y + self.centerline_offset(veh.x)

    def _build_static_polys(self) -> list[Polygon]:
        """Static obstacle polygons, with each obstacle's ``center_y`` interpreted
        as a *lane-frame* coordinate and shifted by the local centerline offset."""
        return [
            oriented_box(
                o.center_x,
                o.center_y + self.centerline_offset(o.center_x),
                o.yaw,
                o.length,
                o.width,
            )
            for o in self.static_obstacles
        ]

    def _sampled_xs(self) -> list[float]:
        n = max(2, int(self.road.length / ROAD_SAMPLE_DX) + 1)
        return [self.road.length * i / (n - 1) for i in range(n)]

    def _build_road_poly(self) -> Polygon:
        """Drivable strip as a (curved) polygon. South edge at offset(x),
        north edge at offset(x) + total_width."""
        if self.road.curvature.is_straight or self._curv_amplitude == 0.0:
            return Polygon(
                [
                    (0.0, 0.0),
                    (self.road.length, 0.0),
                    (self.road.length, self.road.total_width),
                    (0.0, self.road.total_width),
                ]
            )
        xs = self._sampled_xs()
        bottom = [(x, self.centerline_offset(x)) for x in xs]
        top = [(x, self.centerline_offset(x) + self.road.total_width) for x in xs]
        return Polygon(bottom + list(reversed(top)))

    def step(self, dt: float) -> None:
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self._sim_time += dt
        for veh in self._idm_vehicles:
            self._apply_lane_change_events(veh)
            self._update_lateral(veh, dt)
            self._update_longitudinal(veh, dt)

    def _apply_lane_change_events(self, veh: IDMVehicle) -> None:
        for ev in veh.spec.lane_change_events:
            if self._sim_time >= ev.at_t and veh.current_lane_index != ev.target_lane:
                veh.current_lane_index = ev.target_lane
                veh.target_y = self.road.lane_center_y(ev.target_lane)

    def _effective_v_desired(self, veh: IDMVehicle) -> float:
        v_des = veh.spec.idm.v_desired
        latest_t = -1.0
        for ev in veh.spec.brake_events:
            if self._sim_time >= ev.at_t and ev.at_t > latest_t:
                v_des = ev.v_desired
                latest_t = ev.at_t
        return v_des

    def _update_lateral(self, veh: IDMVehicle, dt: float) -> None:
        gap = veh.target_y - veh.y
        if abs(gap) < 1e-6:
            return
        step_max = LATERAL_LANE_CHANGE_SPEED * dt
        if abs(gap) <= step_max:
            veh.y = veh.target_y
        else:
            veh.y += step_max if gap > 0 else -step_max

    def _update_longitudinal(self, veh: IDMVehicle, dt: float) -> None:
        v_des = self._effective_v_desired(veh)
        # Use a copy with the override so the original spec is left untouched.
        idm_eff = veh.spec.idm.model_copy(update={"v_desired": max(v_des, 1e-3)})
        v_lead, gap = self._find_lead_in_lane(veh)
        accel = idm_acceleration(veh.v, v_lead, gap, idm_eff)
        accel = max(-MAX_IDM_DECEL, min(MAX_IDM_ACCEL, accel))
        veh.v = max(0.0, veh.v + accel * dt)
        veh.x += veh.v * dt

    def _build_roadside_clutter(self, rng: np.random.Generator) -> list[Polygon]:
        """Generate opt-in roadside static clutter (curbs/trees/signs) outside
        lane edges so raycast hit rates approximate real-world roads (real_AV F3).

        Placed 1.0–3.0 m beyond south/north edges following local curvature.
        Included in :meth:`collision_polygons` (raycast hits) without altering
        in-lane ``static_polys`` or ``collides_with_obstacle`` semantics.
        """
        density = self.road.roadside_clutter_density
        if density <= 0.0:
            return []
        length = self.road.length
        total_w = self.road.total_width
        n_per_side = max(1, int(round(density * length)))
        polys: list[Polygon] = []
        for side in (-1.0, 1.0):
            xs = rng.uniform(0.0, length, size=n_per_side)
            for x in xs:
                xf = float(x)
                offset_out = float(rng.uniform(1.0, 3.0))
                obj_l = float(rng.uniform(0.6, 2.0))
                obj_w = float(rng.uniform(0.6, 1.5))
                if side < 0:
                    y_base = -offset_out - 0.5 * obj_w
                else:
                    y_base = total_w + offset_out + 0.5 * obj_w
                polys.append(
                    oriented_box(
                        xf,
                        y_base + self.centerline_offset(xf),
                        0.0,
                        obj_l,
                        obj_w,
                    )
                )
        return polys

    def collision_polygons(self, *, include_road_boundary: bool = True) -> list[Polygon]:
        """All polygons the ego should treat as solid (used for raycast / collision).

        - Static obstacles
        - Optional roadside clutter (curbs/trees/signs outside lane edges)
        - Current IDM vehicle bounding boxes (curvature-aware world y)
        - Optional road-edge walls (curved strips outside the drivable area)
        """
        polys: list[Polygon] = list(self._static_polys)
        polys.extend(self._clutter_polys)
        for veh in self._idm_vehicles:
            polys.append(
                oriented_box(
                    veh.x,
                    self.idm_world_y(veh),
                    0.0,
                    veh.spec.size.length,
                    veh.spec.size.width,
                )
            )
        if include_road_boundary:
            polys.extend(self._road_boundary_walls())
        return polys

    def _road_boundary_walls(self) -> list[Polygon]:
        """Four thick strips outside the road so rays cannot escape the world.

        On a curved road, the south and north strips track the centerline so
        that they remain flush with the drivable area.
        """
        length = self.road.length
        width = self.road.total_width
        wall = 100.0  # m, thick enough that no beam passes through

        if self.road.curvature.is_straight or self._curv_amplitude == 0.0:
            south = Polygon(
                [(0.0, -wall), (length, -wall), (length, 0.0), (0.0, 0.0)]
            )
            north = Polygon(
                [
                    (0.0, width),
                    (length, width),
                    (length, width + wall),
                    (0.0, width + wall),
                ]
            )
        else:
            xs = self._sampled_xs()
            inner_south = [(x, self.centerline_offset(x)) for x in xs]
            outer_south = [(x, self.centerline_offset(x) - wall) for x in xs]
            south = Polygon(outer_south + list(reversed(inner_south)))
            inner_north = [(x, self.centerline_offset(x) + width) for x in xs]
            outer_north = [(x, self.centerline_offset(x) + width + wall) for x in xs]
            north = Polygon(inner_north + list(reversed(outer_north)))

        # West and east caps stretch tall enough to cover any centerline excursion.
        cap_lo = -wall - abs(self._curv_amplitude)
        cap_hi = width + wall + abs(self._curv_amplitude)
        west = Polygon(
            [(-wall, cap_lo), (0.0, cap_lo), (0.0, cap_hi), (-wall, cap_hi)]
        )
        east = Polygon(
            [
                (length, cap_lo),
                (length + wall, cap_lo),
                (length + wall, cap_hi),
                (length, cap_hi),
            ]
        )
        return [south, north, west, east]

    def collides_with_obstacle(
        self, ego_state: VehicleState, ego_size: VehicleSize
    ) -> bool:
        ego_poly = oriented_box(
            ego_state.x, ego_state.y, ego_state.theta, ego_size.length, ego_size.width
        )
        for poly in self._static_polys:
            if ego_poly.intersects(poly):
                return True
        for veh in self._idm_vehicles:
            v_poly = oriented_box(
                veh.x,
                self.idm_world_y(veh),
                0.0,
                veh.spec.size.length,
                veh.spec.size.width,
            )
            if ego_poly.intersects(v_poly):
                return True
        return False

    def is_off_road(self, ego_state: VehicleState, ego_size: VehicleSize) -> bool:
        ego_poly = oriented_box(
            ego_state.x, ego_state.y, ego_state.theta, ego_size.length, ego_size.width
        )
        return not self._road_poly.contains(ego_poly)

    def _find_lead_in_lane(
        self, veh: IDMVehicle
    ) -> tuple[float | None, float | None]:
        ahead = [
            other
            for other in self._idm_vehicles
            if other is not veh
            and other.current_lane_index == veh.current_lane_index
            and other.x > veh.x
        ]
        if not ahead:
            return None, None
        lead = min(ahead, key=lambda o: o.x - veh.x)
        gap = (
            lead.x
            - veh.x
            - 0.5 * lead.spec.size.length
            - 0.5 * veh.spec.size.length
        )
        return lead.v, gap
