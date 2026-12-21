"""Phase 10 P3 tests: opt-in roadside static clutter for realistic raycast hit rates."""
from __future__ import annotations

import numpy as np

from src.env.sensors import cast_suite, default_adas_suite
from src.env.types import RoadConfig, VehicleSize, VehicleState
from src.env.world import World


def _measure_hit_rate(density: float, seed: int = 42, n_samples: int = 10) -> float:
    road = RoadConfig(length=300.0, n_lanes=2, lane_width=3.5, roadside_clutter_density=density)
    world = World(road)
    suite = default_adas_suite(VehicleSize().length, VehicleSize().width)
    suite = suite.model_copy(update={"include_road_boundary": False})
    rng = np.random.default_rng(seed)
    hit_rates = []
    for _ in range(n_samples):
        world.reset(rng)
        ego = VehicleState(x=100.0, y=road.lane_center_y(0), theta=0.0, v=10.0, delta=0.0)
        polys = world.collision_polygons(include_road_boundary=False)
        rays = cast_suite(suite, ego, polys, rng=rng)
        hit_rates.append(float(np.mean(rays < 0.999)))
    return float(np.mean(hit_rates))


def test_default_zero_clutter_produces_no_extra_polygons() -> None:
    road = RoadConfig(length=200.0, n_lanes=2, lane_width=3.5)
    world = World(road)
    assert road.roadside_clutter_density == 0.0
    assert world.collision_polygons(include_road_boundary=False) == []


def test_clutter_raises_raycast_hit_rate_without_blocking_lanes() -> None:
    base_hit = _measure_hit_rate(0.0)
    clutter_hit = _measure_hit_rate(1.0)
    assert base_hit == 0.0
    assert clutter_hit >= 0.80, f"expected >=80% raycast hit rate, got {clutter_hit:.1%}"

    # Verify clutter stays strictly outside drivable road area.
    road = RoadConfig(length=200.0, n_lanes=2, lane_width=3.5, roadside_clutter_density=1.0)
    world = World(road)
    world.reset(np.random.default_rng(7))
    ego = VehicleState(x=100.0, y=road.lane_center_y(0), theta=0.0, v=10.0, delta=0.0)
    assert not world.collides_with_obstacle(ego, VehicleSize())
