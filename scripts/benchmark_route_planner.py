"""Export Sejong ITS graph to CSV for the C++17 mini-port and run the matching
Python benchmark (100 A* queries + 10,000 map-match/deviation updates).

Outputs:
    cpp/sejong_nodes.csv
    cpp/sejong_edges.csv
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx

LINKS_PATH = Path("data/sejong_links.gpkg")
NODES_PATH = Path("data/sejong_nodes.gpkg")
CPP_DIR = Path("cpp")
OUT_NODES = CPP_DIR / "sejong_nodes.csv"
OUT_EDGES = CPP_DIR / "sejong_edges.csv"

START_XY = (225899.0, 431346.0)
END_XY = (223561.0, 434003.0)


def export_csv(links: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame) -> tuple[dict[str, tuple[float, float]], nx.DiGraph]:
    CPP_DIR.mkdir(parents=True, exist_ok=True)
    node_pos: dict[str, tuple[float, float]] = {}
    G = nx.DiGraph()

    with OUT_NODES.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "x", "y"])
        for _, row in nodes.iterrows():
            nid = str(row["NODE_ID"])
            x, y = float(row["geometry"].x), float(row["geometry"].y)
            node_pos[nid] = (x, y)
            G.add_node(nid, x=x, y=y)
            w.writerow([nid, f"{x:.3f}", f"{y:.3f}"])

    with OUT_EDGES.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["from_node", "to_node", "length_m"])
        for _, lk in links.iterrows():
            u, v = str(lk["F_NODE"]), str(lk["T_NODE"])
            if u not in node_pos or v not in node_pos:
                continue
            length = float(lk["LENGTH"])
            G.add_edge(u, v, length=length)
            w.writerow([u, v, f"{length:.3f}"])
    return node_pos, G


def match_and_detect(
    polyline: list[tuple[float, float]],
    x: float,
    y: float,
    last_seg: int,
    streak: int,
    threshold_m: float = 15.0,
    hysteresis_steps: int = 3,
) -> tuple[int, int, bool, bool]:
    n_seg = len(polyline) - 1
    best_d2 = float("inf")
    best_seg = last_seg

    def scan(lo: int, hi: int) -> None:
        nonlocal best_d2, best_seg
        for i in range(lo, hi):
            ax, ay = polyline[i]
            bx, by = polyline[i + 1]
            vx, vy = bx - ax, by - ay
            len2 = vx * vx + vy * vy
            t = 0.0 if len2 <= 1e-12 else max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / len2))
            px, py = ax + t * vx, ay + t * vy
            dx, dy = x - px, y - py
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_seg = i

    scan(max(0, last_seg - 2), min(n_seg, last_seg + 8))
    if best_d2 > threshold_m * threshold_m:
        scan(0, n_seg)

    off_route = best_d2 > threshold_m * threshold_m
    if off_route:
        streak += 1
        trigger = streak >= hysteresis_steps
    else:
        streak = 0
        last_seg = best_seg
        trigger = False
    return last_seg, streak, off_route, trigger


def main() -> None:
    links = gpd.read_file(LINKS_PATH)
    nodes = gpd.read_file(NODES_PATH)
    node_pos, G = export_csv(links, nodes)
    print(f"Exported {OUT_NODES} ({len(node_pos)} nodes), {OUT_EDGES} ({G.number_of_edges()} edges)")

    def nearest_node(xy: tuple[float, float]) -> str:
        return min(
            node_pos.keys(),
            key=lambda n: (node_pos[n][0] - xy[0]) ** 2 + (node_pos[n][1] - xy[1]) ** 2,
        )

    start = nearest_node(START_XY)
    goal = nearest_node(END_XY)

    def heuristic(u: str, v: str) -> float:
        ux, uy = node_pos[u]
        vx, vy = node_pos[v]
        return math.hypot(ux - vx, uy - vy)

    n_queries = 100
    lat_us: list[float] = []
    path: list[str] = []
    for _ in range(n_queries):
        t0 = time.perf_counter_ns()
        path = nx.astar_path(G, start, goal, heuristic=heuristic, weight="length")
        t1 = time.perf_counter_ns()
        lat_us.append((t1 - t0) / 1000.0)

    total_len = sum(G[path[i]][path[i + 1]]["length"] for i in range(len(path) - 1))
    total_ms = sum(lat_us) / 1000.0
    lat_us.sort()
    mean_us = (total_ms * 1000.0) / n_queries
    p95_us = lat_us[int(0.95 * (n_queries - 1))]
    print(f"Python/NetworkX A* path: {len(path)} nodes, {total_len:.2f} m")
    print(f"Python/NetworkX A* x{n_queries}: total={total_ms:.2f} ms, mean={mean_us:.2f} us, p95={p95_us:.2f} us")

    poly = [node_pos[n] for n in path]
    n_steps = 10000
    last_seg = 0
    streak = 0
    reroutes = 0
    m0 = time.perf_counter_ns()
    for i in range(n_steps):
        px, py = poly[i % len(poly)]
        offset = 25.0 if (i % 200) >= 195 else 1.5
        last_seg, streak, _, trigger = match_and_detect(poly, px + offset, py, last_seg, streak)
        if trigger:
            reroutes += 1
    m1 = time.perf_counter_ns()
    match_ms = (m1 - m0) / 1e6
    print(
        f"Python Match/Deviation x{n_steps}: total={match_ms:.2f} ms, "
        f"mean={match_ms * 1000.0 / n_steps:.2f} us, reroute_triggers={reroutes}"
    )


if __name__ == "__main__":
    main()
