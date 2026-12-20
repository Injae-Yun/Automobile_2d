"""Phase 7 Stage A — build a road graph from filtered ITS data, run A* from
세종시청 to 정부청사, save the resulting polyline + a sanity-check PNG.

Input:
    data/sejong_links.gpkg  (2147 LINK features, EPSG:5186)
    data/sejong_nodes.gpkg  (1338 NODE features)

Output:
    data/sejong_route.json     # polyline (list of (x, y) in EPSG:5186)
    data/sejong_route.png      # debug visualization
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from shapely.geometry import LineString

DATA_DIR = Path("data")
LINKS_PATH = DATA_DIR / "sejong_links.gpkg"
NODES_PATH = DATA_DIR / "sejong_nodes.gpkg"
OUT_JSON = DATA_DIR / "sejong_route.json"
OUT_PNG = DATA_DIR / "sejong_route.png"

# Approx coordinates in EPSG:5186 (Korea 2000 / Central Belt 2010)
START_XY = (225899.0, 431346.0)  # 세종시청
END_XY = (223561.0, 434003.0)    # 정부청사 1동


def main() -> None:
    print(f"Loading {LINKS_PATH} + {NODES_PATH}")
    links = gpd.read_file(LINKS_PATH)
    nodes = gpd.read_file(NODES_PATH)
    print(f"  links: {len(links)}, nodes: {len(nodes)}")

    G = nx.DiGraph()
    node_pos: dict[str, tuple[float, float]] = {}
    for _, row in nodes.iterrows():
        nid = str(row["NODE_ID"])
        node_pos[nid] = (float(row["geometry"].x), float(row["geometry"].y))
        G.add_node(nid, x=node_pos[nid][0], y=node_pos[nid][1])

    n_skipped = 0
    for _, lk in links.iterrows():
        f = str(lk["F_NODE"])
        t = str(lk["T_NODE"])
        if f not in node_pos or t not in node_pos:
            n_skipped += 1
            continue
        length = float(lk["LENGTH"])
        G.add_edge(f, t, length=length, geometry=lk["geometry"])
    print(
        f"  graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
        f"(skipped {n_skipped} links missing endpoints)"
    )

    def nearest_node(xy: tuple[float, float]) -> str:
        return min(
            node_pos.keys(),
            key=lambda n: (node_pos[n][0] - xy[0]) ** 2
            + (node_pos[n][1] - xy[1]) ** 2,
        )

    start_node = nearest_node(START_XY)
    end_node = nearest_node(END_XY)
    print(f"\nstart node: {start_node} at {node_pos[start_node]}  (target {START_XY})")
    print(f"end node:   {end_node} at {node_pos[end_node]}    (target {END_XY})")

    def heuristic(u: str, v: str) -> float:
        ux, uy = node_pos[u]
        vx, vy = node_pos[v]
        return ((ux - vx) ** 2 + (uy - vy) ** 2) ** 0.5

    try:
        path = nx.astar_path(
            G, start_node, end_node, heuristic=heuristic, weight="length"
        )
    except nx.NetworkXNoPath:
        print("No path found between nearest nodes!")
        return

    total_length = sum(G[path[i]][path[i + 1]]["length"] for i in range(len(path) - 1))
    print(f"\npath nodes: {len(path)}, total length: {total_length:.0f} m")

    # Concatenate link geometries into a single polyline; also collect
    # per-link metadata aligned with the path order.
    polyline_coords: list[tuple[float, float]] = []
    links_meta: list[dict] = []
    # Link lookup by (F_NODE, T_NODE) using filtered links
    link_by_endpoints: dict[tuple[str, str], dict] = {}
    for _, lk in links.iterrows():
        link_by_endpoints[(str(lk["F_NODE"]), str(lk["T_NODE"]))] = {
            "link_id": str(lk["LINK_ID"]),
            "lanes": int(lk["LANES"]),
            "road_rank": str(lk["ROAD_RANK"]),
            "max_spd_kph": int(lk["MAX_SPD"]) if lk["MAX_SPD"] not in (None, 0) else 50,
            "length_m": float(lk["LENGTH"]),
            "geometry": lk["geometry"],
        }

    for i in range(len(path) - 1):
        edge = G[path[i]][path[i + 1]]
        geom: LineString = edge["geometry"]
        coords = list(geom.coords)
        meta = link_by_endpoints.get((path[i], path[i + 1]))
        link_start_xy = (coords[0][0], coords[0][1])
        path_start_xy = node_pos[path[i]]
        if (
            (link_start_xy[0] - path_start_xy[0]) ** 2
            + (link_start_xy[1] - path_start_xy[1]) ** 2
            > 1.0
        ):
            coords = list(reversed(coords))
        if i == 0:
            polyline_coords.extend([(c[0], c[1]) for c in coords])
        else:
            polyline_coords.extend([(c[0], c[1]) for c in coords[1:]])

        # Compute chord-based heading + sagitta (max deviation from chord)
        sx, sy = coords[0]
        ex, ey = coords[-1]
        chord = ((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5
        if chord > 1e-6 and len(coords) > 2:
            dx, dy = ex - sx, ey - sy
            n = (-dy / chord, dx / chord)
            sagitta = max(
                (abs((c[0] - sx) * n[0] + (c[1] - sy) * n[1]) for c in coords[1:-1]),
                default=0.0,
            )
        else:
            sagitta = 0.0
        heading = float(np.arctan2(ey - sy, ex - sx))

        if meta is not None:
            links_meta.append(
                {
                    "idx_in_path": i,
                    "link_id": meta["link_id"],
                    "f_node": path[i],
                    "t_node": path[i + 1],
                    "start_xy": [float(sx), float(sy)],
                    "end_xy": [float(ex), float(ey)],
                    "length_m": meta["length_m"],
                    "chord_m": float(chord),
                    "sagitta_m": float(sagitta),
                    "heading_rad": heading,
                    "lanes": meta["lanes"],
                    "road_rank": meta["road_rank"],
                    "max_spd_kph": meta["max_spd_kph"],
                    "n_vertices": len(coords),
                }
            )

    pts = np.array(polyline_coords)
    diffs = np.diff(pts, axis=0)
    seglens = np.sqrt((diffs ** 2).sum(axis=1))
    arclen = float(seglens.sum())

    OUT_JSON.write_text(
        json.dumps(
            {
                "crs": "EPSG:5186",
                "start_xy": list(START_XY),
                "end_xy": list(END_XY),
                "start_node": start_node,
                "end_node": end_node,
                "n_path_nodes": len(path),
                "n_polyline_vertices": len(polyline_coords),
                "polyline_arc_length_m": arclen,
                "polyline": polyline_coords,
                "links": links_meta,
            },
            indent=2,
        )
    )
    print(f"\nSaved: {OUT_JSON}  ({arclen:.0f} m polyline)")

    # Visualization: all links (gray) + chosen path (red), endpoints marked
    fig, ax = plt.subplots(figsize=(10, 10))
    links.plot(ax=ax, color="lightgray", linewidth=0.5, label="all links")
    # Plot chosen path
    ax.plot(pts[:, 0], pts[:, 1], color="red", linewidth=2.0, label="A* path")
    ax.plot(*START_XY, "go", markersize=10, label="세종시청 (start)")
    ax.plot(*END_XY, "b^", markersize=10, label="정부청사 (end)")
    ax.set_aspect("equal")
    ax.set_title(
        f"Sejong route: {len(path)} nodes, {total_length:.0f} m via path / "
        f"{arclen:.0f} m polyline"
    )
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=120)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
