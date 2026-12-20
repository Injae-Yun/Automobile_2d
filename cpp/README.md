# C++17 Route Planner & Deviation Detector (`cpp/`)

Standalone Modern C++17 mini-port of the Sejong ITS `A*` routing and segment map-matching / route-deviation detector (zero external dependencies).

## Files
- `route_planner.hpp` / `route_planner.cpp`
  - `RoadGraph`: CSV loader (`sejong_nodes.csv`, `sejong_edges.csv`), nearest-node lookup, admissible Euclidean `A*` shortest path (`std::priority_queue`).
  - `RouteDeviationDetector`: forward-window segment projection map-matching (with full-scan fallback when off-route) + distance threshold + consecutive-step hysteresis (`trigger_reroute`).
- `benchmark.cpp`: runs `100` `A*` queries (`세종시청 → 정부청사 1동`) and `10,000` map-match/deviation updates.
- `CMakeLists.txt`: CMake 3.16+ build (`-O3 -Wall -Wextra -Wpedantic` / `/O2 /W4`).

## Python vs C++17 Benchmark (Measured)
Measured on the same exported Sejong ITS graph (`1,338` nodes, `2,035` edges; path = `57` nodes, `5,630.78 m`; `reroute_triggers = 90` identical in both):

| Workload | Python / NetworkX (`benchmark_route_planner.py`) | **C++17 (`g++ -std=c++17 -O3`, WSL)** | Speedup |
|---|---:|---:|---:|
| `A*` × 100 queries | 32.10 ms (mean `320.95 µs`, p95 `431.30 µs`) | **0.67 ms** (mean `6.73 µs`, p95 `6.35 µs`) | **~48×** |
| Map-match + Deviation × 10,000 | 39.18 ms (mean `3.92 µs`) | **0.26 ms** (mean `0.03 µs`) | **~151×** |

> Compiled cleanly with zero warnings under `-std=c++17 -O3 -Wall -Wextra -Wpedantic`. (`mean > p95` on `A*` reflects cold first-query cache warmup.)

## Build & Run
```bash
# Option A: CMake
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --config Release
./cpp/build/route_bench cpp/sejong_nodes.csv cpp/sejong_edges.csv

# Option B: Direct g++
g++ -std=c++17 -O3 -Wall -Wextra cpp/route_planner.cpp cpp/benchmark.cpp -o route_bench
./route_bench cpp/sejong_nodes.csv cpp/sejong_edges.csv
```
