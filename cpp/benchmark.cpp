#include "route_planner.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

int main(int argc, char** argv) {
    const std::string nodes_csv = (argc > 1) ? argv[1] : "sejong_nodes.csv";
    const std::string edges_csv = (argc > 2) ? argv[2] : "sejong_edges.csv";
    constexpr int kQueries = 100;
    constexpr int kMatchSteps = 10000;

    ad2d::RoadGraph graph;
    if (!graph.load_csv(nodes_csv, edges_csv)) {
        std::cerr << "Failed to load CSV graph: " << nodes_csv << ", " << edges_csv << "\n";
        return 1;
    }
    std::cout << "Loaded graph: " << graph.num_nodes() << " nodes, "
              << graph.num_edges() << " edges\n";

    // Same Sejong 시청 -> 정부청사 1동 coordinates used in scripts/build_sejong_route.py
    int start = graph.nearest_node(225899.0, 431346.0);
    int goal = graph.nearest_node(223561.0, 434003.0);

    std::vector<double> lat_us;
    lat_us.reserve(kQueries);
    ad2d::RouteResult last;
    for (int i = 0; i < kQueries; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        last = graph.astar(start, goal);
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        lat_us.push_back(us);
    }
    if (!last.found) {
        std::cerr << "No path found.\n";
        return 1;
    }

    double total_ms = std::accumulate(lat_us.begin(), lat_us.end(), 0.0) / 1000.0;
    std::sort(lat_us.begin(), lat_us.end());
    double mean_us = (total_ms * 1000.0) / kQueries;
    double p95_us = lat_us[static_cast<std::size_t>(0.95 * (kQueries - 1))];

    std::cout << std::fixed << std::setprecision(2)
              << "A* path: " << last.path.size() << " nodes, "
              << last.total_length_m << " m\n"
              << "A* x" << kQueries << ": total=" << total_ms << " ms, "
              << "mean=" << mean_us << " us, p95=" << p95_us << " us\n";

    // Build polyline from A* path for deviation-detector benchmark.
    std::vector<std::pair<double, double>> poly;
    poly.reserve(last.path.size());
    for (int idx : last.path) {
        const auto& n = graph.nodes()[idx];
        poly.emplace_back(n.x, n.y);
    }
    ad2d::RouteDeviationDetector detector(poly, 15.0, 3);
    int reroutes = 0;
    auto m0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kMatchSteps; ++i) {
        const auto& p = poly[i % poly.size()];
        double offset = ((i % 200) >= 195) ? 25.0 : 1.5;
        auto m = detector.update(p.first + offset, p.second);
        if (m.trigger_reroute) ++reroutes;
    }
    auto m1 = std::chrono::steady_clock::now();
    double match_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
    std::cout << "Match/Deviation x" << kMatchSteps << ": total=" << match_ms
              << " ms, mean=" << (match_ms * 1000.0 / kMatchSteps)
              << " us, reroute_triggers=" << reroutes << "\n";
    return 0;
}
