#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ad2d {

struct Node {
    std::string id;
    double x = 0.0;
    double y = 0.0;
};

struct Edge {
    int to = -1;
    double length_m = 0.0;
};

struct RouteResult {
    bool found = false;
    std::vector<int> path;
    double total_length_m = 0.0;
};

struct MatchResult {
    int segment_idx = -1;
    double lateral_error_m = 0.0;
    double proj_x = 0.0;
    double proj_y = 0.0;
    bool off_route = false;
    bool trigger_reroute = false;
};

class RoadGraph {
public:
    bool load_csv(const std::string& nodes_csv, const std::string& edges_csv);

    int nearest_node(double x, double y) const;
    RouteResult astar(int start_idx, int goal_idx) const;

    const std::vector<Node>& nodes() const { return nodes_; }
    std::size_t num_nodes() const { return nodes_.size(); }
    std::size_t num_edges() const { return edge_count_; }

private:
    double heuristic(int u, int v) const;

    std::vector<Node> nodes_;
    std::unordered_map<std::string, int> id_to_idx_;
    std::vector<std::vector<Edge>> adj_;
    std::size_t edge_count_ = 0;
};

class RouteDeviationDetector {
public:
    RouteDeviationDetector(
        std::vector<std::pair<double, double>> polyline,
        double deviation_threshold_m = 15.0,
        int hysteresis_steps = 3);

    void reset();
    MatchResult update(double x, double y);

private:
    std::vector<std::pair<double, double>> polyline_;
    double threshold_m_;
    int hysteresis_steps_;
    int last_seg_idx_ = 0;
    int off_route_streak_ = 0;
};

}  // namespace ad2d
