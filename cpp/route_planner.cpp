#include "route_planner.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

namespace ad2d {

namespace {

bool split_csv_line(const std::string& line, std::vector<std::string>& out) {
    out.clear();
    if (line.empty()) return false;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, ',')) {
        if (!field.empty() && field.back() == '\r') field.pop_back();
        out.push_back(field);
    }
    return !out.empty();
}

}  // namespace

bool RoadGraph::load_csv(const std::string& nodes_csv, const std::string& edges_csv) {
    nodes_.clear();
    id_to_idx_.clear();
    adj_.clear();
    edge_count_ = 0;

    std::ifstream nf(nodes_csv);
    if (!nf.is_open()) return false;
    std::string line;
    std::vector<std::string> cols;
    std::getline(nf, line);  // skip header
    while (std::getline(nf, line)) {
        if (!split_csv_line(line, cols) || cols.size() < 3) continue;
        Node node{cols[0], std::stod(cols[1]), std::stod(cols[2])};
        int idx = static_cast<int>(nodes_.size());
        id_to_idx_[node.id] = idx;
        nodes_.push_back(std::move(node));
    }
    adj_.resize(nodes_.size());

    std::ifstream ef(edges_csv);
    if (!ef.is_open()) return false;
    std::getline(ef, line);  // skip header
    while (std::getline(ef, line)) {
        if (!split_csv_line(line, cols) || cols.size() < 3) continue;
        auto it_u = id_to_idx_.find(cols[0]);
        auto it_v = id_to_idx_.find(cols[1]);
        if (it_u == id_to_idx_.end() || it_v == id_to_idx_.end()) continue;
        double len = std::stod(cols[2]);
        adj_[it_u->second].push_back(Edge{it_v->second, len});
        ++edge_count_;
    }
    return !nodes_.empty();
}

int RoadGraph::nearest_node(double x, double y) const {
    int best = -1;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (int i = 0; i < static_cast<int>(nodes_.size()); ++i) {
        double dx = nodes_[i].x - x;
        double dy = nodes_[i].y - y;
        double d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = i;
        }
    }
    return best;
}

double RoadGraph::heuristic(int u, int v) const {
    double dx = nodes_[u].x - nodes_[v].x;
    double dy = nodes_[u].y - nodes_[v].y;
    return std::sqrt(dx * dx + dy * dy);
}

RouteResult RoadGraph::astar(int start_idx, int goal_idx) const {
    RouteResult res;
    if (start_idx < 0 || goal_idx < 0 ||
        static_cast<std::size_t>(start_idx) >= nodes_.size() ||
        static_cast<std::size_t>(goal_idx) >= nodes_.size()) {
        return res;
    }

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> g_score(nodes_.size(), inf);
    std::vector<int> came_from(nodes_.size(), -1);
    std::vector<uint8_t> closed(nodes_.size(), 0);

    using QueueItem = std::pair<double, int>;  // (f_score, node_idx)
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> open;

    g_score[start_idx] = 0.0;
    open.emplace(heuristic(start_idx, goal_idx), start_idx);

    while (!open.empty()) {
        int current = open.top().second;
        open.pop();

        if (current == goal_idx) {
            res.found = true;
            res.total_length_m = g_score[goal_idx];
            for (int cur = goal_idx; cur != -1; cur = came_from[cur]) {
                res.path.push_back(cur);
            }
            std::reverse(res.path.begin(), res.path.end());
            return res;
        }
        if (closed[current]) continue;
        closed[current] = 1;

        for (const auto& e : adj_[current]) {
            if (closed[e.to]) continue;
            double tentative = g_score[current] + e.length_m;
            if (tentative < g_score[e.to]) {
                came_from[e.to] = current;
                g_score[e.to] = tentative;
                double f = tentative + heuristic(e.to, goal_idx);
                open.emplace(f, e.to);
            }
        }
    }
    return res;
}

RouteDeviationDetector::RouteDeviationDetector(
    std::vector<std::pair<double, double>> polyline,
    double deviation_threshold_m,
    int hysteresis_steps)
    : polyline_(std::move(polyline)),
      threshold_m_(deviation_threshold_m),
      hysteresis_steps_(std::max(1, hysteresis_steps)) {}

void RouteDeviationDetector::reset() {
    last_seg_idx_ = 0;
    off_route_streak_ = 0;
}

MatchResult RouteDeviationDetector::update(double x, double y) {
    MatchResult res;
    if (polyline_.size() < 2) return res;

    double best_d2 = std::numeric_limits<double>::infinity();
    int best_seg = last_seg_idx_;
    double best_px = polyline_.front().first;
    double best_py = polyline_.front().second;

    const int n_seg = static_cast<int>(polyline_.size()) - 1;
    // Search forward window first, fall back to full scan if off-route.
    int begin = std::max(0, last_seg_idx_ - 2);
    int end = std::min(n_seg, last_seg_idx_ + 8);

    auto scan_range = [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i) {
            double ax = polyline_[i].first;
            double ay = polyline_[i].second;
            double bx = polyline_[i + 1].first;
            double by = polyline_[i + 1].second;
            double vx = bx - ax;
            double vy = by - ay;
            double seg_len2 = vx * vx + vy * vy;
            double t = 0.0;
            if (seg_len2 > 1e-12) {
                t = ((x - ax) * vx + (y - ay) * vy) / seg_len2;
                t = std::clamp(t, 0.0, 1.0);
            }
            double px = ax + t * vx;
            double py = ay + t * vy;
            double dx = x - px;
            double dy = y - py;
            double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_seg = i;
                best_px = px;
                best_py = py;
            }
        }
    };

    scan_range(begin, end);
    if (best_d2 > threshold_m_ * threshold_m_) {
        scan_range(0, n_seg);
    }

    res.segment_idx = best_seg;
    res.lateral_error_m = std::sqrt(best_d2);
    res.proj_x = best_px;
    res.proj_y = best_py;
    res.off_route = res.lateral_error_m > threshold_m_;

    if (res.off_route) {
        ++off_route_streak_;
        res.trigger_reroute = (off_route_streak_ >= hysteresis_steps_);
    } else {
        off_route_streak_ = 0;
        last_seg_idx_ = best_seg;
    }
    return res;
}

}  // namespace ad2d
