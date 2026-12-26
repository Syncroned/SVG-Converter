#pragma once

// scipy.spatial.cKDTree replacement: nearest-neighbour distance queries and
// ball queries over 2D point sets. Proper balanced kd-tree with pruning.

#include <algorithm>
#include <cmath>
#include <vector>

namespace gr {

class KDTree2 {
public:
    explicit KDTree2(const std::vector<std::pair<double, double>>& points) : pts_(points) {
        nodes_.resize(points.size());
        order_.resize(points.size());
        for (size_t i = 0; i < points.size(); ++i) order_[i] = i;
        root_ = build(0, (int)points.size(), 0);
    }

    double query(double x, double y) const {
        if (pts_.empty()) return 1e300;
        double best = 1e300;
        search(root_, x, y, best);
        return std::sqrt(best);
    }

    std::vector<double> query(const std::vector<std::pair<double, double>>& points) const {
        std::vector<double> out;
        out.reserve(points.size());
        for (auto [x, y] : points) out.push_back(query(x, y));
        return out;
    }

    std::vector<size_t> query_ball_point(double x, double y, double radius) const {
        std::vector<size_t> out;
        ball(root_, x, y, radius * radius, out);
        std::sort(out.begin(), out.end());
        return out;
    }

    std::pair<std::vector<std::vector<double>>, std::vector<std::vector<size_t>>>
    query_self(int k) const {
        size_t n = pts_.size();
        std::vector<std::vector<double>> dists(n);
        std::vector<std::vector<size_t>> indices(n);
        for (size_t i = 0; i < n; ++i) {
            std::vector<std::pair<double, size_t>> all;
            all.reserve(n);
            for (size_t j = 0; j < n; ++j) {
                double dx = pts_[j].first - pts_[i].first;
                double dy = pts_[j].second - pts_[i].second;
                all.emplace_back(dx * dx + dy * dy, j);
            }
            std::sort(all.begin(), all.end());
            for (int t = 0; t < k && t < (int)n; ++t) {
                dists[i].push_back(std::sqrt(all[t].first));
                indices[i].push_back(all[t].second);
            }
        }
        return {dists, indices};
    }

private:
    struct Node {
        size_t point = 0;
        int left = -1, right = -1;
        int axis = 0;
    };

    std::vector<std::pair<double, double>> pts_;
    std::vector<Node> nodes_;
    std::vector<size_t> order_;
    int root_ = -1;
    int next_node_ = 0;

    int build(int lo, int hi, int depth) {
        if (lo >= hi) return -1;
        int axis = depth % 2;
        int mid = (lo + hi) / 2;
        std::nth_element(order_.begin() + lo, order_.begin() + mid, order_.begin() + hi,
                         [&](size_t a, size_t b) {
                             double ca = axis == 0 ? pts_[a].first : pts_[a].second;
                             double cb = axis == 0 ? pts_[b].first : pts_[b].second;
                             return ca < cb;
                         });
        int id = next_node_++;
        nodes_[id].point = order_[mid];
        nodes_[id].axis = axis;
        nodes_[id].left = build(lo, mid, depth + 1);
        nodes_[id].right = build(mid + 1, hi, depth + 1);
        return id;
    }

    void search(int node, double x, double y, double& best) const {
        if (node < 0) return;
        const Node& n = nodes_[node];
        const auto& p = pts_[n.point];
        double dx = p.first - x;
        double dy = p.second - y;
        double d2 = dx * dx + dy * dy;
        if (d2 < best) best = d2;
        double split = n.axis == 0 ? p.first : p.second;
        double target = n.axis == 0 ? x : y;
        double diff = target - split;
        int near_child = diff < 0 ? n.left : n.right;
        int far_child = diff < 0 ? n.right : n.left;
        search(near_child, x, y, best);
        if (diff * diff < best) search(far_child, x, y, best);
    }

    void ball(int node, double x, double y, double r2, std::vector<size_t>& out) const {
        if (node < 0) return;
        const Node& n = nodes_[node];
        const auto& p = pts_[n.point];
        double dx = p.first - x;
        double dy = p.second - y;
        if (dx * dx + dy * dy <= r2) out.push_back(n.point);
        double split = n.axis == 0 ? p.first : p.second;
        double target = n.axis == 0 ? x : y;
        double diff = target - split;
        int near_child = diff < 0 ? n.left : n.right;
        int far_child = diff < 0 ? n.right : n.left;
        ball(near_child, x, y, r2, out);
        if (diff * diff <= r2) ball(far_child, x, y, r2, out);
    }
};

}  // namespace gr
