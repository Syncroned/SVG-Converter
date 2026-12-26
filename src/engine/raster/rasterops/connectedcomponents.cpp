#include "raster/rasterops.hpp"
#include "core/parallel.hpp"
#include "exact/cvsvd.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>

namespace gr {

std::pair<int, Array2D<int>> connected_components(const MaskU8& mask) {
    Array2D<int> labels(mask.rows, mask.cols, 0);
    int next_label = 1;
    std::vector<int> parent(1, 0);
    auto find = [&](int x) {
        std::vector<int> path;
        while (parent[x] != x) {
            path.push_back(x);
            x = parent[x];
        }
        for (int p : path) parent[p] = x;
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[b] = a;
    };
    static const int nb[4][2] = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}};
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask(y, x)) continue;
            std::vector<int> neighbours;
            for (auto& o : nb) {
                int xx = x + o[0], yy = y + o[1];
                if (xx >= 0 && xx < mask.cols && yy >= 0 && labels(yy, xx) > 0)
                    neighbours.push_back(labels(yy, xx));
            }
            if (neighbours.empty()) {
                labels(y, x) = next_label;
                parent.push_back(next_label);
                ++next_label;
            } else {
                int m = *std::min_element(neighbours.begin(), neighbours.end());
                labels(y, x) = m;
                for (int other : neighbours) unite(m, other);
            }
        }
    // relabel compactly in scan order like cv2
    std::vector<int> remap(next_label, 0);
    int count = 0;
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask(y, x)) continue;
            int root = find(labels(y, x));
            if (!remap[root]) remap[root] = ++count;
            labels(y, x) = remap[root];
        }
    // cv2.connectedComponents semantics: return value includes the background label
    return {count + 1, labels};
}

}  // namespace gr
