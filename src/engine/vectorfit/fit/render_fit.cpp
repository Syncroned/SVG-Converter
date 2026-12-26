#include "vectorfit/fit/render_fit.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <sstream>
#include <cstdio>
#include <array>

namespace gr::vf {

namespace {

constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";
constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

std::string strip_px(const std::string& s) {
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "px") == 0) return s.substr(0, s.size() - 2);
    return s;
}

}  // namespace

std::optional<double> aspect_ratio(const Element& root) {
    try {
        std::string w = strip_px(root.get("width", ""));
        std::string h = strip_px(root.get("height", ""));
        if (!w.empty() && !h.empty()) {
            double ratio = std::stod(w) / std::stod(h);
            if (std::isfinite(ratio)) return ratio;
        }
        throw std::runtime_error("no ratio");
    } catch (...) {
        std::string boxs = root.get("viewBox", "");
        for (char& c : boxs)
            if (c == ',') c = ' ';
        std::istringstream in(boxs);
        std::vector<double> box;
        double v;
        while (in >> v) box.push_back(v);
        if (box.size() == 4 && box[3] > 0) return box[2] / box[3];
        return std::nullopt;
    }
}

double similarity(const Pixels& a, const Pixels& b) {
    double uni = 0, error = 0;
    size_t n = (size_t)a.w * a.h;
    for (size_t i = 0; i < n; ++i) {
        const double* pa = &a.data[i * 4];
        const double* pb = &b.data[i * 4];
        uni += std::max(pa[3], pb[3]);
        double m = 0;
        for (int c = 0; c < 4; ++c) m = std::max(m, std::abs(pa[c] - pb[c]));
        error += m;
    }
    return uni ? 1 - error / uni : 1.0;
}

namespace {

struct MaskEntry {
    std::string name;
    std::vector<char> mask;
    int count;
};

// cache of masks per (w,h) - mirrors lru_cache(maxsize=64)
std::vector<MaskEntry> masks(int w, int h) {
    static std::vector<std::pair<std::pair<int, int>, std::vector<MaskEntry>>> cache;
    for (auto& [key, val] : cache)
        if (key.first == w && key.second == h) return val;
    std::vector<MaskEntry> out;
    auto add = [&](const std::string& name, std::vector<char> mask, int count) {
        if (count) out.push_back({name, std::move(mask), count});
    };
    {
        std::vector<char> full((size_t)w * h), slope((size_t)w * h), quarter((size_t)w * h), outline((size_t)w * h);
        int cf = 0, cs = 0, cq = 0, co = 0;
        for (int j = 0; j < h; ++j)
            for (int i = 0; i < w; ++i) {
                double x = (i + 0.5) / w;
                double y = (j + 0.5) / h;
                double radial = (1 - x) * (1 - x) + (1 - y) * (1 - y);
                bool f = (x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5) <= 0.25;
                bool s = x + y >= 1;
                bool q = radial <= 1;
                bool o = q && radial >= 0.81;
                full[(size_t)j * w + i] = f;
                slope[(size_t)j * w + i] = s;
                quarter[(size_t)j * w + i] = q;
                outline[(size_t)j * w + i] = o;
                cf += f;
                cs += s;
                cq += q;
                co += o;
            }
        add("full-circle", std::move(full), cf);
        add("slope", std::move(slope), cs);
        add("quarter-circle", std::move(quarter), cq);
        add("quarter-circle-outline", std::move(outline), co);
    }
    cache.emplace_back(std::make_pair(w, h), out);
    if (cache.size() > 64) cache.erase(cache.begin());
    return out;
}

// total: 5-vector integral sums (r,g,b,a,sumsq). Returns (mean4, placement, error)
struct TileFit {
    std::array<double, 4> mean;
    std::string name;
    Cplx offset;
    double u;    // sx*w (real scale)
    double vim;  // sy*h (imag scale coefficient)
    double error;
};

TileFit best_tile(const Pixels& pixels, int x0, int y0, int w, int h, const std::array<double, 5>& total) {
    TileFit out;
    double area = (double)w * h;
    double best = 0;
    for (int c = 0; c < 4; ++c) {
        out.mean[c] = total[c] / area;
        best += total[c] * out.mean[c];
    }
    out.name = "square";
    out.offset = Cplx(0, 0);
    out.u = w;
    out.vim = h;
    if (std::min(w, h) >= 3 && total[3] < 254.99 * area) {
        for (const auto& [name, mask, count] : masks(w, h)) {
            for (int flip = 0; flip < 4; ++flip) {
                int sx = (flip & 1) ? -1 : 1;
                int sy = (flip & 2) ? -1 : 1;
                std::array<double, 4> color{};
                for (int j = 0; j < h; ++j)
                    for (int i = 0; i < w; ++i) {
                        // mask[::sy, ::sx] indexing: reverse rows/cols when negative
                        int mi = sx < 0 ? w - 1 - i : i;
                        int mj = sy < 0 ? h - 1 - j : j;
                        if (!mask[(size_t)mj * w + mi]) continue;
                        const double* px = pixels.at(x0 + i, y0 + j);
                        for (int c = 0; c < 4; ++c) color[c] += px[c];
                    }
                double gain = 0;
                for (int c = 0; c < 4; ++c) gain += color[c] * color[c];
                gain /= count;
                if (gain > best) {
                    best = gain;
                    for (int c = 0; c < 4; ++c) out.mean[c] = color[c] / count;
                    out.name = name;
                    out.offset = Cplx(sx < 0 ? w : 0, sy < 0 ? h : 0);
                    out.u = sx * (double)w;
                    out.vim = sy * (double)h;
                }
                if (name == "full-circle") break;
            }
        }
    }
    out.error = total[4] - best;
    return out;
}

}  // namespace

std::vector<TileOut> tiles(const Pixels& pixels, int budget, double error_scale) {
    int w = pixels.w, h = pixels.h;
    // integral image over 5 features
    int W = w + 1, H = h + 1;
    std::vector<std::array<double, 5>> sums((size_t)W * H);
    for (auto& s : sums) s.fill(0);
    for (int j = 1; j <= h; ++j)
        for (int i = 1; i <= w; ++i) {
            const double* px = pixels.at(i - 1, j - 1);
            auto& s = sums[(size_t)j * W + i];
            const auto& up = sums[(size_t)(j - 1) * W + i];
            const auto& left = sums[(size_t)j * W + (i - 1)];
            const auto& diag = sums[(size_t)(j - 1) * W + (i - 1)];
            double sq = 0;
            for (int c = 0; c < 4; ++c) {
                sq += px[c] * px[c];
                s[c] = px[c] + up[c] + left[c] - diag[c];
            }
            s[4] = sq + up[4] + left[4] - diag[4];
        }
    auto region_sum = [&](int x, int y, int r, int b) {
        std::array<double, 5> out{};
        const auto& br = sums[(size_t)b * W + r];
        const auto& bx = sums[(size_t)b * W + x];
        const auto& yr = sums[(size_t)y * W + r];
        const auto& yx = sums[(size_t)y * W + x];
        for (int c = 0; c < 5; ++c) out[c] = br[c] - bx[c] - yr[c] + yx[c];
        return out;
    };

    using Box = std::array<int, 4>;  // x,y,r,b
    struct Leaf {
        std::array<double, 4> color;
        std::string name;
        Cplx offset;
        double u, vim;
    };
    // insertion-ordered map of leaves
    std::vector<std::pair<Box, Leaf>> leaf_order;
    auto leaf_find = [&](const Box& b) -> long long {
        for (size_t i = 0; i < leaf_order.size(); ++i)
            if (leaf_order[i].first == b) return (long long)i;
        return -1;
    };

    struct Pending {
        double key;  // negative priority
        Box box;
        std::pair<Box, Box> children;
    };
    struct Cmp {
        bool operator()(const Pending& a, const Pending& b) const {
            if (a.key != b.key) return a.key > b.key;  // min-heap by key
            return a.box > b.box;
        }
    };
    std::priority_queue<Pending, std::vector<Pending>, Cmp> pending;

    std::function<void(Box)> add = [&](Box box) {
        int x = box[0], y = box[1], r = box[2], b = box[3];
        int area = (r - x) * (b - y);
        auto total = region_sum(x, y, r, b);
        TileFit fit = best_tile(pixels, x, y, r - x, b - y, total);
        leaf_order.push_back({box, Leaf{fit.mean, fit.name, fit.offset, fit.u, fit.vim}});
        if (fit.error <= area * error_scale || (fit.name != "square" && fit.error <= total[4] * 0.003)) return;
        std::array<double, 4> mean{};
        for (int c = 0; c < 4; ++c) mean[c] = total[c] / area;
        double meansq = 0;
        for (int c = 0; c < 4; ++c) meansq += mean[c] * mean[c];
        double savings = total[4] - area * meansq - fit.error;
        double bestgain = -1;
        std::pair<Box, Box> children{};
        for (int orient = 0; orient < 2; ++orient) {
            bool vertical = orient == 0;
            int start = vertical ? x : y;
            int stop = vertical ? r : b;
            if (stop - start < 2) continue;
            int otherdim = area / (stop - start);
            for (int cut = start + 1; cut < stop; ++cut) {
                std::array<double, 5> partial;
                if (vertical) partial = region_sum(x, y, cut, b);
                else partial = region_sum(x, y, r, cut);
                int n = (cut - start) * otherdim;
                double gain = 0;
                for (int c = 0; c < 4; ++c) {
                    double d = partial[c] - n * mean[c];
                    gain += d * d;
                }
                gain = gain * area / ((double)n * (area - n));
                if (gain > bestgain) {
                    bestgain = gain;
                    if (vertical) children = {Box{x, y, cut, b}, Box{cut, y, r, b}};
                    else children = {Box{x, y, r, cut}, Box{x, cut, r, b}};
                }
            }
        }
        if (bestgain >= 0) {
            double key = -std::max(bestgain - savings, fit.error * 0.02);
            pending.push({key, box, children});
        }
    };

    add({0, 0, w, h});
    long long li = leaf_find({0, 0, w, h});
    int visible = li >= 0 && leaf_order[li].second.color[3] >= 0.5 ? 1 : 0;
    while (!pending.empty() && visible < budget) {
        Pending top = pending.top();
        pending.pop();
        long long pi = leaf_find(top.box);
        if (pi < 0) continue;
        bool was_visible = leaf_order[pi].second.color[3] >= 0.5;
        leaf_order.erase(leaf_order.begin() + pi);
        visible -= was_visible ? 1 : 0;
        for (const Box& child : {top.children.first, top.children.second}) {
            add(child);
            long long ci = leaf_find(child);
            if (ci >= 0 && leaf_order[ci].second.color[3] >= 0.5) visible += 1;
        }
    }

    std::vector<TileOut> out;
    for (const auto& [box, leaf] : leaf_order) {
        const auto& color = leaf.color;
        if (color[3] < 0.5) continue;
        int rgb[3];
        for (int c = 0; c < 3; ++c)
            rgb[c] = std::min(255, std::max(0, (int)std::lrint(color[c] * 255 / color[3])));
        char hex[8];
        snprintf(hex, sizeof hex, "#%02x%02x%02x", rgb[0], rgb[1], rgb[2]);
        TileOut t;
        t.attrs["fill"] = hex;
        if (color[3] < 254.999) {
            char buf[32];
            snprintf(buf, sizeof buf, "%.6g", color[3] / 255);
            t.attrs["fill-opacity"] = buf;
        }
        t.piece.name = leaf.name;
        t.piece.origin = Cplx(box[0], box[1]) + leaf.offset;
        t.piece.x = leaf.u;
        t.piece.y = Cplx(0, leaf.vim);
        out.push_back(t);
    }
    return out;
}

ElementPtr outlined(const Element& root, int width, int height) {
    std::string svg = SVGNS;
    auto result = std::make_shared<Element>();
    result->tag = root.tag;
    result->attrs = root.attrs;
    if (!result->has("viewBox")) {
        std::string vb = "0 0 " + strip_px(root.get("width", "300")) + " " + strip_px(root.get("height", "150"));
        result->set("viewBox", vb);
    }
    result->set("width", std::to_string(width));
    result->set("height", std::to_string(height));
    auto defs = std::make_shared<Element>();
    defs->tag = svg + "defs";
    result->append(defs);
    ElementPtr root_defs;
    for (const auto& child : root.children)
        if (child->tag == svg + "defs") {
            root_defs = child;
            break;
        }
    if (root_defs) {
        for (const auto& shape : root_defs->children) {
            auto copy = shape->deepcopy();
            copy->set("fill", "none");
            copy->set("stroke", "#ff0000");
            copy->set("stroke-width", "1.25");
            copy->set("stroke-linejoin", "round");
            copy->set("vector-effect", "non-scaling-stroke");
            defs->append(copy);
        }
    }
    auto overlay = [&](auto& self, const Element& parent, ElementPtr group) -> void {
        for (const auto& node : parent.children) {
            std::vector<std::pair<std::string, std::string>> keep;
            for (const auto& key : {"transform", "visibility", "display"}) {
                auto v = node->get(key);
                if (v) keep.emplace_back(key, *v);
            }
            if (node->tag == svg + "g") {
                auto sub = std::make_shared<Element>();
                sub->tag = svg + "g";
                for (const auto& [k, v] : keep) sub->set(k, v);
                group->append(sub);
                self(self, *node, sub);
            } else if (node->tag == svg + "use") {
                auto use = std::make_shared<Element>();
                use->tag = svg + "use";
                for (const auto& [k, v] : keep) use->set(k, v);
                use->set(HREFNS, node->get(HREFNS, ""));
                group->append(use);
            }
        }
    };
    auto group = std::make_shared<Element>();
    group->tag = svg + "g";
    group->set("shape-rendering", "geometricPrecision");
    result->append(group);
    overlay(overlay, root, group);
    return result;
}

}  // namespace gr::vf
