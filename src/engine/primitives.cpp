// Port of primitives.py - primitive asset access and affine matrix helpers.

#include "primitives.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>

#include "svg/svgpath.hpp"
#include "svg/xml.hpp"
#include "vectorfit/scene/embedded_shapes.hpp"

namespace gr {

const char* PRIMITIVE_NAMES[5] = {"square", "full-circle", "quarter-circle", "quarter-circle-outline", "slope"};

const std::string& primitive_svg(const std::string& name) {
    static std::map<std::string, std::string> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    const std::string* svg = vf::embedded_shape(name);
    if (!svg) throw std::runtime_error("unknown primitive " + name);
    auto [pos, _] = cache.emplace(name, *svg);
    return pos->second;
}

const std::string& primitive_body(const std::string& name) {
    static std::map<std::string, std::string> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    auto root = xml::parse(primitive_svg(name));
    std::string body;
    for (auto& child : root->children) body += xml::tostring(*child);
    auto [pos, _] = cache.emplace(name, body);
    return pos->second;
}

namespace {

std::vector<std::pair<double, double>> sample_path(const std::string& d, int samples_per_curve = 32) {
    auto segments = parse_path(d);
    std::vector<Cplx> points;
    for (const auto& segment : segments) {
        int count;
        if (segment->is_line())
            count = 2;
        else if (segment->is_arc() || segment->is_cubic() || segment->is_quadratic())
            count = samples_per_curve;
        else
            count = 16;
        int start_index = points.empty() ? 0 : 1;
        for (int i = start_index; i <= count; ++i) points.push_back(segment->point((double)i / count));
    }
    if (!points.empty() && std::abs(points.front() - points.back()) < 1e-8) points.pop_back();
    std::vector<std::pair<double, double>> out;
    for (Cplx p : points) out.push_back({p.real(), p.imag()});
    return out;
}

std::vector<std::pair<double, double>> compute_primitive_polygon(const std::string& name) {
    auto root = xml::parse(primitive_svg(name));
    if (root->children.empty()) throw std::runtime_error("empty primitive " + name);
    const xml::Element& child = *root->children[0];
    std::string tag = child.tag;
    auto pos = tag.rfind('}');
    if (pos != std::string::npos) tag = tag.substr(pos + 1);
    if (tag == "rect") return {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    if (tag == "circle") {
        double cx = std::stod(child.get("cx", "0.5"));
        double cy = std::stod(child.get("cy", "0.5"));
        double r = std::stod(child.get("r", "0.5"));
        std::vector<std::pair<double, double>> out;
        for (int i = 0; i < 96; ++i) {
            double angle = 2.0 * M_PI * i / 96;
            out.push_back({cx + r * std::cos(angle), cy + r * std::sin(angle)});
        }
        return out;
    }
    if (tag == "path") return sample_path(child.get("d", ""));
    throw std::runtime_error("unsupported primitive element " + tag + " in " + name);
}

}  // namespace

const std::vector<std::pair<double, double>>& primitive_polygon(const std::string& name) {
    static std::map<std::string, std::vector<std::pair<double, double>>> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    auto [pos, _] = cache.emplace(name, compute_primitive_polygon(name));
    return pos->second;
}

Mat3 compose(std::initializer_list<Mat3> matrices) {
    Mat3 out = Mat3::identity();
    for (const auto& m : matrices) out = out * m;
    return out;
}

std::vector<std::pair<double, double>> transform_points(const std::vector<std::pair<double, double>>& points,
                                                        const Mat3& matrix) {
    // python: (matrix @ hom.T).T[:, :2] - a dgemm matmul; replicate exactly.
    size_t n = points.size();
    std::vector<std::pair<double, double>> out(n);
    std::vector<double> bc(3 * n);
    for (size_t j = 0; j < n; ++j) {
        bc[0 * n + j] = points[j].first;
        bc[1 * n + j] = points[j].second;
        bc[2 * n + j] = 1.0;
    }
    std::vector<double> c(3 * n);
    if (n > 0 && lapackbind::matmul(&matrix.v[0][0], bc.data(), c.data(), 3, 3, (int64_t)n)) {
        for (size_t j = 0; j < n; ++j) out[j] = {c[0 * n + j], c[1 * n + j]};
        return out;
    }
    for (size_t j = 0; j < n; ++j) {
        double x = matrix(0, 0) * points[j].first + matrix(0, 1) * points[j].second + matrix(0, 2);
        double y = matrix(1, 0) * points[j].first + matrix(1, 1) * points[j].second + matrix(1, 2);
        out[j] = {x, y};
    }
    return out;
}

std::string matrix_svg(const Mat3& matrix) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "matrix(%.9g %.9g %.9g %.9g %.9g %.9g)", matrix(0, 0), matrix(1, 0), matrix(0, 1),
                  matrix(1, 1), matrix(0, 2), matrix(1, 2));
    return buf;
}

}  // namespace gr
