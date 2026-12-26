// Port of vectorfit/accuracy_fit.py - raster-verified protrusion trimming
// and additive high-accuracy repair.

#include "core/mat3.hpp"
#include "raster/rasterops.hpp"
#include "vectorfit/fit/accuracy_fit.hpp"
#include "vectorfit/scene/embedded_shapes.hpp"
#include "vectorfit/fit/render_fit.hpp"

#include <cmath>
#include <regex>
#include <set>
#include <map>
#include <sstream>
#include <functional>
#include <stdexcept>

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

namespace {

constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";
constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

inline std::string removeprefix(const std::string& s, const std::string& prefix) {
    return s.rfind(prefix, 0) == 0 ? s.substr(prefix.size()) : s;
}
inline std::string removesuffix(const std::string& s, const std::string& suffix) {
    if (suffix.size() <= s.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0)
        return s.substr(0, s.size() - suffix.size());
    return s;
}

}  // namespace

Mat3 parse_matrix_text(const std::string& value) {
    std::string inner = removesuffix(removeprefix(value, "matrix("), ")");
    std::istringstream in(inner);
    std::vector<double> v;
    double x;
    while (in >> x) v.push_back(x);
    if (v.size() != 6) throw std::runtime_error("bad matrix");
    return Mat3{{v[0], v[2], v[4]}, {v[1], v[3], v[5]}, {0, 0, 1}};
}

std::string matrix_text(const Mat3& m) {
    char buf[32];
    std::string out = "matrix(";
    double values[6] = {m(0,0), m(1,0), m(0,1), m(1,1), m(0,2), m(1,2)};
    for (int i = 0; i < 6; ++i) {
        snprintf(buf, sizeof buf, "%.12g", values[i]);
        if (i) out += " ";
        out += buf;
    }
    return out + ")";
}

Mat3 parse_transform(const std::string& value) {
    Mat3 result = Mat3::identity();
    if (value.empty()) return result;
    static const std::regex re(R"((matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\))");
    static const std::regex num_re(R"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)");
    for (std::sregex_iterator it(value.begin(), value.end(), re), end; it != end; ++it) {
        std::string name = (*it)[1];
        std::string args = (*it)[2];
        std::vector<double> numbers;
        for (std::sregex_iterator nit(args.begin(), args.end(), num_re), nend; nit != nend; ++nit)
            numbers.push_back(std::stod(nit->str()));
        Mat3 op = Mat3::identity();
        if (name == "matrix" && numbers.size() == 6) {
            op = Mat3{{numbers[0], numbers[2], numbers[4]}, {numbers[1], numbers[3], numbers[5]}, {0, 0, 1}};
        } else if (name == "translate") {
            op = Mat3::translation(numbers[0], numbers.size() > 1 ? numbers[1] : 0.0);
        } else if (name == "scale") {
            double sx = numbers[0];
            double sy = numbers.size() > 1 ? numbers[1] : sx;
            op = Mat3{{sx, 0, 0}, {0, sy, 0}, {0, 0, 1}};
        } else if (name == "rotate") {
            double angle = numbers[0] * 3.14159265358979323846 / 180;
            double c = std::cos(angle), s = std::sin(angle);
            op = Mat3{{c, -s, 0}, {s, c, 0}, {0, 0, 1}};
            if (numbers.size() == 3)
                op = Mat3::translation(numbers[1], numbers[2]) * op * Mat3::translation(-numbers[1], -numbers[2]);
        } else if (name == "skewX") {
            op = Mat3{{1, std::tan(numbers[0] * 3.14159265358979323846 / 180), 0}, {0, 1, 0}, {0, 0, 1}};
        } else {
            op = Mat3{{1, 0, 0}, {std::tan(numbers[0] * 3.14159265358979323846 / 180), 1, 0}, {0, 0, 1}};
        }
        result = result * op;
    }
    return result;
}

// primitive_mask over an array of world points (accuracy_fit's own module-local
// variant in python; static here to avoid clashing with geometry_refine's export)
static std::vector<char> primitive_mask(const std::string& name, const Mat3& matrix,
                                        const std::vector<std::pair<double, double>>& points) {
    Mat3 inv = matrix.inverse();
    std::vector<char> out(points.size());
    double eps = 1e-9;
    for (size_t i = 0; i < points.size(); ++i) {
        double lx = inv(0,0) * points[i].first + inv(0,1) * points[i].second + inv(0,2);
        double ly = inv(1,0) * points[i].first + inv(1,1) * points[i].second + inv(1,2);
        double u = lx, v = ly;
        bool inside;
        if (name == "square") {
            inside = u >= -eps && v >= -eps && u <= 1 + eps && v <= 1 + eps;
        } else if (name == "slope") {
            inside = u <= 1 + eps && v <= 1 + eps && u + v >= 1 - eps;
        } else if (name == "full-circle") {
            inside = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) <= 0.25 + eps;
        } else {
            double radius = (1 - u) * (1 - u) + (1 - v) * (1 - v);
            inside = u <= 1 + eps && v <= 1 + eps && radius <= 1 + eps;
            if (name == "quarter-circle-outline") inside = inside && radius >= 0.81 - eps;
        }
        out[i] = inside;
    }
    return out;
}

struct ViewMapping {
    double scale, tx, ty;
    std::array<double, 4> vb;
};

ViewMapping view_mapping(const Element& root, int width, int height) {
    std::string boxs = root.get("viewBox", "");
    for (char& c : boxs)
        if (c == ',') c = ' ';
    std::istringstream in(boxs);
    std::vector<double> box;
    double v;
    while (in >> v) box.push_back(v);
    if (box.size() != 4)
        return {1.0, 0.0, 0.0, {0.0, 0.0, (double)width, (double)height}};
    double scale = std::min(width / box[2], height / box[3]);
    double tx = (width - box[2] * scale) / 2;
    double ty = (height - box[3] * scale) / 2;
    return {scale, tx, ty, {box[0], box[1], box[2], box[3]}};
}

std::vector<std::pair<double, double>> raster_points(const Element& root, int width, int height) {
    auto [scale, tx, ty, vb] = view_mapping(root, width, height);
    std::vector<std::pair<double, double>> out;
    out.reserve((size_t)width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            out.emplace_back((x + 0.5 - tx) / scale + vb[0], (y + 0.5 - ty) / scale + vb[1]);
    return out;
}

std::vector<Placement> use_placements(const ElementPtr& root) {
    // parent lookup - python {child: node for node in root.iter() for child in node}
    std::map<Element*, ElementPtr> parent;
    std::function<void(const ElementPtr&)> scan = [&](const ElementPtr& node) {
        for (const auto& child : node->children) {
            parent[child.get()] = node;
            scan(child);
        }
    };
    scan(root);
    std::vector<Placement> out;
    std::string svg = SVGNS;
    std::function<void(const ElementPtr&, const Mat3&)> walk = [&](const ElementPtr& node, const Mat3& matrix) {
        for (const auto& child : node->children) {
            if (child->tag == svg + "defs") continue;
            Mat3 world = matrix * parse_transform(child->get("transform", ""));
            if (child->tag == svg + "use") {
                out.push_back({parent[child.get()], child, matrix, world});
            } else {
                walk(child, world);
            }
        }
    };
    walk(root, Mat3::identity());
    return out;
}

Mat3 unit_center_shrink(const Mat3& matrix, double factor) {
    double center = 0.5;
    Mat3 local{{factor, 0, center * (1 - factor)}, {0, factor, center * (1 - factor)}, {0, 0, 1}};
    return matrix * local;
}

std::pair<ElementPtr, TrimStats> trim_protrusions(const Element& root, const Pixels& target, int erode,
                                                  int max_steps, int threshold) {
    ElementPtr fitted = xml::parse(xml::tostring(root));
    int height = target.h, width = target.w;
    auto points = raster_points(*fitted, width, height);
    MaskU8 mask(height, width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) mask(y, x) = target.at(x, y)[3] >= threshold;
    if (erode) mask = erode_kernel(mask, erode);
    std::vector<char> inside_target((size_t)width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) inside_target[(size_t)y * width + x] = mask(y, x);
    TrimStats statistics;
    const std::set<std::string> primitives = {"square", "slope", "full-circle", "quarter-circle",
                                              "quarter-circle-outline"};
    for (auto& [parent, use, parent_matrix, world] : use_placements(fitted)) {
        std::string name = removeprefix(use->get(HREFNS, "#"), "#");
        if (!primitives.count(name)) continue;
        Mat3 matrix = world;
        auto mask0 = primitive_mask(name, matrix, points);
        long long outside = 0;
        for (size_t i = 0; i < mask0.size(); ++i)
            if (mask0[i] && !inside_target[i]) ++outside;
        int steps = 0;
        while (outside && steps < max_steps) {
            matrix = unit_center_shrink(matrix, 0.995);
            mask0 = primitive_mask(name, matrix, points);
            outside = 0;
            for (size_t i = 0; i < mask0.size(); ++i)
                if (mask0[i] && !inside_target[i]) ++outside;
            ++steps;
        }
        if (outside) {
            parent->remove(use);
            statistics.removed += 1;
        } else {
            if (steps) {
                Mat3 local = parent_matrix.inverse() * matrix;
                use->set("transform", matrix_text(local));
                statistics.shrunk += 1;
            } else {
                statistics.clean += 1;
            }
        }
    }
    return {fitted, statistics};
}

// compositing_residual: premultiplied RGBA layer completing target over reconstructed
Pixels compositing_residual(const Pixels& target, const Pixels& reconstructed) {
    Pixels residual(target.w, target.h);
    size_t n = (size_t)target.w * target.h;
    for (size_t i = 0; i < n; ++i) {
        double ta = target.data[i * 4 + 3], ba = reconstructed.data[i * 4 + 3];
        double alpha = 0;
        bool valid = ta > ba && ba < 254.5;
        if (valid) alpha = (ta - ba) * 255 / (255 - ba);
        alpha = std::min(255.0, std::max(0.0, alpha));
        double scale = alpha / 255;
        residual.data[i * 4 + 3] = alpha;
        for (int c = 0; c < 3; ++c) {
            double needed = target.data[i * 4 + c] - (1 - scale) * reconstructed.data[i * 4 + c];
            residual.data[i * 4 + c] = std::min(255.0, std::max(0.0, needed));
        }
        for (int c = 0; c < 3; ++c)
            residual.data[i * 4 + c] = std::min(residual.data[i * 4 + c], residual.data[i * 4 + 3]);
    }
    return residual;
}

int add_residual_tiles(ElementPtr& root, const Pixels& residual, int budget, double error_scale) {
    std::string svg = SVGNS;
    int height = residual.h, width = residual.w;
    auto [scale, tx, ty, vb] = view_mapping(*root, width, height);
    ElementPtr defs;
    for (const auto& child : root->children)
        if (child->tag == svg + "defs") {
            defs = child;
            break;
        }
    if (!defs) {
        defs = std::make_shared<Element>();
        defs->tag = svg + "defs";
        root->insert(0, defs);
    }
    std::set<std::string> have;
    for (const auto& shape : defs->children) have.insert(shape->get("id", ""));
    char tbuf[256];
    snprintf(tbuf, sizeof tbuf, "matrix(%.12g 0 0 %.12g %.12g %.12g)", 1 / scale, 1 / scale, vb[0] - tx / scale,
             vb[1] - ty / scale);
    auto group = std::make_shared<Element>();
    group->tag = svg + "g";
    group->set("transform", tbuf);
    group->set("shape-rendering", "crispEdges");
    group->set("data-source", "accuracy-residual");
    root->append(group);
    int count = 0;
    for (const auto& tile : tiles(residual, budget, error_scale)) {
        const Piece& piece = tile.piece;
        if (!have.count(piece.name)) {
            const std::string* data = embedded_shape(piece.name);
            if (!data) continue;
            ElementPtr shape_root = xml::parse(*data);
            ElementPtr shape = shape_root->children.empty() ? shape_root : shape_root->children[0]->deepcopy();
            shape->set("id", piece.name);
            defs->append(shape);
            have.insert(piece.name);
        }
        double values[6] = {piece.x.real(), piece.x.imag(), piece.y.real(),
                            piece.y.imag(), piece.origin.real(), piece.origin.imag()};
        std::string matrix;
        for (int i = 0; i < 6; ++i) {
            char buf[32];
            snprintf(buf, sizeof buf, "%.12g", values[i]);
            if (i) matrix += " ";
            matrix += buf;
        }
        auto use = std::make_shared<Element>();
        use->tag = svg + "use";
        use->set(HREFNS, "#" + piece.name);
        use->set("transform", "matrix(" + matrix + ")");
        use->set("data-primitive", piece.name);
        use->set("data-source", "accuracy-residual");
        for (const auto& [k, v] : tile.attrs) use->set(k, v);
        group->append(use);
        ++count;
    }
    if (!count) root->remove(group);
    return count;
}

}  // namespace gr::vf
