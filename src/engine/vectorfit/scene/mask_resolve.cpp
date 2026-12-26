// Port of vectorfit/mask_resolve.py - rewrite inverted-canvas masks as fills.

#include "core/geom.hpp"
#include "svg/svgpath.hpp"
#include "vectorfit/fit/accuracy_fit.hpp"
#include "vectorfit/recreate.hpp"

#include <cmath>
#include <regex>

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

namespace {

constexpr double EPS = 1e-7;
constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";

std::string strip_px(const std::string& s) {
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "px") == 0) return s.substr(0, s.size() - 2);
    return s;
}

bool identity_matrix(const Mat3& m) {
    Mat3 eye = Mat3::eye();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (std::abs(m(i, j) - eye(i, j)) > 1e-9 + 1e-9 * std::abs(eye(i, j))) return false;
    return true;
}

Cplx point_at(const Mat3& m, Cplx z) {
    return Cplx(m(0, 0) * z.real() + m(0, 1) * z.imag() + m(0, 2),
                m(1, 0) * z.real() + m(1, 1) * z.imag() + m(1, 2));
}

std::vector<Cplx> contour_points(const Path& subpath, const Mat3& matrix, double tolerance = 0.025) {
    std::vector<Cplx> points = {point_at(matrix, subpath.start())};
    for (const auto& segment : subpath.segments) {
        for (Cplx p : flatten(*segment, tolerance)) points.push_back(point_at(matrix, p));
    }
    if (points.size() > 1 && std::abs(points.front() - points.back()) < 1e-7) points.pop_back();
    return points;
}

geom::Geometry polygon_of(const std::vector<Cplx>& points) {
    if (points.size() < 3) return geom::Geometry{};
    std::vector<std::pair<double, double>> shell;
    for (Cplx p : points) shell.emplace_back(p.real(), p.imag());
    geom::BPloy poly = geom::make_polygon(shell);
    return geom::buffer(geom::make_geometry(poly), 0);
}

geom::Geometry rect_polygon(const Element& node, const Mat3& matrix) {
    auto number = [&](const std::string& key) { return std::stod(strip_px(node.get(key, "0"))); };
    double x = number("x"), y = number("y"), w = number("width"), h = number("height");
    if (w <= 0 || h <= 0 || number("rx") > EPS || number("ry") > EPS) return geom::Geometry{};
    std::vector<Cplx> corners = {Cplx(x, y), Cplx(x + w, y), Cplx(x + w, y + h), Cplx(x, y + h)};
    std::vector<Cplx> world;
    for (Cplx p : corners) world.push_back(point_at(matrix, p));
    return polygon_of(world);
}

std::string paint(const Element& node) {
    std::string v = node.get("fill").value_or("#000");
    auto a = v.find_first_not_of(" \t\r\n");
    auto b = v.find_last_not_of(" \t\r\n");
    v = a == std::string::npos ? "" : v.substr(a, b - a + 1);
    std::transform(v.begin(), v.end(), v.begin(), ::tolower);
    return v;
}

bool is_white(const std::string& v) {
    return v == "white" || v == "#fff" || v == "#ffffff" || v == "rgb(255,255,255)";
}
bool is_black(const std::string& v) {
    return v == "black" || v == "#000" || v == "#000000" || v == "rgb(0,0,0)";
}

struct MaskShapes {
    std::vector<std::pair<ElementPtr, Mat3>> white_rects;
    std::vector<std::pair<ElementPtr, Mat3>> black_paths;
    bool supported = true;
};

MaskShapes mask_shapes(const ElementPtr& mask) {
    MaskShapes out;
    std::string svg = SVGNS;
    std::function<void(const ElementPtr&, const Mat3&, const std::string&)> walk =
        [&](const ElementPtr& node, const Mat3& matrix, const std::string& inherited_fill) {
            Mat3 world = matrix * parse_transform(node->get("transform", ""));
            std::string fill = node->get("fill", inherited_fill);
            std::transform(fill.begin(), fill.end(), fill.begin(), ::tolower);
            if (node->tag == svg + "rect" && is_white(fill)) {
                out.white_rects.emplace_back(node, world);
            } else if (node->tag == svg + "path" && is_black(fill)) {
                out.black_paths.emplace_back(node, world);
            } else if (node->tag == svg + "g" || node->tag == svg + "mask") {
                for (const auto& child : node->children) walk(child, world, fill);
            } else if (node->tag == svg + "title" || node->tag == svg + "desc") {
                return;
            } else {
                out.supported = false;
            }
        };
    walk(mask, Mat3::eye(), "#000");
    return out;
}

std::vector<Path> subpaths_of(const Element& node) {
    auto segments = parse_path(node.get("d", ""));
    if (segments.empty()) return {};
    auto subs = continuous_subpaths(segments);
    if (subs.size() < 2) return {};
    return subs;
}

ElementPtr extract_inverted(const ElementPtr& mask, const Element& target, const Mat3& target_matrix) {
    auto shapes = mask_shapes(mask);
    if (!shapes.supported || shapes.black_paths.size() != 1 || shapes.white_rects.empty()) return nullptr;
    auto target_poly = rect_polygon(target, target_matrix);
    if (target_poly.is_empty()) return nullptr;
    auto bounds = target_poly.bounds();
    double span = std::max(bounds[2] - bounds[0], bounds[3] - bounds[1]);
    double cover_tolerance = std::max(EPS, span * 1e-5);
    bool covered = false;
    for (const auto& [rect, matrix] : shapes.white_rects) {
        auto rp = rect_polygon(*rect, matrix);
        if (geom::buffer(rp, cover_tolerance).covers(target_poly)) {
            covered = true;
            break;
        }
    }
    if (!covered) return nullptr;
    auto [path_node, matrix] = shapes.black_paths[0];
    auto subs = subpaths_of(*path_node);
    if (subs.empty()) return nullptr;
    auto outer = polygon_of(contour_points(subs[0], matrix));
    if (outer.is_empty() || !geom::buffer(outer, cover_tolerance).covers(target_poly)) return nullptr;

    auto replacement = std::make_shared<Element>();
    replacement->tag = SVGNS + std::string("path");
    std::string d;
    for (size_t i = 1; i < subs.size(); ++i) {
        if (i > 1) d += " ";
        d += path_d(subs[i].segments);
    }
    replacement->set("d", d);
    if (!identity_matrix(matrix)) replacement->set("transform", matrix_text(matrix));
    replacement->set("fill-rule", path_node->get("fill-rule", "nonzero"));
    for (const auto& key : {"fill", "fill-opacity", "opacity"})
        if (target.has(key)) replacement->set(key, target.get(key, ""));
    return replacement;
}

}  // namespace

ElementPtr resolve_inverted_masks(const ElementPtr& root) {
    ElementPtr result = root->deepcopy();
    std::string svg = SVGNS;
    std::map<std::string, ElementPtr> masks;
    std::function<void(const ElementPtr&)> collect = [&](const ElementPtr& node) {
        if (node->tag == svg + "mask" && node->has("id")) masks[node->get("id", "")] = node;
        for (const auto& child : node->children) collect(child);
    };
    collect(result);
    if (masks.empty()) return result;
    struct Replacement {
        ElementPtr parent;
        ElementPtr old_node;
        ElementPtr new_node;
    };
    std::vector<Replacement> replacements;
    static const std::regex url_re(R"(url\(#([^)]+)\))");
    std::function<void(const ElementPtr&, const Mat3&, const ElementPtr&)> walk =
        [&](const ElementPtr& node, const Mat3& matrix, const ElementPtr& parent) {
            Mat3 world = matrix * parse_transform(node->get("transform", ""));
            std::string value = node->get("mask", "");
            std::smatch match;
            if (std::regex_match(value, match, url_re) && masks.count(match[1].str()) &&
                node->tag == svg + "rect" && identity_matrix(matrix)) {
                auto extracted = extract_inverted(masks[match[1].str()], *node, world);
                if (extracted && parent) replacements.push_back({parent, node, extracted});
            }
            for (const auto& child : node->children) walk(child, world, node);
        };
    walk(result, Mat3::eye(), nullptr);
    for (auto& rep : replacements) {
        size_t index = 0;
        for (size_t i = 0; i < rep.parent->children.size(); ++i)
            if (rep.parent->children[i] == rep.old_node) index = i;
        rep.parent->remove(rep.old_node);
        rep.parent->insert(index, rep.new_node);
    }
    return result;
}

}  // namespace gr::vf
