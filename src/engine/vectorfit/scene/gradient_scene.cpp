// Port of vectorfit/gradient_scene.py - gradient-aware vector scene parsing
// and quadrature validation.

#include <cstring>
#include <cstdint>
#include "vectorfit/scene/gradient_scene.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <regex>
#include <set>

#include "exact/lapack_bind.hpp"
#include "svg/svgpath.hpp"
#include "vectorfit/fit/accuracy_fit.hpp"
#include "vectorfit/fit/geometry_refine.hpp"
#include "vectorfit/recreate.hpp"

namespace gr::vf {

// defined in mask_resolve.cpp
ElementPtr resolve_inverted_masks(const ElementPtr& root);

namespace {

constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";
constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

using XY = std::pair<double, double>;

std::string local_tag(const std::string& tag) {
    auto pos = tag.rfind('}');
    return pos == std::string::npos ? tag : tag.substr(pos + 1);
}

// presentation property cascade: style attribute wins over presentation
// attribute, otherwise inherited value.
std::string cascade(const xml::Element& node, const std::string& key, const std::string& inherited) {
    auto style = node.get("style");
    if (style) {
        size_t pos = 0;
        const std::string& s = *style;
        while (pos <= s.size()) {
            size_t end = s.find(';', pos);
            std::string decl = s.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
            size_t colon = decl.find(':');
            if (colon != std::string::npos) {
                std::string name = decl.substr(0, colon);
                std::string val = decl.substr(colon + 1);
                name.erase(0, name.find_first_not_of(" \t"));
                name.erase(name.find_last_not_of(" \t") + 1);
                val.erase(0, val.find_first_not_of(" \t"));
                val.erase(val.find_last_not_of(" \t") + 1);
                if (name == key) return val;
            }
            if (end == std::string::npos) break;
            pos = end + 1;
        }
    }
    auto direct = node.get(key);
    if (direct) return *direct;
    return inherited;
}

double number_or(const std::string& s, double fallback) {
    if (s.empty()) return fallback;
    try {
        return std::stod(s);
    } catch (...) {
        return fallback;
    }
}

// rect/ellipse/circle/polygon converted to path data in local coordinates
std::string rect_to_path(const xml::Element& node) {
    double x = number_or(node.get("x", "0"), 0), y = number_or(node.get("y", "0"), 0);
    double w = number_or(node.get("width", "0"), 0), h = number_or(node.get("height", "0"), 0);
    if (w <= 0 || h <= 0) return "";
    double rx = number_or(node.get("rx", ""), -1), ry = number_or(node.get("ry", ""), -1);
    if (rx < 0 && ry < 0) {
        rx = ry = 0;
    } else if (rx < 0) {
        rx = ry;
    } else if (ry < 0) {
        ry = rx;
    }
    rx = std::min(rx, w / 2);
    ry = std::min(ry, h / 2);
    char buf[512];
    if (rx <= 0 || ry <= 0) {
        std::snprintf(buf, sizeof(buf), "M%g %gH%gV%gH%gZ", x, y, x + w, y + h, x);
    } else {
        std::snprintf(buf, sizeof(buf),
                      "M%g %gH%gA%g %g 0 0 1 %g %gV%gA%g %g 0 0 1 %g %gH%gA%g %g 0 0 1 %g %gV%gA%g %g 0 0 1 %g %gZ",
                      x + rx, y, x + w - rx, rx, ry, x + w, y + ry, y + h - ry, rx, ry, x + w - rx, y + h, x + rx, rx,
                      ry, x, y + h - ry, y + ry, rx, ry, x + rx, y);
    }
    return buf;
}

// svgelements circle/ellipse serialization: four quarter arcs starting at the
// rightmost point, sweep positive. Endpoints serialize through Point.__str__
// (%.12G with trailing zeros stripped); radii/rotation use %G.
static std::string fmt_g6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%G", v);
    return buf;
}
static std::string fmt_pt12(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.12G", v);
    std::string s = buf;
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}
std::string ellipse_to_path(double cx, double cy, double rx, double ry) {
    if (rx <= 0 || ry <= 0) return "";
    std::string rxs = fmt_g6(rx), rys = fmt_g6(ry);
    std::string d = "M " + fmt_pt12(cx + rx) + "," + fmt_pt12(cy);
    auto arc = [&](double ex, double ey) {
        d += " A " + rxs + "," + rys + " 0 0,1 " + fmt_pt12(ex) + "," + fmt_pt12(ey);
    };
    arc(cx, cy + ry);
    arc(cx - rx, cy);
    arc(cx, cy - ry);
    arc(cx + rx, cy);
    d += " Z";
    return d;
}

std::string shape_to_path(const xml::Element& node, const std::string& type) {
    if (type == "path") return node.get("d", "");
    if (type == "rect") return rect_to_path(node);
    if (type == "circle") {
        double cx = number_or(node.get("cx", "0"), 0), cy = number_or(node.get("cy", "0"), 0);
        double r = number_or(node.get("r", "0"), 0);
        return ellipse_to_path(cx, cy, r, r);
    }
    if (type == "ellipse") {
        double cx = number_or(node.get("cx", "0"), 0), cy = number_or(node.get("cy", "0"), 0);
        double rx = number_or(node.get("rx", "0"), 0), ry = number_or(node.get("ry", "0"), 0);
        return ellipse_to_path(cx, cy, rx, ry);
    }
    if (type == "polygon") {
        auto pts = node.get("points");
        if (!pts) return "";
        static const std::regex numre(R"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)");
        std::vector<double> nums;
        for (std::sregex_iterator it(pts->begin(), pts->end(), numre), end; it != end; ++it)
            nums.push_back(std::stod(it->str()));
        if (nums.size() < 6) return "";
        std::string d = "M" + std::to_string(nums[0]) + " " + std::to_string(nums[1]);
        for (size_t i = 2; i + 1 < nums.size(); i += 2)
            d += "L" + std::to_string(nums[i]) + " " + std::to_string(nums[i + 1]);
        d += "Z";
        return d;
    }
    return "";
}

// svgelements serializes point coordinates with "%.12G" when baking shapes
// back into path data - the roundtrip through the d-string rounds every
// coordinate to 12 significant digits before svgpathtools re-parses it.
double round12g(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.12G", v);
    return std::strtod(buf, nullptr);
}

// replicate svgelements Shape.segments(transformed=True): every point of every
// segment is matrix-multiplied (only when the transform is non-identity) and
// then rounded through the %.12G serialization roundtrip.
void transform_round_segments(std::vector<SegmentPtr>& segments, const Mat3& world, bool nonidentity) {
    if (!nonidentity) return;
    double a = world(0, 0), c = world(0, 1), e = world(0, 2);
    double b = world(1, 0), d = world(1, 1), f = world(1, 2);
    auto tx = [&](Cplx z) -> Cplx {
        double x = z.real(), y = z.imag();
        double nx, ny;
        // identity transform: svgelements d() serialization roundtrips the
        // double values exactly (accumulated relative-endpoint ulps survive
        // in python - verified against chrome), so no rounding whatsoever.
        nx = round12g(x * a + y * c + 1.0 * e);
        ny = round12g(x * b + y * d + 1.0 * f);
        return Cplx(nx, ny);
    };
    for (auto& seg : segments) {
        seg->start = tx(seg->start);
        seg->end = tx(seg->end);
        if (auto* cb = dynamic_cast<CubicBezierSeg*>(seg.get())) {
            cb->control1 = tx(cb->control1);
            cb->control2 = tx(cb->control2);
        } else if (auto* qb = dynamic_cast<QuadraticBezierSeg*>(seg.get())) {
            qb->control = tx(qb->control);
        }
        // arcs: svgelements recomputes center parameterization under transform
        // - not yet replicated; start/end rounding still applies.
    }
}

// sample flattened contours of path data in WORLD coordinates
std::vector<std::vector<XY>> sampled_contours(const std::string& d, double tolerance, const Mat3& world) {
    std::vector<std::vector<XY>> contours;
    std::vector<SegmentPtr> segments;
    try {
        segments = parse_path(d);
    } catch (...) {
        return contours;
    }
    bool nonidentity = world(0, 0) != 1.0 || world(0, 1) != 0.0 || world(0, 2) != 0.0 ||
                       world(1, 0) != 0.0 || world(1, 1) != 1.0 || world(1, 2) != 0.0;
    transform_round_segments(segments, world, nonidentity);
    for (const auto& subpath : continuous_subpaths(segments)) {
        std::vector<Cplx> points;
        for (const auto& segment : subpath.segments) {
            std::vector<Cplx> sampled;
            sampled.push_back(segment->start);
            for (Cplx p : flatten(*segment, tolerance)) sampled.push_back(p);
            if (points.empty())
                points.insert(points.end(), sampled.begin(), sampled.end());
            else
                points.insert(points.end(), sampled.begin() + 1, sampled.end());
        }
        std::vector<XY> xy;
        for (Cplx z : points) xy.push_back({z.real(), z.imag()});
        if (xy.size() > 1 && xy.front() == xy.back()) xy.pop_back();
        if (xy.size() >= 3) contours.push_back(xy);
    }
    return contours;
}

struct Walker {
    const GradientMap& gradients;
    double tolerance;
    std::vector<PaintedShape>& shapes;
    const xml::ElementPtr& root;

    void walk_shapes(const xml::ElementPtr& node, const Mat3& matrix, const std::string& fill_in,
                     const std::string& rule_in, double opacity_in, double fill_opacity_in, int depth) {
        if (depth > 64) return;
        std::string type = local_tag(node->tag);
        if (type == "defs" || type == "linearGradient" || type == "radialGradient" || type == "mask" ||
            type == "clipPath" || type == "metadata" || type == "title" || type == "desc")
            return;

        Mat3 world = matrix * parse_transform(node->get("transform", ""));
        std::string fill = cascade(*node, "fill", fill_in);
        std::string rule = cascade(*node, "fill-rule", rule_in);
        double opacity = opacity_in * number_or(cascade(*node, "opacity", ""), 1.0);
        double fill_opacity = fill_opacity_in * number_or(cascade(*node, "fill-opacity", ""), 1.0);

        bool is_shape = type == "path" || type == "rect" || type == "circle" || type == "ellipse" || type == "polygon";
        if (is_shape) {
            PaintRef paint;
            if (paint_reference(fill, gradients, paint)) {
                std::string d = shape_to_path(*node, type);
                if (!d.empty()) {
                    auto sampled = sampled_contours(d, tolerance, world);
                    if (!sampled.empty()) {
                        const auto& world_contours = sampled;
                        geom::Geometry geometry = contour_geometry(world_contours, rule);
                        if (!geometry.is_empty()) {
                            if (std::getenv("GR_TRACE_OVL")) {
                                auto hxbits = [](double v) {
                                    uint64_t u;
                                    memcpy(&u, &v, 8);
                                    char buf[24];
                                    snprintf(buf, sizeof buf, "%016llx", (unsigned long long)u);
                                    return std::string(buf);
                                };
                                for (size_t gi = 0; gi < geometry.polys.size(); ++gi) {
                                    const auto& ring = geometry.polys[gi].outer();
                                    FILE* f = fopen("C:/tmp/moaitest/ovl-cpp.txt", "a");
                                    if (f) {
                                        fprintf(f, "GEO %zu n %zu\n", gi, ring.size());
                                        for (size_t ci = 0; ci < ring.size(); ++ci)
                                            fprintf(f, "GEO %zu v %zu %s %s\n", gi, ci,
                                                    hxbits(ring[ci].x()).c_str(), hxbits(ring[ci].y()).c_str());
                                        fclose(f);
                                    }
                                }
                            }
                            PaintedShape shape;
                            shape.geometry = geometry;
                            shape.paint_kind = paint.kind;
                            shape.paint = paint;
                            shape.z_index = (int)shapes.size();
                            shape.opacity = opacity * fill_opacity;
                            shape.element_type = type;
                            shape.path_data = d;
                            shape.fill_rule = rule;
                            shape.matrix = world;
                            // python: local_contours = (np.c_[xy, ones] @ inv(matrix).T)[:, :2]
                            // - a dgemm per contour - then bbox over all points.
                            double mnx = 1e300, mny = 1e300, mxx = -1e300, mxy = -1e300;
                            {
                                double invm[9];
                                bool have_inv = lapackbind::inv(&world.v[0][0], invm, 3);
                                // inv.T: column j of inv becomes row - transpose explicitly
                                for (auto& c : world_contours) {
                                    size_t n = c.size();
                                    std::vector<double> xyw(n * 3), out(n * 3);
                                    for (size_t i = 0; i < n; ++i) {
                                        xyw[i * 3] = c[i].first;
                                        xyw[i * 3 + 1] = c[i].second;
                                        xyw[i * 3 + 2] = 1.0;
                                    }
                                    // numpy `xy @ inverse.T`: n == 1 dispatches to
                                    // dgemv, larger batches to transpose-flagged dgemm.
                                    bool ok = false;
                                    if (have_inv) {
                                        if (n == 1) {
                                            double vv[3] = {xyw[0], xyw[1], xyw[2]};
                                            double o3[3];
                                            if (lapackbind::matvec(invm, vv, o3, 3, 3)) {
                                                out[0] = o3[0];
                                                out[1] = o3[1];
                                                out[2] = o3[2];
                                                ok = true;
                                            }
                                        } else {
                                            ok = lapackbind::matmul_transposed_rhs(xyw.data(), invm, out.data(), (int64_t)n, 3);
                                        }
                                    }
                                    for (size_t i = 0; i < n; ++i) {
                                        double lx, ly;
                                        if (ok) {
                                            lx = out[i * 3];
                                            ly = out[i * 3 + 1];
                                        } else {
                                            lx = c[i].first;
                                            ly = c[i].second;
                                        }
                                        mnx = std::min(mnx, lx);
                                        mny = std::min(mny, ly);
                                        mxx = std::max(mxx, lx);
                                        mxy = std::max(mxy, ly);
                                    }
                                }
                            }
                            shape.local_bbox = {mnx, mny, mxx, mxy};
                            shapes.push_back(shape);
                        }
                    }
                }
            }
            return;
        }
        if (type == "use") {
            auto href = node->get(HREFNS);
            if (!href) href = node->get("href");
            if (href && !href->empty() && (*href)[0] == '#') {
                std::string target_id = href->substr(1);
                std::function<xml::ElementPtr(const xml::ElementPtr&)> find_by_id;
                find_by_id = [&](const xml::ElementPtr& n) -> xml::ElementPtr {
                    if (n->get("id") == target_id) return n;
                    for (auto& c : n->children) {
                        auto found = find_by_id(c);
                        if (found) return found;
                    }
                    return nullptr;
                };
                auto target = find_by_id(root);
                if (target && target != node) {
                    double x = number_or(node->get("x", "0"), 0), y = number_or(node->get("y", "0"), 0);
                    Mat3 use_world = world * Mat3::translation(x, y);
                    walk_shapes(target, use_world, fill, rule, opacity, fill_opacity, depth + 1);
                }
            }
            return;
        }
        for (auto& child : node->children) walk_shapes(child, world, fill, rule, opacity, fill_opacity, depth);
    }
};

}  // namespace

PaintedScene parse_painted_scene(const xml::ElementPtr& source) {
    PaintedScene scene;
    xml::ElementPtr root = source->deepcopy();
    // namespace-normalize tags
    for (auto* node : root->iter()) {
        if (node->tag.find('{') == std::string::npos) node->tag = std::string(SVGNS) + node->tag;
    }
    root = resolve_inverted_masks(root);
    scene.root = root;
    scene.gradients = parse_gradients(root);

    // tolerance from viewBox span
    auto viewbox = root->get("viewBox");
    double span = 256.0;
    if (viewbox) {
        static const std::regex numre(R"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)");
        std::vector<double> nums;
        for (std::sregex_iterator it(viewbox->begin(), viewbox->end(), numre), end; it != end; ++it)
            nums.push_back(std::stod(it->str()));
        if (nums.size() == 4) span = std::max(nums[2], nums[3]);
    }
    double tolerance = std::max(span / 20000, 0.0005);

    Walker walker{scene.gradients, tolerance, scene.shapes, root};
    walker.walk_shapes(root, Mat3::identity(), "black", "nonzero", 1.0, 1.0, 0);
    if (std::getenv("GR_GRADSCENE")) {
        auto hexbits = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        for (size_t si = 0; si < scene.shapes.size(); ++si) {
            const auto& sh = scene.shapes[si];
            fprintf(stderr, "gshape%zu kind=%s op=%s type=%s rule=%s empty=%d\n",
                    si, sh.paint_kind.c_str(), hexbits(sh.opacity).c_str(), sh.element_type.c_str(),
                    sh.fill_rule.c_str(), (int)sh.geometry.is_empty());
        }
    }
    return scene;
}

geom::Geometry scene_union(const std::vector<PaintedShape>& shapes) {
    std::vector<geom::Geometry> geoms;
    for (auto& s : shapes) geoms.push_back(s.geometry);
    return geom::union_all(geoms);
}

RGBA solid_rgba(const PaintRef& paint) {
    return paint.rgba;
}

std::pair<std::vector<std::array<double, 3>>, std::vector<double>> evaluate_shapes(
    const std::vector<PaintedShape>& shapes, const std::vector<XY>& xy) {
    size_t n = xy.size();
    std::vector<std::array<double, 3>> rgb(n, {0, 0, 0});
    std::vector<double> alpha(n, 0.0);
    std::vector<PaintedShape> sorted = shapes;
    std::sort(sorted.begin(), sorted.end(), [](const PaintedShape& a, const PaintedShape& b) {
        return a.z_index < b.z_index;
    });
    for (const auto& shape : sorted) {
        auto inside = geom::contains_xy(shape.geometry, xy);
        bool any = false;
        for (char c : inside)
            if (c) any = true;
        if (!any) continue;
        // python: inverse = np.linalg.inv(matrix); local = np.c_[xy[idx], ones]
        // @ inverse.T - a single dgemm over the inside points. Batch the same
        // way: per-point scalar transforms round differently.
        double invm[9];
        bool invertible = lapackbind::inv(&shape.matrix.v[0][0], invm, 3);
        std::vector<size_t> idx;
        for (size_t i = 0; i < n; ++i)
            if (inside[i]) idx.push_back(i);
        std::vector<double> locals(idx.size() * 2);
        if (!idx.empty() && shape.paint_kind != "solid") {
            bool ok = false;
            std::vector<double> out(idx.size() * 3);
            if (invertible) {
                // numpy `points @ inverse.T`: single row dispatches to dgemv,
                // multi-row batches to dgemm with a transpose flag - the two
                // kernels round differently, so replicate the split exactly.
                if (idx.size() == 1) {
                    double vv[3] = {xy[idx[0]].first, xy[idx[0]].second, 1.0};
                    double o3[3];
                    if (lapackbind::matvec(invm, vv, o3, 3, 3)) {
                        out[0] = o3[0];
                        out[1] = o3[1];
                        out[2] = o3[2];
                        ok = true;
                    }
                } else {
                    std::vector<double> xyw(idx.size() * 3);
                    for (size_t k = 0; k < idx.size(); ++k) {
                        xyw[k * 3] = xy[idx[k]].first;
                        xyw[k * 3 + 1] = xy[idx[k]].second;
                        xyw[k * 3 + 2] = 1.0;
                    }
                    ok = lapackbind::matmul_transposed_rhs(xyw.data(), invm, out.data(), (int64_t)idx.size(), 3);
                }
            }
            for (size_t k = 0; k < idx.size(); ++k) {
                if (ok) {
                    locals[k * 2] = out[k * 3];
                    locals[k * 2 + 1] = out[k * 3 + 1];
                } else {
                    locals[k * 2] = xy[idx[k]].first;
                    locals[k * 2 + 1] = xy[idx[k]].second;
                }
            }
        }
        for (size_t k = 0; k < idx.size(); ++k) {
            size_t i = idx[k];
            RGBA color;
            if (shape.paint_kind == "solid") {
                color = solid_rgba(shape.paint);
            } else {
                color = shape.paint.gradient.rgba({locals[k * 2], locals[k * 2 + 1]}, shape.local_bbox);
            }
            double a = std::get<3>(color) * shape.opacity;
            rgb[i][0] = std::get<0>(color) * a + rgb[i][0] * (1 - a);
            rgb[i][1] = std::get<1>(color) * a + rgb[i][1] * (1 - a);
            rgb[i][2] = std::get<2>(color) * a + rgb[i][2] * (1 - a);
            alpha[i] = a + alpha[i] * (1 - a);
        }
    }
    return {rgb, alpha};
}

std::vector<OutputPaintedPiece> output_painted_pieces(const xml::ElementPtr& root) {
    std::vector<OutputPaintedPiece> pieces;
    std::function<void(const xml::ElementPtr&, const Mat3&, const std::string&, const std::string&, double)> walk;
    walk = [&](const xml::ElementPtr& node, const Mat3& matrix, const std::string& fill, const std::string& color,
               double opacity) {
        std::string world_fill = node->get("fill", fill);
        std::string world_color = node->get("color", !color.empty() ? color : world_fill);
        double world_opacity = opacity;
        try {
            world_opacity = opacity * std::stod(node->get("opacity", "1"));
        } catch (...) {
        }
        for (auto& child : node->children) {
            if (child->tag == std::string(SVGNS) + "defs") continue;
            Mat3 world = matrix * parse_transform(child->get("transform", ""));
            if (child->tag == std::string(SVGNS) + "use") {
                std::string name;
                auto dp = child->get("data-primitive");
                if (dp) {
                    name = *dp;
                } else {
                    std::string href = child->get(HREFNS, "#");
                    if (!href.empty() && href[0] == '#') href = href.substr(1);
                    const std::string prefix = "primitive-";
                    if (href.compare(0, prefix.size(), prefix) == 0) href = href.substr(prefix.size());
                    name = href;
                }
                std::string paint = child->get("color", !world_color.empty() ? world_color
                                                                             : (!world_fill.empty() ? world_fill : "#000"));
                RGBA rgba = color_tuple(paint);
                double child_opacity = 1.0;
                try {
                    child_opacity = std::stod(child->get("opacity", "1"));
                } catch (...) {
                }
                std::get<3>(rgba) = std::get<3>(rgba) * world_opacity * child_opacity;
                pieces.push_back({name, world, rgba, (int)pieces.size()});
            } else {
                walk(child, world, world_fill, world_color, world_opacity);
            }
        }
    };
    walk(root, Mat3::identity(), "#000000", "#000000", 1.0);
    return pieces;
}

std::pair<std::vector<std::array<double, 3>>, std::vector<double>> evaluate_output_pieces(
    const std::vector<OutputPaintedPiece>& pieces, const std::vector<XY>& xy) {
    size_t n = xy.size();
    std::vector<std::array<double, 3>> rgb(n, {0, 0, 0});
    std::vector<double> alpha(n, 0.0);
    std::vector<OutputPaintedPiece> sorted = pieces;
    std::sort(sorted.begin(), sorted.end(), [](const OutputPaintedPiece& a, const OutputPaintedPiece& b) {
        return a.z_index < b.z_index;
    });
    for (const auto& piece : sorted) {
        Mat3 inverse;
        try {
            inverse = piece.matrix.inverse();
        } catch (...) {
            continue;
        }
        std::vector<double> a(n, 0.0);
        bool gradient = piece.name.size() >= 8 && piece.name.compare(piece.name.size() - 8, 8, "gradient") == 0;
        if (gradient) {
            for (size_t i = 0; i < n; ++i) {
                double u = inverse(0, 0) * xy[i].first + inverse(0, 1) * xy[i].second + inverse(0, 2);
                double v = inverse(1, 0) * xy[i].first + inverse(1, 1) * xy[i].second + inverse(1, 2);
                a[i] = primitive_alpha(piece.name, {u, v});
            }
        } else {
            auto inside = primitive_mask(piece.name, piece.matrix, xy);
            for (size_t i = 0; i < n; ++i) a[i] = inside[i] ? 1.0 : 0.0;
        }
        bool any = false;
        for (double v : a)
            if (v) any = true;
        if (!any) continue;
        double base_a = std::get<3>(piece.rgba);
        for (size_t i = 0; i < n; ++i) {
            double aa = a[i] * base_a;
            if (aa == 0 && alpha[i] == 0) continue;
            rgb[i][0] = std::get<0>(piece.rgba) * aa + rgb[i][0] * (1 - aa);
            rgb[i][1] = std::get<1>(piece.rgba) * aa + rgb[i][1] * (1 - aa);
            rgb[i][2] = std::get<2>(piece.rgba) * aa + rgb[i][2] * (1 - aa);
            alpha[i] = aa + alpha[i] * (1 - aa);
        }
    }
    return {rgb, alpha};
}

std::pair<std::vector<XY>, double> quadrature_points(const std::array<double, 4>& bounds, int density) {
    double minx = bounds[0], miny = bounds[1], maxx = bounds[2], maxy = bounds[3];
    double span = std::max({maxx - minx, maxy - miny, 1e-12});
    int count = std::max(24, density);
    double step = span / count;
    std::vector<XY> out;
    for (double y = miny + step / 2; y < maxy; y += step)
        for (double x = minx + step / 2; x < maxx; x += step) out.push_back({x, y});
    return {out, step * step};
}

std::optional<CompositeMetrics> composite_metrics(const std::vector<PaintedShape>& source_shapes,
                                                  const xml::ElementPtr& output_root, int density) {
    geom::Geometry source_geom = scene_union(source_shapes);
    geom::Geometry output_geom = output_geometry(output_root);
    if (source_geom.is_empty() || output_geom.is_empty()) return std::nullopt;
    auto sb = source_geom.bounds(), ob = output_geom.bounds();
    std::array<double, 4> bounds = {std::min(sb[0], ob[0]), std::min(sb[1], ob[1]), std::max(sb[2], ob[2]),
                                    std::max(sb[3], ob[3])};
    auto qp = quadrature_points(bounds, density);
    auto& xy = qp.first;
    double cell = qp.second;
    auto se = evaluate_shapes(source_shapes, xy);
    auto pieces = output_painted_pieces(output_root);
    auto oe = evaluate_output_pieces(pieces, xy);
    size_t n = xy.size();
    if (!n) return std::nullopt;
    CompositeMetrics m;
    m.points = (int)n;
    double sum_err[4] = {0, 0, 0, 0}, sum_sq[4] = {0, 0, 0, 0}, max_err = 0, support_area = 0;
    for (size_t i = 0; i < n; ++i) {
        double e[4];
        for (int ch = 0; ch < 3; ++ch) e[ch] = std::abs(se.first[i][ch] - oe.first[i][ch]);
        e[3] = std::abs(se.second[i] - oe.second[i]);
        for (int ch = 0; ch < 4; ++ch) {
            sum_err[ch] += e[ch];
            sum_sq[ch] += e[ch] * e[ch];
            max_err = std::max(max_err, e[ch]);
        }
        support_area += std::abs(se.second[i] - oe.second[i]) * cell;
    }
    for (int ch = 0; ch < 4; ++ch) {
        m.channel_mae[ch] = sum_err[ch] / n;
        m.channel_rmse[ch] = std::sqrt(sum_sq[ch] / n);
    }
    m.mae = (m.channel_mae[0] + m.channel_mae[1] + m.channel_mae[2] + m.channel_mae[3]) / 4;
    m.rmse = (m.channel_rmse[0] + m.channel_rmse[1] + m.channel_rmse[2] + m.channel_rmse[3]) / 4;
    m.max_abs_error = max_err;
    m.alpha_mae = m.channel_mae[3];
    m.coverage_error = support_area / std::max(source_geom.area(), 1e-12);
    m.mean_alpha_error = m.channel_mae[3];
    return m;
}

}  // namespace gr::vf
