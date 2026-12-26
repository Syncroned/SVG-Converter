#include <cstdio>
#include "exact/lapack_bind.hpp"
#include <cstring>
#include <cstdlib>
#include "vectorfit/fit/geometry_refine.hpp"

#include "core/parallel.hpp"
#include "exact/geos_bind.hpp"
#include "svg/svgpath.hpp"
#include "vectorfit/fit/accuracy_fit.hpp"
#include "vectorfit/recreate.hpp"
#include "vectorfit/svg_normalize.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace gr::vf {

namespace {

constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";

std::string strip_px(const std::string& s) {
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "px") == 0) return s.substr(0, s.size() - 2);
    return s;
}

std::string strip_ns(const std::string& tag) {
    auto pos = tag.rfind('}');
    return pos == std::string::npos ? tag : tag.substr(pos + 1);
}

using XY = std::pair<double, double>;

geom::Geometry polygon_geom(const std::vector<XY>& shell) {
    geom::BPloy poly = geom::make_polygon(shell);
    geom::Geometry g = geom::make_geometry(poly);
    if (!geom::polygon_valid(poly)) g = geom::buffer(g, 0);
    return g;
}

}  // namespace

double signed_area(const std::vector<XY>& points) {
    double total = 0;
    size_t n = points.size();
    for (size_t i = 0; i < n; ++i) {
        size_t prev = (i + n - 1) % n;
        total += points[prev].first * points[i].second - points[prev].second * points[i].first;
    }
    return total / 2;
}

std::vector<XY> transform_xy(const std::vector<XY>& points, const Mat3& matrix) {
    // python: (np.c_[xy, np.ones(len(xy))] @ matrix.T)[:, :2] - numpy dispatches
    // a single row to dgemv and larger batches to transpose-flagged dgemm, and
    // the kernels round differently; replicate the split exactly.
    std::vector<XY> out(points.size());
    double mm[9] = {matrix(0, 0), matrix(0, 1), matrix(0, 2),
                    matrix(1, 0), matrix(1, 1), matrix(1, 2),
                    matrix(2, 0), matrix(2, 1), matrix(2, 2)};
    bool done = false;
    std::vector<double> xyw(points.size() * 3), res(points.size() * 3);
    for (size_t i = 0; i < points.size(); ++i) {
        xyw[i * 3] = points[i].first;
        xyw[i * 3 + 1] = points[i].second;
        xyw[i * 3 + 2] = 1.0;
    }
    if (points.size() == 1) {
        double vv[3] = {xyw[0], xyw[1], xyw[2]};
        double o3[3];
        if (lapackbind::matvec(mm, vv, o3, 3, 3)) {
            res[0] = o3[0];
            res[1] = o3[1];
            done = true;
        }
    } else if (!points.empty()) {
        done = lapackbind::matmul_transposed_rhs(xyw.data(), mm, res.data(), (int64_t)points.size(), 3);
    }
    for (size_t i = 0; i < points.size(); ++i) {
        if (done) {
            out[i] = {res[i * 3], res[i * 3 + 1]};
        } else {
            double x = points[i].first, y = points[i].second;
            out[i] = {matrix(0, 0) * x + matrix(0, 1) * y + matrix(0, 2),
                      matrix(1, 0) * x + matrix(1, 1) * y + matrix(1, 2)};
        }
    }
    return out;
}

namespace {

std::vector<XY> sample_subpath_xy(const Path& subpath, double tolerance) {
    std::vector<Cplx> points;
    for (const auto& segment : subpath.segments) {
        std::vector<Cplx> sampled = {segment->start};
        auto flat = flatten(*segment, tolerance);
        sampled.insert(sampled.end(), flat.begin(), flat.end());
        if (points.empty()) points.insert(points.end(), sampled.begin(), sampled.end());
        else points.insert(points.end(), sampled.begin() + 1, sampled.end());
    }
    std::vector<XY> xy;
    for (Cplx z : points) xy.emplace_back(z.real(), z.imag());
    return xy;
}

}  // namespace

std::vector<std::vector<XY>> sample_path(const std::string& d, double tolerance, const Mat3& matrix) {
    auto segments = parse_path(d);
    std::vector<std::vector<XY>> contours;
    for (const auto& subpath : continuous_subpaths(segments)) {
        auto xy = sample_subpath_xy(subpath, tolerance);
        if (xy.size() > 1 && xy.front() == xy.back()) xy.pop_back();
        if (xy.size() >= 3) contours.push_back(transform_xy(xy, matrix));
    }
    return contours;
}

std::pair<std::vector<std::vector<XY>>, std::vector<char>> sample_path_with_closure(const std::string& d,
                                                                                    double tolerance,
                                                                                    const Mat3& matrix) {
    auto segments = parse_path(d);
    std::vector<std::vector<XY>> contours;
    std::vector<char> closed;
    for (const auto& subpath : continuous_subpaths(segments)) {
        auto xy = sample_subpath_xy(subpath, tolerance);
        bool is_closed = xy.size() > 1 && xy.front() == xy.back();
        if (is_closed) xy.pop_back();
        if (xy.size() >= 2) {
            contours.push_back(transform_xy(xy, matrix));
            closed.push_back(is_closed);
        }
    }
    return {contours, closed};
}

std::vector<XY> ellipse_points(double cx, double cy, double rx, double ry, const Mat3& matrix, int count = 192) {
    std::vector<XY> pts;
    for (int i = 0; i < count; ++i) {
        double angle = i * 2 * 3.14159265358979323846 / count;
        pts.emplace_back(cx + rx * std::cos(angle), cy + ry * std::sin(angle));
    }
    return transform_xy(pts, matrix);
}

std::vector<XY> rect_points(const Element& node, const Mat3& matrix) {
    auto number = [&](const std::string& key) { return std::stod(strip_px(node.get(key, "0"))); };
    double x = number("x"), y = number("y"), w = number("width"), h = number("height");
    double rx = std::min(w / 2, number(node.has("rx") ? "rx" : "ry"));
    double ry = std::min(h / 2, number(node.has("ry") ? "ry" : "rx"));
    if (rx <= 0 || ry <= 0)
        return transform_xy({{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}}, matrix);
    std::vector<XY> points;
    constexpr double PI = 3.14159265358979323846;
    for (auto [cx, cy, start] : {std::tuple{x + w - rx, y + ry, -90.0}, {x + w - rx, y + h - ry, 0.0},
                                 {x + rx, y + h - ry, 90.0}, {x + rx, y + ry, 180.0}}) {
        for (int i = 0; i <= 31; ++i) {
            double angle = (start + 90.0 * i / 31) * PI / 180;
            points.emplace_back(cx + rx * std::cos(angle), cy + ry * std::sin(angle));
        }
    }
    return transform_xy(points, matrix);
}

geom::Geometry contour_geometry(const std::vector<std::vector<XY>>& contours, const std::string& fill_rule) {
    struct Ring {
        double area;
        std::vector<XY> xy;
        geom::Geometry poly;
    };
    std::vector<Ring> polygons;
    for (const auto& xy : contours) {
        if (xy.size() < 3) continue;
        geom::Geometry g = polygon_geom(xy);
        if (!g.is_empty()) polygons.push_back({signed_area(xy), xy, g});
    }
    if (polygons.empty()) return geom::Geometry{};
    if (fill_rule == "evenodd") {
        // shapely semantics: representative_point is GEOSPointOnSurface and
        // covers is GEOSCovers, both operating on polygons constructed from
        // the raw contour vertices - replicate with the geos binding; boost
        // computes different points and predicates.
        std::vector<gr::geos::Geom> gpolys;
        std::vector<std::pair<double, double>> rps;
        for (auto& p : polygons) {
            auto g = gr::geos::create_polygon_with_holes(p.xy, {});
            gpolys.push_back(std::move(g));
            auto rp = gr::geos::point_on_surface(gpolys.back().get());
            double xv = gr::geos::point_x(rp.get()), yv = gr::geos::point_y(rp.get());
            rps.push_back({xv, yv});
            rp.release();
        }
        std::vector<geom::Geometry> result;
        for (size_t i = 0; i < polygons.size(); ++i) {
            int depth = 0;
            auto pt = gr::geos::create_point(rps[i].first, rps[i].second);
            for (size_t j = 0; j < polygons.size(); ++j) {
                if (j == i) continue;
                if (gr::geos::covers(gpolys[j].get(), pt.get())) ++depth;
            }
            pt.release();
            if (std::getenv("GR_CGPROBE")) fprintf(stderr, " depth%zu=%d\n", i, depth);
            if (depth % 2 != 0) continue;
            std::vector<std::vector<XY>> holes;
            for (size_t j = 0; j < polygons.size(); ++j)
                if (j != i && gr::geos::covers(gpolys[i].get(), gpolys[j].get())) holes.push_back(polygons[j].xy);
            geom::BPloy poly = geom::make_polygon(polygons[i].xy, holes);
            result.push_back(geom::make_geometry(poly));
        }
        for (auto& g : gpolys) g.release();
        if (result.empty()) return geom::Geometry{};
        return geom::union_all(result);
    }
    // nonzero: depth-based winding inference
    struct Entry {
        int depth;
        size_t index;
        int sign;
        std::vector<size_t> parents;
    };
    std::vector<Entry> entries;
    for (size_t i = 0; i < polygons.size(); ++i) {
        int sign = polygons[i].area > 0 ? 1 : -1;
        std::vector<size_t> parents;
        for (size_t j = 0; j < polygons.size(); ++j)
            if (j != i && polygons[j].poly.covers(polygons[i].poly)) parents.push_back(j);
        entries.push_back({(int)parents.size(), i, sign, parents});
    }
    std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.index < b.index;
    });
    geom::Geometry result;
    bool have_result = false;
    for (const auto& e : entries) {
        int outside_winding = 0;
        for (size_t j : e.parents) outside_winding += polygons[j].area > 0 ? 1 : -1;
        int inside_winding = outside_winding + e.sign;
        bool filled_outside = outside_winding != 0;
        bool filled_inside = inside_winding != 0;
        if (filled_inside == filled_outside) continue;
        if (filled_inside) {
            result = have_result ? geom::union_geom(result, polygons[e.index].poly) : polygons[e.index].poly;
            have_result = true;
        } else if (have_result) {
            result = geom::difference(result, polygons[e.index].poly);
        }
    }
    if (!have_result && !polygons.empty()) {
        std::vector<geom::Geometry> all;
        for (const auto& r : polygons) all.push_back(r.poly);
        return geom::union_all(all);
    }
    return result;
}

namespace {

double stroke_width_in_world(const Element& node, const Mat3& matrix) {
    double width = 1.0;
    try {
        width = std::stod(strip_px(node.get("stroke-width", "1")));
    } catch (...) {
    }
    double det = matrix(0, 0) * matrix(1, 1) - matrix(0, 1) * matrix(1, 0);
    double scale = std::sqrt(std::abs(det));
    if (!scale) scale = 1.0;
    return width * scale;
}

geom::Geometry buffered_centerlines(const std::vector<std::vector<XY>>& contours, double width, const Element& node,
                                    const std::vector<char>& closed) {
    if (width <= 0) return geom::Geometry{};
    std::string cap = node.get("stroke-linecap", "butt");
    std::string cap_style = cap == "square" ? "square" : cap == "round" ? "round" : "flat";
    std::string join = node.get("stroke-linejoin", "miter");
    std::string join_style = join == "round" ? "round" : join == "bevel" ? "bevel" : "mitre";
    std::vector<geom::Geometry> geometries;
    for (size_t i = 0; i < contours.size(); ++i) {
        bool is_closed = !closed.empty() && closed[i];
        geom::Geometry g = geom::buffer_line(contours[i], is_closed, width / 2, cap_style, join_style, 16);
        if (!g.is_empty()) geometries.push_back(g);
    }
    if (geometries.empty()) return geom::Geometry{};
    return geom::union_all(geometries);
}

}  // namespace

geom::Geometry source_geometry(const ElementPtr& root_in, double curve_tolerance) {
    ElementPtr root = root_in;
    root = inline_class_styles(root);
    if (needs_normalization(root)) root = normalized_svg(root, curve_tolerance);
    std::vector<geom::Geometry> geometries;
    std::string svg = SVGNS;

    auto add_fill_and_stroke = [&](const Element& node, const Mat3& world, geom::Geometry fill_geom,
                                   const std::vector<std::vector<XY>>& contours, const std::vector<char>& closed) {
        std::string fill = node.get("fill", "");
        if (!fill_geom.is_empty() && fill != "none") geometries.push_back(fill_geom);
        std::string stroke = node.get("stroke", "none");
        if (node.has("stroke") && stroke != "none") {
            geom::Geometry buffered = buffered_centerlines(contours, stroke_width_in_world(node, world), node, closed);
            if (!buffered.is_empty()) geometries.push_back(buffered);
        }
    };

    std::function<void(const Element&, const Mat3&, const std::string&)> walk =
        [&](const Element& node, const Mat3& matrix, const std::string& fill_rule) {
            Mat3 world = matrix * parse_transform(node.get("transform", ""));
            std::string rule = node.get("fill-rule", fill_rule);
            std::string tag = strip_ns(node.tag);
            if (tag == "defs" || tag == "clipPath" || tag == "mask" || tag == "pattern" ||
                tag == "linearGradient" || tag == "radialGradient" || tag == "symbol" || tag == "metadata" ||
                tag == "title" || tag == "desc")
                return;
            if (tag == "path") {
                auto [contours, closed] = sample_path_with_closure(node.get("d", ""), curve_tolerance, world);
                geom::Geometry fill_geom;
                if (!contours.empty()) fill_geom = contour_geometry(contours, rule);
                if (std::getenv("GR_GMTRACE")) { std::fprintf(stderr, "[gmtrace] path ncontours=%zu fill_empty=%d\n", contours.size(), (int)fill_geom.is_empty()); std::fflush(stderr); }
                add_fill_and_stroke(node, world, fill_geom, contours, closed);
            } else if (tag == "circle" || tag == "ellipse") {
                auto number = [&](const std::string& key) { return std::stod(strip_px(node.get(key, "0"))); };
                double cx = number("cx"), cy = number("cy");
                double rx = tag == "circle" ? number("r") : number("rx");
                double ry = tag == "circle" ? rx : number("ry");
                auto outline = ellipse_points(cx, cy, rx, ry, world);
                add_fill_and_stroke(node, world, polygon_geom(outline), {outline}, {1});
            } else if (tag == "rect") {
                auto outline = rect_points(node, world);
                add_fill_and_stroke(node, world, polygon_geom(outline), {outline}, {1});
            } else if (tag == "polygon" || tag == "polyline") {
                std::string pts_str = node.get("points", "");
                for (char& c : pts_str)
                    if (c == ',') c = ' ';
                std::istringstream in(pts_str);
                std::vector<double> values;
                double v;
                while (in >> v) values.push_back(v);
                if (values.size() >= 4) {
                    std::vector<XY> xy;
                    for (size_t i = 0; i + 1 < values.size(); i += 2) xy.emplace_back(values[i], values[i + 1]);
                    xy = transform_xy(xy, world);
                    bool is_closed = tag == "polygon";
                    geom::Geometry fill_geom;
                    if (xy.size() >= 3) fill_geom = polygon_geom(xy);
                    add_fill_and_stroke(node, world, fill_geom, {xy}, {(char)is_closed});
                }
            }
            for (const auto& child : node.children)
                if (child->tag != svg + "defs") walk(*child, world, rule);
        };
    walk(*root, Mat3::eye(), "nonzero");
    if (std::getenv("GR_GMTRACE")) { std::fprintf(stderr, "[gmtrace] source_geometry: ngeoms=%zu\n", geometries.size()); std::fflush(stderr); }
    if (geometries.empty()) return geom::Geometry{};
    return geom::union_all(geometries);
}

// numpy linspace replication: step = (stop-start)/div precomputed, values
// start + step*k, final point clamped exactly to stop when endpoint=true.
static std::vector<double> np_linspace(double start, double stop, int num, bool endpoint = true) {
    double div = endpoint ? (double)(num - 1) : (double)num;
    double step = (stop - start) / div;
    std::vector<double> out(num);
    for (int k = 0; k < num; ++k) out[k] = start + step * k;
    if (endpoint && num > 1) out[num - 1] = stop;
    return out;
}

std::vector<XY> primitive_points(const std::string& name) {
    const double PI = 3.14159265358979323846;
    if (name == "square" || name == "square-linear-gradient") return {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    if (name == "slope") return {{1, 0}, {1, 1}, {0, 1}};
    if (name == "full-circle") {
        std::vector<XY> out;
        for (double a : np_linspace(0.0, 2 * PI, 256, false))
            out.emplace_back(0.5 + 0.5 * std::cos(a), 0.5 + 0.5 * std::sin(a));
        return out;
    }
    std::vector<XY> outer;
    for (double a : np_linspace(PI, 1.5 * PI, 160))
        outer.emplace_back(1 + std::cos(a), 1 + std::sin(a));
    if (name == "quarter-circle") {
        std::vector<XY> out = {{1, 1}};
        out.insert(out.end(), outer.begin(), outer.end());
        return out;
    }
    if (name == "quarter-circle-outline") {
        std::vector<XY> out = outer;
        auto angles = np_linspace(PI, 1.5 * PI, 160);
        for (int i = (int)angles.size() - 1; i >= 0; --i)
            out.emplace_back(1 + 0.9 * std::cos(angles[i]), 1 + 0.9 * std::sin(angles[i]));
        return out;
    }
    if (name == "full-circle-radial-gradient") {
        std::vector<XY> out;
        for (double a : np_linspace(0.0, 2 * PI, 256, false))
            out.emplace_back(1 + std::cos(a), 1 + std::sin(a));
        return out;
    }
    double start, end;
    int nsteps;
    if (name == "quarter-circle-radial-gradient") {
        start = PI;
        end = 1.5 * PI;
        nsteps = 120;
    } else if (name == "eighth-circle-radial-gradient") {
        start = 1.25 * PI;
        end = 1.5 * PI;
        nsteps = 80;
    } else if (name == "arctan-half-sector-radial-gradient") {
        start = 1.5 * PI - std::atan(0.5);
        end = 1.5 * PI;
        nsteps = 60;
    } else {
        throw std::runtime_error(name);
    }
    std::vector<XY> arc;
    for (double a : np_linspace(start, end, nsteps))
        arc.emplace_back(1 + std::cos(a), 1 + std::sin(a));
    std::vector<XY> out = {{1, 1}};
    out.insert(out.end(), arc.begin(), arc.end());
    return out;
}

std::vector<OutputPiece> output_pieces(const ElementPtr& root) {
    static const std::set<std::string> PRIMITIVES = {
        "square", "slope", "full-circle", "quarter-circle", "quarter-circle-outline",
        "full-circle-radial-gradient", "quarter-circle-radial-gradient", "square-linear-gradient",
        "eighth-circle-radial-gradient", "arctan-half-sector-radial-gradient"};
    std::vector<OutputPiece> out;
    for (auto& [parent, use, pm, world] : use_placements(root)) {
        std::string name = use->get("{http://www.w3.org/1999/xlink}href", "#");
        if (name.rfind('#', 0) == 0) name = name.substr(1);
        if (name.rfind("primitive-", 0) == 0) name = name.substr(10);
        if (PRIMITIVES.count(name)) out.push_back({parent, use, name, world});
    }
    return out;
}

geom::Geometry output_geometry(const ElementPtr& root) {
    std::vector<geom::Geometry> geometries;
    for (const auto& piece : output_pieces(root)) {
        auto xy = transform_xy(primitive_points(piece.name), piece.world);
        geom::BPloy poly = geom::make_polygon(xy);
        if (geom::polygon_valid(poly) && !poly.outer().empty())
            geometries.push_back(geom::make_geometry(poly));
    }
    if (geometries.empty()) return geom::Geometry{};
    return geom::union_all(geometries);
}

namespace {

std::vector<geom::Geometry> components(const geom::Geometry& g) {
    std::vector<geom::Geometry> out;
    for (const auto& poly : g.polys) {
        if (!poly.outer().empty()) out.push_back(geom::make_geometry(poly));
    }
    return out;
}

}  // namespace

std::optional<ShapeQuality> shape_quality_metrics(const geom::Geometry& source_geom, const ElementPtr& output_root,
                                                  double component_area) {
    geom::Geometry output_geom = output_geometry(output_root);
    if (source_geom.is_empty() || output_geom.is_empty()) return std::nullopt;
    geom::Geometry missing_geom = geom::difference(source_geom, output_geom);
    geom::Geometry extra_geom = geom::difference(output_geom, source_geom);
    std::vector<geom::Geometry> missing_components, extra_components;
    for (const auto& part : components(missing_geom))
        if (part.area() >= component_area) missing_components.push_back(part);
    for (const auto& part : components(extra_geom))
        if (part.area() >= component_area) extra_components.push_back(part);

    ShapeQuality quality;
    quality.missing_component_count = (int)missing_components.size();
    quality.extra_component_count = (int)extra_components.size();
    for (const auto& p : missing_components) {
        quality.missing_component_area += p.area();
        quality.largest_missing_component = std::max(quality.largest_missing_component, p.area());
    }
    for (const auto& p : extra_components) {
        quality.extra_component_area += p.area();
        quality.largest_extra_component = std::max(quality.largest_extra_component, p.area());
    }
    // unintended holes
    for (const auto& sp : geom::flat_polygons(output_geom)) {
        for (const auto& ring : sp.holes) {
            geom::Geometry hole = geom::make_geometry(geom::make_polygon(ring));
            double area = hole.area();
            if (area <= 0) continue;
            double overlap = geom::intersection(hole, source_geom).area() / area;
            if (overlap > 0.2) {
                quality.unintended_hole_count += 1;
                quality.unintended_hole_area += area;
            }
        }
    }
    auto bounds = source_geom.bounds();
    double span = std::max(bounds[2] - bounds[0], bounds[3] - bounds[1]);
    double sample_step = std::max(span / 2000, 0.05);

    auto component_vertices = [&](const geom::Geometry& part) {
        std::vector<XY> points;
        for (const auto& sp : geom::flat_polygons(part)) {
            points.push_back(geom::representative_point(part));
            std::vector<const std::vector<XY>*> rings = {&sp.shell};
            for (const auto& hole : sp.holes) rings.push_back(&hole);
            for (const auto* ring : rings) {
                const auto& coords = *ring;
                for (size_t k = 0; k < coords.size(); ++k) {
                    XY a = coords[k];
                    XY b = coords[(k + 1) % coords.size()];
                    points.push_back(a);
                    double length = std::hypot(b.first - a.first, b.second - a.second);
                    int subdivisions = (int)(length / sample_step);
                    for (int index = 1; index <= subdivisions; ++index) {
                        double fraction = (double)index / (subdivisions + 1);
                        points.emplace_back(a.first + fraction * (b.first - a.first),
                                            a.second + fraction * (b.second - a.second));
                    }
                }
            }
        }
        return points;
    };
    // boundary vertices: dedupe consecutive closure - python uses ring.coords[:-1]
    std::vector<double> depths;
    int deep_components = 0;
    std::vector<geom::Geometry> allparts = components(missing_geom);
    for (const auto& p : components(extra_geom)) allparts.push_back(p);
    // source boundary as a geometry for distance measurement
    for (const auto& part : allparts) {
        if (part.area() < 1e-6) continue;
        auto vertices = component_vertices(part);
        if (vertices.empty()) continue;
        auto part_depths = geom::distance_to_boundary(vertices, source_geom);
        double maxd = 0;
        for (double d : part_depths) {
            depths.push_back(d);
            maxd = std::max(maxd, d);
        }
        if (!part_depths.empty() && maxd > 1.0) ++deep_components;
    }
    quality.deep_artifact_component_count = deep_components;
    if (depths.empty()) depths.push_back(0.0);
    double sum = 0, maxd = 0;
    for (double d : depths) {
        sum += d;
        maxd = std::max(maxd, d);
    }
    quality.boundary_deviation_mean = sum / depths.size();
    quality.boundary_deviation_max = maxd;
    std::vector<double> sorted = depths;
    std::sort(sorted.begin(), sorted.end());
    // numpy quantile linear interpolation at 0.95
    double q = 0.95 * (sorted.size() - 1);
    size_t lo = (size_t)q;
    double frac = q - lo;
    quality.boundary_deviation_p95 =
        sorted[lo] + frac * (sorted[std::min(lo + 1, sorted.size() - 1)] - sorted[lo]);
    return quality;
}

std::optional<ValidationMetrics> vector_validation_metrics(const geom::Geometry& source_geom,
                                                           const ElementPtr& output_root) {
    geom::Geometry output_geom = output_geometry(output_root);
    if (source_geom.is_empty() || output_geom.is_empty()) return std::nullopt;
    double intersection_area = geom::intersection(source_geom, output_geom).area();
    double missing_area = geom::difference(source_geom, output_geom).area();
    double protrusion_area = geom::difference(output_geom, source_geom).area();
    double union_area = intersection_area + missing_area + protrusion_area;
    double target_area = source_geom.area();
    double reconstructed_area = output_geom.area();
    double denominator = target_area ? target_area : 1.0;
    auto quality = shape_quality_metrics(source_geom, output_root);
    ValidationMetrics m;
    m.target_area = target_area;
    m.reconstructed_area = reconstructed_area;
    m.intersection_area = intersection_area;
    m.union_area = union_area;
    m.iou = union_area ? intersection_area / union_area : 1.0;
    m.area_difference = std::abs(target_area - reconstructed_area) / denominator;
    m.missing_area = missing_area;
    m.missing_fraction = missing_area / denominator;
    m.protrusion_area = protrusion_area;
    m.protrusion_fraction = protrusion_area / denominator;
    m.mean_boundary_deviation = quality ? quality->boundary_deviation_mean : 0.0;
    m.max_boundary_deviation = quality ? quality->boundary_deviation_max : 0.0;
    m.target_holes = geom::hole_count(source_geom);
    m.reconstructed_holes = geom::hole_count(output_geom);
    m.color_iou = union_area ? intersection_area / union_area : 1.0;
    m.unintended_hole_count = quality ? quality->unintended_hole_count : 0;
    m.deep_artifact_component_count = quality ? quality->deep_artifact_component_count : 0;
    return m;
}

namespace {

// primitive containment in matrix coordinates (geometry_refine variant,
// including gradient primitives)
std::vector<char> primitive_mask_gr(const std::string& name, const Mat3& matrix,
                                    const std::vector<XY>& points) {
    Mat3 inv = matrix.inverse();
    // python: np.c_[points, ones] @ inv(matrix).T - batched numpy matmul
    // (dgemv for n=1, transpose-flagged dgemm otherwise), not scalar affine.
    std::vector<XY> local = transform_xy(points, inv);
    std::vector<char> out(points.size());
    double eps = 1e-9;
    for (size_t i = 0; i < points.size(); ++i) {
        double u = local[i].first;
        double v = local[i].second;
        bool inside;
        if (name == "square" || name == "square-linear-gradient") {
            inside = u >= -eps && v >= -eps && u <= 1 + eps && v <= 1 + eps;
        } else if (name == "slope") {
            inside = u <= 1 + eps && v <= 1 + eps && u + v >= 1 - eps;
        } else if (name == "full-circle") {
            inside = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) <= 0.25 + eps;
        } else if (name == "full-circle-radial-gradient") {
            inside = (u - 1) * (u - 1) + (v - 1) * (v - 1) <= 1 + eps;
        } else {
            double radius = (1 - u) * (1 - u) + (1 - v) * (1 - v);
            inside = u <= 1 + eps && v <= 1 + eps && radius <= 1 + eps;
            if (name == "quarter-circle-outline") inside = inside && radius >= 0.81 - eps;
            if (name == "eighth-circle-radial-gradient") inside = inside && (u + eps >= v);
            if (name == "arctan-half-sector-radial-gradient") inside = inside && ((1 - v) + eps >= 2 * (1 - u));
        }
        out[i] = inside;
    }
    return out;
}

double lattice_score(const std::vector<char>& target, const std::vector<int>& coverage) {
    // Integer accumulations - order-independent, so parallel chunks are exact.
    std::atomic<long long> uni_acc{0}, inter_acc{0};
    parallel_for(target.size(), [&](size_t lo, size_t hi) {
        long long uni = 0, inter = 0;
        for (size_t i = lo; i < hi; ++i) {
            bool covered = coverage[i] > 0;
            if (covered || target[i]) ++uni;
            if (covered && target[i]) ++inter;
        }
        uni_acc.fetch_add(uni, std::memory_order_relaxed);
        inter_acc.fetch_add(inter, std::memory_order_relaxed);
    });
    long long uni = uni_acc.load(), inter = inter_acc.load();
    return uni ? (double)inter / uni : 1.0;
}

}  // namespace

// public export used by local_refine and gradient_scene
std::vector<char> primitive_mask(const std::string& name, const Mat3& matrix,
                                 const std::vector<std::pair<double, double>>& points) {
    return primitive_mask_gr(name, matrix, points);
}

std::pair<ElementPtr, PruneStats> prune_redundant(ElementPtr root, const geom::Geometry& source_geom,
                                                  double target_iou, int preferred_count, double safety) {
    auto pieces = output_pieces(root);
    PruneStats stats;
    stats.initial_pieces = (int)pieces.size();
    if (pieces.empty() || source_geom.is_empty()) return {root, stats};
    auto bounds = source_geom.bounds();
    double minx = bounds[0], miny = bounds[1], maxx = bounds[2], maxy = bounds[3];
    double step = std::max(maxx - minx, maxy - miny) / 3000;
    // numpy arange float semantics: re-rounded delta, multiplication form.
    std::vector<double> xs = numpy_arange(std::floor(minx / step) * step + step / 2, maxx, step);
    std::vector<double> ys = numpy_arange(std::floor(miny / step) * step + step / 2, maxy, step);
    std::vector<XY> xy;
    xy.reserve(xs.size() * ys.size());
    for (double y : ys)
        for (double x : xs) xy.emplace_back(x, y);
    std::vector<char> target = geom::contains_xy(source_geom, xy);
    std::vector<std::vector<char>> masks(pieces.size());
    std::vector<int> coverage(xy.size(), 0);
    for (size_t pi = 0; pi < pieces.size(); ++pi) {
        const auto& piece = pieces[pi];
        double cxmin = 1e300, cxmax = -1e300, cymin = 1e300, cymax = -1e300;
        for (auto [ux, uy] : {XY{0, 0}, {1, 0}, {0, 1}, {1, 1}}) {
            double wx = piece.world(0, 0) * ux + piece.world(0, 1) * uy + piece.world(0, 2);
            double wy = piece.world(1, 0) * ux + piece.world(1, 1) * uy + piece.world(1, 2);
            cxmin = std::min(cxmin, wx);
            cxmax = std::max(cxmax, wx);
            cymin = std::min(cymin, wy);
            cymax = std::max(cymax, wy);
        }
        masks[pi].assign(xy.size(), 0);
        std::vector<char>& mask = masks[pi];
        Mat3 inv = piece.world.inverse();
        const std::string& name = piece.name;
        // fused single pass: bbox reject, primitive test, coverage accumulate.
        // disjoint index chunks across threads keep integer adds exact.
        parallel_for(xy.size(), [&](size_t lo, size_t hi) {
            double eps = 1e-9;
            for (size_t i = lo; i < hi; ++i) {
                double x = xy[i].first, y = xy[i].second;
                if (x < cxmin || x > cxmax || y < cymin || y > cymax) continue;
                double u = inv(0, 0) * x + inv(0, 1) * y + inv(0, 2);
                double v = inv(1, 0) * x + inv(1, 1) * y + inv(1, 2);
                bool inside;
                if (name == "square" || name == "square-linear-gradient") {
                    inside = u >= -eps && v >= -eps && u <= 1 + eps && v <= 1 + eps;
                } else if (name == "slope") {
                    inside = u <= 1 + eps && v <= 1 + eps && u + v >= 1 - eps;
                } else if (name == "full-circle") {
                    inside = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) <= 0.25 + eps;
                } else if (name == "full-circle-radial-gradient") {
                    inside = (u - 1) * (u - 1) + (v - 1) * (v - 1) <= 1 + eps;
                } else {
                    double radius = (1 - u) * (1 - u) + (1 - v) * (1 - v);
                    inside = u <= 1 + eps && v <= 1 + eps && radius <= 1 + eps;
                    if (name == "quarter-circle-outline") inside = inside && radius >= 0.81 - eps;
                    if (name == "eighth-circle-radial-gradient") inside = inside && (u + eps >= v);
                    if (name == "arctan-half-sector-radial-gradient")
                        inside = inside && ((1 - v) + eps >= 2 * (1 - u));
                }
                if (inside) {
                    mask[i] = 1;
                    coverage[i] += 1;
                }
            }
        });
    }
    double cell_area = step * step;
    double limit = target_iou + safety;
    if (std::getenv("GR_VF_PRUNE")) {
        double sc = lattice_score(target, coverage);
        fprintf(stderr, "prune init score=%.17g limit=%.17g npieces=%zu step=%.17g\n",
                sc, limit, pieces.size(), step);
    }
    std::vector<char> alive(pieces.size(), 1);
    struct Removed {
        size_t i;
        std::string name;
        int cost, loss, gain;
    };
    std::vector<Removed> removed;
    while ((int)(pieces.size() - removed.size()) > preferred_count || lattice_score(target, coverage) > limit) {
        bool any = false;
        int best_cost = 0, best_loss = 0, best_gain = 0;
        size_t best_i = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (!alive[i]) continue;
            std::atomic<int> loss_acc{0}, gain_acc{0};
            parallel_for(xy.size(), [&](size_t lo, size_t hi) {
                int loss = 0, gain = 0;
                for (size_t k = lo; k < hi; ++k) {
                    if (coverage[k] == 1 && masks[i][k]) {
                        if (target[k]) ++loss;
                        else ++gain;
                    }
                }
                if (loss) loss_acc.fetch_add(loss, std::memory_order_relaxed);
                if (gain) gain_acc.fetch_add(gain, std::memory_order_relaxed);
            });
            int loss = loss_acc.load(), gain = gain_acc.load();
            int cost = loss - gain;
            if (!any || cost < best_cost) {
                any = true;
                best_cost = cost;
                best_loss = loss;
                best_gain = gain;
                best_i = i;
            }
        }
        if (!any) break;
        if ((int)(pieces.size() - removed.size()) <= preferred_count && best_cost > 0) break;
        std::vector<int> trial = coverage;
        for (size_t k = 0; k < xy.size(); ++k) trial[k] -= masks[best_i][k];
        double trial_score = lattice_score(target, trial);
        if (std::getenv("GR_VF_PRUNE"))
            fprintf(stderr, "prune iter best_i=%zu cost=%d loss=%d gain=%d trial_score=%.17g\n",
                    best_i, best_cost, best_loss, best_gain, trial_score);
        if (trial_score < limit) break;
        coverage = trial;
        alive[best_i] = 0;
        removed.push_back({best_i, pieces[best_i].name, best_cost, best_loss, best_gain});
    }
    std::sort(removed.begin(), removed.end(), [](const Removed& a, const Removed& b) { return a.i > b.i; });
    for (const auto& rem : removed) {
        pieces[rem.i].parent->remove(pieces[rem.i].use);
    }
    stats.removed = (int)removed.size();
    stats.pruned = !removed.empty();
    stats.remaining_pieces = (int)(pieces.size() - removed.size());
    stats.lattice_iou = lattice_score(target, coverage);
    stats.lattice_cell_area = cell_area;
    return {root, stats};
}

std::optional<std::tuple<double, double, double>> geometric_metrics(const geom::Geometry& source_geom,
                                                                    const ElementPtr& output_root) {
    geom::Geometry output_geom = output_geometry(output_root);
    if (source_geom.is_empty() || output_geom.is_empty()) {
        if (std::getenv("GR_GMTRACE")) {
            std::fprintf(stderr, "[gmtrace] nullopt: src_empty=%d out_empty=%d\n", (int)source_geom.is_empty(), (int)output_geom.is_empty());
            std::fflush(stderr);
        }
        return std::nullopt;
    }
    double uni = geom::union_geom(source_geom, output_geom).area();
    if (!uni) return std::make_tuple(1.0, 0.0, 0.0);
    double inter = geom::intersection(source_geom, output_geom).area();
    double missing = geom::difference(source_geom, output_geom).area() / uni;
    double extra = geom::difference(output_geom, source_geom).area() / uni;
    return std::make_tuple(inter / uni, missing, extra);
}

}  // namespace gr::vf
