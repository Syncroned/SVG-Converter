// Port of vector_candidates.py - recognize affine-compatible vector
// structures before raster inference.

#include "vector_candidates.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>

#include "candidates.hpp"
#include "core/geom.hpp"
#include "svg/svgpath.hpp"
#include "svg/xml.hpp"
#include "primitives.hpp"

namespace gr {

namespace {

using XY = std::pair<double, double>;

inline double hypot2d(XY a, XY b) { return std::hypot(a.first - b.first, a.second - b.second); }

// svgelements-style flattened shape with inherited paint context
struct Shape {
    std::string kind;  // rect, circle, ellipse, line, polygon, polyline, path
    std::map<std::string, std::string> attrs;
    Mat3 transform = Mat3::identity();
    std::string stroke;       // resolved, empty means unspecified
    std::string fill;         // resolved
    bool has_stroke = false;  // explicitly present anywhere up the chain
    bool has_fill = false;
    double stroke_width = 1.0;
    std::string stroke_linecap = "butt";
    std::string fill_rule;
};

double parse_length(const std::string& value, double fallback = 0.0) {
    if (value.empty()) return fallback;
    try {
        return std::stod(value);
    } catch (...) {
        return fallback;
    }
}

std::string lower(std::string s) {
    for (auto& c : s) c = (char)tolower(c);
    return s;
}

// parse "0 0 1 1" / "0,0 1,1" point lists
std::vector<XY> parse_points(const std::string& text) {
    std::vector<double> nums;
    std::string cur;
    for (char c : text) {
        if (isdigit(c) || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
            cur += c;
        else if (!cur.empty()) {
            nums.push_back(std::stod(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) nums.push_back(std::stod(cur));
    std::vector<XY> out;
    for (size_t i = 0; i + 1 < nums.size(); i += 2) out.push_back({nums[i], nums[i + 1]});
    return out;
}

Mat3 parse_transform_attr(const std::string& value);

// minimal re-implementation of the transform list grammar
Mat3 parse_transform_attr(const std::string& value) {
    Mat3 out = Mat3::identity();
    size_t pos = 0;
    while (pos < value.size()) {
        while (pos < value.size() && (isspace(value[pos]) || value[pos] == ',')) ++pos;
        if (pos >= value.size()) break;
        size_t start = pos;
        while (pos < value.size() && isalpha(value[pos])) ++pos;
        std::string name = value.substr(start, pos - start);
        while (pos < value.size() && isspace(value[pos])) ++pos;
        if (pos >= value.size() || value[pos] != '(') break;
        ++pos;
        std::vector<double> args;
        std::string cur;
        for (; pos < value.size() && value[pos] != ')'; ++pos) {
            char c = value[pos];
            if (isdigit(c) || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
                cur += c;
            else if (!cur.empty()) {
                args.push_back(std::stod(cur));
                cur.clear();
            }
        }
        if (!cur.empty()) args.push_back(std::stod(cur));
        if (pos < value.size()) ++pos;  // consume ')'
        Mat3 m = Mat3::identity();
        if (name == "matrix" && args.size() >= 6)
            m = affine_matrix(args[0], args[1], args[2], args[3], args[4], args[5]);
        else if (name == "translate")
            m = translation(args.size() > 0 ? args[0] : 0, args.size() > 1 ? args[1] : 0);
        else if (name == "scale")
            m = scaling(args.size() > 0 ? args[0] : 1, args.size() > 1 ? args[1] : (args.size() > 0 ? args[0] : 1));
        else if (name == "rotate") {
            m = rotation_degrees(args.size() > 0 ? args[0] : 0);
            if (args.size() >= 3) m = compose({translation(args[1], args[2]), m, translation(-args[1], -args[2])});
        } else if (name == "skewX" && args.size() >= 1) {
            m = affine_matrix(1, 0, std::tan(args[0] * M_PI / 180), 1, 0, 0);
        } else if (name == "skewY" && args.size() >= 1) {
            m = affine_matrix(1, std::tan(args[0] * M_PI / 180), 0, 1, 0, 0);
        }
        out = out * m;
    }
    return out;
}

// walk the DOM flattening groups; yield recognized shapes with world transforms
std::vector<Shape> walk_shapes(const xml::ElementPtr& root) {
    std::vector<Shape> out;
    static const std::set<std::string> shape_tags = {"rect", "circle", "ellipse", "line", "polyline", "polygon",
                                                     "path"};
    std::function<void(const xml::Element&, const Mat3&, const std::string&, bool, const std::string&, bool, double,
                       const std::string&, const std::string&)>
        walk = [&](const xml::Element& node, const Mat3& matrix, const std::string& stroke, bool has_stroke,
                   const std::string& fill, bool has_fill, double stroke_width, const std::string& linecap,
                   const std::string& fill_rule) {
            Mat3 world = matrix * parse_transform_attr(node.get("transform", ""));
            std::string nstroke = stroke;
            bool nhas_stroke = has_stroke;
            if (node.has("stroke")) {
                nstroke = node.get("stroke", "");
                nhas_stroke = true;
            }
            std::string nfill = fill;
            bool nhas_fill = has_fill;
            if (node.has("fill")) {
                nfill = node.get("fill", "");
                nhas_fill = true;
            }
            double nsw = stroke_width;
            if (node.has("stroke-width")) nsw = parse_length(node.get("stroke-width", ""), stroke_width);
            std::string ncap = linecap;
            if (node.has("stroke-linecap")) ncap = node.get("stroke-linecap", "");
            std::string nrule = fill_rule;
            if (node.has("fill-rule")) nrule = node.get("fill-rule", "");
            std::string tag = xml::local_name(node.tag);
            if (shape_tags.count(tag)) {
                Shape shape;
                shape.kind = tag;
                for (auto& a : node.attrs) shape.attrs[a.name] = a.value;
                shape.transform = world;
                shape.stroke = nstroke;
                shape.fill = nfill;
                shape.has_stroke = nhas_stroke;
                shape.has_fill = nhas_fill;
                shape.stroke_width = nsw;
                shape.stroke_linecap = ncap;
                shape.fill_rule = nrule;
                out.push_back(shape);
            }
            // svgelements select() recurses only into Group/Use - children of
            // clipPath, defs, mask, marker, pattern, etc. are never yielded.
            for (auto& child : node.children) {
                std::string ctag = xml::local_name(child->tag);
                if (ctag == "g" || ctag == "use" || shape_tags.count(ctag))
                    walk(*child, world, nstroke, nhas_stroke, nfill, nhas_fill, nsw, ncap, nrule);
            }
        };
    for (auto& child : root->children) {
        std::string ctag = xml::local_name(child->tag);
        static const std::set<std::string> shape_tags_root = {"rect", "circle", "ellipse", "line",
                                                              "polyline", "polygon", "path"};
        if (ctag == "g" || ctag == "use" || shape_tags_root.count(ctag))
            walk(*child, Mat3::identity(), "", false, "", false, 1.0, "butt", "");
    }
    return out;
}

bool stroke_active(const Shape& shape) {
    return shape.has_stroke && !shape.stroke.empty() && lower(shape.stroke) != "none";
}
bool fill_active(const Shape& shape) {
    // fill defaults to black when unspecified (SVG default); a shape is
    // "stroke only" only when fill is explicitly none
    return !(shape.has_fill && lower(shape.fill) == "none");
}

Mat3 rect_matrix(double x, double y, double width, double height) {
    return affine_matrix(width, 0, 0, height, x, y);
}

bool is_orthogonal(const std::vector<XY>& points) {
    if (points.size() < 3) return false;
    for (size_t i = 0; i < points.size(); ++i) {
        XY nxt = points[(i + 1) % points.size()];
        double dx = std::abs(nxt.first - points[i].first);
        double dy = std::abs(nxt.second - points[i].second);
        if (dx > 1e-7 && dy > 1e-7) return false;
    }
    return true;
}

double signed_area(const std::vector<XY>& points) {
    double sum = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        const XY& a = points[i];
        const XY& b = points[(i + 1) % points.size()];
        sum += a.first * b.second - b.first * a.second;
    }
    return sum / 2.0;
}

// exact horizontal-slab decomposition of an orthogonal polygon
std::vector<std::array<double, 4>> scanline_rectangles(const std::vector<XY>& shell,
                                                       const std::vector<std::vector<XY>>& holes = {}) {
    geom::BPloy polygon;
    try {
        polygon = geom::make_polygon(shell, holes);
    } catch (...) {
        return {};
    }
    double area = 0;
    try {
        area = boost::geometry::area(polygon);
    } catch (...) {
        return {};
    }
    if (!geom::polygon_valid(polygon) || std::abs(area) < 1e-9) return {};
    std::set<double> ys;
    for (auto& p : shell) ys.insert(p.second);
    for (auto& hole : holes)
        for (auto& p : hole) ys.insert(p.second);
    if (ys.size() < 2) return {};
    double minx = 1e300, maxx = -1e300;
    for (auto& p : shell) {
        minx = std::min(minx, p.first);
        maxx = std::max(maxx, p.first);
    }
    struct Row {
        double y0, y1;
        std::vector<XY> intervals;
    };
    std::vector<Row> rows;
    std::vector<double> ylist(ys.begin(), ys.end());
    for (size_t i = 0; i + 1 < ylist.size(); ++i) {
        double y0 = ylist[i], y1 = ylist[i + 1];
        if (y1 - y0 <= 1e-9) continue;
        double ymid = (y0 + y1) / 2.0;
        geom::Linestring line;
        boost::geometry::append(line, geom::Pt(minx - 1.0, ymid));
        boost::geometry::append(line, geom::Pt(maxx + 1.0, ymid));
        std::vector<XY> intervals;
        for (const auto& piece : geom::intersection_lines(polygon, line)) {
            if (piece.size() < 2) continue;
            double xa = piece.front().first, xb = piece.back().first;
            if (xa > xb) std::swap(xa, xb);
            if (xb - xa > 1e-8) intervals.push_back({xa, xb});
        }
        std::sort(intervals.begin(), intervals.end());
        if (!intervals.empty()) rows.push_back({y0, y1, intervals});
    }
    std::vector<std::array<double, 4>> merged;
    std::map<XY, XY> active;  // (xa,xb) -> (start,end)
    auto close_all = [&]() {
        for (auto& kv : active) merged.push_back({kv.first.first, kv.second.first, kv.first.second - kv.first.first,
                                                  kv.second.second - kv.second.first});
        active.clear();
    };
    double previous_y1 = 0;
    bool have_previous = false;
    for (auto& row : rows) {
        if (!have_previous || std::abs(row.y0 - previous_y1) > 1e-8) close_all();
        std::set<XY> current(row.intervals.begin(), row.intervals.end());
        for (auto it = active.begin(); it != active.end();) {
            if (!current.count(it->first)) {
                merged.push_back({it->first.first, it->second.first, it->first.second - it->first.first,
                                  it->second.second - it->second.first});
                it = active.erase(it);
            } else {
                ++it;
            }
        }
        for (auto& interval : current) {
            if (interval.first - interval.second == 0) continue;
            auto it = active.find(interval);
            if (it != active.end())
                it->second.second = row.y1;
            else
                active[interval] = {row.y0, row.y1};
        }
        previous_y1 = row.y1;
        have_previous = true;
    }
    close_all();
    std::vector<std::array<double, 4>> out;
    for (auto& rect : merged)
        if (rect[2] > 1e-8 && rect[3] > 1e-8) out.push_back(rect);
    return out;
}

std::vector<double> annulus_cover_radii(double outer_radius, double inner_radius) {
    if (inner_radius <= 0 || outer_radius <= inner_radius) return {};
    if (inner_radius > 0.9 * outer_radius + 1e-9) return {};
    std::vector<double> radii;
    double covered = outer_radius;
    for (int i = 0; i < 24; ++i) {
        if (0.9 * covered <= inner_radius + 1e-9) {
            double final = inner_radius / 0.9;
            if (final <= outer_radius + 1e-7) radii.push_back(final);
            break;
        }
        radii.push_back(covered);
        covered *= 0.9;
        if (covered <= inner_radius + 1e-9) {
            double final = inner_radius / 0.9;
            if (final <= outer_radius + 1e-7 && (radii.empty() || std::abs(final - radii.back()) > 1e-7))
                radii.push_back(final);
            break;
        }
    }
    return radii;
}

std::vector<XY> transform_xy(const Mat3& m, const std::vector<XY>& pts) {
    std::vector<XY> out;
    for (auto& p : pts) {
        out.push_back({m(0, 0) * p.first + m(0, 1) * p.second + m(0, 2),
                       m(1, 0) * p.first + m(1, 1) * p.second + m(1, 2)});
    }
    return out;
}

}  // namespace

std::vector<VectorSpec> vector_primitive_specs(const std::string& data, const AnalyzedSVG& analyzed) {
    xml::ElementPtr root;
    try {
        root = xml::parse(data);
    } catch (...) {
        return {};
    }
    std::vector<VectorSpec> specs;

    double vx = analyzed.viewbox[0], vy = analyzed.viewbox[1], vw = analyzed.viewbox[2], vh = analyzed.viewbox[3];
    double width = analyzed.raster_width, height = analyzed.raster_height;
    Mat3 conversion = compose({translation(-0.5, -0.5), scaling(width / vw, height / vh), translation(-vx, -vy)});

    auto convert = [&](const Mat3& matrix) { return conversion * matrix; };
    auto add = [&](const std::string& primitive, const Mat3& matrix, const std::string& source) {
        bool finite = true;
        for (int r = 0; r < 3 && finite; ++r)
            for (int c = 0; c < 3 && finite; ++c)
                if (!std::isfinite(matrix(r, c))) finite = false;
        if (finite) specs.push_back({primitive, convert(matrix), source});
    };

    for (const Shape& shape : walk_shapes(root)) {
        const Mat3& transform = shape.transform;
        if (shape.kind == "rect") {
            double x = parse_length(shape.attrs.count("x") ? shape.attrs.at("x") : "");
            double y = parse_length(shape.attrs.count("y") ? shape.attrs.at("y") : "");
            double width = parse_length(shape.attrs.count("width") ? shape.attrs.at("width") : "");
            double height = parse_length(shape.attrs.count("height") ? shape.attrs.at("height") : "");
            double rx = parse_length(shape.attrs.count("rx") ? shape.attrs.at("rx") : "");
            double ry = parse_length(shape.attrs.count("ry") ? shape.attrs.at("ry") : "");
            if (!shape.attrs.count("rx")) rx = 0;
            if (!shape.attrs.count("ry")) ry = rx;
            if (rx == 0) rx = ry;
            if (ry == 0) ry = rx;
            rx = std::min(rx, width / 2.0);
            ry = std::min(ry, height / 2.0);
            bool stroke_only = stroke_active(shape) && !fill_active(shape);
            if (stroke_only && rx <= 1e-9 && ry <= 1e-9) {
                double stroke_width = shape.stroke_width;
                double half = stroke_width / 2.0;
                double ox0 = x - half, oy0 = y - half;
                double ox1 = x + width + half, oy1 = y + height + half;
                double ix0 = x + half, iy0 = y + half;
                double ix1 = x + width - half, iy1 = y + height - half;
                std::vector<std::array<double, 4>> strips;
                if (ix0 < ix1 && iy0 < iy1) {
                    strips = {{ox0, oy0, ix0 - ox0, oy1 - oy0},
                              {ix1, oy0, ox1 - ix1, oy1 - oy0},
                              {ix0, oy0, ix1 - ix0, iy0 - oy0},
                              {ix0, iy1, ix1 - ix0, oy1 - iy1}};
                } else {
                    strips = {{ox0, oy0, ox1 - ox0, oy1 - oy0}};
                }
                for (auto& strip : strips)
                    if (strip[2] > 1e-8 && strip[3] > 1e-8)
                        add("square", transform * rect_matrix(strip[0], strip[1], strip[2], strip[3]),
                            "vector-stroked-rectangle");
                continue;
            }
            if (rx <= 1e-9 || ry <= 1e-9) {
                add("square", transform * rect_matrix(x, y, width, height), "vector-rectangle");
            } else {
                add("square", transform * rect_matrix(x + rx, y, width - 2 * rx, height),
                    "vector-rounded-core-vertical");
                add("square", transform * rect_matrix(x, y + ry, width, height - 2 * ry),
                    "vector-rounded-core-horizontal");
                std::vector<std::pair<XY, double>> corners = {
                    {{x + rx, y + ry}, 0.0},
                    {{x + width - rx, y + ry}, 90.0},
                    {{x + width - rx, y + height - ry}, 180.0},
                    {{x + rx, y + height - ry}, 270.0},
                };
                for (auto& corner : corners) {
                    double rotation = corner.second;
                    Mat3 rot = rotation_degrees(rotation);
                    Mat3 local = compose({translation(corner.first.first, corner.first.second), rot,
                                          scaling(rx, ry), translation(-1.0, -1.0)});
                    add("quarter-circle", transform * local, "vector-rounded-corner");
                }
            }
        } else if (shape.kind == "circle") {
            double cx = parse_length(shape.attrs.count("cx") ? shape.attrs.at("cx") : "");
            double cy = parse_length(shape.attrs.count("cy") ? shape.attrs.at("cy") : "");
            double radius = parse_length(shape.attrs.count("r") ? shape.attrs.at("r") : "");
            bool stroke_only = stroke_active(shape) && !fill_active(shape);
            if (stroke_only) {
                double stroke_width = shape.stroke_width;
                double outer = radius + stroke_width / 2.0;
                double inner = std::max(0.0, radius - stroke_width / 2.0);
                if (inner <= 1e-9) {
                    Mat3 local = compose({translation(cx, cy), scaling(2 * outer, 2 * outer), translation(-0.5, -0.5)});
                    add("full-circle", transform * local, "vector-stroked-circle");
                } else {
                    for (double strip_radius : annulus_cover_radii(outer, inner))
                        for (double rotation : {0.0, 90.0, 180.0, 270.0}) {
                            Mat3 local = ring_quarter_matrix({cx, cy}, strip_radius, rotation);
                            add("quarter-circle-outline", transform * local, "vector-stroked-circle-ring");
                        }
                }
            } else {
                Mat3 local = compose({translation(cx, cy), scaling(2 * radius, 2 * radius), translation(-0.5, -0.5)});
                add("full-circle", transform * local, "vector-circle");
            }
        } else if (shape.kind == "ellipse") {
            double cx = parse_length(shape.attrs.count("cx") ? shape.attrs.at("cx") : "");
            double cy = parse_length(shape.attrs.count("cy") ? shape.attrs.at("cy") : "");
            double rx = parse_length(shape.attrs.count("rx") ? shape.attrs.at("rx") : "");
            double ry = parse_length(shape.attrs.count("ry") ? shape.attrs.at("ry") : "");
            Mat3 local = compose({translation(cx, cy), scaling(2 * rx, 2 * ry), translation(-0.5, -0.5)});
            add("full-circle", transform * local, "vector-ellipse");
        } else if (shape.kind == "line") {
            double stroke_width = shape.stroke_width;
            double x1 = parse_length(shape.attrs.count("x1") ? shape.attrs.at("x1") : "");
            double y1 = parse_length(shape.attrs.count("y1") ? shape.attrs.at("y1") : "");
            double x2 = parse_length(shape.attrs.count("x2") ? shape.attrs.at("x2") : "");
            double y2 = parse_length(shape.attrs.count("y2") ? shape.attrs.at("y2") : "");
            double dx = x2 - x1, dy = y2 - y1;
            double length = std::hypot(dx, dy);
            if (length > 1e-9 && stroke_active(shape)) {
                double ux = dx / length, uy = dy / length;
                double nx = -uy * stroke_width / 2.0, ny = ux * stroke_width / 2.0;
                std::string cap = lower(shape.stroke_linecap);
                double extension = cap == "square" ? stroke_width / 2.0 : 0.0;
                double ax = x1 - ux * extension, ay = y1 - uy * extension;
                double bx = x2 + ux * extension, by = y2 + uy * extension;
                std::vector<XY> corners = {
                    {ax + nx, ay + ny}, {bx + nx, by + ny}, {bx - nx, by - ny}, {ax - nx, ay - ny}};
                corners = transform_xy(transform, corners);
                specs.push_back({"square", convert(parallelogram_matrix(corners)), "vector-stroked-line"});
                if (cap == "round") {
                    double radius = stroke_width / 2.0;
                    for (XY center : {XY{x1, y1}, XY{x2, y2}}) {
                        Mat3 local =
                            compose({translation(center.first, center.second), scaling(2 * radius, 2 * radius),
                                     translation(-0.5, -0.5)});
                        add("full-circle", transform * local, "vector-stroked-line-cap");
                    }
                }
            }
        } else if (shape.kind == "polygon") {
            std::vector<XY> local_points = parse_points(shape.attrs.count("points") ? shape.attrs.at("points") : "");
            std::vector<XY> points = transform_xy(transform, local_points);
            if (points.size() >= 3 && is_orthogonal(points)) {
                std::vector<std::array<double, 4>> rectangles = scanline_rectangles(local_points);
                for (auto& rect : rectangles)
                    add("square", transform * rect_matrix(rect[0], rect[1], rect[2], rect[3]),
                        "vector-scanline-rectangle");
            } else if (points.size() == 3) {
                specs.push_back({"slope", convert(triangle_matrix(points)), "vector-triangle"});
            } else if (points.size() == 4) {
                const std::vector<XY>& p = points;
                double parallelism = std::hypot((p[0].first + p[2].first) - (p[1].first + p[3].first),
                                                (p[0].second + p[2].second) - (p[1].second + p[3].second));
                double scale = std::max({hypot2d(p[1], p[0]), hypot2d(p[2], p[1]), 1.0});
                if (parallelism < scale * 1e-4)
                    specs.push_back({"square", convert(parallelogram_matrix(p)), "vector-parallelogram"});
            }
        } else if (shape.kind == "path") {
            std::vector<SegmentPtr> parsed;
            try {
                parsed = parse_path(shape.attrs.count("d") ? shape.attrs.at("d") : "");
            } catch (...) {
                continue;
            }
            if (parsed.empty()) continue;

            bool all_arcs = true;
            for (auto& seg : parsed)
                if (!seg->is_arc()) all_arcs = false;
            bool skip_to_next = false;
            if (all_arcs) {
                std::vector<std::vector<ArcSeg*>> arc_subpaths(1);
                bool have_previous = false;
                Cplx previous_end = 0;
                for (auto& seg : parsed) {
                    ArcSeg* arc = static_cast<ArcSeg*>(seg.get());
                    if (have_previous && std::abs(arc->start - previous_end) > 1e-6) arc_subpaths.emplace_back();
                    arc_subpaths.back().push_back(arc);
                    previous_end = arc->end;
                    have_previous = true;
                }
                std::vector<std::pair<XY, double>> circles;
                for (auto& parts : arc_subpaths) {
                    if (parts.empty()) continue;
                    std::vector<XY> centers;
                    std::vector<double> radii;
                    double sweep = 0;
                    for (ArcSeg* arc : parts) {
                        Cplx center = arc->center;
                        centers.push_back({center.real(), center.imag()});
                        radii.push_back((std::abs(arc->radius.real()) + std::abs(arc->radius.imag())) / 2.0);
                        sweep += std::abs(arc->delta);
                    }
                    double mean_r = 0;
                    for (double r : radii) mean_r += r;
                    mean_r /= radii.size();
                    double var = 0, mean = mean_r;
                    for (double r : radii) var += (r - mean) * (r - mean);
                    double stddev = std::sqrt(var / radii.size());
                    if (sweep > 350.0 && stddev < std::max(1e-5, mean_r * 0.01)) {
                        double cx = 0, cy = 0;
                        for (auto& c : centers) {
                            cx += c.first;
                            cy += c.second;
                        }
                        circles.push_back({{cx / centers.size(), cy / centers.size()}, mean_r});
                    }
                }
                if (circles.size() == 2) {
                    if (circles[0].second < circles[1].second) std::swap(circles[0], circles[1]);
                    XY outer_center = circles[0].first;
                    double outer_radius = circles[0].second;
                    double inner_radius = circles[1].second;
                    double center_error = hypot2d(outer_center, circles[1].first);
                    bool evenodd = lower(shape.fill_rule) == "evenodd" || lower(shape.fill_rule) == "even-odd";
                    if (center_error <= std::max(1e-5, outer_radius * 0.02) && evenodd) {
                        for (double radius : annulus_cover_radii(outer_radius, inner_radius))
                            for (double rotation : {0.0, 90.0, 180.0, 270.0}) {
                                Mat3 local = ring_quarter_matrix(outer_center, radius, rotation);
                                add("quarter-circle-outline", transform * local, "vector-concentric-ring");
                            }
                        skip_to_next = true;
                    }
                }
            }
            if (skip_to_next) continue;

            bool all_lines = true;
            for (auto& seg : parsed)
                if (!seg->is_line()) all_lines = false;
            if (!all_lines) continue;

            std::vector<std::vector<XY>> subpaths;
            std::vector<XY> current;
            bool have_previous = false;
            XY previous_end{0, 0};
            for (auto& seg : parsed) {
                XY start_point{seg->start.real(), seg->start.imag()};
                XY end_point{seg->end.real(), seg->end.imag()};
                if (!current.empty() && have_previous) {
                    double discontinuity =
                        std::abs(start_point.first - previous_end.first) + std::abs(start_point.second - previous_end.second);
                    if (discontinuity > 1e-7) {
                        subpaths.push_back(current);
                        current.clear();
                    }
                }
                if (current.empty()) current.push_back(start_point);
                current.push_back(end_point);
                previous_end = end_point;
                have_previous = true;
            }
            if (!current.empty()) subpaths.push_back(current);

            std::vector<std::vector<XY>> cleaned;
            for (auto& points : subpaths) {
                if (points.size() > 1 && std::abs(points.front().first - points.back().first) < 1e-7 &&
                    std::abs(points.front().second - points.back().second) < 1e-7)
                    points.pop_back();
                if (points.size() >= 3) cleaned.push_back(points);
            }

            auto axis_aligned_box = [](const std::vector<XY>& points) -> std::optional<std::array<double, 4>> {
                if (points.size() != 4) return std::nullopt;
                double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
                for (auto& p : points) {
                    x0 = std::min(x0, p.first);
                    y0 = std::min(y0, p.second);
                    x1 = std::max(x1, p.first);
                    y1 = std::max(y1, p.second);
                }
                std::vector<XY> expected = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
                std::set<XY> actual(points.begin(), points.end());
                if (actual.size() != 4) return std::nullopt;
                for (auto& b : expected) {
                    bool found = false;
                    for (auto& a : actual)
                        if (std::abs(a.first - b.first) < 1e-6 && std::abs(a.second - b.second) < 1e-6) found = true;
                    if (!found) return std::nullopt;
                }
                return std::array<double, 4>{x0, y0, x1, y1};
            };

            bool frame_handled = false;
            if (cleaned.size() == 2) {
                std::vector<std::optional<std::array<double, 4>>> boxes = {axis_aligned_box(cleaned[0]),
                                                                           axis_aligned_box(cleaned[1])};
                if (boxes[0] && boxes[1]) {
                    double area0 = std::abs(signed_area(cleaned[0]));
                    double area1 = std::abs(signed_area(cleaned[1]));
                    int outer_index = area0 >= area1 ? 0 : 1;
                    int inner_index = 1 - outer_index;
                    auto outer = *boxes[outer_index];
                    auto inner = *boxes[inner_index];
                    bool nested = outer[0] < inner[0] && inner[0] < inner[2] && inner[2] < outer[2] &&
                                  outer[1] < inner[1] && inner[1] < inner[3] && inner[3] < outer[3];
                    bool opposite_winding = signed_area(cleaned[0]) * signed_area(cleaned[1]) < 0;
                    bool evenodd = lower(shape.fill_rule) == "evenodd" || lower(shape.fill_rule) == "even-odd";
                    if (nested && (opposite_winding || evenodd)) {
                        double x0 = outer[0], y0 = outer[1], x1 = outer[2], y1 = outer[3];
                        double ix0 = inner[0], iy0 = inner[1], ix1 = inner[2], iy1 = inner[3];
                        std::vector<std::array<double, 4>> strips = {
                            {x0, y0, ix0 - x0, y1 - y0},
                            {ix1, y0, x1 - ix1, y1 - y0},
                            {ix0, y0, ix1 - ix0, iy0 - y0},
                            {ix0, iy1, ix1 - ix0, y1 - iy1},
                        };
                        for (auto& strip : strips)
                            if (strip[2] > 1e-8 && strip[3] > 1e-8)
                                add("square", transform * rect_matrix(strip[0], strip[1], strip[2], strip[3]),
                                    "vector-rectangular-frame");
                        frame_handled = true;
                    }
                }
            }

            if (!frame_handled && !cleaned.empty()) {
                bool all_ortho = true;
                for (auto& points : cleaned)
                    if (!is_orthogonal(points)) all_ortho = false;
                if (all_ortho) {
                    size_t shell_index = 0;
                    double largest = -1;
                    for (size_t i = 0; i < cleaned.size(); ++i) {
                        double a = std::abs(signed_area(cleaned[i]));
                        if (a > largest) {
                            largest = a;
                            shell_index = i;
                        }
                    }
                    std::vector<XY> shell = cleaned[shell_index];
                    std::vector<std::vector<XY>> holes;
                    for (size_t i = 0; i < cleaned.size(); ++i)
                        if (i != shell_index) holes.push_back(cleaned[i]);
                    std::vector<std::array<double, 4>> rectangles = scanline_rectangles(shell, holes);
                    for (auto& rect : rectangles)
                        add("square", transform * rect_matrix(rect[0], rect[1], rect[2], rect[3]),
                            "vector-scanline-rectangle");
                    frame_handled = true;
                }
            }

            if (!frame_handled && cleaned.size() == 1 && (cleaned[0].size() == 3 || cleaned[0].size() == 4)) {
                std::vector<XY> arr = transform_xy(transform, cleaned[0]);
                if (arr.size() == 3) {
                    specs.push_back({"slope", convert(triangle_matrix(arr)), "vector-path-triangle"});
                } else {
                    double parallelism = std::hypot((arr[0].first + arr[2].first) - (arr[1].first + arr[3].first),
                                                    (arr[0].second + arr[2].second) - (arr[1].second + arr[3].second));
                    double scale = std::max({hypot2d(arr[1], arr[0]), hypot2d(arr[2], arr[1]), 1.0});
                    if (parallelism < scale * 1e-4)
                        specs.push_back({"square", convert(parallelogram_matrix(arr)), "vector-path-parallelogram"});
                }
            }
        }
    }
    return specs;
}

}  // namespace gr
