// Port of vectorfit/gradient_fit.py - direct layered reconstruction of
// primitive-compatible gradient fills.

#include "vectorfit/gradient_fit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <set>

#include "vectorfit/trf.hpp"
#include "core/optimize.hpp"
#include "exact/lapack_bind.hpp"
#include "core/parallel.hpp"

// --- dense bit-trace probes (env-gated) ---
#include <cstdlib>
#include <cstdint>
static bool ovl_trace_on() {
    static int on = -1;
    if (on < 0) on = std::getenv("GR_TRACE_OVL") ? 1 : 0;
    return on == 1;
}
static std::string hx(double v) {
    uint64_t u;
    std::memcpy(&u, &v, 8);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)u);
    return buf;
}
static void ovl_line(const std::string& line) {
    if (!ovl_trace_on()) return;
    FILE* f = std::fopen("C:/tmp/moaitest/ovl-cpp.txt", "a");
    if (!f) return;
    std::fputs(line.c_str(), f);
    std::fputc('\n', f);
    std::fclose(f);
}
// --- end probes ---

#include "vectorfit/fit/accuracy_fit.hpp"
#include "vectorfit/scene/embedded_shapes.hpp"
#include "vectorfit/fit/geometry_refine.hpp"
#include "vectorfit/recreate.hpp"

namespace gr::vf {

namespace {

constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";
constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

using XY = std::pair<double, double>;

Cplx affine_point(const Mat3& m, Cplx p) {
    // python: matrix @ np.array([x, y, 1.0]) - openblas dgemv bit-exactly.
    double mm[9] = {m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), m(2, 0), m(2, 1), m(2, 2)};
    double vv[3] = {p.real(), p.imag(), 1.0};
    double out[3];
    if (lapackbind::matvec(mm, vv, out, 3, 3)) return {out[0], out[1]};
    double x = m(0, 0) * p.real() + m(0, 1) * p.imag() + m(0, 2);
    double y = m(1, 0) * p.real() + m(1, 1) * p.imag() + m(1, 2);
    return {x, y};
}

Mat3 piece_matrix(const LayeredPiece& piece) {
    Mat3 m;
    m(0, 0) = piece.x.real(); m(0, 1) = piece.y.real(); m(0, 2) = piece.origin.real();
    m(1, 0) = piece.x.imag(); m(1, 1) = piece.y.imag(); m(1, 2) = piece.origin.imag();
    m(2, 0) = 0.0;            m(2, 1) = 0.0;            m(2, 2) = 1.0;
    return m;
}

LayeredPiece matrix_piece(const std::string& name, const Mat3& matrix, const RGBA& rgba, const std::string& layer) {
    return {name,
            Cplx(matrix(0, 2), matrix(1, 2)),
            Cplx(matrix(0, 0), matrix(1, 0)),
            Cplx(matrix(0, 1), matrix(1, 1)),
            rgba,
            layer};
}

Cplx local_world(const Mat3& matrix, double u, double v) {
    // python: matrix @ np.array([u, v, 1.0]) - numpy dispatches matrix-vector
    // products to openblas dgemv; replicate bit-exactly when the dll loads.
    double mm[9] = {matrix(0, 0), matrix(0, 1), matrix(0, 2),
                    matrix(1, 0), matrix(1, 1), matrix(1, 2),
                    matrix(2, 0), matrix(2, 1), matrix(2, 2)};
    double vv[3] = {u, v, 1.0};
    double out[3];
    if (lapackbind::matvec(mm, vv, out, 3, 3)) return {out[0], out[1]};
    double x = matrix(0, 0) * u + matrix(0, 1) * v + matrix(0, 2);
    double y = matrix(1, 0) * u + matrix(1, 1) * v + matrix(1, 2);
    return {x, y};
}

Cplx local_point(const PaintedShape& shape, Cplx world_point) {
    Mat3 inv = shape.matrix.inverse();
    // python: np.linalg.inv(matrix) @ np.array([x, y, 1.0]) - dgemv replication.
    double mm[9] = {inv(0, 0), inv(0, 1), inv(0, 2), inv(1, 0), inv(1, 1), inv(1, 2),
                    inv(2, 0), inv(2, 1), inv(2, 2)};
    double vv[3] = {world_point.real(), world_point.imag(), 1.0};
    double out[3];
    double x, y;
    if (lapackbind::matvec(mm, vv, out, 3, 3)) {
        x = out[0];
        y = out[1];
    } else {
        x = inv(0, 0) * world_point.real() + inv(0, 1) * world_point.imag() + inv(0, 2);
        y = inv(1, 0) * world_point.real() + inv(1, 1) * world_point.imag() + inv(1, 2);
    }
    if (!std::isfinite(x) || !std::isfinite(y)) return world_point;
    return {x, y};
}

Cplx world_point(const PaintedShape& shape, Cplx local) {
    return affine_point(shape.matrix, local);
}

RGBA paint_at(const PaintedShape& shape, Cplx world) {
    Cplx local = local_point(shape, world);
    return shape.paint.gradient.rgba({local.real(), local.imag()}, shape.local_bbox);
}

// scene target shapes for generalized reconstruction (python module global)
const std::vector<PaintedShape>* SCENE_TARGET_SHAPES = nullptr;

RGBA effective_paint_at(const PaintedShape& shape, Cplx world_point) {
    if (SCENE_TARGET_SHAPES) {
        auto result = evaluate_shapes(*SCENE_TARGET_SHAPES, {{world_point.real(), world_point.imag()}});
        if (!result.second.empty() && result.second[0] > 0.25)
            return {result.first[0][0], result.first[0][1], result.first[0][2], 1.0};
    }
    return paint_at(shape, world_point);
}

std::vector<double> sample_colors(const PaintedShape& shape, Cplx point) {
    RGBA rgba = effective_paint_at(shape, point);
    return {std::get<0>(rgba), std::get<1>(rgba), std::get<2>(rgba), std::get<3>(rgba)};
}

double color_spread(const std::vector<std::vector<double>>& colors) {
    if (colors.empty()) return 0.0;
    double spread = 0.0;
    for (int ch = 0; ch < 4; ++ch) {
        double mn = 1e300, mx = -1e300;
        for (auto& c : colors) {
            mn = std::min(mn, c[ch]);
            mx = std::max(mx, c[ch]);
        }
        spread = std::max(spread, mx - mn);
    }
    return spread;
}

geom::Geometry transformed_geometry(const geom::Geometry& geometry, const Mat3& matrix) {
    // shapely.ops.transform with inverse(matrix): maps world -> canonical.
    // python batches each ring through np.c_[x,y,ones] @ inverse.T - numpy
    // dispatch: n=1 -> dgemv, n>=2 -> transpose-flagged dgemm (bit-exact replication).
    Mat3 inv = matrix.inverse();
    double mm[9] = {inv(0, 0), inv(0, 1), inv(0, 2),
                    inv(1, 0), inv(1, 1), inv(1, 2),
                    inv(2, 0), inv(2, 1), inv(2, 2)};
    geom::Geometry out;
    for (const auto& poly : geometry.polys) {
        auto convert_ring = [&](const geom::Ring& ring) {
            std::vector<XY> pts(ring.size());
            size_t n = ring.size();
            std::vector<double> xyw(n * 3), res(n * 3);
            for (size_t i = 0; i < n; ++i) {
                xyw[i * 3] = ring[i].x();
                xyw[i * 3 + 1] = ring[i].y();
                xyw[i * 3 + 2] = 1.0;
            }
            bool done = false;
            if (n == 1) {
                double vv[3] = {xyw[0], xyw[1], xyw[2]};
                double o3[3];
                if (lapackbind::matvec(mm, vv, o3, 3, 3)) {
                    res[0] = o3[0];
                    res[1] = o3[1];
                    done = true;
                }
            } else if (n > 1) {
                done = lapackbind::matmul_transposed_rhs(xyw.data(), mm, res.data(), (int64_t)n, 3);
            }
            for (size_t i = 0; i < n; ++i) {
                if (done) {
                    pts[i] = {res[i * 3], res[i * 3 + 1]};
                } else {
                    double x = ring[i].x(), y = ring[i].y();
                    pts[i] = {inv(0, 0) * x + inv(0, 1) * y + inv(0, 2),
                              inv(1, 0) * x + inv(1, 1) * y + inv(1, 2)};
                }
            }
            return pts;
        };
        std::vector<XY> shell = convert_ring(poly.outer());
        std::vector<std::vector<XY>> holes;
        for (const auto& inner : poly.inners()) holes.push_back(convert_ring(inner));
        if (shell.size() >= 3) out.polys.push_back(geom::make_polygon(shell, holes));
    }
    return out;
}

// vertical scanline intersections: sorted (y0, y1) intervals at x
std::vector<std::pair<double, double>> scanline_intervals(const geom::Geometry& geometry, double x,
                                                          double miny, double maxy) {
    geom::Linestring line;
    line.push_back(geom::Pt(x, miny - 1));
    line.push_back(geom::Pt(x, maxy + 1));
    std::vector<std::pair<double, double>> intervals;
    for (const auto& poly : geometry.polys) {
        for (auto& piece : geom::intersection_lines(poly, line)) {
            double lo = 1e300, hi = -1e300;
            for (auto& p : piece) {
                lo = std::min(lo, p.second);
                hi = std::max(hi, p.second);
            }
            if (hi - lo > 1e-9) intervals.push_back({lo, hi});
        }
    }
    std::sort(intervals.begin(), intervals.end());
    return intervals;
}

std::vector<XY> exterior_coords(const geom::Geometry& g) {
    std::vector<XY> out;
    if (g.polys.empty()) return out;
    for (const auto& v : g.polys[0].outer()) out.push_back({v.x(), v.y()});
    return out;
}

geom::Geometry polygon_geom3(Cplx a, Cplx b, Cplx c) {
    geom::Geometry g;
    g.polys.push_back(geom::make_polygon({{a.real(), a.imag()}, {b.real(), b.imag()}, {c.real(), c.imag()}}));
    return g;
}

geom::Geometry polygon_geom_pts(const std::vector<Cplx>& pts) {
    std::vector<XY> xy;
    for (Cplx p : pts) xy.push_back({p.real(), p.imag()});
    geom::Geometry g;
    if (xy.size() >= 3) g.polys.push_back(geom::make_polygon(xy));
    return g;
}

geom::Geometry primitive_polygon(const std::string& name, const Mat3& matrix) {
    auto pts = transform_xy(primitive_points(name), matrix);
    geom::Geometry g;
    if (pts.size() >= 3) g.polys.push_back(geom::make_polygon(pts));
    return g;
}

geom::Geometry box_geom(double minx, double miny, double maxx, double maxy) {
    geom::Geometry g;
    g.polys.push_back(geom::box(minx, miny, maxx, maxy));
    return g;
}

RGBA rgba_at_parameter(const Gradient& gradient, double t) {
    const auto& stops = gradient.stops;
    if (stops.empty()) return {0, 0, 0, 0};
    t = std::min(stops.back().offset, std::max(stops.front().offset, t));
    if (t <= stops.front().offset) return stops.front().rgba;
    if (t >= stops.back().offset) return stops.back().rgba;
    for (size_t i = 0; i + 1 < stops.size(); ++i) {
        const Stop& left = stops[i];
        const Stop& right = stops[i + 1];
        if (left.offset <= t && t <= right.offset) {
            double f = (t - left.offset) / std::max(right.offset - left.offset, 1e-12);
            const auto& la = left.rgba;
            const auto& ra = right.rgba;
            return RGBA{std::get<0>(la) + f * (std::get<0>(ra) - std::get<0>(la)),
                        std::get<1>(la) + f * (std::get<1>(ra) - std::get<1>(la)),
                        std::get<2>(la) + f * (std::get<2>(ra) - std::get<2>(la)),
                        std::get<3>(la) + f * (std::get<3>(ra) - std::get<3>(la))};
        }
    }
    return stops.back().rgba;
}

double rgba_maxdiff(const RGBA& a, const RGBA& b) {
    double d = 0;
    d = std::max(d, std::abs(std::get<0>(a) - std::get<0>(b)));
    d = std::max(d, std::abs(std::get<1>(a) - std::get<1>(b)));
    d = std::max(d, std::abs(std::get<2>(a) - std::get<2>(b)));
    d = std::max(d, std::abs(std::get<3>(a) - std::get<3>(b)));
    return d;
}

struct EllipseFrame {
    Cplx center, x, y;
};

std::optional<EllipseFrame> ellipse_frame(const PaintedShape& shape) {
    std::vector<SegmentPtr> segments;
    try {
        segments = parse_path(shape.path_data);
    } catch (...) {
        return std::nullopt;
    }
    if (segments.empty()) return std::nullopt;
    std::vector<const ArcSeg*> arcs;
    for (auto& s : segments) {
        if (!s->is_arc()) return std::nullopt;
        arcs.push_back(static_cast<const ArcSeg*>(s.get()));
    }
    double total = 0;
    for (auto* a : arcs) total += a->delta;
    if (std::abs(std::abs(total) - 360) > 1e-5) return std::nullopt;
    const ArcSeg* first = arcs[0];
    for (auto* a : arcs) {
        if (std::abs(a->center - first->center) > 1e-5 || std::abs(a->radius - first->radius) > 1e-5 ||
            std::abs(a->rotation - first->rotation) > 1e-5)
            return std::nullopt;
    }
    double theta = first->rotation * 3.14159265358979323846 / 180;
    double rx = std::abs(first->radius.real()), ry = std::abs(first->radius.imag());
    EllipseFrame frame;
    frame.center = first->center;
    frame.x = rx * Cplx(std::cos(theta), std::sin(theta));
    frame.y = ry * Cplx(-std::sin(theta), std::cos(theta));
    return frame;
}

std::optional<std::vector<LayeredPiece>> radial_ellipse_pieces(const PaintedShape& shape) {
    auto frame = ellipse_frame(shape);
    if (!frame || shape.paint.gradient.kind != "radial") return std::nullopt;
    Cplx center = frame->center, x = frame->x, y = frame->y;
    RGBA backing = paint_at(shape, center + x);
    RGBA overlay = paint_at(shape, center);
    std::get<3>(backing) *= shape.opacity;
    std::get<3>(overlay) *= shape.opacity;
    Cplx origin = center - x - y;
    std::vector<LayeredPiece> pieces = {{"full-circle", origin, 2.0 * x, 2.0 * y, backing, "backing"}};
    if (rgba_maxdiff(overlay, backing) > 1e-5)
        pieces.push_back({"full-circle-radial-gradient", origin, x, y, overlay, "gradient-overlay"});
    return pieces;
}

std::optional<std::array<Cplx, 4>> parallelogram(const PaintedShape& shape) {
    std::vector<SegmentPtr> segments;
    try {
        segments = parse_path(shape.path_data);
    } catch (...) {
        return std::nullopt;
    }
    if (segments.size() != 4) return std::nullopt;
    for (auto& s : segments)
        if (!s->is_line()) return std::nullopt;
    std::array<Cplx, 4> corners = {segments[0]->start, segments[0]->end, segments[1]->end, segments[2]->end};
    if (std::abs(corners[0] + corners[2] - corners[1] - corners[3]) > 1e-4) return std::nullopt;
    return corners;
}

struct GradientEndpoints {
    Cplx p1_local, p2_local, p1_world, p2_world;
};

std::optional<GradientEndpoints> gradient_endpoints(const PaintedShape& shape, const Gradient& gradient) {
    if (gradient.kind != "linear") return std::nullopt;
    const auto& v = gradient.values;
    auto apply = [&](double x, double y) -> std::pair<double, double> {
        const Mat3& m = gradient.transform;
        return {m(0, 0) * x + m(0, 1) * y + m(0, 2), m(1, 0) * x + m(1, 1) * y + m(1, 2)};
    };
    auto q1 = apply(v.at("x1"), v.at("y1"));
    auto q2 = apply(v.at("x2"), v.at("y2"));
    Cplx p1, p2;
    if (gradient.units != "userSpaceOnUse") {
        auto bb = shape.local_bbox;
        double minx = bb[0], miny = bb[1], maxx = bb[2], maxy = bb[3];
        double w = maxx - minx, h = maxy - miny;
        p1 = Cplx(minx + q1.first * w, miny + q1.second * h);
        p2 = Cplx(minx + q2.first * w, miny + q2.second * h);
    } else {
        p1 = Cplx(q1.first, q1.second);
        p2 = Cplx(q2.first, q2.second);
    }
    return GradientEndpoints{p1, p2, world_point(shape, p1), world_point(shape, p2)};
}

struct SquareFrame {
    Cplx origin, x, y;
};

std::optional<SquareFrame> square_frame(const std::array<Cplx, 4>& corners, Cplx required_y) {
    Cplx center = (corners[0] + corners[1] + corners[2] + corners[3]) / 4.0;
    Cplx ex = corners[1] - corners[0];
    Cplx ey = corners[3] - corners[0];
    for (Cplx y : {ex, -ex, ey, -ey}) {
        if (std::abs(y) <= 1e-12 || std::abs(required_y) <= 1e-12) continue;
        double alignment = (std::conj(y) * required_y).imag() / (std::abs(y) * std::abs(required_y));
        double parallel = (std::conj(y) * required_y).real() / (std::abs(y) * std::abs(required_y));
        if (std::abs(alignment) > 1e-3 || parallel <= 0) continue;
        Cplx other = (std::abs(y - ex) < 1e-8 || std::abs(y + ex) < 1e-8) ? ey : ex;
        for (Cplx x : {other, -other}) {
            Cplx origin = center - (x + y) / 2.0;
            return SquareFrame{origin, x, y};
        }
    }
    return std::nullopt;
}

std::optional<std::vector<LayeredPiece>> linear_rectangle_pieces(const PaintedShape& shape) {
    if (shape.paint.gradient.kind != "linear") return std::nullopt;
    auto corners = parallelogram(shape);
    auto endpoints = gradient_endpoints(shape, shape.paint.gradient);
    if (!corners || !endpoints) return std::nullopt;
    Cplx required_y = endpoints->p1_world - endpoints->p2_world;
    auto frame = square_frame(*corners, required_y);
    if (!frame) return std::nullopt;
    Cplx origin = frame->origin, x = frame->x, y = frame->y;
    RGBA overlay = shape.paint.gradient.rgba({endpoints->p1_local.real(), endpoints->p1_local.imag()}, shape.local_bbox);
    RGBA backing = shape.paint.gradient.rgba({endpoints->p2_local.real(), endpoints->p2_local.imag()}, shape.local_bbox);
    std::get<3>(overlay) *= shape.opacity;
    std::get<3>(backing) *= shape.opacity;
    std::vector<LayeredPiece> pieces = {{"square", origin, x, y, backing, "backing"}};
    if (rgba_maxdiff(overlay, backing) > 1e-5)
        pieces.push_back({"square-linear-gradient", origin, x, y, overlay, "gradient-overlay"});
    return pieces;
}

std::vector<LayeredPiece> split_square_piece(const PaintedShape& shape, const LayeredPiece& piece, int max_depth) {
    Mat3 matrix = piece_matrix(piece);
    std::vector<std::vector<double>> center_u, center_v;
    for (double t : {0.0, 0.5, 1.0}) center_u.push_back(sample_colors(shape, local_world(matrix, t, 0.5)));
    for (double t : {0.0, 0.5, 1.0}) center_v.push_back(sample_colors(shape, local_world(matrix, 0.5, t)));
    double du = color_spread(center_u);
    double dv = color_spread(center_v);
    int nu = std::max(1, std::min(8, (int)std::ceil(du / 0.018)));
    int nv = std::max(1, std::min(8, (int)std::ceil(dv / 0.018)));
    int unit_cap = max_depth >= 7 ? 32 : 8;
    while (nu * nv > unit_cap && (nu > 1 || nv > 1)) {
        if (nu >= nv && nu > 1)
            --nu;
        else if (nv > 1)
            --nv;
        else
            break;
    }
    if (nu == 1 && nv == 1) return {piece};
    std::vector<LayeredPiece> result;
    double overlap = 0.003;
    for (int i = 0; i < nu; ++i)
        for (int j = 0; j < nv; ++j) {
            double u0 = std::max(0.0, (double)i / nu - (i ? overlap : 0.0));
            double u1 = std::min(1.0, (double)(i + 1) / nu + (i + 1 < nu ? overlap : 0.0));
            double v0 = std::max(0.0, (double)j / nv - (j ? overlap : 0.0));
            double v1 = std::min(1.0, (double)(j + 1) / nv + (j + 1 < nv ? overlap : 0.0));
            Cplx origin = piece.origin + piece.x * u0 + piece.y * v0;
            result.push_back({piece.name, origin, piece.x * (u1 - u0), piece.y * (v1 - v0), piece.rgba, piece.layer});
        }
    return result;
}

std::vector<std::array<Cplx, 3>> split_triangle_recursive(const PaintedShape& shape, Cplx a, Cplx b, Cplx c,
                                                          int depth, int max_depth) {
    Cplx centroid = (a + b + c) / 3.0;
    std::vector<std::vector<double>> colors;
    for (Cplx p : {a, b, c, centroid}) colors.push_back(sample_colors(shape, p));
    double spread = color_spread(colors);
    if (spread <= 0.015 || depth >= max_depth || std::max({std::abs(b - a), std::abs(c - b), std::abs(a - c)}) < 2.0)
        return {{a, b, c}};
    Cplx p0, p1, third;
    if (std::abs(b - a) >= std::abs(c - b) && std::abs(b - a) >= std::abs(a - c)) {
        p0 = a; p1 = b; third = c;
    } else if (std::abs(c - b) >= std::abs(a - c)) {
        p0 = b; p1 = c; third = a;
    } else {
        p0 = c; p1 = a; third = b;
    }
    Cplx mid = (p0 + p1) / 2.0;
    Cplx delta = (p1 - p0) * 0.008;
    auto first = split_triangle_recursive(shape, p0, mid + delta, third, depth + 1, max_depth);
    auto second = split_triangle_recursive(shape, mid - delta, p1, third, depth + 1, max_depth);
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

std::vector<LayeredPiece> split_slope_piece(const PaintedShape& shape, const LayeredPiece& piece, int max_depth) {
    Mat3 matrix = piece_matrix(piece);
    Cplx a = local_world(matrix, 0, 1);
    Cplx b = local_world(matrix, 1, 0);
    Cplx c = local_world(matrix, 1, 1);
    auto tris = split_triangle_recursive(shape, a, b, c, 0, max_depth);
    std::vector<LayeredPiece> out;
    for (auto& t : tris) {
        try {
            for (auto& p : slopes(t[0], t[1], t[2], false))
                out.push_back({p.name, p.origin, p.x, p.y, piece.rgba, piece.layer});
        } catch (...) {
        }
    }
    return out;
}

std::vector<LayeredPiece> adaptive_backing_piece(const PaintedShape& shape, const LayeredPiece& piece, int max_depth) {
    if (shape.paint_kind != "gradient") return {piece};
    try {
        if (piece.name == "square") return split_square_piece(shape, piece, max_depth);
        if (piece.name == "slope") return split_slope_piece(shape, piece, max_depth);
    } catch (...) {
        return {piece};
    }
    return {piece};
}

Mat3 bbox_matrix(const PaintedShape& shape) {
    auto bb = shape.local_bbox;
    double w = std::max(bb[2] - bb[0], 1e-12), h = std::max(bb[3] - bb[1], 1e-12);
    Mat3 m = Mat3::identity();
    m(0, 0) = w; m(0, 2) = bb[0];
    m(1, 1) = h; m(1, 2) = bb[1];
    return m;
}

std::optional<Mat3> linear_canonical_affine(const PaintedShape& shape) {
    const Gradient& gradient = shape.paint.gradient;
    const auto& v = gradient.values;
    double dx = v.at("x2") - v.at("x1"), dy = v.at("y2") - v.at("y1");
    if (std::hypot(dx, dy) <= 1e-12) return std::nullopt;
    Mat3 canonical = Mat3::identity();
    canonical(0, 0) = dx;  canonical(0, 1) = -dy; canonical(0, 2) = v.at("x1");
    canonical(1, 0) = dy;  canonical(1, 1) = dx;  canonical(1, 2) = v.at("y1");
    Mat3 bbox = gradient.units != "userSpaceOnUse" ? bbox_matrix(shape) : Mat3::identity();
    return shape.matrix * bbox * gradient.transform * canonical;
}

std::optional<Mat3> radial_affine(const PaintedShape& shape) {
    const Gradient& gradient = shape.paint.gradient;
    Mat3 bbox = gradient.units != "userSpaceOnUse" ? bbox_matrix(shape) : Mat3::identity();
    const auto& v = gradient.values;
    Mat3 canonical = Mat3::identity();
    canonical(0, 0) = v.at("r"); canonical(0, 2) = v.at("cx");
    canonical(1, 1) = v.at("r"); canonical(1, 2) = v.at("cy");
    return shape.matrix * bbox * gradient.transform * canonical;
}

std::vector<std::array<Cplx, 3>> split_quad_with_overlap(Cplx a, Cplx b, Cplx c, Cplx d, double fraction) {
    Cplx diagonal = c - a;
    double length = std::abs(diagonal);
    if (length <= 1e-12) return {{a, b, c}, {a, c, d}};
    Cplx normal = Cplx(-diagonal.imag(), diagonal.real()) / length;
    double offset = length * fraction;
    double side_b = (diagonal.real() * (b - a).imag() - diagonal.imag() * (b - a).real());
    double side_d = (diagonal.real() * (d - a).imag() - diagonal.imag() * (d - a).real());
    Cplx bb = side_b > 0 ? b - normal * offset : b + normal * offset;
    Cplx dd = side_d > 0 ? d - normal * offset : d + normal * offset;
    return {{a, bb, c}, {a, c, dd}};
}

std::optional<std::vector<LayeredPiece>> strip_backing_pieces(const PaintedShape& shape, const Mat3& canonical_affine,
                                                              int strip_count) {
    geom::Geometry canonical;
    try {
        canonical = transformed_geometry(shape.geometry, canonical_affine);
    } catch (...) {
        return std::nullopt;
    }
    if (canonical.is_empty()) return std::nullopt;
    auto bb = canonical.bounds();
    double minx = bb[0], miny = bb[1], maxx = bb[2], maxy = bb[3];
    double width = maxx - minx;
    if (width <= 1e-9 || maxy - miny <= 1e-9) return std::nullopt;
    std::vector<LayeredPiece> pieces;
    double step = width / strip_count;
    double overlap = step * 0.55;
    double eps = width * 1e-6;
    for (int index = 0; index < strip_count; ++index) {
        double base0 = minx + width * index / strip_count;
        double base1 = minx + width * (index + 1) / strip_count;
        double t0 = std::max(minx, base0 - (index ? overlap : 0.0));
        double t1 = std::min(maxx, base1 + (index + 1 < strip_count ? overlap : 0.0));
        double x0 = std::min(std::max(t0, minx + eps), maxx - eps);
        double x1 = std::min(std::max(t1, minx + eps), maxx - eps);
        auto left = scanline_intervals(canonical, x0, miny, maxy);
        auto right = scanline_intervals(canonical, x1, miny, maxy);
        double midx = std::min(std::max((base0 + base1) / 2, minx + eps), maxx - eps);
        auto mid_intervals = scanline_intervals(canonical, midx, miny, maxy);
        double probe_y = !mid_intervals.empty() ? (mid_intervals[0].first + mid_intervals[0].second) / 2
                                                : (miny + maxy) / 2;
        Cplx probe_world = affine_point(canonical_affine, Cplx((base0 + base1) / 2, probe_y));
        RGBA strip_rgba = effective_paint_at(shape, probe_world);
        std::get<3>(strip_rgba) *= shape.opacity;
        std::vector<std::array<Cplx, 3>> triangles;
        std::vector<std::array<Cplx, 3>> scanline_squares;  // (a, xv, yv)
        std::vector<std::array<Cplx, 3>> scanline_triangles;
        if (!left.empty() && !right.empty() && left.size() == right.size()) {
            for (size_t k = 0; k < left.size(); ++k) {
                double y00 = left[k].first, y01 = left[k].second;
                double y10 = right[k].first, y11 = right[k].second;
                double pad0 = std::max((y01 - y00) * 0.002, width * 1e-5);
                double pad1 = std::max((y11 - y10) * 0.002, width * 1e-5);
                Cplx a(t0, y00 + pad0), b(t1, y10 + pad1), c(t1, y11 - pad1), d(t0, y01 - pad0);
                Cplx xv = b - a, yv = d - a;
                double height = std::max(std::abs(yv), 1e-9);
                double closure_error = std::abs((a + xv + yv) - c) / height;
                geom::Geometry square_poly = polygon_geom_pts({a, a + xv, a + xv + yv, a + yv});
                double spill = geom::difference(square_poly, canonical).area();
                bool square_safe = closure_error < 0.5 && spill <= std::max(canonical.area() * 1e-8, 1e-9);
                if (square_safe) {
                    scanline_squares.push_back({a, xv, yv});
                } else {
                    scanline_squares.clear();
                    for (auto& tri : split_quad_with_overlap(a, b, c, d, 0.004)) scanline_triangles.push_back(tri);
                    break;
                }
            }
        }
        double tolerance_area = std::max(canonical.area() * 1e-8, 1e-9);
        bool scanline_safe = !scanline_triangles.empty();
        if (scanline_safe)
            for (auto& tri : scanline_triangles) {
                geom::Geometry tp = polygon_geom3(tri[0], tri[1], tri[2]);
                if (geom::difference(tp, canonical).area() > tolerance_area) {
                    scanline_safe = false;
                    break;
                }
            }
        if (!scanline_squares.empty()) {
            for (auto& sq : scanline_squares) {
                Cplx a = sq[0], xv = sq[1], yv = sq[2];
                Cplx origin = affine_point(canonical_affine, a);
                // linear part only
                double xq0 = canonical_affine(0, 0) * xv.real() + canonical_affine(0, 1) * xv.imag();
                double xq1 = canonical_affine(1, 0) * xv.real() + canonical_affine(1, 1) * xv.imag();
                double yq0 = canonical_affine(0, 0) * yv.real() + canonical_affine(0, 1) * yv.imag();
                double yq1 = canonical_affine(1, 0) * yv.real() + canonical_affine(1, 1) * yv.imag();
                pieces.push_back({"square", origin, Cplx(xq0, xq1), Cplx(yq0, yq1), strip_rgba, "backing"});
            }
        } else if (scanline_safe) {
            triangles = scanline_triangles;
        } else {
            // boundary strips: exact triangulation of the strip intersection
            geom::Geometry region = geom::intersection(canonical, box_geom(t0, miny - 1, t1, maxy + 1));
            for (auto& polygon : region.polys) {
                geom::Geometry pg;
                pg.polys.push_back(polygon);
                if (pg.area() <= 1e-9) continue;
                auto pb = pg.bounds();
                double span = std::max({pb[2] - pb[0], pb[3] - pb[1], 1e-9});
                geom::Geometry simplified = geom::simplify(pg, span * 3e-3);
                for (auto& tri : geom::triangulate(simplified)) {
                    // keep triangles whose centroid is inside the polygon
                    double cx = (tri[0].first + tri[1].first + tri[2].first) / 3;
                    double cy = (tri[0].second + tri[1].second + tri[2].second) / 3;
                    if (simplified.covers(cx, cy)) {
                        triangles.push_back({Cplx(tri[0].first, tri[0].second), Cplx(tri[1].first, tri[1].second),
                                             Cplx(tri[2].first, tri[2].second)});
                    }
                }
            }
        }

        for (auto& triangle : triangles) {
            geom::Geometry canonical_triangle = polygon_geom3(triangle[0], triangle[1], triangle[2]);
            if (geom::difference(canonical_triangle, canonical).area() > std::max(canonical.area() * 1e-8, 1e-9))
                continue;
            Cplx wa = affine_point(canonical_affine, triangle[0]);
            Cplx wb = affine_point(canonical_affine, triangle[1]);
            Cplx wc = affine_point(canonical_affine, triangle[2]);
            try {
                for (auto& emitted : slopes(wa, wb, wc, false))
                    pieces.push_back({emitted.name, emitted.origin, emitted.x, emitted.y, strip_rgba, "backing"});
            } catch (...) {
            }
        }
    }
    if (pieces.empty()) return std::nullopt;
    return pieces;
}

// extract use-piece world matrices from a recreate() output tree
std::vector<std::pair<std::string, Mat3>> use_piece_matrices(const ElementPtr& root) {
    std::vector<std::pair<std::string, Mat3>> out;
    std::function<void(const ElementPtr&, const Mat3&)> walk;
    walk = [&](const ElementPtr& node, const Mat3& matrix) {
        Mat3 world = matrix * parse_transform(node->get("transform", ""));
        if (node->tag == std::string(SVGNS) + "use") {
            std::string name = node->get(HREFNS, "#");
            if (!name.empty() && name[0] == '#') name = name.substr(1);
            out.push_back({name, world});
            return;
        }
        for (auto& child : node->children)
            if (child->tag != std::string(SVGNS) + "defs") walk(child, world);
    };
    for (auto& child : root->children) walk(child, Mat3::identity());
    // the python walk starts at root and iterates children; handle root-level use too
    if (root->tag == std::string(SVGNS) + "use") {
        std::string name = root->get(HREFNS, "#");
        if (!name.empty() && name[0] == '#') name = name.substr(1);
        out.push_back({name, parse_transform(root->get("transform", ""))});
    }
    return out;
}

ElementPtr make_silhouette_svg(const PaintedShape& shape, const std::vector<std::pair<std::string, std::string>>& frame) {
    auto temporary = std::make_shared<Element>();
    temporary->tag = std::string(SVGNS) + "svg";
    for (auto& kv : frame)
        if (kv.first == "width" || kv.first == "height" || kv.first == "viewBox") temporary->set(kv.first, kv.second);
    auto path = std::make_shared<Element>();
    path->tag = std::string(SVGNS) + "path";
    path->set("d", shape.path_data);
    path->set("fill", "#000000");
    path->set("fill-rule", shape.fill_rule.empty() ? "nonzero" : shape.fill_rule);
    temporary->append(path);
    return temporary;
}

std::vector<LayeredPiece> solid_silhouette_pieces(const PaintedShape& shape,
                                                  const std::vector<std::pair<std::string, std::string>>& frame,
                                                  double tolerance, int budget) {
    auto temporary = make_silhouette_svg(shape, frame);
    ElementPtr root;
    try {
        auto result = recreate(temporary, tolerance, false, budget, 512, "vector", nullptr, false);
        root = result.root;
    } catch (...) {
        return {};
    }
    std::vector<LayeredPiece> pieces;
    for (auto& um : use_piece_matrices(root)) {
        LayeredPiece base = matrix_piece(um.first, um.second, RGBA{0, 0, 0, 1}, "backing");
        for (auto& refined : adaptive_backing_piece(shape, base, 2)) {
            Mat3 rm = piece_matrix(refined);
            auto uv = refined.name == "slope" ? XY{2.0 / 3, 2.0 / 3} : XY{0.5, 0.5};
            Cplx probe = local_world(rm, uv.first, uv.second);
            RGBA rgba = effective_paint_at(shape, probe);
            std::get<3>(rgba) *= shape.opacity;
            pieces.push_back({refined.name, refined.origin, refined.x, refined.y, rgba, "backing"});
        }
    }
    return pieces;
}

// numpy_pairwise_mean: exact replication of np.mean reduction order for small
// arrays (n < 128): blocks of 8 unrolled accumulators, tree combination, then
// remainder elements added sequentially to the combined result, divided by n.
static double numpy_pairwise_mean(const std::vector<double>& vals) {
    size_t n = vals.size();
    if (n == 0) return 0.0;
    if (n < 8) {
        double res = 0.0;
        for (double v : vals) res += v;
        return res / (double)n;
    }
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = vals[j];
    size_t full = (n / 8) * 8;
    for (size_t i = 8; i < full; i += 8)
        for (int j = 0; j < 8; ++j) r[j] += vals[i + j];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (size_t i = full; i < n; ++i) res += vals[i];
    return res / (double)n;
}

RGBA mean_effective_piece_rgba(const PaintedShape& shape, const LayeredPiece& piece) {
    try {
        Mat3 matrix = piece_matrix(piece);
        geom::Geometry polygon = primitive_polygon(piece.name, matrix);
        auto bb = polygon.bounds();
        std::vector<XY> points;
        for (int ix = 1; ix <= 6; ++ix)
            for (int iy = 1; iy <= 6; ++iy) {
                double qx = bb[0] + (bb[2] - bb[0]) * ix / 7.0;
                double qy = bb[1] + (bb[3] - bb[1]) * iy / 7.0;
                if (polygon.covers(qx, qy) && shape.geometry.covers(qx, qy)) points.push_back({qx, qy});
            }
        if (!points.empty() && SCENE_TARGET_SHAPES) {
            auto result = evaluate_shapes(*SCENE_TARGET_SHAPES, points);
            if (const char* mp = std::getenv("GR_MEANCPP")) {
                auto hb = [](double v) {
                    unsigned char b8[8];
                    memcpy(b8, &v, 8);
                    char buf[24];
                    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                             b8[0], b8[1], b8[2], b8[3], b8[4], b8[5], b8[6], b8[7]);
                    return std::string(buf);
                };
                FILE* f3 = fopen(mp, "a");
                if (f3) {
                    for (size_t i = 0; i < points.size(); ++i)
                        fprintf(f3, "pt%zu xy=%s,%s rgb=%s,%s,%s al=%s\n", i,
                                hb(points[i].first).c_str(), hb(points[i].second).c_str(),
                                hb(result.first[i][0]).c_str(), hb(result.first[i][1]).c_str(),
                                hb(result.first[i][2]).c_str(), hb(result.second[i]).c_str());
                    fclose(f3);
                }
            }
            std::vector<double> rs, gs, bs;
            for (size_t i = 0; i < points.size(); ++i)
                if (result.second[i] > 0.25) {
                    rs.push_back(result.first[i][0]);
                    gs.push_back(result.first[i][1]);
                    bs.push_back(result.first[i][2]);
                }
            if (!rs.empty()) {
                // numpy np.mean(rgb[valid], axis=0): strided column reduction is
                // plain serial summation for these sizes - not the pairwise path.
                auto serial_mean = [](const std::vector<double>& v) {
                    double acc = 0.0;
                    for (double x : v) acc += x;
                    return acc / (double)v.size();
                };
                double mr = serial_mean(rs), mg = serial_mean(gs), mb = serial_mean(bs);
                if (std::getenv("GR_MEANCPP")) {
                    auto hb = [](double v) {
                        unsigned char b8[8];
                        memcpy(b8, &v, 8);
                        char buf[24];
                        snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                                 b8[0], b8[1], b8[2], b8[3], b8[4], b8[5], b8[6], b8[7]);
                        return std::string(buf);
                    };
                    FILE* f2 = fopen(std::getenv("GR_MEANCPP"), "a");
                    if (f2) {
                        fprintf(f2, "mean npts=%zu nvalid=%zu r=%s g=%s b=%s\n", points.size(), rs.size(),
                                hb(mr).c_str(), hb(mg).c_str(), hb(mb).c_str());
                        fclose(f2);
                    }
                }
                return {mr, mg, mb, 1.0};
            }
        }
        if (!points.empty()) {
            std::vector<double> rs, gs, bs;
            for (auto& p : points) {
                RGBA rgba = effective_paint_at(shape, Cplx(p.first, p.second));
                rs.push_back(std::get<0>(rgba));
                gs.push_back(std::get<1>(rgba));
                bs.push_back(std::get<2>(rgba));
            }
            auto serial_mean2 = [](const std::vector<double>& v) {
                double acc = 0.0;
                for (double x : v) acc += x;
                return acc / (double)v.size();
            };
            return {serial_mean2(rs), serial_mean2(gs), serial_mean2(bs), shape.opacity};
        }
    } catch (...) {
    }
    Mat3 matrix = piece_matrix(piece);
    auto uv = piece.name == "slope" ? XY{2.0 / 3, 2.0 / 3} : XY{0.5, 0.5};
    Cplx probe = local_world(matrix, uv.first, uv.second);
    RGBA rgba = effective_paint_at(shape, probe);
    std::get<3>(rgba) *= shape.opacity;
    return rgba;
}

std::vector<LayeredPiece> raw_backing_pieces(const PaintedShape& shape,
                                             const std::vector<std::pair<std::string, std::string>>& frame,
                                             double tolerance, int budget) {
    auto temporary = make_silhouette_svg(shape, frame);
    ElementPtr root;
    bool ok = false;
    for (double candidate : {tolerance, tolerance * 2, tolerance * 5, 0.4}) {
        try {
            auto result = recreate(temporary, candidate, false, budget, 512, "vector", nullptr, false);
            root = result.root;
            ok = true;
            break;
        } catch (...) {
        }
    }
    if (!ok) return {};
    if (const char* rp = std::getenv("GR_RAWCPP")) {
        auto hb = [](double v) {
            unsigned char b8[8];
            memcpy(b8, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b8[0], b8[1], b8[2], b8[3], b8[4], b8[5], b8[6], b8[7]);
            return std::string(buf);
        };
        FILE* f4 = fopen(rp, "a");
        if (f4) {
            fprintf(f4, "rawin z=%d d=%s rule=%s%s", shape.z_index, shape.path_data.c_str(),
                    (shape.fill_rule.empty() ? "nonzero" : shape.fill_rule).c_str(), "\n");
            fclose(f4);
        }
    }
    std::vector<LayeredPiece> pieces;
    for (auto& um : use_piece_matrices(root)) {
        LayeredPiece base = matrix_piece(um.first, um.second, RGBA{0, 0, 0, 1}, "backing");
        if (const char* rp = std::getenv("GR_RAWCPP")) {
            auto hb = [](double v) {
                unsigned char b8[8];
                memcpy(b8, &v, 8);
                char buf[24];
                snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                         b8[0], b8[1], b8[2], b8[3], b8[4], b8[5], b8[6], b8[7]);
                return std::string(buf);
            };
            FILE* f5 = fopen(rp, "a");
            if (f5) {
                fprintf(f5, "use %s m=%s,%s,%s,%s,%s,%s%s", um.first.c_str(),
                        hb(um.second(0, 0)).c_str(), hb(um.second(0, 1)).c_str(), hb(um.second(0, 2)).c_str(),
                        hb(um.second(1, 0)).c_str(), hb(um.second(1, 1)).c_str(), hb(um.second(1, 2)).c_str(),
                        "\n");
                fclose(f5);
            }
        }
        pieces.push_back({um.first, base.origin, base.x, base.y, mean_effective_piece_rgba(shape, base), "backing"});
    }
    return pieces;
}

std::vector<LayeredPiece> extract_backing_pieces(const PaintedShape& shape,
                                                 const std::vector<std::pair<std::string, std::string>>& frame,
                                                 double tolerance, int budget) {
    auto temporary = make_silhouette_svg(shape, frame);
    auto result = recreate(temporary, tolerance, false, budget, 512, "vector", nullptr, false);
    ElementPtr root = result.root;
    std::vector<LayeredPiece> pieces;
    for (auto& um : use_piece_matrices(root)) {
        LayeredPiece base = matrix_piece(um.first, um.second, RGBA{0, 0, 0, 1}, "backing");
        for (auto& refined : adaptive_backing_piece(shape, base, 7)) {
            Mat3 rm = piece_matrix(refined);
            auto uv = refined.name == "slope" ? XY{2.0 / 3, 2.0 / 3} : XY{0.5, 0.5};
            Cplx probe = local_world(rm, uv.first, uv.second);
            RGBA rgba = effective_paint_at(shape, probe);
            std::get<3>(rgba) *= shape.opacity;
            if (const char* bp = std::getenv("GR_BACKCPP")) {
                auto hb = [](double v) {
                    unsigned char b8[8];
                    memcpy(b8, &v, 8);
                    char buf[24];
                    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                             b8[0], b8[1], b8[2], b8[3], b8[4], b8[5], b8[6], b8[7]);
                    return std::string(buf);
                };
                FILE* f2 = fopen(bp, "a");
                if (f2) {
                    fprintf(f2, "back %s probe=%s,%s rgba=%s,%s,%s,%s\n", refined.name.c_str(),
                            hb(probe.real()).c_str(), hb(probe.imag()).c_str(),
                            hb(std::get<0>(rgba)).c_str(), hb(std::get<1>(rgba)).c_str(),
                            hb(std::get<2>(rgba)).c_str(), hb(std::get<3>(rgba)).c_str());
                    fclose(f2);
                }
            }
            pieces.push_back({refined.name, refined.origin, refined.x, refined.y, rgba, "backing"});
        }
    }
    return pieces;
}

std::optional<std::pair<Mat3, geom::Geometry>> projected_geometry(const PaintedShape& shape, XY origin, XY direction) {
    double norm = std::hypot(direction.first, direction.second);
    if (norm <= 1e-12) return std::nullopt;
    double dx = direction.first / norm, dy = direction.second / norm;
    Mat3 matrix = Mat3::identity();
    matrix(0, 0) = dx;  matrix(0, 1) = -dy; matrix(0, 2) = origin.first;
    matrix(1, 0) = dy;  matrix(1, 1) = dx;  matrix(1, 2) = origin.second;
    try {
        return std::make_pair(matrix, transformed_geometry(shape.geometry, matrix));
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<std::vector<LayeredPiece>> gradient_aligned_backing(
    const PaintedShape& shape, const std::vector<std::pair<std::string, std::string>>& frame, double strip_scale) {
    if (shape.paint_kind != "gradient") return std::nullopt;
    try {
        std::optional<Mat3> affine;
        if (shape.paint.gradient.kind == "linear") {
            affine = linear_canonical_affine(shape);
        } else if (shape.paint.gradient.kind == "radial") {
            auto radial = radial_affine(shape);
            if (radial) {
                XY center = {(*radial)(0, 2), (*radial)(1, 2)};
                auto c = shape.geometry.centroid();
                XY centroid = {c.first, c.second};
                auto projected = projected_geometry(shape, centroid,
                                                    {centroid.first - center.first, centroid.second - center.second});
                if (projected) affine = projected->first;
            }
        }
        if (affine) {
            int base_count = shape.geometry.area() >= 85000 ? 72 : 52;
            int strip_count = std::max(8, (int)std::rint(base_count * strip_scale));
            return strip_backing_pieces(shape, *affine, strip_count);
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<LayeredPiece> canonical_rectangle_piece(const PaintedShape& shape, const Mat3& affine, double t0,
                                                      double t1, double s0, double s1, const RGBA& rgba,
                                                      const std::string& layer) {
    double tmin = std::min(t0, t1), tmax = std::max(t0, t1);
    double width = s1 - s0;
    if (width <= 1e-12 || tmax - tmin <= 1e-12) return std::nullopt;
    double ct0 = affine(0, 0), ct1 = affine(1, 0);  // column t
    double cs0 = affine(0, 1), cs1 = affine(1, 1);  // column s
    Cplx x(cs0 * width, cs1 * width);
    double yv = -(t1 - t0);
    Cplx y(ct0 * yv, ct1 * yv);
    Cplx base = affine_point(affine, Cplx(t1, s0));
    return LayeredPiece{"square-linear-gradient", base, x, y, rgba, layer};
}

// scanline largest-inscribed-rectangle search shared by linear overlay and safe_strip
struct StripBest {
    double score, t0, t1, s0, s1;
};

std::optional<StripBest> safe_strip_search(const geom::Geometry& canonical, double minx, double maxx) {
    double miny = canonical.bounds()[1], maxy = canonical.bounds()[3];
    std::optional<StripBest> best;
    for (double inset : {0.0, 0.015, 0.03, 0.05, 0.08, 0.12}) {
        double t0 = minx + (maxx - minx) * inset;
        double t1 = maxx - (maxx - minx) * inset;
        std::vector<double> lows, highs;
        bool broken = false;
        for (int i = 0; i < 33; ++i) {
            double t = t0 + (t1 - t0) * i / 32.0;
            auto intervals = scanline_intervals(canonical, t, miny - 9, maxy + 9);
            if (intervals.empty()) {
                broken = true;
                break;
            }
            // longest interval
            double bestlen = -1, blo = 0, bhi = 0;
            for (auto& iv : intervals) {
                double len = iv.second - iv.first;
                if (len > bestlen) {
                    bestlen = len;
                    blo = iv.first;
                    bhi = iv.second;
                }
            }
            lows.push_back(blo);
            highs.push_back(bhi);
        }
        if (broken || lows.empty()) continue;
        double s0 = *std::max_element(lows.begin(), lows.end());
        double s1 = *std::min_element(highs.begin(), highs.end());
        if (s1 <= s0) continue;
        double eps_t = (t1 - t0) * 1e-4;
        double eps_s = std::max((s1 - s0) * 0.05, 1e-6);
        double tt0 = t0 + eps_t, tt1 = t1 - eps_t;
        double ss0 = s0 + eps_s, ss1 = s1 - eps_s;
        if (tt1 <= tt0 || ss1 <= ss0) continue;
        geom::Geometry rect = box_geom(tt0, ss0, tt1, ss1);
        if (!canonical.covers(rect)) continue;
        double score = (tt1 - tt0) * (ss1 - ss0);
        if (!best || score > best->score) best = StripBest{score, tt0, tt1, ss0, ss1};
    }
    return best;
}

std::vector<LayeredPiece> linear_overlay_pieces(const PaintedShape& shape) {
    auto affine = linear_canonical_affine(shape);
    if (!affine) return {};
    if (ovl_trace_on()) {
        std::string line = "LIN affine";
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) line += " " + hx((*affine)(r, c));
        ovl_line(line);
    }
    geom::Geometry canonical;
    try {
        canonical = transformed_geometry(shape.geometry, *affine);
    } catch (...) {
        return {};
    }
    if (canonical.is_empty()) return {};
    auto bb = canonical.bounds();
    if (ovl_trace_on()) {
        ovl_line("LIN bounds " + hx(bb[0]) + " " + hx(bb[1]) + " " + hx(bb[2]) + " " + hx(bb[3]));
    }
    if (bb[2] - bb[0] <= 1e-9) return {};
    auto best = safe_strip_search(canonical, bb[0], bb[2]);
    if (!best) {
        ovl_line("LIN strip NONE");
        return {};
    }
    if (ovl_trace_on()) {
        ovl_line("LIN strip " + hx(best->t0) + " " + hx(best->t1) + " " + hx(best->s0) + " " + hx(best->s1));
    }
    RGBA overlay = rgba_at_parameter(shape.paint.gradient, best->t0);
    std::get<3>(overlay) *= shape.opacity;
    if (ovl_trace_on()) {
        ovl_line("LIN prergba " + hx(std::get<0>(overlay)) + " " + hx(std::get<1>(overlay)) + " " +
                 hx(std::get<2>(overlay)) + " " + hx(std::get<3>(overlay)));
    }
    auto piece = canonical_rectangle_piece(shape, *affine, best->t0, best->t1, best->s0, best->s1, overlay,
                                           "gradient-overlay");
    return piece ? std::vector<LayeredPiece>{*piece} : std::vector<LayeredPiece>{};
}

std::vector<LayeredPiece> radial_overlay_pieces(const PaintedShape& shape) {
    const Gradient& gradient = shape.paint.gradient;
    auto affine = radial_affine(shape);
    if (!affine) return {};
    geom::Geometry canonical;
    try {
        canonical = transformed_geometry(shape.geometry, *affine);
    } catch (...) {
        return {};
    }
    auto coords = exterior_coords(canonical);
    std::vector<double> radii, angles;
    for (auto& p : coords) {
        radii.push_back(std::hypot(p.first, p.second));
        angles.push_back(std::atan2(p.second, p.first) * 180 / 3.14159265358979323846);
    }
    if (radii.size() < 3) return {};
    double rmax = *std::max_element(radii.begin(), radii.end());
    if (rmax <= 1e-9) return {};
    for (double& a : angles) {
        a = std::fmod(a, 360.0);
        if (a < 0) a += 360.0;
    }
    std::sort(angles.begin(), angles.end());
    // largest angular gap
    size_t largest = 0;
    double largest_gap = 0;
    for (size_t i = 0; i < angles.size(); ++i) {
        double next = (i + 1 < angles.size()) ? angles[i + 1] : angles[0] + 360.0;
        double gap = next - angles[i];
        if (gap > largest_gap) {
            largest_gap = gap;
            largest = i;
        }
    }
    double start = angles[(largest + 1) % angles.size()];
    double span = 360.0 - largest_gap;
    if (span <= 0 || span > 180) return {};
    std::string name;
    double coverage;
    if (span <= 27.5) {
        name = "arctan-half-sector-radial-gradient";
        coverage = std::atan(0.5) * 180 / 3.14159265358979323846;
    } else if (span <= 46) {
        name = "eighth-circle-radial-gradient";
        coverage = 45.0;
    } else {
        name = "quarter-circle-radial-gradient";
        coverage = 90.0;
    }
    int count = std::max(1, (int)std::ceil(span / coverage - 1e-9));
    std::vector<LayeredPiece> pieces;
    RGBA overlay = rgba_at_parameter(gradient, 0.0);
    std::get<3>(overlay) *= shape.opacity;
    for (int index = 0; index < count; ++index) {
        double wedge_start = start + index * coverage;
        double wedge_end = wedge_start + std::min(coverage, std::max(0.0, span - index * coverage));
        double rotation = (wedge_end + 90) * 3.14159265358979323846 / 180;
        double c = std::cos(rotation), s = std::sin(rotation);
        Mat3 rot = Mat3::identity();
        rot(0, 0) = c;  rot(0, 1) = -s;
        rot(1, 0) = s;  rot(1, 1) = c;
        Mat3 scale = Mat3::identity();
        scale(0, 0) = rmax;
        scale(1, 1) = rmax;
        Mat3 world = (*affine) * scale * rot;
        double cx = world(0, 2), cy = world(1, 2);
        double xc0 = world(0, 0), xc1 = world(1, 0);
        double yc0 = world(0, 1), yc1 = world(1, 1);
        Cplx origin(cx - xc0 - yc0, cy - xc1 - yc1);
        pieces.push_back({name, origin, Cplx(xc0, xc1), Cplx(yc0, yc1), overlay, "gradient-overlay"});
    }
    return pieces;
}

std::vector<LayeredPiece> full_radial_overlay_piece(const PaintedShape& shape) {
    if (shape.paint.gradient.kind != "radial") return {};
    auto affine = radial_affine(shape);
    if (!affine) return {};
    geom::Geometry canonical;
    try {
        canonical = transformed_geometry(shape.geometry, *affine);
    } catch (...) {
        return {};
    }
    if (canonical.is_empty() || !canonical.covers(0, 0)) return {};
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 32; ++i) {
        double mid = (lo + hi) / 2;
        geom::Geometry disk_geom;
        disk_geom.polys.push_back(geom::disk(0, 0, mid, 72));
        if (canonical.covers(disk_geom))
            lo = mid;
        else
            hi = mid;
    }
    double radius = lo * 0.995;
    if (radius < 0.08) return {};
    RGBA overlay = rgba_at_parameter(shape.paint.gradient, 0.0);
    std::get<3>(overlay) *= shape.opacity;
    Mat3 scale = Mat3::identity();
    scale(0, 0) = radius;
    scale(1, 1) = radius;
    Mat3 world = (*affine) * scale;
    double cx = world(0, 2), cy = world(1, 2);
    double xc0 = world(0, 0), xc1 = world(1, 0);
    double yc0 = world(0, 1), yc1 = world(1, 1);
    Cplx origin(cx - xc0 - yc0, cy - xc1 - yc1);
    return {{"full-circle-radial-gradient", origin, Cplx(xc0, xc1), Cplx(yc0, yc1), overlay, "gradient-overlay"}};
}

std::vector<LayeredPiece> pseudo_linear_radial_overlay(const PaintedShape& shape) {
    auto affine = radial_affine(shape);
    if (!affine) return {};
    XY center = {(*affine)(0, 2), (*affine)(1, 2)};
    auto c = shape.geometry.centroid();
    XY centroid = {c.first, c.second};
    auto projected = projected_geometry(shape, centroid,
                                        {centroid.first - center.first, centroid.second - center.second});
    if (!projected) return {};
    Mat3 matrix = projected->first;
    geom::Geometry canonical = projected->second;
    auto bb = canonical.bounds();
    auto best = safe_strip_search(canonical, bb[0], bb[2]);
    if (!best) return {};
    double d0 = matrix(0, 0), d1 = matrix(1, 0);
    double p0 = matrix(0, 1), p1 = matrix(1, 1);
    double o0 = matrix(0, 2), o1 = matrix(1, 2);
    double width = best->s1 - best->s0;
    Cplx x(p0 * width, p1 * width);
    double yv = -(best->t1 - best->t0);
    Cplx y(d0 * yv, d1 * yv);
    Cplx base(o0 + d0 * best->t1 + p0 * best->s0, o1 + d1 * best->t1 + p1 * best->s0);
    Cplx probe(o0 + d0 * best->t0 + p0 * (best->s0 + best->s1) / 2, o1 + d1 * best->t0 + p1 * (best->s0 + best->s1) / 2);
    RGBA rgba = effective_paint_at(shape, probe);
    std::get<3>(rgba) *= shape.opacity;
    return {{"square-linear-gradient", base, x, y, rgba, "gradient-overlay"}};
}

std::pair<std::vector<std::array<double, 3>>, std::vector<double>> evaluate_solid_pieces(
    const std::vector<LayeredPiece>& pieces, const std::vector<XY>& xy) {
    size_t n = xy.size();
    std::vector<std::array<double, 3>> rgb(n, {0, 0, 0});
    std::vector<double> alpha(n, 0.0);
    for (auto& piece : pieces) {
        auto inside = primitive_mask(piece.name, piece_matrix(piece), xy);
        bool any = false;
        for (char c : inside)
            if (c) any = true;
        if (!any) continue;
        double base_a = std::get<3>(piece.rgba);
        for (size_t i = 0; i < n; ++i) {
            double a = (inside[i] ? 1.0 : 0.0) * base_a;
            rgb[i][0] = std::get<0>(piece.rgba) * a + rgb[i][0] * (1 - a);
            rgb[i][1] = std::get<1>(piece.rgba) * a + rgb[i][1] * (1 - a);
            rgb[i][2] = std::get<2>(piece.rgba) * a + rgb[i][2] * (1 - a);
            alpha[i] = a + alpha[i] * (1 - a);
        }
    }
    return {rgb, alpha};
}

std::vector<double> overlay_alpha(const LayeredPiece& piece, const std::vector<XY>& xy, double opacity_scale) {
    std::vector<double> out(xy.size(), 0.0);
    Mat3 inv;
    try {
        inv = piece_matrix(piece).inverse();
    } catch (...) {
        return out;
    }
    // python: np.c_[xy, ones] @ inv(matrix).T - batched numpy matmul replication.
    std::vector<XY> local = transform_xy(xy, inv);
    for (size_t i = 0; i < xy.size(); ++i) {
        out[i] = primitive_alpha(piece.name, local[i]) * std::get<3>(piece.rgba) * opacity_scale;
    }
    return out;
}

std::pair<std::vector<std::array<double, 3>>, std::vector<double>> composite_overlay_colors(
    const std::vector<std::array<double, 3>>& base_rgb, const std::vector<double>& base_alpha,
    const std::vector<LayeredPiece>& overlays, const std::vector<XY>& xy,
    const std::vector<std::array<double, 3>>& colors, const std::vector<double>& opacities) {
    auto rgb = base_rgb;
    auto alpha = base_alpha;
    for (size_t k = 0; k < overlays.size(); ++k) {
        auto a = overlay_alpha(overlays[k], xy, opacities[k]);
        for (size_t i = 0; i < xy.size(); ++i) {
            for (int ch = 0; ch < 3; ++ch) rgb[i][ch] = colors[k][ch] * a[i] + rgb[i][ch] * (1 - a[i]);
            alpha[i] = a[i] + alpha[i] * (1 - a[i]);
        }
    }
    return {rgb, alpha};
}

std::vector<XY> shape_samples(const PaintedShape& shape, int count) {
    auto bb = shape.geometry.bounds();
    double minx = bb[0], miny = bb[1], maxx = bb[2], maxy = bb[3];
    int nx = (int)std::sqrt(count * (maxx - minx) / std::max(maxy - miny, 1e-9)) + 1;
    int ny = std::max(8, (int)(count / std::max(nx, 1)) + 1);
    // numpy linspace semantics: precomputed step, then start+step*k (bit-exact replication).
    double xstep = (maxx - minx) / (2.0 * nx);
    double ystep = (maxy - miny) / (2.0 * ny);
    std::vector<XY> grid;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            double x = minx + xstep * (2.0 * i + 1);
            double y = miny + ystep * (2.0 * j + 1);
            grid.push_back({x, y});
        }
    if (ovl_trace_on()) {
        ovl_line("SS bounds " + hx(minx) + " " + hx(miny) + " " + hx(maxx) + " " + hx(maxy) +
                 " nx " + std::to_string(nx) + " ny " + std::to_string(ny));
        std::string l = "SS xs0";
        for (int i = 0; i < nx && i < 4; ++i) l += " " + hx(minx + xstep * (2.0 * i + 1));
        ovl_line(l);
    }
    auto inside = geom::contains_xy(shape.geometry, grid);
    std::vector<XY> out;
    for (size_t i = 0; i < grid.size(); ++i)
        if (inside[i]) out.push_back(grid[i]);
    return out;
}

std::vector<LayeredPiece> optimize_gradient_overlays(const PaintedShape& shape, const std::vector<LayeredPiece>& backing,
                                                     const std::vector<LayeredPiece>& overlays) {
    if (overlays.empty()) return overlays;
    auto xy = shape_samples(shape, 900);
    if (xy.size() < 20) return overlays;
    if (ovl_trace_on()) {
        ovl_line("OPT xyn " + std::to_string(xy.size()));
        for (size_t i = 0; i < xy.size(); ++i)
            ovl_line("OPT xy " + std::to_string(i) + " " + hx(xy[i].first) + " " + hx(xy[i].second));
    }
    auto target = evaluate_shapes({shape}, xy);
    auto base = evaluate_solid_pieces(backing, xy);
    if (ovl_trace_on()) {
        for (size_t i = 0; i < xy.size(); ++i)
            ovl_line("OPT tgt " + std::to_string(i) + " " + hx(target.first[i][0]) + " " + hx(target.first[i][1]) + " " +
                     hx(target.first[i][2]) + " " + hx(target.second[i]));
        for (size_t i = 0; i < xy.size(); ++i)
            ovl_line("OPT base " + std::to_string(i) + " " + hx(base.first[i][0]) + " " + hx(base.first[i][1]) + " " +
                     hx(base.first[i][2]) + " " + hx(base.second[i]));
    }
    LayeredPiece templ = overlays[0];
    std::vector<LayeredPiece> optimized;
    if (overlays.size() == 1) {
        optimized.push_back(overlays[0]);
        RGBA end_color = rgba_at_parameter(shape.paint.gradient, 1.0);
        std::get<3>(end_color) = 0.15;
        optimized.push_back({templ.name, templ.origin, templ.x, templ.y, end_color, templ.layer});
    } else {
        optimized = {overlays[0], overlays[1]};
    }
    size_t count = optimized.size();
    std::vector<double> x0;
    for (auto& piece : optimized) {
        x0.push_back(std::get<0>(piece.rgba));
        x0.push_back(std::get<1>(piece.rgba));
        x0.push_back(std::get<2>(piece.rgba));
    }
    for (auto& piece : optimized) x0.push_back(std::get<3>(piece.rgba));
    if (ovl_trace_on()) {
        ovl_line("OPT nbacking " + std::to_string(backing.size()));
        for (size_t bi = 0; bi < backing.size(); ++bi) {
            ovl_line("OPT bk " + std::to_string(bi) + " " + backing[bi].name + " " +
                     hx(std::get<0>(backing[bi].rgba)) + " " + hx(std::get<1>(backing[bi].rgba)) + " " +
                     hx(std::get<2>(backing[bi].rgba)) + " " + hx(std::get<3>(backing[bi].rgba)));
        }
        ovl_line("OPT novl " + std::to_string(optimized.size()));
        std::string line = "OPT x0";
        for (double v : x0) line += " " + hx(v);
        ovl_line(line);
    }

    auto unpack = [&](const std::vector<double>& x, std::vector<std::array<double, 3>>& colors,
                      std::vector<double>& opacities) {
        colors.clear();
        opacities.clear();
        for (size_t i = 0; i < count; ++i) colors.push_back({x[3 * i], x[3 * i + 1], x[3 * i + 2]});
        for (size_t i = 0; i < count; ++i) opacities.push_back(x[3 * count + i]);
    };

    auto residual = [&](const std::vector<double>& x) -> std::vector<double> {
        std::vector<std::array<double, 3>> colors;
        std::vector<double> opacities;
        unpack(x, colors, opacities);
        auto comp = composite_overlay_colors(base.first, base.second, optimized, xy, colors, opacities);
        std::vector<double> out;
        out.reserve(xy.size() * 3);
        for (size_t i = 0; i < xy.size(); ++i)
            for (int ch = 0; ch < 3; ++ch)
                out.push_back((comp.first[i][ch] - target.first[i][ch]) * target.second[i]);
        return out;
    };

    std::vector<std::array<double, 3>> colors;
    std::vector<double> opacities;
    try {
        auto result = trf::least_squares_trf(residual, x0, 180);
        unpack(result.x, colors, opacities);
    } catch (...) {
        unpack(x0, colors, opacities);
    }
    if (ovl_trace_on()) {
        std::string cline = "OPT postcolors";
        for (auto& c : colors)
            for (double v : c) cline += " " + hx(v);
        ovl_line(cline);
        std::string oline = "OPT postopac";
        for (double v : opacities) oline += " " + hx(v);
        ovl_line(oline);
    }
    std::vector<LayeredPiece> final;
    for (size_t i = 0; i < count; ++i) {
        if (opacities[i] < 0.008) continue;
        RGBA rgba{std::min(1.0, std::max(0.0, colors[i][0])), std::min(1.0, std::max(0.0, colors[i][1])),
                  std::min(1.0, std::max(0.0, colors[i][2])), std::min(1.0, std::max(0.0, opacities[i]))};
        final.push_back({optimized[i].name, optimized[i].origin, optimized[i].x, optimized[i].y, rgba,
                         optimized[i].layer});
        if (ovl_trace_on()) {
            ovl_line("OPT final " + hx(std::get<0>(rgba)) + " " + hx(std::get<1>(rgba)) + " " +
                     hx(std::get<2>(rgba)) + " " + hx(std::get<3>(rgba)));
        }
    }
    return final.empty() ? overlays : final;
}

std::vector<LayeredPiece> apex_sector_overlay(const PaintedShape& shape, const geom::Geometry* union_geom) {
    try {
        auto affine = radial_affine(shape);
        if (!affine) return {};
        XY center = {(*affine)(0, 2), (*affine)(1, 2)};
        auto ct = shape.geometry.centroid();
        double dx = ct.first - center.first, dy = ct.second - center.second;
        double norm = std::hypot(dx, dy);
        if (norm <= 1e-9) return {};
        dx /= norm;
        dy /= norm;
        auto coords = exterior_coords(shape.geometry);
        // apex: extreme point along direction
        double best_proj = -1e300;
        XY apex_xy{0, 0};
        for (auto& p : coords) {
            double proj = p.first * dx + p.second * dy;
            if (proj > best_proj) {
                best_proj = proj;
                apex_xy = p;
            }
        }
        Cplx apex(apex_xy.first, apex_xy.second);
        auto bb = shape.geometry.bounds();
        double diagonal = std::max(bb[2] - bb[0], bb[3] - bb[1]);
        geom::Geometry hull = geom::simplify(geom::convex_hull(shape.geometry), std::max(1.0, diagonal * 0.04));
        std::vector<Cplx> vertices;
        for (auto& p : exterior_coords(hull)) vertices.push_back({p.first, p.second});
        if (!vertices.empty() && vertices.size() > 1 &&
            std::abs(vertices.front() - vertices.back()) < 1e-12)
            vertices.pop_back();
        if (vertices.size() < 3) return {};
        std::vector<double> distances;
        double dmax = 0;
        for (auto& v : vertices) {
            distances.push_back(std::abs(v - apex));
            dmax = std::max(dmax, distances.back());
        }
        if (dmax <= 1e-9) return {};
        std::vector<Cplx> far;
        for (size_t i = 0; i < vertices.size(); ++i)
            if (distances[i] > dmax * 0.35 && std::abs(vertices[i] - apex) > diagonal * 0.05) far.push_back(vertices[i]);
        if (far.size() < 2) {
            // three farthest vertices
            std::vector<size_t> order(vertices.size());
            for (size_t i = 0; i < vertices.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return distances[x] > distances[y]; });
            far.clear();
            for (size_t i = 0; i < std::min<size_t>(3, order.size()); ++i) far.push_back(vertices[order[i]]);
        }
        // sort by angle about apex
        std::sort(far.begin(), far.end(), [&](Cplx p, Cplx q) {
            return std::atan2((p - apex).imag(), (p - apex).real()) < std::atan2((q - apex).imag(), (q - apex).real());
        });
        Cplx first = far.front(), last = far.back();
        double a0 = std::atan2((first - apex).imag(), (first - apex).real());
        double a1 = std::atan2((last - apex).imag(), (last - apex).real());
        if (std::abs(first - last) <= 1e-9 || std::abs(a1 - a0) * 180 / 3.14159265358979323846 > 170) return {};
        RGBA rgba = paint_at(shape, apex);
        std::get<3>(rgba) *= shape.opacity;
        for (double scale : {1.0, 0.98, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6}) {
            Cplx e1 = apex + (first - apex) * scale;
            Cplx e2 = apex + (last - apex) * scale;
            Cplx x = apex - e2;
            Cplx y = apex - e1;
            Cplx origin = apex - x - y;
            LayeredPiece piece{"quarter-circle-radial-gradient", origin, x, y, rgba, "gradient-overlay"};
            geom::Geometry polygon = primitive_polygon(piece.name, piece_matrix(piece));
            const geom::Geometry& container = union_geom ? *union_geom : shape.geometry;
            geom::Geometry buffered = geom::buffer(container, 1e-7);
            if (buffered.covers(polygon)) return {piece};
        }
        return {};
    } catch (...) {
        return {};
    }
}

double minimum_paint_alpha(const PaintedShape& shape) {
    if (shape.paint_kind == "gradient" && !shape.paint.gradient.stops.empty()) {
        double mn = 1e300;
        for (auto& s : shape.paint.gradient.stops) mn = std::min(mn, std::get<3>(s.rgba));
        return mn * shape.opacity;
    }
    return std::get<3>(shape.paint.rgba) * shape.opacity;
}

std::vector<PaintedShape> visible_gradient_shapes(const std::vector<PaintedShape>& shapes) {
    std::vector<PaintedShape> ordered = shapes;
    std::sort(ordered.begin(), ordered.end(), [](const PaintedShape& a, const PaintedShape& b) {
        return a.z_index < b.z_index;
    });
    geom::Geometry covered;
    bool have_covered = false;
    std::vector<PaintedShape> visible;
    for (auto it = ordered.rbegin(); it != ordered.rend(); ++it) {
        const PaintedShape& shape = *it;
        geom::Geometry geometry = have_covered ? geom::difference(shape.geometry, covered) : shape.geometry;
        if (!geometry.is_empty() && geometry.area() > std::max(shape.geometry.area() * 1e-7, 1e-6)) {
            PaintedShape cloned = shape;
            cloned.geometry = geometry;
            visible.push_back(cloned);
        }
        if (minimum_paint_alpha(shape) >= 0.999) {
            covered = have_covered ? geom::union_geom(covered, shape.geometry) : shape.geometry;
            have_covered = true;
        }
    }
    std::reverse(visible.begin(), visible.end());
    return visible;
}

}  // namespace

std::string css_rgba(const RGBA& rgba) {
    auto channel = [](double v) {
        return std::max(0, std::min(255, (int)std::rint(255 * v)));
    };
    char buf[8];
    std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", channel(std::get<0>(rgba)), channel(std::get<1>(rgba)),
                  channel(std::get<2>(rgba)));
    return buf;
}

std::pair<ElementPtr, std::map<std::string, int>> layered_svg(
    const std::vector<std::pair<std::string, std::string>>& frame, const std::vector<LayeredPiece>& pieces) {
    auto output = std::make_shared<Element>();
    output->tag = std::string(SVGNS) + "svg";
    for (auto& kv : frame) output->set(kv.first, kv.second);
    auto defs = std::make_shared<Element>();
    defs->tag = std::string(SVGNS) + "defs";
    output->append(defs);
    std::map<std::string, int> counts;
    std::map<std::pair<std::string, std::string>, std::string> hrefs;
    std::map<std::string, ElementPtr> definitions;
    // python dicts preserve insertion order; defs emit in first-appearance
    // order of each piece name / color variant, not sorted.
    std::vector<std::string> definition_order;

    for (auto& piece : pieces) {
        counts[piece.name] += 1;
        std::string color = css_rgba(piece.rgba);
        auto key = std::make_pair(piece.name, color);
        bool gradient = piece.name.size() >= 8 && piece.name.compare(piece.name.size() - 8, 8, "gradient") == 0;
        if (gradient) {
            if (!hrefs.count(key)) {
                // colorized variant of the gradient template
                std::string suffix = color.substr(1);
                std::string variant = piece.name + "-" + suffix;
                ElementPtr definition = primitive_definition(piece.name)->deepcopy();
                std::map<std::string, std::string> idmap = {{piece.name, variant},
                                                            {piece.name + "-alpha", piece.name + "-alpha-" + suffix}};
                for (auto* el : definition->iter()) {
                    auto old_id = el->get("id");
                    if (old_id && idmap.count(*old_id)) el->set("id", idmap[*old_id]);
                    if (el->get("stop-color") == std::optional<std::string>("currentColor"))
                        el->set("stop-color", color);
                    for (const char* attribute : {"fill", "stroke"}) {
                        auto value = el->get(attribute);
                        if (value) {
                            std::string v = *value;
                            for (auto& kv : idmap) {
                                std::string from = "url(#" + kv.first + ")";
                                std::string to = "url(#" + kv.second + ")";
                                size_t pos = 0;
                                while ((pos = v.find(from, pos)) != std::string::npos) {
                                    v.replace(pos, from.size(), to);
                                    pos += to.size();
                                }
                            }
                            el->set(attribute, v);
                        }
                    }
                }
                hrefs[key] = variant;
                definitions[variant] = definition;
                definition_order.push_back(variant);
            }
        } else if (!definitions.count(piece.name)) {
            definitions[piece.name] = primitive_definition(piece.name);
            definition_order.push_back(piece.name);
        }
    }
    for (auto& dkey : definition_order) defs->append(definitions[dkey]);
    auto body = std::make_shared<Element>();
    body->tag = std::string(SVGNS) + "g";
    body->set("id", "geometric-reconstruction");
    output->append(body);
    for (auto& piece : pieces) {
        double values[6] = {piece.x.real(), piece.x.imag(), piece.y.real(),
                            piece.y.imag(), piece.origin.real(), piece.origin.imag()};
        std::string matrix;
        for (int i = 0; i < 6; ++i) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.12g", values[i]);
            if (i) matrix += " ";
            matrix += buf;
        }
        std::string color = css_rgba(piece.rgba);
        std::string href = "#" + piece.name;
        auto key = std::make_pair(piece.name, color);
        if (hrefs.count(key)) href = "#" + hrefs[key];
        auto use = std::make_shared<Element>();
        use->tag = std::string(SVGNS) + "use";
        use->set(HREFNS, href);
        use->set("transform", "matrix(" + matrix + ")");
        use->set("fill", color);
        use->set("color", color);
        use->set("data-primitive", piece.name);
        use->set("data-layer", piece.layer);
        use->set("data-color", color);
        use->set("data-source", "gradient-vectorfit");
        if (std::get<3>(piece.rgba) < 0.999999) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.12g", std::get<3>(piece.rgba));
            use->set("opacity", buf);
        }
        body->append(use);
    }
    xml::indent(*output);
    return {output, counts};
}

std::vector<LayeredPiece> generalized_gradient_pieces(
    const std::vector<PaintedShape>& shapes, const std::vector<std::pair<std::string, std::string>>& frame) {
    const std::vector<PaintedShape>* previous = SCENE_TARGET_SHAPES;
    SCENE_TARGET_SHAPES = &shapes;
    struct Guard {
        const std::vector<PaintedShape>* prev;
        ~Guard() { SCENE_TARGET_SHAPES = prev; }
    } guard{previous};

    std::vector<LayeredPiece> pieces;
    std::vector<geom::Geometry> geoms;
    for (auto& s : shapes) geoms.push_back(s.geometry);
    geom::Geometry union_geom = geom::union_all(geoms);
    auto working_shapes = visible_gradient_shapes(shapes);
    double strip_scale = std::min(1.0, 2.4 / std::max((int)working_shapes.size(), 1));
    std::map<int, const PaintedShape*> original_by_z;
    for (auto& s : shapes) original_by_z[s.z_index] = &s;
    std::vector<PaintedShape> sorted = working_shapes;
    std::sort(sorted.begin(), sorted.end(), [](const PaintedShape& a, const PaintedShape& b) {
        return a.z_index < b.z_index;
    });
    // Per-shape units are independent: every computation depends only on the shape,
    // the read-only frame/strip_scale/union_geom, and the read-only scene target list.
    // Concatenation order (sorted z, backing before overlays) is preserved exactly,
    // and the first exception in traversal order is rethrown - matching serial semantics.
    // NOTE: a per-shape parallel dispatch here was tried and reverted. The backing
    // extraction performs nested recreate() calls that exercise the whole engine -
    // including process-global state (SCENE_TARGET_SHAPES) that is only safe to
    // read concurrently, plus third-party code paths not audited for concurrency.
    // The heavy numeric work inside already parallelizes at fine grain via
    // parallel_for (polish iterations, coverage passes), which is bit-safe because
    // chunks write disjoint memory. Coarse per-shape parallelism would merely
    // replace that fine-grained parallelism (the pool depth guard inlines nested
    // dispatches) while adding hazard - so the composition stays serial.
    for (size_t si = 0; si < sorted.size(); ++si) {
        const PaintedShape& shape = sorted[si];
        const PaintedShape* original = original_by_z.count(shape.z_index) ? original_by_z[shape.z_index] : &shape;
        double visible_fraction = shape.geometry.area() / std::max(original->geometry.area(), 1e-12);
        if (minimum_paint_alpha(shape) < 0.999 || visible_fraction < 0.01) continue;
        std::vector<LayeredPiece> backing;
        if ((int)working_shapes.size() > 2) {
            backing = raw_backing_pieces(shape, frame, 0.04, 100);
        } else {
            auto aligned = gradient_aligned_backing(shape, frame, strip_scale);
            if (aligned) {
                auto underlay = solid_silhouette_pieces(shape, frame, 0.08, 180);
                backing = underlay;
                backing.insert(backing.end(), aligned->begin(), aligned->end());
            } else {
                try {
                    backing = extract_backing_pieces(shape, frame, 0.08, 180);
                } catch (...) {
                    backing = {};
                }
            }
        }
        std::vector<LayeredPiece> out = backing;
        if (shape.paint_kind != "gradient") {
            pieces.insert(pieces.end(), out.begin(), out.end());
            continue;
        }
        std::vector<LayeredPiece> overlays;
        try {
            if (shape.paint.gradient.kind == "linear") {
                overlays = linear_overlay_pieces(shape);
            } else if (shape.paint.gradient.kind == "radial") {
                overlays = full_radial_overlay_piece(shape);
                if (overlays.empty()) overlays = radial_overlay_pieces(shape);
            }
        } catch (...) {
            overlays = {};
        }
        std::vector<LayeredPiece> accepted;
        for (auto& overlay : overlays) {
            try {
                geom::Geometry polygon = primitive_polygon(overlay.name, piece_matrix(overlay));
                double margin = std::max(1e-7, geom::perimeter(union_geom) * 1e-4);
                geom::Geometry buffered = geom::buffer(union_geom, margin);
                if (union_geom.is_empty() || !buffered.covers(polygon)) {
                    ovl_line("ACC reject");
                    continue;
                }
            } catch (...) {
                ovl_line("ACC exc");
                continue;
            }
            accepted.push_back(overlay);
            ovl_line("ACC accept");
        }
        auto optimized = optimize_gradient_overlays(shape, backing, accepted);
        out.insert(out.end(), optimized.begin(), optimized.end());
        pieces.insert(pieces.end(), out.begin(), out.end());
    }
    return pieces;
}

std::optional<std::vector<LayeredPiece>> direct_gradient_pieces(const std::vector<PaintedShape>& shapes) {
    std::vector<const PaintedShape*> painted;
    for (auto& s : shapes)
        if (s.paint_kind == "gradient") painted.push_back(&s);
    if (painted.size() != 1 || painted.size() != shapes.size()) return std::nullopt;
    const PaintedShape& shape = *painted[0];
    if ((shape.element_type == "circle" || shape.element_type == "ellipse" || shape.element_type == "path") &&
        shape.paint.gradient.kind == "radial") {
        auto result = radial_ellipse_pieces(shape);
        if (result) return result;
        return std::nullopt;
    }
    if ((shape.element_type == "rect" || shape.element_type == "polygon" || shape.element_type == "path") &&
        shape.paint.gradient.kind == "linear") {
        auto result = linear_rectangle_pieces(shape);
        if (result) return result;
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<std::pair<ElementPtr, std::map<std::string, int>>> direct_gradient_reconstruct(
    const xml::ElementPtr& root, const std::vector<PaintedShape>& shapes) {
    std::vector<std::pair<std::string, std::string>> frame;
    for (auto& attr : root->attrs)
        if (attr.name == "width" || attr.name == "height" || attr.name == "viewBox" ||
            attr.name == "preserveAspectRatio")
            frame.push_back({attr.name, attr.value});
    std::vector<LayeredPiece> pieces;
    bool have = false;
    auto direct = direct_gradient_pieces(shapes);
    if (direct) {
        pieces = *direct;
        have = true;
    } else {
        bool any_gradient = false;
        for (auto& s : shapes)
            if (s.paint_kind == "gradient") any_gradient = true;
        if (any_gradient) {
            pieces = generalized_gradient_pieces(shapes, frame);
            have = !pieces.empty();
        }
    }
    if (!have || pieces.empty()) return std::nullopt;
    return layered_svg(frame, pieces);
}

}  // namespace gr::vf
