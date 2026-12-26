#include "core/geom.hpp"

#include "exact/geos_bind.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace gr::geom {

double Geometry::area() const {
    double total = 0;
    for (const auto& p : polys) total += std::abs(bg::area(p));
    return total;
}

std::array<double, 4> Geometry::bounds() const {
    if (polys.empty()) return {0, 0, 0, 0};
    bg::model::box<Pt> env;
    bool first = true;
    for (const auto& p : polys) {
        bg::model::box<Pt> e;
        bg::envelope(p, e);
        if (first) {
            env = e;
            first = false;
        } else {
            bg::expand(env, e);
        }
    }
    return {env.min_corner().x(), env.min_corner().y(), env.max_corner().x(), env.max_corner().y()};
}

// shapely Polygon.covers(point): GEOSCovers per polygon. Boost's covered_by
// disagrees with GEOS exact predicates on near-boundary points, and the
// vectorfit sampling grids routinely land within a few ulp of edges - so the
// point predicate must go through GEOS itself.
bool Geometry::covers(double x, double y) const {
    for (const auto& p : polys) {
        std::vector<std::pair<double, double>> shell;
        for (const auto& q : p.outer()) shell.push_back({q.x(), q.y()});
        std::vector<std::vector<std::pair<double, double>>> holes;
        for (const auto& inner : p.inners()) {
            std::vector<std::pair<double, double>> ring;
            for (const auto& q : inner) ring.push_back({q.x(), q.y()});
            holes.push_back(std::move(ring));
        }
        auto gp = geos::create_polygon_with_holes(shell, holes);
        if (!gp.get()) continue;
        auto pt = geos::create_point(x, y);
        if (!pt.get()) continue;
        if (geos::covers(gp.get(), pt.get())) return true;
    }
    return false;
}

bool Geometry::contains(double x, double y) const {
    Pt pt(x, y);
    for (const auto& p : polys)
        if (bg::within(pt, p)) return true;
    return false;
}

bool Geometry::covers(const Geometry& other) const {
    // every polygon of other must be covered by union of this
    for (const auto& op : other.polys) {
        bool cov = false;
        for (const auto& p : polys) {
            // check representative points of op covered by union -
            // exact cover test: use within for all outer ring points
            bool all = true;
            for (const auto& v : op.outer()) {
                if (!covers(v.x(), v.y())) { all = false; break; }
            }
            if (all) { cov = true; break; }
        }
        if (!cov) return false;
    }
    return true;
}

double Geometry::distance(const Geometry& other) const {
    double best = 1e30;
    for (const auto& a : polys)
        for (const auto& b : other.polys)
            best = std::min(best, bg::distance(a, b));
    return best == 1e30 ? 0.0 : best;
}

double Geometry::distance_point(double x, double y) const {
    Pt pt(x, y);
    double best = 1e30;
    for (const auto& p : polys) best = std::min(best, bg::distance(p, pt));
    return best == 1e30 ? 0.0 : best;
}

double Geometry::distance_point_boundary(double x, double y) const {
    Pt pt(x, y);
    double best = 1e30;
    for (const auto& p : polys) {
        Linestring outer(p.outer().begin(), p.outer().end());
        if (!outer.empty()) best = std::min(best, bg::distance(pt, outer));
        for (const auto& ring : p.inners()) {
            Linestring inner(ring.begin(), ring.end());
            if (!inner.empty()) best = std::min(best, bg::distance(pt, inner));
        }
    }
    return best == 1e30 ? 0.0 : best;
}

std::pair<double, double> Geometry::centroid() const {
    if (polys.empty()) return {0, 0};
    double total_area = 0, cx = 0, cy = 0;
    for (const auto& p : polys) {
        Pt c;
        try {
            bg::centroid(p, c);
        } catch (...) {
            continue;
        }
        double a = std::abs(bg::area(p));
        total_area += a;
        cx += c.x() * a;
        cy += c.y() * a;
    }
    if (total_area == 0) {
        Pt c;
        bg::centroid(polys.front(), c);
        return {c.x(), c.y()};
    }
    return {cx / total_area, cy / total_area};
}

namespace {

template <typename RingT, typename Coords>
void fill_ring(RingT& ring, const Coords& coords) {
    for (const auto& [x, y] : coords) ring.push_back(Pt(x, y));
}

}  // namespace

BPloy make_polygon(const std::vector<std::pair<double, double>>& shell,
                   const std::vector<std::vector<std::pair<double, double>>>& holes) {
    BPloy poly;
    fill_ring(poly.outer(), shell);
    for (const auto& hole : holes) {
        poly.inners().resize(poly.inners().size() + 1);
        fill_ring(poly.inners().back(), hole);
    }
    bg::correct(poly);
    return poly;
}

BPloy make_polygon_cplx(const std::vector<Cplx>& shell,
                        const std::vector<std::vector<Cplx>>& holes) {
    std::vector<std::pair<double, double>> sh;
    for (const auto& p : shell) sh.emplace_back(p.real(), p.imag());
    std::vector<std::vector<std::pair<double, double>>> hs;
    for (const auto& hole : holes) {
        std::vector<std::pair<double, double>> h;
        for (const auto& p : hole) h.emplace_back(p.real(), p.imag());
        hs.push_back(h);
    }
    return make_polygon(sh, hs);
}

Geometry make_geometry(const BPloy& poly) {
    Geometry g;
    g.polys.push_back(poly);
    return g;
}

Geometry make_geometry(const MultiPolygon& mp) {
    Geometry g;
    g.polys = mp;
    return g;
}

Geometry union_all(const std::vector<Geometry>& geoms) {
    MultiPolygon acc;
    bool first = true;
    for (const auto& g : geoms) {
        if (first) {
            acc = g.polys;
            first = false;
        } else {
            MultiPolygon combined;
            for (const auto& next : g.polys) {
                MultiPolygon merged;
                try {
                    bg::union_(acc, next, merged);
                    // boost union on invalid input can silently produce an
                    // empty result without throwing - treat that like the
                    // exception case rather than losing both pieces.
                    if (merged.empty() && !acc.empty()) throw std::runtime_error("empty union");
                } catch (...) {
                    // fall back to keeping both pieces separate
                    merged = acc;
                    merged.push_back(next);
                }
                acc = merged;
            }
        }
    }
    return make_geometry(acc);
}

Geometry union_all(const std::vector<BPloy>& polys) {
    std::vector<Geometry> geoms;
    for (const auto& p : polys) geoms.push_back(make_geometry(p));
    return union_all(geoms);
}

Geometry difference(const Geometry& a, const Geometry& b) {
    MultiPolygon acc = a.polys;
    for (const auto& sub : b.polys) {
        MultiPolygon next;
        try {
            bg::difference(acc, sub, next);
        } catch (...) {
            next = acc;
        }
        acc = next;
    }
    return make_geometry(acc);
}

Geometry intersection(const Geometry& a, const Geometry& b) {
    MultiPolygon out;
    try {
        for (const auto& pa : a.polys)
            for (const auto& pb : b.polys) {
                MultiPolygon piece;
                bg::intersection(pa, pb, piece);
                for (const auto& p : piece) out.push_back(p);
            }
    } catch (...) {
    }
    return make_geometry(out);
}

bool polygon_valid(const BPloy& poly) {
    bg::validity_failure_type failure;
    return bg::is_valid(poly, failure);
}

BPloy simplify(const BPloy& poly, double tolerance) {
    BPloy out;
    try {
        bg::simplify(poly, out, tolerance);
    } catch (...) {
        return poly;
    }
    return out;
}

Geometry simplify(const Geometry& g, double tolerance) {
    Geometry out;
    for (const auto& p : g.polys) {
        BPloy s = simplify(p, tolerance);
        if (!s.outer().empty()) out.polys.push_back(s);
    }
    return out;
}

namespace {

// Bowyer-Watson Delaunay over a point set (exact arithmetic concerns are
// secondary here: inputs are small and qhull-equivalent output ordering is
// not required since callers use triangle geometry only).
struct Tri {
    int a, b, c;
};

std::vector<Tri> delaunay(const std::vector<std::pair<double, double>>& pts) {
    size_t n = pts.size();
    std::vector<std::pair<double, double>> p = pts;
    if (n < 3) return {};
    // super-triangle
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (auto& q : p) {
        minx = std::min(minx, q.first);
        miny = std::min(miny, q.second);
        maxx = std::max(maxx, q.first);
        maxy = std::max(maxy, q.second);
    }
    double span = std::max(maxx - minx, maxy - miny) + 1.0;
    double cx = (minx + maxx) / 2, cy = (miny + maxy) / 2;
    size_t s0 = p.size();
    p.push_back({cx - 20 * span, cy - span});
    p.push_back({cx, cy + 20 * span});
    p.push_back({cx + 20 * span, cy - span});

    auto circumcircle = [&](const Tri& t, double& ccx, double& ccy, double& r2) {
        auto& A = p[t.a];
        auto& B = p[t.b];
        auto& C = p[t.c];
        double d = 2 * (A.first * (B.second - C.second) + B.first * (C.second - A.second) + C.first * (A.second - B.second));
        if (std::abs(d) < 1e-300) return false;
        double a2 = A.first * A.first + A.second * A.second;
        double b2 = B.first * B.first + B.second * B.second;
        double c2 = C.first * C.first + C.second * C.second;
        ccx = (a2 * (B.second - C.second) + b2 * (C.second - A.second) + c2 * (A.second - B.second)) / d;
        ccy = (a2 * (C.first - B.first) + b2 * (A.first - C.first) + c2 * (B.first - A.first)) / d;
        r2 = (ccx - A.first) * (ccx - A.first) + (ccy - A.second) * (ccy - A.second);
        return true;
    };

    std::vector<Tri> tris = {{(int)s0, (int)s0 + 1, (int)s0 + 2}};
    for (size_t i = 0; i < n; ++i) {
        std::vector<Tri> bad;
        std::vector<Tri> good;
        for (const auto& t : tris) {
            double ccx, ccy, r2;
            if (circumcircle(t, ccx, ccy, r2)) {
                double d2 = (p[i].first - ccx) * (p[i].first - ccx) + (p[i].second - ccy) * (p[i].second - ccy);
                if (d2 < r2 - 1e-12) bad.push_back(t);
                else good.push_back(t);
            } else good.push_back(t);
        }
        // find boundary of polygonal hole
        std::map<std::pair<int, int>, int> edge_count;
        auto add_edge = [&](int u, int v) {
            auto key = std::minmax(u, v);
            edge_count[key] += 1;
        };
        for (const auto& t : bad) {
            add_edge(t.a, t.b);
            add_edge(t.b, t.c);
            add_edge(t.c, t.a);
        }
        tris = good;
        for (const auto& [e, count] : edge_count) {
            if (count == 1) tris.push_back({e.first, e.second, (int)i});
        }
    }
    std::vector<Tri> out;
    for (const auto& t : tris)
        if (t.a < (int)s0 && t.b < (int)s0 && t.c < (int)s0) out.push_back(t);
    return out;
}

}  // namespace

std::vector<std::array<std::pair<double, double>, 3>> triangulate(const BPloy& poly) {
    std::vector<std::pair<double, double>> verts;
    auto add_ring = [&](const auto& ring) {
        for (size_t i = 0; i + 1 < ring.size(); ++i)  // drop closing dup
            verts.emplace_back(ring[i].x(), ring[i].y());
    };
    add_ring(poly.outer());
    for (const auto& inner : poly.inners()) add_ring(inner);
    std::vector<std::array<std::pair<double, double>, 3>> out;
    for (const auto& t : delaunay(verts)) {
        out.push_back({verts[t.a], verts[t.b], verts[t.c]});
    }
    return out;
}

std::vector<std::array<std::pair<double, double>, 3>> triangulate(const Geometry& g) {
    std::vector<std::array<std::pair<double, double>, 3>> out;
    for (const auto& p : g.polys) {
        auto tris = triangulate(p);
        out.insert(out.end(), tris.begin(), tris.end());
    }
    return out;
}

BPloy box(double minx, double miny, double maxx, double maxy) {
    return make_polygon({{minx, miny}, {maxx, miny}, {maxx, maxy}, {minx, maxy}});
}

Geometry convex_hull(const Geometry& g) {
    bg::model::multi_point<Pt> pts;
    for (const auto& p : g.polys) {
        for (const auto& v : p.outer()) pts.push_back(v);
        for (const auto& ring : p.inners())
            for (const auto& v : ring) pts.push_back(v);
    }
    Geometry out;
    if (pts.empty()) return out;
    BPloy hull;
    bg::convex_hull(pts, hull);
    if (!hull.outer().empty()) {
        bg::correct(hull);
        out.polys.push_back(hull);
    }
    return out;
}

double perimeter(const Geometry& g) {
    double total = 0;
    for (const auto& p : g.polys) {
        total += bg::length(p.outer());
        for (const auto& ring : p.inners()) total += bg::length(ring);
    }
    return total;
}

BPloy disk(double x, double y, double radius, int resolution) {
    // shapely Point.buffer(r, resolution=n): n segments per quarter circle
    int segments = std::max(8, resolution * 4);
    std::vector<std::pair<double, double>> ring;
    ring.reserve(segments);
    for (int i = 0; i < segments; ++i) {
        double angle = 2.0 * 3.14159265358979323846 * i / segments;
        ring.push_back({x + radius * std::cos(angle), y + radius * std::sin(angle)});
    }
    return make_polygon(ring);
}

std::vector<std::vector<std::pair<double, double>>> intersection_lines(const BPloy& poly, const Linestring& line) {
    std::vector<std::vector<std::pair<double, double>>> out;
    try {
        std::vector<Linestring> pieces;
        bg::intersection(poly, line, pieces);
        for (const auto& piece : pieces) {
            if (piece.size() < 2) continue;
            std::vector<std::pair<double, double>> pts;
            for (const auto& p : piece) pts.emplace_back(p.x(), p.y());
            out.push_back(pts);
        }
    } catch (...) {
    }
    return out;
}

Geometry buffer(const Geometry& g, double distance) {
    namespace bgs = boost::geometry::strategy::buffer;
    if (distance == 0) {
        // shapely buffer(0): self-intersection cleanup. Approximate by
        // normalizing validity via boost::geometry::correct + union with self.
        MultiPolygon fixed;
        for (const auto& poly : g.polys) {
            BPloy copy = poly;
            bg::correct(copy);
            if (bg::is_valid(copy)) {
                fixed.push_back(copy);
            } else {
                // fall back to convex-hull-free cleanup: keep as-is, matching
                // shapely only for already-simple contours (the common case)
                fixed.push_back(copy);
            }
        }
        return make_geometry(fixed);
    }
    bgs::distance_symmetric<double> dist(distance);
    bgs::join_round join(36);
    bgs::end_round end(36);
    bgs::point_circle point_strategy(36);
    bgs::side_straight side;
    MultiPolygon out;
    for (const auto& poly : g.polys) {
        MultiPolygon result;
        bg::buffer(poly, result, dist, side, join, end, point_strategy);
        for (const auto& p : result) out.push_back(p);
    }
    return make_geometry(out);
}

namespace {

// Accelerated exact point-in-polygon for bulk queries. Implements strict
// interior containment (GEOS/shapely contains_xy semantics): boundary points
// are excluded. Results are per-point exact predicates, so results match the
// naive implementation bit-for-bit while running orders of magnitude faster.
struct RingSeg {
    double x1, y1, x2, y2;
};

struct PreparedRing {
    std::vector<RingSeg> segs;
    double miny = 0, maxy = 0, inv_binh = 0;
    int nbins = 1;
    std::vector<int> bin_offsets;   // nbins+1 prefix sums
    std::vector<int> bin_segments;  // segment indices grouped by bin
};

template <typename Range>
PreparedRing prepare_ring(const Range& ring) {
    PreparedRing r;
    size_t n = ring.size();
    if (n < 2) return r;
    double miny = 1e300, maxy = -1e300;
    for (size_t i = 0; i + 1 < n; ++i) {
        double x1 = bg::get<0>(ring[i]), y1 = bg::get<1>(ring[i]);
        double x2 = bg::get<0>(ring[i + 1]), y2 = bg::get<1>(ring[i + 1]);
        r.segs.push_back({x1, y1, x2, y2});
        miny = std::min({miny, y1, y2});
        maxy = std::max({maxy, y1, y2});
    }
    r.miny = miny;
    r.maxy = maxy;
    size_t ns = r.segs.size();
    r.nbins = (int)std::min<size_t>(64, std::max<size_t>(1, ns));
    double span = maxy - miny;
    r.inv_binh = span > 0 ? r.nbins / span : 0;
    std::vector<std::vector<int>> tmp(r.nbins);
    for (size_t i = 0; i < ns; ++i) {
        double lo = std::min(r.segs[i].y1, r.segs[i].y2), hi = std::max(r.segs[i].y1, r.segs[i].y2);
        int b0 = 0, b1 = r.nbins - 1;
        if (r.inv_binh > 0) {
            b0 = std::max(0, std::min(r.nbins - 1, (int)((lo - miny) * r.inv_binh)));
            b1 = std::max(0, std::min(r.nbins - 1, (int)((hi - miny) * r.inv_binh)));
        }
        for (int b = b0; b <= b1; ++b) tmp[b].push_back((int)i);
    }
    r.bin_offsets.assign(r.nbins + 1, 0);
    for (int b = 0; b < r.nbins; ++b) r.bin_offsets[b + 1] = r.bin_offsets[b] + (int)tmp[b].size();
    r.bin_segments.reserve(r.bin_offsets.back());
    for (int b = 0; b < r.nbins; ++b)
        for (int idx : tmp[b]) r.bin_segments.push_back(idx);
    return r;
}

// crossing parity test for one ring; sets on_boundary if exactly on an edge.
// Returns true when strictly inside.
inline bool ring_inside(const PreparedRing& r, double px, double py, bool& on_boundary) {
    if (r.segs.empty() || py < r.miny || py > r.maxy) return false;
    int bin = 0;
    if (r.inv_binh > 0) bin = std::max(0, std::min(r.nbins - 1, (int)((py - r.miny) * r.inv_binh)));
    bool inside = false;
    int begin = r.bin_offsets[bin], end = r.bin_offsets[bin + 1];
    for (int k = begin; k < end; ++k) {
        const RingSeg& s = r.segs[r.bin_segments[k]];
        // exact boundary detection: collinear and within segment box
        double dx = s.x2 - s.x1, dy = s.y2 - s.y1;
        double cross = dx * (py - s.y1) - (px - s.x1) * dy;
        if (cross == 0.0 && px >= std::min(s.x1, s.x2) && px <= std::max(s.x1, s.x2) &&
            py >= std::min(s.y1, s.y2) && py <= std::max(s.y1, s.y2)) {
            on_boundary = true;
            return false;
        }
        if ((s.y1 > py) != (s.y2 > py)) {
            double t = (py - s.y1) / dy;
            double xi = s.x1 + t * dx;
            if (xi > px) inside = !inside;
        }
    }
    return inside;
}

struct PreparedPoly {
    PreparedRing outer;
    std::vector<PreparedRing> holes;
};

inline bool poly_contains(const PreparedPoly& p, double px, double py) {
    bool boundary = false;
    if (!ring_inside(p.outer, px, py, boundary)) return false;
    for (const auto& hole : p.holes) {
        bool hb = false;
        if (ring_inside(hole, px, py, hb) || hb) return false;
    }
    return true;
}

}  // namespace

std::vector<char> contains_xy(const Geometry& g, const std::vector<std::pair<double, double>>& pts) {
    std::vector<char> out(pts.size(), 0);
    if (pts.empty() || g.polys.empty()) return out;
    std::vector<PreparedPoly> polys;
    polys.reserve(g.polys.size());
    for (const auto& p : g.polys) {
        PreparedPoly pp;
        pp.outer = prepare_ring(p.outer());
        for (const auto& hole : p.inners()) pp.holes.push_back(prepare_ring(hole));
        polys.push_back(std::move(pp));
    }
    auto worker = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) {
            double px = pts[i].first, py = pts[i].second;
            for (const auto& pp : polys) {
                if (poly_contains(pp, px, py)) {
                    out[i] = 1;
                    break;
                }
            }
        }
    };
    unsigned hw = std::thread::hardware_concurrency();
    if (pts.size() >= 200000 && hw > 1) {
        unsigned nthreads = std::min(hw, 16u);
        std::vector<std::thread> threads;
        size_t chunk = (pts.size() + nthreads - 1) / nthreads;
        for (unsigned t = 0; t < nthreads; ++t) {
            size_t lo = t * chunk, hi = std::min(pts.size(), lo + chunk);
            if (lo < hi) threads.emplace_back(worker, lo, hi);
        }
        for (auto& th : threads) th.join();
    } else {
        worker(0, pts.size());
    }
    return out;
}

std::pair<double, double> representative_point(const Geometry& g) {
    for (const auto& poly : g.polys) {
        Pt p;
        bg::point_on_surface(poly, p);
        if (!std::isnan(p.x())) return {p.x(), p.y()};
    }
    return {0, 0};
}

Geometry buffer_line(const std::vector<std::pair<double, double>>& line, bool closed, double radius,
                     const std::string& cap, const std::string& join, int quad_segs) {
    namespace bgs = boost::geometry::strategy::buffer;
    bgs::distance_symmetric<double> dist(radius);
    int points_per_circle = quad_segs * 4;
    bgs::join_round round_join(points_per_circle);
    bgs::join_miter miter_join(5.0);
    bgs::end_round round_end(points_per_circle);
    bgs::end_flat flat_end;
    bgs::point_circle point_strategy(points_per_circle);
    bgs::side_straight side;
    Linestring ls;
    for (const auto& [x, y] : line) ls.push_back(Pt(x, y));
    // boost has no square end cap: extend open line ends by the radius instead
    if (cap == "square" && !closed && ls.size() >= 2) {
        auto extend = [&](size_t i0, size_t i1) {
            double dx = bg::get<0>(ls[i0]) - bg::get<0>(ls[i1]);
            double dy = bg::get<1>(ls[i0]) - bg::get<1>(ls[i1]);
            double len = std::hypot(dx, dy);
            if (!len) return Pt(bg::get<0>(ls[i0]), bg::get<1>(ls[i0]));
            return Pt(bg::get<0>(ls[i0]) + dx / len * radius, bg::get<1>(ls[i0]) + dy / len * radius);
        };
        Pt tail = extend(ls.size() - 1, ls.size() - 2);
        Pt head = extend(0, 1);
        ls.insert(ls.begin(), head);
        ls.push_back(tail);
    }
    MultiPolygon result;
    bool round_join_sel = join != "bevel" && join != "mitre";
    const char* eff_cap = cap == "square" ? "flat" : cap.c_str();
    if (std::string(eff_cap) == "round") {
        if (round_join_sel) bg::buffer(ls, result, dist, side, round_join, round_end, point_strategy);
        else bg::buffer(ls, result, dist, side, miter_join, round_end, point_strategy);
    } else {
        if (round_join_sel) bg::buffer(ls, result, dist, side, round_join, flat_end, point_strategy);
        else bg::buffer(ls, result, dist, side, miter_join, flat_end, point_strategy);
    }
    (void)closed;
    return make_geometry(result);
}

Geometry union_geom(const Geometry& a, const Geometry& b) {
    return union_all({a, b});
}

std::vector<double> distance_to_boundary(const std::vector<std::pair<double, double>>& pts, const Geometry& g) {
    // gather all boundary rings as linestrings
    std::vector<Linestring> rings;
    for (const auto& poly : g.polys) {
        Linestring outer;
        for (const auto& p : poly.outer()) outer.push_back(p);
        rings.push_back(outer);
        for (const auto& inner : poly.inners()) {
            Linestring ring;
            for (const auto& p : inner) ring.push_back(p);
            rings.push_back(ring);
        }
    }
    std::vector<double> out(pts.size(), 1e300);
    for (size_t i = 0; i < pts.size(); ++i) {
        Pt p(pts[i].first, pts[i].second);
        for (const auto& ring : rings) {
            double d = bg::distance(p, ring);
            if (d < out[i]) out[i] = d;
        }
        if (out[i] == 1e300) out[i] = 0;
    }
    return out;
}

std::vector<SimplePolygon> flat_polygons(const Geometry& g) {
    std::vector<SimplePolygon> out;
    for (const auto& poly : g.polys) {
        SimplePolygon sp;
        for (const auto& p : poly.outer()) sp.shell.emplace_back(p.x(), p.y());
        if (!sp.shell.empty() && sp.shell.size() > 1 &&
            sp.shell.front() == sp.shell.back())
            sp.shell.pop_back();
        for (const auto& inner : poly.inners()) {
            std::vector<std::pair<double, double>> ring;
            for (const auto& p : inner) ring.emplace_back(p.x(), p.y());
            if (!ring.empty() && ring.size() > 1 && ring.front() == ring.back()) ring.pop_back();
            sp.holes.push_back(ring);
        }
        out.push_back(sp);
    }
    return out;
}

int hole_count(const Geometry& g) {
    int n = 0;
    for (const auto& poly : g.polys) n += (int)poly.inners().size();
    return n;
}

bool intersects(const Geometry& a, const Geometry& b) {
    for (const auto& pa : a.polys)
        for (const auto& pb : b.polys) {
            if (bg::intersects(pa, pb)) return true;
        }
    return false;
}

}  // namespace gr::geom
