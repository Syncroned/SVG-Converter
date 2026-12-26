#include "vectorfit/fit/contour_fit.hpp"

#include "core/optimize.hpp"
#include "core/profile.hpp"
#include "exact/geos_bind.hpp"
#include "vectorfit/fit/shape_fit.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>

namespace gr::vf {

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double EPS = 1e-9;

inline Cplx at(const std::vector<Cplx>& v, long long i) {
    long long n = (long long)v.size();
    return v[((i % n) + n) % n];
}

}  // namespace

namespace {

// _cdt_mesh: exact constrained Delaunay mesh for non-crossing nested contours
// via GEOS. Nullopt when the arrangement is not a clean nesting.
std::optional<std::vector<std::array<Cplx, 3>>> cdt_mesh(const std::vector<std::vector<Cplx>>& loops) {
    using gr::geos::Geom;
    auto xy = [](const std::vector<Cplx>& loop) {
        std::vector<std::pair<double, double>> pts;
        pts.reserve(loop.size() + 1);
        for (Cplx p : loop) pts.emplace_back(p.real(), p.imag());
        if (!pts.empty() && pts.front() != pts.back()) pts.push_back(pts.front());
        return pts;
    };
    struct Ring {
        std::vector<std::pair<double, double>> coords;
        Geom poly;
    };
    std::vector<Ring> rings;
    for (const auto& loop : loops) {
        if (loop.size() < 3) return std::nullopt;
        Geom poly = gr::geos::create_polygon(xy(loop));
        if (!gr::geos::is_valid(poly.get())) poly = gr::geos::buffer_zero(poly.get());
        if (!poly || gr::geos::is_empty(poly.get()) || gr::geos::type_id(poly.get()) != gr::geos::TYPE_POLYGON)
            return std::nullopt;
        rings.push_back({xy(loop), std::move(poly)});
    }
    if (rings.empty()) return std::nullopt;
    // Every pair must nest cleanly or be disjoint.
    for (size_t i = 0; i < rings.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            auto& pi = rings[i].poly;
            auto& pj = rings[j].poly;
            bool ok = gr::geos::covers(pi.get(), pj.get()) || gr::geos::covers(pj.get(), pi.get());
            if (!ok) {
                Geom inter = gr::geos::intersection(pi.get(), pj.get());
                double ratio = gr::geos::area(inter.get()) /
                               std::max(1e-12, std::min(gr::geos::area(pi.get()), gr::geos::area(pj.get())));
                ok = ratio < 1e-9;
            }
            if (!ok) return std::nullopt;
        }
    }
    std::vector<int> depth(rings.size(), 0);
    for (size_t i = 0; i < rings.size(); ++i) {
        int d = 0;
        for (size_t j = 0; j < rings.size(); ++j)
            if (j != i && gr::geos::covers(rings[j].poly.get(), rings[i].poly.get())) ++d;
        depth[i] = d;
    }
    auto children = [&](size_t index, const std::vector<size_t>& cand) {
        std::vector<size_t> out;
        for (size_t j : cand) {
            if (j == index || !gr::geos::covers(rings[index].poly.get(), rings[j].poly.get())) continue;
            bool intermediate = false;
            for (size_t k : cand) {
                if (k != index && k != j &&
                    gr::geos::covers(rings[index].poly.get(), rings[k].poly.get()) &&
                    gr::geos::covers(rings[k].poly.get(), rings[j].poly.get())) {
                    intermediate = true;
                    break;
                }
            }
            if (!intermediate) out.push_back(j);
        }
        return out;
    };

    std::vector<std::array<Cplx, 3>> triangles;
    std::function<bool(size_t, const std::vector<size_t>&)> emit = [&](size_t exterior, const std::vector<size_t>& pool) -> bool {
        std::vector<size_t> holes_idx = children(exterior, pool);
        std::vector<std::vector<std::pair<double, double>>> hole_rings;
        for (size_t j : holes_idx) hole_rings.push_back(rings[j].coords);
        Geom polygon = gr::geos::create_polygon_with_holes(rings[exterior].coords, hole_rings);
        if (!polygon) return false;
        Geom cdt = gr::geos::constrained_delaunay(polygon.get());
        if (!cdt) return false;
        int parts = gr::geos::api().GetNumGeometries_r(gr::geos::context(), cdt.get());
        if (parts <= 0) return false;
        for (int pi = 0; pi < parts; ++pi) {
            const void* part = gr::geos::api().GetGeometryN_r(gr::geos::context(), cdt.get(), pi);
            if (!part) continue;
            if (gr::geos::type_id(const_cast<gr::geos::GeometryPtr>(part)) != gr::geos::TYPE_POLYGON ||
                gr::geos::is_empty(const_cast<gr::geos::GeometryPtr>(part)))
                continue;
            const void* ext = gr::geos::api().GetExteriorRing_r(gr::geos::context(),
                                                                const_cast<gr::geos::GeometryPtr>(part));
            auto coords = gr::geos::ring_coords(ext);
            if (coords.size() >= 3) {
                std::array<Cplx, 3> tri;
                for (int k = 0; k < 3; ++k) tri[k] = Cplx(coords[k].first, coords[k].second);
                triangles.push_back(tri);
            }
        }
        for (size_t hole : holes_idx) {
            std::vector<size_t> islands = children(hole, pool);
            for (size_t island : islands)
                if (!emit(island, pool)) return false;
        }
        return true;
    };

    std::vector<size_t> roots;
    for (size_t i = 0; i < rings.size(); ++i)
        if (depth[i] == 0) roots.push_back(i);
    std::vector<size_t> pool(rings.size());
    for (size_t i = 0; i < rings.size(); ++i) pool[i] = i;
    for (size_t root : roots)
        if (!emit(root, pool)) return std::nullopt;
    if (triangles.empty()) return std::nullopt;
    return triangles;
}

}  // namespace

Edges segments(const std::vector<std::vector<Cplx>>& loops) {
    Edges out;
    for (const auto& loop : loops) {
        for (size_t i = 0; i < loop.size(); ++i) {
            out.a.push_back(loop[i]);
            out.b.push_back(loop[(i + 1) % loop.size()]);
        }
    }
    return out;
}

std::vector<int> winding(const std::vector<Cplx>& points, const Edges& edges) {
    std::vector<int> counts(points.size(), 0);
    for (size_t pi = 0; pi < points.size(); ++pi) {
        Cplx p = points[pi];
        int up = 0, down = 0;
        for (size_t e = 0; e < edges.a.size(); ++e) {
            Cplx a = edges.a[e], b = edges.b[e];
            double side = cross(b - a, p - a);
            if (a.imag() <= p.imag() && p.imag() < b.imag() && side > 0) ++up;
            if (b.imag() <= p.imag() && p.imag() < a.imag() && side < 0) ++down;
        }
        counts[pi] = up - down;
    }
    return counts;
}

std::vector<std::array<Cplx, 3>> mesh(std::vector<std::vector<Cplx>> loops, bool evenodd) {
    if (const char* mp = std::getenv("GR_MESHPROBE")) {
        FILE* mf = std::fopen(mp, "a");
        std::fprintf(mf, "meshin nloops=%zu evenodd=%s\n", loops.size(), evenodd ? "True" : "False");
        for (size_t li = 0; li < loops.size(); ++li) {
            std::fprintf(mf, " loop %zu len %zu\n", li, loops[li].size());
            for (Cplx p : loops[li]) {
                unsigned char b[8];
                double re = p.real(), im = p.imag();
                std::memcpy(b, &re, 8);
                std::fprintf(mf, "  ");
                for (int i = 0; i < 8; i++) std::fprintf(mf, "%02x", b[i]);
                std::memcpy(b, &im, 8);
                std::fprintf(mf, " ");
                for (int i = 0; i < 8; i++) std::fprintf(mf, "%02x", b[i]);
                std::fprintf(mf, "\n");
            }
        }
        std::fclose(mf);
    }
    const char* meshprobe_path = std::getenv("GR_MESHPROBE");
    if (auto cdt = cdt_mesh(loops)) {
        if (meshprobe_path) {
            FILE* mf = std::fopen(meshprobe_path, "a");
            std::fprintf(mf, " meshiter cdt=%zu\n", cdt->size());
            std::fclose(mf);
        }
        // classify triangles by winding of centroid against the ORIGINAL loops
        Edges segs = segments(loops);
        std::vector<Cplx> centroids;
        for (const auto& tri : *cdt)
            centroids.push_back((tri[0] + tri[1] + tri[2]) / 3.0);
        auto counts = winding(centroids, segs);
        std::vector<std::array<Cplx, 3>> kept;
        for (size_t t = 0; t < cdt->size(); ++t) {
            bool keep = evenodd ? (counts[t] % 2 != 0) : (counts[t] != 0);
            if (keep) kept.push_back((*cdt)[t]);
        }
        if (meshprobe_path) {
            FILE* mf = std::fopen(meshprobe_path, "a");
            std::fprintf(mf, " meshiter kept=%zu counts=", kept.size());
            for (size_t ci = 0; ci < counts.size(); ++ci) std::fprintf(mf, "%d%s", counts[ci], ci+1<counts.size()?" ":"");
            std::fprintf(mf, "\n");
            std::fclose(mf);
        }
        if (!kept.empty()) return kept;
    } else if (meshprobe_path) {
        FILE* mf = std::fopen(meshprobe_path, "a");
        std::fprintf(mf, " meshiter cdt=0\n");
        std::fclose(mf);
    }
    for (int round = 0; round < 8; ++round) {
        std::vector<Cplx> vertices;
        for (const auto& loop : loops)
            for (Cplx p : loop) vertices.push_back(p);
        if (vertices.size() > 8192) break;
        // Qhull merges duplicate input points, so indexing its output with the
        // unmerged vertex list scrambles every triangle; dedupe preserving
        // first-occurrence order (python dict.fromkeys semantics).
        std::vector<Cplx> unique;
        {
            std::set<std::pair<double, double>> seen;
            for (Cplx v : vertices) {
                if (seen.insert({v.real(), v.imag()}).second) unique.push_back(v);
            }
        }
        std::vector<std::pair<double, double>> pts;
        pts.reserve(unique.size());
        for (Cplx v : unique) pts.emplace_back(v.real(), v.imag());
        std::vector<std::array<int, 3>> faces;
        try {
            faces = delaunay(pts);
        } catch (const std::runtime_error&) {
            throw std::runtime_error("Degenerate contour");
        }
        auto lex = [](const std::pair<Cplx, Cplx>& p, const std::pair<Cplx, Cplx>& q) {
            if (p.first.real() != q.first.real()) return p.first.real() < q.first.real();
            if (p.first.imag() != q.first.imag()) return p.first.imag() < q.first.imag();
            if (p.second.real() != q.second.real()) return p.second.real() < q.second.real();
            return p.second.imag() < q.second.imag();
        };
        std::set<std::pair<Cplx, Cplx>, decltype(lex)> edges(lex);
        for (auto [i, j, k] : faces) {
            Cplx a = unique[i], b = unique[j], c = unique[k];
            edges.insert({a, b});
            edges.insert({b, c});
            edges.insert({c, a});
        }
        auto has_edge = [&](Cplx a, Cplx b) {
            return edges.count({a, b}) || edges.count({b, a});
        };
        std::vector<std::vector<Cplx>> refined;
        for (const auto& loop : loops) {
            std::vector<Cplx> points;
            for (size_t i = 0; i < loop.size(); ++i) {
                Cplx b = loop[i];
                Cplx a = at(loop, (long long)i - 1);
                if (!has_edge(a, b)) points.push_back((a + b) / 2.0);
                points.push_back(b);
            }
            refined.push_back(points);
        }
        size_t total = 0;
        for (const auto& r : refined) total += r.size();
        if (meshprobe_path) {
            FILE* mf = std::fopen(meshprobe_path, "a");
            std::fprintf(mf, " meshiter round missing=%zu nverts=%zu\n", total - vertices.size(), vertices.size());
            std::fclose(mf);
        }
        if (total == vertices.size()) {
            // classify triangles by winding of centroid
            Edges segs = segments(loops);
            std::vector<std::array<Cplx, 3>> out;
            std::vector<Cplx> centroids;
            std::vector<std::array<Cplx, 3>> tris;
            for (auto [i, j, k] : faces) {
                std::array<Cplx, 3> tri = {unique[i], unique[j], unique[k]};
                tris.push_back(tri);
                centroids.push_back((tri[0] + tri[1] + tri[2]) / 3.0);
            }
            auto counts = winding(centroids, segs);
            for (size_t t = 0; t < tris.size(); ++t) {
                bool keep = evenodd ? (counts[t] % 2 != 0) : (counts[t] != 0);
                if (keep) out.push_back(tris[t]);
            }
            return out;
        }
        loops = refined;
    }
    throw std::runtime_error("Unable to resolve contour edges");
}

// fit_arcs specialized to a single run - declared in the header since
// overlap_fit's batched fit_arcs is a thin per-row driver over it (python's
// batch rows are fully independent).

static std::string fb_hexbits(double v) {
    unsigned char b[8];
    memcpy(b, &v, 8);
    char buf[24];
    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    return buf;
}

// scipy-openblas 0.3.31 Haswell ddot replication (USE64BITINT build): blocks of
// 16 use four 4-lane ymm accumulators with fused multiply-add (vfmadd231pd),
// reduced lo+hi per accumulator then pairwise; the scalar tail multiplies and
// adds WITHOUT fma contraction. Validated 0/3000 mismatches bitwise against
// scipy_ddot_64_ in the bundled DLL on random vectors of lengths 3..40.
inline double openblas_ddot_self(const std::vector<double>& v) {
    size_t n = v.size();
    double acc[4][4] = {};
    size_t n1 = n & ~(size_t)15;
    for (size_t blk = 0; blk < n1; blk += 16)
        for (int vi = 0; vi < 4; ++vi)
            for (int lane = 0; lane < 4; ++lane) {
                double e = v[blk + vi * 4 + lane];
                acc[vi][lane] = std::fma(e, e, acc[vi][lane]);
            }
    double dot = 0.0;
    if (n1) {
        double x[4][2];
        for (int vi = 0; vi < 4; ++vi) {
            x[vi][0] = acc[vi][0] + acc[vi][2];
            x[vi][1] = acc[vi][1] + acc[vi][3];
        }
        double a0 = x[0][0] + x[1][0], a1 = x[0][1] + x[1][1];
        double b0 = x[2][0] + x[3][0], b1 = x[2][1] + x[3][1];
        double c0 = a0 + b0, c1 = a1 + b1;
        dot = c0 + c1;
    }
    for (size_t i = n1; i < n; ++i)
        dot += v[i] * v[i];
    return dot;
}

std::optional<ArcFit> fit_arcs_single(const std::vector<Cplx>& run) {
    int fb_idx = -1;
    if (std::getenv("GR_VF_FB")) {
        static int counter = 0;
        fb_idx = counter++;
        fprintf(stderr, "fb%d n=%zu\n", fb_idx, run.size());
        for (size_t i = 0; i < run.size(); ++i)
            fprintf(stderr, "fb%d_p%zu|%s|%s\n", fb_idx, i,
                    fb_hexbits(run[i].real()).c_str(), fb_hexbits(run[i].imag()).c_str());
    }
    Cplx a = run.front(), b = run.back();
    Cplx chord = b - a;
    // python: array-level abs(complex) - numpy scaling+fma semantics
    bool valid = numpy_cabs(chord) > 1e-8;
    // interior samples in chord coordinates
    std::vector<double> t, h;
    for (size_t i = 1; i + 1 < run.size(); ++i) {
        // python: (runs[:, 1:-1]-a)/np.where(valid, chord, 1) - numpy complex
        // division semantics (division by exactly 1+0j is the identity either way).
        Cplx z = valid ? numpy_cdiv(run[i] - a, chord) : (run[i] - a);
        t.push_back(z.real());
        h.push_back(-z.imag());
    }
    for (double hv : h)
        if (!(hv > 0)) valid = false;
    double hmax = 0;
    for (double hv : h) hmax = std::max(hmax, hv);
    double denom = valid ? hmax : 1.0;
    double u = (std::sqrt(2.0) - 1) / (2 * denom);
    double v = u;
    // np.einsum("ij,ij->i", x, y) row dot product - validated 4000/4000 bitwise
    // against numpy 2.4.4 on this machine. einsum uses
    // double_sum_of_products_contig_contig_outstride0_two compiled at SSE2
    // baseline: TWO lanes, scalar mul+add (no FMA), blocks of 8 chained in
    // reverse within the block, tail chunks of 2 ascending, final acc0+acc1.
    auto einsum_rowdot = [](const std::vector<double>& xs, const std::vector<double>& ys) {
        // count is signed (npy_intp): the tail loop relies on it going negative.
        ptrdiff_t n = (ptrdiff_t)xs.size();
        double acc0 = 0.0, acc1 = 0.0;
        ptrdiff_t pos = 0, remaining = n;
        while (remaining >= 8) {
            acc0 = xs[pos + 6] * ys[pos + 6] + acc0;
            acc1 = xs[pos + 7] * ys[pos + 7] + acc1;
            acc0 = xs[pos + 4] * ys[pos + 4] + acc0;
            acc1 = xs[pos + 5] * ys[pos + 5] + acc1;
            acc0 = xs[pos + 2] * ys[pos + 2] + acc0;
            acc1 = xs[pos + 3] * ys[pos + 3] + acc1;
            acc0 = xs[pos + 0] * ys[pos + 0] + acc0;
            acc1 = xs[pos + 1] * ys[pos + 1] + acc1;
            pos += 8;
            remaining -= 8;
        }
        while (remaining > 0) {
            double x0 = pos < n ? xs[pos] : 0.0, y0 = pos < n ? ys[pos] : 0.0;
            double x1 = pos + 1 < n ? xs[pos + 1] : 0.0, y1 = pos + 1 < n ? ys[pos + 1] : 0.0;
            acc0 = x0 * y0 + acc0;
            acc1 = x1 * y1 + acc1;
            pos += 2;
            remaining -= 2;
        }
        return acc0 + acc1;
    };
    for (int iter = 0; iter < 6; ++iter) {
        // per-sample x,y, residuals, derivatives - elementwise ops are exact per
        // element; only the reductions need numpy ordering.
        size_t m = t.size();
        std::vector<double> xv(m), yv(m), res(m), dxv(m), dyv(m);
        for (size_t s = 0; s < m; ++s) {
            double x = 1 - t[s] + u * h[s];
            double y = t[s] + v * h[s];
            xv[s] = x;
            yv[s] = y;
            res[s] = (1 - x * x - y * y) * 0.5;
            dxv[s] = x * h[s];
            dyv[s] = y * h[s];
        }
        double aa = einsum_rowdot(dxv, dxv);
        double ab = einsum_rowdot(dxv, dyv);
        double bb = einsum_rowdot(dyv, dyv);
        double rr = einsum_rowdot(dxv, res);
        double ss = einsum_rowdot(dyv, res);
        double det = aa * bb - ab * ab;
        if (!(det > 1e-18)) valid = false;
        double dd = valid ? det : 1.0;
        if (valid) {
            u = u + (bb * rr - ab * ss) / dd;
            v = v + (aa * ss - ab * rr) / dd;
        } else {
            u = v = 0;
        }
    }
    if (!(u + v > 0)) valid = false;
    // python: a+chord*(v+1j)/np.where(valid, u+v, 1) - the division is
    // complex-array/real-array, which numpy complex-casts: cdiv semantics, NOT
    // componentwise scalar division.
    Cplx center =
        a + numpy_cdiv(numpy_cmul(chord, v + Cplx(0, 1)), Cplx(valid ? (u + v) : 1.0, 0));
    // final sample positions
    bool xy_nonneg = true;
    std::vector<double> xs(t.size()), ys(t.size());
    for (size_t s = 0; s < t.size(); ++s) {
        xs[s] = 1 - t[s] + u * h[s];
        ys[s] = t[s] + v * h[s];
        if (xs[s] < 0 || ys[s] < 0) xy_nonneg = false;
    }
    if (!xy_nonneg) valid = false;
    std::vector<double> errors(t.size());
    for (size_t s = 0; s < t.size(); ++s) {
        double num = std::abs(xs[s] * xs[s] + ys[s] * ys[s] - 1) * numpy_cabs(chord);
        double den = 2 * std::max(std::hypot(xs[s] - ys[s], xs[s] * u + ys[s] * v), 1e-15);
        errors[s] = num / den;
    }
    if (!valid) return std::nullopt;
    ArcFit out;
    out.sum_sq = openblas_ddot_self(errors);
    out.max_error = 0;
    for (double e : errors)
        out.max_error = std::max(out.max_error, e);
    out.center = center;
    out.x = a - center;
    out.y = b - center;
    if (fb_idx >= 0)
        fprintf(stderr, "fb%d out|%s|%s|%s|%s|%s|%s|%s\n", fb_idx,
                fb_hexbits(out.max_error).c_str(),
                fb_hexbits(center.real()).c_str(), fb_hexbits(center.imag()).c_str(),
                fb_hexbits(out.x.real()).c_str(), fb_hexbits(out.x.imag()).c_str(),
                fb_hexbits(out.y.real()).c_str(), fb_hexbits(out.y.imag()).c_str());
    return out;
}

// radial_arc_error: approximate point-to-ellipse distance using the implicit
// fitted arc. Returns infinity when the basis degenerates or a sample leaves
// the positive quadrant.
double radial_arc_error(Cplx center, Cplx x, Cplx y, const std::vector<Cplx>& points) {
    double det = cross(x, y);
    if (std::abs(det) < 1e-15) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (Cplx point : points) {
        Cplx delta = point - center;
        double u = cross(delta, y) / det;
        double v = cross(x, delta) / det;
        if (u < -1e-9 || v < -1e-9) return std::numeric_limits<double>::infinity();
        double residual = u * u + v * v - 1;
        double gx = 2 * (u * y.imag() - v * x.imag()) / det;
        double gy = 2 * (-u * y.real() + v * x.real()) / det;
        double gradient = std::pow(gx * gx + gy * gy, 0.5);
        if (gradient < 1e-15) return std::numeric_limits<double>::infinity();
        worst = std::max(worst, std::abs(residual) / gradient);
    }
    return worst;
}

// ellipse_fit_error: same implicit-distance approximation for an arbitrary
// angular run (no quadrant rejection).
double ellipse_fit_error(Cplx center, Cplx x, Cplx y, const std::vector<Cplx>& points) {
    double det = cross(x, y);
    if (std::abs(det) < 1e-15) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (Cplx point : points) {
        Cplx delta = point - center;
        double u = cross(delta, y) / det;
        double v = cross(x, delta) / det;
        double residual = u * u + v * v - 1;
        double gx = 2 * (u * y.imag() - v * x.imag()) / det;
        double gy = 2 * (-u * y.real() + v * x.real()) / det;
        double gradient = std::pow(gx * gx + gy * gy, 0.5);
        if (gradient < 1e-15) return std::numeric_limits<double>::infinity();
        worst = std::max(worst, std::abs(residual) / gradient);
    }
    return worst;
}

namespace {

struct ArcModel {
    double error;
    Piece part;
    std::vector<Cplx> replacement;
    std::vector<Cplx> probes;
};

// arc_models generator collected into vector
std::vector<ArcModel> arc_models(const std::vector<Cplx>& run, bool convex, double tolerance) {
    std::vector<ArcModel> out;
    Cplx a = run.front(), b = run.back();
    Cplx chord = b - a;
    if (std::abs(chord) < 1e-8) return out;
    if (convex && run.size() >= 6) {
        auto whole_fit = ellipse_fit(run);
        if (whole_fit) {
            Cplx origin = whole_fit->origin, ex = whole_fit->x, ey = whole_fit->y;
            Cplx center = origin + (ex + ey) / 2.0;
            Cplx ux = ex / 2.0, uy = ey / 2.0;
            double error = ellipse_fit_error(center, ux, uy, run);
            if (error <= std::max(tolerance, 0.005 * std::max(std::abs(ux), std::abs(uy)))) {
                ArcModel m;
                m.error = error;
                m.part = *whole_fit;
                m.probes = {center};
                out.push_back(m);
            }
        }
    }
    std::vector<Cplx> samples;
    for (size_t i = 1; i + 1 < run.size(); ++i) samples.push_back((run[i] - a) / chord);
    for (Cplx p : samples)
        if (!(p.real() > 0 && p.real() < 1)) return out;
    std::vector<Cplx> mids;
    for (size_t i = 0; i + 1 < run.size(); ++i)
        mids.push_back(((run[i] + run[i + 1]) / 2.0 - a) / chord);

    std::set<std::tuple<double, double, double, double, double, double>> seen;
    for (int orient = 0; orient < 2; ++orient) {
        std::vector<Cplx> oriented = run;
        if (orient == 1) std::reverse(oriented.begin(), oriented.end());
        auto fit = fit_arcs_single(oriented);
        if (fit) {
            double error = fit->max_error;
            Cplx center = fit->center, x = fit->x, y = fit->y;
            double limit = std::max(tolerance, 0.005 * (std::abs(x) + std::abs(y)) / 2);
            if (oriented[0] != run[0]) std::swap(x, y);
            if (error <= limit) {
                std::vector<Cplx> midpoints;
                for (size_t mi = 0; mi + 1 < run.size(); ++mi)
                    midpoints.push_back((run[mi] + run[mi + 1]) / 2.0);
                if (radial_arc_error(center, x, y, midpoints) <= 2.5 * tolerance) {
                    auto rnd = [](double v) { return std::round(v * 1e9) / 1e9; };
                    auto key = std::make_tuple(rnd(center.real()), rnd(center.imag()), rnd(x.real()), rnd(x.imag()), rnd(y.real()), rnd(y.imag()));
                    if (!seen.count(key)) {
                        seen.insert(key);
                        if (convex) {
                            ArcModel whole;
                            whole.error = error;
                            whole.part = {"full-circle", center - x - y, 2.0 * x, 2.0 * y};
                            whole.probes = {center};
                            out.push_back(whole);
                            ArcModel m;
                            m.error = error;
                            m.part = {"quarter-circle", center + x + y, -x, -y};
                            m.probes = {center, center + x / 2.0, center + y / 2.0, (a + b) / 2.0};
                            out.push_back(m);
                            // shell fallback
                            ArcModel shell;
                            shell.error = error;
                            shell.part = {"quarter-circle-outline", center + x + y, -x, -y};
                            for (int i = 0; i < 7; ++i) {
                                double tt = i * (PI / 2) / 6;
                                shell.replacement.push_back(center + 0.9 * (x * std::cos(tt) + y * std::sin(tt)));
                            }
                            for (int i = 0; i < 13; ++i) {
                                double tt = i * (PI / 2) / 12;
                                shell.probes.push_back(center + 0.95 * (x * std::cos(tt) + y * std::sin(tt)));
                            }
                            out.push_back(shell);
                        } else {
                            Cplx ux = x, uy = y;
                            // python x,y are numpy complex128 scalars - x/0.9
                            // is numpy cdiv reciprocal multiplication.
                            x = numpy_cdiv(x, Cplx(0.9, 0));
                            y = numpy_cdiv(y, Cplx(0.9, 0));
                            ArcModel m;
                            m.error = error;
                            m.part = {"quarter-circle-outline", center + x + y, -x, -y};
                            double tangent = std::sqrt(2.0) - 1;
                            m.replacement = {a + tangent * uy, b + tangent * ux};
                            for (int i = 0; i < 13; ++i) {
                                double tt = i * (PI / 2) / 12;
                                m.probes.push_back(center + x * std::cos(tt) + y * std::sin(tt));
                            }
                            out.push_back(m);
                        }
                    }
                }
            }
        }
    }

    std::vector<double> angles = convex ? std::vector<double>{45, 60, 75, 90} : std::vector<double>{45};
    for (double angle : angles) {
        double s = std::sin(angle * PI / 180), c = std::cos(angle * PI / 180);
        std::vector<double> profile;
        for (Cplx p : samples) {
            // python scalar **2 is libm pow, bitwise distinct from x*x
            double q = (2 * p.real() - 1) * s;
            double inner = 1 - std::pow(q, 2.0);
            profile.push_back(std::sqrt(std::max(0.0, inner)) - c);
        }
        // python sum() over generators - CPython 3.12+ Neumaier compensation
        std::vector<double> sq(profile.size()), sc(profile.size());
        for (size_t i = 0; i < profile.size(); ++i) {
            sq[i] = profile[i] * profile[i];
            sc[i] = profile[i] * samples[i].imag();
        }
        double weight = pysum(sq);
        if (weight < 1e-12) continue;
        double scale = -pysum(sc) / weight;
        double maxerr = 0;
        for (size_t i = 0; i < profile.size(); ++i)
            maxerr = std::max(maxerr, std::abs(profile[i] * scale + samples[i].imag()));
        double error = maxerr * std::abs(chord);
        if (error > tolerance || (scale > 0) != convex || std::abs(scale) < 1e-8) continue;
        bool bulge = false;
        for (Cplx p : mids) {
            double q = (2 * p.real() - 1) * s;
            double inner = 1 - std::pow(q, 2.0);
            double f = std::sqrt(std::max(0.0, inner)) - c;
            if (std::abs((f * scale + p.imag())) * std::abs(chord) > 2 * tolerance) {
                bulge = true;
                break;
            }
        }
        if (bulge) continue;
        Cplx x = chord / (2 * s);
        Cplx y = Cplx(0, 1) * chord * scale;
        Cplx center = (a + b) / 2.0 + c * y;
        Cplx u = a - center, vv = b - center;
        if (angle != 45) {
            ArcModel m;
            m.error = error;
            m.part = {"full-circle", center - x - y, 2.0 * x, 2.0 * y};
            m.probes = {center};
            out.push_back(m);
        } else if (convex) {
            ArcModel m;
            m.error = error;
            m.part = {"quarter-circle", center + u + vv, -u, -vv};
            m.probes = {center, center + u / 2.0, center + vv / 2.0, (a + b) / 2.0};
            out.push_back(m);
        } else {
            x = u / 0.9;
            y = vv / 0.9;
            ArcModel m;
            m.error = error;
            m.part = {"quarter-circle-outline", center + x + y, -x, -y};
            double tangent = std::sqrt(2.0) - 1;
            m.replacement = {a + tangent * vv, b + tangent * u};
            for (int i = 0; i < 13; ++i) {
                double tt = i * (PI / 2) / 12;
                m.probes.push_back(center + x * std::cos(tt) + y * std::sin(tt));
            }
            out.push_back(m);
        }
    }
    return out;
}

// ellipse_boundary_intrusion: approximate worst physical boundary intrusion
// into a whole ellipse (numpy-vectorized original replicated per-edge).
double ellipse_boundary_intrusion(const Piece& part, const Edges& edges) {
    Cplx origin = part.origin, x = part.x, y = part.y;
    double det = cross(x, y);
    if (std::abs(det) < 1e-10) return std::numeric_limits<double>::infinity();
    double min_radius = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < edges.a.size(); ++i) {
        Cplx za = edges.a[i] - origin, zb = edges.b[i] - origin;
        double px = cross(za, y) / det - 0.5, py = cross(x, za) / det - 0.5;
        double qx = cross(zb, y) / det - 0.5, qy = cross(x, zb) / det - 0.5;
        double dx = qx - px, dy = qy - py;
        double length = dx * dx + dy * dy;
        double t = 0.0;
        if (length > 1e-12) {
            double pd = px * dx + py * dy;
            t = std::min(1.0, std::max(0.0, -pd / length));
        }
        double cx = px + t * dx, cy = py + t * dy;
        double radius = std::sqrt(cx * cx + cy * cy);
        min_radius = std::min(min_radius, radius);
    }
    double diameter = std::max(std::abs(x), std::abs(y));
    return std::max(0.0, (0.5 - min_radius) * diameter);
}

bool clears_boundary(const Piece& part, const std::vector<Cplx>& boundary, size_t start, size_t end) {
    Cplx x = part.x, y = part.y;
    double det = cross(x, y);
    std::vector<char> inside(boundary.size(), 0);
    for (size_t i = 0; i < boundary.size(); ++i) {
        Cplx delta = boundary[i] - part.origin;
        double u = cross(delta, y) / det;
        double v = cross(x, delta) / det;
        bool in;
        if (part.name == "full-circle") {
            in = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) < 0.25 - 1e-9;
        } else {
            double radius = (1 - u) * (1 - u) + (1 - v) * (1 - v);
            in = (u < 1) && (v < 1) && (radius < 1 - 1e-9);
            if (part.name == "quarter-circle-outline") in = in && (radius > 0.81);
        }
        inside[i] = in;
    }
    for (size_t i = start; i <= end && i < boundary.size(); ++i) inside[i] = 0;
    for (char c : inside)
        if (c) return false;
    return true;
}

// fit_loop: dynamic programming over boundary runs
std::pair<std::vector<Piece>, std::vector<Cplx>> fit_loop(
    const std::vector<Cplx>& p, const std::vector<Cplx>& boundary, size_t offset,
    const Edges& edges, bool evenodd, double tolerance, const Edges* validation_edges = nullptr) {
    size_t n = p.size();
    std::vector<std::pair<long long, double>> scores(n, {0, 0.0});
    std::map<size_t, std::tuple<size_t, Piece, std::vector<Cplx>>> choices;

    for (long long i = (long long)n - 2; i >= 0; --i) {
        scores[i] = scores[i + 1];
        if (i + 3 >= (long long)n) continue;
        bool convex = cross(p[i + 1] - p[i], p[i + 2] - p[i + 1]) > 0;
        int minimum = convex ? 3 : 5;
        for (size_t j = i + 2; j < std::min(n, (size_t)(i + 65)); ++j) {
            double turn = cross(p[j - 1] - p[j - 2], p[j] - p[j - 1]);
            if ((turn > 0) != convex || std::abs(turn) < 1e-10) break;
            if ((long long)(j - i) < minimum) continue;
            long long savings = scores[j].first + (long long)(j - i) - minimum + 3;
            if (savings < scores[i].first) continue;
            std::vector<Cplx> run(p.begin() + i, p.begin() + j + 1);
            auto fits = arc_models(run, convex, tolerance);
            // python sorted(key=(error, name != "full-circle")) - stable, so
            // equal keys keep generator emission order.
            std::stable_sort(fits.begin(), fits.end(), [](const ArcModel& a, const ArcModel& b) {
                if (a.error != b.error) return a.error < b.error;
                bool af = a.part.name != "full-circle", bf = b.part.name != "full-circle";
                return af < bf;
            });
            for (const auto& fit : fits) {
                long long object_savings = savings - 2 - std::max(0LL, (long long)fit.replacement.size() - 2);
                std::pair<long long, double> score = {object_savings, scores[j].second - fit.error};
                if (score <= scores[i]) break;
                if (!clears_boundary(fit.part, boundary, 2 * (offset + i), 2 * (offset + j))) continue;
                const Edges& intrusion_edges = validation_edges ? *validation_edges : edges;
                if (fit.part.name == "full-circle" &&
                    ellipse_boundary_intrusion(fit.part, intrusion_edges) > 2 * tolerance) continue;
                auto counts = winding(fit.probes, edges);
                bool pass = true;
                for (int cnt : counts) {
                    bool ok = evenodd ? (cnt % 2 != 0) : (cnt != 0);
                    if (!ok) { pass = false; break; }
                }
                if (!pass) continue;
                scores[i] = score;
                choices[i] = {j, fit.part, fit.replacement};
                break;
            }
        }
    }

    std::vector<Piece> parts;
    std::vector<Cplx> remainder;
    size_t i = 0;
    while (i < n) {
        remainder.push_back(p[i]);
        auto it = choices.find(i);
        if (it != choices.end()) {
            size_t start = i;
            auto [j, part, replacement] = it->second;
            i = j;
            parts.push_back(part);
            for (Cplx r : replacement) remainder.push_back(r);
            if (part.name == "quarter-circle-outline" && replacement.size() == 7) {
                Cplx center = part.origin + part.x + part.y;
                Cplx ux = -part.x, uy = -part.y;
                for (double scale : {0.9, 0.81}) {
                    Cplx sx = scale * ux, sy = scale * uy;
                    Piece shell{part.name, center + sx + sy, -sx, -sy};
                    std::vector<Cplx> probes;
                    for (int k = 0; k < 13; ++k) {
                        double tt = k * (PI / 2) / 12;
                        probes.push_back(center + 0.95 * (sx * std::cos(tt) + sy * std::sin(tt)));
                    }
                    auto counts = winding(probes, edges);
                    bool pass = true;
                    for (int cnt : counts) {
                        bool ok = evenodd ? (cnt % 2 != 0) : (cnt != 0);
                        if (!ok) { pass = false; break; }
                    }
                    if (!clears_boundary(shell, boundary, 2 * (offset + start), 2 * (offset + i)) || !pass)
                        break;
                    parts.push_back(shell);
                }
            }
        } else {
            ++i;
        }
    }
    if (remainder.size() < 3) return {{}, p};
    return {parts, remainder};
}

}  // namespace

// debug/test access to the internal arc_models (harness use only)
std::vector<std::tuple<double, Piece>> arc_models_debug(const std::vector<Cplx>& run, bool convex,
                                                        double tolerance) {
    std::vector<std::tuple<double, Piece>> out;
    for (const ArcModel& m : arc_models(run, convex, tolerance)) out.emplace_back(m.error, m.part);
    return out;
}

// effective_fill_contours: drop nested nonzero contours that do not change
// the visible fill.
std::vector<std::vector<Cplx>> effective_fill_contours(const std::vector<std::vector<Cplx>>& loops, bool evenodd) {
    if (evenodd) return loops;
    std::vector<std::vector<Cplx>> effective;
    for (size_t li = 0; li < loops.size(); ++li) {
        const auto& loop = loops[li];
        std::vector<std::vector<Cplx>> others;
        for (size_t k = 0; k < loops.size(); ++k)
            if (k != li) others.push_back(loops[k]);
        // Inertness requires full nesting: every vertex must read inside
        // before the contour may be dropped (conservative when contours cross).
        std::vector<int> counts(loop.size(), 0);
        if (!others.empty()) {
            Edges other_edges = segments(others);
            counts = winding(loop, other_edges);
        }
        int sign = area(loop) > 0 ? 1 : -1;
        bool inert = true;
        for (int c : counts) {
            if (c == 0 || (c + sign) == 0) {
                inert = false;
                break;
            }
        }
        Edges own_edges = segments({loop});
        bool contains_child = false;
        for (const auto& other : others) {
            if (winding({other[0]}, own_edges)[0]) {
                contains_child = true;
                break;
            }
        }
        if (contains_child || !inert)
            effective.push_back(loop);
    }
    return effective;
}

// fill_boundaries: orient contours that actually bound the filled region.
std::vector<std::vector<Cplx>> fill_boundaries(const std::vector<std::vector<Cplx>>& loops, bool evenodd) {
    std::vector<std::vector<Cplx>> borders;
    auto effective = effective_fill_contours(loops, evenodd);
    for (size_t li = 0; li < effective.size(); ++li) {
        const auto& loop = effective[li];
        std::vector<std::vector<Cplx>> others;
        for (size_t k = 0; k < effective.size(); ++k)
            if (k != li) others.push_back(effective[k]);
        // A probe landing exactly on a shared tangent or touch point reads
        // zero although the contour is nested, so spread the probes and trust
        // the first nonzero reading before concluding anything.
        int outside = 0;
        if (!others.empty()) {
            Edges other_edges = segments(others);
            std::vector<Cplx> probes;
            size_t step = std::max<size_t>(1, loop.size() / 7);
            for (size_t pi = 0; pi < loop.size() && probes.size() < 7; pi += step)
                probes.push_back(loop[pi]);
            auto counts = winding(probes, other_edges);
            for (int c : counts) {
                if (c != 0) {
                    outside = c;
                    break;
                }
            }
        }
        int sign = area(loop) > 0 ? 1 : -1;
        bool hole = evenodd ? (outside % 2 != 0) : (outside != 0);
        if ((sign > 0) == hole) {
            borders.push_back(std::vector<Cplx>(loop.rbegin(), loop.rend()));
        } else {
            borders.push_back(loop);
        }
    }
    return borders;
}

// flatten_arrangement: resolve overlapping or self-crossing contours into
// simple non-crossing rings via planar arrangement noding (GEOS).
std::vector<std::vector<Cplx>> flatten_arrangement(const std::vector<std::vector<Cplx>>& loops, bool evenodd) {
    if (const char* ap = std::getenv("GR_ARRPROBE")) {
        FILE* af = std::fopen(ap, "a");
        std::fprintf(af, "flatten_arrangement nloops=%zu evenodd=%s\n", loops.size(), evenodd ? "True" : "False");
        for (size_t li = 0; li < loops.size(); ++li) {
            std::fprintf(af, " loop %zu len %zu\n", li, loops[li].size());
            for (Cplx p : loops[li]) {
                unsigned char b[8];
                std::memcpy(b, &p, 8);
                double re = p.real(), im = p.imag();
                std::memcpy(b, &re, 8);
                std::fprintf(af, "  ");
                for (int i = 0; i < 8; i++) std::fprintf(af, "%02x", b[i]);
                std::memcpy(b, &im, 8);
                std::fprintf(af, " ");
                for (int i = 0; i < 8; i++) std::fprintf(af, "%02x", b[i]);
                std::fprintf(af, "\n");
            }
        }
        std::fclose(af);
    }
    using gr::geos::Geom;
    std::vector<Geom> linestorage;
    std::vector<gr::geos::GeometryPtr> lines;
    for (const auto& loop : loops) {
        std::vector<std::pair<double, double>> ring;
        ring.reserve(loop.size() + 1);
        for (Cplx p : loop) ring.emplace_back(p.real(), p.imag());
        if (ring.size() > 2) {
            if (ring.front() != ring.back()) ring.push_back(ring.front());
            linestorage.push_back(gr::geos::create_linestring(ring));
            lines.push_back(linestorage.back().get());
        }
    }
    if (lines.empty()) throw std::runtime_error("Empty contours");
    Geom merged = gr::geos::unary_union(lines);
    // ops.polygonize: iterate merged parts (MultiLineString) or wrap a single
    // LineString, then polygonize the collection.
    std::vector<Geom> partstorage;
    std::vector<gr::geos::GeometryPtr> polylines;
    int mtype = gr::geos::type_id(merged.get());
    if (mtype == gr::geos::TYPE_GEOMETRYCOLLECTION || mtype == 5 || mtype == 4) {
        int n = gr::geos::api().GetNumGeometries_r(gr::geos::context(), merged.get());
        for (int i = 0; i < n; ++i) {
            const void* part = gr::geos::api().GetGeometryN_r(gr::geos::context(), merged.get(), i);
            if (part) polylines.push_back(const_cast<gr::geos::GeometryPtr>(part));
        }
    } else if (merged) {
        polylines.push_back(merged.get());
    }
    Geom faces_coll = gr::geos::polygonize(polylines);
    int nfaces = faces_coll ? gr::geos::api().GetNumGeometries_r(gr::geos::context(), faces_coll.get()) : 0;
    if (nfaces <= 0) throw std::runtime_error("Arrangement encloses no area");
    Edges edges = segments(loops);
    std::vector<Geom> keptstorage;
    std::vector<gr::geos::GeometryPtr> kept;
    for (int i = 0; i < nfaces; ++i) {
        const void* face = gr::geos::api().GetGeometryN_r(gr::geos::context(), faces_coll.get(), i);
        if (!face) continue;
        Geom probe = gr::geos::point_on_surface(const_cast<gr::geos::GeometryPtr>(face));
        double px = 0, py = 0;
        gr::geos::api().GeomGetX_r(gr::geos::context(), probe.get(), &px);
        gr::geos::api().GeomGetY_r(gr::geos::context(), probe.get(), &py);
        int count = winding({Cplx(px, py)}, edges)[0];
        bool inside = evenodd ? (count % 2 != 0) : (count != 0);
        if (inside) {
            keptstorage.push_back(gr::geos::Geom(gr::geos::clone(const_cast<gr::geos::GeometryPtr>(face))));
            kept.push_back(keptstorage.back().get());
        }
    }
    if (kept.empty()) throw std::runtime_error("Arrangement is entirely outside the fill");
    Geom region = gr::geos::unary_union(kept);
    // Snap coordinates to a grid far finer than any feature but far coarser
    // than float noise, killing keyhole hair-gap duplicates.
    double xmin = 0, xmax = 0, ymin = 0, ymax = 0;
    bool first = true;
    for (const auto& loop : loops)
        for (Cplx p : loop) {
            if (first) {
                xmin = xmax = p.real();
                ymin = ymax = p.imag();
                first = false;
            } else {
                xmin = std::min(xmin, p.real());
                xmax = std::max(xmax, p.real());
                ymin = std::min(ymin, p.imag());
                ymax = std::max(ymax, p.imag());
            }
        }
    double span = std::max({xmax - xmin, ymax - ymin, 1e-9});
    double grid = span * 1e-7;
    // python round(): half-to-even integer rounding - std::nearbyint under the
    // default FP environment rounds half to even.
    auto pyround = [](double v) { return std::nearbyint(v); };
    std::vector<std::vector<Cplx>> rings;
    auto extract = [&](const void* polygon) {
        auto snap_ring = [&](const void* ring) {
            auto coords = gr::geos::ring_coords(ring);
            if (coords.empty()) return;
            std::vector<Cplx> snapped;
            for (size_t ci = 0; ci + 1 < coords.size(); ++ci)  // [:-1]
                snapped.emplace_back(pyround(coords[ci].first / grid) * grid,
                                     pyround(coords[ci].second / grid) * grid);
            std::vector<Cplx> points;
            for (size_t i = 0; i < snapped.size(); ++i) {
                // python: p != snapped[i-1] - i-1 wraps to the last element at i=0
                Cplx prev = snapped[(i + snapped.size() - 1) % snapped.size()];
                if (snapped[i] != prev) points.push_back(snapped[i]);
            }
            if (points.size() > 2) rings.push_back(points);
        };
        const void* ext = gr::geos::api().GetExteriorRing_r(gr::geos::context(),
                                                            const_cast<gr::geos::GeometryPtr>(polygon));
        snap_ring(ext);
        int nholes = gr::geos::api().GetNumInteriorRings_r(gr::geos::context(),
                                                           const_cast<gr::geos::GeometryPtr>(polygon));
        for (int h = 0; h < nholes; ++h) {
            const void* hole = gr::geos::api().GetInteriorRingN_r(gr::geos::context(),
                                                                  const_cast<gr::geos::GeometryPtr>(polygon), h);
            snap_ring(hole);
        }
    };
    int rtype = gr::geos::type_id(region.get());
    if (rtype == gr::geos::TYPE_POLYGON) {
        extract(region.get());
    } else {
        int n = gr::geos::api().GetNumGeometries_r(gr::geos::context(), region.get());
        for (int i = 0; i < n; ++i) {
            const void* part = gr::geos::api().GetGeometryN_r(gr::geos::context(), region.get(), i);
            if (!part) continue;
            if (gr::geos::type_id(const_cast<gr::geos::GeometryPtr>(part)) != gr::geos::TYPE_POLYGON ||
                gr::geos::is_empty(const_cast<gr::geos::GeometryPtr>(part)))
                continue;
            extract(part);
        }
    }
    if (rings.empty()) throw std::runtime_error("Arrangement produced no boundary rings");
    if (const char* ao = std::getenv("GR_ARROUT")) {
        FILE* af = std::fopen(ao, "a");
        std::fprintf(af, "arrout nrings=%zu\n", rings.size());
        for (size_t ri = 0; ri < rings.size(); ++ri) {
            std::fprintf(af, " ring %zu len %zu\n", ri, rings[ri].size());
            for (Cplx p : rings[ri]) {
                unsigned char b[8];
                double re = p.real(), im = p.imag();
                std::memcpy(b, &re, 8);
                std::fprintf(af, "  ");
                for (int i = 0; i < 8; i++) std::fprintf(af, "%02x", b[i]);
                std::memcpy(b, &im, 8);
                std::fprintf(af, " ");
                for (int i = 0; i < 8; i++) std::fprintf(af, "%02x", b[i]);
                std::fprintf(af, "\n");
            }
        }
        std::fclose(af);
    }
    return rings;
}

CurvedMeshResult curved_mesh(const std::vector<std::vector<Cplx>>& contours, bool evenodd, double tolerance,
                             const std::vector<std::vector<Cplx>>& validation_contours) {
    GR_PROF_SCOPE("curved_mesh");
    std::vector<std::vector<Cplx>> loops;
    for (const auto& contour : contours) {
        std::vector<Cplx> loop;
        for (size_t i = 0; i < contour.size(); ++i) {
            if (std::abs(contour[i] - at(contour, (long long)i - 1)) > 1e-7)
                loop.push_back(contour[i]);
        }
        if (loop.size() < 3) throw std::runtime_error("Degenerate contour");
        loops.push_back(loop);
    }
    size_t total = 0;
    for (const auto& l : loops) total += l.size();
    if (total > 4096) throw std::runtime_error("Too many contour points");

    std::vector<std::vector<Cplx>> borders = fill_boundaries(loops, evenodd);
    if (borders.empty()) throw std::runtime_error("Empty fill");

    // boundary: every vertex plus edge midpoints, per-border order
    std::vector<Cplx> boundary;
    for (const auto& p : borders)
        for (size_t i = 0; i < p.size(); ++i) {
            Cplx a = p[i];
            boundary.push_back(a);
            boundary.push_back((a + p[(i + 1) % p.size()]) / 2.0);
        }

    CurvedMeshResult result;
    Edges edges = segments(borders);
    Edges validation_edges;
    const Edges* validation_ptr = nullptr;
    if (!validation_contours.empty()) {
        validation_edges = segments(fill_boundaries(validation_contours, evenodd));
        validation_ptr = &validation_edges;
    }
    size_t offset = 0;
    std::vector<std::vector<Cplx>> outlines;
    for (const auto& p : borders) {
        auto [parts, remainder] = fit_loop(p, boundary, offset, edges, evenodd, tolerance, validation_ptr);
        for (const auto& part : parts) result.curves.push_back(part);
        outlines.push_back(remainder);
        offset += p.size();
    }
    result.triangles = mesh(outlines, evenodd);
    if (const char* mp = std::getenv("GR_MESHPROBE")) {
        FILE* mf = std::fopen(mp, "a");
        std::fprintf(mf, "meshout ntri=%zu\n", result.triangles.size());
        for (auto& t : result.triangles) {
            for (Cplx p : t) {
                unsigned char b[8];
                double re = p.real(), im = p.imag();
                std::memcpy(b, &re, 8);
                std::fprintf(mf, "  ");
                for (int i = 0; i < 8; i++) std::fprintf(mf, "%02x", b[i]);
                std::memcpy(b, &im, 8);
                std::fprintf(mf, " ");
                for (int i = 0; i < 8; i++) std::fprintf(mf, "%02x", b[i]);
                std::fprintf(mf, "\n");
            }
        }
        std::fclose(mf);
    }
    if (const char* cp = std::getenv("GR_CMPROBE")) {
        FILE* cf = std::fopen(cp, "a");
        std::fprintf(cf, "cmparts n=%zu\n", result.curves.size());
        for (const auto& pc : result.curves) {
            std::fprintf(cf, " part %s ", pc.name.c_str());
            unsigned char b[8];
            for (Cplx v : {pc.origin, pc.x, pc.y}) {
                double re = v.real(), im = v.imag();
                std::memcpy(b, &re, 8);
                for (int i = 0; i < 8; i++) std::fprintf(cf, "%02x", b[i]);
                std::fprintf(cf, ",");
                std::memcpy(b, &im, 8);
                for (int i = 0; i < 8; i++) std::fprintf(cf, "%02x", b[i]);
                std::fprintf(cf, " ");
            }
            std::fprintf(cf, "\n");
        }
        std::fclose(cf);
    }
    if (std::getenv("GR_VF_MESH")) {
        static int mesh_index = 0;
        auto hexbits = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        int si = mesh_index++;
        fprintf(stderr, "mesh%d ncurves=%zu ntri=%zu\n", si, result.curves.size(), result.triangles.size());
        for (size_t i = 0; i < result.curves.size(); ++i) {
            const auto& p = result.curves[i];
            fprintf(stderr, "mesh%d_%zu|%s|%s|%s|%s|%s|%s|%s\n", si, i, p.name.c_str(),
                    hexbits(p.origin.real()).c_str(), hexbits(p.origin.imag()).c_str(),
                    hexbits(p.x.real()).c_str(), hexbits(p.x.imag()).c_str(),
                    hexbits(p.y.real()).c_str(), hexbits(p.y.imag()).c_str());
        }
        for (size_t i = 0; i < result.triangles.size(); ++i) {
            const auto& t = result.triangles[i];
            fprintf(stderr, "mesh%d_tri%zu", si, i);
            for (int k = 0; k < 3; ++k)
                fprintf(stderr, "|%s,%s", hexbits(t[k].real()).c_str(), hexbits(t[k].imag()).c_str());
            fprintf(stderr, "\n");
        }
    }
    return result;
}

}  // namespace gr::vf
