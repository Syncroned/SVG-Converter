#include "vectorfit/fit/overlap_fit.hpp"
#include "vectorfit/fit/shape_fit.hpp"
#include "exact/xss_argsort.hpp"
#include "exact/lapack_bind.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <tuple>
#include <map>
#include <set>

namespace gr::vf {

namespace {

constexpr double PI = 3.14159265358979323846;

inline Cplx at(const std::vector<Cplx>& v, long long i) {
    long long n = (long long)v.size();
    return v[((i % n) + n) % n];
}

// 2x2 symmetric eigen decomposition, ascending eigenvalues.
// Returns false on degenerate input.
inline bool eigh2(double a, double b, double c, double& l1, double& l2,
                  double& v1x, double& v1y, double& v2x, double& v2y) {
    double trace = a + c;
    double disc = std::sqrt(std::max(0.0, (a - c) * (a - c) / 4.0 + b * b));
    l1 = trace / 2 - disc;
    l2 = trace / 2 + disc;
    auto eigvec = [&](double lambda, double& vx, double& vy) {
        if (std::abs(b) > 1e-300) {
            vx = lambda - c;
            vy = b;
        } else {
            if (a == lambda) { vx = 1; vy = 0; }
            else { vx = 0; vy = 1; }
        }
        double len = std::sqrt(vx * vx + vy * vy);
        if (len == 0) { vx = 1; vy = 0; return; }
        vx /= len;
        vy /= len;
    };
    eigvec(l1, v1x, v1y);
    eigvec(l2, v2x, v2y);
    return true;
}

}  // namespace

// python's fit_arcs batch rows are fully independent per row (every numpy
// operation is elementwise or per-row), so the batched driver is exactly a
// loop over the validated single-run replication. The previous hand-written
// batch implementation here diverged in ulps: naive serial dots instead of
// einsum row ordering, std::complex division instead of numpy_cdiv, std::abs
// instead of numpy_cabs.
std::vector<BatchArcFit> fit_arcs(const std::vector<std::vector<Cplx>>& runs) {
    std::vector<BatchArcFit> out;
    for (size_t r = 0; r < runs.size(); ++r) {
        auto fit = fit_arcs_single(runs[r]);
        if (!fit) continue;
        BatchArcFit bf;
        bf.index = r;
        bf.sum_sq = fit->sum_sq;
        bf.max_error = fit->max_error;
        bf.center = fit->center;
        bf.x = fit->x;
        bf.y = fit->y;
        out.push_back(bf);
    }
    return out;
}

std::vector<Cplx> arc_points(const std::vector<std::array<Cplx, 3>>& arcs, int steps) {
    std::vector<Cplx> out;
    for (const auto& [center, x, y] : arcs) {
        for (int i = 0; i < steps; ++i) {
            double t = i * PI / (2 * steps);
            out.push_back(center + x * std::cos(t) + y * std::sin(t));
        }
    }
    return out;
}

double deviation(const std::vector<Cplx>& points, const std::vector<Cplx>& polygon) {
    // exact replication of python deviation():
    //   d = roll(polygon,-1)-polygon; good = abs(d) > 1e-10
    //   delta = points[:,None]-polygon[good]
    //   abs(delta - d*clip((delta/d).real,0,1)).min(axis=1).max()
    // abs() of complex arrays is numpy's SIMD scaled-fma flavor (numpy_cabs);
    // complex division is numpy_cdiv (Smith); complex*real is plain per
    // component. min/max are exact comparisons.
    size_t n = polygon.size();
    std::vector<Cplx> d, base;
    for (size_t i = 0; i < n; ++i) {
        Cplx edge = polygon[(i + 1) % n] - polygon[i];
        if (numpy_cabs(edge) > 1e-10) {
            d.push_back(edge);
            base.push_back(polygon[i]);
        }
    }
    double worst = -std::numeric_limits<double>::infinity();
    for (Cplx p : points) {
        double best = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < d.size(); ++i) {
            Cplx delta = p - base[i];
            double u = numpy_cdiv(delta, d[i]).real();
            u = std::min(1.0, std::max(0.0, u));
            Cplx edge_scaled(d[i].real() * u, d[i].imag() * u);
            best = std::min(best, numpy_cabs(delta - edge_scaled));
        }
        worst = std::max(worst, best);
    }
    return worst;
}

namespace {

// sample_loop exact replication:
//   steps = roll(p,-1)-p; xy = column_stack(re,im)
//   values, axes = eigh(xy.T @ xy)   [lapackbind bit-exact]
//   lengths = norm((xy @ axes)/sqrt(values), axis=1)  [naive rows, validated]
//   s = [0, cumsum(lengths)]  [sequential, validated]
//   interp(arange(count)*s[-1]/count, s, [p, p0])  [compiled_base.c exact]
std::optional<std::vector<Cplx>> sample_loop(const std::vector<Cplx>& loop, int count = 48) {
    std::vector<Cplx> p = loop;
    if (area(p) <= 0) std::reverse(p.begin(), p.end());
    size_t n = p.size();

    // xy row-major n x 2
    std::vector<double> xy(2 * n);
    for (size_t i = 0; i < n; ++i) {
        Cplx step = p[(i + 1) % n] - p[i];
        xy[2 * i] = step.real();
        xy[2 * i + 1] = step.imag();
    }
    // gram = xy.T @ xy via dgemm binding. xy.T contiguous row-major 2 x n
    // memory layout: [all x-components, all y-components].
    std::vector<double> xyT(2 * n);
    for (size_t i = 0; i < n; ++i) {
        xyT[i] = xy[2 * i];
        xyT[n + i] = xy[2 * i + 1];
    }
    double gram[4];
    if (!lapackbind::matmul(xyT.data(), xy.data(), gram, 2, (int64_t)n, 2)) return std::nullopt;
    // eigh via dsyevd binding; axes row-major, eigenvector j in column j
    double w[2], axes[4];
    if (!lapackbind::eigh(gram, w, axes, 2)) return std::nullopt;
    if (w[0] <= 1e-10) return std::nullopt;
    // xy @ axes via dgemm binding
    std::vector<double> mm(2 * n);
    if (!lapackbind::matmul(xy.data(), axes, mm.data(), (int64_t)n, 2, 2)) return std::nullopt;
    double s0 = std::sqrt(w[0]), s1 = std::sqrt(w[1]);
    std::vector<double> lengths(n);
    for (size_t i = 0; i < n; ++i) {
        double n1 = mm[2 * i] / s0;
        double n2 = mm[2 * i + 1] / s1;
        lengths[i] = std::sqrt(n1 * n1 + n2 * n2);
    }
    std::vector<double> s(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) s[i + 1] = s[i] + lengths[i];
    // fp sequence: [p, p0]
    std::vector<Cplx> fp = p;
    fp.push_back(p[0]);
    // np.interp exact replication (compiled_base.c arr_interp_complex):
    // per-query slopes (same arithmetic as precalculated), reciprocal-
    // multiply slope, per-component lerp.
    size_t lenxp = s.size();
    std::vector<Cplx> out;
    double total = s[n];
    for (int k = 0; k < count; ++k) {
        double x = (double)k * total / count;
        // binary_search_with_guess result is path-independent: the unique j
        // with s[j] <= x < s[j+1], -1 below, lenxp above, lenxp-1 at the end
        long long j;
        if (x > s[lenxp - 1]) j = (long long)lenxp;
        else if (x < s[0]) j = -1;
        else {
            // bisection replicating the final loop of binary_search_with_guess
            long long imin = 0, imax = (long long)lenxp;
            while (imin < imax) {
                long long imid = imin + ((imax - imin) >> 1);
                if (x >= s[imid]) imin = imid + 1;
                else imax = imid;
            }
            j = imin - 1;
        }
        if (j == -1) {
            out.push_back(fp[0]);
        } else if (j == (long long)lenxp) {
            out.push_back(fp[lenxp - 1]);
        } else if (j == (long long)lenxp - 1) {
            out.push_back(fp[j]);
        } else if (s[j] == x) {
            out.push_back(fp[j]);
        } else {
            double inv_dx = 1.0 / (s[j + 1] - s[j]);
            double slope_re = (fp[j + 1].real() - fp[j].real()) * inv_dx;
            double slope_im = (fp[j + 1].imag() - fp[j].imag()) * inv_dx;
            double re = slope_re * (x - s[j]) + fp[j].real();
            double im = slope_im * (x - s[j]) + fp[j].imag();
            out.push_back(Cplx(re, im));
        }
    }
    return out;
}

}  // namespace

std::optional<std::vector<std::array<Cplx, 3>>> quarters(const std::vector<Cplx>& loop, double tolerance) {
    auto sampled = sample_loop(loop);
    if (!sampled) return std::nullopt;
    std::vector<Cplx> p = *sampled;
    int n = (int)p.size();
    // doubled cycle
    std::vector<Cplx> cycle(2 * n);
    for (int i = 0; i < 2 * n; ++i) cycle[i] = p[i % n];

    std::vector<std::vector<double>> costs(n, std::vector<double>(n, std::numeric_limits<double>::infinity()));
    std::map<std::pair<int, int>, std::array<Cplx, 3>> fits;
    for (int length = n / 8; length <= 3 * n / 8; ++length) {
        std::vector<std::vector<Cplx>> runs(n);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k <= length; ++k)
                runs[i].push_back(cycle[i + k]);
        for (const auto& fit : fit_arcs(runs)) {
            if (fit.max_error <= tolerance) {
                int i = (int)fit.index;
                int j = (int)((i + length) % n);
                costs[i][j] = fit.sum_sq;
                fits[{i, j}] = {fit.center, fit.x, fit.y};
            }
        }
    }
    // pairs[i][j][k] = costs[i][j] + costs[j][k]; via[i][k] = best j
    std::vector<std::vector<double>> best(n, std::vector<double>(n, std::numeric_limits<double>::infinity()));
    std::vector<std::vector<int>> via(n, std::vector<int>(n, -1));
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            double bestv = std::numeric_limits<double>::infinity();
            int bestj = -1;
            for (int j = 0; j < n; ++j) {
                double val = costs[i][j] + costs[j][k];
                // numpy argmin picks the FIRST minimal index
                if (val < bestv) {
                    bestv = val;
                    bestj = j;
                }
            }
            best[i][k] = bestv;
            via[i][k] = bestj;
        }
    double minscore = std::numeric_limits<double>::infinity();
    int bi = -1, bk = -1;
    bool found = false;
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            double sc = best[i][k] + best[k][i];
            if (sc < minscore) {
                minscore = sc;
                bi = i;
                bk = k;
                found = true;
            }
        }
    if (!found || !std::isfinite(minscore)) return std::nullopt;
    int i = bi, k = bk;
    int j = via[i][k], l = via[k][i];
    if (const char* qp = getenv("GR_QPROBE")) {
        FILE* f = fopen(qp, "a");
        if (f) {
            fprintf(f, "quarters n=%d sel i=%d j=%d k=%d l=%d\n", n, i, j, k, l);
            auto hexb = [](double v) {
                unsigned char b[8];
                memcpy(b, &v, 8);
                char buf[24];
                snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
                return std::string(buf);
            };
            for (int a = 0; a < n; ++a)
                for (int b2 = 0; b2 < n; ++b2)
                    if (std::isfinite(costs[a][b2]))
                        fprintf(f, " cost %d %d %s\n", a, b2, hexb(costs[a][b2]).c_str());
            fclose(f);
        }
    }
    if (j < 0 || l < 0) return std::nullopt;
    std::vector<std::array<Cplx, 3>> arcs;
    for (auto [u, v] : {std::pair<int, int>{i, j}, {j, k}, {k, l}, {l, i}}) {
        auto it = fits.find({u, v});
        if (it == fits.end()) return std::nullopt;
        arcs.push_back(it->second);
    }
    auto curve = arc_points(arcs, 48);
    if (deviation(curve, loop) > tolerance || deviation(loop, curve) > tolerance)
        return std::nullopt;
    return arcs;
}

std::optional<std::vector<std::array<Cplx, 3>>> envelope_quarters(const std::vector<Cplx>& loop, double tolerance) {
    auto fit = ellipse_fit(loop);
    if (!fit) return std::nullopt;
    Cplx o = fit->origin, x = fit->x, y = fit->y;
    Cplx center = o + (x + y) / 2.0;
    Cplx hx = x / 2.0, hy = y / 2.0;
    double det = cross(hx, hy);
    if (std::abs(det) < 1e-12) return std::nullopt;
    std::vector<double> radial(loop.size()), us(loop.size()), vs(loop.size());
    for (size_t i = 0; i < loop.size(); ++i) {
        Cplx z = loop[i] - center;
        double u = cross(z, hy) / det;
        double v = cross(hx, z) / det;
        us[i] = u;
        vs[i] = v;
        radial[i] = std::sqrt(u * u + v * v);
    }
    double scale = std::max(std::abs(hx), std::abs(hy));
    double inner = 1e300;
    for (double r : radial) inner = std::min(inner, r);
    if (inner < 0.5) return std::nullopt;
    hx *= inner;
    hy *= inner;
    for (double& r : radial) r /= inner;
    for (double r : radial)
        if (r < 1 - tolerance / scale) return std::nullopt;
    // every 45-degree sector needs a close point
    for (int sector = 0; sector < 8; ++sector) {
        bool any = false;
        for (size_t i = 0; i < loop.size(); ++i) {
            double angle = std::atan2(vs[i], us[i]);
            bool in_sector = angle >= sector * PI / 4 - PI && angle < (sector + 1) * PI / 4 - PI;
            bool close = radial[i] < 1 + tolerance / scale;
            if (in_sector && close) {
                any = true;
                break;
            }
        }
        if (!any) return std::nullopt;
    }
    if (cross(hx, hy) < 0) hy = -hy;
    std::vector<Cplx> radii = {hx, hy, -hx, -hy};
    std::vector<std::array<Cplx, 3>> out;
    for (int k = 0; k < 4; ++k) out.push_back({center, radii[k], radii[(k + 1) % 4]});
    return out;
}

namespace {

std::optional<std::vector<Piece>> ring_strips(const std::vector<std::array<Cplx, 3>>& outer,
                                              const std::vector<std::array<Cplx, 3>>& inner, int steps = 2) {
    std::vector<Cplx> p = arc_points(outer, steps);
    size_t n = p.size();
    std::vector<Cplx> d(n);
    for (size_t i = 0; i < n; ++i) d[i] = p[(i + 1) % n] - p[i];
    // convexity: all consecutive turns positive
    for (size_t i = 0; i < n; ++i)
        if (cross(d[i], d[(i + 1) % n]) <= 0) return std::nullopt;
    std::vector<Cplx> normal(n);
    for (size_t i = 0; i < n; ++i) normal[i] = Cplx(0, 1) * d[i] / std::abs(d[i]);
    // depth per edge
    std::vector<double> depth(n, std::numeric_limits<double>::infinity());
    for (const auto& [center, x, y] : inner) {
        for (size_t i = 0; i < n; ++i) {
            double a = cross(d[i], x);
            double b = cross(d[i], y);
            double low = (a < 0 && b < 0) ? -std::hypot(a, b) : std::min(a, b);
            depth[i] = std::min(depth[i], (cross(d[i], center - p[i]) + low) / std::abs(d[i]));
        }
    }
    double dmin = 1e300;
    for (double v : depth) dmin = std::min(dmin, v);
    if (dmin <= 0) return std::nullopt;
    std::vector<Cplx> tangent(n);
    for (size_t i = 0; i < n; ++i) tangent[i] = p[i] + depth[i] * normal[i];
    std::vector<Cplx> corners(n);
    for (size_t i = 0; i < n; ++i) {
        Cplx prev = at(d, (long long)i - 1);
        Cplx denom = cross(d[i], prev) != 0.0 ? Cplx(cross(d[i], prev), 0) : Cplx(1, 0);
        double scale = cross(at(tangent, (long long)i - 1) - tangent[i], prev) / cross(d[i], prev);
        corners[i] = tangent[i] + d[i] * scale;
    }
    for (size_t i = 0; i < n; ++i)
        if (std::abs(corners[(i + 1) % n] - corners[i]) > std::abs(d[i]) + 1e-7)
            return std::nullopt;
    // every corner must be covered by some inner outline
    std::vector<char> covered(n, 0);
    for (const auto& [center, x, y] : inner) {
        for (size_t i = 0; i < n; ++i) {
            double u = cross(corners[i] - center, y) / cross(x, y);
            double v = cross(x, corners[i] - center) / cross(x, y);
            if (u >= -1e-8 && v >= -1e-8 && std::hypot(u, v) <= 1 / 0.9 + 0.002) covered[i] = 1;
        }
    }
    for (char c : covered)
        if (!c) return std::nullopt;
    std::vector<Piece> strips;
    for (size_t i = 0; i < n; ++i) {
        Cplx edge = d[i];
        Cplx far = (corners[i] + corners[(i + 1) % n] - edge) / 2.0;
        double m1 = 1e300, m2 = 1e300;
        for (size_t jj = 0; jj < n; ++jj) {
            m1 = std::min(m1, cross(d[jj], far - p[jj]));
            m2 = std::min(m2, cross(d[jj], far + edge - p[jj]));
        }
        if (std::min(m1, m2) < -1e-7) return std::nullopt;
        strips.push_back({"square", p[i], edge, far - p[i]});
    }
    return strips;
}

}  // namespace

bool contained(const Piece& box, const Edges& edges) {
    Cplx origin = box.origin, x = box.x, y = box.y;
    double det = cross(x, y);
    if (std::abs(det) < 1e-10) return false;
    double limit = std::abs(det) * (1 - 1e-8);
    for (size_t i = 0; i < edges.a.size(); ++i) {
        Cplx a = edges.a[i], b = edges.b[i];
        Cplx delta = a + b - (2.0 * origin + x + y);
        Cplx edge = b - a;
        double ex = std::abs(cross(edge, x));
        double ey = std::abs(cross(edge, y));
        bool hit = (std::abs(cross(delta, x)) < limit + ex) &&
                   (std::abs(cross(delta, y)) < limit + ey) &&
                   (std::abs(cross(delta, edge)) < (ex + ey) * (1 - 1e-8));
        if (hit) return false;
    }
    return true;
}

std::vector<Piece> hole_rings(const std::vector<std::vector<Cplx>>& loops, bool evenodd, double tolerance) {
    std::vector<Piece> out;
    Edges edges = segments(loops);
    for (const auto& loop : loops) {
        if (loop.size() < 12 || loop.size() > 1024) continue;
        double limit = std::min(2 * tolerance, 0.02 * std::sqrt(std::abs(area(loop))));
        auto inner = quarters(loop, limit);
        if (!inner) continue;
        auto pts8 = arc_points(*inner, 8);
        Cplx center(0, 0);
        for (Cplx p : pts8) center += p;
        center /= (double)pts8.size();
        int inside = winding({center}, edges)[0];
        if (evenodd ? (inside % 2 != 0) : (inside != 0)) continue;
        for (const auto& [c, x, y] : *inner)
            out.push_back({"quarter-circle-outline", c + (x + y) / 0.9, -x / 0.9, -y / 0.9});
        auto points = arc_points(*inner, 2);
        size_t np = points.size();
        for (size_t idx = 0; idx < np; ++idx) {
            Cplx start = points[idx];
            Cplx chord = points[(idx + 1) % np] - start;
            for (double scale : {2.2, 1.6, 1.25}) {
                Cplx p = center + scale * (start - center);
                Cplx d = scale * chord;
                double depth = 1e300;
                for (Cplx v : loop) depth = std::min(depth, cross(d, v - p));
                if (depth > 0) {
                    Cplx y = Cplx(0, 1) * d * depth / (std::abs(d) * std::abs(d));
                    Piece box{"square", p, d, y};
                    if (contained(box, edges)) {
                        out.push_back(box);
                        break;
                    }
                }
            }
        }
    }
    return out;
}

namespace {

void ring_parts(const std::vector<std::array<Cplx, 3>>& arcs, double scale, std::vector<Piece>& parts) {
    for (const auto& [center, x, y] : arcs)
        parts.push_back({"quarter-circle-outline", center + scale * (x + y), -scale * x, -scale * y});
}

bool rims_inside(const std::vector<std::array<Cplx, 3>>& outer, const std::vector<std::array<Cplx, 3>>& inner,
                 const std::vector<std::vector<Cplx>>& loops, bool evenodd) {
    Edges edges = segments(loops);
    std::vector<std::array<Cplx, 3>> outer_back_arcs, inner_front_arcs;
    for (const auto& [c, x, y] : outer) outer_back_arcs.push_back({c, 0.9 * x, 0.9 * y});
    for (const auto& [c, x, y] : inner) inner_front_arcs.push_back({c, x / 0.9, y / 0.9});
    for (auto* arcs : {&outer_back_arcs, &inner_front_arcs}) {
        auto rim = arc_points(*arcs, 48);
        auto counts = winding(rim, edges);
        for (int cnt : counts) {
            bool ok = evenodd ? (cnt % 2 != 0) : (cnt != 0);
            if (!ok) return false;
        }
    }
    return true;
}

}  // namespace

static void ringprobe_out(const std::vector<Piece>& parts) {
    const char* rp = getenv("GR_RINGPROBE");
    if (!rp || parts.empty()) return;
    FILE* f = fopen(rp, "a");
    if (!f) return;
    fprintf(f, "ringout n=%d%s", (int)parts.size(), "\n");
    auto hexb = [](double v) {
        unsigned char b[8];
        memcpy(b, &v, 8);
        char buf[24];
        snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
        return std::string(buf);
    };
    for (const auto& pc : parts)
        fprintf(f, " op %s %s,%s %s,%s %s,%s%s", pc.name.c_str(),
                hexb(pc.origin.real()).c_str(), hexb(pc.origin.imag()).c_str(),
                hexb(pc.x.real()).c_str(), hexb(pc.x.imag()).c_str(),
                hexb(pc.y.real()).c_str(), hexb(pc.y.imag()).c_str(), "\n");
    fclose(f);
}

std::optional<std::vector<Piece>> ring_cover_protruding(const std::vector<std::vector<Cplx>>& loops, bool evenodd, double tolerance) {
    if (loops.size() != 2) return std::nullopt;
    for (const auto& p : loops)
        if (p.size() < 12 || p.size() > 1024) return std::nullopt;
    std::vector<size_t> order = {0, 1};
    if (std::abs(area(loops[0])) < std::abs(area(loops[1]))) std::swap(order[0], order[1]);
    const auto& outside = loops[order[0]];
    const auto& inside = loops[order[1]];
    if (!evenodd && area(outside) * area(inside) > 0) return std::nullopt;
    double limit = std::min(2 * tolerance, 0.02 * std::sqrt(std::abs(area(inside))));
    auto inner = quarters(inside, limit);
    if (!inner) return std::nullopt;
    auto outer = envelope_quarters(outside, limit);
    if (!outer) return std::nullopt;
    std::vector<Piece> parts;
    ring_parts(*outer, 1.0, parts);
    ring_parts(*inner, 1 / 0.9, parts);
    if (!rims_inside(*outer, *inner, loops, evenodd)) return std::nullopt;
    auto strips = ring_strips(*outer, *inner);
    if (!strips) strips = ring_strips(*outer, *inner, 3);
    if (!strips) return std::nullopt;
    parts.insert(parts.end(), strips->begin(), strips->end());
    ringprobe_out(parts);
    return parts;
}

std::optional<std::vector<Piece>> ring_cover(const std::vector<std::vector<Cplx>>& loops, bool evenodd, double tolerance) {
    if (const char* rp = getenv("GR_RINGPROBE")) {
        FILE* f = fopen(rp, "a");
        if (f) {
            fprintf(f, "ringin nloops=%d lens=[%d%s", (int)loops.size(), loops.empty() ? 0 : (int)loops[0].size(), loops.size() > 1 ? ", " : "");
            if (loops.size() > 1) fprintf(f, "%d", (int)loops[1].size());
            fprintf(f, "]%s", "\n");
            fclose(f);
        }
    }
    if (loops.size() != 2) return std::nullopt;
    for (const auto& p : loops)
        if (p.size() < 12 || p.size() > 1024) return std::nullopt;
    std::vector<size_t> order = {0, 1};
    if (std::abs(area(loops[0])) < std::abs(area(loops[1]))) std::swap(order[0], order[1]);
    const auto& outside = loops[order[0]];
    const auto& inside = loops[order[1]];
    if (!evenodd && area(outside) * area(inside) > 0) return std::nullopt;
    double limit = std::min(2 * tolerance, 0.02 * std::sqrt(std::abs(area(inside))));
    auto outer = quarters(outside, limit);
    if (!outer) return std::nullopt;
    auto inner = quarters(inside, limit);
    if (!inner) return std::nullopt;
    std::vector<Piece> parts;
    ring_parts(*outer, 1.0, parts);
    ring_parts(*inner, 1 / 0.9, parts);

    std::vector<std::array<Cplx, 3>> outer_back_arcs, inner_front_arcs;
    for (const auto& [c, x, y] : *outer) outer_back_arcs.push_back({c, 0.9 * x, 0.9 * y});
    for (const auto& [c, x, y] : *inner) inner_front_arcs.push_back({c, x / 0.9, y / 0.9});
    auto outer_back = arc_points(outer_back_arcs, 48);
    auto inner_front = arc_points(inner_front_arcs, 48);
    if (deviation(outer_back, inside) < limit / 2 && deviation(inside, outer_back) < limit / 2) {
        std::vector<Piece> first4(parts.begin(), parts.begin() + 4);
        ringprobe_out(first4);
        return first4;
    }
    // thinness validation
    {
        Edges segs_in = segments({inside});
        auto counts = winding(outer_back, segs_in);
        bool any = false;
        for (int c : counts)
            if (c != 0) any = true;
        if (any) return std::nullopt;
        Edges segs_out = segments({outside});
        auto counts2 = winding(inner_front, segs_out);
        for (int c : counts2)
            if (!c) return std::nullopt;
    }
    // concentric ring scaling
    std::vector<double> ratios;
    for (size_t k = 0; k < 4; ++k) {
        auto [oc, ox, oy] = (*outer)[k];
        auto [ic, ix, iy] = (*inner)[k];
        if (std::abs(oc - ic) < std::max(1.0, 2 * limit)) {
            ratios.push_back(std::abs(ix) / std::abs(ox));
            ratios.push_back(std::abs(iy) / std::abs(oy));
        }
    }
    std::optional<std::vector<Piece>> ring_scaled;
    if (!ratios.empty()) {
        double q = 0;
        for (double r : ratios) q += r;
        q /= ratios.size();
        double rmin = 1e300, rmax = -1e300;
        for (double r : ratios) {
            rmin = std::min(rmin, r);
            rmax = std::max(rmax, r);
        }
        double spread = rmax - rmin;
        if (q < 0.9 && spread < std::max(0.03, 4 * tolerance / std::max(1.0, std::sqrt(std::abs(area(inside)))))) {
            std::vector<double> scales = {1.0};
            double current = 1.0;
            while (current * 0.9 > q + 1e-12 && scales.size() < 64) {
                double scale = current * 0.9 / 0.99;
                if (scale * 0.9 < q) scale = q / 0.9;
                if (scale <= 0) break;
                scales.push_back(scale);
                current = scale;
            }
            std::vector<Piece> scaled;
            for (double scale : scales) ring_parts(*outer, scale, scaled);
            ring_scaled = scaled;
        }
    }
    auto strips = ring_strips(*outer, *inner);
    if (!strips) strips = ring_strips(*outer, *inner, 3);
    if (ring_scaled && (!strips || ring_scaled->size() <= parts.size() + strips->size())) {
        ringprobe_out(*ring_scaled);
        return ring_scaled;
    }
    if (!strips) return std::nullopt;
    parts.insert(parts.end(), strips->begin(), strips->end());
    ringprobe_out(parts);
    return parts;
}

std::pair<std::vector<Piece>, std::vector<std::array<Cplx, 3>>> square_cover(
    const std::vector<std::array<Cplx, 3>>& triangles, const std::vector<std::vector<Cplx>>& loops) {
    if (triangles.size() < 2) return {{}, triangles};
    // boundary edges with midpoints/radii for the locality filter
    std::vector<Cplx> starts, ends;
    for (const auto& loop : loops)
        for (size_t i = 0; i < loop.size(); ++i) {
            starts.push_back(loop[i]);
            ends.push_back(loop[(i + 1) % loop.size()]);
        }
    std::vector<Cplx> midpoints(starts.size());
    std::vector<double> radii(starts.size());
    for (size_t i = 0; i < starts.size(); ++i) {
        midpoints[i] = (starts[i] + ends[i]) / 2.0;
        radii[i] = std::abs(ends[i] - starts[i]) / 2.0;
    }

    auto fits = [&](Cplx o, Cplx x, Cplx y) {
        Cplx center = o + (x + y) / 2.0;
        Edges near_edges;
        double reach = (std::abs(x) + std::abs(y)) / 2.0;
        for (size_t i = 0; i < starts.size(); ++i) {
            if (std::abs(midpoints[i] - center) <= reach + radii[i] + 1e-7) {
                near_edges.a.push_back(starts[i]);
                near_edges.b.push_back(ends[i]);
            }
        }
        Piece box{"square", o, x, y};
        return contained(box, near_edges);
    };

    // pair triangles across shared edges
    auto lex = [](const std::pair<Cplx, Cplx>& p, const std::pair<Cplx, Cplx>& q) {
        if (p.first.real() != q.first.real()) return p.first.real() < q.first.real();
        if (p.first.imag() != q.first.imag()) return p.first.imag() < q.first.imag();
        if (p.second.real() != q.second.real()) return p.second.real() < q.second.real();
        return p.second.imag() < q.second.imag();
    };
    std::map<std::pair<Cplx, Cplx>, std::pair<size_t, Cplx>, decltype(lex)> neighbors(lex);
    struct Pair {
        size_t i, j;
        std::array<Cplx, 4> quad;
    };
    std::vector<Pair> pairs;
    for (size_t i = 0; i < triangles.size(); ++i) {
        const auto& t = triangles[i];
        for (size_t k = 0; k < 3; ++k) {
            Cplx b = t[k];
            Cplx a = t[(k + 2) % 3];  // t[k-1]
            auto it = neighbors.find({b, a});
            if (it != neighbors.end()) {
                auto [j, d] = it->second;
                pairs.push_back({i, j, {a, d, b, t[(k + 1) % 3]}});  // t[k-2]
            }
            neighbors[{a, b}] = {i, t[(k + 1) % 3]};  // t[k-2]
        }
    }
    if (pairs.empty()) return {{}, triangles};

    // enumerate bounding boxes along pairs of hull edges
    // combos: triu_indices(4,1) = (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)
    static const int combos[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    size_t P = pairs.size();
    std::vector<std::array<Cplx, 6>> xs(P), ys(P), origins(P);
    std::vector<std::array<double, 6>> dets(P);
    std::vector<std::array<bool, 6>> valids(P);
    for (size_t pi = 0; pi < P; ++pi) {
        const auto& q = pairs[pi].quad;
        Cplx dirs[4];
        for (int k = 0; k < 4; ++k) dirs[k] = q[(k + 1) % 4] - q[k];
        for (int cb = 0; cb < 6; ++cb) {
            int m = combos[cb][0], nn = combos[cb][1];
            Cplx x = dirs[m], y = dirs[nn];
            double det = cross(x, y);
            dets[pi][cb] = det;
            valids[pi][cb] = std::abs(det) > 1e-8;
            double scale = valids[pi][cb] ? det : 1.0;
            double umin = 1e300, umax = -1e300, vmin = 1e300, vmax = -1e300;
            for (int vtx = 0; vtx < 4; ++vtx) {
                double u = cross(q[vtx], y) / scale;
                double v = cross(x, q[vtx]) / scale;
                umin = std::min(umin, u);
                umax = std::max(umax, u);
                vmin = std::min(vmin, v);
                vmax = std::max(vmax, v);
            }
            origins[pi][cb] = x * umin + y * vmin;
            xs[pi][cb] = x * (umax - umin);
            ys[pi][cb] = y * (vmax - vmin);
        }
    }
    // order by descending diagonal length - python np.argsort(-abs(quad[:,2]-quad[:,0])):
    // x86-simd-sort argsort ordering of negated keys, ties included (NOT stable).
    // abs() is numpy's complex abs (scaling formula), not hypot.
    std::vector<double> diag_keys(P);
    for (size_t i = 0; i < P; ++i)
        diag_keys[i] = -numpy_cabs(pairs[i].quad[2] - pairs[i].quad[0]);
    std::vector<int64_t> order64;
    xss_argsort_f64(diag_keys.data(), diag_keys.size(), order64);
    std::vector<size_t> order(order64.begin(), order64.end());
    std::set<size_t> covered;
    std::vector<Piece> result;
    for (size_t index : order) {
        size_t i = pairs[index].i, j = pairs[index].j;
        if (covered.count(i) || covered.count(j)) continue;
        // try boxes in ascending |cross| order - python np.argsort(abs(cross(...))):
        // x86-simd-sort argsort ordering, ties included (NOT stable)
        double cross_keys[6];
        for (size_t k = 0; k < 6; ++k)
            cross_keys[k] = std::abs(cross(xs[index][k], ys[index][k]));
        std::vector<int64_t> ks64;
        xss_argsort_f64(cross_keys, 6, ks64);
        std::vector<size_t> ks(ks64.begin(), ks64.end());
        for (size_t k : ks) {
            if (!valids[index][k]) continue;
            Cplx o = origins[index][k], dx = xs[index][k], dy = ys[index][k];
            if (!fits(o, dx, dy)) continue;
            // coverage: triangles fully inside the box
            double det = cross(dx, dy);
            for (size_t ti = 0; ti < triangles.size(); ++ti) {
                bool all_in = true;
                for (int vtx = 0; vtx < 3; ++vtx) {
                    Cplx uv = triangles[ti][vtx] - o;
                    double ux = cross(uv, dy) / det;
                    double uy = cross(dx, uv) / det;
                    if (!(std::abs(ux - 0.5) <= 0.50000001 && std::abs(uy - 0.5) <= 0.50000001)) {
                        all_in = false;
                        break;
                    }
                }
                if (all_in) covered.insert(ti);
            }
            result.push_back({"square", o, dx, dy});
            break;
        }
    }
    std::vector<std::array<Cplx, 3>> remaining;
    for (size_t i = 0; i < triangles.size(); ++i) {
        if (covered.count(i)) continue;
        const auto& t = triangles[i];
        std::vector<size_t> ks = {0, 1, 2};
        std::stable_sort(ks.begin(), ks.end(), [&](size_t a, size_t b) {
            return std::abs(t[(a + 2) % 3] - t[a]) > std::abs(t[(b + 2) % 3] - t[b]);
        });
        bool done = false;
        for (size_t k : ks) {
            Cplx o = t[(k + 1) % 3];   // t[k-2]
            Cplx dx = t[(k + 2) % 3] - o;  // t[k-1] - o
            Cplx dy = t[k] - o;
            if (fits(o, dx, dy)) {
                result.push_back({"square", o, dx, dy});
                done = true;
                break;
            }
        }
        if (!done) remaining.push_back(t);
    }
    return {result, remaining};
}

}  // namespace gr::vf
