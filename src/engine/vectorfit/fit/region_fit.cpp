#include "vectorfit/fit/region_fit.hpp"

#include <cstdio>
#include <cstring>

#include "core/kdtree.hpp"
#include "exact/xss_argsort.hpp"
#include "core/ndarray.hpp"
#include "core/pyset.hpp"
#include "core/parallel.hpp"
#include "core/profile.hpp"
#include "raster/rasterops.hpp"
#include "vectorfit/fit/shape_fit.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

static std::string hexb(double v) {
    unsigned char b[8];
    memcpy(b, &v, 8);
    char buf[24];
    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    return buf;
}

namespace gr::vf {

namespace {

constexpr double PI = 3.14159265358979323846;

// defined further below in this file
bool ellipse_contained(const Piece& piece, const Edges& edges);

inline Cplx at(const std::vector<Cplx>& v, long long i) {
    long long n = (long long)v.size();
    return v[((i % n) + n) % n];
}

std::vector<std::pair<double, double>> coordinates(const std::vector<Cplx>& z) {
    std::vector<std::pair<double, double>> out;
    out.reserve(z.size());
    for (Cplx p : z) out.emplace_back(p.real(), p.imag());
    return out;
}

// edge_samples: evenly spaced samples along boundary edges + normals
// Zero-length edges are dropped first; the per-edge sample budget is capped
// at `maximum` total samples by arc-length-proportional redistribution.
std::pair<std::vector<Cplx>, std::vector<Cplx>> edge_samples(const Edges& edges, double spacing, size_t maximum = 8192) {
    std::vector<Cplx> fa, fb;
    for (size_t i = 0; i < edges.a.size(); ++i) {
        if (std::abs(edges.b[i] - edges.a[i]) > 1e-15) {
            fa.push_back(edges.a[i]);
            fb.push_back(edges.b[i]);
        }
    }
    size_t n = fa.size();
    std::vector<double> lengths(n);
    std::vector<long long> count(n);
    long long total = 0;
    for (size_t i = 0; i < n; ++i) {
        lengths[i] = std::abs(fb[i] - fa[i]);
        count[i] = std::max(1ll, (long long)std::ceil(lengths[i] / spacing));
        total += count[i];
    }
    if ((long long)total > (long long)maximum) {
        // Distribute the hard sample budget by arc length instead of rounding
        // every edge back up to one sample.
        double len_sum = 0;
        for (double l : lengths) len_sum += l;
        std::vector<double> ideal(n);
        for (size_t i = 0; i < n; ++i) ideal[i] = lengths[i] / std::max(len_sum, 1e-300) * (double)maximum;
        long long floor_total = 0;
        for (size_t i = 0; i < n; ++i) {
            count[i] = (long long)std::floor(ideal[i]);
            floor_total += count[i];
        }
        long long remainder = (long long)maximum - floor_total;
        if (remainder > 0) {
            std::vector<double> fractions(n);
            for (size_t i = 0; i < n; ++i) fractions[i] = ideal[i] - (double)count[i];
            std::vector<int64_t> order;
            xss_argsort_f64(fractions.data(), n, order);
            // python: count[np.argsort(fractions)[-remainder:]] += 1
            for (long long t = (long long)n - remainder; t < (long long)n; ++t)
                if (t >= 0) count[order[t]] += 1;
        }
    }
    std::vector<Cplx> points, normals;
    for (size_t i = 0; i < n; ++i) {
        Cplx direction = (fb[i] - fa[i]) / std::abs(fb[i] - fa[i]);
        for (long long k = 0; k < count[i]; ++k) {
            double t = (double)k / (double)count[i];
            points.push_back(fa[i] + (fb[i] - fa[i]) * t);
            normals.push_back(Cplx(0, 1) * direction);
        }
    }
    return {points, normals};
}

// interior_samples: scanline samples over the edge polygon
std::vector<Cplx> interior_samples(const Edges& edges, double step) {
    GR_PROF_SCOPE("interior_samples");
    std::vector<Cplx> out;
    if (edges.a.empty()) return out;
    double ymin = 1e300, ymax = -1e300;
    for (Cplx a : edges.a) {
        ymin = std::min(ymin, a.imag());
        ymax = std::max(ymax, a.imag());
    }
    // both loops are numpy arange float semantics: re-rounded delta,
    // multiplication form - not += accumulation.
    for (double y : numpy_arange(ymin + step / 2, ymax, step)) {
        std::vector<double> xs;
        for (size_t i = 0; i < edges.a.size(); ++i) {
            double ay = edges.a[i].imag(), by = edges.b[i].imag();
            if ((ay > y) != (by > y)) {
                Cplx delta = edges.b[i] - edges.a[i];
                xs.push_back(edges.a[i].real() + (y - edges.a[i].imag()) * delta.real() / delta.imag());
            }
        }
        std::sort(xs.begin(), xs.end());
        for (size_t k = 0; k + 1 < xs.size(); k += 2) {
            for (double x : numpy_arange(xs[k] + step / 2, xs[k + 1], step))
                out.emplace_back(x, y);
        }
    }
    return out;
}

// bars: extrude chord up to first boundary in sheared directions
std::vector<Piece> bars(Cplx a, Cplx b, const Edges& edges) {
    std::vector<Piece> out;
    Cplx x = b - a;
    for (double skew : {0.0, -0.5, 0.5, -1.0, 1.0}) {
        std::vector<double> lows;
        for (size_t i = 0; i < edges.a.size(); ++i) {
            // numpy complex array division: reciprocal-multiplication Smith
            // variant, bitwise distinct from std::complex's CPython-style cdiv
            Cplx p = numpy_cdiv(edges.a[i] - a, x);
            Cplx q = numpy_cdiv(edges.b[i] - a, x);
            double u = p.real() - skew * p.imag();
            double v = q.real() - skew * q.imag();
            if (!(std::max(u, v) > 1e-8 && std::min(u, v) < 1 - 1e-8)) continue;
            double m = u, d = v - m;
            double y0 = p.imag(), dy = q.imag() - y0;
            double safe = std::abs(d) < 1e-12 ? 1 : d;
            double l = -m / safe, r = (1 - m) / safe;
            double e = std::abs(d) < 1e-12 ? 0 : std::min(1.0, std::max(0.0, std::min(l, r)));
            double f = std::abs(d) < 1e-12 ? 1 : std::min(1.0, std::max(0.0, std::max(l, r)));
            double lo = y0 + dy * e, hi = y0 + dy * f;
            if (std::max(lo, hi) > 1e-8) lows.push_back(std::min(lo, hi));
        }
        double depth = 1e300;
        for (double v : lows) depth = std::min(depth, v);
        if (0.04 < depth && depth < 12)
            out.push_back({"square", a, x, numpy_smul(depth, x) * (skew + Cplx(0, 1))});
    }
    return out;
}

// inscribed_ellipse generator -> optional piece
std::optional<Piece> inscribed_ellipse(const std::vector<Cplx>& run, const Edges& edges, double tolerance) {
    auto fit = ellipse_fit(run);
    if (!fit) return std::nullopt;
    Cplx o = fit->origin, x = fit->x, y = fit->y;
    Cplx center = o + (x + y) / 2.0;
    if (std::max(std::abs(x), std::abs(y)) > 4 * std::abs(run.back() - run.front()))
        return std::nullopt;
    // Algebraic conic fitting can produce a nominally closed ellipse whose
    // rim is nowhere near the sampled curve for long mixed-curvature runs.
    // Require geometric rim agreement before containment shrinking is even
    // considered.
    if (ellipse_fit_error(center, x / 2.0, y / 2.0, run) > 1.5 * tolerance)
        return std::nullopt;
    double det = cross(x, y);
    // python unit() is numpy array arithmetic: the divisions are complex-array
    // by real/complex scalar - both complex-cast, i.e. numpy cdiv semantics,
    // never componentwise. Scalar multiplications by real values are exact.
    auto unit = [&](Cplx delta) {
        Cplx num = 2.0 * (cross(delta, y) + Cplx(0, 1) * cross(x, delta));
        return numpy_cdiv(num, Cplx(det, 0));
    };
    double best = 1e300;
    for (size_t i = 0; i < edges.a.size(); ++i) {
        Cplx s = unit(edges.a[i] - center);
        Cplx d = unit(edges.b[i] - edges.a[i]);
        double k = std::min(1.0, std::max(0.0, numpy_cdiv(-s, d).real()));
        best = std::min(best, numpy_cabs(s + k * d));
    }
    double scale = std::min(1.0, best);
    if (scale < 0.83) return std::nullopt;
    // Do not expand back across the nearest boundary: overlap inside the fill
    // is free, but even a small outward growth violates silhouette containment.
    scale *= 1 - 1e-9;
    return Piece{"full-circle", center - scale * (x + y) / 2.0, x * scale, y * scale};
}

// annular_outlines generator -> vector of pieces
std::vector<Piece> annular_outlines(const std::vector<std::vector<Cplx>>& loops, const Edges& edges,
                                    double tolerance, bool evenodd) {
    std::vector<Piece> out;
    // edge points: endpoints + midpoints
    std::vector<Cplx> edge_points;
    for (size_t i = 0; i < edges.a.size(); ++i) {
        edge_points.push_back(edges.a[i]);
        edge_points.push_back((edges.a[i] + edges.b[i]) / 2.0);
    }
    for (const auto& loop : loops) {
        if (loop.size() < 8) continue;
        auto fit = ellipse_fit(loop);
        if (!fit) continue;
        Cplx o = fit->origin, x = fit->x, y = fit->y;
        Cplx center = o + (x + y) / 2.0;
        int inside = winding({center}, edges)[0];
        bool is_hole = evenodd ? (inside % 2 == 0) : (inside == 0);
        // python: `if inside % 2 != 0 if evenodd else inside != 0: continue`
        // i.e. skip when interior is material (inside nonzero).
        if (evenodd ? (inside % 2 != 0) : (inside != 0)) continue;
        (void)is_hole;
        Cplx hx = x / 2.0, hy = y / 2.0;
        double det = cross(hx, hy);
        if (std::abs(det) < 1e-12) continue;
        std::vector<double> radial;
        for (Cplx p : loop) {
            Cplx z = p - center;
            double u = cross(z, hy) / det;
            double v = cross(hx, z) / det;
            double r = std::sqrt(u * u + v * v);
            radial.push_back(r);
        }
        if (radial.empty()) continue;
        // python radial.mean() - numpy pairwise reduction ordering.
        double mean = npsum(radial) / (double)radial.size();
        double scale = std::max(std::abs(hx), std::abs(hy));
        double maxdev = 0;
        for (double r : radial) maxdev = std::max(maxdev, std::abs(r - mean));
        if (maxdev * scale > 1.5 * tolerance) continue;
        double adjust = mean;
        // python: hx*adjust/0.9 is ((hx*adjust)/0.9) - multiplication first,
        // and hx is a numpy complex128 scalar so the division is numpy cdiv
        // reciprocal multiplication, NOT componentwise.
        hx = numpy_cdiv(hx * adjust, Cplx(0.9, 0));
        hy = numpy_cdiv(hy * adjust, Cplx(0.9, 0));
        det = cross(hx, hy);
        // foreign boundary points inside band reject
        bool reject = false;
        for (Cplx ep : edge_points) {
            // own check: is this point essentially one of the loop vertices?
            bool own = false;
            for (Cplx p : loop) {
                // python np.abs on complex arrays - numpy cabs, not std::abs.
                if (numpy_cabs(ep - p) < 1e-9) {
                    own = true;
                    break;
                }
            }
            if (own) continue;
            Cplx z = ep - center;
            double u = cross(z, hy) / det;
            double v = cross(hx, z) / det;
            double r = u * u + v * v;
            if (r > 0.82 && r < 0.995) {
                reject = true;
                break;
            }
        }
        if (reject) continue;
        // rim must lie in material
        std::vector<Cplx> rim;
        for (int i = 0; i < 48; ++i) {
            double t = i * 2 * PI / 48;
            rim.push_back(center + std::cos(t) * hx + std::sin(t) * hy);
        }
        auto counts = winding(rim, edges);
        bool pass = true;
        for (int c : counts) {
            bool ok = evenodd ? (c % 2 != 0) : (c != 0);
            if (!ok) {
                pass = false;
                break;
            }
        }
        if (!pass) continue;
        for (double sx : {1.0, -1.0})
            for (double sy : {1.0, -1.0}) {
                Cplx ax = hx * sx, ay = hy * sy;
                out.push_back({"quarter-circle-outline", center - ax - ay, ax, ay});
            }
    }
    return out;
}

// candidates generator -> vector of pieces
std::vector<Piece> candidates_gen(const std::vector<std::vector<Cplx>>& loops, const Edges& edges, double tolerance) {
    GR_PROF_SCOPE("candidates_gen");
    if (std::getenv("GR_VF_LOOPS")) {
        static int cand_idx = 0;
        int ci = cand_idx++;
        fprintf(stderr, "cand%d loops=[", ci);
        for (size_t li = 0; li < loops.size(); ++li)
            fprintf(stderr, "%s%zu", li ? ", " : "", loops[li].size());
        fprintf(stderr, "]\n");
        for (size_t li = 0; li < loops.size(); ++li) {
            if (loops[li].empty()) continue;
            unsigned char b[8];
            char buf[24];
            auto hb = [&](double v) {
                memcpy(b, &v, 8);
                snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                         b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
                return std::string(buf);
            };
            fprintf(stderr, "cand%d_loop%zu_p0|%s|%s\n", ci, li,
                    hb(loops[li][0].real()).c_str(), hb(loops[li][0].imag()).c_str());
        }
    }
    std::vector<Piece> out;
    static int vc_callno = 0;
    int vc_idx = vc_callno++;
    size_t loop_li = 0;
    for (const auto& p : loops) {
        size_t cur_li = loop_li++;
        size_t n = p.size();
        if (!n) continue;
        // Whole-loop ellipse fits cover elongated lobes with one primitive.
        if (n >= 6) {
            auto fit = ellipse_fit(p);
            if (fit) {
                double rmin = 1e300, rmax = -1e300, imin = 1e300, imax = -1e300;
                for (Cplx z : p) {
                    rmin = std::min(rmin, z.real());
                    rmax = std::max(rmax, z.real());
                    imin = std::min(imin, z.imag());
                    imax = std::max(imax, z.imag());
                }
                double span = std::max({rmax - rmin, imax - imin, 1e-12});
                double a0 = std::min(std::abs(fit->x), std::abs(fit->y));
                double a1 = std::max(std::abs(fit->x), std::abs(fit->y));
                if (a1 > 4 * span || a0 < 1e-5 * a1) fit = std::nullopt;
            }
            if (fit) {
                Cplx x = fit->x, y = fit->y;
                Cplx center = fit->origin + (x + y) / 2.0;
                auto scaled = [&](double scale) {
                    Cplx dx = x * scale, dy = y * scale;
                    return Piece{"full-circle", center - (dx + dy) / 2.0, dx, dy};
                };
                Piece whole{"full-circle", fit->origin, x, y};
                if (ellipse_contained(whole, edges)) {
                    out.push_back(whole);
                } else {
                    double lo = 0.0, hi = 1.0;
                    for (int it = 0; it < 10; ++it) {
                        double mid = (lo + hi) / 2;
                        if (ellipse_contained(scaled(mid), edges))
                            lo = mid;
                        else
                            hi = mid;
                    }
                    if (lo > 0.2) out.push_back(scaled(lo * 0.998));
                }
            }
        }
        std::vector<Cplx> cycle(2 * n);
        for (size_t i = 0; i < 2 * n; ++i) cycle[i] = p[i % n];
        for (size_t i = 0; i < n; ++i) {
            for (size_t length : {1, 2, 4, 8}) {
                if (length >= n) break;
                Cplx a = cycle[i], b = cycle[i + length];
                if (std::abs(a - b) < 12 * tolerance) continue;
                bool convex_skip = false;
                for (size_t k = i + 1; k < i + length; ++k) {
                    if (cross(b - a, cycle[k] - a) > 0) {
                        convex_skip = true;
                        break;
                    }
                }
                if (convex_skip) continue;
                auto pieces = bars(a, b, edges);
                out.insert(out.end(), pieces.begin(), pieces.end());
            }
        }
        // Short runs are enough for local circular caps, but elongated lobes
        // often need an ellipse fitted to half or more of the contour.
        std::set<size_t> ellipse_lengths;
        for (size_t length = 5; length < std::min(n, (size_t)23); length += 2) ellipse_lengths.insert(length);
        for (double fraction : {1.0 / 3, 1.0 / 2, 2.0 / 3, 4.0 / 5}) {
            // python round() is banker's rounding; nearbyint defaults to
            // round-half-even in the default FP environment.
            long long length = (long long)std::nearbyint((double)n * fraction);
            if (length >= 5 && (size_t)length < n) ellipse_lengths.insert((size_t)length);
        }
        std::string vc_counts;
        bool vc_probe = std::getenv("GR_VF_VC") != nullptr;
        for (size_t length = 3; length < std::min(n, (size_t)66); ++length) {
            // sliding windows of length+1 over cycle, n runs
            std::vector<std::vector<Cplx>> runs(n);
            for (size_t i = 0; i < n; ++i)
                for (size_t k = 0; k <= length; ++k) runs[i].push_back(cycle[i + k]);
            // turn analysis per run
            std::vector<char> convex(n), concave(n);
            std::vector<char> valid(n);
            bool any_valid = false;
            for (size_t i = 0; i < n; ++i) {
                bool all_pos = true, all_neg = true;
                for (size_t k = 0; k + 1 < length; ++k) {
                    Cplx d1 = runs[i][k + 1] - runs[i][k];
                    Cplx d2 = runs[i][k + 2] - runs[i][k + 1];
                    double turn = cross(d1, d2);
                    if (!(turn > 0)) all_pos = false;
                    if (!(turn < 0)) all_neg = false;
                }
                convex[i] = all_pos;
                concave[i] = all_neg;
                valid[i] = all_pos || all_neg;
                if (valid[i]) any_valid = true;
            }
            if (vc_probe) {
                int vc = 0;
                for (size_t i = 0; i < n; ++i) vc += valid[i] ? 1 : 0;
                char buf[32];
                snprintf(buf, sizeof buf, " %zu:%d", length, vc);
                vc_counts += buf;
                if (!any_valid) {
                    snprintf(buf, sizeof buf, " break@%zu", length);
                    vc_counts += buf;
                }
            }
            if (ellipse_lengths.count(length)) {
                // Ellipse fitting is orientation-independent; concave runs are
                // reversed first, exactly like the arc fitting below.
                for (size_t i = 0; i < n; ++i) {
                    if (!valid[i]) continue;
                    std::vector<Cplx> run = convex[i] ? runs[i] : std::vector<Cplx>(runs[i].rbegin(), runs[i].rend());
                    auto fit = inscribed_ellipse(run, edges, tolerance);
                    if (fit) out.push_back(*fit);
                }
            }
            if (!any_valid) break;
            // orient concave runs reversed
            std::vector<std::vector<Cplx>> batch;
            std::vector<size_t> batch_index;
            std::vector<char> batch_convex;
            for (size_t i = 0; i < n; ++i) {
                if (!valid[i]) continue;
                if (convex[i]) {
                    batch.push_back(runs[i]);
                } else {
                    batch.push_back(std::vector<Cplx>(runs[i].rbegin(), runs[i].rend()));
                }
                batch_index.push_back(i);
                batch_convex.push_back(convex[i]);
            }
            for (const auto& fit : fit_arcs(batch)) {
                size_t i = batch_index[fit.index];
                if (std::getenv("GR_VF_FARC"))
                    std::fprintf(stderr, "farc|%s|%s|%s|%s|%s|%s\n",
                                 hexb(fit.center.real()).c_str(), hexb(fit.center.imag()).c_str(),
                                 hexb(fit.x.real()).c_str(), hexb(fit.x.imag()).c_str(),
                                 hexb(fit.y.real()).c_str(), hexb(fit.y.imag()).c_str());
                if (fit.max_error > tolerance * 1.5) continue;
                Cplx center = fit.center, x = fit.x, y = fit.y;
                if (std::abs(x) + std::abs(y) > 3 * std::abs(runs[i].back() - runs[i].front())) continue;
                if (batch_convex[fit.index]) {
                    out.push_back({"quarter-circle", center + x + y, -x, -y});
                } else {
                    // python x,y are numpy complex128 scalars: x/0.9 is numpy
                    // cdiv reciprocal multiplication, NOT componentwise.
                    x = numpy_cdiv(x, Cplx(0.9, 0));
                    y = numpy_cdiv(y, Cplx(0.9, 0));
                }
                if (length >= 4) out.push_back({"quarter-circle-outline", center + x + y, -x, -y});
            }
        }
        if (vc_probe)
            fprintf(stderr, "vc%d_%zu n=%zu%s\n", vc_idx, cur_li, n, vc_counts.c_str());
    }
    return out;
}

}  // namespace

Cplx anchor(const Piece& piece) {
    static const std::map<std::string, double> fractions = {
        {"quarter-circle-outline", 0.33}, {"slope", 2.0 / 3}};
    double fraction = 0.5;
    auto it = fractions.find(piece.name);
    if (it != fractions.end()) fraction = it->second;
    return piece.origin + (piece.x + piece.y) * fraction;
}

std::vector<char> contains(const Piece& piece, const std::vector<Cplx>& points, double inset) {
    Cplx o = piece.origin, x = piece.x, y = piece.y;
    double det = cross(x, y);
    std::vector<char> out(points.size(), 0);
    // Branch-free inner loops per piece type: identical scalar FP operations
    // per point as the naive version, but structured so the compiler can
    // vectorize and so independent points can split across threads.
    double xr = x.real(), xi = x.imag(), yr = y.real(), yi = y.imag();
    double orr = o.real(), oi = o.imag();
    auto chunk = [&](size_t lo, size_t hi) {
        if (piece.name == "square") {
            for (size_t i = lo; i < hi; ++i) {
                double zr = points[i].real() - orr, zi = points[i].imag() - oi;
                double u = (zr * yi - zi * yr) / det;
                double v = (xr * zi - xi * zr) / det;
                out[i] = (std::abs(u - 0.5) <= 0.50000001) && (std::abs(v - 0.5) <= 0.50000001);
            }
        } else if (piece.name == "slope") {
            for (size_t i = lo; i < hi; ++i) {
                double zr = points[i].real() - orr, zi = points[i].imag() - oi;
                double u = (zr * yi - zi * yr) / det;
                double v = (xr * zi - xi * zr) / det;
                out[i] = (u <= 1.00000001) && (v <= 1.00000001) && (u + v >= 0.99999999);
            }
        } else if (piece.name == "full-circle") {
            for (size_t i = lo; i < hi; ++i) {
                double zr = points[i].real() - orr, zi = points[i].imag() - oi;
                double u = (zr * yi - zi * yr) / det;
                double v = (xr * zi - xi * zr) / det;
                out[i] = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) <= 0.25;
            }
        } else if (piece.name == "quarter-circle-outline") {
            for (size_t i = lo; i < hi; ++i) {
                double zr = points[i].real() - orr, zi = points[i].imag() - oi;
                double u = (zr * yi - zi * yr) / det;
                double v = (xr * zi - xi * zr) / det;
                double r = (1 - u) * (1 - u) + (1 - v) * (1 - v);
                bool inside = (u <= 1) && (v <= 1) && (r <= 1) && (r >= 0.81);
                if (inset) {
                    double gradient = std::abs((1 - u) * y - (1 - v) * x) / std::abs(det);
                    inside = inside && (r - 0.81 > 2 * inset * gradient);
                    inside = inside && ((1 - r > 2 * inset * gradient) &&
                                        ((1 - u) * std::abs(det) > inset * std::abs(y)) &&
                                        ((1 - v) * std::abs(det) > inset * std::abs(x)));
                }
                out[i] = inside;
            }
        } else {
            for (size_t i = lo; i < hi; ++i) {
                double zr = points[i].real() - orr, zi = points[i].imag() - oi;
                double u = (zr * yi - zi * yr) / det;
                double v = (xr * zi - xi * zr) / det;
                double r = (1 - u) * (1 - u) + (1 - v) * (1 - v);
                bool inside = (u <= 1) && (v <= 1) && (r <= 1);
                if (inset) {
                    double gradient = std::abs((1 - u) * y - (1 - v) * x) / std::abs(det);
                    inside = inside && ((1 - r > 2 * inset * gradient) &&
                                        ((1 - u) * std::abs(det) > inset * std::abs(y)) &&
                                        ((1 - v) * std::abs(det) > inset * std::abs(x)));
                }
                out[i] = inside;
            }
        }
    };
    parallel_for(points.size(), chunk, 2048);
    return out;
}

namespace {

// np.searchsorted on sorted doubles
inline size_t searchsorted(const std::vector<double>& arr, double v) {
    return (size_t)(std::lower_bound(arr.begin(), arr.end(), v) - arr.begin());
}

// sample_hits: indices of points covered by piece; points sorted by real part
std::vector<int32_t> sample_hits(const Piece& piece, const std::vector<Cplx>& points) {
    Cplx o = piece.origin, x = piece.x, y = piece.y;
    Cplx center = o + (x + y) / 2.0;
    double rx = (std::abs(x.real()) + std::abs(y.real())) / 2.0 + 1e-7;
    double ry = (std::abs(x.imag()) + std::abs(y.imag())) / 2.0 + 1e-7;
    // real parts sorted (precondition). numpy uses a zero-copy view here, so
    // cache the extraction per points vector - purely computational, results
    // are identical.
    thread_local const void* cache_ptr = nullptr;
    thread_local size_t cache_size = 0;
    thread_local std::vector<double> cache_reals;
    if (cache_ptr != (const void*)points.data() || cache_size != points.size()) {
        cache_reals.resize(points.size());
        for (size_t i = 0; i < points.size(); ++i) cache_reals[i] = points[i].real();
        cache_ptr = (const void*)points.data();
        cache_size = points.size();
    }
    const std::vector<double>& reals = cache_reals;
    size_t lo = searchsorted(reals, center.real() - rx);
    size_t hi = searchsorted(reals, center.real() + rx);
    std::vector<int32_t> idx;
    for (size_t i = lo; i < hi && i < points.size(); ++i)
        if (std::abs(points[i].imag() - center.imag()) <= ry) idx.push_back((int32_t)i);
    // filter by containment
    std::vector<Cplx> pts;
    for (int32_t i : idx) pts.push_back(points[i]);
    auto inside = contains(piece, pts);
    std::vector<int32_t> out;
    for (size_t i = 0; i < idx.size(); ++i)
        if (inside[i]) out.push_back(idx[i]);
    return out;
}

}  // namespace

namespace {

// choose: greedy weighted set cover with redundancy removal and swaps.
// columns: per-piece sorted sample index lists. count originals required.
std::vector<size_t> choose(const std::vector<std::vector<int32_t>>& columns, size_t count,
                           const std::vector<double>& costs, size_t fixed_count = 0,
                           const std::vector<size_t>& extra_fixed = {}) {
    GR_PROF_SCOPE("choose");
    const bool chprobe = std::getenv("GR_CHPROBE") != nullptr;
    if (chprobe) {
        fprintf(stderr, "choosein count=%zu ncols=%zu fixed=%zu extra=%s", count, columns.size(), fixed_count,
                extra_fixed.empty() ? "[]" : "[");
        if (!extra_fixed.empty()) {
            std::string xs;
            for (size_t i = 0; i < extra_fixed.size(); ++i) {
                xs += std::to_string(extra_fixed[i]);
                if (i + 1 < extra_fixed.size()) xs += ", ";
            }
            fprintf(stderr, "%s]", xs.c_str());
        }
        fprintf(stderr, "\n");
        for (size_t i = 0; i < columns.size(); ++i) {
            fprintf(stderr, "col%zu|", i);
            for (size_t j = 0; j < columns[i].size(); ++j)
                fprintf(stderr, "%s%d", j ? "," : "", columns[i][j]);
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "costs|");
        for (size_t i = 0; i < costs.size(); ++i) {
            unsigned char b[8];
            memcpy(b, &costs[i], 8);
            if (i) fprintf(stderr, ",");
            for (int k = 0; k < 8; k++) fprintf(stderr, "%02x", b[k]);
        }
        fprintf(stderr, "\n");
    }
    // build rows: sample -> columns covering it
    size_t max_idx = 0;
    for (const auto& col : columns)
        for (int32_t i : col) max_idx = std::max(max_idx, (size_t)i + 1);
    size_t nsamples = max_idx;
    std::vector<std::vector<size_t>> rows(nsamples);
    for (size_t k = 0; k < columns.size(); ++k)
        for (int32_t i : columns[k]) rows[i].push_back(k);

    std::vector<char> required(nsamples, 0);
    size_t offset_count = 0;
    for (size_t k = 0; k < count && k < columns.size(); ++k)
        for (int32_t i : columns[k]) required[i] = 1;
    (void)offset_count;

    std::vector<int> degree(nsamples);
    for (size_t i = 0; i < nsamples; ++i) degree[i] = (int)rows[i].size();

    // stable argsort of degree, filtered to required
    std::vector<size_t> order(nsamples);
    for (size_t i = 0; i < nsamples; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return degree[a] < degree[b]; });
    std::vector<size_t> filtered;
    for (size_t i : order)
        if (required[i]) filtered.push_back(i);

    std::set<size_t> fixed;
    for (size_t k = 0; k < std::min(fixed_count, count); ++k) fixed.insert(k);
    for (size_t k : extra_fixed) fixed.insert(k);

    std::vector<size_t> best(count);
    for (size_t k = 0; k < count; ++k) best[k] = k;
    for (size_t k : extra_fixed) best.push_back(k);

    auto chlog = [&](const char* tag, double exponent, const std::set<size_t>& s) {
        if (!chprobe) return;
        fprintf(stderr, "ch e%g %s=[", exponent, tag);
        bool first = true;
        for (size_t x : s) {
            fprintf(stderr, "%s%zu", first ? "" : ",", x);
            first = false;
        }
        fprintf(stderr, "]\n");
    };
    auto chlogv = [&](const char* tag, double exponent, const std::vector<size_t>& v) {
        if (!chprobe) return;
        std::vector<size_t> s = v;
        std::sort(s.begin(), s.end());
        fprintf(stderr, "ch e%g %s=[", exponent, tag);
        for (size_t i = 0; i < s.size(); ++i) fprintf(stderr, "%s%zu", i ? "," : "", s[i]);
        fprintf(stderr, "]\n");
    };
    for (double exponent : {1.0, 2.5, 5.0}) {
        std::vector<double> weights(nsamples, 0.0);
        for (size_t i = 0; i < nsamples; ++i)
            weights[i] = required[i] ? 1.0 / std::pow(std::max((double)degree[i], 1.0), exponent) : 0.0;
        std::vector<size_t> selected;
        std::vector<int> coverage(nsamples, 0);
        for (size_t k : fixed) {
            if (k >= columns.size()) continue;
            selected.push_back(k);
            for (int32_t i : columns[k]) coverage[i] += 1;
            for (int32_t i : columns[k]) weights[i] = 0;
        }
        for (size_t p : filtered) {
            if (coverage[p]) continue;
            // pick column covering p with max weight/cost
            double bestkey = -1e300;
            size_t bestcol = rows[p].empty() ? SIZE_MAX : rows[p][0];
            for (size_t j : rows[p]) {
                // python weights[columns[j]].sum() - fancy-indexed gather then
                // numpy pairwise reduction, NOT a naive serial sum.
                std::vector<double> gathered(columns[j].size());
                for (size_t gi = 0; gi < columns[j].size(); ++gi) gathered[gi] = weights[columns[j][gi]];
                double wsum = npsum(gathered);
                double key = wsum / costs[j];
                if (key > bestkey) {
                    bestkey = key;
                    bestcol = j;
                }
            }
            if (bestcol == SIZE_MAX) continue;
            selected.push_back(bestcol);
            for (int32_t i : columns[bestcol]) coverage[i] += 1;
            for (int32_t i : columns[bestcol]) weights[i] = 0;
        }
        chlogv("greedy", exponent, selected);
        // python keep = set(selected): CPython hash-table semantics - iteration
        // order is observable in the swap scan below, so emulate it exactly.
        gr::PySetI64 keep;
        for (size_t k : selected) keep.add((int64_t)k);
        // redundancy removal, smallest coverage-count first
        std::vector<size_t> sorted_sel = selected;
        std::stable_sort(sorted_sel.begin(), sorted_sel.end(), [&](size_t a, size_t b) {
            return columns[a].size() < columns[b].size();
        });
        for (size_t k : sorted_sel) {
            if (fixed.count(k)) continue;
            bool any_private = false;
            for (int32_t i : columns[k])
                if (coverage[i] == 1 && required[i]) {
                    any_private = true;
                    break;
                }
            if (!any_private) {
                for (int32_t i : columns[k]) coverage[i] -= 1;
                keep.discard((int64_t)k);
            }
        }
        {
            std::vector<int64_t> order64 = keep.iteration_order();
            std::set<size_t> sortedk(order64.begin(), order64.end());
            chlog("dedup", exponent, sortedk);
        }
        // swap phase: larger primitives replacing multiple selections
        for (int round = 0; round < 4; ++round) {
            // python swaps is a dict: first-mention insertion order, stable
            // sorted() tie-break. Track insertion order alongside the map.
            std::map<size_t, size_t> swaps_index;
            std::vector<std::pair<size_t, std::vector<size_t>>> swaps_vec;
            std::vector<int64_t> keep_order64 = keep.iteration_order();
            for (int64_t k64 : keep_order64) {
                size_t k = (size_t)k64;
                // unique samples of k
                std::vector<int32_t> unique;
                for (int32_t i : columns[k])
                    if (coverage[i] == 1 && required[i]) unique.push_back(i);
                if (unique.empty()) continue;
                size_t p = unique[0];
                int mindeg = degree[p];
                for (int32_t i : unique)
                    if (degree[i] < mindeg) {
                        mindeg = degree[i];
                        p = i;
                    }
                for (size_t j : rows[p])
                    if (!keep.contains((int64_t)j)) {
                        auto it = swaps_index.find(j);
                        if (it == swaps_index.end()) {
                            swaps_index[j] = swaps_vec.size();
                            swaps_vec.push_back({j, {k}});
                        } else {
                            swaps_vec[it->second].second.push_back(k);
                        }
                    }
            }
            bool changed = false;
            // sort by descending list length (stable, insertion order tiebreak)
            std::vector<std::pair<size_t, std::vector<size_t>>> swap_list = swaps_vec;
            std::stable_sort(swap_list.begin(), swap_list.end(), [](const auto& a, const auto& b) {
                return a.second.size() > b.second.size();
            });
            for (auto& [j, remove_all] : swap_list) {
                std::vector<size_t> remove;
                for (size_t k : remove_all)
                    if (!fixed.count(k)) remove.push_back(k);
                if (remove.size() < 2) break;
                for (int32_t i : columns[j]) coverage[i] += 1;
                std::vector<size_t> dropped;
                for (size_t k : remove) {
                    if (!keep.contains((int64_t)k)) continue;
                    bool any_private = false;
                    for (int32_t i : columns[k])
                        if (coverage[i] == 1 && required[i]) {
                            any_private = true;
                            break;
                        }
                    if (!any_private) {
                        for (int32_t i : columns[k]) coverage[i] -= 1;
                        dropped.push_back(k);
                    }
                }
                if (dropped.size() >= 2) {
                    for (size_t k : dropped) keep.discard((int64_t)k);
                    keep.add((int64_t)j);
                    changed = true;
                } else {
                    for (int32_t i : columns[j]) coverage[i] -= 1;
                    for (size_t k : dropped)
                        for (int32_t i : columns[k]) coverage[i] += 1;
                }
            }
            if (chprobe) {
                fprintf(stderr, "ch e%g swap%d=[", exponent, round);
                std::vector<int64_t> order64 = keep.iteration_order();
                std::vector<int64_t> sortedk = order64;
                std::sort(sortedk.begin(), sortedk.end());
                bool first = true;
                for (int64_t x : sortedk) {
                    fprintf(stderr, "%s%lld", first ? "" : ",", (long long)x);
                    first = false;
                }
                fprintf(stderr, "] changed=%s\n", changed ? "True" : "False");
            }
            if (!changed) break;
        }
        if ((size_t)keep.size() < best.size()) {
            std::vector<int64_t> order64 = keep.iteration_order();
            best = std::vector<size_t>(order64.begin(), order64.end());
            std::sort(best.begin(), best.end());  // python best = sorted(keep)
        }
    }
    return best;
}

Piece trim_square(const Piece& piece, const std::vector<Cplx>& priv, double margin) {
    Cplx o = piece.origin, x = piece.x, y = piece.y;
    double det = cross(x, y);
    double umin = 1e300, umax = -1e300, vmin = 1e300, vmax = -1e300;
    for (Cplx p : priv) {
        double u = cross(p - o, y) / det;
        double v = cross(x, p - o) / det;
        umin = std::min(umin, u);
        umax = std::max(umax, u);
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
    }
    double du = margin * std::abs(y) / std::abs(det);
    double dv = margin * std::abs(x) / std::abs(det);
    double left = std::max(0.0, umin - du), right = std::min(1.0, umax + du);
    double top = std::max(0.0, vmin - dv), bottom = std::min(1.0, vmax + dv);
    if ((right - left) * (bottom - top) > 0.75) return piece;
    return {"square", o + numpy_smul(left, x) + numpy_smul(top, y), numpy_smul(right - left, x), numpy_smul(bottom - top, y)};
}

bool ellipse_contained(const Piece& piece, const Edges& edges) {
    Cplx o = piece.origin, x = piece.x, y = piece.y;
    double det = cross(x, y);
    if (std::abs(det) < 1e-10) return false;
    for (size_t i = 0; i < edges.a.size(); ++i) {
        Cplx za = edges.a[i] - o, zb = edges.b[i] - o;
        double px = cross(za, y) / det - 0.5;
        double py = cross(x, za) / det - 0.5;
        double qx = cross(zb, y) / det - 0.5;
        double qy = cross(x, zb) / det - 0.5;
        double dx = qx - px, dy = qy - py;
        double len = dx * dx + dy * dy;
        double t = 0;
        if (len > 1e-12) t = std::min(1.0, std::max(0.0, -(px * dx + py * dy) / len));
        double cx = px + t * dx, cy = py + t * dy;
        if (!(cx * cx + cy * cy >= 0.25 * (1 - 1e-8))) return false;
    }
    return true;
}

Piece grow_ellipse(const Piece& piece, const Edges& edges) {
    if (piece.name != "full-circle") return piece;
    Cplx o = piece.origin, x = piece.x, y = piece.y;
    auto scaled = [&](double sx, double sy) -> Piece {
        Cplx dx = x * sx, dy = y * sy;
        Cplx center = o + (x + y) / 2.0;
        return Piece{"full-circle", center - (dx + dy) / 2.0, dx, dy};
    };
    double sx = 1.0, sy = 1.0;
    for (int rep = 0; rep < 2; ++rep) {
        for (int axis = 0; axis < 2; ++axis) {
            auto probe = [&](double t) {
                return axis == 0 ? scaled(sx * t, sy) : scaled(sx, sy * t);
            };
            double lo, hi;
            if (ellipse_contained(probe(1.5), edges)) {
                lo = 1.5;
                hi = 3.0;
                while (hi < 64 && ellipse_contained(probe(hi), edges)) {
                    lo = hi;
                    hi *= 2;
                }
            } else if (ellipse_contained(probe(1.001), edges)) {
                lo = 1.0;
                hi = 1.5;
            } else {
                continue;
            }
            for (int it = 0; it < 8; ++it) {
                double mid = (lo + hi) / 2;
                if (ellipse_contained(probe(mid), edges)) lo = mid;
                else hi = mid;
            }
            if (lo > 1.01) {
                if (axis == 0) sx *= lo;
                else sy *= lo;
            }
        }
    }
    if (sx == 1.0 && sy == 1.0) return piece;
    return scaled(sx, sy);
}

Piece grow_square(const Piece& piece, const Edges& edges) {
    if (piece.name != "square") return piece;
    Cplx o = piece.origin, x = piece.x, y = piece.y;
    auto build = [&](Cplx o, Cplx x, Cplx y, int side, double t) -> Piece {
        if (side == 0) return Piece{"square", o, numpy_smul(1 + t, x), y};
        if (side == 1) return Piece{"square", o - numpy_smul(t, x), numpy_smul(1 + t, x), y};
        if (side == 2) return Piece{"square", o, x, numpy_smul(1 + t, y)};
        return Piece{"square", o - numpy_smul(t, y), x, numpy_smul(1 + t, y)};
    };
    for (int rep = 0; rep < 2; ++rep) {
        for (int side = 0; side < 4; ++side) {
            Piece probe = build(o, x, y, side, 1);
            double lo, hi;
            if (contained(probe, edges)) {
                lo = 1.0;
                hi = 2.0;
                while (hi < 64 && contained(build(o, x, y, side, hi), edges)) {
                    lo = hi;
                    hi *= 2;
                }
            } else {
                lo = 0.0;
                hi = 1.0;
            }
            for (int it = 0; it < 8; ++it) {
                double mid = (lo + hi) / 2;
                if (contained(build(o, x, y, side, mid), edges)) lo = mid;
                else hi = mid;
            }
            if (lo > 1e-3) {
                Piece grown = build(o, x, y, side, lo);
                o = grown.origin;
                x = grown.x;
                y = grown.y;
            }
        }
    }
    return {"square", o, x, y};
}

// merge_patches: refit adjacent pieces; mutates pool/hits/coverage.
// Returns true when any merge happened.
bool merge_patches(std::vector<Piece>& pool, std::map<size_t, std::vector<int32_t>>& hits,
                   std::vector<size_t>& hits_order,
                   std::vector<int>& coverage, const std::vector<char>& required,
                   const std::vector<Cplx>& points, const Edges& edges, double margin,
                   const std::set<size_t>& protected_keys) {
    GR_PROF_SCOPE("merge_patches");
    // python iterates hits.items() in INSERTION order (dict), not key order.
    std::map<size_t, Cplx> private_centers;
    std::vector<size_t> private_order;
    for (size_t k : hits_order) {
        auto hit = hits.find(k);
        if (hit == hits.end()) continue;
        const auto& idx = hit->second;
        std::vector<size_t> unique;
        for (int32_t i : idx)
            if (required[i] && coverage[i] == 1) unique.push_back(i);
        if (!unique.empty() && !protected_keys.count(k)) {
            // python points[unique].mean() - numpy complex mean: pairwise
            // reduction of real and imaginary parts, then divide by count.
            std::vector<double> re(unique.size()), im(unique.size());
            for (size_t t = 0; t < unique.size(); ++t) {
                re[t] = points[unique[t]].real();
                im[t] = points[unique[t]].imag();
            }
            double n = (double)unique.size();
            private_centers[k] = Cplx(npsum_pairwise(re.data(), re.size()) / n,
                                      npsum_pairwise(im.data(), im.size()) / n);
            private_order.push_back(k);
        }
    }
    if (private_centers.size() < 2) return false;
    std::vector<size_t> keys;
    std::vector<std::pair<double, double>> centers;
    for (size_t k : private_order) {
        const Cplx& c = private_centers[k];
        keys.push_back(k);
        centers.emplace_back(c.real(), c.imag());
    }
    KDTree2 tree(centers);
    int k_neighbors = std::min(7, (int)keys.size());
    auto [distances, neighbors] = tree.query_self(k_neighbors);
    std::set<std::tuple<double, size_t, size_t>> pairs;
    for (size_t i = 0; i < keys.size(); ++i)
        for (size_t t = 0; t < neighbors[i].size(); ++t) {
            size_t j = neighbors[i][t];
            if (i == j) continue;
            double dist = distances[i][t];
            pairs.emplace(dist, std::min(i, j), std::max(i, j));
        }
    for (const auto& [dist, i, j] : pairs) {
        (void)dist;
        size_t k = keys[i], l = keys[j];
        if (!hits.count(k) || !hits.count(l)) continue;
        auto a = hits[k], b = hits[l];
        if (std::abs(private_centers[k] - private_centers[l]) > 60 * margin) continue;
        for (int32_t idx : a) coverage[idx] -= 1;
        for (int32_t idx : b) coverage[idx] -= 1;
        // python np.concatenate((a, b)) keeps duplicate indices; patch points
        // may repeat. Transcribe exactly - no dedupe.
        std::vector<Cplx> patch;
        std::vector<int32_t> both = a;
        both.insert(both.end(), b.begin(), b.end());
        for (int32_t idx : both) {
            if (coverage[idx] == 0 && required[idx]) {
                patch.push_back(points[idx]);
            }
        }
        for (int32_t idx : a) coverage[idx] += 1;
        for (int32_t idx : b) coverage[idx] += 1;
        if (patch.size() < 2) continue;
        Cplx direction = private_centers[l] - private_centers[k];
        std::vector<Cplx> axes = {pool[k].x, pool[k].y, pool[l].x, pool[l].y, direction, direction * Cplx(0, 1)};
        double limit = margin * margin * (double)(a.size() + b.size());
        std::vector<std::pair<double, Piece>> options;
        for (size_t m = 0; m < axes.size(); ++m) {
            for (size_t n = 0; n < m; ++n) {
                Cplx x = axes[m], y = axes[n];
                double det = cross(x, y);
                if (std::abs(det) <= 0.1 * std::abs(x) * std::abs(y)) continue;
                double umin = 1e300, umax = -1e300, vmin = 1e300, vmax = -1e300;
                for (Cplx p : patch) {
                    double u = cross(p, y) / det;
                    double v = cross(x, p) / det;
                    umin = std::min(umin, u);
                    umax = std::max(umax, u);
                    vmin = std::min(vmin, v);
                    vmax = std::max(vmax, v);
                }
                double du = margin * std::abs(y) / std::abs(det);
                double dv = margin * std::abs(x) / std::abs(det);
                Cplx o = (umin - du) * x + (vmin - dv) * y;
                Cplx dx = (umax - umin + 2 * du) * x;
                Cplx dy = (vmax - vmin + 2 * dv) * y;
                options.emplace_back(std::abs(cross(dx, dy)), Piece{"square", o, dx, dy});
            }
        }
        if (patch.size() >= 6) {
            auto fit = ellipse_fit(patch);
            if (fit) {
                Cplx o = fit->origin, x = fit->x, y = fit->y;
                double det = cross(x, y);
                if (std::abs(det) > 1e-9) {
                    double maxr2 = 0;
                    for (Cplx p : patch) {
                        Cplx z = p - o;
                        double u = cross(z, y) / det;
                        double v = cross(x, z) / det;
                        maxr2 = std::max(maxr2, (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5));
                    }
                    double grow = std::sqrt(maxr2 / 0.25) * 1.001;
                    Cplx center = o + (x + y) / 2.0;
                    Cplx dx = x * grow, dy = y * grow;
                    options.emplace_back(std::abs(cross(dx, dy)),
                                         Piece{"full-circle", center - (dx + dy) / 2.0, dx, dy});
                }
            }
        }
        std::stable_sort(options.begin(), options.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        bool merged = false;
        for (const auto& [size, piece] : options) {
            if (std::abs(cross(piece.x, piece.y)) > limit) break;
            if (piece.name == "square") {
                if (!contained(piece, edges)) continue;
            } else if (!ellipse_contained(piece, edges)) {
                continue;
            }
            auto replacement = sample_hits(piece, points);
            for (int32_t idx : a) coverage[idx] -= 1;
            for (int32_t idx : b) coverage[idx] -= 1;
            for (int32_t idx : replacement) coverage[idx] += 1;
            hits.erase(k);
            hits.erase(l);
            hits[pool.size()] = replacement;
            hits_order.push_back(pool.size());
            pool.push_back(piece);
            merged = true;
            break;
        }
        if (merged) return true;
    }
    return false;
}

}  // namespace

namespace {

// refine implementation (python region_fit.refine)
std::vector<Piece> refine(std::vector<Piece>& pool, const std::vector<size_t>& selected, size_t count,
                          const std::vector<double>& costs, std::vector<Cplx> points, KDTree2& border,
                          double tolerance, double step, const Edges& edges, size_t fixed_count,
                          const std::vector<size_t>& extra_fixed = {}) {
    GR_PROF_SCOPE("refine");
    // sort points by real coordinate - python points[np.argsort(points.real)]:
    // numpy x86-simd-sort argsort ordering, tie order included (NOT stable)
    {
        std::vector<double> keys(points.size());
        for (size_t i = 0; i < points.size(); ++i) keys[i] = points[i].real();
        std::vector<int64_t> order;
        xss_argsort_f64(keys.data(), keys.size(), order);
        std::vector<Cplx> sorted_points(points.size());
        for (size_t i = 0; i < order.size(); ++i) sorted_points[i] = points[order[i]];
        points = std::move(sorted_points);
    }
    std::vector<int> coverage(points.size(), 0);
    std::map<size_t, std::vector<int32_t>> hits;
    // python hits is a dict: iteration order is insertion order. Track it.
    std::vector<size_t> hits_order;
    for (size_t k : selected) {
        if (!hits.count(k)) hits_order.push_back(k);
        hits[k] = sample_hits(pool[k], points);
    }
    for (const auto& [k, idx] : hits)
        for (int32_t i : idx) coverage[i] += 1;
    std::vector<char> required(points.size(), 0);
    for (size_t k = 0; k < count; ++k) {
        std::vector<int32_t> idx;
        auto it = hits.find(k);
        if (it != hits.end()) idx = it->second;
        else idx = sample_hits(pool[k], points);
        for (int32_t i : idx) required[i] = 1;
    }
    // repair gaps
    std::vector<Cplx> gaps;
    for (size_t i = 0; i < points.size(); ++i)
        if (required[i] && coverage[i] == 0) gaps.push_back(points[i]);
    if (!gaps.empty()) {
        auto dists = border.query(coordinates(gaps));
        std::vector<Cplx> filtered;
        for (size_t i = 0; i < gaps.size(); ++i)
            if (dists[i] > 2.2 * tolerance) filtered.push_back(gaps[i]);
        gaps = filtered;
    }
    if (!gaps.empty()) {
        std::vector<std::vector<int32_t>> patches(pool.size());
        for (size_t pi = 0; pi < pool.size(); ++pi) {
            auto inside = contains(pool[pi], gaps);
            for (size_t gi = 0; gi < gaps.size(); ++gi)
                if (inside[gi]) patches[pi].push_back((int32_t)gi);
        }
        for (size_t k : choose(patches, count, costs)) {
            if (!hits.count(k)) hits_order.push_back(k);
            hits[k] = sample_hits(pool[k], points);
            for (int32_t i : hits[k]) coverage[i] += 1;
        }
    }

    auto contribution = [&](size_t k) {
        int n = 0;
        for (int32_t i : hits[k])
            if (required[i] && coverage[i] == 1) ++n;
        return n;
    };

    std::set<size_t> fixed;
    for (size_t k = 0; k < std::min(fixed_count, count); ++k) fixed.insert(k);
    for (size_t k : extra_fixed) fixed.insert(k);

    // python max(50, min(250, round(0.0015*required.sum()))) - round() is
    // round-half-even, nearbyint matches in the default rounding mode.
    long long required_total = 0;
    for (char r : required) required_total += r ? 1 : 0;
    double sliver_limit = std::max(50.0, std::min(250.0, std::nearbyint(0.0015 * (double)required_total)));

    auto remove_redundant = [&]() {
        std::vector<size_t> keys;
        for (size_t k : hits_order) if (hits.count(k)) keys.push_back(k);
        std::stable_sort(keys.begin(), keys.end(), [&](size_t a, size_t b) { return contribution(a) < contribution(b); });
        for (size_t k : keys) {
            if (!hits.count(k) || fixed.count(k)) continue;
            std::vector<size_t> priv;
            for (int32_t i : hits[k])
                if (required[i] && coverage[i] == 1) priv.push_back(i);
            bool drop = priv.empty();
            if (!drop && (double)priv.size() < sliver_limit) {
                std::vector<std::pair<double, double>> priv_coords;
                for (size_t i : priv) priv_coords.emplace_back(points[i].real(), points[i].imag());
                auto dists = border.query(priv_coords);
                double maxd = 0;
                for (double d : dists) maxd = std::max(maxd, d);
                if (maxd <= 2.2 * tolerance) drop = true;
            }
            if (drop) {
                for (int32_t i : hits[k]) coverage[i] -= 1;
                hits.erase(k);
            }
        }
    };

    // grow pieces before redundancy decisions
    std::vector<size_t> keys;
    for (size_t k : hits_order) if (hits.count(k)) keys.push_back(k);
    std::stable_sort(keys.begin(), keys.end(), [&](size_t a, size_t b) { return hits[a].size() < hits[b].size(); });
    for (size_t k : keys) {
        Piece grown = grow_ellipse(grow_square(pool[k], edges), edges);
        if (!(grown.origin == pool[k].origin && grown.x == pool[k].x && grown.y == pool[k].y && grown.name == pool[k].name)) {
            for (int32_t i : hits[k]) coverage[i] -= 1;
            pool[k] = grown;
            hits[k] = sample_hits(grown, points);
            for (int32_t i : hits[k]) coverage[i] += 1;
        }
    }
    remove_redundant();
    for (int round = 0; round < 30; ++round)
        if (!merge_patches(pool, hits, hits_order, coverage, required, points, edges, step / 3, fixed)) break;

    // trim squares
    keys.clear();
    for (size_t k : hits_order) if (hits.count(k)) keys.push_back(k);
    std::stable_sort(keys.begin(), keys.end(), [&](size_t a, size_t b) { return hits[a].size() > hits[b].size(); });
    for (size_t k : keys) {
        if (!hits.count(k)) continue;
        if (pool[k].name != "square") continue;
        std::vector<Cplx> priv;
        std::vector<int32_t> priv_idx;
        for (int32_t i : hits[k])
            if (required[i] && coverage[i] == 1) {
                priv.push_back(points[i]);
                priv_idx.push_back(i);
            }
        if (priv.empty()) {
            for (int32_t i : hits[k]) coverage[i] -= 1;
            hits.erase(k);
            continue;
        }
        Piece smaller = trim_square(pool[k], priv, std::max(5 * tolerance, 2 * step));
        if (!(smaller.origin == pool[k].origin && smaller.x == pool[k].x && smaller.y == pool[k].y)) {
            std::vector<int32_t> idx = hits[k];
            for (int32_t i : idx) coverage[i] -= 1;
            // restrict hits to points inside the smaller piece
            std::vector<Cplx> pts;
            for (int32_t i : idx) pts.push_back(points[i]);
            auto inside = contains(smaller, pts);
            std::vector<int32_t> newhits;
            for (size_t ii = 0; ii < idx.size(); ++ii)
                if (inside[ii]) newhits.push_back(idx[ii]);
            hits[k] = newhits;
            for (int32_t i : hits[k]) coverage[i] += 1;
            pool[k] = smaller;
        }
    }
    remove_redundant();
    std::vector<Piece> out;
    for (const auto& [k, idx] : hits) out.push_back(pool[k]);
    return out;
}

}  // namespace

std::vector<Piece> curved_rims(const std::vector<std::vector<Cplx>>& contours, double tolerance, bool evenodd) {
    GR_PROF_SCOPE("curved_rims");
    std::vector<Piece> out;
    Edges edges = segments(contours);
    for (const auto& loop : contours) {
        std::vector<Cplx> p;
        for (size_t i = 0; i < loop.size(); ++i)
            if (std::abs(loop[i] - at(loop, (long long)i - 1)) > 1e-7) p.push_back(loop[i]);
        if (p.size() < 5) continue;
        // largest step starts the cycle - python abs() here is numpy array abs
        // (np.roll output), i.e. numpy cabs scaling semantics.
        size_t imax = 0;
        double maxstep = -1;
        for (size_t i = 0; i < p.size(); ++i) {
            double s = numpy_cabs(p[(i + 1) % p.size()] - p[i]);
            if (s > maxstep) {
                maxstep = s;
                imax = i;
            }
        }
        Cplx a = p[imax], b = p[(imax + 1) % p.size()];
        int count = winding({(a + b) / 2.0 + Cplx(0, 1) * (b - a) * 1e-6}, edges)[0];
        bool inside = evenodd ? (count % 2 != 0) : (count != 0);
        if (!inside) std::reverse(p.begin(), p.end());
        size_t np = p.size();
        std::vector<Cplx> cycle(2 * np);
        for (size_t i = 0; i < 2 * np; ++i) cycle[i] = p[i % np];
        struct Option {
            double score;
            size_t i, n;
            Piece piece;
        };
        std::vector<Option> options;
        for (size_t n = 3; n < std::min((size_t)80, np); ++n) {
            std::vector<std::vector<Cplx>> runs(np);
            std::vector<double> sweep(np);
            std::vector<char> valid(np, 0);
            std::vector<std::vector<Cplx>> arcs;
            std::vector<size_t> arc_index;
            std::vector<char> arc_neg;
            for (size_t i = 0; i < np; ++i) {
                for (size_t k = 0; k <= n; ++k) runs[i].push_back(cycle[i + k]);
                // turns = angle ratios of consecutive diffs - python divides
                // complex arrays (numpy cdiv) and row-sums with numpy pairwise
                // ordering.
                std::vector<double> turns;
                bool distributed = true;
                bool all_neg = true, all_pos = true;
                for (size_t k = 0; k + 1 < n; ++k) {
                    Cplx d1 = runs[i][k + 1] - runs[i][k];
                    Cplx d2 = runs[i][k + 2] - runs[i][k + 1];
                    double ang = std::arg(numpy_cdiv(d2, d1));
                    turns.push_back(ang);
                    if (std::abs(ang) >= 1.25) distributed = false;
                    if (ang > 0) all_neg = false;
                    if (ang < 0) all_pos = false;
                }
                double sum = npsum(turns);
                sweep[i] = sum;
                bool v = std::abs(sum) < 2.1 && distributed;
                v = v && ((sum < -0.65 && all_neg) || (sum > 0.12 && all_pos));
                valid[i] = v;
                if (v) {
                    if (sum < 0) {
                        arcs.push_back(std::vector<Cplx>(runs[i].rbegin(), runs[i].rend()));
                        arc_neg.push_back(1);
                    } else {
                        arcs.push_back(runs[i]);
                        arc_neg.push_back(0);
                    }
                    arc_index.push_back(i);
                }
            }
            for (const auto& fit : fit_arcs(arcs)) {
                size_t j = arc_index[fit.index];
                size_t i = j;
                double limit = (sweep[i] < 0 ? 0.22 : 0.16) * tolerance;
                Cplx x = fit.x, y = fit.y;
                // python x,y are numpy complex128 scalars: abs() on those is
                // CPython/scalar complex abs - exactly std::abs here (verified
                // bitwise) - while x/0.9 is numpy cdiv reciprocal multiplication.
                if (fit.max_error > limit || std::abs(x) + std::abs(y) > 3 * std::abs(x - y)) continue;
                Piece piece;
                double score;
                if (sweep[i] < 0) {
                    x = numpy_cdiv(x, Cplx(0.9, 0));
                    y = numpy_cdiv(y, Cplx(0.9, 0));
                    piece = {"quarter-circle-outline", fit.center + x + y, -x, -y};
                    score = std::abs(sweep[i]) * (double)n / (1 + std::abs(x - y) / (20 * tolerance));
                } else {
                    piece = {"quarter-circle", fit.center + x + y, -x, -y};
                    score = (double)n * std::abs(x - y);
                }
                options.push_back({score, i, n, piece});
            }
        }
        std::stable_sort(options.begin(), options.end(), [](const Option& a, const Option& b) { return a.score > b.score; });
        std::vector<char> used(np, 0);
        for (const auto& opt : options) {
            size_t used_count = 0;
            for (size_t t = 0; t < opt.n; ++t)
                if (used[(opt.i + t) % np]) ++used_count;
            if ((double)used_count / opt.n < 0.55) {
                for (size_t t = 0; t < opt.n; ++t) used[(opt.i + t) % np] = 1;
                out.push_back(opt.piece);
            }
        }
    }
    if (std::getenv("GR_VF_CR")) {
        static int cr_base = 0;
        unsigned char b[8];
        char buf[24];
        auto hb = [&](double v) {
            memcpy(b, &v, 8);
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        fprintf(stderr, "curved_rims n=%zu\n", out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            const Piece& pp = out[i];
            fprintf(stderr, "cr_%zu|%s|%s|%s|%s|%s|%s|%s\n", cr_base + i, pp.name.c_str(),
                    hb(pp.origin.real()).c_str(), hb(pp.origin.imag()).c_str(),
                    hb(pp.x.real()).c_str(), hb(pp.x.imag()).c_str(),
                    hb(pp.y.real()).c_str(), hb(pp.y.imag()).c_str());
        }
        cr_base += (int)out.size();
    }
    return out;
}

namespace detail {

std::vector<Piece> refine(std::vector<Piece>& pool, const std::vector<size_t>& selected, size_t count,
                          const std::vector<double>& costs, std::vector<Cplx> points, KDTree2& border,
                          double tolerance, double step, const Edges& edges, size_t fixed_count,
                          const std::vector<size_t>& extra_fixed) {
    return gr::vf::refine(pool, selected, count, costs, points, border, tolerance, step, edges, fixed_count, extra_fixed);
}

std::vector<size_t> choose(const std::vector<std::vector<int32_t>>& columns, size_t count,
                           const std::vector<double>& costs, size_t fixed_count,
                           const std::vector<size_t>& extra_fixed) {
    return gr::vf::choose(columns, count, costs, fixed_count, extra_fixed);
}

std::vector<std::pair<double, double>> coordinates(const std::vector<Cplx>& z) {
    return gr::vf::coordinates(z);
}
std::pair<std::vector<Cplx>, std::vector<Cplx>> edge_samples(const Edges& edges, double spacing) {
    return gr::vf::edge_samples(edges, spacing);
}
std::vector<Cplx> interior_samples(const Edges& edges, double step) {
    return gr::vf::interior_samples(edges, step);
}
std::vector<Piece> candidates_gen(const std::vector<std::vector<Cplx>>& loops, const Edges& edges, double tolerance) {
    return gr::vf::candidates_gen(loops, edges, tolerance);
}
std::vector<Piece> annular_outlines(const std::vector<std::vector<Cplx>>& loops, const Edges& edges,
                                    double tolerance, bool evenodd) {
    return gr::vf::annular_outlines(loops, edges, tolerance, evenodd);
}
std::vector<int32_t> sample_hits(const Piece& piece, const std::vector<Cplx>& points) {
    return gr::vf::sample_hits(piece, points);
}
bool ellipse_contained(const Piece& piece, const Edges& edges) {
    return gr::vf::ellipse_contained(piece, edges);
}

}  // namespace detail

}  // namespace gr::vf
