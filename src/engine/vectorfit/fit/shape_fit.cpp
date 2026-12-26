#include "vectorfit/fit/shape_fit.hpp"

static std::string fbhex(double v) {
    unsigned char b[8];
    memcpy(b, &v, 8);
    char buf[24];
    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    return buf;
}


#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "exact/lapack_bind.hpp"
#include <array>
#include <tuple>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace gr::vf {

namespace {

constexpr double PI = 3.14159265358979323846;

inline Cplx at(const std::vector<Cplx>& v, long long i) {
    long long n = (long long)v.size();
    return v[((i % n) + n) % n];
}

}  // namespace

std::vector<Piece> overlap_seams(std::vector<Piece> parts, double tolerance) {
    std::vector<std::pair<size_t, std::vector<Cplx>>> polygons;
    // key: sorted rounded endpoints; value: (piece index, vertex index, side)
    std::map<std::pair<std::pair<double, double>, std::pair<double, double>>,
             std::vector<std::tuple<size_t, size_t, double>>> edges;

    for (size_t index = 0; index < parts.size(); ++index) {
        const Piece& pc = parts[index];
        if (pc.name != "square" && pc.name != "slope") continue;
        std::vector<Cplx> vertices = {pc.origin + pc.x, pc.origin + pc.x + pc.y, pc.origin + pc.y};
        if (pc.name == "square") vertices.push_back(pc.origin);
        polygons.emplace_back(index, vertices);
        for (size_t i = 0; i < vertices.size(); ++i) {
            Cplx b = vertices[i];
            Cplx a = at(vertices, (long long)i - 1);
            auto rnd = [](double v) { return std::round(v * 1e8) / 1e8; };
            std::pair<double, double> e0 = {rnd(a.real()), rnd(a.imag())};
            std::pair<double, double> e1 = {rnd(b.real()), rnd(b.imag())};
            if (e0 == e1) continue;
            double side = cross(b - a, at(vertices, (long long)i - 2) - a);
            auto key = std::minmax(e0, e1);
            double s = e0 < e1 ? side : -side;
            edges[key].emplace_back(index, i, s);
        }
    }

    std::map<std::pair<size_t, size_t>, size_t> shared;
    for (const auto& [key, entries] : edges) {
        if (entries.size() == 2 && std::get<2>(entries[0]) * std::get<2>(entries[1]) < 0) {
            auto [k1, i1, s1] = entries[0];
            auto [k2, i2, s2] = entries[1];
            shared[{k1, i1}] = k2;
            shared[{k2, i2}] = k1;
        }
    }
    if (shared.empty()) return parts;

    auto inside = [](const std::vector<Cplx>& poly, Cplx p, double margin) {
        bool all_pos = true, all_neg = true;
        for (size_t i = 0; i < poly.size(); ++i) {
            Cplx edge = at(poly, i) - at(poly, (long long)i - 1);
            double s = cross(edge, p - at(poly, (long long)i - 1)) / std::max(std::abs(edge), 1e-12);
            if (s < -margin) all_pos = false;
            if (s > margin) all_neg = false;
        }
        return all_pos || all_neg;
    };

    double span = 0;
    for (const auto& [k, poly] : polygons)
        for (Cplx p : poly)
            for (Cplx q : poly) span = std::max(span, std::abs(p - q));

    double width = std::max(span / 200.0, 2.0 * tolerance);
    std::map<size_t, std::vector<Cplx>> originals;
    for (const auto& [k, v] : polygons) originals[k] = v;

    for (const auto& [k, vertices] : polygons) {
        std::vector<Cplx> shifts(vertices.size(), Cplx(0, 0));
        for (size_t i = 0; i < vertices.size(); ++i) {
            Cplx b = vertices[i];
            auto it = shared.find({k, i});
            if (it == shared.end()) continue;
            Cplx a = at(vertices, (long long)i - 1);
            Cplx da = a - at(vertices, (long long)i - 2);
            Cplx db = b - at(vertices, (long long)i + 1);
            double height = std::abs(cross(b - a, da)) / std::abs(b - a);
            const std::vector<Cplx>& poly = originals[it->second];
            for (auto [jraw, direction] : {std::pair<long long, Cplx>{(long long)i - 1, da}, {(long long)i, db}}) {
                long long jmod = ((jraw % (long long)vertices.size()) + (long long)vertices.size()) % (long long)vertices.size();
                double factor = std::min({width / height, 2.5 * width / std::abs(direction), 0.06});
                while (factor > 1e-4 &&
                       !inside(poly, vertices[jmod] + shifts[jmod] + factor * direction, span / 1024.0)) {
                    factor /= 2;
                }
                if (factor > 1e-4) shifts[jmod] += factor * direction;
            }
        }
        Cplx a = vertices[0] + shifts[0];
        Cplx b = vertices[1] + shifts[1];
        Cplx c = vertices[2] + shifts[2];
        Piece out;
        out.name = parts[k].name;
        out.origin = a + c - b;
        out.x = b - c;
        out.y = b - a;
        parts[k] = out;
    }
    return parts;
}

namespace {

// lstsq for the 5-parameter ellipse fit (normal equations, partial pivot)
std::vector<double> lstsq5(std::vector<std::array<double, 5>>& A, std::vector<double>& b) {
    // normal equations M x = c with M = A^T A, c = A^T b
    double M[5][5]{};
    double c[5]{};
    for (size_t r = 0; r < A.size(); ++r) {
        for (int i = 0; i < 5; ++i) {
            c[i] += A[r][i] * b[r];
            for (int j = 0; j < 5; ++j) M[i][j] += A[r][i] * A[r][j];
        }
    }
    // gaussian elimination
    for (int col = 0; col < 5; ++col) {
        int pivot = col;
        for (int row = col + 1; row < 5; ++row)
            if (std::abs(M[row][col]) > std::abs(M[pivot][col])) pivot = row;
        if (pivot != col) {
            for (int k = 0; k < 5; ++k) std::swap(M[pivot][k], M[col][k]);
            std::swap(c[pivot], c[col]);
        }
        double d = M[col][col];
        if (std::abs(d) < 1e-300) return {};
        for (int row = col + 1; row < 5; ++row) {
            double factor = M[row][col] / d;
            for (int k = col; k < 5; ++k) M[row][k] -= factor * M[col][k];
            c[row] -= factor * c[col];
        }
    }
    std::vector<double> x(5, 0.0);
    for (int row = 4; row >= 0; --row) {
        double sum = c[row];
        for (int k = row + 1; k < 5; ++k) sum -= M[row][k] * x[k];
        x[row] = sum / M[row][row];
    }
    return x;
}

// ellipse fit from shape_fit.ellipse; returns piece or nullopt.
// Exact numpy replication: lstsq through the scipy-openblas dgelsd binary
// (numpy's own), eigh through its dsyevd, matvec/dot using numpy's observed
// n=2 orderings (matvec: fma(a0,x0, a1*x1); dot: naive). The analytic
// eigensolve this replaces diverged in ulps and flipped fit acceptance.
static bool ell_probe_enabled() {
    static bool enabled = std::getenv("GR_VF_ELL") != nullptr;
    return enabled;
}
static int ell_probe_counter = 0;

std::optional<Piece> ellipse_fit_impl(const std::vector<Cplx>& points) {
    int ell_idx = -1;
    if (ell_probe_enabled()) {
        ell_idx = ell_probe_counter++;
        auto hb = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        fprintf(stderr, "ell%d nin=%zu\n", ell_idx, points.size());
        for (size_t i = 0; i < points.size(); ++i)
            fprintf(stderr, "ell%d_p%zu|%s|%s\n", ell_idx, i,
                    hb(points[i].real()).c_str(), hb(points[i].imag()).c_str());
    }
    int64_t m = (int64_t)points.size();
    double mx = 0, my = 0;
    for (Cplx p : points) {
        mx += p.real();
        my += p.imag();
    }
    mx /= points.size();
    my /= points.size();
    // row-major basis rows [x*x, 2*x*y, y*y, x, y] - 2*x*y is (2*x)*y elementwise
    std::vector<double> basis((size_t)m * 5);
    std::vector<double> ones((size_t)m, 1.0);
    for (int64_t i = 0; i < m; ++i) {
        double x = points[i].real() - mx;
        double y = points[i].imag() - my;
        basis[(size_t)i * 5 + 0] = x * x;
        basis[(size_t)i * 5 + 1] = 2 * x * y;
        basis[(size_t)i * 5 + 2] = y * y;
        basis[(size_t)i * 5 + 3] = x;
        basis[(size_t)i * 5 + 4] = y;
    }
    // rcond=None -> finfo(float64).eps * max(n, m)
    double rcond = 2.220446049250313e-16 * (double)(m > 5 ? m : 5);
    std::vector<double> sol;
    if (!lapackbind::lstsq(basis, m, 5, ones, rcond, sol)) {
        // binding unavailable (dll missing): fall back to the analytic path's
        // input requirements being unmet - no fit, matching nothing, but the
        // engine is nonfunctional without the runtime dlls regardless.
        return std::nullopt;
    }
    double a = sol[0], b = sol[1], c = sol[2], d = sol[3], e = sol[4];
    // np.linalg.eigh([[a, b], [b, c]])
    double mat[4] = {a, b, b, c};
    double values[2], axes[4];  // axes row-major, eigenvector j = column j
    if (!lapackbind::eigh(mat, values, axes, 2)) return std::nullopt;
    double l1 = values[0], l2 = values[1];
    if (!(l1 > 0)) return std::nullopt;
    // delta = -0.5 * (axes.T @ [d, e]) / values
    // axes.T is non-contiguous, so numpy takes the plain-ordering matvec path
    // (verified bitwise); contiguous matvecs use the fma ordering instead.
    double t1 = axes[0] * d + axes[2] * e;  // axesT[0,0]=axes[0], axesT[0,1]=axes[2]
    double t2 = axes[1] * d + axes[3] * e;  // axesT[1,0]=axes[1], axesT[1,1]=axes[3]
    double delta1 = (-0.5 * t1) / l1;
    double delta2 = (-0.5 * t2) / l2;
    // center = mean + axes @ delta - same matvec ordering; row i of axes is
    // (axes[2i], axes[2i+1]) in the row-major linearization
    double cx = mx + std::fma(axes[0], delta1, axes[1] * delta2);
    double cy = my + std::fma(axes[2], delta1, axes[3] * delta2);
    Cplx center(cx, cy);
    // radii = sqrt((1 + values @ delta**2) / values) - n=2 dot is naive order
    double vv = l1 * (delta1 * delta1) + l2 * (delta2 * delta2);
    double r1 = std::sqrt((1 + vv) / l1);
    double r2 = std::sqrt((1 + vv) / l2);
    // (axes*radii).T rows: u = column 0 of axes scaled by r1 = (axes[0], axes[2]),
    // v = column 1 scaled by r2 = (axes[1], axes[3])
    Cplx u(axes[0] * r1, axes[2] * r1);
    Cplx v(axes[1] * r2, axes[3] * r2);
    Piece out;
    out.name = "full-circle";
    out.origin = center - u - v;
    out.x = 2.0 * u;
    out.y = 2.0 * v;
    if (ell_idx >= 0) {
        auto hb = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        fprintf(stderr, "ell%d out|%s|%s|%s|%s|%s|%s\n", ell_idx,
                hb(out.origin.real()).c_str(), hb(out.origin.imag()).c_str(),
                hb(out.x.real()).c_str(), hb(out.x.imag()).c_str(),
                hb(out.y.real()).c_str(), hb(out.y.imag()).c_str());
    }
    return out;
}

// generator-equivalent: collect candidate pieces in yield order
std::vector<Piece> candidates(const std::vector<Cplx>& points) {
    std::vector<Piece> out;
    size_t n = points.size();
    if (n >= 6) {
        auto fit = ellipse_fit_impl(points);
        if (fit) out.push_back(*fit);
    }
    std::vector<Cplx> directions(n);
    for (size_t i = 0; i < n; ++i) directions[i] = points[i] - at(points, (long long)i - 1);
    for (Cplx d : directions)
        if (d == Cplx(0, 0)) return out;
    std::vector<Cplx> unit(n);
    for (size_t i = 0; i < n; ++i) unit[i] = directions[i] / std::abs(directions[i]);
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
        return -std::abs(unit[x] - unit[(x + 1) % n]) < -std::abs(unit[y] - unit[(y + 1) % n]);
    });
    std::vector<size_t> t3(order.begin(), order.begin() + 3);
    std::sort(t3.begin(), t3.end());
    Cplx a = points[t3[0]], b = points[t3[1]], c = points[t3[2]];
    {
        Piece p;
        p.name = "slope";
        p.origin = a + c - b;
        p.x = b - a;
        p.y = b - c;
        out.push_back(p);
    }
    // three quarter-circle rotations
    std::array<std::tuple<Cplx, Cplx, Cplx>, 3> rots = {
        std::make_tuple(a, b, c), {b, c, a}, {c, a, b}};
    for (auto [center, l, r] : rots) {
        Piece p;
        p.name = "quarter-circle";
        p.origin = l + r - center;
        p.x = center - l;
        p.y = center - r;
        out.push_back(p);
    }
    if (n < 4) return out;
    std::vector<size_t> t4(order.begin(), order.begin() + 4);
    std::sort(t4.begin(), t4.end());
    a = points[t4[0]];
    b = points[t4[1]];
    c = points[t4[2]];
    Cplx d = points[t4[3]];
    {
        Piece p;
        p.name = "square";
        p.origin = a;
        p.x = b - a;
        p.y = d - a;
        out.push_back(p);
    }
    for (int rep = 0; rep < 4; ++rep) {
        Cplx center = (a + 10.0 * (d - a) + b + 10.0 * (c - b)) / 2.0;
        Piece p;
        p.name = "quarter-circle-outline";
        p.origin = a + b - center;
        p.x = center - a;
        p.y = center - b;
        out.push_back(p);
        // rotate a,b,c,d = b,c,d,a
        Cplx tmp = a;
        a = b;
        b = c;
        c = d;
        d = tmp;
    }
    return out;
}

}  // namespace

static std::optional<Piece> fit_contour_impl(const std::vector<Cplx>& points, double tolerance, bool no_shear) {
    if (points.size() < 4) return std::nullopt;
    double target = std::abs(area(points));
    if (!target) return std::nullopt;
    // samples: points + midpoint samples with previous vertex (roll by 1)
    std::vector<Cplx> samples = points;
    for (size_t i = 0; i < points.size(); ++i)
        samples.push_back((points[i] + at(points, (long long)i - 1)) / 2.0);

    std::map<std::string, double> fractions = {
        {"square", 1.0}, {"slope", 0.5}, {"full-circle", PI / 4},
        {"quarter-circle", PI / 4}, {"quarter-circle-outline", PI * 0.19 / 4},
    };
    std::optional<Piece> best;
    double score = 1e300;
    for (const Piece& piece : candidates(points)) {
        const std::string& name = piece.name;
        Cplx x = piece.x, y = piece.y;
        double det = cross(x, y);
        double mismatch = std::abs(std::abs(det) * fractions[name] - target) / target;
        if (!det || mismatch > 0.04) continue;
        if (no_shear && std::abs((std::conj(x) * y).real()) > 1e-8 * std::abs(det)) continue;
        // vectorized error evaluation per sample
        std::vector<double> errors(samples.size());
        for (size_t s = 0; s < samples.size(); ++s) {
            Cplx delta = samples[s] - piece.origin;
            double u = 1 - cross(delta, y) / det;
            double v = 1 - cross(x, delta) / det;
            double err;
            if (name == "full-circle") {
                double uu = u - 0.5, vv = v - 0.5;
                double scale = 0.5 / std::max(std::hypot(uu, vv), 1e-12);
                err = std::abs((uu * x + vv * y) * (1 - scale));
            } else {
                double du = std::min(1.0, std::max(0.0, u));
                double dv = std::min(1.0, std::max(0.0, v));
                err = std::min(std::abs((u - du) * x + v * y), std::abs(u * x + (v - dv) * y));
                if (name == "square") {
                    err = std::min(err, std::min(std::abs((u - du) * x + (v - 1) * y),
                                                 std::abs((u - 1) * x + (v - dv) * y)));
                } else if (name == "slope") {
                    err = std::min(err, std::abs((u - du) * x + (v - 1 + du) * y));
                } else {
                    double length = std::max(std::hypot(du, dv), 1e-12);
                    if (name == "quarter-circle-outline") {
                        double duc = std::min(du, 0.9);
                        double dvc = std::min(dv, 0.9);
                        err = std::min(std::abs((u - duc) * x + v * y), std::abs(u * x + (v - dvc) * y));
                    }
                    for (double r : (name == "quarter-circle-outline" ? std::vector<double>{0.9, 1.0} : std::vector<double>{1.0})) {
                        err = std::min(err, std::abs((u - r * du / length) * x + (v - r * dv / length) * y));
                    }
                }
            }
            errors[s] = err;
        }
        double mean = 0, maxe = 0;
        for (double e : errors) {
            mean += e;
            maxe = std::max(maxe, e);
        }
        mean /= errors.size();
        double cost = mean + mismatch * std::sqrt(target);
        if (maxe <= tolerance && cost < score) {
            best = piece;
            score = cost;
        }
    }
    return best;
}

namespace {

// cap fit from shape_fit.cap; returns (center, error) or nullopt
std::optional<std::pair<Cplx, double>> cap_fit(const std::vector<Cplx>& run, double tolerance) {
    Cplx a = run.front(), b = run.back();
    Cplx chord = b - a;
    if (chord == Cplx(0, 0)) return std::nullopt;
    std::vector<std::pair<double, double>> pairs;
    for (size_t i = 1; i + 1 < run.size(); ++i) {
        Cplx z = numpy_cdiv(run[i] - a, chord);
        if (!(z.real() > 0 && z.real() < 1) || z.imag() >= 0) return std::nullopt;
        double f = std::sqrt(2 - std::pow(2 * z.real() - 1, 2.0)) - 1;
        if (std::getenv("GR_VF_CAPZ"))
            std::fprintf(stderr, "capz|p=%s,%s|a=%s,%s|ch=%s,%s|z=%s,%s|f=%s|h=%s\n",
                         fbhex(run[i].real()).c_str(), fbhex(run[i].imag()).c_str(),
                         fbhex(a.real()).c_str(), fbhex(a.imag()).c_str(),
                         fbhex(chord.real()).c_str(), fbhex(chord.imag()).c_str(),
                         fbhex(z.real()).c_str(), fbhex(z.imag()).c_str(),
                         fbhex(f).c_str(), fbhex(-z.imag()).c_str());
        pairs.emplace_back(f, -z.imag());
    }
    std::vector<double> ws, ns;
    for (auto [f, h] : pairs) { ws.push_back(f * f); ns.push_back(f * h); }
    double weight = pysum(ws);
    if (!weight) return std::nullopt;
    double num = 0;
    for (double v : ns) num += v;
    double k = num / weight;
    double maxerr = 0;
    for (auto [f, h] : pairs) maxerr = std::max(maxerr, std::abs(f * k - h));
    double error = maxerr * std::abs(chord);
    if (error > tolerance || k > 1) return std::nullopt;
    for (size_t i = 0; i + 1 < run.size(); ++i) {
        Cplx z = python_cdiv((run[i] + run[i + 1]) / 2.0 - a, chord);
        if (z.real() > 0 && z.real() < 1) {
            double f = std::sqrt(2 - std::pow(2 * z.real() - 1, 2.0)) - 1;
            if (std::abs(f * k + z.imag()) * std::abs(chord) > 2 * tolerance) return std::nullopt;
        }
    }
    Cplx center = (a + b) / 2.0 + Cplx(0, 1) * chord * k;
    if (std::getenv("GR_VF_CAP"))
        std::fprintf(stderr, "cap|k=%s|a=%s,%s|b=%s,%s|chord=%s,%s|center=%s,%s\n",
                 fbhex(k).c_str(), fbhex(a.real()).c_str(), fbhex(a.imag()).c_str(),
                 fbhex(b.real()).c_str(), fbhex(b.imag()).c_str(),
                 fbhex(chord.real()).c_str(), fbhex(chord.imag()).c_str(),
                 fbhex(center.real()).c_str(), fbhex(center.imag()).c_str());
    return std::make_pair(center, error);
}

bool clear_triangle(Cplx a, Cplx b, Cplx c, const std::vector<Cplx>& rest) {
    for (Cplx p : rest) {
        if (cross(b - a, p - a) >= 0 && cross(c - b, p - b) >= 0 && cross(a - c, p - c) >= 0)
            return false;
    }
    std::vector<Cplx> chain = {b};
    chain.insert(chain.end(), rest.begin(), rest.end());
    std::vector<Cplx> chain2 = rest;
    chain2.push_back(a);
    for (size_t idx = 0; idx < chain.size(); ++idx) {
        Cplx p = chain[idx], q = chain2[idx];
        for (auto [u, v] : {std::pair<Cplx, Cplx>{a, b}, {b, c}, {c, a}}) {
            if (cross(q - p, u - p) * cross(q - p, v - p) < 0 &&
                cross(v - u, p - u) * cross(v - u, q - u) < 0)
                return false;
        }
    }
    return true;
}

}  // namespace

std::pair<std::vector<Piece>, std::vector<Cplx>> fit_caps(std::vector<Cplx> points, double tolerance, bool opaque) {
    std::vector<Cplx> p = points;
    if (area(p) <= 0) std::reverse(p.begin(), p.end());
    std::vector<Piece> parts;
    size_t i = 0;
    int minimum = opaque ? 3 : 4;
    while (i + minimum < p.size()) {
        size_t end = i + 1;
        while (end + 1 < p.size() && cross(p[end] - p[end - 1], p[end + 1] - p[end]) > 0)
            ++end;
        size_t upper = std::min({end, i + 32, p.size() - 2 + i});
        for (long long j = (long long)upper; j > (long long)(i + minimum - 1); --j) {
            std::vector<Cplx> run(p.begin() + i, p.begin() + j + 1);
            auto result = cap_fit(run, tolerance);
            if (!result) continue;
            Cplx center = result->first;
            Cplx a = p[i], b = p[j];
            std::vector<Cplx> rest(p.begin() + j + 1, p.end());
            rest.insert(rest.end(), p.begin(), p.begin() + i);
            if (!clear_triangle(a, b, center, rest)) continue;
            std::vector<Cplx> trial = {a, center, b};
            trial.insert(trial.end(), rest.begin(), rest.end());
            if (area(trial) <= 0) continue;
            Piece piece;
            piece.name = "quarter-circle";
            piece.origin = a + b - center;
            piece.x = center - a;
            piece.y = center - b;
            parts.push_back(piece);
            // p[i+1:j] = [] if opaque else [center]
            if (opaque) {
                p.erase(p.begin() + i + 1, p.begin() + j);
            } else {
                p.erase(p.begin() + i + 1, p.begin() + j);
                p.insert(p.begin() + i + 1, center);
                i += 1;
            }
            break;
        }
        i += 1;
    }
    return {parts, p};
}

std::optional<Piece> ellipse_fit(const std::vector<Cplx>& points) {
    return ellipse_fit_impl(points);
}


std::optional<Piece> fit_contour(const std::vector<Cplx>& points, double tolerance, bool no_shear) {
    auto out = fit_contour_impl(points, tolerance, no_shear);
    if (std::getenv("GR_FCPROBE")) {
        auto hb = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        fprintf(stderr, "fcin n=%zu tol=%s noshear=%s\n", points.size(), hb(tolerance).c_str(), no_shear ? "True" : "False");
        for (size_t i = 0; i < points.size() && i < 3; ++i)
            fprintf(stderr, " pt %s,%s\n", hb(points[i].real()).c_str(), hb(points[i].imag()).c_str());
        if (!out) {
            fprintf(stderr, "fcout none\n");
        } else {
            fprintf(stderr, "fcout %s %s,%s %s,%s %s,%s\n", out->name.c_str(),
                    hb(out->origin.real()).c_str(), hb(out->origin.imag()).c_str(),
                    hb(out->x.real()).c_str(), hb(out->x.imag()).c_str(),
                    hb(out->y.real()).c_str(), hb(out->y.imag()).c_str());
        }
    }
    return out;
}

}  // namespace gr::vf
