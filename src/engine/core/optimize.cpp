#include "core/optimize.hpp"

#include "exact/qhull_bind.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace gr {

namespace {

// Brent's method for 1D minimization on bracket [a, b] approximating scipy.
double brent(const std::function<double(double)>& f, double a, double b, double tol, int maxiter, double* fx_out) {
    const double cg = 0.3819660112501051;  // 1 - 1/phi^2-ish golden ratio complement
    double x = a + cg * (b - a);
    double w = x, v = x;
    double fx = f(x), fw = fx, fv = fx;
    double d = 0, e = 0;
    for (int iter = 0; iter < maxiter; ++iter) {
        double mid = 0.5 * (a + b);
        double tol1 = tol * std::abs(x) + 1e-12;
        double tol2 = 2 * tol1;
        if (std::abs(x - mid) <= tol2 - 0.5 * (b - a)) break;
        double p = 0, q = 0, r = 0;
        if (std::abs(e) > tol1) {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = 2 * (q - r);
            if (q > 0) p = -p;
            q = std::abs(q);
            r = e;
            e = d;
            if (std::abs(p) < std::abs(0.5 * q * r) && p > q * (a - x) && p < q * (b - x)) {
                d = p / q;
            } else {
                e = (x >= mid ? a : b) - x;
                d = cg * e;
            }
        } else {
            e = (x >= mid ? a : b) - x;
            d = cg * e;
        }
        double u = (std::abs(d) >= tol1) ? x + d : x + (d >= 0 ? tol1 : -tol1);
        double fu = f(u);
        if (fu <= fx) {
            if (u >= x) a = x; else b = x;
            v = w; fv = fw;
            w = x; fw = fx;
            x = u; fx = fu;
        } else {
            if (u < x) a = u; else b = u;
            if (fu <= fw || w == x) {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u; fv = fu;
            }
        }
    }
    if (fx_out) *fx_out = fx;
    return x;
}

}  // namespace

PowellResult minimize_powell(const std::function<double(const std::vector<double>&)>& f,
                             std::vector<double> x0, int maxiter, double xtol, double ftol) {
    // Classic Powell: iterate over direction set, replace direction of
    // largest decrease, include the new conjugate direction.
    size_t n = x0.size();
    std::vector<std::vector<double>> dirs(n, std::vector<double>(n, 0.0));
    for (size_t i = 0; i < n; ++i) dirs[i][i] = 1.0;

    PowellResult result;
    result.x = x0;
    double fx = f(x0);

    for (int iter = 0; iter < maxiter; ++iter) {
        std::vector<double> x_start = result.x;
        double fx_start = fx;
        double biggest_decrease = 0.0;
        size_t biggest_index = 0;
        for (size_t i = 0; i < n; ++i) {
            double fx_before = fx;
            auto line = [&](double t) {
                std::vector<double> trial = result.x;
                for (size_t k = 0; k < n; ++k) trial[k] += t * dirs[i][k];
                return f(trial);
            };
            // bracket then brent; use simple initial bracket expansion
            double a = -1.0, b = 1.0;
            double fa = line(a), fb = line(b);
            for (int expand = 0; expand < 12 && fb < fa; ++expand) {
                a = b;
                fa = fb;
                b *= 2.0;
                fb = line(b);
            }
            double fbest = 0;
            double tbest = brent(line, a, b, xtol, 60, &fbest);
            if (fbest < fx) {
                for (size_t k = 0; k < n; ++k) result.x[k] += tbest * dirs[i][k];
                fx = fbest;
            }
            double decrease = fx_before - fx;
            if (decrease > biggest_decrease) {
                biggest_decrease = decrease;
                biggest_index = i;
            }
        }
        double xdiff = 0;
        for (size_t k = 0; k < n; ++k) xdiff = std::max(xdiff, std::abs(result.x[k] - x_start[k]));
        if (fx_start - fx <= ftol * std::max(1.0, std::abs(fx_start)) && xdiff <= xtol * 10) break;
        std::vector<double> conj(n);
        for (size_t k = 0; k < n; ++k) conj[k] = result.x[k] - x_start[k];
        double norm = 0;
        for (double v : conj) norm += v * v;
        norm = std::sqrt(norm);
        if (norm > 1e-30) {
            for (double& v : conj) v /= norm;
            dirs[biggest_index] = conj;
        }
    }
    result.fun = fx;
    result.finite = std::isfinite(fx);
    return result;
}

LeastSquaresResult least_squares_bounded(
    const std::function<std::vector<double>(const std::vector<double>&)>& residual,
    const std::vector<double>& x0,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    int max_nfev) {
    // Levenberg-Marquardt with box projection and numerical Jacobian.
    LeastSquaresResult result;
    size_t n = x0.size();
    std::vector<double> x = x0;
    auto clamp = [&](std::vector<double>& v) {
        for (size_t i = 0; i < n; ++i) v[i] = std::min(upper[i], std::max(lower[i], v[i]));
    };
    clamp(x);
    int nfev = 0;

    auto cost_of = [&](const std::vector<double>& r) {
        double c = 0;
        for (double v : r) c += v * v;
        return c * 0.5;
    };

    std::vector<double> r = residual(x);
    ++nfev;
    double cost = cost_of(r);
    double lambda = 1e-3;

    while (nfev < max_nfev) {
        size_t m = r.size();
        std::vector<std::vector<double>> J(m, std::vector<double>(n, 0.0));
        for (size_t j = 0; j < n; ++j) {
            double h = 1e-7 * std::max(1.0, std::abs(x[j]));
            std::vector<double> xp = x;
            xp[j] = std::min(upper[j], xp[j] + h);
            h = xp[j] - x[j];
            if (h == 0) continue;
            auto rp = residual(xp);
            ++nfev;
            for (size_t i = 0; i < m; ++i) J[i][j] = (rp[i] - r[i]) / h;
            if (nfev >= max_nfev) break;
        }
        std::vector<std::vector<double>> JTJ(n, std::vector<double>(n, 0.0));
        std::vector<double> JTr(n, 0.0);
        for (size_t a = 0; a < n; ++a) {
            for (size_t i = 0; i < m; ++i) {
                JTr[a] += J[i][a] * r[i];
                for (size_t b = a; b < n; ++b) JTJ[a][b] += J[i][a] * J[i][b];
            }
        }
        for (size_t a = 0; a < n; ++a)
            for (size_t b = a + 1; b < n; ++b) JTJ[b][a] = JTJ[a][b];

        bool improved = false;
        for (int trial = 0; trial < 10; ++trial) {
            // solve (JTJ + lambda diag) delta = -JTr
            std::vector<std::vector<double>> A = JTJ;
            for (size_t a = 0; a < n; ++a) A[a][a] += lambda * (JTJ[a][a] + 1e-12);
            // gaussian elimination with partial pivoting
            std::vector<std::vector<double>> M = A;
            std::vector<double> rhs(n);
            for (size_t a = 0; a < n; ++a) rhs[a] = -JTr[a];
            bool ok = true;
            for (size_t col = 0; col < n && ok; ++col) {
                size_t pivot = col;
                for (size_t rowi = col + 1; rowi < n; ++rowi)
                    if (std::abs(M[rowi][col]) > std::abs(M[pivot][col])) pivot = rowi;
                if (std::abs(M[pivot][col]) < 1e-30) { ok = false; break; }
                std::swap(M[pivot], M[col]);
                std::swap(rhs[pivot], rhs[col]);
                for (size_t rowi = col + 1; rowi < n; ++rowi) {
                    double factor = M[rowi][col] / M[col][col];
                    for (size_t k = col; k < n; ++k) M[rowi][k] -= factor * M[col][k];
                    rhs[rowi] -= factor * rhs[col];
                }
            }
            if (!ok) break;
            std::vector<double> delta(n, 0.0);
            for (int rowi = (int)n - 1; rowi >= 0; --rowi) {
                double sum = rhs[rowi];
                for (size_t k = rowi + 1; k < n; ++k) sum -= M[rowi][k] * delta[k];
                delta[rowi] = sum / M[rowi][rowi];
            }
            std::vector<double> trial_x = x;
            for (size_t k = 0; k < n; ++k) trial_x[k] += delta[k];
            clamp(trial_x);
            auto rt = residual(trial_x);
            ++nfev;
            double tcost = cost_of(rt);
            if (tcost < cost) {
                x = trial_x;
                r = rt;
                cost = tcost;
                lambda = std::max(1e-9, lambda * 0.3);
                improved = true;
                break;
            }
            lambda *= 5.0;
            if (nfev >= max_nfev) break;
        }
        if (!improved) break;
    }
    result.x = x;
    result.cost = cost;
    result.nfev = nfev;
    return result;
}

std::vector<std::array<int, 3>> delaunay(const std::vector<std::pair<double, double>>& points) {
    // Bit-exact scipy.spatial.Delaunay replication via the vendored qhull 8.0.2
    // (same version scipy 1.17.1 links) -- see exact/qhull_bind.cpp. Throws on
    // degenerate inputs exactly as scipy raises QhullError.
    if (points.size() < 3) throw std::runtime_error("Degenerate contour");
    auto out = exact::scipy_delaunay_2d(points);
    if (out.empty()) throw std::runtime_error("Degenerate contour");
    return out;
}

}  // namespace gr
