#include "trf.hpp"
#include "../dll_dir.hpp"
#include "../exact/lapack_bind.hpp"

#include <cmath>
#include <cstring>
#include <cstdint>

namespace trf {

static std::function<void(const char*, int, const std::vector<double>&)> g_sink;
void set_trace_sink(const std::function<void(const char*, int, const std::vector<double>&)>& sink) {
    g_sink = sink;
}
static void trace(const char* tag, int iter, const std::vector<double>& v) {
    if (g_sink) g_sink(tag, iter, v);
}
static void trace1(const char* tag, int iter, double v) {
    if (g_sink) g_sink(tag, iter, {v});
}

constexpr double EPS = 2.220446049250313e-16;

typedef std::vector<double> Vec;

// np.dot(a, b) for 1-D float64 vectors: cblas_ddot inside numpy's openblas.
typedef double (*ddot_fn)(int64_t* n, double* x, int64_t* incx, double* y, int64_t* incy);
static ddot_fn resolve_ddot() {
    static ddot_fn fn = (ddot_fn)lapackbind::resolve_sym("scipy_ddot_64_");
    return fn;
}
static double np_dot(const double* a, const double* b, int64_t n) {
    ddot_fn fn = resolve_ddot();
    int64_t one = 1;
    return fn(&n, const_cast<double*>(a), &one, const_cast<double*>(b), &one);
}
static double np_dot(const Vec& a, const Vec& b) { return np_dot(a.data(), b.data(), (int64_t)a.size()); }

// np.linalg.norm 1-D ord=None: sqrt(dot(x, x)) - verified bitwise against numpy.
static double norm2(const Vec& x) {
    return std::sqrt(np_dot(x, x));
}
static double norminf(const Vec& x) {
    double r = 0.0;
    for (double v : x) r = std::max(r, std::fabs(v));
    return r;
}

// numpy np.sum for small contiguous arrays: validated serial for n <= 16.
static double np_sum_small(const double* a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) acc += a[i];
    return acc;
}

// row-major matrix M (m x n) @ vector - numpy C-contiguous flavor (dgemv 'T'
// swapped) - the engine-validated lapackbind::matvec.
static void matvec_rowmajor(const double* M, const double* v, double* out, int64_t m, int64_t n) {
    lapackbind::matvec(M, v, out, m, n);
}

// column-major matrix A (m x n logical, fortran memory) @ vector - numpy
// F-contiguous flavor: direct fortran dgemv 'N' with no swapping.
static void matvec_colmajor(const double* A, const double* v, double* out, int64_t m, int64_t n) {
    lapackbind::dgemv_fn dgemv = lapackbind::resolve_dgemv();
    char t = 'N';
    int64_t mm = m, nn = n, lda = m, one_i = 1;
    double one = 1.0, zero = 0.0;
    dgemv(&t, &mm, &nn, &one, const_cast<double*>(A), &lda, const_cast<double*>(v), &one_i, &zero,
          out, &one_i, 1);
}

// ---- scipy dgesdd binding (scipy's LP64 openblas, 32-bit ints) -----------

typedef void (*dgesdd_fn)(char* jobz, int* m, int* n, double* a, int* lda, double* s, double* u,
                          int* ldu, double* vt, int* ldvt, double* work, int* lwork, int* iwork,
                          int* info, size_t lenj);

static void* resolve_scipy_module() {
    static void* mod = []() -> void* {
#ifdef _WIN32
        // mod-integration: prefer the dll shipped inside the mod package
        HMODULE m = nullptr;
        if (!gr::dlllookup::search_dir().empty()) {
            std::string full = gr::dlllookup::full_path("libscipy_openblas-64eda39e79589aedb16f58e5547eb599.dll");
            m = LoadLibraryExA(full.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
        if (!m) {
            m = LoadLibraryA("libscipy_openblas-64eda39e79589aedb16f58e5547eb599.dll");
        }
        if (!m) {
            m = LoadLibraryA(
                "C:\\Users\\Samuel\\AppData\\Local\\Programs\\Python\\Python314\\Lib\\"
                "site-packages\\scipy.libs\\libscipy_openblas-64eda39e79589aedb16f58e5547eb599.dll");
        }
        return (void*)m;
#else
        return nullptr;
#endif
    }();
    return mod;
}

static dgesdd_fn resolve_dgesdd() {
    static dgesdd_fn fn = []() -> dgesdd_fn {
        void* mod = resolve_scipy_module();
        if (!mod) return nullptr;
#ifdef _WIN32
        return (dgesdd_fn)GetProcAddress((HMODULE)mod, "scipy_dgesdd_");
#else
        return nullptr;
#endif
    }();
    return fn;
}

// scipy.linalg.svd(A, full_matrices=False) bitwise: copies the row-major
// (m x n) input to column-major fortran order, jobz='S', LP64 ints.
struct SVD {
    std::vector<double> U;   // column-major (m x k), k = min(m,n), lda = m
    std::vector<double> s;   // k
    std::vector<double> Vt;  // column-major (k x n), lda = k
    int m = 0, n = 0, k = 0;
    bool ok = false;
};

static SVD scipy_svd(const double* A_rowmajor, int m, int n) {
    SVD out;
    dgesdd_fn fn = resolve_dgesdd();
    if (!fn) return out;
    out.m = m;
    out.n = n;
    int k = m < n ? m : n;
    out.k = k;
    std::vector<double> a((size_t)m * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) a[(size_t)j * m + i] = A_rowmajor[(size_t)i * n + j];
    out.U.assign((size_t)m * k, 0.0);
    out.s.assign((size_t)k, 0.0);
    out.Vt.assign((size_t)k * n, 0.0);
    std::vector<int> iwork((size_t)8 * k, 0);
    int mm = m, nn = n, lda = m, ldu = m, ldvt = k, info = 0;
    char jobz = 'S';
    double wkopt = 0.0;
    int lwork = -1;
    fn(&jobz, &mm, &nn, a.data(), &lda, out.s.data(), out.U.data(), &ldu, out.Vt.data(), &ldvt,
       &wkopt, &lwork, iwork.data(), &info, 1);
    if (info != 0) return out;
    lwork = (int)wkopt;
    std::vector<double> work((size_t)lwork);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) a[(size_t)j * m + i] = A_rowmajor[(size_t)i * n + j];
    fn(&jobz, &mm, &nn, a.data(), &lda, out.s.data(), out.U.data(), &ldu, out.Vt.data(), &ldvt,
       work.data(), &lwork, iwork.data(), &info, 1);
    out.ok = (info == 0);
    return out;
}

static void find_active_constraints(const Vec& x, const Vec& lb, const Vec& ub, double rtol,
                                    std::vector<int>& active) {
    size_t n = x.size();
    active.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        double lower_dist = x[i] - lb[i];
        double upper_dist = ub[i] - x[i];
        double lower_threshold = rtol * std::max(1.0, std::fabs(lb[i]));
        double upper_threshold = rtol * std::max(1.0, std::fabs(ub[i]));
        if (std::isfinite(lb[i]) && lower_dist <= std::min(upper_dist, lower_threshold)) active[i] = -1;
        if (std::isfinite(ub[i]) && upper_dist <= std::min(lower_dist, upper_threshold)) active[i] = 1;
    }
}

static Vec make_strictly_feasible(Vec x, const Vec& lb, const Vec& ub, double rstep) {
    std::vector<int> active;
    find_active_constraints(x, lb, ub, rstep, active);
    for (size_t i = 0; i < x.size(); ++i) {
        if (rstep == 0.0) {
            if (active[i] == -1) x[i] = std::nextafter(lb[i], ub[i]);
            if (active[i] == 1) x[i] = std::nextafter(ub[i], lb[i]);
        } else {
            if (active[i] == -1) x[i] = lb[i] + rstep * std::max(1.0, std::fabs(lb[i]));
            if (active[i] == 1) x[i] = ub[i] - rstep * std::max(1.0, std::fabs(ub[i]));
        }
    }
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] < lb[i] || x[i] > ub[i]) x[i] = 0.5 * (lb[i] + ub[i]);
    }
    return x;
}

static void CL_scaling_vector(const Vec& x, const Vec& g, const Vec& lb, const Vec& ub, Vec& v,
                              Vec& dv) {
    size_t n = x.size();
    v.assign(n, 1.0);
    dv.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (g[i] < 0 && std::isfinite(ub[i])) {
            v[i] = ub[i] - x[i];
            dv[i] = -1;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (g[i] > 0 && std::isfinite(lb[i])) {
            v[i] = x[i] - lb[i];
            dv[i] = 1;
        }
    }
}

static double step_size_to_bound(const Vec& x, const Vec& s, const Vec& lb, const Vec& ub,
                                 std::vector<int>& hits) {
    size_t n = x.size();
    Vec steps(n, HUGE_VAL);
    for (size_t i = 0; i < n; ++i) {
        if (s[i] != 0.0) {
            double lo = (lb[i] - x[i]) / s[i];
            double hi = (ub[i] - x[i]) / s[i];
            steps[i] = std::max(lo, hi);
        }
    }
    double min_step = HUGE_VAL;
    for (double v : steps) min_step = std::min(min_step, v);
    hits.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (steps[i] == min_step) hits[i] = (int)((s[i] > 0) - (s[i] < 0));
    }
    return min_step;
}

static std::pair<double, double> intersect_trust_region(const Vec& x, const Vec& s, double Delta) {
    double a = np_dot(s, s);
    double b = np_dot(x, s);
    double c = np_dot(x, x) - Delta * Delta;
    double d = std::sqrt(b * b - a * c);
    double q = -(b + std::copysign(d, b));
    double t1 = q / a;
    double t2 = c / q;
    if (t1 < t2) return {t1, t2};
    return {t2, t1};
}

struct Quad1d {
    double a, b, c;
};
static Quad1d build_quadratic_1d(const double* J, int64_t m, int64_t n, const Vec& g, const Vec& s,
                                 const Vec* diag, const Vec* s0) {
    Vec v((size_t)m);
    matvec_rowmajor(J, s.data(), v.data(), m, n);
    double a = np_dot(v, v);
    if (diag) {
        Vec sd((size_t)n);
        for (int64_t i = 0; i < n; ++i) sd[i] = s[i] * (*diag)[i];
        a += np_dot(sd, s);
    }
    a *= 0.5;
    double b = np_dot(g, s);
    Quad1d out{a, b, 0.0};
    if (s0) {
        Vec u((size_t)m);
        matvec_rowmajor(J, s0->data(), u.data(), m, n);
        b += np_dot(u, v);
        double c = 0.5 * np_dot(u, u) + np_dot(g, *s0);
        if (diag) {
            Vec sd0((size_t)n);
            for (int64_t i = 0; i < n; ++i) sd0[i] = (*s0)[i] * (*diag)[i];
            b += np_dot(sd0, s);
            c += 0.5 * np_dot(sd0, *s0);
        }
        out.b = b;
        out.c = c;
    }
    return out;
}

static std::pair<double, double> minimize_quadratic_1d(double a, double b, double lb, double ub,
                                                       double c) {
    Vec t = {lb, ub};
    if (a != 0.0) {
        double extremum = -0.5 * b / a;
        if (lb < extremum && extremum < ub) t.push_back(extremum);
    }
    int best = 0;
    double besty = 0.0;
    for (size_t i = 0; i < t.size(); ++i) {
        double y = t[i] * (a * t[i] + b) + c;
        if (i == 0 || y < besty) {
            best = (int)i;
            besty = y;
        }
    }
    return {t[best], t[best] * (a * t[best] + b) + c};
}

static double evaluate_quadratic(const double* J, int64_t m, int64_t n, const Vec& g, const Vec& s,
                                 const Vec* diag) {
    Vec Js((size_t)m);
    matvec_rowmajor(J, s.data(), Js.data(), m, n);
    double q = np_dot(Js, Js);
    if (diag) {
        Vec sd((size_t)n);
        for (int64_t i = 0; i < n; ++i) sd[i] = s[i] * (*diag)[i];
        q += np_dot(sd, s);
    }
    double l = np_dot(s, g);
    return 0.5 * q + l;
}

// solve_lsq_trust_region. V is row-major (n x n) memory (== Vt column-major
// memory as scipy returns it). Returns p, alpha.
static void solve_lsq_trust_region(int64_t n, int64_t m, const Vec& uf, const Vec& s,
                                   const double* V_rowmajor, double Delta, double initial_alpha,
                                   Vec& p_out, double& alpha_out) {
    auto phi_and_derivative = [&](double alpha, const Vec& suf, const Vec& sv) {
        Vec denom(n), ratio(n);
        for (int64_t i = 0; i < n; ++i) denom[i] = sv[i] * sv[i] + alpha;
        for (int64_t i = 0; i < n; ++i) ratio[i] = suf[i] / denom[i];
        double p_norm = norm2(ratio);
        double phi = p_norm - Delta;
        Vec term(n);
        for (int64_t i = 0; i < n; ++i) term[i] = (suf[i] * suf[i]) / (denom[i] * denom[i] * denom[i]);
        double phi_prime = -np_sum_small(term.data(), n) / p_norm;
        return std::make_pair(phi, phi_prime);
    };

    Vec suf(n);
    for (int64_t i = 0; i < n; ++i) suf[i] = s[i] * uf[i];

    bool full_rank = false;
    if (m >= n) {
        double threshold = EPS * (double)m * s[0];
        full_rank = s[n - 1] > threshold;
    }

    if (full_rank) {
        Vec uds(n), p(n);
        for (int64_t i = 0; i < n; ++i) uds[i] = uf[i] / s[i];
        matvec_rowmajor(V_rowmajor, uds.data(), p.data(), n, n);
        for (int64_t i = 0; i < n; ++i) p[i] = -p[i];
        if (norm2(p) <= Delta) {
            p_out = p;
            alpha_out = 0.0;
            return;
        }
    }

    double alpha_upper = norm2(suf) / Delta;
    double alpha_lower;
    if (full_rank) {
        auto pr = phi_and_derivative(0.0, suf, s);
        alpha_lower = -pr.first / pr.second;
    } else {
        alpha_lower = 0.0;
    }

    double alpha;
    if (!full_rank && initial_alpha == 0.0) {
        alpha = std::max(0.001 * alpha_upper, std::sqrt(alpha_lower * alpha_upper));
    } else {
        alpha = initial_alpha;
    }

    int it = 0;
    for (; it < 10; ++it) {
        if (alpha < alpha_lower || alpha > alpha_upper) {
            alpha = std::max(0.001 * alpha_upper, std::sqrt(alpha_lower * alpha_upper));
        }
        auto pr = phi_and_derivative(alpha, suf, s);
        double phi = pr.first, phi_prime = pr.second;
        if (phi < 0) alpha_upper = alpha;
        double ratio = phi / phi_prime;
        alpha_lower = std::max(alpha_lower, alpha - ratio);
        alpha -= (phi + Delta) * ratio / Delta;
        if (std::fabs(phi) < 0.01 * Delta) break;
    }

    Vec denom(n), snd(n), p(n);
    for (int64_t i = 0; i < n; ++i) denom[i] = s[i] * s[i] + alpha;
    for (int64_t i = 0; i < n; ++i) snd[i] = suf[i] / denom[i];
    matvec_rowmajor(V_rowmajor, snd.data(), p.data(), n, n);
    for (int64_t i = 0; i < n; ++i) p[i] = -p[i];
    double scale = Delta / norm2(p);
    for (int64_t i = 0; i < n; ++i) p[i] *= scale;
    p_out = p;
    alpha_out = alpha;
}

static std::pair<double, double> update_tr_radius(double Delta, double actual, double predicted,
                                                  double step_norm, bool bound_hit) {
    double ratio;
    if (predicted > 0) {
        ratio = actual / predicted;
    } else if (predicted == actual && actual == 0) {
        ratio = 1;
    } else {
        ratio = 0;
    }
    if (ratio < 0.25) {
        Delta = 0.25 * step_norm;
    } else if (ratio > 0.75 && bound_hit) {
        Delta *= 2.0;
    }
    return {Delta, ratio};
}

static int check_termination(double dF, double F, double dx_norm, double x_norm, double ratio,
                             double ftol, double xtol) {
    bool ftol_satisfied = dF < ftol * F && ratio > 0.25;
    bool xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    if (ftol_satisfied && xtol_satisfied) return 4;
    if (ftol_satisfied) return 2;
    if (xtol_satisfied) return 3;
    return 0;
}

static bool in_bounds(const Vec& x, const Vec& lb, const Vec& ub) {
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i] < lb[i] || x[i] > ub[i]) return false;
    return true;
}

static void select_step(const Vec& x, const double* J_h, int64_t m, int64_t n, const Vec& diag_h,
                        const Vec& g_h, Vec p, Vec p_h, const Vec& d, double Delta, const Vec& lb,
                        const Vec& ub, double theta, Vec& step_out, Vec& step_h_out,
                        double& pred_out) {
    Vec xp(n);
    for (int64_t i = 0; i < n; ++i) xp[i] = x[i] + p[i];
    if (in_bounds(xp, lb, ub)) {
        double p_value = evaluate_quadratic(J_h, m, n, g_h, p_h, &diag_h);
        step_out = p;
        step_h_out = p_h;
        pred_out = -p_value;
        return;
    }
    std::vector<int> hits;
    double p_stride = step_size_to_bound(x, p, lb, ub, hits);
    Vec r_h = p_h;
    for (int64_t i = 0; i < n; ++i)
        if (hits[i] != 0) r_h[i] *= -1;
    Vec r(n);
    for (int64_t i = 0; i < n; ++i) r[i] = d[i] * r_h[i];
    for (int64_t i = 0; i < n; ++i) {
        p[i] *= p_stride;
        p_h[i] *= p_stride;
    }
    Vec x_on_bound(n);
    for (int64_t i = 0; i < n; ++i) x_on_bound[i] = x[i] + p[i];
    auto trt = intersect_trust_region(p_h, r_h, Delta);
    double to_tr = trt.second;
    std::vector<int> dummyhits;
    double to_bound = step_size_to_bound(x_on_bound, r, lb, ub, dummyhits);
    double r_stride = std::min(to_bound, to_tr);
    double r_stride_l, r_stride_u;
    if (r_stride > 0) {
        r_stride_l = (1 - theta) * p_stride / r_stride;
        if (r_stride == to_bound) {
            r_stride_u = theta * to_bound;
        } else {
            r_stride_u = to_tr;
        }
    } else {
        r_stride_l = 0;
        r_stride_u = -1;
    }
    double r_value;
    if (r_stride_l <= r_stride_u) {
        Quad1d q = build_quadratic_1d(J_h, m, n, g_h, r_h, &diag_h, &p_h);
        auto mm = minimize_quadratic_1d(q.a, q.b, r_stride_l, r_stride_u, q.c);
        r_stride = mm.first;
        r_value = mm.second;
        for (int64_t i = 0; i < n; ++i) {
            r_h[i] *= r_stride;
            r_h[i] += p_h[i];
            r[i] = r_h[i] * d[i];
        }
    } else {
        r_value = HUGE_VAL;
    }
    for (int64_t i = 0; i < n; ++i) {
        p[i] *= theta;
        p_h[i] *= theta;
    }
    double p_value = evaluate_quadratic(J_h, m, n, g_h, p_h, &diag_h);
    Vec ag_h(n), ag(n);
    for (int64_t i = 0; i < n; ++i) {
        ag_h[i] = -g_h[i];
        ag[i] = d[i] * ag_h[i];
    }
    double to_tr2 = Delta / norm2(ag_h);
    double to_bound2 = step_size_to_bound(x, ag, lb, ub, dummyhits);
    double ag_stride;
    if (to_bound2 < to_tr2) {
        ag_stride = theta * to_bound2;
    } else {
        ag_stride = to_tr2;
    }
    Quad1d q2 = build_quadratic_1d(J_h, m, n, g_h, ag_h, &diag_h, nullptr);
    auto mm2 = minimize_quadratic_1d(q2.a, q2.b, 0.0, ag_stride, 0.0);
    ag_stride = mm2.first;
    double ag_value = mm2.second;
    for (int64_t i = 0; i < n; ++i) {
        ag_h[i] *= ag_stride;
        ag[i] *= ag_stride;
    }
    if (p_value < r_value && p_value < ag_value) {
        step_out = p;
        step_h_out = p_h;
        pred_out = -p_value;
    } else if (r_value < p_value && r_value < ag_value) {
        step_out = r;
        step_h_out = r_h;
        pred_out = -r_value;
    } else {
        step_out = ag;
        step_h_out = ag_h;
        pred_out = -ag_value;
    }
}

static std::vector<double> jac_2point(const std::function<Vec(const Vec&)>& fun, const Vec& x0,
                                      const Vec& f0, const Vec& lb, const Vec& ub, int64_t m) {
    int64_t n = (int64_t)x0.size();
    double rstep = std::sqrt(EPS);
    Vec h(n);
    for (int64_t i = 0; i < n; ++i) {
        double sign_x0 = (x0[i] >= 0) ? 1.0 : -1.0;
        h[i] = rstep * sign_x0 * std::max(1.0, std::fabs(x0[i]));
    }
    for (int64_t i = 0; i < n; ++i) {
        double h_total = h[i];
        double lower_dist = x0[i] - lb[i];
        double upper_dist = ub[i] - x0[i];
        double xstep = x0[i] + h_total;
        bool violated = (xstep < lb[i]) || (xstep > ub[i]);
        bool fitting = std::fabs(h_total) <= std::max(lower_dist, upper_dist);
        double h_adj = h[i];
        if (violated && fitting) h_adj *= -1;
        if ((upper_dist >= lower_dist) && !fitting) h_adj = upper_dist;
        if ((upper_dist < lower_dist) && !fitting) h_adj = -lower_dist;
        h[i] = h_adj;
    }
    std::vector<double> Jt((size_t)n * m);
    for (int64_t i = 0; i < n; ++i) {
        Vec x1 = x0;
        x1[i] = x0[i] + h[i];
        Vec fe = fun(x1);
        double dx = (x0[i] + h[i]) - x0[i];
        for (int64_t r = 0; r < m; ++r) {
            Jt[(size_t)i * m + r] = (fe[r] - f0[r]) / dx;
        }
    }
    std::vector<double> J((size_t)m * n);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t r = 0; r < m; ++r) J[(size_t)r * n + i] = Jt[(size_t)i * m + r];
    return J;
}

Result least_squares_trf(const std::function<Vec(const Vec&)>& fun, const std::vector<double>& x0in,
                         int max_nfev) {
    double ftol = 1e-8, xtol = 1e-8, gtol = 1e-8;
    int64_t n = (int64_t)x0in.size();
    Vec lb(n, 0.0), ub(n, 1.0);
    Vec x0 = make_strictly_feasible(x0in, lb, ub, 1e-10);
    Vec f0 = fun(x0);
    int64_t m = (int64_t)f0.size();
    std::vector<double> J0 = jac_2point(fun, x0, f0, lb, ub, m);

    Vec x = x0;
    Vec f = f0;
    int nfev = 1;
    std::vector<double> J = J0;
    int njev = 1;
    double cost = 0.5 * np_dot(f, f);

    // compute_grad = J.T.dot(f): J row-major (m x n) memory is the
    // column-major memory of J.T (n x m) - numpy F-contiguous matvec flavor.
    // scipy memory reality: approx_derivative builds Jt row-major (n x m) and
    // returns its transpose view, so J.T inside trf is that C-contiguous Jt
    // buffer -- numpy dispatches fortran dgemv('T', m, n, lda=m) on it. cpp's J
    // is row-major (m x n); a transposed copy reproduces scipy's exact memory.
    auto compute_grad = [&](const std::vector<double>& Jm, const Vec& fv) {
        std::vector<double> Jt((size_t)m * n);
        for (int64_t r = 0; r < m; ++r)
            for (int64_t cc = 0; cc < n; ++cc) Jt[(size_t)cc * m + r] = Jm[(size_t)r * n + cc];
        Vec g(n);
        matvec_rowmajor(Jt.data(), fv.data(), g.data(), n, m);
        return g;
    };
    Vec g = compute_grad(J, f);

    Vec v, dv;
    CL_scaling_vector(x, g, lb, ub, v, dv);
    // x_scale == 1 throughout: scale/scale_inv multiplications exact-elided.
    Vec xvn(n);
    for (int64_t i = 0; i < n; ++i) xvn[i] = x0[i] / std::sqrt(v[i]);
    double Delta = norm2(xvn);
    if (Delta == 0.0) Delta = 1.0;

    Vec f_augmented((size_t)m + n, 0.0);
    std::vector<double> J_augmented((size_t)(m + n) * n);
    double alpha = 0.0;
    int termination_status = 0;
    bool terminated = false;
    int iteration = 0;
    double step_norm = 0.0;
    double actual_reduction = 0.0;
    Vec x_new, f_new;
    double cost_new = 0.0;

    while (true) {
        CL_scaling_vector(x, g, lb, ub, v, dv);
        Vec gv(n);
        for (int64_t i = 0; i < n; ++i) gv[i] = g[i] * v[i];
        double g_norm = norminf(gv);
        if (g_norm < gtol) {
            termination_status = 1;
            terminated = true;
        }
        if (terminated || nfev == max_nfev) break;

        Vec d(n), diag_h(n), g_h(n);
        for (int64_t i = 0; i < n; ++i) {
            d[i] = std::sqrt(v[i]);
            diag_h[i] = g[i] * dv[i];
            g_h[i] = d[i] * g[i];
        }
        for (int64_t i = 0; i < m; ++i) f_augmented[i] = f[i];
        for (int64_t r = 0; r < m; ++r)
            for (int64_t c = 0; c < n; ++c) J_augmented[(size_t)r * n + c] = J[(size_t)r * n + c] * d[c];
        const double* J_h = J_augmented.data();
        for (int64_t r = 0; r < n; ++r)
            for (int64_t c = 0; c < n; ++c)
                J_augmented[(size_t)(m + r) * n + c] = (r == c) ? std::sqrt(diag_h[r]) : 0.0;

        if (g_sink) {
            g_sink("prev", iteration, v);
            g_sink("pred", iteration, d);
            g_sink("predh", iteration, diag_h);
            g_sink("preg", iteration, g);
            g_sink("jaug", iteration, J_augmented);
        }
        SVD sv = scipy_svd(J_augmented.data(), (int)(m + n), (int)n);
        if (g_sink) {
            // emit s, then U row-major logical, then Vt row-major logical, then uf
            g_sink("svds", iteration, sv.s);
            std::vector<double> Urm((size_t)(m + n) * n);
            for (int64_t r = 0; r < m + n; ++r)
                for (int64_t c = 0; c < n; ++c) Urm[(size_t)r * n + c] = sv.U[(size_t)c * (m + n) + r];
            g_sink("svdu", iteration, Urm);
            std::vector<double> Vtrm((size_t)n * n);
            for (int64_t r = 0; r < n; ++r)
                for (int64_t c = 0; c < n; ++c) Vtrm[(size_t)r * n + c] = sv.Vt[(size_t)c * n + r];
            g_sink("svdvt", iteration, Vtrm);
        }
        // uf = U.T.dot(f_augmented): U.T C-contiguous (n x m+n) over U's
        // memory - row-major matvec flavor with dimensions (n, m+n).
        Vec uf(n);
        matvec_rowmajor(sv.U.data(), f_augmented.data(), uf.data(), n, m + n);
        if (g_sink) g_sink("uf", iteration, uf);
        double theta = std::max(0.995, 1 - g_norm);
        actual_reduction = -1;
        trace("iter", iteration, x);
        trace1("cost", iteration, cost);
        trace1("Delta", iteration, Delta);

        while (actual_reduction <= 0 && nfev < max_nfev) {
            Vec p_h;
            double alpha_new = 0.0;
            // scipy passes initial_alpha=alpha unconditionally (always has a value)
            solve_lsq_trust_region(n, m + n, uf, sv.s, sv.Vt.data(), Delta, alpha, p_h, alpha_new);
            alpha = alpha_new;
            if (g_sink) {
                g_sink("trsolve", iteration, p_h);
                g_sink("tralpha", iteration, {alpha});
            }
            Vec p(n);
            for (int64_t i = 0; i < n; ++i) p[i] = d[i] * p_h[i];
            Vec step, step_h;
            double predicted_reduction;
            select_step(x, J_h, m, n, diag_h, g_h, p, p_h, d, Delta, lb, ub, theta, step, step_h,
                        predicted_reduction);
            Vec xstep(n);
            for (int64_t i = 0; i < n; ++i) xstep[i] = x[i] + step[i];
            x_new = make_strictly_feasible(xstep, lb, ub, 0.0);
            f_new = fun(x_new);
            nfev += 1;
            double step_h_norm = norm2(step_h);
            bool allfinite = true;
            for (double vv : f_new)
                if (!std::isfinite(vv)) allfinite = false;
            if (!allfinite) {
                Delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = 0.5 * np_dot(f_new, f_new);
            actual_reduction = cost - cost_new;
            auto dr = update_tr_radius(Delta, actual_reduction, predicted_reduction, step_h_norm,
                                       step_h_norm > 0.95 * Delta);
            double Delta_new = dr.first, ratio = dr.second;
            step_norm = norm2(step);
            int term = check_termination(actual_reduction, cost, step_norm, norm2(x), ratio, ftol,
                                         xtol);
            trace("step", iteration, x_new);
            trace1("costnew", iteration, cost_new);
            if (term != 0) {
                termination_status = term;
                terminated = true;
                break;
            }
            alpha *= Delta / Delta_new;
            Delta = Delta_new;
        }
        if (actual_reduction > 0) {
            x = x_new;
            f = f_new;
            cost = cost_new;
            J = jac_2point(fun, x, f, lb, ub, m);
            njev += 1;
            g = compute_grad(J, f);
        } else {
            step_norm = 0;
            actual_reduction = 0;
        }
        iteration += 1;
    }

    Result res;
    res.x = x;
    res.cost = cost;
    res.status = termination_status;
    res.nfev = nfev;
    res.njev = njev;
    return res;
}

}  // namespace trf
