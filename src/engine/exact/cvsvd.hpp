// Verbatim port of OpenCV's Jacobi SVD chain (modules/core/src/lapack.cpp, double precision)
// as needed by fitEllipseNoDirect: SVDecomp, SVBackSubst, solve(DECOMP_SVD).
// Arithmetic ordering and constants replicated exactly, including the RNG-based
// degenerate-vector regeneration path.
#pragma once

#include <cmath>
#include <cfloat>
#include <vector>
#include <algorithm>

namespace cvsvd {

// opencv RNG for the degenerate singular vector path (fixed seed 0x12345678 there)
struct RNG {
    uint64_t state;
    explicit RNG(uint64_t s) : state(s ? s : 0xffffffff) {}
    unsigned next() {
        state = (uint64_t)(unsigned)state * 4164903690U + (uint64_t)(state >> 32);
        return (unsigned)state;
    }
};

// JacobiSVDImpl_<double> verbatim.
// At: n column-vectors of length m, column i at At + i*astep (element units).
// Vt: n x n row-major with row stride vstep (element units), or empty.
inline void jacobi_svd(double* At, int astep, double* W_out, double* Vt, int vstep,
                       int m, int n, int n1)
{
    const double minval = DBL_MIN;
    const double eps = DBL_EPSILON * 10;
    std::vector<double> Wbuf(n);
    double* W = Wbuf.data();
    double c, s;
    int max_iter = std::max(m, 30);

    for (int i = 0; i < n; i++) {
        double sd = 0;
        for (int k = 0; k < m; k++) {
            double t = At[i * astep + k];
            sd += t * t;
        }
        W[i] = sd;
        if (Vt) {
            for (int k = 0; k < n; k++) Vt[i * vstep + k] = 0;
            Vt[i * vstep + i] = 1;
        }
    }

    for (int iter = 0; iter < max_iter; iter++) {
        bool changed = false;

        for (int i = 0; i < n - 1; i++)
            for (int j = i + 1; j < n; j++) {
                double* Ai = At + i * astep;
                double* Aj = At + j * astep;
                double a = W[i], p = 0, b = W[j];

                for (int k = 0; k < m; k++)
                    p += Ai[k] * Aj[k];

                if (std::abs(p) <= eps * std::sqrt(a * b))
                    continue;

                p *= 2;
                double beta = a - b, gamma = hypot(p, beta);
                if (beta < 0) {
                    double delta = (gamma - beta) * 0.5;
                    s = std::sqrt(delta / gamma);
                    c = p / (gamma * s * 2);
                } else {
                    c = std::sqrt((gamma + beta) / (gamma * 2));
                    s = p / (gamma * c * 2);
                }

                a = b = 0;
                for (int k = 0; k < m; k++) {
                    double t0 = c * Ai[k] + s * Aj[k];
                    double t1 = -s * Ai[k] + c * Aj[k];
                    Ai[k] = t0;
                    Aj[k] = t1;
                    a += t0 * t0;
                    b += t1 * t1;
                }
                W[i] = a;
                W[j] = b;

                changed = true;

                if (Vt) {
                    double* Vi = Vt + i * vstep;
                    double* Vj = Vt + j * vstep;
                    // scalar rotation - see note on SIMD givens below
                    for (int k = 0; k < n; k++) {
                        double t0 = c * Vi[k] + s * Vj[k];
                        double t1 = -s * Vi[k] + c * Vj[k];
                        Vi[k] = t0;
                        Vj[k] = t1;
                    }
                }
            }
        if (!changed) break;
    }

    for (int i = 0; i < n; i++) {
        double sd = 0;
        for (int k = 0; k < m; k++) {
            double t = At[i * astep + k];
            sd += t * t;
        }
        W[i] = std::sqrt(sd);
    }

    for (int i = 0; i < n - 1; i++) {
        int j = i;
        for (int k = i + 1; k < n; k++) {
            if (W[j] < W[k]) j = k;
        }
        if (i != j) {
            std::swap(W[i], W[j]);
            if (Vt) {
                for (int k = 0; k < m; k++)
                    std::swap(At[i * astep + k], At[j * astep + k]);
                for (int k = 0; k < n; k++)
                    std::swap(Vt[i * vstep + k], Vt[j * vstep + k]);
            }
        }
    }

    for (int i = 0; i < n; i++) W_out[i] = W[i];

    if (!Vt) return;

    RNG rng(0x12345678);
    for (int i = 0; i < n1; i++) {
        double sd = i < n ? W[i] : 0;

        for (int ii = 0; ii < 100 && sd <= minval; ii++) {
            const double val0 = 1.0 / m;
            for (int k = 0; k < m; k++) {
                double val = (rng.next() & 256) != 0 ? val0 : -val0;
                At[i * astep + k] = val;
            }
            for (int iter = 0; iter < 2; iter++) {
                for (int j = 0; j < i; j++) {
                    sd = 0;
                    for (int k = 0; k < m; k++)
                        sd += At[i * astep + k] * At[j * astep + k];
                    double asum = 0;
                    for (int k = 0; k < m; k++) {
                        double t = At[i * astep + k] - sd * At[j * astep + k];
                        At[i * astep + k] = t;
                        asum += std::abs(t);
                    }
                    asum = asum > eps * 100 ? 1 / asum : 0;
                    for (int k = 0; k < m; k++)
                        At[i * astep + k] *= asum;
                }
            }
            sd = 0;
            for (int k = 0; k < m; k++) {
                double t = At[i * astep + k];
                sd += t * t;
            }
            sd = std::sqrt(sd);
        }

        s = sd > minval ? 1 / sd : 0.;
        for (int k = 0; k < m; k++)
            At[i * astep + k] *= s;
    }
}

// SVBkSbImpl_<double> for nb == 1 (single rhs column) - the only usage in fitEllipse.
// Layout semantics replicated from opencv: u/v access via delta strides, transposed flags.
inline void svbksb(int m, int n, const double* w, int incw,
                   const double* u, int ldu, bool uT,
                   const double* v, int ldv, bool vT,
                   const double* b, int ldb,
                   double* x, int ldx)
{
    const double eps = DBL_EPSILON * 2;
    double threshold = 0;
    int udelta0 = uT ? ldu : 1, udelta1 = uT ? 1 : ldu;
    int vdelta0 = vT ? ldv : 1, vdelta1 = vT ? 1 : ldv;
    int nm = std::min(m, n);

    for (int i = 0; i < n; i++) x[i * ldx] = 0;

    for (int i = 0; i < nm; i++)
        threshold += w[i * incw];
    threshold *= eps;

    const double* up = u;
    const double* vp = v;
    for (int i = 0; i < nm; i++, up += udelta0, vp += vdelta0) {
        double wi = w[i * incw];
        if (std::abs(wi) <= threshold)
            continue;
        wi = 1 / wi;

        double s = 0;
        for (int j = 0; j < m; j++)
            s += up[j * udelta1] * b[j * ldb];
        s *= wi;

        for (int j = 0; j < n; j++)
            x[j * ldx] = x[j * ldx] + s * vp[j * vdelta1];
    }
}

// matrix helpers: row-major double matrices with stride in elements
struct Mat {
    std::vector<double> buf;
    double* data = nullptr;
    int rows = 0, cols = 0, step = 0; // step in elements
    Mat() {}
    Mat(int r, int c) : buf((size_t)r * c), rows(r), cols(c), step(c) { data = buf.data(); }
    // wrap external memory with stride
    static Mat wrap(double* p, int r, int c, int step_elems) {
        Mat m;
        m.data = p;
        m.rows = r;
        m.cols = c;
        m.step = step_elems;
        return m;
    }
    double& operator()(int i, int j) { return data[i * step + j]; }
};

// _SVDcompute verbatim for the m >= n, no-flags case (fitEllipse usage).
// Input src: rows x cols row-major. Outputs: w (n), u (rows x n), vt (n x n) - all row-major contiguous.
inline void svd_compute(const Mat& src, std::vector<double>& w_out, Mat& u_out, Mat& vt_out)
{
    int m = src.rows, n = src.cols;
    // fitEllipse always has m >= n; the transpose-swap case is not needed
    int urows = n;
    // opencv aligns strides to 16 bytes; arithmetic unaffected, but replicate memory steps
    int astep = m; // aligned stride in elements - alignment padding does not affect values
    int vstep = n;

    std::vector<double> tempa_buf((size_t)urows * astep, 0.0);
    // transpose src into temp_a (n x m)
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            tempa_buf[j * astep + i] = src.data[i * src.step + j];

    std::vector<double> tempw(n);
    std::vector<double> tempv_buf((size_t)n * vstep);

    jacobi_svd(tempa_buf.data(), astep, tempw.data(), tempv_buf.data(), vstep, m, n, urows);

    w_out = tempw;
    // u = transpose(temp_u) where temp_u is urows x m in the same buffer → u is m x urows
    u_out = Mat(m, urows);
    for (int i = 0; i < urows; i++)
        for (int j = 0; j < m; j++)
            u_out(j, i) = tempa_buf[i * astep + j];
    vt_out = Mat(n, n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            vt_out(i, j) = tempv_buf[i * vstep + j];
}

// SVD::backSubst for nb=1: x = v * inv(w) * uT * b
// w: n-vector; u: m x n row-major; vt: n x n row-major; b: m-vector; x: n-vector output.
inline void svd_backsubst(const std::vector<double>& w, const Mat& u, const Mat& vt,
                          const std::vector<double>& b, std::vector<double>& x)
{
    int m = u.rows, n = vt.cols;
    x.assign(n, 0.0);
    // SVBkSb(m, n, w, wstep=1(elem), u, u.step, false, vt, vt.step, true, b, 1, 1, x, 1)
    svbksb(m, n, w.data(), 1, u.data, u.step, false, vt.data, vt.step, true, b.data(), 1, x.data(), 1);
}

// solve(A, b, x, DECOMP_SVD) verbatim for double, m >= n.
// A: m x n row-major, b: m-vector, x: n-vector output.
inline void solve_svd(const Mat& src, const std::vector<double>& b_in, std::vector<double>& x_out)
{
    int m = src.rows, n = src.cols;
    // a = transpose(src) - n x m matrix, JacobiSVD treats as n columns of length m
    int astep = m;
    std::vector<double> abuf((size_t)n * astep);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            abuf[j * astep + i] = src.data[i * src.step + j];

    std::vector<double> w(n);
    std::vector<double> vbuf((size_t)n * n);
    jacobi_svd(abuf.data(), astep, w.data(), vbuf.data(), n, m, n, n);

    // u = a; SVBkSb with uT=true, vT=true
    x_out.assign(n, 0.0);
    svbksb(m, n, w.data(), 1, abuf.data(), astep, true, vbuf.data(), n, true, b_in.data(), 1, x_out.data(), 1);
}

} // namespace cvsvd
