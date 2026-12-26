#include "raster/rasterops.hpp"
#include "core/parallel.hpp"
#include "exact/cvsvd.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>

namespace gr {

namespace {

// Jacobi eigen decomposition for symmetric 3x3
void jacobi3(double a[3][3], double eigenvalues[3], double eigenvectors[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) eigenvectors[i][j] = (i == j) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0;
        for (int p = 0; p < 3; ++p)
            for (int q = p + 1; q < 3; ++q) off += a[p][q] * a[p][q];
        if (off < 1e-24) break;
        for (int p = 0; p < 3; ++p)
            for (int q = p + 1; q < 3; ++q) {
                if (std::abs(a[p][q]) < 1e-18) continue;
                double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1));
                double cs = 1.0 / std::sqrt(t * t + 1);
                double sn = t * cs;
                for (int k = 0; k < 3; ++k) {
                    double akp = a[k][p], akq = a[k][q];
                    a[k][p] = cs * akp - sn * akq;
                    a[k][q] = sn * akp + cs * akq;
                }
                for (int k = 0; k < 3; ++k) {
                    double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = cs * apk - sn * aqk;
                    a[q][k] = sn * apk + cs * aqk;
                }
                for (int k = 0; k < 3; ++k) {
                    double vkp = eigenvectors[k][p], vkq = eigenvectors[k][q];
                    eigenvectors[k][p] = cs * vkp - sn * vkq;
                    eigenvectors[k][q] = sn * vkp + cs * vkq;
                }
            }
    }
    for (int i = 0; i < 3; ++i) eigenvalues[i] = a[i][i];
}

}  // namespace

EllipseFit fit_ellipse(const Contour& cnt) {
    // Verbatim port of cv::fitEllipseNoDirect (opencv 5.0 shapedescr.cpp),
    // integer-point input depth, including the SVDecomp/solve DECOMP_SVD chain.
    int n = (int)cnt.size();
    EllipseFit out{};
    if (n < 5) return out;

    // float center accumulation (Point2f semantics)
    float cx_f = 0.f, cy_f = 0.f;
    std::vector<float> pxs(n), pys(n);
    for (int i = 0; i < n; i++) {
        pxs[i] = (float)cnt.xs[i];
        pys[i] = (float)cnt.ys[i];
        cx_f += pxs[i];
        cy_f += pys[i];
    }
    cx_f /= n;
    cy_f /= n;

    // pxs/pys hold the ORIGINAL (uncentered) float points; centering happens per-use
    double s = 0;
    for (int i = 0; i < n; i++) {
        float px = pxs[i] - cx_f;
        float py = pys[i] - cy_f;
        float fabsum = std::fabs(px) + std::fabs(py);
        s += fabsum;
    }
    double scale = 100. / (s > FLT_EPSILON ? s : FLT_EPSILON);

    std::vector<double> Ad(n * 5), bd(n), gfp(5), rp(5), vd(25), wd(5), ud(n * 5);

    auto build_design = [&]() {
        for (int i = 0; i < n; i++) {
            float fx = pxs[i] - cx_f;
            float fy = pys[i] - cy_f;
            double px = (double)fx * scale;
            double py = (double)fy * scale;
            bd[i] = 10000.0;
            Ad[i * 5] = -px * px;
            Ad[i * 5 + 1] = -py * py;
            Ad[i * 5 + 2] = -px * py;
            Ad[i * 5 + 3] = px;
            Ad[i * 5 + 4] = py;
        }
    };

    build_design();

    cvsvd::Mat A = cvsvd::Mat::wrap(Ad.data(), n, 5, 5);
    cvsvd::Mat u, vt;
    cvsvd::svd_compute(A, wd, u, vt);

    if (wd[0] * FLT_EPSILON > wd[4]) {
        // degenerate retry with RNG noise - theRNG() default state
        float eps = (float)(s / (n * 2) * 1e-3);
        cvsvd::RNG rng(0xffffffff);
        for (int i = 0; i < n; i++) {
            // RNG::uniform(-eps, eps): next()*(b-a)/2^32 + a in float ops
            auto uni = [&](float a, float b) -> float {
                float t = (float)((double)rng.next() * (1.0 / 4294967296.0));
                return t * (b - a) + a;
            };
            pxs[i] += uni(-eps, eps);
            pys[i] += uni(-eps, eps);
        }
        build_design();
        cvsvd::svd_compute(A, wd, u, vt);
    }

    cvsvd::svd_backsubst(wd, u, vt, bd, gfp);

    // solve the 2x2 center system via DECOMP_SVD
    {
        cvsvd::Mat A2(2, 2);
        std::vector<double> b2(2), x2(2);
        A2(0, 0) = 2 * gfp[0];
        A2(0, 1) = gfp[2];
        A2(1, 0) = gfp[2];
        A2(1, 1) = 2 * gfp[1];
        b2[0] = gfp[3];
        b2[1] = gfp[4];
        cvsvd::solve_svd(A2, b2, x2);
        rp[0] = x2[0];
        rp[1] = x2[1];
    }

    // re-fit for parameters A - C with those center coordinates
    {
        cvsvd::Mat A3(n, 3);
        std::vector<double> b3(n), x3(3);
        for (int i = 0; i < n; i++) {
            float fx = pxs[i] - cx_f;
            float fy = pys[i] - cy_f;
            double px = (double)fx * scale;
            double py = (double)fy * scale;
            b3[i] = 1.0;
            A3(i, 0) = (px - rp[0]) * (px - rp[0]);
            A3(i, 1) = (py - rp[1]) * (py - rp[1]);
            A3(i, 2) = (px - rp[0]) * (py - rp[1]);
        }
        cvsvd::solve_svd(A3, b3, x3);
        gfp[0] = x3[0];
        gfp[1] = x3[1];
        gfp[2] = x3[2];
    }

    const double min_eps = 1e-8;
    double t;
    rp[4] = -0.5 * std::atan2(gfp[2], gfp[1] - gfp[0]);
    if (std::fabs(gfp[2]) > min_eps)
        t = gfp[2] / std::sin(-2.0 * rp[4]);
    else
        t = gfp[1] - gfp[0];
    rp[2] = std::fabs(gfp[0] + gfp[1] - t);
    if (rp[2] > min_eps)
        rp[2] = std::sqrt(2.0 / rp[2]);
    rp[3] = std::fabs(gfp[0] + gfp[1] + t);
    if (rp[3] > min_eps)
        rp[3] = std::sqrt(2.0 / rp[3]);

    float bx = (float)(rp[0] / scale) + cx_f;
    float by = (float)(rp[1] / scale) + cy_f;
    float width = (float)(rp[2] * 2 / scale);
    float height = (float)(rp[3] * 2 / scale);
    float angle = 0.f;
    if (width > height) {
        float tmp = width;
        width = height;
        height = tmp;
        angle = (float)(90 + rp[4] * 180 / 3.1415926535897932384626433832795);
    }
    if (angle < -180) angle += 360;
    if (angle > 360) angle -= 360;

    out.cx = bx;
    out.cy = by;
    out.major = width;
    out.minor = height;
    out.angle_deg = angle;
    return out;
}

EllipseFit fit_ellipse_legacy_unused(const Contour& c) {
    size_t n = c.size();
    EllipseFit out{};
    if (n < 5) return out;

    double mx = 0, my = 0;
    for (size_t i = 0; i < n; ++i) { mx += c.xs[i]; my += c.ys[i]; }
    mx /= (double)n;
    my /= (double)n;

    // design matrix moments
    double s[3][3]{};
    std::vector<double> dx(n), dy(n);
    double maxd = 0;
    for (size_t i = 0; i < n; ++i) {
        dx[i] = c.xs[i] - mx;
        dy[i] = c.ys[i] - my;
        maxd = std::max(maxd, std::abs(dx[i]) + std::abs(dy[i]));
    }
    if (maxd == 0) return out;
    double scale = 1.0 / maxd;
    // scatter matrix of [x^2, xy, y^2, x, y, 1] with constraint; we follow
    // Fitzgibbon: minimize |D a|^2 subject to a^T C a = 1 where C has
    // 2 for a*c - b^2 formulation. Implementation via scatter decomposition:
    // S1 (quadratic), S2 (mixed), S3 (linear).
    double S1[3][3]{}, S2[3][3]{}, S3[3][3]{};
    for (size_t i = 0; i < n; ++i) {
        double x = dx[i] * scale, y = dy[i] * scale;
        double q[3] = {x * x, x * y, y * y};
        double l[3] = {x, y, 1.0};
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                S1[a][b] += q[a] * q[b];
                S2[a][b] += q[a] * l[b];
                S3[a][b] += l[a] * l[b];
            }
        }
    }
    // M = inv(C1) restricted: C1 for quadratic part is [[2,0,0],[0,-1,0],[0,0,2]]
    // inv(C1) = [[0.5,0,0],[0,-1,0],[0,0,0.5]]
    // T = -inv(S3) * S2^T ; A = S1 + S2 T ; then eigen of inv(C1) A
    // invert S3
    double det =
        S3[0][0] * (S3[1][1] * S3[2][2] - S3[1][2] * S3[2][1]) -
        S3[0][1] * (S3[1][0] * S3[2][2] - S3[1][2] * S3[2][0]) +
        S3[0][2] * (S3[1][0] * S3[2][1] - S3[1][1] * S3[2][0]);
    if (std::abs(det) < 1e-30) return out;
    double invS3[3][3];
    invS3[0][0] = (S3[1][1] * S3[2][2] - S3[1][2] * S3[2][1]) / det;
    invS3[0][1] = (S3[0][2] * S3[2][1] - S3[0][1] * S3[2][2]) / det;
    invS3[0][2] = (S3[0][1] * S3[1][2] - S3[0][2] * S3[1][1]) / det;
    invS3[1][0] = (S3[1][2] * S3[2][0] - S3[1][0] * S3[2][2]) / det;
    invS3[1][1] = (S3[0][0] * S3[2][2] - S3[0][2] * S3[2][0]) / det;
    invS3[1][2] = (S3[0][2] * S3[1][0] - S3[0][0] * S3[1][2]) / det;
    invS3[2][0] = (S3[1][0] * S3[2][1] - S3[1][1] * S3[2][0]) / det;
    invS3[2][1] = (S3[0][1] * S3[2][0] - S3[0][0] * S3[2][1]) / det;
    invS3[2][2] = (S3[0][0] * S3[1][1] - S3[0][1] * S3[1][0]) / det;

    double T[3][3]{};  // -inv(S3) * S2^T
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double sum = 0;
            for (int k = 0; k < 3; ++k) sum += invS3[a][k] * S2[b][k];
            T[a][b] = -sum;
        }
    double A[3][3]{};
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double sum = 0;
            for (int k = 0; k < 3; ++k) sum += S2[a][k] * T[k][b];
            A[a][b] = S1[a][b] + sum;
        }
    // CA = inv(C1) * A
    double CA[3][3];
    for (int j = 0; j < 3; ++j) {
        CA[0][j] = 0.5 * A[0][j];
        CA[1][j] = -1.0 * A[1][j];
        CA[2][j] = 0.5 * A[2][j];
    }
    // CA is not symmetric; use Jacobi on symmetrized fallback if needed.
    // For the generalized problem the proper solution finds the eigenvector
    // with positive eigenvalue. We solve the nonsymmetric eigenproblem
    // crudely via inverse-free power iteration on the symmetric part when
    // needed; most practical inputs are well-behaved with Jacobi after
    // balancing. Here: use power iteration for dominant eigenvector then
    // check the constraint sign.
    double evals[3];
    double evecs[3][3];
    {
        // symmetrize minor numerical asymmetry
        double sym[3][3];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) sym[a][b] = (CA[a][b] + CA[b][a]) / 2.0;
        jacobi3(sym, evals, evecs);
    }
    // choose eigenvector whose eigenvalue is positive and 4ac-b^2 > 0
    double best_score = -1;
    int best = -1;
    for (int i = 0; i < 3; ++i) {
        double av = evecs[0][i], bv = evecs[1][i], cv = evecs[2][i];
        double cond = 4 * av * cv - bv * bv;
        if (evals[i] > 0 && cond > 0 && evals[i] > best_score) {
            best_score = evals[i];
            best = i;
        }
    }
    if (best < 0) {
        for (int i = 0; i < 3 && best < 0; ++i)
            if (evals[i] > 0) best = i;
    }
    if (best < 0) return out;
    double qa = evecs[0][best], qb = evecs[1][best], qc = evecs[2][best];
    // linear part: a2 = T * a1
    double lin[3];
    for (int a = 0; a < 3; ++a) {
        double v[3] = {qa, qb, qc};
        lin[a] = T[a][0] * v[0] + T[a][1] * v[1] + T[a][2] * v[2];
    }
    double qd = lin[0], qe = lin[1], qf = lin[2];
    // conic: a x^2 + b xy + c y^2 + d x + e y + f = 0 in scaled coords
    // convert to center/axes
    double denom = qb * qb - 4 * qa * qc;
    if (denom == 0) return out;
    double cx = (2 * qc * qd - qb * qe) / denom;
    double cy = (2 * qa * qe - qb * qd) / denom;
    double fa = qf + qa * cx * cx + qb * cx * cy + qc * cy * cy + qd * cx + qe * cy;
    if (fa == 0) return out;
    double mean_ac = (qa + qc) / 2.0;
    double diff = std::sqrt(((qa - qc) / 2.0) * ((qa - qc) / 2.0) + qb * qb / 4.0);
    double l1 = mean_ac + diff;
    double l2 = mean_ac - diff;
    if (l1 == 0 || l2 == 0) return out;
    double axis1 = std::sqrt(-fa / l1) / scale * 2.0;
    double axis2 = std::sqrt(-fa / l2) / scale * 2.0;
    double angle = 0.5 * std::atan2(qb, qa - qc) * 180.0 / M_PI;
    out.cx = cx / scale + mx;
    out.cy = cy / scale + my;
    out.major = std::max(axis1, axis2);
    out.minor = std::min(axis1, axis2);
    out.angle_deg = angle;
    return out;
}

}  // namespace gr
