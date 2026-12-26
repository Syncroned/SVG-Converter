#pragma once

// Minimal numpy-flavoured dense linear algebra for the georeconstruct port.
// The Python code overwhelmingly uses small 3x3 affine matrices plus
// elementwise array maths on 2D images. This header provides Mat3 and the
// few BLAS-like helpers the port needs.

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "exact/lapack_bind.hpp"

namespace gr {

struct Mat3 {
    // Row-major 3x3.
    double v[3][3]{};

    Mat3() = default;
    Mat3(std::initializer_list<std::initializer_list<double>> rows) {
        int r = 0;
        for (const auto& row : rows) {
            int c = 0;
            for (double x : row) {
                if (r < 3 && c < 3) v[r][c] = x;
                ++c;
            }
            ++r;
        }
    }

    static Mat3 identity() { return eye(); }
    static Mat3 translation(double x, double y) {
        Mat3 m = eye();
        m.v[0][2] = x;
        m.v[1][2] = y;
        return m;
    }

    static Mat3 eye() {
        Mat3 m;
        m.v[0][0] = m.v[1][1] = m.v[2][2] = 1.0;
        return m;
    }
    double& operator()(int r, int c) { return v[r][c]; }
    double operator()(int r, int c) const { return v[r][c]; }

    Mat3 operator*(const Mat3& o) const {
        // numpy `@` dispatches to openblas dgemm - replicate bit-exactly when
        // the dll is available, naive summation otherwise.
        Mat3 out;
        if (lapackbind::matmul(&v[0][0], &o.v[0][0], &out.v[0][0], 3, 3, 3)) return out;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) s += v[i][k] * o.v[k][j];
                out.v[i][j] = s;
            }
        return out;
    }

    // Determinant of the upper-left 2x2 (numpy: np.linalg.det(m[:2,:2])).
    double det2() const { return v[0][0] * v[1][1] - v[0][1] * v[1][0]; }

    double det() const {
        return v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1])
             - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0])
             + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    }

    Mat3 inverse() const {
        // np.linalg.inv = dgesv with identity rhs inside scipy-openblas;
        // replicate bit-exactly when available, adjugate otherwise.
        Mat3 out;
        if (lapackbind::inv(&v[0][0], &out.v[0][0], 3)) return out;
        double d = det();
        out.v[0][0] = (v[1][1] * v[2][2] - v[1][2] * v[2][1]) / d;
        out.v[0][1] = (v[0][2] * v[2][1] - v[0][1] * v[2][2]) / d;
        out.v[0][2] = (v[0][1] * v[1][2] - v[0][2] * v[1][1]) / d;
        out.v[1][0] = (v[1][2] * v[2][0] - v[1][0] * v[2][2]) / d;
        out.v[1][1] = (v[0][0] * v[2][2] - v[0][2] * v[2][0]) / d;
        out.v[1][2] = (v[0][2] * v[1][0] - v[0][0] * v[1][2]) / d;
        out.v[2][0] = (v[1][0] * v[2][1] - v[1][1] * v[2][0]) / d;
        out.v[2][1] = (v[0][1] * v[2][0] - v[0][0] * v[2][1]) / d;
        out.v[2][2] = (v[0][0] * v[1][1] - v[0][1] * v[1][0]) / d;
        return out;
    }
};

inline Mat3 affine_matrix(double a, double b, double c, double d, double e, double f) {
    Mat3 m;
    m.v[0][0] = a; m.v[0][1] = c; m.v[0][2] = e;
    m.v[1][0] = b; m.v[1][1] = d; m.v[1][2] = f;
    m.v[2][0] = 0.0; m.v[2][1] = 0.0; m.v[2][2] = 1.0;
    return m;
}

inline Mat3 translation(double x, double y) { return affine_matrix(1, 0, 0, 1, x, y); }
inline Mat3 scaling(double x, double y) { return affine_matrix(x, 0, 0, y, 0, 0); }
inline Mat3 rotation_degrees(double angle) {
    // np.deg2rad(x) = x * (pi/180) - single multiplication
    double theta = angle * (M_PI / 180.0);
    double c = std::cos(theta), s = std::sin(theta);
    return affine_matrix(c, s, -s, c, 0, 0);
}

// numpy: out = eye; for m in matrices: out = out @ m - strictly left-to-right.
// Multiplying by eye first is exact, so folding from the left starting with the
// first matrix reproduces the association order bit-for-bit.
inline Mat3 compose() { return Mat3::eye(); }
inline Mat3 compose(const Mat3& only) { return only; }
template <typename... Rest>
inline Mat3 compose(const Mat3& first, const Mat3& second, Rest... rest) {
    Mat3 acc = first * second;
    if constexpr (sizeof...(rest) > 0) {
        // fold remaining left-to-right
        Mat3 mats[] = {rest...};
        for (const Mat3& m : mats) acc = acc * m;
    }
    return acc;
}

// printf-style formatting matching python's "%.9g"/"%.12g" exactly.
inline std::string format_g(double value, int precision = 9) {
    if (value == 0.0) value = 0.0;  // normalize -0
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*g", precision, value);
    return buf;
}

}  // namespace gr
