#pragma once

// Minimal 2D array types replacing the numpy usage in georeconstruct.
// The Python code mostly manipulates 2D masks/images elementwise plus
// small point arrays, so a full ndarray is unnecessary.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gr {

template <typename T>
struct Array2D {
    int rows = 0, cols = 0;
    std::vector<T> data;

    Array2D() = default;
    Array2D(int r, int c) : rows(r), cols(c), data((size_t)r * c) {}
    Array2D(int r, int c, T fill) : rows(r), cols(c), data((size_t)r * c, fill) {}

    T& operator()(int y, int x) { return data[(size_t)y * cols + x]; }
    T operator()(int y, int x) const { return data[(size_t)y * cols + x]; }
    T* row(int y) { return data.data() + (size_t)y * cols; }
    const T* row(int y) const { return data.data() + (size_t)y * cols; }

    bool empty() const { return rows == 0 || cols == 0; }
    size_t size() const { return data.size(); }

    void fill(T value) {
        for (auto& v : data) v = value;
    }

    // numpy .sum() for numeric types
    int64_t count_nonzero() const {
        int64_t n = 0;
        for (T v : data)
            if (v) ++n;
        return n;
    }
    double sum() const {
        double s = 0;
        for (T v : data) s += (double)v;
        return s;
    }
    double mean() const { return data.empty() ? 0.0 : sum() / (double)data.size(); }
};

// numpy float64 .sum() replication: pairwise reduction exactly as numpy's
// scalar pairwise_sum (verified bit-identical on this machine for all sizes).
inline double npsum_pairwise(const double* a, size_t n) {
    if (n == 0) return 0.0;
    if (n < 8) {
        double res = 0.0;
        for (size_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        size_t end = n - (n % 8);
        for (; i < end; i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return npsum_pairwise(a, n2) + npsum_pairwise(a + n2, n - n2);
}
inline double npsum(const std::vector<double>& a) {
    return a.empty() ? 0.0 : npsum_pairwise(a.data(), a.size());
}

using MaskU8 = Array2D<uint8_t>;    // 0/1 or 0..255 images
using MaskBool = Array2D<uint8_t>;  // semantically boolean
using ImageD = Array2D<double>;

struct RGBA {
    uint8_t r = 0, g = 0, b = 0, a = 0;
};
using ImageRGBA = Array2D<RGBA>;

// Boolean ops on masks (operand types uint8 0/1)
inline MaskBool operator&(const MaskBool& a, const MaskBool& b) {
    MaskBool out(a.rows, a.cols);
    for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = a.data[i] && b.data[i];
    return out;
}
inline MaskBool operator|(const MaskBool& a, const MaskBool& b) {
    MaskBool out(a.rows, a.cols);
    for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = a.data[i] || b.data[i];
    return out;
}
inline MaskBool operator~(const MaskBool& a) {
    MaskBool out(a.rows, a.cols);
    for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = !a.data[i];
    return out;
}
inline MaskBool and_not(const MaskBool& a, const MaskBool& b) {  // a & ~b
    MaskBool out(a.rows, a.cols);
    for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = a.data[i] && !b.data[i];
    return out;
}

// np.nonzero(mask) -> (ys, xs)
inline void nonzero(const MaskBool& mask, std::vector<int>& ys, std::vector<int>& xs) {
    ys.clear();
    xs.clear();
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x)
            if (mask(y, x)) {
                ys.push_back(y);
                xs.push_back(x);
            }
}

// Nx2 double point array, row-major contiguous.
struct Points {
    std::vector<double> xy;  // x,y interleaved per row? NO - rows are (x, y) pairs: xy[2*i], xy[2*i+1]
    size_t n = 0;

    Points() = default;
    explicit Points(size_t count) : xy(count * 2, 0.0), n(count) {}

    static Points from(const std::vector<std::pair<double, double>>& pts) {
        Points out(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) {
            out.xy[2 * i] = pts[i].first;
            out.xy[2 * i + 1] = pts[i].second;
        }
        return out;
    }

    double& x(size_t i) { return xy[2 * i]; }
    double& y(size_t i) { return xy[2 * i + 1]; }
    double x(size_t i) const { return xy[2 * i]; }
    double y(size_t i) const { return xy[2 * i + 1]; }

    size_t size() const { return n; }
    bool empty() const { return n == 0; }

    void push(double px, double py) {
        xy.push_back(px);
        xy.push_back(py);
        ++n;
    }

    std::pair<double, double> operator[](size_t i) const { return {x(i), y(i)}; }
};

// transform_points(points, matrix): hom = [x y 1]; (M @ hom.T).T[:, :2]
template <typename M>
inline Points transform_points(const Points& points, const M& matrix) {
    Points out(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        double px = points.x(i), py = points.y(i);
        out.x(i) = matrix(0, 0) * px + matrix(0, 1) * py + matrix(0, 2);
        out.y(i) = matrix(1, 0) * px + matrix(1, 1) * py + matrix(1, 2);
    }
    return out;
}

}  // namespace gr
