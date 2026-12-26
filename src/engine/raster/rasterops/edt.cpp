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

// 1D squared EDT lower envelope, Felzenszwalb-Huttenlocher.
void edt_1d(std::vector<double>& f, std::vector<double>& d, std::vector<int>& v, std::vector<double>& z) {
    int n = (int)f.size();
    int k = 0;
    v[0] = 0;
    z[0] = -1e20;
    z[1] = 1e20;
    auto sq = [](double x) { return x * x; };
    for (int q = 1; q < n; ++q) {
        double s = ((f[q] + sq(q)) - (f[v[k]] + sq(v[k]))) / (2.0 * q - 2.0 * v[k]);
        while (s <= z[k]) {
            --k;
            s = ((f[q] + sq(q)) - (f[v[k]] + sq(v[k]))) / (2.0 * q - 2.0 * v[k]);
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        d[q] = sq(q - v[k]) + f[v[k]];
    }
}

}  // namespace

ImageD distance_transform_edt(const MaskU8& src) {
    // Distance to nearest zero pixel for every pixel. Pixels that are zero get 0.
    int rows = src.rows, cols = src.cols;
    const double INF = 1e18;
    ImageD sqdist(rows, cols);
    // initialize: zero pixels have distance 0 to themselves; others INF
    std::vector<double> colf(std::max(rows, cols));
    std::vector<double> cold(std::max(rows, cols));
    std::vector<int> v(std::max(rows, cols) + 1);
    std::vector<double> z(std::max(rows, cols) + 2);

    // pass over columns: f = 0 where src==0 else INF
    // Columns are independent 1D transforms - parallelize over disjoint
    // column ranges; each worker uses its own scratch buffers. Bit-exact.
    ImageD tmp(rows, cols);
    parallel_for((size_t)cols, [&](size_t x0, size_t x1) {
        std::vector<double> lf(std::max(rows, cols)), ld(std::max(rows, cols));
        std::vector<int> lv(std::max(rows, cols) + 1);
        std::vector<double> lz(std::max(rows, cols) + 2);
        for (size_t x = x0; x < x1; ++x) {
            for (int y = 0; y < rows; ++y) lf[y] = src(y, (int)x) ? INF : 0.0;
            edt_1d(lf, ld, lv, lz);
            for (int y = 0; y < rows; ++y) tmp(y, (int)x) = ld[y];
        }
    }, 8);
    // pass over rows (same independence)
    parallel_for((size_t)rows, [&](size_t y0, size_t y1) {
        std::vector<double> lf(std::max(rows, cols)), ld(std::max(rows, cols));
        std::vector<int> lv(std::max(rows, cols) + 1);
        std::vector<double> lz(std::max(rows, cols) + 2);
        for (size_t y = y0; y < y1; ++y) {
            for (int x = 0; x < cols; ++x) lf[x] = tmp((int)y, x);
            edt_1d(lf, ld, lv, lz);
            for (int x = 0; x < cols; ++x) sqdist((int)y, x) = ld[x];
        }
    }, 8);
    ImageD out(rows, cols);
    for (size_t i = 0; i < out.data.size(); ++i) {
        double d2 = sqdist.data[i];
        out.data[i] = src.data[i] ? std::sqrt(d2) : 0.0;
    }
    return out;
}

}  // namespace gr
