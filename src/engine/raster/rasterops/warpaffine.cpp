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

MaskU8 warp_affine_nearest(const MaskU8& src, const double m[2][3], int width, int height) {
    // Exact port of OpenCV 5.0 warpAffineNearestInvoker_8UC1 as dispatched on
    // AVX2+FMA machines (uf = 16): coefficients truncated to float32; SIMD-body
    // pixels use single-rounded float32 FMA, scalar-tail pixels use separate
    // float32 mul/add; coordinates round half-even; border constant 0.
    // Without WARP_INVERSE_MAP, warpAffine first inverts M in double precision.
    MaskU8 out(height, width, 0);
    double dm[6];
    for (int i = 0; i < 6; ++i) dm[i] = m[i / 3][i % 3];
    double D = dm[0] * dm[4] - dm[1] * dm[3];
    D = D != 0 ? 1.0 / D : 0;
    double A11 = dm[4] * D, A22 = dm[0] * D;
    dm[0] = A11;
    dm[1] *= -D;
    dm[3] *= -D;
    dm[4] = A22;
    double b1 = -dm[0] * dm[2] - dm[1] * dm[5];
    double b2 = -dm[3] * dm[2] - dm[4] * dm[5];
    dm[2] = b1;
    dm[5] = b2;
    float M[6];
    for (int i = 0; i < 6; ++i) M[i] = (float)dm[i];
    constexpr int uf = 16;
    for (int y = 0; y < height; ++y) {
        float mx = (float)y * M[1] + M[2];
        float my = (float)y * M[4] + M[5];
        int x = 0;
        for (; x <= width - uf; x += uf) {
            for (int i = 0; i < uf; ++i) {
                float xf = (float)(x + i);
                float sx = fmaf(M[0], xf, mx);
                float sy = fmaf(M[3], xf, my);
                int ix = (int)std::lrintf(sx);
                int iy = (int)std::lrintf(sy);
                if ((unsigned)ix < (unsigned)src.cols && (unsigned)iy < (unsigned)src.rows) out(y, x + i) = src(iy, ix);
            }
        }
        for (; x < width; ++x) {
            float sx = (float)x * M[0] + (float)y * M[1] + M[2];
            float sy = (float)x * M[3] + (float)y * M[4] + M[5];
            int ix = (int)std::lrintf(sx);
            int iy = (int)std::lrintf(sy);
            if ((unsigned)ix < (unsigned)src.cols && (unsigned)iy < (unsigned)src.rows) out(y, x) = src(iy, ix);
        }
    }
    return out;
}

}  // namespace gr
