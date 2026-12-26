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

// cv2.distanceTransform(src, cv2.DIST_L2, maskSize) as actually executed by the
// pip opencv-python build (OpenCV 5.0 + IPP 2026): IPP's float32 two-pass
// chamfer, reverse-engineered bit-exact. Clipped border handling (no sentinel
// padding), foreground initialized to FLT_MAX, single float32 addition per
// neighbor candidate. Verified bit-exact against cv2 on random, sparse, dense,
// frame and degenerate masks for both mask sizes.

ImageD distance_transform_l2(const MaskU8& src, int mask_size) {
    const bool use5 = mask_size == 5;
    const float HV = use5 ? 1.0f : 0.955f;
    const float DIAG = use5 ? 1.4f : 1.3693f;
    const float LONG = 2.1969f;
    const float FLTMAX = 3.4028234663852886e+38f;
    const int h = src.rows, w = src.cols;
    ImageD out(h, w);
    std::vector<float> fd((size_t)h * w);
    auto F = [&](int x, int y) -> float& { return fd[(size_t)y * w + x]; };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) F(x, y) = src(y, x) ? FLTMAX : 0.f;

    // forward pass: top-down, left-to-right
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (!src(y, x)) {
                F(x, y) = 0.f;
                continue;
            }
            float best = FLTMAX;
            bool any = false;
            auto cand = [&](int nx, int ny, float m) {
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) return;
                float v = F(nx, ny) + m;
                if (!any || v < best) { best = v; any = true; }
            };
            if (!use5) {
                cand(x - 1, y - 1, DIAG);
                cand(x, y - 1, HV);
                cand(x + 1, y - 1, DIAG);
                cand(x - 1, y, HV);
            } else {
                cand(x - 1, y - 2, LONG);
                cand(x - 2, y - 1, LONG);
                cand(x - 1, y - 1, DIAG);
                cand(x - 1, y, HV);
                cand(x + 1, y - 2, LONG);
                cand(x + 2, y - 1, LONG);
                cand(x + 1, y - 1, DIAG);
                cand(x, y - 1, HV);
            }
            if (any) F(x, y) = best;
        }
    }
    // backward pass: bottom-up, right-to-left
    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            float best = F(x, y);
            auto cand = [&](int nx, int ny, float m) {
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) return;
                float v = F(nx, ny) + m;
                if (v < best) best = v;
            };
            if (!use5) {
                cand(x + 1, y + 1, DIAG);
                cand(x, y + 1, HV);
                cand(x - 1, y + 1, DIAG);
                cand(x + 1, y, HV);
            } else {
                cand(x + 1, y + 2, LONG);
                cand(x + 2, y + 1, LONG);
                cand(x + 1, y + 1, DIAG);
                cand(x + 1, y, HV);
                cand(x - 1, y + 2, LONG);
                cand(x - 2, y + 1, LONG);
                cand(x - 1, y + 1, DIAG);
                cand(x, y + 1, HV);
            }
            F(x, y) = best;
        }
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) out(y, x) = (double)F(x, y);
    return out;
}

}  // namespace gr
