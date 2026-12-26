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

MaskU8 erode_kernel(const MaskU8& mask, int k) {
    MaskU8 out(mask.rows, mask.cols, 0);
    int r = k / 2;
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask(y, x)) continue;
            bool all = true;
            for (int dy = -r; dy <= r && all; ++dy)
                for (int dx = -r; dx <= r; ++dx) {
                    int yy = y + dy, xx = x + dx;
                    if (yy < 0 || yy >= mask.rows || xx < 0 || xx >= mask.cols || !mask(yy, xx)) {
                        all = false;
                        break;
                    }
                }
            out(y, x) = all ? mask(y, x) : 0;
        }
    return out;
}

MaskU8 erode3(const MaskU8& mask) {
    MaskU8 out(mask.rows, mask.cols, 0);
    for (int y = 1; y < mask.rows - 1; ++y)
        for (int x = 1; x < mask.cols - 1; ++x) {
            uint8_t m = mask(y, x);
            if (!m) continue;
            bool all = true;
            for (int dy = -1; dy <= 1 && all; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (!mask(y + dy, x + dx)) { all = false; break; }
            out(y, x) = all ? m : 0;
        }
    return out;
}

MaskU8 dilate3(const MaskU8& mask) {
    MaskU8 out(mask.rows, mask.cols, 0);
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask(y, x)) continue;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    int yy = y + dy, xx = x + dx;
                    if (yy >= 0 && yy < mask.rows && xx >= 0 && xx < mask.cols)
                        out(yy, xx) = mask(y, x);
                }
        }
    return out;
}

}  // namespace gr
