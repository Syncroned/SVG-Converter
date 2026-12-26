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

// Verbatim port of OpenCV convhull.cpp convexHull (integer-point Sklansky
// path, clockwise=false, returnPoints=true) + rotcalipers.cpp rotatingCalipers
// CALIPERS_MINAREARECT + minAreaRect + RotatedRect::points, all with the exact
// float32 arithmetic of the originals.

namespace {

int cv_sign_i(int64_t x) { return x > 0 ? 1 : x < 0 ? -1 : 0; }
int cv_sign_i32(int x) { return x > 0 ? 1 : x < 0 ? -1 : 0; }

// Sklansky_<int, int64> operating on indices into the sorted pointer order.
int sklansky_int(const std::vector<std::pair<int, int>>& pts, const std::vector<int>& order, int start,
                 int end, int* stack, int nsign, int sign2) {
    int incr = end > start ? 1 : -1;
    int pprev = start, pcur = pprev + incr, pnext = pcur + incr;
    int stacksize = 3;

    if (start == end || (pts[order[start]].first == pts[order[end]].first &&
                         pts[order[start]].second == pts[order[end]].second)) {
        stack[0] = start;
        return 1;
    }

    stack[0] = pprev;
    stack[1] = pcur;
    stack[2] = pnext;

    end += incr;  // make end = afterend

    while (pnext != end) {
        int cury = pts[order[pcur]].second;
        int nexty = pts[order[pnext]].second;
        int by = nexty - cury;

        if (cv_sign_i32(by) != nsign) {
            int64_t ax = pts[order[pcur]].first - pts[order[pprev]].first;
            int64_t ay = cury - pts[order[pprev]].second;
            int64_t bx = pts[order[pnext]].first - pts[order[pcur]].first;
            int64_t convexity = ay * bx - ax * (int64_t)by;  // if >0 then convex angle

            if (cv_sign_i(convexity) == sign2 && (ax != 0 || ay != 0)) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[stacksize] = pnext;
                stacksize++;
            } else {
                if (pprev == start) {
                    pcur = pnext;
                    stack[1] = pcur;
                    pnext += incr;
                    stack[2] = pnext;
                } else {
                    stack[stacksize - 2] = pnext;
                    pcur = pprev;
                    pprev = stack[stacksize - 4];
                    stacksize--;
                }
            }
        } else {
            pnext += incr;
            stack[stacksize - 1] = pnext;
        }
    }

    return --stacksize;
}

// convexHull for integer points: returns hull vertices in OpenCV output order.
std::vector<std::pair<int, int>> convex_hull_cv(const std::vector<std::pair<int, int>>& input) {
    int total = (int)input.size();
    std::vector<std::pair<int, int>> out;
    if (total == 0) return out;

    // pointer[i] indexes input; sorted by (x, y, original index) - the pointer
    // ordering of the contiguous input array in the reference implementation.
    std::vector<int> pointer(total);
    for (int i = 0; i < total; ++i) pointer[i] = i;
    std::sort(pointer.begin(), pointer.end(), [&](int a, int b) {
        if (input[a].first != input[b].first) return input[a].first < input[b].first;
        if (input[a].second != input[b].second) return input[a].second < input[b].second;
        return a < b;
    });
    // points in sorted order, indexed as in the reference algorithm
    std::vector<std::pair<int, int>> pts(total);
    for (int i = 0; i < total; ++i) pts[i] = input[pointer[i]];
    std::vector<int> ident(total);
    for (int i = 0; i < total; ++i) ident[i] = i;

    int miny_ind = 0, maxy_ind = 0;
    for (int i = 1; i < total; ++i) {
        int y = pts[i].second;
        if (pts[miny_ind].second > y) miny_ind = i;
        if (pts[maxy_ind].second < y) maxy_ind = i;
    }

    std::vector<int> stack(total + 2), hullbuf(total);
    int nout = 0;

    if (pts[0].first == pts[total - 1].first && pts[0].second == pts[total - 1].second) {
        hullbuf[nout++] = 0;
    } else {
        int* tl_stack = stack.data();
        int tl_count = sklansky_int(pts, ident, 0, maxy_ind, tl_stack, -1, 1);
        int* tr_stack = stack.data() + tl_count;
        int tr_count = sklansky_int(pts, ident, total - 1, maxy_ind, tr_stack, -1, -1);

        // clockwise=false: swap tl/tr
        std::swap(tl_stack, tr_stack);
        std::swap(tl_count, tr_count);

        for (int i = 0; i < tl_count - 1; i++) hullbuf[nout++] = tl_stack[i];
        for (int i = tr_count - 1; i > 0; i--) hullbuf[nout++] = tr_stack[i];
        int stop_idx = tr_count > 2 ? tr_stack[1] : tl_count > 2 ? tl_stack[tl_count - 2] : -1;

        int* bl_stack = stack.data();
        int bl_count = sklansky_int(pts, ident, 0, miny_ind, bl_stack, 1, -1);
        int* br_stack = stack.data() + bl_count;
        int br_count = sklansky_int(pts, ident, total - 1, miny_ind, br_stack, 1, 1);

        // clockwise=false: no swap

        if (stop_idx >= 0) {
            int check_idx = bl_count > 2 ? bl_stack[1] : bl_count + br_count > 2 ? br_stack[2 - bl_count] : -1;
            if (check_idx == stop_idx || (check_idx >= 0 && pts[check_idx].first == pts[stop_idx].first &&
                                          pts[check_idx].second == pts[stop_idx].second)) {
                bl_count = std::min(bl_count, 2);
                br_count = std::min(br_count, 2);
            }
        }

        for (int i = 0; i < bl_count - 1; i++) hullbuf[nout++] = bl_stack[i];
        for (int i = br_count - 1; i > 0; i--) hullbuf[nout++] = br_stack[i];

        for (int i = 0; i < nout; ++i) hullbuf[i] = pointer[hullbuf[i]];

        // ascending/descending cyclic-shift normalization
        if (nout >= 3) {
            int min_idx = 0, max_idx = 0, lt = 0;
            for (int i = 1; i < nout; i++) {
                int idx = hullbuf[i];
                lt += hullbuf[i - 1] < idx;
                if (lt > 1 && lt <= i - 2) break;
                if (idx < hullbuf[min_idx]) min_idx = i;
                if (idx > hullbuf[max_idx]) max_idx = i;
            }
            int mmdist = std::abs(max_idx - min_idx);
            if ((mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt >= nout - 2)) {
                int ascending = (max_idx + 1) % nout == min_idx;
                int i0 = ascending ? min_idx : max_idx, j = i0;
                if (i0 > 0) {
                    int i;
                    for (i = 0; i < nout; i++) {
                        int curr_idx = stack[i] = hullbuf[j];
                        int next_j = j + 1 < nout ? j + 1 : 0;
                        int next_idx = hullbuf[next_j];
                        if (i < nout - 1 && ((bool)ascending != (curr_idx < next_idx))) break;
                        j = next_j;
                    }
                    if (i == nout) memcpy(hullbuf.data(), stack.data(), nout * sizeof(hullbuf[0]));
                }
            }
        }
    }

    for (int i = 0; i < nout; ++i) out.push_back(input[hullbuf[i]]);
    return out;
}

inline void rotate90CW(float inx, float iny, float& outx, float& outy) {
    outx = iny;
    outy = -inx;
}
inline void rotate90CCW(float inx, float iny, float& outx, float& outy) {
    outx = -iny;
    outy = inx;
}
inline void rotate180v(float inx, float iny, float& outx, float& outy) {
    outx = -inx;
    outy = -iny;
}

// return true if first vector is to the right (clockwise) of the second
inline bool firstVecIsRight(float v1x, float v1y, float v2x, float v2y) {
    float tmpx, tmpy;
    rotate90CW(v1x, v1y, tmpx, tmpy);
    return tmpx * v2x + tmpy * v2y < 0;
}

// rotatingCalipers CALIPERS_MINAREARECT with orientation=+1; out receives the
// 6 floats: corner.x corner.y vector1.x vector1.y vector2.x vector2.y
void rotating_calipers_minarearect(const std::vector<std::pair<float, float>>& points, float* out) {
    int n = (int)points.size();
    float minarea = 3.4028234663852886e+38f;
    float buffer[8] = {};
    int i, k;
    std::vector<float> inv_vect_length(n);
    std::vector<std::pair<float, float>> vect(n);
    int left = 0, bottom = 0, right = 0, top = 0;
    int seq[4] = {-1, -1, -1, -1};
    float rot_vect_x[4], rot_vect_y[4];

    float base_a;
    float base_b = 0;

    float left_x, right_x, top_y, bottom_y;
    float pt0x = points[0].first, pt0y = points[0].second;

    left_x = right_x = pt0x;
    top_y = bottom_y = pt0y;

    for (i = 0; i < n; i++) {
        double dx, dy;

        if (pt0x < left_x) {
            left_x = pt0x;
            left = i;
        }
        if (pt0x > right_x) {
            right_x = pt0x;
            right = i;
        }
        if (pt0y > top_y) {
            top_y = pt0y;
            top = i;
        }
        if (pt0y < bottom_y) {
            bottom_y = pt0y;
            bottom = i;
        }

        int ni = (i + 1) & (i + 1 < n ? -1 : 0);
        float ptx = points[ni].first, pty = points[ni].second;

        dx = ptx - pt0x;
        dy = pty - pt0y;

        vect[i].first = (float)dx;
        vect[i].second = (float)dy;
        inv_vect_length[i] = (float)(1. / std::sqrt(dx * dx + dy * dy));

        pt0x = ptx;
        pt0y = pty;
    }

    // orientation is passed as +1 (convexHull clockwise=false)
    base_a = 1.f;

    seq[0] = bottom;
    seq[1] = right;
    seq[2] = top;
    seq[3] = left;

    for (k = 0; k < n; k++) {
        int main_element = 0;

        rot_vect_x[0] = vect[seq[0]].first;
        rot_vect_y[0] = vect[seq[0]].second;
        rotate90CW(vect[seq[1]].first, vect[seq[1]].second, rot_vect_x[1], rot_vect_y[1]);
        rotate180v(vect[seq[2]].first, vect[seq[2]].second, rot_vect_x[2], rot_vect_y[2]);
        rotate90CCW(vect[seq[3]].first, vect[seq[3]].second, rot_vect_x[3], rot_vect_y[3]);
        for (i = 1; i < 4; i++) {
            if (firstVecIsRight(rot_vect_x[i], rot_vect_y[i], rot_vect_x[main_element], rot_vect_y[main_element]))
                main_element = i;
        }

        {
            int pindex = seq[main_element];
            float lead_x = vect[pindex].first * inv_vect_length[pindex];
            float lead_y = vect[pindex].second * inv_vect_length[pindex];
            switch (main_element) {
                case 0:
                    base_a = lead_x;
                    base_b = lead_y;
                    break;
                case 1:
                    base_a = lead_y;
                    base_b = -lead_x;
                    break;
                case 2:
                    base_a = -lead_x;
                    base_b = -lead_y;
                    break;
                case 3:
                    base_a = -lead_y;
                    base_b = lead_x;
                    break;
            }
        }
        seq[main_element] += 1;
        seq[main_element] = (seq[main_element] == n) ? 0 : seq[main_element];

        // CALIPERS_MINAREARECT: find area of rectangle
        {
            float height;
            float area;

            float dx = points[seq[1]].first - points[seq[3]].first;
            float dy = points[seq[1]].second - points[seq[3]].second;

            float width = dx * base_a + dy * base_b;

            dx = points[seq[2]].first - points[seq[0]].first;
            dy = points[seq[2]].second - points[seq[0]].second;

            height = -dx * base_b + dy * base_a;

            area = width * height;
            if (area <= minarea) {
                minarea = area;
                ((int*)buffer)[0] = seq[3];
                buffer[1] = base_a;
                buffer[2] = width;
                buffer[3] = base_b;
                buffer[4] = height;
                ((int*)buffer)[5] = seq[0];
                buffer[6] = area;
            }
        }
    }

    float A1 = buffer[1];
    float B1 = buffer[3];

    float A2 = -buffer[3];
    float B2 = buffer[1];

    float C1 = A1 * points[((int*)buffer)[0]].first + points[((int*)buffer)[0]].second * B1;
    float C2 = A2 * points[((int*)buffer)[5]].first + points[((int*)buffer)[5]].second * B2;

    float idet = 1.f / (A1 * B2 - A2 * B1);

    float px = (C1 * B2 - C2 * B1) * idet;
    float py = (A1 * C2 - A2 * C1) * idet;

    out[0] = px;
    out[1] = py;

    out[2] = A1 * buffer[2];
    out[3] = B1 * buffer[2];

    out[4] = A2 * buffer[4];
    out[5] = B2 * buffer[4];
}

}  // namespace

RotatedRect min_area_rect(const Contour& c) {
    // cv2.minAreaRect: convexHull (integer exact) -> float32 conversion ->
    // rotatingCalipers float32 -> RotatedRect float fields
    std::vector<std::pair<int, int>> input;
    for (size_t i = 0; i < c.size(); ++i) input.emplace_back(c.xs[i], c.ys[i]);
    auto hull = convex_hull_cv(input);

    RotatedRect box{0, 0, 0, 0, 0};
    double angle = -M_PI / 2;
    int n = (int)hull.size();

    if (n > 2) {
        std::vector<std::pair<float, float>> hp(n);
        for (int i = 0; i < n; ++i) hp[i] = {(float)hull[i].first, (float)hull[i].second};
        float out[6];
        rotating_calipers_minarearect(hp, out);
        float cx = out[0] + (out[2] + out[4]) * 0.5f;
        float cy = out[1] + (out[3] + out[5]) * 0.5f;
        // reference: width = |vector2| (out[4..5]), height = |vector1| (out[2..3])
        float w = (float)std::sqrt((double)out[4] * out[4] + (double)out[5] * out[5]);
        float h = (float)std::sqrt((double)out[2] * out[2] + (double)out[3] * out[3]);
        box.cx = cx;
        box.cy = cy;
        box.width = w;
        box.height = h;
        if (out[2] == 0.f && out[3] > 0.f) {
            std::swap(box.width, box.height);
        } else {
            angle = -std::atan2((double)out[2], (double)out[3]);
        }
    } else if (n == 2) {
        float x0 = hull[0].first, y0 = hull[0].second;
        float x1 = hull[1].first, y1 = hull[1].second;
        box.cx = (x0 + x1) * 0.5f;
        box.cy = (y0 + y1) * 0.5f;
        double dx = x0 - x1;
        double dy = y0 - y1;
        box.width = 0;
        box.height = (float)std::sqrt(dx * dx + dy * dy);
        if (dx == 0) {
            std::swap(box.width, box.height);
        } else if (dy < 0) {
            angle = std::atan2(dy, dx);
            std::swap(box.width, box.height);
        } else if (dy > 0) {
            angle = -std::atan2(dx, dy);
        }
    } else {
        if (n == 1) {
            box.cx = hull[0].first;
            box.cy = hull[0].second;
        }
    }

    box.angle = (float)(angle * 180 / M_PI);
    return box;
}

std::vector<std::pair<double, double>> box_points(const RotatedRect& r) {
    // RotatedRect::points: double angle conversion, float32 everything else
    float angle = (float)r.angle;
    double angle1 = (double)angle * M_PI / 180.0;
    float b = (float)std::cos(angle1) * 0.5f;
    float a = (float)std::sin(angle1) * 0.5f;
    float cx = (float)r.cx, cy = (float)r.cy;
    float w = (float)r.width, h = (float)r.height;

    const float ah = a * h;
    const float aw = a * w;
    const float bh = b * h;
    const float bw = b * w;
    std::vector<std::pair<double, double>> out(4);
    out[0] = {(double)(cx - ah - bw), (double)(cy + bh - aw)};
    out[1] = {(double)(cx + ah - bw), (double)(cy - bh - aw)};
    out[2] = {(double)(cx + ah + bw), (double)(cy - bh + aw)};
    out[3] = {(double)(cx - ah + bw), (double)(cy + bh + aw)};
    return out;
}

}  // namespace gr
