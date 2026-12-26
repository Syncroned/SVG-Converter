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

double contour_area(const Contour& c) {
    // cv2.contourArea: Green's theorem over the pixel-corner polygon
    double area = 0.0;
    size_t n = c.size();
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1) % n;
        area += (double)c.xs[i] * c.ys[j] - (double)c.xs[j] * c.ys[i];
    }
    return std::abs(area / 2.0);
}

double arc_length(const Contour& c, bool closed) {
    double len = 0.0;
    size_t n = c.size();
    if (n < 2) return 0.0;
    size_t limit = closed ? n : n - 1;
    for (size_t i = 0; i < limit; ++i) {
        size_t j = (i + 1) % n;
        double dx = (double)c.xs[j] - c.xs[i];
        double dy = (double)c.ys[j] - c.ys[i];
        len += std::sqrt(dx * dx + dy * dy);
    }
    return len;
}

Contour approx_poly_dp(const Contour& c, double epsilon, bool closed) {
    // Verbatim port of OpenCV 5.0 approxPolyDP_ for integer contours (T=int):
    // Ramer-Douglas-Peucker with segment-clamped distances, exact integer
    // arithmetic in the dot/cross products, and the final straight-line
    // cleanup pass. Contour vertex order and duplication semantics preserved.
    int count0 = (int)c.size();
    Contour out;
    if (count0 == 0) return out;

    std::vector<int> sx(count0), sy(count0);
    for (int i = 0; i < count0; ++i) {
        sx[i] = (int)c.xs[i];
        sy[i] = (int)c.ys[i];
    }
    std::vector<int> dx_out(count0 * 2 + 2), dy_out(count0 * 2 + 2);

    double eps = epsilon * epsilon;
    int count = count0;
    int new_count = 0;
    int init_iters = 3;
    int is_closed = closed ? 1 : 0;
    bool le_eps = false;

    struct Slice {
        int start = 0, end = 0;
    };
    std::vector<Slice> stack;
    stack.reserve(32);
    Slice slice, right_slice;

    int start_x = -1000000, start_y = -1000000;
    int end_x = 0, end_y = 0, pt_x = 0, pt_y = 0;
    int pos = 0, wpos = 0;

    if (!is_closed) {
        right_slice.start = count;
        end_x = sx[0];
        end_y = sy[0];
        start_x = sx[count - 1];
        start_y = sy[count - 1];
        if (start_x != end_x || start_y != end_y) {
            slice.start = 0;
            slice.end = count - 1;
            stack.push_back(slice);
        } else {
            is_closed = 1;
            init_iters = 1;
        }
    }

    if (is_closed) {
        right_slice.start = 0;
        for (int i = 0; i < init_iters; i++) {
            double dist, max_dist = 0;
            pos = (pos + right_slice.start) % count;
            start_x = sx[pos];
            start_y = sy[pos];
            if (++pos >= count) pos = 0;
            for (int j = 1; j < count; j++) {
                pt_x = sx[pos];
                pt_y = sy[pos];
                if (++pos >= count) pos = 0;
                int dx = pt_x - start_x;
                int dy = pt_y - start_y;
                dist = (double)(dx * dx + dy * dy);
                if (dist > max_dist) {
                    max_dist = dist;
                    right_slice.start = j;
                }
            }
            le_eps = max_dist <= eps;
        }
        if (!le_eps) {
            right_slice.end = slice.start = pos % count;
            slice.end = right_slice.start = (right_slice.start + slice.start) % count;
            stack.push_back(right_slice);
            stack.push_back(slice);
        } else {
            dx_out[new_count] = start_x;
            dy_out[new_count] = start_y;
            new_count++;
        }
    }

    while (!stack.empty()) {
        slice = stack.back();
        stack.pop_back();
        end_x = sx[slice.end];
        end_y = sy[slice.end];
        pos = slice.start;
        start_x = sx[pos];
        start_y = sy[pos];
        if (++pos >= count) pos = 0;

        if (pos != slice.end) {
            double max_dist_2_mul_segment_len_2 = 0;
            int dx = end_x - start_x;
            int dy = end_y - start_y;
            double segment_len_2 = (double)(dx * dx + dy * dy);

            while (pos != slice.end) {
                pt_x = sx[pos];
                pt_y = sy[pos];
                if (++pos >= count) pos = 0;
                double projection = (double)((pt_x - start_x) * dx + (pt_y - start_y) * dy);
                double dist_2_mul_segment_len_2;
                if (projection < 0) {
                    dist_2_mul_segment_len_2 =
                        (double)((pt_x - start_x) * (pt_x - start_x) + (pt_y - start_y) * (pt_y - start_y)) *
                        segment_len_2;
                } else if (projection > segment_len_2) {
                    dist_2_mul_segment_len_2 =
                        (double)((pt_x - end_x) * (pt_x - end_x) + (pt_y - end_y) * (pt_y - end_y)) * segment_len_2;
                } else {
                    double dist = (double)((pt_y - start_y) * dx - (pt_x - start_x) * dy);
                    dist_2_mul_segment_len_2 = dist * dist;
                }
                if (dist_2_mul_segment_len_2 > max_dist_2_mul_segment_len_2) {
                    max_dist_2_mul_segment_len_2 = dist_2_mul_segment_len_2;
                    right_slice.start = (pos + count - 1) % count;
                }
            }
            le_eps = max_dist_2_mul_segment_len_2 <= eps * segment_len_2;
        } else {
            le_eps = true;
            start_x = sx[slice.start];
            start_y = sy[slice.start];
        }

        if (le_eps) {
            dx_out[new_count] = start_x;
            dy_out[new_count] = start_y;
            new_count++;
        } else {
            right_slice.end = slice.end;
            slice.end = right_slice.start;
            stack.push_back(right_slice);
            stack.push_back(slice);
        }
    }

    if (!is_closed) {
        dx_out[new_count] = sx[count - 1];
        dy_out[new_count] = sy[count - 1];
        new_count++;
    }

    // final cleanup: remove extra points on almost-straight lines
    is_closed = closed ? 1 : 0;
    count = new_count;
    // guard against degenerate small outputs (opencv assumes count >= 1 here)
    if (count == 0) return out;
    pos = is_closed ? count - 1 : 0;
    start_x = dx_out[pos];
    start_y = dy_out[pos];
    if (++pos >= count) pos = 0;
    wpos = pos;
    pt_x = dx_out[pos];
    pt_y = dy_out[pos];
    if (++pos >= count) pos = 0;

    for (int i = !is_closed; i < count - !is_closed && new_count > 2; i++) {
        end_x = dx_out[pos];
        end_y = dy_out[pos];
        if (++pos >= count) pos = 0;
        int dx = end_x - start_x;
        int dy = end_y - start_y;
        double dist = std::fabs((double)((pt_x - start_x) * dy - (pt_y - start_y) * dx));
        double successive_inner_product =
            (double)((pt_x - start_x) * (end_x - pt_x) + (pt_y - start_y) * (end_y - pt_y));
        if (dist * dist <= 0.5 * eps * (double)(dx * dx + dy * dy) && dx != 0 && dy != 0 &&
            successive_inner_product >= 0) {
            new_count--;
            dx_out[wpos] = start_x = end_x;
            dy_out[wpos] = start_y = end_y;
            if (++wpos >= count) wpos = 0;
            pt_x = dx_out[pos];
            pt_y = dy_out[pos];
            if (++pos >= count) pos = 0;
            i++;
            continue;
        }
        dx_out[wpos] = start_x = pt_x;
        dy_out[wpos] = start_y = pt_y;
        if (++wpos >= count) wpos = 0;
        pt_x = end_x;
        pt_y = end_y;
    }

    if (!is_closed) {
        dx_out[wpos] = pt_x;
        dy_out[wpos] = pt_y;
    }

    for (int i = 0; i < new_count; ++i) {
        out.xs.push_back(dx_out[i]);
        out.ys.push_back(dy_out[i]);
    }
    return out;
}

LineFit fit_line_l2(const Contour& c) {
    // cv2.fitLine DIST_L2 (linefit.cpp fitLine2D_wods), weights=nullptr.
    // Input points are cv float32 exactly-converted integers; arithmetic is
    // double, mean uses reciprocal multiplication, output truncates to float32.
    LineFit out{};
    size_t n = c.size();
    if (n < 2) return out;
    // origin = points[0] (fitLineOriginIndex returns 0 for weights=nullptr)
    double ox = (double)(float)c.xs[0], oy = (double)(float)c.ys[0];
    double mx = 0, my = 0;
    double sumw = 0;
    for (size_t i = 0; i < n; ++i) {
        // mean += 1.0 * (Point2d(points[i]) - origin): multiply by exactly 1.0
        double px = (double)(float)c.xs[i] - ox;
        double py = (double)(float)c.ys[i] - oy;
        mx += 1.0 * px;
        my += 1.0 * py;
        sumw += 1.0;
    }
    double inv = 1.0 / sumw;
    mx *= inv;
    my *= inv;
    double xx = 0, xy = 0, yy = 0;
    for (size_t i = 0; i < n; ++i) {
        double px = ((double)(float)c.xs[i] - ox) - mx;
        double py = ((double)(float)c.ys[i] - oy) - my;
        xx += 1.0 * (px * px);
        xy += 1.0 * (px * py);
        yy += 1.0 * (py * py);
    }
    double angle = 0.5 * std::atan2(2 * xy, xx - yy);
    double cx = ox + mx, cy = oy + my;
    // static_cast<float> truncation of each output component
    out.vx = (double)(float)std::cos(angle);
    out.vy = (double)(float)std::sin(angle);
    out.x0 = (double)(float)cx;
    out.y0 = (double)(float)cy;
    return out;
}

}  // namespace gr
