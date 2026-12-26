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

// Verbatim port of OpenCV 5.0 drawing.cpp fillPoly for LINE_8, single-channel:
// LineIterator (8-connected Bresenham), clipLine, CollectPolyEdges,
// FillEdgeCollection - fixed-point int64 edge walking with boundary lines drawn
// via Line(). Inputs are pre-rounded with np.rint semantics by the caller path.

namespace {

constexpr int XY_SHIFT = 16;
constexpr int64_t XY_ONE = 1LL << XY_SHIFT;

struct LineIter {
    int err = 0, count = 0;
    int minusDelta = 0, plusDelta = 0;
    int minusStep = 0, plusStep = 0;
    int minusShift = 0, plusShift = 0;
    int px = 0, py = 0;

    void step() {
        int maskv = err < 0 ? -1 : 0;
        err += minusDelta + (plusDelta & maskv);
        px += minusShift + (plusShift & maskv);
        py += minusStep + (plusStep & maskv);
    }
};

// cv::clipLine(Size2l, Point2l&, Point2l&) - exact, including double math.
inline bool clip_line2l(int64_t width, int64_t height, int64_t& x1, int64_t& y1, int64_t& x2, int64_t& y2) {
    int64_t right = width - 1, bottom = height - 1;
    if (width <= 0 || height <= 0) return false;
    int c1 = (x1 < 0) + (x1 > right) * 2 + (y1 < 0) * 4 + (y1 > bottom) * 8;
    int c2 = (x2 < 0) + (x2 > right) * 2 + (y2 < 0) * 4 + (y2 > bottom) * 8;
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
        int64_t a;
        if (c1 & 12) {
            a = c1 < 8 ? 0 : bottom;
            x1 += (int64_t)((double)(a - y1) * (x2 - x1) / (y2 - y1));
            y1 = a;
            c1 = (x1 < 0) + (x1 > right) * 2;
        }
        if (c2 & 12) {
            a = c2 < 8 ? 0 : bottom;
            x2 += (int64_t)((double)(a - y2) * (x2 - x1) / (y2 - y1));
            y2 = a;
            c2 = (x2 < 0) + (x2 > right) * 2;
        }
        if ((c1 & c2) == 0 && (c1 | c2) != 0) {
            if (c1) {
                a = c1 == 1 ? 0 : right;
                y1 += (int64_t)((double)(a - x1) * (y2 - y1) / (x2 - x1));
                x1 = a;
                c1 = 0;
            }
            if (c2) {
                a = c2 == 1 ? 0 : right;
                y2 += (int64_t)((double)(a - x2) * (y2 - y1) / (x2 - x1));
                x2 = a;
                c2 = 0;
            }
        }
    }
    return (c1 | c2) == 0;
}

// cv::LineIterator::init in non-ptmode (clipping to full image), connectivity 8,
// leftToRight=true - the exact invocation cv::Line uses.
inline LineIter make_line_iter(int width, int height, int x1, int y1, int x2, int y2) {
    LineIter it;
    int64_t lx1 = x1, ly1 = y1, lx2 = x2, ly2 = y2;
    if ((unsigned)x1 >= (unsigned)width || (unsigned)x2 >= (unsigned)width || (unsigned)y1 >= (unsigned)height ||
        (unsigned)y2 >= (unsigned)height) {
        if (!clip_line2l(width, height, lx1, ly1, lx2, ly2)) {
            it.count = 0;
            return it;
        }
    }
    int px = (int)lx1, py = (int)ly1;
    int qx = (int)lx2, qy = (int)ly2;
    int delta_x = 1, delta_y = 1;
    int dx = qx - px;
    int dy = qy - py;
    if (dx < 0) {
        // leftToRight = true
        dx = -dx;
        dy = -dy;
        px = qx;
        py = qy;
    }
    if (dy < 0) {
        dy = -dy;
        delta_y = -1;
    }
    bool vert = dy > dx;
    if (vert) {
        std::swap(dx, dy);
        std::swap(delta_x, delta_y);
    }
    // connectivity == 8
    it.err = dx - (dy + dy);
    it.plusDelta = dx + dx;
    it.minusDelta = -(dy + dy);
    it.minusShift = delta_x;
    it.plusShift = 0;
    it.minusStep = 0;
    it.plusStep = delta_y;
    it.count = dx + 1;
    if (vert) {
        std::swap(it.plusStep, it.plusShift);
        std::swap(it.minusStep, it.minusShift);
    }
    it.px = px;
    it.py = py;
    return it;
}

inline void draw_line8(MaskU8& mask, int x1, int y1, int x2, int y2, uint8_t value) {
    LineIter it = make_line_iter(mask.cols, mask.rows, x1, y1, x2, y2);
    for (int i = 0; i < it.count; ++i) {
        mask(it.py, it.px) = value;
        it.step();
    }
}

struct PolyEdge {
    int y0 = 0, y1 = 0;
    int64_t x = 0, dx = 0;
    PolyEdge* next = nullptr;
};

}  // namespace

void fill_poly(MaskU8& mask, const Points& points, uint8_t value) {
    if (points.size() < 3) return;
    // Python rasterize_primitive rounds vertices with np.rint (half-even) to
    // int32 before cv2.fillPoly; shift=0, offset=0, line_type=LINE_8.
    int count = (int)points.size();
    std::vector<int64_t> vx(count), vy(count);
    for (int i = 0; i < count; ++i) {
        vx[i] = (int64_t)std::rint(points.x(i));
        vy[i] = (int64_t)std::rint(points.y(i));
    }

    // ---- CollectPolyEdges (shift = 0, delta = 0) ----
    std::vector<PolyEdge> edges;
    edges.reserve(count + 1);
    int64_t pt0x = vx[count - 1] << XY_SHIFT;
    int64_t pt0y = vy[count - 1];
    for (int i = 0; i < count; ++i) {
        int64_t pt1x = vx[i] << XY_SHIFT;
        int64_t pt1y = vy[i];
        // LINE_8 branch: integer endpoints rounded half-up from fixed point.
        int t0x = (int)((pt0x + (XY_ONE >> 1)) >> XY_SHIFT);
        int t1x = (int)((pt1x + (XY_ONE >> 1)) >> XY_SHIFT);
        int t0y = (int)pt0y, t1y = (int)pt1y;
        draw_line8(mask, t0x, t0y, t1x, t1y, value);
        // use clipped endpoints to create a more accurate PolyEdge
        int64_t pt0cx = t0x, pt0cy = pt0y;
        int64_t pt1cx = t1x, pt1cy = pt1y;
        if ((unsigned)t0x >= (unsigned)mask.cols || (unsigned)t1x >= (unsigned)mask.cols ||
            (unsigned)t0y >= (unsigned)mask.rows || (unsigned)t1y >= (unsigned)mask.rows) {
            int64_t cx1 = t0x, cy1 = t0y, cx2 = t1x, cy2 = t1y;
            clip_line2l(mask.cols, mask.rows, cx1, cy1, cx2, cy2);
            t0x = (int)cx1; t0y = (int)cy1; t1x = (int)cx2; t1y = (int)cy2;
            if (t0y != t1y) {
                pt0cy = t0y;
                pt1cy = t1y;
            }
        }
        pt0cx = (int64_t)t0x << XY_SHIFT;
        pt1cx = (int64_t)t1x << XY_SHIFT;

        if (pt0y != pt1y) {
            PolyEdge edge;
            edge.dx = (pt1cx - pt0cx) / (pt1cy - pt0cy);
            if (pt0y < pt1y) {
                edge.y0 = (int)pt0y;
                edge.y1 = (int)pt1y;
                edge.x = pt0cx + (pt0y - pt0cy) * edge.dx;
            } else {
                edge.y0 = (int)pt1y;
                edge.y1 = (int)pt0y;
                edge.x = pt1cx + (pt1y - pt1cy) * edge.dx;
            }
            edges.push_back(edge);
        }
        pt0x = pt1x;
        pt0y = pt1y;
    }

    // ---- FillEdgeCollection ----
    int total = (int)edges.size();
    if (total < 2) return;
    int y_max = INT_MIN, y_min = INT_MAX;
    int64_t x_max = (int64_t)0xFFFFFFFFFFFFFFFFLL, x_min = 0x7FFFFFFFFFFFFFFFLL;
    for (int i = 0; i < total; i++) {
        PolyEdge& e1 = edges[i];
        int64_t x1 = e1.x + (e1.y1 - e1.y0) * e1.dx;
        y_min = std::min(y_min, e1.y0);
        y_max = std::max(y_max, e1.y1);
        x_min = std::min(x_min, e1.x);
        x_max = std::max(x_max, e1.x);
        x_min = std::min(x_min, x1);
        x_max = std::max(x_max, x1);
    }
    if (y_max < 0 || y_min >= mask.rows || x_max < 0 || x_min >= ((int64_t)mask.cols << XY_SHIFT)) return;

    std::sort(edges.begin(), edges.end(), [](const PolyEdge& e1, const PolyEdge& e2) {
        if (e1.y0 != e2.y0) return e1.y0 < e2.y0;
        if (e1.x != e2.x) return e1.x < e2.x;
        return e1.dx < e2.dx;
    });

    int64_t delta = XY_ONE - 1;
    PolyEdge tmp;
    tmp.y0 = INT_MAX;
    edges.push_back(tmp);
    int i = 0;
    tmp.next = nullptr;
    PolyEdge* e = &edges[i];
    y_max = std::min(y_max, mask.rows);

    for (int y = e->y0; y < y_max; y++) {
        PolyEdge *last, *prelast, *keep_prelast;
        int draw = 0;
        int clipline = y < 0;

        prelast = &tmp;
        last = tmp.next;
        while (last || e->y0 == y) {
            if (last && last->y1 == y) {
                prelast->next = last->next;
                last = last->next;
                continue;
            }
            keep_prelast = prelast;
            if (last && (e->y0 > y || last->x < e->x)) {
                prelast = last;
                last = last->next;
            } else if (i < total) {
                prelast->next = e;
                e->next = last;
                prelast = e;
                e = &edges[++i];
            } else
                break;

            if (draw) {
                if (!clipline) {
                    int x1, x2;
                    if (keep_prelast->x > prelast->x) {
                        x1 = (int)((prelast->x + delta) >> XY_SHIFT);
                        x2 = (int)(keep_prelast->x >> XY_SHIFT);
                    } else {
                        x1 = (int)((keep_prelast->x + delta) >> XY_SHIFT);
                        x2 = (int)(prelast->x >> XY_SHIFT);
                    }
                    if (x1 < mask.cols && x2 >= 0) {
                        if (x1 < 0) x1 = 0;
                        if (x2 >= mask.cols) x2 = mask.cols - 1;
                        for (int x = x1; x <= x2; ++x) mask(y, x) = value;
                    }
                }
                keep_prelast->x += keep_prelast->dx;
                prelast->x += prelast->dx;
            }
            draw ^= 1;
        }

        keep_prelast = nullptr;
        do {
            prelast = &tmp;
            last = tmp.next;
            PolyEdge* last_exchange = nullptr;
            while (last != keep_prelast && last->next != nullptr) {
                PolyEdge* te = last->next;
                if (last->x > te->x) {
                    prelast->next = te;
                    last->next = te->next;
                    te->next = last;
                    prelast = te;
                    last_exchange = prelast;
                } else {
                    prelast = last;
                    last = te;
                }
            }
            if (last_exchange == nullptr) break;
            keep_prelast = last_exchange;
        } while (keep_prelast != tmp.next && keep_prelast != &tmp);
    }
}

}  // namespace gr
