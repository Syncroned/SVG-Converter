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

// Verbatim port of OpenCV 5.0 modules/imgproc/src/contours_new.cpp for 8-bit
// binary images (the schar path): modes RETR_EXTERNAL / RETR_CCOMP, methods
// CHAIN_APPROX_NONE / CHAIN_APPROX_SIMPLE.

namespace {

constexpr int8_t CV_MASK8_RIGHT = (int8_t)0x80;  // 1000 0000
constexpr int8_t CV_MASK8_NEW = 2;               // 0000 0010
constexpr int8_t CV_MASK8_FLAGS = (int8_t)0xFE;  // 1111 1110
constexpr int8_t CV_MASK8_BLACK = 1;             // 0000 0001
constexpr int8_t CV_MASK8_LVAL = 0x7F;           // 0111 1111

// chainCodeDeltas[8] = {{1,0},{1,-1},{0,-1},{-1,-1},{-1,0},{-1,1},{0,1},{1,1}}
inline int cv_chain_dx(int s) { const int d[8] = {1, 1, 0, -1, -1, -1, 0, 1}; return d[s % 8]; }
inline int cv_chain_dy(int s) { const int d[8] = {0, -1, -1, -1, 0, 1, 1, 1}; return d[s % 8]; }
inline int cv_get_delta(int s, int step) { return cv_chain_dx(s) + cv_chain_dy(s) * step; }

struct CvContourNode {
    int parent = -1, first_child = -1, prev = -1, next = -1, ctable_next = -1;
    Contour contour;
    bool is_hole = false;
    int ox = 0, oy = 0;  // padded start point (opencv body.origin after reset)
    int brect_x = 0, brect_y = 0, brect_w = 0, brect_h = 0;
};

struct CvScanner {
    std::vector<int8_t> img;  // padded (rows+2) x (cols+2), values 0/1 plus marks
    int rows = 0, cols = 0;   // padded dimensions
    int step = 0;
    int ptx = 1, pty = 1;  // current scanner position
    int lnbd_x = 0, lnbd_y = 1;
    int8_t nbd = 2;
    int mode_external = 0;  // 1 for RETR_EXTERNAL, 0 for CCOMP
    int is_direct = 0;      // CHAIN_APPROX_NONE
    std::vector<CvContourNode> tree;
    int ctable[128];

    int at(int x, int y) const { return (int8_t)img[y * step + x]; }
    int8_t& ref(int idx) { return img[idx]; }

    CvScanner(const MaskU8& mask, bool external, bool direct) {
        cols = mask.cols + 2;
        rows = mask.rows + 2;
        step = cols;
        img.assign((size_t)rows * cols, 0);
        for (int y = 0; y < mask.rows; ++y)
            for (int x = 0; x < mask.cols; ++x)
                img[(y + 1) * step + (x + 1)] = mask(y, x) ? 1 : 0;
        mode_external = external ? 1 : 0;
        is_direct = direct ? 1 : 0;
        tree.emplace_back();  // root node 0
        tree[0].is_hole = true;
        for (int i = 0; i < 128; ++i) ctable[i] = -1;
    }

    // icvFetchContourEx<schar>: traces border starting at padded (sx, sy),
    // records points in unpadded coordinates (offset -1,-1).
    void fetch_contour(int sx, int sy, int8_t nbdv, CvContourNode& node) {
        int i0 = sy * step + sx;
        int pt_x = sx - 1, pt_y = sy - 1;  // origin + offset(-1,-1)
        int rect_x = pt_x, rect_y = pt_y, rect_w = pt_x, rect_h = pt_y;
        int s_end = node.is_hole ? 0 : 4;
        int s = s_end;
        int i1;
        do {
            s = (s - 1) & 7;
            i1 = i0 + cv_get_delta(s, step);
        } while (!(img[i1] != 0) && s != s_end);

        if (s == s_end) {
            // single pixel domain
            img[i0] = (int8_t)(nbdv | CV_MASK8_RIGHT);
            node.contour.xs.push_back(pt_x);
            node.contour.ys.push_back(pt_y);
        } else {
            int i3 = i0;
            int prev_s = s ^ 4;
            for (;;) {
                s_end = s;
                s = s < 15 ? s : 15;  // clamp_direction: min(dir, 15)
                int i4 = i3;
                while (s < 15) {
                    ++s;
                    i4 = i3 + cv_get_delta(s, step);
                    if (img[i4] != 0) break;
                }
                s &= 7;
                // check "right" bound
                if ((unsigned)(s - 1) < (unsigned)s_end) {
                    img[i3] = (int8_t)(nbdv | CV_MASK8_RIGHT);
                } else if (img[i3] == CV_MASK8_BLACK) {
                    img[i3] = nbdv;
                }
                if (s != prev_s || is_direct) {
                    node.contour.xs.push_back(pt_x);
                    node.contour.ys.push_back(pt_y);
                }
                if (s != prev_s) {
                    if (pt_x < rect_x)
                        rect_x = pt_x;
                    else if (pt_x > rect_w)
                        rect_w = pt_x;
                    if (pt_y < rect_y)
                        rect_y = pt_y;
                    else if (pt_y > rect_h)
                        rect_h = pt_y;
                }
                prev_s = s;
                pt_x += cv_chain_dx(s);
                pt_y += cv_chain_dy(s);
                if (i4 == i0 && i3 == i1) break;
                i3 = i4;
                s = (s + 4) & 7;
            }
        }
        node.brect_x = rect_x;
        node.brect_y = rect_y;
        node.brect_w = rect_w - rect_x + 1;
        node.brect_h = rect_h - rect_y + 1;
    }

    // icvTraceContour<schar>: used by findFirstBoundingContour
    bool trace_contour(int sx, int sy, int ex, int ey, bool is_hole) {
        int stop_ptr = ey * step + ex;
        int i0 = sy * step + sx;
        const int elem0 = (int8_t)img[i0];
        auto checkValue = [&](int idx) { return img[idx] != 0; };
        auto isRight = [&](int idx) { return (img[idx] & CV_MASK8_RIGHT) != 0; };
        int s_end = is_hole ? 0 : 4;
        int s = s_end;
        int i1;
        do {
            s = (s - 1) & 7;
            i1 = i0 + cv_get_delta(s, step);
        } while (!checkValue(i1) && s != s_end);

        int i3 = i0;
        if (s != s_end) {
            for (;;) {
                s = s < 15 ? s : 15;
                int i4 = i3;
                while (s < 15) {
                    ++s;
                    i4 = i3 + cv_get_delta(s, step);
                    if (checkValue(i4)) break;
                }
                if (i3 == stop_ptr) {
                    if (!isRight(i3)) {
                        // it's the only contour
                        return true;
                    }
                    // check if this is the last contour encountered during a
                    // raster scan
                    int i5;
                    int t = s;
                    for (;;) {
                        t = (t - 1) & 7;
                        i5 = i3 + cv_get_delta(t, step);
                        if (img[i5] != 0) break;
                        if (t == 0) return true;
                    }
                }
                if (i4 == i0 && i3 == i1) break;
                i3 = i4;
                s = (s + 4) & 7;
            }
        } else {
            return i3 == stop_ptr;
        }
        (void)elem0;
        return false;
    }

    int find_first_bounding_contour(int last_x, int last_y_scan, int y, int lval, int par) {
        (void)last_y_scan;
        int res = par;
        int cur = ctable[lval];
        while (cur != -1) {
            CvContourNode& cur_elem = tree[cur];
            if (((last_x - cur_elem.brect_x) < cur_elem.brect_w) &&
                ((y - cur_elem.brect_y) < cur_elem.brect_h)) {
                if (res != -1) {
                    CvContourNode& res_elem = tree[res];
                    // origin of contour in padded coords: we stored unpadded
                    // points; the trace uses padded start. Reconstruct: the
                    // first contour point +1.
                    if (trace_contour(res_elem.ox, res_elem.oy, last_x, y, res_elem.is_hole)) break;
                }
                res = cur;
            }
            cur = cur_elem.ctable_next;
        }
        return res;
    }

    // returns new node index; updates nbdv in/out per nbd rules
    int make_contour(int8_t& nbdv, bool is_hole, int x, int y) {
        int sx = x - (is_hole ? 1 : 0);
        int sy = y;
        tree.emplace_back();
        int idx = (int)tree.size() - 1;
        CvContourNode& node = tree[idx];
        node.is_hole = is_hole;
        node.ox = sx;
        node.oy = sy;
        int8_t lval;
        if (mode_external) {
            fetch_contour(sx, sy, CV_MASK8_NEW, tree[idx]);
        } else {
            lval = nbdv;
            nbdv = (int8_t)((nbdv + 1) & CV_MASK8_LVAL);
            if (nbdv == 0) nbdv = CV_MASK8_BLACK | CV_MASK8_NEW;
            fetch_contour(sx, sy, lval, tree[idx]);
            tree[idx].brect_x += 1;  // brect.x -= offset.x where offset=-1
            tree[idx].brect_y += 1;
            tree[idx].ctable_next = ctable[lval & 0x7F];
            ctable[lval & 0x7F] = idx;
        }
        return idx;
    }

    bool contour_scan(int prev, int p, int& last_x, int& last_y, int x, int y) {
        bool is_hole = false;
        if (!(prev == 0 && p == 1)) {
            if (p != 0 || prev < 1) return false;
            if ((prev & (int)CV_MASK8_FLAGS) != 0) last_x = x - 1;
            is_hole = true;
        }
        if (mode_external && (is_hole || at(last_x, last_y) > 0)) {
            return false;
        }
        // find contour parent
        int main_parent = -1;
        if (mode_external || (!is_hole) || last_x <= 0) {
            main_parent = 0;
        } else {
            int lval = at(last_x, last_y) & CV_MASK8_LVAL;
            main_parent = find_first_bounding_contour(last_x, last_y, y, lval, main_parent);
            CvContourNode& mp = tree[main_parent];
            if ((int)mp.is_hole == (int)is_hole) {
                if (mp.parent != -1)
                    main_parent = mp.parent;
                else
                    main_parent = 0;
            }
        }
        last_x = x - (is_hole ? 1 : 0);
        int8_t nbdv = nbd;
        int new_idx = make_contour(nbdv, is_hole, x, y);
        // addChild prepends to the parent's child list
        CvContourNode& child = tree[new_idx];
        CvContourNode& parent = tree[main_parent];
        if (parent.first_child != -1) {
            tree[parent.first_child].prev = new_idx;
            child.next = parent.first_child;
        }
        parent.first_child = new_idx;
        child.parent = main_parent;
        child.prev = -1;
        ptx = x + 1;
        pty = y;
        nbd = nbdv;
        return true;
    }

    bool find_next() {
        int x = ptx;
        int y = pty;
        int width = cols - 1;
        int height = rows - 1;
        int last_x = lnbd_x, last_y = lnbd_y;
        int prev = at(x - 1, y);
        for (; y < height; ++y) {
            int p = 0;
            for (; x < width; ++x) {
                // findNextX scalar loop
                p = at(x, y);
                while (x < width && p == prev) {
                    ++x;
                    if (x < width) p = at(x, y);
                }
                if (x >= width) break;
                if (contour_scan(prev, p, last_x, last_y, x, y)) {
                    lnbd_x = last_x;
                    lnbd_y = last_y;
                    return true;
                } else {
                    prev = p;
                    if ((prev & (int)CV_MASK8_FLAGS) != 0) last_x = x;
                }
            }
            last_x = 0;
            last_y = y + 1;
            x = 1;
            prev = 0;
        }
        return false;
    }
};

}  // namespace

// cv2.findContours driver: zero-padded binary image, scanner loop, and
// contourTreeToResults ordering (preorder DFS, children in sibling order).
ContourResult find_contours(const MaskU8& mask, Retrieval mode, Approx method) {
    ContourResult result;
    CvScanner scanner(mask, mode == Retrieval::External, method == Approx::None);
    while (scanner.find_next()) {
    }

    // contourTreeToResults: iterate tree preorder, children first-child-first.
    // The stack pushes siblings from last to first so first_child pops first.
    std::vector<int> order;  // tree indices in output order (excluding root)
    {
        std::vector<int> stack;
        stack.push_back(0);
        while (!stack.empty()) {
            int idx = stack.back();
            stack.pop_back();
            if (idx != 0) order.push_back(idx);
            // find last sibling of first child
            int cur = scanner.tree[idx].first_child;
            if (cur != -1) {
                while (scanner.tree[cur].next != -1) cur = scanner.tree[cur].next;
                std::vector<int> sibs;
                while (cur != -1) {
                    sibs.push_back(cur);
                    cur = scanner.tree[cur].prev;
                }
                // push so that first_child is popped first: push last sibling first
                for (int si = 0; si < (int)sibs.size(); ++si) stack.push_back(sibs[si]);
            }
        }
    }

    // index mapping tree index -> output index
    std::vector<int> mapping(scanner.tree.size(), -1);
    for (size_t i = 0; i < order.size(); ++i) mapping[order[i]] = (int)i;

    for (int idx : order) result.contours.push_back(scanner.tree[idx].contour);

    if (mode == Retrieval::CComp) {
        result.hierarchy.resize(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            CvContourNode& node = scanner.tree[order[i]];
            HierarchyItem h;
            auto mapidx = [&](int t) -> int { return t >= 0 ? mapping[t] : -1; };
            h.next = mapidx(node.next);
            h.prev = mapidx(node.prev);
            h.child = mapidx(node.first_child);
            h.parent = mapidx(node.parent);
            // root parent maps to -1
            if (node.parent == 0) h.parent = -1;
            result.hierarchy[i] = h;
        }
    }
    return result;
}

}  // namespace gr
