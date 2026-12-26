// Port of candidates.py - candidate primitive generation from raster masks.

#include "candidates.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "primitives.hpp"
#include "raster.hpp"
#include "exact/lapack_bind.hpp"
#include "exact/xss_argsort.hpp"
#include "core/pyset.hpp"

namespace gr {

namespace {

// solve 2x2 system a*x = b; returns false when singular
bool solve2(double a00, double a01, double a10, double a11, double b0, double b1, double& x0, double& x1) {
    double det = a00 * a11 - a01 * a10;
    if (std::abs(det) < 1e-300) return false;
    x0 = (b0 * a11 - b1 * a01) / det;
    x1 = (a00 * b1 - a10 * b0) / det;
    return true;
}

// 3x3 inverse via adjugate; false when singular
bool inverse3(const double m[3][3], double out[3][3]) {
    double c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    double c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    double c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    double det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if (std::abs(det) < 1e-300) return false;
    double c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    double c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    double c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    double c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    double c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    double c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    out[0][0] = c00 / det;
    out[0][1] = c10 / det;
    out[0][2] = c20 / det;
    out[1][0] = c01 / det;
    out[1][1] = c11 / det;
    out[1][2] = c21 / det;
    out[2][0] = c02 / det;
    out[2][1] = c12 / det;
    out[2][2] = c22 / det;
    return true;
}

void mat3_mul(const double a[3][3], const double b[3][3], double out[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0;
            for (int k = 0; k < 3; ++k) s += a[i][k] * b[k][j];
            out[i][j] = s;
        }
}

// least-squares solution of A x = b for tall A with 3 columns. Bit-exactness
// with np.linalg.lstsq requires the same LAPACK dgelsd binary numpy uses;
// the normal-equations fallback cannot match and is only a safety net.
bool lstsq3(const std::vector<std::array<double, 3>>& a, const std::vector<double>& b, double x[3]) {
    if (lapackbind::available()) {
        int64_t m = (int64_t)a.size(), n = 3;
        std::vector<double> acm((size_t)m * 3);
        for (int64_t i = 0; i < m; ++i)
            for (int j = 0; j < 3; ++j) acm[(size_t)i * 3 + j] = a[i][j];
        // rcond=None -> finfo(float64).eps * max(n, m)
        double rcond = 2.220446049250313e-16 * (double)(n > m ? n : m);
        std::vector<double> xout;
        if (lapackbind::lstsq(acm, m, n, b, rcond, xout)) {
            x[0] = xout[0];
            x[1] = xout[1];
            x[2] = xout[2];
            return true;
        }
        return false;
    }
    double ata[3][3]{};
    double atb[3]{};
    for (size_t i = 0; i < a.size(); ++i) {
        for (int r = 0; r < 3; ++r) {
            atb[r] += a[i][r] * b[i];
            for (int c = 0; c < 3; ++c) ata[r][c] += a[i][r] * a[i][c];
        }
    }
    double inv[3][3];
    if (!inverse3(ata, inv)) return false;
    for (int r = 0; r < 3; ++r) {
        x[r] = 0;
        for (int c = 0; c < 3; ++c) x[r] += inv[r][c] * atb[c];
    }
    return true;
}

inline double hypot2(XY a, XY b) { return std::hypot(a.first - b.first, a.second - b.second); }

std::vector<XY> contour_xy(const Contour& c) {
    std::vector<XY> out;
    for (size_t i = 0; i < c.size(); ++i) out.push_back({(double)c.xs[i], (double)c.ys[i]});
    return out;
}

Contour contour_of(const std::vector<XY>& pts) {
    Contour c;
    for (auto& p : pts) {
        c.xs.push_back((int)std::llround(p.first));
        c.ys.push_back((int)std::llround(p.second));
    }
    return c;
}

ImageD dilate5x5f(const ImageD& src) {
    ImageD out(src.rows, src.cols);
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x) {
            double best = -1e300;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    int yy = y + dy, xx = x + dx;
                    if (yy >= 0 && yy < src.rows && xx >= 0 && xx < src.cols) best = std::max(best, src(yy, xx));
                }
            out(y, x) = best;
        }
    return out;
}

std::string matrix_key(const Mat3& m, int digits) {
    double scale = std::pow(10.0, digits);
    std::string key;
    char buf[32];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) {
            // np.round rounds half-to-even; std::nearbyint matches
            std::snprintf(buf, sizeof(buf), "%lld,", (long long)std::nearbyint(m(r, c) * scale));
            key += buf;
        }
    return key;
}

}  // namespace

Mat3 triangle_matrix(const std::vector<XY>& points) {
    // python: src rows = unit triangle; dst = column_stack((points, ones)).T
    // (transposed - rows are xs, ys, ones); result = dst @ inv(src).
    // inv(src) is exactly [[-1,0,1],[0,-1,1],[1,1,-1]] (integer-valued), so the
    // products are exact in any summation order.
    double dst[3][3] = {{points[0].first, points[1].first, points[2].first},
                        {points[0].second, points[1].second, points[2].second},
                        {1.0, 1.0, 1.0}};
    double inv[3][3] = {{-1.0, 0.0, 1.0}, {0.0, -1.0, 1.0}, {1.0, 1.0, -1.0}};
    double out[3][3];
    mat3_mul(dst, inv, out);
    Mat3 m;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) m(i, j) = out[i][j];
    return m;
}

std::vector<XY> cyclic_quad(const std::vector<XY>& points) {
    double cx = 0, cy = 0;
    for (auto& p : points) {
        cx += p.first;
        cy += p.second;
    }
    cx /= points.size();
    cy /= points.size();
    // python: order = np.argsort(np.arctan2(...)) - x86-simd-sort tie ordering replicated
    std::vector<double> angles(points.size());
    for (size_t i = 0; i < points.size(); ++i)
        angles[i] = std::atan2(points[i].second - cy, points[i].first - cx);
    std::vector<int64_t> order;
    xss_argsort_f64(angles.data(), angles.size(), order);
    std::vector<XY> out(points.size());
    for (size_t i = 0; i < points.size(); ++i) out[i] = points[order[i]];
    return out;
}

Mat3 parallelogram_matrix(const std::vector<XY>& points) {
    std::vector<XY> p = cyclic_quad(points);
    XY origin = p[0];
    XY u{p[1].first - p[0].first, p[1].second - p[0].second};
    XY v{p[3].first - p[0].first, p[3].second - p[0].second};
    return affine_matrix(u.first, u.second, v.first, v.second, origin.first, origin.second);
}

Mat3 expand_unit_square_matrix(const Mat3& matrix) {
    double u0 = matrix(0, 0), u1 = matrix(1, 0);
    double v0 = matrix(0, 1), v1 = matrix(1, 1);
    double lu = std::max(std::hypot(u0, u1), 1e-9);
    double lv = std::max(std::hypot(v0, v1), 1e-9);
    Mat3 local = compose({translation(0.5, 0.5), scaling((lu + 1.0) / lu, (lv + 1.0) / lv), translation(-0.5, -0.5)});
    return matrix * local;
}

namespace {

std::vector<XY> transform3(const Mat3& m, const std::vector<XY>& src) {
    // python: hom = column_stack((points, ones)); (matrix @ hom.T).T[:, :2]
    // - a dgemm matmul, replicated bit-exactly when the dll is available.
    size_t n = src.size();
    std::vector<XY> out(n);
    std::vector<double> bc(3 * n);
    for (size_t j = 0; j < n; ++j) {
        bc[0 * n + j] = src[j].first;
        bc[1 * n + j] = src[j].second;
        bc[2 * n + j] = 1.0;
    }
    std::vector<double> c(3 * n);
    if (n > 0 && lapackbind::matmul(&m.v[0][0], bc.data(), c.data(), 3, 3, (int64_t)n)) {
        for (size_t j = 0; j < n; ++j) out[j] = {c[0 * n + j], c[1 * n + j]};
        return out;
    }
    for (size_t j = 0; j < n; ++j) {
        double x = m(0, 0) * src[j].first + m(0, 1) * src[j].second + m(0, 2);
        double y = m(1, 0) * src[j].first + m(1, 1) * src[j].second + m(1, 2);
        out[j] = {x, y};
    }
    return out;
}

}  // namespace

Mat3 expand_triangle_matrix(const Mat3& matrix) {
    std::vector<XY> src = {{0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
    std::vector<XY> pts = transform3(matrix, src);
    double a = hypot2(pts[1], pts[2]);
    double b = hypot2(pts[0], pts[2]);
    double c = hypot2(pts[0], pts[1]);
    double cross = (pts[1].first - pts[0].first) * (pts[2].second - pts[0].second) -
                   (pts[1].second - pts[0].second) * (pts[2].first - pts[0].first);
    double area = std::abs(cross) / 2.0;
    double perimeter = a + b + c;
    if (area <= 0 || perimeter <= 0) return matrix;
    double inradius = area / (perimeter / 2.0);
    double scale = (inradius + 0.5) / std::max(inradius, 1e-9);
    double cx = (pts[0].first + pts[1].first + pts[2].first) / 3.0;
    double cy = (pts[0].second + pts[1].second + pts[2].second) / 3.0;
    return compose({translation(cx, cy), scaling(scale, scale), translation(-cx, -cy), matrix});
}

Mat3 center_scaled_matrix(const Mat3& matrix, double scale, XY center) {
    return compose({translation(center.first, center.second), scaling(scale, scale),
                    translation(-center.first, -center.second), matrix});
}

Mat3 ellipse_matrix(XY center, XY size, double angle) {
    double width = std::max(size.first, 1e-6);
    double height = std::max(size.second, 1e-6);
    return compose({translation(center.first, center.second), rotation_degrees(angle), scaling(width, height),
                    translation(-0.5, -0.5)});
}

Mat3 quarter_matrix(XY center, XY first_radius, XY second_radius) {
    double col0x = -first_radius.first, col0y = -first_radius.second;
    double col1x = -second_radius.first, col1y = -second_radius.second;
    double ox = center.first - (col0x + col1x);
    double oy = center.second - (col0y + col1y);
    return affine_matrix(col0x, col0y, col1x, col1y, ox, oy);
}

Mat3 ring_quarter_matrix(XY center, double radius, double rotation) {
    return compose({translation(center.first, center.second), rotation_degrees(rotation), scaling(radius, radius),
                    translation(-1.0, -1.0)});
}

namespace {

std::optional<Rect5> maximal_rectangle_histogram(const MaskU8& binary) {
    int w = binary.cols;
    std::vector<int64_t> heights(w, 0);
    int64_t best_area = 0;
    std::optional<Rect5> best;
    for (int y = 0; y < binary.rows; ++y) {
        for (int x = 0; x < w; ++x) heights[x] = binary(y, x) ? heights[x] + 1 : 0;
        std::vector<int> stack;
        for (int x = 0; x <= w; ++x) {
            int64_t height = x < w ? heights[x] : 0;
            while (!stack.empty() && heights[stack.back()] > height) {
                int top = stack.back();
                stack.pop_back();
                int64_t h = heights[top];
                int left = stack.empty() ? 0 : stack.back() + 1;
                int64_t area = h * (x - left);
                if (area > best_area) {
                    best_area = area;
                    best = Rect5{area, left, y - (int)h + 1, x, y + 1};
                }
            }
            stack.push_back(x);
        }
    }
    return best;
}

}  // namespace

std::vector<Rect5> largest_rectangles(const MaskU8& binary, int count) {
    MaskU8 work = binary;
    std::vector<Rect5> results;
    for (int i = 0; i < count; ++i) {
        auto rect = maximal_rectangle_histogram(work);
        if (!rect || rect->area <= 0) break;
        results.push_back(*rect);
        for (int y = rect->y0; y < rect->y1; ++y)
            for (int x = rect->x0; x < rect->x1; ++x) work(y, x) = 0;
    }
    return results;
}

namespace {

// line is (vx, vy, x0, y0)
bool line_intersection(const LineFit& line1, const LineFit& line2, XY& out) {
    double x0, x1;
    // solve [v1, -v2] t = p2 - p1 for first parameter
    double det = line1.vx * (-line2.vy) - (-line2.vx) * line1.vy;
    if (std::abs(det) < 1e-8) return false;
    double b0 = line2.x0 - line1.x0;
    double b1 = line2.y0 - line1.y0;
    if (!solve2(line1.vx, -line2.vx, line1.vy, -line2.vy, b0, b1, x0, x1)) return false;
    out = {line1.x0 + x0 * line1.vx, line1.y0 + x0 * line1.vy};
    return true;
}

struct CircleFit {
    XY center;
    double radius;
    double residual;
};

std::optional<CircleFit> fit_circle(const std::vector<XY>& points) {
    std::vector<std::array<double, 3>> a;
    std::vector<double> b;
    for (auto& p : points) {
        a.push_back({p.first, p.second, 1.0});
        b.push_back(-(p.first * p.first + p.second * p.second));
    }
    double x[3];
    if (!lstsq3(a, b, x)) return std::nullopt;
    double d = x[0], e = x[1], f = x[2];
    CircleFit fit;
    fit.center = {-d / 2.0, -e / 2.0};
    double radius_sq = (d * d + e * e) / 4.0 - f;
    if (radius_sq <= 0) return std::nullopt;
    fit.radius = std::sqrt(radius_sq);
    double ss = 0;
    for (auto& p : points) {
        double dist = hypot2(p, fit.center);
        double diff = dist - fit.radius;
        ss += diff * diff;
    }
    fit.residual = std::sqrt(ss / points.size());
    return fit;
}

double angular_span(XY center, const std::vector<XY>& points) {
    std::vector<double> angles;
    for (auto& p : points) angles.push_back(std::atan2(p.second - center.second, p.first - center.first));
    double sum = 0;
    for (size_t i = 1; i < angles.size(); ++i) {
        double delta = angles[i] - angles[i - 1];
        delta = std::fmod(delta + M_PI, 2 * M_PI);
        if (delta < 0) delta += 2 * M_PI;
        delta -= M_PI;
        sum += delta;
    }
    // np.degrees(x) = x * (180/pi) - single multiplication, not (x*180)/pi
    return std::abs(sum * (180.0 / M_PI));
}

}  // namespace

std::vector<XY> refine_quad_corners(const Contour& contour, const std::vector<XY>& approx_points) {
    std::vector<XY> raw = contour_xy(contour);
    std::vector<int> indices;
    for (auto& point : approx_points) {
        int found = -1;
        for (size_t i = 0; i < raw.size(); ++i)
            if (raw[i].first == point.first && raw[i].second == point.second) {
                found = (int)i;
                break;
            }
        if (found < 0) return approx_points;
        indices.push_back(found);
    }
    int count = (int)indices.size();
    if (count != 4) return approx_points;
    std::vector<LineFit> lines;
    for (int i = 0; i < count; ++i) {
        int start = indices[i];
        int end = indices[(i + 1) % count];
        std::vector<XY> segment;
        if (start <= end) {
            for (int k = start; k <= end; ++k) segment.push_back(raw[k]);
        } else {
            for (size_t k = start; k < raw.size(); ++k) segment.push_back(raw[k]);
            for (int k = 0; k <= end; ++k) segment.push_back(raw[k]);
        }
        if (segment.size() < 2) return approx_points;
        lines.push_back(fit_line_l2(contour_of(segment)));
    }
    std::vector<XY> corners;
    for (int i = 0; i < count; ++i) {
        XY corner;
        if (!line_intersection(lines[(i - 1 + count) % count], lines[i], corner)) return approx_points;
        corners.push_back(corner);
    }
    return corners;
}

std::unique_ptr<Candidate> CandidateGenerator::evaluate(const std::string& primitive, const Mat3& matrix,
                                                        const MaskU8& target, const std::string& source) {
    bool finite = true;
    for (int r = 0; r < 3 && finite; ++r)
        for (int c = 0; c < 3 && finite; ++c)
            if (!std::isfinite(matrix(r, c))) finite = false;
    if (!finite) return nullptr;
    MaskU8 mask;
    try {
        mask = rasterize_primitive(primitive, matrix, target.rows, target.cols);
    } catch (...) {
        return nullptr;
    }
    int64_t target_sum = 0, area = 0;
    for (int y = 0; y < target.rows; ++y)
        for (int x = 0; x < target.cols; ++x) {
            target_sum += target(y, x) ? 1 : 0;
            area += mask(y, x) ? 1 : 0;
        }
    if (area < std::max<int64_t>(4, (int64_t)(target_sum * 0.00003))) return nullptr;
    if (target_distance.rows != target.rows || target_distance.cols != target.cols) {
        MaskU8 inv(target.rows, target.cols);
        for (int y = 0; y < target.rows; ++y)
            for (int x = 0; x < target.cols; ++x) inv(y, x) = target(y, x) ? 0 : 1;
        target_distance = distance_transform_l2(inv, 3);
    }
    int64_t raw_outside = 0, severe = 0;
    for (int y = 0; y < target.rows; ++y)
        for (int x = 0; x < target.cols; ++x)
            if (mask(y, x) && !target(y, x)) {
                ++raw_outside;
                if (target_distance(y, x) > 1.25) ++severe;
            }
    double outside_fraction = (double)severe / area;
    if (outside_fraction > settings.protrusion_tolerance) return nullptr;
    auto candidate = std::make_unique<Candidate>();
    candidate->primitive = primitive;
    candidate->matrix = matrix;
    candidate->source = source;
    candidate->area = area;
    candidate->outside_fraction = (double)raw_outside / area;
    candidate->mask = mask;
    candidate->has_mask = true;
    return candidate;
}

void CandidateGenerator::add(std::vector<Candidate>& out, const std::string& primitive, const Mat3& matrix,
                             const MaskU8& target, const std::string& source) {
    auto candidate = evaluate(primitive, matrix, target, source);
    if (candidate) out.push_back(std::move(*candidate));
}

std::vector<Candidate> CandidateGenerator::generate(const MaskU8& target_in, const MaskU8* residual) {
    MaskU8 target = target_in;
    int64_t tsum = 0;
    for (int y = 0; y < target.rows; ++y)
        for (int x = 0; x < target.cols; ++x) tsum += target(y, x) ? 1 : 0;
    if (tsum == 0) return {};
    MaskU8 working(target.rows, target.cols);
    for (int y = 0; y < target.rows; ++y)
        for (int x = 0; x < target.cols; ++x)
            working(y, x) = residual ? (uint8_t)(((*residual)(y, x) && target(y, x)) ? 1 : 0) : target(y, x);
    {
        MaskU8 inv(target.rows, target.cols);
        for (int y = 0; y < target.rows; ++y)
            for (int x = 0; x < target.cols; ++x) inv(y, x) = target(y, x) ? 0 : 1;
        target_distance = distance_transform_l2(inv, 3);
    }
    std::vector<Candidate> candidates;
    auto extend = [&](std::vector<Candidate> more) {
        for (auto& c : more) candidates.push_back(std::move(c));
    };
    extend(contour_candidates(working, target));
    extend(oriented_rectangle_candidates(working, target));
    extend(distance_circle_candidates(working, target));
    extend(rounded_rectangle_corner_candidates(working, target));
    extend(quarter_arc_candidates(working, target));
    extend(triangle_candidates(working, target));
    return deduplicate(std::move(candidates));
}

std::vector<Candidate> CandidateGenerator::contour_candidates(const MaskU8& working, const MaskU8& target) {
    std::vector<Candidate> out;
    auto cc = connected_components(working);
    for (int label = 1; label < cc.first; ++label) {
        MaskU8 component(working.rows, working.cols);
        for (int y = 0; y < working.rows; ++y)
            for (int x = 0; x < working.cols; ++x) component(y, x) = cc.second(y, x) == label ? 1 : 0;
        auto result = find_contours(component, Retrieval::External, Approx::None);
        if (result.contours.empty()) continue;
        size_t best_index = 0;
        double best_area = -1;
        for (size_t i = 0; i < result.contours.size(); ++i) {
            double a = contour_area(result.contours[i]);
            if (a > best_area) {
                best_area = a;
                best_index = i;
            }
        }
        const Contour& contour = result.contours[best_index];
        double area = contour_area(contour);
        if (area < 4) continue;

        RotatedRect rect = min_area_rect(contour);
        RotatedRect expanded = rect;
        expanded.width += 1.0;
        expanded.height += 1.0;
        std::vector<XY> box = box_points(expanded);
        Mat3 matrix = parallelogram_matrix(box);
        XY center{rect.cx, rect.cy};
        for (double scale : {1.0, 0.985, 0.955})
            add(out, "square", center_scaled_matrix(matrix, scale, center), target, "minimum-area-rectangle");

        double perimeter = arc_length(contour, true);
        for (double epsilon_factor : {0.002, 0.006, 0.015, 0.03}) {
            Contour approx = approx_poly_dp(contour, epsilon_factor * perimeter, true);
            std::vector<XY> points = contour_xy(approx);
            if (points.size() == 3) {
                add(out, "slope", expand_triangle_matrix(triangle_matrix(points)), target, "triangular-contour");
            } else if (points.size() == 4) {
                std::vector<XY> p = cyclic_quad(points);
                double parallelism =
                    std::hypot((p[0].first + p[2].first) - (p[1].first + p[3].first),
                               (p[0].second + p[2].second) - (p[1].second + p[3].second));
                double tolerance = std::max(2.0, 0.035 * perimeter);
                if (parallelism <= tolerance) {
                    std::vector<XY> refined = cyclic_quad(refine_quad_corners(contour, points));
                    add(out, "square", expand_unit_square_matrix(parallelogram_matrix(refined)), target,
                        "parallelogram-contour");
                }
            }
        }

        if (contour.size() >= 5) {
            try {
                EllipseFit ellipse = fit_ellipse(contour);
                if (const char* ep = std::getenv("GR_CPPELL")) {
                    FILE* f = std::fopen(ep, "a");
                    std::fprintf(f, "ell n=%zu c=(%.17g, %.17g) major=%.17g minor=%.17g angle=%.17g\n",
                                 contour.size(), ellipse.cx, ellipse.cy, ellipse.major, ellipse.minor, ellipse.angle_deg);
                    for (size_t pi = 0; pi < contour.size(); ++pi)
                        std::fprintf(f, "  %d,%d\n", contour.xs[pi], contour.ys[pi]);
                    std::fclose(f);
                }
                if (std::min(ellipse.major, ellipse.minor) > 2) {
                    double circularity = 4 * M_PI * area / std::max(perimeter * perimeter, 1e-9);
                    if (circularity > 0.45) {
                        // python iterates {angle, angle+90, -angle} - a hash
                        // set, not sorted order. PySetF64 replicates CPython.
                        gr::PySetF64 angle_set;
                        angle_set.add(ellipse.angle_deg);
                        angle_set.add(ellipse.angle_deg + 90.0);
                        angle_set.add(-ellipse.angle_deg);
                        for (double adjusted_angle : angle_set.iteration_order())
                            for (double scale : {1.0, 0.98, 0.94}) {
                                Mat3 em = ellipse_matrix({ellipse.cx, ellipse.cy},
                                                         {(ellipse.major + 1.0) * scale, (ellipse.minor + 1.0) * scale},
                                                         adjusted_angle);
                                add(out, "full-circle", em, target, "ellipse-contour");
                            }
                    }
                }
            } catch (...) {
            }
        }
    }
    std::vector<Candidate> rings = ring_candidates(working, target);
    for (auto& c : rings) out.push_back(std::move(c));
    return out;
}

std::vector<Candidate> CandidateGenerator::ring_candidates(const MaskU8& working, const MaskU8& target) {
    std::vector<Candidate> out;
    auto result = find_contours(working, Retrieval::CComp, Approx::None);
    if (result.hierarchy.empty()) return out;
    for (size_t index = 0; index < result.hierarchy.size(); ++index) {
        int parent = result.hierarchy[index].parent;
        if (parent < 0) continue;
        const Contour& outer = result.contours[parent];
        const Contour& inner = result.contours[index];
        if (outer.size() < 5 || inner.size() < 5) continue;
        EllipseFit oe, ie;
        try {
            oe = fit_ellipse(outer);
            ie = fit_ellipse(inner);
        } catch (...) {
            continue;
        }
        double outer_radius = (oe.major + oe.minor) / 4.0;
        double inner_radius = (ie.major + ie.minor) / 4.0;
        if (outer_radius <= 2 || inner_radius <= 0) continue;
        double center_error = std::hypot(oe.cx - ie.cx, oe.cy - ie.cy) / outer_radius;
        if (center_error > 0.12) continue;
        std::set<double> radii;
        for (double s : {1.0, 0.97, 0.9, 0.81, 0.72}) radii.insert(outer_radius * s);
        radii.insert(inner_radius / 0.9);
        std::vector<double> sorted_radii(radii.rbegin(), radii.rend());
        for (double radius : sorted_radii) {
            if (radius < 2 || radius > outer_radius * 1.03) continue;
            for (double rotation : {0.0, 90.0, 180.0, 270.0})
                add(out, "quarter-circle-outline", ring_quarter_matrix({oe.cx, oe.cy}, radius, rotation), target,
                    "concentric-ring");
        }
    }
    return out;
}

std::vector<Candidate> CandidateGenerator::oriented_rectangle_candidates(const MaskU8& working,
                                                                         const MaskU8& target) {
    std::vector<Candidate> out;
    std::set<double> angle_set;
    for (int i = 0; i < settings.angle_steps; ++i) {
        double a = 180.0 * i / settings.angle_steps;
        angle_set.insert(std::round(a * 1e5) / 1e5);
    }
    auto contours_result = find_contours(working, Retrieval::External, Approx::Simple);
    for (const auto& contour : contours_result.contours) {
        if (contour.size() >= 5) {
            double a = min_area_rect(contour).angle;
            a = std::fmod(a, 180.0);
            if (a < 0) a += 180.0;
            angle_set.insert(std::round(a * 1e5) / 1e5);
        }
    }
    int h = working.rows, w = working.cols;
    for (double angle : angle_set) {
        int size = (int)std::ceil(std::hypot(w, h)) + 4;
        double old_cx = (w - 1) / 2.0, old_cy = (h - 1) / 2.0;
        double new_c = (size - 1) / 2.0;
        Mat3 forward =
            compose({translation(new_c, new_c), rotation_degrees(angle), translation(-old_cx, -old_cy)});
        Mat3 inverse = forward.inverse();
        double m[2][3];
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 3; ++c) m[r][c] = forward(r, c);
        MaskU8 rotated = warp_affine_nearest(working, m, size, size);
        int rectangle_count = settings.preset != "fast" ? 4 : 2;
        auto rects = largest_rectangles(rotated, rectangle_count);
        if (std::getenv("GR_DEBUG_CAND")) {
            int64_t rsum = 0;
            for (int yy = 0; yy < rotated.rows; ++yy)
                for (int xx = 0; xx < rotated.cols; ++xx) rsum += rotated(yy, xx) ? 1 : 0;
            std::fprintf(stderr, "angle %g size %d rotsum %lld nrects %zu\n", angle, size, (long long)rsum,
                         rects.size());
            for (auto& rr : rects)
                std::fprintf(stderr, "  rect area %lld x0 %d y0 %d x1 %d y1 %d\n", (long long)rr.area, rr.x0, rr.y0,
                             rr.x1, rr.y1);
        }
        for (const Rect5& rect : rects) {
            std::vector<XY> corners_rot = {{rect.x0 - 0.5, rect.y0 - 0.5},
                                           {rect.x1 - 0.5, rect.y0 - 0.5},
                                           {rect.x1 - 0.5, rect.y1 - 0.5},
                                           {rect.x0 - 0.5, rect.y1 - 0.5}};
            std::vector<XY> corners = transform3(inverse, corners_rot);
            Mat3 matrix = parallelogram_matrix(corners);
            double cx = 0, cy = 0;
            for (auto& p : corners) {
                cx += p.first;
                cy += p.second;
            }
            cx /= 4;
            cy /= 4;
            for (double scale : {1.0, 0.985, 0.955, 0.9}) {
                char source[64];
                std::snprintf(source, sizeof(source), "oriented-rectangle-%g", angle);
                add(out, "square", center_scaled_matrix(matrix, scale, {cx, cy}), target, source);
            }
        }
    }
    return out;
}

std::vector<Candidate> CandidateGenerator::distance_circle_candidates(const MaskU8& working, const MaskU8& target) {
    std::vector<Candidate> out;
    ImageD dist = distance_transform_l2(working, 5);
    double dmax = 0;
    for (int y = 0; y < dist.rows; ++y)
        for (int x = 0; x < dist.cols; ++x) dmax = std::max(dmax, dist(y, x));
    if (dmax < 2) return out;
    ImageD dilated = dilate5x5f(dist);
    std::vector<std::pair<int, int>> peaks;
    for (int y = 0; y < dist.rows; ++y)
        for (int x = 0; x < dist.cols; ++x)
            if (dist(y, x) == dilated(y, x) && dist(y, x) > 2.0) peaks.push_back({y, x});
    if (peaks.empty()) {
        int by = 0, bx = 0;
        double best = -1;
        for (int y = 0; y < dist.rows; ++y)
            for (int x = 0; x < dist.cols; ++x)
                if (dist(y, x) > best) {
                    best = dist(y, x);
                    by = y;
                    bx = x;
                }
        peaks.push_back({by, bx});
    }
    // python: order = np.argsort(values)[::-1] - numpy's x86-simd-sort argsort
    // tie ordering is significant (top-limit cutoff), replicated exactly.
    std::vector<float> values(peaks.size());
    for (size_t i = 0; i < peaks.size(); ++i) values[i] = (float)dist(peaks[i].first, peaks[i].second);
    std::vector<int64_t> order;
    xss_argsort_f32(values.data(), values.size(), order);
    std::reverse(order.begin(), order.end());
    int limit = settings.preset == "high" ? 70 : 40;
    for (int i = 0; i < (int)order.size() && i < limit; ++i) {
        int y = peaks[order[i]].first, x = peaks[order[i]].second;
        double radius = dist(y, x);
        for (double scale : {0.98, 0.86, 0.68, 0.48}) {
            double r = radius * scale;
            if (r < 1.5) continue;
            add(out, "full-circle", ellipse_matrix({(double)x, (double)y}, {2 * r, 2 * r}, 0.0), target,
                "inscribed-circle");
        }
    }
    return out;
}

std::vector<Candidate> CandidateGenerator::quarter_arc_candidates(const MaskU8& working, const MaskU8& target) {
    std::vector<Candidate> out;
    auto result = find_contours(working, Retrieval::External, Approx::None);
    struct Best {
        double score;
        Mat3 matrix;
    };
    // python dict semantics: insertion-ordered emission, update-in-place
    std::map<std::tuple<int, int, int, int>, size_t> best_index;
    std::vector<std::tuple<int, int, int, int>> best_order;
    std::vector<Best> best_values;
    for (const auto& contour : result.contours) {
        std::vector<XY> points = contour_xy(contour);
        if (points.size() > 360) {
            std::vector<XY> sampled;
            for (int i = 0; i < 360; ++i) {
                // np.linspace(0, n-1, 360).astype(int) truncates
                int index = (int)((double)i * (points.size() - 1) / 359.0);
                sampled.push_back(points[index]);
            }
            points = sampled;
        }
        int n = (int)points.size();
        if (n < 12) continue;
        int max_window = std::min(64, std::max(12, n / 2));
        std::set<int> window_set;
        for (int i = 0; i < 7; ++i) {
            double v = 10.0 + (max_window - 10.0) * i / 6.0;
            window_set.insert(std::max(8, (int)v));
        }
        for (int window : window_set) {
            if (window > n) continue;
            int step = std::max(2, window / 4);
            for (int start = 0; start + window <= n; start += step) {
                std::vector<XY> segment(points.begin() + start, points.begin() + start + window);
                auto fit = fit_circle(segment);
                if (!fit) continue;
                if (fit->radius < 2 || fit->residual > std::max(0.8, fit->radius * 0.035)) continue;
                double span = angular_span(fit->center, segment);
                if (span < 68.0 || span > 112.0) continue;
                XY first{segment.front().first - fit->center.first, segment.front().second - fit->center.second};
                XY second{segment.back().first - fit->center.first, segment.back().second - fit->center.second};
                if (std::hypot(first.first, first.second) < 1e-6 || std::hypot(second.first, second.second) < 1e-6)
                    continue;
                XY mid{segment[segment.size() / 2].first - fit->center.first,
                       segment[segment.size() / 2].second - fit->center.second};
                double middle_angle = std::atan2(mid.second, mid.first) * (180.0 / M_PI);
                double rotation = middle_angle - (-135.0);
                Mat3 matrix = ring_quarter_matrix(fit->center, fit->radius, rotation);
                // python round() is round-half-even: std::rint, not llround
                auto rounded = std::make_tuple((int)std::rint(fit->center.first), (int)std::rint(fit->center.second),
                                               (int)std::rint(fit->radius), (int)std::rint(rotation / 20));
                double score = fit->residual + std::abs(span - 90.0) * 0.025;
                auto it = best_index.find(rounded);
                if (it == best_index.end()) {
                    best_index[rounded] = best_order.size();
                    best_order.push_back(rounded);
                    best_values.push_back({score, matrix});
                } else if (score < best_values[it->second].score) {
                    best_values[it->second] = {score, matrix};
                }
            }
        }
    }
    for (auto& key : best_order) {
        const Best& b = best_values[best_index[key]];
        add(out, "quarter-circle", b.matrix, target, "quarter-arc");
        add(out, "quarter-circle-outline", b.matrix, target, "quarter-arc-outline");
    }
    return out;
}

std::vector<Candidate> CandidateGenerator::rounded_rectangle_corner_candidates(const MaskU8& working,
                                                                               const MaskU8& target) {
    std::vector<Candidate> out;
    auto cc = connected_components(working);
    for (int label = 1; label < cc.first; ++label) {
        int xmin = working.cols, xmax = -1, ymin = working.rows, ymax = -1;
        int64_t count = 0;
        for (int y = 0; y < working.rows; ++y)
            for (int x = 0; x < working.cols; ++x)
                if (cc.second(y, x) == label) {
                    ++count;
                    xmin = std::min(xmin, x);
                    xmax = std::max(xmax, x);
                    ymin = std::min(ymin, y);
                    ymax = std::max(ymax, y);
                }
        if (count < 100) continue;
        int width = xmax - xmin + 1;
        int height = ymax - ymin + 1;
        if (width < 12 || height < 12) continue;

        auto x_span = [&](int y, int& a, int& b) -> bool {
            a = working.cols;
            b = -1;
            for (int x = 0; x < working.cols; ++x)
                if (cc.second(y, x) == label) {
                    a = std::min(a, x);
                    b = std::max(b, x);
                }
            return b >= 0;
        };
        auto y_span = [&](int x, int& a, int& b) -> bool {
            a = working.rows;
            b = -1;
            for (int y = 0; y < working.rows; ++y)
                if (cc.second(y, x) == label) {
                    a = std::min(a, y);
                    b = std::max(b, y);
                }
            return b >= 0;
        };
        std::vector<double> estimates;
        auto push = [&](int a, int b, bool horizontal) {
            if (horizontal) {
                estimates.push_back(a - xmin);
                estimates.push_back(xmax - b);
            } else {
                estimates.push_back(a - ymin);
                estimates.push_back(ymax - b);
            }
        };
        for (int y = ymin; y < std::min(ymin + 4, ymax + 1); ++y) {
            int a, b;
            if (x_span(y, a, b)) push(a, b, true);
        }
        for (int y = std::max(ymin, ymax - 3); y <= ymax; ++y) {
            int a, b;
            if (x_span(y, a, b)) push(a, b, true);
        }
        for (int x = xmin; x < std::min(xmin + 4, xmax + 1); ++x) {
            int a, b;
            if (y_span(x, a, b)) push(a, b, false);
        }
        for (int x = std::max(xmin, xmax - 3); x <= xmax; ++x) {
            int a, b;
            if (y_span(x, a, b)) push(a, b, false);
        }
        std::vector<double> filtered;
        for (double v : estimates)
            if (3 < v && v < std::min(width, height) * 0.49) filtered.push_back(v);
        if (filtered.empty()) continue;
        std::vector<double> sorted_est = filtered;
        std::sort(sorted_est.begin(), sorted_est.end());
        double radius;
        size_t ne = sorted_est.size();
        if (ne % 2)
            radius = sorted_est[ne / 2];
        else
            radius = (sorted_est[ne / 2 - 1] + sorted_est[ne / 2]) / 2.0;
        double mean = 0;
        for (double v : filtered) mean += v;
        mean /= filtered.size();
        double var = 0;
        for (double v : filtered) var += (v - mean) * (v - mean);
        double std_dev = std::sqrt(var / filtered.size());
        if (std_dev > std::max(2.0, radius * 0.18)) continue;
        double left = xmin - 0.5, right = xmax + 0.5, top = ymin - 0.5, bottom = ymax + 0.5;
        std::vector<std::pair<XY, double>> corners = {{{left + radius, top + radius}, 0.0},
                                                      {{right - radius, top + radius}, 90.0},
                                                      {{right - radius, bottom - radius}, 180.0},
                                                      {{left + radius, bottom - radius}, 270.0}};
        for (auto& corner : corners)
            add(out, "quarter-circle", ring_quarter_matrix(corner.first, radius, corner.second), target,
                "rounded-corner");
    }
    return out;
}

std::vector<Candidate> CandidateGenerator::triangle_candidates(const MaskU8& working, const MaskU8& target) {
    std::vector<Candidate> out;
    auto result = find_contours(working, Retrieval::External, Approx::Simple);
    for (const auto& contour : result.contours) {
        double perimeter = arc_length(contour, true);
        Contour approx_c = approx_poly_dp(contour, 0.012 * perimeter, true);
        std::vector<XY> approx = contour_xy(approx_c);
        if (approx.size() < 3) continue;
        if (approx.size() > 18) {
            int step = (int)std::ceil((double)approx.size() / 18.0);
            std::vector<XY> thinned;
            for (size_t i = 0; i < approx.size(); i += step) thinned.push_back(approx[i]);
            approx = thinned;
        }
        int n = (int)approx.size();
        std::vector<std::pair<double, std::vector<XY>>> scored;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                for (int k = j + 1; k < n; ++k) {
                    std::vector<XY> pts = {approx[i], approx[j], approx[k]};
                    double cross = (pts[1].first - pts[0].first) * (pts[2].second - pts[0].second) -
                                   (pts[1].second - pts[0].second) * (pts[2].first - pts[0].first);
                    double area = std::abs(cross) / 2.0;
                    if (area > 5) scored.push_back({area, pts});
                }
        std::stable_sort(scored.begin(), scored.end(),
                         [](const std::pair<double, std::vector<XY>>& a, const std::pair<double, std::vector<XY>>& b) {
                             return a.first > b.first;
                         });
        int limit = settings.preset == "high" ? 90 : 45;
        if (std::getenv("GR_DEBUG_CAND"))
            std::fprintf(stderr, "triangle: contour len %zu approx %zu scored %zu\n", contour.size(), approx.size(),
                         scored.size());
        for (int i = 0; i < (int)scored.size() && i < limit; ++i) {
            size_t before = out.size();
            add(out, "slope", triangle_matrix(scored[i].second), target, "diagonal-boundary-triangle");
            if (std::getenv("GR_DEBUG_CAND") && i < 3) {
                const auto& p = scored[i].second;
                std::fprintf(stderr, "  slope%d area %.17g pts (%g,%g)(%g,%g)(%g,%g) %s\n", i, scored[i].first,
                             p[0].first, p[0].second, p[1].first, p[1].second, p[2].first, p[2].second,
                             out.size() > before ? "ok" : "REJECTED");
            }
        }
    }
    return out;
}

std::vector<Candidate> CandidateGenerator::deduplicate(std::vector<Candidate> candidates) {
    static const std::map<std::string, int> priority = {
        {"vector-rectangle", -10},
        {"vector-circle", -10},
        {"vector-ellipse", -10},
        {"vector-rounded-core-vertical", -9},
        {"vector-rounded-core-horizontal", -9},
        {"vector-rounded-corner", -8},
        {"vector-triangle", -10},
        {"vector-parallelogram", -10},
        {"vector-path-triangle", -10},
        {"vector-path-parallelogram", -10},
        {"triangular-contour", 0},
        {"parallelogram-contour", 1},
        {"ellipse-contour", 2},
        {"concentric-ring", 3},
        {"rounded-corner", 4},
        {"quarter-arc", 5},
    };
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        auto pa = priority.count(a.source) ? priority.at(a.source) : 10;
        auto pb = priority.count(b.source) ? priority.at(b.source) : 10;
        if (pa != pb) return pa < pb;
        if (a.area != b.area) return a.area > b.area;
        return a.outside_fraction < b.outside_fraction;
    });
    std::set<std::string> seen;
    std::vector<Candidate> result;
    for (auto& candidate : candidates) {
        std::string key = candidate.primitive + "|" + matrix_key(candidate.matrix, 2);
        if (seen.count(key)) continue;
        seen.insert(key);
        result.push_back(std::move(candidate));
    }
    return result;
}

}  // namespace gr
