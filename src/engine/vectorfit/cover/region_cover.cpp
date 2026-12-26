// Port of region_fit.py's polish/slide_rims/region_cover orchestration.

#include "vectorfit/fit/region_fit.hpp"
#include "vectorfit/cover/exact_cover.hpp"
#include "vectorfit/cover/region_detail.hpp"

#include "core/kdtree.hpp"
#include "exact/xss_argsort.hpp"
#include "core/ndarray.hpp"
#include "core/parallel.hpp"
#include "core/profile.hpp"
#include "raster/rasterops.hpp"
#include "core/simd_contains.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <set>
#include <array>

namespace gr::vf {

namespace {

constexpr double PI = 3.14159265358979323846;

// GR_VF_STAGES probe: bitwise hex dumps at region_cover stage boundaries,
// aligned with probe_stages.py on the python side.
static bool probe_stages_enabled() {
    static bool enabled = std::getenv("GR_VF_STAGES") != nullptr;
    return enabled;
}
static std::string probe_hexbits(double v) {
    unsigned char b[8];
    memcpy(b, &v, 8);
    char buf[24];
    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    return std::string(buf);
}
static void probe_dump_pieces(const char* label, const std::vector<Piece>& items) {
    if (!probe_stages_enabled()) return;
    fprintf(stderr, "%s n=%zu\n", label, items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& p = items[i];
        fprintf(stderr, "%s_%zu|%s|%s|%s|%s|%s|%s|%s\n", label, i, p.name.c_str(),
                probe_hexbits(p.origin.real()).c_str(), probe_hexbits(p.origin.imag()).c_str(),
                probe_hexbits(p.x.real()).c_str(), probe_hexbits(p.x.imag()).c_str(),
                probe_hexbits(p.y.real()).c_str(), probe_hexbits(p.y.imag()).c_str());
    }
}

// Grid environment for polish(): the scanline mask + weights lattice.
struct PolishGrid {
    std::vector<double> xs, ys;
    Array2D<char> mask;      // (nx, ny) - x-major like python
    Array2D<int> weights;    // (nx, ny)
    Array2D<int> coverage;   // (nx, ny)
    double step;
    double tolerance;
    bool evenodd;

    // window: slice bounds + sample points inside the piece's bbox
    struct Window {
        size_t i0, i1, j0, j1;
        std::vector<Cplx> points;          // indexed [ii*(nj)+jj] row-major over i then j
        size_t ni = 0, nj = 0;
    };

    static size_t searchsorted(const std::vector<double>& arr, double v) {
        return (size_t)(std::lower_bound(arr.begin(), arr.end(), v) - arr.begin());
    }

    Window window(const Piece& piece, double margin = 0, bool fill_points = true) const {
        Cplx o = piece.origin, x = piece.x, y = piece.y;
        Cplx center = o + (x + y) / 2.0;
        double rx = (std::abs(x.real()) + std::abs(y.real())) / 2.0 + margin + 1e-7;
        double ry = (std::abs(x.imag()) + std::abs(y.imag())) / 2.0 + margin + 1e-7;
        Window w;
        w.i0 = searchsorted(xs, center.real() - rx);
        w.i1 = searchsorted(xs, center.real() + rx);
        w.j0 = searchsorted(ys, center.imag() - ry);
        w.j1 = searchsorted(ys, center.imag() + ry);
        w.ni = w.i1 > w.i0 ? w.i1 - w.i0 : 0;
        w.nj = w.j1 > w.j0 ? w.j1 - w.j0 : 0;
        if (fill_points) {
            for (size_t ii = w.i0; ii < w.i1 && ii < xs.size(); ++ii)
                for (size_t jj = w.j0; jj < w.j1 && jj < ys.size(); ++jj)
                    w.points.emplace_back(xs[ii], ys[jj]);
        }
        return w;
    }
};

inline size_t windex(const PolishGrid::Window& w, size_t ii_rel, size_t jj_rel) {
    return ii_rel * w.nj + jj_rel;
}

// Piece type discriminator for branch-free inner loops. Values match the
// scoring kernel kinds in simd_contains.hpp.
inline int piece_kind(const Piece& piece) {
    if (piece.name == "square") return 0;
    if (piece.name == "slope") return 1;
    if (piece.name == "full-circle") return 2;
    if (piece.name == "quarter-circle-outline") return 3;
    return 4;
}

// Branch-free single-point containment test given precomputed parameters.
// FP operations identical to the naive per-piece-type scalar version.
inline bool test_point_typed(int kind, double zr, double zi, double xr, double xi, double yr, double yi, double det) {
    double u = (zr * yi - zi * yr) / det;
    double v = (xr * zi - xi * zr) / det;
    if (kind == 0) return (std::abs(u - 0.5) <= 0.50000001) && (std::abs(v - 0.5) <= 0.50000001);
    if (kind == 1) return (u <= 1.00000001) && (v <= 1.00000001) && (u + v >= 0.99999999);
    if (kind == 2) return (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) <= 0.25;
    double r = (1 - u) * (1 - u) + (1 - v) * (1 - v);
    if (kind == 3) return (u <= 1) && (v <= 1) && (r <= 1) && (r >= 0.81);
    return (u <= 1) && (v <= 1) && (r <= 1);
}

// Single-point containment test replicating contains()' exact scalar FP math
// for inset == 0. Used for fused parallel grid passes.
inline bool test_point(const Piece& piece, Cplx pt) {
    Cplx x = piece.x, y = piece.y;
    double det = cross(x, y);
    Cplx z = pt - piece.origin;
    return test_point_typed(piece_kind(piece), z.real(), z.imag(), x.real(), x.imag(), y.real(), y.imag(), det);
}

}  // namespace

// slide_rims: slide outline ends along their ellipse
static void slide_rims(std::vector<Piece>& parts, PolishGrid& grid, double tolerance) {
    for (size_t k = 0; k < parts.size(); ++k) {
        Piece& part = parts[k];
        if (part.name != "quarter-circle-outline") continue;
        Cplx o = part.origin, x = part.x, y = part.y;
        Cplx center = o + x + y;
        double axmax = std::max(std::abs(x), std::abs(y));
        double angle = std::min(0.12, 8 * tolerance / axmax);
        auto w = grid.window(part, 2 * angle * axmax);
        if (!w.ni || !w.nj) continue;
        double det = cross(x, y);
        std::vector<size_t> end_idx;   // indices into w.points
        std::vector<double> us, vs;
        std::vector<char> old;
        std::vector<double> values;
        for (size_t ii = 0; ii < w.ni; ++ii)
            for (size_t jj = 0; jj < w.nj; ++jj) {
                size_t pidx = windex(w, ii, jj);
                Cplx pt = w.points[pidx];
                double u = cross(center - pt, y) / det;
                double v = cross(x, center - pt) / det;
                double radius = u * u + v * v;
                if (radius >= 0.81 && radius <= 1 &&
                    std::abs(std::min(u, v)) <= std::sin(angle)) {
                    end_idx.push_back(pidx);
                    us.push_back(u);
                    vs.push_back(v);
                    bool inside_old = (u >= 0) && (v >= 0);
                    old.push_back(inside_old);
                    size_t gi = w.i0 + ii, gj = w.j0 + jj;
                    int cov = grid.coverage((int)gi, (int)gj);
                    double value = grid.weights((int)gi, (int)gj);
                    int other = cov - (inside_old ? 1 : 0);
                    values.push_back(other > 0 ? 0.0 : value);
                }
            }
        if (end_idx.empty()) continue;
        double best = 0;
        for (size_t t = 0; t < end_idx.size(); ++t)
            if (old[t]) best += values[t];
        std::vector<char> chosen = old;
        for (int stepi = 0; stepi < 33; ++stepi) {
            double t = -angle + stepi * (2 * angle / 32);
            double ca = std::cos(t), sa = std::sin(t);
            std::vector<char> inside(end_idx.size());
            bool reject = false;
            double score = 0;
            for (size_t q = 0; q < end_idx.size(); ++q) {
                inside[q] = (ca * us[q] + sa * vs[q] >= 0) && (ca * vs[q] - sa * us[q] >= 0);
                if (old[q] && !inside[q] && values[q] == 24) reject = true;
                if (inside[q]) score += values[q];
            }
            if (reject) continue;
            if (score > best) {
                Cplx dx = ca * x + sa * y;
                Cplx dy = ca * y - sa * x;
                parts[k] = {part.name, center - dx - dy, dx, dy};
                chosen = inside;
                best = score;
            }
        }
        for (size_t q = 0; q < end_idx.size(); ++q) {
            size_t pidx = end_idx[q];
            size_t ii = pidx / w.nj, jj = pidx % w.nj;
            size_t gi = w.i0 + ii, gj = w.j0 + jj;
            int cov = grid.coverage((int)gi, (int)gj);
            int other = cov - (old[q] ? 1 : 0);
            grid.coverage((int)gi, (int)gj) = other + (chosen[q] ? 1 : 0);
        }
    }
}

std::vector<Piece> polish(std::vector<Piece> parts, const std::vector<std::vector<Cplx>>& contours,
                          double tolerance, bool evenodd) {
    GR_PROF_SCOPE("polish");
    double pt0 = 0;
    auto pt_now = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto pt_mark = [&](const char* tag) {
        if (!std::getenv("GR_PROFILE")) return;
        double now = pt_now();
        if (pt0) std::fprintf(stderr, "[prof] polish.%-22s %8.1f ms\n", tag, now - pt0);
        pt0 = now;
    };
    if (std::getenv("GR_PROFILE")) pt0 = pt_now();
    Edges segs = segments(contours);
    if (segs.a.empty()) return parts;
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    for (Cplx a : segs.a) {
        xmin = std::min(xmin, a.real());
        xmax = std::max(xmax, a.real());
        ymin = std::min(ymin, a.imag());
        ymax = std::max(ymax, a.imag());
    }
    double span = std::max(xmax - xmin, ymax - ymin);
    double step = std::max({tolerance / 3, span / 4096, std::sqrt((xmax - xmin) * (ymax - ymin) / 4000000)});
    PolishGrid grid;
    grid.step = step;
    grid.tolerance = tolerance;
    grid.evenodd = evenodd;
    // numpy arange float semantics: re-rounded delta, multiplication form.
    grid.xs = numpy_arange(xmin - 3 * tolerance + step / 2, xmax + 3 * tolerance, step);
    grid.ys = numpy_arange(ymin - 3 * tolerance + step / 2, ymax + 3 * tolerance, step);
    size_t nx = grid.xs.size(), ny = grid.ys.size();
    grid.mask = Array2D<char>((int)nx, (int)ny, 0);
    for (size_t i = 0; i < nx; ++i) {
        double x = grid.xs[i];
        // winding scanline in x direction
        std::vector<double> row(ny, 0.0);
        for (size_t e = 0; e < segs.a.size(); ++e) {
            double ax = segs.a[e].real(), bx = segs.b[e].real();
            if ((ax > x) != (bx > x)) {
                Cplx d = segs.b[e] - segs.a[e];
                double y = segs.a[e].imag() + (x - segs.a[e].real()) * d.imag() / d.real();
                // bincount at ys position with sign of d.real
                size_t pos = PolishGrid::searchsorted(grid.ys, y);
                if (pos < ny) row[pos] += d.real() > 0 ? 1 : -1;
            }
        }
        double acc = 0;
        for (size_t j = 0; j < ny; ++j) {
            acc += row[j];
            grid.mask((int)i, (int)j) = evenodd ? ((int64_t)acc % 2 != 0) : (acc != 0);
        }
    }
    pt_mark("scanline");
    // weights
    grid.weights = Array2D<int>((int)nx, (int)ny, 0);
    MaskU8 mask_u8((int)nx, (int)ny), inv_u8((int)nx, (int)ny);
    for (size_t i = 0; i < nx; ++i)
        for (size_t j = 0; j < ny; ++j) {
            mask_u8((int)i, (int)j) = grid.mask((int)i, (int)j);
            inv_u8((int)i, (int)j) = !grid.mask((int)i, (int)j);
        }
    ImageD edt_out = distance_transform_edt(inv_u8);
    ImageD edt_in = distance_transform_edt(mask_u8);
    for (size_t i = 0; i < nx; ++i)
        for (size_t j = 0; j < ny; ++j) {
            int w = grid.mask((int)i, (int)j) ? 1 : -6;
            if (edt_out((int)i, (int)j) * step > tolerance / 2) w = -24;
            if (edt_in((int)i, (int)j) * step > tolerance) w = 24;
            grid.weights((int)i, (int)j) = w;
        }
    pt_mark("edt_weights");
    grid.coverage = Array2D<int>((int)nx, (int)ny, 0);

    auto contains_grid = [&](const Piece& piece, const PolishGrid::Window& w) {
        return contains(piece, w.points);
    };
    auto add_coverage = [&](const Piece& piece, const PolishGrid::Window& w, int sign) {
        // Parallel over disjoint rows; per-point math identical to contains().
        parallel_for(w.ni, [&](size_t r0, size_t r1) {
            for (size_t ii = r0; ii < r1; ++ii) {
                size_t gi = w.i0 + ii;
                for (size_t jj = 0; jj < w.nj; ++jj) {
                    size_t gj = w.j0 + jj;
                    if (test_point(piece, Cplx(grid.xs[gi], grid.ys[gj])))
                        grid.coverage((int)gi, (int)gj) += sign;
                }
            }
        }, 4);
    };

    for (const auto& piece : parts) {
        auto w = grid.window(piece, 0, false);
        add_coverage(piece, w, +1);
    }
    pt_mark("init_coverage");
    size_t original = parts.size();

    auto add_rims = [&]() {
        for (const auto& piece : curved_rims(contours, tolerance, evenodd)) {
            auto w = grid.window(piece);
            if (!w.ni || !w.nj) continue;
            auto inside = contains_grid(piece, w);
            int area = 0, spill = 0;
            bool deep_spill = false;
            for (size_t ii = 0; ii < w.ni; ++ii)
                for (size_t jj = 0; jj < w.nj; ++jj) {
                    if (!inside[windex(w, ii, jj)]) continue;
                    ++area;
                    size_t gi = w.i0 + ii, gj = w.j0 + jj;
                    if (!grid.mask((int)gi, (int)gj)) ++spill;
                    if (grid.weights((int)gi, (int)gj) == -24) deep_spill = true;
                }
            if (!area || spill > 0.05 * area || deep_spill) continue;
            int gain = 0;
            for (size_t ii = 0; ii < w.ni; ++ii)
                for (size_t jj = 0; jj < w.nj; ++jj) {
                    size_t gi = w.i0 + ii, gj = w.j0 + jj;
                    if (inside[windex(w, ii, jj)] && grid.coverage((int)gi, (int)gj) == 0)
                        gain += grid.weights((int)gi, (int)gj);
                }
            if (gain >= std::min(72.0, area * 0.2)) {
                add_coverage(piece, w, +1);
                parts.push_back(piece);
            }
        }
    };

    // split_rim helper
    auto split_rim = [&](const Piece& piece) -> std::optional<std::array<Piece, 2>> {
        Cplx o = piece.origin, x = piece.x, y = piece.y;
        Cplx c = o + x + y;
        // numpy linspace(0, pi/2, 17): step pre-rounded, then t = fl(i*step),
        // endpoint forced - not fl(fl(i*pi/2)/16).
        std::vector<Cplx> arc;
        double lstep = (PI / 2) / 16;
        for (int i = 0; i < 17; ++i) {
            double t = i == 16 ? PI / 2 : i * lstep;
            arc.push_back(c - x * std::cos(t) - y * std::sin(t));
        }
        std::vector<Piece> halves;
        for (int halfidx = 0; halfidx < 2; ++halfidx) {
            std::vector<Cplx> half(arc.begin() + (halfidx ? 8 : 0), arc.begin() + (halfidx ? 17 : 9));
            bool fitted = false;
            for (int rev = 0; rev < 2 && !fitted; ++rev) {
                std::vector<Cplx> run = half;
                if (rev) std::reverse(run.begin(), run.end());
                auto fits = fit_arcs({run});
                if (!fits.empty()) {
                    const auto& f = fits[0];
                    double scale = std::max(std::abs(f.x), std::abs(f.y));
                    if (f.max_error < 0.1 * scale) {
                        halves.push_back({piece.name, f.center + f.x + f.y, -f.x, -f.y});
                    }
                    fitted = true;  // python breaks after first orientation with any fits
                }
            }
            if (!fitted) return std::nullopt;
        }
        if (halves.size() != 2) return std::nullopt;
        return std::array<Piece, 2>{halves[0], halves[1]};
    };

    auto adjust_rims = [&]() {
        slide_rims(parts, grid, tolerance);
        std::vector<std::pair<size_t, std::array<Piece, 2>>> splits;
        for (size_t k = 0; k < parts.size(); ++k) {
            Piece piece = parts[k];
            if (piece.name != "quarter-circle-outline") continue;
            Cplx o = piece.origin, x = piece.x, y = piece.y;
            double trim = 0.04 * std::max(std::abs(x), std::abs(y));
            auto w = grid.window(piece, 2 * trim);
            if (!w.ni || !w.nj) continue;
            // remove coverage of current piece
            auto inside0 = contains_grid(piece, w);
            for (size_t ii = 0; ii < w.ni; ++ii)
                for (size_t jj = 0; jj < w.nj; ++jj)
                    if (inside0[windex(w, ii, jj)])
                        grid.coverage((int)(w.i0 + ii), (int)(w.j0 + jj)) -= 1;
            // gather private samples
            std::vector<Cplx> samples;
            std::vector<int> values;
            for (size_t ii = 0; ii < w.ni; ++ii)
                for (size_t jj = 0; jj < w.nj; ++jj) {
                    size_t gi = w.i0 + ii, gj = w.j0 + jj;
                    bool priv = (grid.coverage((int)gi, (int)gj) == 0) || !grid.mask((int)gi, (int)gj);
                    if (!priv) continue;
                    samples.push_back(w.points[windex(w, ii, jj)]);
                    int v = grid.weights((int)gi, (int)gj);
                    if (v > 0) v /= 8;
                    values.push_back(v);
                }
            auto score_of = [&](const Piece& p) {
                auto inside = contains(p, samples);
                int sum = 0;
                for (size_t i = 0; i < samples.size(); ++i)
                    if (inside[i]) sum += values[i];
                return sum;
            };
            auto has_negative = [&](const Piece& p) {
                auto inside = contains(p, samples);
                for (size_t i = 0; i < samples.size(); ++i)
                    if (inside[i] && values[i] < 0) return true;
                return false;
            };
            int best = score_of(parts[k]);
            for (double t : {-0.005, -0.01, -0.02, -0.04, 0.005, 0.01, 0.02, 0.04}) {
                for (int variant = 0; variant < 2; ++variant) {
                    Piece trial = variant == 0
                        ? Piece{piece.name, o + t * y, x, y - t * y}
                        : Piece{piece.name, o + t * x, x - t * x, y};
                    int score = score_of(trial);
                    if (score > best) {
                        best = score;
                        parts[k] = trial;
                    }
                }
            }
            bool covered_by_split = false;
            if (has_negative(parts[k])) {
                auto halves = split_rim(parts[k]);
                if (halves) {
                    std::array<Piece, 2> trimmed = *halves;
                    for (int h = 0; h < 2; ++h) {
                        Piece half = trimmed[h];
                        int hbest = score_of(half);
                        for (double t : {-0.005, -0.01, -0.02, -0.04, 0.005, 0.01, 0.02, 0.04}) {
                            for (int variant = 0; variant < 2; ++variant) {
                                Piece trial = variant == 0
                                    ? Piece{half.name, half.origin + t * half.y, half.x, half.y - t * half.y}
                                    : Piece{half.name, half.origin + t * half.x, half.x - t * half.x, half.y};
                                int score = score_of(trial);
                                if (score > hbest) {
                                    hbest = score;
                                    trimmed[h] = trial;
                                }
                            }
                        }
                    }
                    // coverage of both halves over samples
                    auto inside_a = contains(trimmed[0], samples);
                    auto inside_b = contains(trimmed[1], samples);
                    int sum = 0;
                    for (size_t i = 0; i < samples.size(); ++i)
                        if (inside_a[i] || inside_b[i]) sum += values[i];
                    if (sum > best) {
                        splits.emplace_back(k, trimmed);
                        // add coverage of halves over full window
                        for (const auto& half : trimmed) {
                            auto inside = contains_grid(half, w);
                            for (size_t ii = 0; ii < w.ni; ++ii)
                                for (size_t jj = 0; jj < w.nj; ++jj)
                                    if (inside[windex(w, ii, jj)])
                                        grid.coverage((int)(w.i0 + ii), (int)(w.j0 + jj)) += 1;
                        }
                        covered_by_split = true;
                    }
                }
            }
            if (!covered_by_split) {
                auto inside = contains_grid(parts[k], w);
                for (size_t ii = 0; ii < w.ni; ++ii)
                    for (size_t jj = 0; jj < w.nj; ++jj)
                        if (inside[windex(w, ii, jj)])
                            grid.coverage((int)(w.i0 + ii), (int)(w.j0 + jj)) += 1;
            }
        }
        // apply splits in reverse order
        for (auto it = splits.rbegin(); it != splits.rend(); ++it) {
            size_t k = it->first;
            parts.erase(parts.begin() + k);
            parts.insert(parts.begin() + k, it->second.begin(), it->second.end());
        }
    };

    // main lattice iterations
    double prof_t = 0;
    auto prof_mark = [&](const char* name) {
        if (std::getenv("GR_PROFILE")) {
            double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (prof_t) std::fprintf(stderr, "[prof] polish.%-24s %8.1f ms\n", name, now - prof_t);
            prof_t = now;
        }
    };
    if (std::getenv("GR_PROFILE")) {
        std::fprintf(stderr, "[prof] polish grid %zux%zu step=%g\n", nx, ny, step);
        prof_t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    long long stat_window_pts = 0, stat_sample_pts = 0, stat_contains_calls = 0;
    double stat_passA_ms = 0, stat_score_ms = 0, stat_passB_ms = 0;
    auto stat_now = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    bool stat_on = std::getenv("GR_PROFILE") != nullptr;
    for (int iteration = 0; iteration < 8; ++iteration) {
        double scale = std::vector<double>{2, 1, 0.5, 2, 1, 0.5, 0.25, 0.125}[iteration];
        if (iteration == 3) add_rims();
        if (iteration == 3 || iteration == 5) adjust_rims();
        for (size_t k = 0; k < original; ++k) {
            Piece piece = parts[k];
            if (piece.name == "full-circle") continue;
            Cplx o = piece.origin, x = piece.x, y = piece.y;
            double det = cross(x, y);
            double ax = std::abs(x), ay = std::abs(y);
            Cplx dx = x * std::min(0.06, scale * tolerance * std::min(ay / std::abs(det), 2 / ax));
            Cplx dy = y * std::min(0.06, scale * tolerance * std::min(ax / std::abs(det), 2 / ay));
            auto w = grid.window(piece, std::max(std::abs(dx), std::abs(dy)), false);
            if (!w.ni || !w.nj) continue;
            stat_window_pts += (long long)w.ni * w.nj;
            stat_contains_calls += 3;
            // Fused pass: remove coverage and gather private samples in one
            // parallel sweep. Bit-exact because each cell's updated coverage
            // depends only on that cell's own containment test, rows are
            // disjoint across workers, and sample order is irrelevant (the
            // scores are integer sums). Window points are pure coordinate
            // pairs, so constructing them on the fly is value-identical.
            Piece box{"square", o - dx - dy, x + 2.0 * dx, y + 2.0 * dy};
            std::vector<Cplx> samples;
            std::vector<int> values;
            {
                std::mutex sm;
                // Hoisted parameters: type and FP setup once per piece-iter,
                // no per-point string compares or repeated divisions.
                int pk = piece_kind(piece);
                double pdet = cross(piece.x, piece.y);
                double pxr = piece.x.real(), pxi = piece.x.imag(), pyr = piece.y.real(), pyi = piece.y.imag();
                double por = piece.origin.real(), poi = piece.origin.imag();
                int bk = 0;  // box is always a square
                double bdet = cross(box.x, box.y);
                double bxr = box.x.real(), bxi = box.x.imag(), byr = box.y.real(), byi = box.y.imag();
                double bor = box.origin.real(), boi = box.origin.imag();
                const bool use_avx2_pass = simd::have_avx2(); (void)use_avx2_pass;
                size_t nj = w.nj;
                auto passA = [&](size_t r0, size_t r1) {
                    std::vector<Cplx> lsamp;
                    std::vector<int> lval;
                    // Branchless-compaction scratch: the gather predicate is
                    // data-dependent and frequently true, so branchy gather
                    // mispredicts constantly. Writing unconditionally to a
                    // scratch slot and conditionally advancing the count
                    // avoids all mispredictions; contents are identical.
                    std::vector<Cplx> bufpts(w.nj);
                    std::vector<int> bufvals(w.nj);
                    for (size_t ii = r0; ii < r1; ++ii) {
                        size_t gi = w.i0 + ii;
                        double xr0 = grid.xs[gi];
                        double zpr = xr0 - por;  // real part of z for the piece, constant across the row
                        double zbr = xr0 - bor;
                        size_t jj = 0;
                        size_t count = 0;
#ifdef GR_SIMD_X86
                        if (use_avx2_pass) {
                            int* covrow = grid.coverage.row((int)gi) + w.j0;
                            char* maskrow = grid.mask.row((int)gi) + w.j0;
                            int* wrow = grid.weights.row((int)gi) + w.j0;
                            for (; jj + 4 <= w.nj; jj += 4) {
                                size_t gj = w.j0 + jj;
                                int mp = simd::mask4_avx2(pk, zpr, &grid.ys[gj], poi, pxr, pxi, pyr, pyi, pdet);
                                int mb = simd::mask4_avx2(bk, zbr, &grid.ys[gj], boi, bxr, bxi, byr, byi, bdet);
                                // Vectorized coverage update: load 4 cells,
                                // subtract containment counts, store back.
                                // Integer math - exact.
                                __m128i cov4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(covrow + jj));
                                cov4 = _mm_sub_epi32(cov4, simd::dec_lut(mp));
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(covrow + jj), cov4);
                                if (mb) {
                                    int32_t covlanes[4];
                                    covlanes[0] = _mm_extract_epi32(cov4, 0);
                                    covlanes[1] = _mm_extract_epi32(cov4, 1);
                                    covlanes[2] = _mm_extract_epi32(cov4, 2);
                                    covlanes[3] = _mm_extract_epi32(cov4, 3);
                                    for (int lane = 0; lane < 4; ++lane) {
                                        bool priv = ((covlanes[lane] == 0) || !maskrow[jj + lane]) && ((mb >> lane) & 1);
                                        bufpts[count] = Cplx(xr0, grid.ys[gj + lane]);
                                        bufvals[count] = wrow[jj + lane];
                                        count += priv ? 1 : 0;
                                    }
                                }
                            }
                        }
#endif
                        for (; jj < w.nj; ++jj) {
                            size_t gj = w.j0 + jj;
                            double yr0 = grid.ys[gj];
                            bool inp = test_point_typed(pk, zpr, yr0 - poi, pxr, pxi, pyr, pyi, pdet);
                            grid.coverage((int)gi, (int)gj) -= inp ? 1 : 0;
                            bool priv = ((grid.coverage((int)gi, (int)gj) == 0) || !grid.mask((int)gi, (int)gj)) &&
                                        test_point_typed(bk, zbr, yr0 - boi, bxr, bxi, byr, byi, bdet);
                            bufpts[count] = Cplx(xr0, yr0);
                            bufvals[count] = grid.weights((int)gi, (int)gj);
                            count += priv ? 1 : 0;
                        }
                        lsamp.insert(lsamp.end(), bufpts.begin(), bufpts.begin() + count);
                        lval.insert(lval.end(), bufvals.begin(), bufvals.begin() + count);
                    }
                    if (!lsamp.empty()) {
                        std::lock_guard<std::mutex> lk(sm);
                        samples.insert(samples.end(), lsamp.begin(), lsamp.end());
                        values.insert(values.end(), lval.begin(), lval.end());
                    }
                };
                // Small windows cost more to dispatch than to compute - run
                // them inline. Threshold in total points, not rows.
                double tstart = stat_on ? stat_now() : 0;
                if (w.ni * w.nj >= 24000)
                    parallel_for(w.ni, passA, 2);
                else
                    passA(0, w.ni);
                if (stat_on) stat_passA_ms += stat_now() - tstart;
            }
            stat_sample_pts += (long long)samples.size() * 25;
            stat_contains_calls += 25;
            // Build the 25 candidates (base piece + 24 trials) in python's
            // evaluation order, then score them all in one parallel batch.
            // Scores are integer sums (order-independent), and the strict-
            // improvement replay below is sequential, so this is bit-exact.
            std::vector<Piece> cands;
            cands.push_back(piece);
            for (Cplx d : {dx, -dx, dy, -dy}) {
                for (int variant = 0; variant < 6; ++variant) {
                    Piece trial;
                    trial.name = piece.name;
                    switch (variant) {
                        case 0: trial = {piece.name, o + d, x, y}; break;
                        case 1: trial = {piece.name, o, x + d, y}; break;
                        case 2: trial = {piece.name, o, x, y + d}; break;
                        case 3: trial = {piece.name, o + d, x - d, y - d}; break;
                        case 4: trial = {piece.name, o + d, x - d, y}; break;
                        case 5: trial = {piece.name, o + d, x, y - d}; break;
                    }
                    cands.push_back(trial);
                }
            }
            std::vector<int> scores(25, 0);
            {
                size_t ns = samples.size();
                if (ns) {
                    // Tile the (candidate, point) space: each tile is one
                    // contiguous slice of one candidate's points, so no
                    // per-point division and no big intermediate buffer.
                    // Sums are integers - order-independent, thus bit-exact
                    // even accumulated atomically.
                    const size_t T = 4096;
                    size_t tiles_per_cand = (ns + T - 1) / T;
                    size_t total_tiles = 25 * tiles_per_cand;
                    std::vector<std::atomic<int>> ascores(25);
                    for (auto& a : ascores) a.store(0);
                    // Structure-of-arrays copy of the samples: the transpose
                    // cost is amortized over all 25 candidates, and vector
                    // lanes then load contiguously. Pure data movement - no
                    // FP semantics involved.
                    std::vector<double> sr(ns), si(ns);
                    for (size_t i = 0; i < ns; ++i) {
                        sr[i] = samples[i].real();
                        si[i] = samples[i].imag();
                    }
                    const bool use_avx2 = simd::have_avx2();
                    auto score_pass = [&](size_t lo, size_t hi) {
                        for (size_t tile = lo; tile < hi; ++tile) {
                            size_t c = tile / tiles_per_cand;
                            size_t s = tile % tiles_per_cand;
                            size_t i0 = s * T, i1 = std::min(ns, i0 + T);
                            const Piece& p = cands[c];
                            double det = cross(p.x, p.y);
                            int kind;
                            if (p.name == "square")
                                kind = 0;
                            else if (p.name == "slope")
                                kind = 1;
                            else if (p.name == "full-circle")
                                kind = 2;
                            else if (p.name == "quarter-circle-outline")
                                kind = 3;
                            else
                                kind = 4;
                            int sum;
#ifdef GR_SIMD_X86
                            if (use_avx2) {
                                sum = simd::score_avx2(kind, p.origin.real(), p.origin.imag(), p.x.real(), p.x.imag(),
                                                       p.y.real(), p.y.imag(), det, sr.data() + i0, si.data() + i0,
                                                       values.data() + i0, i1 - i0);
                            } else
#endif
                            {
                                sum = 0;
                                bool is_square = kind == 0;
                                bool is_slope = kind == 1;
                                bool is_full = kind == 2;
                                bool is_outline = kind == 3;
                                for (size_t i = i0; i < i1; ++i) {
                                    Cplx z = samples[i] - p.origin;
                                    double zr = z.real(), zi = z.imag();
                                    double xr = p.x.real(), xi = p.x.imag();
                                    double yr = p.y.real(), yi = p.y.imag();
                                    double u = (zr * yi - zi * yr) / det;
                                    double v = (xr * zi - xi * zr) / det;
                                    bool inside;
                                    if (is_square) {
                                        inside = (std::abs(u - 0.5) <= 0.50000001) && (std::abs(v - 0.5) <= 0.50000001);
                                    } else if (is_slope) {
                                        inside = (u <= 1.00000001) && (v <= 1.00000001) && (u + v >= 0.99999999);
                                    } else if (is_full) {
                                        inside = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) <= 0.25;
                                    } else {
                                        double r = (1 - u) * (1 - u) + (1 - v) * (1 - v);
                                        inside = (u <= 1) && (v <= 1) && (r <= 1) && (is_outline ? (r >= 0.81) : true);
                                    }
                                    if (inside) sum += values[i];
                                }
                            }
                            ascores[c].fetch_add(sum, std::memory_order_relaxed);
                        }
                    };
                    // Same dispatch economics as the window passes: scoring
                    // below ~32k point-tests is cheaper inline than dispatched.
                    double tscore = stat_on ? stat_now() : 0;
                    if (25 * ns >= 32768)
                        parallel_for(total_tiles, score_pass, 2);
                    else
                        score_pass(0, total_tiles);
                    if (stat_on) stat_score_ms += stat_now() - tscore;
                    for (size_t c = 0; c < 25; ++c) scores[c] = ascores[c].load();
                }
            }
            int best = scores[0];
            for (size_t c = 1; c < 25; ++c) {
                if (scores[c] > best) {
                    best = scores[c];
                    parts[k] = cands[c];
                }
            }
            // restore coverage (parallel over disjoint rows when worth it)
            {
                const Piece& final_piece = parts[k];
                int fk = piece_kind(final_piece);
                double fdet = cross(final_piece.x, final_piece.y);
                double fxr = final_piece.x.real(), fxi = final_piece.x.imag();
                double fyr = final_piece.y.real(), fyi = final_piece.y.imag();
                double fr = final_piece.origin.real(), fo = final_piece.origin.imag();
                auto passB = [&](size_t r0, size_t r1) {
                    for (size_t ii = r0; ii < r1; ++ii) {
                        size_t gi = w.i0 + ii;
                        double zr = grid.xs[gi] - fr;
                        size_t jj = 0;
#ifdef GR_SIMD_X86
                        if (simd::have_avx2()) {
                            for (; jj + 4 <= w.nj; jj += 4) {
                                size_t gj = w.j0 + jj;
                                int mf = simd::mask4_avx2(fk, zr, &grid.ys[gj], fo, fxr, fxi, fyr, fyi, fdet);
                                for (int lane = 0; lane < 4; ++lane)
                                    if ((mf >> lane) & 1)
                                        grid.coverage((int)gi, (int)(gj + lane)) += 1;
                            }
                        }
#endif
                        for (; jj < w.nj; ++jj) {
                            size_t gj = w.j0 + jj;
                            if (test_point_typed(fk, zr, grid.ys[gj] - fo, fxr, fxi, fyr, fyi, fdet))
                                grid.coverage((int)gi, (int)gj) += 1;
                        }
                    }
                };
                double tb = stat_on ? stat_now() : 0;
                if (w.ni * w.nj >= 24000)
                    parallel_for(w.ni, passB, 2);
                else
                    passB(0, w.ni);
                if (stat_on) stat_passB_ms += stat_now() - tb;
            }
        }
    }
    prof_mark("iterations");
    if (std::getenv("GR_PROFILE"))
        std::fprintf(stderr, "[prof] polish window_pts=%lld sample_pts=%lld contains_calls=%lld passA=%.1f score=%.1f passB=%.1f ms\n",
                     stat_window_pts, stat_sample_pts, stat_contains_calls, stat_passA_ms, stat_score_ms, stat_passB_ms);
    // removal pass
    for (long long k = (long long)parts.size() - 1; k >= 0; --k) {
        auto w = grid.window(parts[k], 0, false);
        const Piece& piece = parts[k];
        // Parallel scan: priv_weight is an integer sum and any_private a
        // boolean-or - both order-independent, so bit-exact.
        std::atomic<int> priv_weight_acc{0};
        std::atomic<int> any_priv_acc{0};
        parallel_for(w.ni, [&](size_t r0, size_t r1) {
            int local_w = 0, local_any = 0;
            for (size_t ii = r0; ii < r1; ++ii) {
                size_t gi = w.i0 + ii;
                for (size_t jj = 0; jj < w.nj; ++jj) {
                    size_t gj = w.j0 + jj;
                    if (test_point(piece, Cplx(grid.xs[gi], grid.ys[gj])) && grid.coverage((int)gi, (int)gj) == 1) {
                        local_any = 1;
                        local_w += grid.weights((int)gi, (int)gj);
                    }
                }
            }
            if (local_w) priv_weight_acc.fetch_add(local_w, std::memory_order_relaxed);
            if (local_any) any_priv_acc.store(1, std::memory_order_relaxed);
        }, 4);
        bool any_private = any_priv_acc.load() != 0;
        int priv_weight = priv_weight_acc.load();
        if (!any_private || ((size_t)k >= original && priv_weight < 20)) {
            parallel_for(w.ni, [&](size_t r0, size_t r1) {
                for (size_t ii = r0; ii < r1; ++ii) {
                    size_t gi = w.i0 + ii;
                    for (size_t jj = 0; jj < w.nj; ++jj) {
                        size_t gj = w.j0 + jj;
                        if (test_point(piece, Cplx(grid.xs[gi], grid.ys[gj])))
                            grid.coverage((int)gi, (int)gj) -= 1;
                    }
                }
            }, 4);
            parts.erase(parts.begin() + k);
        }
    }
    prof_mark("removal");
    adjust_rims();
    prof_mark("final_adjust");
    return parts;
}

static std::vector<Piece> region_cover_impl(const std::vector<std::vector<Cplx>>& contours,
                                std::vector<Piece> parts, double tolerance, bool evenodd,
                                const std::vector<std::vector<Cplx>>* detail,
                                size_t fixed_count) {
    GR_PROF_SCOPE("region_cover");
    if (parts.size() < 6 || parts.size() > 1000) return parts;
    std::vector<std::vector<Cplx>> loops;
    for (const auto& loop : contours) {
        std::vector<Cplx> p;
        for (size_t i = 0; i < loop.size(); ++i)
            if (std::abs(loop[i] - loop[(i + loop.size() - 1) % loop.size()]) > 1e-7)
                p.push_back(loop[i]);
        loops.push_back(p);
    }
    size_t total_pts = 0;
    bool any_small = false;
    for (const auto& p : loops) {
        if (p.size() < 3) any_small = true;
        total_pts += p.size();
    }
    if (any_small || total_pts > 1500) return parts;
    Edges edges = segments(loops);
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    for (Cplx a : edges.a) {
        xmin = std::min(xmin, a.real());
        xmax = std::max(xmax, a.real());
        ymin = std::min(ymin, a.imag());
        ymax = std::max(ymax, a.imag());
    }
    double span = std::max(xmax - xmin, ymax - ymin);
    double step = std::max({4 * tolerance, span / 1100, std::sqrt((xmax - xmin) * (ymax - ymin) / 200000)});
    double total_len = 0;
    bool tiny_edge = false;
    for (size_t i = 0; i < edges.a.size(); ++i) {
        double l = std::abs(edges.b[i] - edges.a[i]);
        total_len += l;
        if (l < 1e-9) tiny_edge = true;
    }
    if (total_len / step > 40000 || span < 12 * tolerance || tiny_edge) return parts;
    // orient contours: filled side on the left
    {
        std::vector<Cplx> probes;
        for (size_t i = 0; i < edges.a.size(); ++i) {
            Cplx a = edges.a[i], b = edges.b[i];
            probes.push_back((a + b) / 2.0 + Cplx(0, 1) * (b - a) * 1e-6);
        }
        auto counts = winding(probes, edges);
        size_t start = 0;
        bool bail = false;
        for (auto& loop : loops) {
            bool any_left = false, all_left = true;
            for (size_t t = 0; t < loop.size(); ++t) {
                int c = counts[start + t];
                bool left = evenodd ? (c % 2 != 0) : (c != 0);
                if (left) any_left = true;
                else all_left = false;
            }
            if (any_left && !all_left) {
                bail = true;
                break;
            }
            if (!any_left) std::reverse(loop.begin(), loop.end());
            start += loop.size();
        }
        if (bail) return parts;
    }
    double rt0 = 0;
    auto rt_now = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto rt_mark = [&](const char* tag) {
        if (!std::getenv("GR_PROFILE")) return;
        double now = rt_now();
        if (rt0) std::fprintf(stderr, "[prof] rcover.%-23s %8.1f ms\n", tag, now - rt0);
        rt0 = now;
    };
    if (std::getenv("GR_PROFILE")) rt0 = rt_now();
    edges = segments(loops);
    auto [boundary, normals] = detail::edge_samples(edges, step / 2);
    std::vector<Cplx> gridpts = detail::interior_samples(edges, step);
    KDTree2 border(detail::coordinates(boundary));
    auto grid_dists = border.query(detail::coordinates(gridpts));
    // samples: deep interior + two boundary offsets + anchors
    std::vector<Cplx> samples;
    std::vector<Cplx> interior;
    for (size_t i = 0; i < gridpts.size(); ++i) {
        if (grid_dists[i] > 2 * tolerance) {
            samples.push_back(gridpts[i]);
            interior.push_back(gridpts[i]);
        }
    }
    for (size_t i = 0; i < boundary.size(); ++i)
        samples.push_back(boundary[i] + 1.55 * tolerance * normals[i]);
    for (size_t i = 0; i < boundary.size(); ++i)
        samples.push_back(boundary[i] + 3.0 * tolerance * normals[i]);
    for (const auto& part : parts) samples.push_back(anchor(part));
    // sort samples by real part - python samples[np.argsort(samples.real)]:
    // numpy's x86-simd-sort argsort ordering, ties included (NOT stable order)
    {
        std::vector<double> keys(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) keys[i] = samples[i].real();
        std::vector<int64_t> order;
        xss_argsort_f64(keys.data(), keys.size(), order);
        std::vector<Cplx> sorted_samples(samples.size());
        for (size_t i = 0; i < order.size(); ++i) sorted_samples[i] = samples[order[i]];
        samples = std::move(sorted_samples);
    }

    std::vector<Piece> pool;
    std::vector<std::vector<int32_t>> columns;
    size_t hit_count = 0;

    auto add = [&](const Piece& piece, bool original_piece) -> std::optional<size_t> {
        if (std::abs(cross(piece.x, piece.y)) < 1e-9) return std::nullopt;
        Cplx o = piece.origin, x = piece.x, y = piece.y;
        Cplx center = o + (x + y) / 2.0;
        double radius = std::max(std::abs(x + y), std::abs(x - y)) / 2.0 + 1e-7;
        if (!original_piece && piece.name.rfind("quarter-circle", 0) == 0) {
            auto nearby = border.query_ball_point(center.real(), center.imag(), radius);
            std::vector<Cplx> nearpts;
            for (size_t i : nearby) nearpts.push_back(boundary[i]);
            auto inside = contains(piece, nearpts, tolerance);
            for (char c : inside)
                if (c) return std::nullopt;
        }
        auto hits = detail::sample_hits(piece, samples);
        if (!hits.empty()) {
            pool.push_back(piece);
            columns.push_back(hits);
            hit_count += hits.size();
            return pool.size() - 1;
        }
        return std::nullopt;
    };
    // sample_hits needs sorted samples - redefine locally to capture
    auto sample_hits_sorted = [&](const Piece& piece) {
        return detail::sample_hits(piece, samples);
    };
    (void)sample_hits_sorted;

    rt_mark("setup");
    for (const auto& part : parts) {
        add(part, true);
        if (hit_count > 8000000) return parts;
    }
    size_t count = pool.size();
    if (count != parts.size()) return parts;
    rt_mark("add_originals");

    // required_mask: samples covered by at least one original piece
    std::vector<char> required_mask(samples.size(), 0);
    for (size_t c = 0; c < count; ++c)
        for (int32_t i : columns[c]) required_mask[i] = 1;

    auto generated = detail::candidates_gen(loops, edges, tolerance);
    probe_dump_pieces("candidates", generated);
    // Long windows often rediscover nearly the same inscribed ellipse dozens
    // of times. Evaluate the whole family once and choose a small greedy set
    // by complementary coverage instead.
    std::vector<Piece> all_ellipse_candidates;
    for (const auto& part : generated)
        if (part.name == "full-circle" && detail::ellipse_contained(part, edges))
            all_ellipse_candidates.push_back(part);
    std::vector<Piece> ellipse_candidates = all_ellipse_candidates;
    std::vector<Piece> seed_parts;
    if (!ellipse_candidates.empty()) {
        // Boundary-offset samples are intentionally dense so coverage can
        // preserve the silhouette. They exaggerate thin fringes when ranking
        // interior bulk ellipses; weight the true interior grid more heavily.
        // np.isin uses IEEE equality, so -0.0/0.0 compare equal; normalize.
        auto canon = [](double v) { return v == 0.0 ? 0.0 : v; };
        auto key_of = [&](Cplx z) {
            uint64_t bits, bits2;
            double cr = canon(z.real()), ci = canon(z.imag());
            std::memcpy(&bits, &cr, 8);
            std::memcpy(&bits2, &ci, 8);
            return std::make_pair(bits, bits2);
        };
        std::set<std::pair<uint64_t, uint64_t>> interior_keys;
        for (Cplx z : interior) interior_keys.insert(key_of(z));
        auto is_interior = [&](Cplx z) { return interior_keys.count(key_of(z)) != 0; };
        std::vector<double> seed_weights(samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
            seed_weights[i] = is_interior(samples[i]) ? 1.0 : 0.15;
        for (size_t i = 0; i < samples.size(); ++i)
            if (!required_mask[i]) seed_weights[i] = 0.0;
        double total = npsum(seed_weights);
        // Rank candidates one at a time, then recompute only the small leading
        // subset needed for complementary seed selection.
        std::vector<std::pair<double, Piece>> ranked;
        for (const auto& part : ellipse_candidates) {
            auto hits = detail::sample_hits(part, samples);
            std::vector<double> gathered;
            gathered.reserve(hits.size());
            for (int32_t i : hits) gathered.push_back(seed_weights[i]);
            double gain = npsum(gathered);
            if (gain != 0.0) ranked.emplace_back(gain, part);
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        if (ranked.size() > 40) ranked.resize(40);
        ellipse_candidates.clear();
        for (const auto& [gain, part] : ranked) ellipse_candidates.push_back(part);
        std::vector<std::vector<int32_t>> ellipse_hits;
        for (const auto& part : ellipse_candidates) ellipse_hits.push_back(detail::sample_hits(part, samples));
        double minimum = std::max(1.0, 0.008 * total);
        for (int round = 0; round < 3; ++round) {
            std::vector<double> gains;
            for (const auto& hits : ellipse_hits) {
                std::vector<double> gathered;
                for (int32_t i : hits)
                    if (seed_weights[i] > 0) gathered.push_back(seed_weights[i]);
                gains.push_back(npsum(gathered));
            }
            if (gains.empty()) break;
            size_t best = 0;
            for (size_t i = 1; i < gains.size(); ++i)
                if (gains[i] > gains[best]) best = i;
            if (gains[best] < minimum) break;
            if (seed_parts.empty() && gains[best] < 0.2 * total) break;
            seed_parts.push_back(ellipse_candidates[best]);
            for (int32_t i : ellipse_hits[best]) seed_weights[i] = 0.0;
        }
    }
    std::vector<size_t> seeds;
    for (const auto& part : seed_parts) {
        auto index = add(part, false);
        if (index) seeds.push_back(*index);
    }
    std::vector<Piece> extras;
    for (const auto& part : generated)
        if (part.name != "full-circle") extras.push_back(part);
    auto annular = detail::annular_outlines(loops, edges, tolerance, evenodd);
    probe_dump_pieces("annular_outlines", annular);
    extras.insert(extras.end(), annular.begin(), annular.end());
    if (detail) {
        auto hr = hole_rings(*detail, evenodd, tolerance);
        extras.insert(extras.end(), hr.begin(), hr.end());
    }
    {
        std::vector<Cplx> anchors;
        for (const auto& p : extras) anchors.push_back(anchor(p));
        auto counts = winding(anchors, edges);
        for (size_t i = 0; i < extras.size(); ++i) {
            if (hit_count > 8000000) break;
            bool ok = evenodd ? (counts[i] % 2 != 0) : (counts[i] != 0);
            if (ok) add(extras[i], false);
        }
    }
    // maximal inscribed discs
    if (!interior.empty() && hit_count < 8000000) {
        auto radii = border.query(detail::coordinates(interior));
        // python: for i in np.argsort(-radii) - x86-simd-sort ordering of the
        // negated keys, tie order included (NOT a stable descending sort)
        std::vector<double> neg_radii(radii.size());
        for (size_t i = 0; i < radii.size(); ++i) neg_radii[i] = -radii[i];
        std::vector<int64_t> order64;
        xss_argsort_f64(neg_radii.data(), neg_radii.size(), order64);
        std::vector<size_t> order(order64.begin(), order64.end());
        std::vector<size_t> kept;
        std::vector<char> alive(interior.size(), 1);
        for (size_t i : order) {
            if (radii[i] < 3 * tolerance || kept.size() >= 300) break;
            if (!alive[i]) continue;
            kept.push_back(i);
            for (size_t j = 0; j < interior.size(); ++j)
                if (std::abs(interior[j] - interior[i]) < 0.5 * radii[i]) alive[j] = 0;
        }
        for (size_t i : kept) {
            double r = radii[i] * 0.998;
            add({"full-circle", interior[i] - r - r * Cplx(0, 1), 2.0 * r + Cplx(0, 0), Cplx(0, 2 * r)}, false);
        }
    }
    rt_mark("add_candidates");
    // costs and selection
    std::vector<double> costs(pool.size());
    for (size_t i = 0; i < pool.size(); ++i)
        costs[i] = 1 + 0.02 * (pool[i].name == "slope") - 0.02 * (double)columns[i].size() / samples.size();
    auto selected = detail::choose(columns, count, costs, fixed_count, seeds);
    if (std::getenv("GR_CHPROBE")) {
        fprintf(stderr, "chooseout|");
        for (size_t i = 0; i < selected.size(); ++i)
            fprintf(stderr, "%s%zu", i ? "," : "", selected[i]);
        fprintf(stderr, "\n");
    }
    if (probe_stages_enabled()) {
        std::string sel;
        for (size_t i = 0; i < selected.size(); ++i) {
            sel += std::to_string(selected[i]);
            if (i + 1 < selected.size()) sel += ", ";
        }
        fprintf(stderr, "choose sel=[%s]\n", sel.c_str());
    }
    if (seeds.empty() && selected.size() >= parts.size()) return parts;
    rt_mark("choose");
    // refine on a finer sample lattice
    auto fine_extra = detail::interior_samples(edges, step / 2);
    std::vector<Cplx> fine = fine_extra;
    fine.insert(fine.end(), samples.begin(), samples.end());
    rt_mark("fine_samples");
    auto result = detail::refine(pool, selected, count, costs, fine, border, tolerance, step, edges, fixed_count, seeds);
    probe_dump_pieces("refine", result);
    rt_mark("refine");
    size_t object_limit = parts.size() + (seeds.empty() ? 0 : 1);
    // An over-limit sample-cover result is only one fallback. The exact
    // ellipse-chain pass below can still replace the original decomposition.
    std::vector<Piece> final;
    bool final_is_result = result.size() <= object_limit;
    final = final_is_result ? result : parts;
    if (detail && final_is_result) {
        auto polished = polish(result, *detail, tolerance, evenodd);
        probe_dump_pieces("polish", polished);
        if (polished.size() <= object_limit) final = polished;
    }
    const std::vector<std::vector<Cplx>>& prune_loops =
        (detail && detail->size() == loops.size()) ? *detail : loops;
    final = geometric_prune(final, prune_loops, tolerance);
    probe_dump_pieces("geometric_prune", final);
    auto chain = ellipse_chain_cover(parts, all_ellipse_candidates, loops, tolerance);
    if (probe_stages_enabled()) {
        if (chain) probe_dump_pieces("ellipse_chain_cover", *chain);
        else fprintf(stderr, "ellipse_chain_cover n=-1\n");
    }
    if (chain) {
        *chain = geometric_prune(*chain, prune_loops, tolerance);
        probe_dump_pieces("geometric_prune", *chain);
        size_t chain_circles = 0, final_circles = 0, chain_small = 0, final_small = 0;
        for (const auto& piece : *chain)
            (piece.name == "full-circle" ? chain_circles : chain_small) += 1;
        for (const auto& piece : final)
            (piece.name == "full-circle" ? final_circles : final_small) += 1;
        // Exact pruning can win nominal object count by deleting the very
        // ellipses that own rounded regions. Prefer the chain when it is no
        // worse than the original mesh budget and genuinely replaces small
        // straight pieces with full-circle boundary coverage.
        double chain_boundary = pieces_boundary_coverage(*chain, prune_loops, tolerance);
        double final_boundary = pieces_boundary_coverage(final, prune_loops, tolerance);
        bool boundary_ok = chain_boundary + 0.0005 >= final_boundary;
        if (boundary_ok && (chain->size() < final.size() ||
                            (chain->size() <= parts.size() && chain_circles > final_circles &&
                             chain_small <= final_small))) {
            return *chain;
        }
    }
    return final;
}

std::vector<Piece> region_cover(const std::vector<std::vector<Cplx>>& contours,
                                std::vector<Piece> parts, double tolerance, bool evenodd,
                                const std::vector<std::vector<Cplx>>* detail,
                                size_t fixed_count) {
    size_t nin = parts.size();
    std::vector<Piece> parts_in = std::getenv("GR_VF_RC") ? parts : std::vector<Piece>();
    auto out = region_cover_impl(contours, std::move(parts), tolerance, evenodd, detail, fixed_count);
    if (std::getenv("GR_VF_RC")) {
        static int rc_index = 0;
        auto hexbits = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        int si = rc_index++;
        fprintf(stderr, "rcin%d nloops=%zu sizes=[", si, contours.size());
        for (size_t li = 0; li < contours.size(); ++li)
            fprintf(stderr, "%s%zu", li ? ", " : "", contours[li].size());
        fprintf(stderr, "]\n");
        for (size_t li = 0; li < contours.size(); ++li)
            for (size_t pi = 0; pi < contours[li].size() && pi < 4; ++pi)
                fprintf(stderr, "rcin%d_%zu_%zu|%s|%s\n", si, li, pi,
                        hexbits(contours[li][pi].real()).c_str(), hexbits(contours[li][pi].imag()).c_str());
        for (size_t i = 0; i < nin; ++i) {
            const auto& p = parts_in[i];
            fprintf(stderr, "rcin%d_p%zu|%s|%s|%s|%s|%s|%s|%s\n", si, i, p.name.c_str(),
                    hexbits(p.origin.real()).c_str(), hexbits(p.origin.imag()).c_str(),
                    hexbits(p.x.real()).c_str(), hexbits(p.x.imag()).c_str(),
                    hexbits(p.y.real()).c_str(), hexbits(p.y.imag()).c_str());
        }
        fprintf(stderr, "rc%d nin=%zu nout=%zu\n", si, nin, out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            const auto& p = out[i];
            fprintf(stderr, "rc%d_%zu|%s|%s|%s|%s|%s|%s|%s\n", si, i, p.name.c_str(),
                    hexbits(p.origin.real()).c_str(), hexbits(p.origin.imag()).c_str(),
                    hexbits(p.x.real()).c_str(), hexbits(p.x.imag()).c_str(),
                    hexbits(p.y.real()).c_str(), hexbits(p.y.imag()).c_str());
        }
    }
    return out;
}

}  // namespace gr::vf
