// Port of recreate.py's geometry generation: triangulate/slopes/fill_triangles/
// flatten/stroke_pieces/rounded_rect/bands.

#include "vectorfit/recreate.hpp"
#include "core/piece.hpp"

#include "core/profile.hpp"
#include "vectorfit/fit/contour_fit.hpp"
#include "vectorfit/fit/overlap_fit.hpp"
#include "vectorfit/fit/region_fit.hpp"
#include "vectorfit/fit/shape_fit.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

namespace gr::vf {

namespace {

constexpr double EPS = 1e-9;
constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";

std::string strip_px(const std::string& s) {
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "px") == 0) return s.substr(0, s.size() - 2);
    return s;
}

inline Cplx at(const std::vector<Cplx>& v, long long i) {
    long long n = (long long)v.size();
    return v[((i % n) + n) % n];
}

}  // namespace

std::vector<std::array<Cplx, 3>> triangulate(std::vector<Cplx> points) {
    std::vector<std::array<Cplx, 3>> out;
    std::vector<Cplx> p = points;
    if (p.size() > 1 && std::abs(p.front() - p.back()) < EPS) p.pop_back();
    double orient = 0;
    for (size_t i = 0; i < p.size(); ++i) orient += cross(at(p, (long long)i - 1), p[i]);
    if (orient < 0) std::reverse(p.begin(), p.end());
    while (p.size() >= 3) {
        // sorted indices by ascending diagonal length (stable)
        std::vector<size_t> order(p.size());
        for (size_t i = 0; i < p.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return std::abs(at(p, (long long)a - 1) - p[(a + 1) % p.size()]) <
                   std::abs(at(p, (long long)b - 1) - p[(b + 1) % p.size()]);
        });
        bool clipped = false;
        for (size_t i : order) {
            Cplx b = p[i];
            Cplx a = at(p, (long long)i - 1);
            Cplx c = p[(i + 1) % p.size()];
            double turn = cross(b - a, c - b);
            if (std::abs(turn) <= EPS) {
                p.erase(p.begin() + i);
                clipped = true;
                break;
            }
            if (turn < 0) continue;
            bool blocked = false;
            for (size_t qi = 0; qi < p.size(); ++qi) {
                if (qi == i || qi == (i + 1) % p.size() || qi == (i + p.size() - 1) % p.size()) continue;
                Cplx q = p[qi];
                if (cross(b - a, q - a) >= -EPS && cross(c - b, q - b) >= -EPS && cross(a - c, q - c) >= -EPS) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;
            out.push_back({a, b, c});
            p.erase(p.begin() + i);
            clipped = true;
            break;
        }
        if (!clipped) throw std::runtime_error("Expected a simple, non-intersecting polygon");
    }
    return out;
}

std::vector<Piece> slopes(Cplx a, Cplx b, Cplx c, bool no_shear) {
    // rotate so that (a,b) is the longest side
    std::array<Cplx, 3> best = {a, b, c};
    double bestlen = std::abs(b - a);
    if (std::abs(c - b) > bestlen) {
        best = {b, c, a};
        bestlen = std::abs(c - b);
    }
    if (std::abs(a - c) > bestlen) {
        best = {c, a, b};
    }
    a = best[0];
    b = best[1];
    c = best[2];
    Cplx foot = a + (b - a) * ((c - a) / (b - a)).real();
    std::vector<std::array<Cplx, 3>> corners = {{a, b, c}};
    if (no_shear) corners = {{a, c, foot}, {b, c, foot}};
    std::vector<Piece> out;
    for (auto [left, top, corner] : corners)
        out.push_back({"slope", left + top - corner, corner - left, corner - top});
    return out;
}

static std::vector<Piece> fill_triangles_impl(std::vector<std::array<Cplx, 3>> triangles, bool no_shear, bool opaque,
                                  const std::vector<std::vector<Cplx>>& borders) {
    GR_PROF_SCOPE("fill_triangles");
    std::vector<Piece> out;
    if (opaque && !no_shear) {
        auto [squares, rest] = square_cover(triangles, borders);
        out.insert(out.end(), squares.begin(), squares.end());
        for (const auto& t : rest) {
            auto s = slopes(t[0], t[1], t[2], false);
            out.insert(out.end(), s.begin(), s.end());
        }
        return out;
    }
    // neighbors: directed edge -> (triangle index, tip)
    std::map<std::pair<Cplx, Cplx>, std::pair<size_t, Cplx>, bool (*)(const std::pair<Cplx, Cplx>&, const std::pair<Cplx, Cplx>&)>
        neighbors(+[](const std::pair<Cplx, Cplx>& p, const std::pair<Cplx, Cplx>& q) {
            if (p.first.real() != q.first.real()) return p.first.real() < q.first.real();
            if (p.first.imag() != q.first.imag()) return p.first.imag() < q.first.imag();
            if (p.second.real() != q.second.real()) return p.second.real() < q.second.real();
            return p.second.imag() < q.second.imag();
        });
    for (size_t i = 0; i < triangles.size(); ++i) {
        const auto& t = triangles[i];
        for (int k = 0; k < 3; ++k) {
            Cplx u = t[k], v = t[(k + 1) % 3], tip = t[(k + 2) % 3];
            neighbors[{u, v}] = {i, tip};
        }
    }
    std::set<size_t> merged;
    for (size_t i = 0; i < triangles.size(); ++i) {
        if (merged.count(i)) continue;
        const auto& t = triangles[i];
        bool done = false;
        for (int k = 0; k < 3 && !done; ++k) {
            Cplx u = t[k], v = t[(k + 1) % 3], tip = t[(k + 2) % 3];
            auto it = neighbors.find({v, u});
            if (it != neighbors.end()) {
                auto [j, opposite] = it->second;
                Cplx x = u - tip, y = v - tip;
                if (!merged.count(j) && std::abs(u + v - tip - opposite) < EPS &&
                    (!no_shear || std::abs((std::conj(x) * y).real()) < EPS)) {
                    out.push_back({"square", tip, x, y});
                    merged.insert(i);
                    merged.insert(j);
                    done = true;
                }
            }
        }
    }
    for (size_t i = 0; i < triangles.size(); ++i) {
        if (merged.count(i)) continue;
        auto s = slopes(triangles[i][0], triangles[i][1], triangles[i][2], no_shear);
        out.insert(out.end(), s.begin(), s.end());
    }
    return out;
}

static void hexline(FILE* f, const char* tag, const std::vector<Cplx>& pts) {
    std::fprintf(f, "%s", tag);
    for (Cplx p : pts) {
        unsigned char b[8];
        double re = p.real(), im = p.imag();
        std::memcpy(b, &re, 8);
        for (int i = 0; i < 8; i++) std::fprintf(f, "%02x", b[i]);
        std::fprintf(f, ",");
        std::memcpy(b, &im, 8);
        for (int i = 0; i < 8; i++) std::fprintf(f, "%02x", b[i]);
        std::fprintf(f, " ");
    }
    std::fprintf(f, "\n");
}

std::vector<Piece> fill_triangles(std::vector<std::array<Cplx, 3>> triangles, bool no_shear, bool opaque,
                                  const std::vector<std::vector<Cplx>>& borders) {
    auto out = fill_triangles_impl(triangles, no_shear, opaque, borders);
    if (const char* fp = std::getenv("GR_FILLPROBE")) {
        FILE* f = std::fopen(fp, "a");
        std::fprintf(f, "fill ntri=%zu no_shear=%s opaque=%s\n", triangles.size(),
                     no_shear ? "True" : "False", opaque ? "True" : "False");
        for (const auto& t : triangles) {
            hexline(f, " tri ", {t[0], t[1], t[2]});
        }
        for (const auto& pc : out) {
            std::fprintf(f, " piece %s ", pc.name.c_str());
            unsigned char b[8];
            for (Cplx v : {pc.origin, pc.x, pc.y}) {
                double re = v.real(), im = v.imag();
                std::memcpy(b, &re, 8);
                for (int i = 0; i < 8; i++) std::fprintf(f, "%02x", b[i]);
                std::fprintf(f, ",");
                std::memcpy(b, &im, 8);
                for (int i = 0; i < 8; i++) std::fprintf(f, "%02x", b[i]);
                std::fprintf(f, " ");
            }
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }
    return out;
}

std::vector<Cplx> flatten(const Segment& segment, double tolerance) {
    std::vector<Cplx> out;
    if (segment.is_line()) {
        out.push_back(segment.end);
        return out;
    }
    double t = 0.0;
    Cplx start = segment.start;
    double step = 1.0;
    while (t < 1) {
        double stop = std::min(1.0, t + step);
        if (stop <= t) throw std::runtime_error("Tolerance below numeric precision");
        Cplx end = stop == 1 ? segment.end : segment.point(stop);
        Cplx chord = end - start;
        double error = 0;
        for (double fraction : {0.25, 0.5, 0.75}) {
            Cplx offset = segment.point(t + (stop - t) * fraction) - start;
            double u = 0;
            if (std::abs(chord) > 0) {
                // The division flavor depends on the segment type: arc point()
                // results are numpy-typed (rot_matrix infects them), so arcs hit
                // numpy complex division (reciprocal multiplication). Bezier
                // point() results are pure python complex - CPython division
                // (_Py_c_quot branching, which std::complex does NOT match).
                double proj = segment.is_arc() ? numpy_cdiv(offset, chord).real()
                                               : python_cdiv(offset, chord).real();
                u = std::min(1.0, std::max(0.0, proj));
            }
            // abs(): numpy scalar abs AND python abs(complex) both reduce to the
            // fdlibm/UCRT hypot - exactly what std::hypot computes on this
            // toolchain (verified 500/500 both). numpy ARRAY abs is the simd
            // scaling+fma flavor - do not confuse them. math.hypot is yet
            // another flavor (correctly rounded since python 3.14).
            Cplx residual = offset - numpy_smul(u, chord);
            error = std::max(error, std::hypot(residual.real(), residual.imag()));
            if (std::getenv("GR_CPPTRACE")) {
                auto hb = [](double v) {
                    unsigned char b[8];
                    memcpy(b, &v, 8);
                    char buf[24];
                    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
                    return std::string(buf);
                };
                double mag = std::hypot(residual.real(), residual.imag());
                fprintf(stderr, "frac%g arg|%s offre|%s offim|%s u|%s resre|%s resim|%s mag|%s chordre|%s chordim|%s\n",
                        fraction, hb(t + (stop - t) * fraction).c_str(), hb(offset.real()).c_str(),
                        hb(offset.imag()).c_str(), hb(u).c_str(), hb(residual.real()).c_str(),
                        hb(residual.imag()).c_str(), hb(mag).c_str(), hb(chord.real()).c_str(),
                        hb(chord.imag()).c_str());
            }
        }
        if (std::getenv("GR_CPPTRACE")) {
            auto hb = [](double v) {
                unsigned char b[8];
                memcpy(b, &v, 8);
                char buf[24];
                snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                         b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
                return std::string(buf);
            };
            if (t == 0.0)
                fprintf(stderr, "segstart startre|%s startim|%s endre|%s endim|%s type|%s tol|%s\n",
                        hb(segment.start.real()).c_str(), hb(segment.start.imag()).c_str(),
                        hb(segment.end.real()).c_str(), hb(segment.end.imag()).c_str(),
                        segment.is_arc() ? "Arc" : "Other", hb(tolerance).c_str());
        }
        if (std::getenv("GR_CPPTRACE")) {
            auto hb = [](double v) {
                unsigned char b[8];
                memcpy(b, &v, 8);
                char buf[24];
                snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                         b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
                return std::string(buf);
            };
            static int traceit = 0;
            fprintf(stderr, "%s it%d t|%s stop|%s err|%s endre|%s endim|%s tol|%s\n",
                    segment.is_arc() ? "Arc" : "Other", traceit++, hb(t).c_str(), hb(stop).c_str(),
                    hb(error).c_str(), hb(end.real()).c_str(), hb(end.imag()).c_str(), hb(tolerance).c_str());
        }
        step = (stop - t) * std::min(2.0, error ? 0.96 * std::pow(tolerance / error, 0.5) : 2.0);
        if (error <= tolerance) {
            out.push_back(end);
            t = stop;
            start = end;
        }
    }
    return out;
}

std::vector<Piece> stroke_pieces(const Element& node, double tolerance) {
    std::vector<Piece> out;
    double radius = std::stod(strip_px(node.get("stroke-width", "1"))) / 2;
    std::string cap = node.get("stroke-linecap", "butt");
    std::string svg = SVGNS;
    if (node.tag == svg + "rect") {
        auto number = [&](const std::string& key) { return std::stod(strip_px(node.get(key, "0"))); };
        double x = number("x"), y = number("y"), w = number("width"), h = number("height");
        double rx = std::min(w / 2, number(node.has("rx") ? "rx" : "ry"));
        double ry = std::min(h / 2, number(node.has("ry") ? "ry" : "rx"));
        if (rx <= EPS && ry <= EPS && w > 0 && h > 0) {
            double outer_x = x - radius, outer_y = y - radius;
            double outer_w = w + 2 * radius;
            out.push_back({"square", Cplx(outer_x, outer_y), outer_w, Cplx(0, 2 * radius)});
            out.push_back({"square", Cplx(outer_x, y + h - radius), outer_w, Cplx(0, 2 * radius)});
            if (h > 2 * radius) {
                out.push_back({"square", Cplx(outer_x, y + radius), 2 * radius, Cplx(0, h - 2 * radius)});
                out.push_back({"square", Cplx(x + w - radius, y + radius), 2 * radius, Cplx(0, h - 2 * radius)});
            }
            return out;
        }
        throw std::runtime_error("Rounded rectangle stroke");
    }
    if (node.tag == svg + "circle" || node.tag == svg + "ellipse") {
        auto number = [&](const std::string& key) { return std::stod(strip_px(node.get(key, "0"))); };
        Cplx center(number("cx"), number("cy"));
        double rx = node.tag == svg + "circle" ? number("r") : number("rx");
        double ry = node.tag == svg + "circle" ? rx : number("ry");
        if (std::abs(rx - ry) > EPS) throw std::runtime_error("Elliptical stroke");
        double outer = rx + radius;
        double inner = std::max(0.0, rx - radius);
        if (inner <= EPS) {
            out.push_back({"full-circle", center - outer * (1.0 + Cplx(0, 1)), 2 * outer, Cplx(0, 2 * outer)});
            return out;
        }
        double current = outer;
        int emitted = 0;
        while (current > inner + EPS && emitted < 64) {
            double ring_outer = current * 0.9 >= inner - EPS ? current : inner / 0.9;
            std::array<std::pair<Cplx, Cplx>, 4> axes = {{
                {ring_outer, Cplx(0, ring_outer)},
                {Cplx(0, ring_outer), -ring_outer},
                {-ring_outer, Cplx(0, -ring_outer)},
                {Cplx(0, -ring_outer), ring_outer},
            }};
            for (auto [x, y] : axes)
                out.push_back({"quarter-circle-outline", center + x + y, -x, -y});
            ++emitted;
            if (ring_outer != current) break;
            current *= 0.9;
        }
        return out;
    }
    std::vector<SegmentPtr> segments;
    if (node.tag == svg + "line") {
        double x1 = std::stod(strip_px(node.get("x1", "0")));
        double y1 = std::stod(strip_px(node.get("y1", "0")));
        double x2 = std::stod(strip_px(node.get("x2", "0")));
        double y2 = std::stod(strip_px(node.get("y2", "0")));
        auto seg = std::make_shared<LineSeg>();
        seg->start = Cplx(x1, y1);
        seg->end = Cplx(x2, y2);
        segments.push_back(seg);
    } else if (node.tag == svg + "path") {
        segments = parse_path(node.get("d", ""));
        if (continuous_subpaths(segments).size() != 1) throw std::runtime_error("Multiple centerlines");
    } else {
        throw std::runtime_error("Unsupported stroke geometry");
    }
    if (radius <= 0 || segments.empty()) return out;
    if (segments.size() == 1 && segments[0]->is_arc()) {
        const ArcSeg& arc = *std::static_pointer_cast<ArcSeg>(segments[0]);
        if (std::abs(arc.radius.real() - arc.radius.imag()) < EPS && std::abs(std::abs(arc.delta) - 90) < EPS &&
            std::abs(arc.radius.real() - 19 * radius) < EPS && cap != "square") {
            Cplx x = (arc.center - arc.start) * (20.0 / 19);
            Cplx y = (arc.center - arc.end) * (20.0 / 19);
            out.push_back({"quarter-circle-outline", arc.center - x - y, x, y});
            if (cap == "round") {
                for (Cplx p : {arc.start, arc.end})
                    out.push_back({"full-circle", p - radius * (1.0 + Cplx(0, 1)), 2 * radius, Cplx(0, 2 * radius)});
            }
            return out;
        }
    }
    bool closed = segments.front()->start == segments.back()->end;
    if (node.get("stroke-linejoin") != "round") {
        size_t begin = closed ? 0 : 1;
        for (size_t i = begin; i < segments.size(); ++i) {
            if (std::abs(unit_tangent(*segments[(i + segments.size() - 1) % segments.size()], 1) -
                         unit_tangent(*segments[i], 0)) > 1e-6)
                throw std::runtime_error("Non-round corner");
        }
    }
    std::vector<Cplx> points = {segments[0]->start};
    for (const auto& s : segments) {
        auto flat = flatten(*s, std::min(tolerance, radius * 0.01));
        points.insert(points.end(), flat.begin(), flat.end());
    }
    for (size_t i = 0; i + 1 < points.size(); ++i) {
        Cplx a = points[i], b = points[i + 1];
        if (a == b) continue;
        Cplx along = radius * (b - a) / std::abs(b - a);
        Cplx normal = along * Cplx(0, 1);
        Cplx start = (cap == "square" && !closed && i == 0) ? a - along : a;
        Cplx end = (cap == "square" && !closed && i + 2 == points.size()) ? b + along : b;
        out.push_back({"square", start - normal, end - start, 2.0 * normal});
    }
    std::vector<Cplx> dots;
    if (closed) dots.assign(points.begin(), points.end() - 1);
    else if (cap == "round") dots = points;
    else if (points.size() > 2) dots.assign(points.begin() + 1, points.end() - 1);
    for (Cplx p : dots)
        out.push_back({"full-circle", p - radius * (1.0 + Cplx(0, 1)), 2 * radius, Cplx(0, 2 * radius)});
    return out;
}

std::vector<Piece> rounded_rect(Cplx origin, double w, double h, double rx, double ry) {
    std::vector<Piece> out;
    if (w > 2 * rx) out.push_back({"square", origin + rx, w - 2 * rx, Cplx(0, h)});
    if (h > 2 * ry) out.push_back({"square", origin + Cplx(0, ry), w, Cplx(0, h - 2 * ry)});
    for (double side : {1.0, -1.0}) {
        Cplx edge = origin + (side == 1 ? Cplx(0, 0) : Cplx(w, 0));
        // python uses complex multiplication (ry*1j / -ry*1j); the full complex
        // product propagates signed zeros into the real part, which affects
        // exact serialization - mirror it rather than constructing directly
        out.push_back({"quarter-circle", edge, side * rx, Cplx(ry, 0) * Cplx(0, 1)});
        out.push_back(
            {"quarter-circle", edge + Cplx(h, 0) * Cplx(0, 1), side * rx, Cplx(-ry, 0) * Cplx(0, 1)});
    }
    return out;
}

static void bands_probe_hex(std::string& buf, double v) {
    unsigned char b[8];
    memcpy(b, &v, 8);
    char tmp[24];
    snprintf(tmp, sizeof tmp, "%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    buf = tmp;
}

std::vector<Piece> bands(const std::vector<std::vector<Cplx>>& contours, bool evenodd, bool no_shear) {
    GR_PROF_SCOPE("bands");
    static int bands_idx = 0;
    const bool probe = std::getenv("GR_VF_BANDS") != nullptr;
    int probe_i = bands_idx;
    if (probe) {
        int ci = 0;
        fprintf(stderr, "bands%d ncontours=%zu evenodd=%s no_shear=%s\n", probe_i, contours.size(),
                evenodd ? "True" : "False", no_shear ? "True" : "False");
        for (const auto& c : contours) {
            fprintf(stderr, "bands%d_c%d npts=%zu\n", probe_i, ci, c.size());
            for (size_t j = 0; j < c.size(); ++j) {
                std::string hr, hi;
                bands_probe_hex(hr, c[j].real());
                bands_probe_hex(hi, c[j].imag());
                fprintf(stderr, "bands%d_c%d_pt%zu|%s|%s\n", probe_i, ci, j, hr.c_str(), hi.c_str());
            }
            ++ci;
        }
    }
    std::vector<Piece> out;
    std::vector<double> heights;
    for (const auto& loop : contours)
        for (Cplx p : loop) heights.push_back(p.imag());
    std::sort(heights.begin(), heights.end());
    heights.erase(std::unique(heights.begin(), heights.end()), heights.end());
    struct Edge {
        double lo, hi;
        Cplx a;
        double slope;
        int delta;
    };
    std::vector<Edge> edges;
    for (const auto& loop : contours)
        for (size_t i = 0; i < loop.size(); ++i) {
            Cplx a = loop[i], b = loop[(i + 1) % loop.size()];
            if (a.imag() != b.imag())
                edges.push_back({std::min(a.imag(), b.imag()), std::max(a.imag(), b.imag()), a,
                                 (b.real() - a.real()) / (b.imag() - a.imag()), b.imag() > a.imag() ? 1 : -1});
        }
    std::stable_sort(edges.begin(), edges.end(), [](const Edge& p, const Edge& q) { return p.lo > q.lo; });
    std::vector<Edge> active;
    for (size_t hi = 0; hi + 1 < heights.size(); ++hi) {
        double y = heights[hi], z = heights[hi + 1];
        std::vector<Edge> kept;
        for (const auto& e : active)
            if (e.hi > y) kept.push_back(e);
        active = kept;
        while (!edges.empty() && edges.back().lo <= y) {
            active.push_back(edges.back());
            edges.pop_back();
        }
        std::vector<std::tuple<double, double, int>> spans;
        for (const auto& e : active) {
            double x = e.a.real() + (y - e.a.imag()) * e.slope;
            spans.emplace_back(x, x + (z - y) * e.slope, e.delta);
        }
        std::sort(spans.begin(), spans.end());
        long long winding = 0;
        double previous = -1e300;
        double left = 0, bottom = 0;
        for (auto [x, u, delta] : spans) {
            if (u < previous - EPS) throw std::runtime_error("Crossing edges");
            previous = u;
            long long old = winding;
            winding = evenodd ? (winding + delta) % 2 : winding + delta;
            // python: (winding+delta) % 2 can be negative for negative delta in C++;
            // python modulo is always non-negative - adjust:
            if (evenodd) {
                winding = old + delta;
                winding = ((winding % 2) + 2) % 2;
            }
            if (!old) {
                left = x;
                bottom = u;
            } else if (!winding) {
                Cplx a(x, y), b(left, y);
                // python: a, b = complex(left, y), complex(x, y) - careful order
                a = Cplx(left, y);
                b = Cplx(x, y);
                Cplx c(u, z), d(bottom, z);
                if (std::abs(a + c - b - d) < EPS && (!no_shear || std::abs(left - bottom) < EPS)) {
                    if (x - left > EPS) out.push_back({"square", a, b - a, d - a});
                } else {
                    if (x - left > EPS) {
                        auto s = slopes(a, b, d, no_shear);
                        out.insert(out.end(), s.begin(), s.end());
                    }
                    if (u - bottom > EPS) {
                        auto s = slopes(b, c, d, no_shear);
                        out.insert(out.end(), s.begin(), s.end());
                    }
                }
            }
        }
    }
    if (probe) {
        ++bands_idx;
        fprintf(stderr, "bands%d nout=%zu\n", probe_i, out.size());
        for (size_t j = 0; j < out.size(); ++j) {
            const auto& pc = out[j];
            std::string hr, hi, xr, xi, yr, yi;
            bands_probe_hex(hr, pc.origin.real());
            bands_probe_hex(hi, pc.origin.imag());
            bands_probe_hex(xr, pc.x.real());
            bands_probe_hex(xi, pc.x.imag());
            bands_probe_hex(yr, pc.y.real());
            bands_probe_hex(yi, pc.y.imag());
            fprintf(stderr, "bands%d_out%zu|%s|%s|%s|%s|%s|%s|%s\n", probe_i, j, pc.name.c_str(),
                    hr.c_str(), hi.c_str(), xr.c_str(), xi.c_str(), yr.c_str(), yi.c_str());
        }
    }
    return out;
}

}  // namespace gr::vf
