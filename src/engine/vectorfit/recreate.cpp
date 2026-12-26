// Port of recreate.py's pieces/build/recreate orchestration.

#include "vectorfit/recreate.hpp"
#include "vectorfit/svg_normalize.hpp"

#include "core/profile.hpp"
#include "exact/geos_bind.hpp"
#include "vectorfit/fit/contour_fit.hpp"
#include "vectorfit/scene/embedded_shapes.hpp"
#include "vectorfit/fit/overlap_fit.hpp"
#include "vectorfit/fit/region_fit.hpp"
#include "vectorfit/fit/shape_fit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <set>
#include <stdexcept>

namespace gr::vf {

namespace {

constexpr double EPS = 1e-9;
constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";
constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

const std::set<std::string> GRADIENT_PRIMITIVES = {
    "full-circle-radial-gradient", "quarter-circle-radial-gradient", "square-linear-gradient",
    "eighth-circle-radial-gradient", "arctan-half-sector-radial-gradient"};

std::string strip_px(const std::string& s) {
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "px") == 0) return s.substr(0, s.size() - 2);
    return s;
}

std::string strip_ns(const std::string& tag) {
    auto pos = tag.rfind('}');
    return pos == std::string::npos ? tag : tag.substr(pos + 1);
}

// parse_points: strict pairing of coordinate regex matches
std::vector<std::pair<double, double>> parse_points(const std::string& value) {
    static const std::regex num(R"([-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?)");
    std::vector<double> coords;
    for (std::sregex_iterator it(value.begin(), value.end(), num), end; it != end; ++it)
        coords.push_back(std::stod(it->str()));
    if (coords.size() % 2) throw std::runtime_error("Odd number of polygon coordinates");
    std::vector<std::pair<double, double>> out;
    for (size_t i = 0; i + 1 < coords.size(); i += 2) out.emplace_back(coords[i], coords[i + 1]);
    return out;
}

}  // namespace

ElementPtr primitive_definition(const std::string& name) {
    const std::string* data = embedded_shape(name);
    if (!data) throw std::runtime_error("Unknown primitive: " + name);
    ElementPtr root = xml::parse(*data);
    std::string svg = SVGNS;
    if (!root->children.empty() && root->children[0]->tag == svg + "defs") {
        auto wrapper = std::make_shared<Element>();
        wrapper->tag = svg + "g";
        wrapper->set("id", name);
        std::string gradient_id = name + "-alpha";
        for (const auto& child : root->children[0]->children) {
            auto copied = child->deepcopy();
            if (copied->get("id") == "alpha") copied->set("id", gradient_id);
            wrapper->append(copied);
        }
        for (size_t i = 1; i < root->children.size(); ++i) {
            auto copied = root->children[i]->deepcopy();
            if (copied->get("fill") == "url(#alpha)") copied->set("fill", "url(#" + gradient_id + ")");
            wrapper->append(copied);
        }
        return wrapper;
    }
    ElementPtr shape = root->children.empty() ? root : root->children[0]->deepcopy();
    shape->set("id", name);
    return shape;
}


// canonical_ring: rotation-invariant key for an exactly duplicated flattened
// contour, scanning candidate start indices.
std::vector<std::pair<double, double>> canonical_ring(const std::vector<Cplx>& contour) {
    std::vector<std::pair<double, double>> key;
    key.reserve(contour.size());
    auto rnd = [](double v) { return std::round(v * 1e9) / 1e9; };
    for (Cplx p : contour) key.emplace_back(rnd(p.real()), rnd(p.imag()));
    if (key.empty()) return key;
    auto low = *std::min_element(key.begin(), key.end());
    size_t n = key.size();
    std::vector<std::pair<double, double>> best;
    bool have_best = false;
    for (size_t start = 0; start < n; ++start) {
        if (key[start] != low) continue;
        std::vector<std::pair<double, double>> rotated(n);
        for (size_t off = 0; off < n; ++off) rotated[off] = key[(start + off) % n];
        if (!have_best || rotated < best) {
            best = rotated;
            have_best = true;
        }
    }
    return best;
}

// arrangement_cover: boolean-resolve crossing contours into simple rings via
// GEOS arrangement noding, then cover them under evenodd interpretation.
std::vector<Piece> arrangement_cover(const std::vector<std::vector<Cplx>>& contours, bool evenodd,
                                     double tolerance, bool no_shear, bool opaque,
                                     bool curved_meshing) {
    auto rings = flatten_arrangement(contours, evenodd);
    if (opaque && !no_shear && curved_meshing) {
        // python protects only the curved_mesh call; fill_triangles and
        // region_cover failures propagate.
        std::optional<CurvedMeshResult> meshed;
        try {
            meshed = curved_mesh(rings, true, tolerance);
        } catch (const std::runtime_error&) {
        }
        if (meshed) {
            std::vector<Piece> curves = meshed->curves;
            auto fill = fill_triangles(meshed->triangles, no_shear, opaque, rings);
            curves.insert(curves.end(), fill.begin(), fill.end());
            return region_cover(rings, curves, tolerance, true, nullptr);
        }
    }
    return bands(rings, true, no_shear);
}

// contour_families: partition subpaths into independently fittable nested
// families (union-find over crossing/nesting coupling). Nullopt when the
// partition is unavailable (python returns None).
std::optional<std::vector<std::vector<int>>> contour_families(std::vector<Path>& paths,
                                                              double tolerance) {
    if (paths.size() > 64) return std::nullopt;
    std::vector<std::vector<Cplx>> contours;
    std::vector<int> signs;
    for (auto& path : paths) {
        std::vector<Cplx> points = {path.start()};
        for (const auto& s : path.segments) {
            auto flat = flatten(*s, tolerance);
            points.insert(points.end(), flat.begin(), flat.end());
        }
        if (points.size() < 3) return std::nullopt;
        contours.push_back(points);
        signs.push_back(area(points) > 0 ? 1 : -1);
    }
    size_t n = paths.size();
    std::vector<int> parent(n);
    for (size_t i = 0; i < n; ++i) parent[i] = (int)i;
    std::function<int(int)> find = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto merge = [&](int a, int b) { parent[find(a)] = find(b); };

    // Boundary crossings are the exact witness of partial overlap.
    std::vector<gr::geos::Geom> linestorage;
    std::vector<gr::geos::GeometryPtr> lines;
    std::vector<bool> simple;
    for (const auto& contour : contours) {
        std::vector<std::pair<double, double>> ring;
        ring.reserve(contour.size() + 1);
        for (Cplx p : contour) ring.emplace_back(p.real(), p.imag());
        ring.push_back(ring.front());  // python appends unconditionally
        linestorage.push_back(gr::geos::create_linestring(ring));
        lines.push_back(linestorage.back().get());
        simple.push_back(gr::geos::is_simple(lines.back()));
    }
    // Several spread winding probes per direction.
    std::vector<std::vector<Cplx>> probes;
    for (const auto& c : contours) {
        std::vector<Cplx> pr;
        size_t step = std::max<size_t>(1, c.size() / 7);
        for (size_t pi = 0; pi < c.size() && pr.size() < 7; pi += step) pr.push_back(c[pi]);
        probes.push_back(pr);
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < i; ++j) {
            gr::geos::Geom shared = gr::geos::intersection(lines[i], lines[j]);
            double shared_len = shared ? gr::geos::length(shared.get()) : 0.0;
            if (gr::geos::crosses(lines[i], lines[j]) || gr::geos::overlaps(lines[i], lines[j]) ||
                shared_len > 0) {
                if (signs[i] != signs[j] || !simple[i] || !simple[j]) merge((int)i, (int)j);
                continue;
            }
            Edges ei = segments({contours[i]});
            Edges ej = segments({contours[j]});
            auto count_j = winding(probes[j], ei);
            auto count_i = winding(probes[i], ej);
            bool any = false;
            for (int c : count_j)
                if (c != 0) any = true;
            for (int c : count_i)
                if (c != 0) any = true;
            if (any) merge((int)i, (int)j);
        }
    }
    std::map<int, std::vector<int>> families;
    for (size_t i = 0; i < n; ++i) families[find((int)i)].push_back((int)i);
    std::vector<std::vector<int>> out;
    for (auto& kv : families) out.push_back(kv.second);
    std::sort(out.begin(), out.end(), [](const std::vector<int>& a, const std::vector<int>& b) {
        return a[0] < b[0];
    });
    return out;
}

// contour_group_pieces: fit one crossing-free family of nested subpaths as a unit.
std::vector<Piece> contour_group_pieces(std::vector<Path> paths, double tolerance, bool no_shear,
                                        const std::string& rule, bool opaque, double detail_factor,
                                        bool curved_meshing) {
    std::vector<std::vector<Cplx>> contours;
    for (auto& p : paths) {
        std::vector<Cplx> contour = {p.start()};
        for (const auto& s : p.segments) {
            auto flat = flatten(*s, tolerance);
            contour.insert(contour.end(), flat.begin(), flat.end());
        }
        contours.push_back(contour);
    }
    if (std::getenv("GR_VF_CG")) {
        auto hb = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        for (size_t ci = 0; ci < contours.size(); ++ci) {
            fprintf(stderr, "cgroup nin=%zu\n", contours[ci].size());
            for (size_t i = 0; i < contours[ci].size(); ++i)
                fprintf(stderr, "cg%zu_p%zu|%s|%s\n", ci, i,
                        hb(contours[ci][i].real()).c_str(), hb(contours[ci][i].imag()).c_str());
        }
    }
    // Exactly duplicated same-orientation contours are inert under nonzero
    // filling; winding probes cannot recognize them, so drop them explicitly.
    {
        std::set<int> orientations;
        for (const auto& c : contours) orientations.insert(area(c) > 0 ? 1 : -1);
        if (contours.size() > 1 && rule != "evenodd" && orientations.size() == 1) {
            std::set<std::vector<std::pair<double, double>>> seen;
            std::vector<size_t> keep;
            for (size_t index = 0; index < contours.size(); ++index) {
                auto key = canonical_ring(contours[index]);
                if (!seen.count(key)) {
                    seen.insert(key);
                    keep.push_back(index);
                }
            }
            std::vector<std::vector<Cplx>> kept_contours;
            std::vector<Path> kept_paths;
            for (size_t index : keep) {
                kept_contours.push_back(contours[index]);
                kept_paths.push_back(paths[index]);
            }
            contours = kept_contours;
            paths = kept_paths;
        }
    }
    bool has_curves = false;
    for (auto& p : paths)
        for (const auto& s : p.segments)
            if (!s->is_line()) has_curves = true;
    // Stroke outlines produced by vector expansion are densely sampled
    // polygons; treat those as curved vector contours as well.
    size_t total_pts = 0;
    bool any_long = false;
    for (const auto& c : contours) {
        total_pts += c.size();
        if (c.size() > 12) any_long = true;
    }
    bool dense_contours = total_pts > 48 && any_long;
    std::vector<Piece> out;
    if (opaque && !no_shear && (has_curves || dense_contours)) {
        std::vector<Piece> seeds;
        bool have_seeds = false;
        std::vector<std::vector<Cplx>> detail;
        std::vector<std::vector<Cplx>>* detail_ptr = nullptr;
        if (paths.size() == 2) {
            bool len_ok = true;
            for (const auto& c : contours)
                if (c.size() < 10 || c.size() > 256) len_ok = false;
            if (len_ok) {
                std::vector<std::vector<Cplx>> fine;
                for (auto& p : paths) {
                    std::vector<Cplx> contour = {p.start()};
                    for (const auto& s : p.segments) {
                        auto flat = flatten(*s, tolerance * detail_factor);
                        contour.insert(contour.end(), flat.begin(), flat.end());
                    }
                    fine.push_back(contour);
                }
                auto cover = ring_cover(fine, rule == "evenodd", tolerance);
                // python: if cover - an empty cover is falsy and falls through
                if (cover && !cover->empty()) {
                    out.insert(out.end(), cover->begin(), cover->end());
                    return out;
                }
                detail = fine;
                detail_ptr = &detail;
                auto prot = ring_cover_protruding(fine, rule == "evenodd", tolerance);
                if (prot && !prot->empty()) {
                    seeds = *prot;
                    have_seeds = true;
                }
            }
        } else if (paths.size() > 2) {
            for (auto& p : paths) {
                std::vector<Cplx> contour = {p.start()};
                for (const auto& s : p.segments) {
                    auto flat = flatten(*s, tolerance * detail_factor);
                    contour.insert(contour.end(), flat.begin(), flat.end());
                }
                detail.push_back(contour);
            }
            detail_ptr = &detail;
        }
        // python protects only effective_fill_contours/curved_mesh; the
        // fill_triangles/region_cover tail propagates failures.
        bool evenodd = rule == "evenodd";
        std::optional<CurvedMeshResult> meshed;
        std::vector<std::vector<Cplx>> mesh_contours;
        std::vector<std::vector<Cplx>> mesh_detail;
        try {
            mesh_contours = effective_fill_contours(contours, evenodd);
            if (detail_ptr) mesh_detail = effective_fill_contours(detail, evenodd);
            meshed = curved_mesh(mesh_contours, evenodd, tolerance, mesh_detail);
        } catch (const std::runtime_error&) {
        }
        if (meshed) {
            std::vector<Piece> curves = meshed->curves;
            auto fill = fill_triangles(meshed->triangles, no_shear, opaque, contours);
            curves.insert(curves.end(), fill.begin(), fill.end());
            // Ring pieces do not cover the protrusions, but the mesh triangles
            // do: seeded together the cover stays complete.
            if (have_seeds) curves.insert(curves.end(), seeds.begin(), seeds.end());
            const std::vector<std::vector<Cplx>>* mesh_detail_ptr = detail_ptr ? &mesh_detail : nullptr;
            return region_cover(mesh_contours, curves, tolerance, evenodd, mesh_detail_ptr);
        }
    }
    // bands() yields lazily in python, so a mid-stream crossing failure there
    // would leave partial output; the rescue covers the whole region instead.
    try {
        return bands(contours, rule == "evenodd", no_shear);
    } catch (const std::runtime_error&) {
        // Overlapping or self-crossing subpaths defeat both the curved mesher
        // and the sweep. Resample below the mesh tolerance: arrangement rings
        // are polylines, so linearization itself would cap boundary accuracy.
        std::vector<std::vector<Cplx>> fine;
        for (auto& p : paths) {
            std::vector<Cplx> contour = {p.start()};
            for (const auto& s : p.segments) {
                auto flat = flatten(*s, tolerance * 0.5);
                contour.insert(contour.end(), flat.begin(), flat.end());
            }
            fine.push_back(contour);
        }
        return arrangement_cover(fine, rule == "evenodd", tolerance, no_shear, opaque,
                                 curved_meshing);
    }
}

std::vector<Piece> polygon_pieces(std::vector<Cplx>& points, double tolerance, bool no_shear,
                                  const std::string& rule, bool opaque, bool curved_meshing = true,
                                  const std::vector<std::vector<Cplx>>& validation_contours = {}) {
    GR_PROF_SCOPE("polygon_pieces");
    std::vector<Piece> out;
    if (points.size() > 3 &&
        std::abs(points.back() - points.front()) <=
            std::min({tolerance * 0.01, std::abs(points[1] - points[0]) * 0.001,
                      std::abs(points[points.size() - 2] - points.back()) * 0.001}))
        points.pop_back();
    if (points.size() > 256) {
        // The 256-vertex bypass predates exact constrained meshing: dense
        // single contours can now curve-fit like any nested family.
        if (opaque && !no_shear && curved_meshing) {
            std::vector<Piece> mesh_parts;
            try {
                auto result = curved_mesh({points}, rule == "evenodd", tolerance, validation_contours);
                mesh_parts = result.curves;
                auto fill = fill_triangles(result.triangles, no_shear, opaque, {points});
                mesh_parts.insert(mesh_parts.end(), fill.begin(), fill.end());
            } catch (const std::runtime_error&) {
                mesh_parts.clear();
            }
            if (!mesh_parts.empty())
                return region_cover({points}, mesh_parts, tolerance, rule == "evenodd",
                                    validation_contours.empty() ? nullptr : &validation_contours);
        }
        try {
            return bands({points}, rule == "evenodd", no_shear);
        } catch (const std::runtime_error&) {
            return arrangement_cover({points}, rule == "evenodd", tolerance, no_shear, opaque,
                                     curved_meshing);
        }
    }
    if (points.size() == 4) {
        Cplx a = points[0], b = points[1], c = points[2], d = points[3];
        if (std::abs(a + c - b - d) < EPS &&
            (!no_shear || std::abs((std::conj(b - a) * (d - a)).real()) < EPS)) {
            out.push_back({"square", a, b - a, d - a});
            return out;
        }
    }
    auto fit = fit_contour(points, tolerance, no_shear);
    if (fit) {
        out.push_back(*fit);
        return out;
    }
    if (!no_shear && points.size() >= 6) {
        std::vector<Piece> mesh_parts, cap_parts, plain_parts;
        bool have_mesh = false, have_cap = false, have_plain = false;
        if (opaque && curved_meshing) {
            try {
                auto result = curved_mesh({points}, rule == "evenodd", tolerance, validation_contours);
                mesh_parts = result.curves;
                auto fill = fill_triangles(result.triangles, no_shear, opaque, {points});
                mesh_parts.insert(mesh_parts.end(), fill.begin(), fill.end());
                have_mesh = true;
            } catch (const std::runtime_error&) {
            }
        }
        auto [caps, remainder] = fit_caps(points, tolerance, opaque);
        if (!caps.empty()) {
            try {
                auto triangles = triangulate(remainder);
                cap_parts = caps;
                auto fill = fill_triangles(triangles, no_shear, opaque, {points});
                cap_parts.insert(cap_parts.end(), fill.begin(), fill.end());
                have_cap = true;
            } catch (const std::runtime_error&) {
            }
        }
        try {
            auto triangles = triangulate(points);
            plain_parts = fill_triangles(triangles, no_shear, opaque, {points});
            have_plain = true;
        } catch (const std::runtime_error&) {
        }
        if (have_mesh && (have_cap || have_plain)) {
            bool any_curved = false;
            for (const auto& piece : mesh_parts)
                if (piece.name == "quarter-circle" || piece.name == "quarter-circle-outline" ||
                    piece.name == "full-circle")
                    any_curved = true;
            if (!any_curved) have_mesh = false;
        }
        // python: options = [o for o in (mesh, cap, plain) if o] - empty lists
        // are falsy; min() keys on (len, option is not mesh), mesh first.
        struct Option {
            const std::vector<Piece>* parts;
            bool is_mesh;
        };
        std::vector<Option> options;
        if (have_mesh && !mesh_parts.empty()) options.push_back({&mesh_parts, true});
        if (have_cap && !cap_parts.empty()) options.push_back({&cap_parts, false});
        if (have_plain && !plain_parts.empty()) options.push_back({&plain_parts, false});
        if (std::getenv("GR_VF_CAND")) {
            auto hexbits = [](double v) {
                unsigned char b[8];
                memcpy(b, &v, 8);
                char buf[24];
                snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                         b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
                return std::string(buf);
            };
            auto dump = [&](const char* tag, const std::vector<Piece>& parts, bool have) {
                if (!have || parts.empty()) {
                    fprintf(stderr, "cand %s none\n", tag);
                    return;
                }
                fprintf(stderr, "cand %s n=%zu\n", tag, parts.size());
                for (const auto& p : parts)
                    fprintf(stderr, "candp %s|%s|%s|%s|%s|%s|%s|%s\n", tag, p.name.c_str(),
                            hexbits(p.origin.real()).c_str(), hexbits(p.origin.imag()).c_str(),
                            hexbits(p.x.real()).c_str(), hexbits(p.x.imag()).c_str(),
                            hexbits(p.y.real()).c_str(), hexbits(p.y.imag()).c_str());
            };
            dump("mesh", mesh_parts, have_mesh);
            dump("cap", cap_parts, have_cap);
            dump("plain", plain_parts, have_plain);
        }
        if (!options.empty()) {
            const Option* best = &options[0];
            for (const auto& opt : options) {
                size_t best_len = best->parts->size(), opt_len = opt.parts->size();
                bool best_not_mesh = !best->is_mesh, opt_not_mesh = !opt.is_mesh;
                if (opt_len < best_len || (opt_len == best_len && opt_not_mesh < best_not_mesh))
                    best = &opt;
            }
            return *best->parts;
        }
    }
    try {
        auto triangles = triangulate(points);
        return fill_triangles(triangles, no_shear, opaque, {points});
    } catch (const std::runtime_error&) {
        return arrangement_cover({points}, rule == "evenodd", tolerance, no_shear, opaque,
                                 curved_meshing);
    }
}

std::vector<Piece> path_pieces(Path& path, double tolerance, bool no_shear, const std::string& rule,
                               bool opaque, double detail_factor, bool curved_meshing = true) {
    if (std::getenv("GR_VF_CG")) {
        auto hb = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        std::vector<Cplx> pts = {path.start()};
        for (const auto& s2 : path.segments) {
            auto fl = flatten(*s2, tolerance);
            pts.insert(pts.end(), fl.begin(), fl.end());
        }
        fprintf(stderr, "ppath nin=%zu\n", pts.size());
        for (size_t i = 0; i < pts.size(); ++i)
            fprintf(stderr, "pp%zu|%s|%s\n", i, hb(pts[i].real()).c_str(), hb(pts[i].imag()).c_str());
    }

    std::vector<Piece> out;
    if (path.isclosed()) {
        std::vector<const ArcSeg*> arcs;
        for (const auto& s : path.segments)
            if (s->is_arc()) arcs.push_back(std::static_pointer_cast<ArcSeg>(s).get());
        if (arcs.size() == path.segments.size() && !arcs.empty()) {
            const ArcSeg* first = arcs[0];
            double total_delta = 0;
            bool same = true;
            for (const ArcSeg* a : arcs) {
                total_delta += a->delta;
                if (std::abs(a->center - first->center) >= EPS || std::abs(a->radius - first->radius) >= EPS ||
                    a->rotation != first->rotation)
                    same = false;
            }
            if (std::abs(std::abs(total_delta) - 360) < EPS && same) {
                Cplx axis = arc_rot_matrix(*first);
                Cplx x = first->radius.real() * axis;
                Cplx y = first->radius.imag() * axis * Cplx(0, 1);
                out.push_back({"full-circle", first->center - x - y, 2.0 * x, 2.0 * y});
                return out;
            }
        }
        if (arcs.size() == 1 && path.segments.size() == 3) {
            const ArcSeg* arc = arcs[0];
            Cplx center = arc->center;
            bool lines_to_center = true;
            for (const auto& s : path.segments) {
                if (s.get() == static_cast<const Segment*>(arc)) continue;
                if (!s->is_line() ||
                    std::min(std::abs(s->start - center), std::abs(s->end - center)) >= EPS)
                    lines_to_center = false;
            }
            if (std::abs(std::abs(arc->delta) - 90) < EPS && lines_to_center) {
                out.push_back({"quarter-circle", arc->start + arc->end - center, center - arc->start,
                               center - arc->end});
                return out;
            }
        }
    }
    size_t lines = 0;
    for (const auto& s : path.segments)
        if (s->is_line()) ++lines;
    if (lines <= 4 && lines < path.segments.size() && path.segments.size() <= 32) {
        std::vector<Cplx> boundary;
        for (const auto& s : path.segments) {
            int n = s->is_line() ? 1 : 32;
            for (int i = 0; i < n; ++i) boundary.push_back(s->point((double)i / n));
        }
        if (std::abs(path.end() - path.start()) > EPS) boundary.push_back(path.end());
        auto fit = fit_contour(boundary, tolerance, no_shear);
        if (fit) {
            out.push_back(*fit);
            return out;
        }
    }
    std::vector<Cplx> points = {path.start()};
    for (const auto& segment : path.segments) {
        auto flat = flatten(*segment, tolerance);
        points.insert(points.end(), flat.begin(), flat.end());
    }
    if (std::getenv("GR_VF_FLAT")) {
        static int flat_index = 0;
        auto hexbits = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        fprintf(stderr, "flat%d len=%zu\n", flat_index++, points.size());
        for (size_t i = 0; i < points.size(); ++i)
            fprintf(stderr, "p%d|%s|%s\n", (int)i, hexbits(points[i].real()).c_str(),
                    hexbits(points[i].imag()).c_str());
    }
    std::vector<std::vector<Cplx>> det;
    bool have_detail = false;
    if (opaque && !no_shear) {
        std::vector<Cplx> detail = {path.start()};
        for (const auto& segment : path.segments) {
            auto flat = flatten(*segment, tolerance * detail_factor);
            detail.insert(detail.end(), flat.begin(), flat.end());
        }
        det = {detail};
        have_detail = true;
    }
    auto parts = polygon_pieces(points, tolerance, no_shear, rule, opaque, curved_meshing,
                                have_detail ? det : std::vector<std::vector<Cplx>>{});
    if (std::getenv("GR_VF_PP")) {
        static int pp_index = 0;
        auto hexbits = [](double v) {
            unsigned char b[8];
            memcpy(b, &v, 8);
            char buf[24];
            snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                     b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            return std::string(buf);
        };
        int si = pp_index++;
        fprintf(stderr, "pp%d nparts=%zu\n", si, parts.size());
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto& p = parts[i];
            fprintf(stderr, "pp%d_%zu|%s|%s|%s|%s|%s|%s|%s\n", si, i, p.name.c_str(),
                    hexbits(p.origin.real()).c_str(), hexbits(p.origin.imag()).c_str(),
                    hexbits(p.x.real()).c_str(), hexbits(p.x.imag()).c_str(),
                    hexbits(p.y.real()).c_str(), hexbits(p.y.imag()).c_str());
        }
    }
    if (have_detail) {
        parts = region_cover({points}, parts, tolerance, rule == "evenodd", &det);
    }
    return parts;
}

std::vector<Piece> pieces(const Element& node, double tolerance, bool no_shear,
                          const std::string& rule, bool opaque, double detail_factor, bool curved_meshing = true) {
    std::vector<Piece> out;
    std::string svg = SVGNS;
    std::string tag = strip_ns(node.tag);
    auto number = [&](const std::string& key) { return std::stod(strip_px(node.get(key, "0"))); };

    if (tag == "rect") {
        Cplx origin(number("x"), number("y"));
        double w = number("width"), h = number("height");
        double rx = std::min(w / 2, number(node.has("rx") ? "rx" : "ry"));
        double ry = std::min(h / 2, number(node.has("ry") ? "ry" : "rx"));
        if (w <= 0 || h <= 0) return out;
        if (rx <= 0 || ry <= 0) {
            out.push_back({"square", origin, w, Cplx(0, h)});
        } else if (w == 2 * rx && h == 2 * ry) {
            out.push_back({"full-circle", origin, w, Cplx(0, h)});
        } else {
            return rounded_rect(origin, w, h, rx, ry);
        }
        return out;
    }
    if (tag == "circle" || tag == "ellipse") {
        Cplx center(number("cx"), number("cy"));
        double radius = number("r");
        double x = tag == "circle" ? radius : number("rx");
        double y = tag == "circle" ? radius : number("ry");
        out.push_back({"full-circle", center - x - Cplx(0, y), 2 * x, Cplx(0, 2 * y)});
        return out;
    }
    std::vector<Cplx> points;
    if (tag == "polygon" || tag == "polyline") {
        for (auto [x, y] : parse_points(node.get("points", ""))) points.emplace_back(x, y);
        return polygon_pieces(points, tolerance, no_shear, rule, opaque, curved_meshing);
    }
    if (tag != "path") throw std::runtime_error("Unsupported SVG element: " + tag);
    auto segments = parse_path(node.get("d", ""));
    if (segments.empty()) return out;
    Path whole;
    whole.segments = segments;
    auto paths = continuous_subpaths(segments);
    // SVG filling implicitly closes every subpath
    for (auto& subpath : paths) {
        if (!subpath.isclosed()) {
            auto close = std::make_shared<LineSeg>();
            close->start = subpath.end();
            close->end = subpath.start();
            subpath.append(close);
        }
    }
    if (paths.size() > 1 && paths.size() <= 256) {
        std::vector<std::array<double, 4>> boxes;
        for (auto& p : paths) boxes.push_back(p.bbox());
        bool disjoint = true;
        for (size_t i = 0; i < boxes.size() && disjoint; ++i)
            for (size_t j = 0; j < i; ++j) {
                double l = boxes[i][0], r = boxes[i][1], t = boxes[i][2], b = boxes[i][3];
                double x = boxes[j][0], u = boxes[j][1], y = boxes[j][2], v = boxes[j][3];
                if (!(r < x || u < l || b < y || v < t)) disjoint = false;
            }
        if (disjoint) {
            for (auto& p : paths) {
                auto sub = path_pieces(p, tolerance, no_shear, rule, opaque, detail_factor, curved_meshing);
                out.insert(out.end(), sub.begin(), sub.end());
            }
            return out;
        }
    }
    if (paths.size() > 1) {
        // Nonzero winding contributions add over overlapping subpaths, and
        // overlap inside one paint layer is free. Contours that overlap with
        // consistent orientation therefore cannot change one another's visible
        // fill: each nested family can be fitted independently.
        std::optional<std::vector<std::vector<int>>> groups;
        if (rule != "evenodd" && opaque) groups = contour_families(paths, tolerance);
        if (groups && groups->size() > 1) {
            for (const auto& group : *groups) {
                if (group.size() == 1) {
                    auto sub = path_pieces(paths[group[0]], tolerance, no_shear, rule, opaque,
                                           detail_factor, curved_meshing);
                    out.insert(out.end(), sub.begin(), sub.end());
                } else {
                    std::vector<Path> gp;
                    for (int idx : group) gp.push_back(paths[idx]);
                    auto sub = contour_group_pieces(gp, tolerance, no_shear, rule, opaque,
                                                    detail_factor, curved_meshing);
                    out.insert(out.end(), sub.begin(), sub.end());
                }
            }
            return out;
        }
        return contour_group_pieces(paths, tolerance, no_shear, rule, opaque, detail_factor,
                                    curved_meshing);
    }
    // python passes the ORIGINAL path here, not the subpath copy: its closing
    // line append lands on the detached continuous_subpaths objects and is
    // invisible for single-subpath paths. Replicate the quirk exactly.
    return path_pieces(whole, tolerance, no_shear, rule, opaque, detail_factor, curved_meshing);
}


// primitive_centroid: area centroid of a primitive in its local unit
// coordinates, cached. Falls back to (0.5, 0.5) on any failure, mirroring the
// python broad except.
std::pair<double, double> primitive_centroid(const std::string& name) {
    static std::map<std::string, std::pair<double, double>> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    std::pair<double, double> centroid = {0.5, 0.5};
    try {
        const std::string* data = embedded_shape(name);
        if (data) {
            auto root = xml::parse(*data);
            Element* shape = nullptr;
            for (Element* node : root->iter()) {
                if (node->tag == std::string(SVGNS) + "path" || node->tag == std::string(SVGNS) + "rect" ||
                    node->tag == std::string(SVGNS) + "circle" || node->tag == std::string(SVGNS) + "ellipse" ||
                    node->tag == std::string(SVGNS) + "polygon") {
                    shape = node;
                    break;
                }
            }
            if (shape) {
                auto c = leaf_shape_centroid(shape, 0.0005);
                if (c) centroid = *c;
            }
        }
    } catch (...) {
    }
    cache[name] = centroid;
    return centroid;
}

// recolor_gradient_pieces: recolor pieces of a gradient-folded shape by
// position along the gradient. See the python docstring: the exact average
// alpha over a piece is the alpha at its centroid, and affine transforms
// preserve centroids.
void recolor_gradient_pieces(Element& group, const std::string& recipe) {
    std::vector<std::string> parts;
    {
        std::istringstream in(recipe);
        std::string part;
        while (std::getline(in, part, '|')) parts.push_back(part);
    }
    if (parts.size() != 4) return;
    const std::string& blend = parts[0];
    std::vector<double> coords;
    std::vector<GradientStop> stops;
    std::array<double, 3> under;
    try {
        auto decoded = decode_gradient_spec(parts[1] + "|" + parts[2]);
        coords = decoded.first;
        stops = decoded.second;
        std::istringstream in(parts[3]);
        std::string value;
        int ch = 0;
        while (std::getline(in, value, ',') && ch < 3) under[ch++] = std::stoi(value) / 255.0;
        if (ch < 3) return;
    } catch (...) {
        return;
    }
    double x1 = coords[0], y1 = coords[1], x2 = coords[2], y2 = coords[3];
    double dx = x2 - x1, dy = y2 - y1;
    double length_sq = dx * dx + dy * dy;
    if (length_sq <= 1e-12) return;

    auto sample = [&](double position) -> std::pair<std::array<double, 3>, double> {
        position = std::min(1.0, std::max(0.0, position));
        const GradientStop* low = &stops.front();
        const GradientStop* high = &stops.back();
        for (size_t i = 0; i + 1 < stops.size(); ++i) {
            if (stops[i].offset <= position && position <= stops[i + 1].offset) {
                low = &stops[i];
                high = &stops[i + 1];
                break;
            }
        }
        double span = high->offset - low->offset;
        double mix = span <= 1e-12 ? 0.0 : (position - low->offset) / span;
        std::array<double, 3> color;
        for (int c = 0; c < 3; ++c)
            color[c] = low->color[c] + (high->color[c] - low->color[c]) * mix;
        double alpha = low->alpha + (high->alpha - low->alpha) * mix;
        return {color, alpha};
    };

    static const std::regex matrix_re(R"(matrix\(([^)]+)\))");
    for (Element* use : group.iter()) {
        if (use->tag != std::string(SVGNS) + "use") continue;
        std::string transform = use->get("transform", "");
        // python: transform.strip() then fullmatch
        {
            size_t a = transform.find_first_not_of(" \t\r\n");
            size_t b = transform.find_last_not_of(" \t\r\n");
            transform = a == std::string::npos ? "" : transform.substr(a, b - a + 1);
        }
        std::smatch match;
        if (!std::regex_match(transform, match, matrix_re)) continue;
        std::istringstream nums(match[1].str());
        std::vector<double> values;
        double v;
        while (nums >> v) values.push_back(v);
        if (values.size() != 6) continue;
        double a = values[0], b = values[1], c = values[2], d = values[3], e = values[4], f = values[5];
        std::string name = use->get("href", "");
        if (name.empty()) name = use->get("{http://www.w3.org/1999/xlink}href", "");
        while (!name.empty() && name[0] == '#') name.erase(name.begin());
        if (name.empty()) continue;
        auto [cx, cy] = primitive_centroid(name);
        double px = a * cx + c * cy + e;
        double py = b * cx + d * cy + f;
        double position = ((px - x1) * dx + (py - y1) * dy) / length_sq;
        auto [color, alpha] = sample(position);
        std::array<int, 3> composited;
        if (blend == "overlay") {
            // Blend-white per channel in unit space: dark channels double,
            // bright channels saturate; the positional alpha lerps between the
            // unblended base and the fully blended result.
            for (int ch = 0; ch < 3; ++ch) {
                double base = under[ch];
                double source = color[ch] / 255.0;
                double blended = base <= 0.5 ? 2 * base * source : 1 - 2 * (1 - base) * (1 - source);
                composited[ch] = (int)std::rint(255 * (base + alpha * (blended - base)));
            }
        } else {
            for (int ch = 0; ch < 3; ++ch)
                composited[ch] = (int)std::rint(alpha * color[ch] + (1 - alpha) * under[ch] * 255);
        }
        char hexed[8];
        snprintf(hexed, sizeof hexed, "#%02x%02x%02x", std::min(255, std::max(0, composited[0])),
                 std::min(255, std::max(0, composited[1])), std::min(255, std::max(0, composited[2])));
        use->set("fill", hexed);
        if (use->has("color")) use->set("color", hexed);
    }
}

RecreateResult build(const ElementPtr& root, double tolerance, bool no_shear, int budget,
                     const Pixels* pixels, double detail_factor, bool curved_meshing = true) {
    std::string svg = SVGNS;
    RecreateResult result;
    auto output = std::make_shared<Element>();
    output->tag = svg + "svg";
    for (const auto& attr : root->attrs) {
        if (attr.name == "width" || attr.name == "height" || attr.name == "viewBox" ||
            attr.name == "preserveAspectRatio")
            output->set(attr.name, attr.value);
    }
    auto defs = std::make_shared<Element>();
    defs->tag = svg + "defs";
    output->append(defs);
    std::map<std::string, int> counts;
    int total = 0;

    auto place = [&](ElementPtr group, const Piece& piece, const std::vector<std::pair<std::string, std::string>>& attrs) {
        if (!counts[piece.name]) defs->append(primitive_definition(piece.name));
        counts[piece.name] += 1;
        total += 1;
        if (total > budget) throw std::runtime_error("Object budget exceeded");
        double values[6] = {piece.x.real(), piece.x.imag(), piece.y.real(),
                            piece.y.imag(), piece.origin.real(), piece.origin.imag()};
        std::string matrix;
        for (int i = 0; i < 6; ++i) {
            char buf[32];
            snprintf(buf, sizeof buf, "%.12g", values[i]);
            if (i) matrix += " ";
            matrix += buf;
        }
        auto use = std::make_shared<Element>();
        use->tag = svg + "use";
        use->set(HREFNS, "#" + piece.name);
        use->set("transform", "matrix(" + matrix + ")");
        for (const auto& [k, v] : attrs) use->set(k, v);
        if (GRADIENT_PRIMITIVES.count(piece.name)) use->set("color", use->get("fill", "#000"));
        group->append(use);
    };

    std::function<void(const Element&, ElementPtr, std::string, bool, double,
                       std::optional<std::string>)>
        visit = [&](const Element& node, ElementPtr target, std::string rule, bool opaque,
                    double scale, std::optional<std::string> inherited_fill) {
            if (node.tag == svg + "metadata" || node.tag == svg + "defs" || node.tag == svg + "title" ||
                node.tag == svg + "desc")
                return;
            const std::set<std::string> allowed = {"transform", "fill", "fill-opacity", "opacity", "color",
                                                   "visibility", "display", "fill-rule", "stroke"};
            std::vector<std::pair<std::string, std::string>> attrs;
            auto attr_get = [&](const std::string& key) -> std::optional<std::string> {
                for (const auto& [k, v] : attrs)
                    if (k == key) return v;
                return std::nullopt;
            };
            auto attr_set = [&](const std::string& key, const std::string& value) {
                for (auto& [k, v] : attrs)
                    if (k == key) {
                        v = value;
                        return;
                    }
                attrs.emplace_back(key, value);
            };
            auto attr_pop = [&](const std::string& key) -> std::string {
                for (size_t i = 0; i < attrs.size(); ++i)
                    if (attrs[i].first == key) {
                        std::string v = attrs[i].second;
                        attrs.erase(attrs.begin() + i);
                        return v;
                    }
                return "";
            };
            for (const auto& attr : node.attrs)
                if (allowed.count(attr.name)) attrs.emplace_back(attr.name, attr.value);
            std::vector<std::string> extra;
            std::string style = node.get("style", "");
            {
                std::istringstream in(style);
                std::string declaration;
                while (std::getline(in, declaration, ';')) {
                    auto trim = [](std::string s) {
                        size_t a = s.find_first_not_of(" \t\r\n");
                        size_t b = s.find_last_not_of(" \t\r\n");
                        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
                    };
                    // python: if declaration.strip() and ":" in declaration -
                    // colonless noise is dropped entirely.
                    if (!trim(declaration).empty() && declaration.find(':') != std::string::npos) {
                        auto colon = declaration.find(':');
                        std::string key = trim(declaration.substr(0, colon));
                        std::string val = trim(declaration.substr(colon + 1));
                        if (allowed.count(key)) {
                            attr_set(key, val);
                        } else if ((key == "marker" || key == "marker-start" || key == "marker-mid" ||
                                    key == "marker-end") &&
                                   (val == "none" || val.empty())) {
                            // Inkscape exports inert marker:none noise on every shape.
                            continue;
                        } else {
                            extra.push_back(key);
                        }
                    }
                }
            }
            std::string stroke = attr_pop("stroke");
            if (stroke.empty()) stroke = "none";
            if (!extra.empty()) {
                const std::set<std::string> inert = {"stroke-width", "stroke-dasharray", "stroke-dashoffset",
                                                     "stroke-opacity", "stroke-linecap", "stroke-linejoin",
                                                     "stroke-miterlimit",
                                                     // Text/compositing properties exporters sprinkle on
                                                     // shapes; none change simple vector geometry.
                                                     "baseline-shift", "overflow", "enable-background",
                                                     "stop-color", "stop-opacity", "vector-effect",
                                                     "font-style", "font-variant", "font-weight",
                                                     "font-stretch", "font-size", "line-height",
                                                     "font-family", "letter-spacing", "word-spacing",
                                                     "writing-mode", "text-anchor", "text-align",
                                                     "text-decoration", "direction", "unicode-bidi",
                                                     "dominant-baseline", "alignment-baseline",
                                                     // CSS box layout noise svgrepo stamps on the root
                                                     // element; the viewBox alone governs framing.
                                                     "width", "height", "vertical-align"};
                bool bad = stroke != "none";
                for (const auto& key : extra)
                    if (!inert.count(key)) bad = true;
                if (bad) throw std::runtime_error("Complex style");
            }
            auto attrs_str = [&] {
                std::string s;
                for (const auto& [k, v] : attrs) s += k + "=" + v + ";";
                return s;
            };
            bool url_in_attrs = attrs_str().find("url(") != std::string::npos;
            if (url_in_attrs || stroke.find("url(") != std::string::npos || node.has("clip-path") ||
                node.has("mask") || node.has("class") ||
                (node.tag == svg + "svg" && &node != root.get()) ||
                (node.tag != svg + "g" && node.tag != svg + "svg" && !node.children.empty()))
                throw std::runtime_error("Requires rendered fitting");
            if (attr_get("transform") && !attr_get("transform")->empty()) {
                double m[9];
                parse_transform_matrix(*attr_get("transform"), m);
                double det = m[0] * m[4] - m[1] * m[3];
                if (std::abs(det) > 1e-12) scale *= std::pow(std::abs(det), 0.5);
            }
            std::string fill_rule = attr_pop("fill-rule");
            if (!fill_rule.empty()) rule = fill_rule;
            std::string paint;
            if (attr_get("fill")) {
                paint = *attr_get("fill");
            } else if (inherited_fill) {
                paint = *inherited_fill;
            } else {
                paint = "#000";
            }
            std::string paint_lower = paint;
            std::transform(paint_lower.begin(), paint_lower.end(), paint_lower.begin(), ::tolower);
            bool unpainted = paint_lower == "none" || paint_lower == "transparent" || paint_lower == "currentcolor";
            static const std::regex simple_re(R"(#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?|[a-zA-Z]+)");
            bool simple_paint = std::regex_match(paint, simple_re);
            if (!(unpainted && (node.tag == svg + "g" || node.tag == svg + "svg"))) {
                opaque = opaque && attr_get("fill-opacity").value_or("1") == "1" && simple_paint && !unpainted;
            }
            // Stroke context on a container is pure inheritance: only leaf
            // shapes paint it, inherited cases expand during normalization.
            bool leaf = node.tag == svg + "path" || node.tag == svg + "rect" ||
                        node.tag == svg + "circle" || node.tag == svg + "ellipse" ||
                        node.tag == svg + "line" || node.tag == svg + "polygon" ||
                        node.tag == svg + "polyline";
            if (stroke != "none" && leaf) {
                bool bad = false;
                if (node.tag != svg + "line" && attr_get("fill").value_or("") != "none") bad = true;
                for (const auto& k : {"stroke-dasharray", "vector-effect", "marker-start", "marker-end", "marker-mid"})
                    if (node.has(k)) bad = true;
                if (stroke.rfind("rgba", 0) == 0 || stroke.rfind("hsla", 0) == 0) bad = true;
                if (!stroke.empty() && stroke[0] == '#' && (stroke.size() == 5 || stroke.size() == 9)) bad = true;
                if (bad) throw std::runtime_error("Complex stroke");
                attr_set("fill", stroke);
                attr_set("fill-opacity", "1");
                if (node.has("stroke-opacity")) {
                    double opacity = 1;
                    auto ov = attr_get("opacity");
                    if (ov) opacity = std::stod(*ov);
                    attr_set("opacity", std::to_string(opacity * std::stod(node.get("stroke-opacity", "1"))));
                }
                auto group = std::make_shared<Element>();
                group->tag = svg + "g";
                for (const auto& [k, v] : attrs) group->set(k, v);
                target->append(group);
                for (const auto& piece : stroke_pieces(node, tolerance / scale)) place(group, piece, {});
                return;
            }
            ElementPtr group = target;
            if (!attrs.empty()) {
                group = std::make_shared<Element>();
                group->tag = svg + "g";
                for (const auto& [k, v] : attrs) group->set(k, v);
                target->append(group);
            }
            if (&node == root.get() || node.tag == svg + "g") {
                for (const auto& child : node.children)
                    visit(*child, group, rule, opaque, scale, paint);
            } else {
                if (group == target) {
                    group = std::make_shared<Element>();
                    group->tag = svg + "g";
                    target->append(group);
                }
                if (unpainted) {
                    // fill="none" geometry renders nothing; fitting it would
                    // invent visible artifacts the source never painted.
                    return;
                }
                auto parts = pieces(node, tolerance / scale, no_shear, rule, opaque, detail_factor, curved_meshing);
                if (opaque && !no_shear) parts = overlap_seams(parts, tolerance);
                if (std::getenv("GR_VF_PIECES")) {
                    static int leaf_index = 0;
                    fprintf(stderr, "== path%d npieces=%zu\n", leaf_index++, parts.size());
                    auto hexbits = [](double v) {
                        // x86 memory layout is already little-endian, exactly
                        // matching python struct.pack('<d').hex().
                        unsigned char b[8];
                        memcpy(b, &v, 8);
                        char buf[24];
                        snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
                                 b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
                        return std::string(buf);
                    };
                    for (size_t pi = 0; pi < parts.size(); ++pi) {
                        const auto& p = parts[pi];
                        fprintf(stderr, "piece%zu|%s|%s|%s|%s|%s|%s|%s\n", pi, p.name.c_str(),
                                hexbits(p.origin.real()).c_str(), hexbits(p.origin.imag()).c_str(),
                                hexbits(p.x.real()).c_str(), hexbits(p.x.imag()).c_str(),
                                hexbits(p.y.real()).c_str(), hexbits(p.y.imag()).c_str());
                    }
                }
                for (const auto& piece : parts) place(group, piece, {});
                if (node.has("data-comp")) recolor_gradient_pieces(*group, node.get("data-comp", ""));
            }
        };

    if (!pixels) {
        bool has_style = false;
        for (Element* el : root->iter())
            if (el->tag == svg + "style") has_style = true;
        if (has_style) throw std::runtime_error("Stylesheet");
        visit(*root, output, "nonzero", true, 1.0, std::nullopt);
    } else {
        output->set("viewBox", "0 0 " + std::to_string(pixels->w) + " " + std::to_string(pixels->h));
        output->set("shape-rendering", "crispEdges");
        output->set("preserveAspectRatio", "none");
        for (const auto& tile : tiles(*pixels, budget)) {
            std::vector<std::pair<std::string, std::string>> attrs;
            for (const auto& [k, v] : tile.attrs) attrs.emplace_back(k, v);
            place(output, tile.piece, attrs);
        }
    }
    xml::indent(*output);
    result.root = output;
    result.counts = counts;
    result.total = total;
    return result;
}

// Statically guaranteeable parse failures: every shape node the traversal visits has its
// geometry parsed unconditionally (by pieces() or stroke_pieces()), and any exception anywhere
// in vector mode produces the identical fallback outcome - so a parse error that provably
// exists in a visited leaf can be raised before any fitting work without changing behavior.
void prescan_parse_failures(const Element& node, const std::string& svg, bool is_root) {
    if (node.tag == svg + "metadata" || node.tag == svg + "defs" || node.tag == svg + "title" ||
        node.tag == svg + "desc")
        return;
    if (is_root || node.tag == svg + "g" || node.tag == svg + "svg") {
        for (const auto& child : node.children) prescan_parse_failures(*child, svg, false);
        return;
    }
    if (node.tag == svg + "polygon" || node.tag == svg + "polyline") {
        parse_points(node.get("points", ""));
        return;
    }
    if (node.tag == svg + "path") parse_path(node.get("d", ""));
}

RecreateResult recreate(const ElementPtr& src, double tolerance, bool no_shear, int budget, int size,
                        const std::string& mode, const RenderFn& render, bool curved_meshing) {
    if (!(tolerance > 0) || budget < 1 || size < 1 || size > 2048)
        throw std::runtime_error("Use positive tolerance and budget, and size between 1 and 2048");
    ElementPtr root = src->deepcopy();
    std::string svg = SVGNS;
    if (root->tag == "svg") {
        for (Element* el : root->iter())
            if (el->tag.find('{') != 0) el->tag = svg + el->tag;
    }
    if (root->tag != svg + "svg") throw std::runtime_error("Expected an SVG document");
    prescan_parse_failures(*root, svg, true);
    // python: flatten_gradient_paints(inline_class_styles(root)) - inline
    // first, then flatten.
    root = inline_class_styles(root);
    root = flatten_gradient_paints(root);
    if (mode != "render") {
        root = resolve_simple_masks(root, tolerance * 0.2);
        root = fold_uniform_translucents(root, tolerance * 0.2);
    }
    std::string boxs = root->get("viewBox", "");
    for (char& c : boxs)
        if (c == ',') c = ' ';
    std::istringstream bin(boxs);
    std::vector<double> box;
    double v;
    while (bin >> v) box.push_back(v);
    double span;
    if (box.size() == 4) {
        span = std::sqrt(box[2] * box[2] + box[3] * box[3]);
    } else {
        try {
            double w = std::stod(strip_px(root->get("width", "")));
            double h = std::stod(strip_px(root->get("height", "")));
            span = std::sqrt(w * w + h * h);
        } catch (...) {
            span = 128 * std::sqrt(2.0);
        }
    }
    double detail_factor = tolerance <= 0.1 ? 0.04 : 0.32;
    if (span > 0) tolerance *= span / (256 * std::sqrt(2.0));
    if (mode != "render") {
        ElementPtr fit_root = root;
        bool vector_attempt = true;
        if (needs_normalization(root)) {
            try {
                ElementPtr normed = normalized_svg(root, tolerance * 0.65);
                ElementPtr filled = fill_covered_holes(normed, tolerance * 0.65);
                fit_root = dedupe_identical_paths(filled);
            } catch (const std::exception&) {
                if (mode == "vector") throw;
                vector_attempt = false;
            }
        }
        if (vector_attempt) {
            try {
                return build(fit_root, tolerance, no_shear, budget, nullptr, detail_factor,
                             curved_meshing);
            } catch (const std::exception&) {
                if (mode == "vector") throw;
            }
        }
    }
    RenderFn draw = render;
    if (!draw) draw = make_renderer(size);
    Pixels pixels = draw(root, 1.0);
    return build(root, tolerance, no_shear, budget, &pixels, 0.32, true);
}

}  // namespace gr::vf
