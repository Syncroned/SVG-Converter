// Bit-exact replication of georeconstruct/vectorfit/svg_normalize.py.
// See svg_normalize.hpp for the module contract.

#include "svg_normalize.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "../exact/geos_bind.hpp"
#include "../exact/lapack_bind.hpp"
#include "../svg/svgpath.hpp"
#include "recreate.hpp"
#include "svgelements_compat.hpp"

namespace gr::vf {

using gr::xml::Element;
using gr::xml::ElementPtr;

static const std::string SVGNS = "{http://www.w3.org/2000/svg}";

namespace {

std::string local_name(const std::string& tag) {
    if (tag.rfind(SVGNS, 0) == 0) return tag.substr(SVGNS.size());
    return tag;
}

bool active_paint(const std::string& value, bool present) {
    if (!present) return false;
    return !(value.empty() || value == "none" || value == "transparent" || value == "currentcolor");
}

const char* INHERITED_PAINT[] = {
    "fill", "fill-rule", "fill-opacity", "stroke", "stroke-width", "stroke-opacity",
    "stroke-linecap", "stroke-linejoin", "stroke-miterlimit", "opacity", "color",
    "display", "visibility",
};

}  // namespace

bool needs_normalization(const ElementPtr& root) {
    for (Element* node : root->iter()) {
        if (node->tag == SVGNS + "use" || node->tag == "use") return true;
    }

    // walk(node, inherited) - bottom-up boolean: true if any shape in the
    // subtree has active stroke with fill or inherited stroke context.
    struct Walk {
        static bool walk(Element* node, std::map<std::string, std::string> inherited) {
            std::map<std::string, std::string> effective = inherited;
            for (const char* key : INHERITED_PAINT) {
                auto v = node->get(key);
                if (v) effective[key] = *v;
            }
            // CSS cascade: the style attribute beats presentation attributes.
            std::string style = node->get("style").value_or("");
            std::istringstream stream(style);
            std::string declaration;
            while (std::getline(stream, declaration, ';')) {
                size_t colon = declaration.find(':');
                if (colon == std::string::npos) continue;
                auto strip = [](const std::string& s) {
                    size_t a = s.find_first_not_of(" \t\n\r\f\v");
                    size_t b = s.find_last_not_of(" \t\n\r\f\v");
                    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
                };
                std::string key = strip(declaration.substr(0, colon));
                for (const char* inherited_key : INHERITED_PAINT)
                    if (key == inherited_key) {
                        effective[key] = strip(declaration.substr(colon + 1));
                        break;
                    }
            }
            std::string tag = local_name(node->tag);
            bool shape = tag == "path" || tag == "rect" || tag == "circle" || tag == "ellipse" ||
                         tag == "line" || tag == "polygon" || tag == "polyline";
            if (shape) {
                auto stroke = effective.find("stroke");
                if (stroke != effective.end() && active_paint(stroke->second, true)) {
                    auto fillit = effective.find("fill");
                    std::string fill = fillit != effective.end() ? fillit->second : "black";
                    if (active_paint(fill, true)) return true;
                    if (!node->has("stroke") || !node->has("stroke-width")) return true;
                }
            }
            for (auto& child : node->children)
                if (walk(child.get(), effective)) return true;
            return false;
        }
    };
    return Walk::walk(root.get(), {});
}

namespace {

// python ("%.6f" % value).rstrip("0").rstrip(".") or "0"
std::string format6(double value) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6f", value);
    std::string s(buf);
    while (!s.empty() && s.back() == '0') s.pop_back();
    while (!s.empty() && s.back() == '.') s.pop_back();
    if (s.empty()) return "0";
    // python rstrip ordering detail: strip zeros first, then the dot.
    // ("%.6f" of e.g. 2.0 -> "2.000000" -> zeros stripped -> "2." -> dot -> "2")
    return s;
}

// python f"{x:.6f}" - trailing zeros KEPT (used by _polygon_path).
std::string format6_keep(double value) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6f", value);
    return buf;
}

// GEOS geometry helpers operating on the exact/ binding primitives.

using gr::geos::Geom;
using gr::geos::GeometryPtr;
using Pair = std::pair<double, double>;

// Extract polygon/members as (exterior, holes) coordinate lists.
struct PolygonData {
    std::vector<Pair> exterior;
    std::vector<std::vector<Pair>> holes;
};

// Iterate polygons of a geometry in shapely order: a bare Polygon yields
// itself; anything else contributes the Polygon members of .geoms.
std::vector<PolygonData> extract_polygons(GeometryPtr g) {
    std::vector<PolygonData> out;
    if (!g) return out;
    int tid = gr::geos::type_id(g);
    auto grab = [&](const void* poly) {
        PolygonData data;
        const void* ext = gr::geos::api().GetExteriorRing_r(gr::geos::context(),
                                                            const_cast<GeometryPtr>(poly));
        if (ext) data.exterior = gr::geos::ring_coords(ext);
        int nh = gr::geos::api().GetNumInteriorRings_r(gr::geos::context(),
                                                       const_cast<GeometryPtr>(poly));
        for (int i = 0; i < nh; i++) {
            const void* ring = gr::geos::api().GetInteriorRingN_r(
                gr::geos::context(), const_cast<GeometryPtr>(poly), i);
            if (ring) data.holes.push_back(gr::geos::ring_coords(ring));
        }
        out.push_back(std::move(data));
    };
    if (tid == gr::geos::TYPE_POLYGON) {
        grab(g);
    } else if (tid == gr::geos::TYPE_MULTIPOLYGON || tid == gr::geos::TYPE_GEOMETRYCOLLECTION) {
        int n = gr::geos::api().GetNumGeometries_r(gr::geos::context(), g);
        for (int i = 0; i < n; i++) {
            const void* part = gr::geos::api().GetGeometryN_r(gr::geos::context(), g, i);
            if (part && gr::geos::type_id(const_cast<GeometryPtr>(part)) == gr::geos::TYPE_POLYGON)
                grab(part);
        }
    }
    return out;
}

Geom build_polygon(const PolygonData& data) {
    return gr::geos::create_polygon_with_holes(data.exterior, data.holes);
}

// shapely affine_transform replication: numpy elementwise
//   xp = a*x + b*y + xoff   (each coordinate independently, in-place order)
//   yp = d*x + e*y + yoff
// applied to every coordinate of the geometry, structure preserved.
// shapely matrix order is [a, b, d, e, xoff, yoff].
Geom affine_transform(GeometryPtr g, const double m[6]) {
    double a = m[0], b = m[1], d = m[2], e = m[3], xoff = m[4], yoff = m[5];
    auto xform = [&](std::vector<Pair>& coords) {
        for (auto& p : coords) {
            double x = p.first, y = p.second;
            double xp = a * x + b * y + xoff;
            double yp = d * x + e * y + yoff;
            p.first = xp;
            p.second = yp;
        }
    };
    int tid = gr::geos::type_id(g);
    if (tid == gr::geos::TYPE_POLYGON) {
        auto polys = extract_polygons(g);
        if (polys.empty()) return Geom();
        auto& data = polys[0];
        xform(data.exterior);
        for (auto& h : data.holes) xform(h);
        return build_polygon(data);
    }
    if (tid == gr::geos::TYPE_MULTIPOLYGON || tid == gr::geos::TYPE_GEOMETRYCOLLECTION) {
        auto polys = extract_polygons(g);
        std::vector<GeometryPtr> parts;
        std::vector<Geom> owners;
        for (auto& data : polys) {
            xform(data.exterior);
            for (auto& h : data.holes) xform(h);
            owners.push_back(build_polygon(data));
        }
        if (owners.empty()) return Geom();
        for (auto& o : owners) parts.push_back(gr::geos::clone(o.get()));
        GeometryPtr coll = gr::geos::api().Geom_createCollection_r(
            gr::geos::context(), gr::geos::TYPE_MULTIPOLYGON, parts.data(), (unsigned)parts.size());
        return Geom(coll);
    }
    // Points/linestrings do not occur on this path; clone defensively.
    return Geom(gr::geos::clone(g));
}

// svg_normalize._ring_path: coords minus closing duplicate, len>=3.
std::string ring_path(const std::vector<Pair>& ring) {
    std::vector<Pair> coords(ring.begin(), ring.end());
    if (!coords.empty()) coords.pop_back();  // [:-1] drops the closing duplicate
    if (coords.size() < 3) return "";
    std::string out = "M";
    bool first = true;
    for (auto& p : coords) {
        if (!first) out += "L";
        first = false;
        out += format6(p.first) + " " + format6(p.second);
    }
    return out + "Z";
}

}  // namespace

std::vector<std::string> stroke_fill_paths(const std::string& d, double width, double tolerance,
                                           const std::string& cap, const std::string& join,
                                           double mitre_limit, const double* transform3x3) {
    if (!(width > 0) || d.empty()) return {};
    int cap_style = 2;  // butt/flat
    if (cap == "round") cap_style = 1;
    else if (cap == "square") cap_style = 3;
    int join_style = 2;  // miter/mitre
    if (join == "round") join_style = 1;
    else if (join == "bevel") join_style = 3;

    std::vector<SegmentPtr> segs;
    try {
        segs = parse_path(d);
    } catch (...) {
        return {};
    }
    std::vector<Geom> centerlines;
    std::vector<GeometryPtr> raw_lines;
    for (const Path& sub : continuous_subpaths(segs)) {
        if (sub.empty()) continue;
        std::vector<Cplx> points = {sub.start()};
        for (const auto& segment : sub.segments) {
            auto flat = flatten(*segment, tolerance);
            points.insert(points.end(), flat.begin(), flat.end());
        }
        std::vector<Pair> xy;
        xy.reserve(points.size());
        for (auto& p : points) xy.emplace_back(p.real(), p.imag());
        if (xy.size() >= 2) {
            centerlines.push_back(gr::geos::create_linestring(xy));
        }
    }
    if (centerlines.empty()) return {};

    std::vector<Geom> buffers;
    std::vector<GeometryPtr> buffer_raw;
    for (auto& line : centerlines) {
        Geom buf = gr::geos::buffer_with_style(line.get(), width / 2, 32, cap_style, join_style,
                                               mitre_limit);
        if (buf) {
            buffer_raw.push_back(buf.get());
            buffers.push_back(std::move(buf));
        }
    }
    Geom geometry = gr::geos::unary_union(buffer_raw);

    if (transform3x3) {
        // a, c, xoff = transform[0]; b, d_, yoff = transform[1]
        // shapely matrix: [a, c, b, d_, xoff, yoff]
        double m[6] = {transform3x3[0], transform3x3[1], transform3x3[3],
                       transform3x3[4], transform3x3[2], transform3x3[5]};
        geometry = affine_transform(geometry.get(), m);
    }

    // _geometry_paths: polygons with area > 0, exterior then interior rings.
    std::vector<std::string> out;
    for (auto& poly : extract_polygons(geometry.get())) {
        // polygon.area <= 0 skip - GEOS area of the polygon itself.
        Geom rebuilt = build_polygon(poly);
        if (!rebuilt || gr::geos::is_empty(rebuilt.get())) continue;
        if (gr::geos::area(rebuilt.get()) <= 0) continue;
        std::string d_out = ring_path(poly.exterior);
        for (auto& hole : poly.holes) d_out += ring_path(hole);
        if (!d_out.empty()) out.push_back(d_out);
    }
    return out;
}

// fill_covered_holes support

namespace {

// _sample_contours: uniformly sampled contours of a flat path.
std::vector<std::vector<Pair>> sample_contours(const std::string& d, double tolerance) {
    std::vector<std::vector<Pair>> contours;
    std::vector<SegmentPtr> segs;
    try {
        segs = parse_path(d);
    } catch (...) {
        return contours;
    }
    for (const Path& sub : continuous_subpaths(segs)) {
        std::vector<Cplx> points;
        for (const auto& segment : sub.segments) {
            std::vector<Cplx> sampled;
            sampled.push_back(segment->start);
            auto flat = flatten(*segment, tolerance);
            sampled.insert(sampled.end(), flat.begin(), flat.end());
            // points.extend(sampled if not points else sampled[1:])
            size_t skip = points.empty() ? 0 : 1;
            for (size_t i = skip; i < sampled.size(); i++) points.push_back(sampled[i]);
        }
        std::vector<Pair> xy;
        xy.reserve(points.size());
        for (auto& z : points) xy.emplace_back(z.real(), z.imag());
        if (xy.size() > 1 && xy.front() == xy.back()) xy.pop_back();
        if (xy.size() >= 3) contours.push_back(std::move(xy));
    }
    return contours;
}

// _assemble_geometry: planar geometry by containment nesting depth.
Geom assemble_geometry(const std::vector<std::vector<Pair>>& contours) {
    std::vector<Geom> polys;
    std::vector<GeometryPtr> raw;
    std::vector<std::vector<Pair>> poly_contours;
    for (const auto& xy : contours) {
        Geom poly = gr::geos::create_polygon(xy);
        if (!gr::geos::is_valid(poly.get())) {
            // buffer(0) - default shapely buffer: quad_segs=8, cap round,
            // join round, mitre 5.0.
            poly = gr::geos::buffer_with_style(poly.get(), 0.0, 8, 1, 1, 5.0);
        }
        if (poly && !gr::geos::is_empty(poly.get()) &&
            gr::geos::type_id(poly.get()) == gr::geos::TYPE_POLYGON) {
            raw.push_back(poly.get());
            poly_contours.push_back(xy);
            polys.push_back(std::move(poly));
        }
    }
    if (polys.empty()) return Geom();

    // representative points for depth testing.
    std::vector<Geom> rep_points;
    for (auto& p : polys) rep_points.push_back(gr::geos::point_on_surface(p.get()));

    std::vector<Geom> result;
    std::vector<GeometryPtr> result_raw;
    for (size_t i = 0; i < polys.size(); i++) {
        int depth = 0;
        for (size_t j = 0; j < polys.size(); j++) {
            if (j != i && gr::geos::covers(polys[j].get(), rep_points[i].get())) depth++;
        }
        if (depth % 2 == 0) {
            // holes = original contour coords covered by this polygon.
            // NOTE python: polygons[j] pairs each contour xy with its geometry;
            // contours dropped during assembly (invalid/empty) are absent from
            // the pairing entirely, so the indexing follows `polys`, and the
            // hole coordinates are the contour lists captured alongside them.
            std::vector<std::vector<Pair>> holes;
            for (size_t j = 0; j < polys.size(); j++) {
                if (j == i) continue;
                if (gr::geos::covers(polys[i].get(), polys[j].get())) {
                    holes.push_back(poly_contours[j]);
                }
            }
            Geom merged = gr::geos::create_polygon_with_holes(poly_contours[i], holes);
            // GEOSGeom_createPolygon fails (null) for degenerate rings -
            // cloning null inside unary_union segfaults; skip those parts.
            if (!merged) continue;
            result_raw.push_back(merged.get());
            result.push_back(std::move(merged));
        }
    }
    if (result.empty()) return Geom();
    return gr::geos::unary_union(result_raw);
}

// _polygon_path: ring formatting with trailing zeros KEPT.
std::string polygon_path(const PolygonData& poly) {
    auto ring_str = [](const std::vector<Pair>& ring) {
        std::vector<Pair> coords(ring.begin(), ring.end());
        if (coords.size() > 1 && coords.front() == coords.back()) coords.pop_back();
        std::string out = "M";
        bool first = true;
        for (auto& p : coords) {
            if (!first) out += "L";
            first = false;
            out += format6_keep(p.first) + " " + format6_keep(p.second);
        }
        return out + "Z";
    };
    std::string out = ring_str(poly.exterior);
    for (auto& h : poly.holes) out += ring_str(h);
    return out;
}

bool fully_opaque(Element* node) {
    auto opacity = node->get("opacity");
    if (opacity && *opacity != "1" && *opacity != "1.0") return false;
    auto fo = node->get("fill-opacity");
    if (fo && *fo != "1" && *fo != "1.0") return false;
    return true;
}

}  // namespace

ElementPtr fill_covered_holes(ElementPtr& root, double tolerance) {
    std::vector<Element*> paths;
    for (Element* node : root->iter()) {
        if (local_name(node->tag) == "path" && node->has("d")) paths.push_back(node);
    }
    if (paths.size() < 2) return root;

    std::vector<Geom> geoms;
    std::vector<bool> valid;
    for (Element* node : paths) {
        try {
            Geom g = assemble_geometry(sample_contours(node->get("d").value(), tolerance));
            valid.push_back(g && !gr::geos::is_empty(g.get()));
            geoms.push_back(std::move(g));
        } catch (...) {
            valid.push_back(false);
            geoms.push_back(Geom());
        }
    }

    // Suffix unions of opaque later paint.
    std::vector<Geom> suffix(paths.size());
    std::vector<bool> suffix_valid(paths.size(), false);
    Geom acc;
    bool have_acc = false;
    for (int i = (int)paths.size() - 1; i >= 0; i--) {
        if (have_acc) {
            suffix[i] = Geom(gr::geos::clone(acc.get()));
            suffix_valid[i] = true;
        }
        if (valid[i] && fully_opaque(paths[i])) {
            if (!have_acc) {
                acc = Geom(gr::geos::clone(geoms[i].get()));
                have_acc = static_cast<bool>(acc);
            } else {
                Geom u = gr::geos::union_(acc.get(), geoms[i].get());
                // GEOS union can fail (null) on degenerate inputs - python
                // never reaches this state because shapely would have raised
                // earlier; keep acc rather than cascading null into clone.
                if (u) acc = std::move(u);
            }
        }
    }

    for (size_t i = 0; i < paths.size(); i++) {
        if (!valid[i] || !suffix_valid[i]) continue;
        auto polys = extract_polygons(geoms[i].get());
        // python: polys = [geom] if Polygon else list(geom.geoms) - the length
        // test counts ALL members of a multi geometry, not only polygons.
        int tid = gr::geos::type_id(geoms[i].get());
        size_t npoly;
        if (tid == gr::geos::TYPE_POLYGON) {
            npoly = 1;
        } else {
            int nmemb = gr::geos::api().GetNumGeometries_r(gr::geos::context(), geoms[i].get());
            npoly = nmemb < 0 ? 0 : (size_t)nmemb;
        }
        if (npoly != 1 || polys.empty() || polys[0].holes.empty()) continue;
        const PolygonData& poly = polys[0];

        std::vector<std::vector<Pair>> keep;
        bool dropped = false;
        for (const auto& interior : poly.holes) {
            Geom hole = gr::geos::create_polygon(interior);
            double hole_area = gr::geos::area(hole.get());
            if (hole_area > 0) {
                Geom diff = gr::geos::difference(hole.get(), suffix[i].get());
                if (gr::geos::area(diff.get()) / hole_area < 1e-3) {
                    dropped = true;
                    continue;
                }
            }
            keep.push_back(interior);
        }
        if (dropped) {
            PolygonData merged;
            merged.exterior = poly.exterior;
            merged.holes = keep;
            paths[i]->set("d", polygon_path(merged));
            paths[i]->set("fill-rule", "evenodd");
        }
    }
    return root;
}

// svg_transform.parse_transform - numpy 3x3 affine matrix replication.

namespace {

// numpy `@` for 3x3 float64 - dispatches to the same openblas dgemm numpy
// uses, so bit-exactness rides on the shared library.
void matmul3(const double A[9], const double B[9], double C[9]) {
    if (!lapackbind::matmul(A, B, C, 3, 3, 3)) {
        // fallback: naive row-major triple loop (never taken when openblas is
        // present, which it always is in practice).
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double acc = 0.0;
                for (int k = 0; k < 3; k++) acc += A[i * 3 + k] * B[k * 3 + j];
                C[i * 3 + j] = acc;
            }
    }
}

// parse_transform replication: returns row-major 3x3.
void parse_transform_matrix_impl(const std::string& value, double out[9]) {
    double ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    memcpy(out, ident, sizeof ident);
    if (value.empty()) return;

    static const std::regex tpl_re(
        R"re((matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\))re");
    static const std::regex num_re(
        R"re([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)re");

    for (auto it = std::sregex_iterator(value.begin(), value.end(), tpl_re);
         it != std::sregex_iterator(); ++it) {
        std::string name = (*it)[1].str();
        std::string args = (*it)[2].str();
        std::vector<double> numbers;
        for (auto nit = std::sregex_iterator(args.begin(), args.end(), num_re);
             nit != std::sregex_iterator(); ++nit) {
            numbers.push_back(std::stod(nit->str()));
        }
        double op[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        bool valid = true;
        if (name == "matrix") {
            if (numbers.size() != 6) continue;
            double a = numbers[0], b = numbers[1], c = numbers[2], d = numbers[3],
                   e = numbers[4], f = numbers[5];
            double m[9] = {a, c, e, b, d, f, 0, 0, 1.0};
            memcpy(op, m, sizeof m);
        } else if (name == "translate") {
            if (numbers.empty()) continue;
            op[2] = numbers[0];
            op[5] = numbers.size() > 1 ? numbers[1] : 0.0;
        } else if (name == "scale") {
            if (numbers.empty()) continue;
            double sx = numbers[0];
            double sy = numbers.size() > 1 ? numbers[1] : sx;
            double m[9] = {sx, 0, 0, 0, sy, 0, 0, 0, 1.0};
            memcpy(op, m, sizeof m);
        } else if (name == "rotate") {
            if (numbers.empty()) continue;
            double angle = numbers[0] * (3.141592653589793 / 180.0);
            double c = cos(angle), s = sin(angle);
            double m[9] = {c, -s, 0, s, c, 0, 0, 0, 1.0};
            memcpy(op, m, sizeof m);
            if (numbers.size() == 3) {
                // op = translation(x,y) @ op @ translation(-x,-y)
                double t1[9] = {1, 0, numbers[1], 0, 1, numbers[2], 0, 0, 1.0};
                double t2[9] = {1, 0, -numbers[1], 0, 1, -numbers[2], 0, 0, 1.0};
                double tmp[9], res[9];
                matmul3(t1, op, tmp);
                matmul3(tmp, t2, res);
                memcpy(op, res, sizeof op);
            }
        } else if (name == "skewX") {
            if (numbers.empty()) continue;
            double angle = numbers[0] * (3.141592653589793 / 180.0);
            double m[9] = {1, tan(angle), 0, 0, 1, 0, 0, 0, 1.0};
            memcpy(op, m, sizeof m);
        } else {
            // skewY
            if (numbers.empty()) continue;
            double angle = numbers[0] * (3.141592653589793 / 180.0);
            double m[9] = {1, 0, 0, tan(angle), 1, 0, 0, 0, 1.0};
            memcpy(op, m, sizeof m);
        }
        (void)valid;
        double res[9];
        matmul3(out, op, res);
        memcpy(out, res, sizeof res);
    }
}

// python float() of a stroke-width string with removesuffix("px"),
// ValueError -> 1.0. python float() accepts whitespace/scientific/inf/nan.
double parse_stroke_width(const std::string& s) {
    std::string v = s;
    if (v.size() >= 2 && v.compare(v.size() - 2, 2, "px") == 0) v = v.substr(0, v.size() - 2);
    // python float() trims whitespace; rejects trailing garbage entirely.
    size_t a = v.find_first_not_of(" \t\n\r\f\v");
    size_t b = v.find_last_not_of(" \t\n\r\f\v");
    if (a == std::string::npos) return 1.0;
    v = v.substr(a, b - a + 1);
    static const std::regex float_re(
        R"re(^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$)re");
    if (!std::regex_match(v, float_re)) {
        std::string low = v;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return tolower(c); });
        if (low == "inf" || low == "+inf" || low == "infinity" || low == "+infinity")
            return HUGE_VAL;
        if (low == "-inf" || low == "-infinity") return -HUGE_VAL;
        return 1.0;  // ValueError path
    }
    try {
        return std::stod(v);
    } catch (...) {
        return 1.0;
    }
}

}  // namespace

ElementPtr normalized_svg(const ElementPtr& root, double curve_tolerance) {
    // Serialize the source document and re-parse through the svgelements
    // replication - exactly as python round-trips through ET.tostring.
    std::string data = gr::xml::tostring(*root);
    std::vector<gr::svge::ShapeRec> shapes;
    try {
        shapes = gr::svge::parse_shapes(data);
    } catch (const std::exception&) {
        shapes = {};
    }

    // frame keys: with a viewBox and absolute width/height, svgelements
    // reified viewport coordinates, so viewBox is dropped.
    auto absolute = [&](const char* key) {
        auto v = root->get(key);
        return v && !v->empty() && v->back() != '%';
    };
    bool drop_viewbox = root->has("viewBox") && (absolute("width") || absolute("height"));
    const char* keys_abs[] = {"width", "height"};
    const char* keys_full[] = {"width", "height", "viewBox", "preserveAspectRatio"};

    ElementPtr output = std::make_shared<Element>();
    output->tag = SVGNS + "svg";
    const char** keys = drop_viewbox ? keys_abs : keys_full;
    size_t nkeys = drop_viewbox ? 2 : 4;
    for (size_t i = 0; i < nkeys; i++) {
        auto v = root->get(keys[i]);
        if (v && !v->empty()) output->set(keys[i], *v);
    }

    auto presentation = [](const gr::svge::ShapeRec& shape, const char* key,
                           const char* fallback) {
        auto it = shape.values.find(key);
        if (it == shape.values.end()) return std::string(fallback);
        return it->second;
    };

    auto append_fill = [&](const std::string& d, const std::string& paint,
                           const std::vector<std::pair<std::string, std::string>>& extra) {
        if (d.empty()) return;
        if (!active_paint(paint, true)) return;
        ElementPtr path = std::make_shared<Element>();
        path->tag = SVGNS + "path";
        path->set("d", d);
        path->set("fill", paint);
        for (auto& kv : extra) {
            if (!kv.second.empty()) path->set(kv.first, kv.second);
        }
        output->append(path);
    };

    const char* dropped[] = {"clip-path",         "mask",        "filter",
                             "stroke-dasharray",  "stroke-dashoffset", "vector-effect",
                             "marker-start",      "marker-mid",  "marker-end"};

    for (const gr::svge::ShapeRec& shape : shapes) {
        const auto& values = shape.values;
        auto vget = [&](const char* key) -> std::string {
            auto it = values.find(key);
            return it == values.end() ? "" : it->second;
        };
        auto vhas = [&](const char* key) { return values.count(key) != 0; };

        if (vget("display") == "none") continue;
        std::string vis = vget("visibility");
        if (vis == "hidden" || vis == "collapse") continue;
        for (const char* key : dropped) {
            std::string val = vhas(key) ? vget(key) : "none";
            bool inert = val.empty() || val == "none" || val == "None";
            std::string keystr(key);
            if (keystr == "stroke-dasharray" || keystr == "stroke-dashoffset")
                inert = inert || val == "0" || val == "0px";
            if (keystr.rfind("marker", 0) == 0) inert = inert || val == "0";
            if (!inert) {
                throw std::runtime_error("Vector expansion cannot represent " +
                                         std::string(key));
            }
        }
        for (const char* key : {"fill", "stroke"}) {
            if (vget(key).find("url(") != std::string::npos) {
                throw std::runtime_error("Vector expansion cannot represent paint servers");
            }
        }
        const std::string& d = shape.d;

        std::string fill = presentation(shape, "fill", "black");
        std::string stroke = presentation(shape, "stroke", "none");
        std::string opacity = vget("opacity");
        std::string fill_rule = vget("fill-rule");
        std::string fill_opacity = vget("fill-opacity");

        std::vector<std::pair<std::string, std::string>> fill_attrs;
        if (vhas("fill-rule")) fill_attrs.emplace_back("fill-rule", fill_rule);
        if (vhas("fill-opacity")) fill_attrs.emplace_back("fill-opacity", fill_opacity);
        if (vhas("opacity")) fill_attrs.emplace_back("opacity", opacity);
        append_fill(d, fill, fill_attrs);

        if (active_paint(stroke, true)) {
            double width = parse_stroke_width(vhas("stroke-width") ? vget("stroke-width") : "1");
            std::vector<std::pair<std::string, std::string>> stroke_attrs;
            stroke_attrs.emplace_back("fill-rule", "evenodd");
            if (vhas("stroke-opacity"))
                stroke_attrs.emplace_back("fill-opacity", vget("stroke-opacity"));
            if (vhas("opacity")) stroke_attrs.emplace_back("opacity", opacity);
            std::string cap = vhas("stroke-linecap") ? vget("stroke-linecap") : "butt";
            std::string join = vhas("stroke-linejoin") ? vget("stroke-linejoin") : "miter";
            double mitre_limit = 4.0;
            if (vhas("stroke-miterlimit")) {
                try {
                    size_t consumed = 0;
                    double parsed = std::stod(vget("stroke-miterlimit"), &consumed);
                    if (consumed == vget("stroke-miterlimit").size()) mitre_limit = parsed;
                } catch (...) {
                    mitre_limit = 4.0;
                }
            }
            std::string stroke_source = d;
            double transform[9];
            const double* transform_ptr = nullptr;
            std::string orig_d = vget("attr.d");
            if (vget("tag") == "path" && !orig_d.empty()) {
                stroke_source = orig_d;
                parse_transform_matrix(vget("transform"), transform);
                transform_ptr = transform;
            }
            for (const std::string& stroke_d :
                 stroke_fill_paths(stroke_source, width, curve_tolerance, cap, join, mitre_limit,
                                   transform_ptr)) {
                append_fill(stroke_d, stroke, stroke_attrs);
            }
        }
    }
    return output;
}

ElementPtr dedupe_identical_paths(ElementPtr& root) {
    std::vector<Element*> paths;
    for (Element* node : root->iter()) {
        if (local_name(node->tag) == "path" && node->has("d")) paths.push_back(node);
    }
    // python key: tuple of .get() values - absent attribute is None, distinct
    // from any string. Encode presence in the key.
    auto encode = [](Element* node, const char* attr) {
        auto v = node->get(attr);
        return v ? "\x01" + *v : std::string("\x02");
    };
    std::set<std::string> seen;
    for (int i = (int)paths.size() - 1; i >= 0; i--) {
        Element* node = paths[i];
        std::string key = encode(node, "d") + encode(node, "fill") +
                          encode(node, "fill-opacity") + encode(node, "opacity");
        if (seen.count(key)) {
            // Normalized output is flat: paths are direct children of root.
            for (auto& child : root->children) {
                if (child.get() == node) {
                    root->remove(child);
                    break;
                }
            }
        } else {
            seen.insert(key);
        }
    }
    return root;
}

// Port of svg_normalize.py additions: class-style inlining, gradient paint
// flattening, mask resolution, translucent folding (upstream commits through
// 3b5319c). Same bit-exactness contract as the rest of this file.

namespace {

// python round() half-to-even for integral rounding.
inline double pyround_even(double v) { return std::nearbyint(v); }

// python "%.9g" % value
std::string format9g(double value) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.9g", value);
    return buf;
}

// python "%.6g" % value
std::string format6g(double value) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6g", value);
    return buf;
}

// python float(str) with full validity check; returns false on ValueError.
bool pyfloat(const std::string& raw, double& out) {
    std::string v = raw;
    size_t a = v.find_first_not_of(" \t\n\r\f\v");
    size_t b = v.find_last_not_of(" \t\n\r\f\v");
    if (a == std::string::npos) return false;
    v = v.substr(a, b - a + 1);
    static const std::regex float_re(
        R"re(^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$)re");
    if (!std::regex_match(v, float_re)) {
        std::string low = v;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return tolower(c); });
        if (low == "inf" || low == "+inf" || low == "infinity" || low == "+infinity") {
            out = HUGE_VAL;
            return true;
        }
        if (low == "-inf" || low == "-infinity") {
            out = -HUGE_VAL;
            return true;
        }
        return false;
    }
    try {
        out = std::stod(v);
        return true;
    } catch (...) {
        return false;
    }
}

// Ordered string map replicating python dict insertion ordering (updates do
// not reorder; new keys append).
struct OrderedMap {
    std::vector<std::pair<std::string, std::string>> items;
    void set(const std::string& key, const std::string& value) {
        for (auto& kv : items) {
            if (kv.first == key) {
                kv.second = value;
                return;
            }
        }
        items.emplace_back(key, value);
    }
    bool has(const std::string& key) const {
        for (auto& kv : items)
            if (kv.first == key) return true;
        return false;
    }
    std::string get(const std::string& key) const {
        for (auto& kv : items)
            if (kv.first == key) return kv.second;
        return "";
    }
};

// inline_class_styles

ElementPtr inline_class_styles_impl(ElementPtr& root) {
    // parent map, python: {child: node for node in root.iter() for child in node}
    std::map<Element*, Element*> parent;
    for (Element* node : root->iter())
        for (auto& child : node->children) parent[child.get()] = node;

    std::vector<Element*> stylesheets;
    for (Element* node : root->iter())
        if (local_name(node->tag) == "style") stylesheets.push_back(node);

    if (stylesheets.empty()) {
        for (Element* node : root->iter()) node->del("class");
        return root;
    }

    std::map<std::string, std::map<std::string, std::string>> rules;
    std::vector<Element*> consumed;
    static const std::regex rule_re(R"re(([^{}]+)\{([^}]*)\})re");
    static const std::regex cls_re(R"re(^\.[A-Za-z_][A-Za-z0-9_-]*$)re");
    auto strip = [](const std::string& s) {
        size_t a = s.find_first_not_of(" \t\n\r\f\v");
        size_t b = s.find_last_not_of(" \t\n\r\f\v");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    for (Element* node : stylesheets) {
        std::string text = node->text;
        bool ok = true;
        for (auto it = std::sregex_iterator(text.begin(), text.end(), rule_re);
             it != std::sregex_iterator(); ++it) {
            std::string selector = strip((*it)[1].str());
            std::string body = (*it)[2].str();
            if (!std::regex_match(selector, cls_re)) {
                ok = false;
                continue;
            }
            std::map<std::string, std::string> props;
            size_t pos = 0;
            while (pos <= body.size()) {
                size_t semi = body.find(';', pos);
                std::string declaration =
                    semi == std::string::npos ? body.substr(pos) : body.substr(pos, semi - pos);
                size_t colon = declaration.find(':');
                if (colon != std::string::npos) {
                    props[strip(declaration.substr(0, colon))] = strip(declaration.substr(colon + 1));
                }
                if (semi == std::string::npos) break;
                pos = semi + 1;
            }
            auto& slot = rules[selector.substr(1)];
            for (auto& kv : props) slot[kv.first] = kv.second;
        }
        // remainder: strip all rules and check nothing else remains
        std::string remainder = std::regex_replace(text, rule_re, "");
        if (ok && strip(remainder).empty()) consumed.push_back(node);
    }
    if (rules.empty() || consumed.size() != stylesheets.size()) return root;

    for (Element* node : root->iter()) {
        auto cls = node->get("class");
        if (!cls) continue;
        // python names.split() - whitespace-split, empties dropped
        std::vector<std::string> names;
        {
            size_t pos = 0;
            while (pos < cls->size()) {
                size_t ws = cls->find_first_of(" \t\n\r\f\v", pos);
                std::string word =
                    cls->substr(pos, ws == std::string::npos ? std::string::npos : ws - pos);
                if (!word.empty()) names.push_back(word);
                if (ws == std::string::npos) break;
                pos = ws + 1;
            }
        }
        // python: if not names.strip() - the raw attribute stripped, i.e. all-ws
        if (strip(*cls).empty()) continue;
        bool missing = false;
        for (auto& n : names)
            if (!rules.count(n)) {
                missing = true;
                break;
            }
        if (missing) continue;
        for (auto& n : names)
            for (auto& kv : rules[n])
                if (!node->has(kv.first)) node->set(kv.first, kv.second);
        node->del("class");
    }
    for (Element* node : consumed) {
        auto it = parent.find(node);
        if (it != parent.end()) {
            for (auto& child : it->second->children)
                if (child.get() == node) {
                    it->second->remove(child);
                    break;
                }
        }
    }
    return root;
}

// gradient machinery

// style-declaration scan helper shared by stop_color/stop_opacity: finds the
// LAST value of a property inside a style attribute (python loops overwrite).
std::string style_property(const std::string& style, const std::string& wanted,
                           const std::string& fallback) {
    std::string value = fallback;
    std::istringstream stream(style);
    std::string declaration;
    while (std::getline(stream, declaration, ';')) {
        size_t colon = declaration.find(':');
        if (colon == std::string::npos) continue;
        auto strip = [](const std::string& s) {
            size_t a = s.find_first_not_of(" \t\n\r\f\v");
            size_t b = s.find_last_not_of(" \t\n\r\f\v");
            return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
        };
        if (strip(declaration.substr(0, colon)) == wanted)
            value = strip(declaration.substr(colon + 1));
    }
    return value;
}

std::string stop_color(Element* stop) {
    std::string value = stop->get("stop-color").value_or("");
    value = style_property(stop->get("style").value_or(""), "stop-color", value);
    size_t a = value.find_first_not_of(" \t\n\r\f\v");
    size_t b = value.find_last_not_of(" \t\n\r\f\v");
    return a == std::string::npos ? "" : value.substr(a, b - a + 1);
}

double stop_opacity(Element* stop) {
    std::string value = stop->get("stop-opacity").value_or("");
    value = style_property(stop->get("style").value_or(""), "stop-opacity", value);
    if (value.empty()) return 1.0;
    double out = 0;
    return pyfloat(value, out) ? out : 1.0;
}

const std::map<std::string, std::array<int, 3>>& css_colors() {
    static const std::map<std::string, std::array<int, 3>> table = {
        {"black", {0, 0, 0}},       {"white", {255, 255, 255}}, {"red", {255, 0, 0}},
        {"green", {0, 128, 0}},     {"blue", {0, 0, 255}},      {"yellow", {255, 255, 0}},
        {"gray", {128, 128, 128}},  {"grey", {128, 128, 128}},  {"orange", {255, 165, 0}},
        {"purple", {128, 0, 128}},  {"brown", {165, 42, 42}},   {"pink", {255, 192, 203}},
        {"cyan", {0, 255, 255}},    {"magenta", {255, 0, 255}}, {"lime", {0, 255, 0}},
        {"navy", {0, 0, 128}},      {"teal", {0, 128, 128}},    {"olive", {128, 128, 0}},
        {"maroon", {128, 0, 0}},    {"silver", {192, 192, 192}},{"aqua", {0, 255, 255}},
        {"fuchsia", {255, 0, 255}}, {"transparent", {0, 0, 0}},
    };
    return table;
}

// _rgb: parse a color to (r,g,b) ints; false when unparseable.
bool parse_rgb(const std::string& raw, std::array<int, 3>& out) {
    std::string color = raw;
    size_t a = color.find_first_not_of(" \t\n\r\f\v");
    size_t b = color.find_last_not_of(" \t\n\r\f\v");
    color = a == std::string::npos ? "" : color.substr(a, b - a + 1);
    std::transform(color.begin(), color.end(), color.begin(),
                   [](unsigned char c) { return tolower(c); });
    auto it = css_colors().find(color);
    if (it != css_colors().end()) {
        out = it->second;
        return true;
    }
    static const std::regex hex_re(R"re(^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$)re");
    std::smatch m;
    if (std::regex_match(color, m, hex_re)) {
        std::string hexpart = m[1].str();
        if (hexpart.size() == 3) {
            std::string expanded;
            for (char c : hexpart) {
                expanded += c;
                expanded += c;
            }
            hexpart = expanded;
        }
        for (int i = 0; i < 3; ++i)
            out[i] = std::stoi(hexpart.substr(i * 2, 2), nullptr, 16);
        return true;
    }
    static const std::regex rgb_re(R"re(^rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)$)re");
    if (std::regex_match(color, m, rgb_re)) {
        for (int i = 0; i < 3; ++i) out[i] = std::stoi(m[i + 1].str());
        return true;
    }
    return false;
}

// _stop_offset: false when unparseable (python None).
bool stop_offset(Element* stop, double& out) {
    std::string raw = stop->get("offset").value_or("0");
    size_t a = raw.find_first_not_of(" \t\n\r\f\v");
    size_t b = raw.find_last_not_of(" \t\n\r\f\v");
    raw = a == std::string::npos ? "" : raw.substr(a, b - a + 1);
    if (!raw.empty() && raw.back() == '%') {
        double v;
        if (!pyfloat(raw.substr(0, raw.size() - 1), v)) return false;
        out = v / 100.0;
        return true;
    }
    return pyfloat(raw, out);
}

using GradientSpec = std::pair<std::vector<double>, std::vector<GradientStop>>;

// _linear_gradient_spec: document-space linear gradient geometry and stops.
std::optional<GradientSpec> linear_gradient_spec(Element* gradient,
                                                 const std::map<std::string, Element*>& by_id,
                                                 int depth) {
    if (depth > 8 || local_name(gradient->tag) != "linearGradient") return std::nullopt;
    if (gradient->has("gradientTransform")) return std::nullopt;
    std::string units = gradient->get("gradientUnits").value_or("objectBoundingBox");
    if (units != "userSpaceOnUse") return std::nullopt;
    std::optional<GradientSpec> inherited;
    bool href_present = false;
    std::string href = gradient->get("href").value_or("");
    if (href.empty()) href = gradient->get("{http://www.w3.org/1999/xlink}href").value_or("");
    if (!href.empty() && href[0] == '#') href_present = true;
    if (href_present) {
        auto it = by_id.find(href.substr(1));
        if (it != by_id.end()) inherited = linear_gradient_spec(it->second, by_id, depth + 1);
    }

    // coordinate(key, default): python returns None when raw is present AND
    // (%-suffixed or unparseable); the default only when raw is absent.
    auto coordinate = [&](const char* key, double def, bool& isnull) -> double {
        auto raw = gradient->get(key);
        if (!raw) {
            isnull = false;
            return def;
        }
        std::string r = *raw;
        size_t a = r.find_first_not_of(" \t\n\r\f\v");
        size_t b = r.find_last_not_of(" \t\n\r\f\v");
        std::string stripped = a == std::string::npos ? "" : r.substr(a, b - a + 1);
        if (!stripped.empty() && stripped.back() == '%') {
            isnull = true;
            return 0;
        }
        double v;
        if (!pyfloat(r, v)) {
            isnull = true;
            return 0;
        }
        isnull = false;
        return v;
    };
    bool nulls[4];
    std::vector<double> coords(4);
    coords[0] = coordinate("x1", 0.0, nulls[0]);
    coords[1] = coordinate("y1", 0.0, nulls[1]);
    coords[2] = coordinate("x2", 1.0, nulls[2]);
    coords[3] = coordinate("y2", 0.0, nulls[3]);
    bool coords_null = nulls[0] || nulls[1] || nulls[2] || nulls[3];

    std::vector<GradientStop> stops;
    for (auto& child : gradient->children) {
        if (local_name(child->tag) != "stop") continue;
        double offset;
        if (!stop_offset(child.get(), offset)) continue;
        std::array<int, 3> color;
        if (!parse_rgb(stop_color(child.get()), color)) continue;
        stops.push_back({std::min(1.0, std::max(0.0, offset)), color, stop_opacity(child.get())});
    }
    if (inherited) {
        if (coords_null) {
            coords = inherited->first;
            coords_null = false;
        }
        if (stops.empty()) stops = inherited->second;
    }
    if (coords_null || stops.empty()) return std::nullopt;
    std::sort(stops.begin(), stops.end());
    return GradientSpec{coords, stops};
}

// _encode_gradient_spec
std::string encode_gradient_spec(const std::vector<double>& coords,
                                 const std::vector<GradientStop>& stops) {
    std::string geometry;
    for (size_t i = 0; i < coords.size(); ++i) {
        if (i) geometry += ",";
        geometry += format9g(coords[i]);
    }
    std::string encoded;
    for (size_t i = 0; i < stops.size(); ++i) {
        if (i) encoded += ";";
        char buf[160];
        snprintf(buf, sizeof buf, "%s:%d,%d,%d,%s", format9g(stops[i].offset).c_str(),
                 stops[i].color[0], stops[i].color[1], stops[i].color[2],
                 format6g(stops[i].alpha).c_str());
        encoded += buf;
    }
    return geometry + "|" + encoded;
}

}  // namespace

// decode_gradient_spec - inverse of encode, shared with output recoloring.
std::pair<std::vector<double>, std::vector<GradientStop>> decode_gradient_spec(
    const std::string& spec) {
    size_t bar = spec.find('|');
    std::string geometry = spec.substr(0, bar);
    std::string encoded = spec.substr(bar + 1);
    std::vector<double> coords;
    std::istringstream gs(geometry);
    std::string part;
    while (std::getline(gs, part, ',')) coords.push_back(std::stod(part));
    std::vector<GradientStop> stops;
    std::istringstream es(encoded);
    std::string piece;
    while (std::getline(es, piece, ';')) {
        size_t colon = piece.find(':');
        GradientStop stop;
        stop.offset = std::stod(piece.substr(0, colon));
        std::istringstream rs(piece.substr(colon + 1));
        std::string chan;
        std::vector<std::string> channels;
        while (std::getline(rs, chan, ',')) channels.push_back(chan);
        stop.color = {std::stoi(channels[0]), std::stoi(channels[1]), std::stoi(channels[2])};
        stop.alpha = std::stod(channels[3]);
        stops.push_back(stop);
    }
    return {coords, stops};
}

namespace {

// _gradient_average: weighted average color and opacity of gradient stops.
std::optional<std::pair<std::array<int, 3>, double>> gradient_average(
    Element* gradient, const std::map<std::string, Element*>& by_id, int depth) {
    if (depth > 8) return std::nullopt;
    std::string href = gradient->get("href").value_or("");
    if (href.empty()) href = gradient->get("{http://www.w3.org/1999/xlink}href").value_or("");
    if (gradient->children.empty() && !href.empty() && href[0] == '#') {
        auto it = by_id.find(href.substr(1));
        if (it != by_id.end()) return gradient_average(it->second, by_id, depth + 1);
    }
    std::vector<GradientStop> stops;
    for (auto& child : gradient->children) {
        if (local_name(child->tag) != "stop") continue;
        // python: float(stop.get("offset", "0")) - NO percent handling here
        double offset;
        if (!pyfloat(child->get("offset").value_or("0"), offset)) continue;
        std::array<int, 3> color;
        if (!parse_rgb(stop_color(child.get()), color)) continue;
        stops.push_back({std::min(1.0, std::max(0.0, offset)), color, stop_opacity(child.get())});
    }
    if (stops.empty()) return std::nullopt;
    std::sort(stops.begin(), stops.end());
    const int samples = 17;
    double total[3] = {0, 0, 0};
    double alpha = 0;
    for (int index = 0; index < samples; ++index) {
        double position = index / (double)(samples - 1);
        GradientStop low = stops.front(), high = stops.back();
        for (size_t i = 0; i + 1 < stops.size(); ++i) {
            if (stops[i].offset <= position && position <= stops[i + 1].offset) {
                low = stops[i];
                high = stops[i + 1];
                break;
            }
        }
        double span = high.offset - low.offset;
        double mix = span <= 1e-12 ? 0.0 : (position - low.offset) / span;
        for (int ch = 0; ch < 3; ++ch)
            total[ch] += low.color[ch] + (high.color[ch] - low.color[ch]) * mix;
        alpha += low.alpha + (high.alpha - low.alpha) * mix;
    }
    std::array<int, 3> rgb;
    for (int ch = 0; ch < 3; ++ch) rgb[ch] = (int)pyround_even(total[ch] / samples);
    return std::make_pair(rgb, alpha / samples);
}

// python "#%02x%02x%02x" % rgb
std::string hex_color(const std::array<int, 3>& rgb) {
    char buf[8];
    snprintf(buf, sizeof buf, "#%02x%02x%02x", rgb[0], rgb[1], rgb[2]);
    return buf;
}

}  // namespace

// flatten_gradient_paints: replace url(#gradient) fills/strokes with the
// gradient's average color, recording positional specs in data-grad.
ElementPtr flatten_gradient_paints_impl(ElementPtr& root) {
    std::map<std::string, Element*> by_id;
    for (Element* node : root->iter()) {
        std::string ln = local_name(node->tag);
        if ((ln == "linearGradient" || ln == "radialGradient") && node->has("id"))
            by_id[node->get("id").value()] = node;
    }
    if (by_id.empty()) return root;

    static const std::regex url_re(R"re(^url\(#([^)]+)\)\s*(.*)$)re");
    struct Resolved {
        std::array<int, 3> rgb;
        double alpha;
        std::string encoded;
        bool has_spec = false;
    };
    auto resolve = [&](const std::string& raw) -> std::optional<Resolved> {
        std::string value = raw;
        size_t a = value.find_first_not_of(" \t\n\r\f\v");
        size_t b = value.find_last_not_of(" \t\n\r\f\v");
        value = a == std::string::npos ? "" : value.substr(a, b - a + 1);
        std::smatch m;
        if (!std::regex_match(value, m, url_re)) return std::nullopt;
        auto it = by_id.find(m[1].str());
        if (it == by_id.end()) return std::nullopt;
        auto averaged = gradient_average(it->second, by_id, 0);
        if (!averaged) return std::nullopt;
        Resolved out;
        out.rgb = averaged->first;
        out.alpha = averaged->second;
        if (auto spec = linear_gradient_spec(it->second, by_id, 0)) {
            out.encoded = encode_gradient_spec(spec->first, spec->second);
            out.has_spec = true;
        }
        return out;
    };

    for (Element* node : root->iter()) {
        for (const char* key : {"fill", "stroke"}) {
            auto raw = node->get(key);
            if (!raw) continue;
            auto resolved = resolve(*raw);
            if (!resolved) continue;
            node->set(key, hex_color(resolved->rgb));
            if (resolved->has_spec && std::string(key) == "fill" && !node->has("transform"))
                node->set("data-grad", resolved->encoded);
            if (resolved->alpha < 1.0) {
                std::string opacity_key =
                    std::string(key) == "fill" ? "fill-opacity" : "stroke-opacity";
                double previous = 1.0;
                auto prev = node->get(opacity_key);
                if (prev) {
                    double v;
                    if (pyfloat(*prev, v)) previous = v;
                }
                node->set(opacity_key, format6g(previous * resolved->alpha));
            }
        }
        auto style = node->get("style");
        if (style && style->find("url(#") != std::string::npos) {
            std::vector<std::string> declarations;
            bool changed = false;
            std::istringstream stream(*style);
            std::string declaration;
            while (std::getline(stream, declaration, ';')) {
                size_t colon = declaration.find(':');
                if (colon == std::string::npos) {
                    size_t da = declaration.find_first_not_of(" \t\n\r\f\v");
                    if (da != std::string::npos) declarations.push_back(declaration);
                    continue;
                }
                std::string key = declaration.substr(0, colon);
                size_t ka = key.find_first_not_of(" \t\n\r\f\v");
                size_t kb = key.find_last_not_of(" \t\n\r\f\v");
                key = ka == std::string::npos ? "" : key.substr(ka, kb - ka + 1);
                std::string value = declaration.substr(colon + 1);
                if (key == "fill" || key == "stroke") {
                    auto resolved = resolve(value);
                    if (resolved) {
                        if (resolved->has_spec && key == "fill" && !node->has("transform"))
                            node->set("data-grad", resolved->encoded);
                        declarations.push_back(key + ":" + hex_color(resolved->rgb));
                        if (resolved->alpha < 1.0) {
                            std::string opacity_key =
                                key == "fill" ? "fill-opacity" : "stroke-opacity";
                            declarations.push_back(opacity_key + ":" + format6g(resolved->alpha));
                        }
                        changed = true;
                        continue;
                    }
                }
                declarations.push_back(declaration);
            }
            if (changed) {
                std::string joined;
                for (size_t i = 0; i < declarations.size(); ++i) {
                    if (i) joined += ";";
                    joined += declarations[i];
                }
                node->set("style", joined);
            }
        }
    }
    return root;
}

namespace {

// _assemble_nonzero / _assemble_evenodd - exact winding-rule fill geometry

// python _signed_area: shoelace sum/2 over closing pairs.
double signed_area_pairs(const std::vector<Pair>& xy) {
    double total = 0;
    size_t n = xy.size();
    for (size_t i = 0; i < n; ++i) {
        auto& p1 = xy[i];
        auto& p2 = xy[(i + 1) % n];
        total += p1.first * p2.second - p2.first * p1.second;
    }
    return total / 2;
}

// Polygon-or-buffer(0) construction shared by both assembly rules; contributes
// the Polygon members in shapely order (bare Polygon itself, else .geoms).
void push_polygon_parts(std::vector<Geom>& out, const std::vector<Pair>& xy) {
    Geom poly = gr::geos::create_polygon(xy);
    if (!gr::geos::is_valid(poly.get())) poly = gr::geos::buffer_zero(poly.get());
    if (!poly || gr::geos::is_empty(poly.get())) return;
    if (gr::geos::type_id(poly.get()) == gr::geos::TYPE_POLYGON) {
        out.push_back(std::move(poly));
    } else {
        int n = gr::geos::api().GetNumGeometries_r(gr::geos::context(), poly.get());
        for (int i = 0; i < n; ++i) {
            const void* part = gr::geos::api().GetGeometryN_r(gr::geos::context(), poly.get(), i);
            if (part && gr::geos::type_id(const_cast<GeometryPtr>(part)) == gr::geos::TYPE_POLYGON)
                out.push_back(Geom(gr::geos::clone(const_cast<GeometryPtr>(part))));
        }
    }
}

Geom assemble_nonzero(const std::vector<std::vector<Pair>>& contours) {
    std::vector<Geom> pos_storage, neg_storage;
    std::vector<GeometryPtr> positive, negative;
    for (const auto& xy : contours) {
        bool pos = signed_area_pairs(xy) >= 0;
        std::vector<Geom> parts;
        push_polygon_parts(parts, xy);
        for (auto& p : parts) {
            if (pos) {
                pos_storage.push_back(std::move(p));
                positive.push_back(pos_storage.back().get());
            } else {
                neg_storage.push_back(std::move(p));
                negative.push_back(neg_storage.back().get());
            }
        }
    }
    if (positive.empty() && negative.empty()) return Geom();
    Geom posu, negu;
    if (!positive.empty()) posu = gr::geos::unary_union(positive);
    if (!negative.empty()) negu = gr::geos::unary_union(negative);
    if (!posu) return negu;
    if (!negu) return posu;
    return gr::geos::symmetric_difference(posu.get(), negu.get());
}

Geom assemble_evenodd(const std::vector<std::vector<Pair>>& contours) {
    std::vector<Geom> polygons;
    for (const auto& xy : contours) push_polygon_parts(polygons, xy);
    if (polygons.empty()) return Geom();
    Geom result = Geom(gr::geos::clone(polygons[0].get()));
    for (size_t i = 1; i < polygons.size(); ++i)
        result = gr::geos::symmetric_difference(result.get(), polygons[i].get());
    return result;
}

// _shape_geometry: flattened shapely geometry of one leaf shape (no transform)

Geom shape_geometry(Element* node, double tolerance, const std::string& fill_rule) {
    std::string tag = local_name(node->tag);
    if (node->has("transform")) return Geom();
    if (tag == "path") {
        auto contours = sample_contours(node->get("d").value_or(""), tolerance);
        if (contours.empty()) return Geom();
        if (fill_rule == "evenodd") return assemble_evenodd(contours);
        return assemble_nonzero(contours);
    }
    if (tag == "rect") {
        // python float(node.get(key, 0) or 0): empty/missing -> 0
        auto num = [&](const char* key, bool& ok) -> double {
            auto v = node->get(key);
            if (!v || v->empty()) return 0.0;
            double out;
            if (!pyfloat(*v, out)) {
                ok = false;
                return 0;
            }
            return out;
        };
        bool ok = true;
        double x = num("x", ok), y = num("y", ok), w = num("width", ok), h = num("height", ok);
        if (!ok) return Geom();
        if (w <= 0 || h <= 0 || node->has("rx")) return Geom();
        return gr::geos::create_polygon({{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}});
    }
    if (tag == "circle" || tag == "ellipse") {
        auto num = [&](const char* key, bool& ok) -> double {
            auto v = node->get(key);
            if (!v || v->empty()) return 0.0;
            double out;
            if (!pyfloat(*v, out)) {
                ok = false;
                return 0;
            }
            return out;
        };
        bool ok = true;
        double cx = num("cx", ok), cy = num("cy", ok), rx, ry;
        if (tag == "circle") {
            rx = ry = num("r", ok);
        } else {
            rx = num("rx", ok);
            ry = num("ry", ok);
        }
        if (!ok) return Geom();
        if (rx <= 0 || ry <= 0) return Geom();
        double pi = 3.141592653589793;
        int steps = std::max(32, (int)(2 * pi * std::max(rx, ry) / std::max(tolerance * 4, 1e-6)));
        std::vector<Pair> ring;
        ring.reserve(steps);
        for (int i = 0; i < steps; ++i)
            ring.emplace_back(cx + rx * std::cos(2 * pi * i / steps),
                              cy + ry * std::sin(2 * pi * i / steps));
        return gr::geos::create_polygon(ring);
    }
    if (tag == "polygon" || tag == "polyline") {
        static const std::regex num_re(R"re(-?[\d.]+(?:e-?\d+)?)re");
        std::string points = node->get("points").value_or("");
        std::vector<double> numbers;
        for (auto it = std::sregex_iterator(points.begin(), points.end(), num_re);
             it != std::sregex_iterator(); ++it) {
            // python float(v) raises on garbage like '.'; propagate as an error
            // exactly like python's uncaught ValueError would.
            numbers.push_back(std::stod(it->str()));
        }
        std::vector<Pair> xy;
        for (size_t i = 0; i + 1 < numbers.size(); i += 2)
            xy.emplace_back(numbers[i], numbers[i + 1]);
        if (xy.size() < 2) return Geom();
        if (tag == "polyline") return Geom();  // open centerline: not filled geometry
        if (xy.size() < 3) return Geom();
        return gr::geos::create_polygon(xy);
    }
    return Geom();
}

// _mask_geometry: union of the white-painted content shapes of a simple mask.
Geom mask_geometry(Element* mask, double tolerance) {
    auto mt = mask->get("mask-type");
    if (mt && *mt != "alpha") return Geom();
    std::vector<Geom> storage;
    std::vector<GeometryPtr> pieces;
    for (Element* node : mask->iter()) {
        if (node == mask) continue;
        if (local_name(node->tag) == "g") {
            if (node->has("transform")) return Geom();
            continue;
        }
        std::string fill = node->get("fill").value_or("black");
        {
            size_t a = fill.find_first_not_of(" \t\n\r\f\v");
            size_t b = fill.find_last_not_of(" \t\n\r\f\v");
            fill = a == std::string::npos ? "" : fill.substr(a, b - a + 1);
            std::transform(fill.begin(), fill.end(), fill.begin(),
                           [](unsigned char c) { return tolower(c); });
        }
        if (fill == "black" || fill == "#000" || fill == "#000000" || fill == "none") continue;
        if (node->has("transform") || fill.find("url(") != std::string::npos) return Geom();
        Geom geometry = shape_geometry(node, tolerance, node->get("fill-rule").value_or(""));
        if (!geometry) return Geom();
        storage.push_back(std::move(geometry));
        pieces.push_back(storage.back().get());
    }
    if (pieces.empty()) return Geom();
    return gr::geos::unary_union(pieces);
}

}  // namespace

// resolve_simple_masks: bake simple alpha-mask clipping into plain intersected
// fill geometry.
ElementPtr resolve_simple_masks_impl(ElementPtr& root, double tolerance) {
    static const std::regex maskref_re(R"re(^url\(#([^)]+)\)$)re");
    std::map<Element*, Element*> parent;
    for (Element* node : root->iter())
        for (auto& child : node->children) parent[child.get()] = node;
    std::map<std::string, Element*> masks;
    for (Element* node : root->iter())
        if (local_name(node->tag) == "mask" && node->has("id"))
            masks[node->get("id").value()] = node;
    if (masks.empty()) return root;

    bool changed = false;
    // python iterates list(root.iter()) - a snapshot, so tree surgery inside
    // the loop is safe.
    std::vector<Element*> snapshot = root->iter();
    for (Element* node : snapshot) {
        auto ref = node->get("mask");
        if (!ref) continue;
        std::string stripped = *ref;
        {
            size_t a = stripped.find_first_not_of(" \t\n\r\f\v");
            size_t b = stripped.find_last_not_of(" \t\n\r\f\v");
            stripped = a == std::string::npos ? "" : stripped.substr(a, b - a + 1);
        }
        std::smatch m;
        if (!std::regex_match(stripped, m, maskref_re)) continue;
        auto mit = masks.find(m[1].str());
        if (mit == masks.end()) continue;
        if (node->has("transform")) continue;
        Geom maskgeom = mask_geometry(mit->second, tolerance);
        if (!maskgeom || gr::geos::is_empty(maskgeom.get())) continue;

        ElementPtr replacement = std::make_shared<Element>();
        replacement->tag = SVGNS + "g";
        bool emitted_any = false;

        // emit(geometry, attrs, target): python emits evenodd-filled paths per
        // polygon member with attribute order: carry-order, fill-rule, d.
        auto emit = [&](GeometryPtr geometry, const OrderedMap& attrs) {
            if (!geometry || gr::geos::is_empty(geometry)) return;
            for (auto& poly : extract_polygons(geometry)) {
                Geom rebuilt = build_polygon(poly);
                if (!rebuilt || gr::geos::is_empty(rebuilt.get())) continue;
                if (gr::geos::area(rebuilt.get()) <= 0) continue;
                std::string d = polygon_path(poly);
                if (d.empty()) continue;
                ElementPtr path = std::make_shared<Element>();
                path->tag = SVGNS + "path";
                for (auto& kv : attrs.items) path->set(kv.first, kv.second);
                path->set("fill-rule", "evenodd");
                path->set("d", d);
                replacement->append(path);
                emitted_any = true;
            }
        };

        // harvest(element, inherited, root_node): recursive clipping walk.
        // Returns false when anything unrepresentable is encountered.
        std::function<bool(Element*, OrderedMap, bool)> harvest =
            [&](Element* element, OrderedMap inherited, bool root_node) -> bool {
            OrderedMap carry = inherited;
            for (const char* key : {"fill", "fill-opacity", "opacity"}) {
                auto v = element->get(key);
                if (v) carry.set(key, *v);
            }
            std::string blend;
            auto bm = element->get("mix-blend-mode");
            if (bm) blend = *bm;
            blend = style_property(element->get("style").value_or(""), "mix-blend-mode", blend);
            if (!blend.empty()) carry.set("mix-blend-mode", blend);
            if (element->has("transform") || (element->has("mask") && !root_node)) return false;
            std::string tag = local_name(element->tag);
            if (tag == "g" || tag == "svg") {
                for (auto& child : element->children)
                    if (!harvest(child.get(), carry, false)) return false;
                return true;
            }
            if (tag == "path" || tag == "rect" || tag == "circle" || tag == "ellipse" ||
                tag == "polygon") {
                if (carry.get("fill").find("url(") != std::string::npos) return false;
                Geom geometry = shape_geometry(element, tolerance, "");
                if (!geometry) return false;
                Geom clipped = gr::geos::intersection(geometry.get(), maskgeom.get());
                if (clipped) {
                    int tid = gr::geos::type_id(clipped.get());
                    if (tid != gr::geos::TYPE_POLYGON && tid != gr::geos::TYPE_MULTIPOLYGON &&
                        !gr::geos::is_empty(clipped.get())) {
                        clipped = gr::geos::buffer_zero(clipped.get());
                    }
                }
                // paint: drop empty fill, default fill #000000, carry data-grad
                OrderedMap paint;
                for (auto& kv : carry.items) {
                    if (kv.first == "fill" && kv.second.empty()) continue;
                    paint.set(kv.first, kv.second);
                }
                if (!paint.has("fill")) paint.set("fill", "#000000");
                auto dg = element->get("data-grad");
                if (dg) paint.set("data-grad", *dg);
                emit(clipped.get(), paint);
                return true;
            }
            if (tag == "title" || tag == "desc" || tag == "metadata") return true;
            return false;
        };

        if (!harvest(node, OrderedMap(), true) || replacement->children.empty()) continue;
        auto pit = parent.find(node);
        if (pit == parent.end()) continue;
        Element* holder = pit->second;
        size_t index = 0;
        bool found = false;
        for (size_t i = 0; i < holder->children.size(); ++i)
            if (holder->children[i].get() == node) {
                index = i;
                found = true;
                break;
            }
        if (!found) continue;
        ElementPtr nodeptr;
        for (auto& c : holder->children)
            if (c.get() == node) {
                nodeptr = c;
                break;
            }
        holder->remove(nodeptr);
        // replacement inherits the original node's opacity attributes only,
        // in the original attribute order.
        for (auto& attr : node->attrs)
            if (attr.name == "opacity" || attr.name == "fill-opacity")
                replacement->set(attr.name, attr.value);
        holder->insert(index, replacement);
        changed = true;
    }
    if (changed) {
        for (auto& kv : masks) {
            Element* mask = kv.second;
            bool used = false;
            for (Element* n : root->iter()) {
                auto ref = n->get("mask");
                if (!ref) continue;
                std::string stripped = *ref;
                size_t a = stripped.find_first_not_of(" \t\n\r\f\v");
                size_t b = stripped.find_last_not_of(" \t\n\r\f\v");
                stripped = a == std::string::npos ? "" : stripped.substr(a, b - a + 1);
                std::smatch mm;
                if (std::regex_match(stripped, mm, maskref_re) && mm[1].str() == mask->get("id").value_or("")) {
                    used = true;
                    break;
                }
            }
            auto pit = parent.find(mask);
            if (!used && pit != parent.end()) {
                for (auto& child : pit->second->children)
                    if (child.get() == mask) {
                        pit->second->remove(child);
                        break;
                    }
            }
        }
    }
    return root;
}

namespace {

// _composite_hex: SVG 'over' compositing of a translucent wash on opaque paint.
std::string composite_hex(const std::array<int, 3>& over, double alpha,
                          const std::array<int, 3>& under) {
    int channels[3];
    for (int i = 0; i < 3; ++i) {
        int c = (int)pyround_even(alpha * over[i] + (1 - alpha) * under[i]);
        channels[i] = std::min(255, std::max(0, c));
    }
    char buf[8];
    snprintf(buf, sizeof buf, "#%02x%02x%02x", channels[0], channels[1], channels[2]);
    return buf;
}

}  // namespace

// fold_uniform_translucents: composite uniform translucent washes into the
// opaque paint beneath them.
ElementPtr fold_uniform_translucents_impl(ElementPtr& root, double tolerance) {
    struct Leaf {
        Element* node;
        OrderedMap attrs;
    };
    std::vector<Leaf> leaves;
    bool bail = false;

    std::function<void(Element*, OrderedMap)> walk = [&](Element* node, OrderedMap inherited) {
        OrderedMap carry = inherited;
        for (const char* key : {"fill", "fill-opacity", "opacity"}) {
            auto v = node->get(key);
            if (v) carry.set(key, *v);
        }
        if (auto bm = node->get("mix-blend-mode")) carry.set("mix-blend-mode", *bm);
        std::string style = node->get("style").value_or("");
        std::istringstream stream(style);
        std::string declaration;
        while (std::getline(stream, declaration, ';')) {
            size_t colon = declaration.find(':');
            if (colon == std::string::npos) continue;
            auto strip = [](const std::string& s) {
                size_t a = s.find_first_not_of(" \t\n\r\f\v");
                size_t b = s.find_last_not_of(" \t\n\r\f\v");
                return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
            };
            std::string key = strip(declaration.substr(0, colon));
            if (key == "fill" || key == "fill-opacity" || key == "opacity" ||
                key == "mix-blend-mode")
                carry.set(key, strip(declaration.substr(colon + 1)));
        }
        std::string tag = local_name(node->tag);
        if (node->has("transform") || node->has("mask") || node->has("clip-path")) {
            bail = true;
            return;
        }
        if (tag == "g" || tag == "svg") {
            for (auto& child : node->children) walk(child.get(), carry);
        } else if (tag == "path" || tag == "rect" || tag == "circle" || tag == "ellipse" ||
                   tag == "polygon") {
            auto stroke = node->get("stroke");
            if (stroke && *stroke != "none") {
                bail = true;
                return;
            }
            leaves.push_back({node, carry});
        } else if (tag != "defs" && tag != "metadata" && tag != "title" && tag != "desc" &&
                   tag != "linearGradient" && tag != "radialGradient" && tag != "stop") {
            bail = true;
        }
    };
    walk(root.get(), OrderedMap());
    if (bail || leaves.size() < 2) return root;

    struct Record {
        Element* node;
        std::array<int, 3> rgb;
        double alpha;
        Geom geometry;
        std::string blend;
        double group_opacity;
    };
    std::vector<Record> records;
    for (auto& leaf : leaves) {
        std::string paint = leaf.attrs.get("fill");
        if (paint.empty()) paint = "#000";
        {
            size_t a = paint.find_first_not_of(" \t\n\r\f\v");
            size_t b = paint.find_last_not_of(" \t\n\r\f\v");
            paint = a == std::string::npos ? "" : paint.substr(a, b - a + 1);
            std::transform(paint.begin(), paint.end(), paint.begin(),
                           [](unsigned char c) { return tolower(c); });
        }
        if (paint == "none" || paint == "transparent" || paint.find("url(") != std::string::npos)
            continue;
        std::array<int, 3> rgb;
        if (!parse_rgb(paint, rgb)) return root;
        double alpha, group_opacity;
        if (!pyfloat(leaf.attrs.has("opacity") ? leaf.attrs.get("opacity") : "1", alpha))
            return root;
        double fill_opacity;
        if (!pyfloat(leaf.attrs.has("fill-opacity") ? leaf.attrs.get("fill-opacity") : "1",
                     fill_opacity))
            return root;
        group_opacity = alpha;
        alpha = alpha * fill_opacity;
        std::string blend = leaf.attrs.has("mix-blend-mode") ? leaf.attrs.get("mix-blend-mode")
                                                             : "normal";
        {
            size_t a = blend.find_first_not_of(" \t\n\r\f\v");
            size_t b = blend.find_last_not_of(" \t\n\r\f\v");
            blend = a == std::string::npos ? "" : blend.substr(a, b - a + 1);
            std::transform(blend.begin(), blend.end(), blend.begin(),
                           [](unsigned char c) { return tolower(c); });
        }
        Geom geometry = shape_geometry(leaf.node, tolerance, leaf.node->get("fill-rule").value_or(""));
        if (!geometry || gr::geos::is_empty(geometry.get())) return root;
        records.push_back({leaf.node, rgb, alpha, std::move(geometry), blend, group_opacity});
    }
    if (records.size() < 2) return root;

    size_t first = records.size();
    for (size_t i = 0; i < records.size(); ++i)
        if (records[i].alpha < 0.999) {
            first = i;
            break;
        }
    if (first == records.size()) return root;
    // python: any translucent among the records before the first - impossible
    // by construction of first, but transcribed for exactness.
    for (size_t i = 0; i < first; ++i)
        if (records[i].alpha < 0.999) return root;
    Record& over = records[first];
    for (size_t i = first; i < records.size(); ++i) {
        if (records[i].rgb != over.rgb || std::abs(records[i].alpha - over.alpha) > 1e-9)
            return root;
    }
    for (size_t i = first; i < records.size(); ++i)
        if (records[i].blend != over.blend) return root;
    if (over.blend != "normal" && over.blend != "overlay") return root;
    if (first == 0) return root;

    std::vector<GeometryPtr> wash_parts, base_parts;
    for (size_t i = first; i < records.size(); ++i) wash_parts.push_back(records[i].geometry.get());
    for (size_t i = 0; i < first; ++i) base_parts.push_back(records[i].geometry.get());
    Geom wash = gr::geos::unary_union(wash_parts);
    Geom base = gr::geos::unary_union(base_parts);
    if (!wash || gr::geos::is_empty(wash.get()) || !base || gr::geos::is_empty(base.get()))
        return root;
    double slack = std::max(tolerance * 4, gr::geos::length(wash.get()) * 1e-9);
    Geom basebuf = gr::geos::buffer_with_style(base.get(), slack, 8, 1, 1, 5.0);
    Geom extra = gr::geos::difference(wash.get(), basebuf.get());
    Geom washbuf = gr::geos::buffer_with_style(wash.get(), slack, 8, 1, 1, 5.0);
    Geom missing = gr::geos::difference(base.get(), washbuf.get());
    double base_area = gr::geos::area(base.get());
    if (gr::geos::area(extra.get()) > 1e-6 * base_area ||
        gr::geos::area(missing.get()) > 1e-6 * base_area)
        return root;

    std::string recipe;
    for (size_t i = first; i < records.size(); ++i) {
        auto dg = records[i].node->get("data-grad");
        if (!dg) continue;
        auto decoded = decode_gradient_spec(*dg);
        // the wash group's own opacity scales the stops uniformly
        std::vector<GradientStop> scaled;
        for (auto& stop : decoded.second)
            scaled.push_back({stop.offset, stop.color, stop.alpha * records[i].group_opacity});
        recipe = over.blend + "|" + encode_gradient_spec(decoded.first, scaled);
        break;
    }
    for (size_t i = 0; i < first; ++i) {
        if (!recipe.empty()) {
            char under[32];
            snprintf(under, sizeof under, "%d,%d,%d", records[i].rgb[0], records[i].rgb[1],
                     records[i].rgb[2]);
            records[i].node->set("data-comp", recipe + "|" + under);
        }
        records[i].node->set("fill", composite_hex(over.rgb, over.alpha, records[i].rgb));
        records[i].node->del("opacity");
        records[i].node->del("fill-opacity");
    }
    std::map<Element*, Element*> parent;
    for (Element* node : root->iter())
        for (auto& child : node->children) parent[child.get()] = node;
    for (size_t i = first; i < records.size(); ++i) {
        auto pit = parent.find(records[i].node);
        if (pit != parent.end()) {
            for (auto& child : pit->second->children)
                if (child.get() == records[i].node) {
                    pit->second->remove(child);
                    break;
                }
        }
    }
    return root;
}

// leaf_shape_centroid: backing machinery of python primitive_centroid.
std::optional<std::pair<double, double>> leaf_shape_centroid(gr::xml::Element* node,
                                                             double tolerance) {
    Geom g = shape_geometry(node, tolerance, "");
    if (!g || gr::geos::is_empty(g.get())) return std::nullopt;
    Geom c = gr::geos::centroid(g.get());
    if (!c) return std::nullopt;
    double x = 0, y = 0;
    gr::geos::api().GeomGetX_r(gr::geos::context(), c.get(), &x);
    gr::geos::api().GeomGetY_r(gr::geos::context(), c.get(), &y);
    return std::make_pair(x, y);
}

namespace {

// Extern-linkage wrappers over the anonymous-namespace implementations.
struct LinkageHack;
}

ElementPtr inline_class_styles(ElementPtr& root) { return inline_class_styles_impl(root); }
void parse_transform_matrix(const std::string& value, double out[9]) {
    parse_transform_matrix_impl(value, out);
}
ElementPtr flatten_gradient_paints(ElementPtr& root) { return flatten_gradient_paints_impl(root); }
ElementPtr resolve_simple_masks(ElementPtr& root, double tolerance) {
    return resolve_simple_masks_impl(root, tolerance);
}
ElementPtr fold_uniform_translucents(ElementPtr& root, double tolerance) {
    return fold_uniform_translucents_impl(root, tolerance);
}

}  // namespace gr::vf
