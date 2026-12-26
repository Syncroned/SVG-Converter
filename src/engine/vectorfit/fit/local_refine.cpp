// Port of vectorfit/local_refine.py - local affine refinement of already placed primitives.

#include "vectorfit/fit/local_refine.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include "vectorfit/fit/accuracy_fit.hpp"
#include "vectorfit/scene/embedded_shapes.hpp"
#include "vectorfit/recreate.hpp"
#include "vectorfit/fit/region_fit.hpp"
#include "core/optimize.hpp"
#include "raster/rasterops.hpp"

namespace gr::vf {

namespace {
constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";
constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

using XY = std::pair<double, double>;

// recursive search: first descendant (incl. self) with attribute attr == value
ElementPtr find_with_attr(const ElementPtr& root, const std::string& attr, const std::string& value) {
    if (root->get(attr) == value) return root;
    for (auto& child : root->children) {
        auto found = find_with_attr(child, attr, value);
        if (found) return found;
    }
    return nullptr;
}

struct Lattice {
    std::vector<XY> xy;
    std::vector<char> target;
    std::vector<double> weights;
    std::vector<double> xs, ys;
    double step = 0;
};

Lattice make_lattice(const geom::Geometry& source_geom, int resolution) {
    auto b = source_geom.bounds();
    double minx = b[0], miny = b[1], maxx = b[2], maxy = b[3];
    double span = std::max(maxx - minx, maxy - miny);
    double step = std::max(span / resolution, 1e-9);
    // numpy arange float semantics: re-rounded delta, multiplication form.
    std::vector<double> xs = numpy_arange(std::floor(minx / step) * step + step / 2, maxx, step);
    std::vector<double> ys = numpy_arange(std::floor(miny / step) * step + step / 2, maxy, step);
    Lattice lat;
    lat.step = step;
    lat.xs = xs;
    lat.ys = ys;
    size_t nx = xs.size(), ny = ys.size();
    lat.xy.reserve(nx * ny);
    for (double y : ys)
        for (double x : xs) lat.xy.push_back({x, y});
    lat.target = geom::contains_xy(source_geom, lat.xy);
    // EDT of the grid in pixel units, scaled by step
    MaskU8 grid((int)ny, (int)nx);
    for (size_t j = 0; j < ny; ++j)
        for (size_t i = 0; i < nx; ++i) grid((int)j, (int)i) = lat.target[j * nx + i] ? 1 : 0;
    ImageD inside_d = distance_transform_edt(grid);
    MaskU8 inv((int)ny, (int)nx);
    for (size_t j = 0; j < ny; ++j)
        for (size_t i = 0; i < nx; ++i) inv((int)j, (int)i) = lat.target[j * nx + i] ? 0 : 1;
    ImageD outside_d = distance_transform_edt(inv);
    lat.weights.resize(nx * ny);
    for (size_t j = 0; j < ny; ++j)
        for (size_t i = 0; i < nx; ++i) {
            size_t k = j * nx + i;
            double inside = inside_d((int)j, (int)i) * step;
            double outside = outside_d((int)j, (int)i) * step;
            lat.weights[k] = lat.target[k] ? (1 + std::min(4.0, inside / 1.5)) : (1 + std::min(3.0, outside / 1.5));
        }
    return lat;
}

// primitive_mask is imported from geometry_refine (as in python local_refine.py)

// searchsorted with side="right" == upper_bound
int searchsorted_right(const std::vector<double>& arr, double v) {
    return (int)(std::upper_bound(arr.begin(), arr.end(), v) - arr.begin());
}

std::vector<size_t> piece_indices(const std::string& name, const Mat3& matrix, const Lattice& lat) {
    double xs[4] = {0, 1, 0, 1}, ys[4] = {0, 0, 1, 1};
    double mnx = 1e300, mxx = -1e300, mny = 1e300, mxy = -1e300;
    for (int i = 0; i < 4; ++i) {
        double tx = matrix(0, 0) * xs[i] + matrix(0, 1) * ys[i] + matrix(0, 2);
        double ty = matrix(1, 0) * xs[i] + matrix(1, 1) * ys[i] + matrix(1, 2);
        mnx = std::min(mnx, tx); mxx = std::max(mxx, tx);
        mny = std::min(mny, ty); mxy = std::max(mxy, ty);
    }
    int nx = (int)lat.xs.size(), ny = (int)lat.ys.size();
    if (!nx || !ny) return {};
    int ix0 = std::max(0, searchsorted_right(lat.xs, mnx) - 1);
    int ix1 = std::min(nx - 1, searchsorted_right(lat.xs, mxx));
    int iy0 = std::max(0, searchsorted_right(lat.ys, mny) - 1);
    int iy1 = std::min(ny - 1, searchsorted_right(lat.ys, mxy));
    std::vector<size_t> idx;
    if (ix0 <= ix1 && iy0 <= iy1)
        for (int iy = iy0; iy <= iy1; ++iy)
            for (int ix = ix0; ix <= ix1; ++ix) idx.push_back((size_t)iy * nx + ix);
    if (idx.empty()) return idx;
    std::vector<XY> pts;
    pts.reserve(idx.size());
    for (size_t i : idx) pts.push_back(lat.xy[i]);
    auto mask = primitive_mask(name, matrix, pts);
    std::vector<size_t> out;
    for (size_t k = 0; k < idx.size(); ++k)
        if (mask[k]) out.push_back(idx[k]);
    return out;
}

Mat3 scaled(const Mat3& matrix, XY center, double sx, double sy) {
    double cx = center.first, cy = center.second;
    Mat3 local;
    local(0, 0) = sx;  local(0, 1) = 0; local(0, 2) = cx * (1 - sx);
    local(1, 0) = 0;   local(1, 1) = sy; local(1, 2) = cy * (1 - sy);
    local(2, 0) = 0;   local(2, 1) = 0;  local(2, 2) = 1.0;
    return matrix * local;
}

Mat3 rotated(const Mat3& matrix, XY center, double angle) {
    double cx = center.first, cy = center.second;
    double c = std::cos(angle), sn = std::sin(angle);
    Mat3 local;
    local(0, 0) = c;   local(0, 1) = -sn; local(0, 2) = cx * (1 - c) + cy * sn;
    local(1, 0) = sn;  local(1, 1) = c;   local(1, 2) = cy * (1 - c) - cx * sn;
    local(2, 0) = 0;   local(2, 1) = 0;   local(2, 2) = 1.0;
    return matrix * local;
}

geom::Geometry primitive_polygon(const std::string& name, const Mat3& matrix) {
    auto pts = transform_xy(primitive_points(name), matrix);
    geom::Geometry g;
    if (pts.size() >= 3) g.polys.push_back(geom::make_polygon(pts));
    return g;
}

Mat3 piece_matrix(const Piece& piece) {
    Mat3 m;
    m(0, 0) = piece.x.real(); m(0, 1) = piece.y.real(); m(0, 2) = piece.origin.real();
    m(1, 0) = piece.x.imag(); m(1, 1) = piece.y.imag(); m(1, 2) = piece.origin.imag();
    m(2, 0) = 0.0;            m(2, 1) = 0.0;            m(2, 2) = 1.0;
    return m;
}

Mat3 fine_move_matrix(const std::string& name, const Mat3& matrix, const std::vector<double>& params) {
    double dx = params[0], dy = params[1], angle = params[2], scale = params[3], shear = params[4];
    double cx = (name == "square" || name == "full-circle") ? 0.5 : 1.0;
    double cy = cx;
    double c = std::cos(angle), sn = std::sin(angle);
    // linear = rotation @ deformation where
    // rotation = [[c, -sn],[sn, c]], deformation = [[1+scale, shear],[0, 1+scale]]
    double l00 = c * (1 + scale);
    double l01 = c * shear - sn * (1 + scale);
    double l10 = sn * (1 + scale);
    double l11 = sn * shear + c * (1 + scale);
    double ox = cx - (l00 * cx + l01 * cy);
    double oy = cy - (l10 * cx + l11 * cy);
    Mat3 local;
    local(0, 0) = l00; local(0, 1) = l01; local(0, 2) = ox;
    local(1, 0) = l10; local(1, 1) = l11; local(1, 2) = oy;
    local(2, 0) = 0;   local(2, 1) = 0;   local(2, 2) = 1.0;
    Mat3 result = matrix * local;
    result(0, 2) += dx;
    result(1, 2) += dy;
    return result;
}

bool equals_exact_approx(const geom::Geometry& a, const geom::Geometry& b, double tol) {
    // shapely equals_exact: same vertices within tolerance. Approximate via
    // tiny symmetric difference area, adequate for duplicate detection.
    double da = geom::difference(a, b).area() + geom::difference(b, a).area();
    double scale = std::max({1.0, a.area(), b.area()});
    return da <= tol * tol * scale;
}

std::pair<double, double> local_deep_missing_score(const geom::Geometry& source_geom,
                                                   const geom::Geometry& union_geom,
                                                   const geom::Geometry& zone) {
    geom::Geometry missing = geom::intersection(geom::difference(source_geom, union_geom), zone);
    double score = 0.0, deepest = 0.0;
    for (auto& part : missing.polys) {
        geom::Geometry pg;
        pg.polys.push_back(part);
        if (pg.area() <= 1e-8) continue;
        auto rp = geom::representative_point(pg);
        double depth = source_geom.distance_point_boundary(rp.first, rp.second);
        if (depth > 1.0) {
            score += pg.area() * depth * depth;
            deepest = std::max(deepest, depth);
        }
    }
    return {score, deepest};
}

}  // namespace

std::pair<ElementPtr, RimStats> reinforce_curved_rims(ElementPtr root, const geom::Geometry& source_geom,
                                                      double tolerance, int max_count, int max_add,
                                                      double score_threshold) {
    auto pieces = output_pieces(root);
    RimStats stats;
    if (pieces.empty() || source_geom.is_empty()) return {root, stats};
    int budget = std::max(0, std::min(max_add, max_count - (int)pieces.size()));
    if (budget <= 0) return {root, stats};

    std::vector<std::vector<Cplx>> contours;
    for (auto& poly : geom::flat_polygons(source_geom)) {
        std::vector<Cplx> shell;
        for (auto& p : poly.shell) shell.push_back({p.first, p.second});
        contours.push_back(shell);
        for (auto& hole : poly.holes) {
            std::vector<Cplx> ring;
            for (auto& p : hole) ring.push_back({p.first, p.second});
            contours.push_back(ring);
        }
    }
    double minimum_area = std::max(1.0, (12 * tolerance) * (12 * tolerance));
    double minimum_gain = std::max(0.02, (2 * tolerance) * (2 * tolerance));
    struct Raw {
        Piece piece;
        Mat3 matrix;
        geom::Geometry polygon;
    };
    std::vector<Raw> raw;
    for (auto& piece : curved_rims(contours, tolerance, false)) {
        Mat3 matrix = piece_matrix(piece);
        geom::Geometry polygon = primitive_polygon(piece.name, matrix);
        if (polygon.area() >= minimum_area && !polygon.is_empty())
            raw.push_back({piece, matrix, polygon});
    }
    stats.candidates = (int)raw.size();
    if (raw.empty()) return {root, stats};

    std::vector<geom::Geometry> polygons;
    for (auto& p : pieces) polygons.push_back(primitive_polygon(p.name, p.world));
    geom::Geometry current = geom::union_all(polygons);
    std::vector<geom::Geometry> added;
    double reference_gain = -1;
    bool have_reference = false;

    for (int iter = 0; iter < budget; ++iter) {
        geom::Geometry missing = geom::difference(source_geom, current);
        struct Val {
            double score, gain, spill, area;
            const Raw* r;
        };
        std::vector<Val> values;
        for (auto& r : raw) {
            bool dup = false;
            for (auto& ex : added)
                if (equals_exact_approx(r.polygon, ex, 1e-7)) { dup = true; break; }
            if (dup) continue;
            double gain = geom::intersection(r.polygon, missing).area();
            if (gain <= minimum_gain) continue;
            double spill = geom::difference(geom::difference(r.polygon, source_geom), current).area();
            double score = gain - 3.0 * spill;
            if (score > 0) values.push_back({score, gain, spill, r.polygon.area(), &r});
        }
        if (values.empty()) break;
        std::stable_sort(values.begin(), values.end(), [](const Val& a, const Val& b) { return a.score > b.score; });
        if (const char* rf = getenv("GR_RFPROBE")) {
            FILE* f = fopen(rf, "a");
            if (f) {
                fprintf(f, "iter %d nvalues %d\n", (int)added.size(), (int)values.size());
                for (size_t vi = 0; vi < values.size() && vi < 6; ++vi) {
                    auto& v = values[vi];
                    fprintf(f, "  cand score=%.17g gain=%.17g spill=%.17g area=%.17g prim=%s origin=%.17g,%.17g\n",
                            v.score, v.gain, v.spill, v.area, v.r->piece.name.c_str(),
                            v.r->piece.origin.real(), v.r->piece.origin.imag());
                }
                fclose(f);
            }
        }
        auto& best = values[0];
        if (!have_reference) { reference_gain = best.gain; have_reference = true; }
        if (best.score < score_threshold || best.gain < 0.1 * reference_gain) break;

        // parent: existing piece with strongest overlap
        ElementPtr best_parent = nullptr;
        double best_overlap = 0.0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            double overlap = geom::intersection(best.r->polygon, polygons[i]).area();
            if (overlap > best_overlap) {
                best_overlap = overlap;
                best_parent = pieces[i].parent;
            }
        }
        if (!best_parent) {
            best_parent = root;
            for (auto& child : root->children)
                if (child->tag == std::string(SVGNS) + "g") { best_parent = child; break; }
        }
        ElementPtr defs;
        for (auto& child : root->children)
            if (child->tag == std::string(SVGNS) + "defs") { defs = child; break; }
        if (!defs) {
            defs = std::make_shared<Element>();
            defs->tag = std::string(SVGNS) + "defs";
            root->insert(0, defs);
        }
        std::string primitive_id = "primitive-" + best.r->piece.name;
        if (!find_with_attr(defs, "id", primitive_id)) {
            if (find_with_attr(defs, "id", best.r->piece.name)) {
                primitive_id = best.r->piece.name;
            } else {
                ElementPtr shape = xml::parse(*embedded_shape(best.r->piece.name))->children[0]->deepcopy();
                shape->set("id", best.r->piece.name);
                defs->append(shape);
                primitive_id = best.r->piece.name;
            }
        }
        auto use = std::make_shared<Element>();
        use->tag = std::string(SVGNS) + "use";
        use->set(HREFNS, "#" + primitive_id);
        use->set("transform", matrix_text(best.r->matrix));
        best_parent->append(use);
        added.push_back(best.r->polygon);
        current = geom::union_geom(current, best.r->polygon);
    }
    stats.added = (int)added.size();
    return {root, stats};
}

namespace {

struct BoundaryResult {
    int piece = 0;
    std::string primitive;
    Mat3 matrix;
    double base_score = 0, score = 0, improvement = 0;
    std::vector<double> params;
    std::array<double, 4> artifact_zone{};
    std::string kind;
};

std::optional<BoundaryResult> optimize_piece_boundary(const geom::Geometry& source_geom,
                                                      const std::vector<geom::Geometry>& polygons,
                                                      const std::vector<OutputPiece>& pieces, int index,
                                                      const std::array<double, 4>& artifact_zone,
                                                      double step, double pad, double extra_weight = 1.3) {
    const std::string& name = pieces[index].name;
    const Mat3& matrix = pieces[index].world;
    auto pb = polygons[index].bounds();
    double px0 = pb[0] - pad, py0 = pb[1] - pad, px1 = pb[2] + pad, py1 = pb[3] + pad;

    auto grid = [&](double x0, double y0, double x1, double y1, double spacing,
                    std::vector<XY>* out) -> size_t {
        // numpy arange float semantics: re-rounded delta, multiplication form.
        std::vector<double> xs = numpy_arange(std::floor(x0 / spacing) * spacing + spacing / 2, x1, spacing);
        std::vector<double> ys = numpy_arange(std::floor(y0 / spacing) * spacing + spacing / 2, y1, spacing);
        size_t count = xs.size() * ys.size();
        if (xs.size() < 2 || ys.size() < 2) { out->clear(); return count; }
        if (out) {
            out->clear();
            for (double y : ys)
                for (double x : xs) out->push_back({x, y});
        }
        return count;
    };

    std::vector<XY> xy;
    size_t count = grid(px0, py0, px1, py1, step, &xy);
    bool xy_valid = !xy.empty();
    std::vector<double> weights(count, 1.0);
    double zx0 = artifact_zone[0], zy0 = artifact_zone[1], zx1 = artifact_zone[2], zy1 = artifact_zone[3];
    double fx0 = std::max(px0, zx0), fy0 = std::max(py0, zy0), fx1 = std::min(px1, zx1), fy1 = std::min(py1, zy1);
    if (count > 300000) {
        double coarse_step = step * 4;
        std::vector<XY> coarse, fine;
        size_t coarse_count = grid(px0, py0, px1, py1, coarse_step, &coarse);
        size_t fine_count = grid(fx0, fy0, fx1, fy1, step, &fine);
        if (coarse.empty() || fine.empty() || coarse_count + fine_count > 350000) return std::nullopt;
        std::vector<XY> kept;
        for (auto& p : coarse) {
            bool in_fine = p.first >= fx0 && p.first <= fx1 && p.second >= fy0 && p.second <= fy1;
            if (!in_fine) kept.push_back(p);
        }
        xy = kept;
        xy.insert(xy.end(), fine.begin(), fine.end());
        weights.assign(kept.size(), (coarse_step / step) * (coarse_step / step));
        weights.resize(xy.size(), 1.0);
        xy_valid = true;
    }
    if (!xy_valid || xy.size() < 10 || xy.size() > 350000) return std::nullopt;

    auto target = geom::contains_xy(source_geom, xy);
    std::vector<char> other(xy.size(), 0);
    geom::Geometry zone_geom;
    zone_geom.polys.push_back(geom::box(px0, py0, px1, py1));
    for (size_t j = 0; j < polygons.size(); ++j) {
        if ((int)j == index) continue;
        if (!geom::intersects(polygons[j], zone_geom)) continue;
        auto mask = primitive_mask(pieces[j].name, pieces[j].world, xy);
        for (size_t i = 0; i < xy.size(); ++i)
            if (mask[i]) other[i] = 1;
    }

    auto score_fn = [&](const std::vector<double>& params) -> double {
        Mat3 trial = fine_move_matrix(name, matrix, params);
        auto hit = primitive_mask(name, trial, xy);
        double missing = 0, extra = 0;
        for (size_t i = 0; i < xy.size(); ++i) {
            bool covered = other[i] || hit[i];
            if (target[i] && !covered) missing += weights[i];
            if (!target[i] && covered) extra += weights[i];
        }
        return missing + extra_weight * extra;
    };

    std::vector<double> initial(5, 0.0);
    double base = score_fn(initial);
    auto result = gr::minimize_powell(score_fn, initial, 50, 2e-3, 1.0);
    if (!result.finite || result.fun >= base - 0.5) return std::nullopt;
    BoundaryResult out;
    out.piece = index;
    out.primitive = name;
    out.matrix = fine_move_matrix(name, matrix, result.x);
    out.base_score = base;
    out.score = result.fun;
    out.improvement = base - result.fun;
    out.params = result.x;
    out.artifact_zone = artifact_zone;
    return out;
}

}  // namespace

std::pair<ElementPtr, ThinStats> refine_thin_artifacts(ElementPtr root, const geom::Geometry& source_geom,
                                                       int max_pieces, int resolution_scale) {
    auto pieces = output_pieces(root);
    ThinStats stats;
    if (pieces.empty() || source_geom.is_empty()) return {root, stats};
    std::vector<geom::Geometry> polygons;
    for (auto& p : pieces) polygons.push_back(primitive_polygon(p.name, p.world));
    geom::Geometry current = geom::union_all(polygons);
    auto b = source_geom.bounds();
    double span = std::max(b[2] - b[0], b[3] - b[1]);
    double step = std::max(span / resolution_scale, 0.01);
    double pad = std::max(span / 500, 8 * step);
    double minimum_area = std::max(0.05, source_geom.area() * 1e-6);

    struct Comp {
        double area;
        std::string kind;
        geom::Geometry part;
    };
    std::vector<Comp> components;
    for (auto kind : {std::string("missing"), std::string("extra")}) {
        geom::Geometry g = kind == "missing" ? geom::difference(source_geom, current)
                                             : geom::difference(current, source_geom);
        for (auto& part : g.polys) {
            geom::Geometry pg;
            pg.polys.push_back(part);
            if (pg.area() >= minimum_area) components.push_back({pg.area(), kind, pg});
        }
    }
    std::stable_sort(components.begin(), components.end(), [](const Comp& a, const Comp& b) { return a.area > b.area; });

    struct Task {
        int index;
        std::string kind;
        std::array<double, 4> zone;
    };
    std::vector<Task> tasks;
    std::set<int> used;
    for (auto& comp : components) {
        if ((int)tasks.size() >= max_pieces) break;
        auto bb = comp.part.bounds();
        geom::Geometry zone;
        zone.polys.push_back(geom::box(bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad));
        std::vector<std::pair<double, int>> overlaps;
        for (size_t i = 0; i < polygons.size(); ++i) {
            if (used.count((int)i) || !geom::intersects(polygons[i], zone)) continue;
            double contact = geom::intersection(polygons[i], zone).area();
            if (contact > 0) overlaps.push_back({contact, (int)i});
        }
        std::sort(overlaps.begin(), overlaps.end(), std::greater<>());
        for (size_t k = 0; k < std::min<size_t>(2, overlaps.size()); ++k) {
            if ((int)tasks.size() >= max_pieces) break;
            used.insert(overlaps[k].second);
            tasks.push_back({overlaps[k].second, comp.kind, {bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad}});
        }
    }
    stats.targets = (int)tasks.size();

    std::vector<BoundaryResult> optimized;
    for (auto& t : tasks) {
        auto result = optimize_piece_boundary(source_geom, polygons, pieces, t.index, t.zone, step, pad);
        if (result) {
            result->kind = t.kind;
            optimized.push_back(*result);
        }
    }
    stats.optimized = (int)optimized.size();
    std::stable_sort(optimized.begin(), optimized.end(),
              [](const BoundaryResult& a, const BoundaryResult& b) { return a.improvement > b.improvement; });

    current = geom::union_all(polygons);
    double current_iou;
    {
        double uni = geom::union_geom(source_geom, current).area();
        current_iou = uni ? geom::intersection(source_geom, current).area() / uni : 1.0;
    }
    double current_error = geom::difference(source_geom, current).area() + geom::difference(current, source_geom).area();

    for (auto& result : optimized) {
        int index = result.piece;
        geom::Geometry trial_polygon = primitive_polygon(result.primitive, result.matrix);
        std::vector<geom::Geometry> trial_parts;
        for (size_t j = 0; j < polygons.size(); ++j)
            trial_parts.push_back((int)j == index ? trial_polygon : polygons[j]);
        geom::Geometry trial = geom::union_all(trial_parts);
        double trial_missing = geom::difference(source_geom, trial).area();
        double trial_extra = geom::difference(trial, source_geom).area();
        double uni = geom::union_geom(source_geom, trial).area();
        double trial_iou = uni ? geom::intersection(source_geom, trial).area() / uni : 1.0;
        double trial_error = trial_missing + trial_extra;
        if (trial_iou + 1e-9 < current_iou || trial_error >= current_error - 0.005) continue;
        auto pb = polygons[index].bounds();
        geom::Geometry local_zone;
        local_zone.polys.push_back(geom::box(pb[0] - pad, pb[1] - pad, pb[2] + pad, pb[3] + pad));
        auto before_deep = local_deep_missing_score(source_geom, current, local_zone);
        auto trial_deep = local_deep_missing_score(source_geom, trial, local_zone);
        if (trial_deep.second > 1.0 && trial_deep.first > before_deep.first + 1e-6) continue;
        pieces[index].use->set("transform", matrix_text(result.matrix));
        polygons[index] = trial_polygon;
        pieces[index].world = result.matrix;
        current = trial;
        current_iou = trial_iou;
        current_error = trial_error;
        stats.moves += 1;
    }
    return {root, stats};
}

std::pair<ElementPtr, ExpandStats> expand_seams(ElementPtr root, const geom::Geometry& source_geom, int passes) {
    struct Pl {
        ElementPtr parent, use;
        std::string name;
        Mat3 world, parent_world;
    };
    std::vector<Pl> placements;
    std::vector<geom::Geometry> polygons;
    static const std::set<std::string> usable = {"square", "slope", "full-circle", "quarter-circle", "quarter-circle-outline"};
    for (auto& pl : use_placements(root)) {
        std::string href = pl.use->get(HREFNS, "#");
        std::string name = href.empty() || href[0] != '#' ? href : href.substr(1);
        const std::string prefix = "primitive-";
        if (name.compare(0, prefix.size(), prefix) == 0) name = name.substr(prefix.size());
        placements.push_back({pl.parent, pl.use, name, pl.world, pl.parent_world});
        if (usable.count(name))
            polygons.push_back(primitive_polygon(name, pl.world));
        else
            polygons.push_back(geom::Geometry());
    }
    ExpandStats stats;
    stats.pieces = (int)placements.size();
    static const std::set<std::string> solids = {"square", "slope", "full-circle", "quarter-circle"};
    bool any_solid = false;
    for (auto& p : placements)
        if (solids.count(p.name)) any_solid = true;
    if (!any_solid || source_geom.is_empty()) return {root, stats};
    auto before = geometric_metrics(source_geom, root);
    int moves = 0;

    for (int pass_number = 0; pass_number < std::max(0, passes); ++pass_number) {
        geom::Geometry output_geom = geom::union_all(polygons);
        geom::Geometry missing_geom = geom::difference(source_geom, output_geom);
        int changed = 0;
        for (size_t i = 0; i < placements.size(); ++i) {
            if (!solids.count(placements[i].name)) continue;
            const std::string& name = placements[i].name;
            const Mat3& matrix = placements[i].world;
            geom::Geometry old = primitive_polygon(name, matrix);
            double best_score = 0, best_scale = 0;
            Mat3 best_matrix;
            geom::Geometry best_trial;
            bool have_best = false;
            static const XY centers[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0.5, 0.5}};
            for (auto center : centers) {
                for (double scale : {1.0005, 1.001, 1.002, 1.005, 1.01}) {
                    Mat3 trial_matrix = scaled(matrix, center, scale, scale);
                    geom::Geometry trial = primitive_polygon(name, trial_matrix);
                    geom::Geometry buffered = geom::buffer(trial, 1e-8);
                    if (!buffered.covers(old)) continue;
                    geom::Geometry added = geom::difference(trial, old);
                    if (added.is_empty() || added.area() < 1e-8) continue;
                    double gain = geom::intersection(added, missing_geom).area();
                    if (gain <= 1e-6) continue;
                    double spill = geom::difference(geom::difference(added, source_geom), output_geom).area();
                    double score = gain - 3.0 * spill;
                    if (score > 0 && (!have_best || score > best_score || (score == best_score && scale > best_scale))) {
                        have_best = true;
                        best_score = score; best_scale = scale;
                        best_matrix = trial_matrix;
                        best_trial = trial;
                    }
                }
            }
            if (!have_best) continue;
            placements[i].world = best_matrix;
            polygons[i] = best_trial;
            placements[i].use->set("transform", matrix_text(placements[i].parent_world.inverse() * best_matrix));
            ++moves;
            ++changed;
        }
        stats.passes = pass_number + 1;
        if (!changed) break;
    }
    auto after = geometric_metrics(source_geom, root);
    stats.moves = moves;
    if (before && after) {
        stats.initial_iou = std::get<0>(*before);
        stats.final_iou = std::get<0>(*after);
        stats.improved = std::get<0>(*after) > std::get<0>(*before);
    }
    return {root, stats};
}

namespace {

Mat3 deep_move_matrix(const std::string& name, const Mat3& matrix, const std::string& mode,
                      double amount_a, double amount_b) {
    if (mode == "rotate") {
        XY center = (name == "square" || name == "full-circle") ? XY{0.5, 0.5} : XY{1.0, 1.0};
        return rotated(matrix, center, amount_a);
    }
    if (mode == "shear-x") {
        Mat3 m = Mat3::identity();
        m(0, 1) = amount_a;
        return matrix * m;
    }
    if (mode == "shear-y") {
        Mat3 m = Mat3::identity();
        m(1, 0) = amount_a;
        return matrix * m;
    }
    Mat3 trial = matrix;
    trial(0, 2) += amount_a;
    trial(1, 2) += amount_b;
    return trial;
}

struct TranslationEval {
    int piece_index, target_index;
    std::string mode;
    double amount_a, amount_b;
    double iou, missing, extra;
};

TranslationEval evaluate_translation(const geom::Geometry& source_geom,
                                     const std::vector<geom::Geometry>& polygons,
                                     const std::vector<std::pair<std::string, Mat3>>& names,
                                     int piece_index, const std::string& mode, double amount_a, double amount_b,
                                     int target_index) {
    const auto& nm = names[piece_index];
    Mat3 trial_matrix = deep_move_matrix(nm.first, nm.second, mode, amount_a, amount_b);
    geom::Geometry trial_polygon = primitive_polygon(nm.first, trial_matrix);
    std::vector<geom::Geometry> parts;
    for (size_t j = 0; j < polygons.size(); ++j)
        parts.push_back((int)j == piece_index ? trial_polygon : polygons[j]);
    geom::Geometry trial_union = geom::union_all(parts);
    double union_area = geom::union_geom(source_geom, trial_union).area();
    double intersection = geom::intersection(source_geom, trial_union).area();
    double missing = geom::difference(source_geom, trial_union).area();
    double extra = geom::difference(trial_union, source_geom).area();
    return {piece_index, target_index, mode, amount_a, amount_b,
            union_area ? intersection / union_area : 1.0, missing, extra};
}

}  // namespace

std::pair<ElementPtr, SeamStats> close_deep_seams(ElementPtr root, const geom::Geometry& source_geom,
                                                  int max_targets, double iou_budget, double move_margin) {
    struct Pl {
        ElementPtr parent, use;
        std::string name;
        Mat3 world, parent_world;
    };
    std::vector<Pl> placements;
    std::vector<geom::Geometry> polygons;
    std::vector<std::pair<std::string, Mat3>> names;
    static const std::set<std::string> usable = {"square", "slope", "full-circle", "quarter-circle", "quarter-circle-outline"};
    for (auto& pl : use_placements(root)) {
        std::string href = pl.use->get(HREFNS, "#");
        std::string name = href.empty() || href[0] != '#' ? href : href.substr(1);
        const std::string prefix = "primitive-";
        if (name.compare(0, prefix.size(), prefix) == 0) name = name.substr(prefix.size());
        if (!usable.count(name)) continue;
        placements.push_back({pl.parent, pl.use, name, pl.world, pl.parent_world});
        polygons.push_back(primitive_polygon(name, pl.world));
        names.push_back({name, pl.world});
    }
    SeamStats stats;
    stats.pieces = (int)placements.size();
    if (placements.empty() || source_geom.is_empty()) return {root, stats};

    geom::Geometry base_union = geom::union_all(polygons);
    geom::Geometry base_missing_geom = geom::difference(source_geom, base_union);
    std::vector<geom::Geometry> target_parts;
    for (auto& part : base_missing_geom.polys) {
        geom::Geometry pg;
        pg.polys.push_back(part);
        if (pg.area() < 1e-6 || pg.area() > 2.0) continue;
        auto rp = geom::representative_point(pg);
        if (source_geom.distance_point_boundary(rp.first, rp.second) > 1.0)
            target_parts.push_back(pg);
    }
    std::stable_sort(target_parts.begin(), target_parts.end(),
              [](const geom::Geometry& a, const geom::Geometry& b) { return a.area() < b.area(); });
    if ((int)target_parts.size() > max_targets) target_parts.resize(max_targets);
    std::vector<double> target_depths;
    for (auto& t : target_parts) {
        auto rp = geom::representative_point(t);
        target_depths.push_back(source_geom.distance_point_boundary(rp.first, rp.second));
    }
    stats.targets = (int)target_parts.size();
    if (target_parts.empty()) return {root, stats};

    double union_area = geom::union_geom(source_geom, base_union).area();
    double base_iou = union_area ? geom::intersection(source_geom, base_union).area() / union_area : 1.0;
    double base_missing = base_missing_geom.area();
    double base_extra = geom::difference(base_union, source_geom).area();

    struct Task {
        int piece_index, target_index;
        std::string mode;
        double a, b;
    };
    std::vector<Task> tasks;
    for (size_t ti = 0; ti < target_parts.size(); ++ti) {
        auto& target = target_parts[ti];
        std::vector<int> nearby;
        for (size_t i = 0; i < polygons.size(); ++i)
            if (polygons[i].distance(target) < 1.0) nearby.push_back((int)i);
        auto bb = target.bounds();
        double extent = std::max(bb[2] - bb[0], bb[3] - bb[1]);
        std::set<double> amount_set = {0.03, 0.08, 0.16, std::min(0.6, std::max(0.16, 0.3 * extent))};
        for (int pi : nearby) {
            for (double amount : amount_set) {
                for (auto dxy : {XY{amount, 0.0}, {-amount, 0.0}, {0.0, amount}, {0.0, -amount},
                                 {amount, amount}, {amount, -amount}, {-amount, amount}, {-amount, -amount}})
                    tasks.push_back({pi, (int)ti, "translate", dxy.first, dxy.second});
            }
            for (double angle : {-0.006, -0.003, -0.002, -0.001, 0.001, 0.002, 0.003, 0.006})
                tasks.push_back({pi, (int)ti, "rotate", angle, 0.0});
            for (double shear : {-0.005, -0.002, -0.001, 0.001, 0.002, 0.005})
                for (auto smode : {std::string("shear-x"), std::string("shear-y")})
                    tasks.push_back({pi, (int)ti, smode, shear, 0.0});
        }
    }
    stats.candidates = (int)tasks.size();
    if (tasks.empty()) return {root, stats};

    std::vector<TranslationEval> results;
    results.reserve(tasks.size());
    for (auto& t : tasks)
        results.push_back(evaluate_translation(source_geom, polygons, names, t.piece_index, t.mode, t.a, t.b, t.target_index));

    struct Choice {
        double closure, mismatch_gain, iou;
        int piece_index;
        std::string mode;
        double a, b;
    };
    std::vector<std::pair<int, std::vector<Choice>>> choices;
    for (size_t ti = 0; ti < target_parts.size(); ++ti) {
        std::vector<Choice> values;
        for (auto& res : results) {
            if (res.target_index != (int)ti || res.iou < base_iou - iou_budget) continue;
            auto& nm = names[res.piece_index];
            Mat3 trial_matrix = deep_move_matrix(nm.first, nm.second, res.mode, res.amount_a, res.amount_b);
            geom::Geometry trial_polygon = primitive_polygon(nm.first, trial_matrix);
            double closure = geom::intersection(target_parts[ti], trial_polygon).area() / target_parts[ti].area();
            if (closure > 0.5)
                values.push_back({closure, (base_missing + base_extra) - (res.missing + res.extra), res.iou,
                                  res.piece_index, res.mode, res.amount_a, res.amount_b});
        }
        if (!values.empty()) {
            std::stable_sort(values.begin(), values.end(), [](const Choice& x, const Choice& y) {
                if (x.closure != y.closure) return x.closure > y.closure;
                if (x.mismatch_gain != y.mismatch_gain) return x.mismatch_gain > y.mismatch_gain;
                if (x.iou != y.iou) return x.iou > y.iou;
                if (x.piece_index != y.piece_index) return x.piece_index > y.piece_index;
                if (x.mode != y.mode) return x.mode > y.mode;
                if (x.a != y.a) return x.a > y.a;
                return x.b > y.b;
            });
            if (values.size() > 12) values.resize(12);
            choices.push_back({(int)ti, values});
        }
    }
    std::stable_sort(choices.begin(), choices.end(), [&](const std::pair<int, std::vector<Choice>>& x,
                                                  const std::pair<int, std::vector<Choice>>& y) {
        if (target_depths[x.first] != target_depths[y.first]) return target_depths[x.first] > target_depths[y.first];
        return x.second[0].closure > y.second[0].closure;
    });

    std::vector<geom::Geometry> current_polygons = polygons;
    geom::Geometry current_union = base_union;
    double current_iou = base_iou;
    std::set<int> moved_pieces;
    for (auto& ch : choices) {
        for (auto& choice : ch.second) {
            if (moved_pieces.count(choice.piece_index)) continue;
            auto& nm = names[choice.piece_index];
            Mat3 trial_matrix = deep_move_matrix(nm.first, nm.second, choice.mode, choice.a, choice.b);
            geom::Geometry trial_polygon = primitive_polygon(nm.first, trial_matrix);
            std::vector<geom::Geometry> parts;
            for (size_t j = 0; j < current_polygons.size(); ++j)
                parts.push_back((int)j == choice.piece_index ? trial_polygon : current_polygons[j]);
            geom::Geometry trial_union = geom::union_all(parts);
            double ua = geom::union_geom(source_geom, trial_union).area();
            double trial_iou = ua ? geom::intersection(source_geom, trial_union).area() / ua : 1.0;
            if (trial_iou + move_margin < current_iou || trial_iou < base_iou - iou_budget) continue;
            geom::Geometry zone = geom::buffer(geom::union_geom(current_polygons[choice.piece_index], trial_polygon), 0.5);
            auto before_deep = local_deep_missing_score(source_geom, current_union, zone);
            auto after_deep = local_deep_missing_score(source_geom, trial_union, zone);
            if (after_deep.first > before_deep.first + 1e-7) continue;
            current_polygons[choice.piece_index] = trial_polygon;
            current_union = trial_union;
            current_iou = trial_iou;
            names[choice.piece_index] = {nm.first, trial_matrix};
            placements[choice.piece_index].use->set("transform",
                matrix_text(placements[choice.piece_index].parent_world.inverse() * trial_matrix));
            moved_pieces.insert(choice.piece_index);
            stats.moves += 1;
            break;
        }
    }
    stats.initial_iou = base_iou;
    stats.final_iou = current_iou;
    stats.improved = current_iou > base_iou;
    return {root, stats};
}

std::pair<ElementPtr, PolishStats> polish_transforms(ElementPtr root, const geom::Geometry& source_geom,
                                                     int passes, int resolution, bool spill_guard) {
    struct Pl {
        ElementPtr parent, use;
        std::string name;
        Mat3 world, parent_world;
    };
    std::vector<Pl> placements;
    for (auto& pl : use_placements(root)) {
        std::string href = pl.use->get(HREFNS, "#");
        std::string name = href.empty() || href[0] != '#' ? href : href.substr(1);
        const std::string prefix = "primitive-";
        if (name.compare(0, prefix.size(), prefix) == 0) name = name.substr(prefix.size());
        placements.push_back({pl.parent, pl.use, name, pl.world, pl.parent_world});
    }
    PolishStats stats;
    stats.pieces = (int)placements.size();
    if (placements.empty() || source_geom.is_empty()) return {root, stats};

    auto before = geometric_metrics(source_geom, root);
    std::vector<std::string> original_transforms;
    for (auto& p : placements) {
        auto opt_t = p.use->get("transform");
        original_transforms.push_back(opt_t ? *opt_t : std::string("\x01"));
    }
    Lattice lat = make_lattice(source_geom, resolution);
    std::vector<int> coverage(lat.xy.size(), 0);
    std::vector<std::vector<size_t>> hits;
    for (auto& p : placements) {
        auto idx = piece_indices(p.name, p.world, lat);
        hits.push_back(idx);
        for (size_t i : idx) coverage[i] += 1;
    }

    int total_moves = 0;
    for (int pass_number = 0; pass_number < std::max(0, passes); ++pass_number) {
        int changed = 0;
        for (size_t piece_index = 0; piece_index < placements.size(); ++piece_index) {
            auto& placement = placements[piece_index];
            const std::string& name = placement.name;
            const Mat3& matrix = placement.world;
            auto& old = hits[piece_index];
            if (old.empty()) continue;
            XY center = (name == "square" || name == "full-circle") ? XY{0.5, 0.5} : XY{1.0, 1.0};
            std::vector<Mat3> candidates;
            for (double distance : {0.7 * lat.step, 1.6 * lat.step, 3.0 * lat.step}) {
                for (auto dxy : {XY{distance, 0.0}, {-distance, 0.0}, {0.0, distance}, {0.0, -distance},
                                 {distance, distance}, {distance, -distance}, {-distance, distance}, {-distance, -distance}}) {
                    Mat3 trial = matrix;
                    trial(0, 2) += dxy.first;
                    trial(1, 2) += dxy.second;
                    candidates.push_back(trial);
                }
            }
            for (double scale : {0.996, 0.998, 1.002, 1.004}) {
                candidates.push_back(scaled(matrix, center, scale, scale));
                candidates.push_back(scaled(matrix, center, scale, 1.0));
                candidates.push_back(scaled(matrix, center, 1.0, scale));
            }
            bool have_best = false;
            Mat3 best_matrix;
            std::vector<size_t> best_candidate;
            double best_weighted = 0;
            int best_plain = 0;
            for (auto& trial_matrix : candidates) {
                auto candidate = piece_indices(name, trial_matrix, lat);
                std::set<size_t> affected_set(old.begin(), old.end());
                affected_set.insert(candidate.begin(), candidate.end());
                if (affected_set.empty()) continue;
                std::set<size_t> old_set(old.begin(), old.end());
                std::set<size_t> cand_set(candidate.begin(), candidate.end());
                int old_missing = 0, old_extra = 0, new_missing = 0, new_extra = 0;
                double old_wmissing = 0, old_wextra = 0, new_wmissing = 0, new_wextra = 0;
                for (size_t ai : affected_set) {
                    int base = coverage[ai] - (old_set.count(ai) ? 1 : 0);
                    bool wanted = lat.target[ai];
                    double w = lat.weights[ai];
                    {
                        int covered = base + (old_set.count(ai) ? 1 : 0);
                        bool cov = covered > 0;
                        if (!cov && wanted) { ++old_missing; old_wmissing += w; }
                        if (cov && !wanted) { ++old_extra; old_wextra += w; }
                    }
                    {
                        int covered = base + (cand_set.count(ai) ? 1 : 0);
                        bool cov = covered > 0;
                        if (!cov && wanted) { ++new_missing; new_wmissing += w; }
                        if (cov && !wanted) { ++new_extra; new_wextra += w; }
                    }
                }
                int plain = (new_missing + new_extra) - (old_missing + old_extra);
                double weighted = (new_wmissing + 1.25 * new_wextra) - (old_wmissing + 1.25 * old_wextra);
                if (plain >= 0) continue;
                if (spill_guard) {
                    int extra_increase = std::max(0, new_extra - old_extra);
                    int missing_gain = std::max(0, old_missing - new_missing);
                    if (extra_increase > 2 && missing_gain < 2.5 * extra_increase) continue;
                }
                if (!have_best || weighted < best_weighted ||
                    (weighted == best_weighted && plain < best_plain)) {
                    have_best = true;
                    best_weighted = weighted;
                    best_plain = plain;
                    best_matrix = trial_matrix;
                    best_candidate = candidate;
                }
            }
            if (!have_best) continue;
            for (size_t i : old) coverage[i] -= 1;
            for (size_t i : best_candidate) coverage[i] += 1;
            hits[piece_index] = best_candidate;
            placement.world = best_matrix;
            placement.use->set("transform", matrix_text(placement.parent_world.inverse() * best_matrix));
            ++changed;
            ++total_moves;
        }
        stats.passes = pass_number + 1;
        if (!changed) break;
    }

    auto after = geometric_metrics(source_geom, root);
    stats.moves = total_moves;
    if (before && after) {
        stats.initial_iou = std::get<0>(*before);
        stats.final_iou = std::get<0>(*after);
        stats.improved = std::get<0>(*after) > std::get<0>(*before);
        if (std::get<0>(*after) + 1e-8 < std::get<0>(*before)) {
            for (size_t i = 0; i < placements.size(); ++i) {
                if (original_transforms[i] == "\x01")
                    placements[i].use->del("transform");
                else
                    placements[i].use->set("transform", original_transforms[i]);
            }
            stats.moves = 0;
            stats.reverted = true;
            stats.final_iou = std::get<0>(*before);
        }
    }
    return {root, stats};
}

}  // namespace gr::vf
