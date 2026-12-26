// Exact vector-geometry coverage evaluation, mirroring the shapely-backed
// passes in python region_fit.py.

#include "vectorfit/cover/exact_cover.hpp"

#include "core/kdtree.hpp"
#include "exact/geos_bind.hpp"
#include "vectorfit/cover/region_detail.hpp"
#include "vectorfit/fit/shape_fit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace gr::vf {

namespace {

// GR_VF_GP probe: decision-stream logging aligned with probe_gp.py.
static bool gp_probe_enabled() {
    static bool enabled = std::getenv("GR_VF_GP") != nullptr;
    return enabled;
}
static std::string gp_hexbits(double v) {
    unsigned char b[8];
    memcpy(b, &v, 8);
    char buf[24];
    snprintf(buf, sizeof buf, "%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    return std::string(buf);
}

constexpr double PI = 3.14159265358979323846;

using geos::Geom;

// piece_polygon: vector polygon for a solid primitive under its affine transform.
Geom piece_polygon(const Piece& piece) {
    std::vector<std::pair<double, double>> local;
    if (piece.name == "square") {
        local = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    } else if (piece.name == "slope") {
        local = {{1, 0}, {1, 1}, {0, 1}};
    } else if (piece.name == "full-circle") {
        // np.linspace(0, 2*pi, 192, endpoint=False): step = 2*pi/192, i*step
        double step = (2.0 * PI - 0.0) / 192;
        for (int i = 0; i < 192; ++i) {
            double ang = i * step;
            local.emplace_back(0.5 + 0.5 * std::cos(ang), 0.5 + 0.5 * std::sin(ang));
        }
    } else if (piece.name == "quarter-circle" || piece.name == "quarter-circle-outline") {
        // np.linspace(pi, 1.5*pi, 128): step = (1.5*pi - pi)/127, pi + i*step
        double step = (1.5 * PI - PI) / 127;
        std::vector<std::pair<double, double>> outer;
        std::vector<double> angles(128);
        for (int i = 0; i < 128; ++i) angles[i] = i * step + PI;
        for (double ang : angles)
            outer.emplace_back(1 + std::cos(ang), 1 + std::sin(ang));
        if (piece.name == "quarter-circle") {
            local.emplace_back(1.0, 1.0);
            local.insert(local.end(), outer.begin(), outer.end());
        } else {
            local = outer;
            for (int i = 127; i >= 0; --i)
                local.emplace_back(1 + 0.9 * std::cos(angles[i]), 1 + 0.9 * std::sin(angles[i]));
        }
    } else {
        throw std::runtime_error("piece_polygon: unknown primitive " + piece.name);
    }
    std::vector<std::pair<double, double>> coords;
    coords.reserve(local.size());
    for (auto [u, v] : local) {
        coords.emplace_back(piece.origin.real() + piece.x.real() * u + piece.y.real() * v,
                            piece.origin.imag() + piece.x.imag() * u + piece.y.imag() * v);
    }
    return geos::create_polygon(coords);
}

Geom polygon_from_loop(const std::vector<Cplx>& loop) {
    std::vector<std::pair<double, double>> coords;
    coords.reserve(loop.size());
    for (Cplx z : loop) coords.emplace_back(z.real(), z.imag());
    return geos::create_polygon(coords);
}

// Iterate flat polygons like python's recursive geom_type/geoms walk.
// Calls fn(shell_coords, [interior ring coord list]) per polygon.
template <typename F>
void for_each_polygon(geos::GeometryPtr geom, F&& fn) {
    int type = geos::type_id(geom);
    if (type == geos::TYPE_POLYGON) {
        const void* shell = geos::api().GetExteriorRing_r(geos::context(), geom);
        int nholes = geos::api().GetNumInteriorRings_r(geos::context(), geom);
        std::vector<std::vector<std::pair<double, double>>> holes;
        for (int i = 0; i < nholes; ++i) {
            const void* ring = geos::api().GetInteriorRingN_r(geos::context(), geom, i);
            holes.push_back(geos::ring_coords(ring));
        }
        fn(geos::ring_coords(shell), holes);
    } else if (type == geos::TYPE_MULTIPOLYGON || type == geos::TYPE_GEOMETRYCOLLECTION) {
        int n = geos::api().GetNumGeometries_r(geos::context(), geom);
        for (int i = 0; i < n; ++i) {
            const void* part = geos::api().GetGeometryN_r(geos::context(), geom, i);
            for_each_polygon(const_cast<void*>(part), fn);
        }
    }
}

int unintended_hole_count(geos::GeometryPtr target, double target_area, geos::GeometryPtr union_geom) {
    int holes = 0;
    for_each_polygon(union_geom, [&](const std::vector<std::pair<double, double>>& shell,
                                     const std::vector<std::vector<std::pair<double, double>>>& rings) {
        (void)shell;
        for (const auto& ring : rings) {
            Geom hole = geos::create_polygon(ring);
            double hole_area = geos::area(hole.get());
            if (hole_area > 1e-8 * target_area) {
                Geom inter = geos::intersection(hole.get(), target);
                if (geos::area(inter.get()) / hole_area > 0.2) holes += 1;
            }
        }
    });
    return holes;
}

// geometry_boundary_samples: sample the outer vector boundary of an exact union.
std::vector<std::pair<double, double>> geometry_boundary_samples(geos::GeometryPtr geom, double spacing) {
    std::vector<std::pair<double, double>> rows;
    for_each_polygon(geom, [&](const std::vector<std::pair<double, double>>& shell,
                               const std::vector<std::vector<std::pair<double, double>>>& holes) {
        std::vector<const std::vector<std::pair<double, double>>*> all_rings = {&shell};
        for (const auto& h : holes) all_rings.push_back(&h);
        for (const auto* ring_ptr : all_rings) {
            const auto& xy = *ring_ptr;
            if (xy.size() < 2) continue;
            std::vector<double> lengths(xy.size() - 1);
            for (size_t i = 0; i + 1 < xy.size(); ++i) {
                double dx = xy[i + 1].first - xy[i].first;
                double dy = xy[i + 1].second - xy[i].second;
                lengths[i] = std::sqrt(dx * dx + dy * dy);
            }
            // cumulative = [0, cumsum(lengths)]
            std::vector<double> cumulative(lengths.size() + 1);
            cumulative[0] = 0.0;
            for (size_t i = 0; i < lengths.size(); ++i) cumulative[i + 1] = cumulative[i] + lengths[i];
            double total = cumulative.back();
            if (total <= 0) continue;
            long long count = std::max(8ll, (long long)std::ceil(total / std::max(spacing, 1e-12)));
            for (long long s = 0; s < count; ++s) {
                double position = total * (double)s / (double)count;
                // searchsorted side="right": insertion point after equal entries
                long long idx = (long long)(std::upper_bound(cumulative.begin(), cumulative.end(), position) -
                                            cumulative.begin()) - 1;
                idx = std::max(0ll, std::min(idx, (long long)lengths.size() - 1));
                double span = std::max(lengths[idx], 1e-300);
                double fraction = (position - cumulative[idx]) / span;
                rows.emplace_back(xy[idx].first + fraction * (xy[idx + 1].first - xy[idx].first),
                                  xy[idx].second + fraction * (xy[idx + 1].second - xy[idx].second));
            }
        }
    });
    return rows;
}

// boundary_coverage: symmetric fraction of two vector boundaries close together.
std::pair<double, double> boundary_coverage(const std::vector<std::pair<double, double>>& target_points,
                                            KDTree2& target_tree, geos::GeometryPtr union_geom,
                                            double spacing, double boundary_tolerance) {
    std::vector<std::pair<double, double>> output_points = geometry_boundary_samples(union_geom, spacing);
    if (target_points.empty() || output_points.empty()) return {0.0, HUGE_VAL};
    KDTree2 output_tree(output_points);
    std::vector<double> output_distance = target_tree.query(output_points);
    std::vector<double> target_distance = output_tree.query(target_points);
    long long output_close = 0, target_close = 0;
    double output_max = 0, target_max = 0;
    for (double d : output_distance) {
        if (d <= boundary_tolerance) output_close += 1;
        output_max = std::max(output_max, d);
    }
    for (double d : target_distance) {
        if (d <= boundary_tolerance) target_close += 1;
        target_max = std::max(target_max, d);
    }
    double coverage = std::min((double)output_close / (double)output_distance.size(),
                               (double)target_close / (double)target_distance.size());
    return {coverage, std::max(output_max, target_max)};
}

int circular_true_run(const std::vector<char>& mask) {
    if (mask.empty()) return 0;
    int best = 0, current = 0;
    for (size_t i = 0; i < 2 * mask.size(); ++i) {
        current = mask[i % mask.size()] ? current + 1 : 0;
        best = std::max(best, current);
    }
    return std::min(best, (int)mask.size());
}

std::vector<std::pair<double, double>> coordinates_xy(const std::vector<Cplx>& z) {
    std::vector<std::pair<double, double>> out;
    out.reserve(z.size());
    for (Cplx p : z) out.emplace_back(p.real(), p.imag());
    return out;
}

struct UnionMetrics {
    double iou;
    double extra_fraction;
    int holes;
    Geom union_geom;
};

UnionMetrics exact_union_metrics(geos::GeometryPtr target, double target_area,
                                 const std::vector<geos::GeometryPtr>& geoms) {
    Geom union_geom;
    if (geoms.size() > 1) {
        std::vector<geos::GeometryPtr> copy(geoms.begin(), geoms.end());
        union_geom = geos::unary_union(copy);
    } else {
        union_geom = geos::unary_union_single(geoms[0]);
    }
    Geom inter = geos::intersection(target, union_geom.get());
    double intersection = geos::area(inter.get());
    Geom diff = geos::difference(union_geom.get(), target);
    double extra = geos::area(diff.get());
    double denom = target_area + extra;
    double iou = denom ? intersection / denom : 0.0;
    int holes = unintended_hole_count(target, target_area, union_geom.get());
    return {iou, target_area ? extra / target_area : 0.0, holes, std::move(union_geom)};
}

}  // namespace

std::vector<Piece> geometric_prune(const std::vector<Piece>& parts,
                                   const std::vector<std::vector<Cplx>>& loops, double tolerance,
                                   double minimum_iou) {
    if (gp_probe_enabled())
        fprintf(stderr, "gp entry loops=%zu parts=%zu\n", loops.size(), parts.size());
    if (loops.size() != 1 || parts.size() < 8) return parts;
    Geom target;
    std::vector<Geom> geoms;
    try {
        target = polygon_from_loop(loops[0]);
        if (!target.get() && gp_probe_enabled()) fprintf(stderr, "gp gate: null target\n");
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            geoms.push_back(piece_polygon(parts[pi]));
            if (!geoms.back().get() && gp_probe_enabled())
                fprintf(stderr, "gp gate: null geom piece %zu name=%s\n", pi, parts[pi].name.c_str());
        }
    } catch (const std::exception& e) {
        if (gp_probe_enabled()) fprintf(stderr, "gp gate: exception %s\n", e.what());
        return parts;
    } catch (...) {
        if (gp_probe_enabled()) fprintf(stderr, "gp gate: exception\n");
        return parts;
    }
    double target_area = geos::area(target.get());
    if (!geos::is_valid(target.get()) || target_area <= 0) {
        if (gp_probe_enabled())
            fprintf(stderr, "gp gate: target valid=%d area=%s\n", (int)geos::is_valid(target.get()),
                    gp_hexbits(target_area).c_str());
        return parts;
    }
    for (size_t gi = 0; gi < geoms.size(); ++gi) {
        const auto& g = geoms[gi];
        if (!geos::is_valid(g.get()) || geos::is_empty(g.get())) {
            if (gp_probe_enabled())
                fprintf(stderr, "gp gate: geom %zu valid=%d empty=%d name=%s\n", gi,
                        (int)geos::is_valid(g.get()), (int)geos::is_empty(g.get()), parts[gi].name.c_str());
            return parts;
        }
    }

    std::vector<geos::GeometryPtr> raw;
    for (const auto& g : geoms) raw.push_back(g.get());

    // measure(indices): union + intersection/extra areas
    auto measure = [&](const std::vector<size_t>& indices, Geom& union_out,
                       double& inter_out, double& extra_out, double& iou_out) {
        std::vector<geos::GeometryPtr> subset;
        for (size_t k : indices) subset.push_back(raw[k]);
        union_out = geos::unary_union(subset);
        Geom inter = geos::intersection(target.get(), union_out.get());
        inter_out = geos::area(inter.get());
        Geom diff = geos::difference(union_out.get(), target.get());
        extra_out = geos::area(diff.get());
        iou_out = inter_out / (target_area + extra_out);
    };

    std::vector<size_t> active(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) active[i] = i;
    Geom union_geom;
    double intersection, extra, iou;
    measure(active, union_geom, intersection, extra, iou);
    int hole_count = unintended_hole_count(target.get(), target_area, union_geom.get());
    if (gp_probe_enabled()) {
        fprintf(stderr, "gp start n=%zu iou=%s intersection=%s extra=%s holes=%d target.area=%s\n",
                parts.size(), gp_hexbits(iou).c_str(), gp_hexbits(intersection).c_str(),
                gp_hexbits(extra).c_str(), hole_count, gp_hexbits(target_area).c_str());
    }
    if (iou < minimum_iou) return parts;

    double spacing = 2 * tolerance;
    auto [boundary_points_c, normals] = detail::edge_samples(segments(loops), spacing);
    (void)normals;
    std::vector<std::pair<double, double>> boundary_points = coordinates_xy(boundary_points_c);
    KDTree2 boundary_tree(boundary_points);
    double boundary = boundary_coverage(boundary_points, boundary_tree, union_geom.get(),
                                        spacing, 5 * tolerance).first;
    if (gp_probe_enabled())
        fprintf(stderr, "gp boundary=%s nbp=%zu\n", gp_hexbits(boundary).c_str(), boundary_points.size());

    std::vector<std::pair<double, size_t>> losses;
    for (size_t k : active) {
        std::vector<geos::GeometryPtr> without;
        for (size_t j : active)
            if (j != k) without.push_back(raw[j]);
        Geom without_union = geos::unary_union(without);
        Geom inter_k = geos::intersection(target.get(), raw[k]);
        double inside = geos::area(inter_k.get());
        Geom inter_w = geos::intersection(target.get(), without_union.get());
        double loss = (intersection - geos::area(inter_w.get())) / std::max(inside, 1e-12);
        losses.emplace_back(loss, k);
    }
    std::stable_sort(losses.begin(), losses.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first || (a.first == b.first && a.second < b.second); });
    if (gp_probe_enabled())
        for (const auto& [l, kk] : losses)
            fprintf(stderr, "gp loss k=%zu %s\n", kk, gp_hexbits(l).c_str());

    for (const auto& [loss, k] : losses) {
        (void)loss;
        if (active.size() <= 2) continue;
        if (std::find(active.begin(), active.end(), k) == active.end()) continue;
        if (parts[k].name == "full-circle" || parts[k].name == "quarter-circle-outline") {
            double fraction = parts[k].name == "full-circle" ? PI / 4 : PI * 0.19 / 4;
            double cr = std::abs(cross(parts[k].x, parts[k].y)) * fraction;
            if (cr > 0.005 * target_area) {
                if (gp_probe_enabled())
                    fprintf(stderr, "gp k=%zu skip-area %s vs %s\n", k,
                            gp_hexbits(cr).c_str(), gp_hexbits(0.005 * target_area).c_str());
                continue;
            }
        }
        std::vector<size_t> trial;
        for (size_t j : active)
            if (j != k) trial.push_back(j);
        Geom trial_union;
        double trial_intersection, trial_extra, trial_iou;
        measure(trial, trial_union, trial_intersection, trial_extra, trial_iou);
        int trial_holes = unintended_hole_count(target.get(), target_area, trial_union.get());
        // Area IoU cannot see contour waviness created when a boundary-owning
        // piece is removed as supposedly redundant overlap.
        bool boundary_ok = false;
        double trial_boundary = 0;
        if (trial_iou >= minimum_iou && trial_holes <= hole_count) {
            int eq = 0;
            if (geos::equals_exact(trial_union.get(), union_geom.get(), 1e-10)) {
                trial_boundary = boundary;
                eq = 1;
            } else {
                trial_boundary = boundary_coverage(boundary_points, boundary_tree, trial_union.get(),
                                                   spacing, 5 * tolerance).first;
            }
            boundary_ok = trial_boundary + 0.0005 >= boundary;
            if (gp_probe_enabled())
                fprintf(stderr, "gp k=%zu trial_iou=%s holes=%d tb=%s eq=%d ok=%d\n", k,
                        gp_hexbits(trial_iou).c_str(), trial_holes, gp_hexbits(trial_boundary).c_str(),
                        eq, (int)boundary_ok);
        } else if (gp_probe_enabled()) {
            fprintf(stderr, "gp k=%zu trial_iou=%s holes=%d gate-fail\n", k,
                    gp_hexbits(trial_iou).c_str(), trial_holes);
        }
        if (boundary_ok) {
            active = trial;
            intersection = trial_intersection;
            extra = trial_extra;
            iou = trial_iou;
            union_geom = std::move(trial_union);
            hole_count = trial_holes;
            boundary = trial_boundary;
            if (gp_probe_enabled()) fprintf(stderr, "gp k=%zu REMOVED\n", k);
        }
    }
    if (gp_probe_enabled()) {
        fprintf(stderr, "gp final active=");
        for (size_t k : active) fprintf(stderr, "%zu,", k);
        fprintf(stderr, "\n");
    }
    std::vector<Piece> out;
    for (size_t k : active) out.push_back(parts[k]);
    return out;
}

double pieces_boundary_coverage(const std::vector<Piece>& parts,
                                const std::vector<std::vector<Cplx>>& loops, double tolerance) {
    if (loops.size() != 1 || parts.empty()) return 0.0;
    Geom target;
    std::vector<Geom> geoms;
    try {
        target = polygon_from_loop(loops[0]);
        for (const auto& piece : parts) geoms.push_back(piece_polygon(piece));
    } catch (...) {
        return 0.0;
    }
    if (!geos::is_valid(target.get())) return 0.0;
    for (const auto& g : geoms)
        if (!geos::is_valid(g.get()) || geos::is_empty(g.get())) return 0.0;
    double spacing = 2 * tolerance;
    auto [points_c, normals] = detail::edge_samples(segments(loops), spacing);
    (void)normals;
    std::vector<std::pair<double, double>> points = coordinates_xy(points_c);
    KDTree2 tree(points);
    Geom union_geom;
    if (geoms.size() > 1) {
        std::vector<geos::GeometryPtr> raw;
        for (const auto& g : geoms) raw.push_back(g.get());
        union_geom = geos::unary_union(raw);
    } else {
        union_geom = geos::unary_union_single(geoms[0].get());
    }
    return boundary_coverage(points, tree, union_geom.get(), spacing, 5 * tolerance).first;
}

std::optional<std::vector<Piece>> ellipse_chain_cover(const std::vector<Piece>& parts,
                                                      const std::vector<Piece>& ellipse_candidates,
                                                      const std::vector<std::vector<Cplx>>& loops,
                                                      double tolerance, double minimum_iou) {
    if (gp_probe_enabled()) {
        fprintf(stderr, "chain in parts=%zu cands=%zu loops=%zu\n", parts.size(),
                ellipse_candidates.size(), loops.size());
        for (size_t i = 0; i < ellipse_candidates.size() && i < 40; ++i) {
            const auto& p = ellipse_candidates[i];
            fprintf(stderr, "chaincand_%zu|%s|%s|%s|%s|%s|%s|%s\n", i, p.name.c_str(),
                    gp_hexbits(p.origin.real()).c_str(), gp_hexbits(p.origin.imag()).c_str(),
                    gp_hexbits(p.x.real()).c_str(), gp_hexbits(p.x.imag()).c_str(),
                    gp_hexbits(p.y.real()).c_str(), gp_hexbits(p.y.imag()).c_str());
        }
    }
    if (loops.size() != 1 || ellipse_candidates.empty() || parts.size() < 6 || parts.size() > 120)
        return std::nullopt;
    Geom target;
    try {
        target = polygon_from_loop(loops[0]);
    } catch (...) {
        return std::nullopt;
    }
    double target_area = geos::area(target.get());
    if (!geos::is_valid(target.get()) || target_area <= 0) return std::nullopt;
    auto [boundary_points_c, normals] = detail::edge_samples(segments(loops), tolerance / 2);
    (void)normals;
    std::vector<std::pair<double, double>> boundary_points = coordinates_xy(boundary_points_c);
    KDTree2 boundary_tree(boundary_points);

    // Exact containment is the contract; the segment predicate is conservative
    // but approximate, so discard candidates with more than numerical spill.
    struct Candidate {
        Cplx center;
        Piece piece;
        Geom geom;
        double contact;
    };
    std::vector<Candidate> candidates;
    for (const auto& piece : ellipse_candidates) {
        Geom geom = piece_polygon(piece);
        double geom_area = geos::area(geom.get());
        if (geos::is_empty(geom.get()) || !geos::is_valid(geom.get()) || geom_area < 0.01 * target_area)
            continue;
        Geom diff = geos::difference(geom.get(), target.get());
        if (geos::area(diff.get()) > 2e-4 * target_area) continue;
        // A circle used for rounding must actually own part of the silhouette.
        double step = (2.0 * PI - 0.0) / 72;
        std::vector<std::pair<double, double>> rim;
        for (int i = 0; i < 72; ++i) {
            double ang = i * step;
            double u = 0.5 + 0.5 * std::cos(ang), v = 0.5 + 0.5 * std::sin(ang);
            rim.emplace_back(piece.origin.real() + piece.x.real() * u + piece.y.real() * v,
                             piece.origin.imag() + piece.x.imag() * u + piece.y.imag() * v);
        }
        std::vector<double> dists = boundary_tree.query(rim);
        std::vector<char> contact_mask(72);
        for (int i = 0; i < 72; ++i) contact_mask[i] = dists[i] < 5 * tolerance;
        double contact = (double)circular_true_run(contact_mask) / 72.0;
        if (contact < 0.15) continue;
        Cplx center = piece.origin + (piece.x + piece.y) / 2.0;
        bool dup = false;
        for (const auto& c : candidates)
            if (std::abs(center - c.center) < 0.2) {
                dup = true;
                break;
            }
        if (dup) continue;
        candidates.push_back({center, piece, std::move(geom), contact});
        if (candidates.size() >= 24) break;
    }
    if (candidates.empty()) return std::nullopt;

    // Pick complementary members rather than the few largest near-duplicates.
    std::vector<Piece> chain;
    std::vector<Geom> chain_geoms;
    Geom covered;
    std::vector<Candidate> available = std::move(candidates);
    while (!available.empty() && chain.size() < 3) {
        double best_score = 0;
        size_t best_index = 0;
        double best_gain = 0;
        bool found = false;
        for (size_t index = 0; index < available.size(); ++index) {
            const Candidate& c = available[index];
            double gain;
            if (!covered) {
                gain = geos::area(c.geom.get());
            } else {
                Geom d = geos::difference(c.geom.get(), covered.get());
                gain = geos::area(d.get());
            }
            double score = c.contact * (0.5 + gain / target_area);
            if (!found || score > best_score) {
                found = true;
                best_score = score;
                best_index = index;
                best_gain = gain;
            }
        }
        if (!found || best_gain < 0.015 * target_area) break;
        Candidate picked = std::move(available[best_index]);
        available.erase(available.begin() + best_index);
        chain.push_back(picked.piece);
        if (!covered) {
            covered = geos::unary_union_single(picked.geom.get());
        } else {
            covered = geos::union_(covered.get(), picked.geom.get());
        }
        chain_geoms.push_back(std::move(picked.geom));
    }
    if (chain.empty()) return std::nullopt;

    std::vector<Piece> selected = chain;
    std::vector<geos::GeometryPtr> selected_raw;
    for (const auto& g : chain_geoms) selected_raw.push_back(g.get());
    UnionMetrics metrics = exact_union_metrics(target.get(), target_area, selected_raw);
    double iou = metrics.iou, extra = metrics.extra_fraction;
    int holes = metrics.holes;
    Geom union_geom = std::move(metrics.union_geom);

    std::vector<std::pair<size_t, Piece>> remaining;
    for (size_t i = 0; i < parts.size(); ++i) remaining.emplace_back(i, parts[i]);
    size_t limit = parts.size();
    while ((iou < minimum_iou || holes) && !remaining.empty() && selected.size() < limit) {
        double best_score = 0;
        size_t best_position = 0;
        bool found = false;
        Geom best_union;
        double best_iou = 0, best_extra = 0;
        int best_holes = 0;
        for (size_t position = 0; position < remaining.size(); ++position) {
            Geom geom = piece_polygon(remaining[position].second);
            Geom trial_union = geos::union_(union_geom.get(), geom.get());
            Geom inter = geos::intersection(target.get(), trial_union.get());
            double trial_intersection = geos::area(inter.get());
            Geom diff = geos::difference(trial_union.get(), target.get());
            double trial_extra = geos::area(diff.get());
            double trial_iou = trial_intersection / (target_area + trial_extra);
            int trial_holes = unintended_hole_count(target.get(), target_area, trial_union.get());
            double gain = trial_iou - iou;
            double spill = std::max(0.0, trial_extra / target_area - extra);
            double score = gain - 2 * spill + 0.05 * (holes - trial_holes);
            if (!found || score > best_score) {
                found = true;
                best_score = score;
                best_position = position;
                best_iou = trial_iou;
                best_extra = trial_extra / target_area;
                best_holes = trial_holes;
                best_union = std::move(trial_union);
            }
        }
        if (!found || best_score <= 1e-8) break;
        selected.push_back(remaining[best_position].second);
        remaining.erase(remaining.begin() + best_position);
        iou = best_iou;
        extra = best_extra;
        holes = best_holes;
        union_geom = std::move(best_union);
    }

    // Rebuild the union exactly like python does before boundary measurement.
    std::vector<geos::GeometryPtr> final_raw;
    std::vector<Geom> final_geoms;
    for (const auto& piece : selected) final_geoms.push_back(piece_polygon(piece));
    for (const auto& g : final_geoms) final_raw.push_back(g.get());
    UnionMetrics final_metrics = exact_union_metrics(target.get(), target_area, final_raw);
    iou = final_metrics.iou;
    holes = final_metrics.holes;
    union_geom = std::move(final_metrics.union_geom);

    double spacing = 2 * tolerance;
    auto [quality_c, qnormals] = detail::edge_samples(segments(loops), spacing);
    (void)qnormals;
    std::vector<std::pair<double, double>> quality_points = coordinates_xy(quality_c);
    KDTree2 quality_tree(quality_points);
    double boundary = boundary_coverage(quality_points, quality_tree, union_geom.get(),
                                        spacing, 5 * tolerance).first;
    while (boundary < 0.995 && !remaining.empty() && selected.size() < limit) {
        double best_score = 0;
        size_t best_position = 0;
        bool found = false;
        Geom best_union;
        double best_iou = 0, best_extra = 0, best_boundary = 0;
        int best_holes = 0;
        for (size_t position = 0; position < remaining.size(); ++position) {
            Geom geom = piece_polygon(remaining[position].second);
            Geom trial_union = geos::union_(union_geom.get(), geom.get());
            Geom inter = geos::intersection(target.get(), trial_union.get());
            double trial_intersection = geos::area(inter.get());
            Geom diff = geos::difference(trial_union.get(), target.get());
            double trial_extra = geos::area(diff.get());
            double trial_iou = trial_intersection / (target_area + trial_extra);
            int trial_holes = unintended_hole_count(target.get(), target_area, trial_union.get());
            double trial_boundary = boundary_coverage(quality_points, quality_tree, trial_union.get(),
                                                      spacing, 5 * tolerance).first;
            double boundary_gain = trial_boundary - boundary;
            double gain = trial_iou - iou;
            double spill = std::max(0.0, trial_extra / target_area - extra);
            double score = 4 * boundary_gain + gain - 2 * spill + 0.05 * (holes - trial_holes);
            if (!found || score > best_score) {
                found = true;
                best_score = score;
                best_position = position;
                best_iou = trial_iou;
                best_extra = trial_extra / target_area;
                best_holes = trial_holes;
                best_boundary = trial_boundary;
                best_union = std::move(trial_union);
            }
        }
        if (!found || best_score <= 1e-7) break;
        selected.push_back(remaining[best_position].second);
        remaining.erase(remaining.begin() + best_position);
        iou = best_iou;
        extra = best_extra;
        holes = best_holes;
        boundary = best_boundary;
        union_geom = std::move(best_union);
    }
    if (iou < minimum_iou || holes || boundary < 0.99) {
        if (gp_probe_enabled())
            fprintf(stderr, "chain out None iou=%s holes=%d boundary=%s\n",
                    gp_hexbits(iou).c_str(), holes, gp_hexbits(boundary).c_str());
        return std::nullopt;
    }
    if (gp_probe_enabled()) {
        fprintf(stderr, "chain out n=%zu\n", selected.size());
        for (size_t i = 0; i < selected.size(); ++i) {
            const auto& p = selected[i];
            fprintf(stderr, "chainout_%zu|%s|%s|%s|%s|%s|%s|%s\n", i, p.name.c_str(),
                    gp_hexbits(p.origin.real()).c_str(), gp_hexbits(p.origin.imag()).c_str(),
                    gp_hexbits(p.x.real()).c_str(), gp_hexbits(p.x.imag()).c_str(),
                    gp_hexbits(p.y.real()).c_str(), gp_hexbits(p.y.imag()).c_str());
        }
    }
    return selected;
}

}  // namespace gr::vf
