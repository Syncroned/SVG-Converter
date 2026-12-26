#pragma once

// Port of vectorfit/contour_fit.py - fit arcs and mesh remaining fill.

#include "core/piece.hpp"
#include <optional>

namespace gr::vf {

// edges structure: paired vertex lists (a, b) describing boundary segments
struct Edges {
    std::vector<Cplx> a;
    std::vector<Cplx> b;
};

Edges segments(const std::vector<std::vector<Cplx>>& loops);

// signed horizontal ray crossings, including nested contours
std::vector<int> winding(const std::vector<Cplx>& points, const Edges& edges);

// mesh: recover missing boundary edges then classify triangle interiors.
// Throws std::runtime_error mirroring Python's ValueError.
std::vector<std::array<Cplx, 3>> mesh(std::vector<std::vector<Cplx>> loops, bool evenodd);

// result of curved_mesh: fitted curve pieces + triangulated remainder mesh
struct CurvedMeshResult {
    std::vector<Piece> curves;
    std::vector<std::array<Cplx, 3>> triangles;
};

CurvedMeshResult curved_mesh(const std::vector<std::vector<Cplx>>& contours, bool evenodd, double tolerance,
                             const std::vector<std::vector<Cplx>>& validation_contours = {});

// flatten_arrangement: resolve overlapping or self-crossing contours into
// simple non-crossing rings. Throws std::runtime_error mirroring ValueError.
std::vector<std::vector<Cplx>> flatten_arrangement(const std::vector<std::vector<Cplx>>& loops, bool evenodd);

// effective_fill_contours: drop nested nonzero contours that do not change
// the visible fill (also used by recreate for mesh validation contours).
std::vector<std::vector<Cplx>> effective_fill_contours(const std::vector<std::vector<Cplx>>& loops, bool evenodd);

// ellipse_fit_error: implicit-distance rim agreement of an ellipse fit
double ellipse_fit_error(Cplx center, Cplx x, Cplx y, const std::vector<Cplx>& points);

// single-run arc fit, replicating numpy batched fit_arcs row semantics exactly.
// Returns nullopt when invalid, else (sum_sq_error, max_error, center, x, y).
struct ArcFit {
    double sum_sq;
    double max_error;
    Cplx center, x, y;
};
std::optional<ArcFit> fit_arcs_single(const std::vector<Cplx>& run);

// debug/test access to the internal arc_models candidates (harness use only)
std::vector<std::tuple<double, Piece>> arc_models_debug(const std::vector<Cplx>& run, bool convex,
                                                        double tolerance);

}  // namespace gr::vf
