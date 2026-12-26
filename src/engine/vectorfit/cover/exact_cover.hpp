#pragma once

// Exact vector-geometry coverage evaluation, mirroring the shapely-backed
// passes in python region_fit.py (geometric_prune, ellipse_chain_cover and
// their helpers). All planar Boolean operations bind the exact GEOS dll
// shipped with the shapely wheel, so results are bit-identical.

#include "core/piece.hpp"

#include <optional>
#include <vector>

namespace gr::vf {

// Drop overlapping pieces while exact vector-shape IoU stays high.
std::vector<Piece> geometric_prune(const std::vector<Piece>& parts,
                                   const std::vector<std::vector<Cplx>>& loops, double tolerance,
                                   double minimum_iou = 0.996);

// Build a coverage-first chain of large contained ellipses; nullopt when the
// chain cannot reach the required quality.
std::optional<std::vector<Piece>> ellipse_chain_cover(const std::vector<Piece>& parts,
                                                      const std::vector<Piece>& ellipse_candidates,
                                                      const std::vector<std::vector<Cplx>>& loops,
                                                      double tolerance, double minimum_iou = 0.996);

// Boundary fidelity of a candidate piece decomposition for one loop set.
double pieces_boundary_coverage(const std::vector<Piece>& parts,
                                const std::vector<std::vector<Cplx>>& loops, double tolerance);

}  // namespace gr::vf
