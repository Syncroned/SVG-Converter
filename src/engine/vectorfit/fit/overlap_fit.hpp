#pragma once

// Port of vectorfit/overlap_fit.py - overlapping covers for opaque artwork.

#include "vectorfit/fit/contour_fit.hpp"

namespace gr::vf {

// batched fit_arcs: equal-length runs. Returns per-run fits when valid.
struct BatchArcFit {
    size_t index;
    double sum_sq;
    double max_error;
    Cplx center, x, y;
};
std::vector<BatchArcFit> fit_arcs(const std::vector<std::vector<Cplx>>& runs);

// arc points sampled along quarter parameterization
std::vector<Cplx> arc_points(const std::vector<std::array<Cplx, 3>>& arcs, int steps);

double deviation(const std::vector<Cplx>& points, const std::vector<Cplx>& polygon);

std::optional<std::vector<std::array<Cplx, 3>>> quarters(const std::vector<Cplx>& loop, double tolerance);

std::optional<std::vector<std::array<Cplx, 3>>> envelope_quarters(const std::vector<Cplx>& loop, double tolerance);

// ring covers return piece lists (nullopt = no cover)
std::optional<std::vector<Piece>> ring_cover(const std::vector<std::vector<Cplx>>& loops, bool evenodd, double tolerance);
std::optional<std::vector<Piece>> ring_cover_protruding(const std::vector<std::vector<Cplx>>& loops, bool evenodd, double tolerance);

std::vector<Piece> hole_rings(const std::vector<std::vector<Cplx>>& loops, bool evenodd, double tolerance);

bool contained(const Piece& box, const Edges& edges);

// square_cover: returns (square pieces, remaining triangles)
std::pair<std::vector<Piece>, std::vector<std::array<Cplx, 3>>> square_cover(
    const std::vector<std::array<Cplx, 3>>& triangles, const std::vector<std::vector<Cplx>>& loops);

}  // namespace gr::vf
