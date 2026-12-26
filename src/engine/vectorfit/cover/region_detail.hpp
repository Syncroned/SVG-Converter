#pragma once

// Shared internal helpers for region_fit.cpp / region_cover.cpp

#include "core/kdtree.hpp"
#include "vectorfit/fit/contour_fit.hpp"
#include "vectorfit/fit/overlap_fit.hpp"

namespace gr::vf::detail {

std::vector<std::pair<double, double>> coordinates(const std::vector<Cplx>& z);

std::pair<std::vector<Cplx>, std::vector<Cplx>> edge_samples(const Edges& edges, double spacing);

std::vector<Cplx> interior_samples(const Edges& edges, double step);

std::vector<Piece> candidates_gen(const std::vector<std::vector<Cplx>>& loops, const Edges& edges, double tolerance);

std::vector<Piece> annular_outlines(const std::vector<std::vector<Cplx>>& loops, const Edges& edges,
                                    double tolerance, bool evenodd);

std::vector<Piece> refine(std::vector<Piece>& pool, const std::vector<size_t>& selected, size_t count,
                          const std::vector<double>& costs, std::vector<Cplx> points, KDTree2& border,
                          double tolerance, double step, const Edges& edges, size_t fixed_count,
                          const std::vector<size_t>& extra_fixed = {});

std::vector<size_t> choose(const std::vector<std::vector<int32_t>>& columns, size_t count,
                           const std::vector<double>& costs, size_t fixed_count = 0,
                           const std::vector<size_t>& extra_fixed = {});

// indices of points covered by piece; precondition: points sorted by real part
std::vector<int32_t> sample_hits(const Piece& piece, const std::vector<Cplx>& points);

bool ellipse_contained(const Piece& piece, const Edges& edges);

}  // namespace gr::vf::detail
