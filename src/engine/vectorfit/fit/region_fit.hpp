#pragma once

// Port of vectorfit/region_fit.py - coverage-based primitive selection.

#include "vectorfit/fit/contour_fit.hpp"
#include "vectorfit/fit/overlap_fit.hpp"

namespace gr::vf {

// contains: vectorized containment test of points in a primitive
std::vector<char> contains(const Piece& piece, const std::vector<Cplx>& points, double inset = 0.0);

Cplx anchor(const Piece& piece);

std::vector<Piece> region_cover(const std::vector<std::vector<Cplx>>& contours,
                                std::vector<Piece> parts, double tolerance, bool evenodd,
                                const std::vector<std::vector<Cplx>>* detail = nullptr,
                                size_t fixed_count = 0);

std::vector<Piece> polish(std::vector<Piece> parts, const std::vector<std::vector<Cplx>>& contours,
                          double tolerance, bool evenodd);

std::vector<Piece> curved_rims(const std::vector<std::vector<Cplx>>& contours, double tolerance, bool evenodd);

}  // namespace gr::vf
