#pragma once

// Port of vectorfit/shape_fit.py - fit affine unit primitives to contours.

#include "core/piece.hpp"
#include <optional>

namespace gr::vf {

// overlap_seams: move coincident straight edges into their neighbor
std::vector<Piece> overlap_seams(std::vector<Piece> parts, double tolerance = 0.25);

// ellipse fit exported for overlap_fit.envelope_quarters
std::optional<Piece> ellipse_fit(const std::vector<Cplx>& points);

// fit_contour: compare boundary deviation and area, rejecting hollow fits
std::optional<Piece> fit_contour(const std::vector<Cplx>& points, double tolerance, bool no_shear);

// fit_caps: cut off convex runs with sectors
std::pair<std::vector<Piece>, std::vector<Cplx>> fit_caps(std::vector<Cplx> points, double tolerance, bool opaque);

}  // namespace gr::vf
