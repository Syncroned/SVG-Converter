#pragma once

// Port of primitives.py - primitive asset access and affine matrix helpers.

#include <string>
#include <vector>

#include "core/mat3.hpp"

namespace gr {

extern const char* PRIMITIVE_NAMES[5];

// raw SVG text of the primitive asset
const std::string& primitive_svg(const std::string& name);
// inner XML of the primitive asset root (concatenated children)
const std::string& primitive_body(const std::string& name);

// sampled polygon points of the primitive in its unit domain
const std::vector<std::pair<double, double>>& primitive_polygon(const std::string& name);

// affine_matrix/translation/scaling/rotation_degrees live in core/mat3.hpp
Mat3 compose(std::initializer_list<Mat3> matrices);

// transform Nx2 points by a 3x3 matrix
std::vector<std::pair<double, double>> transform_points(const std::vector<std::pair<double, double>>& points,
                                                        const Mat3& matrix);

std::string matrix_svg(const Mat3& matrix);

}  // namespace gr
