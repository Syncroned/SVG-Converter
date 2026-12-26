#pragma once

// Port of vector_candidates.py - recognize affine-compatible vector
// structures before raster inference.

#include <string>
#include <tuple>
#include <vector>

#include "core/mat3.hpp"
#include "svg_analysis.hpp"

namespace gr {

struct VectorSpec {
    std::string primitive;
    Mat3 matrix;
    std::string source;
};

std::vector<VectorSpec> vector_primitive_specs(const std::string& data, const AnalyzedSVG& analyzed);

}  // namespace gr
