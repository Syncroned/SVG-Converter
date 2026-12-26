#pragma once

// Port of exporter.py - legacy pipeline SVG serialization.

#include <string>
#include <vector>

#include "core/model.hpp"

namespace gr {

std::string export_svg(const std::vector<PrimitiveInstance>& instances, const std::array<double, 4>& viewbox,
                       const Mat3& coordinate_scale);

}  // namespace gr
