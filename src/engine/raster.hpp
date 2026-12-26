#pragma once

// Port of raster.py - raster primitive helpers.

#include <cstdint>
#include <string>
#include <vector>

#include "core/model.hpp"
#include "core/ndarray.hpp"

namespace gr {

using XYI = std::pair<double, double>;

// rasterize one primitive into a mask of shape (h, w)
MaskU8 rasterize_primitive(const std::string& name, const Mat3& matrix, int height, int width);

// composite all instances: returns (silhouette mask, rgb image)
std::pair<MaskU8, Array2D<std::array<uint8_t, 3>>> rasterize_instances(const std::vector<PrimitiveInstance>& instances,
                                                                       int height, int width);

// erosion boundary of a boolean mask
MaskU8 boundary(const MaskU8& mask);

int count_holes(const MaskU8& mask);

}  // namespace gr
