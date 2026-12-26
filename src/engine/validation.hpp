#pragma once

// Port of validation.py - raster mask metrics.

#include <string>

#include "core/model.hpp"
#include "core/ndarray.hpp"

namespace gr {

ValidationMetrics compute_metrics(const MaskU8& target, const MaskU8& reconstructed);

// render svg text at exact size, returning (silhouette mask, RGBA image)
std::pair<MaskU8, Array2D<std::array<uint8_t, 4>>> render_svg_mask(const std::string& svg, int width, int height);

}  // namespace gr
