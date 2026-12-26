#pragma once

// Port of visualize.py - debug visualization helpers.

#include <cstdint>
#include <string>
#include <vector>

#include "core/model.hpp"
#include "core/ndarray.hpp"

namespace gr {

// encode RGBA or RGB image as PNG bytes. rgba=true for 4-channel input.
std::vector<uint8_t> png_bytes(const Array2D<std::array<uint8_t, 4>>& image);
std::vector<uint8_t> png_bytes_rgb(const Array2D<std::array<uint8_t, 3>>& image);

std::string data_url(const std::vector<uint8_t>& data);

Array2D<std::array<uint8_t, 3>> comparison_image(const MaskU8& target, const MaskU8& reconstructed);

Array2D<std::array<uint8_t, 3>> placement_image(const std::vector<PrimitiveInstance>& instances, int height,
                                                int width);

void write_debug_html(const std::string& path, const Array2D<std::array<uint8_t, 4>>& original_rgba,
                      const Array2D<std::array<uint8_t, 4>>& reconstructed_rgba, const MaskU8& target,
                      const MaskU8& reconstructed, const ReconstructionResult& result);

}  // namespace gr
