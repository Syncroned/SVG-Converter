#pragma once

// Port of svg_analysis.py - input SVG analysis: rasterization, viewbox
// extraction, color-layer separation.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/mat3.hpp"
#include "core/model.hpp"
#include "core/ndarray.hpp"

namespace gr {

struct AnalyzedSVG {
    std::string source;  // original bytes
    Array2D<std::array<uint8_t, 4>> image;  // straight RGBA raster
    ImageD alpha;                            // alpha in 0..1
    MaskU8 silhouette;
    std::map<std::string, MaskU8> color_masks;
    std::map<std::string, double> color_opacities;
    std::array<double, 4> viewbox{};
    int raster_width = 0, raster_height = 0;
    Mat3 coordinate_scale;
    std::map<std::string, int> shape_counts;
    int transformed_elements = 0;
    int stroked_elements = 0;
    int fill_rule_elements = 0;
};

std::string read_svg(const std::string& path_or_bytes);

std::array<double, 4> svg_viewbox(const std::string& data, std::pair<int, int> fallback_size = {256, 256});

// rasterize SVG bytes to straight (non-premultiplied) RGBA at exact size,
// using lunasvg (cairosvg equivalent)
Array2D<std::array<uint8_t, 4>> rasterize_svg(const std::string& data, int width, int height);

AnalyzedSVG analyze_svg(const std::string& path_or_bytes, const QualitySettings& settings);

}  // namespace gr
