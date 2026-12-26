// Port of raster.py - raster primitive helpers.

#include "raster.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "raster/rasterops.hpp"
#include "primitives.hpp"

namespace gr {

MaskU8 rasterize_primitive(const std::string& name, const Mat3& matrix, int height, int width) {
    auto points = transform_points(primitive_polygon(name), matrix);
    MaskU8 mask(height, width);
    fill_poly(mask, Points::from(points), 1);
    if (std::getenv("GR_RASTPROBE")) {
        int64_t sum = 0;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) sum += mask(y, x) ? 1 : 0;
        fprintf(stderr, "rastprobe %s sum=%lld pts=", name.c_str(), (long long)sum);
        for (auto& p : points) fprintf(stderr, "%.17g,%.17g ", p.first, p.second);
        fprintf(stderr, "\n");
    }
    return mask;
}

std::pair<MaskU8, Array2D<std::array<uint8_t, 3>>> rasterize_instances(const std::vector<PrimitiveInstance>& instances,
                                                                       int height, int width) {
    MaskU8 silhouette(height, width);
    Array2D<std::array<uint8_t, 3>> colors(height, width);
    std::vector<PrimitiveInstance> sorted = instances;
    std::sort(sorted.begin(), sorted.end(), [](const PrimitiveInstance& a, const PrimitiveInstance& b) {
        return a.z_index < b.z_index;
    });
    for (const auto& instance : sorted) {
        MaskU8 mask = rasterize_primitive(instance.primitive, instance.matrix, height, width);
        std::string value = instance.color;
        if (!value.empty() && value[0] == '#') value = value.substr(1);
        std::array<uint8_t, 3> rgb{0, 0, 0};
        if (value.size() >= 6) {
            rgb[0] = (uint8_t)std::stoi(value.substr(0, 2), nullptr, 16);
            rgb[1] = (uint8_t)std::stoi(value.substr(2, 2), nullptr, 16);
            rgb[2] = (uint8_t)std::stoi(value.substr(4, 2), nullptr, 16);
        }
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                if (mask(y, x)) {
                    silhouette(y, x) = 1;
                    colors(y, x) = rgb;
                }
    }
    return {silhouette, colors};
}

MaskU8 boundary(const MaskU8& mask) {
    MaskU8 eroded = erode3(mask);
    MaskU8 out(mask.rows, mask.cols);
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x) out(y, x) = (mask(y, x) && !eroded(y, x)) ? 1 : 0;
    return out;
}

int count_holes(const MaskU8& mask) {
    auto result = find_contours(mask, Retrieval::CComp, Approx::Simple);
    int count = 0;
    for (const auto& item : result.hierarchy)
        if (item.parent >= 0) ++count;
    return count;
}

}  // namespace gr
