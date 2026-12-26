// Port of validation.py - raster mask metrics.

#include "validation.hpp"

#include <cmath>

#include "raster/rasterops.hpp"
#include "raster.hpp"
#include "svg_analysis.hpp"

namespace gr {

ValidationMetrics compute_metrics(const MaskU8& target_in, const MaskU8& reconstructed_in) {
    int h = target_in.rows, w = target_in.cols;
    int64_t target_area = 0, reconstructed_area = 0, intersection = 0, uni = 0, missing = 0, protrusion = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            bool t = target_in(y, x) != 0;
            bool r = reconstructed_in(y, x) != 0;
            target_area += t;
            reconstructed_area += r;
            intersection += t && r;
            uni += t || r;
            missing += t && !r;
            protrusion += r && !t;
        }

    MaskU8 tb = boundary(target_in);
    MaskU8 rb = boundary(reconstructed_in);
    // distance to nearest boundary pixel: EDT of the inverted boundary images
    MaskU8 inv_tb(h, w), inv_rb(h, w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            inv_tb(y, x) = tb(y, x) ? 0 : 1;
            inv_rb(y, x) = rb(y, x) ? 0 : 1;
        }
    ImageD dist_to_target = distance_transform_l2(inv_tb, 3);
    ImageD dist_to_reconstruction = distance_transform_l2(inv_rb, 3);
    double sum = 0, maxdev = 0;
    int64_t count = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (rb(y, x)) {
                double d = dist_to_target(y, x);
                sum += d;
                maxdev = std::max(maxdev, d);
                ++count;
            }
            if (tb(y, x)) {
                double d = dist_to_reconstruction(y, x);
                sum += d;
                maxdev = std::max(maxdev, d);
                ++count;
            }
        }
    double mean_deviation = count ? sum / count : 0.0;
    if (!count) maxdev = 0.0;

    ValidationMetrics m;
    double denominator = std::max<int64_t>(1, target_area);
    m.target_area = (double)target_area;
    m.reconstructed_area = (double)reconstructed_area;
    m.intersection_area = (double)intersection;
    m.union_area = (double)uni;
    m.iou = uni ? (double)intersection / uni : 1.0;
    m.area_difference = std::abs((double)(target_area - reconstructed_area)) / denominator;
    m.missing_area = (double)missing;
    m.missing_fraction = missing / denominator;
    m.protrusion_area = (double)protrusion;
    m.protrusion_fraction = protrusion / denominator;
    m.mean_boundary_deviation = mean_deviation;
    m.max_boundary_deviation = maxdev;
    m.target_holes = count_holes(target_in);
    m.reconstructed_holes = count_holes(reconstructed_in);
    return m;
}

std::pair<MaskU8, Array2D<std::array<uint8_t, 4>>> render_svg_mask(const std::string& svg, int width, int height) {
    auto image = rasterize_svg(svg, width, height);
    MaskU8 mask(height, width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) mask(y, x) = image(y, x)[3] / 255.0 >= 0.5 ? 1 : 0;
    return {mask, image};
}

}  // namespace gr
