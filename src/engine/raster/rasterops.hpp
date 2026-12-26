#pragma once

// cv2-equivalent raster operations used by georeconstruct.
// Implemented from scratch following the published algorithms:
//   - fillPoly: scanline polygon fill
//   - erode/dilate: flat 3x3 kernel morphology
//   - distanceTransform: exact Euclidean EDT (Felzenszwalb-Huttenlocher),
//     same result as both cv2.distanceTransform(DIST_L2) and
//     scipy.ndimage.distance_transform_edt
//   - findContours: Suzuki-Abe border following with RETR_EXTERNAL /
//     RETR_CCOMP hierarchies and CHAIN_APPROX_SIMPLE / NONE compression
//   - fitEllipse: Fitzgibbon direct least-squares
//   - minAreaRect/boxPoints: rotating calipers
//   - approxPolyDP: Douglas-Peucker
//   - fitLine (DIST_L2): total least squares
//   - kmeans: Lloyd with kmeans++ seeding
//   - connectedComponents: 8-connectivity union-find
//   - warpAffine INTER_NEAREST

#include "core/ndarray.hpp"

namespace gr {

struct Contour {
    std::vector<int> xs, ys;  // pixel coordinates, OpenCV ordering convention
    size_t size() const { return xs.size(); }
};

struct HierarchyItem {
    int next = -1, prev = -1, child = -1, parent = -1;
};

// fill polygon (Nx2 float points, rounded like np.rint to int32) into mask
void fill_poly(MaskU8& mask, const Points& points, uint8_t value);

MaskU8 erode3(const MaskU8& mask);
// cv2.erode with a flat ones((k,k)) kernel, centered anchor
MaskU8 erode_kernel(const MaskU8& mask, int k);
MaskU8 dilate3(const MaskU8& mask);

// Exact Euclidean distance transform of the input: distance to nearest zero
// pixel, computed for all nonzero pixels (scipy.ndimage.distance_transform_edt
// semantics; NOT what cv2.distanceTransform computes).
ImageD distance_transform_edt(const MaskU8& src);

// cv2.distanceTransform(src, cv2.DIST_L2, maskSize): fixed-point chamfer
// approximation - exactly OpenCV's integer arithmetic, float32 output values.
ImageD distance_transform_l2(const MaskU8& src, int mask_size);

struct ContourResult {
    std::vector<Contour> contours;
    std::vector<HierarchyItem> hierarchy;  // empty when retrieval is external-only
};

enum class Retrieval { External, CComp };
enum class Approx { None, Simple };

ContourResult find_contours(const MaskU8& mask, Retrieval mode, Approx method);

double contour_area(const Contour& c);
double arc_length(const Contour& c, bool closed);
Contour approx_poly_dp(const Contour& c, double epsilon, bool closed);

struct RotatedRect {
    double cx, cy, width, height, angle;
};
RotatedRect min_area_rect(const Contour& c);
std::vector<std::pair<double, double>> box_points(const RotatedRect& rect);

struct EllipseFit {
    double cx, cy, major, minor, angle_deg;  // OpenCV fitEllipse returns center, axes sizes, angle
};
EllipseFit fit_ellipse(const Contour& c);

struct LineFit {
    double vx, vy, x0, y0;
};
LineFit fit_line_l2(const Contour& c);

// connected components, 8-connectivity; returns label count and labels (0=bg)
std::pair<int, Array2D<int>> connected_components(const MaskU8& mask);

// kmeans over float samples; returns cluster centers. samples: rows x dims
std::vector<std::vector<float>> kmeans_pp(const std::vector<std::vector<float>>& samples, int k,
                                          int max_iter, double eps, int attempts, uint64_t seed);

// warp affine inverse-mapped nearest neighbour
MaskU8 warp_affine_nearest(const MaskU8& src, const double m[2][3], int width, int height);

}  // namespace gr
