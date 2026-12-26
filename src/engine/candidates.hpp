#pragma once

// Port of candidates.py - candidate primitive generation from raster masks.

#include <memory>
#include <string>
#include <vector>

#include "core/mat3.hpp"
#include "core/model.hpp"
#include "core/ndarray.hpp"
#include "raster/rasterops.hpp"

namespace gr {

using XY = std::pair<double, double>;

struct Candidate {
    std::string primitive;
    Mat3 matrix;
    std::string source;
    int64_t area = 0;
    double outside_fraction = 0.0;
    MaskU8 mask;  // empty means invalidated/unused
    bool has_mask = false;
};

// affine matrix fitting helpers (shared with vector_candidates)
Mat3 triangle_matrix(const std::vector<XY>& points);
std::vector<XY> cyclic_quad(const std::vector<XY>& points);
Mat3 parallelogram_matrix(const std::vector<XY>& points);
Mat3 expand_unit_square_matrix(const Mat3& matrix);
Mat3 expand_triangle_matrix(const Mat3& matrix);
Mat3 center_scaled_matrix(const Mat3& matrix, double scale, XY center);
Mat3 ellipse_matrix(XY center, XY size, double angle);
Mat3 quarter_matrix(XY center, XY first_radius, XY second_radius);
Mat3 ring_quarter_matrix(XY center, double radius, double rotation);

// (area, x0, y0, x1-exclusive, y1-exclusive)
struct Rect5 {
    int64_t area = 0;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};
std::vector<Rect5> largest_rectangles(const MaskU8& binary, int count = 3);

std::vector<XY> refine_quad_corners(const Contour& contour, const std::vector<XY>& approx_points);

class CandidateGenerator {
public:
    explicit CandidateGenerator(const QualitySettings& settings) : settings(settings) {}

    std::unique_ptr<Candidate> evaluate(const std::string& primitive, const Mat3& matrix, const MaskU8& target,
                                        const std::string& source);

    std::vector<Candidate> generate(const MaskU8& target, const MaskU8* residual = nullptr);

private:
    QualitySettings settings;
    ImageD target_distance;

    void add(std::vector<Candidate>& out, const std::string& primitive, const Mat3& matrix, const MaskU8& target,
             const std::string& source);
    std::vector<Candidate> contour_candidates(const MaskU8& working, const MaskU8& target);
    std::vector<Candidate> ring_candidates(const MaskU8& working, const MaskU8& target);
    std::vector<Candidate> oriented_rectangle_candidates(const MaskU8& working, const MaskU8& target);
    std::vector<Candidate> distance_circle_candidates(const MaskU8& working, const MaskU8& target);
    std::vector<Candidate> quarter_arc_candidates(const MaskU8& working, const MaskU8& target);
    std::vector<Candidate> rounded_rectangle_corner_candidates(const MaskU8& working, const MaskU8& target);
    std::vector<Candidate> triangle_candidates(const MaskU8& working, const MaskU8& target);
    std::vector<Candidate> deduplicate(std::vector<Candidate> candidates);
};

}  // namespace gr
