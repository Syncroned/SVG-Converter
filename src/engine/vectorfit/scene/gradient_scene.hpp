#pragma once

// Port of vectorfit/gradient_scene.py - gradient-aware vector scene parsing
// and quadrature validation.

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "core/geom.hpp"
#include "svg/xml.hpp"
#include "vectorfit/scene/gradient_paint.hpp"

namespace gr::vf {

struct PaintedShape {
    geom::Geometry geometry;
    std::string paint_kind;  // "solid" or "gradient"
    PaintRef paint;
    int z_index = 0;
    double opacity = 1.0;
    std::string element_type = "path";
    std::string path_data;
    std::string fill_rule = "nonzero";
    Mat3 matrix = Mat3::identity();
    std::array<double, 4> local_bbox{0, 0, 0, 0};
};

struct OutputPaintedPiece {
    std::string name;
    Mat3 matrix;
    RGBA rgba{0, 0, 0, 0};
    int z_index = 0;
};

struct PaintedScene {
    xml::ElementPtr root;
    GradientMap gradients;
    std::vector<PaintedShape> shapes;
};

// Parse a vector scene with resolved gradient paints. Walks the XML tree
// applying transform chains, style inheritance, and use resolution
// (svgelements-equivalent flattening).
PaintedScene parse_painted_scene(const xml::ElementPtr& source);

geom::Geometry scene_union(const std::vector<PaintedShape>& shapes);

RGBA solid_rgba(const PaintRef& paint);

// Composite source vector shapes analytically at quadrature points.
// Returns (rgb[N][3], alpha[N]).
std::pair<std::vector<std::array<double, 3>>, std::vector<double>> evaluate_shapes(
    const std::vector<PaintedShape>& shapes, const std::vector<std::pair<double, double>>& xy);

std::vector<OutputPaintedPiece> output_painted_pieces(const xml::ElementPtr& root);

std::pair<std::vector<std::array<double, 3>>, std::vector<double>> evaluate_output_pieces(
    const std::vector<OutputPaintedPiece>& pieces, const std::vector<std::pair<double, double>>& xy);

// (points, cell_area)
std::pair<std::vector<std::pair<double, double>>, double> quadrature_points(const std::array<double, 4>& bounds,
                                                                            int density = 256);

struct CompositeMetrics {
    int points = 0;
    double mae = 0;
    std::array<double, 4> channel_mae{};
    double rmse = 0;
    std::array<double, 4> channel_rmse{};
    double max_abs_error = 0;
    double alpha_mae = 0;
    double coverage_error = 0;
    double mean_alpha_error = 0;
};

std::optional<CompositeMetrics> composite_metrics(const std::vector<PaintedShape>& source_shapes,
                                                  const xml::ElementPtr& output_root, int density = 256);

}  // namespace gr::vf
