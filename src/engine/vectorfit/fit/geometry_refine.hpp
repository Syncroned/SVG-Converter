#pragma once

// Port of vectorfit/geometry_refine.py - direct vector-geometry validation
// and complexity reduction.

#include "core/geom.hpp"
#include "core/model.hpp"
#include "vectorfit/fit/render_fit.hpp"

#include <tuple>

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

double signed_area(const std::vector<std::pair<double, double>>& points);

std::vector<std::pair<double, double>> transform_xy(const std::vector<std::pair<double, double>>& points,
                                                    const Mat3& matrix);

// sample flattened contours of a path 'd' in world coordinates
std::vector<std::vector<std::pair<double, double>>> sample_path(const std::string& d, double tolerance,
                                                                const Mat3& matrix);
std::pair<std::vector<std::vector<std::pair<double, double>>>, std::vector<char>> sample_path_with_closure(
    const std::string& d, double tolerance, const Mat3& matrix);

geom::Geometry contour_geometry(const std::vector<std::vector<std::pair<double, double>>>& contours,
                                const std::string& fill_rule);

geom::Geometry source_geometry(const ElementPtr& root, double curve_tolerance = 0.01);

std::vector<std::pair<double, double>> primitive_points(const std::string& name);

// exact primitive containment test in matrix coordinates (gradient-aware)
std::vector<char> primitive_mask(const std::string& name, const Mat3& matrix,
                                 const std::vector<std::pair<double, double>>& points);

struct OutputPiece {
    ElementPtr parent;
    ElementPtr use;
    std::string name;
    Mat3 world;
};
std::vector<OutputPiece> output_pieces(const ElementPtr& root);

geom::Geometry output_geometry(const ElementPtr& root);

// (iou, missing_fraction, extra_fraction) � nullopt when either geometry empty
std::optional<std::tuple<double, double, double>> geometric_metrics(const geom::Geometry& source_geom,
                                                                    const ElementPtr& output_root);

struct ShapeQuality {
    int missing_component_count = 0;
    double missing_component_area = 0;
    double largest_missing_component = 0;
    int extra_component_count = 0;
    double extra_component_area = 0;
    double largest_extra_component = 0;
    int unintended_hole_count = 0;
    double unintended_hole_area = 0;
    int deep_artifact_component_count = 0;
    double boundary_deviation_mean = 0;
    double boundary_deviation_p95 = 0;
    double boundary_deviation_max = 0;
};

std::optional<ShapeQuality> shape_quality_metrics(const geom::Geometry& source_geom, const ElementPtr& output_root,
                                                  double component_area = 1.0);

std::optional<ValidationMetrics> vector_validation_metrics(const geom::Geometry& source_geom,
                                                           const ElementPtr& output_root);

struct PruneStats {
    int initial_pieces = 0;
    int removed = 0;
    bool pruned = false;
    int remaining_pieces = 0;
    double lattice_iou = 0;
    double lattice_cell_area = 0;
};

std::pair<ElementPtr, PruneStats> prune_redundant(ElementPtr root, const geom::Geometry& source_geom,
                                                  double target_iou = 0.995, int preferred_count = 300,
                                                  double safety = 0.0003);

}  // namespace gr::vf
