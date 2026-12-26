#pragma once

// Port of model.py - data structures.

#include "core/mat3.hpp"

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace gr {

struct QualitySettings {
    std::string preset = "medium";
    int resolution = 256;
    int max_primitives = 160;
    double target_coverage = 0.985;
    double protrusion_tolerance = 0.01;
    double overlap_penalty = 0.08;
    double min_gain_fraction = 0.0015;
    int angle_steps = 18;
    int max_colors = 8;
    int refinement_rounds = 3;
    int random_seed = 7;
    double vector_tolerance = 0.1;
    double accuracy_target = 0.995;
    int accuracy_budget = 4000;
    int preferred_primitives = 290;

    static QualitySettings from_preset(const std::string& preset,
                                       const std::map<std::string, double>& overrides = {}) {
        QualitySettings s;
        if (preset == "fast") {
            s.resolution = 160; s.max_primitives = 300; s.preferred_primitives = 220;
            s.target_coverage = 0.955; s.protrusion_tolerance = 0.015; s.min_gain_fraction = 0.006;
            s.angle_steps = 9; s.refinement_rounds = 1; s.vector_tolerance = 0.25;
            s.accuracy_target = 0.96; s.accuracy_budget = 1000;
        } else if (preset == "medium") {
            s.resolution = 256; s.max_primitives = 400; s.preferred_primitives = 290;
            s.target_coverage = 0.985; s.protrusion_tolerance = 0.01; s.min_gain_fraction = 0.0015;
            s.angle_steps = 18; s.refinement_rounds = 3; s.vector_tolerance = 0.065;
            s.accuracy_target = 0.99; s.accuracy_budget = 500;
        } else if (preset == "high") {
            s.resolution = 512; s.max_primitives = 400; s.preferred_primitives = 400;
            s.target_coverage = 0.995; s.protrusion_tolerance = 0.006; s.min_gain_fraction = 0.0004;
            s.angle_steps = 30; s.refinement_rounds = 5; s.vector_tolerance = 0.05;
            s.accuracy_target = 0.995; s.accuracy_budget = 600;
        } else {
            throw std::runtime_error("unknown quality preset '" + preset + "'; expected fast, medium, or high");
        }
        s.preset = preset;
        for (const auto& [k, v] : overrides) {
            if (k == "resolution") s.resolution = (int)v;
            else if (k == "max_primitives") s.max_primitives = (int)v;
            else if (k == "target_coverage") s.target_coverage = v;
            else if (k == "protrusion_tolerance") s.protrusion_tolerance = v;
            else if (k == "overlap_penalty") s.overlap_penalty = v;
            else if (k == "min_gain_fraction") s.min_gain_fraction = v;
            else if (k == "angle_steps") s.angle_steps = (int)v;
            else if (k == "max_colors") s.max_colors = (int)v;
            else if (k == "refinement_rounds") s.refinement_rounds = (int)v;
            else if (k == "random_seed") s.random_seed = (int)v;
            else if (k == "vector_tolerance") s.vector_tolerance = v;
            else if (k == "accuracy_target") s.accuracy_target = v;
            else if (k == "accuracy_budget") s.accuracy_budget = (int)v;
            else if (k == "preferred_primitives") s.preferred_primitives = (int)v;
        }
        return s;
    }
};

struct PrimitiveInstance {
    std::string primitive;
    Mat3 matrix;
    std::string color;
    int z_index = 0;
    std::string source = "generated";
    std::map<std::string, double> metadata;

    Mat3 svg_matrix(const Mat3* coordinate_scale = nullptr) const {
        if (coordinate_scale) return *coordinate_scale * matrix;
        return matrix;
    }
    double area_estimate() const {
        return std::abs(matrix(0, 0) * matrix(1, 1) - matrix(0, 1) * matrix(1, 0));
    }
};

struct ValidationMetrics {
    double target_area = 0;
    double reconstructed_area = 0;
    double intersection_area = 0;
    double union_area = 0;
    double iou = 0;
    double area_difference = 0;
    double missing_area = 0;
    double missing_fraction = 0;
    double protrusion_area = 0;
    double protrusion_fraction = 0;
    double mean_boundary_deviation = 0;
    double max_boundary_deviation = 0;
    int target_holes = 0;
    int reconstructed_holes = 0;
    double color_iou = 0.0;
    int unintended_hole_count = 0;
    int deep_artifact_component_count = 0;
};

// JSON-ish value mirroring python's nested statistics/diagnostics dicts
struct DiagValue {
    using Map = std::map<std::string, DiagValue>;
    using List = std::vector<DiagValue>;
    std::variant<std::monostate, bool, int64_t, double, std::string, List, Map> value;
    DiagValue() = default;
    DiagValue(bool b) : value(b) {}
    DiagValue(int i) : value((int64_t)i) {}
    DiagValue(int64_t i) : value(i) {}
    DiagValue(double d) : value(d) {}
    DiagValue(const std::string& s) : value(s) {}
    DiagValue(const char* s) : value(std::string(s)) {}
    DiagValue(List l) : value(std::move(l)) {}
    DiagValue(Map m) : value(std::move(m)) {}
};
using Diagnostics = DiagValue::Map;

struct ReconstructionResult {
    std::string svg;
    std::vector<PrimitiveInstance> instances;
    ValidationMetrics metrics;
    Diagnostics statistics;
    std::map<std::string, std::vector<uint8_t>> debug_images;
};

}  // namespace gr
