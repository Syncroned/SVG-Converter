#pragma once

// Port of vectorfit/local_refine.py - local affine refinement of placed primitives.

#include "core/geom.hpp"
#include "vectorfit/fit/geometry_refine.hpp"

namespace gr::vf {

struct RimStats {
    int candidates = 0;
    int added = 0;
};
std::pair<ElementPtr, RimStats> reinforce_curved_rims(ElementPtr root, const geom::Geometry& source_geom,
                                                      double tolerance, int max_count, int max_add = 20,
                                                      double score_threshold = 0.5);

struct ThinStats {
    int targets = 0, optimized = 0, moves = 0;
};
std::pair<ElementPtr, ThinStats> refine_thin_artifacts(ElementPtr root, const geom::Geometry& source_geom,
                                                       int max_pieces = 14, int resolution_scale = 20000);

struct ExpandStats {
    int pieces = 0, moves = 0, passes = 0;
    bool improved = false;
    double initial_iou = 0, final_iou = 0;
};
std::pair<ElementPtr, ExpandStats> expand_seams(ElementPtr root, const geom::Geometry& source_geom, int passes = 2);

struct SeamStats {
    int pieces = 0, targets = 0, candidates = 0, moves = 0;
    bool improved = false;
    double initial_iou = 0, final_iou = 0;
};
std::pair<ElementPtr, SeamStats> close_deep_seams(ElementPtr root, const geom::Geometry& source_geom,
                                                  int max_targets = 32, double iou_budget = 2e-5,
                                                  double move_margin = 1e-5);

struct PolishStats {
    int pieces = 0, moves = 0, passes = 0;
    bool improved = false;
    bool reverted = false;
    double initial_iou = 0, final_iou = 0;
};
std::pair<ElementPtr, PolishStats> polish_transforms(ElementPtr root, const geom::Geometry& source_geom,
                                                     int passes = 2, int resolution = 3000, bool spill_guard = true);

}  // namespace gr::vf
