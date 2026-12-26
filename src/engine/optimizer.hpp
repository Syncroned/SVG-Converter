#pragma once

// Port of optimizer.py - greedy raster candidate selection.

#include <map>
#include <string>
#include <vector>

#include "candidates.hpp"
#include "core/model.hpp"
#include "vector_candidates.hpp"

namespace gr {

struct RegionStats {
    double coverage = 1.0;
    int64_t missing_pixels = 0;
    int rounds = 0;
    int64_t candidates = 0;
    int64_t target_pixels = 0;
};

class GreedyOptimizer {
public:
    explicit GreedyOptimizer(const QualitySettings& settings) : settings(settings), generator(settings) {}

    std::pair<std::vector<PrimitiveInstance>, RegionStats> reconstruct_region(const MaskU8& target,
                                                                              const std::string& color, int z_index,
                                                                              const std::vector<VectorSpec>& seed_specs = {});

private:
    QualitySettings settings;
    CandidateGenerator generator;
};

}  // namespace gr
