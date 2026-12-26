// Port of optimizer.py - greedy raster candidate selection.

#include "optimizer.hpp"

// count-trailing-zeros portable across gcc/clang (__builtin_ctzll) and MSVC
// (_BitScanForward64); only called on nonzero values in the bitset loops.
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static inline int gr_ctzll(uint64_t v) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, v);
    return (int)idx;
}
#else
static inline int gr_ctzll(uint64_t v) { return __builtin_ctzll(v); }
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <intrin.h>

#include "raster.hpp"

namespace gr {

namespace {
struct OptProf {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    bool on = std::getenv("GR_PROFILE") != nullptr;
    void mark(const char* name, int z) {
        if (!on) return;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[profile] z%d %-26s %9.1f ms\n", z, name, ms);
        t0 = std::chrono::steady_clock::now();
    }
};
}  // namespace

std::pair<std::vector<PrimitiveInstance>, RegionStats> GreedyOptimizer::reconstruct_region(
    const MaskU8& target_in, const std::string& color, int z_index, const std::vector<VectorSpec>& seed_specs) {
    const MaskU8& target = target_in;
    int64_t target_area = 0;
    for (int y = 0; y < target.rows; ++y)
        for (int x = 0; x < target.cols; ++x) target_area += target(y, x) ? 1 : 0;
    if (target_area == 0) {
        RegionStats stats;
        stats.coverage = 1.0;
        stats.rounds = 0;
        stats.candidates = 0;
        return {{}, stats};
    }
    MaskU8 covered(target.rows, target.cols);
    std::vector<PrimitiveInstance> selected;
    int64_t candidate_total = 0;
    int rounds_with_selection = 0;
    double min_gain = std::max(2.0, target_area * settings.min_gain_fraction);

    auto covered_in_target = [&]() {
        int64_t sum = 0;
        for (int y = 0; y < target.rows; ++y)
            for (int x = 0; x < target.cols; ++x)
                if (covered(y, x) && target(y, x)) ++sum;
        return sum;
    };

    for (int round_index = 0; round_index < std::max(1, settings.refinement_rounds); ++round_index) {
        double coverage = (double)covered_in_target() / target_area;
        if (coverage >= settings.target_coverage || (int)selected.size() >= settings.max_primitives) break;
        MaskU8 residual(target.rows, target.cols);
        for (int y = 0; y < target.rows; ++y)
            for (int x = 0; x < target.cols; ++x)
                residual(y, x) = (target(y, x) && !covered(y, x)) ? 1 : 0;
        OptProf genprof;
        std::vector<Candidate> candidates =
            generator.generate(target, round_index == 0 ? nullptr : &residual);
        genprof.mark("generate", z_index);
        if (round_index == 0 && !seed_specs.empty()) {
            std::vector<Candidate> seeded;
            for (const auto& spec : seed_specs) {
                auto candidate = generator.evaluate(spec.primitive, spec.matrix, target, spec.source);
                if (candidate) seeded.push_back(std::move(*candidate));
            }
            for (auto& candidate : seeded) {
                if (candidate.source.compare(0, 7, "vector-") == 0 &&
                    (int)selected.size() < settings.max_primitives) {
                    int64_t new_gain = 0;
                    for (int y = 0; y < target.rows; ++y)
                        for (int x = 0; x < target.cols; ++x)
                            if (candidate.mask(y, x) && target(y, x) && !covered(y, x)) ++new_gain;
                    if (new_gain == 0) continue;
                    for (int y = 0; y < target.rows; ++y)
                        for (int x = 0; x < target.cols; ++x)
                            if (candidate.mask(y, x)) covered(y, x) = 1;
                    PrimitiveInstance instance;
                    instance.primitive = candidate.primitive;
                    instance.matrix = candidate.matrix;
                    instance.color = color;
                    instance.z_index = z_index;
                    instance.source = candidate.source;
                    instance.metadata["gain_pixels"] = (double)new_gain;
                    instance.metadata["overlap_pixels"] = 0;
                    instance.metadata["outside_fraction"] = candidate.outside_fraction;
                    instance.metadata["round"] = round_index;
                    instance.metadata["vector_seed"] = 1;
                    selected.push_back(instance);
                    // once seeded, zero the mask so greedy never repicks it
                    candidate.mask.fill(0);
                }
            }
            std::vector<Candidate> merged;
            for (auto& c : seeded) merged.push_back(std::move(c));
            for (auto& c : candidates) merged.push_back(std::move(c));
            candidates = std::move(merged);
        }
        candidate_total += (int64_t)candidates.size();
        size_t selected_before = selected.size();

        OptProf prof;

        // Bitset planes for the greedy scan. All gain/overlap arithmetic is exact integer
        // logic, so the packed representation cannot change any outcome - the scan order,
        // tie-breaks and selection semantics are identical to the byte-wise version.
        const size_t npix = (size_t)target.rows * target.cols;
        const size_t W = (npix + 63) / 64;
        auto tobits = [&](const MaskU8& m) {
            std::vector<uint64_t> bits(W, 0);
            for (size_t i = 0; i < npix; ++i)
                if (m.data[i]) bits[i >> 6] |= 1ull << (i & 63);
            return bits;
        };
        std::vector<uint64_t> targetbits = tobits(target);
        std::vector<uint64_t> covbits = tobits(covered);
        std::vector<std::vector<uint64_t>> candbits(candidates.size());
        std::vector<char> candbits_ok(candidates.size(), 0);

        while ((int)selected.size() < settings.max_primitives) {
            int best_index = -1;
            int64_t best_gain = 0;
            double best_score = 0.0;
            int64_t best_overlap = 0;
            for (size_t i = 0; i < candidates.size(); ++i) {
                Candidate& candidate = candidates[i];
                if (!candidate.has_mask) {
                    candidate.mask =
                        rasterize_primitive(candidate.primitive, candidate.matrix, target.rows, target.cols);
                    candidate.has_mask = true;
                }
                if (!candbits_ok[i]) {
                    candbits[i] = tobits(candidate.mask);
                    candbits_ok[i] = 1;
                }
                const std::vector<uint64_t>& cb = candbits[i];
                int64_t gain = 0, overlap = 0;
                for (size_t w = 0; w < W; ++w) {
                    uint64_t c = cb[w];
                    if (!c) continue;
                    gain += (int64_t)__popcnt64(c & targetbits[w] & ~covbits[w]);
                    overlap += (int64_t)__popcnt64(c & covbits[w]);
                }
                if (gain <= 0) continue;
                double score = gain - settings.overlap_penalty * overlap;
                if (score > best_score + 1e-9 || (std::abs(score - best_score) <= 1e-9 && gain > best_gain)) {
                    best_index = (int)i;
                    best_gain = gain;
                    best_score = score;
                    best_overlap = overlap;
                }
            }
            if (best_index < 0 || best_gain < min_gain || best_score <= 0) break;
            Candidate& best = candidates[best_index];
            if (getenv("GR_GREEDY_DEBUG")) {
                Mat3& m = best.matrix;
                fprintf(stderr, "epick %d %s %s gain %lld overlap %lld score %.17g mat %.17g %.17g %.17g %.17g %.17g %.17g\n",
                        (int)selected.size(), best.primitive.c_str(), best.source.c_str(), (long long)best_gain,
                        (long long)best_overlap, best_score, m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2));
            }
            {
                const std::vector<uint64_t>& bb = candbits[best_index];
                for (size_t w = 0; w < W; ++w) {
                    uint64_t bits = bb[w];
                    while (bits) {
                        int bit = gr_ctzll(bits);
                        bits &= bits - 1;
                        size_t idx = (w << 6) + bit;
                        covered.data[idx] = 1;
                    }
                    covbits[w] |= bb[w];
                }
            }
            PrimitiveInstance instance;
            instance.primitive = best.primitive;
            instance.matrix = best.matrix;
            instance.color = color;
            instance.z_index = z_index;
            instance.source = best.source;
            instance.metadata["gain_pixels"] = (double)best_gain;
            instance.metadata["overlap_pixels"] = (double)best_overlap;
            instance.metadata["outside_fraction"] = best.outside_fraction;
            instance.metadata["round"] = round_index;
            selected.push_back(instance);
            // once selected, a candidate has no remaining marginal value
            best.mask.fill(0);
            candbits[best_index].clear();
            candbits_ok[best_index] = 0;
            coverage = (double)covered_in_target() / target_area;
            if (coverage >= settings.target_coverage) break;
        }

        prof.mark("greedy-scan", z_index);

        if (selected.size() > selected_before)
            ++rounds_with_selection;
        else if (round_index > 0)
            break;
    }

    int64_t missing = 0;
    for (int y = 0; y < target.rows; ++y)
        for (int x = 0; x < target.cols; ++x)
            if (target(y, x) && !covered(y, x)) ++missing;
    RegionStats stats;
    stats.coverage = (double)covered_in_target() / target_area;
    stats.missing_pixels = missing;
    stats.rounds = rounds_with_selection;
    stats.candidates = candidate_total;
    stats.target_pixels = target_area;
    return {selected, stats};
}

}  // namespace gr
