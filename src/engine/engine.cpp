// Port of engine.py - public reconstruction engine.

#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "exporter.hpp"
#include "optimizer.hpp"
#include "validation.hpp"
#include "vector_candidates.hpp"
#include "vectorfit_adapter.hpp"
#include "visualize.hpp"

namespace gr {

namespace {

DiagValue::Map vector_summary(const AnalyzedSVG& analyzed) {
    DiagValue::Map out;
    DiagValue::Map counts;
    for (auto& kv : analyzed.shape_counts) counts[kv.first] = kv.second;
    out["shape_counts"] = counts;
    out["transformed_elements"] = analyzed.transformed_elements;
    out["stroked_elements"] = analyzed.stroked_elements;
    out["fill_rule_elements"] = analyzed.fill_rule_elements;
    return out;
}

DiagValue::Map region_stats_map(const RegionStats& s) {
    DiagValue::Map out;
    out["coverage"] = s.coverage;
    out["missing_pixels"] = s.missing_pixels;
    out["rounds"] = s.rounds;
    out["candidates"] = s.candidates;
    out["target_pixels"] = s.target_pixels;
    return out;
}

DiagValue::List raster_size_list(const AnalyzedSVG& analyzed) {
    return {analyzed.raster_width, analyzed.raster_height};
}

}  // namespace

ReconstructionResult ReconstructionEngine::reconstruct(const std::string& input_svg, const std::string& debug_html,
                                                       bool want_metrics) {
    auto prof_t0 = std::chrono::steady_clock::now();
    auto prof = [&](const char* name) {
        if (std::getenv("GR_PROFILE")) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_t0).count();
            std::fprintf(stderr, "[profile] %-32s %9.1f ms\n", name, ms);
        }
        prof_t0 = std::chrono::steady_clock::now();
    };
    AnalyzedSVG analyzed = analyze_svg(input_svg, settings);
    prof("analyze_svg");
    std::string vectorfit_error;
    try {
        RecreateVectorResult rv = recreate_vector(input_svg, analyzed, settings);
        prof("recreate_vector");
        if (!rv.validation) throw std::runtime_error("direct vector validation was unavailable");
        ReconstructionResult result;
        result.svg = rv.svg;
        result.instances = rv.instances;
        result.metrics = *rv.validation;
        std::map<std::string, int> primitive_counts;
        for (auto& instance : rv.instances) primitive_counts[instance.primitive] += 1;
        DiagValue::Map statistics;
        statistics["primitive_count"] = (int64_t)rv.instances.size();
        DiagValue::Map counts_value;
        for (auto& kv : primitive_counts) counts_value[kv.first] = (int64_t)kv.second;
        statistics["primitive_counts"] = counts_value;
        statistics["quality_preset"] = settings.preset;
        statistics["resolution"] = raster_size_list(analyzed);
        statistics["accuracy_target"] = settings.accuracy_target;
        statistics["input_vector_analysis"] = vector_summary(analyzed);
        statistics["vectorfit"] = rv.diagnostics;
        DiagValue::Map vf_counts;
        for (auto& kv : rv.counts) vf_counts[kv.first] = (int64_t)kv.second;
        statistics["vectorfit_counts"] = vf_counts;
        statistics["pipeline"] = "vectorfit";
        result.statistics = statistics;
        if (!debug_html.empty()) {
            auto rendered = render_svg_mask(result.svg, analyzed.raster_width, analyzed.raster_height);
            result.debug_images["reconstructed.png"] = png_bytes(rendered.second);
            write_debug_html(debug_html, analyzed.image, rendered.second, analyzed.silhouette, rendered.first, result);
        }
        return result;
    } catch (const std::exception& error) {
        vectorfit_error = error.what();
        if (std::getenv("GR_PROFILE")) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_t0).count();
            std::fprintf(stderr, "[profile] %-32s %9.1f ms\n", "recreate_vector(failed)", ms);
            std::fprintf(stderr, "[profile] vectorfit error: %s\n", error.what());
        }
    }
    return reconstruct_legacy(input_svg, debug_html, analyzed, vectorfit_error, want_metrics);
}

ReconstructionResult ReconstructionEngine::reconstruct_legacy(const std::string& input_svg,
                                                              const std::string& debug_html,
                                                              const AnalyzedSVG& analyzed,
                                                              const std::string& vectorfit_error,
                                                              bool want_metrics) {
    (void)input_svg;
    GreedyOptimizer optimizer(settings);
    std::vector<VectorSpec> seed_specs = vector_primitive_specs(analyzed.source, analyzed);
    std::vector<PrimitiveInstance> instances;
    DiagValue::Map color_statistics;
    std::vector<std::pair<std::string, MaskU8>> ordered_colors(analyzed.color_masks.begin(),
                                                               analyzed.color_masks.end());
    std::stable_sort(ordered_colors.begin(), ordered_colors.end(),
                     [](const std::pair<std::string, MaskU8>& a, const std::pair<std::string, MaskU8>& b) {
                         return a.second.count_nonzero() > b.second.count_nonzero();
                     });
    int z_index = 0;
    auto lprof_t0 = std::chrono::steady_clock::now();
    auto lprof = [&](const char* name) {
        if (std::getenv("GR_PROFILE")) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lprof_t0).count();
            std::fprintf(stderr, "[profile] %-32s %9.1f ms\n", name, ms);
        }
        lprof_t0 = std::chrono::steady_clock::now();
    };
    for (auto& item : ordered_colors) {
        auto region = optimizer.reconstruct_region(item.second, item.first, z_index, seed_specs);
        for (auto& instance : region.first) instances.push_back(instance);
        color_statistics[item.first] = region_stats_map(region.second);
        ++z_index;
    }
    lprof("legacy-regions-total");

    ReconstructionResult result;
    result.svg = export_svg(instances, analyzed.viewbox, analyzed.coordinate_scale);
    lprof("export_svg");
    std::pair<MaskU8, Array2D<std::array<uint8_t, 4>>> rendered;
    bool need_render = want_metrics || !debug_html.empty();
    if (need_render) {
        rendered = render_svg_mask(result.svg, analyzed.raster_width, analyzed.raster_height);
        lprof("render_svg_mask");
        if (want_metrics) {
            result.metrics = compute_metrics(analyzed.silhouette, rendered.first);
            lprof("compute_metrics");
        }
    }
    result.instances = instances;

    std::map<std::string, int> primitive_counts;
    for (auto& instance : instances) primitive_counts[instance.primitive] += 1;
    DiagValue::Map statistics;
    statistics["primitive_count"] = (int64_t)instances.size();
    DiagValue::Map counts_value;
    for (auto& kv : primitive_counts) counts_value[kv.first] = (int64_t)kv.second;
    statistics["primitive_counts"] = counts_value;
    statistics["quality_preset"] = settings.preset;
    statistics["resolution"] = raster_size_list(analyzed);
    statistics["target_coverage"] = settings.target_coverage;
    statistics["protrusion_tolerance"] = settings.protrusion_tolerance;
    statistics["input_vector_analysis"] = vector_summary(analyzed);
    statistics["vector_seed_candidates"] = (int64_t)seed_specs.size();
    statistics["colors"] = color_statistics;
    statistics["pipeline"] = "legacy-raster";
    statistics["vectorfit_error"] = vectorfit_error;
    result.statistics = statistics;
    if (!debug_html.empty()) {
        result.debug_images["reconstructed.png"] = png_bytes(rendered.second);
        write_debug_html(debug_html, analyzed.image, rendered.second, analyzed.silhouette, rendered.first, result);
    }
    return result;
}

}  // namespace gr
