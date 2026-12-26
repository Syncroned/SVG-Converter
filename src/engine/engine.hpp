#pragma once

// Port of engine.py - public reconstruction engine.

#include <string>

#include "core/model.hpp"
#include "svg_analysis.hpp"

namespace gr {

class ReconstructionEngine {
public:
    explicit ReconstructionEngine(const QualitySettings& settings) : settings(settings) {}
    static ReconstructionEngine high() { return ReconstructionEngine(QualitySettings::from_preset("high")); }

    // input_svg: file path or inline svg text; debug_html empty disables debug output
    // want_metrics=false skips the output-rasterization/metrics/png pass (legacy path); use when the
    // caller only consumes svg+instances. Metrics in the vectorfit path are free and always populated.
    ReconstructionResult reconstruct(const std::string& input_svg, const std::string& debug_html = "",
                                     bool want_metrics = true);

private:
    QualitySettings settings;
    ReconstructionResult reconstruct_legacy(const std::string& input_svg, const std::string& debug_html,
                                            const AnalyzedSVG& analyzed, const std::string& vectorfit_error,
                                            bool want_metrics);
};

}  // namespace gr
