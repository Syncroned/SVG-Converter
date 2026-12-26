#pragma once

// Port of vectorfit_adapter.py - integration between the vectorfit
// reconstruction pipeline and the public engine.

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/model.hpp"
#include "svg/xml.hpp"
#include "svg_analysis.hpp"

namespace gr {

struct RecreateVectorResult {
    std::string svg;
    std::vector<PrimitiveInstance> instances;
    std::map<std::string, int> counts;
    Diagnostics diagnostics;
    std::optional<ValidationMetrics> validation;
};

// add editable metadata to uses and extract PrimitiveInstance records
std::vector<PrimitiveInstance> annotate_and_extract(const xml::ElementPtr& root, const Mat3& coordinate_scale);

// stable editable primitive-* ids preserving every use reference
void rename_primitive_ids(const xml::ElementPtr& root);

RecreateVectorResult recreate_vector(const std::string& input_svg, const AnalyzedSVG& analyzed,
                                     const QualitySettings& settings);

}  // namespace gr
