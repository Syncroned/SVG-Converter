#pragma once

// Bit-exact replication of georeconstruct/vectorfit/svg_normalize.py:
// use/inheritance-aware vector expansion, stroke-outline conversion,
// covered-hole filling and paint-identical dedupe.
//
// The heavy lifting is delegated to two replicated layers:
//   - svgelements_compat: the svgelements parse/cascade/reification engine
//   - geos binding:       shapely's planar operations (same dll, bit-exact)

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../svg/xml.hpp"

namespace gr::vf {

// Gradient stop of an encoded data-grad spec (offset, color, alpha).
struct GradientStop {
    double offset;
    std::array<int, 3> color;
    double alpha;
    bool operator<(const GradientStop& o) const {
        if (offset != o.offset) return offset < o.offset;
        for (int i = 0; i < 3; ++i)
            if (color[i] != o.color[i]) return color[i] < o.color[i];
        return alpha < o.alpha;
    }
};

// Whether the document needs use/inheritance-aware vector expansion.
bool needs_normalization(const gr::xml::ElementPtr& root);

// Expand uses, transforms and inherited paint into flat absolute paths.
// Throws std::runtime_error on unrepresentable features (clip/mask/dash/
// markers/paint servers), mirroring the python ValueError control flow.
gr::xml::ElementPtr normalized_svg(const gr::xml::ElementPtr& root, double curve_tolerance);

// Close interior holes that later opaque paint covers completely.
gr::xml::ElementPtr fill_covered_holes(gr::xml::ElementPtr& root, double tolerance);

// Drop repeated paint-identical paths, keeping the topmost occurrence.
gr::xml::ElementPtr dedupe_identical_paths(gr::xml::ElementPtr& root);

// Convert stroked path centerlines to filled planar stroke outlines.
// transform is the 3x3 numpy-style row-major matrix (or nullptr).
std::vector<std::string> stroke_fill_paths(const std::string& d, double width, double tolerance,
                                           const std::string& cap, const std::string& join,
                                           double mitre_limit, const double* transform3x3);

// Inline simple class-selector paint rules onto their elements.
gr::xml::ElementPtr inline_class_styles(gr::xml::ElementPtr& root);

// Replace url(#gradient) fills/strokes with the gradient's average color.
gr::xml::ElementPtr flatten_gradient_paints(gr::xml::ElementPtr& root);

// Bake simple alpha-mask clipping into plain intersected fill geometry.
gr::xml::ElementPtr resolve_simple_masks(gr::xml::ElementPtr& root, double tolerance);

// Composite uniform translucent washes into the opaque paint beneath them.
gr::xml::ElementPtr fold_uniform_translucents(gr::xml::ElementPtr& root, double tolerance);

// svg_transform.parse_transform replication: row-major 3x3 numpy-exact.
void parse_transform_matrix(const std::string& value, double out[9]);

// decode_gradient_spec - inverse of the data-grad encoding, shared with the
// output recoloring in recreate.
std::pair<std::vector<double>, std::vector<GradientStop>> decode_gradient_spec(
    const std::string& spec);

// Centroid of a leaf shape's flattened planar geometry at the given
// tolerance; nullopt when the shape is unsupported (python primitive_centroid
// backing machinery).
std::optional<std::pair<double, double>> leaf_shape_centroid(gr::xml::Element* node,
                                                             double tolerance);

}  // namespace gr::vf
