#pragma once

// Port of vectorfit/accuracy_fit.py - raster-verified protrusion trimming.

#include "core/mat3.hpp"
#include "svg/xml.hpp"
#include "vectorfit/fit/render_fit.hpp"

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

struct Placement {
    ElementPtr parent;
    ElementPtr use;
    Mat3 parent_world;
    Mat3 world;
};
std::vector<Placement> use_placements(const ElementPtr& root);

Mat3 parse_matrix_text(const std::string& value);
std::string matrix_text(const Mat3& m);
Mat3 parse_transform(const std::string& value);

struct TrimStats {
    int shrunk = 0, removed = 0, clean = 0;
};

std::pair<ElementPtr, TrimStats> trim_protrusions(const Element& root, const Pixels& target, int erode = 0,
                                                  int max_steps = 100, int threshold = 128);
Pixels compositing_residual(const Pixels& target, const Pixels& reconstructed);
int add_residual_tiles(ElementPtr& root, const Pixels& residual, int budget, double error_scale = 0.5);

}  // namespace gr::vf
