#pragma once

// Port of vectorfit/gradient_paint.py - gradient paint-server parsing and
// analytic color evaluation in SVG vector coordinates.

#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "core/mat3.hpp"
#include "svg/xml.hpp"

namespace gr::vf {

using RGBA = std::tuple<double, double, double, double>;

// svgelements Color equivalent: parse a CSS color value.
// Returns (r, g, b, a) in 0..1; alpha scaled by opacity.
RGBA color_tuple(const std::string& value, double opacity = 1.0);
// "#rrggbb" serialization (svgelements color.hex behavior)
std::string css_color(const std::string& value);

struct Stop {
    double offset = 0.0;
    RGBA rgba{0, 0, 0, 0};
};

struct Gradient {
    std::string kind;  // "linear" or "radial"
    std::map<std::string, double> values;
    std::string units = "objectBoundingBox";
    Mat3 transform = Mat3::identity();
    std::vector<Stop> stops;
    std::string spread = "pad";

    double parameter(std::pair<double, double> point, const std::array<double, 4>& shape_bbox) const;
    RGBA rgba(std::pair<double, double> point, const std::array<double, 4>& shape_bbox) const;
};

using GradientMap = std::map<std::string, Gradient>;

// Resolve the gradient subset: inheritance, stops, units, transforms, spread.
GradientMap parse_gradients(const xml::ElementPtr& root);

struct PaintRef {
    std::string kind;  // "solid" or "gradient"
    // solid: css + rgba; gradient: gradient object
    std::string css;
    RGBA rgba{0, 0, 0, 0};
    Gradient gradient;
};

// Returns false when the paint value is none/empty/unresolvable.
bool paint_reference(const std::string& value, const GradientMap& gradients, PaintRef& out);

// Fixed opacity profiles of the five primitive templates (asset stops).
double template_profile(double t);

// Analytic opacity of a gradient primitive at local coordinates (u, v).
double primitive_alpha(const std::string& name, std::pair<double, double> uv);

}  // namespace gr::vf
