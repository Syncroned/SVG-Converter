#pragma once

// Bit-exact replication of the svgelements 1.9.6 subset exercised by
// svg_normalize.normalized_svg: document parse with use-expansion, attribute
// cascade, transform matrix machinery, length resolution, shape reification
// and d() serialization.
//
// Everything here transcribes svgelements.py semantics - float operation
// order and string formatting included. Do not "improve" anything.

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../svg/xml.hpp"

namespace gr::svge {

// One Shape instance as yielded by document.select(isinstance Shape), in
// document order. `d` is the reified path string (shape.d(transformed=True));
// `values` is the cascaded attribute dict exactly as svgelements builds it.
struct ShapeRec {
    std::string d;
    std::map<std::string, std::string> values;
};

// Parse the serialized SVG document and return all shapes in select() order.
// Throws std::runtime_error where svgelements parse/shape construction would
// raise and the parse would abort (rare - mostly it tolerates).
std::vector<ShapeRec> parse_shapes(const std::string& xml_bytes);

// Length.str replication - svgelements' float formatting for lengths.
std::string length_str(double v);

}  // namespace gr::svge
