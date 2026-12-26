#pragma once

// Port of vectorfit/mask_resolve.py - rewrite inverted-canvas masks as fills.

#include "svg/xml.hpp"

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

ElementPtr resolve_inverted_masks(const ElementPtr& root);

}  // namespace gr::vf
