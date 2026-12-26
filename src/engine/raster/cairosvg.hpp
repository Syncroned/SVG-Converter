#pragma once

// Faithful C++ port of cairosvg's SVG->PNG rendering pipeline, using cairo
// itself as the rasterization backend (dynamically loaded, see cairo_bind.hpp).
//
// Only pixel-affecting semantics matter: the port reproduces cairosvg's
// traversal, attribute cascade, length resolution, transform composition,
// path parsing (including the exact arc conversion), shape builders, paint
// servers, clipping, opacity groups and viewBox negotiation, in the same
// floating-point operation order, so that the final ARGB32 surface contents
// are bit-identical to cairosvg.svg2png(...). The PNG encode/decode roundtrip
// that cairosvg+PIL perform is lossless except for cairo's unpremultiply
// step, which is replicated exactly (integer arithmetic from cairo-png.c).
//
// Out of scope (rare in target documents): text, images, markers, patterns,
// masks, filters, external CSS stylesheets. The "style" attribute and plain
// attributes with full inheritance cascade ARE implemented.

#include <cstdint>
#include <string>
#include <vector>

namespace gr::cairosvg {

// Returns true when libcairo could be loaded.
bool available();

// Render SVG bytes to a straight-alpha RGBA byte buffer, replicating:
//   png = cairosvg.svg2png(bytestring=data, output_width=w, output_height=h)
//   image = np.array(PIL.Image.open(BytesIO(png)).convert("RGBA"))
// layout: row-major, 4 bytes per pixel R,G,B,A. Empty on failure.
std::vector<uint8_t> svg2png_rgba(const std::string& data, int width, int height);

}  // namespace gr::cairosvg
