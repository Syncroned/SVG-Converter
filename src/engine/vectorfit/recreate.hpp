#pragma once

// Port of vectorfit/recreate.py - rebuild SVG artwork with unit shapes.

#include "core/piece.hpp"
#include "svg/svgpath.hpp"
#include "svg/xml.hpp"
#include "vectorfit/fit/render_fit.hpp"

#include <map>

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

struct RecreateResult {
    ElementPtr root;                 // output svg root
    std::map<std::string, int> counts;
    int total = 0;
};

// build: vector-mode (pixels empty) or rendered fitting (pixels given)
RecreateResult build(const ElementPtr& root, double tolerance, bool no_shear, int budget,
                     const Pixels* pixels = nullptr, double detail_factor = 0.32);

// recreate entry point mirroring python recreate()
RecreateResult recreate(const ElementPtr& root, double tolerance = 0.25, bool no_shear = false,
                        int budget = 4096, int size = 512, const std::string& mode = "auto",
                        const RenderFn& render = nullptr, bool curved_meshing = true);

// exposed for tests/other modules
std::vector<Piece> pieces(const Element& node, double tolerance, bool no_shear,
                          const std::string& rule = "nonzero", bool opaque = false, double detail_factor = 0.32);
std::vector<Piece> stroke_pieces(const Element& node, double tolerance);
std::vector<std::array<Cplx, 3>> triangulate(std::vector<Cplx> points);
std::vector<Piece> slopes(Cplx a, Cplx b, Cplx c, bool no_shear);
std::vector<Piece> fill_triangles(std::vector<std::array<Cplx, 3>> triangles, bool no_shear, bool opaque,
                                  const std::vector<std::vector<Cplx>>& borders);
std::vector<Cplx> flatten(const Segment& segment, double tolerance);
std::vector<Piece> polygon_pieces(std::vector<Cplx>& points, double tolerance, bool no_shear,
                                  const std::string& rule, bool opaque);
std::vector<Piece> path_pieces(Path& path, double tolerance, bool no_shear, const std::string& rule,
                               bool opaque, double detail_factor = 0.32);
std::vector<Piece> rounded_rect(Cplx origin, double w, double h, double rx, double ry);
std::vector<Piece> bands(const std::vector<std::vector<Cplx>>& contours, bool evenodd, bool no_shear);
ElementPtr primitive_definition(const std::string& name);

}  // namespace gr::vf
