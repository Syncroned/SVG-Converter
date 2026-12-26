#pragma once

// Port of vectorfit/gradient_fit.py - direct layered reconstruction of
// primitive-compatible gradient fills.

#include <complex>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "core/geom.hpp"
#include "core/mat3.hpp"
#include "core/piece.hpp"
#include "svg/xml.hpp"
#include "vectorfit/scene/gradient_paint.hpp"
#include "vectorfit/scene/gradient_scene.hpp"

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

struct LayeredPiece {
    std::string name;
    Cplx origin;
    Cplx x;
    Cplx y;
    RGBA rgba{0, 0, 0, 0};
    std::string layer;
};

std::string css_rgba(const RGBA& rgba);

// Build the layered output document. Returns svg root and per-primitive counts.
std::pair<ElementPtr, std::map<std::string, int>> layered_svg(
    const std::vector<std::pair<std::string, std::string>>& frame, const std::vector<LayeredPiece>& pieces);

// exact primitive layering for primitive-compatible gradient shapes;
// nullopt when the scene is not directly representable
std::optional<std::vector<LayeredPiece>> direct_gradient_pieces(const std::vector<PaintedShape>& shapes);

// layered fallback for arbitrary gradient-filled vector shapes
std::vector<LayeredPiece> generalized_gradient_pieces(
    const std::vector<PaintedShape>& shapes, const std::vector<std::pair<std::string, std::string>>& frame);

// top-level: exact layering or generalized fallback; nullopt when nothing applies
std::optional<std::pair<ElementPtr, std::map<std::string, int>>> direct_gradient_reconstruct(
    const xml::ElementPtr& root, const std::vector<PaintedShape>& shapes);

}  // namespace gr::vf
