#pragma once

// Port of vectorfit/render_fit.py - offline SVG rendering and budgeted tiles.

#include "core/piece.hpp"
#include "svg/xml.hpp"

#include <functional>
#include <optional>

namespace gr::vf {

using xml::Element;
using xml::ElementPtr;

// Premultiplied-float RGBA pixel buffer, row-major (h, w, 4) like numpy.
struct Pixels {
    int w = 0, h = 0;
    std::vector<double> data;  // h*w*4

    Pixels() = default;
    Pixels(int w, int h) : w(w), h(h), data((size_t)w * h * 4, 0.0) {}

    double* at(int x, int y) { return &data[((size_t)y * w + x) * 4]; }
    const double* at(int x, int y) const { return &data[((size_t)y * w + x) * 4]; }
};

// 8-bit RGBA image for export paths
struct Image8 {
    int w = 0, h = 0;
    std::vector<uint8_t> data;  // h*w*4 non-premultiplied
    Image8() = default;
    Image8(int w, int h) : w(w), h(h), data((size_t)w * h * 4, 0) {}
    uint8_t* at(int x, int y) { return &data[((size_t)y * w + x) * 4]; }
    const uint8_t* at(int x, int y) const { return &data[((size_t)y * w + x) * 4]; }

    Image8 resize_box(int nw, int nh) const;
    Image8 resize_lanczos(int nw, int nh) const;
    void alpha_composite(const Image8& over);
    bool save_png(const std::string& path) const;
    static std::optional<Image8> load_png(const std::string& path);
};

// Renderer: rasterize an SVG document at the canvas sizing rules of render_fit.
// scale magnifies; result is non-premultiplied RGBA8 converted by the caller.
// Implemented in rasterize.cpp using lunasvg.
using RenderFn = std::function<Pixels(const ElementPtr& root, double scale)>;

// make the default lunasvg-backed renderer for the given target size
RenderFn make_renderer(int size);

std::optional<double> aspect_ratio(const Element& root);

double similarity(const Pixels& a, const Pixels& b);

ElementPtr outlined(const Element& root, int width, int height);

void export_pngs(const RenderFn& draw, const Element& root, const std::string& destination, int resolution = 0);

struct TileOut {
    std::map<std::string, std::string> attrs;
    Piece piece;
};

// tiles: split highest-error regions, refitting primitive and color
std::vector<TileOut> tiles(const Pixels& pixels, int budget, double error_scale = 0.5);

}  // namespace gr::vf
