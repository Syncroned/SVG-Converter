// lunasvg-backed SVG rasterizer implementing render_fit's RenderFn,
// plus Image8 resize/composite/png operations.

#include "vectorfit/fit/render_fit.hpp"

#include <cmath>
#include <stdexcept>

#include "raster/cairosvg.hpp"
#include "lunasvg.h"
#include "lodepng.h"

namespace gr::vf {

namespace {

// lrint returns long; wrap for use in double std::min/std::max expressions
inline double lrintd(double v) { return (double)std::lrint(v); }

}  // namespace

RenderFn make_renderer(int size) {
    return [size](const ElementPtr& root, double scale) -> Pixels {
        std::string text = xml::tostring(*root);
        double ratio = aspect_ratio(*root).value_or(0);
        int width = (int)(scale * std::max(1.0, std::round(size * std::min(1.0, ratio ? ratio : 1.0))));
        int height = (int)(scale * std::max(1.0, std::round(size * std::min(1.0, ratio ? 1 / ratio : 1.0))));

        if (cairosvg::available()) {
            // python path: cairosvg straight-alpha RGBA, then float64
            // premultiply rgb *= alpha/255 exactly.
            std::vector<uint8_t> rgba = cairosvg::svg2png_rgba(text, width, height);
            if (!rgba.empty()) {
                Pixels out(width, height);
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < width; ++x) {
                        const uint8_t* px = rgba.data() + ((size_t)y * width + x) * 4;
                        double* dst = out.at(x, y);
                        double a = px[3];
                        dst[0] = px[0] * (a / 255);
                        dst[1] = px[1] * (a / 255);
                        dst[2] = px[2] * (a / 255);
                        dst[3] = a;
                    }
                return out;
            }
        }

        auto doc = lunasvg::Document::loadFromData(text);
        if (!doc) throw std::runtime_error("lunasvg failed to parse document");
        lunasvg::Bitmap bitmap = doc->renderToBitmap(width, height);
        if (!bitmap.data()) throw std::runtime_error("lunasvg failed to render");
        Pixels out(width, height);
        // ARGB32_Premultiplied in memory order B,G,R,A -> non-premult RGBA -> premult float
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const uint8_t* px = bitmap.data() + (size_t)y * bitmap.stride() + (size_t)x * 4;
                double b = px[0], g = px[1], r = px[2], a = px[3];
                double* dst = out.at(x, y);
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
                dst[3] = a;
            }
        return out;
    };
}

Image8 Image8::resize_box(int nw, int nh) const {
    // PIL Image.resize BOX: area-average downscale / nearest-ish upscale
    Image8 out(nw, nh);
    for (int oy = 0; oy < nh; ++oy) {
        double y0 = (double)oy * h / nh;
        double y1 = (double)(oy + 1) * h / nh;
        for (int ox = 0; ox < nw; ++ox) {
            double x0 = (double)ox * w / nw;
            double x1 = (double)(ox + 1) * w / nw;
            double acc[4] = {0, 0, 0, 0};
            double total = 0;
            int iy0 = (int)std::floor(y0), iy1 = (int)std::ceil(y1);
            int ix0 = (int)std::floor(x0), ix1 = (int)std::ceil(x1);
            for (int iy = iy0; iy < iy1 && iy < h; ++iy) {
                if (iy < 0) continue;
                double fy = std::min(y1, (double)iy + 1) - std::max(y0, (double)iy);
                if (fy <= 0) continue;
                for (int ix = ix0; ix < ix1 && ix < w; ++ix) {
                    if (ix < 0) continue;
                    double fx = std::min(x1, (double)ix + 1) - std::max(x0, (double)ix);
                    if (fx <= 0) continue;
                    double weight = fx * fy;
                    const uint8_t* px = at(ix, iy);
                    for (int c = 0; c < 4; ++c) acc[c] += px[c] * weight;
                    total += weight;
                }
            }
            uint8_t* dst = out.at(ox, oy);
            for (int c = 0; c < 4; ++c)
                dst[c] = total ? (uint8_t)std::min(255.0, std::max(0.0, lrintd(acc[c] / total))) : 0;
        }
    }
    return out;
}

namespace {

double lanczos3(double x) {
    if (x == 0) return 1;
    if (std::abs(x) >= 3) return 0;
    double pix = 3.14159265358979323846 * x;
    return std::sin(pix) * std::sin(pix / 3) / (pix * pix / 3);
}

Image8 resample_lanczos(const Image8& src, int nw, int nh) {
    // separable two-pass, PIL-style center-aligned support scaling
    Image8 tmp(nw, src.h);
    double sx_scale = (double)src.w / nw;
    double sy_scale = (double)src.h / nh;
    double x_support = 3 * std::max(1.0, sx_scale);
    double y_support = 3 * std::max(1.0, sy_scale);
    for (int oy = 0; oy < src.h; ++oy)
        for (int ox = 0; ox < nw; ++ox) {
            double center = (ox + 0.5) * sx_scale;
            double acc[4] = {0, 0, 0, 0}, total = 0;
            int i0 = (int)std::ceil(center - x_support);
            int i1 = (int)std::floor(center + x_support);
            for (int ix = i0; ix <= i1; ++ix) {
                if (ix < 0 || ix >= src.w) continue;
                double weight = lanczos3((ix + 0.5 - center) / std::max(1.0, sx_scale));
                if (!weight) continue;
                const uint8_t* px = src.at(ix, oy);
                for (int c = 0; c < 4; ++c) acc[c] += px[c] * weight;
                total += weight;
            }
            uint8_t* dst = tmp.at(ox, oy);
            for (int c = 0; c < 4; ++c)
                dst[c] = total ? (uint8_t)std::min(255.0, std::max(0.0, lrintd(acc[c] / total))) : 0;
        }
    Image8 out(nw, nh);
    for (int oy = 0; oy < nh; ++oy) {
        double center = (oy + 0.5) * sy_scale;
        for (int ox = 0; ox < nw; ++ox) {
            double acc[4] = {0, 0, 0, 0}, total = 0;
            int i0 = (int)std::ceil(center - y_support);
            int i1 = (int)std::floor(center + y_support);
            for (int iy = i0; iy <= i1; ++iy) {
                if (iy < 0 || iy >= src.h) continue;
                double weight = lanczos3((iy + 0.5 - center) / std::max(1.0, sy_scale));
                if (!weight) continue;
                const uint8_t* px = tmp.at(ox, iy);
                for (int c = 0; c < 4; ++c) acc[c] += px[c] * weight;
                total += weight;
            }
            uint8_t* dst = out.at(ox, oy);
            for (int c = 0; c < 4; ++c)
                dst[c] = total ? (uint8_t)std::min(255.0, std::max(0.0, lrintd(acc[c] / total))) : 0;
        }
    }
    return out;
}

}  // namespace

Image8 Image8::resize_lanczos(int nw, int nh) const {
    return resample_lanczos(*this, nw, nh);
}

void Image8::alpha_composite(const Image8& over) {
    int cw = std::min(w, over.w), ch = std::min(h, over.h);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            uint8_t* dst = at(x, y);
            const uint8_t* src = over.at(x, y);
            double sa = src[3] / 255.0;
            double da = dst[3] / 255.0;
            double outa = sa + da * (1 - sa);
            if (outa <= 0) {
                for (int c = 0; c < 4; ++c) dst[c] = 0;
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                double sc = src[c] / 255.0, dc = dst[c] / 255.0;
                double oc = (sc * sa + dc * da * (1 - sa)) / outa;
                dst[c] = (uint8_t)std::min(255.0, std::max(0.0, lrintd(oc * 255.0)));
            }
            dst[3] = (uint8_t)std::min(255.0, std::max(0.0, lrintd(outa * 255.0)));
        }
}

bool Image8::save_png(const std::string& path) const {
    unsigned err = lodepng::encode(path, data, (unsigned)w, (unsigned)h);
    return err == 0;
}

std::optional<Image8> Image8::load_png(const std::string& path) {
    Image8 out;
    unsigned w = 0, h = 0;
    unsigned err = lodepng::decode(out.data, w, h, path);
    if (err) return std::nullopt;
    out.w = (int)w;
    out.h = (int)h;
    return out;
}

void export_pngs(const RenderFn& draw, const Element& root, const std::string& destination, int resolution) {
    // strip suffix, mirror Path(destination).with_suffix(".png")
    std::string base = destination;
    auto dot = base.find_last_of('.');
    auto slash = base.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) base = base.substr(0, dot);
    auto layers = root.deepcopy();
    layers->set("shape-rendering", "crispEdges");
    int scale = 4;
    // resolution handling mirrors python (uses the unscaled width)
    if (resolution) {
        ElementPtr probe = layers->deepcopy();
        Pixels probe_px = draw(probe, 1.0);
        scale = std::max(4, -(-4 * resolution / std::max(1, probe_px.w)));
    }
    ElementPtr root_ptr = layers;
    Pixels high_px = draw(root_ptr, (double)scale);
    // convert premult float -> straight RGBA8 for the clean image
    auto to_image8 = [](const Pixels& px) {
        Image8 img(px.w, px.h);
        for (int y = 0; y < px.h; ++y)
            for (int x = 0; x < px.w; ++x) {
                const double* p = px.at(x, y);
                uint8_t* d = img.at(x, y);
                double a = p[3];
                d[3] = (uint8_t)std::min(255.0, std::max(0.0, lrintd(a)));
                for (int c = 0; c < 3; ++c) {
                    // p[c] is premultiplied in 0..255 units; recover straight color
                    double straight = a > 0 ? p[c] * 255.0 / a : 0;
                    d[c] = (uint8_t)std::min(255.0, std::max(0.0, lrintd(straight)));
                }
            }
        return img;
    };
    Image8 high = to_image8(high_px);
    int width = high.w / 4, height = high.h / 4;
    Image8 clean = high.resize_box(width, height);
    clean.save_png(base + ".png");
    auto outline_root = outlined(*layers, width, height);
    Pixels edges_px = draw(outline_root, scale / 4.0);
    Image8 edges = to_image8(edges_px);
    if (edges.w != width || edges.h != height) edges = edges.resize_lanczos(width, height);
    clean.alpha_composite(edges);
    clean.save_png(base + ".outlined.png");
}

}  // namespace gr::vf
