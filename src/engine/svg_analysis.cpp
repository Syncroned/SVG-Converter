// Port of svg_analysis.py - input SVG analysis.

#include "svg_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <regex>
#include <set>
#include <sstream>

#include "raster/cairosvg.hpp"
#include "exact/cvkmeans.hpp"
#include "exact/numpy_random.hpp"
#include "exact/xss_argsort.hpp"
#include "raster/rasterops.hpp"
#include "svg/xml.hpp"
#include "lunasvg.h"

namespace gr {

std::string read_svg(const std::string& path_or_bytes) {
    // bytes input is passed through unchanged; anything that looks like file
    // content (starts with '<' after whitespace) is also passed through
    std::string trimmed = path_or_bytes;
    trimmed.erase(0, trimmed.find_first_not_of(" \t\n\r"));
    if (!trimmed.empty() && trimmed[0] == '<') return path_or_bytes;
    std::ifstream in(path_or_bytes, std::ios::binary);
    if (!in) return path_or_bytes;  // treat as inline content
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

namespace {

std::optional<double> length_of(const xml::Element& root, const std::string& key) {
    auto value = root.get(key);
    if (!value) return std::nullopt;
    static const std::regex re(R"(\s*([0-9.+-eE]+))");
    std::smatch m;
    if (std::regex_search(*value, m, re)) {
        try {
            return std::stod(m[1].str());
        } catch (...) {
        }
    }
    return std::nullopt;
}

}  // namespace

std::array<double, 4> svg_viewbox(const std::string& data, std::pair<int, int> fallback_size) {
    auto root = xml::parse(data);
    auto viewbox = root->get("viewBox");
    if (viewbox) {
        static const std::regex numre(R"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)");
        std::vector<double> parts;
        for (std::sregex_iterator it(viewbox->begin(), viewbox->end(), numre), end; it != end; ++it)
            parts.push_back(std::stod(it->str()));
        if (parts.size() == 4 && parts[2] > 0 && parts[3] > 0)
            return {parts[0], parts[1], parts[2], parts[3]};
    }
    auto width = length_of(*root, "width");
    auto height = length_of(*root, "height");
    if (width && height) return {0.0, 0.0, *width, *height};
    return {0.0, 0.0, (double)fallback_size.first, (double)fallback_size.second};
}

Array2D<std::array<uint8_t, 4>> rasterize_svg(const std::string& data, int width, int height) {
    // Preferred backend: the cairosvg-faithful cairo port - pixel-identical to
    // the python pipeline. lunasvg remains as fallback when cairo is missing.
    if (cairosvg::available()) {
        std::vector<uint8_t> rgba = cairosvg::svg2png_rgba(data, width, height);
        if (!rgba.empty()) {
            if (const char* dump = std::getenv("GR_RASTERDUMP")) {
                FILE* f = fopen(dump, "wb");
                if (f) {
                    fwrite(&width, 4, 1, f);
                    fwrite(&height, 4, 1, f);
                    fwrite(rgba.data(), 1, rgba.size(), f);
                    fclose(f);
                }
            }
            Array2D<std::array<uint8_t, 4>> out(height, width);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const uint8_t* px = rgba.data() + ((size_t)y * width + x) * 4;
                    out(y, x) = {px[0], px[1], px[2], px[3]};
                }
            return out;
        }
    }
    auto doc = lunasvg::Document::loadFromData(data);
    if (!doc) throw std::runtime_error("lunasvg failed to parse document");
    lunasvg::Bitmap bitmap = doc->renderToBitmap(width, height);
    if (!bitmap.data()) throw std::runtime_error("lunasvg failed to render");
    Array2D<std::array<uint8_t, 4>> out(height, width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const uint8_t* px = bitmap.data() + (size_t)y * bitmap.stride() + (size_t)x * 4;
            // premultiplied B,G,R,A -> straight R,G,B,A
            double b = px[0], g = px[1], r = px[2], a = px[3];
            uint8_t sr = 0, sg = 0, sb = 0;
            if (a > 0) {
                sr = (uint8_t)std::min(255.0, std::round(r * 255.0 / a));
                sg = (uint8_t)std::min(255.0, std::round(g * 255.0 / a));
                sb = (uint8_t)std::min(255.0, std::round(b * 255.0 / a));
            }
            out(y, x) = {sr, sg, sb, (uint8_t)a};
        }
    return out;
}

namespace {

std::string hex_of(double r, double g, double b) {
    auto ch = [](double v) { return std::max(0, std::min(255, (int)std::llround(v))); };
    char buf[8];
    std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", ch(r), ch(g), ch(b));
    return buf;
}

void summarize(const xml::ElementPtr& root, AnalyzedSVG& out) {
    static const std::set<std::string> shape_tags = {"path", "rect", "circle", "ellipse", "line", "polyline",
                                                     "polygon"};
    for (auto* el : root->iter()) {
        std::string tag = el->tag;
        auto pos = tag.rfind('}');
        if (pos != std::string::npos) tag = tag.substr(pos + 1);
        if (shape_tags.count(tag)) out.shape_counts[tag] += 1;
        if (el->has("transform")) ++out.transformed_elements;
        if (el->has("stroke") || el->has("stroke-width")) ++out.stroked_elements;
        if (el->has("fill-rule") || el->has("clip-rule")) ++out.fill_rule_elements;
    }
}

// silhouette + per-color layers, mirroring extract_color_layers
void extract_color_layers(const Array2D<std::array<uint8_t, 4>>& image, const QualitySettings& settings,
                          MaskU8& silhouette, std::map<std::string, MaskU8>& color_masks,
                          std::map<std::string, double>& opacities) {
    int h = image.rows, w = image.cols;
    silhouette = MaskU8(h, w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) silhouette(y, x) = image(y, x)[3] / 255.0 >= 0.5 ? 1 : 0;

    // collect interior pixels (alpha > 0.9 within silhouette), fall back to all
    std::vector<std::array<double, 3>> pixels;
    std::vector<std::pair<int, int>> coords;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double a = image(y, x)[3] / 255.0;
            if (silhouette(y, x) && a > 0.9) {
                pixels.push_back({(double)image(y, x)[0], (double)image(y, x)[1], (double)image(y, x)[2]});
                coords.push_back({y, x});
            }
        }
    if (pixels.empty()) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (silhouette(y, x)) {
                    pixels.push_back({(double)image(y, x)[0], (double)image(y, x)[1], (double)image(y, x)[2]});
                    coords.push_back({y, x});
                }
    }
    if (pixels.empty()) return;

    // exact color frequency - np.unique rows are lexicographically sorted
    std::map<std::array<uint8_t, 3>, int64_t> freq;
    for (auto& p : pixels) freq[{(uint8_t)p[0], (uint8_t)p[1], (uint8_t)p[2]}] += 1;
    std::vector<std::pair<std::array<uint8_t, 3>, int64_t>> exact(freq.begin(), freq.end());
    int64_t total = 0;
    for (auto& kv : exact) total += kv.second;
    // python: order = np.argsort(counts)[::-1] - x86-simd-sort tie ordering (int64)
    {
        std::vector<int64_t> counts(exact.size());
        for (size_t i = 0; i < exact.size(); ++i) counts[i] = exact[i].second;
        std::vector<int64_t> order;
        xss_argsort_i64(counts.data(), counts.size(), order);
        std::reverse(order.begin(), order.end());
        std::vector<std::pair<std::array<uint8_t, 3>, int64_t>> reordered(exact.size());
        for (size_t i = 0; i < order.size(); ++i) reordered[i] = exact[order[i]];
        exact = std::move(reordered);
    }

    if (std::getenv("GR_COLORPROBE")) {
        fprintf(stderr, "cpp exact colors: %zu top5=[", exact.size());
        for (size_t i = 0; i < exact.size() && i < 5; ++i)
            fprintf(stderr, "((%d,%d,%d),%.5f)%s", exact[i].first[0], exact[i].first[1], exact[i].first[2],
                    (double)exact[i].second / std::max<int64_t>(1, total), i == 4 || i + 1 == exact.size() ? "" : ",");
        fprintf(stderr, "]\n");
    }
    std::vector<std::array<double, 3>> palette;
    std::vector<std::array<double, 3>> significant;
    for (auto& kv : exact)
        if ((double)kv.second / std::max<int64_t>(1, total) >= 0.02)
            significant.push_back({(double)kv.first[0], (double)kv.first[1], (double)kv.first[2]});
    if (!significant.empty() && (int)significant.size() <= settings.max_colors) {
        palette = significant;
    } else if ((int)exact.size() <= settings.max_colors) {
        for (auto& kv : exact) palette.push_back({(double)kv.first[0], (double)kv.first[1], (double)kv.first[2]});
    } else {
        int k = std::min(settings.max_colors, std::max(2, (int)std::sqrt((double)exact.size())));
        int sample_count = std::min((int)pixels.size(), 12000);
        // numpy PCG64 choice replication (bit-exact)
        auto indices = nprng::choice_no_replace(settings.random_seed, (int64_t)pixels.size(), sample_count);
        std::vector<float> sample((size_t)sample_count * 3);
        for (int i = 0; i < sample_count; ++i) {
            auto& p = pixels[indices[i]];
            sample[(size_t)i * 3 + 0] = (float)p[0];
            sample[(size_t)i * 3 + 1] = (float)p[1];
            sample[(size_t)i * 3 + 2] = (float)p[2];
        }
        // cv2.kmeans replication (bit-exact): float32 data, PP centers, 5 attempts
        std::vector<float> centers;
        cvkm::kmeans(sample, sample_count, 3, k, 80, 0.5, 5, true, centers);
        for (int i = 0; i < k; ++i)
            palette.push_back({(double)centers[(size_t)i * 3 + 0], (double)centers[(size_t)i * 3 + 1],
                               (double)centers[(size_t)i * 3 + 2]});
    }

    // assign every silhouette pixel to nearest palette color
    std::map<int, std::vector<std::pair<int, int>>> assignments;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (!silhouette(y, x)) continue;
            double best = 1e300;
            int best_index = 0;
            for (size_t i = 0; i < palette.size(); ++i) {
                double d = 0;
                for (int ch = 0; ch < 3; ++ch) {
                    double diff = image(y, x)[ch] - palette[i][ch];
                    d += diff * diff;
                }
                if (d < best) {
                    best = d;
                    best_index = (int)i;
                }
            }
            assignments[best_index].push_back({y, x});
        }
    for (size_t index = 0; index < palette.size(); ++index) {
        auto it = assignments.find((int)index);
        if (it == assignments.end()) continue;
        MaskU8 mask(h, w);
        double alpha_sum = 0;
        for (auto& yx : it->second) {
            mask(yx.first, yx.second) = 1;
            alpha_sum += image(yx.first, yx.second)[3] / 255.0;
        }
        std::string key = hex_of(palette[index][0], palette[index][1], palette[index][2]);
        color_masks[key] = mask;
        opacities[key] = alpha_sum / it->second.size();
    }
}

}  // namespace

AnalyzedSVG analyze_svg(const std::string& path_or_bytes, const QualitySettings& settings) {
    std::string data = read_svg(path_or_bytes);
    auto preliminary_box = svg_viewbox(data);
    double aspect = preliminary_box[3] / preliminary_box[2];
    int width = settings.resolution;
    int height = std::max(1, (int)std::round(settings.resolution * aspect));
    if (height > settings.resolution * 2) {
        height = settings.resolution;
        width = std::max(1, (int)std::round(settings.resolution / aspect));
    }
    AnalyzedSVG out;
    out.source = data;
    out.image = rasterize_svg(data, width, height);
    out.alpha = ImageD(height, width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) out.alpha(y, x) = out.image(y, x)[3] / 255.0;
    extract_color_layers(out.image, settings, out.silhouette, out.color_masks, out.color_opacities);
    out.viewbox = svg_viewbox(data, {width, height});
    double vx = out.viewbox[0], vy = out.viewbox[1], vw = out.viewbox[2], vh = out.viewbox[3];
    // preserveAspectRatio="xMidYMid meet": uniform scale, centered
    double meet = std::min(width / vw, height / vh);
    double tx = (width - vw * meet) / 2;
    double ty = (height - vh * meet) / 2;
    out.coordinate_scale = Mat3::identity();
    out.coordinate_scale(0, 0) = 1 / meet;
    out.coordinate_scale(0, 2) = vx - tx / meet;
    out.coordinate_scale(1, 1) = 1 / meet;
    out.coordinate_scale(1, 2) = vy - ty / meet;
    out.raster_width = width;
    out.raster_height = height;
    summarize(xml::parse(data), out);
    return out;
}

}  // namespace gr
