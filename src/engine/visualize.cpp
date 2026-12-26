// Port of visualize.py - debug visualization helpers.

#include "visualize.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>

#include "lodepng.h"
#include "raster.hpp"

namespace gr {

namespace {

std::string html_escape(const std::string& value) {
    std::string out;
    for (char c : value) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out += c;
        }
    }
    return out;
}

std::string base64_encode(const std::vector<uint8_t>& data) {
    static const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < data.size(); i += 3) {
        uint32_t v = (uint32_t)data[i] << 16;
        if (i + 1 < data.size()) v |= (uint32_t)data[i + 1] << 8;
        if (i + 2 < data.size()) v |= (uint32_t)data[i + 2];
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += (i + 1 < data.size()) ? alphabet[(v >> 6) & 63] : '=';
        out += (i + 2 < data.size()) ? alphabet[v & 63] : '=';
    }
    return out;
}

// repr-like rendering of a DiagValue for the debug page
std::string diag_repr(const DiagValue& v) {
    if (std::holds_alternative<std::monostate>(v.value)) return "None";
    if (std::holds_alternative<bool>(v.value)) return std::get<bool>(v.value) ? "True" : "False";
    if (std::holds_alternative<int64_t>(v.value)) return std::to_string(std::get<int64_t>(v.value));
    if (std::holds_alternative<double>(v.value)) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.12g", std::get<double>(v.value));
        return buf;
    }
    if (std::holds_alternative<std::string>(v.value)) return "'" + std::get<std::string>(v.value) + "'";
    if (std::holds_alternative<DiagValue::List>(v.value)) {
        std::string out = "[";
        bool first = true;
        for (auto& item : std::get<DiagValue::List>(v.value)) {
            if (!first) out += ", ";
            out += diag_repr(item);
            first = false;
        }
        return out + "]";
    }
    std::string out = "{";
    bool first = true;
    for (auto& kv : std::get<DiagValue::Map>(v.value)) {
        if (!first) out += ", ";
        out += "'" + kv.first + "': " + diag_repr(kv.second);
        first = false;
    }
    return out + "}";
}

}  // namespace

std::vector<uint8_t> png_bytes(const Array2D<std::array<uint8_t, 4>>& image) {
    std::vector<uint8_t> raw((size_t)image.rows * image.cols * 4);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x) {
            auto px = image(y, x);
            uint8_t* dst = &raw[((size_t)y * image.cols + x) * 4];
            dst[0] = px[0];
            dst[1] = px[1];
            dst[2] = px[2];
            dst[3] = px[3];
        }
    std::vector<uint8_t> png;
    lodepng::encode(png, raw, image.cols, image.rows, LCT_RGBA, 8);
    return png;
}

std::vector<uint8_t> png_bytes_rgb(const Array2D<std::array<uint8_t, 3>>& image) {
    std::vector<uint8_t> raw((size_t)image.rows * image.cols * 3);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x) {
            auto px = image(y, x);
            uint8_t* dst = &raw[((size_t)y * image.cols + x) * 3];
            dst[0] = px[0];
            dst[1] = px[1];
            dst[2] = px[2];
        }
    std::vector<uint8_t> png;
    lodepng::encode(png, raw, image.cols, image.rows, LCT_RGB, 8);
    return png;
}

std::string data_url(const std::vector<uint8_t>& data) {
    return "data:image/png;base64," + base64_encode(data);
}

Array2D<std::array<uint8_t, 3>> comparison_image(const MaskU8& target, const MaskU8& reconstructed) {
    Array2D<std::array<uint8_t, 3>> image(target.rows, target.cols);
    for (int y = 0; y < target.rows; ++y)
        for (int x = 0; x < target.cols; ++x) {
            bool t = target(y, x) != 0;
            bool r = reconstructed(y, x) != 0;
            if (t && r)
                image(y, x) = {30, 30, 30};
            else if (t && !r)
                image(y, x) = {0, 120, 255};
            else if (r && !t)
                image(y, x) = {255, 0, 0};
            else
                image(y, x) = {255, 255, 255};
        }
    return image;
}

Array2D<std::array<uint8_t, 3>> placement_image(const std::vector<PrimitiveInstance>& instances, int height,
                                                int width) {
    static const uint8_t palette[12][3] = {
        {230, 25, 75},  {60, 180, 75},  {255, 225, 25}, {0, 130, 200},   {245, 130, 48},  {145, 30, 180},
        {70, 240, 240}, {240, 50, 230}, {210, 245, 60}, {250, 190, 190}, {0, 128, 128},   {230, 190, 255},
    };
    Array2D<std::array<uint8_t, 3>> image(height, width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) image(y, x) = {255, 255, 255};
    for (size_t index = 0; index < instances.size(); ++index) {
        MaskU8 mask = rasterize_primitive(instances[index].primitive, instances[index].matrix, height, width);
        const uint8_t* color = palette[index % 12];
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                if (mask(y, x)) {
                    auto cur = image(y, x);
                    image(y, x) = {(uint8_t)(((int)cur[0] + color[0]) / 2), (uint8_t)(((int)cur[1] + color[1]) / 2),
                                   (uint8_t)(((int)cur[2] + color[2]) / 2)};
                }
    }
    return image;
}

void write_debug_html(const std::string& path, const Array2D<std::array<uint8_t, 4>>& original_rgba,
                      const Array2D<std::array<uint8_t, 4>>& reconstructed_rgba, const MaskU8& target,
                      const MaskU8& reconstructed, const ReconstructionResult& result) {
    auto placements = placement_image(result.instances, target.rows, target.cols);
    auto comparison = comparison_image(target, reconstructed);
    struct Section {
        std::string title;
        std::string url;
    };
    std::vector<Section> sections = {
        {"Original raster", data_url(png_bytes(original_rgba))},
        {"Reconstructed raster", data_url(png_bytes(reconstructed_rgba))},
        {"Primitive placements", data_url(png_bytes_rgb(placements))},
        {"Validation overlay: gray correct, blue missing, red protrusion", data_url(png_bytes_rgb(comparison))},
    };
    std::string images;
    for (auto& section : sections) {
        images += "<section><h2>" + html_escape(section.title) +
                  "</h2><img style=\"image-rendering:pixelated;max-width:100%;border:1px solid #999\" src=\"" +
                  section.url + "\"></section>";
    }
    std::map<std::string, int> counts;
    for (auto& instance : result.instances) counts[instance.primitive] += 1;
    std::string primitive_rows;
    int i = 0;
    for (auto& instance : result.instances) {
        ++i;
        char pos[64];
        std::snprintf(pos, sizeof(pos), "%.2f,%.2f", instance.matrix(0, 2), instance.matrix(1, 2));
        primitive_rows += "<tr><td>" + std::to_string(i) + "</td><td>" + html_escape(instance.primitive) + "</td><td>" +
                          html_escape(instance.color) + "</td><td>" + html_escape(instance.source) + "</td><td>" + pos +
                          "</td></tr>";
    }
    std::string stats;
    for (auto& kv : result.statistics)
        stats += "<tr><th>" + html_escape(kv.first) + "</th><td>" + html_escape(diag_repr(kv.second)) + "</td></tr>";
    std::string counts_repr = "{";
    bool first = true;
    for (auto& kv : counts) {
        if (!first) counts_repr += ", ";
        counts_repr += "'" + kv.first + "': " + std::to_string(kv.second);
        first = false;
    }
    counts_repr += "}";
    std::string document =
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>SVG reconstruction debug</title></head>\n"
        "<body style=\"font-family:sans-serif\">\n<h1>SVG reconstruction debug</h1>\n<h2>Metrics</h2><pre>" +
        html_escape("ValidationMetrics") + "</pre>\n<h2>Statistics</h2><table border=\"1\" cellspacing=\"0\" "
        "cellpadding=\"4\">" +
        stats + "</table>\n<h2>Primitive counts</h2><pre>" + html_escape(counts_repr) + "</pre>\n" + images +
        "\n<h2>Placements</h2>\n<table border=\"1\" cellspacing=\"0\" "
        "cellpadding=\"4\"><tr><th>#</th><th>primitive</th><th>color</th><th>source</th><th>translation</th></tr>" +
        primitive_rows + "</table>\n</body></html>";
    std::ofstream out(path);
    out << document;
}

}  // namespace gr
