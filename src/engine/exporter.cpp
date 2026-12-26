// Port of exporter.py - legacy pipeline SVG serialization.

#include "exporter.hpp"

#include <algorithm>
#include <cstdio>

#include "primitives.hpp"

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

std::string f9(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

}  // namespace

std::string export_svg(const std::vector<PrimitiveInstance>& instances, const std::array<double, 4>& viewbox,
                       const Mat3& coordinate_scale) {
    double x = viewbox[0], y = viewbox[1], width = viewbox[2], height = viewbox[3];
    std::string defs;
    std::vector<std::string> names(PRIMITIVE_NAMES, PRIMITIVE_NAMES + 5);
    std::sort(names.begin(), names.end());
    for (const auto& name : names) {
        defs += "<g id=\"primitive-";
        defs += name;
        defs += "\">";
        defs += primitive_body(name);
        defs += "</g>";
    }
    std::vector<PrimitiveInstance> sorted = instances;
    std::stable_sort(sorted.begin(), sorted.end(), [](const PrimitiveInstance& a, const PrimitiveInstance& b) {
        if (a.z_index != b.z_index) return a.z_index < b.z_index;
        return a.color < b.color;
    });
    std::string body;
    int index = 0;
    for (const auto& instance : sorted) {
        ++index;
        Mat3 matrix = coordinate_scale * translation(0.5, 0.5) * instance.matrix;
        auto points = transform_points(primitive_polygon(instance.primitive), matrix);
        double mnx = 1e300, mny = 1e300, mxx = -1e300, mxy = -1e300;
        for (auto& p : points) {
            mnx = std::min(mnx, p.first);
            mny = std::min(mny, p.second);
            mxx = std::max(mxx, p.first);
            mxy = std::max(mxy, p.second);
        }
        std::string matrix_text = matrix_svg(matrix);
        std::string attrs;
        attrs += " id=\"primitive-instance-" + std::to_string(index) + "\"";
        attrs += " class=\"primitive-instance\"";
        attrs += " data-primitive=\"" + html_escape(instance.primitive) + "\"";
        attrs += " data-matrix=\"" + html_escape(matrix_text) + "\"";
        attrs += " data-x=\"" + f9(mnx) + "\"";
        attrs += " data-y=\"" + f9(mny) + "\"";
        attrs += " data-width=\"" + f9(mxx - mnx) + "\"";
        attrs += " data-height=\"" + f9(mxy - mny) + "\"";
        attrs += " data-color=\"" + html_escape(instance.color) + "\"";
        attrs += " data-source=\"" + html_escape(instance.source) + "\"";
        body += "<g" + attrs + " fill=\"" + html_escape(instance.color) + "\">";
        body += "<use href=\"#primitive-" + instance.primitive + "\" xlink:href=\"#primitive-" + instance.primitive +
                "\" transform=\"" + matrix_text + "\"/>";
        body += "</g>";
    }
    std::string out =
        "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" version=\"1.1\" viewBox=\"" +
        f9(x) + " " + f9(y) + " " + f9(width) + " " + f9(height) + "\">\n";
    out += "<defs>" + defs + "</defs>\n";
    out += "<g id=\"geometric-reconstruction\">" + body + "</g>\n";
    out += "</svg>\n";
    return out;
}

}  // namespace gr
