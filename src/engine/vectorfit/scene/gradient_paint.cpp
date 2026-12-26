// Port of vectorfit/gradient_paint.py - gradient paint-server parsing and
// analytic color evaluation.

#include "vectorfit/scene/gradient_paint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <regex>

#include "vectorfit/fit/accuracy_fit.hpp"
#include "exact/lapack_bind.hpp"

namespace gr::vf {

namespace {

// CSS named colors (svgelements Color table subset - full SVG 1.1 keyword list)
const std::map<std::string, uint32_t>& named_colors() {
    static const std::map<std::string, uint32_t> table = {
        {"aliceblue", 0xf0f8ff}, {"antiquewhite", 0xfaebd7}, {"aqua", 0x00ffff}, {"aquamarine", 0x7fffd4},
        {"azure", 0xf0ffff}, {"beige", 0xf5f5dc}, {"bisque", 0xffe4c4}, {"black", 0x000000},
        {"blanchedalmond", 0xffebcd}, {"blue", 0x0000ff}, {"blueviolet", 0x8a2be2}, {"brown", 0xa52a2a},
        {"burlywood", 0xdeb887}, {"cadetblue", 0x5f9ea0}, {"chartreuse", 0x7fff00}, {"chocolate", 0xd2691e},
        {"coral", 0xff7f50}, {"cornflowerblue", 0x6495ed}, {"cornsilk", 0xfff8dc}, {"crimson", 0xdc143c},
        {"cyan", 0x00ffff}, {"darkblue", 0x00008b}, {"darkcyan", 0x008b8b}, {"darkgoldenrod", 0xb8860b},
        {"darkgray", 0xa9a9a9}, {"darkgrey", 0xa9a9a9}, {"darkgreen", 0x006400}, {"darkkhaki", 0xbdb76b},
        {"darkmagenta", 0x8b008b}, {"darkolivegreen", 0x556b2f}, {"darkorange", 0xff8c00}, {"darkorchid", 0x9932cc},
        {"darkred", 0x8b0000}, {"darksalmon", 0xe9967a}, {"darkseagreen", 0x8fbc8f}, {"darkslateblue", 0x483d8b},
        {"darkslategray", 0x2f4f4f}, {"darkslategrey", 0x2f4f4f}, {"darkturquoise", 0x00ced1}, {"darkviolet", 0x9400d3},
        {"deeppink", 0xff1493}, {"deepskyblue", 0x00bfff}, {"dimgray", 0x696969}, {"dimgrey", 0x696969},
        {"dodgerblue", 0x1e90ff}, {"firebrick", 0xb22222}, {"floralwhite", 0xfffaf0}, {"forestgreen", 0x228b22},
        {"fuchsia", 0xff00ff}, {"gainsboro", 0xdcdcdc}, {"ghostwhite", 0xf8f8ff}, {"gold", 0xffd700},
        {"goldenrod", 0xdaa520}, {"gray", 0x808080}, {"grey", 0x808080}, {"green", 0x008000},
        {"greenyellow", 0xadff2f}, {"honeydew", 0xf0fff0}, {"hotpink", 0xff69b4}, {"indianred", 0xcd5c5c},
        {"indigo", 0x4b0082}, {"ivory", 0xfffff0}, {"khaki", 0xf0e68c}, {"lavender", 0xe6e6fa},
        {"lavenderblush", 0xfff0f5}, {"lawngreen", 0x7cfc00}, {"lemonchiffon", 0xfffacd}, {"lightblue", 0xadd8e6},
        {"lightcoral", 0xf08080}, {"lightcyan", 0xe0ffff}, {"lightgoldenrodyellow", 0xfafad2}, {"lightgray", 0xd3d3d3},
        {"lightgrey", 0xd3d3d3}, {"lightgreen", 0x90ee90}, {"lightpink", 0xffb6c1}, {"lightsalmon", 0xffa07a},
        {"lightseagreen", 0x20b2aa}, {"lightskyblue", 0x87cefa}, {"lightslategray", 0x778899}, {"lightslategrey", 0x778899},
        {"lightsteelblue", 0xb0c4de}, {"lightyellow", 0xffffe0}, {"lime", 0x00ff00}, {"limegreen", 0x32cd32},
        {"linen", 0xfaf0e6}, {"magenta", 0xff00ff}, {"maroon", 0x800000}, {"mediumaquamarine", 0x66cdaa},
        {"mediumblue", 0x0000cd}, {"mediumorchid", 0xba55d3}, {"mediumpurple", 0x9370db}, {"mediumseagreen", 0x3cb371},
        {"mediumslateblue", 0x7b68ee}, {"mediumspringgreen", 0x00fa9a}, {"mediumturquoise", 0x48d1cc},
        {"mediumvioletred", 0xc71585}, {"midnightblue", 0x191970}, {"mintcream", 0xf5fffa}, {"mistyrose", 0xffe4e1},
        {"moccasin", 0xffe4b5}, {"navajowhite", 0xffdead}, {"navy", 0x000080}, {"oldlace", 0xfdf5e6},
        {"olive", 0x808000}, {"olivedrab", 0x6b8e23}, {"orange", 0xffa500}, {"orangered", 0xff4500},
        {"orchid", 0xda70d6}, {"palegoldenrod", 0xeee8aa}, {"palegreen", 0x98fb98}, {"paleturquoise", 0xafeeee},
        {"palevioletred", 0xdb7093}, {"papayawhip", 0xffefd5}, {"peachpuff", 0xffdab9}, {"peru", 0xcd853f},
        {"pink", 0xffc0cb}, {"plum", 0xdda0dd}, {"powderblue", 0xb0e0e6}, {"purple", 0x800080},
        {"rebeccapurple", 0x663399}, {"red", 0xff0000}, {"rosybrown", 0xbc8f8f}, {"royalblue", 0x4169e1},
        {"saddlebrown", 0x8b4513}, {"salmon", 0xfa8072}, {"sandybrown", 0xf4a460}, {"seagreen", 0x2e8b57},
        {"seashell", 0xfff5ee}, {"sienna", 0xa0522d}, {"silver", 0xc0c0c0}, {"skyblue", 0x87ceeb},
        {"slateblue", 0x6a5acd}, {"slategray", 0x708090}, {"slategrey", 0x708090}, {"snow", 0xfffafa},
        {"springgreen", 0x00ff7f}, {"steelblue", 0x4682b4}, {"tan", 0xd2b48c}, {"teal", 0x008080},
        {"thistle", 0xd8bfd8}, {"tomato", 0xff6347}, {"turquoise", 0x40e0d0}, {"violet", 0xee82ee},
        {"wheat", 0xf5deb3}, {"white", 0xffffff}, {"whitesmoke", 0xf5f5f5}, {"yellow", 0xffff00},
        {"yellowgreen", 0x9acd32},
    };
    return table;
}

// Parse a color into (r, g, b, a255) where a255 is alpha in 0..255 or -1 when absent.
// Returns false on unparseable input.
bool parse_color_raw(const std::string& input, int& r, int& g, int& b, int& a) {
    std::string value = input;
    // trim
    value.erase(0, value.find_first_not_of(" \t\n\r"));
    value.erase(value.find_last_not_of(" \t\n\r") + 1);
    if (value.empty()) return false;
    std::string lower = value;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    a = -1;
    if (lower == "none") return false;
    if (lower == "transparent") {
        r = g = b = 0;
        a = 0;
        return true;
    }
    if (value[0] == '#') {
        std::string hex = value.substr(1);
        try {
            if (hex.size() == 3) {
                r = std::stoi(hex.substr(0, 1) + hex.substr(0, 1), nullptr, 16);
                g = std::stoi(hex.substr(1, 1) + hex.substr(1, 1), nullptr, 16);
                b = std::stoi(hex.substr(2, 1) + hex.substr(2, 1), nullptr, 16);
                return true;
            }
            if (hex.size() == 4) {
                r = std::stoi(hex.substr(0, 1) + hex.substr(0, 1), nullptr, 16);
                g = std::stoi(hex.substr(1, 1) + hex.substr(1, 1), nullptr, 16);
                b = std::stoi(hex.substr(2, 1) + hex.substr(2, 1), nullptr, 16);
                a = std::stoi(hex.substr(3, 1) + hex.substr(3, 1), nullptr, 16);
                return true;
            }
            if (hex.size() == 6) {
                r = std::stoi(hex.substr(0, 2), nullptr, 16);
                g = std::stoi(hex.substr(2, 2), nullptr, 16);
                b = std::stoi(hex.substr(4, 2), nullptr, 16);
                return true;
            }
            if (hex.size() == 8) {
                r = std::stoi(hex.substr(0, 2), nullptr, 16);
                g = std::stoi(hex.substr(2, 2), nullptr, 16);
                b = std::stoi(hex.substr(4, 2), nullptr, 16);
                a = std::stoi(hex.substr(6, 2), nullptr, 16);
                return true;
            }
        } catch (...) {
            return false;
        }
        return false;
    }
    if (lower.compare(0, 4, "rgb(") == 0 || lower.compare(0, 5, "rgba(") == 0) {
        size_t open = value.find('(');
        size_t close = value.find(')', open);
        if (close == std::string::npos) return false;
        std::string inner = value.substr(open + 1, close - open - 1);
        static const std::regex numre(R"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?%?)");
        std::vector<std::string> parts;
        for (std::sregex_iterator it(inner.begin(), inner.end(), numre), end; it != end; ++it)
            parts.push_back(it->str());
        if (parts.size() < 3) return false;
        auto channel = [](const std::string& s) -> int {
            bool pct = !s.empty() && s.back() == '%';
            double v = std::stod(pct ? s.substr(0, s.size() - 1) : s);
            if (pct) v = v * 255.0 / 100.0;
            return std::max(0, std::min(255, (int)std::round(v)));
        };
        r = channel(parts[0]);
        g = channel(parts[1]);
        b = channel(parts[2]);
        if (parts.size() >= 4) {
            bool pct = parts[3].back() == '%';
            double av = std::stod(pct ? parts[3].substr(0, parts[3].size() - 1) : parts[3]);
            if (pct) av /= 100.0;
            a = std::max(0, std::min(255, (int)std::round(av * 255.0)));
        }
        return true;
    }
    auto it = named_colors().find(lower);
    if (it != named_colors().end()) {
        r = (it->second >> 16) & 0xff;
        g = (it->second >> 8) & 0xff;
        b = it->second & 0xff;
        return true;
    }
    return false;
}

std::string style_of(const xml::Element& node, const std::string& key, const std::string& fallback = "") {
    auto direct = node.get(key);
    if (direct) return *direct;
    auto style = node.get("style");
    if (style) {
        size_t pos = 0;
        std::string s = *style;
        while (pos <= s.size()) {
            size_t end = s.find(';', pos);
            std::string decl = s.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
            size_t colon = decl.find(':');
            if (colon != std::string::npos) {
                std::string name = decl.substr(0, colon);
                std::string val = decl.substr(colon + 1);
                name.erase(0, name.find_first_not_of(" \t"));
                name.erase(name.find_last_not_of(" \t") + 1);
                val.erase(0, val.find_first_not_of(" \t"));
                val.erase(val.find_last_not_of(" \t") + 1);
                if (name == key) return val;
            }
            if (end == std::string::npos) break;
            pos = end + 1;
        }
    }
    return fallback;
}

double number_of(const std::string& raw, double fallback, double percent_scale) {
    if (raw.empty()) return fallback;
    std::string value = raw;
    value.erase(0, value.find_first_not_of(" \t"));
    value.erase(value.find_last_not_of(" \t") + 1);
    try {
        if (!value.empty() && value.back() == '%')
            return std::stod(value.substr(0, value.size() - 1)) * percent_scale / 100.0;
        // strip optional px suffix
        if (value.size() > 2 && value.compare(value.size() - 2, 2, "px") == 0)
            value = value.substr(0, value.size() - 2);
        return std::stod(value);
    } catch (...) {
        return fallback;
    }
}

constexpr const char* SVGNS = "{http://www.w3.org/2000/svg}";
constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

std::vector<Stop> parse_stops(const xml::Element& node) {
    std::vector<Stop> stops;
    for (auto& child : node.children) {
        if (child->tag != std::string(SVGNS) + "stop") continue;
        double offset = number_of(style_of(*child, "offset", "0"), 0.0, 1.0);
        std::string color = style_of(*child, "stop-color", "black");
        double opacity = 1.0;
        try {
            opacity = std::stod(style_of(*child, "stop-opacity", "1"));
        } catch (...) {
        }
        stops.push_back({offset, color_tuple(color, opacity)});
    }
    std::sort(stops.begin(), stops.end(), [](const Stop& a, const Stop& b) { return a.offset < b.offset; });
    return stops;
}

}  // namespace

RGBA color_tuple(const std::string& value, double opacity) {
    int r, g, b, a;
    if (!parse_color_raw(value, r, g, b, a)) return {0.0, 0.0, 0.0, 0.0};
    double alpha = (a >= 0 ? a / 255.0 : 1.0) * opacity;
    return {r / 255.0, g / 255.0, b / 255.0, alpha};
}

std::string css_color(const std::string& value) {
    int r, g, b, a;
    if (!parse_color_raw(value, r, g, b, a)) return "#000000";
    char buf[8];
    std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", r, g, b);
    return buf;
}

double Gradient::parameter(std::pair<double, double> point, const std::array<double, 4>& shape_bbox) const {
    double x = point.first, y = point.second;
    Mat3 inv;
    bool invertible = true;
    double det = transform.det();
    if (std::abs(det) < 1e-300) invertible = false;
    double qx, qy;
    if (units == "userSpaceOnUse") {
        qx = x;
        qy = y;
    } else {
        double minx = shape_bbox[0], miny = shape_bbox[1], maxx = shape_bbox[2], maxy = shape_bbox[3];
        double w = std::max(maxx - minx, 1e-12), h = std::max(maxy - miny, 1e-12);
        qx = (x - minx) / w;
        qy = (y - miny) / h;
    }
    if (invertible) {
        // python: np.linalg.inv(self.transform) @ q - lapack inverse then
        // openblas dgemv matrix-vector product; both bit-exactly replicated.
        Mat3 inverse = transform.inverse();
        double mm[9] = {inverse(0, 0), inverse(0, 1), inverse(0, 2),
                        inverse(1, 0), inverse(1, 1), inverse(1, 2),
                        inverse(2, 0), inverse(2, 1), inverse(2, 2)};
        double vv[3] = {qx, qy, 1.0};
        double out[3];
        if (lapackbind::matvec(mm, vv, out, 3, 3)) {
            qx = out[0];
            qy = out[1];
        } else {
            double tx = inverse(0, 0) * qx + inverse(0, 1) * qy + inverse(0, 2);
            double ty = inverse(1, 0) * qx + inverse(1, 1) * qy + inverse(1, 2);
            qx = tx;
            qy = ty;
        }
    }
    x = qx;
    y = qy;
    double t;
    if (kind == "linear") {
        double x1 = values.at("x1"), y1 = values.at("y1"), x2 = values.at("x2"), y2 = values.at("y2");
        double dx = x2 - x1, dy = y2 - y1;
        double length2 = dx * dx + dy * dy;
        t = length2 <= 1e-12 ? 0.0 : ((x - x1) * dx + (y - y1) * dy) / length2;
    } else {
        double cx = values.at("cx"), cy = values.at("cy"), r = values.at("r");
        double fx = values.count("fx") ? values.at("fx") : cx;
        double fy = values.count("fy") ? values.at("fy") : cy;
        double fr = values.count("fr") ? values.at("fr") : 0.0;
        if (std::abs(fx - cx) + std::abs(fy - cy) + std::abs(fr) <= 1e-12) {
            t = std::hypot(x - cx, y - cy) / std::max(r, 1e-12);
        } else {
            // Exact focal radial interpolation: quadratic along the focal ray.
            double dx = x - fx, dy = y - fy;
            double cxdx = cx - fx, cydy = cy - fy;
            double a = dx * dx + dy * dy;
            double bq = -2 * (dx * cxdx + dy * cydy);
            double cq = cxdx * cxdx + cydy * cydy - (r - fr) * (r - fr);
            double disc = bq * bq - 4 * a * cq;
            if (a <= 1e-12 || disc < 0) {
                t = 1.0;
            } else {
                double scale = (-bq + std::sqrt(disc)) / (2 * a);
                t = (std::hypot(dx, dy) * scale + fr) / std::max(r, 1e-12);
            }
        }
    }
    // spread
    if (spread == "repeat") {
        double m = std::fmod(t, 1.0);
        return m < 0 ? m + 1.0 : m;
    }
    if (spread == "reflect") {
        double m = std::fmod(std::abs(t), 2.0);
        return m <= 1 ? m : 2 - m;
    }
    return std::min(1.0, std::max(0.0, t));
}

RGBA Gradient::rgba(std::pair<double, double> point, const std::array<double, 4>& shape_bbox) const {
    if (stops.empty()) return {0, 0, 0, 0};
    double t = parameter(point, shape_bbox);
    if (t <= stops.front().offset) return stops.front().rgba;
    if (t >= stops.back().offset) return stops.back().rgba;
    for (size_t i = 0; i + 1 < stops.size(); ++i) {
        const Stop& left = stops[i];
        const Stop& right = stops[i + 1];
        if (left.offset <= t && t <= right.offset) {
            double span = std::max(right.offset - left.offset, 1e-12);
            double f = (t - left.offset) / span;
            const auto& la = left.rgba;
            const auto& ra = right.rgba;
            return RGBA{std::get<0>(la) + f * (std::get<0>(ra) - std::get<0>(la)),
                        std::get<1>(la) + f * (std::get<1>(ra) - std::get<1>(la)),
                        std::get<2>(la) + f * (std::get<2>(ra) - std::get<2>(la)),
                        std::get<3>(la) + f * (std::get<3>(ra) - std::get<3>(la))};
        }
    }
    return stops.back().rgba;
}

GradientMap parse_gradients(const xml::ElementPtr& root) {
    std::map<std::string, xml::ElementPtr> raw;
    std::function<void(const xml::ElementPtr&)> collect = [&](const xml::ElementPtr& node) {
        if (node->tag == std::string(SVGNS) + "linearGradient" || node->tag == std::string(SVGNS) + "radialGradient") {
            auto id = node->get("id");
            if (id) raw[*id] = node;
        }
        for (auto& child : node->children) collect(child);
    };
    collect(root);

    GradientMap cache;
    // resolve with inheritance; iterative deepening over href chains
    std::function<Gradient*(const std::string&, std::vector<std::string>)> resolve;
    std::map<std::string, Gradient> storage;
    resolve = [&](const std::string& id, std::vector<std::string> seen) -> Gradient* {
        auto cached = storage.find(id);
        if (cached != storage.end()) return &cached->second;
        auto it = raw.find(id);
        if (it == raw.end()) return nullptr;
        if (std::find(seen.begin(), seen.end(), id) != seen.end()) return nullptr;
        xml::ElementPtr node = it->second;
        Gradient* base = nullptr;
        auto href = node->get(HREFNS);
        if (!href) href = node->get("href");
        if (href && !href->empty() && (*href)[0] == '#') {
            seen.push_back(id);
            base = resolve(href->substr(1), seen);
        }
        Gradient g;
        if (base) g.values = base->values;
        bool linear = node->tag == std::string(SVGNS) + "linearGradient";
        g.kind = linear ? "linear" : "radial";
        std::map<std::string, double> defaults;
        if (linear)
            defaults = {{"x1", 0.0}, {"y1", 0.0}, {"x2", 1.0}, {"y2", 0.0}};
        else
            defaults = {{"cx", 0.5}, {"cy", 0.5}, {"r", 0.5}, {"fr", 0.0}};
        for (auto& kv : defaults) {
            double base_value = g.values.count(kv.first) ? g.values[kv.first] : kv.second;
            g.values[kv.first] = number_of(node->get(kv.first, ""), base_value, 1.0);
        }
        if (!linear) {
            double fx_base = g.values.count("fx") ? g.values["fx"] : g.values["cx"];
            double fy_base = g.values.count("fy") ? g.values["fy"] : g.values["cy"];
            g.values["fx"] = number_of(node->get("fx", ""), fx_base, 1.0);
            g.values["fy"] = number_of(node->get("fy", ""), fy_base, 1.0);
        }
        g.units = node->get("gradientUnits", base ? base->units : "objectBoundingBox");
        auto transform_text = node->get("gradientTransform");
        if (transform_text)
            g.transform = parse_transform(*transform_text);
        else if (base)
            g.transform = base->transform;
        else
            g.transform = Mat3::identity();
        g.stops = parse_stops(*node);
        if (g.stops.empty() && base) g.stops = base->stops;
        g.spread = node->get("spreadMethod", base ? base->spread : "pad");
        storage[id] = g;
        return &storage[id];
    };

    GradientMap out;
    for (auto& kv : raw) {
        Gradient* g = resolve(kv.first, {});
        if (g) out[kv.first] = *g;
    }
    return out;
}

bool paint_reference(const std::string& value, const GradientMap& gradients, PaintRef& out) {
    if (value.empty() || value == "none") return false;
    static const std::regex urlre(R"(url\(#([^)]+)\)(?:\s+(.*))?)");
    std::smatch m;
    std::string trimmed = value;
    trimmed.erase(0, trimmed.find_first_not_of(" \t"));
    trimmed.erase(trimmed.find_last_not_of(" \t") + 1);
    if (std::regex_match(trimmed, m, urlre)) {
        auto it = gradients.find(m[1].str());
        if (it != gradients.end()) {
            out.kind = "gradient";
            out.gradient = it->second;
            return true;
        }
        if (m.size() > 2 && m[2].matched) {
            out.kind = "solid";
            out.css = css_color(m[2].str());
            out.rgba = color_tuple(m[2].str());
            return true;
        }
        return false;
    }
    out.kind = "solid";
    out.css = css_color(trimmed);
    out.rgba = color_tuple(trimmed);
    return true;
}

namespace {

const double TEMPLATE_STOPS[][2] = {
    {0.00, 1.000}, {0.10, 0.890}, {0.20, 0.784}, {0.30, 0.682},
    {0.40, 0.576}, {0.50, 0.467}, {0.60, 0.350}, {0.70, 0.232},
    {0.80, 0.141}, {0.90, 0.062}, {1.00, 0.000},
};

}  // namespace

double template_profile(double t) {
    t = std::min(1.0, std::max(0.0, t));
    if (t <= TEMPLATE_STOPS[0][0]) return TEMPLATE_STOPS[0][1];
    for (size_t i = 0; i + 1 < sizeof(TEMPLATE_STOPS) / sizeof(TEMPLATE_STOPS[0]); ++i) {
        double ta = TEMPLATE_STOPS[i][0], aa = TEMPLATE_STOPS[i][1];
        double tb = TEMPLATE_STOPS[i + 1][0], ab = TEMPLATE_STOPS[i + 1][1];
        if (ta <= t && t <= tb) return aa + (ab - aa) * (t - ta) / (tb - ta);
    }
    return 0.0;
}

double primitive_alpha(const std::string& name, std::pair<double, double> uv) {
    double u = uv.first, v = uv.second;
    double eps = 1e-12;
    if (name == "square-linear-gradient") {
        if (!(-eps <= u && u <= 1 + eps && -eps <= v && v <= 1 + eps)) return 0.0;
        return template_profile(1 - v);
    }
    if (name == "full-circle-radial-gradient") {
        double radius = std::hypot(u - 1, v - 1);
        return radius <= 1 + eps ? template_profile(radius) : 0.0;
    }
    double radius = std::hypot(u - 1, v - 1);
    bool inside = u <= 1 + eps && v <= 1 + eps && radius <= 1 + eps;
    if (name == "eighth-circle-radial-gradient") {
        inside = inside && u + eps >= v;
    } else if (name == "arctan-half-sector-radial-gradient") {
        inside = inside && (1 - v) + eps >= 2 * (1 - u);
    } else if (name != "quarter-circle-radial-gradient") {
        throw std::invalid_argument(name);
    }
    return inside ? template_profile(radius) : 0.0;
}

}  // namespace gr::vf
