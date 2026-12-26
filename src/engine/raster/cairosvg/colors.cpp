// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// colors.py

const std::map<std::string, Rgba>& color_table() {
    static const std::map<std::string, Rgba> t = {
#include "raster/colors_table.inc"
    };
    return t;
}

// tinycss2-like number parsing is unnecessary here: python float() semantics
// for the simple numeric strings involved.
double pyfloat(const std::string& s) {
    return std::stod(s);
}

bool parse_color_list(const std::string& inside, std::vector<double>& out) {
    // python: tuple(float(i.strip(' %')) / 100 if '%' in i else float(i) / 255
    //               for i in match.group(1).strip().split(','))
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
        size_t comma = inside.find(',', start);
        if (comma == std::string::npos) {
            parts.push_back(inside.substr(start));
            break;
        }
        parts.push_back(inside.substr(start, comma - start));
        start = comma + 1;
    }
    for (auto& p : parts) {
        // strip ' %' characters (python strip strips both ends, chars ' ' and '%')
        size_t b = p.find_first_not_of(" %");
        size_t e = p.find_last_not_of(" %");
        std::string t = (b == std::string::npos) ? "" : p.substr(b, e - b + 1);
        bool pct = p.find('%') != std::string::npos;
        double v = 0;
        try {
            v = std::stod(t);
        } catch (...) {
            return false;
        }
        out.push_back(pct ? v / 100 : v / 255);
    }
    return true;
}

std::string lower(const std::string& s) {
    std::string r = s;
    for (auto& c : r) c = (char)tolower((unsigned char)c);
    return r;
}

std::string strip(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\n\r");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\n\r");
    return s.substr(b, e - b + 1);
}

// colors.py color(string, opacity)
Rgba parse_color(const std::string& raw, double opacity) {
    if (raw.empty()) return {0, 0, 0, 0};
    std::string s = lower(strip(raw));
    if (s.empty()) return {0, 0, 0, 0};

    auto it = color_table().find(s);
    if (it != color_table().end()) {
        return {it->second.r, it->second.g, it->second.b, it->second.a * opacity};
    }

    // rgba(...) / rgb(...)
    bool is_rgba = s.rfind("rgba(", 0) == 0 && s.back() == ')';
    bool is_rgb = s.rfind("rgb(", 0) == 0 && s.back() == ')';
    if (is_rgba) {
        std::vector<double> v;
        if (parse_color_list(s.substr(5, s.size() - 6), v) && v.size() == 4) {
            return {v[0], v[1], v[2], v[3] * 255 * opacity};
        }
    }
    if (is_rgb) {
        std::vector<double> v;
        if (parse_color_list(s.substr(4, s.size() - 5), v) && v.size() == 3) {
            return {v[0], v[1], v[2], opacity};
        }
    }

    // #rrggbb / #rgb (cairosvg uses strict regexes: exact lengths)
    if (s.size() == 7 && s[0] == '#') {
        auto hex = [&](int i) { return std::stoi(s.substr(i, 2), nullptr, 16) / 255.0; };
        try {
            return {hex(1), hex(3), hex(5), opacity};
        } catch (...) {
        }
    }
    if (s.size() == 4 && s[0] == '#') {
        auto hex1 = [&](int i) { return std::stoi(s.substr(i, 1), nullptr, 16) / 15.0; };
        try {
            return {hex1(1), hex1(2), hex1(3), opacity};
        } catch (...) {
        }
    }
    return {0, 0, 0, 1};
}

}  // namespace gr::cairosvg
