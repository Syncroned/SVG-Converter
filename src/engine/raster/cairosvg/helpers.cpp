// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// helpers.py

struct Surface;

// CPython math.hypot replica (defined further below)

// units: mm, cm, in, pt, pc relative to dpi; px absolute

// helpers.normalize()
std::string normalize(std::string s) {
    // string = string.replace('E', 'e')
    for (auto& c : s)
        if (c == 'E') c = 'e';
    // re.sub('(?<!e)-', ' -')  - every '-' not preceded by 'e' gets a leading space
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '-' && (i == 0 || s[i - 1] != 'e'))
            out += ' ';
        out += s[i];
    }
    // re.sub('[ \n\r\t,]+', ' ')
    std::string out2;
    bool in_ws = false;
    for (char c : out) {
        bool ws = c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == ',';
        if (ws) {
            if (!in_ws) out2 += ' ';
            in_ws = true;
        } else {
            out2 += c;
            in_ws = false;
        }
    }
    // re.sub(r'(\.[0-9-]+)(?=\.)', r'\1 ') - insert space between adjacent .5.3 style numbers
    std::string out3;
    for (size_t i = 0; i < out2.size(); i++) {
        out3 += out2[i];
        // if we're in a run matching \.[0-9-]+ and next char is '.', add space
        if (out2[i] != '.' || i == 0) {
            // check pattern ending here: scan backwards? simpler forward scan below
        }
    }
    // implement the regex properly with a forward scan:
    out3.clear();
    for (size_t i = 0; i < out2.size();) {
        if (out2[i] == '.') {
            size_t j = i + 1;
            while (j < out2.size() && (isdigit((unsigned char)out2[j]) || out2[j] == '-')) j++;
            if (j > i + 1 && j < out2.size() && out2[j] == '.') {
                out3 += out2.substr(i, j - i);
                out3 += ' ';
                i = j;
                continue;
            }
        }
        out3 += out2[i];
        i++;
    }
    return strip(out3);
}

double size(Surface& surface, const std::string& raw, char reference) {
    if (raw.empty()) return 0;
    // try plain float first (python float())
    {
        std::string t = strip(raw);
        try {
            size_t used = 0;
            double v = std::stod(t, &used);
            if (used == t.size()) return v;
        } catch (...) {
        }
    }
    // normalize and take first token
    std::string s = normalize(raw);
    size_t sp = s.find(' ');
    if (sp != std::string::npos) s = s.substr(0, sp);
    if (s.empty()) return 0;

    if (s.back() == '%') {
        double ref = 0;
        if (reference == 'x')
            ref = surface.context_width;
        else if (reference == 'y')
            ref = surface.context_height;
        else if (reference == 'n')  // 'xy'
            ref = py_hypot2(surface.context_width, surface.context_height) / std::pow(2.0, 0.5);
        else
            ref = 1;  // numeric reference of 1 used by gradients ('1')
        // note: python passes reference as either 'x','y','xy' or a float.
        // handled by caller through reference_for() below; numeric refs use size_num.
        try {
            return std::stod(s.substr(0, s.size() - 1)) * ref / 100;
        } catch (...) {
            return 0;
        }
    }
    if (s.size() > 2 && s.compare(s.size() - 2, 2, "em") == 0)
        return surface.font_size * std::stod(s.substr(0, s.size() - 2));
    if (s.size() > 2 && s.compare(s.size() - 2, 2, "ex") == 0)
        return surface.font_size * std::stod(s.substr(0, s.size() - 2)) / 2;
    if (s.size() > 2 && s.compare(s.size() - 2, 2, "ch") == 0)
        return surface.font_size * std::stod(s.substr(0, s.size() - 2)) / 2;

    static const std::pair<const char*, double> units[] = {
        {"mm", 1 / 25.4}, {"cm", 1 / 2.54}, {"in", 1.0}, {"pt", 1 / 72.0}, {"pc", 1 / 6.0},
    };
    for (auto& u : units) {
        size_t len = strlen(u.first);
        if (s.size() > len && s.compare(s.size() - len, len, u.first) == 0) {
            double number = std::stod(s.substr(0, s.size() - len));
            return number * (surface.dpi * u.second);
        }
    }
    if (s.size() > 2 && s.compare(s.size() - 2, 2, "px") == 0)
        return std::stod(s.substr(0, s.size() - 2));
    // unknown size
    try {
        return std::stod(s);
    } catch (...) {
        return 0;
    }
}

// python size() with a numeric reference (gradients pass 1 or bbox dims)
double size_numref(Surface& surface, const std::string& raw, double ref) {
    if (raw.empty()) return 0;
    std::string s = normalize(raw);
    size_t sp = s.find(' ');
    if (sp != std::string::npos) s = s.substr(0, sp);
    if (!s.empty() && s.back() == '%') {
        try {
            return std::stod(s.substr(0, s.size() - 1)) * ref / 100;
        } catch (...) {
            return 0;
        }
    }
    return size(surface, raw, 'n');
}

double size_opt(Surface& surface, const std::optional<std::string>& str, char reference) {
    if (!str) return 0;
    return size(surface, *str, reference);
}

// size(None, x) in python returns float(x) or 0 for non-plain-float strings
double size_numref_dummy(const std::string& s) {
    try {
        return std::stod(strip(s));
    } catch (...) {
        return 0;
    }
}

// helpers.point() - parse "x y" pair, returns false on PointError
bool parse_point(Surface* surface, const std::string& str, double& x, double& y,
                        size_t& consumed) {
    // regex: '(.*?) (.*?)(?: |$)' - non-greedy first two space-separated tokens
    std::string s = str;
    size_t sp1 = s.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = s.find(' ', sp1 + 1);
    std::string xs = s.substr(0, sp1);
    std::string ys;
    if (sp2 == std::string::npos) {
        ys = s.substr(sp1 + 1);
        consumed = s.size();
    } else {
        ys = s.substr(sp1 + 1, sp2 - sp1 - 1);
        consumed = sp2 + 1;
    }
    if (xs.empty() || ys.empty()) return false;
    if (surface) {
        x = size(*surface, xs, 'x');
        y = size(*surface, ys, 'y');
    } else {
        x = size_numref_dummy(xs);
        y = size_numref_dummy(ys);
    }
    return true;
}

double point_angle(double cx, double cy, double px, double py) {
    return atan2(py - cy, px - cx);
}

// CPython math.hypot - NOT the C library hypot. CPython 3.8+ uses its own
// compensated vector-norm algorithm (Modules/mathmodule.c vector_norm).
// Replicated exactly, including the DoubleLength error-free transforms.
DoubleLength dl_mul(double x, double y) {
    // error-free product (CPython uses the fma variant on reliable platforms)
    double z = x * y;
    double zz = fma(x, y, -z);
    return {z, zz};
}

DoubleLength dl_fast_sum(double a, double b) {
    double x = a + b;
    double y = (a - x) + b;
    return {x, y};
}

double py_hypot2_scaled(double vec[2], double max);

double py_hypot2(double x0, double y0) {
    double vec[2] = {fabs(x0), fabs(y0)};
    double max = std::max(vec[0], vec[1]);
    if (std::isinf(max)) return max;
    if (max == 0.0) return max;  // n <= 1 never happens for 2 args
    return py_hypot2_scaled(vec, max);
}

// vector_norm core, including the subnormal rescaling recursion
double py_hypot2_scaled(double vec[2], double max) {
    int max_e;
    frexp(max, &max_e);
    if (max_e < -1023) {
        for (int i = 0; i < 2; i++) vec[i] /= DBL_MIN;
        return DBL_MIN * py_hypot2_scaled(vec, max / DBL_MIN);
    }
    double scale = ldexp(1.0, -max_e);
    double csum = 1.0, frac1 = 0.0, frac2 = 0.0;
    for (int i = 0; i < 2; i++) {
        double x = vec[i] * scale;
        DoubleLength pr = dl_mul(x, x);
        DoubleLength sm = dl_fast_sum(csum, pr.hi);
        csum = sm.hi;
        frac1 += pr.lo;
        frac2 += sm.lo;
    }
    double h = sqrt(csum - 1.0 + (frac1 + frac2));
    DoubleLength pr = dl_mul(-h, h);
    DoubleLength sm = dl_fast_sum(csum, pr.hi);
    csum = sm.hi;
    frac1 += pr.lo;
    frac2 += sm.lo;
    double x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    return h / scale;
}

// helpers.rotate()
std::pair<double, double> rotate_point(double x, double y, double angle) {
    return {x * cos(angle) - y * sin(angle), y * cos(angle) + x * sin(angle)};
}

void quadratic_points(double x1, double y1, double x2, double y2, double x3, double y3,
                             double& xq1, double& yq1, double& xq2, double& yq2) {
    xq1 = x2 * 2 / 3 + x1 / 3;
    yq1 = y2 * 2 / 3 + y1 / 3;
    xq2 = x2 * 2 / 3 + x3 / 3;
    yq2 = y2 * 2 / 3 + y3 / 3;
}

// node_format() -> (width, height, viewbox?) - percentages relative to viewport
NodeFormat node_format(Surface& surface, Node& node) {
    NodeFormat r;
    r.width = size(surface, node.get("width", "100%"), 'x');
    r.height = size(surface, node.get("height", "100%"), 'y');
    std::string vb = node.get("viewBox");
    if (!vb.empty()) {
        // collapse whitespace+commas
        std::string n;
        bool in_ws = false;
        for (char c : vb) {
            bool ws = c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == ',';
            if (ws) {
                if (!in_ws) n += ' ';
                in_ws = true;
            } else {
                n += c;
                in_ws = false;
            }
        }
        std::vector<double> vals;
        size_t pos = 0;
        std::string ns2 = strip(n);
        while (!ns2.empty()) {
            size_t sp = ns2.find(' ');
            std::string tok = sp == std::string::npos ? ns2 : ns2.substr(0, sp);
            vals.push_back(std::stod(tok));
            ns2 = sp == std::string::npos ? "" : strip(ns2.substr(sp + 1));
        }
        if (vals.size() == 4) {
            r.has_viewbox = true;
            for (int i = 0; i < 4; i++) r.vb[i] = vals[i];
            if (!r.width) r.width = r.vb[2];
            if (!r.height) r.height = r.vb[3];
        }
    }
    return r;
}

// preserve_ratio() for svg/image/g nodes
void preserve_ratio(Surface& surface, Node& node, double width, double height,
                           double& scale_x, double& scale_y, double& translate_x, double& translate_y) {
    double viewbox_width, viewbox_height;
    if (node.tag == "svg" || node.tag == "image" || node.tag == "g") {
        NodeFormat nf = node_format(surface, node);
        if (!width) width = nf.width;
        if (!height) height = nf.height;
        viewbox_width = node.image_width;
        viewbox_height = node.image_height;
    } else {
        // marker - not supported in corpus, but keep shape
        NodeFormat nf = node_format(surface, node);
        if (!width) width = size(surface, node.get("markerWidth", "3"), 'x');
        if (!height) height = size(surface, node.get("markerHeight", "3"), 'y');
        viewbox_width = nf.vb[2];
        viewbox_height = nf.vb[3];
    }

    translate_x = 0;
    translate_y = 0;
    scale_x = viewbox_width > 0 ? width / viewbox_width : 1;
    scale_y = viewbox_height > 0 ? height / viewbox_height : 1;

    // aspect_ratio = node.get('preserveAspectRatio', 'xMidYMid').split()
    std::string par = node.get("preserveAspectRatio", "xMidYMid");
    std::vector<std::string> parts;
    {
        std::string cur;
        for (char c : par) {
            if (c == ' ' || c == '\t' || c == '\n') {
                if (!cur.empty()) {
                    parts.push_back(cur);
                    cur.clear();
                }
            } else
                cur += c;
        }
        if (!cur.empty()) parts.push_back(cur);
    }
    std::string align = parts.empty() ? "" : parts[0];
    std::string x_position, y_position;
    if (align == "none") {
        x_position = "min";
        y_position = "min";
    } else {
        std::string meet_or_slice = parts.size() > 1 ? parts[1] : "";
        double scale_value;
        if (meet_or_slice == "slice")
            scale_value = std::max(scale_x, scale_y);
        else
            scale_value = std::min(scale_x, scale_y);
        scale_x = scale_y = scale_value;
        x_position = lower(align.substr(1, 3));
        y_position = lower(align.size() >= 5 ? align.substr(5) : "");
    }

    if (node.tag == "marker") {
        translate_x = -size(surface, node.get("refX", "0"), 'x');
        translate_y = -size(surface, node.get("refY", "0"), 'y');
    } else {
        translate_x = 0;
        if (x_position == "mid")
            translate_x = (width / scale_x - viewbox_width) / 2;
        else if (x_position == "max")
            translate_x = width / scale_x - viewbox_width;

        translate_y = 0;
        if (y_position == "mid")
            translate_y += (height / scale_y - viewbox_height) / 2;
        else if (y_position == "max")
            translate_y += height / scale_y - viewbox_height;
    }
}

}  // namespace gr::cairosvg
