// Bit-exact replication of the svgelements 1.9.6 subset - see header.
//
// Transcription notes:
//  - python float is IEEE double; arithmetic order is transcribed literally.
//  - tau = 6.283185307179586 (python math.tau).
//  - Anything that looks odd (vmin/vmax using height twice, %G precision, ...)
//    is an upstream faithful reproduction, not a mistake.

#include "svgelements_compat.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace gr::svge {

static constexpr double TAU = 6.283185307179586;
static constexpr double DEFAULT_PPI = 96.0;

namespace {

// "%.12f" trailing zeros/dot stripped - Length.str for plain floats.
std::string fmt12f(double v) {
    char buf[128];
    snprintf(buf, sizeof buf, "%.12f", v);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        while (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}

// "%.12G" trailing zeros/dot stripped (only if a decimal point present) -
// Point coordinate formatting.
std::string fmt12g(double v) {
    char buf[128];
    snprintf(buf, sizeof buf, "%.12G", v);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        while (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}

// "%G" - C default precision (6 significant digits), used by Arc.d().
std::string fmtG(double v) {
    char buf[128];
    snprintf(buf, sizeof buf, "%G", v);
    return buf;
}

}  // namespace

std::string length_str(double v) { return fmt12f(v); }

namespace {

struct Pt {
    double x = 0.0, y = 0.0;
    bool operator==(const Pt& o) const { return x == o.x && y == o.y; }
    bool operator!=(const Pt& o) const { return !(*this == o); }
};

std::string point_str(const Pt& p) { return fmt12g(p.x) + "," + fmt12g(p.y); }

double pt_distance(const Pt& a, const Pt& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    dx *= dx;
    dy *= dy;
    return sqrt(dx + dy);
}

double pt_angle(const Pt& a, const Pt& b) { return atan2(b.y - a.y, b.x - a.x); }

struct Length {
    double amount = 0.0;
    std::string units;
    bool null = false;

    Length() = default;
    Length(double a, std::string u) : amount(a), units(std::move(u)) {}

    static Length parse(const std::string& value) {
        static const std::regex re(R"re([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)re");
        std::smatch m;
        if (std::regex_search(value, m, re)) {
            Length out;
            out.amount = std::stod(m.str());
            size_t pos = (size_t)(m.position() + m.length());
            std::string units;
            while (pos < value.size() &&
                   (isalpha((unsigned char)value[pos]) || value[pos] == '%')) {
                units += value[pos++];
            }
            out.units = units;
            return out;
        }
        return Length(0.0, "");
    }

    struct Resolved {
        bool is_float = false;
        double value = 0.0;
    };

    // value() with full context (relative_length is width or height depending
    // on the attribute axis; ppi always 96 in the parse driver).
    Resolved value(bool has_relative, double relative_length) const {
        if (null) return {};
        if (units == "%") {
            if (!has_relative) return {};
            double fraction = amount / 100.0;
            return {true, fraction * relative_length};
        }
        if (units == "mm") return {true, amount * DEFAULT_PPI * 0.0393701};
        if (units == "cm") return {true, amount * DEFAULT_PPI * 0.393701};
        if (units == "in") return {true, amount * DEFAULT_PPI};
        if (units == "px" || units.empty()) return {true, amount};
        if (units == "pt") return {true, amount * 4.0 / 3.0};
        if (units == "pc") return {true, amount * 16.0};
        // em/ex/vw/vh/vmin/vmax: unresolvable in this pipeline's contexts.
        return {};
    }

    Resolved value_plain() const { return value(false, 0.0); }
};

double parse_angle(const std::string& angle_string) {
    std::string s = angle_string;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return tolower(c); });
    auto num = [](const std::string& x) { return std::stod(x); };
    if (s.size() >= 3 && s.compare(s.size() - 3, 3, "deg") == 0)
        return TAU * num(s.substr(0, s.size() - 3)) / 360.0;
    if (s.size() >= 4 && s.compare(s.size() - 4, 4, "grad") == 0)
        return TAU * num(s.substr(0, s.size() - 4)) / 400.0;
    if (s.size() >= 3 && s.compare(s.size() - 3, 3, "rad") == 0)
        return num(s.substr(0, s.size() - 3));
    if (s.size() >= 4 && s.compare(s.size() - 4, 4, "turn") == 0)
        return TAU * num(s.substr(0, s.size() - 4));
    if (!s.empty() && s.back() == '%') return TAU * (num(s.substr(0, s.size() - 1)) / 100.0);
    return TAU * num(s) / 360.0;
}

struct Matrix {
    double a = 1.0, b = 0.0, c = 0.0, d = 1.0, e = 0.0, f = 0.0;

    Matrix() = default;
    Matrix(double a_, double b_, double c_, double d_, double e_, double f_)
        : a(a_), b(b_), c(c_), d(d_), e(e_), f(f_) {}

    static Matrix scale(double sx, double sy) { return Matrix(sx, 0, 0, sy, 0, 0); }
    static Matrix translate(double tx, double ty) { return Matrix(1.0, 0.0, 0.0, 1.0, tx, ty); }
    static Matrix rotate(double angle) {
        double ct = cos(angle), st = sin(angle);
        return Matrix(ct, st, -st, ct, 0.0, 0.0);
    }
    static Matrix skew(double angle_a, double angle_b) {
        double aa = tan(angle_a), bb = tan(angle_b);
        return Matrix(1.0, bb, aa, 1.0, 0.0, 0.0);
    }

    static void matrix_multiply(const Matrix& m, const Matrix& s, Matrix& out) {
        double r00 = s.a * m.a + s.c * m.b + s.e * 0;
        double r01 = s.a * m.c + s.c * m.d + s.e * 0;
        double r02 = s.a * m.e + s.c * m.f + s.e * 1;
        double r10 = s.b * m.a + s.d * m.b + s.f * 0;
        double r11 = s.b * m.c + s.d * m.d + s.f * 0;
        double r12 = s.b * m.e + s.d * m.f + s.f * 1;
        out.a = r00;
        out.b = r10;
        out.c = r01;
        out.d = r11;
        out.e = r02;
        out.f = r12;
    }

    void imatmul(const Matrix& other) {
        Matrix copy = *this;
        matrix_multiply(copy, other, *this);
    }

    void post_cat(const Matrix& mx) { imatmul(mx); }
    void pre_cat(const Matrix& mx) {
        Matrix copy = *this;
        matrix_multiply(mx, copy, *this);
    }
    void post_translate(double tx, double ty) { post_cat(Matrix::translate(tx, ty)); }
    void post_rotate(double angle, double x, double y) {
        if (x == 0 && y == 0) {
            post_cat(Matrix::rotate(angle));
        } else {
            Matrix matrix;
            matrix.post_translate(-x, -y);
            matrix.post_cat(Matrix::rotate(angle));
            matrix.post_translate(x, y);
            post_cat(matrix);
        }
    }

    void pre_translate(double tx, double ty) { pre_cat(Matrix::translate(tx, ty)); }
    void pre_scale(double sx, double sy, double x, double y) {
        if (x == 0 && y == 0) {
            pre_cat(Matrix::scale(sx, sy));
        } else {
            pre_translate(x, y);
            pre_scale(sx, sy, 0.0, 0.0);
            pre_translate(-x, -y);
        }
    }
    void pre_rotate(double angle, double x, double y) {
        if (x == 0 && y == 0) {
            pre_cat(Matrix::rotate(angle));
        } else {
            pre_translate(x, y);
            pre_rotate(angle, 0.0, 0.0);
            pre_translate(-x, -y);
        }
    }
    void pre_skew(double angle_a, double angle_b, double x, double y) {
        if (x == 0 && y == 0) {
            pre_cat(Matrix::skew(angle_a, angle_b));
        } else {
            pre_translate(x, y);
            pre_skew(angle_a, angle_b, 0.0, 0.0);
            pre_translate(-x, -y);
        }
    }

    bool is_identity() const {
        return a == 1 && b == 0 && c == 0 && d == 1 && e == 0 && f == 0;
    }
    void reset() {
        a = 1.0; b = 0.0; c = 0.0; d = 1.0; e = 0.0; f = 0.0;
    }
    double determinant() const { return a * d - c * b; }

    double value_scale_x() const { return a; }
    double value_scale_y() const { return d; }
    double value_skew_x() const { return b; }
    double value_skew_y() const { return c; }
    double value_trans_x() const { return e; }
    double value_trans_y() const { return f; }

    void apply_to(double x, double y, double& ox, double& oy) const {
        ox = x * a + y * c + 1 * e;
        oy = x * b + y * d + 1 * f;
    }
    Pt operator()(const Pt& p) const {
        Pt out;
        apply_to(p.x, p.y, out.x, out.y);
        return out;
    }

    void parse(const std::string& transform_str) {
        if (transform_str.empty()) return;
        std::string lower = transform_str;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char ch) { return tolower(ch); });
        static const std::regex tpl(
            R"re((matrix|translate|translatex|translatey|scale|scalex|scaley|rotate|skew|skewx|skewy)[\s\t\n]*\(([^)]+)\))re");
        static const std::regex param_re(
            R"re(([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)[\s\t\n]*((?:cm|mm|Q|in|pt|pc|px|em|cx|ch|rem|vw|vh|vmin|vmax|deg|grad|rad|turn|%))?)re");
        auto end = std::sregex_iterator();
        for (auto it = std::sregex_iterator(lower.begin(), lower.end(), tpl); it != end; ++it) {
            std::string name = (*it)[1].str();
            std::string args = (*it)[2].str();
            std::vector<std::string> params;
            for (auto pit = std::sregex_iterator(args.begin(), args.end(), param_re);
                 pit != end; ++pit) {
                std::string units = (*pit).size() > 2 ? (*pit)[2].str() : "";
                params.push_back((*pit)[1].str() + units);
            }
            auto length_value = [](const std::string& p, bool& ok) {
                auto r = Length::parse(p).value_plain();
                ok = r.is_float;
                return r.value;
            };
            if (name == "matrix") {
                std::vector<double> v;
                for (auto& p : params) v.push_back(std::stod(p));
                if (v.size() == 6) pre_cat(Matrix(v[0], v[1], v[2], v[3], v[4], v[5]));
            } else if (name == "translate") {
                if (params.empty()) continue;
                bool ok;
                double x_param = length_value(params[0], ok);
                if (params.size() > 1) {
                    bool oky;
                    double y_param = length_value(params[1], oky);
                    pre_translate(x_param, y_param);
                } else {
                    pre_translate(x_param, 0.0);
                }
            } else if (name == "translatex") {
                if (params.empty()) continue;
                bool ok;
                pre_translate(length_value(params[0], ok), 0);
            } else if (name == "translatey") {
                if (params.empty()) continue;
                bool ok;
                pre_translate(0, length_value(params[0], ok));
            } else if (name == "scale") {
                std::vector<double> v;
                for (auto& p : params) v.push_back(std::stod(p));
                if (v.size() == 1) pre_scale(v[0], v[0], 0.0, 0.0);
                else if (v.size() >= 2) pre_scale(v[0], v[1], 0.0, 0.0);
            } else if (name == "scalex") {
                if (!params.empty()) pre_scale(std::stod(params[0]), 1, 0.0, 0.0);
            } else if (name == "scaley") {
                if (!params.empty()) pre_scale(1, std::stod(params[0]), 0.0, 0.0);
            } else if (name == "rotate") {
                if (params.empty()) continue;
                double angle = parse_angle(params[0]);
                if (params.size() == 1) {
                    pre_rotate(angle, 0.0, 0.0);
                } else {
                    bool okx;
                    double x_param = length_value(params[1], okx);
                    if (params.size() > 2) {
                        bool oky;
                        double y_param = length_value(params[2], oky);
                        pre_rotate(angle, x_param, y_param);
                    } else {
                        pre_rotate(angle, x_param, 0.0);
                    }
                }
            } else if (name == "skew" || name == "skewx" || name == "skewy") {
                if (params.empty()) continue;
                double angle_a = parse_angle(params[0]);
                double angle_b = 0.0;
                if (name == "skew") {
                    if (params.size() < 2) continue;
                    angle_b = parse_angle(params[1]);
                } else if (name == "skewx") {
                    angle_b = 0.0;
                } else {
                    angle_b = angle_a;
                    angle_a = 0.0;
                }
                double x_param = 0.0, y_param = 0.0;
                size_t base = (name == "skew") ? 2 : 1;
                bool has_x = params.size() > base;
                if (has_x) {
                    bool ok;
                    x_param = length_value(params[base], ok);
                }
                bool has_y = params.size() > base + 1;
                if (has_y) {
                    bool ok;
                    y_param = length_value(params[base + 1], ok);
                }
                if (!has_x) pre_skew(angle_a, angle_b, 0.0, 0.0);
                else if (!has_y) pre_skew(angle_a, angle_b, x_param, 0.0);
                else pre_skew(angle_a, angle_b, x_param, y_param);
            }
        }
    }
};

// Path segments. Types: Move, Line, Close, Cubic, Quad, Arc.
// Points are optional exactly like svgelements (None = unset).

enum class SegType { Move, Line, Close, Cubic, Quad, Arc };

struct Seg {
    SegType type;
    bool has_start = false, has_end = false;
    Pt start, end;
    bool has_c1 = false, has_c2 = false;
    Pt c1, c2;
    bool smooth = false;
    bool has_center = false, has_prx = false, has_pry = false;
    Pt center, prx, pry;
    double sweep = 0.0;

    void transform(const Matrix& m) {
        switch (type) {
            case SegType::Move:
            case SegType::Line:
            case SegType::Close:
                if (has_start) start = m(start);
                if (has_end) end = m(end);
                break;
            case SegType::Cubic:
                if (has_start) start = m(start);
                if (has_c1) c1 = m(c1);
                if (has_c2) c2 = m(c2);
                if (has_end) end = m(end);
                break;
            case SegType::Quad:
                if (has_start) start = m(start);
                if (has_c1) c1 = m(c1);
                if (has_end) end = m(end);
                break;
            case SegType::Arc:
                if (has_start) start = m(start);
                if (has_center) center = m(center);
                if (has_end) end = m(end);
                if (has_prx) prx = m(prx);
                if (has_pry) pry = m(pry);
                if (m.determinant() < 0) sweep = -sweep;
                break;
        }
    }

    // arc helpers - transcribed from the Arc class.
    double arc_rx() const { return pt_distance(center, prx); }
    double arc_ry() const { return pt_distance(center, pry); }
    double arc_rotation() const { return pt_angle(center, prx); }  // radians

    bool relative = false;

    // segment.d(current_point, relative=segment.relative, smooth=...) - in
    // the svg_d flow current_point is never None and relative is never
    // None, so the form decision is exactly segment->relative.
    std::string d(const Pt& cp, bool smooth_form) const {
        bool rel = relative;
        auto pt = [&](const Pt& p) { return point_str(p); };
        auto delta = [&](const Pt& p) { return point_str(Pt{p.x - cp.x, p.y - cp.y}); };
        auto out = [&](const Pt& p) { return rel ? delta(p) : pt(p); };
        switch (type) {
            case SegType::Move:
                return std::string(rel ? "m " : "M ") + out(end);
            case SegType::Line:
                return std::string(rel ? "l " : "L ") + out(end);
            case SegType::Close:
                return rel ? "z" : "Z";
            case SegType::Cubic:
                if (smooth_form) return std::string(rel ? "s " : "S ") + out(c2) + " " + out(end);
                return std::string(rel ? "c " : "C ") + out(c1) + " " + out(c2) + " " + out(end);
            case SegType::Quad:
                if (smooth_form) return std::string(rel ? "t " : "T ") + out(end);
                return std::string(rel ? "q " : "Q ") + out(c1) + " " + out(end);
            case SegType::Arc: {
                double rotation_deg = arc_rotation() * 360.0 / TAU;
                int large = int(std::abs(sweep) > (TAU / 2.0));
                int sweepflag = int(sweep >= 0);
                return std::string(rel ? "a " : "A ") + fmtG(arc_rx()) + "," + fmtG(arc_ry()) +
                       " " + fmtG(rotation_deg) + " " + std::to_string(large) + "," +
                       std::to_string(sweepflag) + " " + out(end);
            }
        }
        return "";
    }
};

// Arc SVG parameterization (endpoint -> native), from Arc._svg_parameterize.

void arc_svg_parameterize(Seg& seg, const Pt& start, double rx, double ry, double rotation,
                          bool large_arc_flag, bool sweep_flag, const Pt& end) {
    seg.start = start;
    seg.has_start = true;
    seg.end = end;
    seg.has_end = true;
    if (start == end || rx == 0 || ry == 0) {
        seg.sweep = 0;
        seg.prx = start;
        seg.has_prx = true;
        seg.pry = start;
        seg.has_pry = true;
        seg.center = start;
        seg.has_center = true;
        return;
    }
    double cosr = cos(rotation * TAU / 360.0);
    double sinr = sin(rotation * TAU / 360.0);
    double dx = (start.x - end.x) / 2;
    double dy = (start.y - end.y) / 2;
    double x1prim = cosr * dx + sinr * dy;
    double x1prim_sq = x1prim * x1prim;
    double y1prim = -sinr * dx + cosr * dy;
    double y1prim_sq = y1prim * y1prim;

    double rx_sq = rx * rx;
    double ry_sq = ry * ry;

    double radius_check = (x1prim_sq / rx_sq) + (y1prim_sq / ry_sq);
    if (radius_check > 1) {
        rx *= sqrt(radius_check);
        ry *= sqrt(radius_check);
        rx_sq = rx * rx;
        ry_sq = ry * ry;
    }

    double t1 = rx_sq * y1prim_sq;
    double t2 = ry_sq * x1prim_sq;
    double c = sqrt(std::abs((rx_sq * ry_sq - t1 - t2) / (t1 + t2)));

    if (large_arc_flag == sweep_flag) c = -c;
    double cxprim = c * rx * y1prim / ry;
    double cyprim = -c * ry * x1prim / rx;

    Pt center;
    center.x = (cosr * cxprim - sinr * cyprim) + ((start.x + end.x) / 2);
    center.y = (sinr * cxprim + cosr * cyprim) + ((start.y + end.y) / 2);

    double ux = (x1prim - cxprim) / rx;
    double uy = (y1prim - cyprim) / ry;
    double vx = (-x1prim - cxprim) / rx;
    double vy = (-y1prim - cyprim) / ry;
    double n = sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy));
    double p = ux * vx + uy * vy;
    double dd = p / n;
    if (dd > 1.0) dd = 1.0;
    else if (dd < -1.0) dd = -1.0;
    double delta = acos(dd) * 360.0 / TAU;  // degrees(acos(d))
    if ((ux * vy - uy * vx) < 0) delta = -delta;
    delta = fmod(delta, 360.0);
    if (!sweep_flag) delta -= 360;

    // rotate_matrix.post_rotate(radians(rotation), center.x, center.y)
    Matrix rotate_matrix;
    rotate_matrix.post_rotate(TAU * rotation / 360.0, center.x, center.y);

    seg.center = center;
    seg.has_center = true;
    Pt prx{center.x + rx, center.y};
    Pt pry{center.x, center.y + ry};
    seg.prx = rotate_matrix(prx);
    seg.has_prx = true;
    seg.pry = rotate_matrix(pry);
    seg.has_pry = true;
    seg.sweep = TAU * delta / 360.0;  // Angle.degrees(delta).as_radians
}

// Path object under construction - mirrors the Path API the lexical parser
// drives (current_point, z_point, smooth_point, connection validation).

struct PathBuild {
    std::vector<Seg> segments;

    bool empty() const { return segments.empty(); }

    // current_point: end of last segment (or nullopt semantics via has flag)
    bool current_point(Pt& out) const {
        if (segments.empty()) return false;
        if (!segments.back().has_end) return false;
        out = segments.back().end;
        return true;
    }

    bool z_point(Pt& out) const {
        bool found = false;
        for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
            if (it->type == SegType::Move) {
                if (it->has_end) {
                    out = it->end;
                    found = true;
                }
                break;
            }
        }
        if (!found) {
            if (!segments.empty() && segments[0].has_end) {
                out = segments[0].end;
                found = true;
            }
        }
        return found;
    }

    bool smooth_point(Pt& out) const {
        if (segments.empty()) return false;
        Pt start_pos;
        if (!current_point(start_pos)) return false;
        const Seg& last = segments.back();
        if (last.type == SegType::Quad && last.has_c1) {
            // reflected_across: p + (p - control)
            out.x = start_pos.x + (start_pos.x - last.c1.x);
            out.y = start_pos.y + (start_pos.y - last.c1.y);
            return true;
        }
        if (last.type == SegType::Cubic && last.has_c2) {
            out.x = start_pos.x + (start_pos.x - last.c2.x);
            out.y = start_pos.y + (start_pos.y - last.c2.y);
            return true;
        }
        out = start_pos;
        return true;
    }

    void validate_connection(size_t index) {
        if ((ptrdiff_t)index < 0 || index + 1 >= segments.size()) return;
        Seg& first = segments[index];
        Seg& second = segments[index + 1];
        if (first.has_end && !second.has_start) {
            second.start = first.end;
            second.has_start = true;
        } else if (!first.has_end && second.has_start) {
            first.end = second.start;
            first.has_end = true;
        } else if (first.has_end && second.has_start && first.end != second.start) {
            second.start = first.end;
        }
    }

    void validate_close(size_t index) {
        // _validate_close: scan forward for next Move; set its start point.
        // (transcribed from svgelements: connects close chains to move pos)
        if (index >= segments.size()) return;
        Pt zpoint;
        // replicate: segment.end = zpoint logic handled in append path below
        (void)zpoint;
    }

    void append(Seg seg) {
        size_t index = segments.empty() ? 0 : segments.size() - 1;
        segments.push_back(std::move(seg));
        if (!segments.empty() && segments.size() > 1) validate_connection(index);
        if (segments.back().type == SegType::Close) {
            // _validate_close(index + 1) - only affects segments after the
            // close; none exist at append time in this pipeline.
        }
    }

    void move(const Pt& end_pos, bool rel = false) {
        Seg seg;
        seg.type = SegType::Move;
        seg.relative = rel;
        Pt cp;
        if (current_point(cp)) {
            seg.start = cp;
            seg.has_start = true;
        }
        seg.end = end_pos;
        seg.has_end = true;
        append(seg);
    }

    void line(const Pt& end_pos, bool rel = false) {
        Seg seg;
        seg.type = SegType::Line;
        seg.relative = rel;
        Pt cp;
        if (current_point(cp)) {
            seg.start = cp;
            seg.has_start = true;
        }
        seg.end = end_pos;
        seg.has_end = true;
        append(seg);
    }

    void horizontal(double x, bool relative) {
        Pt cp;
        current_point(cp);
        Seg seg;
        seg.type = SegType::Line;
        seg.relative = relative;
        if (relative) {
            seg.end = Pt{cp.x + x, cp.y};
        } else {
            seg.end = Pt{x, cp.y};
        }
        seg.start = cp;
        seg.has_start = true;
        seg.has_end = true;
        append(seg);
    }

    void vertical(double y, bool relative) {
        Pt cp;
        current_point(cp);
        Seg seg;
        seg.type = SegType::Line;
        seg.relative = relative;
        if (relative) {
            seg.end = Pt{cp.x, cp.y + y};
        } else {
            seg.end = Pt{cp.x, y};
        }
        seg.start = cp;
        seg.has_start = true;
        seg.has_end = true;
        append(seg);
    }

    void cubic(const Pt& c1, const Pt& c2, const Pt& end_pos, bool rel = false) {
        Seg seg;
        seg.type = SegType::Cubic;
        seg.relative = rel;
        Pt cp;
        if (current_point(cp)) {
            seg.start = cp;
            seg.has_start = true;
        }
        seg.c1 = c1;
        seg.has_c1 = true;
        seg.c2 = c2;
        seg.has_c2 = true;
        seg.end = end_pos;
        seg.has_end = true;
        append(seg);
    }

    void smooth_cubic(const Pt& c2, const Pt& end_pos, bool rel = false) {
        Pt cp, sp;
        current_point(cp);
        smooth_point(sp);
        Seg seg;
        seg.type = SegType::Cubic;
        seg.relative = rel;
        seg.start = cp;
        seg.has_start = true;
        seg.c1 = sp;
        seg.has_c1 = true;
        seg.c2 = c2;
        seg.has_c2 = true;
        seg.end = end_pos;
        seg.has_end = true;
        seg.smooth = true;
        append(seg);
    }

    void quad(const Pt& c1, const Pt& end_pos, bool rel = false) {
        Seg seg;
        seg.type = SegType::Quad;
        seg.relative = rel;
        Pt cp;
        if (current_point(cp)) {
            seg.start = cp;
            seg.has_start = true;
        }
        seg.c1 = c1;
        seg.has_c1 = true;
        seg.end = end_pos;
        seg.has_end = true;
        append(seg);
    }

    void smooth_quad(const Pt& end_pos, bool rel = false) {
        Pt cp, sp;
        current_point(cp);
        smooth_point(sp);
        Seg seg;
        seg.type = SegType::Quad;
        seg.relative = rel;
        seg.start = cp;
        seg.has_start = true;
        seg.c1 = sp;
        seg.has_c1 = true;
        seg.end = end_pos;
        seg.has_end = true;
        seg.smooth = true;
        append(seg);
    }

    void arc(double rx, double ry, double rotation, bool large, bool sweep, const Pt& end_pos, bool rel = false) {
        if (rx < 0) rx = std::abs(rx);
        if (ry < 0) ry = std::abs(ry);
        Seg seg;
        seg.type = SegType::Arc;
        seg.relative = rel;
        Pt cp;
        current_point(cp);
        arc_svg_parameterize(seg, cp, rx, ry, rotation, large, sweep, end_pos);
        append(seg);
    }

    void closed(bool rel = false) {
        Seg seg;
        seg.type = SegType::Close;
        seg.relative = rel;
        Pt cp, zp;
        if (current_point(cp)) {
            seg.start = cp;
            seg.has_start = true;
        }
        if (z_point(zp)) {
            seg.end = zp;
            seg.has_end = true;
        }
        append(seg);
    }
};

struct LexParser {
    const std::string* pathd = nullptr;
    size_t pos = 0;
    size_t limit = 0;
    bool has_inline_close = false;
    std::string inline_close;
    PathBuild* parser = nullptr;

    // regex machinery - python re.match at pos semantics: pattern must match
    // AT the position (std::regex_search with ^ anchor).
    static const std::regex& num_re() {
        static const std::regex re(
            R"re(([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)|([Zz])|([ ,\t\n\x09\x0A\x0C\x0D]+))re");
        return re;
    }
    static const std::regex& flag_re() {
        static const std::regex re(R"re(([01])|([ ,\t\n\x09\x0A\x0C\x0D]+))re");
        return re;
    }
    static const std::regex& svg_re() {
        static const std::regex re(R"re(([MmZzLlHhVvCcSsQqTtAa])|([ ,\t\n\x09\x0A\x0C\x0D]+))re");
        return re;
    }

    // match `re` at exactly pos; return group index (1-based alt) or 0.
    int match_at(const std::regex& re, size_t& length, std::string& text) {
        if (pos >= limit) return 0;
        std::cmatch m;
        const char* base = pathd->c_str();
        if (!std::regex_search(base + pos, m, re, std::regex_constants::match_continuous)) return 0;
        length = (size_t)m.length(0);
        text = m.str(0);
        for (size_t g = 1; g < m.size(); g++) {
            if (m[(unsigned)g].matched) return (int)g;
        }
        return 1;
    }

    std::string command() {
        while (pos < limit) {
            size_t len;
            std::string text;
            int kind = match_at(svg_re(), len, text);
            if (kind == 0) return "";
            pos += len;
            if (kind == 2) continue;  // SKIP
            return text;
        }
        return "";
    }

    // _more: true if another number follows; sets inline_close on CLOSE.
    // tri-state: 1 true, 0 false, -1 exhausted (None)
    int more() {
        while (pos < limit) {
            size_t len;
            std::string text;
            int kind = match_at(num_re(), len, text);
            if (kind == 0) return 0;
            if (kind == 2) {  // CLOSE
                inline_close = text;
                has_inline_close = true;
                return 0;
            }
            if (kind == 3) {  // SKIP
                pos += len;
                continue;
            }
            return 1;
        }
        return -1;
    }

    bool number(double& out) {
        while (pos < limit) {
            size_t len;
            std::string text;
            int kind = match_at(num_re(), len, text);
            if (kind == 0) break;
            if (kind == 2) {
                inline_close = text;
                has_inline_close = true;
                return false;
            }
            pos += len;
            if (kind == 3) continue;
            out = std::stod(text);
            return true;
        }
        return false;
    }

    bool flag(bool& out) {
        while (pos < limit) {
            size_t len;
            std::string text;
            int kind = match_at(flag_re(), len, text);
            if (kind == 0) break;
            pos += len;
            if (kind == 2) continue;
            out = text == "1";
            return true;
        }
        return false;
    }

    bool coord(double& x, double& y) {
        if (!number(x)) return false;
        if (!number(y)) throw std::runtime_error("ValueError");
        return true;
    }

    bool rcoord(double& x, double& y) {
        if (!coord(x, y)) return false;
        Pt cp;
        if (parser->current_point(cp)) {
            x += cp.x;
            y += cp.y;
        }
        return true;
    }
};

// parse a path d string into segments. Throws runtime_error on the python
// ValueError paths.
void parse_pathd(PathBuild& path, const std::string& d) {
    LexParser lp;
    lp.parser = &path;
    lp.pathd = &d;
    lp.pos = 0;
    lp.limit = d.size();

    while (true) {
        std::string cmd = lp.command();
        if (cmd.empty()) return;
        if (cmd == "z" || cmd == "Z") {
            if (lp.more() == 1) throw std::runtime_error("ValueError");
            path.closed(cmd == "z");
            lp.has_inline_close = false;
            continue;
        }
        if (cmd == "m" || cmd == "M") {
            bool rel = cmd == "m";
            if (lp.more() != 1) throw std::runtime_error("ValueError");
            double x, y;
            if (rel) {
                if (!lp.rcoord(x, y)) throw std::runtime_error("ValueError");
            } else {
                if (!lp.coord(x, y)) throw std::runtime_error("ValueError");
            }
            path.move(Pt{x, y}, rel);
            while (lp.more() == 1) {
                if (rel) {
                    if (!lp.rcoord(x, y)) throw std::runtime_error("ValueError");
                } else {
                    if (!lp.coord(x, y)) throw std::runtime_error("ValueError");
                }
                path.line(Pt{x, y}, rel);
            }
        } else if (cmd == "l" || cmd == "L") {
            bool rel = cmd == "l";
            while (true) {
                double x, y;
                bool got = rel ? lp.rcoord(x, y) : lp.coord(x, y);
                if (!got) {
                    // python substitutes inline_close (the string "z"/"Z")
                    // which the move/line handlers interpret as z_point;
                    // here it means: close the path inline.
                    if (lp.has_inline_close) {
                        path.closed();
                        lp.has_inline_close = false;
                        break;
                    }
                    throw std::runtime_error("ValueError");
                }
                path.line(Pt{x, y}, rel);
                if (lp.more() != 1) break;
            }
        } else if (cmd == "t" || cmd == "T") {
            bool rel = cmd == "t";
            while (true) {
                double x, y;
                bool got = rel ? lp.rcoord(x, y) : lp.coord(x, y);
                if (!got) {
                    if (lp.has_inline_close) {
                        path.closed();
                        lp.has_inline_close = false;
                        break;
                    }
                    throw std::runtime_error("ValueError");
                }
                path.smooth_quad(Pt{x, y}, rel);
                if (lp.more() != 1) break;
            }
        } else if (cmd == "h" || cmd == "H") {
            bool rel = cmd == "h";
            while (true) {
                double v = 0;
                lp.number(v);
                path.horizontal(v, rel);
                if (lp.more() != 1) break;
            }
        } else if (cmd == "v" || cmd == "V") {
            bool rel = cmd == "v";
            if (rel) {
                while (true) {
                    double v = 0;
                    lp.number(v);
                    path.vertical(v, rel);
                    if (lp.more() != 1) break;
                }
            } else {
                while (lp.more() == 1) {
                    double v = 0;
                    lp.number(v);
                    path.vertical(v, rel);
                }
            }
        } else if (cmd == "c" || cmd == "C") {
            bool rel = cmd == "c";
            while (true) {
                double x1, y1, x2, y2, x3, y3;
                bool g1 = rel ? lp.rcoord(x1, y1) : lp.coord(x1, y1);
                bool g2 = rel ? lp.rcoord(x2, y2) : lp.coord(x2, y2);
                bool g3 = rel ? lp.rcoord(x3, y3) : lp.coord(x3, y3);
                if (!g1 || !g2 || !g3) {
                    if (lp.has_inline_close) {
                        path.closed();
                        lp.has_inline_close = false;
                        break;
                    }
                    throw std::runtime_error("ValueError");
                }
                path.cubic(Pt{x1, y1}, Pt{x2, y2}, Pt{x3, y3}, rel);
                if (lp.more() != 1) break;
            }
        } else if (cmd == "s" || cmd == "S") {
            bool rel = cmd == "s";
            while (true) {
                double x1, y1, x2, y2;
                bool g1 = rel ? lp.rcoord(x1, y1) : lp.coord(x1, y1);
                bool g2 = rel ? lp.rcoord(x2, y2) : lp.coord(x2, y2);
                if (!g1 || !g2) {
                    if (lp.has_inline_close) {
                        path.closed();
                        lp.has_inline_close = false;
                        break;
                    }
                    throw std::runtime_error("ValueError");
                }
                path.smooth_cubic(Pt{x1, y1}, Pt{x2, y2}, rel);
                if (lp.more() != 1) break;
            }
        } else if (cmd == "q" || cmd == "Q") {
            bool rel = cmd == "q";
            while (true) {
                double x1, y1, x2, y2;
                bool g1 = rel ? lp.rcoord(x1, y1) : lp.coord(x1, y1);
                bool g2 = rel ? lp.rcoord(x2, y2) : lp.coord(x2, y2);
                if (!g1 || !g2) {
                    if (lp.has_inline_close) {
                        path.closed();
                        lp.has_inline_close = false;
                        break;
                    }
                    throw std::runtime_error("ValueError");
                }
                path.quad(Pt{x1, y1}, Pt{x2, y2}, rel);
                if (lp.more() != 1) break;
            }
        } else if (cmd == "a" || cmd == "A") {
            bool rel = cmd == "a";
            while (lp.more() == 1) {
                double rx = 0, ry = 0, rotation = 0;
                lp.number(rx);
                lp.number(ry);
                lp.number(rotation);
                bool large = false, sweep = false;
                lp.flag(large);
                lp.flag(sweep);
                double x, y;
                bool got = rel ? lp.rcoord(x, y) : lp.coord(x, y);
                if (!got) {
                    if (lp.has_inline_close) {
                        path.closed();
                        lp.has_inline_close = false;
                        break;
                    }
                    throw std::runtime_error("ValueError");
                }
                path.arc(rx, ry, rotation, large, sweep, Pt{x, y}, rel);
            }
        } else {
            // Unknown command - python parser simply stops (returns None on
            // next _command); treat as end.
            return;
        }
    }
}

// Path.svg_d with relative=None: per-segment relativity, current point
// tracked through the sequence, smooth forms resolved via is_smooth_from.
std::string svg_d(const std::vector<Seg>& segments) {
    if (segments.empty()) return "";
    std::string out;
    bool first = true;
    Pt p{0.0, 0.0};
    const Seg* prev = nullptr;
    for (const Seg& s : segments) {
        if (!first) out += " ";
        first = false;
        bool smooth_form = false;
        if ((s.type == SegType::Cubic || s.type == SegType::Quad) && s.smooth) {
            // is_smooth_from(previous_segment)
            if (s.type == SegType::Cubic) {
                if (prev != nullptr && prev->type == SegType::Cubic) {
                    smooth_form = s.has_start && prev->has_end && s.start == prev->end &&
                                  Pt{s.c1.x - s.start.x, s.c1.y - s.start.y} ==
                                      Pt{prev->end.x - prev->c2.x, prev->end.y - prev->c2.y};
                } else {
                    smooth_form = s.has_c1 && s.has_start && s.c1 == s.start;
                }
            } else {
                if (prev != nullptr && prev->type == SegType::Quad) {
                    smooth_form = s.has_start && prev->has_end && s.start == prev->end &&
                                  Pt{s.c1.x - s.start.x, s.c1.y - s.start.y} ==
                                      Pt{prev->end.x - prev->c1.x, prev->end.y - prev->c1.y};
                } else {
                    smooth_form = s.has_c1 && s.has_start && s.c1 == s.start;
                }
            }
        }
        out += s.d(p, smooth_form);
        if (s.has_end) p = s.end;
        prev = &s;
    }
    return out;
}

// Python str(float) - shortest roundtrip repr formatting. Used when <use>
// x/y are interpolated into transform strings.

std::string py_float_str(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
    // shortest roundtrip digits via to_chars general format
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof buf, v);
    std::string s(buf, res.ptr);
    // to_chars general: either fixed "ddd.ddd" or scientific "de±dd"/"d.ddde±dd"
    // python: fixed when -4 <= exp10 < 16, else scientific with leading-zero
    // exponent and always ".0" for integral fixed values.
    // Extract digits and exponent.
    double av = std::abs(v);
    int exp10 = (int)floor(log10(av));
    // Recompute exponent accurately: use the scientific decomposition.
    char sci[64];
    snprintf(sci, sizeof sci, "%.16e", av);
    // parse exponent from sci - but digits may round; use to_chars sci form.
    auto res2 = std::to_chars(buf, buf + sizeof buf, av, std::chars_format::scientific);
    std::string scis(buf, res2.ptr);
    auto epos = scis.find('e');
    exp10 = std::stoi(scis.substr(epos + 1));

    bool negative = v < 0;
    // shortest digits: parse to_chars general output into digit string + decimal exp
    // Simpler: use scientific shortest then convert per python rules.
    std::string mant = scis.substr(0, epos);
    // strip dot: digits
    std::string digits;
    for (char c : mant) if (c != '.') digits += c;
    // strip trailing zeros beyond first digit (to_chars shouldn't produce them)
    if (exp10 >= -4 && exp10 < 16) {
        std::string out;
        if (exp10 >= 0) {
            if ((int)digits.size() > exp10) {
                out = digits.substr(0, exp10 + 1);
                if ((int)digits.size() > exp10 + 1) {
                    out += "." + digits.substr(exp10 + 1);
                } else {
                    out += ".0";
                }
            } else {
                out = digits;
                while ((int)out.size() <= exp10) out += "0";
                out += ".0";
            }
        } else {
            out = "0.";
            for (int i = 0; i < -exp10 - 1; i++) out += "0";
            out += digits;
        }
        return negative ? "-" + out : out;
    }
    // scientific: python "d.ddde[+-]xx" with at least 2 exponent digits
    std::string out;
    out += digits[0];
    if (digits.size() > 1) {
        out += "." + digits.substr(1);
    }
    out += "e";
    out += exp10 < 0 ? "-" : "+";
    std::string ed = std::to_string(std::abs(exp10));
    if (ed.size() < 2) ed = "0" + ed;
    out += ed;
    return negative ? "-" + out : out;
}

// Ellipse helper machinery (Circle/Ellipse shapes)

// point_at_t for the ellipse with center c, radii a/b, rotation rot.
Pt ellipse_point_at_t(const Pt& c, double a, double b, double rot, double t) {
    double cos_rot = cos(rot);
    double sin_rot = sin(rot);
    double cos_t = cos(t);
    double sin_t = sin(t);
    double px = c.x + a * cos_t * cos_rot - b * sin_t * sin_rot;
    double py = c.y + a * cos_t * sin_rot + b * sin_t * cos_rot;
    return Pt{px, py};
}

// polar: dx = cos(angle) * r; dy = sin(angle) * r; p1 + (dx, dy)
Pt polar(const Pt& p1, double angle, double r) {
    double dx = cos(angle) * r;
    double dy = sin(angle) * r;
    return Pt{p1.x + dx, p1.y + dy};
}

// Native-constructed arc segment (Arc(start, end, center, rx=, ry=,
// rotation=, sweep=)) - prx = polar(center, rotation, rx),
// pry = polar(center, rotation + tau/4, ry).
Seg arc_native(const Pt& start, const Pt& end, const Pt& center, double rx, double ry,
               double rotation, double sweep) {
    Seg seg;
    seg.type = SegType::Arc;
    seg.start = start;
    seg.has_start = true;
    seg.end = end;
    seg.has_end = true;
    seg.center = center;
    seg.has_center = true;
    seg.prx = polar(center, rotation, rx);
    seg.has_prx = true;
    seg.pry = polar(center, rotation + TAU / 4.0, ry);
    seg.has_pry = true;
    seg.sweep = sweep;
    return seg;
}

// Viewbox transform string

std::string viewbox_transform_str(double e_x, double e_y, double e_width, double e_height,
                                  double vb_x, double vb_y, double vb_width, double vb_height,
                                  const std::string* aspect) {
    std::string align = "xMidyMid";
    std::string meet_or_slice = "meet";
    if (aspect != nullptr && !aspect->empty()) {
        std::istringstream iss(*aspect);
        std::string first, second;
        if (iss >> first) align = first;
        if (iss >> second) meet_or_slice = second;
    }
    double scale_x = e_width / vb_width;
    double scale_y = e_height / vb_height;
    if (align != "none" && meet_or_slice == "meet") {
        scale_x = scale_y = std::min(scale_x, scale_y);
    } else if (align != "none" && meet_or_slice == "slice") {
        scale_x = scale_y = std::max(scale_x, scale_y);
    }
    double translate_x = e_x - (vb_x * scale_x);
    double translate_y = e_y - (vb_y * scale_y);
    std::string alower = align;
    std::transform(alower.begin(), alower.end(), alower.begin(),
                   [](unsigned char c) { return tolower(c); });
    if (alower.find("xmid") != std::string::npos) translate_x += (e_width - vb_width * scale_x) / 2.0;
    if (alower.find("xmax") != std::string::npos) translate_x += e_width - vb_width * scale_x;
    if (alower.find("ymid") != std::string::npos) translate_y += (e_height - vb_height * scale_y) / 2.0;
    if (alower.find("ymax") != std::string::npos) translate_y += e_height - vb_height * scale_y;
    if (translate_x == 0 && translate_y == 0) {
        if (scale_x == 1 && scale_y == 1) return "";
        return "scale(" + length_str(scale_x) + ", " + length_str(scale_y) + ")";
    }
    if (scale_x == 1 && scale_y == 1) {
        return "translate(" + length_str(translate_x) + ", " + length_str(translate_y) + ")";
    }
    return "translate(" + length_str(translate_x) + ", " + length_str(translate_y) + ") scale(" +
           length_str(scale_x) + ", " + length_str(scale_y) + ")";
}

// Shape geometry generation - segments in document coordinates, transform
// applied (reified paths; other shapes segments(transformed=True)).

std::vector<Seg> transform_segs(std::vector<Seg> segs, const Matrix& m) {
    if (m.is_identity()) return segs;
    for (auto& s : segs) s.transform(m);
    return segs;
}

bool rect_degenerate(double width, double height) { return width == 0 || height == 0; }

std::vector<Seg> rect_segments(double x, double y, double width, double height, double rx,
                               double ry, const Matrix& m) {
    std::vector<Seg> segs;
    if (rect_degenerate(width, height)) return segs;
    if (rx == 0 && ry == 0) {
        auto mv = Seg{};
        mv.type = SegType::Move;
        mv.end = Pt{x, y};
        mv.has_end = true;
        segs.push_back(mv);
        auto line = [](Pt a, Pt b) {
            Seg s;
            s.type = SegType::Line;
            s.start = a;
            s.has_start = true;
            s.end = b;
            s.has_end = true;
            return s;
        };
        segs.push_back(line(Pt{x, y}, Pt{x + width, y}));
        segs.push_back(line(Pt{x + width, y}, Pt{x + width, y + height}));
        segs.push_back(line(Pt{x + width, y + height}, Pt{x, y + height}));
        Seg cl;
        cl.type = SegType::Close;
        cl.start = Pt{x, y + height};
        cl.has_start = true;
        cl.end = Pt{x, y};
        cl.has_end = true;
        segs.push_back(cl);
    } else {
        bool scooped = false;
        if (rx < 0 && width > 0 && ry < 0 && height > 0) {
            scooped = true;
            rx = std::abs(rx);
            ry = std::abs(ry);
        }
        if ((rx < 0 && width > 0) || (ry < 0 && height > 0)) {
            rx = 0;
            ry = 0;
        }
        (void)scooped;
        auto mv = Seg{};
        mv.type = SegType::Move;
        mv.end = Pt{x + rx, y};
        mv.has_end = true;
        segs.push_back(mv);
        auto line = [](Pt a, Pt b) {
            Seg s;
            s.type = SegType::Line;
            s.start = a;
            s.has_start = true;
            s.end = b;
            s.has_end = true;
            return s;
        };
        auto arcseg = [&](Pt a, Pt b) {
            // rounded-corner arcs: rotation 0, sweep positive quarter.
            // Arc(start, end, rx=rx, ry=ry, scooped) - svg parameterization
            // with rotation=0, large=0, sweep=1 unless scooped.
            Seg s;
            s.type = SegType::Arc;
            arc_svg_parameterize(s, a, rx, ry, 0.0, false, true, b);
            return s;
        };
        segs.push_back(line(Pt{x + rx, y}, Pt{x + width - rx, y}));
        segs.push_back(arcseg(Pt{x + width - rx, y}, Pt{x + width, y + ry}));
        segs.push_back(line(Pt{x + width, y + ry}, Pt{x + width, y + height - ry}));
        segs.push_back(arcseg(Pt{x + width, y + height - ry}, Pt{x + width - rx, y + height}));
        segs.push_back(line(Pt{x + width - rx, y + height}, Pt{x + rx, y + height}));
        segs.push_back(arcseg(Pt{x + rx, y + height}, Pt{x, y + height - ry}));
        segs.push_back(line(Pt{x, y + height - ry}, Pt{x, y + ry}));
        segs.push_back(arcseg(Pt{x, y + ry}, Pt{x + rx, y}));
        Seg cl;
        cl.type = SegType::Close;
        cl.start = Pt{x + rx, y};
        cl.has_start = true;
        cl.end = Pt{x + rx, y};
        cl.has_end = true;
        segs.push_back(cl);
    }
    return transform_segs(std::move(segs), m);
}

// Ellipse/Circle segments - replicating _RoundShape.segments exactly.
// implicit_center = matrix(cx,cy); implicit_rx/ry = distances through the
// matrix; rotation = angle(matrix(0,0) -> matrix(1,0)); point_at_t uses the
// implicit radii and rotation. Arcs are native-constructed with the implicit
// values. When the matrix is identity none of this applies (apply=False).
std::vector<Seg> ellipse_segments(double cx, double cy, double rx, double ry, const Matrix& m) {
    std::vector<Seg> segs;
    bool apply = !m.is_identity();

    // implicit properties honor `apply` (which segments() sets to transformed)
    Pt center{cx, cy};
    double irx = rx, iry = ry;
    double rotation = 0.0;
    if (apply) {
        center = m(center);
        Pt origin = m(Pt{0.0, 0.0});
        irx = pt_distance(origin, m(Pt{rx, 0.0}));
        iry = pt_distance(origin, m(Pt{0.0, ry}));
        Pt prx1 = m(Pt{1.0, 0.0});
        rotation = pt_angle(origin, prx1);
    }
    if (irx == 0 || iry == 0) return segs;  // degenerate

    int steps = 4;
    double step_size = TAU / steps;
    if (apply && m.value_scale_x() * m.value_scale_y() < 0) step_size = -step_size;
    double t_start = 0.0;
    double t_end = step_size;

    auto point_at_t = [&](double t) {
        double cos_theta = cos(rotation);
        double sin_theta = sin(rotation);
        double cos_t = cos(t);
        double sin_t = sin(t);
        double px = center.x + irx * cos_t * cos_theta - iry * sin_t * sin_theta;
        double py = center.y + irx * cos_t * sin_theta + iry * sin_t * cos_theta;
        return Pt{px, py};
    };

    PathBuild path;
    path.move(point_at_t(0.0));
    for (int i = 0; i < steps; i++) {
        path.append(arc_native(point_at_t(t_start), point_at_t(t_end), center, irx, iry,
                               rotation, step_size));
        t_start = t_end;
        t_end += step_size;
    }
    path.closed();
    return path.segments;
}

std::vector<Seg> line_segments(double x1, double y1, double x2, double y2, const Matrix& m) {
    Pt a{x1, y1}, b{x2, y2};
    if (!m.is_identity()) {
        a = m(a);
        b = m(b);
    }
    std::vector<Seg> segs;
    Seg mv;
    mv.type = SegType::Move;
    mv.end = a;
    mv.has_end = true;
    segs.push_back(mv);
    Seg ln;
    ln.type = SegType::Line;
    ln.start = a;
    ln.has_start = true;
    ln.end = b;
    ln.has_end = true;
    segs.push_back(ln);
    return segs;
}

std::vector<Seg> poly_segments(std::vector<Pt> points, bool close, const Matrix& m) {
    std::vector<Seg> segs;
    if (points.empty()) return segs;
    if (!m.is_identity()) {
        for (auto& p : points) p = m(p);
    }
    Seg mv;
    mv.type = SegType::Move;
    mv.end = points[0];
    mv.has_end = true;
    segs.push_back(mv);
    Pt last = points[0];
    for (size_t i = 1; i < points.size(); i++) {
        Seg ln;
        ln.type = SegType::Line;
        ln.start = last;
        ln.has_start = true;
        ln.end = points[i];
        ln.has_end = true;
        segs.push_back(ln);
        last = points[i];
    }
    if (close) {
        Seg cl;
        cl.type = SegType::Close;
        cl.start = last;
        cl.has_start = true;
        cl.end = points[0];
        cl.has_end = true;
        segs.push_back(cl);
    }
    return segs;
}

using Values = std::map<std::string, std::string>;

std::string values_get(const Values& v, const std::string& key, const std::string& fallback = "") {
    auto it = v.find(key);
    return it == v.end() ? fallback : it->second;
}

bool values_has(const Values& v, const std::string& key) { return v.count(key) != 0; }

// resolve a length attribute string with axis context; fallback value if
// unresolvable. Returns Length float value.
double length_in_context(const std::string& s, double axis_len, double fallback = 0.0) {
    if (s.empty()) return fallback;
    Length l = Length::parse(s);
    auto r = l.value(true, axis_len);
    if (r.is_float) return r.value;
    auto rp = l.value_plain();
    if (rp.is_float) return rp.value;
    return fallback;
}

struct ShapeOut {
    std::string d;
    Values values;
    Values attributes;
    std::string tag;
};

// build segments + d string for a shape element. `values` has already been
// cascaded; `attrs` are the element's own attributes.
ShapeOut build_shape(const std::string& tag, const Values& values, const Values& attrs,
                     double vp_width, double vp_height) {
    ShapeOut out;
    out.values = values;
    out.attributes = attrs;
    out.tag = tag;

    Matrix m;
    m.parse(values_get(values, "transform"));

    // reify(): parse-time transform realization. Paths/lines/polyshapes
    // reify perfectly (matrix applied to geometry, then reset - bitwise
    // identical to applying at generation time). Rects and roundshapes only
    // partially reify, mutating their parameters and leaving residue in the
    // matrix - replicated exactly here.
    auto reify_partial = [&](double& xparam, double& yparam, double& rxparam, double& ryparam,
                             double* wparam, double* hparam) {
        double scale_x = m.value_scale_x();
        double scale_y = m.value_scale_y();
        if (scale_y * scale_x < 0) return;
        double translate_x = m.value_trans_x();
        double translate_y = m.value_trans_y();
        if (m.value_skew_x() == 0 && m.value_skew_y() == 0 && scale_x != 0 && scale_y != 0) {
            xparam *= scale_x;
            yparam *= scale_y;
            xparam += translate_x;
            yparam += translate_y;
            m.imatmul(Matrix::translate(-translate_x, -translate_y));
            rxparam = scale_x * rxparam;
            ryparam = scale_y * ryparam;
            if (wparam) *wparam = scale_x * *wparam;
            if (hparam) *hparam = scale_y * *hparam;
            m.imatmul(Matrix::scale(1.0 / scale_x, 1.0 / scale_y));
        }
    };

    std::vector<Seg> segs;
    if (tag == "path") {
        PathBuild path;
        std::string d = values_get(values, "d");
        parse_pathd(path, d);
        segs = transform_segs(path.segments, m);
    } else if (tag == "rect") {
        double x = length_in_context(values_get(values, "x", "0"), vp_width, 0.0);
        double y = length_in_context(values_get(values, "y", "0"), vp_height, 0.0);
        double width = length_in_context(values_get(values, "width", "1"), vp_width, 1.0);
        double height = length_in_context(values_get(values, "height", "1"), vp_height, 1.0);
        double rx = length_in_context(values_get(values, "rx"), width, 0.0);
        double ry = length_in_context(values_get(values, "ry"), height, 0.0);
        // _validate_rect semantics
        bool has_rx = values_has(values, "rx");
        bool has_ry = values_has(values, "ry");
        if (!has_rx && !has_ry) {
            rx = ry = 0;
        } else if (has_rx && !has_ry) {
            ry = rx;
        } else if (!has_rx && has_ry) {
            rx = ry;
        }
        if (rx == 0 || ry == 0) {
            rx = ry = 0;
        } else {
            rx = std::min(rx, width / 2.0);
            ry = std::min(ry, height / 2.0);
        }
        reify_partial(x, y, rx, ry, &width, &height);
        segs = rect_segments(x, y, width, height, rx, ry, m);
    } else if (tag == "circle") {
        double cx = length_in_context(values_get(values, "cx", "0"), vp_width, 0.0);
        double cy = length_in_context(values_get(values, "cy", "0"), vp_height, 0.0);
        double r = length_in_context(values_get(values, "r", "0"), vp_width, 0.0);
        reify_partial(cx, cy, r, r, nullptr, nullptr);
        segs = ellipse_segments(cx, cy, r, r, m);
    } else if (tag == "ellipse") {
        double cx = length_in_context(values_get(values, "cx", "0"), vp_width, 0.0);
        double cy = length_in_context(values_get(values, "cy", "0"), vp_height, 0.0);
        double rx = length_in_context(values_get(values, "rx", "0"), vp_width, 0.0);
        double ry = length_in_context(values_get(values, "ry", "0"), vp_height, 0.0);
        reify_partial(cx, cy, rx, ry, nullptr, nullptr);
        segs = ellipse_segments(cx, cy, rx, ry, m);
    } else if (tag == "line") {
        double x1 = length_in_context(values_get(values, "x1", "0"), vp_width, 0.0);
        double y1 = length_in_context(values_get(values, "y1", "0"), vp_height, 0.0);
        double x2 = length_in_context(values_get(values, "x2", "0"), vp_width, 0.0);
        double y2 = length_in_context(values_get(values, "y2", "0"), vp_height, 0.0);
        segs = line_segments(x1, y1, x2, y2, m);
    } else if (tag == "polyline" || tag == "polygon") {
        std::vector<Pt> points;
        std::string pts = values_get(values, "points");
        static const std::regex numre(R"re([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)re");
        std::vector<double> nums;
        for (auto it = std::sregex_iterator(pts.begin(), pts.end(), numre);
             it != std::sregex_iterator(); ++it) {
            nums.push_back(std::stod(it->str()));
        }
        for (size_t i = 0; i + 1 < nums.size(); i += 2) {
            points.push_back(Pt{nums[i], nums[i + 1]});
        }
        segs = poly_segments(points, tag == "polygon", m);
    }
    out.d = svg_d(segs);
    return out;
}

}  // namespace

// Public entry: parse document, expand uses, cascade values, emit shapes.

namespace {

struct XmlNode {
    gr::xml::Element* elem;
    std::vector<XmlNode*> children;
};

// semiparse event record
struct SemiEvent {
    std::string tag;   // namespace-stripped
    std::string event; // start / end
    gr::xml::Element* elem;
};

void semiparse_rec(gr::xml::Element* elem,
                   const std::map<std::string, gr::xml::Element*>& defs,
                   std::vector<SemiEvent>& out, int depth) {
    if (depth > 200) return;  // recursion guard (use cycles)
    std::string tag = elem->tag;
    if (tag.rfind("{http://www.w3.org/2000/svg", 0) == 0) tag = tag.substr(28);
    out.push_back({tag, "start", elem});
    for (auto& child : elem->children) {
        semiparse_rec(child.get(), defs, out, depth);
    }
    if (tag == "use") {
        std::string url;
        auto xlink = elem->get("{http://www.w3.org/1999/xlink}href");
        if (xlink) url = *xlink;
        auto href = elem->get("href");
        if (href) url = *href;
        if (!url.empty() && url[0] == '#') {
            auto it = defs.find(url.substr(1));
            if (it != defs.end()) {
                semiparse_rec(it->second, defs, out, depth + 1);
            }
        }
    }
    out.push_back({tag, "end", elem});
}

void collect_ids(gr::xml::Element* elem, std::map<std::string, gr::xml::Element*>& defs) {
    auto id = elem->get("id");
    if (id) defs[*id] = elem;
    for (auto& c : elem->children) collect_ids(c.get(), defs);
}

// parse a style attribute / css block text into the styles table
void parse_css_styles(const std::string& text, std::map<std::string, std::string>& styles) {
    // REGEX_CSS_STYLE: r'([^\s:;]+)\s*:\s*([^;]+)' applied per rule block -
    // upstream: regex finds "selector{ ... }" structures. Simplified faithful
    // version: split rules by braces.
    std::string stripped = text;
    // remove comments
    size_t pos = 0;
    while ((pos = stripped.find("/*")) != std::string::npos) {
        size_t end = stripped.find("*/", pos);
        if (end == std::string::npos) break;
        stripped.erase(pos, end - pos + 2);
    }
    std::regex rule_re(R"re(([^\{\}]+)\{([^\{\}]+)\})re");
    for (auto it = std::sregex_iterator(stripped.begin(), stripped.end(), rule_re);
         it != std::sregex_iterator(); ++it) {
        std::string key = (*it)[1].str();
        std::string value = (*it)[2].str();
        auto trim = [](std::string s) {
            size_t a = s.find_first_not_of(" \t\n\r");
            size_t b = s.find_last_not_of(" \t\n\r");
            return a == std::string::npos ? "" : s.substr(a, b - a + 1);
        };
        key = trim(key);
        value = trim(value);
        // comma-separated selectors
        std::istringstream ss(key);
        std::string sel;
        while (std::getline(ss, sel, ',')) {
            sel = trim(sel);
            if (sel.empty()) continue;
            if (!styles.count(sel)) {
                styles[sel] = value;
            } else {
                if (!styles[sel].empty() && styles[sel].back() != ';') styles[sel] += ";";
                styles[sel] += value;
            }
        }
    }
}

}  // namespace

std::vector<ShapeRec> parse_shapes(const std::string& xml_bytes) {
    gr::xml::ElementPtr root_elem = gr::xml::parse(xml_bytes);

    std::map<std::string, gr::xml::Element*> defs;
    collect_ids(root_elem.get(), defs);

    std::vector<SemiEvent> events;
    semiparse_rec(root_elem.get(), defs, events, 0);

    std::vector<ShapeRec> shapes;
    std::map<std::string, std::string> styles;

    Values values;
    values["color"] = "black";
    values["fill"] = "black";
    values["stroke"] = "none";

    std::vector<std::pair<bool, Values>> stack;
    // in-tree membership: whether elements in this frame land in the
    // document tree that select() traverses. defs/clipPath/pattern
    // orphan their subtree; groups/use/svg inherit.
    std::vector<bool> tree_stack;
    tree_stack.push_back(false);
    int use_depth = 0;
    int clip = 0;
    (void)clip;

    double vp_width = 1000.0;
    double vp_height = 1000.0;

    auto lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return tolower(c); });
        return s;
    };

    for (const SemiEvent& ev : events) {
        if (ev.event == "start") {
            bool parent_in_tree = tree_stack.back();
            bool frame = parent_in_tree;
            if (tree_stack.size() == 1) frame = true;  // root element establishes the tree
            if (ev.tag == "defs" || ev.tag == "clipPath" || ev.tag == "pattern") frame = false;
            tree_stack.push_back(frame);
            stack.push_back({frame, values});
            if (values.count("display") && lower(values["display"]) == "none") {
                continue;
            }
            Values current = values;
            values = current;  // copy semantics
            // non-propagating values
            values.erase("preserveAspectRatio");
            values.erase("viewBox");
            values.erase("id");
            values.erase("class");
            values.erase("clip-path");

            Values attributes;
            for (auto& a : ev.elem->attrs) attributes[a.name] = a.value;
            attributes["tag"] = ev.tag;

            // css styles: select-all, tag, #id, .class
            std::string style;
            if (styles.count("*")) style += styles["*"];
            if (styles.count(ev.tag)) style += styles[ev.tag];
            if (attributes.count("id")) {
                std::string sel = "#" + attributes["id"];
                if (styles.count(sel)) {
                    if (!style.empty()) style += ";";
                    style += styles[sel];
                }
            }
            if (attributes.count("class")) {
                std::istringstream cs(attributes["class"]);
                std::string cls;
                while (cs >> cls) {
                    for (std::string sel : {"." + cls, ev.tag + "." + cls}) {
                        if (styles.count(sel)) {
                            if (!style.empty()) style += ";";
                            style += styles[sel];
                        }
                    }
                }
            }
            if (attributes.count("style")) {
                if (!style.empty()) style += ";";
                style += attributes["style"];
            }
            // split style left-to-right into attributes
            std::istringstream sss(style);
            std::string equate;
            while (std::getline(sss, equate, ';')) {
                auto cpos = equate.find(':');
                if (cpos == std::string::npos) continue;
                // key:value - only split if exactly parseable as python split(":")
                // python: equate.split(":") len==2 - multi-colon entries dropped
                if (equate.find(':', cpos + 1) != std::string::npos) continue;
                auto trim = [](std::string s) {
                    size_t a = s.find_first_not_of(" \t\n\r");
                    size_t b = s.find_last_not_of(" \t\n\r");
                    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
                };
                attributes[trim(equate.substr(0, cpos))] = trim(equate.substr(cpos + 1));
            }
            // currentColor substitution
            if (attributes.count("fill") && attributes["fill"] == "currentColor") {
                attributes["fill"] = attributes.count("color") ? attributes["color"]
                                                               : values_get(values, "color");
            }
            if (attributes.count("stroke") && attributes["stroke"] == "currentColor") {
                attributes["stroke"] = attributes.count("color") ? attributes["color"]
                                                                 : values_get(values, "color");
            }
            // transform accumulation as string concat
            if (attributes.count("transform")) {
                if (values.count("transform")) {
                    attributes["transform"] = values["transform"] + " " + attributes["transform"];
                }
            }
            for (auto& kv : attributes) values[kv.first] = kv.second;
            values["attributes"] = "";  // marker - real attrs kept in ShapeOut

            if (values.count("display") && lower(values["display"]) == "none") {
                continue;
            }

            if (ev.tag == "svg") {
                // viewport computation
                double x = length_in_context(values_get(values, "x", "0"), vp_width, 0.0);
                double y = length_in_context(values_get(values, "y", "0"), vp_height, 0.0);
                std::string width_s = values_get(values, "width", "100%");
                std::string height_s = values_get(values, "height", "100%");
                std::string viewbox_s = values_get(values, "viewBox");
                double vb_x = 0, vb_y = 0, vb_w = 0, vb_h = 0;
                bool has_vb = false;
                if (!viewbox_s.empty()) {
                    static const std::regex floatre(R"re([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)re");
                    std::vector<double> dims;
                    for (auto it = std::sregex_iterator(viewbox_s.begin(), viewbox_s.end(), floatre);
                         it != std::sregex_iterator(); ++it) {
                        dims.push_back(std::stod(it->str()));
                    }
                    if (dims.size() >= 4) {
                        vb_x = dims[0];
                        vb_y = dims[1];
                        vb_w = dims[2];
                        vb_h = dims[3];
                        has_vb = true;
                    }
                }
                double phys_w = has_vb ? vb_w : 1000.0;
                double phys_h = has_vb ? vb_h : 1000.0;
                double w = length_in_context(width_s, phys_w, phys_w);
                double h = length_in_context(height_s, phys_h, phys_h);
                if (has_vb) {
                    std::string par = values_get(values, "preserveAspectRatio");
                    std::string vt = viewbox_transform_str(x, y, w, h, vb_x, vb_y, vb_w, vb_h,
                                                           par.empty() ? nullptr : &par);
                    if (!vt.empty()) {
                        if (values.count("transform")) {
                            values["transform"] += " " + vt;
                        } else {
                            values["transform"] = vt;
                        }
                    }
                    vp_width = vb_w;
                    vp_height = vb_h;
                } else {
                    vp_width = w;
                    vp_height = h;
                }
            } else if (ev.tag == "use") {
                // x/y appended as translate into the transform string
                double ux = length_in_context(values_get(values, "x", "0"), vp_width, 0.0);
                double uy = length_in_context(values_get(values, "y", "0"), vp_height, 0.0);
                if (ux != 0 || uy != 0) {
                    std::string tr = "translate(" + py_float_str(ux) + ", " + py_float_str(uy) + ")";
                    if (values.count("transform")) {
                        values["transform"] = values["transform"] + " " + tr;
                    } else {
                        values["transform"] = tr;
                    }
                }
                values.erase("x");
                values.erase("y");
                values.erase("width");
                values.erase("height");
                use_depth++;
            } else if (ev.tag == "path" || ev.tag == "circle" || ev.tag == "ellipse" ||
                       ev.tag == "line" || ev.tag == "polyline" || ev.tag == "polygon" ||
                       ev.tag == "rect") {
                if (parent_in_tree) {
                    try {
                        ShapeOut sh = build_shape(ev.tag, values, attributes, vp_width, vp_height);
                        if (!sh.d.empty() || ev.tag == "path") {
                            ShapeRec rec;
                            rec.d = sh.d;
                            rec.values = sh.values;
                            // expose original attributes nested under the key
                            // svg_normalize reads: values["attributes"] is a
                            // dict in python. We instead store them flattened
                            // with an "attr." prefix.
                            for (auto& kv : sh.attributes) {
                                rec.values["attr." + kv.first] = kv.second;
                            }
                            shapes.push_back(std::move(rec));
                        }
                    } catch (const std::exception&) {
                        // python: parse errors tolerated per-shape
                    }
                }
            }
        } else if (ev.event == "end") {
            if (ev.tag == "style") {
                std::string text = ev.elem->text;
                parse_css_styles(text, styles);
            }
            if (ev.tag == "use") use_depth--;
            if (!stack.empty()) {
                values = stack.back().second;
                stack.pop_back();
            }
            if (tree_stack.size() > 1) tree_stack.pop_back();
        }
    }
    return shapes;
}

}  // namespace gr::svge
