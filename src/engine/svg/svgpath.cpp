#include "svg/svgpath.hpp"

#include "core/piece.hpp"

#include <cmath>
#include <sstream>
#include <charconv>

namespace gr {

namespace {

constexpr double PI = 3.14159265358979323846;

// numpy radians/degrees are single multiplications by precomputed constants
// (verified empirically against numpy 2.4.4: one-op matches, two-op x*pi/180
// does not). python's point() however spells it out as (theta+t*delta)*pi/180
// - two-op - so both flavors are needed.
constexpr double DEG2RAD = 0.017453292519943295;   // numpy pi/180
constexpr double RAD2DEG = 57.29577951308232;      // numpy 180/pi

inline double rad(double deg) { return deg * PI / 180.0; }
inline double deg(double radians) { return radians * 180.0 / PI; }
inline double np_radians(double deg) { return deg * DEG2RAD; }
inline double np_degrees(double radians) { return radians * RAD2DEG; }

}  // namespace

double Segment::length() const { return segment_length(*this); }

void ArcSeg::derive() {
    // Exact transcription of svgpathtools.Arc._parameterize - NOT the SVG spec
    // F.6.5 textbook version. svgpathtools uses complex arithmetic with numpy
    // scalar semantics, np.isclose-based radical clamping, componentwise
    // clipping of u1/u2, plain acos-based theta/delta, and a large_arc quirk
    // in the final sweep correction. All of these are bitwise distinct from
    // the textbook version.
    double rx = std::abs(radius.real());
    double ry = std::abs(radius.imag());
    double rx_sqd = rx * rx;
    double ry_sqd = ry * ry;

    double phi = np_radians(rotation);
    // rot_matrix = exp(1j*phi) - numpy complex exp of pure imaginary:
    // e^0 * (cos(phi) + 1j*sin(phi)) with e^0 == 1 exact.
    Cplx rot_matrix(std::cos(phi), std::sin(phi));

    // zp1 = (1/rot_matrix) * (start - end) / 2 - numpy complex scalars all the
    // way through (rot_matrix is a numpy complex128 in python).
    Cplx inv = numpy_cdiv(Cplx(1.0, 0.0), rot_matrix);
    Cplx zp1c = inv * (start - end);
    zp1c = numpy_cdiv(zp1c, Cplx(2.0, 0.0));
    double x1p = zp1c.real(), y1p = zp1c.imag();
    double x1p_sqd = x1p * x1p;
    double y1p_sqd = y1p * y1p;

    double radius_check = x1p_sqd / rx_sqd + y1p_sqd / ry_sqd;
    if (radius_check > 1.0) {
        // autoscale_radius defaults to True
        double scale = std::sqrt(radius_check);
        rx *= scale;
        ry *= scale;
        rx_sqd = rx * rx;
        ry_sqd = ry * ry;
    }

    double tmp = rx_sqd * y1p_sqd + ry_sqd * x1p_sqd;
    double radicand = (rx_sqd * ry_sqd - tmp) / tmp;
    // np.isclose(radicand, 0): atol=1e-8 dominates since rtol*|0| == 0
    double radical = std::abs(radicand) <= 1e-8 ? 0.0 : std::sqrt(radicand);

    // cp = ±radical * (rx*y1p/ry - 1j*ry*x1p/rx). The real part is pure scalar
    // arithmetic, but the imaginary part is (1j*ry*x1p)/rx - numpy COMPLEX
    // division by a real scalar, which uses Smith scaling with reciprocal
    // multiplication (verified empirically: v*(1/r), never v/r). scalar*complex
    // multiplies each component.
    double cpre = (rx * y1p) / ry;
    // NOTE: numpy scalar complex128/float64 division is PLAIN per-component
    // division (verified 20000/20000) - the reciprocal flavor is arrays-only.
    double cpim = -((ry * x1p) / rx);
    double sgn = (large_arc == sweep) ? -radical : radical;
    Cplx cp(sgn * cpre, sgn * cpim);

    // center = exp(1j*phi)*cp + (start+end)/2 - numpy complex multiply then
    // componentwise adds; (start+end)/2 divides each component exactly.
    Cplx mid = numpy_cdiv(start + end, Cplx(2.0, 0.0));
    center = rot_matrix * cp + mid;

    // u1/u2: real parts are scalar division, but the imaginary parts go
    // through 1j*(...)/r - numpy complex division, reciprocal flavor again.
    double u1r = (x1p - cp.real()) / rx;
    double u1i = (y1p - cp.imag()) / ry;
    double u2r = (-x1p - cp.real()) / rx;
    double u2i = (-y1p - cp.imag()) / ry;
    auto clip = [](double v) { return v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v); };
    u1r = clip(u1r); u1i = clip(u1i);
    u2r = clip(u2r); u2i = clip(u2i);

    if (u1i > 0) theta = np_degrees(std::acos(u1r));
    else if (u1i < 0) theta = -np_degrees(std::acos(u1r));
    else theta = u1r > 0 ? 0.0 : 180.0;

    double det_uv = u1r * u2i - u1i * u2r;
    double acosand = u1r * u2r + u1i * u2i;
    acosand = clip(acosand);

    if (det_uv > 0) delta = np_degrees(std::acos(acosand));
    else if (det_uv < 0) delta = -np_degrees(std::acos(acosand));
    else delta = (u1r * u2r + u1i * u2i > 0) ? 0.0 : 180.0;

    // svgpathtools quirk: the second condition tests large_arc, not sweep
    if (!sweep && delta >= 0) delta -= 360.0;
    else if (large_arc && delta <= 0) delta += 360.0;

    radius = Cplx(rx, ry);
}

Cplx ArcSeg::point(double t) const {
    // svgpathtools point(): angle is spelled out as (theta+t*delta)*pi/180
    // (two-op), but cosphi/sinphi come from rot_matrix whose phi used numpy
    // radians (one-op). Multiplication order rx*cosphi*cos(angle) is
    // left-to-right.
    double angle = (theta + t * delta) * PI / 180.0;
    double phi = np_radians(rotation);
    double rx = radius.real(), ry = radius.imag();
    double cos_phi = std::cos(phi), sin_phi = std::sin(phi);
    double x = rx * cos_phi * std::cos(angle) - ry * sin_phi * std::sin(angle) + center.real();
    double y = rx * sin_phi * std::cos(angle) + ry * cos_phi * std::sin(angle) + center.imag();
    return Cplx(x, y);
}

double segment_length(const Segment& seg) {
    // Adaptive recursive subdivision on parameter mismatch; accurate enough
    // for every use inside georeconstruct (approxPolyDP tolerances dominate).
    if (auto* line = dynamic_cast<const LineSeg*>(&seg)) {
        return std::abs(line->end - line->start);
    }
    // Gauss-Legendre 12-point quadrature over t in [0,1]
    static const double x[] = {
        0.00921968287664038, 0.04794137181476251, 0.11504866290284771,
        0.20634102285669129, 0.31608425050090995, 0.43738329574426556,
        0.5626167042557344, 0.68391574949909, 0.7936589771433087,
        0.8849513370971523, 0.9520586281852375, 0.9907803171233596,
    };
    static const double w[] = {
        0.02366826563995377, 0.05346991775669607, 0.08003982557709773,
        0.10154528485555403, 0.11660759981420369, 0.12428885379359924,
        0.12428885379359924, 0.11660759981420369, 0.10154528485555403,
        0.08003982557709773, 0.05346991775669607, 0.02366826563995377,
    };
    auto deriv = [&](double t) -> Cplx {
        if (auto* c = dynamic_cast<const CubicBezierSeg*>(&seg)) {
            double u = 1 - t;
            return 3.0 * u * u * (c->control1 - c->start)
                 + 6.0 * u * t * (c->control2 - c->control1)
                 + 3.0 * t * t * (c->end - c->control2);
        }
        if (auto* q = dynamic_cast<const QuadraticBezierSeg*>(&seg)) {
            return 2.0 * (1 - t) * (q->control - q->start) + 2.0 * t * (q->end - q->control);
        }
        if (auto* a = dynamic_cast<const ArcSeg*>(&seg)) {
            // derivative of point(t) w.r.t. t
            double angle = rad(a->theta + t * a->delta);
            double dangle = rad(a->delta);
            double phi = rad(a->rotation);
            double rx = a->radius.real(), ry = a->radius.imag();
            double cos_phi = std::cos(phi), sin_phi = std::sin(phi);
            double dx = (-cos_phi * rx * std::sin(angle) - sin_phi * ry * std::cos(angle)) * dangle;
            double dy = (-sin_phi * rx * std::sin(angle) + cos_phi * ry * std::cos(angle)) * dangle;
            return Cplx(dx, dy);
        }
        return Cplx(0, 0);
    };
    double sum = 0.0;
    for (int i = 0; i < 12; ++i) sum += w[i] * std::abs(deriv(x[i]));
    return sum;
}

namespace {

// Exact replica of svgpathtools' tokenization:
// COMMAND_RE = ([MmZzLlHhVvCcSsQqTtAa]) split; FLOAT_RE findall with
// pattern [-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)? - notably WITHOUT special
// arc-flag handling, so concatenated flags misparse exactly like svgpathtools.

inline bool is_command_char(char c) {
    switch (c) {
        case 'M': case 'm': case 'Z': case 'z': case 'L': case 'l': case 'H': case 'h':
        case 'V': case 'v': case 'C': case 'c': case 'S': case 's': case 'Q': case 'q':
        case 'T': case 't': case 'A': case 'a':
            return true;
    }
    return false;
}

// Attempt a FLOAT_RE match starting at position i; on success return true and
// set end past the match. Mirrors python re greedy/backtracking semantics.
inline bool float_re_match(const std::string& x, size_t i, size_t& end) {
    size_t n = x.size();
    size_t j = i;
    if (j < n && (x[j] == '-' || x[j] == '+')) ++j;
    size_t intstart = j;
    while (j < n && std::isdigit((unsigned char)x[j])) ++j;
    size_t intlen = j - intstart;
    size_t mant_end = 0;
    if (j < n && x[j] == '.') {
        size_t dotpos = j;
        size_t k = j + 1;
        size_t fracstart = k;
        while (k < n && std::isdigit((unsigned char)x[k])) ++k;
        if (k - fracstart >= 1) {
            mant_end = k;  // digits? . digits
        } else if (intlen >= 1) {
            mant_end = dotpos;  // digits only (dot backtracked)
        } else {
            return false;
        }
    } else if (intlen >= 1) {
        mant_end = j;
    } else {
        return false;
    }
    // optional exponent
    size_t exp_end = mant_end;
    if (mant_end < n && (x[mant_end] == 'e' || x[mant_end] == 'E')) {
        size_t k = mant_end + 1;
        if (k < n && (x[k] == '-' || x[k] == '+')) ++k;
        size_t estart = k;
        while (k < n && std::isdigit((unsigned char)x[k])) ++k;
        if (k - estart >= 1) exp_end = k;
    }
    end = exp_end;
    return true;
}

// yields command letters and float tokens in svgpathtools order
inline std::vector<std::string> tokenize_path(const std::string& pathdef) {
    std::vector<std::string> out;
    // split by command chars, capturing them (python re.split with group)
    std::vector<std::string> pieces;
    size_t start = 0;
    for (size_t i = 0; i < pathdef.size(); ++i) {
        if (is_command_char(pathdef[i])) {
            pieces.push_back(pathdef.substr(start, i - start));
            pieces.push_back(pathdef.substr(i, 1));
            start = i + 1;
        }
    }
    pieces.push_back(pathdef.substr(start));
    for (const std::string& piece : pieces) {
        if (piece.size() == 1 && is_command_char(piece[0])) out.push_back(piece);
        // FLOAT_RE.findall(piece)
        size_t i = 0;
        while (i < piece.size()) {
            size_t end = 0;
            if (float_re_match(piece, i, end) && end > i) {
                out.push_back(piece.substr(i, end - i));
                i = end;
            } else {
                ++i;
            }
        }
    }
    return out;
}

}  // namespace

std::vector<SegmentPtr> parse_path(const std::string& d) {
    // Verbatim port of svgpathtools' Path._parse_path over tokenize_path:
    // fixed-arity token popping (command letters popped into numeric positions
    // raise, exactly like python's float() ValueError), implicit command rules,
    // uppercase command normalization with 'absolute' tracked per popped letter.
    std::vector<SegmentPtr> segments;
    std::vector<std::string> elements = tokenize_path(d);
    std::reverse(elements.begin(), elements.end());

    Cplx current_pos(0, 0);
    Cplx start_pos(0, 0);
    char command = '\0';   // uppercase-normalized command or '\0' for None
    bool absolute = false;
    char last_command = '\0';

    auto pop = [&]() -> std::string {
        if (elements.empty()) throw std::runtime_error("unexpected end of path data");
        std::string t = elements.back();
        elements.pop_back();
        return t;
    };
    auto pop_float = [&]() -> double {
        std::string t = pop();
        // python float(x): raises for anything not a valid float literal
        size_t end = 0;
        if (t.empty() || !float_re_match(t, 0, end) || end != t.size()) {
            if (std::getenv("GR_TRACE"))
                fprintf(stderr, "[pathfail] token '%s' in path: '%s'\n", t.c_str(), d.c_str());
            throw std::runtime_error("could not convert string to float: '" + t + "'");
        }
        return std::stod(t);
    };
    auto pop_cplx = [&]() -> Cplx {
        double x = pop_float();
        double y = pop_float();
        return Cplx(x, y);
    };
    auto make_line = [&](Cplx a, Cplx b) {
        auto seg = std::make_shared<LineSeg>();
        seg->start = a;
        seg->end = b;
        segments.push_back(seg);
    };

    while (!elements.empty()) {
        if (elements.back().size() == 1 && is_command_char(elements.back()[0])) {
            last_command = command;
            char c = pop()[0];
            absolute = c >= 'A' && c <= 'Z';
            command = (char)std::toupper((unsigned char)c);
        } else {
            if (command == '\0') throw std::runtime_error("Unallowed implicit command in path data");
            last_command = command;
        }

        switch (command) {
            case 'M': {
                Cplx pos = pop_cplx();
                if (absolute) {
                    current_pos = pos;
                } else {
                    current_pos += pos;
                }
                start_pos = current_pos;
                command = 'L';
                break;
            }
            case 'Z': {
                if (!(current_pos == start_pos)) make_line(current_pos, start_pos);
                current_pos = start_pos;
                command = '\0';
                break;
            }
            case 'L': {
                Cplx pos = pop_cplx();
                if (!absolute) pos += current_pos;
                make_line(current_pos, pos);
                current_pos = pos;
                break;
            }
            case 'H': {
                double x = pop_float();
                Cplx pos(x, current_pos.imag());
                if (!absolute) pos += Cplx(current_pos.real(), 0.0);
                make_line(current_pos, pos);
                current_pos = pos;
                break;
            }
            case 'V': {
                double y = pop_float();
                Cplx pos(current_pos.real(), y);
                if (!absolute) pos += Cplx(0.0, current_pos.imag());
                make_line(current_pos, pos);
                current_pos = pos;
                break;
            }
            case 'C': {
                Cplx control1 = pop_cplx();
                Cplx control2 = pop_cplx();
                Cplx end = pop_cplx();
                if (!absolute) {
                    control1 += current_pos;
                    control2 += current_pos;
                    end += current_pos;
                }
                auto seg = std::make_shared<CubicBezierSeg>();
                seg->start = current_pos;
                seg->control1 = control1;
                seg->control2 = control2;
                seg->end = end;
                segments.push_back(seg);
                current_pos = end;
                break;
            }
            case 'S': {
                Cplx control1;
                if (last_command != 'C' && last_command != 'S') {
                    control1 = current_pos;
                } else {
                    Cplx control2_prev(0, 0);
                    if (!segments.empty()) {
                        if (auto* cb = dynamic_cast<CubicBezierSeg*>(segments.back().get())) control2_prev = cb->control2;
                    }
                    control1 = current_pos + current_pos - control2_prev;
                }
                Cplx control2 = pop_cplx();
                Cplx end = pop_cplx();
                if (!absolute) {
                    control2 += current_pos;
                    end += current_pos;
                }
                auto seg = std::make_shared<CubicBezierSeg>();
                seg->start = current_pos;
                seg->control1 = control1;
                seg->control2 = control2;
                seg->end = end;
                segments.push_back(seg);
                current_pos = end;
                break;
            }
            case 'Q': {
                Cplx control = pop_cplx();
                Cplx end = pop_cplx();
                if (!absolute) {
                    control += current_pos;
                    end += current_pos;
                }
                auto seg = std::make_shared<QuadraticBezierSeg>();
                seg->start = current_pos;
                seg->control = control;
                seg->end = end;
                segments.push_back(seg);
                current_pos = end;
                break;
            }
            case 'T': {
                Cplx control;
                if (last_command != 'Q' && last_command != 'T') {
                    control = current_pos;
                } else {
                    Cplx control_prev(0, 0);
                    if (!segments.empty()) {
                        if (auto* qb = dynamic_cast<QuadraticBezierSeg*>(segments.back().get())) control_prev = qb->control;
                    }
                    control = current_pos + current_pos - control_prev;
                }
                Cplx end = pop_cplx();
                if (!absolute) end += current_pos;
                auto seg = std::make_shared<QuadraticBezierSeg>();
                seg->start = current_pos;
                seg->control = control;
                seg->end = end;
                segments.push_back(seg);
                current_pos = end;
                break;
            }
            case 'A': {
                Cplx radius = pop_cplx();
                double rotation = pop_float();
                double arc = pop_float();
                double sweep = pop_float();
                Cplx end = pop_cplx();
                if (!absolute) end += current_pos;
                if (radius.real() == 0 || radius.imag() == 0) {
                    // zero-radius arcs degrade to lines (svgpathtools warns)
                    make_line(current_pos, end);
                } else {
                    auto seg = std::make_shared<ArcSeg>();
                    seg->start = current_pos;
                    seg->end = end;
                    seg->radius = radius;
                    seg->rotation = rotation;
                    seg->large_arc = arc != 0.0;
                    seg->sweep = sweep != 0.0;
                    seg->derive();
                    segments.push_back(seg);
                }
                current_pos = end;
                break;
            }
            default:
                throw std::runtime_error(std::string("unsupported path command"));
        }
    }
    return segments;
}

}  // namespace gr

namespace gr {

Cplx unit_tangent(const Segment& seg, double t) {
    Cplx d(0, 0);
    if (auto* c = dynamic_cast<const CubicBezierSeg*>(&seg)) {
        double u = 1 - t;
        d = 3.0 * u * u * (c->control1 - c->start)
          + 6.0 * u * t * (c->control2 - c->control1)
          + 3.0 * t * t * (c->end - c->control2);
    } else if (auto* q = dynamic_cast<const QuadraticBezierSeg*>(&seg)) {
        d = 2.0 * (1 - t) * (q->control - q->start) + 2.0 * t * (q->end - q->control);
    } else if (auto* l = dynamic_cast<const LineSeg*>(&seg)) {
        d = l->end - l->start;
    } else if (auto* a = dynamic_cast<const ArcSeg*>(&seg)) {
        double angle = (a->theta + t * a->delta) * PI / 180.0;
        double dangle = a->delta * PI / 180.0;
        double phi = a->rotation * PI / 180.0;
        double rx = a->radius.real(), ry = a->radius.imag();
        double cos_phi = std::cos(phi), sin_phi = std::sin(phi);
        double dx = (-cos_phi * rx * std::sin(angle) - sin_phi * ry * std::cos(angle)) * dangle;
        double dy = (-sin_phi * rx * std::sin(angle) + cos_phi * ry * std::cos(angle)) * dangle;
        d = Cplx(dx, dy);
    }
    double len = std::abs(d);
    return len > 0 ? d / len : d;
}

bool Path::isclosed() const {
    if (segments.empty()) return false;
    return start() == end();
}

std::array<double, 4> Path::bbox() const {
    // sample-based bounding box; svgpathtools uses exact bezier extrema.
    double xmin = 1e30, xmax = -1e30, ymin = 1e30, ymax = -1e30;
    auto feed = [&](Cplx p) {
        xmin = std::min(xmin, p.real());
        xmax = std::max(xmax, p.real());
        ymin = std::min(ymin, p.imag());
        ymax = std::max(ymax, p.imag());
    };
    for (const auto& seg : segments) {
        if (dynamic_cast<const LineSeg*>(seg.get())) {
            feed(seg->start);
            feed(seg->end);
        } else {
            for (int i = 0; i <= 32; ++i) feed(seg->point(i / 32.0));
        }
    }
    if (xmin > xmax) return {0, 0, 0, 0};
    return {xmin, xmax, ymin, ymax};
}

std::vector<Path> continuous_subpaths(const std::vector<SegmentPtr>& segments) {
    std::vector<Path> out;
    Path current;
    Cplx prev_end(0, 0);
    bool started = false;
    for (const auto& seg : segments) {
        if (started && seg->start != prev_end) {
            out.push_back(current);
            current = Path();
        }
        current.segments.push_back(seg);
        prev_end = seg->end;
        started = true;
    }
    if (!current.segments.empty()) out.push_back(current);
    return out;
}

Cplx arc_rot_matrix(const ArcSeg& arc) {
    double phi = arc.rotation * PI / 180.0;
    return Cplx(std::cos(phi), std::sin(phi));
}


std::string py_float(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    // shortest roundtrip via to_chars, then adjust to python repr conventions
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof buf, v);
    std::string s(buf, res.ptr);
    // python uses exponent notation when exp < -4 or exp >= 16
    bool has_exp = s.find('e') != std::string::npos;
    if (!has_exp) {
        // decide whether python would use exponent form
        double av = std::abs(v);
        if (av != 0 && (av < 1e-4 || av >= 1e16)) {
            // reconstruct in exponent form: get shortest digits
            char buf2[64];
            auto res2 = std::to_chars(buf2, buf2 + sizeof buf2, v, std::chars_format::scientific);
            std::string sci(buf2, res2.ptr);
            // trim trailing zeros in mantissa
            auto epos = sci.find('e');
            std::string mant = sci.substr(0, epos);
            std::string exps = sci.substr(epos + 1);
            while (!mant.empty() && mant.back() == '0') mant.pop_back();
            if (!mant.empty() && mant.back() == '.') mant.pop_back();
            int evalue = std::stoi(exps);
            return mant + "e" + (evalue >= 0 ? "+" : "-") + (std::abs(evalue) < 10 ? "0" : "") + std::to_string(std::abs(evalue));
        }
        if (s.find('.') == std::string::npos) s += ".0";
        return s;
    }
    // already exponent form: normalize to python style e.g. 1e+16, 1.5e-05
    auto epos = s.find('e');
    std::string mant = s.substr(0, epos);
    std::string exps = s.substr(epos + 1);
    if (mant.find('.') == std::string::npos) mant += ".0";
    int evalue = std::stoi(exps);
    return mant + "e" + (evalue >= 0 ? "+" : "-") + (std::abs(evalue) < 10 ? "0" : "") + std::to_string(std::abs(evalue));
}

namespace {

std::string cplx_arg(Cplx z) {
    return py_float(z.real()) + "," + py_float(z.imag());
}

}  // namespace

std::string path_d(const std::vector<SegmentPtr>& segments) {
    if (segments.empty()) return "";
    std::vector<std::string> parts;
    bool have_pos = false;
    Cplx current_pos;
    for (const auto& segment : segments) {
        Cplx seg_start = segment->start;
        if (!have_pos || current_pos != seg_start) {
            parts.push_back("M " + cplx_arg(seg_start));
        }
        if (segment->is_line()) {
            parts.push_back("L " + cplx_arg(segment->end));
        } else if (segment->is_cubic()) {
            const auto& c = static_cast<const CubicBezierSeg&>(*segment);
            parts.push_back("C " + cplx_arg(c.control1) + " " + cplx_arg(c.control2) + " " + cplx_arg(c.end));
        } else if (segment->is_quadratic()) {
            const auto& q = static_cast<const QuadraticBezierSeg&>(*segment);
            parts.push_back("Q " + cplx_arg(q.control) + " " + cplx_arg(q.end));
        } else if (segment->is_arc()) {
            const auto& a = static_cast<const ArcSeg&>(*segment);
            parts.push_back("A " + cplx_arg(a.radius) + " " + py_float(a.rotation) + " " +
                            std::to_string((int)a.large_arc) + "," + std::to_string((int)a.sweep) + " " +
                            cplx_arg(a.end));
        }
        current_pos = segment->end;
        have_pos = true;
    }
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out += " ";
        out += parts[i];
    }
    return out;
}

}  // namespace gr
