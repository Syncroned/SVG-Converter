// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// path.py - the path data interpreter (vertices/marker tracking omitted:
// they do not affect cairo output)

bool is_path_letter(char c) { return strchr(PATH_LETTERS, c) != nullptr; }

// split off first whitespace-separated token; python: (string + ' ').split(' ', 1)
std::pair<std::string, std::string> split_first(const std::string& s) {
    std::string padded = s + " ";
    size_t sp = padded.find(' ');
    return {padded.substr(0, sp), padded.substr(sp + 1)};
}

void draw_path(Surface& surface, Node& node) {
    std::string string = node.get("d", "");

    for (const char* p = PATH_LETTERS; *p; p++) {
        std::string rep;
        rep += ' ';
        rep += *p;
        rep += ' ';
        std::string out;
        size_t pos = 0;
        while (pos < string.size()) {
            size_t f = string.find(*p, pos);
            if (f == std::string::npos) {
                out += string.substr(pos);
                break;
            }
            out += string.substr(pos, f - pos);
            out += rep;
            pos = f + 1;
        }
        string = out;
    }

    char last_letter = 0;
    bool have_last = false;
    string = normalize(string);

    double cx = 0, cy = 0;
    if (ca::api().has_current_point(surface.ctx)) {
        ca::api().get_current_point(surface.ctx, &cx, &cy);
    } else {
        ca::api().move_to(surface.ctx, 0, 0);
        cx = 0;
        cy = 0;
    }

    char letter = 0;
    bool first_path_point_set = false;
    double first_x = 0, first_y = 0;

    // for s/S smooth curve state
    double px1 = 0, py1 = 0, px2 = 0, py2 = 0, px3 = 0, py3 = 0;

    while (!string.empty()) {
        string = strip(string);
        if (string.empty()) break;
        // if first token is a letter
        std::string first_tok = split_first(string).first;
        if (first_tok.size() == 1 && is_path_letter(first_tok[0])) {
            auto pr = split_first(string);
            letter = pr.first[0];
            string = pr.second;
            if ((!have_last || last_letter == 'z' || last_letter == 'Z') && letter != 'm' && letter != 'M') {
                first_path_point_set = true;
                first_x = cx;
                first_y = cy;
            }
        } else if (letter == 'M') {
            letter = 'L';
        } else if (letter == 'm') {
            letter = 'l';
        }

        if (!have_last || last_letter == 'm' || last_letter == 'M' || last_letter == 'z' || last_letter == 'Z') {
            first_path_point_set = false;
        }
        if (letter != 0 && letter != 'm' && letter != 'M' && letter != 'z' && letter != 'Z' && !first_path_point_set) {
            first_path_point_set = true;
            first_x = cx;
            first_y = cy;
        }

        if (letter == 'a' || letter == 'A') {
            ca::api().set_tolerance(surface.ctx, 0.00001);
            double x1 = cx, y1 = cy;
            double rx, ry;
            size_t consumed;
            if (!parse_point(&surface, string, rx, ry, consumed)) break;
            string = string.substr(consumed);
            auto pr = split_first(string);
            double rotation = std::stod(pr.first) * (PI / 180);
            string = strip(pr.second);

            int large = string.empty() ? 0 : string[0] - '0';
            string = strip(string.substr(1));
            int sweep = string.empty() ? 0 : string[0] - '0';
            string = strip(string.substr(1));

            double x3, y3;
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);

            if ((large != 0 && large != 1) || (sweep != 0 && sweep != 1)) {
                last_letter = letter;
                have_last = true;
                continue;
            }
            bool blarge = large != 0, bsweep = sweep != 0;

            if (letter == 'A') {
                x3 -= x1;
                y3 -= y1;
            }

            if (!rx || !ry) {
                std::string next_letter;
                if (!string.empty() && !is_path_letter(string[0])) {
                    next_letter = std::string(1, letter) + " ";
                }
                char buf[64];
                snprintf(buf, sizeof(buf), "l %.17g %.17g %s", x3, y3, next_letter.c_str());
                // python uses repr-ish formatting via f-string: str(float)
                // actually: f'l {x3} {y3} {next_letter}{string}' - str() formatting.
                // numerical values are reparsed immediately so exact digits don't matter.
                string = std::string(buf) + string;
                last_letter = letter;
                have_last = true;
                continue;
            }

            double radii_ratio = ry / rx;

            auto [xe0, ye0] = rotate_point(x3, y3, -rotation);
            double xe = xe0, ye = ye0 / radii_ratio;

            double angle = point_angle(0, 0, xe, ye);
            xe = py_hypot2(xe, ye);
            ye = 0;

            rx = std::max(rx, xe / 2);

            double xc = xe / 2;
            double yc = std::pow(rx * rx - xc * xc, 0.5);

            if (!(blarge != bsweep)) yc = -yc;

            auto [xe2, ye2] = rotate_point(xe, 0, angle);
            auto [xc2, yc2] = rotate_point(xc, yc, angle);
            xe = xe2; ye = ye2; xc = xc2; yc = yc2;

            double angle1 = point_angle(xc, yc, 0, 0);
            double angle2 = point_angle(xc, yc, xe, ye);

            ca::api().save(surface.ctx);
            ca::api().translate(surface.ctx, x1, y1);
            ca::api().rotate(surface.ctx, rotation);
            ca::api().scale(surface.ctx, 1, radii_ratio);
            if (bsweep)
                ca::api().arc(surface.ctx, xc, yc, rx, angle1, angle2);
            else
                ca::api().arc_negative(surface.ctx, xc, yc, rx, angle1, angle2);
            ca::api().restore(surface.ctx);
            cx += x3;
            cy += y3;
        } else if (letter == 'c') {
            double x = cx, y = cy;
            double x1, y1, x2, y2, x3, y3;
            size_t consumed;
            if (!parse_point(&surface, string, x1, y1, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x2, y2, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            ca::api().rel_curve_to(surface.ctx, x1, y1, x2, y2, x3, y3);
            cx += x3;
            cy += y3;
            px1 = x1 + x; py1 = y1 + y;
            px2 = x2 + x; py2 = y2 + y;
            px3 = x3 + x; py3 = y3 + y;
        } else if (letter == 'C') {
            double x1, y1, x2, y2, x3, y3;
            size_t consumed;
            if (!parse_point(&surface, string, x1, y1, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x2, y2, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            ca::api().curve_to(surface.ctx, x1, y1, x2, y2, x3, y3);
            cx = x3;
            cy = y3;
            px1 = x1; py1 = y1;
            px2 = x2; py2 = y2;
            px3 = x3; py3 = y3;
        } else if (letter == 'h') {
            auto pr = split_first(string);
            double x = size(surface, pr.first, 'x');
            string = pr.second;
            ca::api().rel_line_to(surface.ctx, x, 0);
            cx += x;
        } else if (letter == 'H') {
            auto pr = split_first(string);
            double x = size(surface, pr.first, 'x');
            string = pr.second;
            ca::api().line_to(surface.ctx, x, cy);
            cx = x;
        } else if (letter == 'l') {
            double x, y;
            size_t consumed;
            if (!parse_point(&surface, string, x, y, consumed)) break;
            string = string.substr(consumed);
            ca::api().rel_line_to(surface.ctx, x, y);
            cx += x;
            cy += y;
        } else if (letter == 'L') {
            double x, y;
            size_t consumed;
            if (!parse_point(&surface, string, x, y, consumed)) break;
            string = string.substr(consumed);
            ca::api().line_to(surface.ctx, x, y);
            cx = x;
            cy = y;
        } else if (letter == 'm') {
            double x, y;
            size_t consumed;
            if (!parse_point(&surface, string, x, y, consumed)) break;
            string = string.substr(consumed);
            ca::api().rel_move_to(surface.ctx, x, y);
            cx += x;
            cy += y;
        } else if (letter == 'M') {
            double x, y;
            size_t consumed;
            if (!parse_point(&surface, string, x, y, consumed)) break;
            string = string.substr(consumed);
            ca::api().move_to(surface.ctx, x, y);
            cx = x;
            cy = y;
        } else if (letter == 'q') {
            double x1 = 0, y1 = 0;
            double x2, y2, x3, y3;
            size_t consumed;
            if (!parse_point(&surface, string, x2, y2, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            double xq1, yq1, xq2, yq2;
            quadratic_points(x1, y1, x2, y2, x3, y3, xq1, yq1, xq2, yq2);
            ca::api().rel_curve_to(surface.ctx, xq1, yq1, xq2, yq2, x3, y3);
            cx += x3;
            cy += y3;
            px1 = x1; py1 = y1;
            px2 = x2; py2 = y2;
            px3 = x3; py3 = y3;
        } else if (letter == 'Q') {
            double x1 = cx, y1 = cy;
            double x2, y2, x3, y3;
            size_t consumed;
            if (!parse_point(&surface, string, x2, y2, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            double xq1, yq1, xq2, yq2;
            quadratic_points(x1, y1, x2, y2, x3, y3, xq1, yq1, xq2, yq2);
            ca::api().curve_to(surface.ctx, xq1, yq1, xq2, yq2, x3, y3);
            cx = x3;
            cy = y3;
            px1 = x1; py1 = y1;
            px2 = x2; py2 = y2;
            px3 = x3; py3 = y3;
        } else if (letter == 's') {
            double x = cx, y = cy;
            double x1 = (strchr("csCS", last_letter) && have_last) ? px3 - px2 : 0;
            double y1 = (strchr("csCS", last_letter) && have_last) ? py3 - py2 : 0;
            double x2, y2, x3, y3;
            size_t consumed;
            if (!parse_point(&surface, string, x2, y2, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            ca::api().rel_curve_to(surface.ctx, x1, y1, x2, y2, x3, y3);
            cx += x3;
            cy += y3;
            px1 = x1 + x; py1 = y1 + y;
            px2 = x2 + x; py2 = y2 + y;
            px3 = x3 + x; py3 = y3 + y;
        } else if (letter == 'S') {
            double x = cx, y = cy;
            double x1 = (strchr("csCS", last_letter) && have_last) ? px3 + (px3 - px2) : x;
            double y1 = (strchr("csCS", last_letter) && have_last) ? py3 + (py3 - py2) : y;
            double x2, y2, x3, y3;
            size_t consumed;
            if (!parse_point(&surface, string, x2, y2, consumed)) break;
            string = string.substr(consumed);
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            ca::api().curve_to(surface.ctx, x1, y1, x2, y2, x3, y3);
            cx = x3;
            cy = y3;
            px1 = x1; py1 = y1;
            px2 = x2; py2 = y2;
            px3 = x3; py3 = y3;
        } else if (letter == 't') {
            double x2, y2, x3, y3;
            if (!have_last || !strchr("QqTt", last_letter)) {
                x2 = 0; y2 = 0; x3 = 0; y3 = 0;
            } else if (last_letter == 'Q' || last_letter == 'T') {
                x2 = px2 - px1;
                y2 = py2 - py1;
                x3 = px3 - px1;
                y3 = py3 - py1;
            } else {
                x2 = px2;
                y2 = py2;
                x3 = px3;
                y3 = py3;
            }
            x2 = x3 - x2;
            y2 = y3 - y2;
            double x1 = 0, y1 = 0;
            size_t consumed;
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            double xq1, yq1, xq2, yq2;
            quadratic_points(x1, y1, x2, y2, x3, y3, xq1, yq1, xq2, yq2);
            ca::api().rel_curve_to(surface.ctx, xq1, yq1, xq2, yq2, x3, y3);
            cx += x3;
            cy += y3;
        } else if (letter == 'T') {
            double abs_x = cx, abs_y = cy;
            double x2, y2, x3, y3;
            if (!have_last || !strchr("QqTt", last_letter)) {
                x2 = abs_x; y2 = abs_y; x3 = abs_x; y3 = abs_y;
            } else if (last_letter == 'q' || last_letter == 't') {
                x2 = px2 + abs_x;
                y2 = py2 + abs_y;
                x3 = px3 + abs_x;
                y3 = py3 + abs_y;
            } else {
                x2 = px2;
                y2 = py2;
                x3 = px3;
                y3 = py3;
            }
            x2 = abs_x + (x3 - x2);
            y2 = abs_y + (y3 - y2);
            double x1 = abs_x, y1 = abs_y;
            size_t consumed;
            if (!parse_point(&surface, string, x3, y3, consumed)) break;
            string = string.substr(consumed);
            double xq1, yq1, xq2, yq2;
            quadratic_points(x1, y1, x2, y2, x3, y3, xq1, yq1, xq2, yq2);
            ca::api().curve_to(surface.ctx, xq1, yq1, xq2, yq2, x3, y3);
            cx = x3;
            cy = y3;
            px1 = x1; py1 = y1;
            px2 = x2; py2 = y2;
            px3 = x3; py3 = y3;
        } else if (letter == 'v') {
            auto pr = split_first(string);
            double y = size(surface, pr.first, 'y');
            string = pr.second;
            ca::api().rel_line_to(surface.ctx, 0, y);
            cy += y;
        } else if (letter == 'V') {
            auto pr = split_first(string);
            double y = size(surface, pr.first, 'y');
            string = pr.second;
            ca::api().line_to(surface.ctx, cx, y);
            cy = y;
        } else if ((letter == 'z' || letter == 'Z') && first_path_point_set) {
            ca::api().close_path(surface.ctx);
            cx = first_x;
            cy = first_y;
        }

        string = strip(string);
        last_letter = letter;
        have_last = true;
    }
}

}  // namespace gr::cairosvg
