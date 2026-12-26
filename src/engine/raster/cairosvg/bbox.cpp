// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// bounding_box.py

constexpr double INF = std::numeric_limits<double>::infinity();

void extend_bbox(double bb[4], const std::vector<std::pair<double, double>>& points) {
    double minx = bb[0], miny = bb[1], width = bb[2], height = bb[3];
    double maxx = std::isinf(minx) ? -INF : minx + width;
    double maxy = std::isinf(miny) ? -INF : miny + height;
    for (auto& p : points) {
        minx = std::min(minx, p.first);
        miny = std::min(miny, p.second);
        maxx = std::max(maxx, p.first);
        maxy = std::max(maxy, p.second);
    }
    bb[0] = minx;
    bb[1] = miny;
    bb[2] = maxx - minx;
    bb[3] = maxy - miny;
}

double bb_angle(double bx, double by) {
    double tau = 2 * PI;
    return fmod(tau + copysign(acos(bx / py_hypot2(bx, by)), by), tau);
}

// bounding_box_elliptical_arc - exact port
void bb_elliptical_arc(double x1, double y1, double rx, double ry, double phi,
                              bool large, bool sweep, double x, double y, double out[4]) {
    rx = fabs(rx);
    ry = fabs(ry);
    if (rx == 0 || ry == 0) {
        out[0] = std::min(x, x1);
        out[1] = std::min(y, y1);
        out[2] = fabs(x - x1);
        out[3] = fabs(y - y1);
        return;
    }

    double x1prime = cos(phi) * (x1 - x) / 2 + sin(phi) * (y1 - y) / 2;
    double y1prime = -sin(phi) * (x1 - x) / 2 + cos(phi) * (y1 - y) / 2;

    double radicant = rx * rx * ry * ry - rx * rx * y1prime * y1prime - ry * ry * x1prime * x1prime;
    radicant /= rx * rx * y1prime * y1prime + ry * ry * x1prime * x1prime;
    double cxprime = 0, cyprime = 0;

    if (radicant < 0) {
        double ratio = rx / ry;
        radicant = y1prime * y1prime + x1prime * x1prime / (ratio * ratio);
        if (radicant < 0) {
            out[0] = std::min(x, x1);
            out[1] = std::min(y, y1);
            out[2] = fabs(x - x1);
            out[3] = fabs(y - y1);
            return;
        }
        ry = sqrt(radicant);
        rx = ratio * ry;
    } else {
        double factor = (large == sweep ? -1 : 1) * sqrt(radicant);
        cxprime = factor * rx * y1prime / ry;
        cyprime = -factor * ry * x1prime / rx;
    }

    double cx = cxprime * cos(phi) - cyprime * sin(phi) + (x1 + x) / 2;
    double cy = cxprime * sin(phi) + cyprime * cos(phi) + (y1 + y) / 2;

    double minx, maxx, miny, maxy, tminx, tmaxx, tminy, tmaxy;
    if (phi == 0 || phi == PI) {
        minx = cx - rx; tminx = bb_angle(-rx, 0);
        maxx = cx + rx; tmaxx = bb_angle(rx, 0);
        miny = cy - ry; tminy = bb_angle(0, -ry);
        maxy = cy + ry; tmaxy = bb_angle(0, ry);
    } else if (phi == PI / 2 || phi == 3 * PI / 2) {
        minx = cx - ry; tminx = bb_angle(-ry, 0);
        maxx = cx + ry; tmaxx = bb_angle(ry, 0);
        miny = cy - rx; tminy = bb_angle(0, -rx);
        maxy = cy + rx; tmaxy = bb_angle(0, rx);
    } else {
        tminx = -atan(ry * tan(phi) / rx);
        tmaxx = PI - atan(ry * tan(phi) / rx);
        minx = cx + rx * cos(tminx) * cos(phi) - ry * sin(tminx) * sin(phi);
        maxx = cx + rx * cos(tmaxx) * cos(phi) - ry * sin(tmaxx) * sin(phi);
        if (minx > maxx) {
            std::swap(minx, maxx);
            std::swap(tminx, tmaxx);
        }
        double tmp_y = cy + rx * cos(tminx) * sin(phi) + ry * sin(tminx) * cos(phi);
        tminx = bb_angle(minx - cx, tmp_y - cy);
        tmp_y = cy + rx * cos(tmaxx) * sin(phi) + ry * sin(tmaxx) * cos(phi);
        tmaxx = bb_angle(maxx - cx, tmp_y - cy);

        tminy = atan(ry / (tan(phi) * rx));
        tmaxy = atan(ry / (tan(phi) * rx)) + PI;
        miny = cy + rx * cos(tminy) * sin(phi) + ry * sin(tminy) * cos(phi);
        maxy = cy + rx * cos(tmaxy) * sin(phi) + ry * sin(tmaxy) * cos(phi);
        if (miny > maxy) {
            std::swap(miny, maxy);
            std::swap(tminy, tmaxy);
        }
        double tmp_x = cx + rx * cos(tminy) * cos(phi) - ry * sin(tminy) * sin(phi);
        tminy = bb_angle(tmp_x - cx, miny - cy);
        tmp_x = cx + rx * cos(tmaxy) * cos(phi) - ry * sin(tmaxy) * sin(phi);
        tmaxy = bb_angle(tmp_x - cx, maxy - cy);
    }

    double angle1 = bb_angle(x1 - cx, y1 - cy);
    double angle2 = bb_angle(x - cx, y - cy);

    if (!sweep) std::swap(angle1, angle2);

    bool other_arc = false;
    if (angle1 > angle2) {
        std::swap(angle1, angle2);
        other_arc = true;
    }

    if (other_arc == (angle1 <= tminx && tminx <= angle2)) minx = std::min(x, x1);
    if (other_arc == (angle1 <= tmaxx && tmaxx <= angle2)) maxx = std::max(x, x1);
    if (other_arc == (angle1 <= tminy && tminy <= angle2)) miny = std::min(y, y1);
    if (other_arc == (angle1 <= tmaxy && tmaxy <= angle2)) maxy = std::max(y, y1);

    out[0] = minx;
    out[1] = miny;
    out[2] = maxx - minx;
    out[3] = maxy - miny;
}

bool bbox_path(Surface& surface, Node& node, double bb[4]) {
    std::string path_data = node.get("d", "");
    for (const char* p = PATH_LETTERS; *p; p++) {
        std::string rep;
        rep += ' ';
        rep += *p;
        rep += ' ';
        std::string out;
        size_t pos = 0;
        while (pos < path_data.size()) {
            size_t f = path_data.find(*p, pos);
            if (f == std::string::npos) {
                out += path_data.substr(pos);
                break;
            }
            out += path_data.substr(pos, f - pos);
            out += rep;
            pos = f + 1;
        }
        path_data = out;
    }
    path_data = normalize(path_data);

    bb[0] = INF; bb[1] = INF; bb[2] = 0; bb[3] = 0;
    double previous_x = 0, previous_y = 0;
    char letter = 'M';

    while (!path_data.empty()) {
        path_data = strip(path_data);
        if (path_data.empty()) break;
        std::string tok0 = split_first(path_data).first;
        if (tok0.size() == 1 && is_path_letter(tok0[0])) {
            auto pr = split_first(path_data);
            letter = pr.first[0];
            path_data = pr.second;
        }

        if (letter == 'a' || letter == 'A') {
            double rx, ry;
            size_t consumed;
            if (!parse_point(nullptr, path_data, rx, ry, consumed)) break;
            path_data = path_data.substr(consumed);
            auto pr = split_first(path_data);
            double rotation = std::stod(pr.first) * (PI / 180);
            path_data = strip(pr.second);

            // crazy parser: consume digits for flags
            std::string large_s;
            while (true) {
                if (path_data.empty()) break;
                large_s += path_data[0];
                path_data = strip(path_data.substr(1));
                if (isdigit((unsigned char)large_s.back())) break;
            }
            std::string sweep_s;
            while (true) {
                if (path_data.empty()) break;
                sweep_s += path_data[0];
                path_data = strip(path_data.substr(1));
                if (isdigit((unsigned char)sweep_s.back())) break;
            }
            bool large = std::stoi(large_s) != 0;
            bool sweep = std::stoi(sweep_s) != 0;

            double x, y;
            if (!parse_point(nullptr, path_data, x, y, consumed)) break;
            path_data = path_data.substr(consumed);

            if (letter == 'a') {
                x += previous_x;
                y += previous_y;
            }

            double arc_bb[4];
            bb_elliptical_arc(previous_x, previous_y, rx, ry, rotation, large, sweep, x, y, arc_bb);
            double x1 = arc_bb[0], y1 = arc_bb[1];
            double x2 = x1 + arc_bb[2], y2 = y1 + arc_bb[3];
            extend_bbox(bb, {{x1, y1}, {x2, y2}});
            previous_x = x;
            previous_y = y;
        } else if (letter == 'c' || letter == 'C') {
            double x1, y1, x2, y2, x, y;
            size_t consumed;
            if (!parse_point(nullptr, path_data, x1, y1, consumed)) break;
            path_data = path_data.substr(consumed);
            if (!parse_point(nullptr, path_data, x2, y2, consumed)) break;
            path_data = path_data.substr(consumed);
            if (!parse_point(nullptr, path_data, x, y, consumed)) break;
            path_data = path_data.substr(consumed);
            if (letter == 'c') {
                x1 += previous_x; y1 += previous_y;
                x2 += previous_x; y2 += previous_y;
                x += previous_x; y += previous_y;
            }
            extend_bbox(bb, {{x1, y1}, {x2, y2}, {x, y}});
            previous_x = x;
            previous_y = y;
        } else if (letter == 'h' || letter == 'H') {
            auto pr = split_first(path_data);
            double x = size_numref_dummy(pr.first);
            path_data = pr.second;
            if (letter == 'h') x += previous_x;
            extend_bbox(bb, {{x, previous_y}});
            previous_x = x;
        } else if (strchr("lLmMtT", letter)) {
            double x, y;
            size_t consumed;
            if (!parse_point(nullptr, path_data, x, y, consumed)) break;
            path_data = path_data.substr(consumed);
            if (letter == 'l' || letter == 'm' || letter == 't') {
                x += previous_x;
                y += previous_y;
            }
            extend_bbox(bb, {{x, y}});
            previous_x = x;
            previous_y = y;
        } else if (strchr("qQsS", letter)) {
            double x1, y1, x, y;
            size_t consumed;
            if (!parse_point(nullptr, path_data, x1, y1, consumed)) break;
            path_data = path_data.substr(consumed);
            if (!parse_point(nullptr, path_data, x, y, consumed)) break;
            path_data = path_data.substr(consumed);
            if (letter == 'q' || letter == 's') {
                x1 += previous_x; y1 += previous_y;
                x += previous_x; y += previous_y;
            }
            extend_bbox(bb, {{x1, y1}, {x, y}});
            previous_x = x;
            previous_y = y;
        } else if (letter == 'v' || letter == 'V') {
            auto pr = split_first(path_data);
            double y = size_numref_dummy(pr.first);
            path_data = pr.second;
            if (letter == 'v') y += previous_y;
            extend_bbox(bb, {{previous_x, y}});
            previous_y = y;
        }
        path_data = strip(path_data);
    }
    return true;
}

bool calculate_bbox(Surface& surface, Node& node, double out[4]) {
    if (node.has_bbox) {
        memcpy(out, node.bbox, sizeof(node.bbox));
        return true;
    }
    double bb[4] = {INF, INF, 0, 0};
    bool handled = true;

    if (node.tag == "rect") {
        bb[0] = size(surface, node.get("x"), 'x');
        bb[1] = size(surface, node.get("y"), 'y');
        bb[2] = size(surface, node.get("width"), 'x');
        bb[3] = size(surface, node.get("height"), 'y');
    } else if (node.tag == "circle") {
        double cx = size(surface, node.get("cx"), 'x');
        double cy = size(surface, node.get("cy"), 'y');
        double r = size(surface, node.get("r"));
        bb[0] = cx - r; bb[1] = cy - r; bb[2] = 2 * r; bb[3] = 2 * r;
    } else if (node.tag == "ellipse") {
        double rx = size(surface, node.get("rx"), 'x');
        double ry = size(surface, node.get("ry"), 'y');
        double cx = size(surface, node.get("cx"), 'x');
        double cy = size(surface, node.get("cy"), 'y');
        bb[0] = cx - rx; bb[1] = cy - ry; bb[2] = 2 * rx; bb[3] = 2 * ry;
    } else if (node.tag == "line") {
        double x1 = size(surface, node.get("x1"), 'x');
        double y1 = size(surface, node.get("y1"), 'y');
        double x2 = size(surface, node.get("x2"), 'x');
        double y2 = size(surface, node.get("y2"), 'y');
        double x = std::min(x1, x2), y = std::min(y1, y2);
        bb[0] = x; bb[1] = y;
        bb[2] = std::max(x1, x2) - x;
        bb[3] = std::max(y1, y2) - y;
    } else if (node.tag == "polyline" || node.tag == "polygon") {
        std::string points = normalize(node.get("points", ""));
        std::vector<std::pair<double, double>> pts;
        while (!points.empty()) {
            double x, y;
            size_t consumed;
            if (!parse_point(&surface, points, x, y, consumed)) break;
            points = points.substr(consumed);
            pts.emplace_back(x, y);
        }
        if (!pts.empty()) extend_bbox(bb, pts);
    } else if (node.tag == "path") {
        bbox_path(surface, node, bb);
    } else if (node.tag == "g" || node.tag == "marker" || node.tag == "use" || node.tag == "svg" ||
               node.tag == "a" || node.tag == "switch" || node.tag == "symbol") {
        // group: combine children (python only lists g/use/marker - other tags
        // have no bbox method. 'use' resolves through Tree; we only support
        // internal references)
        if (node.tag == "use") {
            std::string href = node.get("href", "");
            if (href.empty()) href = node.get("{http://www.w3.org/1999/xlink}href", "");
            if (!href.empty() && href[0] == '#') {
                // find referenced node by id in document - handled by caller's tree index
                // unsupported here: treat as empty
            }
            handled = false;
        } else {
            for (auto& child : node.children) {
                double cb[4];
                if (calculate_bbox(surface, *child, cb)) {
                    if (!(std::isinf(cb[0] + cb[1]))) {
                        double minx = cb[0], miny = cb[1];
                        double maxx = cb[0] + cb[2], maxy = cb[1] + cb[3];
                        extend_bbox(bb, {{minx, miny}, {maxx, maxy}});
                    }
                }
            }
        }
    } else {
        handled = false;
    }

    if (!handled) return false;
    bool valid = !std::isinf(bb[0] + bb[1]);
    if (valid && bb[2] != 0 && bb[3] != 0) {
        node.has_bbox = true;
        memcpy(node.bbox, bb, sizeof(bb));
    }
    memcpy(out, bb, sizeof(bb));
    return true;
}

bool bbox_non_empty(const double bb[4]) {
    return !std::isinf(bb[0] + bb[1]) && bb[2] != 0 && bb[3] != 0;
}

}  // namespace gr::cairosvg
