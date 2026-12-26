// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// shapes.py

void shape_circle(Surface& surface, Node& node) {
    double r = size(surface, node.get("r"));
    if (!r) return;
    double cx = size(surface, node.get("cx"), 'x');
    double cy = size(surface, node.get("cy"), 'y');
    ca::api().new_sub_path(surface.ctx);
    ca::api().arc(surface.ctx, cx, cy, r, 0, 2 * PI);
    ca::api().close_path(surface.ctx);
}

void shape_ellipse(Surface& surface, Node& node) {
    double rx = size(surface, node.get("rx"), 'x');
    double ry = size(surface, node.get("ry"), 'y');
    if (!rx || !ry) return;
    double cx = size(surface, node.get("cx"), 'x');
    double cy = size(surface, node.get("cy"), 'y');
    double ratio = ry / rx;
    ca::api().new_sub_path(surface.ctx);
    ca::api().save(surface.ctx);
    ca::api().scale(surface.ctx, 1, ratio);
    ca::api().arc(surface.ctx, cx, cy / ratio, rx, 0, 2 * PI);
    ca::api().close_path(surface.ctx);
    ca::api().restore(surface.ctx);
}

void shape_line(Surface& surface, Node& node) {
    double x1 = size(surface, node.get("x1"), 'x');
    double y1 = size(surface, node.get("y1"), 'y');
    double x2 = size(surface, node.get("x2"), 'x');
    double y2 = size(surface, node.get("y2"), 'y');
    ca::api().move_to(surface.ctx, x1, y1);
    ca::api().line_to(surface.ctx, x2, y2);
}

void shape_polyline(Surface& surface, Node& node) {
    std::string points = normalize(node.get("points", ""));
    if (!points.empty()) {
        double x, y;
        size_t consumed;
        if (!parse_point(&surface, points, x, y, consumed)) return;
        points = points.substr(consumed);
        ca::api().move_to(surface.ctx, x, y);
        while (!points.empty()) {
            if (!parse_point(&surface, points, x, y, consumed)) break;
            points = points.substr(consumed);
            ca::api().line_to(surface.ctx, x, y);
        }
    }
}

void shape_polygon(Surface& surface, Node& node) {
    shape_polyline(surface, node);
    ca::api().close_path(surface.ctx);
}

void shape_rect(Surface& surface, Node& node) {
    double x = size(surface, node.get("x"), 'x');
    double y = size(surface, node.get("y"), 'y');
    double width = size(surface, node.get("width"), 'x');
    double height = size(surface, node.get("height"), 'y');
    std::string rxs = node.get("rx"), rys = node.get("ry");
    if (!rxs.empty() && rys.empty()) rys = rxs;
    else if (!rys.empty() && rxs.empty()) rxs = rys;
    double rx = size(surface, rxs, 'x');
    double ry = size(surface, rys, 'y');

    if (rx == 0 || ry == 0) {
        ca::api().rectangle(surface.ctx, x, y, width, height);
    } else {
        rx = std::min(rx, width / 2);
        ry = std::min(ry, height / 2);
        const double ARC_TO_BEZIER = 4 * (std::pow(2.0, 0.5) - 1) / 3;
        double c1 = ARC_TO_BEZIER * rx;
        double c2 = ARC_TO_BEZIER * ry;
        ca::api().new_path(surface.ctx);
        ca::api().move_to(surface.ctx, x + rx, y);
        ca::api().rel_line_to(surface.ctx, width - 2 * rx, 0);
        ca::api().rel_curve_to(surface.ctx, c1, 0, rx, c2, rx, ry);
        ca::api().rel_line_to(surface.ctx, 0, height - 2 * ry);
        ca::api().rel_curve_to(surface.ctx, 0, c2, c1 - rx, ry, -rx, ry);
        ca::api().rel_line_to(surface.ctx, -width + 2 * rx, 0);
        ca::api().rel_curve_to(surface.ctx, -c1, 0, -rx, -c2, -rx, -ry);
        ca::api().rel_line_to(surface.ctx, 0, -height + 2 * ry);
        ca::api().rel_curve_to(surface.ctx, 0, -c2, rx - c1, -ry, rx, -ry);
        ca::api().close_path(surface.ctx);
    }
}

}  // namespace gr::cairosvg
