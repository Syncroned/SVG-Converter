// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// svg.py - nested svg viewport

void set_context_size(Surface& surface, double width, double height, bool has_viewbox,
                             const double viewbox[4], Node& tree) {
    double rect_x = 0, rect_y = 0;
    if (has_viewbox) {
        rect_x = viewbox[0];
        rect_y = viewbox[1];
        tree.image_width = viewbox[2];
        tree.image_height = viewbox[3];
    } else {
        tree.image_width = width;
        tree.image_height = height;
    }

    double scale_x, scale_y, translate_x, translate_y;
    preserve_ratio(surface, tree, width, height, scale_x, scale_y, translate_x, translate_y);
    rect_x *= scale_x;
    rect_y *= scale_y;
    double rect_width = width, rect_height = height;
    double cx = 0, cy = 0;
    ca::api().get_current_point(surface.ctx, &cx, &cy);
    ca::api().translate(surface.ctx, cx, cy);
    ca::api().translate(surface.ctx, -rect_x, -rect_y);
    if (tree.get("overflow", "hidden") != "visible") {
        ca::api().rectangle(surface.ctx, rect_x, rect_y, rect_width, rect_height);
        ca::api().clip(surface.ctx);
    }
    ca::api().scale(surface.ctx, scale_x, scale_y);
    ca::api().translate(surface.ctx, translate_x, translate_y);
    surface.context_width = rect_width / scale_x;
    surface.context_height = rect_height / scale_y;
}

void draw_svg(Surface& surface, Node& node) {
    if (node.parent != nullptr) {
        NodeFormat nf = node_format(surface, node);
        set_context_size(surface, nf.width, nf.height, nf.has_viewbox, nf.vb, node);
    }
}

// surface.py draw() - the traversal core

const std::set<std::string> INVISIBLE_TAGS = {
    "clipPath", "filter", "linearGradient", "marker", "mask", "pattern", "radialGradient", "symbol"};

bool is_drawn_tag(const std::string& tag) {
    static const std::set<std::string> tags = {
        "circle", "ellipse", "line", "path", "polygon", "polyline", "rect", "svg", "use",
        "clipPath", "linearGradient", "radialGradient", "marker", "mask", "pattern", "filter", "image"};
    return tags.count(tag) != 0;
}

void draw_node(Surface& surface, Node& node, Document& doc) {
    // Parse definitions first
    if (node.tag == "svg" && node.shared_from_this()) {
        // parse_all_defs already done at root in python only when tag == svg for each svg node
    }
    if (node.tag == "svg") {
        NodePtr self;
        try {
            self = node.shared_from_this();
        } catch (...) {
        }
        if (self) parse_all_defs(surface, self);
    }

    if (node.tag == "defs") return;

    if ((node.has("width") && size(surface, node.get("width")) == 0) ||
        (node.has("height") && size(surface, node.get("height")) == 0))
        return;

    double old_context_width = surface.context_width, old_context_height = surface.context_height;
    double old_font_size = surface.font_size;

    surface.font_size = size(surface, node.get("font-size", "12pt"));
    ca::api().save(surface.ctx);

    apply_transform(surface, node.get("transform"));

    std::string mask = url_fragment(node.get("mask"));
    // filters unsupported
    double opacity = 1;
    try {
        opacity = std::stod(node.get("opacity", "1"));
    } catch (...) {
    }

    if (opacity < 1 && !node.children.empty()) {
        ca::api().push_group(surface.ctx);
    } else if (!mask.empty()) {
        ca::api().push_group(surface.ctx);
    }

    ca::api().move_to(surface.ctx, size(surface, node.get("x"), 'x'), size(surface, node.get("y"), 'y'));

    std::string line_cap = node.get("stroke-linecap");
    if (line_cap == "square") ca::api().set_line_cap(surface.ctx, ca::LINE_CAP_SQUARE);
    if (line_cap == "round") ca::api().set_line_cap(surface.ctx, ca::LINE_CAP_ROUND);

    std::string join_cap = node.get("stroke-linejoin");
    if (join_cap == "round") ca::api().set_line_join(surface.ctx, ca::LINE_JOIN_ROUND);
    if (join_cap == "bevel") ca::api().set_line_join(surface.ctx, ca::LINE_JOIN_BEVEL);

    std::string dash_str = normalize(node.get("stroke-dasharray", ""));
    if (!dash_str.empty()) {
        std::vector<double> dashes;
        std::string cur;
        for (char c : dash_str) {
            if (c == ' ') {
                if (!cur.empty()) {
                    dashes.push_back(size(surface, cur));
                    cur.clear();
                }
            } else
                cur += c;
        }
        if (!cur.empty()) dashes.push_back(size(surface, cur));
        double sum = 0;
        for (double d : dashes) sum += d;
        if (sum && !dashes.empty()) {
            double offset = size(surface, node.get("stroke-dashoffset"));
            ca::api().set_dash(surface.ctx, dashes.data(), (int)dashes.size(), offset);
        }
    }

    double miter_limit = 4;
    try {
        miter_limit = std::stod(node.get("stroke-miterlimit", "4"));
    } catch (...) {
    }
    ca::api().set_miter_limit(surface.ctx, miter_limit);

    std::string clip_path = url_fragment(node.get("clip-path"));
    if (!clip_path.empty()) {
        auto it = surface.paths.find(clip_path);
        if (it != surface.paths.end()) {
            NodePtr path = it->second;
            ca::api().save(surface.ctx);
            if (path->get("clipPathUnits") == "objectBoundingBox") {
                double x = size(surface, node.get("x"), 'x');
                double y = size(surface, node.get("y"), 'y');
                double width = size(surface, node.get("width"), 'x');
                double height = size(surface, node.get("height"), 'y');
                ca::api().translate(surface.ctx, x, y);
                ca::api().scale(surface.ctx, width, height);
            }
            std::string saved_tag = path->tag;
            path->tag = "g";
            surface.stroke_and_fill = false;
            draw_node(surface, *path, doc);
            surface.stroke_and_fill = true;
            path->tag = saved_tag;
            ca::api().restore(surface.ctx);
            ca::api().clip(surface.ctx);
            ca::api().set_fill_rule(surface.ctx, ca::FILL_RULE_WINDING);
        }
    }

    if (is_drawn_tag(node.tag)) {
        if (node.tag == "circle") shape_circle(surface, node);
        else if (node.tag == "ellipse") shape_ellipse(surface, node);
        else if (node.tag == "line") shape_line(surface, node);
        else if (node.tag == "polygon") shape_polygon(surface, node);
        else if (node.tag == "polyline") shape_polyline(surface, node);
        else if (node.tag == "rect") shape_rect(surface, node);
        else if (node.tag == "path") draw_path(surface, node);
        else if (node.tag == "svg") draw_svg(surface, node);
        else if (node.tag == "use") draw_use(surface, node, doc);
        // defs-like tags (gradients/clipPath/etc) are not painted
    }

    double stroke_opacity = 1, fill_opacity = 1;
    try {
        stroke_opacity = std::stod(node.get("stroke-opacity", "1"));
    } catch (...) {
    }
    try {
        fill_opacity = std::stod(node.get("fill-opacity", "1"));
    } catch (...) {
    }
    if (opacity < 1 && node.children.empty()) {
        stroke_opacity *= opacity;
        fill_opacity *= opacity;
    }

    bool display = node.get("display", "inline") != "none";
    bool visible = display && node.get("visibility", "visible") != "hidden";

    std::string shape_rendering = node.get("shape-rendering");
    if (shape_rendering == "optimizeSpeed")
        ca::api().set_antialias(surface.ctx, ca::ANTIALIAS_FAST);
    else if (shape_rendering == "crispEdges")
        ca::api().set_antialias(surface.ctx, ca::ANTIALIAS_NONE);
    else if (shape_rendering == "geometricPrecision")
        ca::api().set_antialias(surface.ctx, ca::ANTIALIAS_BEST);

    static const std::set<std::string> paint_tags = {
        "circle", "ellipse", "line", "path", "polygon", "polyline", "rect"};
    if (surface.stroke_and_fill && visible && is_drawn_tag(node.tag)) {
        ca::api().save(surface.ctx);
        auto [fill_source, fill_color] = paint_value(node.get("fill", "black"));
        if (node.get("fill-rule") == "evenodd") ca::api().set_fill_rule(surface.ctx, ca::FILL_RULE_EVEN_ODD);
        bool gradient_used = false;
        if (!fill_source.empty()) gradient_used = gradient_or_pattern(surface, node, fill_source, fill_opacity);
        if (!gradient_used) {
            Rgba c = surface.map_color(fill_color, fill_opacity);
            ca::api().set_source_rgba(surface.ctx, c.r, c.g, c.b, c.a);
        }
        ca::api().fill_preserve(surface.ctx);
        ca::api().restore(surface.ctx);

        ca::api().save(surface.ctx);
        ca::api().set_line_width(surface.ctx, size(surface, node.get("stroke-width", "1")));
        auto [stroke_source, stroke_color] = paint_value(node.get("stroke"));
        bool stroke_gradient = false;
        if (!stroke_source.empty()) stroke_gradient = gradient_or_pattern(surface, node, stroke_source, stroke_opacity);
        if (!stroke_gradient) {
            Rgba c = surface.map_color(stroke_color, stroke_opacity);
            ca::api().set_source_rgba(surface.ctx, c.r, c.g, c.b, c.a);
        }
        ca::api().stroke(surface.ctx);
        ca::api().restore(surface.ctx);
    } else if (!visible) {
        ca::api().new_path(surface.ctx);
    }

    if (display && !INVISIBLE_TAGS.count(node.tag)) {
        for (auto& child : node.children) draw_node(surface, *child, doc);
    }

    // opacity group resolution
    if ((opacity < 1 && !node.children.empty()) || !mask.empty()) {
        ca::api().pop_group_to_source(surface.ctx);
        if (!mask.empty() && surface.masks.count(mask)) {
            paint_mask(surface, node, mask, opacity, doc);
        } else {
            ca::api().paint_with_alpha(surface.ctx, opacity);
        }
    }

    ca::api().restore(surface.ctx);
    surface.font_size = old_font_size;
    surface.context_width = old_context_width;
    surface.context_height = old_context_height;
}

// nested surface rendering (for masks) - replicates Surface.__init__

// python str(float) roundtrip formatting (values are only re-parsed)
std::string fmt_double(double v) {
    char buf[40];
    snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

int cairo_null_write(void*, const unsigned char*, unsigned int) { return 0; }

// Render a node tree into a fresh cairo surface, mirroring cairosvg's nested
// Surface construction (used for masks; vector=true creates an SVG surface).
// def maps are copied (the NodePtr objects they hold are shared, so mutations
// propagate exactly like python's shared dicts).
ca::cairo_surface_t* render_nested(NodePtr tree, Surface& parent, Document& doc,
                                      bool vector, double& out_w, double& out_h) {
    Surface surface;
    surface.gradients = parent.gradients;
    surface.patterns = parent.patterns;
    surface.masks = parent.masks;
    surface.paths = parent.paths;
    surface.markers = parent.markers;
    surface.filters = parent.filters;
    surface.images = parent.images;
    surface.dpi = parent.dpi;
    // context_width/height stay 0 (python passes None) until set_context_size
    surface.font_size = 12 * (surface.dpi * (1 / 72.0));

    NodeFormat nf = node_format(surface, *tree);
    double width = nf.width, height = nf.height;
    double vb[4];
    memcpy(vb, nf.vb, sizeof(vb));
    if (!nf.has_viewbox) {
        vb[0] = 0; vb[1] = 0; vb[2] = width; vb[3] = height;
    }
    // scale=1, no output_width - width/height unchanged.
    // device_units_per_user_units == 1 for both PNGSurface and SVGSurface.
    double sw = width, sh = height;
    ca::cairo_surface_t* cs;
    if (vector) {
        cs = ca::api().svg_surface_create_for_stream((void*)cairo_null_write, nullptr, sw, sh);
    } else {
        cs = ca::api().image_surface_create(ca::FORMAT_ARGB32, (int)round(sw), (int)round(sh));
    }
    surface.csurface = cs;
    surface.width = sw;
    surface.height = sh;
    surface.ctx = ca::api().create(cs);
    ca::api().scale(surface.ctx, 1, 1);
    set_context_size(surface, width, height, true, vb, *tree);
    ca::api().move_to(surface.ctx, 0, 0);
    draw_node(surface, *tree, doc);
    ca::api().destroy(surface.ctx);
    out_w = sw;
    out_h = sh;
    return cs;
}

// defs.py paint_mask
void paint_mask(Surface& surface, Node& node, const std::string& name, double opacity, Document& doc) {
    auto it = surface.masks.find(name);
    if (it == surface.masks.end()) return;
    NodePtr mask_node = it->second;
    mask_node->tag = "g";
    mask_node->set("opacity", fmt_double(opacity));

    bool user_space = mask_node->get("maskUnits") == "userSpaceOnUse";
    double x = 0, y = 0;
    double width_ref = 0, height_ref = 0;
    bool numeric_refs = !user_space;
    if (!user_space) {
        x = size(surface, node.get("x"), 'x');
        y = size(surface, node.get("y"), 'y');
        double width = size(surface, node.get("width"), 'x');
        double height = size(surface, node.get("height"), 'y');
        width_ref = width ? width : surface.width;
        height_ref = height ? height : surface.height;
    }

    double mx, my, mw, mh;
    if (user_space) {
        mx = size(surface, mask_node->get("x", "-10%"), 'x');
        my = size(surface, mask_node->get("y", "-10%"), 'y');
        mw = size(surface, mask_node->get("width", "120%"), 'x');
        mh = size(surface, mask_node->get("height", "120%"), 'y');
    } else {
        mx = size_numref(surface, mask_node->get("x", "-10%"), width_ref);
        my = size_numref(surface, mask_node->get("y", "-10%"), height_ref);
        mw = size_numref(surface, mask_node->get("width", "120%"), width_ref);
        mh = size_numref(surface, mask_node->get("height", "120%"), height_ref);
    }
    (void)numeric_refs;
    mask_node->set("x", fmt_double(mx));
    mask_node->set("y", fmt_double(my));
    mask_node->set("width", fmt_double(mw));
    mask_node->set("height", fmt_double(mh));

    if (user_space) {
        x = mx;
        y = my;
        mask_node->set("viewBox", fmt_double(mx) + " " + fmt_double(my) + " " + fmt_double(mw) + " " + fmt_double(mh));
    }

    double msw = 0, msh = 0;
    ca::cairo_surface_t* mask_surface = render_nested(mask_node, surface, doc, true, msw, msh);
    ca::api().save(surface.ctx);
    ca::api().translate(surface.ctx, x, y);
    ca::api().scale(surface.ctx, mw / msw, mh / msh);
    ca::api().mask_surface(surface.ctx, mask_surface, 0, 0);
    ca::api().restore(surface.ctx);
    ca::api().surface_destroy(mask_surface);
}

// driver - PNGSurface semantics

bool available() { return ca::available() && !std::getenv("GR_NO_CAIRO"); }

std::vector<uint8_t> svg2png_rgba(const std::string& data, int output_width, int output_height) {
    std::vector<uint8_t> empty;
    if (!ca::available()) return empty;

    xml::ElementPtr root_xml;
    try {
        root_xml = xml::parse(data);
    } catch (...) {
        return empty;
    }

    Document doc;
    doc.stylesheet = parse_stylesheets(*root_xml);
    NodePtr root = build_node(*root_xml, nullptr, &doc.stylesheet);
    root->root = true;
    index_ids(root, doc);
    doc.root = root;

    Surface surface;
    surface.dpi = 96;
    surface.font_size = 12 * (96 * (1 / 72.0));  // size(self,'12pt'): number * (dpi * coefficient)

    NodeFormat nf = node_format(surface, *root);
    double width = nf.width, height = nf.height;
    bool has_vb = nf.has_viewbox;
    double vb[4];
    memcpy(vb, nf.vb, sizeof(vb));
    if (!has_vb) {
        vb[0] = 0; vb[1] = 0; vb[2] = width; vb[3] = height;
    }

    if (output_width && output_height) {
        width = output_width;
        height = output_height;
    }

    // PNGSurface._create_surface rounds
    int pw = (int)round(width);
    int ph = (int)round(height);
    if (pw == 0 || ph == 0) return empty;

    surface.csurface = ca::api().image_surface_create(ca::FORMAT_ARGB32, pw, ph);
    surface.width = pw;
    surface.height = ph;
    surface.ctx = ca::api().create(surface.csurface);
    // device_units_per_user_units == 1 for PNG: scale(1,1) is a no-op but replicate
    ca::api().scale(surface.ctx, 1, 1);

    set_context_size(surface, width, height, true, vb, *root);
    ca::api().move_to(surface.ctx, 0, 0);

    draw_node(surface, *root, doc);

    ca::api().surface_flush(surface.csurface);

    // extract pixels: cairo ARGB32 premultiplied, little-endian byte order B,G,R,A
    int stride = ca::api().image_surface_get_stride(surface.csurface);
    unsigned char* pixels = ca::api().image_surface_get_data(surface.csurface);

    std::vector<uint8_t> out((size_t)pw * ph * 4);
    for (int yy = 0; yy < ph; yy++) {
        const unsigned char* row = pixels + (size_t)yy * stride;
        uint8_t* orow = out.data() + (size_t)yy * pw * 4;
        for (int xx = 0; xx < pw; xx++) {
            uint32_t pixel;
            memcpy(&pixel, row + xx * 4, 4);
            uint8_t alpha = (uint8_t)((pixel & 0xff000000) >> 24);
            uint8_t* b = orow + xx * 4;
            if (alpha == 0) {
                b[0] = b[1] = b[2] = b[3] = 0;
            } else {
                // cairo-png.c unpremultiply_data, exact integer math;
                // PNG stores R,G,B,A order
                b[0] = (uint8_t)((((pixel & 0xff0000) >> 16) * 255 + alpha / 2) / alpha);
                b[1] = (uint8_t)((((pixel & 0x00ff00) >> 8) * 255 + alpha / 2) / alpha);
                b[2] = (uint8_t)((((pixel & 0x0000ff) >> 0) * 255 + alpha / 2) / alpha);
                b[3] = alpha;
            }
        }
    }

    ca::api().destroy(surface.ctx);
    ca::api().surface_destroy(surface.csurface);
    return out;
}

}  // namespace gr::cairosvg
