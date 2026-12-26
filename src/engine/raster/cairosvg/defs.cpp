// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// url parsing - only fragments matter internally

std::string url_fragment(const std::string& raw) {
    // parse_url(...).fragment - for 'url(#id)' or '#id'
    std::string s = strip(raw);
    size_t hash = s.find('#');
    if (hash == std::string::npos) return "";
    std::string frag = s.substr(hash + 1);
    size_t close = frag.find(')');
    if (close != std::string::npos) frag = frag.substr(0, close);
    // strip quotes/whitespace
    return strip(frag);
}

// helpers.paint() - extract url source and fallback color
std::pair<std::string, std::string> paint_value(const std::string& value) {
    if (value.empty()) return {"", ""};
    std::string v = strip(value);
    // regex r'(url\(.+\)) *(.*)'
    size_t u = v.find("url(");
    if (u != std::string::npos) {
        size_t close = v.find(')', u);
        if (close != std::string::npos) {
            std::string source = url_fragment(v.substr(u, close - u + 1));
            std::string rest = strip(v.substr(close + 1));
            return {source, rest};
        }
    }
    return {"", v};
}

// defs.py - gradients

struct Document;

bool draw_gradient(Surface& surface, Node& node, const std::string& name, double opacity) {
    NodePtr gradient_node = surface.gradients[name];

    double width_ref = 0, height_ref = 0, diagonal_ref = 0;
    bool user_space = gradient_node->get("gradientUnits") == "userSpaceOnUse";
    double x = 0, y = 0, width = 0, height = 0;
    if (user_space) {
        width_ref = -1;  // marker: use 'x'/'y' viewport refs
    } else {
        double bb[4];
        calculate_bbox(surface, node, bb);
        if (!bbox_non_empty(bb)) return false;
        x = size_numref(surface, std::to_string(bb[0]), 0);  // plain numbers
        y = bb[1];
        width = bb[2];
        height = bb[3];
        x = bb[0];
    }

    ca::cairo_pattern_t* pattern = nullptr;
    if (gradient_node->tag == "linearGradient") {
        double x1, x2, y1, y2;
        if (user_space) {
            x1 = size(surface, gradient_node->get("x1", "0%"), 'x');
            x2 = size(surface, gradient_node->get("x2", "100%"), 'x');
            y1 = size(surface, gradient_node->get("y1", "0%"), 'y');
            y2 = size(surface, gradient_node->get("y2", "0%"), 'y');
        } else {
            x1 = size_numref(surface, gradient_node->get("x1", "0%"), 1);
            x2 = size_numref(surface, gradient_node->get("x2", "100%"), 1);
            y1 = size_numref(surface, gradient_node->get("y1", "0%"), 1);
            y2 = size_numref(surface, gradient_node->get("y2", "0%"), 1);
        }
        pattern = ca::api().pattern_create_linear(x1, y1, x2, y2);
    } else if (gradient_node->tag == "radialGradient") {
        double r, cx, cy, fx, fy;
        if (user_space) {
            r = size(surface, gradient_node->get("r", "50%"), 'n');
            cx = size(surface, gradient_node->get("cx", "50%"), 'x');
            cy = size(surface, gradient_node->get("cy", "50%"), 'y');
            fx = size(surface, gradient_node->get("fx", std::to_string(cx)), 'x');
            fy = size(surface, gradient_node->get("fy", std::to_string(cy)), 'y');
        } else {
            r = size_numref(surface, gradient_node->get("r", "50%"), 1);
            cx = size_numref(surface, gradient_node->get("cx", "50%"), 1);
            cy = size_numref(surface, gradient_node->get("cy", "50%"), 1);
            fx = size_numref(surface, gradient_node->get("fx", ""), 1);
            fy = size_numref(surface, gradient_node->get("fy", ""), 1);
            if (!gradient_node->has("fx")) fx = cx;
            if (!gradient_node->has("fy")) fy = cy;
        }
        pattern = ca::api().pattern_create_radial(fx, fy, 0, cx, cy, r);
    } else {
        return false;
    }

    if (!user_space) {
        Matrix m{1 / width, 0, 0, 1 / height, -x / width, -y / height};
        ca::api().pattern_set_matrix(pattern, &m);
    }

    apply_transform(surface, gradient_node->get("gradientTransform"), pattern);

    double offset = 0;
    for (auto& child : gradient_node->children) {
        double off = size_numref(surface, child->get("offset"), 1);
        offset = std::max(offset, off);
        Rgba stop = parse_color(child->get("stop-color", "black"),
                                opacity * 1.0);
        double stop_opacity = 1;
        try {
            stop_opacity = std::stod(child->get("stop-opacity", "1"));
        } catch (...) {
        }
        stop = parse_color(child->get("stop-color", "black"), stop_opacity * opacity);
        ca::api().pattern_add_color_stop_rgba(pattern, offset, stop.r, stop.g, stop.b, stop.a);
    }

    std::string spread = gradient_node->get("spreadMethod", "pad");
    int extend = ca::EXTEND_PAD;
    if (spread == "repeat") extend = ca::EXTEND_REPEAT;
    else if (spread == "reflect") extend = ca::EXTEND_REFLECT;
    else if (spread == "none") extend = ca::EXTEND_NONE;
    ca::api().pattern_set_extend(pattern, extend);

    ca::api().set_source(surface.ctx, pattern);
    ca::api().pattern_destroy(pattern);
    return true;
}

// update_def_href - merge attributes through href chains for gradients
void update_def_href(Surface& surface, const std::string& def_name,
                            std::map<std::string, NodePtr>& def_dict) {
    auto it = def_dict.find(def_name);
    if (it == def_dict.end()) return;
    NodePtr def_node = it->second;
    std::string href = def_node->get("{http://www.w3.org/1999/xlink}href", "");
    if (href.empty()) href = def_node->get("href", "");
    std::string frag = url_fragment(href);
    std::set<std::string> chain;
    // iteratively merge from referenced nodes
    std::vector<std::string> order;
    std::string cur = frag;
    while (!cur.empty() && def_dict.count(cur) && !chain.count(cur)) {
        chain.insert(cur);
        order.push_back(cur);
        NodePtr n = def_dict[cur];
        std::string h = n->get("{http://www.w3.org/1999/xlink}href", "");
        if (h.empty()) h = n->get("href", "");
        cur = url_fragment(h);
    }
    // python: recursion merges deepest first; each level inherits missing
    // attributes (including children when empty) from its href target.
    // approximate: merge attributes in chain order, deepest first.
    for (size_t i = order.size(); i-- > 0;) {
        NodePtr src = def_dict[order[i]];
        NodePtr dst = (i == 0) ? def_node : def_dict[order[i - 1]];
        for (auto& a : src->attrs)
            if (!dst->has(a.first)) dst->set(a.first, a.second);
        if (dst->children.empty()) dst->children = src->children;
    }
    // merge direct target into the def node itself if chain empty-handled above
    if (!frag.empty() && def_dict.count(frag) && chain.size() == 1) {
        // already covered by loop
    }
}

bool gradient_or_pattern(Surface& surface, Node& node, const std::string& name, double opacity) {
    if (name.empty()) return false;
    if (surface.gradients.count(name)) {
        update_def_href(surface, name, surface.gradients);
        return draw_gradient(surface, node, name, opacity);
    }
    // patterns unsupported (out of corpus scope)
    return false;
}

// defs.py - use

// document-wide id index for resolving use references
void index_ids(NodePtr node, Document& doc) {
    if (node->has("id")) doc.by_id[node->get("id")] = node;
    for (auto& c : node->children) index_ids(c, doc);
}

void draw_use(Surface& surface, Node& node, Document& doc) {
    surface.reference_count++;
    ca::api().save(surface.ctx);
    ca::api().translate(surface.ctx, size(surface, node.get("x"), 'x'), size(surface, node.get("y"), 'y'));
    if (node.has("x")) node.del("x");
    if (node.has("y")) node.del("y");
    if (node.has("viewBox")) node.del("viewBox");
    if (node.has("mask")) node.del("mask");

    std::string href = node.get("{http://www.w3.org/1999/xlink}href", "");
    if (href.empty()) href = node.get("href", "");
    std::string frag = url_fragment(href);

    auto it = doc.by_id.find(frag);
    if (it == doc.by_id.end() || frag.empty()) {
        ca::api().restore(surface.ctx);
        return;
    }

    // python builds a fresh Tree with parent=node: the cascade is reconstructed
    // from the original xml element, inheriting the use node's attrs - NOT the
    // source node's original-location cascade.
    NodePtr source = it->second;
    NodePtr instance;
    if (source->xml_el) {
        instance = build_node(*source->xml_el, &node, &doc.stylesheet);
    } else {
        instance = source;
    }

    if (instance->tag == "svg" || instance->tag == "symbol") {
        instance->tag = "svg";
        if (node.has("width") && node.has("height")) {
            instance->set("width", node.get("width"));
            instance->set("height", node.get("height"));
        }
    }

    draw_node(surface, *instance, doc);
    ca::api().restore(surface.ctx);
}

// surface.py - traversal

// python parse_def uses substring matching in order:
// 'marker','gradient','pattern','path','mask','filter','image' - first match wins,
// and 'path' matches clipPath. Replicate exact ordering:
void parse_def_exact(Surface& surface, NodePtr node) {
    std::string taglower = lower(node->tag);
    if (!node->has("id")) return;
    const char* types[] = {"marker", "gradient", "pattern", "path", "mask", "filter", "image"};
    for (const char* t : types) {
        if (taglower.find(t) != std::string::npos) {
            std::string type = t;
            if (type == "marker") surface.markers[node->get("id")] = node;
            else if (type == "gradient") surface.gradients[node->get("id")] = node;
            else if (type == "pattern") surface.patterns[node->get("id")] = node;
            else if (type == "path") surface.paths[node->get("id")] = node;
            else if (type == "mask") surface.masks[node->get("id")] = node;
            else if (type == "filter") surface.filters[node->get("id")] = node;
            else if (type == "image") surface.images[node->get("id")] = node;
            break;
        }
    }
}

void parse_all_defs(Surface& surface, NodePtr node) {
    parse_def_exact(surface, node);
    for (auto& child : node->children) parse_all_defs(surface, child);
}

}  // namespace gr::cairosvg
