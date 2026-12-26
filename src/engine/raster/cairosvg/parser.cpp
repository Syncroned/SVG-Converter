// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// parser.py - Node with cascade

// normalize value case: lowercase everything except inside url(...)
std::string normalize_style_value(const std::string& value) {
    std::string out;
    size_t i = 0;
    while (i < value.size()) {
        // find next url( - case-insensitive-ish: cairosvg regex matches literal 'url('
        size_t u = value.find("url(", i);
        if (u == std::string::npos) {
            out += lower(value.substr(i));
            break;
        }
        out += lower(value.substr(i, u - i));
        // copy url(...) verbatim through the closing paren
        size_t close = value.find(')', u);
        if (close == std::string::npos) {
            out += value.substr(u);
            break;
        }
        out += value.substr(u, close - u + 1);
        i = close + 1;
    }
    return out;
}

// css.parse_declarations - simplified tinycss2 subset:
// split on ';', each 'name:value', skip names starting with '-', lowercase name,
// normalize value case, strip whitespace. !important handling: values ending
// with '!important' are treated as important (higher priority).
void parse_declarations(const std::string& input,
                               std::vector<std::pair<std::string, std::string>>& normal,
                               std::vector<std::pair<std::string, std::string>>& important) {
    size_t pos = 0;
    while (pos <= input.size()) {
        size_t semi = input.find(';', pos);
        std::string decl = input.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
        pos = (semi == std::string::npos) ? input.size() + 1 : semi + 1;
        size_t colon = decl.find(':');
        if (colon == std::string::npos) continue;
        std::string name = lower(strip(decl.substr(0, colon)));
        std::string value = strip(decl.substr(colon + 1));
        if (name.empty() || name[0] == '-') continue;
        bool imp = false;
        // tinycss2 strips whitespace around tokens; !important may be separated
        std::string vl = lower(value);
        size_t bang = vl.rfind("!important");
        if (bang != std::string::npos && strip(vl.substr(bang + 10)).empty()) {
            imp = true;
            value = strip(value.substr(0, bang));
        }
        value = normalize_style_value(strip(value));
        (imp ? important : normal).emplace_back(name, value);
    }
}

// Build the cascade for one element, mirroring parser.py Node.__init__
// (without cssselect2 stylesheet matchers - documents with <style> elements
// are out of scope for the target corpus).
NodePtr build_node(xml::Element& el, Node* parent, const Stylesheet* ss) {
    auto node = std::make_shared<Node>();
    node->xml_el = &el;
    // tag: local name if svg namespace or no namespace
    const std::string& full = el.tag;
    std::string local = xml::local_name(full);
    std::string ns;
    auto pos = full.rfind('}');
    if (pos != std::string::npos && full[0] == '{') ns = full.substr(1, pos - 1);
    if (ns.empty() || ns == xml::SVG_NS)
        node->tag = local;
    else
        node->tag = full;

    if (parent) {
        node->parent = parent;
        for (auto& a : parent->attrs)
            if (!NOT_INHERITED.count(a.first)) node->set(a.first, a.second);
    }

    // element attributes override inherited
    for (auto& a : el.attrs) node->set(a.name, a.value);

    // python cascade order: stylesheet-normal < inline-normal < stylesheet-important < inline-important
    std::vector<std::pair<std::string, std::string>> normal, important;
    std::string style_attr = el.get("style", "");
    if (!style_attr.empty()) parse_declarations(style_attr, normal, important);
    if (ss) apply_stylesheet(*node, el, *ss, false);
    for (auto& d : normal) node->set(d.first, strip(d.second));
    if (ss) apply_stylesheet(*node, el, *ss, true);
    for (auto& d : important) node->set(d.first, strip(d.second));

    // currentColor resolution
    for (auto& ca_name : COLOR_ATTRIBUTES) {
        if (node->get(ca_name) == "currentColor") {
            node->set(ca_name, node->get("color", "black"));
        }
    }
    // inherit resolution
    std::vector<std::string> inherit_keys;
    for (auto& a : node->attrs)
        if (a.second == "inherit") inherit_keys.push_back(a.first);
    for (auto& k : inherit_keys) {
        if (parent && parent->has(k))
            node->set(k, parent->get(k));
        else
            node->del(k);
    }

    for (auto& child : el.children) {
        node->children.push_back(build_node(*child, node.get(), ss));
    }
    return node;
}

}  // namespace gr::cairosvg
