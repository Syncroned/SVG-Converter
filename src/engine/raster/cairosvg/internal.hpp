#pragma once

// Internal shared declarations for the cairosvg port implementation.
// Split across colors/parser/helpers/matrix/shapes/path/bbox/defs/surface.cpp
// mirroring cairosvg's python module structure. Not a public interface -
// the public interface is raster/cairosvg.hpp.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "raster/cairo_bind.hpp"
#include "svg/xml.hpp"

namespace gr::cairosvg {

using cairo::Matrix;
namespace ca = cairo;

constexpr double PI = 3.14159265358979323846;

struct Rgba {
    double r, g, b, a;
};

struct Node;
using NodePtr = std::shared_ptr<Node>;

struct Node : std::enable_shared_from_this<Node> {
    xml::Element* xml_el = nullptr;  // source element for use-instancing
    std::string tag;
    // insertion-ordered attributes, dict semantics
    std::vector<std::pair<std::string, std::string>> attrs;
    std::vector<NodePtr> children;
    Node* parent = nullptr;
    bool root = false;
    // per-node render state (vertices for markers - unused but kept for parity)
    double image_width = 0, image_height = 0;  // for svg/image nodes
    // cached bounding box
    bool has_bbox = false;
    double bbox[4] = {0, 0, 0, 0};

    bool has(const std::string& k) const {
        for (auto& a : attrs)
            if (a.first == k) return true;
        return false;
    }
    // python dict.get(key, default)
    std::string get(const std::string& k, const std::string& def = "") const {
        for (auto& a : attrs)
            if (a.first == k) return a.second;
        return def;
    }
    std::optional<std::string> get_opt(const std::string& k) const {
        for (auto& a : attrs)
            if (a.first == k) return a.second;
        return std::nullopt;
    }
    void set(const std::string& k, const std::string& v) {
        for (auto& a : attrs)
            if (a.first == k) {
                a.second = v;
                return;
            }
        attrs.emplace_back(k, v);
    }
    void del(const std::string& k) {
        for (size_t i = 0; i < attrs.size(); i++)
            if (attrs[i].first == k) {
                attrs.erase(attrs.begin() + i);
                return;
            }
    }
};

Rgba parse_color(const std::string& raw, double opacity);

struct Surface {
    ca::cairo_surface_t* csurface = nullptr;
    ca::cairo_t* ctx = nullptr;
    double width = 0, height = 0;             // device units (px)
    double context_width = 0, context_height = 0;
    double dpi = 96;
    double font_size = 12 * 96 / 72.0;        // size(self, '12pt')
    bool stroke_and_fill = true;
    int reference_count = 0;

    std::map<std::string, NodePtr> gradients;
    std::map<std::string, NodePtr> patterns;
    std::map<std::string, NodePtr> masks;
    std::map<std::string, NodePtr> paths;
    std::map<std::string, NodePtr> markers;
    std::map<std::string, NodePtr> filters;
    std::map<std::string, NodePtr> images;

    Rgba map_color(const std::string& s, double opacity) { return parse_color(s, opacity); }
};

struct DoubleLength {
    double hi, lo;
};


struct NodeFormat {
    double width = 0, height = 0;
    bool has_viewbox = false;
    double vb[4] = {0, 0, 0, 0};
};


struct BBox {
    double x, y, w, h;
    bool valid = false;
};

// ---- minimal cssselect2/tinycss2 replication for <style> elements ----
struct SimpleSelector {
    std::string type;  // "" none, "*" universal
    std::vector<std::string> ids;
    std::vector<std::string> classes;
    std::vector<std::pair<std::string, std::string>> attrs;  // value empty = presence test
    int pseudo = 0;  // 1 first-child, 2 last-child, 4 only-child, 8 root, 16 empty
    bool never_matches = false;
};
struct ComplexSelector {
    std::vector<SimpleSelector> parts;  // document order, last is subject
    std::vector<char> combinators;      // between parts: ' ' or '>'
    int a = 0, b = 0, c = 0;            // specificity
};
struct StyleRule {
    std::vector<ComplexSelector> selectors;
    std::vector<std::pair<std::string, std::string>> normal;
    std::vector<std::pair<std::string, std::string>> important;
    int order = 0;
};
struct Stylesheet {
    std::vector<StyleRule> rules;
    // parent map over the xml tree for combinator matching
    std::map<xml::Element*, xml::Element*> parents;
    bool empty() const { return rules.empty(); }
};
Stylesheet parse_stylesheets(xml::Element& root);
void apply_stylesheet(Node& node, xml::Element& el, const Stylesheet& sheet, bool important_pass);

struct Document {
    std::map<std::string, NodePtr> by_id;
    NodePtr root;
    Stylesheet stylesheet;
};


// ---- shared constants (inline: defined exactly once program-wide) ----
inline const std::set<std::string> NOT_INHERITED = {
    "clip",          "clip-path", "display", "filter", "height",   "id",
    "mask",          "opacity",   "overflow", "rotate", "stop-color", "stop-opacity",
    "style",         "transform", "transform-origin", "viewBox",   "width",
    "x",             "y",         "dx",      "dy",
    "{http://www.w3.org/1999/xlink}href", "href",
};
inline const std::set<std::string> COLOR_ATTRIBUTES = {
    "fill", "flood-color", "lighting-color", "stop-color", "stroke",
};
inline const char* PATH_LETTERS = "achlmqstvzACHLMQSTVZ";

// ---- cross-module function declarations ----

double pyfloat(const std::string& s);
bool parse_color_list(const std::string& inside, std::vector<double>& out);
std::string lower(const std::string& s);
std::string strip(const std::string& s);
Rgba parse_color(const std::string& raw, double opacity);
std::string normalize_style_value(const std::string& value);
void parse_declarations(const std::string& input,
 std::vector<std::pair<std::string, std::string>>& normal, std::vector<std::pair<std::string, std::string>>& important);
NodePtr build_node(xml::Element& el, Node* parent, const Stylesheet* ss = nullptr);
double py_hypot2(double x0, double y0);
double size(Surface& surface, const std::string& str, char reference = 'n');
double size_opt(Surface& surface, const std::optional<std::string>& str, char reference = 'n');
std::string normalize(std::string s);
double size(Surface& surface, const std::string& raw, char reference);
double size_numref(Surface& surface, const std::string& raw, double ref);
double size_opt(Surface& surface, const std::optional<std::string>& str, char reference);
double size_numref_dummy(const std::string& s);
bool parse_point(Surface* surface, const std::string& str, double& x, double& y,
 size_t& consumed);
double point_angle(double cx, double cy, double px, double py);
DoubleLength dl_mul(double x, double y);
DoubleLength dl_fast_sum(double a, double b);
double py_hypot2_scaled(double vec[2], double max);
double py_hypot2_scaled(double vec[2], double max);
std::pair<double, double> rotate_point(double x, double y, double angle);
void quadratic_points(double x1, double y1, double x2, double y2, double x3, double y3,
 double& xq1, double& yq1, double& xq2, double& yq2);
NodeFormat node_format(Surface& surface, Node& node);
void preserve_ratio(Surface& surface, Node& node, double width, double height,
 double& scale_x, double& scale_y, double& translate_x, double& translate_y);
Matrix mat_identity();
Matrix mat_mul(const Matrix& a, const Matrix& b);
void mat_translate(Matrix& m, double x, double y);
void mat_scale(Matrix& m, double x, double y);
void mat_rotate(Matrix& m, double a);
void apply_transform(Surface& surface, const std::string& transform_string,
 ca::cairo_pattern_t* gradient = nullptr);
void shape_circle(Surface& surface, Node& node);
void shape_ellipse(Surface& surface, Node& node);
void shape_line(Surface& surface, Node& node);
void shape_polyline(Surface& surface, Node& node);
void shape_polygon(Surface& surface, Node& node);
void shape_rect(Surface& surface, Node& node);
bool is_path_letter(char c);
std::pair<std::string, std::string> split_first(const std::string& s);
void draw_path(Surface& surface, Node& node);
void extend_bbox(double bb[4], const std::vector<std::pair<double, double>>& points);
double bb_angle(double bx, double by);
void bb_elliptical_arc(double x1, double y1, double rx, double ry, double phi,
 bool large, bool sweep, double x, double y, double out[4]);
bool calculate_bbox(Surface& surface, Node& node, double out[4]);
bool bbox_path(Surface& surface, Node& node, double bb[4]);
bool calculate_bbox(Surface& surface, Node& node, double out[4]);
bool bbox_non_empty(const double bb[4]);
std::string url_fragment(const std::string& raw);
std::pair<std::string, std::string> paint_value(const std::string& value);
void draw_node(Surface& surface, Node& node, Document& doc);
void paint_mask(Surface& surface, Node& node, const std::string& name, double opacity, Document& doc);
bool draw_gradient(Surface& surface, Node& node, const std::string& name, double opacity);
void update_def_href(Surface& surface, const std::string& def_name,
 std::map<std::string, NodePtr>& def_dict);
bool gradient_or_pattern(Surface& surface, Node& node, const std::string& name, double opacity);
void index_ids(NodePtr node, Document& doc);
void draw_use(Surface& surface, Node& node, Document& doc);
void parse_def_exact(Surface& surface, NodePtr node);
void parse_all_defs(Surface& surface, NodePtr node);
void set_context_size(Surface& surface, double width, double height, bool has_viewbox,
 const double viewbox[4], Node& tree);
void draw_svg(Surface& surface, Node& node);
bool is_drawn_tag(const std::string& tag);
void draw_node(Surface& surface, Node& node, Document& doc);
std::string fmt_double(double v);
int cairo_null_write(void*, const unsigned char*, unsigned int);
ca::cairo_surface_t* render_nested(NodePtr tree, Surface& parent, Document& doc,
 bool vector, double& out_w, double& out_h);
void paint_mask(Surface& surface, Node& node, const std::string& name, double opacity, Document& doc);

}  // namespace gr::cairosvg
