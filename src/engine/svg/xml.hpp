#pragma once

// Minimal XML DOM replicating the Python xml.etree.ElementTree semantics
// used by georeconstruct:
//   - tags/attribute keys keep the "{namespace-uri}local" notation
//   - attributes preserve insertion order (Python 3.8+ behaviour)
//   - tostring() serialization matches ElementTree: registered namespaces,
//     space before "/>", escaping rules, no XML declaration
//   - elements have text and tail like ET

#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace gr::xml {

struct Element;
using ElementPtr = std::shared_ptr<Element>;

struct Attr {
    std::string name;
    std::string value;
};

struct Element {
    std::string tag;
    std::vector<Attr> attrs;
    std::vector<ElementPtr> children;
    std::string text;
    std::string tail;

    // ElementTree-style attribute access.
    std::optional<std::string> get(const std::string& key) const;
    std::string get(const std::string& key, const std::string& fallback) const;
    void set(const std::string& key, const std::string& value);
    bool has(const std::string& key) const { return get(key).has_value(); }
    void del(const std::string& key);

    ElementPtr deepcopy() const;

    void remove(const ElementPtr& child);
    void append(const ElementPtr& child);
    // insert child before the existing child at position index (ET.insert)
    void insert(size_t index, const ElementPtr& child);

    // Depth-first document-order iteration including self (ET.iter()).
    std::vector<Element*> iter() const;
    std::vector<Element*> iter(const std::string& tag) const;

    size_t size() const { return children.size(); }
};

// Parse XML text; throws ParseError on malformed input.
struct ParseError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

ElementPtr parse(const std::string& data);
ElementPtr parse_file(const std::string& path);

// ET.register_namespace - process-wide registry used during serialization.
void register_namespace(const std::string& prefix, const std::string& uri);

// ET.indent: insert whitespace for pretty printing
void indent(Element& root, const std::string& space = "  ", int level = 0);

// ET.tostring(root, encoding="unicode")
std::string tostring(const Element& root);

// Strip-namespace helper: python tag.rsplit("}",1)[-1]
inline std::string local_name(const std::string& tag) {
    auto pos = tag.rfind('}');
    return pos == std::string::npos ? tag : tag.substr(pos + 1);
}

constexpr const char* SVG_NS = "http://www.w3.org/2000/svg";
constexpr const char* XLINK_NS = "http://www.w3.org/1999/xlink";
inline std::string svg_tag(const std::string& local) { return "{" + std::string(SVG_NS) + "}" + local; }
inline std::string xlink_tag(const std::string& local) { return "{" + std::string(XLINK_NS) + "}" + local; }

}  // namespace gr::xml
