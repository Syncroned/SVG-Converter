#include "svg/xml.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <unordered_map>

namespace gr::xml {

std::optional<std::string> Element::get(const std::string& key) const {
    for (const auto& a : attrs)
        if (a.name == key) return a.value;
    return std::nullopt;
}

std::string Element::get(const std::string& key, const std::string& fallback) const {
    auto v = get(key);
    return v ? *v : fallback;
}

void Element::set(const std::string& key, const std::string& value) {
    for (auto& a : attrs)
        if (a.name == key) { a.value = value; return; }
    attrs.push_back({key, value});
}

void Element::del(const std::string& key) {
    attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
        [&](const Attr& a) { return a.name == key; }), attrs.end());
}

ElementPtr Element::deepcopy() const {
    auto out = std::make_shared<Element>();
    out->tag = tag;
    out->attrs = attrs;
    out->text = text;
    out->tail = tail;
    for (const auto& c : children) out->children.push_back(c->deepcopy());
    return out;
}

void Element::remove(const ElementPtr& child) {
    children.erase(std::remove(children.begin(), children.end(), child), children.end());
}

void Element::append(const ElementPtr& child) { children.push_back(child); }

void Element::insert(size_t index, const ElementPtr& child) {
    if (index >= children.size()) children.push_back(child);
    else children.insert(children.begin() + index, child);
}

std::vector<Element*> Element::iter() const {
    std::vector<Element*> out;
    std::function<void(const Element*)> walk = [&](const Element* e) {
        out.push_back(const_cast<Element*>(e));
        for (const auto& c : e->children) walk(c.get());
    };
    walk(this);
    return out;
}

std::vector<Element*> Element::iter(const std::string& tag) const {
    std::vector<Element*> out;
    for (auto* e : iter())
        if (e->tag == tag) out.push_back(e);
    return out;
}

namespace {

struct Parser {
    const std::string& s;
    size_t pos = 0;
    // in-scope default namespace & prefix mappings stack
    std::vector<std::unordered_map<std::string, std::string>> ns_stack;

    explicit Parser(const std::string& src) : s(src) { ns_stack.emplace_back(); }

    [[noreturn]] void fail(const std::string& msg) {
        if (std::getenv("GR_TRACE")) {
            std::string prefix = s.substr(0, std::min<size_t>(s.size(), 120));
            for (char& c : prefix)
                if (c == '\n' || c == '\r') c = ' ';
            fprintf(stderr, "[xmlfail] %s at byte %zu | input len %zu prefix: '%s'\n", msg.c_str(), pos,
                    s.size(), prefix.c_str());
        }
        throw ParseError(msg + " at byte " + std::to_string(pos));
    }

    char peek() const { return pos < s.size() ? s[pos] : '\0'; }
    char next() {
        if (pos >= s.size()) fail("unexpected end of input");
        return s[pos++];
    }
    bool consume(char c) {
        if (peek() == c) { ++pos; return true; }
        return false;
    }
    void expect(char c) { if (!consume(c)) fail(std::string("expected '") + c + "'"); }
    bool consume_str(const std::string& lit) {
        if (s.compare(pos, lit.size(), lit) == 0) { pos += lit.size(); return true; }
        return false;
    }

    void skip_ws() {
        while (pos < s.size() && std::isspace((unsigned char)s[pos])) ++pos;
    }

    bool at_name_start(char c) const {
        return std::isalpha((unsigned char)c) || c == '_' || c == ':' || (unsigned char)c >= 0x80;
    }
    bool at_name_char(char c) const {
        return std::isalnum((unsigned char)c) || c == '_' || c == ':' || c == '-' || c == '.' || (unsigned char)c >= 0x80;
    }

    std::string parse_name() {
        if (!at_name_start(peek())) fail("expected name");
        size_t start = pos;
        ++pos;
        while (pos < s.size() && at_name_char(s[pos])) ++pos;
        return s.substr(start, pos - start);
    }

    std::string lookup_ns(const std::string& prefix) const {
        for (auto it = ns_stack.rbegin(); it != ns_stack.rend(); ++it) {
            auto f = it->find(prefix);
            if (f != it->end()) return f->second;
        }
        return "";
    }

    // Expand a possibly-prefixed qname to {uri}local using in-scope namespaces.
    std::string expand(const std::string& qname, bool is_attr) {
        auto colon = qname.find(':');
        if (colon == std::string::npos) {
            if (is_attr) return qname;  // default ns does not apply to attributes
            std::string uri = lookup_ns("");
            return uri.empty() ? qname : "{" + uri + "}" + qname;
        }
        std::string prefix = qname.substr(0, colon);
        std::string local = qname.substr(colon + 1);
        if (prefix == "xml") return "{http://www.w3.org/XML/1998/namespace}" + local;
        std::string uri = lookup_ns(prefix);
        if (uri.empty()) fail("unbound prefix " + prefix);
        return "{" + uri + "}" + local;
    }

    std::string parse_entity_or_text_until(const std::string& stop_chars) {
        std::string out;
        while (pos < s.size() && stop_chars.find(s[pos]) == std::string::npos) {
            char c = s[pos];
            if (c == '&') {
                ++pos;
                if (consume('#')) {
                    bool hex = consume('x');
                    size_t start = pos;
                    while (pos < s.size() && (hex ? std::isxdigit((unsigned char)s[pos]) : std::isdigit((unsigned char)s[pos]))) ++pos;
                    unsigned long cp = std::strtoul(s.substr(start, pos - start).c_str(), nullptr, hex ? 16 : 10);
                    expect(';');
                    // encode as utf-8
                    if (cp < 0x80) out += (char)cp;
                    else if (cp < 0x800) {
                        out += (char)(0xC0 | (cp >> 6));
                        out += (char)(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        out += (char)(0xE0 | (cp >> 12));
                        out += (char)(0x80 | ((cp >> 6) & 0x3F));
                        out += (char)(0x80 | (cp & 0x3F));
                    } else {
                        out += (char)(0xF0 | (cp >> 18));
                        out += (char)(0x80 | ((cp >> 12) & 0x3F));
                        out += (char)(0x80 | ((cp >> 6) & 0x3F));
                        out += (char)(0x80 | (cp & 0x3F));
                    }
                } else {
                    size_t start = pos;
                    while (pos < s.size() && s[pos] != ';') ++pos;
                    std::string name = s.substr(start, pos - start);
                    expect(';');
                    if (name == "amp") out += '&';
                    else if (name == "lt") out += '<';
                    else if (name == "gt") out += '>';
                    else if (name == "quot") out += '"';
                    else if (name == "apos") out += '\'';
                    else out += "&" + name + ";";  // unknown entity kept verbatim
                }
            } else {
                out += c;
                ++pos;
            }
        }
        return out;
    }

    void skip_misc_prologue() {
        // skip xml declaration, comments, processing instructions, doctype
        for (;;) {
            skip_ws();
            if (consume_str("<?")) {
                while (pos < s.size() && !consume_str("?>")) ++pos;
            } else if (consume_str("<!--")) {
                while (pos < s.size() && !consume_str("-->")) ++pos;
            } else if (consume_str("<!DOCTYPE") || consume_str("<!doctype")) {
                int depth = 0;
                while (pos < s.size()) {
                    char c = s[pos++];
                    if (c == '[') ++depth;
                    else if (c == ']') --depth;
                    else if (c == '>' && depth <= 0) break;
                }
            } else break;
        }
    }

    // Clean implementation used for everything.
    ElementPtr parse_node() {
        expect('<');
        std::string qname = parse_name();
        ns_stack.push_back(ns_stack.back());

        auto elem = std::make_shared<Element>();
        std::vector<std::pair<std::string, std::string>> raw_attrs;

        for (;;) {
            skip_ws();
            if (consume_str("/>")) {
                finalize(elem, qname, raw_attrs);
                ns_stack.pop_back();
                return elem;
            }
            if (consume('>')) break;
            std::string aname = parse_name();
            skip_ws();
            expect('=');
            skip_ws();
            char quote = next();
            if (quote != '"' && quote != '\'') fail("expected attribute quote");
            std::string value = parse_entity_or_text_until(std::string(1, quote));
            expect(quote);
            raw_attrs.emplace_back(aname, value);
        }

        finalize(elem, qname, raw_attrs);

        // children / text
        std::string* text_target = &elem->text;
        Element* last_child = nullptr;
        for (;;) {
            if (pos >= s.size()) fail("unclosed element");
            if (consume_str("</")) {
                parse_name();
                skip_ws();
                expect('>');
                break;
            }
            if (consume_str("<!--")) {
                while (pos < s.size() && !consume_str("-->")) ++pos;
                continue;
            }
            if (consume_str("<![CDATA[")) {
                size_t end = s.find("]]>", pos);
                if (end == std::string::npos) fail("unterminated CDATA");
                std::string& target = last_child ? elem->children.back()->tail : elem->text;
                target += s.substr(pos, end - pos);
                pos = end + 3;
                continue;
            }
            if (consume_str("<?")) {
                while (pos < s.size() && !consume_str("?>")) ++pos;
                continue;
            }
            if (consume('<')) {
                --pos;
                auto child = parse_node();
                child->tail.clear();
                elem->children.push_back(child);
                last_child = elem->children.back().get();
                continue;
            }
            // text content
            std::string piece = parse_entity_or_text_until("<");
            std::string& target = last_child ? elem->children.back()->tail : elem->text;
            target += piece;
        }
        ns_stack.pop_back();
        return elem;
    }

    void finalize(ElementPtr& elem, const std::string& qname,
                  const std::vector<std::pair<std::string, std::string>>& raw_attrs) {
        // first pass: collect namespace declarations so sibling attrs can use them
        for (const auto& [name, value] : raw_attrs) {
            if (name == "xmlns") ns_stack.back()[""] = value;
            else if (name.rfind("xmlns:", 0) == 0) ns_stack.back()[name.substr(6)] = value;
        }
        elem->tag = expand(qname, false);
        for (const auto& [name, value] : raw_attrs) {
            if (name == "xmlns" || name.rfind("xmlns:", 0) == 0) continue;  // ET drops ns decls
            elem->attrs.push_back({expand(name, true), value});
        }
    }
};

}  // namespace

ElementPtr parse(const std::string& data) {
    // XML line-ending normalization: literal CRLF and CR become LF throughout
    // the entity before parsing (XML spec 2.11), exactly as expat does.
    std::string normalized;
    normalized.reserve(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        char c = data[i];
        if (c == '\r') {
            if (i + 1 < data.size() && data[i + 1] == '\n') ++i;
            normalized += '\n';
        } else {
            normalized += c;
        }
    }
    Parser p(normalized);
    p.skip_misc_prologue();
    auto root = p.parse_node();
    return root;
}

ElementPtr parse_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw ParseError("cannot open " + path);
    std::string data;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) data.append(buf, n);
    std::fclose(f);
    return parse(data);
}

namespace {

std::unordered_map<std::string, std::string>& ns_registry() {
    static std::unordered_map<std::string, std::string> reg = {
        {"http://www.w3.org/2000/svg", ""},
        {"http://www.w3.org/1999/xlink", "xlink"},
    };
    return reg;
}

std::string escape_text(const std::string& text) {
    std::string out = text;
    auto replace_all = [](std::string& str, const std::string& from, const std::string& to) {
        size_t p = 0;
        while ((p = str.find(from, p)) != std::string::npos) {
            str.replace(p, from.size(), to);
            p += to.size();
        }
    };
    if (out.find('&') != std::string::npos) replace_all(out, "&", "&amp;");
    if (out.find('<') != std::string::npos) replace_all(out, "<", "&lt;");
    if (out.find('>') != std::string::npos) replace_all(out, ">", "&gt;");
    return out;
}

std::string escape_attrib(const std::string& text) {
    std::string out = escape_text(text);
    auto replace_all = [](std::string& str, const std::string& from, const std::string& to) {
        size_t p = 0;
        while ((p = str.find(from, p)) != std::string::npos) {
            str.replace(p, from.size(), to);
            p += to.size();
        }
    };
    if (out.find('"') != std::string::npos) replace_all(out, "\"", "&quot;");
    if (out.find('\n') != std::string::npos) replace_all(out, "\n", "&#10;");
    if (out.find('\r') != std::string::npos) replace_all(out, "\r", "&#13;");
    return out;
}

// Split "{uri}local" into (uri, local); plain names get empty uri.
inline std::pair<std::string, std::string> split_ns(const std::string& tag) {
    if (!tag.empty() && tag[0] == '{') {
        auto close = tag.find('}');
        if (close != std::string::npos) return {tag.substr(1, close - 1), tag.substr(close + 1)};
    }
    return {"", tag};
}

struct Serializer {
    // qname resolution: uri -> prefix; mirrors ET's namespace collection.
    std::unordered_map<std::string, std::string> uri_to_prefix;
    int generated = 0;

    explicit Serializer(const Element& root) {
        // collect all uris used in tags and attribute names, document order
        std::vector<std::string> uris_in_order;
        auto scan = [&](const std::string& qname) {
            auto [uri, local] = split_ns(qname);
            if (!uri.empty() && std::find(uris_in_order.begin(), uris_in_order.end(), uri) == uris_in_order.end())
                uris_in_order.push_back(uri);
        };
        std::function<void(const Element&)> walk = [&](const Element& e) {
            scan(e.tag);
            for (const auto& a : e.attrs) scan(a.name);
            for (const auto& c : e.children) walk(*c);
        };
        walk(root);
        for (const auto& uri : uris_in_order) {
            auto reg = ns_registry().find(uri);
            if (reg != ns_registry().end()) {
                // registered prefix wins unless already taken
                uri_to_prefix[uri] = reg->second;
            } else {
                uri_to_prefix[uri] = "ns" + std::to_string(generated++);
            }
        }
    }

    std::string qname(const std::string& tag) const {
        auto [uri, local] = split_ns(tag);
        if (uri.empty()) return local;
        auto it = uri_to_prefix.find(uri);
        const std::string& prefix = it->second;
        return prefix.empty() ? local : prefix + ":" + local;
    }

    void serialize(const Element& e, std::string& out, bool is_root) {
        out += "<" + qname(e.tag);
        if (is_root) {
            // emit namespace declarations for all collected namespaces, in
            // prefix order mirroring ElementTree behaviour
            std::vector<std::pair<std::string, std::string>> decls;
            for (const auto& [uri, prefix] : uri_to_prefix) decls.emplace_back(prefix, uri);
            std::sort(decls.begin(), decls.end());
            for (const auto& [prefix, uri] : decls) {
                if (prefix.empty()) out += " xmlns=\"" + escape_attrib(uri) + "\"";
                else out += " xmlns:" + prefix + "=\"" + escape_attrib(uri) + "\"";
            }
        }
        for (const auto& a : e.attrs) {
            out += " " + qname(a.name) + "=\"" + escape_attrib(a.value) + "\"";
        }
        bool empty_elem = e.children.empty() && e.text.empty();
        if (empty_elem) {
            out += " />";
        } else {
            out += ">";
            out += escape_text(e.text);
            for (const auto& c : e.children) {
                serialize(*c, out, false);
                out += escape_text(c->tail);
            }
            out += "</" + qname(e.tag) + ">";
        }
        // tail of root element itself is not serialized by ET.tostring
    }
};

}  // namespace

void register_namespace(const std::string& prefix, const std::string& uri) {
    ns_registry()[uri] = prefix;
}

std::string tostring(const Element& root) {
    Serializer ser(root);
    std::string out;
    ser.serialize(root, out, true);
    // ET.tostring includes the element's own tail text
    out += escape_text(root.tail);
    return out;
}
namespace {

bool blank(const std::string& s) {
    for (char c : s)
        if (!isspace((unsigned char)c)) return false;
    return true;
}

}  // namespace

void indent(Element& root, const std::string& space, int level) {
    if (!root.children.empty()) {
        if (root.text.empty() || blank(root.text)) {
            root.text = "\n";
            for (int i = 0; i < level + 1; ++i) root.text += space;
        }
        for (const auto& child : root.children) indent(*child, space, level + 1);
        auto& last = root.children.back();
        if (last->tail.empty() || blank(last->tail)) {
            last->tail = "\n";
            for (int i = 0; i < level; ++i) last->tail += space;
        }
    }
    if (level && (root.tail.empty() || blank(root.tail))) {
        root.tail = "\n";
        for (int i = 0; i < level; ++i) root.tail += space;
    }
}

}  // namespace gr::xml
