// css.cpp - minimal tinycss2 + cssselect2 replication for <style> support.
// Covers the selector types found in real-world SVGs: type, universal, id,
// class, attribute presence/exact, descendant & child combinators, and the
// structural pseudo-classes cssselect2 resolves statically.

#include <functional>

#include "internal.hpp"

namespace gr::cairosvg {

namespace {

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r' || s[i] == '\f')) i++;
}

std::string parse_ident(const std::string& s, size_t& i) {
    size_t start = i;
    while (i < s.size()) {
        char ch = s[i];
        if (isalnum((unsigned char)ch) || ch == '-' || ch == '_' || (unsigned char)ch >= 0x80)
            i++;
        else if (ch == '\\' && i + 1 < s.size())
            i += 2;  // escaped char: treat as part of ident
        else
            break;
    }
    return s.substr(start, i - start);
}

// parse one compound selector: [type|*]? then (#id|.class|[attr]|:pseudo)*
bool parse_compound(const std::string& s, size_t& i, SimpleSelector& out) {
    bool any = false;
    if (i < s.size() && (isalpha((unsigned char)s[i]) || s[i] == '*' || s[i] == '_')) {
        out.type = parse_ident(s, i);
        if (!out.type.empty()) any = true;
    }
    while (i < s.size()) {
        char ch = s[i];
        if (ch == '#') {
            i++;
            std::string id = parse_ident(s, i);
            if (id.empty()) return false;
            out.ids.push_back(id);
            any = true;
        } else if (ch == '.') {
            i++;
            std::string cl = parse_ident(s, i);
            if (cl.empty()) return false;
            out.classes.push_back(cl);
            any = true;
        } else if (ch == '[') {
            i++;
            skip_ws(s, i);
            std::string name = parse_ident(s, i);
            skip_ws(s, i);
            std::string value;
            bool badop = false;
            if (i < s.size() && s[i] == '=') {
                i++;
                skip_ws(s, i);
                if (i < s.size() && (s[i] == '"' || s[i] == '\'')) {
                    char q = s[i++];
                    size_t start = i;
                    while (i < s.size() && s[i] != q) i++;
                    value = s.substr(start, i - start);
                    if (i < s.size()) i++;
                } else {
                    value = parse_ident(s, i);
                }
                skip_ws(s, i);
            } else if (i < s.size() && (s[i] == '~' || s[i] == '|' || s[i] == '^' || s[i] == '$' || s[i] == '*')) {
                badop = true;  // unsupported matcher operators - never match
                while (i < s.size() && s[i] != ']') i++;
            }
            if (i < s.size() && s[i] == ']') i++;
            if (name.empty()) return false;
            out.attrs.emplace_back(name, value);
            if (badop) out.never_matches = true;
            any = true;
        } else if (ch == ':') {
            i++;
            bool pseudo_element = false;
            if (i < s.size() && s[i] == ':') { i++; pseudo_element = true; }
            std::string pc = lower(parse_ident(s, i));
            if (i < s.size() && s[i] == '(') {
                // functional pseudo-class - consume but never match
                int depth = 0;
                while (i < s.size()) {
                    if (s[i] == '(') depth++;
                    else if (s[i] == ')') {
                        depth--;
                        if (depth == 0) { i++; break; }
                    }
                    i++;
                }
                out.never_matches = true;
            } else if (pseudo_element) {
                out.never_matches = true;
            } else if (pc == "first-child") out.pseudo |= 1;
            else if (pc == "last-child") out.pseudo |= 2;
            else if (pc == "only-child") out.pseudo |= 4;
            else if (pc == "root") out.pseudo |= 8;
            else if (pc == "empty") out.pseudo |= 16;
            else out.never_matches = true;  // :hover, :link etc. never match statically
            any = true;
        } else {
            break;
        }
    }
    return any;
}

// parse a complex selector: compound (combinator compound)*
bool parse_complex(const std::string& s, size_t& i, ComplexSelector& out) {
    bool first = true;
    while (i < s.size()) {
        size_t before = i;
        skip_ws(s, i);
        bool had_ws = i > before;
        if (i >= s.size()) break;
        char ch = s[i];
        if (ch == '>' || ch == '+' || ch == '~') {
            if (out.parts.empty()) return false;
            char comb = ch == '>' ? '>' : 's';  // siblings unsupported: never match
            i++;
            skip_ws(s, i);
            SimpleSelector comp;
            if (!parse_compound(s, i, comp)) return false;
            if (comb == 's') comp.never_matches = true;
            out.combinators.push_back(comb == '>' ? '>' : ' ');
            out.parts.push_back(comp);
            first = false;
            continue;
        }
        SimpleSelector comp;
        if (!parse_compound(s, i, comp)) break;
        if (!out.parts.empty()) {
            if (!had_ws) return false;  // contiguous compounds are consumed in one pass
            out.combinators.push_back(' ');
        } else if (!first) {
            // whitespace then new compound - descendant
            out.combinators.push_back(' ');
        }
        out.parts.push_back(comp);
        first = false;
    }
    if (out.parts.size() != out.combinators.size() + 1) return false;
    for (auto& p : out.parts) {
        out.a += (int)p.ids.size();
        out.b += (int)p.classes.size() + (int)p.attrs.size();
        int pcnt = 0;
        for (int bit : {1, 2, 4, 8, 16})
            if (p.pseudo & bit) pcnt++;
        out.b += pcnt;
        if (!p.type.empty() && p.type != "*") out.c += 1;
    }
    return !out.parts.empty();
}

bool match_compound(const SimpleSelector& sel, xml::Element& el,
                    const std::map<xml::Element*, xml::Element*>& parents) {
    if (sel.never_matches) return false;
    std::string tag = xml::local_name(el.tag);
    if (!sel.type.empty() && sel.type != "*" && sel.type != tag) return false;
    for (auto& id : sel.ids) {
        if (el.get("id", "") != id) return false;
    }
    for (auto& cl : sel.classes) {
        std::string cls = el.get("class", "");
        bool found = false;
        size_t pos = 0;
        while (pos <= cls.size()) {
            size_t end = cls.find_first_of(" \t\n\r\f", pos);
            std::string tok = cls.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
            if (tok == cl) { found = true; break; }
            if (end == std::string::npos) break;
            pos = end + 1;
        }
        if (!found) return false;
    }
    for (auto& av : sel.attrs) {
        auto v = el.get(av.first);
        if (!v) return false;
        if (!av.second.empty() && *v != av.second) return false;
    }
    if (sel.pseudo) {
        auto it = parents.find(&el);
        xml::Element* par = it != parents.end() ? it->second : nullptr;
        if ((sel.pseudo & 8) && par) return false;  // :root
        if (sel.pseudo & (1 | 2 | 4)) {
            if (!par) return false;
            int index = -1, count = 0;
            for (size_t k = 0; k < par->children.size(); k++) {
                if (par->children[k].get() == &el) index = (int)count;
                count++;
            }
            if ((sel.pseudo & 1) && index != 0) return false;
            if ((sel.pseudo & 2) && index != count - 1) return false;
            if ((sel.pseudo & 4) && count != 1) return false;
        }
        if (sel.pseudo & 16) {  // :empty - no element children and no text content
            if (!el.children.empty()) return false;
            if (!el.text.empty()) return false;
        }
    }
    return true;
}

bool match_complex(const ComplexSelector& sel, xml::Element& el,
                   const std::map<xml::Element*, xml::Element*>& parents, int part_index) {
    if (!match_compound(sel.parts[part_index], el, parents)) return false;
    if (part_index == 0) return true;
    char comb = sel.combinators[part_index - 1];
    auto it = parents.find(&el);
    xml::Element* par = it != parents.end() ? it->second : nullptr;
    if (!par) return false;
    if (comb == '>') return match_complex(sel, *par, parents, part_index - 1);
    while (par) {
        if (match_complex(sel, *par, parents, part_index - 1)) return true;
        auto it2 = parents.find(par);
        par = it2 != parents.end() ? it2->second : nullptr;
    }
    return false;
}

// strip comments and extract (prelude, content) rules from css text
void parse_css_rules(const std::string& css, std::vector<std::pair<std::string, std::string>>& out) {
    size_t i = 0;
    while (i < css.size()) {
        while (i < css.size()) {
            if (i + 1 < css.size() && css[i] == '/' && css[i + 1] == '*') {
                size_t end = css.find("*/", i + 2);
                i = end == std::string::npos ? css.size() : end + 2;
            } else if (css[i] == ' ' || css[i] == '\t' || css[i] == '\n' || css[i] == '\r' || css[i] == '\f')
                i++;
            else
                break;
        }
        if (i >= css.size()) break;
        if (css[i] == '@') {
            int depth = 0;
            while (i < css.size()) {
                if (css[i] == '{') depth++;
                else if (css[i] == '}') {
                    depth--;
                    if (depth == 0) { i++; break; }
                } else if (css[i] == ';' && depth == 0) { i++; break; }
                i++;
            }
            continue;
        }
        std::string prelude;
        bool ok = false;
        while (i < css.size()) {
            if (css[i] == '{') { ok = true; i++; break; }
            prelude += css[i++];
        }
        if (!ok) break;
        std::string content;
        int depth = 1;
        while (i < css.size()) {
            if (css[i] == '{') depth++;
            else if (css[i] == '}') {
                depth--;
                if (depth == 0) { i++; break; }
            }
            content += css[i++];
        }
        out.emplace_back(prelude, content);
    }
}

}  // namespace

Stylesheet parse_stylesheets(xml::Element& root) {
    Stylesheet sheet;
    std::function<void(xml::Element*, xml::Element*)> walk = [&](xml::Element* el, xml::Element* par) {
        sheet.parents[el] = par;
        for (auto& c : el->children) walk(c.get(), el);
    };
    walk(&root, nullptr);

    int order = 0;
    for (auto* el : root.iter()) {
        std::string tag = el->tag;
        std::string ns;
        auto pos = tag.rfind('}');
        std::string local = xml::local_name(tag);
        if (pos != std::string::npos && tag[0] == '{') ns = tag.substr(1, pos - 1);
        bool is_style = (local == "style") && (ns.empty() || ns == xml::SVG_NS);
        if (!is_style) continue;
        std::string type = el->get("type", "text/css");
        if (type != "text/css") continue;
        if (el->text.empty()) continue;

        std::vector<std::pair<std::string, std::string>> rules;
        parse_css_rules(el->text, rules);
        for (auto& rc : rules) {
            StyleRule rule;
            rule.order = order++;
            parse_declarations(rc.second, rule.normal, rule.important);
            std::vector<std::string> sels;
            std::string cur;
            int parens = 0, brackets = 0;
            for (char ch : rc.first) {
                if (ch == '(') parens++;
                if (ch == ')') parens--;
                if (ch == '[') brackets++;
                if (ch == ']') brackets--;
                if (ch == ',' && parens == 0 && brackets == 0) {
                    sels.push_back(cur);
                    cur.clear();
                } else {
                    cur += ch;
                }
            }
            if (!cur.empty()) sels.push_back(cur);
            for (auto& seltext : sels) {
                size_t idx = 0;
                ComplexSelector cs;
                std::string trimmed = strip(seltext);
                if (trimmed.empty()) continue;
                if (parse_complex(trimmed, idx, cs) && idx >= trimmed.size()) rule.selectors.push_back(cs);
            }
            if (!rule.selectors.empty()) sheet.rules.push_back(rule);
        }
    }
    return sheet;
}

// apply matching rules to node attrs, in cssselect2 specificity+order cascade
void apply_stylesheet(Node& node, xml::Element& el, const Stylesheet& sheet, bool important_pass) {
    struct Hit {
        int a, b, c, order;
        const std::vector<std::pair<std::string, std::string>>* decls;
    };
    std::vector<Hit> hits;
    for (auto& rule : sheet.rules) {
        const auto& decls = important_pass ? rule.important : rule.normal;
        if (decls.empty()) continue;
        int ba = -1, bb = 0, bc = 0;
        for (auto& sel : rule.selectors) {
            if (match_complex(sel, el, sheet.parents, (int)sel.parts.size() - 1)) {
                if (sel.a > ba || (sel.a == ba && (sel.b > bb || (sel.b == bb && sel.c >= bc)))) {
                    ba = sel.a;
                    bb = sel.b;
                    bc = sel.c;
                }
            }
        }
        if (ba >= 0) hits.push_back({ba, bb, bc, rule.order, &decls});
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y) {
        if (x.a != y.a) return x.a < y.a;
        if (x.b != y.b) return x.b < y.b;
        if (x.c != y.c) return x.c < y.c;
        return x.order < y.order;
    });
    for (auto& h : hits)
        for (auto& d : *h.decls) node.set(d.first, strip(d.second));
}

}  // namespace gr::cairosvg
