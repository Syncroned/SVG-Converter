#include <svg.hpp>

#include <cmath>

#include <engine.hpp>
#include <svg/xml.hpp>

using namespace geode::prelude;
using namespace svg;

// ---------------------------------------------------------------------------
// primitive -> GD object mapping
//
// square                  -> 211  "Colored Inner Square"
// slope                   -> 693  "Decorative Colored Slope"
// quarter-circle          -> 1837 "Large Quarter Circle"
// quarter-circle-outline  -> 1835 "Large Quarter Circle Outline"
// full-circle             -> 3621 "Circle"
// ---------------------------------------------------------------------------

namespace {

constexpr int KEY_SQUARE = 211;
constexpr int KEY_SLOPE = 693;
constexpr int KEY_QUARTER_CIRCLE = 1837;
constexpr int KEY_QUARTER_CIRCLE_OUTLINE = 1835;
constexpr int KEY_FULL_CIRCLE = 3621;

// minimal affine helper, svg matrix() convention:
//   x' = a x + c y + e
//   y' = b x + d y + f
struct Affine {
    double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;

    static Affine identity() { return {}; }

    // this * rhs — apply rhs first, then this
    Affine operator*(const Affine& rhs) const {
        Affine out;
        out.a = a * rhs.a + c * rhs.b;
        out.b = b * rhs.a + d * rhs.b;
        out.c = a * rhs.c + c * rhs.d;
        out.d = b * rhs.c + d * rhs.d;
        out.e = a * rhs.e + c * rhs.f + e;
        out.f = b * rhs.e + d * rhs.f + f;
        return out;
    }

    std::pair<double, double> apply(double x, double y) const {
        return {a * x + c * y + e, b * x + d * y + f};
    }
};

// ---------------------------------------------------------------------------
// primitive -> object calibration
//
// Sprite geometry measured from the game's sprite sheets (GJ_GameSheet-uhd):
// every one of the five objects renders its shape inside the same 30x30 unit
// cell centered on the object origin, and the shape semantics line up with
// the engine primitives corner-for-corner:
//   - 211  inner square: solid square filling the whole cell
//   - 693  slope: right triangle, right angle at visual bottom-right,
//     hypotenuse bottom-left -> top-right — same as the primitive in its
//     y-down unit square
//   - 1837 large quarter circle: circle center at visual bottom-right corner,
//     radius 30 — primitive center at unit square corner (1,1), radius 1
//   - 1835 outline: same center/orientation, outer 30 inner 27 — primitive
//     outer 1.0 inner 0.9 (same 0.9 ratio)
//   - 3621 circle: disk centered, radius 15 — primitive inscribed circle
// Because of that a single cell bijection calibrates all five: the shape in
// the engine's y-down unit square [0,1]^2 maps onto the object-local cell
// [-15,15]^2 (y-up) with the visual orientation preserved:
//     x_l = 30 x_u - 15 ; y_l = 15 - 30 y_u
// Tinv below is the inverse (object local -> unit square).
// ---------------------------------------------------------------------------

Affine unitSquareFromLocal() {
    // x_u = (x_l + 15) / 30 ; y_u = (15 - y_l) / 30
    Affine t;
    t.a = 1.0 / 30.0; t.e = 0.5;
    t.d = -1.0 / 30.0; t.f = 0.5;
    return t;
}

int objectKeyFor(const std::string& primitive) {
    if (primitive == "square") return KEY_SQUARE;
    if (primitive == "slope") return KEY_SLOPE;
    if (primitive == "quarter-circle") return KEY_QUARTER_CIRCLE;
    if (primitive == "quarter-circle-outline") return KEY_QUARTER_CIRCLE_OUTLINE;
    return KEY_FULL_CIRCLE;
}

bool parseMatrix(const std::string& text, Affine& out) {
    // matrix(a b c d e f)
    auto open = text.find('(');
    auto close = text.find(')', open);
    if (open == std::string::npos || close == std::string::npos) return false;
    std::string inner = text.substr(open + 1, close - open - 1);
    double vals[6];
    size_t pos = 0;
    for (int i = 0; i < 6; ++i) {
        while (pos < inner.size() && (inner[pos] == ' ' || inner[pos] == ',')) ++pos;
        if (pos >= inner.size()) return false;
        char* end = nullptr;
        vals[i] = std::strtod(inner.c_str() + pos, &end);
        if (end == inner.c_str() + pos) return false;
        pos = (size_t)(end - inner.c_str());
    }
    out.a = vals[0]; out.b = vals[1]; out.c = vals[2];
    out.d = vals[3]; out.e = vals[4]; out.f = vals[5];
    return true;
}

ccColor3B parseHexColor(const std::string& text) {
    if (text.size() == 7 && text[0] == '#') {
        unsigned v = (unsigned)std::strtoul(text.c_str() + 1, nullptr, 16);
        return ccc3((v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF);
    }
    // svg shorthand #rgb — the engine emits e.g. #000 for black
    if (text.size() == 4 && text[0] == '#') {
        auto nib = [](char c) -> unsigned {
            if (c >= '0' && c <= '9') return (unsigned)(c - '0');
            if (c >= 'a' && c <= 'f') return (unsigned)(c - 'a' + 10);
            if (c >= 'A' && c <= 'F') return (unsigned)(c - 'A' + 10);
            return 0;
        };
        unsigned r = nib(text[1]), g = nib(text[2]), b = nib(text[3]);
        return ccc3((r << 4) | r, (g << 4) | g, (b << 4) | b);
    }
    return ccc3(255, 255, 255);
}

} // namespace

uint32_t Renderer::NewColor(ccColor3B color) {
    uint32_t key = packColor(color);
    usedColors.insert(key);
    return key;
}

RenderResult Renderer::RenderSVG() {
    usedColors.clear();

    // the fast preset already reconstructs with very high accuracy (MOAI:
    // IoU 0.998 in ~3s) - higher presets mostly cost time in the editor
    gr::QualitySettings settings;
    try {
        settings = gr::QualitySettings::from_preset(config.qualityPreset);
    } catch (...) {
        settings = gr::QualitySettings::from_preset("fast");
    }
    gr::ReconstructionEngine engine(settings);

    gr::ReconstructionResult result;
    try {
        result = engine.reconstruct(svg.text, "", false);  // instances+svg only, no metrics raster pass
    } catch (const std::exception& e) {
        log::error("engine error: {}", e.what());
        return {{}, {}};
    }

    log::info("engine finished: {} instances, {} output bytes",
        result.instances.size(), result.svg.size());

    if (result.instances.empty() || result.svg.empty())
        return {{}, {}};

    // parse the engine output svg: every primitive-instance group carries its
    // final affine matrix (in svg user units) and color
    gr::xml::ElementPtr root;
    try {
        root = gr::xml::parse(result.svg);
    } catch (const std::exception& e) {
        log::error("output parse error: {}", e.what());
        return {{}, {}};
    }

    struct RawInstance {
        std::string primitive;
        Affine matrix;
        ccColor3B color;
    };
    std::vector<RawInstance> raw;

    for (auto* el : root->iter()) {
        // vectorfit output attaches the data attributes to flat <use>
        // elements, the legacy exporter wraps them in <g class=
        // "primitive-instance"> — accept either, the attributes are the key
        auto prim = el->get("data-primitive");
        auto mat = el->get("data-matrix");
        auto col = el->get("data-color");
        if (!prim || !mat || !col) continue;

        RawInstance ri;
        ri.primitive = *prim;
        if (!parseMatrix(*mat, ri.matrix)) continue;
        ri.color = parseHexColor(*col);
        raw.push_back(std::move(ri));
    }

    if (raw.empty()) return {{}, {}};

    // the artwork is centered on the user's position using the svg viewBox
    // center — the logical frame of the art rather than the spread of object
    // origins, which outliers would skew
    double centerX = 0, centerY = 0;
    if (auto vb = root->get("viewBox")) {
        double vals[4] = {0, 0, 0, 0};
        size_t pos = 0;
        int got = 0;
        for (; got < 4; ++got) {
            while (pos < vb->size() && ((*vb)[pos] == ' ' || (*vb)[pos] == ',')) ++pos;
            if (pos >= vb->size()) break;
            char* end = nullptr;
            vals[got] = std::strtod(vb->c_str() + pos, &end);
            if (end == vb->c_str() + pos) break;
            pos = (size_t)(end - vb->c_str());
        }
        if (got == 4) {
            centerX = vals[0] + vals[2] * 0.5;
            centerY = vals[1] + vals[3] * 0.5;
        }
    }

    // convert every piece into GD-space object commands
    constexpr double RAD2DEG = 180.0 / 3.14159265358979323846;

    std::vector<ObjCommand> out;
    out.reserve(raw.size());

    struct Pending {
        ObjCommand cmd;
        double cx, cy;
    };
    std::vector<Pending> pending;
    pending.reserve(raw.size());

    for (auto& ri : raw) {
        int key = objectKeyFor(ri.primitive);

        // y-flip into GD coordinates
        Affine flip;
        flip.d = -1;

        Affine o = flip * ri.matrix * unitSquareFromLocal();

        // object-local axis images
        double cxX = o.a, cxY = o.b;   // column 1: image of local x
        double cyX = o.c, cyY = o.d;   // column 2: image of local y

        double det = cxX * cyY - cxY * cyX;

        ObjCommand cmd;
        cmd.key = (uint16_t)key;

        if (det < 0) {
            // reflection — represent through the object's flipX flag
            cmd.flipX = true;
            cxX = -cxX;
            cxY = -cxY;
        }

        double scaleX = std::hypot(cxX, cxY);
        double scaleY = std::hypot(cyX, cyY);
        if (scaleX < 1e-9 || scaleY < 1e-9) continue;

        // cocos: local x axis rotates with rotationY, y axis with rotationX
        cmd.scaleX = (float)scaleX;
        cmd.scaleY = (float)scaleY;
        cmd.rotY = (float)(-std::atan2(cxY, cxX) * RAD2DEG);
        cmd.rotX = (float)(std::atan2(cyX, cyY) * RAD2DEG);

        cmd.colorKey = NewColor(ri.color);

        // temporary position — centered later
        cmd.pos = CCPoint((float)o.e, (float)o.f);

        pending.push_back({cmd, o.e, o.f});
    }

    if (pending.empty()) return {{}, {}};

    // shift everything so the viewBox center lands on the configured position;
    // object centers in GD space are y-flipped, so the center is too
    for (auto& p : pending) {
        ObjCommand cmd = p.cmd;
        cmd.pos.x = (float)(p.cx - centerX) + config.position.x;
        cmd.pos.y = (float)(p.cy + centerY) + config.position.y;
        out.push_back(cmd);
    }

    return {out, usedColors};
}
