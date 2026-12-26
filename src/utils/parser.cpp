#include <svg.hpp>
#include <regex>

using namespace geode::prelude;
using namespace svg;

namespace {

// Best-effort stroke stripping for the "ignore stroke" option: the new engine
// faithfully recreates vector art including strokes, so the only way to drop
// them is preprocessing the markup. Covers the common cases (inline stroke
// attributes); stylesheet-defined strokes are left alone.
std::string stripStrokeAttributes(std::string text) {
    static const std::regex strokeAttr(
        R"(\sstroke(-width|-opacity|-linecap|-linejoin|-miterlimit|-dasharray|-dashoffset)?="[^"]*")",
        std::regex::icase);
    return std::regex_replace(std::move(text), strokeAttr, "");
}

} // namespace

geode::Result<SVG> Parser::Parse() {
    auto read = file::readString(file);
    if (read.isErr()) return Err("Unable to read the SVG file!");

    SVG doc;
    doc.text = read.unwrap();

    if (doc.text.find("<svg") == std::string::npos)
        return Err("File does not look like an SVG!");

    if (config.ignoreStroke)
        doc.text = stripStrokeAttributes(std::move(doc.text));

    return Ok(doc);
}

int svg::packColor(ccColor3B c) {
    return (c.r << 16) | (c.g << 8) | c.b;
}

ccColor3B svg::UnpackColor(uint32_t key) {
    ccColor3B c;

    c.r = (key >> 16) & 0xFF;
    c.g = (key >> 8) & 0xFF;
    c.b = key & 0xFF;

    return c;
}
