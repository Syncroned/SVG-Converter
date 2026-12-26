#include <svg.hpp>
#include <svg_legacy.hpp>

using namespace geode::prelude;

namespace svg {

static Result<RenderResult> convertLegacy(asp::fs::Path const& file, ConvertOptions const& options) {
    legacy::Parser parser;
    parser.file = file;
    parser.config.ignoreStroke = options.ignoreStroke;

    auto parsed = parser.Parse();
    if (!parsed) return Err(parsed.unwrapErr());

    legacy::Renderer renderer;
    renderer.svg = std::move(parsed).unwrap();
    renderer.config.quality = options.legacyQuality;
    renderer.config.position = options.position;

    return Ok(renderer.RenderSVG());
}

Result<RenderResult> convertSVG(asp::fs::Path const& file, ConvertOptions const& options) {
#ifdef GEODE_IS_WINDOWS
    if (options.backend == Backend::Exact) {
        Parser parser;
        parser.file = file;
        parser.config.ignoreStroke = options.ignoreStroke;

        auto parsed = parser.Parse();
        if (!parsed) return Err(parsed.unwrapErr());

        Renderer renderer;
        renderer.svg = std::move(parsed).unwrap();
        renderer.config.qualityPreset = options.qualityPreset;
        renderer.config.position = options.position;

        return Ok(renderer.RenderSVG());
    }
#endif

    return convertLegacy(file, options);
}

} // namespace svg
