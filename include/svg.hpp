#pragma once

#include <Geode/Geode.hpp>
#include <asp/fs.hpp>

// Front-end interface between the editor hook (main.cpp / popups) and the
// georeconstruct engine copied under src/engine/. The pipeline is:
//   Parser  — reads the svg file text (optionally stripping strokes)
//   Renderer — runs the reconstruction engine and converts its primitive
//              instances into GD object placement commands

namespace svg {

struct ParseOptions {
    bool ignoreStroke = false;
};

struct SVG {
    std::string text;
};

struct Parser {
    asp::fs::Path file;
    ParseOptions config;

    geode::Result<SVG> Parse();
};

struct RenderOptions {
    // engine quality preset: fast, medium or high
    std::string qualityPreset = "fast";
    short layer = 0;
    cocos2d::CCPoint position = {0.f, 0.f};
};

struct ObjCommand {
    uint16_t key;

    cocos2d::CCPoint pos;

    float scaleX;
    float scaleY;

    float rotX;
    float rotY;

    bool flipX = false;
    bool flipY = false;

    uint32_t colorKey;
};

struct RenderResult {
    std::vector<ObjCommand> commands;
    std::unordered_set<uint32_t> usedColors;
};

struct Renderer {
    SVG svg;

    RenderOptions config;

    RenderResult RenderSVG();

    uint32_t NewColor(cocos2d::_ccColor3B color);

    std::unordered_set<uint32_t> usedColors;
};

int packColor(cocos2d::ccColor3B c);

cocos2d::ccColor3B UnpackColor(uint32_t c);

// The mod carries two independent pipelines: the bit-exact georeconstruct
// engine (windows only, its exactness rides on windows x64 binary artifacts)
// and hexagon80's original nanosvg/agg/earcut raster tracer (portable, used
// on android and available on windows as an alternative).

enum class Backend { Exact, Legacy };

struct ConvertOptions {
    Backend backend = Backend::Exact;

    bool ignoreStroke = false;
    short layer = 0;
    cocos2d::CCPoint position = {0.f, 0.f};

    // exact backend quality preset: fast, medium or high
    std::string qualityPreset = "fast";

    // legacy backend detail control, 1-100 like the original mod
    float legacyQuality = 50.f;
};

geode::Result<RenderResult> convertSVG(asp::fs::Path const& file, ConvertOptions const& options);

} //namespace svg
