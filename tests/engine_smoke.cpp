// offline smoke test: run the georeconstruct engine on an svg with the mod's
// bundled dlls, then exercise the svg-output parsing used by the mod.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "engine.hpp"
#include "dll_dir.hpp"
#include "svg/xml.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: engine_smoke <svg-file> <dll-dir>\n");
        return 2;
    }
    gr::dlllookup::set_search_dir(argv[2]);

    std::ifstream in(argv[1], std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();

    auto settings = gr::QualitySettings::from_preset("fast");
    gr::ReconstructionEngine engine(settings);

    gr::ReconstructionResult result;
    try {
        result = engine.reconstruct(text);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "engine threw: %s\n", e.what());
        return 1;
    }

    std::printf("instances: %zu\n", result.instances.size());
    std::printf("output svg bytes: %zu\n", result.svg.size());
    std::printf("iou: %.4f coverage missing: %.4f protrusion: %.4f\n", result.metrics.iou,
                result.metrics.missing_fraction, result.metrics.protrusion_fraction);

    // parse output the way the mod does
    auto root = gr::xml::parse(result.svg);
    int count = 0;
    int withMatrix = 0;
    for (auto* el : root->iter()) {
        if (!el->get("data-primitive")) continue;
        ++count;
        if (el->get("data-matrix") && el->get("data-primitive") && el->get("data-color")) ++withMatrix;
    }
    std::printf("primitive-instance groups: %d, fully attributed: %d\n", count, withMatrix);
    if (count == 0 || count != withMatrix) {
        std::fprintf(stderr, "FAIL: output parsing incomplete\n");
        return 1;
    }
    if ((int)result.instances.size() != count) {
        std::printf("note: instances.size() differs from group count\n");
    }
    std::printf("SMOKE-OK\n");
    return 0;
}
