#include <fstream>
#include <iostream>
#include <sstream>
#include "engine.hpp"
#include "dll_dir.hpp"
int main(int argc, char** argv) {
    gr::dlllookup::set_search_dir(argv[3]);
    std::ifstream in(argv[1], std::ios::binary);
    std::ostringstream ss; ss << in.rdbuf();
    auto settings = gr::QualitySettings::from_preset("fast");
    gr::ReconstructionEngine engine(settings);
    auto result = engine.reconstruct(ss.str());
    std::ofstream out(argv[2], std::ios::binary);
    out << result.svg;
    return 0;
}
