#pragma once

// Mod-integration addition (not part of the upstream engine):
// the engine's runtime dependencies (openblas, geos, cairo + deps) ship inside
// the .geode package and land in the mod's resources directory, which is not on
// the OS dll search path. The mod calls gr::dlllookup::set_search_dir() once at
// init; the binding loaders (lapack_bind/geos_bind/cairo_bind) then try the
// full path inside that directory before falling back to plain-name loading.

#include <string>

namespace gr::dlllookup {

inline std::string& storage() {
    static std::string dir;
    return dir;
}

inline void set_search_dir(const std::string& dir) { storage() = dir; }

inline const std::string& search_dir() { return storage(); }

// "<dir>/<name>" when a search dir is set, otherwise just name
inline std::string full_path(const char* name) {
    const std::string& dir = storage();
    if (dir.empty()) return name;
    std::string out = dir;
    if (!out.empty() && out.back() != '/' && out.back() != '\\') out += '\\';
    out += name;
    return out;
}

}  // namespace gr::dlllookup
