// Minimal GEOS C-API binding, loaded dynamically at runtime.
//
// shapely performs all planar Boolean operations through GEOS. To match its
// results bit-for-bit we bind the exact geos_c dll shipped inside the
// shapely wheel (GEOS 3.14.1), the same way cairo is bound for rasterization.
// Only the small, stable C API surface used by the region fitter is declared.
#pragma once

#include <cmath>
#include "../dll_dir.hpp"
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace gr::geos {

typedef void* ContextHandle;
typedef void* GeometryPtr;
typedef void* CoordSeqPtr;

struct Api {
    ContextHandle (*init_r)() = nullptr;
    void (*finish_r)(ContextHandle) = nullptr;
    CoordSeqPtr (*CoordSeq_create_r)(ContextHandle, unsigned int, int) = nullptr;
    int (*CoordSeq_setX_r)(ContextHandle, CoordSeqPtr, unsigned int, double) = nullptr;
    int (*CoordSeq_setY_r)(ContextHandle, CoordSeqPtr, unsigned int, double) = nullptr;
    const void* (*Geom_getCoordSeq_r)(ContextHandle, GeometryPtr) = nullptr;
    int (*CoordSeq_getX_r)(ContextHandle, CoordSeqPtr, unsigned int, double*) = nullptr;
    int (*CoordSeq_getY_r)(ContextHandle, CoordSeqPtr, unsigned int, double*) = nullptr;
    int (*CoordSeq_getSize_r)(ContextHandle, CoordSeqPtr, unsigned int*) = nullptr;
    GeometryPtr (*Geom_createLinearRing_r)(ContextHandle, CoordSeqPtr) = nullptr;
    GeometryPtr (*Geom_createPolygon_r)(ContextHandle, GeometryPtr, GeometryPtr*, unsigned int) = nullptr;
    GeometryPtr (*Geom_createCollection_r)(ContextHandle, int, GeometryPtr*, unsigned int) = nullptr;
    GeometryPtr (*UnaryUnion_r)(ContextHandle, GeometryPtr) = nullptr;
    GeometryPtr (*Union_r)(ContextHandle, GeometryPtr, GeometryPtr) = nullptr;
    GeometryPtr (*Intersection_r)(ContextHandle, GeometryPtr, GeometryPtr) = nullptr;
    GeometryPtr (*Difference_r)(ContextHandle, GeometryPtr, GeometryPtr) = nullptr;
    char (*Area_r)(ContextHandle, GeometryPtr, double*) = nullptr;
    char (*isValid_r)(ContextHandle, GeometryPtr) = nullptr;
    char (*isEmpty_r)(ContextHandle, GeometryPtr) = nullptr;
    char (*EqualsExact_r)(ContextHandle, GeometryPtr, GeometryPtr, double) = nullptr;
    int (*GeomTypeId_r)(ContextHandle, GeometryPtr) = nullptr;
    const void* (*GetExteriorRing_r)(ContextHandle, GeometryPtr) = nullptr;
    const void* (*GetInteriorRingN_r)(ContextHandle, GeometryPtr, int) = nullptr;
    int (*GetNumInteriorRings_r)(ContextHandle, GeometryPtr) = nullptr;
    int (*GetNumGeometries_r)(ContextHandle, GeometryPtr) = nullptr;
    const void* (*GetGeometryN_r)(ContextHandle, GeometryPtr, int) = nullptr;
    const void* (*GeomGetCoordSeq_r)(ContextHandle, GeometryPtr) = nullptr;
    GeometryPtr (*GeomGetPointN_r)(ContextHandle, GeometryPtr, int) = nullptr;
    int (*GeomGetNumPoints_r)(ContextHandle, GeometryPtr) = nullptr;
    int (*GeomGetX_r)(ContextHandle, GeometryPtr, double*) = nullptr;
    int (*GeomGetY_r)(ContextHandle, GeometryPtr, double*) = nullptr;
    void (*Geom_destroy_r)(ContextHandle, GeometryPtr) = nullptr;
    GeometryPtr (*Geom_clone_r)(ContextHandle, GeometryPtr) = nullptr;
};

inline Api& api() {
    static Api a = [] {
        Api out;
#ifdef _WIN32
        HMODULE mod = nullptr;
        // Prefer the exact dll bundled with the shapely wheel; it carries a
        // hash-suffixed name, so probe the runtime directory for it.
        // The runtime directory holds the exact dll copied from the shapely
        // wheel; fall back to a plain name for other platforms/layouts.
        const wchar_t* candidates[] = {
            L"geos_c-6dd9fd915eef8a7928285416bef1e666.dll",
            L"geos_c.dll",
        };
        // mod-integration: prefer the dll shipped inside the mod package
        if (!gr::dlllookup::search_dir().empty()) {
            for (const wchar_t* name : candidates) {
                std::string narrow = gr::dlllookup::full_path(std::string(name, name + wcslen(name)).c_str());
                std::wstring full(narrow.begin(), narrow.end());
                mod = LoadLibraryExW(full.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                if (mod) break;
            }
        }
        if (!mod) {
            for (const wchar_t* name : candidates) {
                mod = LoadLibraryW(name);
                if (mod) break;
            }
        }
        if (!mod) throw std::runtime_error("geos_c dll not found");
#else
        void* mod = dlopen("libgeos_c.so", RTLD_NOW | RTLD_LOCAL);
        if (!mod) throw std::runtime_error("libgeos_c not found");
#endif
        auto loadone = [&](auto& dst, const char* sym) {
#ifdef _WIN32
            void* addr = reinterpret_cast<void*>(GetProcAddress(mod, sym));
#else
            void* addr = dlsym(mod, sym);
#endif
            dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(addr);
            if (!dst) throw std::runtime_error(std::string("missing ") + sym);
        };
        loadone(out.init_r, "GEOS_init_r");
        loadone(out.finish_r, "GEOS_finish_r");
        loadone(out.CoordSeq_create_r, "GEOSCoordSeq_create_r");
        loadone(out.CoordSeq_setX_r, "GEOSCoordSeq_setX_r");
        loadone(out.CoordSeq_setY_r, "GEOSCoordSeq_setY_r");
        loadone(out.Geom_getCoordSeq_r, "GEOSGeom_getCoordSeq_r");
        loadone(out.CoordSeq_getX_r, "GEOSCoordSeq_getX_r");
        loadone(out.CoordSeq_getY_r, "GEOSCoordSeq_getY_r");
        loadone(out.CoordSeq_getSize_r, "GEOSCoordSeq_getSize_r");
        loadone(out.Geom_createLinearRing_r, "GEOSGeom_createLinearRing_r");
        loadone(out.Geom_createPolygon_r, "GEOSGeom_createPolygon_r");
        loadone(out.Geom_createCollection_r, "GEOSGeom_createCollection_r");
        loadone(out.UnaryUnion_r, "GEOSUnaryUnion_r");
        loadone(out.Union_r, "GEOSUnion_r");
        loadone(out.Intersection_r, "GEOSIntersection_r");
        loadone(out.Difference_r, "GEOSDifference_r");
        loadone(out.Area_r, "GEOSArea_r");
        loadone(out.isValid_r, "GEOSisValid_r");
        loadone(out.isEmpty_r, "GEOSisEmpty_r");
        loadone(out.EqualsExact_r, "GEOSEqualsExact_r");
        loadone(out.GeomTypeId_r, "GEOSGeomTypeId_r");
        loadone(out.GetExteriorRing_r, "GEOSGetExteriorRing_r");
        loadone(out.GetInteriorRingN_r, "GEOSGetInteriorRingN_r");
        loadone(out.GetNumInteriorRings_r, "GEOSGetNumInteriorRings_r");
        loadone(out.GetNumGeometries_r, "GEOSGetNumGeometries_r");
        loadone(out.GetGeometryN_r, "GEOSGetGeometryN_r");
        // shapely's vendored GEOS build does not export GEOSGeomGetCoordSeq at
        // all (neither plain nor _r); coordinate extraction must go through
        // GEOSGeomGetPointN + GEOSGeomGetX/Y instead.
        loadone(out.GeomGetPointN_r, "GEOSGeomGetPointN_r");
        loadone(out.GeomGetNumPoints_r, "GEOSGeomGetNumPoints_r");
        loadone(out.GeomGetX_r, "GEOSGeomGetX_r");
        loadone(out.GeomGetY_r, "GEOSGeomGetY_r");
        loadone(out.Geom_destroy_r, "GEOSGeom_destroy_r");
        loadone(out.Geom_clone_r, "GEOSGeom_clone_r");
        return out;
    }();
    return a;
}

// Reentrant contexts are cheap; keep one per thread like shapely does.
inline ContextHandle context() {
    thread_local ContextHandle ctx = api().init_r();
    return ctx;
}

constexpr int TYPE_POLYGON = 3;
constexpr int TYPE_MULTIPOLYGON = 6;
constexpr int TYPE_GEOMETRYCOLLECTION = 7;

// RAII owner for a GEOS geometry.
class Geom {
public:
    Geom() = default;
    explicit Geom(GeometryPtr g) : g_(g) {}
    Geom(const Geom&) = delete;
    Geom& operator=(const Geom&) = delete;
    Geom(Geom&& o) noexcept : g_(o.g_) { o.g_ = nullptr; }
    Geom& operator=(Geom&& o) noexcept {
        if (this != &o) {
            reset();
            g_ = o.g_;
            o.g_ = nullptr;
        }
        return *this;
    }
    ~Geom() { reset(); }

    void reset() {
        if (g_) {
            api().Geom_destroy_r(context(), g_);
            g_ = nullptr;
        }
    }
    GeometryPtr get() const { return g_; }
    GeometryPtr release() {
        GeometryPtr out = g_;
        g_ = nullptr;
        return out;
    }
    explicit operator bool() const { return g_ != nullptr; }

private:
    GeometryPtr g_ = nullptr;
};

inline Geom create_polygon(const std::vector<std::pair<double, double>>& coords) {
    // shapely closes unclosed rings by appending the first coordinate.
    std::vector<std::pair<double, double>> pts(coords.begin(), coords.end());
    if (!pts.empty() && (pts.front().first != pts.back().first || pts.front().second != pts.back().second))
        pts.push_back(pts.front());
    CoordSeqPtr cs = api().CoordSeq_create_r(context(), (unsigned int)pts.size(), 2);
    for (unsigned int i = 0; i < pts.size(); i++) {
        api().CoordSeq_setX_r(context(), cs, i, pts[i].first);
        api().CoordSeq_setY_r(context(), cs, i, pts[i].second);
    }
    GeometryPtr ring = api().Geom_createLinearRing_r(context(), cs);
    GeometryPtr p = api().Geom_createPolygon_r(context(), ring, nullptr, 0);
    return Geom(p);
}

inline GeometryPtr clone(GeometryPtr g) {
    return api().Geom_clone_r(context(), g);
}

// shapely union_all packs the inputs into a GeometryCollection in order and
// calls GEOSUnaryUnion on it (verified bit-identical empirically). The input
// geometries stay valid afterwards, matching python semantics, so clones are
// what the collection consumes.
inline Geom unary_union(const std::vector<GeometryPtr>& geoms) {
    if (geoms.empty()) return Geom();
    std::vector<GeometryPtr> copies;
    copies.reserve(geoms.size());
    for (GeometryPtr g : geoms) if (g) copies.push_back(clone(g));
    if (copies.empty()) return Geom();
    GeometryPtr coll = api().Geom_createCollection_r(context(), TYPE_GEOMETRYCOLLECTION,
                                                     copies.data(), (unsigned int)copies.size());
    GeometryPtr u = api().UnaryUnion_r(context(), coll);
    api().Geom_destroy_r(context(), coll);
    return Geom(u);
}

inline Geom unary_union_single(GeometryPtr g) {
    // unary_union of one geometry in python is still GEOSUnaryUnion on a
    // one-member collection - but python region_fit short-circuits it to the
    // geometry itself when len == 1, so this is only a convenience clone.
    return Geom(clone(g));
}

inline Geom union_(GeometryPtr a, GeometryPtr b) {
    return Geom(api().Union_r(context(), a, b));
}
inline Geom intersection(GeometryPtr a, GeometryPtr b) {
    return Geom(api().Intersection_r(context(), a, b));
}
inline Geom difference(GeometryPtr a, GeometryPtr b) {
    return Geom(api().Difference_r(context(), a, b));
}
inline double area(GeometryPtr g) {
    double v = 0;
    api().Area_r(context(), g, &v);
    return v;
}
inline bool is_valid(GeometryPtr g) { return api().isValid_r(context(), g) == 1; }
inline bool is_empty(GeometryPtr g) { return api().isEmpty_r(context(), g) == 1; }
inline bool equals_exact(GeometryPtr a, GeometryPtr b, double tol) {
    return api().EqualsExact_r(context(), a, b, tol) == 1;
}
inline int type_id(GeometryPtr g) { return api().GeomTypeId_r(context(), g); }

inline std::vector<std::pair<double, double>> ring_coords(const void* ring) {
    // GEOSGeomGetCoordSeq is unavailable in shapely's vendored dll; extract
    // point by point instead. Coordinates are exact bit copies either way.
    int n = api().GeomGetNumPoints_r(context(), const_cast<GeometryPtr>(ring));
    std::vector<std::pair<double, double>> out;
    if (n <= 0) return out;
    out.reserve((size_t)n);
    for (int i = 0; i < n; i++) {
        GeometryPtr pt = api().GeomGetPointN_r(context(), const_cast<GeometryPtr>(ring), i);
        if (!pt) break;
        double x = 0, y = 0;
        api().GeomGetX_r(context(), pt, &x);
        api().GeomGetY_r(context(), pt, &y);
        api().Geom_destroy_r(context(), pt);
        out.emplace_back(x, y);
    }
    return out;
}

// Extended surface for the normalization pass (shapely buffer/covers/etc).

namespace detail {
inline auto& ext_syms() {
    static struct Syms {
        GeometryPtr (*BufferWithStyle_r)(ContextHandle, GeometryPtr, double, int, int, int, double);
        char (*Covers_r)(ContextHandle, GeometryPtr, GeometryPtr);
        GeometryPtr (*PointOnSurface_r)(ContextHandle, GeometryPtr);
        GeometryPtr (*Geom_createPoint_r)(ContextHandle, CoordSeqPtr);
        GeometryPtr (*Geom_createLineString_r)(ContextHandle, CoordSeqPtr);
        GeometryPtr (*SymDifference_r)(ContextHandle, GeometryPtr, GeometryPtr);
        char (*Crosses_r)(ContextHandle, GeometryPtr, GeometryPtr);
        char (*Overlaps_r)(ContextHandle, GeometryPtr, GeometryPtr);
        GeometryPtr (*Polygonize_r)(ContextHandle, const GeometryPtr* const*, unsigned int);
        GeometryPtr (*ConstrainedDelaunayTriangulation_r)(ContextHandle, GeometryPtr);
        GeometryPtr (*GetCentroid_r)(ContextHandle, GeometryPtr);
        char (*Length_r)(ContextHandle, GeometryPtr, double*);
        char (*isSimple_r)(ContextHandle, GeometryPtr);
    } syms = [] {
        Syms s{};
#ifdef _WIN32
        (void)api();
        HMODULE mod = GetModuleHandleW(L"geos_c-6dd9fd915eef8a7928285416bef1e666.dll");
        if (!mod) mod = GetModuleHandleW(L"geos_c.dll");
        if (!mod) throw std::runtime_error("geos_c module handle not found");
        auto loadone = [&](auto& dst, const char* sym) {
            void* addr = reinterpret_cast<void*>(GetProcAddress(mod, sym));
            dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(addr);
            if (!dst) throw std::runtime_error(std::string("missing ") + sym);
        };
#else
        (void)api();
        void* mod = dlopen("libgeos_c.so", RTLD_NOW | RTLD_LOCAL);
        auto loadone = [&](auto& dst, const char* sym) {
            void* addr = dlsym(mod, sym);
            dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(addr);
            if (!dst) throw std::runtime_error(std::string("missing ") + sym);
        };
#endif
        loadone(s.BufferWithStyle_r, "GEOSBufferWithStyle_r");
        loadone(s.Covers_r, "GEOSCovers_r");
        loadone(s.PointOnSurface_r, "GEOSPointOnSurface_r");
        loadone(s.Geom_createPoint_r, "GEOSGeom_createPoint_r");
        loadone(s.Geom_createLineString_r, "GEOSGeom_createLineString_r");
        loadone(s.SymDifference_r, "GEOSSymDifference_r");
        loadone(s.Crosses_r, "GEOSCrosses_r");
        loadone(s.Overlaps_r, "GEOSOverlaps_r");
        loadone(s.Polygonize_r, "GEOSPolygonize_r");
        loadone(s.ConstrainedDelaunayTriangulation_r, "GEOSConstrainedDelaunayTriangulation_r");
        loadone(s.GetCentroid_r, "GEOSGetCentroid_r");
        loadone(s.Length_r, "GEOSLength_r");
        loadone(s.isSimple_r, "GEOSisSimple_r");
        return s;
    }();
    return syms;
}
}  // namespace detail

// shapely buffer(): GEOSBufferWithStyle with the style enums passed through.
// cap: round=1 flat=2 square=3; join: round=1 mitre=2 bevel=3 (GEOS values).
inline Geom buffer_with_style(GeometryPtr g, double width, int quad_segs,
                              int cap_style, int join_style, double mitre_limit) {
    return Geom(detail::ext_syms().BufferWithStyle_r(context(), g, width, quad_segs,
                                                     cap_style, join_style, mitre_limit));
}

inline bool covers(GeometryPtr a, GeometryPtr b) {
    return detail::ext_syms().Covers_r(context(), a, b) == 1;
}

// shapely representative_point(): GEOSPointOnSurface.
inline Geom point_on_surface(GeometryPtr g) {
    return Geom(detail::ext_syms().PointOnSurface_r(context(), g));
}

inline Geom create_point(double x, double y) {
    CoordSeqPtr cs = api().CoordSeq_create_r(context(), 1, 2);
    api().CoordSeq_setX_r(context(), cs, 0, x);
    api().CoordSeq_setY_r(context(), cs, 0, y);
    return Geom(detail::ext_syms().Geom_createPoint_r(context(), cs));
}

inline double point_x(GeometryPtr g) {
    double v = 0;
    api().GeomGetX_r(context(), g, &v);
    return v;
}
inline double point_y(GeometryPtr g) {
    double v = 0;
    api().GeomGetY_r(context(), g, &v);
    return v;
}

// LineString from exactly the given vertices (no closure).
inline Geom create_linestring(const std::vector<std::pair<double, double>>& coords) {
    CoordSeqPtr cs = api().CoordSeq_create_r(context(), (unsigned int)coords.size(), 2);
    for (unsigned int i = 0; i < coords.size(); i++) {
        api().CoordSeq_setX_r(context(), cs, i, coords[i].first);
        api().CoordSeq_setY_r(context(), cs, i, coords[i].second);
    }
    return Geom(detail::ext_syms().Geom_createLineString_r(context(), cs));
}

// shapely Polygon(xy, holes=...): exterior ring plus interior rings, each
// auto-closed by shapely if needed.
inline Geom create_polygon_with_holes(const std::vector<std::pair<double, double>>& shell,
                                      const std::vector<std::vector<std::pair<double, double>>>& holes) {
    auto make_ring = [](const std::vector<std::pair<double, double>>& coords) {
        std::vector<std::pair<double, double>> pts(coords.begin(), coords.end());
        if (!pts.empty() && (pts.front().first != pts.back().first || pts.front().second != pts.back().second))
            pts.push_back(pts.front());
        CoordSeqPtr cs = api().CoordSeq_create_r(context(), (unsigned int)pts.size(), 2);
        for (unsigned int i = 0; i < pts.size(); i++) {
            api().CoordSeq_setX_r(context(), cs, i, pts[i].first);
            api().CoordSeq_setY_r(context(), cs, i, pts[i].second);
        }
        return api().Geom_createLinearRing_r(context(), cs);
    };
    GeometryPtr shell_ring = make_ring(shell);
    std::vector<GeometryPtr> hole_rings;
    hole_rings.reserve(holes.size());
    for (const auto& h : holes) hole_rings.push_back(make_ring(h));
    GeometryPtr p = api().Geom_createPolygon_r(context(), shell_ring,
                                               hole_rings.empty() ? nullptr : hole_rings.data(),
                                               (unsigned int)hole_rings.size());
    return Geom(p);
}

inline Geom symmetric_difference(GeometryPtr a, GeometryPtr b) {
    return Geom(detail::ext_syms().SymDifference_r(context(), a, b));
}
inline bool crosses(GeometryPtr a, GeometryPtr b) {
    return detail::ext_syms().Crosses_r(context(), a, b) == 1;
}
inline bool overlaps(GeometryPtr a, GeometryPtr b) {
    return detail::ext_syms().Overlaps_r(context(), a, b) == 1;
}
inline bool is_simple(GeometryPtr g) {
    return detail::ext_syms().isSimple_r(context(), g) == 1;
}
inline double length(GeometryPtr g) {
    double v = 0;
    detail::ext_syms().Length_r(context(), g, &v);
    return v;
}

// shapely polygonize(lines): pack linestrings into a GeometryCollection in
// order, GEOSPolygonize it, iterate the resulting collection's parts.
inline Geom polygonize(const std::vector<GeometryPtr>& lines) {
    // GEOSPolygonize_r takes an array of geometry pointers + count directly
    // (the shapely lib.polygonize calling convention) - NOT a collection.
    return Geom(detail::ext_syms().Polygonize_r(context(), reinterpret_cast<const GeometryPtr* const*>(lines.data()), (unsigned int)lines.size()));
}

// shapely constrained_delaunay_triangles(polygon): GeometryCollection of
// triangle polygons.
inline Geom constrained_delaunay(GeometryPtr g) {
    return Geom(detail::ext_syms().ConstrainedDelaunayTriangulation_r(context(), g));
}

// shapely centroid: GEOSGetCentroid point geometry.
inline Geom centroid(GeometryPtr g) {
    return Geom(detail::ext_syms().GetCentroid_r(context(), g));
}

// shapely buffer(0) with defaults: quad_segs=8, cap round(1), join round(1),
// mitre 5.0 - the invalid-polygon repair idiom.
inline Geom buffer_zero(GeometryPtr g) {
    return Geom(detail::ext_syms().BufferWithStyle_r(context(), g, 0.0, 8, 1, 1, 5.0));
}

}  // namespace gr::geos
