cmake_minimum_required(VERSION 3.29)

# fix for command too long
set(CMAKE_NINJA_FORCE_RESPONSE_FILE ON CACHE INTERNAL "")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if ("${CMAKE_SYSTEM_NAME}" STREQUAL "iOS" OR IOS)
    set(CMAKE_OSX_ARCHITECTURES "arm64")
else()
    set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64")
endif()

set(CMAKE_CXX_VISIBILITY_PRESET hidden)

project(SVGConverter VERSION 0.1.0)

# the engine's runtime dlls are pinned binary artifacts of the bit-exactness
# replication (pypi wheels + msys2 packages); fetch + hash-verify them at
# configure time instead of committing ~45mb of binaries to git
if (WIN32)
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
    include(FetchEngineDlls)
    fetch_engine_dlls("${CMAKE_CURRENT_SOURCE_DIR}/resources/dlls")
endif()


if (WIN32)
    set(CMAKE_CXX_FLAGS_DEBUG
        "${CMAKE_CXX_FLAGS_DEBUG} -D_ITERATOR_DEBUG_LEVEL=0"
        CACHE STRING "Debug compiler flags" FORCE
    )

    add_compile_definitions(_ITERATOR_DEBUG_LEVEL=0)
endif()

if (NOT DEFINED ENV{GEODE_SDK})
    message(FATAL_ERROR "Unable to find Geode SDK! Please define GEODE_SDK environment variable to point to Geode")
else()
    message(STATUS "Found Geode: $ENV{GEODE_SDK}")
endif()

add_subdirectory($ENV{GEODE_SDK} ${CMAKE_CURRENT_BINARY_DIR}/geode)

# boost is used header-only (boost::geometry) by the engine; the headers are
# vendored under third-party/georeconstruct/boost-include (copied from the
# engine repo) so no download is needed
add_library(boost_headers INTERFACE)
target_include_directories(boost_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third-party/georeconstruct/boost-include"
)

# ---------------------------------------------------------------------------
# georeconstruct engine (copied from better-svg-algo/cpp, see src/engine/).
# Built as a separate static library: it is C++17 (the mod itself is C++23)
# and needs strict floating point semantics (/fp:strict) since its numeric
# pipeline was validated against the python reference with no fp contraction.
# Most engine files sync verbatim from upstream, but these are mod-authoritative
# integration forks and must NOT be overwritten when syncing:
#   exact/xss_argsort.cpp   - runtime AVX2 guard with fallback (user machines)
#   exact/lapack_bind.hpp   - loads dlls from the mod resources dir
#   exact/geos_bind.hpp     - loads dlls from the mod resources dir
#   raster/cairo_bind.hpp   - loads dlls from the mod resources dir
#   vectorfit/trf.cpp       - dll loading integration
# ---------------------------------------------------------------------------

if (WIN32)
file(GLOB_RECURSE ENGINE_SOURCES CONFIGURE_DEPENDS src/engine/*.cpp)

file(GLOB LUNASVG_SOURCES CONFIGURE_DEPENDS third-party/georeconstruct/lunasvg-3.4.0/source/*.cpp)
file(GLOB PLUTOVG_SOURCES CONFIGURE_DEPENDS third-party/georeconstruct/plutovg-1.3.2/source/*.c)
file(GLOB QHULL_SOURCES CONFIGURE_DEPENDS third-party/georeconstruct/qhull_r/*.c)

add_library(georeconstruct STATIC
    ${ENGINE_SOURCES}
    ${LUNASVG_SOURCES}
    ${PLUTOVG_SOURCES}
    ${QHULL_SOURCES}
    third-party/georeconstruct/lodepng.cpp
)

set_target_properties(georeconstruct PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

if (MSVC)
    target_compile_options(georeconstruct PRIVATE /fp:strict)
else()
    target_compile_options(georeconstruct PRIVATE -ffp-model=strict)
endif()

# vendored C libraries cannot compile under /fp:strict: stb_image constant-
# folds float arithmetic in static initializers, which strict fp forbids.
# /fp:precise still forbids contraction on x64 SSE2 so results are bit-stable.
if (MSVC)
    set_source_files_properties(${LUNASVG_SOURCES} ${PLUTOVG_SOURCES} ${QHULL_SOURCES}
        third-party/georeconstruct/lodepng.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
endif()

# xss_argsort.cpp is deliberately compiled with AVX2 codegen (it replicates
# numpy's x86-simd-sort dispatch target); it cpuid-guards every entry point
# and falls back on machines without AVX2.
if (WIN32)
    if (MSVC)
        set_source_files_properties(src/engine/exact/xss_argsort.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
        )
    else()
        set_source_files_properties(src/engine/exact/xss_argsort.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2"
        )
    endif()
endif()

target_compile_definitions(georeconstruct PRIVATE
    _CRT_SECURE_NO_WARNINGS
    NOMINMAX
    PLUTOVG_BUILD_STATIC
    LUNASVG_BUILD_STATIC
)

target_include_directories(georeconstruct
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/engine"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/georeconstruct"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/georeconstruct/lunasvg-3.4.0/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/georeconstruct/plutovg-1.3.2/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/georeconstruct/plutovg-1.3.2/source"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/georeconstruct/qhull_r"
)

target_link_libraries(georeconstruct PRIVATE boost_headers)
endif()

# ---------------------------------------------------------------------------
# the mod itself
# ---------------------------------------------------------------------------

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS src/*.cpp)
list(FILTER SOURCES EXCLUDE REGEX "src/engine/")

# the exact engine is windows-only; other platforms get the legacy
# nanosvg/agg/earcut pipeline (convert.cpp compiles the exact branch out)
if (NOT WIN32)
    list(FILTER SOURCES EXCLUDE REGEX "src/utils/renderer.cpp")
endif()

add_library(${PROJECT_NAME} SHARED ${SOURCES})

target_include_directories(${PROJECT_NAME}
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        # legacy pipeline vendored headers (nanosvg, agg, earcut, correct.hpp)
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/legacy/agg/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/legacy/nanosvg"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/legacy/mapbox"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/legacy/boost"
)

if (WIN32)
    target_link_libraries(${PROJECT_NAME} georeconstruct)
endif()
target_link_libraries(${PROJECT_NAME} boost_headers)

# boost headers included in mod TUs pull windows.h early; keep winsock1 out
# of it so geode's winsock2 users do not conflict
if (WIN32)
    target_compile_definitions(${PROJECT_NAME} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
endif()

set(ARC_FEATURE_FULL ON CACHE BOOL "" FORCE)

setup_geode_mod(${PROJECT_NAME})
# offline smoke test for the engine + dll loading; not part of the mod
if (WIN32)
    add_executable(engine_smoke tests/engine_smoke.cpp)
    target_link_libraries(engine_smoke PRIVATE georeconstruct)
    set_target_properties(engine_smoke PROPERTIES CXX_STANDARD 17)

    add_executable(dump_svg tests/dump_svg.cpp)
    target_link_libraries(dump_svg PRIVATE georeconstruct)
    set_target_properties(dump_svg PROPERTIES CXX_STANDARD 17)
endif()
