// Minimal cairo C-API binding, loaded dynamically at runtime.
//
// cairosvg rasterizes through cairocffi -> libcairo. To match its output
// pixel-for-pixel we must use the same rasterization engine: cairo itself.
// The API surface needed is small and extremely stable across versions, so
// we declare it here instead of depending on cairo dev packages. The library
// is loaded with LoadLibrary/dlopen once at first use; failure simply means
// cairo rendering is unavailable and callers fall back to lunasvg.
#pragma once

#include <cstdint>
#include "../dll_dir.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace gr::cairo {

// ---- types (opaque structs, plain C ABI) ----
typedef struct _cairo cairo_t;
typedef struct _cairo_surface cairo_surface_t;
typedef struct _cairo_pattern cairo_pattern_t;
typedef struct _cairo_matrix cairo_matrix_t;

struct Matrix {
    double xx, yx, xy, yy, x0, y0;
};

enum Format {
    FORMAT_INVALID = -1,
    FORMAT_ARGB32 = 0,
    FORMAT_RGB24 = 1,
    FORMAT_A8 = 2,
    FORMAT_A1 = 3,
    FORMAT_RGB16_565 = 4,
    FORMAT_RGB30 = 5
};
enum Operator {
    OPERATOR_CLEAR = 0,
    OPERATOR_SOURCE = 1,
    OPERATOR_OVER = 2,
    OPERATOR_IN = 3,
    OPERATOR_OUT = 4,
    OPERATOR_ATOP = 5,
    OPERATOR_DEST = 6,
    OPERATOR_DEST_OVER = 7,
    OPERATOR_DEST_IN = 8,
    OPERATOR_DEST_OUT = 9,
    OPERATOR_DEST_ATOP = 10,
    OPERATOR_XOR = 11,
    OPERATOR_ADD = 12,
    OPERATOR_SATURATE = 13
};
enum FillRule { FILL_RULE_WINDING = 0, FILL_RULE_EVEN_ODD = 1 };
enum LineCap { LINE_CAP_BUTT = 0, LINE_CAP_ROUND = 1, LINE_CAP_SQUARE = 2 };
enum LineJoin { LINE_JOIN_MITER = 0, LINE_JOIN_ROUND = 1, LINE_JOIN_BEVEL = 2 };
enum Antialias {
    ANTIALIAS_DEFAULT = 0,
    ANTIALIAS_NONE = 1,
    ANTIALIAS_GRAY = 2,
    ANTIALIAS_SUBPIXEL = 3,
    ANTIALIAS_FAST = 4,
    ANTIALIAS_GOOD = 5,
    ANTIALIAS_BEST = 6
};
enum Extend { EXTEND_NONE = 0, EXTEND_REPEAT = 1, EXTEND_REFLECT = 2, EXTEND_PAD = 3 };

struct Api {
    // surface
    cairo_surface_t* (*image_surface_create)(int format, int width, int height) = nullptr;
    void (*surface_destroy)(cairo_surface_t*) = nullptr;
    void (*surface_flush)(cairo_surface_t*) = nullptr;
    unsigned char* (*image_surface_get_data)(cairo_surface_t*) = nullptr;
    int (*image_surface_get_stride)(cairo_surface_t*) = nullptr;
    int (*image_surface_get_width)(cairo_surface_t*) = nullptr;
    int (*image_surface_get_height)(cairo_surface_t*) = nullptr;
    // context
    cairo_t* (*create)(cairo_surface_t*) = nullptr;
    void (*destroy)(cairo_t*) = nullptr;
    void (*save)(cairo_t*) = nullptr;
    void (*restore)(cairo_t*) = nullptr;
    void (*set_operator)(cairo_t*, int) = nullptr;
    void (*set_antialias)(cairo_t*, int) = nullptr;
    void (*set_tolerance)(cairo_t*, double) = nullptr;
    void (*set_fill_rule)(cairo_t*, int) = nullptr;
    void (*set_line_width)(cairo_t*, double) = nullptr;
    void (*set_line_cap)(cairo_t*, int) = nullptr;
    void (*set_line_join)(cairo_t*, int) = nullptr;
    void (*set_miter_limit)(cairo_t*, double) = nullptr;
    void (*set_dash)(cairo_t*, const double*, int, double) = nullptr;
    // transforms
    void (*set_matrix)(cairo_t*, const Matrix*) = nullptr;
    void (*get_matrix)(cairo_t*, Matrix*) = nullptr;
    void (*matrix_multiply)(Matrix*, const Matrix*, const Matrix*) = nullptr;
    void (*matrix_init)(Matrix*, double, double, double, double, double, double) = nullptr;
    void (*matrix_init_identity)(Matrix*) = nullptr;
    void (*matrix_translate)(Matrix*, double, double) = nullptr;
    void (*matrix_scale)(Matrix*, double, double) = nullptr;
    void (*matrix_rotate)(Matrix*, double) = nullptr;
    void (*matrix_transform_point)(const Matrix*, double*, double*) = nullptr;
    void (*transform)(cairo_t*, const Matrix*) = nullptr;
    void (*translate)(cairo_t*, double, double) = nullptr;
    void (*scale)(cairo_t*, double, double) = nullptr;
    void (*rotate)(cairo_t*, double) = nullptr;
    // sources
    void (*set_source_rgb)(cairo_t*, double, double, double) = nullptr;
    void (*set_source_rgba)(cairo_t*, double, double, double, double) = nullptr;
    void (*set_source)(cairo_t*, cairo_pattern_t*) = nullptr;
    void (*set_source_surface)(cairo_t*, cairo_surface_t*, double, double) = nullptr;
    // path
    void (*new_path)(cairo_t*) = nullptr;
    void (*new_sub_path)(cairo_t*) = nullptr;
    void (*move_to)(cairo_t*, double, double) = nullptr;
    void (*line_to)(cairo_t*, double, double) = nullptr;
    void (*curve_to)(cairo_t*, double, double, double, double, double, double) = nullptr;
    void (*rel_move_to)(cairo_t*, double, double) = nullptr;
    void (*rel_line_to)(cairo_t*, double, double) = nullptr;
    void (*rel_curve_to)(cairo_t*, double, double, double, double, double, double) = nullptr;
    void (*close_path)(cairo_t*) = nullptr;
    void (*rectangle)(cairo_t*, double, double, double, double) = nullptr;
    void (*arc)(cairo_t*, double, double, double, double, double) = nullptr;
    void (*arc_negative)(cairo_t*, double, double, double, double, double) = nullptr;
    void (*append_path)(cairo_t*, const void*) = nullptr;
    int (*has_current_point)(cairo_t*) = nullptr;
    void (*get_current_point)(cairo_t*, double*, double*) = nullptr;
    void (*push_group)(cairo_t*) = nullptr;
    void (*pop_group_to_source)(cairo_t*) = nullptr;
    void (*mask_surface)(cairo_t*, cairo_surface_t*, double, double) = nullptr;
    void (*surface_finish)(cairo_surface_t*) = nullptr;
    void (*matrix_init_rotate)(Matrix*, double) = nullptr;
    int (*matrix_invert)(Matrix*) = nullptr;
    cairo_surface_t* (*surface_create_similar)(cairo_surface_t*, int, int, int) = nullptr;
    cairo_surface_t* (*svg_surface_create_for_stream)(void* write_func, void* closure, double, double) = nullptr;
    cairo_surface_t* (*recording_surface_create)(int content, const void* extents) = nullptr;
    int (*status)(cairo_t*) = nullptr;
    int (*surface_status)(cairo_surface_t*) = nullptr;
    // paint
    void (*fill)(cairo_t*) = nullptr;
    void (*fill_preserve)(cairo_t*) = nullptr;
    void (*stroke)(cairo_t*) = nullptr;
    void (*stroke_preserve)(cairo_t*) = nullptr;
    void (*paint)(cairo_t*) = nullptr;
    void (*paint_with_alpha)(cairo_t*, double) = nullptr;
    void (*clip)(cairo_t*) = nullptr;
    void (*clip_preserve)(cairo_t*) = nullptr;
    void (*reset_clip)(cairo_t*) = nullptr;
    // patterns
    cairo_pattern_t* (*pattern_create_linear)(double, double, double, double) = nullptr;
    cairo_pattern_t* (*pattern_create_radial)(double, double, double, double, double, double) = nullptr;
    cairo_pattern_t* (*pattern_create_rgb)(double, double, double) = nullptr;
    cairo_pattern_t* (*pattern_create_rgba)(double, double, double, double) = nullptr;
    cairo_pattern_t* (*pattern_create_for_surface)(cairo_surface_t*) = nullptr;
    void (*pattern_add_color_stop_rgb)(cairo_pattern_t*, double, double, double, double) = nullptr;
    void (*pattern_add_color_stop_rgba)(cairo_pattern_t*, double, double, double, double, double) = nullptr;
    void (*pattern_set_matrix)(cairo_pattern_t*, const Matrix*) = nullptr;
    void (*pattern_get_matrix)(cairo_pattern_t*, Matrix*) = nullptr;
    void (*pattern_set_extend)(cairo_pattern_t*, int) = nullptr;
    void (*pattern_destroy)(cairo_pattern_t*) = nullptr;

    bool loaded = false;
};

inline Api& api() {
    static Api a = [] {
        Api api;
#ifdef _WIN32
        const char* names[] = {"libcairo-2.dll", "cairo.dll"};
        HMODULE mod = nullptr;
        // mod-integration: prefer the dll shipped inside the mod package
        if (!gr::dlllookup::search_dir().empty()) {
            for (const char* n : names) {
                std::string full = gr::dlllookup::full_path(n);
                mod = LoadLibraryExA(full.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                if (mod) break;
            }
        }
        if (!mod) {
            for (const char* n : names) {
                mod = LoadLibraryA(n);
                if (mod) break;
            }
        }
        if (!mod) return api;
        auto sym = [&](const char* name) { return (void*)GetProcAddress(mod, name); };
#else
        void* mod = dlopen("libcairo.so.2", RTLD_NOW | RTLD_LOCAL);
        if (!mod) mod = dlopen("libcairo.so", RTLD_NOW | RTLD_LOCAL);
        if (!mod) return api;
        auto sym = [&](const char* name) { return dlsym(mod, name); };
#endif
        bool ok = true;
        auto req = [&](void** slot, const char* name) {
            *slot = sym(name);
            if (!*slot) ok = false;
        };
        req((void**)&api.image_surface_create, "cairo_image_surface_create");
        req((void**)&api.surface_destroy, "cairo_surface_destroy");
        req((void**)&api.surface_flush, "cairo_surface_flush");
        req((void**)&api.image_surface_get_data, "cairo_image_surface_get_data");
        req((void**)&api.image_surface_get_stride, "cairo_image_surface_get_stride");
        req((void**)&api.image_surface_get_width, "cairo_image_surface_get_width");
        req((void**)&api.image_surface_get_height, "cairo_image_surface_get_height");
        req((void**)&api.create, "cairo_create");
        req((void**)&api.destroy, "cairo_destroy");
        req((void**)&api.save, "cairo_save");
        req((void**)&api.restore, "cairo_restore");
        req((void**)&api.set_operator, "cairo_set_operator");
        req((void**)&api.set_antialias, "cairo_set_antialias");
        req((void**)&api.set_tolerance, "cairo_set_tolerance");
        req((void**)&api.set_fill_rule, "cairo_set_fill_rule");
        req((void**)&api.set_line_width, "cairo_set_line_width");
        req((void**)&api.set_line_cap, "cairo_set_line_cap");
        req((void**)&api.set_line_join, "cairo_set_line_join");
        req((void**)&api.set_miter_limit, "cairo_set_miter_limit");
        req((void**)&api.set_dash, "cairo_set_dash");
        req((void**)&api.set_matrix, "cairo_set_matrix");
        req((void**)&api.get_matrix, "cairo_get_matrix");
        req((void**)&api.matrix_multiply, "cairo_matrix_multiply");
        req((void**)&api.matrix_init, "cairo_matrix_init");
        req((void**)&api.matrix_init_identity, "cairo_matrix_init_identity");
        req((void**)&api.matrix_translate, "cairo_matrix_translate");
        req((void**)&api.matrix_scale, "cairo_matrix_scale");
        req((void**)&api.matrix_rotate, "cairo_matrix_rotate");
        req((void**)&api.matrix_transform_point, "cairo_matrix_transform_point");
        req((void**)&api.transform, "cairo_transform");
        req((void**)&api.translate, "cairo_translate");
        req((void**)&api.scale, "cairo_scale");
        req((void**)&api.rotate, "cairo_rotate");
        req((void**)&api.set_source_rgb, "cairo_set_source_rgb");
        req((void**)&api.set_source_rgba, "cairo_set_source_rgba");
        req((void**)&api.set_source, "cairo_set_source");
        req((void**)&api.set_source_surface, "cairo_set_source_surface");
        req((void**)&api.new_path, "cairo_new_path");
        req((void**)&api.new_sub_path, "cairo_new_sub_path");
        req((void**)&api.move_to, "cairo_move_to");
        req((void**)&api.line_to, "cairo_line_to");
        req((void**)&api.curve_to, "cairo_curve_to");
        req((void**)&api.close_path, "cairo_close_path");
        req((void**)&api.rectangle, "cairo_rectangle");
        req((void**)&api.arc, "cairo_arc");
        req((void**)&api.arc_negative, "cairo_arc_negative");
        req((void**)&api.rel_move_to, "cairo_rel_move_to");
        req((void**)&api.rel_line_to, "cairo_rel_line_to");
        req((void**)&api.rel_curve_to, "cairo_rel_curve_to");
        req((void**)&api.has_current_point, "cairo_has_current_point");
        req((void**)&api.get_current_point, "cairo_get_current_point");
        req((void**)&api.push_group, "cairo_push_group");
        req((void**)&api.pop_group_to_source, "cairo_pop_group_to_source");
        req((void**)&api.mask_surface, "cairo_mask_surface");
        req((void**)&api.surface_finish, "cairo_surface_finish");
        req((void**)&api.matrix_init_rotate, "cairo_matrix_init_rotate");
        req((void**)&api.matrix_invert, "cairo_matrix_invert");
        req((void**)&api.surface_create_similar, "cairo_surface_create_similar");
        req((void**)&api.svg_surface_create_for_stream, "cairo_svg_surface_create_for_stream");
        req((void**)&api.recording_surface_create, "cairo_recording_surface_create");
        req((void**)&api.status, "cairo_status");
        req((void**)&api.surface_status, "cairo_surface_status");
        req((void**)&api.fill, "cairo_fill");
        req((void**)&api.fill_preserve, "cairo_fill_preserve");
        req((void**)&api.stroke, "cairo_stroke");
        req((void**)&api.stroke_preserve, "cairo_stroke_preserve");
        req((void**)&api.paint, "cairo_paint");
        req((void**)&api.paint_with_alpha, "cairo_paint_with_alpha");
        req((void**)&api.clip, "cairo_clip");
        req((void**)&api.clip_preserve, "cairo_clip_preserve");
        req((void**)&api.reset_clip, "cairo_reset_clip");
        req((void**)&api.pattern_create_linear, "cairo_pattern_create_linear");
        req((void**)&api.pattern_create_radial, "cairo_pattern_create_radial");
        req((void**)&api.pattern_create_rgb, "cairo_pattern_create_rgb");
        req((void**)&api.pattern_create_rgba, "cairo_pattern_create_rgba");
        req((void**)&api.pattern_create_for_surface, "cairo_pattern_create_for_surface");
        req((void**)&api.pattern_add_color_stop_rgb, "cairo_pattern_add_color_stop_rgb");
        req((void**)&api.pattern_add_color_stop_rgba, "cairo_pattern_add_color_stop_rgba");
        req((void**)&api.pattern_set_matrix, "cairo_pattern_set_matrix");
        req((void**)&api.pattern_get_matrix, "cairo_pattern_get_matrix");
        req((void**)&api.pattern_set_extend, "cairo_pattern_set_extend");
        req((void**)&api.pattern_destroy, "cairo_pattern_destroy");
        api.loaded = ok;
        return api;
    }();
    return a;
}

inline bool available() { return api().loaded; }

}  // namespace gr::cairo
