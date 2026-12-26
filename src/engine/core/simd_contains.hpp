// AVX2 vectorized containment scoring for the polish loop.
//
// Bit-exactness argument: every vectorized arithmetic operation performs the
// same IEEE-754 double-precision operation, in the same order, per point as
// the scalar reference (division included; no FMA contraction, no reassoci-
// ation - the computation is elementwise). The integer score accumulation is
// order-independent. Runtime cpuid dispatch keeps the binary portable.
#pragma once

#include <cstddef>
#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define GR_SIMD_X86 1

// function-level AVX2 codegen: clang/gcc use the target attribute; MSVC
// compiles intrinsics in any TU regardless of /arch and has no such attribute
// (the cpuid runtime dispatch in callers keeps non-AVX2 machines safe).
#if defined(_MSC_VER) && !defined(__clang__)
#define GR_AVX2_TARGET
#else
#define GR_AVX2_TARGET __attribute__((target("avx2")))
#endif
#endif

namespace gr::simd {

inline bool have_avx2() {
#ifdef GR_SIMD_X86
    static bool cached = [] {
        unsigned eax, ebx, ecx, edx;
        // cpuid leaf 1: ecx bit 28 = AVX; leaf 7 ebx bit 5 = AVX2
        auto cpuid = [](unsigned leaf, unsigned sub, unsigned* r) {
#if defined(_MSC_VER)
            int regs[4];
            __cpuidex(regs, (int)leaf, (int)sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned)regs[i];
#else
            unsigned a, b, c, d;
            __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(sub));
            r[0] = a; r[1] = b; r[2] = c; r[3] = d;
#endif
        };
        unsigned r[4];
        cpuid(1, 0, r);
        bool avx = (r[2] >> 28) & 1;
        bool osxsave = (r[2] >> 27) & 1;
        if (!avx || !osxsave) return false;
        cpuid(7, 0, r);
        return ((r[1] >> 5) & 1) != 0;
    }();
    return cached;
#else
    return false;
#endif
}

#ifdef GR_SIMD_X86

// Score one candidate piece over SoA sample arrays (sr, si) with per-point
// integer values. kind: 0 square, 1 slope, 2 full-circle, 3 outline, 4 other.
// Exactly mirrors the scalar per-point math in region_cover's scoring loop.
GR_AVX2_TARGET inline int score_avx2(int kind, double orr, double oi, double xr, double xi,
                                                             double yr, double yi, double det, const double* sr,
                                                             const double* si, const int* values, size_t n) {
    // Broadcast piece parameters.
    __m256d v_or = _mm256_set1_pd(orr), v_oi = _mm256_set1_pd(oi);
    __m256d v_xr = _mm256_set1_pd(xr), v_xi = _mm256_set1_pd(xi);
    __m256d v_yr = _mm256_set1_pd(yr), v_yi = _mm256_set1_pd(yi);
    __m256d v_det = _mm256_set1_pd(det);
    const __m256d signmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    int sum = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d zr = _mm256_sub_pd(_mm256_loadu_pd(sr + i), v_or);
        __m256d zi = _mm256_sub_pd(_mm256_loadu_pd(si + i), v_oi);
        __m256d u = _mm256_div_pd(_mm256_sub_pd(_mm256_mul_pd(zr, v_yi), _mm256_mul_pd(zi, v_yr)), v_det);
        __m256d v = _mm256_div_pd(_mm256_sub_pd(_mm256_mul_pd(v_xr, zi), _mm256_mul_pd(v_xi, zr)), v_det);
        __m256d inside;
        if (kind == 0) {
            __m256d half = _mm256_set1_pd(0.5);
            __m256d lim = _mm256_set1_pd(0.50000001);
            __m256d au = _mm256_and_pd(_mm256_sub_pd(u, half), signmask);
            __m256d av = _mm256_and_pd(_mm256_sub_pd(v, half), signmask);
            inside = _mm256_and_pd(_mm256_cmp_pd(au, lim, _CMP_LE_OQ), _mm256_cmp_pd(av, lim, _CMP_LE_OQ));
        } else if (kind == 1) {
            __m256d lim = _mm256_set1_pd(1.00000001);
            __m256d lsum = _mm256_set1_pd(0.99999999);
            inside = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(u, lim, _CMP_LE_OQ), _mm256_cmp_pd(v, lim, _CMP_LE_OQ)),
                                   _mm256_cmp_pd(_mm256_add_pd(u, v), lsum, _CMP_GE_OQ));
        } else if (kind == 2) {
            __m256d half = _mm256_set1_pd(0.5);
            __m256d du = _mm256_sub_pd(u, half), dv = _mm256_sub_pd(v, half);
            __m256d rr = _mm256_add_pd(_mm256_mul_pd(du, du), _mm256_mul_pd(dv, dv));
            inside = _mm256_cmp_pd(rr, _mm256_set1_pd(0.25), _CMP_LE_OQ);
        } else {
            __m256d one = _mm256_set1_pd(1.0);
            __m256d du = _mm256_sub_pd(one, u), dv = _mm256_sub_pd(one, v);
            __m256d r = _mm256_add_pd(_mm256_mul_pd(du, du), _mm256_mul_pd(dv, dv));
            __m256d m = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(u, one, _CMP_LE_OQ), _mm256_cmp_pd(v, one, _CMP_LE_OQ)),
                                      _mm256_cmp_pd(r, one, _CMP_LE_OQ));
            if (kind == 3)
                m = _mm256_and_pd(m, _mm256_cmp_pd(r, _mm256_set1_pd(0.81), _CMP_GE_OQ));
            inside = m;
        }
        int bits = _mm256_movemask_pd(inside);
        if (bits & 1) sum += values[i];
        if (bits & 2) sum += values[i + 1];
        if (bits & 4) sum += values[i + 2];
        if (bits & 8) sum += values[i + 3];
    }
    for (; i < n; ++i) {
        double zr = sr[i] - orr, zi = si[i] - oi;
        double u = (zr * yi - zi * yr) / det;
        double v = (xr * zi - xi * zr) / det;
        bool inside;
        if (kind == 0) {
            inside = (std::abs(u - 0.5) <= 0.50000001) && (std::abs(v - 0.5) <= 0.50000001);
        } else if (kind == 1) {
            inside = (u <= 1.00000001) && (v <= 1.00000001) && (u + v >= 0.99999999);
        } else if (kind == 2) {
            inside = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) <= 0.25;
        } else {
            double r = (1 - u) * (1 - u) + (1 - v) * (1 - v);
            inside = (u <= 1) && (v <= 1) && (r <= 1) && (kind == 3 ? (r >= 0.81) : true);
        }
        if (inside) sum += values[i];
    }
    return sum;
}

// Vectorized containment test for 4 grid points sharing one row (same real
// part zr, contiguous imag parts in ys[jj..jj+3]). Returns a 4-bit mask.
// Exactly the scalar test_point_typed math per lane.
GR_AVX2_TARGET inline int mask4_avx2(int kind, double zr, const double* ys4, double oi, double xr,
                                                     double xi, double yr, double yi, double det) {
    __m256d v_zr = _mm256_set1_pd(zr);
    __m256d v_zi = _mm256_sub_pd(_mm256_loadu_pd(ys4), _mm256_set1_pd(oi));
    __m256d v_yi = _mm256_set1_pd(yi), v_yr = _mm256_set1_pd(yr);
    __m256d v_xr = _mm256_set1_pd(xr), v_xi = _mm256_set1_pd(xi);
    __m256d v_det = _mm256_set1_pd(det);
    __m256d u = _mm256_div_pd(_mm256_sub_pd(_mm256_mul_pd(v_zr, v_yi), _mm256_mul_pd(v_zi, v_yr)), v_det);
    __m256d v = _mm256_div_pd(_mm256_sub_pd(_mm256_mul_pd(v_xr, v_zi), _mm256_mul_pd(v_xi, v_zr)), v_det);
    __m256d inside;
    if (kind == 0) {
        __m256d half = _mm256_set1_pd(0.5);
        __m256d lim = _mm256_set1_pd(0.50000001);
        const __m256d signmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
        __m256d au = _mm256_and_pd(_mm256_sub_pd(u, half), signmask);
        __m256d av = _mm256_and_pd(_mm256_sub_pd(v, half), signmask);
        inside = _mm256_and_pd(_mm256_cmp_pd(au, lim, _CMP_LE_OQ), _mm256_cmp_pd(av, lim, _CMP_LE_OQ));
    } else if (kind == 1) {
        __m256d lim = _mm256_set1_pd(1.00000001);
        inside = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(u, lim, _CMP_LE_OQ), _mm256_cmp_pd(v, lim, _CMP_LE_OQ)),
                               _mm256_cmp_pd(_mm256_add_pd(u, v), _mm256_set1_pd(0.99999999), _CMP_GE_OQ));
    } else if (kind == 2) {
        __m256d half = _mm256_set1_pd(0.5);
        __m256d du = _mm256_sub_pd(u, half), dv = _mm256_sub_pd(v, half);
        inside = _mm256_cmp_pd(_mm256_add_pd(_mm256_mul_pd(du, du), _mm256_mul_pd(dv, dv)), _mm256_set1_pd(0.25),
                               _CMP_LE_OQ);
    } else {
        __m256d one = _mm256_set1_pd(1.0);
        __m256d du = _mm256_sub_pd(one, u), dv = _mm256_sub_pd(one, v);
        __m256d r = _mm256_add_pd(_mm256_mul_pd(du, du), _mm256_mul_pd(dv, dv));
        inside = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(u, one, _CMP_LE_OQ), _mm256_cmp_pd(v, one, _CMP_LE_OQ)),
                               _mm256_cmp_pd(r, one, _CMP_LE_OQ));
        if (kind == 3) inside = _mm256_and_pd(inside, _mm256_cmp_pd(r, _mm256_set1_pd(0.81), _CMP_GE_OQ));
    }
    return _mm256_movemask_pd(inside);
}

// Decrement-vector lookup for a 4-bit containment mask: entry m has int32
// lane i = 1 exactly when bit i of m is set. Used to subtract containment
// counts from coverage with a single vector op. Integer math - exact.
GR_AVX2_TARGET inline __m128i dec_lut(int m) {
    alignas(16) static const int8_t tab[16][16] = {
#define GR_LANE(b0, b1, b2, b3) {(b0), 0, 0, 0, (b1), 0, 0, 0, (b2), 0, 0, 0, (b3), 0, 0, 0}
        GR_LANE(0, 0, 0, 0), GR_LANE(1, 0, 0, 0), GR_LANE(0, 1, 0, 0), GR_LANE(1, 1, 0, 0),
        GR_LANE(0, 0, 1, 0), GR_LANE(1, 0, 1, 0), GR_LANE(0, 1, 1, 0), GR_LANE(1, 1, 1, 0),
        GR_LANE(0, 0, 0, 1), GR_LANE(1, 0, 0, 1), GR_LANE(0, 1, 0, 1), GR_LANE(1, 1, 0, 1),
        GR_LANE(0, 0, 1, 1), GR_LANE(1, 0, 1, 1), GR_LANE(0, 1, 1, 1), GR_LANE(1, 1, 1, 1)
#undef GR_LANE
    };
    return _mm_load_si128(reinterpret_cast<const __m128i*>(tab[m & 15]));
}

#endif  // GR_SIMD_X86

}  // namespace gr::simd
