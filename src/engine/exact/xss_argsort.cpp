// numpy replicates float32 np.argsort on AVX2 machines via x86-simd-sort
// (vendored snapshot). Compiled here with AVX2 so the exact same partitioning
// and tie-ordering semantics apply. numpy calls:
//   x86simdsortStatic::argsort(arr, arg, size, true /*hasnan*/)
#include "exact/xss_argsort.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

#pragma push_macro("_MSC_VER")
#include "xss/x86simdsort-static-incl.h"
#pragma pop_macro("_MSC_VER")

// mod-integration: this TU is compiled with AVX2 code generation, but the
// machine running the game might not support it. Guard every entry point with
// a runtime check and fall back to a plain stable argsort - bit-exact numpy
// ordering only matters for the offline validation harness, not in-game.
namespace {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#include <immintrin.h>

static uint64_t xgetbv0() { return (uint64_t)_xgetbv(0); }

static bool cpuid_leaf(int leaf, uint32_t* eax, uint32_t* ebx, uint32_t* ecx, uint32_t* edx) {
    int r0[4];
    __cpuidex(r0, 0, 0);
    if (leaf > r0[0]) return false;
    int r[4];
    __cpuidex(r, leaf, 0);
    *eax = (uint32_t)r[0];
    *ebx = (uint32_t)r[1];
    *ecx = (uint32_t)r[2];
    *edx = (uint32_t)r[3];
    return true;
}
#else
#include <cpuid.h>

static uint64_t xgetbv0() {
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}

static bool cpuid_leaf(int leaf, uint32_t* eax, uint32_t* ebx, uint32_t* ecx, uint32_t* edx) {
    if (leaf == 1)
        return __get_cpuid(1, eax, ebx, ecx, edx) != 0;
    return __get_cpuid_count(7, 0, eax, ebx, ecx, edx) != 0;
}
#endif
#define GR_XSS_X86 1
#endif

bool have_avx2() {
    static const bool cached = [] {
#ifdef GR_XSS_X86
        uint32_t eax, ebx, ecx, edx;
        if (!cpuid_leaf(1, &eax, &ebx, &ecx, &edx)) return false;
        bool avx = (ecx >> 28) & 1;
        bool osxsave = (ecx >> 27) & 1;
        bool fma = (ecx >> 12) & 1;
        if (!avx || !osxsave || !fma) return false;
        // OS must save ymm state and expose xmm/ymm in xcr0
        if ((xgetbv0() & 0x6) != 0x6) return false;
        uint32_t ebx7 = ebx;
        if (!cpuid_leaf(7, &eax, &ebx7, &ecx, &edx)) return false;
        return ((ebx7 >> 5) & 1) != 0;
#else
        return false;
#endif
    }();
    return cached;
}

template <typename T>
void stable_argsort(const T* values, size_t size, std::vector<int64_t>& out_indices) {
    std::vector<size_t> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](size_t a, size_t b) { return values[a] < values[b]; });
    out_indices.assign(idx.begin(), idx.end());
}

}  // namespace

void xss_argsort_f32(const float* values, size_t size, std::vector<int64_t>& out_indices)
{
    if (!have_avx2()) return stable_argsort(values, size, out_indices);
    std::vector<size_t> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<float> copy(values, values + size);
    x86simdsortStatic::argsort(copy.data(), idx.data(), size, true, false);
    out_indices.assign(idx.begin(), idx.end());
}

void xss_argsort_f64(const double* values, size_t size, std::vector<int64_t>& out_indices)
{
    if (!have_avx2()) return stable_argsort(values, size, out_indices);
    std::vector<size_t> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<double> copy(values, values + size);
    x86simdsortStatic::argsort(copy.data(), idx.data(), size, true, false);
    out_indices.assign(idx.begin(), idx.end());
}

void xss_argsort_i64(const int64_t* values, size_t size, std::vector<int64_t>& out_indices)
{
    if (!have_avx2()) return stable_argsort(values, size, out_indices);
    std::vector<size_t> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<int64_t> copy(values, values + size);
    x86simdsortStatic::argsort(copy.data(), idx.data(), size, true, false);
    out_indices.assign(idx.begin(), idx.end());
}
