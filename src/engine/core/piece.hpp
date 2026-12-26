#pragma once

// Shared piece representation for the vectorfit pipeline.
// Python represents pieces as (name, origin, x, y) tuples with complex
// coordinates; floats get promoted to complex implicitly. We use Cplx for
// all three coordinates.

#include <complex>
#include <string>
#include <tuple>
#include <vector>

namespace gr {

using Cplx = std::complex<double>;

struct Piece {
    std::string name;
    Cplx origin;
    Cplx x;
    Cplx y;
};

inline double cross(Cplx a, Cplx b) { return a.real() * b.imag() - a.imag() * b.real(); }

// numpy scalar-complex multiplication (float64 scalar * complex128 scalar):
// the scalar is broadcast to (s+0j) and the FULL schoolbook complex product is
// computed - re = s*zre - 0*zim, im = s*zim + 0*zre. Bitwise distinct from
// std::complex's componentwise scalar scaling ONLY in signed-zero results
// (nonzero values are identical). Verified empirically against numpy 2.4.4:
// (-2)*(3+0j) gives im=+0 under numpy semantics but -0 componentwise.
// CPython float*complex IS componentwise - do not use this for pure-python
// arithmetic; in vectorfit the pieces are numpy-typed throughout.
inline Cplx numpy_smul(double s, Cplx z) {
    return Cplx(s * z.real() - 0.0 * z.imag(), s * z.imag() + 0.0 * z.real());
}

// numpy complex division (umath loops.c.src @TYPE@_divide): Smith scaling with
// reciprocal MULTIPLICATION. Bitwise distinct from both CPython scalar complex
// division (which divides by denom instead - std::complex matches that one) and
// from naive division. Use wherever the python code divides numpy complex arrays,
// including complex-array/real-array division (the real operand is complex-cast;
// verified empirically 25k/25k against numpy 2.4.4).
inline Cplx numpy_cdiv(Cplx a, Cplx b) {
    double ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    if (std::abs(br) >= std::abs(bi)) {
        double rat = bi / br;
        double scl = 1.0 / (br + bi * rat);
        return Cplx((ar + ai * rat) * scl, (ai - ar * rat) * scl);
    }
    double rat = br / bi;
    double scl = 1.0 / (bi + br * rat);
    return Cplx((ar * rat + ai) * scl, (ai * rat - ar) * scl);
}

// CPython scalar complex division (Objects/complexobject.c _Py_c_quot):
// Smith-style branching but DIVIDES by denom - bitwise distinct from numpy's
// reciprocal multiplication and from std::complex division (which matched
// neither in empirical tests). Verified 300000/300000 against CPython 3.14.
inline Cplx python_cdiv(Cplx a, Cplx b) {
    double ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    if (std::abs(br) >= std::abs(bi)) {
        double ratio = bi / br;
        double denom = br + bi * ratio;
        return Cplx((ar + ai * ratio) / denom, (ai - ar * ratio) / denom);
    }
    double ratio = br / bi;
    double denom = br * ratio + bi;
    return Cplx((ar * ratio + ai) / denom, (ai * ratio - ar) / denom);
}

// CPython 3.12+ builtin sum() for floats: Neumaier compensated summation
// (Python/bltinmodule.c cs_add/cs_to_double). The first item initializes the
// accumulator uncompensated (the int-0 start is absorbed exactly). Bitwise
// distinct from naive serial summation - this matters.
inline double pysum(const std::vector<double>& xs) {
    if (xs.empty()) return 0.0;
    double hi = xs[0], lo = 0.0;
    for (size_t i = 1; i < xs.size(); ++i) {
        double x = xs[i];
        double t = hi + x;
        if (std::abs(hi) >= std::abs(x)) lo += (hi - t) + x;
        else lo += (x - t) + hi;
        hi = t;
    }
    if (lo != 0.0 && std::isfinite(lo)) return hi + lo;
    return hi;
}

// numpy complex-array multiplication (loops_arithm_fp.dispatch simd_cmul):
// fmaddsub single-rounding - re = fma(ar,br, -(ai*bi)), im = fma(ar,bi, ai*br)
// with the inner products rounded separately. Bitwise distinct from naive
// std::complex multiplication. Verified 4000/4000 against numpy 2.4.4.
// Use ONLY for numpy-array multiplies; scalar python complex arithmetic keeps
// std::complex (schoolbook) semantics.
inline Cplx numpy_cmul(Cplx a, Cplx b) {
    double ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    return Cplx(std::fma(ar, br, -(ai * bi)), std::fma(ar, bi, ai * br));
}

// numpy complex-array absolute (loops_unary_complex.dispatch simd_cabsolute):
// scaling algorithm sqrt(fma(ratio,ratio,1))*larger - numpy dispatches to
// X86_V3 (AVX2/FMA) on this machine, making muladd a true FMA. Bitwise distinct
// from both libc++ std::abs(complex) and CPython scalar abs (both plain hypot).
// Verified 3000/3000 against numpy 2.4.4. Use ONLY for numpy-array abs; scalar
// numpy arange for float64 scalars (ctors.c PyArray_Arange + arraytypes
// @TYPE@_fill): buffer[0]=start, buffer[1]=start+step, then the effective
// delta is RE-ROUNDED as delta = buffer[1]-start (NOT the original step) and
// buffer[i] = start + i*delta. Length is ceil((stop-start)/step). Bitwise
// distinct from both repeated += accumulation and start+i*step with the
// original step - validated 37073/37073 against numpy 2.4.4.
inline std::vector<double> numpy_arange(double start, double stop, double step) {
    double delta0 = stop - start;
    double tmp_len = delta0 / step;
    long long length;
    if (tmp_len == 0.0 && delta0 != 0.0) {
        length = std::signbit(tmp_len) ? 0 : 1;
    } else {
        length = (long long)std::ceil(tmp_len);
    }
    std::vector<double> out;
    if (length <= 0) return out;
    out.reserve((size_t)length);
    out.push_back(start);
    if (length == 1) return out;
    double second = start + step;
    out.push_back(second);
    if (length == 2) return out;
    double delta = second - start;
    for (long long i = 2; i < length; ++i) {
        out.push_back(start + (double)i * delta);
    }
    return out;
}

// python abs(complex) keeps std::abs semantics.
inline double numpy_cabs(Cplx z) {
    double re = std::abs(z.real()), im = std::abs(z.imag());
    if (std::isinf(re) || std::isinf(im)) return HUGE_VAL;
    if (std::isnan(re) || std::isnan(im)) return std::numeric_limits<double>::quiet_NaN();
    double larger = std::max(re, im), smaller = std::min(re, im);
    if (larger == 0.0) return 0.0;
    double ratio = smaller / larger;
    return std::sqrt(std::fma(ratio, ratio, 1.0)) * larger;
}

// signed area of polygon vertices (complex list), shape_fit.area
inline double area(const std::vector<Cplx>& points) {
    double total = 0;
    size_t n = points.size();
    for (size_t i = 0; i < n; ++i) total += cross(points[(i + n - 1) % n], points[i]);
    return total / 2;
}

}  // namespace gr
