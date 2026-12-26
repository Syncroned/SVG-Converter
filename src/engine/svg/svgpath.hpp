#pragma once

// svgpathtools-equivalent path parsing and evaluation.
// Supports the segment types georeconstruct uses: Line, Arc, CubicBezier,
// QuadraticBezier. Points are complex numbers exactly like svgpathtools
// (x + 1j*y) but represented as std::complex<double>.

#include <array>
#include <complex>
#include <memory>
#include <string>
#include <vector>

namespace gr {

using Cplx = std::complex<double>;

struct Segment {
    Cplx start, end;
    virtual ~Segment() = default;
    virtual Cplx point(double t) const = 0;
    virtual double length() const;
    virtual bool is_line() const { return false; }
    virtual bool is_arc() const { return false; }
    virtual bool is_cubic() const { return false; }
    virtual bool is_quadratic() const { return false; }
};

using SegmentPtr = std::shared_ptr<Segment>;

struct LineSeg : Segment {
    bool is_line() const override { return true; }
    Cplx point(double t) const override { return start + t * (end - start); }
};

struct CubicBezierSeg : Segment {
    Cplx control1, control2;
    bool is_cubic() const override { return true; }
    Cplx point(double t) const override {
        // svgpathtools evaluates with Horner's rule, NOT the naive polynomial -
        // algebraically equivalent but bitwise different. Replicate exactly:
        // start + t*(3*(control1 - start) + t*(3*(start + control2) - 6*control1
        //     + t*(-start + 3*(control1 - control2) + end)))
        return start + t * (3.0 * (control1 - start) +
                            t * (3.0 * (start + control2) - 6.0 * control1 +
                                 t * (-start + 3.0 * (control1 - control2) + end)));
    }
};

struct QuadraticBezierSeg : Segment {
    Cplx control;
    bool is_quadratic() const override { return true; }
    Cplx point(double t) const override {
        double u = 1 - t;
        return u * u * start + 2 * u * t * control + t * t * end;
    }
};

// SVG elliptical arc, parameterized like svgpathtools.Arc.
struct ArcSeg : Segment {
    Cplx radius;       // rx + 1j*ry
    double rotation = 0.0;   // degrees
    bool large_arc = false;
    bool sweep = false;
    // derived center parameterization
    Cplx center;
    double theta = 0.0;  // start angle, degrees
    double delta = 0.0;  // sweep angle, degrees

    bool is_arc() const override { return true; }
    void derive();       // compute center/theta/delta from endpoint params
    Cplx point(double t) const override;
};

// Parse an SVG path 'd' attribute into segments, following svgpathtools:
// all coordinates absolute; smooth curve commands expanded; Z produces a
// Line back to the subpath start; consecutive movetos create discontinuities.
std::vector<SegmentPtr> parse_path(const std::string& d);

// derivative direction at parameter t (svgpathtools unit_tangent)
Cplx unit_tangent(const Segment& seg, double t);

// A path: ordered segment list with svgpathtools convenience methods.
struct Path {
    std::vector<SegmentPtr> segments;

    bool empty() const { return segments.empty(); }
    size_t size() const { return segments.size(); }
    Cplx start() const { return segments.front()->start; }
    Cplx end() const { return segments.back()->end; }
    bool isclosed() const;
    // xmin, xmax, ymin, ymax like svgpathtools bbox() tuple order (xmin, xmax, ymin, ymax)
    std::array<double, 4> bbox() const;
    void append(const SegmentPtr& seg) { segments.push_back(seg); }
};


// shortest-roundtrip float formatting matching python repr/str(float)
std::string py_float(double v);

// svgpathtools Path.d() serialization (absolute coords, default options)
std::string path_d(const std::vector<SegmentPtr>& segments);

// group segments into continuous runs (svgpathtools continuous_subpaths)
std::vector<Path> continuous_subpaths(const std::vector<SegmentPtr>& segments);

// Arc rotation matrix as complex (cos+1j*sin of rotation), svgpathtools rot_matrix
Cplx arc_rot_matrix(const ArcSeg& arc);

// arc length by adaptive subdivision-free evaluation (svgpathtools uses
// scipy-quadrature; we only need consistent accurate values)
double segment_length(const Segment& seg);

}  // namespace gr
