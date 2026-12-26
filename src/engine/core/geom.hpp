#pragma once

// shapely-equivalent planar geometry backed by Boost.Geometry.
// Covers the operations georeconstruct uses:
//   Polygon(shell, holes) / area / is_valid / is_empty / bounds
//   union_all / unary_union, difference, intersection
//   contains_xy (strict), covers (incl. boundary)
//   distance, centroid, simplify, triangulate (Delaunay of vertices)

#include <array>
#include <complex>
#include <map>
#include <optional>
#include <vector>

#include <boost/geometry.hpp>
#include <boost/geometry/geometries/point_xy.hpp>
#include <boost/geometry/geometries/polygon.hpp>
#include <boost/geometry/geometries/linestring.hpp>
#include <boost/geometry/geometries/multi_polygon.hpp>

namespace gr::geom {

namespace bg = boost::geometry;

using Pt = bg::model::d2::point_xy<double>;
using Ring = bg::model::ring<Pt, false, true>;              // ccw, closed
using BPloy = bg::model::polygon<Pt, false, true>;          // ccw shell, closed
using MultiPolygon = bg::model::multi_polygon<BPloy>;
using Linestring = bg::model::linestring<Pt>;

using Cplx = std::complex<double>;

// A shapely-like geometry value: either a single polygon or a multipolygon.
struct Geometry {
    MultiPolygon polys;

    bool is_empty() const { return polys.empty(); }
    double area() const;
    // bounds: minx, miny, maxx, maxy
    std::array<double, 4> bounds() const;
    bool covers(double x, double y) const;
    bool contains(double x, double y) const;  // strict interior, shapely contains_xy
    bool covers(const Geometry& other) const;
    double distance(const Geometry& other) const;
    double distance_point(double x, double y) const;
    // minimum distance from a point to the geometry boundary rings
    // (shapely: geom.boundary.distance(point))
    double distance_point_boundary(double x, double y) const;
    std::pair<double, double> centroid() const;

    std::vector<BPloy>& polygons() { return polys; }
    const std::vector<BPloy>& polygons() const { return polys; }
};

// Construct a normalized polygon (orientation fixed, rings closed).
BPloy make_polygon(const std::vector<std::pair<double, double>>& shell,
                   const std::vector<std::vector<std::pair<double, double>>>& holes = {});
BPloy make_polygon_cplx(const std::vector<Cplx>& shell,
                        const std::vector<std::vector<Cplx>>& holes = {});

Geometry make_geometry(const BPloy& poly);
Geometry make_geometry(const MultiPolygon& mp);

Geometry union_all(const std::vector<Geometry>& geoms);
Geometry union_all(const std::vector<BPloy>& polys);
Geometry difference(const Geometry& a, const Geometry& b);
Geometry intersection(const Geometry& a, const Geometry& b);

bool polygon_valid(const BPloy& poly);

// simplify preserving topology as closely as boost allows
BPloy simplify(const BPloy& poly, double tolerance);
Geometry simplify(const Geometry& g, double tolerance);

// Delaunay triangulation of all polygon vertices (shapely.ops.triangulate
// semantics: unconstrained Delaunay over vertex set).
std::vector<std::array<std::pair<double, double>, 3>> triangulate(const BPloy& poly);
std::vector<std::array<std::pair<double, double>, 3>> triangulate(const Geometry& g);


// intersects predicate
bool intersects(const Geometry& a, const Geometry& b);

// vectorized strict containment test (shapely.contains_xy)
std::vector<char> contains_xy(const Geometry& g, const std::vector<std::pair<double, double>>& pts);

// point guaranteed inside (shapely representative_point / point_on_surface)
std::pair<double, double> representative_point(const Geometry& g);

// buffer a linestring/ring with cap/join styles (shapely buffer keywords).
// cap: "flat", "square", "round"; join: "mitre", "round", "bevel"
Geometry buffer_line(const std::vector<std::pair<double, double>>& line, bool closed, double radius,
                     const std::string& cap, const std::string& join, int quad_segs = 16);

// binary union of two geometries
Geometry union_geom(const Geometry& a, const Geometry& b);

// minimum distance from a point set to the geometry boundary rings
std::vector<double> distance_to_boundary(const std::vector<std::pair<double, double>>& pts, const Geometry& g);

// decompose a geometry into simple polygon parts (flattening multipolygons);
// each part is (shell, holes) point lists
struct SimplePolygon {
    std::vector<std::pair<double, double>> shell;
    std::vector<std::vector<std::pair<double, double>>> holes;
};
std::vector<SimplePolygon> flat_polygons(const Geometry& g);

// count holes across all polygon parts
int hole_count(const Geometry& g);

// shapely buffer(distance) � positive round-join dilation, buffer(0) validity cleanup
Geometry buffer(const Geometry& g, double distance);

// box polygon like shapely.geometry.box
BPloy box(double minx, double miny, double maxx, double maxy);

// convex hull of all geometry vertices (shapely convex_hull)
Geometry convex_hull(const Geometry& g);

// total boundary length incl. holes (shapely length for polygons)
double perimeter(const Geometry& g);

// regular n-gon disk approximation centered at (x, y) - Point.buffer(r, resolution)
BPloy disk(double x, double y, double radius, int resolution = 72);

// intersect a polygon with a linestring; returns line pieces (each a list of points)
std::vector<std::vector<std::pair<double, double>>> intersection_lines(const BPloy& poly, const Linestring& line);

}  // namespace gr::geom
