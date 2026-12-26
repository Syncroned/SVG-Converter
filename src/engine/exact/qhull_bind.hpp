#pragma once
// Bit-exact replication of scipy.spatial.Delaunay (scipy 1.17.1) 2-D output:
// statically links the same vendored qhull 8.0.2 (libqhull_r) scipy uses and
// replicates the _qhull.pyx driver logic: options "qhull d Qt Qbb Qc Qz Q12",
// qh_triangulate(), then simplex extraction in facet_list order restricted to
// upperdelaunay facets, with the first two vertices swapped when the facet has
// clockwise top-orientation (keeping 2-D simplices counterclockwise).

#include <array>
#include <vector>
#include <utility>

namespace exact {

// Returns simplex vertex indices into the input point array, in scipy order.
// Throws std::runtime_error on qhull errors (scipy raises QhullError).
std::vector<std::array<int, 3>> scipy_delaunay_2d(
    const std::vector<std::pair<double, double>>& pts);

}  // namespace exact
