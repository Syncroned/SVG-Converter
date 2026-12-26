#include "qhull_bind.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

extern "C" {
#include "qhull_ra.h"
}

namespace exact {

std::vector<std::array<int, 3>> scipy_delaunay_2d(
    const std::vector<std::pair<double, double>>& pts) {
    const int numpoints = (int)pts.size();
    if (numpoints < 3) return {};

    // scipy: points = np.ascontiguousarray(points, dtype=np.double) - C order
    std::vector<double> coords(2 * (size_t)numpoints);
    for (size_t i = 0; i < pts.size(); ++i) {
        coords[2 * i] = pts[i].first;
        coords[2 * i + 1] = pts[i].second;
    }

    FILE* errfile = tmpfile();
    if (!errfile) errfile = stderr;

    qhT* qh = (qhT*)malloc(sizeof(qhT));
    if (!qh) throw std::runtime_error("qhull allocation failed");
    qh_zero(qh, errfile);

    // scipy Delaunay: mode "d", options Qbb Qc Qz Q12, required Qt
    // (option token order in the command string does not affect numerics;
    // python builds it from a hash set whose iteration order varies by process,
    // yet scipy output is deterministic across runs - so order cannot matter)
    char cmd[] = "qhull d Qbb Qc Qz Q12 Qt";
    int dim = 2;
    int exitcode = qh_new_qhull(qh, dim, numpoints, coords.data(), /*ismalloc=*/0,
                                cmd, /*outfile=*/nullptr, errfile);
    if (exitcode != 0) {
        if (errfile != stderr) fclose(errfile);
        qh_freeqhull(qh, qh_ALL);
        int curlong = 0, totlong = 0;
        qh_memfreeshort(qh, &curlong, &totlong);
        free(qh);
        throw std::runtime_error("QhullError");
    }

    // scipy Delaunay._update: qhull.triangulate() - remove non-simplicial facets
    qh_triangulate(qh);

    // replicate get_simplex_facet_array() vertex extraction:
    // iterate qh.facet_list in order, keep facets with
    // facet.upperdelaunay == qh.UPPERdelaunay, vertex ids via qh_pointid;
    // for 2-D (facet_ndim == 3) swap the first two vertices when toporient is clock
    std::vector<std::array<int, 3>> out;
    facetT* facet = qh->facet_list;
    const int facet_ndim = 3;  // ndim(2) + 1 for Delaunay
    while (facet && facet->next) {
        if (facet->upperdelaunay == qh->UPPERdelaunay) {
            if (!facet->simplicial &&
                (qh_setsize(qh, facet->vertices) != facet_ndim)) {
                facet = facet->next;
                continue;
            }
            std::array<int, 3> tri{};
            int lower_bound = 0;
            if (facet->toporient == qh_ORIENTclock) {
                for (int i = 0; i < 2; ++i) {
                    int swapped = 1 ^ i;
                    vertexT* vertex = (vertexT*)facet->vertices->e[i].p;
                    tri[swapped] = qh_pointid(qh, vertex->point);
                }
                lower_bound = 2;
            }
            for (int i = lower_bound; i < facet_ndim; ++i) {
                vertexT* vertex = (vertexT*)facet->vertices->e[i].p;
                tri[i] = qh_pointid(qh, vertex->point);
            }
            out.push_back(tri);
        }
        facet = facet->next;
    }

    qh_freeqhull(qh, qh_ALL);
    int curlong = 0, totlong = 0;
    qh_memfreeshort(qh, &curlong, &totlong);
    free(qh);
    if (errfile != stderr) fclose(errfile);
    return out;
}

}  // namespace exact
