// Bitwise replication of scipy 1.17.1 least_squares(method='trf') for the
// exact engine invocation: bounds (0,1), jac='2-point', x_scale=1.0,
// loss='linear', tr_solver='exact', ftol=xtol=gtol=1e-8. Every numpy/scipy
// operation is replicated through the same OpenBLAS binaries (numpy's ILP64
// dll for dot/matvec, scipy's LP64 dll for dgesdd) or exact arithmetic order.
#pragma once

#include <functional>
#include <vector>

namespace trf {

struct Result {
    std::vector<double> x;
    double cost = 0.0;
    int status = 0;
    int nfev = 0;
    int njev = 0;
};

// fun maps R^n -> R^m. x0 size n. lb/ub implicit 0/1 per scipy driver call
// used by the engine (bounds arrays are explicit here for fidelity).
Result least_squares_trf(const std::function<std::vector<double>(const std::vector<double>&)>& fun,
                         const std::vector<double>& x0, int max_nfev);

// trace hook for bitwise validation: tag, iteration, vector payload
void set_trace_sink(const std::function<void(const char*, int, const std::vector<double>&)>& sink);

}  // namespace trf
