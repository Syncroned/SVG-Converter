#pragma once

// scipy.optimize replacements:
//   minimize_powell - Powell's conjugate direction method with Brent line search
//   least_squares_bounded - box-constrained nonlinear least squares
//     (trust-region Levenberg-Marquardt hybrid; scipy uses method="trf")
//   delaunay - scipy.spatial.Delaunay equivalent (Bowyer-Watson)

#include <array>
#include <cmath>
#include <functional>
#include <vector>

namespace gr {

struct PowellResult {
    std::vector<double> x;
    double fun = 0.0;
    bool finite = false;
};

PowellResult minimize_powell(const std::function<double(const std::vector<double>&)>& f,
                             std::vector<double> x0, int maxiter = 50,
                             double xtol = 2e-3, double ftol = 1.0);

struct LeastSquaresResult {
    std::vector<double> x;
    double cost = 0.0;
    int nfev = 0;
};

// minimize sum(residual(x)^2) subject to lower <= x <= upper
LeastSquaresResult least_squares_bounded(
    const std::function<std::vector<double>(const std::vector<double>&)>& residual,
    const std::vector<double>& x0,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    int max_nfev = 180);

// Delaunay triangulation of 2D points; returns triples of input indices.
// Throws std::runtime_error for degenerate/cocircular-degenerate inputs
// (mirroring scipy raising QhullError).
std::vector<std::array<int, 3>> delaunay(const std::vector<std::pair<double, double>>& points);

}  // namespace gr
