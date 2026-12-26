#include "raster/rasterops.hpp"
#include "core/parallel.hpp"
#include "exact/cvsvd.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>

namespace gr {

std::vector<std::vector<float>> kmeans_pp(const std::vector<std::vector<float>>& samples, int k,
                                          int max_iter, double eps, int attempts, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::vector<float>> best_centers;
    double best_inertia = 1e30;
    int dims = samples.empty() ? 0 : (int)samples[0].size();
    if ((int)samples.size() < k) k = (int)samples.size();
    if (k == 0) return {};
    for (int attempt = 0; attempt < attempts; ++attempt) {
        std::vector<std::vector<float>> centers;
        std::uniform_int_distribution<size_t> pick(0, samples.size() - 1);
        centers.push_back(samples[pick(rng)]);
        while ((int)centers.size() < k) {
            std::vector<double> dist2(samples.size(), 1e30);
            for (size_t i = 0; i < samples.size(); ++i) {
                for (auto& c : centers) {
                    double d = 0;
                    for (int dd = 0; dd < dims; ++dd) {
                        double diff = samples[i][dd] - c[dd];
                        d += diff * diff;
                    }
                    dist2[i] = std::min(dist2[i], d);
                }
            }
            double total = std::accumulate(dist2.begin(), dist2.end(), 0.0);
            std::uniform_real_distribution<double> uni(0, total);
            double r = uni(rng);
            double acc = 0;
            size_t chosen = samples.size() - 1;
            for (size_t i = 0; i < samples.size(); ++i) {
                acc += dist2[i];
                if (acc >= r) { chosen = i; break; }
            }
            centers.push_back(samples[chosen]);
        }
        std::vector<int> labels(samples.size(), 0);
        for (int iter = 0; iter < max_iter; ++iter) {
            double shift = 0;
            for (size_t i = 0; i < samples.size(); ++i) {
                double bestd = 1e30;
                int bestl = 0;
                for (int c = 0; c < k; ++c) {
                    double d = 0;
                    for (int dd = 0; dd < dims; ++dd) {
                        double diff = samples[i][dd] - centers[c][dd];
                        d += diff * diff;
                    }
                    if (d < bestd) { bestd = d; bestl = c; }
                }
                labels[i] = bestl;
            }
            std::vector<std::vector<double>> sums(k, std::vector<double>(dims, 0));
            std::vector<int> counts(k, 0);
            for (size_t i = 0; i < samples.size(); ++i) {
                ++counts[labels[i]];
                for (int dd = 0; dd < dims; ++dd) sums[labels[i]][dd] += samples[i][dd];
            }
            for (int c = 0; c < k; ++c) {
                if (!counts[c]) continue;
                for (int dd = 0; dd < dims; ++dd) {
                    double nv = sums[c][dd] / counts[c];
                    shift = std::max(shift, std::abs(nv - centers[c][dd]));
                    centers[c][dd] = (float)nv;
                }
            }
            if (shift <= eps) break;
        }
        double inertia = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            for (int dd = 0; dd < dims; ++dd) {
                double diff = samples[i][dd] - centers[labels[i]][dd];
                inertia += diff * diff;
            }
        }
        if (inertia < best_inertia) {
            best_inertia = inertia;
            best_centers = centers;
        }
    }
    return best_centers;
}

}  // namespace gr
