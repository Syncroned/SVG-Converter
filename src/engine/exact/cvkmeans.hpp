// Verbatim port of OpenCV 5.0 cv::kmeans (modules/core/src/kmeans.cpp) restricted
// to the pipeline's usage: CV_32F data, KMEANS_PP_CENTERS, no initial labels.
// Includes the exact MWC RNG (rand.cpp) and float arithmetic semantics.
#pragma once

#include <cstdint>
#include <vector>
#include <cmath>
#include <cfloat>
#include <algorithm>

namespace cvkm {

// cv::RNG - multiply-with-carry, initial state 0xffffffff
struct RNG {
    uint64_t state;
    RNG() : state(0xffffffff) {}
    explicit RNG(uint64_t s) : state(s ? s : 0xffffffff) {}

    unsigned next() {
        state = (uint64_t)(unsigned)state * 4164903690U + (uint64_t)(state >> 32);
        return (unsigned)state;
    }
    operator unsigned() { return next(); }
    operator float() { return next() * 2.3283064365386962890625e-10f; }
    operator double() {
        unsigned t = next();
        return (((uint64_t)t << 32) | next()) * 5.4210108624275221700372640043497e-20;
    }
};

// hal::normL2Sqr_ for float arrays - scalar tail semantics for small n
inline float normL2Sqr(const float* a, const float* b, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) {
        float v = a[i] - b[i];
        s += v * v;
    }
    return s;
}

struct MatView {
    // rows x cols float32 matrix, row-major contiguous
    std::vector<float> buf;
    int rows = 0, cols = 0;
    MatView() {}
    MatView(int r, int c) : buf((size_t)r * c, 0.f), rows(r), cols(c) {}
    float* ptr(int i) { return buf.data() + (size_t)i * cols; }
    const float* ptr(int i) const { return buf.data() + (size_t)i * cols; }
};

inline void generateCentersPP(const MatView& data, MatView& out_centers, int K, RNG& rng, int trials) {
    const int dims = data.cols, N = data.rows;
    std::vector<int> centers(K);
    std::vector<float> distbuf((size_t)N * 3);
    float* dist = distbuf.data();
    float* tdist = dist + N;
    float* tdist2 = tdist + N;
    double sum0 = 0;

    centers[0] = (unsigned)rng % N;

    for (int i = 0; i < N; i++) {
        dist[i] = normL2Sqr(data.ptr(i), data.ptr(centers[0]), dims);
        sum0 += dist[i];
    }

    for (int k = 1; k < K; k++) {
        double bestSum = DBL_MAX;
        int bestCenter = -1;

        for (int j = 0; j < trials; j++) {
            double p = (double)rng * sum0;
            int ci = 0;
            for (; ci < N - 1; ci++) {
                p -= dist[ci];
                if (p <= 0) break;
            }

            // KMeansPPDistanceComputer - elementwise independent
            for (int i = 0; i < N; i++) {
                float d = normL2Sqr(data.ptr(i), data.ptr(ci), dims);
                tdist2[i] = std::min(d, dist[i]);
            }
            double s = 0;
            int i = 0;
            // CV_ENABLE_UNROLLED block
            for (; i + 7 < N; i += 8) {
                s += tdist2[i + 0] + tdist2[i + 1] + tdist2[i + 2] + tdist2[i + 3] +
                     tdist2[i + 4] + tdist2[i + 5] + tdist2[i + 6] + tdist2[i + 7];
            }
            for (; i < N; i++) {
                s += tdist2[i];
            }

            if (s < bestSum) {
                bestSum = s;
                bestCenter = ci;
                std::swap(tdist, tdist2);
            }
        }
        centers[k] = bestCenter;
        sum0 = bestSum;
        std::swap(dist, tdist);
    }

    for (int k = 0; k < K; k++) {
        const float* src = data.ptr(centers[k]);
        float* dst = out_centers.ptr(k);
        for (int j = 0; j < dims; j++) dst[j] = src[j];
    }
}

// exact cv::kmeans port. data: N x dims float rows. Returns centers (K x dims)
// and compactness; labels optional.
inline double kmeans(const std::vector<float>& databuf, int N, int dims, int K,
                     int maxCount_in, double epsilon_in, int attempts, bool pp_centers,
                     std::vector<float>& out_centers, std::vector<int>* out_labels = nullptr) {
    MatView data;
    data.buf = databuf;
    data.rows = N;
    data.cols = dims;

    std::vector<int> labels(N, 0);
    std::vector<int> best_labels(N, 0);

    MatView centers(K, dims), old_centers(K, dims);
    std::vector<float> temp(dims);
    std::vector<int> counters(K);
    std::vector<double> dists(N);
    RNG rng; // theRNG() initial state per fresh thread - see note below

    double epsilon = std::max(epsilon_in, 0.0);
    epsilon *= epsilon;
    int maxCount = std::min(std::max(maxCount_in, 2), 100);
    if (K == 1) {
        attempts = 1;
        maxCount = 2;
    }

    double best_compactness = DBL_MAX;
    for (int a = 0; a < attempts; a++) {
        double compactness = 0;

        for (int iter = 0;;) {
            double max_center_shift = iter == 0 ? DBL_MAX : 0.0;

            std::swap(centers.buf, old_centers.buf);

            if (iter == 0 && (a > 0 || true)) { // no initial labels in our usage
                if (pp_centers)
                    generateCentersPP(data, centers, K, rng, 3);
                // random-center variant unused in the pipeline
            } else {
                std::fill(centers.buf.begin(), centers.buf.end(), 0.f);
                for (int k = 0; k < K; k++) counters[k] = 0;

                for (int i = 0; i < N; i++) {
                    const float* sample = data.ptr(i);
                    int k = labels[i];
                    float* center = centers.ptr(k);
                    for (int j = 0; j < dims; j++) center[j] += sample[j];
                    counters[k]++;
                }

                for (int k = 0; k < K; k++) {
                    if (counters[k] != 0) continue;

                    int max_k = 0;
                    for (int k1 = 1; k1 < K; k1++) {
                        if (counters[max_k] < counters[k1]) max_k = k1;
                    }

                    double max_dist = 0;
                    int farthest_i = -1;
                    float* base_center = centers.ptr(max_k);
                    float scale = 1.f / counters[max_k];
                    for (int j = 0; j < dims; j++) temp[j] = base_center[j] * scale;

                    for (int i = 0; i < N; i++) {
                        if (labels[i] != max_k) continue;
                        const float* sample = data.ptr(i);
                        double dist = normL2Sqr(sample, temp.data(), dims);
                        if (max_dist <= dist) {
                            max_dist = dist;
                            farthest_i = i;
                        }
                    }

                    counters[max_k]--;
                    counters[k]++;
                    labels[farthest_i] = k;

                    const float* sample = data.ptr(farthest_i);
                    float* cur_center = centers.ptr(k);
                    for (int j = 0; j < dims; j++) {
                        base_center[j] -= sample[j];
                        cur_center[j] += sample[j];
                    }
                }

                for (int k = 0; k < K; k++) {
                    float* center = centers.ptr(k);
                    float scale = 1.f / counters[k];
                    for (int j = 0; j < dims; j++) center[j] *= scale;

                    if (iter > 0) {
                        double dist = 0;
                        const float* old_center = old_centers.ptr(k);
                        for (int j = 0; j < dims; j++) {
                            double t = center[j] - old_center[j];
                            dist += t * t;
                        }
                        max_center_shift = std::max(max_center_shift, dist);
                    }
                }
            }

            bool isLastIter = (++iter == std::max(maxCount, 2) || max_center_shift <= epsilon);

            if (isLastIter) {
                // onlyDistance=true path
                for (int i = 0; i < N; i++) {
                    const float* sample = data.ptr(i);
                    const float* center = centers.ptr(labels[i]);
                    dists[i] = normL2Sqr(sample, center, dims);
                }
                // cv::sum over double array - sequential accumulation
                double s = 0;
                for (int i = 0; i < N; i++) s += dists[i];
                compactness = s;
                break;
            } else {
                // assign labels
                for (int i = 0; i < N; i++) {
                    const float* sample = data.ptr(i);
                    int k_best = 0;
                    double min_dist = DBL_MAX;
                    for (int k = 0; k < K; k++) {
                        const float* center = centers.ptr(k);
                        const double dist = normL2Sqr(sample, center, dims);
                        if (min_dist > dist) {
                            min_dist = dist;
                            k_best = k;
                        }
                    }
                    dists[i] = min_dist;
                    labels[i] = k_best;
                }
            }
        }

        if (compactness < best_compactness) {
            best_compactness = compactness;
            out_centers = centers.buf;
            best_labels = labels;
        }
    }

    if (out_labels) *out_labels = best_labels;
    return best_compactness;
}

} // namespace cvkm
