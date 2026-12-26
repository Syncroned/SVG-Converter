#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

void xss_argsort_f32(const float* values, size_t size, std::vector<int64_t>& out_indices);
void xss_argsort_f64(const double* values, size_t size, std::vector<int64_t>& out_indices);
void xss_argsort_i64(const int64_t* values, size_t size, std::vector<int64_t>& out_indices);
