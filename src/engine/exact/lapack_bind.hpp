// numpy.linalg exactness binding: numpy's _umath_linalg calls LAPACK inside
// the scipy-openblas64 dll shipped in numpy.libs. Calling the very same binary
// with numpy's exact memory layout (umath_linalg.cpp lstsq) reproduces
// np.linalg.lstsq bit-identically, which no independent implementation can do.
#pragma once

#include <cstdint>
#include "../dll_dir.hpp"
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef far
#undef near
#undef min
#undef max
#else
#include <dlfcn.h>
#endif

namespace lapackbind {

typedef void (*gelsd_fn)(int64_t* m, int64_t* n, int64_t* nrhs, double* a, int64_t* lda, double* b,
                         int64_t* ldb, double* s, double* rcond, int64_t* rank, double* work,
                         int64_t* lwork, int64_t* iwork, int64_t* info);
typedef void (*dgemm_fn)(char* transa, char* transb, int64_t* m, int64_t* n, int64_t* k,
                         double* alpha, double* a, int64_t* lda, double* b, int64_t* ldb,
                         double* beta, double* c, int64_t* ldc, size_t lena, size_t lenb);
typedef void (*dgesv_fn)(int64_t* n, int64_t* nrhs, double* a, int64_t* lda, int64_t* ipiv,
                         double* b, int64_t* ldb, int64_t* info);

inline void* resolve_module() {
    static void* mod = []() -> void* {
        const char* names[] = {"libscipy_openblas64_-63c857e738469261263c764a36be9436.dll",
                               "libscipy_openblas64_.dll"};
#ifdef _WIN32
        HMODULE m = nullptr;
        // mod-integration: prefer the dll shipped inside the mod package
        if (!gr::dlllookup::search_dir().empty()) {
            for (const char* n : names) {
                std::string full = gr::dlllookup::full_path(n);
                m = LoadLibraryExA(full.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                if (m) break;
            }
        }
        if (!m) {
            for (const char* n : names) {
                m = LoadLibraryA(n);
                if (m) break;
            }
        }
        if (!m) {
            // fall back to the python install location on this machine
            m = LoadLibraryA("C:\\Users\\Samuel\\AppData\\Local\\Programs\\Python\\Python314\\Lib\\"
                             "site-packages\\numpy.libs\\"
                             "libscipy_openblas64_-63c857e738469261263c764a36be9436.dll");
        }
        return (void*)m;
#else
        return dlopen("libscipy_openblas64_.so", RTLD_NOW | RTLD_LOCAL);
#endif
    }();
    return mod;
}

inline void* resolve_sym(const char* name) {
    void* mod = resolve_module();
    if (!mod) return nullptr;
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)mod, name);
#else
    return dlsym(mod, name);
#endif
}

inline gelsd_fn resolve_gelsd() {
    static gelsd_fn fn = []() -> gelsd_fn {
        return (gelsd_fn)resolve_sym("scipy_dgelsd_64_");
    }();
    return fn;
}

inline dgemm_fn resolve_dgemm() {
    static dgemm_fn fn = (dgemm_fn)resolve_sym("scipy_dgemm_64_");
    return fn;
}

inline dgesv_fn resolve_dgesv() {
    static dgesv_fn fn = (dgesv_fn)resolve_sym("scipy_dgesv_64_");
    return fn;
}

inline bool available() { return resolve_gelsd() != nullptr; }

// Exact replication of numpy's `A @ B` for C-contiguous float64 row-major
// matrices: numpy dispatches to cblas_dgemm row-major, which openblas
// implements as the fortran kernel with operands swapped (C^T = B^T A^T).
// Verified bit-identical against numpy for arbitrary contents.
inline bool matmul(const double* A, const double* B, double* C, int64_t m, int64_t k, int64_t n) {
    dgemm_fn dgemm = resolve_dgemm();
    if (!dgemm) return false;
    char nt = 'N';
    int64_t nn = n, mm = m, kk = k;
    int64_t ldb = n, lda = k, ldc = n;
    double one = 1.0, zero = 0.0;
    // const cast: fortran reads A/B but the C interface cannot express that
    dgemm(&nt, &nt, &nn, &mm, &kk, &one, const_cast<double*>(B), &ldb, const_cast<double*>(A), &lda,
          &zero, C, &ldc, 1, 1);
    return true;
}

typedef void (*dgemv_fn)(char* trans, int64_t* m, int64_t* n, double* alpha, double* a, int64_t* lda,
                         double* x, int64_t* incx, double* beta, double* y, int64_t* incy, size_t lent);

inline dgemv_fn resolve_dgemv() {
    static dgemv_fn fn = (dgemv_fn)resolve_sym("scipy_dgemv_64_");
    return fn;
}

// Exact replication of numpy's `M @ v` for C-contiguous float64 row-major
// matrix M (m x n) and vector v (n): row-major memory interpreted column-major
// is M^T, and cblas row-major NoTrans reaches the fortran kernel as trans='T'
// on that memory. Validated bit-identical against numpy for 3x3 @ 3.
inline bool matvec(const double* M, const double* v, double* out, int64_t m, int64_t n) {
    dgemv_fn dgemv = resolve_dgemv();
    if (!dgemv) return false;
    char t = 'T';
    int64_t mm = n, nn = m, lda = n, one_i = 1;
    double one = 1.0, zero = 0.0;
    dgemv(&t, &mm, &nn, &one, const_cast<double*>(M), &lda, const_cast<double*>(v), &one_i, &zero, out,
          &one_i, 1);
    return true;
}

// Exact replication of numpy's `X @ M.T` for C-contiguous float64 row-major
// X (m x k) and square M (k x k), m >= 2: scipy-validated fortran invocation
// dgemm('N','T') over column-major copies. Empirically bit-identical to numpy
// for all m >= 2; the m == 1 case dispatches differently in numpy (use matvec).
inline bool matmul_transposed_rhs(const double* X, const double* M, double* C, int64_t m, int64_t k) {
    dgemm_fn dgemm = resolve_dgemm();
    if (!dgemm) return false;
    std::vector<double> Xf((size_t)m * k), Mf((size_t)k * k);
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < k; ++j) Xf[(size_t)j * m + i] = X[(size_t)i * k + j];
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < k; ++j) Mf[(size_t)j * k + i] = M[(size_t)i * k + j];
    std::vector<double> Cf((size_t)m * k, 0.0);
    char nt = 'N', tt = 'T';
    int64_t mm = m, nn = k, kk = k;
    int64_t lda = m, ldb = k, ldc = m;
    double one = 1.0, zero = 0.0;
    dgemm(&nt, &tt, &mm, &nn, &kk, &one, Xf.data(), &lda, Mf.data(), &ldb, &zero, Cf.data(), &ldc, 1, 1);
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < k; ++j) C[(size_t)i * k + j] = Cf[(size_t)j * m + i];
    return true;
}

// Exact replication of np.linalg.inv for a square float64 row-major matrix:
// column-major linearization, identity rhs, single dgesv call, delinearize.
inline bool inv(const double* src, double* dst, int64_t n) {
    dgesv_fn dgesv = resolve_dgesv();
    if (!dgesv) return false;
    std::vector<double> A((size_t)n * n);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) A[(size_t)j * n + i] = src[(size_t)i * n + j];
    std::vector<double> B((size_t)n * n, 0.0);
    for (int64_t i = 0; i < n; ++i) B[(size_t)i * n + i] = 1.0;
    std::vector<int64_t> ipiv((size_t)n);
    int64_t nn = n, info = 0;
    dgesv(&nn, &nn, A.data(), &nn, ipiv.data(), B.data(), &nn, &info);
    if (info != 0) return false;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) dst[(size_t)i * n + j] = B[(size_t)j * n + i];
    return true;
}

// Exact replication of numpy's umath_linalg lstsq for float64 row-major a
// (m x n) and single-rhs b (length m): column-major copies, B padded to
// ldb = max(m,n), workspace query then solve. x receives the first n entries
// of B. Returns false when unavailable or on LAPACK error.
inline bool lstsq(const std::vector<double>& a_cm, int64_t m, int64_t n, const std::vector<double>& b,
                  double rcond, std::vector<double>& x_out) {
    gelsd_fn gelsd = resolve_gelsd();
    if (!gelsd) return false;
    int64_t nrhs = 1;
    int64_t lda = m > 1 ? m : 1;
    int64_t mn = m > n ? m : n;
    int64_t ldb = mn > 1 ? mn : 1;
    // linearize_matrix: column-major copy of row-major input
    std::vector<double> A((size_t)m * n);
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) A[(size_t)j * m + i] = a_cm[(size_t)i * n + j];
    std::vector<double> B((size_t)ldb, 0.0);
    for (int64_t i = 0; i < m; ++i) B[i] = b[i];
    std::vector<double> S((size_t)(m < n ? m : n));
    int64_t rank = 0, info = 0;
    double wkopt = 0;
    int64_t iwkopt = 0;
    int64_t lwork = -1;
    gelsd(&m, &n, &nrhs, A.data(), &lda, B.data(), &ldb, S.data(), &rcond, &rank, &wkopt, &lwork,
          &iwkopt, &info);
    if (info != 0) return false;
    lwork = (int64_t)wkopt;
    std::vector<double> work((size_t)lwork);
    std::vector<int64_t> iwork((size_t)iwkopt);
    gelsd(&m, &n, &nrhs, A.data(), &lda, B.data(), &ldb, S.data(), &rcond, &rank, work.data(), &lwork,
          iwork.data(), &info);
    if (info != 0) return false;
    x_out.assign(B.begin(), B.begin() + n);
    return true;
}

typedef void (*syevd_fn)(char* jobz, char* uplo, int64_t* n, double* a, int64_t* lda, double* w,
                         double* work, int64_t* lwork, int64_t* iwork, int64_t* liwork,
                         int64_t* info);

inline syevd_fn resolve_syevd() {
    static syevd_fn fn = (syevd_fn)resolve_sym("scipy_dsyevd_64_");
    return fn;
}

// Exact replication of np.linalg.eigh for a symmetric float64 matrix given as
// row-major src: column-major linearization, dsyevd jobz='V' uplo='L',
// workspace query then compute. w_out receives ascending eigenvalues, axes_out
// the row-major eigenvector matrix (eigenvector j is column j), matching
// numpy's return layout.
inline bool eigh(const double* src, double* w_out, double* axes_out, int64_t n) {
    syevd_fn syevd = resolve_syevd();
    if (!syevd) return false;
    std::vector<double> A((size_t)n * n);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) A[(size_t)j * n + i] = src[(size_t)i * n + j];
    std::vector<double> W((size_t)n);
    char jobz = 'V', uplo = 'L';
    int64_t info = 0;
    double wkopt = 0;
    int64_t iwkopt = 0;
    int64_t lwork = -1, liwork = -1;
    int64_t nn = n, lda = n;
    syevd(&jobz, &uplo, &nn, A.data(), &lda, W.data(), &wkopt, &lwork, &iwkopt, &liwork, &info);
    if (info != 0) return false;
    lwork = (int64_t)wkopt;
    liwork = iwkopt;
    std::vector<double> work((size_t)lwork);
    std::vector<int64_t> iwork((size_t)liwork);
    syevd(&jobz, &uplo, &nn, A.data(), &lda, W.data(), work.data(), &lwork, iwork.data(), &liwork,
          &info);
    if (info != 0) return false;
    for (int64_t i = 0; i < n; ++i) w_out[i] = W[i];
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) axes_out[(size_t)i * n + j] = A[(size_t)j * n + i];
    return true;
}

}  // namespace lapackbind
