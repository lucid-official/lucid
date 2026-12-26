// lucid/_C/backend/cpu/Lapack.cpp
//
// Implements the LAPACK wrappers declared in Lapack.h.  Each function:
//   1. Copies the input to a temporary column-major buffer using vDSP_mtrans.
//   2. Calls the Accelerate LAPACK routine with lwork=-1 to query workspace
//      size, allocates the workspace, then calls the routine again.
//   3. Converts results back to row-major and writes them to the output buffers.
//
// The column-major round-trip is unavoidable because LAPACK was written in
// Fortran, which uses column-major ("Fortran order") storage natively.  Using
// vDSP_mtrans for the conversion avoids scalar loops in the hot path.

#include "Lapack.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "NullSafeBytes.h"

namespace lucid::backend::cpu {

namespace {

// Accelerate's new LAPACK interface (-DACCELERATE_NEW_LAPACK) exposes
// __LAPACK_int as the INTEGER argument type — int in LP64 mode, long in
// ILP64. The legacy __CLPK_integer alias is gone in the new headers.
using i32 = __LAPACK_int;

// A leading dimension LAPACK will accept.
//
// Every LAPACK routine documents its leading dimensions as ``LD? >=
// max(1, ?)`` — at least one, even when the extent it describes is zero.
// Passing the extent straight through means a degenerate matrix arrives
// with ``LDA = 0``, which is an illegal argument, and LAPACK says so on
// its own terms: the Fortran runtime prints
//
//     ** On entry to DGESDD, parameter number  5 had an illegal value
//
// straight to file descriptor 2, where nothing in this process can catch
// or redirect it, and then returns a negative ``info`` that surfaced as
// ``LucidError: LAPACK invalid argument index5`` — which reads as though
// the caller's matrix were at fault when it was this file's argument
// marshalling.
//
// Callers short-circuit degenerate shapes before reaching here (see
// ``linalg_detail::empty_matrix``), so this clamp should never be what
// rescues a call.  It is here so that a caller which forgets still makes
// a well-formed one, rather than writing to a stream Lucid does not own.
inline i32 ld(std::int64_t extent) {
    return static_cast<i32>(std::max<std::int64_t>(1, extent));
}

// Transposes a rows×cols row-major matrix to cols×rows column-major layout.
// vDSP_mtrans(src, 1, dst, 1, cols, rows) reads rows rows of length cols
// and writes them as columns, which is equivalent to a full matrix transpose.
inline void rowmajor_to_colmajor_f32(const float* src, float* dst, int rows, int cols) {
    vDSP_mtrans(src, 1, dst, 1, cols, rows);
}

inline void rowmajor_to_colmajor_f64(const double* src, double* dst, int rows, int cols) {
    vDSP_mtransD(src, 1, dst, 1, cols, rows);
}

// Transposes a cols×rows column-major matrix back to rows×cols row-major layout.
inline void colmajor_to_rowmajor_f32(const float* src, float* dst, int rows, int cols) {
    vDSP_mtrans(src, 1, dst, 1, rows, cols);
}

inline void colmajor_to_rowmajor_f64(const double* src, double* dst, int rows, int cols) {
    vDSP_mtransD(src, 1, dst, 1, rows, cols);
}

}  // namespace

void transpose_to_col_major_f32(const float* src, float* dst, int rows, int cols) {
    rowmajor_to_colmajor_f32(src, dst, rows, cols);
}

void transpose_to_col_major_f64(const double* src, double* dst, int rows, int cols) {
    rowmajor_to_colmajor_f64(src, dst, rows, cols);
}

void transpose_from_col_major_f32(const float* src, float* dst, int rows, int cols) {
    colmajor_to_rowmajor_f32(src, dst, rows, cols);
}

void transpose_from_col_major_f64(const double* src, double* dst, int rows, int cols) {
    colmajor_to_rowmajor_f64(src, dst, rows, cols);
}

void lapack_inv_f32(float* A, int n, int* info_out) {
    std::vector<float> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), n, n);

    std::vector<i32> ipiv(n);
    i32 N = n;
    i32 lda = ld(n);
    i32 info = 0;
    sgetrf_(&N, &N, Ac.data(), &lda, ipiv.data(), &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    i32 lwork = -1;
    float wkopt;
    sgetri_(&N, Ac.data(), &lda, ipiv.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    if (lwork < n)
        lwork = n;
    std::vector<float> work(static_cast<std::size_t>(lwork));
    sgetri_(&N, Ac.data(), &lda, ipiv.data(), work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f32(Ac.data(), A, n, n);
    *info_out = 0;
}

void lapack_inv_f64(double* A, int n, int* info_out) {
    std::vector<double> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), n, n);

    std::vector<i32> ipiv(n);
    i32 N = n;
    i32 lda = ld(n);
    i32 info = 0;
    dgetrf_(&N, &N, Ac.data(), &lda, ipiv.data(), &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    i32 lwork = -1;
    double wkopt;
    dgetri_(&N, Ac.data(), &lda, ipiv.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    if (lwork < n)
        lwork = n;
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dgetri_(&N, Ac.data(), &lda, ipiv.data(), work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f64(Ac.data(), A, n, n);
    *info_out = 0;
}

void lapack_solve_f32(float* A, float* B, int n, int nrhs, int* info_out) {
    std::vector<float> Ac(static_cast<std::size_t>(n) * n);
    std::vector<float> Bc(static_cast<std::size_t>(n) * nrhs);
    rowmajor_to_colmajor_f32(A, Ac.data(), n, n);
    rowmajor_to_colmajor_f32(B, Bc.data(), n, nrhs);

    std::vector<i32> ipiv(n);
    i32 N = n, NRHS = nrhs, lda = ld(n), ldb = ld(n);
    i32 info = 0;
    sgesv_(&N, &NRHS, Ac.data(), &lda, ipiv.data(), Bc.data(), &ldb, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f32(Bc.data(), B, n, nrhs);
    *info_out = 0;
}

void lapack_solve_f64(double* A, double* B, int n, int nrhs, int* info_out) {
    std::vector<double> Ac(static_cast<std::size_t>(n) * n);
    std::vector<double> Bc(static_cast<std::size_t>(n) * nrhs);
    rowmajor_to_colmajor_f64(A, Ac.data(), n, n);
    rowmajor_to_colmajor_f64(B, Bc.data(), n, nrhs);

    std::vector<i32> ipiv(n);
    i32 N = n, NRHS = nrhs, lda = ld(n), ldb = ld(n);
    i32 info = 0;
    dgesv_(&N, &NRHS, Ac.data(), &lda, ipiv.data(), Bc.data(), &ldb, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f64(Bc.data(), B, n, nrhs);
    *info_out = 0;
}

namespace {

template <typename T>
void split_lu(const T* LU_col, int n, T* L_out, T* U_out) {
    std::vector<T> LU_row(static_cast<std::size_t>(n) * n);
    if constexpr (std::is_same_v<T, float>)
        colmajor_to_rowmajor_f32(LU_col, LU_row.data(), n, n);
    else
        colmajor_to_rowmajor_f64(LU_col, LU_row.data(), n, n);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const T v = LU_row[i * n + j];
            if (i > j) {
                L_out[i * n + j] = v;
                U_out[i * n + j] = T{0};
            } else if (i < j) {
                L_out[i * n + j] = T{0};
                U_out[i * n + j] = v;
            } else {
                L_out[i * n + j] = T{1};
                U_out[i * n + j] = v;
            }
        }
    }
}

}  // namespace

void lapack_lu_f32(const float* A, int n, int* ipiv, float* L_out, float* U_out, int* info_out) {
    std::vector<float> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), n, n);

    std::vector<i32> ipiv_local(n);
    i32 N = n, lda = ld(n), info = 0;
    sgetrf_(&N, &N, Ac.data(), &lda, ipiv_local.data(), &info);
    if (info < 0) {
        *info_out = info;
        return;
    }

    for (int i = 0; i < n; ++i)
        ipiv[i] = ipiv_local[i];
    split_lu(Ac.data(), n, L_out, U_out);
    *info_out = info;
}

void lapack_lu_f64(const double* A, int n, int* ipiv, double* L_out, double* U_out, int* info_out) {
    std::vector<double> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), n, n);

    std::vector<i32> ipiv_local(n);
    i32 N = n, lda = ld(n), info = 0;
    dgetrf_(&N, &N, Ac.data(), &lda, ipiv_local.data(), &info);
    if (info < 0) {
        *info_out = info;
        return;
    }

    for (int i = 0; i < n; ++i)
        ipiv[i] = ipiv_local[i];
    split_lu(Ac.data(), n, L_out, U_out);
    *info_out = info;
}

void lapack_cholesky_f32(float* A, int n, bool lower, int* info_out) {
    std::vector<float> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), n, n);

    char uplo = lower ? 'L' : 'U';
    i32 N = n, lda = ld(n), info = 0;
    spotrf_(&uplo, &N, Ac.data(), &lda, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f32(Ac.data(), A, n, n);

    if (lower) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                A[i * n + j] = 0.0f;
    } else {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < i; ++j)
                A[i * n + j] = 0.0f;
    }
    *info_out = 0;
}

void lapack_cholesky_f64(double* A, int n, bool lower, int* info_out) {
    std::vector<double> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), n, n);

    char uplo = lower ? 'L' : 'U';
    i32 N = n, lda = ld(n), info = 0;
    dpotrf_(&uplo, &N, Ac.data(), &lda, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f64(Ac.data(), A, n, n);
    if (lower) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                A[i * n + j] = 0.0;
    } else {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < i; ++j)
                A[i * n + j] = 0.0;
    }
    *info_out = 0;
}

void lapack_qr_f32(const float* A, int m, int n, float* Q, float* R, int* info_out) {
    const int k = std::min(m, n);
    std::vector<float> Ac(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), m, n);

    std::vector<float> tau(static_cast<std::size_t>(k));
    i32 M = m, N = n, lda = ld(m), info = 0;

    i32 lwork = -1;
    float wkopt;
    sgeqrf_(&M, &N, Ac.data(), &lda, tau.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    if (lwork < std::max(1, n))
        lwork = std::max(1, n);
    std::vector<float> work(static_cast<std::size_t>(lwork));
    sgeqrf_(&M, &N, Ac.data(), &lda, tau.data(), work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    std::vector<float> R_row(static_cast<std::size_t>(k) * n, 0.0f);
    for (int i = 0; i < k; ++i)
        for (int j = i; j < n; ++j)
            R_row[i * n + j] = Ac[j * m + i];
    detail::copy_bytes_if_nonempty(R, R_row.data(), R_row.size() * sizeof(float));

    i32 K = k;
    lwork = -1;
    sorgqr_(&M, &K, &K, Ac.data(), &lda, tau.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    if (lwork < std::max(1, k))
        lwork = std::max(1, k);
    work.resize(static_cast<std::size_t>(lwork));
    sorgqr_(&M, &K, &K, Ac.data(), &lda, tau.data(), work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j)
            Q[i * k + j] = Ac[j * m + i];

    *info_out = 0;
}

void lapack_qr_f64(const double* A, int m, int n, double* Q, double* R, int* info_out) {
    const int k = std::min(m, n);
    std::vector<double> Ac(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), m, n);

    std::vector<double> tau(static_cast<std::size_t>(k));
    i32 M = m, N = n, lda = ld(m), info = 0;

    i32 lwork = -1;
    double wkopt;
    dgeqrf_(&M, &N, Ac.data(), &lda, tau.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    if (lwork < std::max(1, n))
        lwork = std::max(1, n);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dgeqrf_(&M, &N, Ac.data(), &lda, tau.data(), work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    std::vector<double> R_row(static_cast<std::size_t>(k) * n, 0.0);
    for (int i = 0; i < k; ++i)
        for (int j = i; j < n; ++j)
            R_row[i * n + j] = Ac[j * m + i];
    detail::copy_bytes_if_nonempty(R, R_row.data(), R_row.size() * sizeof(double));

    i32 K = k;
    lwork = -1;
    dorgqr_(&M, &K, &K, Ac.data(), &lda, tau.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    if (lwork < std::max(1, k))
        lwork = std::max(1, k);
    work.resize(static_cast<std::size_t>(lwork));
    dorgqr_(&M, &K, &K, Ac.data(), &lda, tau.data(), work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j)
            Q[i * k + j] = Ac[j * m + i];

    *info_out = 0;
}

void lapack_svd_f32(const float* A,
                    int m,
                    int n,
                    bool full_matrices,
                    float* U_out,
                    float* S_out,
                    float* Vt_out,
                    int* info_out) {
    const int k = std::min(m, n);
    std::vector<float> Ac(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), m, n);

    char jobz = full_matrices ? 'A' : 'S';
    const int u_cols = full_matrices ? m : k;
    const int vt_rows = full_matrices ? n : k;
    std::vector<float> Uc(static_cast<std::size_t>(m) * u_cols);
    std::vector<float> Vtc(static_cast<std::size_t>(vt_rows) * n);
    std::vector<float> Sv(k);

    i32 M = m, N = n, lda = ld(m), ldu = ld(m), ldvt = ld(vt_rows), info = 0;
    std::vector<i32> iwork(8 * k);

    i32 lwork = -1;
    float wkopt;
    sgesdd_(&jobz, &M, &N, Ac.data(), &lda, Sv.data(), Uc.data(), &ldu, Vtc.data(), &ldvt, &wkopt,
            &lwork, iwork.data(), &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<float> work(static_cast<std::size_t>(lwork));
    sgesdd_(&jobz, &M, &N, Ac.data(), &lda, Sv.data(), Uc.data(), &ldu, Vtc.data(), &ldvt,
            work.data(), &lwork, iwork.data(), &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f32(Uc.data(), U_out, m, u_cols);

    detail::copy_bytes_if_nonempty(S_out, Sv.data(), k * sizeof(float));

    colmajor_to_rowmajor_f32(Vtc.data(), Vt_out, vt_rows, n);

    *info_out = 0;
}

void lapack_svd_f64(const double* A,
                    int m,
                    int n,
                    bool full_matrices,
                    double* U_out,
                    double* S_out,
                    double* Vt_out,
                    int* info_out) {
    const int k = std::min(m, n);
    std::vector<double> Ac(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), m, n);

    char jobz = full_matrices ? 'A' : 'S';
    const int u_cols = full_matrices ? m : k;
    const int vt_rows = full_matrices ? n : k;
    std::vector<double> Uc(static_cast<std::size_t>(m) * u_cols);
    std::vector<double> Vtc(static_cast<std::size_t>(vt_rows) * n);
    std::vector<double> Sv(k);

    i32 M = m, N = n, lda = ld(m), ldu = ld(m), ldvt = ld(vt_rows), info = 0;
    std::vector<i32> iwork(8 * k);

    i32 lwork = -1;
    double wkopt;
    dgesdd_(&jobz, &M, &N, Ac.data(), &lda, Sv.data(), Uc.data(), &ldu, Vtc.data(), &ldvt, &wkopt,
            &lwork, iwork.data(), &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dgesdd_(&jobz, &M, &N, Ac.data(), &lda, Sv.data(), Uc.data(), &ldu, Vtc.data(), &ldvt,
            work.data(), &lwork, iwork.data(), &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f64(Uc.data(), U_out, m, u_cols);
    detail::copy_bytes_if_nonempty(S_out, Sv.data(), k * sizeof(double));
    colmajor_to_rowmajor_f64(Vtc.data(), Vt_out, vt_rows, n);

    *info_out = 0;
}

void lapack_eigh_f32(const float* A, int n, float* w, float* V_out, int* info_out, char uplo) {
    std::vector<float> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), n, n);

    char jobz = 'V';
    i32 N = n, lda = ld(n), info = 0;

    i32 lwork = -1, liwork = -1;
    float wkopt;
    i32 iwkopt;
    ssyevd_(&jobz, &uplo, &N, Ac.data(), &lda, w, &wkopt, &lwork, &iwkopt, &liwork, &info);
    lwork = static_cast<i32>(wkopt);
    liwork = iwkopt;
    std::vector<float> work(static_cast<std::size_t>(lwork));
    std::vector<i32> iwork(static_cast<std::size_t>(liwork));
    ssyevd_(&jobz, &uplo, &N, Ac.data(), &lda, w, work.data(), &lwork, iwork.data(), &liwork,
            &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            V_out[i * n + j] = Ac[j * n + i];

    *info_out = 0;
}

void lapack_eigh_f64(const double* A, int n, double* w, double* V_out, int* info_out, char uplo) {
    std::vector<double> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), n, n);

    char jobz = 'V';
    i32 N = n, lda = ld(n), info = 0;

    i32 lwork = -1, liwork = -1;
    double wkopt;
    i32 iwkopt;
    dsyevd_(&jobz, &uplo, &N, Ac.data(), &lda, w, &wkopt, &lwork, &iwkopt, &liwork, &info);
    lwork = static_cast<i32>(wkopt);
    liwork = iwkopt;
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<i32> iwork(static_cast<std::size_t>(liwork));
    dsyevd_(&jobz, &uplo, &N, Ac.data(), &lda, w, work.data(), &lwork, iwork.data(), &liwork,
            &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            V_out[i * n + j] = Ac[j * n + i];

    *info_out = 0;
}

void lapack_eig_f32(const float* A, int n, float* wr, float* wi, float* VR, int* info_out) {
    std::vector<float> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), n, n);

    char jobvl = 'N', jobvr = (VR ? 'V' : 'N');
    i32 N = n, lda = ld(n), ldvl = 1, ldvr = ld((VR ? n : 1)), info = 0;

    std::vector<float> VL_dummy(1);
    std::vector<float> VRc(static_cast<std::size_t>(n) * (VR ? n : 0));

    i32 lwork = -1;
    float wkopt;
    sgeev_(&jobvl, &jobvr, &N, Ac.data(), &lda, wr, wi, VL_dummy.data(), &ldvl, VRc.data(), &ldvr,
           &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<float> work(static_cast<std::size_t>(lwork));
    sgeev_(&jobvl, &jobvr, &N, Ac.data(), &lda, wr, wi, VL_dummy.data(), &ldvl, VRc.data(), &ldvr,
           work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    if (VR) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                VR[i * n + j] = VRc[j * n + i];
    }
    *info_out = 0;
}

void lapack_eig_f64(const double* A, int n, double* wr, double* wi, double* VR, int* info_out) {
    std::vector<double> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), n, n);

    char jobvl = 'N', jobvr = (VR ? 'V' : 'N');
    i32 N = n, lda = ld(n), ldvl = 1, ldvr = ld((VR ? n : 1)), info = 0;

    std::vector<double> VL_dummy(1);
    std::vector<double> VRc(static_cast<std::size_t>(n) * (VR ? n : 0));

    i32 lwork = -1;
    double wkopt;
    dgeev_(&jobvl, &jobvr, &N, Ac.data(), &lda, wr, wi, VL_dummy.data(), &ldvl, VRc.data(), &ldvr,
           &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dgeev_(&jobvl, &jobvr, &N, Ac.data(), &lda, wr, wi, VL_dummy.data(), &ldvl, VRc.data(), &ldvr,
           work.data(), &lwork, &info);
    if (info != 0) {
        *info_out = info;
        return;
    }

    if (VR) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                VR[i * n + j] = VRc[j * n + i];
    }
    *info_out = 0;
}

// LU factorisation (packed format): returns the raw dgetrf_ output where the
// unit-lower and upper triangular factors share a single matrix (LAPACK packed
// format), plus the 1-based pivot index array.
//
// Out layout matches reference framework's lu_factor / the reference LU factor API:
//   LU_out  : n×n row-major packed LU  (L below diagonal, U on/above diagonal,
//             implicit unit diagonal of L)
//   ipiv_out: n int32_t pivot indices (1-based, matching LAPACK convention)
void lapack_lu_factor_f32(
    const float* A, int m, int n, float* LU_out, int* ipiv_out, int* info_out) {
    // ``?getrf`` factorises an m-by-n matrix and always has; this wrapper
    // passed ``n`` for both extents, which made the rectangular case
    // unreachable rather than unsupported.  The pivot vector has
    // ``min(m, n)`` entries — one per elimination step, and there are only
    // as many steps as the shorter side.
    const int k = std::min(m, n);
    std::vector<float> Ac(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), m, n);

    std::vector<i32> ipiv_local(static_cast<std::size_t>(k));
    i32 M = m, N = n, lda = ld(m), info = 0;
    sgetrf_(&M, &N, Ac.data(), &lda, ipiv_local.data(), &info);
    if (info < 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f32(Ac.data(), LU_out, m, n);
    for (int i = 0; i < k; ++i)
        ipiv_out[i] = static_cast<int>(ipiv_local[i]);
    *info_out = info;
}

void lapack_lu_factor_f64(
    const double* A, int m, int n, double* LU_out, int* ipiv_out, int* info_out) {
    // ``?getrf`` factorises an m-by-n matrix and always has; this wrapper
    // passed ``n`` for both extents, which made the rectangular case
    // unreachable rather than unsupported.  The pivot vector has
    // ``min(m, n)`` entries — one per elimination step, and there are only
    // as many steps as the shorter side.
    const int k = std::min(m, n);
    std::vector<double> Ac(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), m, n);

    std::vector<i32> ipiv_local(static_cast<std::size_t>(k));
    i32 M = m, N = n, lda = ld(m), info = 0;
    dgetrf_(&M, &N, Ac.data(), &lda, ipiv_local.data(), &info);
    if (info < 0) {
        *info_out = info;
        return;
    }

    colmajor_to_rowmajor_f64(Ac.data(), LU_out, m, n);
    for (int i = 0; i < k; ++i)
        ipiv_out[i] = static_cast<int>(ipiv_local[i]);
    *info_out = info;
}

// ── lstsq ────────────────────────────────────────────────────────────────────
// Uses sgels_/dgels_ to solve min||AX-B||_2 (overdetermined or underdetermined).
// A is m×n; B is m×nrhs on entry, solution X in first n rows on exit.
// Both A and B are modified in-place.

void lapack_lstsq_f32(const float* A, float* B, int m, int n, int nrhs, int* info_out) {
    char trans = 'N';
    std::vector<float> Ac(static_cast<std::size_t>(m) * n);
    std::vector<float> Bc(static_cast<std::size_t>(std::max(m, n)) * nrhs, 0.0f);
    rowmajor_to_colmajor_f32(A, Ac.data(), m, n);
    rowmajor_to_colmajor_f32(B, Bc.data(), m, nrhs);

    i32 M = m, N = n, NRHS = nrhs, lda = ld(m), ldb = ld(std::max(m, n)), info = 0;
    float wkopt = 0.0f;
    i32 lwork = -1;
    sgels_(&trans, &M, &N, &NRHS, Ac.data(), &lda, Bc.data(), &ldb, &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<float> work(static_cast<std::size_t>(lwork));
    sgels_(&trans, &M, &N, &NRHS, Ac.data(), &lda, Bc.data(), &ldb, work.data(), &lwork, &info);
    *info_out = info;
    if (info == 0)
        colmajor_to_rowmajor_f32(Bc.data(), B, std::max(m, n), nrhs);
}

void lapack_lstsq_f64(const double* A, double* B, int m, int n, int nrhs, int* info_out) {
    char trans = 'N';
    std::vector<double> Ac(static_cast<std::size_t>(m) * n);
    std::vector<double> Bc(static_cast<std::size_t>(std::max(m, n)) * nrhs, 0.0);
    rowmajor_to_colmajor_f64(A, Ac.data(), m, n);
    rowmajor_to_colmajor_f64(B, Bc.data(), m, nrhs);

    i32 M = m, N = n, NRHS = nrhs, lda = ld(m), ldb = ld(std::max(m, n)), info = 0;
    double wkopt = 0.0;
    i32 lwork = -1;
    dgels_(&trans, &M, &N, &NRHS, Ac.data(), &lda, Bc.data(), &ldb, &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dgels_(&trans, &M, &N, &NRHS, Ac.data(), &lda, Bc.data(), &ldb, work.data(), &lwork, &info);
    *info_out = info;
    if (info == 0)
        colmajor_to_rowmajor_f64(Bc.data(), B, std::max(m, n), nrhs);
}

// ── lu_solve ──────────────────────────────────────────────────────────────────
// Solve AX=B given LU packed matrix and 1-based pivot vector from lu_factor.
// Uses sgetrs_/dgetrs_. B is overwritten with X.

void lapack_lu_solve_f32(
    const float* LU, const int* ipiv, float* B, int n, int nrhs, int* info_out) {
    char trans = 'N';
    std::vector<float> LUc(static_cast<std::size_t>(n) * n);
    std::vector<float> Bc(static_cast<std::size_t>(n) * nrhs);
    rowmajor_to_colmajor_f32(LU, LUc.data(), n, n);
    rowmajor_to_colmajor_f32(B, Bc.data(), n, nrhs);

    // Convert 1-based int32 ipiv to LAPACK i32 (also 1-based)
    std::vector<i32> piv(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        piv[static_cast<std::size_t>(i)] = static_cast<i32>(ipiv[i]);

    i32 N = n, NRHS = nrhs, lda = ld(n), ldb = ld(n), info = 0;
    sgetrs_(&trans, &N, &NRHS, LUc.data(), &lda, piv.data(), Bc.data(), &ldb, &info);
    *info_out = info;
    if (info == 0)
        colmajor_to_rowmajor_f32(Bc.data(), B, n, nrhs);
}

void lapack_lu_solve_f64(
    const double* LU, const int* ipiv, double* B, int n, int nrhs, int* info_out) {
    char trans = 'N';
    std::vector<double> LUc(static_cast<std::size_t>(n) * n);
    std::vector<double> Bc(static_cast<std::size_t>(n) * nrhs);
    rowmajor_to_colmajor_f64(LU, LUc.data(), n, n);
    rowmajor_to_colmajor_f64(B, Bc.data(), n, nrhs);

    std::vector<i32> piv(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        piv[static_cast<std::size_t>(i)] = static_cast<i32>(ipiv[i]);

    i32 N = n, NRHS = nrhs, lda = ld(n), ldb = ld(n), info = 0;
    dgetrs_(&trans, &N, &NRHS, LUc.data(), &lda, piv.data(), Bc.data(), &ldb, &info);
    *info_out = info;
    if (info == 0)
        colmajor_to_rowmajor_f64(Bc.data(), B, n, nrhs);
}

// ── householder_product ───────────────────────────────────────────────────────
// Reconstruct Q (m×k) from Householder reflectors stored in H and tau.
// H is m×n (geqrf output), tau is length k=min(m,n). Uses sorgqr_/dorgqr_.

void lapack_householder_product_f32(
    const float* H, const float* tau, float* Q_out, int m, int n, int k, int* info_out) {
    std::vector<float> Hc(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f32(H, Hc.data(), m, n);

    i32 M = m, N = k, K = k, lda = ld(m), info = 0;
    float wkopt = 0.0f;
    i32 lwork = -1;
    sorgqr_(&M, &N, &K, Hc.data(), &lda, const_cast<float*>(tau), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<float> work(static_cast<std::size_t>(lwork));
    sorgqr_(&M, &N, &K, Hc.data(), &lda, const_cast<float*>(tau), work.data(), &lwork, &info);
    *info_out = info;
    if (info == 0)
        colmajor_to_rowmajor_f32(Hc.data(), Q_out, m, k);
}

void lapack_householder_product_f64(
    const double* H, const double* tau, double* Q_out, int m, int n, int k, int* info_out) {
    std::vector<double> Hc(static_cast<std::size_t>(m) * n);
    rowmajor_to_colmajor_f64(H, Hc.data(), m, n);

    i32 M = m, N = k, K = k, lda = ld(m), info = 0;
    double wkopt = 0.0;
    i32 lwork = -1;
    dorgqr_(&M, &N, &K, Hc.data(), &lda, const_cast<double*>(tau), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dorgqr_(&M, &N, &K, Hc.data(), &lda, const_cast<double*>(tau), work.data(), &lwork, &info);
    *info_out = info;
    if (info == 0)
        colmajor_to_rowmajor_f64(Hc.data(), Q_out, m, k);
}

// ── ldl_factor ────────────────────────────────────────────────────────────────
// LDL^T factorization of symmetric n×n matrix A. Uses ssytrf_/dsytrf_.
// A_out receives the packed LAPACK result; ipiv receives 1-based pivot indices.
// ``info > 0`` (an exactly-zero entry of D) still completes the factorisation,
// so the result is written for it too; only an illegal argument writes nothing.

void lapack_ldl_factor_f32(const float* A, float* A_out, int* ipiv, int n, int* info_out) {
    char uplo = 'L';
    std::vector<float> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f32(A, Ac.data(), n, n);

    std::vector<i32> piv(static_cast<std::size_t>(n));
    float wkopt = 0.0f;
    i32 N = n, lda = ld(n), info = 0, lwork = -1;
    ssytrf_(&uplo, &N, Ac.data(), &lda, piv.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<float> work(static_cast<std::size_t>(lwork));
    ssytrf_(&uplo, &N, Ac.data(), &lda, piv.data(), work.data(), &lwork, &info);
    *info_out = info;
    if (info >= 0) {
        colmajor_to_rowmajor_f32(Ac.data(), A_out, n, n);
        for (int i = 0; i < n; ++i)
            ipiv[i] = static_cast<int>(piv[static_cast<std::size_t>(i)]);
    }
}

void lapack_ldl_factor_f64(const double* A, double* A_out, int* ipiv, int n, int* info_out) {
    char uplo = 'L';
    std::vector<double> Ac(static_cast<std::size_t>(n) * n);
    rowmajor_to_colmajor_f64(A, Ac.data(), n, n);

    std::vector<i32> piv(static_cast<std::size_t>(n));
    double wkopt = 0.0;
    i32 N = n, lda = ld(n), info = 0, lwork = -1;
    dsytrf_(&uplo, &N, Ac.data(), &lda, piv.data(), &wkopt, &lwork, &info);
    lwork = static_cast<i32>(wkopt);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dsytrf_(&uplo, &N, Ac.data(), &lda, piv.data(), work.data(), &lwork, &info);
    *info_out = info;
    if (info >= 0) {
        colmajor_to_rowmajor_f64(Ac.data(), A_out, n, n);
        for (int i = 0; i < n; ++i)
            ipiv[i] = static_cast<int>(piv[static_cast<std::size_t>(i)]);
    }
}

// ── complex LU, LU solve and symmetric LDL^T ─────────────────────────────────
//
// ``getrf`` / ``getrs`` / ``sytrf`` in the complex precisions.  vDSP has no
// complex transpose, so the layout round trip is a plain loop (the same
// ``rows × cols`` row-major <-> column-major map the real wrappers get from
// ``vDSP_mtrans``); it is O(n^2) beside the O(n^3) factorisation.  One
// template per routine, the complex routine chosen by overload.

namespace {

template <typename T>
void to_col_major(const T* src, T* dst, int rows, int cols) {
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            dst[static_cast<std::size_t>(j) * rows + i] =
                src[static_cast<std::size_t>(i) * cols + j];
}

template <typename T>
void from_col_major(const T* src, T* dst, int rows, int cols) {
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            dst[static_cast<std::size_t>(i) * cols + j] =
                src[static_cast<std::size_t>(j) * rows + i];
}

void getrf(const i32* m, const i32* n, Complex64* a, const i32* lda, i32* ipiv, i32* info) {
    cgetrf_(m, n, a, lda, ipiv, info);
}
void getrf(const i32* m, const i32* n, Complex128* a, const i32* lda, i32* ipiv, i32* info) {
    zgetrf_(m, n, a, lda, ipiv, info);
}

void getrs(const i32* n,
           const i32* nrhs,
           const Complex64* a,
           const i32* lda,
           const i32* ipiv,
           Complex64* b,
           const i32* ldb,
           i32* info) {
    const char trans = 'N';
    cgetrs_(&trans, n, nrhs, a, lda, ipiv, b, ldb, info);
}
void getrs(const i32* n,
           const i32* nrhs,
           const Complex128* a,
           const i32* lda,
           const i32* ipiv,
           Complex128* b,
           const i32* ldb,
           i32* info) {
    const char trans = 'N';
    zgetrs_(&trans, n, nrhs, a, lda, ipiv, b, ldb, info);
}

void sytrf(const i32* n,
           Complex64* a,
           const i32* lda,
           i32* ipiv,
           Complex64* work,
           const i32* lwork,
           i32* info) {
    const char uplo = 'L';
    csytrf_(&uplo, n, a, lda, ipiv, work, lwork, info);
}
void sytrf(const i32* n,
           Complex128* a,
           const i32* lda,
           i32* ipiv,
           Complex128* work,
           const i32* lwork,
           i32* info) {
    const char uplo = 'L';
    zsytrf_(&uplo, n, a, lda, ipiv, work, lwork, info);
}

// The Hermitian siblings, ``A = L D L^H``.
void hetrf(const i32* n,
           Complex64* a,
           const i32* lda,
           i32* ipiv,
           Complex64* work,
           const i32* lwork,
           i32* info) {
    const char uplo = 'L';
    chetrf_(&uplo, n, a, lda, ipiv, work, lwork, info);
}
void hetrf(const i32* n,
           Complex128* a,
           const i32* lda,
           i32* ipiv,
           Complex128* work,
           const i32* lwork,
           i32* info) {
    const char uplo = 'L';
    zhetrf_(&uplo, n, a, lda, ipiv, work, lwork, info);
}

// ``getrf`` of an m-by-n matrix: the packed factor and ``min(m, n)`` pivots.
template <typename T>
void lu_factor_complex(const T* A, int m, int n, T* LU_out, int* ipiv_out, int* info_out) {
    const int k = std::min(m, n);
    std::vector<T> Ac(static_cast<std::size_t>(m) * n);
    to_col_major(A, Ac.data(), m, n);

    std::vector<i32> ipiv_local(static_cast<std::size_t>(k));
    i32 M = m, N = n, lda = ld(m), info = 0;
    getrf(&M, &N, Ac.data(), &lda, ipiv_local.data(), &info);
    if (info < 0) {
        *info_out = info;
        return;
    }

    from_col_major(Ac.data(), LU_out, m, n);
    for (int i = 0; i < k; ++i)
        ipiv_out[i] = static_cast<int>(ipiv_local[static_cast<std::size_t>(i)]);
    *info_out = info;
}

// ``getrs`` ('N') on the packed factor of a square matrix; ``B`` becomes X.
template <typename T>
void lu_solve_complex(const T* LU, const int* ipiv, T* B, int n, int nrhs, int* info_out) {
    std::vector<T> LUc(static_cast<std::size_t>(n) * n);
    std::vector<T> Bc(static_cast<std::size_t>(n) * nrhs);
    to_col_major(LU, LUc.data(), n, n);
    to_col_major(B, Bc.data(), n, nrhs);

    std::vector<i32> piv(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        piv[static_cast<std::size_t>(i)] = static_cast<i32>(ipiv[i]);

    i32 N = n, NRHS = nrhs, lda = ld(n), ldb = ld(n), info = 0;
    getrs(&N, &NRHS, LUc.data(), &lda, piv.data(), Bc.data(), &ldb, &info);
    *info_out = info;
    if (info == 0)
        from_col_major(Bc.data(), B, n, nrhs);
}

// ``sytrf`` ('L'), the symmetric ``A = L D L^T`` of a complex matrix, or with
// ``Hermitian`` ``hetrf``'s ``A = L D L^H``.  As the real wrappers: ``info > 0``
// still completes the factorisation and is written.
template <bool Hermitian, typename T>
void ldl_factor_complex(const T* A, T* A_out, int* ipiv, int n, int* info_out) {
    std::vector<T> Ac(static_cast<std::size_t>(n) * n);
    to_col_major(A, Ac.data(), n, n);

    std::vector<i32> piv(static_cast<std::size_t>(n));
    T wkopt{};
    i32 N = n, lda = ld(n), info = 0, lwork = -1;
    auto factor = [&](T* work, const i32* size) {
        if constexpr (Hermitian)
            hetrf(&N, Ac.data(), &lda, piv.data(), work, size, &info);
        else
            sytrf(&N, Ac.data(), &lda, piv.data(), work, size, &info);
    };
    factor(&wkopt, &lwork);
    lwork = static_cast<i32>(wkopt.real());
    std::vector<T> work(static_cast<std::size_t>(lwork));
    factor(work.data(), &lwork);
    *info_out = info;
    if (info >= 0) {
        from_col_major(Ac.data(), A_out, n, n);
        for (int i = 0; i < n; ++i)
            ipiv[i] = static_cast<int>(piv[static_cast<std::size_t>(i)]);
    }
}

}  // namespace

void lapack_lu_factor_c64(
    const Complex64* A, int m, int n, Complex64* LU_out, int* ipiv_out, int* info_out) {
    lu_factor_complex(A, m, n, LU_out, ipiv_out, info_out);
}

void lapack_lu_factor_c128(
    const Complex128* A, int m, int n, Complex128* LU_out, int* ipiv_out, int* info_out) {
    lu_factor_complex(A, m, n, LU_out, ipiv_out, info_out);
}

void lapack_lu_solve_c64(
    const Complex64* LU, const int* ipiv, Complex64* B, int n, int nrhs, int* info_out) {
    lu_solve_complex(LU, ipiv, B, n, nrhs, info_out);
}

void lapack_lu_solve_c128(
    const Complex128* LU, const int* ipiv, Complex128* B, int n, int nrhs, int* info_out) {
    lu_solve_complex(LU, ipiv, B, n, nrhs, info_out);
}

void lapack_ldl_factor_c64(const Complex64* A, Complex64* A_out, int* ipiv, int n, int* info_out) {
    ldl_factor_complex<false>(A, A_out, ipiv, n, info_out);
}

void lapack_ldl_factor_c128(
    const Complex128* A, Complex128* A_out, int* ipiv, int n, int* info_out) {
    ldl_factor_complex<false>(A, A_out, ipiv, n, info_out);
}

void lapack_hermitian_ldl_factor_c64(
    const Complex64* A, Complex64* A_out, int* ipiv, int n, int* info_out) {
    ldl_factor_complex<true>(A, A_out, ipiv, n, info_out);
}

void lapack_hermitian_ldl_factor_c128(
    const Complex128* A, Complex128* A_out, int* ipiv, int n, int* info_out) {
    ldl_factor_complex<true>(A, A_out, ipiv, n, info_out);
}

}  // namespace lucid::backend::cpu
