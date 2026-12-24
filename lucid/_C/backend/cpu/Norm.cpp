// lucid/_C/backend/cpu/Norm.cpp
//
// Implements the LayerNorm and RMSNorm forward and backward passes declared in
// Norm.h, parallelised across rows via cpu::parallel_for and vectorised with
// Apple Silicon NEON SIMD accumulators, the BatchNorm and GroupNorm forward and
// backward (training and inference), parallelised across channels or groups and
// vectorised through vDSP, and the Lp and Global Response normalisations on the same
// helpers.

#include "Norm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

#include <arm_neon.h>

#include "../GradMask.h"
#include "BatchNormEval.h"
#include "GlobalResponseNorm.h"
#include "NullSafeBytes.h"
#include "Parallel.h"
#include "Vdsp.h"

namespace lucid::backend::cpu {

namespace {

inline constexpr std::size_t kNormElemGrain = 65536;
inline constexpr std::size_t kNormMaxChunks = 8;

inline std::size_t norm_grain(std::size_t outer, std::size_t N) noexcept {
    const std::size_t min_grain =
        std::max<std::size_t>(1, kNormElemGrain / std::max<std::size_t>(N, 1));
    const std::size_t cap_grain = std::max<std::size_t>(1, outer / kNormMaxChunks);
    return std::max(min_grain, cap_grain);
}

template <typename T>
struct NormSimd;

template <>
struct NormSimd<float> {
    using Vec = float32x4_t;
    static constexpr std::size_t kWidth = 4;
    static Vec zero() noexcept { return vdupq_n_f32(0.0f); }
    static Vec dup(float v) noexcept { return vdupq_n_f32(v); }
    static Vec load(const float* p) noexcept { return vld1q_f32(p); }
    static void store(float* p, Vec v) noexcept { vst1q_f32(p, v); }
    static Vec add(Vec a, Vec b) noexcept { return vaddq_f32(a, b); }
    static Vec sub(Vec a, Vec b) noexcept { return vsubq_f32(a, b); }
    static Vec mul(Vec a, Vec b) noexcept { return vmulq_f32(a, b); }
    static Vec fma(Vec acc, Vec a, Vec b) noexcept { return vfmaq_f32(acc, a, b); }
    static float hsum(Vec v) noexcept { return vaddvq_f32(v); }
};

template <>
struct NormSimd<double> {
    using Vec = float64x2_t;
    static constexpr std::size_t kWidth = 2;
    static Vec zero() noexcept { return vdupq_n_f64(0.0); }
    static Vec dup(double v) noexcept { return vdupq_n_f64(v); }
    static Vec load(const double* p) noexcept { return vld1q_f64(p); }
    static void store(double* p, Vec v) noexcept { vst1q_f64(p, v); }
    static Vec add(Vec a, Vec b) noexcept { return vaddq_f64(a, b); }
    static Vec sub(Vec a, Vec b) noexcept { return vsubq_f64(a, b); }
    static Vec mul(Vec a, Vec b) noexcept { return vmulq_f64(a, b); }
    static Vec fma(Vec acc, Vec a, Vec b) noexcept { return vfmaq_f64(acc, a, b); }
    static double hsum(Vec v) noexcept { return vaddvq_f64(v); }
};

template <typename T>
inline T row_sum(const T* __restrict xb, std::size_t N) noexcept {
    using S = NormSimd<T>;
    constexpr std::size_t W = S::kWidth;
    auto acc0 = S::zero();
    auto acc1 = S::zero();
    std::size_t i = 0;
    for (; i + 2 * W <= N; i += 2 * W) {
        acc0 = S::add(acc0, S::load(xb + i));
        acc1 = S::add(acc1, S::load(xb + i + W));
    }
    T sum = S::hsum(S::add(acc0, acc1));
    for (; i < N; ++i)
        sum += xb[i];
    return sum;
}

template <typename T>
inline T row_sqdiff(const T* __restrict xb, T mean, std::size_t N) noexcept {
    using S = NormSimd<T>;
    constexpr std::size_t W = S::kWidth;
    const auto vm = S::dup(mean);
    auto acc0 = S::zero();
    auto acc1 = S::zero();
    std::size_t i = 0;
    for (; i + 2 * W <= N; i += 2 * W) {
        const auto d0 = S::sub(S::load(xb + i), vm);
        const auto d1 = S::sub(S::load(xb + i + W), vm);
        acc0 = S::fma(acc0, d0, d0);
        acc1 = S::fma(acc1, d1, d1);
    }
    T var_sum = S::hsum(S::add(acc0, acc1));
    for (; i < N; ++i) {
        const T d = xb[i] - mean;
        var_sum += d * d;
    }
    return var_sum;
}

template <typename T>
void layer_norm_forward(const T* x,
                        const T* gamma,
                        const T* beta,
                        T* y,
                        T* saved_mean,
                        T* saved_rstd,
                        std::size_t outer,
                        std::size_t N,
                        double eps) {
    if (outer == 0 || N == 0)
        return;
    const T inv_N = T{1} / static_cast<T>(N);
    const T eps_t = static_cast<T>(eps);
    parallel_for(outer, norm_grain(outer, N), [&](std::size_t lo, std::size_t hi) {
        const T* __restrict gm = gamma;
        const T* __restrict bt = beta;
        for (std::size_t o = lo; o < hi; ++o) {
            const T* __restrict xb = x + o * N;
            T* __restrict yb = y + o * N;
            const T mean = row_sum(xb, N) * inv_N;
            const T var = row_sqdiff(xb, mean, N) * inv_N;
            const T rstd = T{1} / std::sqrt(var + eps_t);
            for (std::size_t i = 0; i < N; ++i)
                yb[i] = gm[i] * ((xb[i] - mean) * rstd) + bt[i];
            saved_mean[o] = mean;
            saved_rstd[o] = rstd;
        }
    });
}

// A row that owes only the bias gradient reads no x, no gamma and no dx.
template <typename T>
inline void
layer_norm_bwd_row_bias_only(const T* __restrict gb, T* __restrict db, std::size_t N) noexcept {
    using S = NormSimd<T>;
    constexpr std::size_t W = S::kWidth;
    std::size_t i = 0;
    for (; i + W <= N; i += W)
        S::store(db + i, S::add(S::load(db + i), S::load(gb + i)));
    for (; i < N; ++i)
        db[i] += gb[i];
}

template <typename T, bool NeedDx, bool NeedDg, bool NeedDb>
inline void layer_norm_bwd_row(const T* __restrict xb,
                               const T* __restrict gb,
                               const T* __restrict gm,
                               T* __restrict dxb,
                               T* __restrict dg,
                               T* __restrict db,
                               T m,
                               T r,
                               T inv_N,
                               std::size_t N) noexcept {
    using S = NormSimd<T>;
    constexpr std::size_t W = S::kWidth;
    const auto vm = S::dup(m);
    const auto vr = S::dup(r);
    auto v_sdxn = S::zero();
    auto v_sdxn_xn = S::zero();
    std::size_t i = 0;
    for (; i + W <= N; i += W) {
        const auto vx = S::load(xb + i);
        const auto vg = S::load(gb + i);
        const auto vxn = S::mul(S::sub(vx, vm), vr);
        if constexpr (NeedDx) {
            const auto vgm = S::load(gm + i);
            const auto vdxn = S::mul(vgm, vg);
            v_sdxn = S::add(v_sdxn, vdxn);
            v_sdxn_xn = S::fma(v_sdxn_xn, vdxn, vxn);
        }
        if constexpr (NeedDg)
            S::store(dg + i, S::fma(S::load(dg + i), vg, vxn));
        if constexpr (NeedDb)
            S::store(db + i, S::add(S::load(db + i), vg));
    }
    // Both accumulators are still zero when dx is not wanted.
    T sum_dxn = S::hsum(v_sdxn);
    T sum_dxn_xn = S::hsum(v_sdxn_xn);
    for (; i < N; ++i) {
        const T xn_i = (xb[i] - m) * r;
        const T g_i = gb[i];
        if constexpr (NeedDx) {
            const T dxn_i = gm[i] * g_i;
            sum_dxn += dxn_i;
            sum_dxn_xn += dxn_i * xn_i;
        }
        if constexpr (NeedDg)
            dg[i] += g_i * xn_i;
        if constexpr (NeedDb)
            db[i] += g_i;
    }
    if constexpr (NeedDx) {
        const T c1 = sum_dxn * inv_N;
        const T c2 = sum_dxn_xn * inv_N;
        for (std::size_t k = 0; k < N; ++k) {
            const T xn_k = (xb[k] - m) * r;
            const T dxn_k = gm[k] * gb[k];
            dxb[k] = r * (dxn_k - c1 - xn_k * c2);
        }
    }
}

template <typename T, typename RowFn>
void reduce_norm_bwd_rows(
    T* param_grads, std::size_t param_stride, std::size_t outer, std::size_t N, RowFn&& row_fn) {
    detail::zero_bytes(param_grads, param_stride * sizeof(T));
    if (outer == 0 || N == 0)
        return;
    const std::size_t grain = norm_grain(outer, N);
    const std::size_t chunks = parallel_chunk_count(outer, grain);
    if (chunks <= 1) {
        for (std::size_t o = 0; o < outer; ++o)
            row_fn(o, param_grads);
        return;
    }
    std::vector<T> partials(chunks * param_stride, T{});
    parallel_for(outer, grain, [&](std::size_t c, std::size_t lo, std::size_t hi) {
        T* __restrict chunk_grads = partials.data() + c * param_stride;
        for (std::size_t o = lo; o < hi; ++o)
            row_fn(o, chunk_grads);
    });
    for (std::size_t c = 0; c < chunks; ++c) {
        const T* __restrict src = partials.data() + c * param_stride;
        for (std::size_t i = 0; i < param_stride; ++i)
            param_grads[i] += src[i];
    }
}

template <typename T>
void layer_norm_backward(const T* x,
                         const T* gamma,
                         const T* saved_mean,
                         const T* saved_rstd,
                         const T* g,
                         T* dx,
                         T* dgamma,
                         T* dbeta,
                         std::size_t outer,
                         std::size_t N) {
    if (N == 0 || none_set(dx, dgamma, dbeta))
        return;
    const T inv_N = T{1} / static_cast<T>(N);
    if (dx && none_set(dgamma, dbeta)) {
        if (outer == 0)
            return;
        parallel_for(outer, norm_grain(outer, N), [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = lo; o < hi; ++o) {
                layer_norm_bwd_row<T, true, false, false>(x + o * N, g + o * N, gamma, dx + o * N,
                                                          nullptr, nullptr, saved_mean[o],
                                                          saved_rstd[o], inv_N, N);
            }
        });
        return;
    }
    if (dgamma && !dbeta) {
        if (dx) {
            reduce_norm_bwd_rows(dgamma, N, outer, N, [&](std::size_t o, T* buf) {
                layer_norm_bwd_row<T, true, true, false>(x + o * N, g + o * N, gamma, dx + o * N,
                                                         buf, nullptr, saved_mean[o], saved_rstd[o],
                                                         inv_N, N);
            });
        } else {
            reduce_norm_bwd_rows(dgamma, N, outer, N, [&](std::size_t o, T* buf) {
                layer_norm_bwd_row<T, false, true, false>(x + o * N, g + o * N, nullptr, nullptr,
                                                          buf, nullptr, saved_mean[o],
                                                          saved_rstd[o], inv_N, N);
            });
        }
        return;
    }
    if (!dgamma && dbeta) {
        if (dx) {
            reduce_norm_bwd_rows(dbeta, N, outer, N, [&](std::size_t o, T* buf) {
                layer_norm_bwd_row<T, true, false, true>(x + o * N, g + o * N, gamma, dx + o * N,
                                                         nullptr, buf, saved_mean[o], saved_rstd[o],
                                                         inv_N, N);
            });
        } else {
            reduce_norm_bwd_rows(dbeta, N, outer, N, [&](std::size_t o, T* buf) {
                layer_norm_bwd_row_bias_only(g + o * N, buf, N);
            });
        }
        return;
    }
    std::vector<T> combined(2 * N, T{});
    if (dx) {
        reduce_norm_bwd_rows(combined.data(), 2 * N, outer, N, [&](std::size_t o, T* buf) {
            layer_norm_bwd_row<T, true, true, true>(x + o * N, g + o * N, gamma, dx + o * N, buf,
                                                    buf + N, saved_mean[o], saved_rstd[o], inv_N,
                                                    N);
        });
    } else {
        reduce_norm_bwd_rows(combined.data(), 2 * N, outer, N, [&](std::size_t o, T* buf) {
            layer_norm_bwd_row<T, false, true, true>(x + o * N, g + o * N, nullptr, nullptr, buf,
                                                     buf + N, saved_mean[o], saved_rstd[o], inv_N,
                                                     N);
        });
    }
    detail::copy_bytes_if_nonempty(dgamma, combined.data(), N * sizeof(T));
    detail::copy_bytes_if_nonempty(dbeta, combined.data() + N, N * sizeof(T));
}

template <typename T>
void rms_norm_forward(
    const T* x, const T* gamma, T* y, T* saved_rstd, std::size_t outer, std::size_t N, double eps) {
    if (outer == 0 || N == 0)
        return;
    const T inv_N = T{1} / static_cast<T>(N);
    const T eps_t = static_cast<T>(eps);
    parallel_for(outer, norm_grain(outer, N), [&](std::size_t lo, std::size_t hi) {
        const T* __restrict gm = gamma;
        for (std::size_t o = lo; o < hi; ++o) {
            const T* __restrict xb = x + o * N;
            T* __restrict yb = y + o * N;
            const T meansq = row_sqdiff(xb, T{0}, N) * inv_N;
            const T rstd = T{1} / std::sqrt(meansq + eps_t);
            for (std::size_t i = 0; i < N; ++i)
                yb[i] = gm[i] * xb[i] * rstd;
            saved_rstd[o] = rstd;
        }
    });
}

template <typename T, bool NeedDx, bool NeedDg>
inline void rms_norm_bwd_row(const T* __restrict xb,
                             const T* __restrict gb,
                             const T* __restrict gm,
                             T* __restrict dxb,
                             T* __restrict dg,
                             T r,
                             T inv_N,
                             std::size_t N) noexcept {
    using S = NormSimd<T>;
    constexpr std::size_t W = S::kWidth;
    const auto vr = S::dup(r);
    auto vcross = S::zero();
    std::size_t i = 0;
    for (; i + W <= N; i += W) {
        const auto vx = S::load(xb + i);
        const auto vg = S::load(gb + i);
        if constexpr (NeedDx) {
            const auto vgm = S::load(gm + i);
            vcross = S::fma(vcross, S::mul(vgm, vg), vx);
        }
        if constexpr (NeedDg)
            S::store(dg + i, S::fma(S::load(dg + i), S::mul(vg, vx), vr));
    }
    T cross = NeedDx ? S::hsum(vcross) : T{0};
    for (; i < N; ++i) {
        const T g_i = gb[i];
        const T x_i = xb[i];
        if constexpr (NeedDx)
            cross += (gm[i] * g_i) * x_i;
        if constexpr (NeedDg)
            dg[i] += g_i * x_i * r;
    }
    if constexpr (NeedDx) {
        const T scaled = inv_N * r * r * cross;
        for (std::size_t k = 0; k < N; ++k)
            dxb[k] = r * (gm[k] * gb[k] - xb[k] * scaled);
    }
}

template <typename T>
void rms_norm_backward(const T* x,
                       const T* gamma,
                       const T* saved_rstd,
                       const T* g,
                       T* dx,
                       T* dgamma,
                       std::size_t outer,
                       std::size_t N) {
    if (N == 0 || (!dx && !dgamma))
        return;
    const T inv_N = T{1} / static_cast<T>(N);
    if (dx && !dgamma) {
        if (outer == 0)
            return;
        parallel_for(outer, norm_grain(outer, N), [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = lo; o < hi; ++o) {
                rms_norm_bwd_row<T, true, false>(x + o * N, g + o * N, gamma, dx + o * N, nullptr,
                                                 saved_rstd[o], inv_N, N);
            }
        });
        return;
    }
    if (!dx && dgamma) {
        reduce_norm_bwd_rows(dgamma, N, outer, N, [&](std::size_t o, T* buf) {
            rms_norm_bwd_row<T, false, true>(x + o * N, g + o * N, nullptr, nullptr, buf,
                                             saved_rstd[o], inv_N, N);
        });
        return;
    }
    reduce_norm_bwd_rows(dgamma, N, outer, N, [&](std::size_t o, T* buf) {
        rms_norm_bwd_row<T, true, true>(x + o * N, g + o * N, gamma, dx + o * N, buf, saved_rstd[o],
                                        inv_N, N);
    });
}

// ── BatchNorm / GroupNorm ────────────────────────────────────────────────
//
// Both reduce, per channel and per (sample, group) respectively, the same two
// sums over rows of ``spatial`` contiguous values (a "plane" of one sample's
// one channel).  With ``u = x - mean``, ``r = rstd`` and a plane's
//
//   sg  = sum(g)          sgx = sum(g * u)
//
// the gradients are ``dbeta = sg`` and ``dgamma = r * sgx`` summed over the
// planes of a channel, and ``dx = a * g + b * u + c`` with constants that are
// the same for every element of the plane: ``a = gamma * r`` and ``b``, ``c``
// from the sums of the whole normalisation set (BatchNorm: a channel over the
// batch; GroupNorm: a sample's group).  So a set is two reductions and one
// elementwise pass.  The forward is the same shape: ``sum(x)``, then
// ``sum((x - mean)^2)``, then ``y = (x - mean) * scale + shift``.
//
// The reductions run through vDSP a block at a time, each block's float partial
// sum is added to a double, and ``x - mean`` is formed before it is multiplied
// by anything: the forward learned the hard way that ``sum(g * x) - mean *
// sum(g)`` loses the answer once the mean outgrows the spread.  Planes too short
// for vDSP's per-call cost to be repaid use plain loops that accumulate in
// double.
//
// Work is split across normalisation sets that own disjoint outputs, and a set's
// order of accumulation is fixed, so the result is bit-for-bit the same at any
// core count.  BatchNorm's sets are its channels, which are too few to keep the
// cores busy when a layer has three of them, and a ``[N, C]`` input has planes of
// one value: ``CellGrid`` below cuts both cases down to cells of work.

// Elements one vDSP call sees.  A block's scratch row stays in L1, and the float
// partial sum a block adds to the double total has 2048 terms at most.
inline constexpr std::size_t kPlaneBlock = 2048;
// Planes shorter than this skip vDSP: a call costs ~15 ns, a short plane's own
// work less.
inline constexpr std::size_t kPlaneVdspMin = 64;
// Smallest amount of work (elements) worth a chunk of its own.
inline constexpr std::size_t kPlaneElemGrain = 16384;
// Elements of one channel's (or tile's) data a cell sums before its partial result
// is kept: the unit the batch is cut into.
inline constexpr std::size_t kCellElems = 65536;
// Channels one sweep of a ``[N, C]`` input carries at once (see ``column_*``).
inline constexpr std::size_t kColumnTile = 64;

template <typename T>
struct PlaneVdsp;

template <>
struct PlaneVdsp<float> {
    static float sum(const float* a, std::size_t n) { return vsum_f32(a, n); }
    static float dot(const float* a, const float* b, std::size_t n) { return vdotpr_f32(a, b, n); }
    static void shift(const float* in, float s, float* out, std::size_t n) {
        vsadd_f32(in, s, out, n);
    }
    static void scale(const float* in, float s, float* out, std::size_t n) {
        vsmul_f32(in, s, out, n);
    }
    static void axpy(const float* a, float s, const float* b, float* out, std::size_t n) {
        vsma_f32(a, s, b, out, n);
    }
};

template <>
struct PlaneVdsp<double> {
    static double sum(const double* a, std::size_t n) { return vsum_f64(a, n); }
    static double dot(const double* a, const double* b, std::size_t n) {
        return vdotpr_f64(a, b, n);
    }
    static void shift(const double* in, double s, double* out, std::size_t n) {
        vsadd_f64(in, s, out, n);
    }
    static void scale(const double* in, double s, double* out, std::size_t n) {
        vsmul_f64(in, s, out, n);
    }
    static void axpy(const double* a, double s, const double* b, double* out, std::size_t n) {
        vsma_f64(a, s, b, out, n);
    }
};

// A plane's two reductions: ``g`` is sum(g), ``gx`` is sum(g * (x - mean)).  The
// forward's one-sum passes keep theirs in ``g``.
struct PlaneSums {
    double g = 0.0;
    double gx = 0.0;
};

// Which reductions a plane owes.  ``x`` is read only when ``gx`` is wanted.
struct PlaneWant {
    bool g;
    bool gx;
};

// Adds the plane's sums to ``sums``.  ``scratch`` holds ``kPlaneBlock`` values.
template <typename T>
void plane_sums(const T* __restrict x,
                const T* __restrict g,
                T mean,
                std::size_t n,
                PlaneWant want,
                PlaneSums& sums,
                T* __restrict scratch) {
    if (n >= kPlaneVdspMin) {
        using V = PlaneVdsp<T>;
        for (std::size_t off = 0; off < n; off += kPlaneBlock) {
            const std::size_t len = std::min(kPlaneBlock, n - off);
            if (want.g)
                sums.g += static_cast<double>(V::sum(g + off, len));
            if (want.gx) {
                V::shift(x + off, -mean, scratch, len);
                sums.gx += static_cast<double>(V::dot(g + off, scratch, len));
            }
        }
        return;
    }
    // Four partial sums break the add chain's latency; they are folded in a fixed order.
    constexpr std::size_t kLanes = 4;
    if (want.g) {
        double acc[kLanes] = {};
        std::size_t i = 0;
        for (; i + kLanes <= n; i += kLanes)
            for (std::size_t j = 0; j < kLanes; ++j)
                acc[j] += static_cast<double>(g[i + j]);
        for (; i < n; ++i)
            acc[0] += static_cast<double>(g[i]);
        sums.g += (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    if (want.gx) {
        double acc[kLanes] = {};
        std::size_t i = 0;
        for (; i + kLanes <= n; i += kLanes)
            for (std::size_t j = 0; j < kLanes; ++j)
                acc[j] += static_cast<double>(g[i + j]) * static_cast<double>(x[i + j] - mean);
        for (; i < n; ++i)
            acc[0] += static_cast<double>(g[i]) * static_cast<double>(x[i] - mean);
        sums.gx += (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
}

// ``sum(d)`` and ``sum(d^2)`` of ``d = v - center`` over a plane, added to ``out.g`` and
// ``out.gx``.  ``d`` is formed before it is squared.  With ``center`` the mean rounded to
// ``T`` the second sum is the variance and the first is what is left of the mean
// (``center`` is a float and the mean is not), which is how a mean far from zero keeps
// both of them: the float block sums run over values the size of the spread, not of the
// mean.  ``scratch`` holds ``kPlaneBlock`` values.
template <typename T>
void plane_moments(
    const T* __restrict v, T center, std::size_t n, PlaneSums& out, T* __restrict scratch) {
    if (n >= kPlaneVdspMin) {
        using V = PlaneVdsp<T>;
        for (std::size_t off = 0; off < n; off += kPlaneBlock) {
            const std::size_t len = std::min(kPlaneBlock, n - off);
            V::shift(v + off, -center, scratch, len);
            out.g += static_cast<double>(V::sum(scratch, len));
            out.gx += static_cast<double>(V::dot(scratch, scratch, len));
        }
        return;
    }
    constexpr std::size_t kLanes = 4;
    double sum[kLanes] = {};
    double sq[kLanes] = {};
    std::size_t i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (std::size_t j = 0; j < kLanes; ++j) {
            const double d = static_cast<double>(v[i + j] - center);
            sum[j] += d;
            sq[j] += d * d;
        }
    for (; i < n; ++i) {
        const double d = static_cast<double>(v[i] - center);
        sum[0] += d;
        sq[0] += d * d;
    }
    out.g += (sum[0] + sum[1]) + (sum[2] + sum[3]);
    out.gx += (sq[0] + sq[1]) + (sq[2] + sq[3]);
}

// ``dx = a * g + (b * (x - mean) + c)`` over one plane.
template <typename T>
void plane_dx(const T* __restrict x,
              const T* __restrict g,
              T* __restrict dx,
              T mean,
              T a,
              T b,
              T c,
              std::size_t n,
              T* __restrict scratch) {
    if (n >= kPlaneVdspMin) {
        using V = PlaneVdsp<T>;
        for (std::size_t off = 0; off < n; off += kPlaneBlock) {
            const std::size_t len = std::min(kPlaneBlock, n - off);
            V::shift(x + off, -mean, scratch, len);
            V::scale(scratch, b, scratch, len);
            V::shift(scratch, c, scratch, len);
            V::axpy(g + off, a, scratch, dx + off, len);
        }
        return;
    }
    for (std::size_t i = 0; i < n; ++i)
        dx[i] = a * g[i] + (b * (x[i] - mean) + c);
}

// ``y = (x - mean) * scale + shift`` over one plane.  One pass: it reads ``x`` and writes
// ``y``, which is all the arithmetic it needs, so the compiler's vector loop is as fast as
// any chain of vDSP calls over it.
template <typename T>
void plane_affine(const T* __restrict x, T* __restrict y, T mean, T scale, T shift, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        y[i] = (x[i] - mean) * scale + shift;
}

// ``out = scale * g`` over one plane.
template <typename T>
void plane_scale(const T* __restrict g, T* __restrict out, T scale, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = scale * g[i];
}

// ── spatial == 1 ─────────────────────────────────────────────────────────
//
// A ``[N, C]`` input has a plane of one value per (sample, channel): too short for
// vDSP, and a channel is a column with stride ``C``, so walking it channel by channel
// is a scalar loop that touches one value per cache line.  These sweep ``rows`` rows of
// a tile of ``m`` adjacent channels instead — every load is contiguous, a channel's sum
// is a double accumulator that stays in registers, and the compiler vectorises the
// loop over the tile.  Every per-channel operand is the tile's slice (``mean + c0``).
// A channel's accumulation order is its rows in order, whatever tile it falls in.

template <typename T>
void column_sums(const T* x,
                 const T* g,
                 std::size_t stride,
                 std::size_t rows,
                 std::size_t m,
                 const T* mean,
                 PlaneWant want,
                 double* __restrict acc_g,
                 double* __restrict acc_gx) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* __restrict grow = g + r * stride;
        if (want.g)
            for (std::size_t j = 0; j < m; ++j)
                acc_g[j] += static_cast<double>(grow[j]);
        if (want.gx) {
            const T* __restrict xrow = x + r * stride;
            for (std::size_t j = 0; j < m; ++j)
                acc_gx[j] +=
                    static_cast<double>(grow[j]) * (static_cast<double>(xrow[j]) - mean[j]);
        }
    }
}

template <typename T>
void column_moments(const T* x,
                    std::size_t stride,
                    std::size_t rows,
                    std::size_t m,
                    const T* mean,
                    double* __restrict acc_d,
                    double* __restrict acc_dd) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* __restrict xrow = x + r * stride;
        for (std::size_t j = 0; j < m; ++j) {
            const double d = static_cast<double>(xrow[j]) - static_cast<double>(mean[j]);
            acc_d[j] += d;
            acc_dd[j] += d * d;
        }
    }
}

template <typename T>
void column_dx(const T* x,
               const T* g,
               T* dx,
               std::size_t stride,
               std::size_t rows,
               std::size_t m,
               const T* mean,
               const T* a,
               const T* b,
               const T* c) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* __restrict xrow = x + r * stride;
        const T* __restrict grow = g + r * stride;
        T* __restrict drow = dx + r * stride;
        for (std::size_t j = 0; j < m; ++j)
            drow[j] = a[j] * grow[j] + (b[j] * (xrow[j] - mean[j]) + c[j]);
    }
}

template <typename T>
void column_affine(const T* x,
                   T* y,
                   std::size_t stride,
                   std::size_t rows,
                   std::size_t m,
                   const T* mean,
                   const T* gamma,
                   const T* rstd,
                   const T* beta) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* __restrict xrow = x + r * stride;
        T* __restrict yrow = y + r * stride;
        for (std::size_t j = 0; j < m; ++j)
            yrow[j] = (xrow[j] - mean[j]) * (gamma[j] * rstd[j]) + beta[j];
    }
}

template <typename T>
void column_scale(const T* g,
                  T* out,
                  std::size_t stride,
                  std::size_t rows,
                  std::size_t m,
                  const T* gamma,
                  const T* rstd) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* __restrict grow = g + r * stride;
        T* __restrict orow = out + r * stride;
        for (std::size_t j = 0; j < m; ++j)
            orow[j] = (gamma[j] * rstd[j]) * grow[j];
    }
}

// ── cells ────────────────────────────────────────────────────────────────
//
// BatchNorm's sets are its channels, each over ``batch * spatial`` values.  A cell is one
// *group* of channels (one channel, or a tile of ``kColumnTile`` when ``spatial == 1``)
// over one *block* of the batch, and the cells of a group are the pieces its reductions
// are summed from: each cell's partial sum accumulates its samples in order, and the
// group's total adds its cells' partials in block order.  The cut — ``block_batches`` —
// depends on the shape alone, so a channel's result is the same bit for bit whatever the
// core count, however many channels it shares the layer with, and whichever of the two
// schedules below ran.
//
// A layer with channels to spare (``fused``) hands each core whole groups: a group's
// passes run one after another over data that stays in the cache.  One with too few
// (three channels over a 224x224 batch) runs the cells of each pass in parallel, with a
// barrier between passes.

struct CellGrid {
    NormExtent shape;
    std::size_t width;  // channels per group
    std::size_t groups;
    std::size_t block_batches;  // samples per block
    std::size_t blocks;         // blocks per group
    bool fused;

    explicit CellGrid(const NormExtent& e)
        : shape(e),
          width(e.spatial == 1 ? std::min(e.channels, kColumnTile) : 1),
          groups((e.channels + width - 1) / width),
          block_batches(std::min(
              e.batch,
              std::max<std::size_t>(1, kCellElems / (e.spatial == 1 ? kColumnTile : e.spatial)))),
          blocks((e.batch + block_batches - 1) / block_batches),
          fused(blocks == 1 || groups >= 4 * parallel_workers()) {}

    std::size_t first(std::size_t group) const noexcept { return group * width; }
    std::size_t count(std::size_t group) const noexcept {
        return std::min(width, shape.channels - group * width);
    }

    // Where a cell sits: channels ``[c0, c0 + width)`` of samples ``[b0, b0 + rows)``.
    // ``at`` is the offset of its first value when the layer is ``[N, C]`` (``spatial == 1``).
    struct Cell {
        std::size_t c0, width, b0, rows, at;
    };
    Cell cell(std::size_t group, std::size_t block) const noexcept {
        const std::size_t b0 = block * block_batches;
        const std::size_t b1 = std::min(shape.batch, b0 + block_batches);
        return {first(group), count(group), b0, b1 - b0, b0 * shape.channels + first(group)};
    }

    // Runs ``passes`` in order and then ``apply(group, block)`` on every cell.  A pass is a
    // ``Pass``: ``cell(group, block)`` leaves that cell's partial result where ``finish``
    // reads it, and ``finish(group)`` folds the group's partials (in block order) into what
    // the next pass and ``apply`` need.  ``apply`` may be ``nullptr``.
    template <class Apply, class... Passes>
    void run(const Apply& apply, const Passes&... passes) const {
        if (fused) {
            const std::size_t per_group = shape.batch * shape.spatial * width;
            parallel_for(groups, std::max<std::size_t>(1, kPlaneElemGrain / per_group),
                         [&](std::size_t lo, std::size_t hi) {
                             for (std::size_t g = lo; g < hi; ++g) {
                                 (run_group(g, passes), ...);
                                 if constexpr (!std::is_null_pointer_v<Apply>)
                                     for (std::size_t k = 0; k < blocks; ++k)
                                         apply(g, k);
                             }
                         });
            return;
        }
        (run_cells(passes), ...);
        if constexpr (!std::is_null_pointer_v<Apply>)
            for_each_cell(apply);
    }

private:
    template <class P>
    void run_group(std::size_t g, const P& pass) const {
        for (std::size_t k = 0; k < blocks; ++k)
            pass.cell(g, k);
        pass.finish(g);
    }

    template <class P>
    void run_cells(const P& pass) const {
        for_each_cell(pass.cell);
        for (std::size_t g = 0; g < groups; ++g)
            pass.finish(g);
    }

    template <class Fn>
    void for_each_cell(const Fn& fn) const {
        parallel_for(groups * blocks, 1, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i)
                fn(i / blocks, i % blocks);
        });
    }
};

template <class Cell, class Finish>
struct Pass {
    Cell cell;
    Finish finish;
};
template <class Cell, class Finish>
Pass(Cell, Finish) -> Pass<Cell, Finish>;

// A cell's ``sum(g)`` and ``sum(g * (x - mean))`` for each channel of its group, left in
// ``sums[channel * blocks + block]``.  ``x`` and ``mean`` are read only when ``want.gx``.
// The forward's ``sum(x)`` is this with ``g = x`` and ``want = {true, false}``.
template <typename T>
void channel_sums_cell(const CellGrid& grid,
                       const T* x,
                       const T* g,
                       const T* mean,
                       PlaneWant want,
                       PlaneSums* sums,
                       std::size_t group,
                       std::size_t block) {
    const NormExtent& e = grid.shape;
    const CellGrid::Cell cell = grid.cell(group, block);
    if (e.spatial == 1) {
        double acc_g[kColumnTile] = {};
        double acc_gx[kColumnTile] = {};
        column_sums(offset_or_null(x, cell.at), g + cell.at, e.channels, cell.rows, cell.width,
                    offset_or_null(mean, cell.c0), want, acc_g, acc_gx);
        for (std::size_t j = 0; j < cell.width; ++j)
            sums[(cell.c0 + j) * grid.blocks + block] = {acc_g[j], acc_gx[j]};
        return;
    }
    T scratch[kPlaneBlock];
    const T center = at_or_zero(mean, cell.c0);
    PlaneSums partial;
    for (std::size_t b = cell.b0; b < cell.b0 + cell.rows; ++b) {
        const std::size_t at = e.plane(b, cell.c0);
        plane_sums(offset_or_null(x, at), g + at, center, e.spatial, want, partial, scratch);
    }
    sums[cell.c0 * grid.blocks + block] = partial;
}

// A cell's ``sum(x - mean)`` and ``sum((x - mean)^2)`` for each channel of its group,
// left in ``sums[channel * blocks + block]`` as ``g`` and ``gx``.
template <typename T>
void channel_moments_cell(const CellGrid& grid,
                          const T* x,
                          const T* mean,
                          PlaneSums* sums,
                          std::size_t group,
                          std::size_t block) {
    const NormExtent& e = grid.shape;
    const CellGrid::Cell cell = grid.cell(group, block);
    if (e.spatial == 1) {
        double acc_d[kColumnTile] = {};
        double acc_dd[kColumnTile] = {};
        column_moments(x + cell.at, e.channels, cell.rows, cell.width, mean + cell.c0, acc_d,
                       acc_dd);
        for (std::size_t j = 0; j < cell.width; ++j)
            sums[(cell.c0 + j) * grid.blocks + block] = {acc_d[j], acc_dd[j]};
        return;
    }
    T scratch[kPlaneBlock];
    PlaneSums partial;
    for (std::size_t b = cell.b0; b < cell.b0 + cell.rows; ++b)
        plane_moments(x + e.plane(b, cell.c0), mean[cell.c0], e.spatial, partial, scratch);
    sums[cell.c0 * grid.blocks + block] = partial;
}

// The sums of channel ``c``'s cells added in block order.
inline PlaneSums fold_sums(const std::vector<PlaneSums>& sums, std::size_t c, std::size_t blocks) {
    PlaneSums total;
    for (std::size_t k = 0; k < blocks; ++k) {
        total.g += sums[c * blocks + k].g;
        total.gx += sums[c * blocks + k].gx;
    }
    return total;
}

// ``y = (x - mean) * (gamma * rstd) + beta`` over a cell.
template <typename T>
void affine_cell(const CellGrid& grid,
                 const T* x,
                 T* y,
                 const T* mean,
                 const T* gamma,
                 const T* rstd,
                 const T* beta,
                 std::size_t group,
                 std::size_t block) {
    const NormExtent& e = grid.shape;
    const CellGrid::Cell cell = grid.cell(group, block);
    if (e.spatial == 1) {
        column_affine(x + cell.at, y + cell.at, e.channels, cell.rows, cell.width, mean + cell.c0,
                      gamma + cell.c0, rstd + cell.c0, beta + cell.c0);
        return;
    }
    const T scale = gamma[cell.c0] * rstd[cell.c0];
    for (std::size_t b = cell.b0; b < cell.b0 + cell.rows; ++b) {
        const std::size_t at = e.plane(b, cell.c0);
        plane_affine(x + at, y + at, mean[cell.c0], scale, beta[cell.c0], e.spatial);
    }
}

// ``out = (gamma * rstd) * g`` over a cell.
template <typename T>
void scale_cell(const CellGrid& grid,
                const T* g,
                T* out,
                const T* gamma,
                const T* rstd,
                std::size_t group,
                std::size_t block) {
    const NormExtent& e = grid.shape;
    const CellGrid::Cell cell = grid.cell(group, block);
    if (e.spatial == 1) {
        column_scale(g + cell.at, out + cell.at, e.channels, cell.rows, cell.width, gamma + cell.c0,
                     rstd + cell.c0);
        return;
    }
    const T scale = gamma[cell.c0] * rstd[cell.c0];
    for (std::size_t b = cell.b0; b < cell.b0 + cell.rows; ++b) {
        const std::size_t at = e.plane(b, cell.c0);
        plane_scale(g + at, out + at, scale, e.spatial);
    }
}

// The constants of ``dx = a * g + b * (x - mean) + c`` for one channel of BatchNorm, from the
// channel's ``gamma``, ``rstd`` and total sums over ``1 / inv_m`` values.
template <typename T>
struct DxCoefficients {
    T a, b, c;

    DxCoefficients(double gamma, double r, const PlaneSums& total, double inv_m) {
        const double scale = gamma * r;
        a = static_cast<T>(scale);
        b = static_cast<T>(-scale * r * r * total.gx * inv_m);
        c = static_cast<T>(-scale * total.g * inv_m);
    }
};

// BatchNorm's ``dx`` over a cell, from the channels' totals (``sums[channel * blocks]``).
template <typename T>
void dx_cell(const CellGrid& grid,
             const NormBackwardOperands<T>& op,
             const PlaneSums* sums,
             std::size_t group,
             std::size_t block) {
    const NormExtent& e = grid.shape;
    const CellGrid::Cell cell = grid.cell(group, block);
    const double inv_m = 1.0 / static_cast<double>(e.batch * e.spatial);
    const auto coefficients = [&](std::size_t c) {
        return DxCoefficients<T>(static_cast<double>(at_or_zero(op.gamma, c)),
                                 static_cast<double>(at_or_zero(op.rstd, c)), sums[c * grid.blocks],
                                 inv_m);
    };
    if (e.spatial == 1) {
        T a[kColumnTile], b[kColumnTile], c[kColumnTile];
        for (std::size_t j = 0; j < cell.width; ++j) {
            const DxCoefficients<T> k = coefficients(cell.c0 + j);
            a[j] = k.a;
            b[j] = k.b;
            c[j] = k.c;
        }
        column_dx(op.x + cell.at, op.g + cell.at, op.dx + cell.at, e.channels, cell.rows,
                  cell.width, op.mean + cell.c0, a, b, c);
        return;
    }
    T scratch[kPlaneBlock];
    const DxCoefficients<T> k = coefficients(cell.c0);
    for (std::size_t b = cell.b0; b < cell.b0 + cell.rows; ++b) {
        const std::size_t at = e.plane(b, cell.c0);
        plane_dx(op.x + at, op.g + at, op.dx + at, op.mean[cell.c0], k.a, k.b, k.c, e.spatial,
                 scratch);
    }
}

// One (sample, group) of GroupNorm backward: the planes of the group's channels.  ``dx`` is
// finished here; ``dgamma`` and ``dbeta`` sum over samples, so the plane sums are
// left in ``g_rows`` / ``gx_rows`` (``batch * channels``, or null when not owed)
// for the one reduction over the batch that follows.
template <typename T>
void gn_backward_unit(const NormBackwardOperands<T>& op,
                      const NormExtent& shape,
                      std::size_t unit,
                      double* g_rows,
                      double* gx_rows) {
    T scratch[kPlaneBlock];
    const std::size_t b = unit / shape.groups;
    const std::size_t first = (unit % shape.groups) * (shape.channels / shape.groups);
    const std::size_t width = shape.channels / shape.groups;
    const T mean = at_or_zero(op.mean, unit);
    const double r = static_cast<double>(at_or_zero(op.rstd, unit));
    const PlaneWant want{any_set(op.dx, op.dbeta), any_set(op.dx, op.dgamma)};

    double sum_dxn = 0.0;     // sum(gamma * g)
    double sum_dxn_xn = 0.0;  // sum(gamma * g * xhat)
    for (std::size_t c = first; c < first + width; ++c) {
        const std::size_t at = shape.plane(b, c);
        PlaneSums sums;
        plane_sums(offset_or_null(op.x, at), op.g + at, mean, shape.spatial, want, sums, scratch);
        if (g_rows)
            g_rows[b * shape.channels + c] = sums.g;
        if (gx_rows)
            gx_rows[b * shape.channels + c] = sums.gx;
        const double gamma = static_cast<double>(at_or_zero(op.gamma, c));
        sum_dxn += gamma * sums.g;
        sum_dxn_xn += gamma * r * sums.gx;
    }
    if (!op.dx)
        return;

    const double inv_n = 1.0 / static_cast<double>(width * shape.spatial);
    const T b_t = static_cast<T>(-r * r * sum_dxn_xn * inv_n);
    const T c_t = static_cast<T>(-r * sum_dxn * inv_n);
    for (std::size_t c = first; c < first + width; ++c) {
        const std::size_t at = shape.plane(b, c);
        const T a_t = static_cast<T>(static_cast<double>(at_or_zero(op.gamma, c)) * r);
        plane_dx(op.x + at, op.g + at, op.dx + at, mean, a_t, b_t, c_t, shape.spatial, scratch);
    }
}

// ``dgamma`` and ``dbeta`` of GroupNorm: the per-sample plane sums that
// ``gn_backward_unit`` left, summed over the batch in a fixed order.
template <typename T>
void gn_reduce_over_batch(const NormBackwardOperands<T>& op,
                          const NormExtent& shape,
                          const double* g_rows,
                          const double* gx_rows) {
    const std::size_t width = shape.channels / shape.groups;
    for (std::size_t c = 0; c < shape.channels; ++c) {
        double sg = 0.0;
        double sgx = 0.0;
        for (std::size_t b = 0; b < shape.batch; ++b) {
            if (g_rows)
                sg += g_rows[b * shape.channels + c];
            if (gx_rows)
                sgx += static_cast<double>(op.rstd[b * shape.groups + c / width]) *
                       gx_rows[b * shape.channels + c];
        }
        if (op.dbeta)
            op.dbeta[c] = static_cast<T>(sg);
        if (op.dgamma)
            op.dgamma[c] = static_cast<T>(sgx);
    }
}

// One (sample, group) of GroupNorm forward.  A group's channels are adjacent in memory, so
// its statistics are over one contiguous run of ``(channels / groups) * spatial`` values,
// whatever ``spatial`` is; ``gamma`` and ``beta`` differ per channel, so the output is
// per plane.
template <typename T>
void gn_forward_unit(const NormForwardOperands<T>& op,
                     const NormExtent& shape,
                     std::size_t unit,
                     double eps) {
    T scratch[kPlaneBlock];
    const std::size_t b = unit / shape.groups;
    const std::size_t width = shape.channels / shape.groups;
    const std::size_t first = (unit % shape.groups) * width;
    const std::size_t n = width * shape.spatial;
    const T* run = op.x + shape.plane(b, first);

    const double inv_n = 1.0 / static_cast<double>(n);
    PlaneSums sum;
    plane_sums<T>(nullptr, run, T{}, n, {true, false}, sum, scratch);
    const T rough = static_cast<T>(sum.g * inv_n);
    PlaneSums moments;
    plane_moments(run, rough, n, moments, scratch);
    const double shift = moments.g * inv_n;
    const T mean = static_cast<T>(static_cast<double>(rough) + shift);
    const T rstd =
        static_cast<T>(1.0 / std::sqrt(std::max(moments.gx * inv_n - shift * shift, 0.0) + eps));
    op.mean[unit] = mean;
    op.rstd[unit] = rstd;

    for (std::size_t c = first; c < first + width; ++c) {
        const std::size_t at = shape.plane(b, c);
        plane_affine(op.x + at, op.y + at, mean, static_cast<T>(op.gamma[c] * rstd), op.beta[c],
                     shape.spatial);
    }
}

// ── Lp and Global Response normalisation ─────────────────────────────────
//
// Both reduce independent slices (a slice along the axis; a (sample, channel)
// plane) and then rewrite every element from its slice's numbers.  Slices are
// units of parallel work whose sums accumulate in a fixed order; the
// elementwise pass may be cut anywhere.  Neither depends on the core count.

// ``fn(run, begin, end)`` over the flat elements ``[begin, end)`` of run ``run``, the
// runs being ``len`` contiguous values each, in parallel.  Elementwise work only.
template <class Fn>
void for_each_run(std::size_t runs, std::size_t len, const Fn& fn) {
    parallel_for(runs * len, kPlaneElemGrain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi;) {
            const std::size_t run = i / len;
            const std::size_t end = std::min(hi, (run + 1) * len);
            fn(run, i, end);
            i = end;
        }
    });
}

// ``fn(begin, end, slice_of)`` over contiguous runs of the elements of an ``LpExtent``,
// ``slice_of(i)`` being the slice of element ``i`` of the run.
template <class Fn>
void lp_for_each_run(const LpExtent& e, const Fn& fn) {
    if (e.inner == 1) {
        for_each_run(e.outer, e.len, [&](std::size_t o, std::size_t begin, std::size_t end) {
            fn(begin, end, [o](std::size_t) { return o; });
        });
        return;
    }
    for_each_run(e.outer * e.len, e.inner,
                 [&](std::size_t run, std::size_t begin, std::size_t end) {
                     const std::size_t row = run * e.inner;
                     const std::size_t first = (run / e.len) * e.inner;
                     fn(begin, end, [row, first](std::size_t i) { return first + (i - row); });
                 });
}

// ``<g, x * inv>`` of every slice into ``proj``.  A cell is a tile of adjacent slices
// over one block of the axis, its rows added in order; the blocks' partials are then
// added in order, so the cut depends on the shape alone.
template <typename T>
void lp_projections(
    const T* x, const T* g, const double* inv, const LpExtent& e, std::vector<double>& proj) {
    const std::size_t block = PNorm<T>::kBlock;
    const std::size_t blocks = (e.len + block - 1) / block;
    const std::size_t tile = std::min(e.inner, kColumnTile);
    const std::size_t tiles = (e.inner + tile - 1) / tile;
    std::vector<double> part(blocks * e.slices(), 0.0);
    const std::size_t per_cell = std::max<std::size_t>(1, std::min(e.len, block) * tile);
    parallel_for(e.outer * tiles * blocks, std::max<std::size_t>(1, kPlaneElemGrain / per_cell),
                 [&](std::size_t lo, std::size_t hi) {
                     for (std::size_t cell = lo; cell < hi; ++cell) {
                         const std::size_t k = cell % blocks;
                         const std::size_t o = cell / blocks / tiles;
                         const std::size_t c0 = (cell / blocks - o * tiles) * tile;
                         const std::size_t m = std::min(tile, e.inner - c0);
                         const std::size_t s0 = o * e.inner + c0;
                         const std::size_t end = std::min(e.len, (k + 1) * block);
                         double acc[kColumnTile] = {};
                         for (std::size_t a = k * block; a < end; ++a) {
                             const std::size_t at = o * e.len * e.inner + a * e.inner + c0;
                             for (std::size_t n = 0; n < m; ++n)
                                 acc[n] += static_cast<double>(g[at + n]) *
                                           (static_cast<double>(x[at + n]) * inv[s0 + n]);
                         }
                         std::copy_n(acc, m, part.data() + k * e.slices() + s0);
                     }
                 });
    for (std::size_t k = 0; k < blocks; ++k)
        for (std::size_t s = 0; s < e.slices(); ++s)
            proj[s] += part[k * e.slices() + s];
}

// ``sum(x^2)`` of a plane.  The squares are taken in ``T``, so a magnitude whose square
// leaves ``T`` behaves as it does in the other streams; the block partials add in double.
template <typename T>
double plane_sum_squares(const T* x, std::size_t n) {
    double total = 0.0;
    for (std::size_t off = 0; off < n; off += kPlaneBlock) {
        const std::size_t len = std::min(kPlaneBlock, n - off);
        total += static_cast<double>(PlaneVdsp<T>::dot(x + off, x + off, len));
    }
    return total;
}

// ``G`` of every plane into ``norms`` (batch * channels) and its channel mean into
// ``means`` (batch).  The forward and the backward both need them.
template <typename T>
void grn_global_norms(const T* x,
                      const NormExtent& shape,
                      std::vector<T>& norms,
                      std::vector<T>& means) {
    const std::size_t planes = shape.batch * shape.channels;
    norms.assign(planes, T{0});
    means.assign(shape.batch, T{0});
    const std::size_t grain =
        std::max<std::size_t>(1, kPlaneElemGrain / std::max<std::size_t>(1, shape.spatial));
    parallel_for(planes, grain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t bc = lo; bc < hi; ++bc)
            norms[bc] = static_cast<T>(
                std::sqrt(plane_sum_squares(offset_or_null(x, bc * shape.spatial), shape.spatial)));
    });
    for (std::size_t b = 0; b < shape.batch; ++b) {
        double sum = 0.0;
        for (std::size_t c = 0; c < shape.channels; ++c)
            sum += static_cast<double>(norms[b * shape.channels + c]);
        means[b] = static_cast<T>(sum / static_cast<double>(shape.channels));
    }
}

// ``sum(grad * x)`` of every plane: the whole of dgamma (times Nx), of dbeta, and of the
// term the dx path starts from.
template <typename T>
std::vector<double> grn_plane_dots(const T* x, const T* grad, const NormExtent& shape) {
    const std::size_t planes = shape.batch * shape.channels;
    std::vector<double> dots(planes, 0.0);
    const std::size_t grain =
        std::max<std::size_t>(1, kPlaneElemGrain / std::max<std::size_t>(1, shape.spatial));
    parallel_for(planes, grain, [&](std::size_t lo, std::size_t hi) {
        T scratch[kPlaneBlock];
        for (std::size_t bc = lo; bc < hi; ++bc) {
            const std::size_t at = bc * shape.spatial;
            PlaneSums sums;
            plane_sums(offset_or_null(x, at), offset_or_null(grad, at), T{0}, shape.spatial,
                       {false, true}, sums, scratch);
            dots[bc] = sums.gx;
        }
    });
    return dots;
}

// dG is the gradient reaching each plane's norm G, through both Nx = G / d and the
// channel mean inside d; dx then adds the path through G = |x|.
template <typename T>
void grn_backward_dx(const GrnBackwardOperands<T>& op,
                     const NormExtent& shape,
                     const std::vector<double>& dots,
                     double eps) {
    std::vector<T> norms, means;
    grn_global_norms(op.x, shape, norms, means);
    std::vector<T> dg(norms.size());
    for (std::size_t b = 0; b < shape.batch; ++b) {
        const std::size_t row = b * shape.channels;
        const double denom = static_cast<double>(means[b] + static_cast<T>(eps));
        double sum_ag = 0.0;
        for (std::size_t c = 0; c < shape.channels; ++c)
            sum_ag += dots[row + c] * static_cast<double>(op.gamma[c]) *
                      static_cast<double>(norms[row + c]);
        const double common = -sum_ag / (denom * denom) / static_cast<double>(shape.channels);
        for (std::size_t c = 0; c < shape.channels; ++c)
            dg[row + c] =
                static_cast<T>(dots[row + c] * static_cast<double>(op.gamma[c]) / denom + common);
    }
    for_each_run(dg.size(), shape.spatial, [&](std::size_t bc, std::size_t begin, std::size_t end) {
        const std::size_t c = bc % shape.channels;
        const T scale = op.gamma[c] * op.nx[bc];
        const T beta = op.beta[c];
        const T slope = dg[bc];
        const T inv_norm = (norms[bc] > T{0}) ? T{1} / norms[bc] : T{0};
        for (std::size_t i = begin; i < end; ++i)
            op.dx[i] = scale * op.grad[i] + beta * op.grad[i] + slope * op.x[i] * inv_norm;
    });
}

}  // namespace

template <typename T>
void batch_norm_forward(const NormForwardOperands<T>& op, const NormExtent& shape, double eps) {
    if (shape.batch == 0 || shape.channels == 0 || shape.spatial == 0)
        return;
    const CellGrid grid(shape);
    const double inv_m = 1.0 / static_cast<double>(shape.batch * shape.spatial);
    std::vector<PlaneSums> sums(shape.channels * grid.blocks);
    PlaneSums* const partial = sums.data();

    // The first pass leaves the mean in float block sums; the second centres on it, which
    // gives the variance and the part of the mean the float sums missed (``mean`` is the
    // first pass's, until the second's ``finish`` replaces it).
    const auto each_channel = [&](std::size_t group, auto&& fn) {
        for (std::size_t c = grid.first(group), end = c + grid.count(group); c < end; ++c)
            fn(c, fold_sums(sums, c, grid.blocks));
    };
    const Pass mean_pass{[&](std::size_t g, std::size_t k) {
                             channel_sums_cell<T>(grid, nullptr, op.x, nullptr, {true, false},
                                                  partial, g, k);
                         },
                         [&](std::size_t g) {
                             each_channel(g, [&](std::size_t c, const PlaneSums& total) {
                                 op.mean[c] = static_cast<T>(total.g * inv_m);
                             });
                         }};
    const Pass moments_pass{[&](std::size_t g, std::size_t k) {
                                channel_moments_cell(grid, op.x, op.mean, partial, g, k);
                            },
                            [&](std::size_t g) {
                                each_channel(g, [&](std::size_t c, const PlaneSums& total) {
                                    const double shift = total.g * inv_m;
                                    const double var =
                                        std::max(total.gx * inv_m - shift * shift, 0.0);
                                    op.mean[c] =
                                        static_cast<T>(static_cast<double>(op.mean[c]) + shift);
                                    op.rstd[c] = static_cast<T>(1.0 / std::sqrt(var + eps));
                                });
                            }};
    grid.run(
        [&](std::size_t g, std::size_t k) {
            affine_cell(grid, op.x, op.y, op.mean, op.gamma, op.rstd, op.beta, g, k);
        },
        mean_pass, moments_pass);
}

template <typename T>
void group_norm_forward(const NormForwardOperands<T>& op, const NormExtent& shape, double eps) {
    if (shape.batch == 0 || shape.channels == 0 || shape.spatial == 0 || shape.groups == 0)
        return;
    const std::size_t per_unit =
        std::max<std::size_t>(1, (shape.channels / shape.groups) * shape.spatial);
    parallel_for(shape.batch * shape.groups, std::max<std::size_t>(1, kPlaneElemGrain / per_unit),
                 [&](std::size_t lo, std::size_t hi) {
                     for (std::size_t unit = lo; unit < hi; ++unit)
                         gn_forward_unit(op, shape, unit, eps);
                 });
}

template <typename T>
void batch_norm_backward(const NormBackwardOperands<T>& op, const NormExtent& shape) {
    if (shape.batch == 0 || shape.channels == 0 || shape.spatial == 0 ||
        none_set(op.dx, op.dgamma, op.dbeta))
        return;
    const CellGrid grid(shape);
    const PlaneWant want{any_set(op.dx, op.dbeta), any_set(op.dx, op.dgamma)};
    std::vector<PlaneSums> sums(shape.channels * grid.blocks);
    PlaneSums* const partial = sums.data();

    // ``finish`` leaves a channel's total in its first slot, where ``dx_cell`` reads it.
    const Pass sums_pass{
        [&](std::size_t g, std::size_t k) {
            channel_sums_cell(grid, op.x, op.g, op.mean, want, partial, g, k);
        },
        [&](std::size_t g) {
            for (std::size_t c = grid.first(g), end = c + grid.count(g); c < end; ++c) {
                const PlaneSums total = fold_sums(sums, c, grid.blocks);
                sums[c * grid.blocks] = total;
                if (op.dbeta)
                    op.dbeta[c] = static_cast<T>(total.g);
                if (op.dgamma)
                    op.dgamma[c] =
                        static_cast<T>(static_cast<double>(at_or_zero(op.rstd, c)) * total.gx);
            }
        }};
    if (op.dx)
        grid.run([&](std::size_t g, std::size_t k) { dx_cell(grid, op, partial, g, k); },
                 sums_pass);
    else
        grid.run(nullptr, sums_pass);
}

template <typename T>
void batch_norm_eval_forward(const BatchNormEvalForwardOperands<T>& op,
                             const NormExtent& shape,
                             double eps) {
    if (shape.channels == 0)
        return;
    // A reciprocal square root per channel: a few thousand channels cost as much as the
    // small layers this kernel is called on.
    parallel_for(shape.channels, 2048, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t c = lo; c < hi; ++c)
            op.rstd[c] = T{1} / static_cast<T>(std::sqrt(static_cast<double>(op.var[c]) + eps));
    });
    if (shape.batch == 0 || shape.spatial == 0)
        return;
    const CellGrid grid(shape);
    grid.run([&](std::size_t g, std::size_t k) {
        affine_cell(grid, op.x, op.y, op.mean, op.gamma, op.rstd, op.beta, g, k);
    });
}

template <typename T>
void batch_norm_eval_backward(const BatchNormEvalBackwardOperands<T>& op, const NormExtent& shape) {
    if (shape.channels == 0 || none_set(op.dx, op.dmean, op.dvar, op.dgamma, op.dbeta))
        return;
    if (shape.batch == 0 || shape.spatial == 0) {
        // No values to sum: each per-channel gradient is an empty sum, and ``dx`` has no elements.
        for (T* out : {op.dmean, op.dvar, op.dgamma, op.dbeta})
            if (out)
                std::fill_n(out, shape.channels, T{0});
        return;
    }
    const CellGrid grid(shape);
    const PlaneWant want{any_set(op.dbeta, op.dmean), any_set(op.dgamma, op.dvar)};
    const auto scale = [&](std::size_t g, std::size_t k) {
        scale_cell(grid, op.grad, op.dx, op.gamma, op.rstd, g, k);
    };
    if (!want.g && !want.gx) {
        grid.run(scale);
        return;
    }
    std::vector<PlaneSums> sums(shape.channels * grid.blocks);
    PlaneSums* const partial = sums.data();
    const Pass sums_pass{
        [&](std::size_t g, std::size_t k) {
            channel_sums_cell(grid, op.x, op.grad, op.mean, want, partial, g, k);
        },
        [&](std::size_t g) {
            for (std::size_t c = grid.first(g), end = c + grid.count(g); c < end; ++c) {
                const PlaneSums total = fold_sums(sums, c, grid.blocks);
                const double r = static_cast<double>(op.rstd[c]);
                const double scale_c = static_cast<double>(at_or_zero(op.gamma, c)) * r;
                if (op.dgamma)
                    op.dgamma[c] = static_cast<T>(r * total.gx);
                if (op.dbeta)
                    op.dbeta[c] = static_cast<T>(total.g);
                if (op.dmean)
                    op.dmean[c] = static_cast<T>(-scale_c * total.g);
                if (op.dvar)
                    op.dvar[c] = static_cast<T>(-0.5 * scale_c * r * r * total.gx);
            }
        }};
    if (op.dx)
        grid.run(scale, sums_pass);
    else
        grid.run(nullptr, sums_pass);
}

template <typename T>
void group_norm_backward(const NormBackwardOperands<T>& op, const NormExtent& shape) {
    if (shape.batch == 0 || shape.channels == 0 || shape.spatial == 0 || shape.groups == 0 ||
        none_set(op.dx, op.dgamma, op.dbeta))
        return;
    const std::size_t rows = shape.batch * shape.channels;
    std::vector<double> g_rows(any_set(op.dgamma, op.dbeta) ? rows : 0);
    std::vector<double> gx_rows(op.dgamma ? rows : 0);
    double* g_out = g_rows.empty() ? nullptr : g_rows.data();
    double* gx_out = gx_rows.empty() ? nullptr : gx_rows.data();

    const std::size_t units = shape.batch * shape.groups;
    const std::size_t per_unit =
        std::max<std::size_t>(1, (shape.channels / shape.groups) * shape.spatial);
    parallel_for(units, std::max<std::size_t>(1, kPlaneElemGrain / per_unit),
                 [&](std::size_t lo, std::size_t hi) {
                     for (std::size_t unit = lo; unit < hi; ++unit)
                         gn_backward_unit(op, shape, unit, g_out, gx_out);
                 });
    gn_reduce_over_batch(op, shape, g_out, gx_out);
}

template <typename T>
void lp_normalize_forward_typed(
    const T* x, T* y, T* norm, const LpExtent& extent, double ord, double eps) {
    p_norm_typed(x, norm, extent.outer, extent.len, extent.inner, ord);
    const T floor = static_cast<T>(eps);
    parallel_for(extent.slices(), kPlaneElemGrain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t s = lo; s < hi; ++s) {
            const T nm = norm[s];
            // ``max(nm, eps)``, written so a NaN norm survives it: ``nm > eps`` is
            // false for NaN, and the ternary would otherwise divide the row by eps
            // (``std::fmax`` returns the non-NaN operand, the same swallowing).
            const T denom = (nm > floor || nm != nm) ? nm : floor;
            norm[s] = nm < floor ? -denom : denom;
        }
    });
    lp_for_each_run(extent, [&](std::size_t begin, std::size_t end, auto slice_of) {
        for (std::size_t i = begin; i < end; ++i)
            y[i] = x[i] / std::abs(norm[slice_of(i)]);
    });
}

template <typename T>
void lp_normalize_backward_typed(const LpNormalizeBackwardOperands<T>& op,
                                 const LpExtent& extent,
                                 double ord) {
    if (extent.numel() == 0)
        return;
    // ``d`` is at least eps, so its inverse is finite for any eps above ~1e-308.
    std::vector<double> inv(extent.slices());
    for (std::size_t s = 0; s < inv.size(); ++s)
        inv[s] = 1.0 / static_cast<double>(std::abs(op.norm[s]));
    std::vector<double> proj(extent.slices(), 0.0);
    lp_projections(op.x, op.g, inv.data(), extent, proj);
    for (std::size_t s = 0; s < proj.size(); ++s)
        if (op.norm[s] < T{0})
            proj[s] = 0.0;

    const auto apply = [&](auto weight) {
        lp_for_each_run(extent, [&](std::size_t begin, std::size_t end, auto slice_of) {
            for (std::size_t i = begin; i < end; ++i) {
                const std::size_t s = slice_of(i);
                const double u = static_cast<double>(op.x[i]) * inv[s];
                op.dx[i] =
                    static_cast<T>((static_cast<double>(op.g[i]) - weight(u) * proj[s]) * inv[s]);
            }
        });
    };
    if (ord == 2.0) {
        apply([](double u) { return u; });
        return;
    }
    const LpPower power(ord - 1.0);
    apply([&](double u) {
        const double sgn = u > 0.0 ? 1.0 : (u < 0.0 ? -1.0 : 0.0);
        return sgn * power(std::abs(u));
    });
}

template <typename T>
void global_response_norm_forward_typed(const GrnForwardOperands<T>& op,
                                        const NormExtent& shape,
                                        double eps) {
    std::vector<T> norms, means;
    grn_global_norms(op.x, shape, norms, means);
    for (std::size_t b = 0; b < shape.batch; ++b) {
        const T denom = means[b] + static_cast<T>(eps);
        for (std::size_t c = 0; c < shape.channels; ++c)
            op.nx[b * shape.channels + c] = norms[b * shape.channels + c] / denom;
    }
    for_each_run(norms.size(), shape.spatial,
                 [&](std::size_t bc, std::size_t begin, std::size_t end) {
                     const std::size_t c = bc % shape.channels;
                     const T n = op.nx[bc];
                     const T gamma = op.gamma[c];
                     const T beta = op.beta[c];
                     for (std::size_t i = begin; i < end; ++i)
                         op.y[i] = gamma * (op.x[i] * n) + beta * op.x[i];
                 });
}

template <typename T>
void global_response_norm_backward_typed(const GrnBackwardOperands<T>& op,
                                         const NormExtent& shape,
                                         double eps) {
    if (none_set(op.dx, op.dgamma, op.dbeta))
        return;
    const std::vector<double> dots = grn_plane_dots(op.x, op.grad, shape);
    for (std::size_t c = 0; c < shape.channels; ++c) {
        double sum_dot_nx = 0.0;
        double sum_dot = 0.0;
        for (std::size_t b = 0; b < shape.batch; ++b) {
            const std::size_t bc = b * shape.channels + c;
            if (op.dgamma)
                sum_dot_nx += dots[bc] * static_cast<double>(op.nx[bc]);
            sum_dot += dots[bc];
        }
        if (op.dgamma)
            op.dgamma[c] = static_cast<T>(sum_dot_nx);
        if (op.dbeta)
            op.dbeta[c] = static_cast<T>(sum_dot);
    }
    if (op.dx)
        grn_backward_dx(op, shape, dots, eps);
}

template void
batch_norm_forward<float>(const NormForwardOperands<float>&, const NormExtent&, double);
template void
batch_norm_forward<double>(const NormForwardOperands<double>&, const NormExtent&, double);
template void
group_norm_forward<float>(const NormForwardOperands<float>&, const NormExtent&, double);
template void
group_norm_forward<double>(const NormForwardOperands<double>&, const NormExtent&, double);
template void batch_norm_backward<float>(const NormBackwardOperands<float>&, const NormExtent&);
template void batch_norm_backward<double>(const NormBackwardOperands<double>&, const NormExtent&);
template void group_norm_backward<float>(const NormBackwardOperands<float>&, const NormExtent&);
template void group_norm_backward<double>(const NormBackwardOperands<double>&, const NormExtent&);
template void batch_norm_eval_forward<float>(const BatchNormEvalForwardOperands<float>&,
                                             const NormExtent&,
                                             double);
template void batch_norm_eval_forward<double>(const BatchNormEvalForwardOperands<double>&,
                                              const NormExtent&,
                                              double);
template void batch_norm_eval_backward<float>(const BatchNormEvalBackwardOperands<float>&,
                                              const NormExtent&);
template void batch_norm_eval_backward<double>(const BatchNormEvalBackwardOperands<double>&,
                                               const NormExtent&);
template void
lp_normalize_forward_typed<float>(const float*, float*, float*, const LpExtent&, double, double);
template void lp_normalize_backward_typed<float>(const LpNormalizeBackwardOperands<float>&,
                                                 const LpExtent&,
                                                 double);
template void global_response_norm_forward_typed<float>(const GrnForwardOperands<float>&,
                                                        const NormExtent&,
                                                        double);
template void global_response_norm_backward_typed<float>(const GrnBackwardOperands<float>&,
                                                         const NormExtent&,
                                                         double);
template void lp_normalize_forward_typed<double>(
    const double*, double*, double*, const LpExtent&, double, double);
template void lp_normalize_backward_typed<double>(const LpNormalizeBackwardOperands<double>&,
                                                  const LpExtent&,
                                                  double);
template void global_response_norm_forward_typed<double>(const GrnForwardOperands<double>&,
                                                         const NormExtent&,
                                                         double);
template void global_response_norm_backward_typed<double>(const GrnBackwardOperands<double>&,
                                                          const NormExtent&,
                                                          double);

void layer_norm_forward_f32(const float* x,
                            const float* gamma,
                            const float* beta,
                            float* y,
                            float* saved_mean,
                            float* saved_rstd,
                            std::size_t outer,
                            std::size_t N,
                            double eps) {
    layer_norm_forward<float>(x, gamma, beta, y, saved_mean, saved_rstd, outer, N, eps);
}

void layer_norm_forward_f64(const double* x,
                            const double* gamma,
                            const double* beta,
                            double* y,
                            double* saved_mean,
                            double* saved_rstd,
                            std::size_t outer,
                            std::size_t N,
                            double eps) {
    layer_norm_forward<double>(x, gamma, beta, y, saved_mean, saved_rstd, outer, N, eps);
}

void layer_norm_backward_f32(const float* x,
                             const float* gamma,
                             const float* saved_mean,
                             const float* saved_rstd,
                             const float* g,
                             float* dx,
                             float* dgamma,
                             float* dbeta,
                             std::size_t outer,
                             std::size_t N) {
    layer_norm_backward<float>(x, gamma, saved_mean, saved_rstd, g, dx, dgamma, dbeta, outer, N);
}

void layer_norm_backward_f64(const double* x,
                             const double* gamma,
                             const double* saved_mean,
                             const double* saved_rstd,
                             const double* g,
                             double* dx,
                             double* dgamma,
                             double* dbeta,
                             std::size_t outer,
                             std::size_t N) {
    layer_norm_backward<double>(x, gamma, saved_mean, saved_rstd, g, dx, dgamma, dbeta, outer, N);
}

void rms_norm_forward_f32(const float* x,
                          const float* gamma,
                          float* y,
                          float* saved_rstd,
                          std::size_t outer,
                          std::size_t N,
                          double eps) {
    rms_norm_forward<float>(x, gamma, y, saved_rstd, outer, N, eps);
}

void rms_norm_forward_f64(const double* x,
                          const double* gamma,
                          double* y,
                          double* saved_rstd,
                          std::size_t outer,
                          std::size_t N,
                          double eps) {
    rms_norm_forward<double>(x, gamma, y, saved_rstd, outer, N, eps);
}

void rms_norm_backward_f32(const float* x,
                           const float* gamma,
                           const float* saved_rstd,
                           const float* g,
                           float* dx,
                           float* dgamma,
                           std::size_t outer,
                           std::size_t N) {
    rms_norm_backward<float>(x, gamma, saved_rstd, g, dx, dgamma, outer, N);
}

void rms_norm_backward_f64(const double* x,
                           const double* gamma,
                           const double* saved_rstd,
                           const double* g,
                           double* dx,
                           double* dgamma,
                           std::size_t outer,
                           std::size_t N) {
    rms_norm_backward<double>(x, gamma, saved_rstd, g, dx, dgamma, outer, N);
}

}  // namespace lucid::backend::cpu
