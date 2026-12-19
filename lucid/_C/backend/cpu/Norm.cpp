// lucid/_C/backend/cpu/Norm.cpp
//
// Implements the LayerNorm and RMSNorm forward and backward passes declared in
// Norm.h, parallelised across rows via cpu::parallel_for and vectorised with
// Apple Silicon NEON SIMD accumulators, and the BatchNorm training backward,
// parallelised across channels and vectorised through vDSP.

#include "Norm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include <arm_neon.h>

#include "../GradMask.h"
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

// ── BatchNorm / GroupNorm training backward ──────────────────────────────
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
// elementwise pass.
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
// core count.

// Elements one vDSP call sees.  A block's scratch row stays in L1, and the float
// partial sum a block adds to the double total has 2048 terms at most.
inline constexpr std::size_t kPlaneBlock = 2048;
// Planes shorter than this skip vDSP: a call costs ~15 ns, a short plane's own
// work less.
inline constexpr std::size_t kPlaneVdspMin = 64;
// Smallest amount of work (elements) worth a chunk of its own.
inline constexpr std::size_t kPlaneElemGrain = 16384;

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

// A plane's two reductions: ``g`` is sum(g), ``gx`` is sum(g * (x - mean)).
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

// One channel of BatchNorm: its planes are one per sample.
template <typename T>
void bn_backward_channel(const NormBackwardOperands<T>& op,
                         const NormBackwardExtent& shape,
                         std::size_t c) {
    T scratch[kPlaneBlock];
    const T mean = at_or_zero(op.mean, c);
    const double r = static_cast<double>(at_or_zero(op.rstd, c));
    const PlaneWant want{any_set(op.dx, op.dbeta), any_set(op.dx, op.dgamma)};

    PlaneSums sums;
    for (std::size_t b = 0; b < shape.batch; ++b) {
        const std::size_t at = shape.plane(b, c);
        plane_sums(offset_or_null(op.x, at), op.g + at, mean, shape.spatial, want, sums, scratch);
    }
    if (op.dbeta)
        op.dbeta[c] = static_cast<T>(sums.g);
    if (op.dgamma)
        op.dgamma[c] = static_cast<T>(r * sums.gx);
    if (!op.dx)
        return;

    const double inv_m = 1.0 / static_cast<double>(shape.batch * shape.spatial);
    const double a = static_cast<double>(at_or_zero(op.gamma, c)) * r;
    const T a_t = static_cast<T>(a);
    const T b_t = static_cast<T>(-a * r * r * sums.gx * inv_m);
    const T c_t = static_cast<T>(-a * sums.g * inv_m);
    for (std::size_t b = 0; b < shape.batch; ++b) {
        const std::size_t at = shape.plane(b, c);
        plane_dx(op.x + at, op.g + at, op.dx + at, mean, a_t, b_t, c_t, shape.spatial, scratch);
    }
}

// One (sample, group) of GroupNorm: the planes of the group's channels.  ``dx`` is
// finished here; ``dgamma`` and ``dbeta`` sum over samples, so the plane sums are
// left in ``g_rows`` / ``gx_rows`` (``batch * channels``, or null when not owed)
// for the one reduction over the batch that follows.
template <typename T>
void gn_backward_unit(const NormBackwardOperands<T>& op,
                      const NormBackwardExtent& shape,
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
                          const NormBackwardExtent& shape,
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

}  // namespace

template <typename T>
void batch_norm_backward(const NormBackwardOperands<T>& op, const NormBackwardExtent& shape) {
    if (shape.batch == 0 || shape.channels == 0 || shape.spatial == 0 ||
        none_set(op.dx, op.dgamma, op.dbeta))
        return;
    const std::size_t grain =
        std::max<std::size_t>(1, kPlaneElemGrain / (shape.batch * shape.spatial));
    parallel_for(shape.channels, grain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t c = lo; c < hi; ++c)
            bn_backward_channel(op, shape, c);
    });
}

template <typename T>
void group_norm_backward(const NormBackwardOperands<T>& op, const NormBackwardExtent& shape) {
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

template void batch_norm_backward<float>(const NormBackwardOperands<float>&,
                                         const NormBackwardExtent&);
template void batch_norm_backward<double>(const NormBackwardOperands<double>&,
                                          const NormBackwardExtent&);
template void group_norm_backward<float>(const NormBackwardOperands<float>&,
                                         const NormBackwardExtent&);
template void group_norm_backward<double>(const NormBackwardOperands<double>&,
                                          const NormBackwardExtent&);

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
