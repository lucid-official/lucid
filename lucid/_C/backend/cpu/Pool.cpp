// lucid/_C/backend/cpu/Pool.cpp
//
// Implements 1-D, 2-D, and 3-D MaxPool and AvgPool forward and backward
// kernels.  All kernels are instantiated via typed templates and exposed
// through thin f32/f64 entry points.
//
// The forwards run every plane's output rows in parallel; each row writes only its own
// outputs, so the result does not depend on the core count.
//
// MaxPool forward scans the receptive field of each output position and
// records the flat spatial index of the winner in argmax[].  Padding regions
// are excluded from consideration (they can never beat NEG_INF).  The backward
// simply scatter-adds g[o] to dx[argmax[o]].
//
// AvgPool forward sums the receptive field and divides by the full window area
// (count-include-pad semantics).  The backward divides g uniformly by the
// same area and scatter-adds to every input position in the window.

#include "Pool.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "Parallel.h"

namespace lucid::backend::cpu {

namespace {

template <typename T>
inline void update_max_pool_best(T v, int idx, T& best, int& best_idx) {
    if (best_idx < 0 || v > best || (std::isnan(v) && !std::isnan(best))) {
        best = v;
        best_idx = idx;
    }
}

template <typename T>
void max_pool_scatter_backward(
    const T* g, const std::int32_t* argmax, T* dx, int BC, int in_spatial, int out_spatial) {
    for (int bc = 0; bc < BC; ++bc) {
        const T* gb = g + bc * out_spatial;
        const auto* ab = argmax + bc * out_spatial;
        T* dxb = dx + bc * in_spatial;
        for (int o = 0; o < out_spatial; ++o) {
            const int idx = ab[o];
            if (idx >= 0)
                dxb[idx] += gb[o];
        }
    }
}

template <typename T>
void max_pool2d_backward_typed(
    const T* g, const std::int32_t* argmax, T* dx, int B, int C, int H, int W, int OH, int OW) {
    max_pool_scatter_backward(g, argmax, dx, B * C, H * W, OH * OW);
}

// Per-axis divisor contribution for the average-pool window at output index
// ``o``.
//
// The window end is clamped to ``S + pad`` — never past the right padding —
// so a ceil-mode overhang counts toward neither the sum nor the divisor.
// ``count_include_pad`` then selects between the padded extent and the number
// of real input elements the window actually covers.  For floor-mode pooling
// with ``count_include_pad`` this returns exactly ``K``, which is why every
// pre-existing call site keeps its previous divisor.
inline int avg_pool_span(int o, int S, int K, int stride, int pad, bool count_include_pad) {
    const int start = o * stride - pad;
    const int end = std::min(start + K, S + pad);
    if (count_include_pad)
        return end - start;
    const int lo = std::max(start, 0);
    const int hi = std::min(end, S);
    return hi > lo ? hi - lo : 0;
}

template <typename T>
void avg_pool2d_backward_typed(const T* g,
                               T* dx,
                               int B,
                               int C,
                               int H,
                               int W,
                               int KH,
                               int KW,
                               int OH,
                               int OW,
                               int sh,
                               int sw,
                               int ph,
                               int pw,
                               bool count_include_pad) {
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < C; ++c) {
            const T* gb = g + (b * C + c) * OH * OW;
            T* dxb = dx + (b * C + c) * H * W;
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    const int denom = avg_pool_span(oh, H, KH, sh, ph, count_include_pad) *
                                      avg_pool_span(ow, W, KW, sw, pw, count_include_pad);
                    if (denom <= 0)
                        continue;
                    const T scaled = gb[oh * OW + ow] / static_cast<T>(denom);
                    for (int kh = 0; kh < KH; ++kh) {
                        const int ih = oh * sh - ph + kh;
                        if (ih < 0 || ih >= H)
                            continue;
                        for (int kw = 0; kw < KW; ++kw) {
                            const int iw = ow * sw - pw + kw;
                            if (iw < 0 || iw >= W)
                                continue;
                            dxb[ih * W + iw] += scaled;
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
void max_pool1d_backward_typed(
    const T* g, const std::int32_t* argmax, T* dx, int B, int C, int L, int OL) {
    max_pool_scatter_backward(g, argmax, dx, B * C, L, OL);
}

template <typename T>
void avg_pool1d_backward_typed(const T* g,
                               T* dx,
                               int B,
                               int C,
                               int L,
                               int KL,
                               int OL,
                               int sl,
                               int pl,
                               bool count_include_pad) {
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < C; ++c) {
            const T* gb = g + (b * C + c) * OL;
            T* dxb = dx + (b * C + c) * L;
            for (int ol = 0; ol < OL; ++ol) {
                const int denom = avg_pool_span(ol, L, KL, sl, pl, count_include_pad);
                if (denom <= 0)
                    continue;
                const T scaled = gb[ol] / static_cast<T>(denom);
                for (int kl = 0; kl < KL; ++kl) {
                    const int il = ol * sl - pl + kl;
                    if (il < 0 || il >= L)
                        continue;
                    dxb[il] += scaled;
                }
            }
        }
    }
}

template <typename T>
void max_pool3d_backward_typed(const T* g,
                               const std::int32_t* argmax,
                               T* dx,
                               int B,
                               int C,
                               int D,
                               int H,
                               int W,
                               int OD,
                               int OH,
                               int OW) {
    max_pool_scatter_backward(g, argmax, dx, B * C, D * H * W, OD * OH * OW);
}

template <typename T>
void avg_pool3d_backward_typed(const T* g,
                               T* dx,
                               int B,
                               int C,
                               int D,
                               int H,
                               int W,
                               int KD,
                               int KH,
                               int KW,
                               int OD,
                               int OH,
                               int OW,
                               int sd,
                               int sh,
                               int sw,
                               int pd,
                               int ph,
                               int pw,
                               bool count_include_pad) {
    const int HW = H * W;
    const int OHW = OH * OW;
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < C; ++c) {
            const T* gb = g + (b * C + c) * OD * OHW;
            T* dxb = dx + (b * C + c) * D * HW;
            for (int od = 0; od < OD; ++od) {
                for (int oh = 0; oh < OH; ++oh) {
                    for (int ow = 0; ow < OW; ++ow) {
                        const int denom = avg_pool_span(od, D, KD, sd, pd, count_include_pad) *
                                          avg_pool_span(oh, H, KH, sh, ph, count_include_pad) *
                                          avg_pool_span(ow, W, KW, sw, pw, count_include_pad);
                        if (denom <= 0)
                            continue;
                        const T scaled = gb[(od * OH + oh) * OW + ow] / static_cast<T>(denom);
                        for (int kd = 0; kd < KD; ++kd) {
                            const int id = od * sd - pd + kd;
                            if (id < 0 || id >= D)
                                continue;
                            for (int kh = 0; kh < KH; ++kh) {
                                const int ih = oh * sh - ph + kh;
                                if (ih < 0 || ih >= H)
                                    continue;
                                for (int kw = 0; kw < KW; ++kw) {
                                    const int iw = ow * sw - pw + kw;
                                    if (iw < 0 || iw >= W)
                                        continue;
                                    dxb[(id * H + ih) * W + iw] += scaled;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

void max_pool1d_backward_f32(
    const float* g, const std::int32_t* a, float* dx, int B, int C, int L, int OL) {
    max_pool1d_backward_typed<float>(g, a, dx, B, C, L, OL);
}
void max_pool1d_backward_f64(
    const double* g, const std::int32_t* a, double* dx, int B, int C, int L, int OL) {
    max_pool1d_backward_typed<double>(g, a, dx, B, C, L, OL);
}
void avg_pool1d_backward_f32(const float* g,
                             float* dx,
                             int B,
                             int C,
                             int L,
                             int KL,
                             int OL,
                             int sl,
                             int pl,
                             bool count_include_pad) {
    avg_pool1d_backward_typed<float>(g, dx, B, C, L, KL, OL, sl, pl, count_include_pad);
}
void avg_pool1d_backward_f64(const double* g,
                             double* dx,
                             int B,
                             int C,
                             int L,
                             int KL,
                             int OL,
                             int sl,
                             int pl,
                             bool count_include_pad) {
    avg_pool1d_backward_typed<double>(g, dx, B, C, L, KL, OL, sl, pl, count_include_pad);
}

void max_pool3d_backward_f32(const float* g,
                             const std::int32_t* a,
                             float* dx,
                             int B,
                             int C,
                             int D,
                             int H,
                             int W,
                             int OD,
                             int OH,
                             int OW) {
    max_pool3d_backward_typed<float>(g, a, dx, B, C, D, H, W, OD, OH, OW);
}
void max_pool3d_backward_f64(const double* g,
                             const std::int32_t* a,
                             double* dx,
                             int B,
                             int C,
                             int D,
                             int H,
                             int W,
                             int OD,
                             int OH,
                             int OW) {
    max_pool3d_backward_typed<double>(g, a, dx, B, C, D, H, W, OD, OH, OW);
}
void avg_pool3d_backward_f32(const float* g,
                             float* dx,
                             int B,
                             int C,
                             int D,
                             int H,
                             int W,
                             int KD,
                             int KH,
                             int KW,
                             int OD,
                             int OH,
                             int OW,
                             int sd,
                             int sh,
                             int sw,
                             int pd,
                             int ph,
                             int pw,
                             bool count_include_pad) {
    avg_pool3d_backward_typed<float>(g, dx, B, C, D, H, W, KD, KH, KW, OD, OH, OW, sd, sh, sw, pd,
                                     ph, pw, count_include_pad);
}
void avg_pool3d_backward_f64(const double* g,
                             double* dx,
                             int B,
                             int C,
                             int D,
                             int H,
                             int W,
                             int KD,
                             int KH,
                             int KW,
                             int OD,
                             int OH,
                             int OW,
                             int sd,
                             int sh,
                             int sw,
                             int pd,
                             int ph,
                             int pw,
                             bool count_include_pad) {
    avg_pool3d_backward_typed<double>(g, dx, B, C, D, H, W, KD, KH, KW, OD, OH, OW, sd, sh, sw, pd,
                                      ph, pw, count_include_pad);
}

void max_pool2d_backward_f32(
    const float* g, const std::int32_t* a, float* dx, int B, int C, int H, int W, int OH, int OW) {
    max_pool2d_backward_typed<float>(g, a, dx, B, C, H, W, OH, OW);
}
void max_pool2d_backward_f64(const double* g,
                             const std::int32_t* a,
                             double* dx,
                             int B,
                             int C,
                             int H,
                             int W,
                             int OH,
                             int OW) {
    max_pool2d_backward_typed<double>(g, a, dx, B, C, H, W, OH, OW);
}
void avg_pool2d_backward_f32(const float* g,
                             float* dx,
                             int B,
                             int C,
                             int H,
                             int W,
                             int KH,
                             int KW,
                             int OH,
                             int OW,
                             int sh,
                             int sw,
                             int ph,
                             int pw,
                             bool count_include_pad) {
    avg_pool2d_backward_typed<float>(g, dx, B, C, H, W, KH, KW, OH, OW, sh, sw, ph, pw,
                                     count_include_pad);
}
void avg_pool2d_backward_f64(const double* g,
                             double* dx,
                             int B,
                             int C,
                             int H,
                             int W,
                             int KH,
                             int KW,
                             int OH,
                             int OW,
                             int sh,
                             int sw,
                             int ph,
                             int pw,
                             bool count_include_pad) {
    avg_pool2d_backward_typed<double>(g, dx, B, C, H, W, KH, KW, OH, OW, sh, sw, ph, pw,
                                      count_include_pad);
}

namespace {

// Elements a pooling loop reads before a slice of output rows is worth another core.
constexpr std::size_t kPoolGrainElements = 16384;

// Run ``fn(plane, first output coordinate)`` over every row slice of every plane, in parallel.
template <class F>
void for_each_pool_row(std::size_t planes, const PoolExtents& e, F&& fn) {
    const std::size_t o0 = static_cast<std::size_t>(e.out[0]);
    const std::size_t reads =
        static_cast<std::size_t>(e.out[1]) * e.out[2] * e.kernel[0] * e.kernel[1] * e.kernel[2];
    const std::size_t grain =
        std::max<std::size_t>(1, kPoolGrainElements / std::max<std::size_t>(1, reads));
    parallel_for(planes * o0, grain, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i)
            fn(i / o0, static_cast<int>(i % o0));
    });
}

// The input positions a window of one axis reads: ``lo``, then every ``step``-th, below ``hi``.
struct Span {
    int lo;
    int hi;
    int step;
};

inline Span window_span(const PoolExtents& e, int axis, int o) {
    const int start = o * e.stride[axis] - e.pad[axis];
    const int step = e.dilation[axis];
    const int first = start < 0 ? start + (-start + step - 1) / step * step : start;
    return {first, std::min(start + step * (e.kernel[axis] - 1) + 1, e.in[axis]), step};
}

}  // namespace

PoolExtents pool_extents(int n,
                         const int* in,
                         const int* out,
                         const int* kernel,
                         const int* stride,
                         const int* pad,
                         const int* dilation) {
    PoolExtents e;
    for (int i = 0; i < n; ++i) {
        const int d = 3 - n + i;
        e.in[d] = in[i];
        e.out[d] = out[i];
        e.kernel[d] = kernel[i];
        e.stride[d] = stride[i];
        e.pad[d] = pad[i];
        if (dilation != nullptr)
            e.dilation[d] = dilation[i];
    }
    return e;
}

// NaN wins the pooling window, exactly as it does in ``max``: ``best`` starting at -infinity
// and losing every comparison to a NaN pooled an all-NaN window to -inf, a value no element
// of the input had.
template <class T>
void max_pool_forward(
    const T* x, T* y, std::int32_t* argmax, std::size_t planes, const PoolExtents& e) {
    const std::size_t in_plane = static_cast<std::size_t>(e.in[0]) * e.in[1] * e.in[2];
    const std::size_t row = static_cast<std::size_t>(e.out[1]) * e.out[2];
    for_each_pool_row(planes, e, [&](std::size_t plane, int o0) {
        const T* xb = x + plane * in_plane;
        const std::size_t base = (plane * e.out[0] + o0) * row;
        const Span s0 = window_span(e, 0, o0);
        for (int o1 = 0; o1 < e.out[1]; ++o1) {
            const Span s1 = window_span(e, 1, o1);
            for (int o2 = 0; o2 < e.out[2]; ++o2) {
                const Span s2 = window_span(e, 2, o2);
                // What a window with no input element holds.
                T best = std::numeric_limits<T>::has_infinity ? -std::numeric_limits<T>::infinity()
                                                              : std::numeric_limits<T>::lowest();
                int best_idx = -1;
                for (int i0 = s0.lo; i0 < s0.hi; i0 += s0.step)
                    for (int i1 = s1.lo; i1 < s1.hi; i1 += s1.step) {
                        const int line = (i0 * e.in[1] + i1) * e.in[2];
                        for (int i2 = s2.lo; i2 < s2.hi; i2 += s2.step)
                            update_max_pool_best(xb[line + i2], line + i2, best, best_idx);
                    }
                const std::size_t at = base + static_cast<std::size_t>(o1) * e.out[2] + o2;
                y[at] = best;
                argmax[at] = best_idx;
            }
        }
    });
}

template <class T>
void avg_pool_forward(
    const T* x, T* y, std::size_t planes, const PoolExtents& e, bool count_include_pad) {
    const std::size_t in_plane = static_cast<std::size_t>(e.in[0]) * e.in[1] * e.in[2];
    const std::size_t row = static_cast<std::size_t>(e.out[1]) * e.out[2];
    const auto span_of = [&](int axis, int o) {
        return avg_pool_span(o, e.in[axis], e.kernel[axis], e.stride[axis], e.pad[axis],
                             count_include_pad);
    };
    for_each_pool_row(planes, e, [&](std::size_t plane, int o0) {
        const T* xb = x + plane * in_plane;
        const std::size_t base = (plane * e.out[0] + o0) * row;
        const Span s0 = window_span(e, 0, o0);
        for (int o1 = 0; o1 < e.out[1]; ++o1) {
            const Span s1 = window_span(e, 1, o1);
            for (int o2 = 0; o2 < e.out[2]; ++o2) {
                const Span s2 = window_span(e, 2, o2);
                T sum = T{};
                for (int i0 = s0.lo; i0 < s0.hi; i0 += s0.step)
                    for (int i1 = s1.lo; i1 < s1.hi; i1 += s1.step) {
                        const int line = (i0 * e.in[1] + i1) * e.in[2];
                        for (int i2 = s2.lo; i2 < s2.hi; i2 += s2.step)
                            sum += xb[line + i2];
                    }
                const int denom = span_of(0, o0) * span_of(1, o1) * span_of(2, o2);
                y[base + static_cast<std::size_t>(o1) * e.out[2] + o2] =
                    denom > 0 ? sum / static_cast<T>(denom) : T{};
            }
        }
    });
}

template void
max_pool_forward<float>(const float*, float*, std::int32_t*, std::size_t, const PoolExtents&);
template void
max_pool_forward<double>(const double*, double*, std::int32_t*, std::size_t, const PoolExtents&);
template void max_pool_forward<std::int64_t>(
    const std::int64_t*, std::int64_t*, std::int32_t*, std::size_t, const PoolExtents&);
template void avg_pool_forward<float>(const float*, float*, std::size_t, const PoolExtents&, bool);
template void
avg_pool_forward<double>(const double*, double*, std::size_t, const PoolExtents&, bool);

namespace {

namespace sliding_max_detail {

inline void
vswmax(const float* a, vDSP_Stride ia, float* c, vDSP_Stride ic, vDSP_Length n, vDSP_Length k) {
    vDSP_vswmax(a, ia, c, ic, n, k);
}
inline void
vswmax(const double* a, vDSP_Stride ia, double* c, vDSP_Stride ic, vDSP_Length n, vDSP_Length k) {
    vDSP_vswmaxD(a, ia, c, ic, n, k);
}

// Elements a plane's two passes read before the plane is worth another core.
inline constexpr std::size_t kGrainElements = 16384;

}  // namespace sliding_max_detail

// ``planes`` planes of ``h x w`` from ``src`` into ``dst`` (both contiguous).
}  // namespace

template <class T>
void square_window_max(
    const T* src, T* dst, std::size_t planes, std::size_t h, std::size_t w, std::size_t k) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    const std::size_t numel = h * w;
    if (planes == 0 || numel == 0)
        return;
    // The window reads ``k / 2`` elements before the plane and ``k - 1 - k / 2`` after it.
    const std::size_t pad = k / 2;
    const std::size_t ph = h + k - 1;
    const std::size_t pw = w + k - 1;
    const std::size_t scratch = ph * pw + ph * w;
    const std::size_t grain = std::max<std::size_t>(1, sliding_max_detail::kGrainElements / numel);
    std::vector<T> buffers(parallel_chunk_count(planes, grain) * scratch);
    parallel_for(planes, grain, [&](std::size_t chunk, std::size_t begin, std::size_t end) {
        T* padded = buffers.data() + chunk * scratch;
        T* rows = padded + ph * pw;
        for (std::size_t p = begin; p < end; ++p) {
            std::fill(padded, padded + ph * pw, T{0});
            for (std::size_t y = 0; y < h; ++y)
                std::copy_n(src + p * numel + y * w, w, padded + (y + pad) * pw + pad);
            for (std::size_t y = 0; y < ph; ++y)
                sliding_max_detail::vswmax(padded + y * pw, 1, rows + y * w, 1, w, k);
            for (std::size_t x = 0; x < w; ++x)
                sliding_max_detail::vswmax(rows + x, static_cast<vDSP_Stride>(w),
                                           dst + p * numel + x, static_cast<vDSP_Stride>(w), h, k);
        }
    });
}

template void
square_window_max<float>(const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t);
template void square_window_max<double>(
    const double*, double*, std::size_t, std::size_t, std::size_t, std::size_t);

}  // namespace lucid::backend::cpu
