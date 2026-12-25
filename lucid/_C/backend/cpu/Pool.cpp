// lucid/_C/backend/cpu/Pool.cpp
//
// Implements the 1-D, 2-D, and 3-D MaxPool and AvgPool kernels, each a template over the
// element type, run as a 3-D pool with unit leading axes where needed.
//
// Every kernel runs in parallel and writes each output element from one task only, adding
// into it in an order fixed by the geometry, so no result depends on the core count.
//
// MaxPool forward scans the receptive field of each output position and
// records the flat spatial index of the winner in argmax[].  Padding regions
// are excluded from consideration.  The backward scatter-adds g[o] to
// dx[argmax[o]], one plane per task.
//
// AvgPool forward sums the receptive field and divides by the window's divisor
// (see avg_pool_span).  The backward gathers into each input line the quotients
// of the outputs whose windows cover it, one line per task.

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

// Largest window (in taps) whose winner is picked by selects.  Which element wins a small
// window is unpredictable and a select never misses; in a large one a new winner is rare, and
// a predicted branch beats the select's dependency chain.
constexpr int kSelectTaps = 9;

// Takes ``v`` when it beats ``best``: larger, or the first NaN.
template <bool kSelect, typename T>
inline void update_max_pool_best(T v, int idx, T& best, int& best_idx) {
    if constexpr (kSelect) {
        const bool take = (v > best) | ((v != v) & (best == best));
        best = take ? v : best;
        best_idx = take ? idx : best_idx;
    } else if (v > best || (v != v && best == best)) {
        best = v;
        best_idx = idx;
    }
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

// Elements a pooling loop touches before a slice of its work is worth another core.
constexpr std::size_t kPoolGrainElements = 16384;

// Units of ``elements`` touched elements each that make one chunk.
inline std::size_t pool_grain(std::size_t elements) {
    return std::max<std::size_t>(1, kPoolGrainElements / std::max<std::size_t>(1, elements));
}

// Run ``fn(plane, first output coordinate)`` over every row slice of every plane, in parallel.
template <class F>
void for_each_pool_row(std::size_t planes, const PoolExtents& e, F&& fn) {
    const std::size_t o0 = static_cast<std::size_t>(e.out[0]);
    const std::size_t reads =
        static_cast<std::size_t>(e.out[1]) * e.out[2] * e.kernel[0] * e.kernel[1] * e.kernel[2];
    parallel_for(planes * o0, pool_grain(reads), [&](std::size_t begin, std::size_t end) {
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

// The output positions whose plain window along one axis reads input position ``i``:
// ``[lo, hi)``, empty where the stride skips it.
inline Span covering_span(const PoolExtents& e, int axis, int i) {
    const int reach = i + e.pad[axis];
    const int before = reach - e.kernel[axis] + 1;
    const int stride = e.stride[axis];
    return {before > 0 ? (before + stride - 1) / stride : 0,
            std::min(reach / stride + 1, e.out[axis]), 1};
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
    const auto pool = [&]<bool kSelect>(std::bool_constant<kSelect>) {
        for_each_pool_row(planes, e, [&](std::size_t plane, int o0) {
            const T* xb = x + plane * in_plane;
            const std::size_t base = (plane * e.out[0] + o0) * row;
            const Span s0 = window_span(e, 0, o0);
            for (int o1 = 0; o1 < e.out[1]; ++o1) {
                const Span s1 = window_span(e, 1, o1);
                for (int o2 = 0; o2 < e.out[2]; ++o2) {
                    const Span s2 = window_span(e, 2, o2);
                    // What a window with no input element holds.
                    T best = std::numeric_limits<T>::has_infinity
                                 ? -std::numeric_limits<T>::infinity()
                                 : std::numeric_limits<T>::lowest();
                    int best_idx = -1;
                    // A window with elements starts from its first, so that a window of -inf
                    // only still names one.
                    if (s0.lo < s0.hi && s1.lo < s1.hi && s2.lo < s2.hi) {
                        best_idx = (s0.lo * e.in[1] + s1.lo) * e.in[2] + s2.lo;
                        best = xb[best_idx];
                    }
                    for (int i0 = s0.lo; i0 < s0.hi; i0 += s0.step)
                        for (int i1 = s1.lo; i1 < s1.hi; i1 += s1.step) {
                            const int line = (i0 * e.in[1] + i1) * e.in[2];
                            for (int i2 = s2.lo; i2 < s2.hi; i2 += s2.step)
                                update_max_pool_best<kSelect>(xb[line + i2], line + i2, best,
                                                              best_idx);
                        }
                    const std::size_t at = base + static_cast<std::size_t>(o1) * e.out[2] + o2;
                    y[at] = best;
                    argmax[at] = best_idx;
                }
            }
        });
    };
    if (e.kernel[0] * e.kernel[1] * e.kernel[2] <= kSelectTaps)
        pool(std::true_type{});
    else
        pool(std::false_type{});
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

template <class T>
void max_pool_backward(
    const T* g, const std::int32_t* argmax, T* dx, std::size_t planes, const PoolExtents& e) {
    const std::size_t in_plane = static_cast<std::size_t>(e.in[0]) * e.in[1] * e.in[2];
    const std::size_t out_plane = static_cast<std::size_t>(e.out[0]) * e.out[1] * e.out[2];
    // Overlapping windows of one plane may share a winner, so a plane is not split.
    parallel_for(planes, pool_grain(in_plane + out_plane), [&](std::size_t begin, std::size_t end) {
        for (std::size_t plane = begin; plane < end; ++plane) {
            const T* gb = g + plane * out_plane;
            const std::int32_t* ab = argmax + plane * out_plane;
            T* dxb = dx + plane * in_plane;
            std::fill_n(dxb, in_plane, T{});
            for (std::size_t o = 0; o < out_plane; ++o)
                if (ab[o] >= 0)
                    dxb[ab[o]] += gb[o];
        }
    });
}

template <class T>
void avg_pool_backward(
    const T* g, T* dx, std::size_t planes, const PoolExtents& e, bool count_include_pad) {
    const std::size_t lines = static_cast<std::size_t>(e.in[0]) * e.in[1];
    const std::size_t in_plane = lines * e.in[2];
    const std::size_t out_plane = static_cast<std::size_t>(e.out[0]) * e.out[1] * e.out[2];
    const auto span_of = [&](int axis, int o) {
        return avg_pool_span(o, e.in[axis], e.kernel[axis], e.stride[axis], e.pad[axis],
                             count_include_pad);
    };
    // The innermost axis is the same for every line: its windows and divisor factors.
    struct Tap {
        Span reads;
        int divisor;
    };
    std::vector<Tap> taps(static_cast<std::size_t>(e.out[2]));
    for (int o2 = 0; o2 < e.out[2]; ++o2)
        taps[o2] = {window_span(e, 2, o2), span_of(2, o2)};
    const std::size_t covers =
        static_cast<std::size_t>((e.kernel[0] + e.stride[0] - 1) / e.stride[0]) *
        ((e.kernel[1] + e.stride[1] - 1) / e.stride[1]);
    const std::size_t touched = e.in[2] + covers * e.out[2] * e.kernel[2];
    parallel_for(planes * lines, pool_grain(touched), [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const std::size_t plane = i / lines;
            const std::size_t line = i % lines;
            const Span c0 = covering_span(e, 0, static_cast<int>(line / e.in[1]));
            const Span c1 = covering_span(e, 1, static_cast<int>(line % e.in[1]));
            const T* gb = g + plane * out_plane;
            T* row = dx + plane * in_plane + line * e.in[2];
            std::fill_n(row, e.in[2], T{});
            // Outputs in row-major order: each element takes its terms in the order a
            // scatter over the outputs would add them.
            for (int o0 = c0.lo; o0 < c0.hi; ++o0) {
                const int d0 = span_of(0, o0);
                for (int o1 = c1.lo; o1 < c1.hi; ++o1) {
                    const int d01 = d0 * span_of(1, o1);
                    const T* gr = gb + (static_cast<std::size_t>(o0) * e.out[1] + o1) * e.out[2];
                    for (int o2 = 0; o2 < e.out[2]; ++o2) {
                        const Tap& tap = taps[o2];
                        const int denom = d01 * tap.divisor;
                        if (denom <= 0)
                            continue;
                        const T share = gr[o2] / static_cast<T>(denom);
                        for (int i2 = tap.reads.lo; i2 < tap.reads.hi; ++i2)
                            row[i2] += share;
                    }
                }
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
template void max_pool_backward<float>(
    const float*, const std::int32_t*, float*, std::size_t, const PoolExtents&);
template void max_pool_backward<double>(
    const double*, const std::int32_t*, double*, std::size_t, const PoolExtents&);
template void avg_pool_backward<float>(const float*, float*, std::size_t, const PoolExtents&, bool);
template void
avg_pool_backward<double>(const double*, double*, std::size_t, const PoolExtents&, bool);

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
