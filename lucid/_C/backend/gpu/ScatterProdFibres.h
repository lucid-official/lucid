// lucid/_C/backend/gpu/ScatterProdFibres.h
//
// ``scatter_prod`` of complex64 and int64 on Metal, as a deterministic fibre kernel
// (LCD-1138, LCD-1185).
//
// MLX's scatter kernels have neither a complex64 nor an int64 form.  A complex product
// cannot be split into float parts the way a sum can: ``(a + bj)(c + dj)`` mixes the lanes.
// A 64-bit product cannot be split into 32-bit passes, and Metal has no 64-bit atomics.
// So the product is its own kernel, and it follows the CPU's loop instead of MLX's
// atomics: one thread owns one fibre ``(pre, :, post)`` of the base and walks that fibre's
// updates in index order, ``held = held * update``.
//
//   * The same updates reach the same position in the same order on every run
//     and on both streams, so a complex collision multiplies as ``((base * s0) * s1) * s2``
//     as the CPU kernel (``cpu/ScatterReduce.h``) and the reference do.  An
//     atomic scatter multiplies in whatever order the threads arrive, which
//     rounds differently for a different launch.
//   * No two threads write the same element: fibres do not overlap.  The work
//     is that of the CPU loop (one update per index entry plus one pass over
//     the base), spread over ``pre * post`` threads.  A single-fibre scatter
//     (a 1-d tensor) runs on one thread: correct, and the reason a very long
//     product-scatter of these two dtypes should not expect GPU throughput.
//   * The complex product is the plain formula, ``(a c - b d) + (a d + b c) j``, with no
//     special-value recovery: the same one ``complex_mul`` in ``cpu/ComplexArith.h``
//     and the reference compute.  An infinity times a zero is NaN in both lanes
//     and stays so.  MLX compiles custom kernels without fast-math, so the
//     infinities and NaNs of the operands reach the arithmetic.  An int64 product
//     wraps modulo 2^64 (multiplied as ``ulong``, so the wrap is defined).
//   * An update whose ``ok`` flag is false (policy B: an out-of-range index,
//     ``AxisIndex.h``) is skipped, not multiplied by 1: ``inf * 0`` would
//     otherwise turn an infinite held lane into NaN.
//
// The index and its ``ok`` flags are what ``gpu_axis_index`` made of the
// caller's index, so the kernel never sees a position outside the fibre.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "../../core/ErrorBuilder.h"

namespace lucid {
namespace backend {

namespace scatter_prod_detail {

namespace mx = ::mlx::core;

// ``base`` is ``(pre, E, post)``; ``idx``, ``ok`` and ``upd`` are ``(pre, K, post)``.
// Thread ``(post, pre)`` copies its fibre of ``base`` into ``out``, then applies
// its ``K`` updates in order.  ``IdxT`` is whatever integer width the safe index
// has (a template constant, so MLX compiles one kernel per width and element type); ``ok``
// is bool.
inline constexpr const char* kSource = R"(
    uint post = thread_position_in_grid.x;
    uint pre = thread_position_in_grid.y;
    size_t Post = threads_per_grid.x;
    size_t E = static_cast<size_t>(base_shape[1]);
    size_t K = static_cast<size_t>(upd_shape[1]);
    size_t b0 = static_cast<size_t>(pre) * E * Post + post;
    size_t i0 = static_cast<size_t>(pre) * K * Post + post;
    for (size_t e = 0; e < E; ++e)
        out[b0 + e * Post] = base[b0 + e * Post];
    for (size_t k = 0; k < K; ++k) {
        size_t i = i0 + k * Post;
        if (!ok[i])
            continue;
        IdxT raw = idx[i];
        size_t at = b0 + static_cast<size_t>(raw) * Post;
        out[at] = lucid_fibre_mul(out[at], upd[i]);
    }
)";

// The two element products, overloaded on the kernel's operand type.
inline constexpr const char* kHeader = R"(
    inline complex64_t lucid_fibre_mul(complex64_t x, complex64_t y) {
        float a = x.real, b = x.imag, c = y.real, d = y.imag;
        return complex64_t(a * c - b * d, a * d + b * c);
    }
    inline long lucid_fibre_mul(long x, long y) {
        return static_cast<long>(static_cast<ulong>(x) * static_cast<ulong>(y));
    }
)";

inline const mx::fast::CustomKernelFunction& kernel() {
    static const auto fn = mx::fast::metal_kernel(
        "lucid_scatter_prod_fibres", {"base", "idx", "ok", "upd"}, {"out"}, kSource, kHeader);
    return fn;
}

}  // namespace scatter_prod_detail

// ``base`` ``(pre, E, post)`` with every update of ``upd`` ``(pre, K, post)`` multiplied into
// the position ``idx`` names along the middle axis, in order, where ``ok`` holds.  ``idx`` lies
// in ``[0, E)`` wherever ``ok`` is true.
inline ::mlx::core::array scatter_prod_fibres(const ::mlx::core::array& base,
                                              const ::mlx::core::array& idx,
                                              const ::mlx::core::array& ok,
                                              const ::mlx::core::array& upd) {
    namespace mx = ::mlx::core;
    const int pre = base.shape(0);
    const int post = base.shape(2);
    constexpr int kThreads = 256;
    const int tx = std::min(post, kThreads);
    const int ty = std::max(1, std::min(pre, kThreads / tx));
    return scatter_prod_detail::kernel()(
        {base, idx, ok, upd}, {base.shape()}, {base.dtype()}, {post, pre, 1}, {tx, ty, 1},
        {{"IdxT", idx.dtype()}, {"T", base.dtype()}}, std::nullopt, false, {})[0];
}

// The axis form: ``base`` and ``upd`` / ``idx`` / ``ok`` agree on every axis but ``d``, where
// the base has ``E`` positions and the others ``K`` updates (``scatter_on_index_corner`` makes
// them agree).  They are read as ``(pre, ., post)`` around ``d``.
inline ::mlx::core::array scatter_prod_axis(const ::mlx::core::array& base,
                                            const ::mlx::core::array& idx,
                                            const ::mlx::core::array& ok,
                                            const ::mlx::core::array& upd,
                                            int d) {
    namespace mx = ::mlx::core;
    std::int64_t pre = 1;
    std::int64_t post = 1;
    for (int a = 0; a < d; ++a)
        pre *= base.shape(a);
    for (int a = d + 1; a < static_cast<int>(base.ndim()); ++a)
        post *= base.shape(a);
    constexpr std::int64_t kLimit = std::numeric_limits<int>::max();
    if (pre > kLimit || post > kLimit)
        ErrorBuilder("scatter_prod")
            .not_implemented("product over more than 2^31 fibres on one side of the axis");
    const int p = static_cast<int>(pre);
    const int q = static_cast<int>(post);
    const mx::Shape base3{p, base.shape(d), q};
    const mx::Shape upd3{p, idx.shape(d), q};
    auto out = scatter_prod_fibres(mx::reshape(base, base3), mx::reshape(idx, upd3),
                                   mx::reshape(ok, upd3), mx::reshape(upd, upd3));
    return mx::reshape(out, base.shape());
}

}  // namespace backend
}  // namespace lucid
