// lucid/_C/backend/gpu/SdpaHeadDim.h
//
// MLX's fused attention, reached at every head dim up to 128.
//
// MLX 0.32.3's fast::scaled_dot_product_attention has a fused kernel for
// more than 8 queries only at head dims 64, 72, 80, 96 and 128, and only
// when q and v share the width.  At any other width it silently runs its
// unfused fallback (q·kᵀ, softmax, ·v), which holds the (B, H, Lq, Lk)
// float scores: 17.3 MB above the inputs at B·H = 4, L = 1024, D = 16, for
// a 0.26 MB output (LCD-496).
//
// Zero columns leave q·kᵀ, and so the softmax, unchanged, and give zero
// output columns.  So padding q, k and v to the next fused width and
// slicing the output back is exact: bit for bit the fused kernel run on
// operands padded by hand.  The scale is the caller's, set from the
// unpadded width.
//
// The padded copies of q, k, v and the output hold 2·(Lq + Lk)·width
// elements per head.  Padding is taken once the scores it avoids are at
// least twice that.  Below the cutoff the scores are under
// 4·(Lq + Lk)·width, so the forward's extra memory is linear in the
// lengths on both sides of it.  Short calls also stay unfused because
// there the fallback's matmuls win: on an M1 Pro, padded to 64 in float32,
// a non-causal call at L = 256 was 1.2-1.3x slower and at the cutoff
// (L = 8·width) within 10%, while causal ran 0.4-0.6x from the cutoff on.
// Padded to 128, float32 non-causal stays 1.3-1.9x slower at every length:
// MLX's float32 kernel at that width is slow, and it fuses a native 128
// the same way (LCD-498).  The cutoff also implies MLX's own condition of
// more than 8 queries.
//
// Half operands: only the fused kernel accumulates them in float32.  The
// unfused fallback holds the scores in half — inaccurate, and in float16
// infinite past 65504, so the output is NaN — so a half call the fused
// kernel does not take is computed in float32 and narrowed (LCD-1257).
// ``sdpa_runs_fused`` says which calls MLX fuses; it has to be checked
// against MLX again whenever the pinned version moves.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "HalfAccumulation.h"
#include "SdpaCompute.h"

namespace lucid::gpu {

// The smallest fused head dim holding both q's and v's width, or 0.
inline int sdpa_fused_width(int dq, int dv) {
    constexpr std::array<int, 5> kFused{64, 72, 80, 96, 128};
    const int need = std::max(dq, dv);
    for (int w : kFused)
        if (w >= need)
            return w;
    return 0;
}

// has_fused_kernel()'s full attention kernel, more than 8 queries.
inline bool sdpa_full_kernel_fused(std::int64_t lq, std::int64_t lk, int dq, int dv, bool causal) {
    constexpr std::array<int, 5> kDims{64, 72, 80, 96, 128};
    if (causal && lq > lk)
        return false;
    // At 256 only a long causal self-attention is fused on every chip.
    if (dq == 256)
        return dv == 256 && causal && lq >= 2048 && lq == lk;
    if (dq == 96 && dv == 64)
        return true;
    return dq == dv && std::ranges::find(kDims, dq) != kDims.end();
}

// has_fused_kernel()'s vector kernel, at most 8 queries.  It has a 192 kernel
// too, but use_fallback() prefers the unfused path for it.
inline bool sdpa_vector_kernel_fused(
    std::int64_t lq, std::int64_t lk, int dq, int dv, std::int64_t gqa, bool arr_mask) {
    constexpr std::array<int, 4> kDims{64, 96, 128, 256};
    if (lq > lk || lq * gqa > 32)
        return false;
    if (dq != dv)
        return (dq == 96 && dv == 64) || (dq == 192 && dv == 128);
    if (dq == 512)
        return lq == 1 && gqa == 8 && !arr_mask && lk >= 1024 &&
               std::getenv("MLX_SDPA_D512_MIN_KL") == nullptr;
    return std::ranges::find(kDims, dq) != kDims.end();
}

// Whether MLX takes its fused kernel for this call: has_fused_kernel() and
// ScaledDotProductAttention::use_fallback() of
// mlx/backend/metal/scaled_dot_product_attention.cpp at tag v0.32.3.  Where
// that depends on the chip (NAX) or an environment override the answer is
// "no": a wrong "yes" lets a float16 call overflow to NaN, a wrong "no" only
// costs the float32 scores' memory.
inline bool sdpa_runs_fused(std::int64_t lq,
                            std::int64_t lk,
                            int dq,
                            int dv,
                            std::int64_t gqa,
                            bool causal,
                            bool arr_mask,
                            bool training) {
    if (training)
        return false;
    return lq > 8 ? sdpa_full_kernel_fused(lq, lk, dq, dv, causal)
                  : sdpa_vector_kernel_fused(lq, lk, dq, dv, gqa, arr_mask);
}

inline ::mlx::core::array sdpa_fused(const ::mlx::core::array& q,
                                     const ::mlx::core::array& k,
                                     const ::mlx::core::array& v,
                                     float scale,
                                     const std::string& mask_mode,
                                     const std::optional<::mlx::core::array>& mask) {
    namespace mx = ::mlx::core;
    const std::int64_t lq = q.shape(-2);
    const std::int64_t lk = k.shape(-2);
    const int dv = v.shape(-1);
    const int width = sdpa_fused_width(q.shape(-1), dv);
    const bool pad =
        width != 0 && (q.shape(-1) != width || dv != width) && lq * lk >= 4 * (lq + lk) * width;
    const int run_dq = pad ? width : q.shape(-1);
    const int run_dv = pad ? width : dv;
    const bool causal = mask_mode == "causal";
    // Lucid runs this outside MLX's grad tracing, so never as ``training``.
    if (backend::is_half(q.dtype()) &&
        !sdpa_runs_fused(lq, lk, run_dq, run_dv, q.shape(1) / k.shape(1), causal, mask.has_value(),
                         /*training=*/false)) {
        std::vector<mx::array> ins{q, k, v};
        if (mask)
            ins.push_back(*mask);
        return backend::compute_widened(
            std::move(ins), q.dtype(),
            [&](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {sdpa_fused(in[0], in[1], in[2], scale, mask_mode,
                                   in.size() > 3 ? std::optional<mx::array>{in[3]} : std::nullopt)};
            })[0];
    }
    if (!pad)
        return mx::fast::scaled_dot_product_attention(q, k, v, scale, mask_mode, mask);

    auto widen = [width](const mx::array& a) {
        return mx::pad(a, {static_cast<int>(a.ndim()) - 1}, {0}, {width - a.shape(-1)});
    };
    auto out = mx::fast::scaled_dot_product_attention(widen(q), widen(k), widen(v), scale,
                                                      mask_mode, mask);
    mx::Shape stop = out.shape();
    stop.back() = dv;
    return mx::contiguous(mx::slice(out, mx::Shape(out.ndim(), 0), std::move(stop)));
}

}  // namespace lucid::gpu
