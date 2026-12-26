// lucid/_C/backend/gpu/SdpaCompute.h
//
// The computations of GpuBackend's SDPA methods.  Each is handed to
// ``compute_widened``, so that half operands are computed in float32.
#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

#include "MlxBridge.h"

namespace lucid::gpu {

// W = softmax(s·QKᵀ + M) and W·V from ``{q, k, v[, mask]}``.  The mask is
// added when ``additive``, else it keeps (true = attend) where given.
inline std::vector<::mlx::core::array>
sdpa_dense(const std::vector<::mlx::core::array>& in, double scale, bool additive, bool is_causal) {
    const auto wdt = in[0].dtype();
    auto scores = ::mlx::core::multiply(
        ::mlx::core::matmul(in[0], ::mlx::core::swapaxes(in[1], -2, -1)), mlx_scalar(scale, wdt));
    auto neg_inf = mlx_scalar(-std::numeric_limits<double>::infinity(), wdt);
    if (additive) {
        scores = ::mlx::core::add(scores, in[3]);
    } else if (is_causal) {
        // Bottom-right aligned causal mask (lower-triangular when Lq == Lk):
        // keep key j for query i iff j <= i + (Lk - Lq).
        const int Lq = scores.shape(-2);
        const int Lk = scores.shape(-1);
        auto rows =
            ::mlx::core::reshape(::mlx::core::arange(static_cast<double>(Lq), wdt), {Lq, 1});
        auto cols =
            ::mlx::core::reshape(::mlx::core::arange(static_cast<double>(Lk), wdt), {1, Lk});
        auto offset = mlx_scalar(static_cast<double>(Lk - Lq), wdt);
        scores = ::mlx::core::where(::mlx::core::less_equal(cols, ::mlx::core::add(rows, offset)),
                                    scores, neg_inf);
    } else if (in.size() > 3) {  // bool keep-mask
        scores = ::mlx::core::where(in[3], scores, neg_inf);
    }
    auto weights = ::mlx::core::softmax(scores, std::vector<int>{-1}, true);
    auto output = ::mlx::core::matmul(weights, in[2]);
    return {std::move(weights), std::move(output)};
}

// ``{dQ, dK, dV, dM}`` from ``{G, q, k, v, W}``, the closed-form softmax
// attention VJP on the weights the forward saved.  W already encodes the
// mask, so this is mask-agnostic.
inline std::vector<::mlx::core::array>
sdpa_vjp_from_weights(const std::vector<::mlx::core::array>& in, double scale, bool additive) {
    const ::mlx::core::array &G = in[0], &Q = in[1], &K = in[2], &V = in[3], &W = in[4];
    const auto wdt = G.dtype();
    auto scale_arr = mlx_scalar(scale, wdt);

    auto dV = ::mlx::core::matmul(::mlx::core::swapaxes(W, -2, -1), G);

    auto dW = ::mlx::core::matmul(G, ::mlx::core::swapaxes(V, -2, -1));
    auto sum_wdw = ::mlx::core::sum(::mlx::core::multiply(W, dW), std::vector<int>{-1}, true);
    auto dscores = ::mlx::core::multiply(W, ::mlx::core::subtract(dW, sum_wdw));

    auto dQ = ::mlx::core::multiply(scale_arr, ::mlx::core::matmul(dscores, K));
    auto dK = ::mlx::core::multiply(scale_arr,
                                    ::mlx::core::matmul(::mlx::core::swapaxes(dscores, -2, -1), Q));

    // S = QK^T·s + M ⇒ dL/dM == dL/dS, which ``dscores`` already is.  The
    // slot is always emitted so the vector matches the node's edge count;
    // the engine drops it when the mask edge is null.
    auto dM = additive ? std::move(dscores) : ::mlx::core::zeros({1}, wdt);
    return {std::move(dQ), std::move(dK), std::move(dV), std::move(dM)};
}

// ``{dQ, dK, dV, dM}`` from ``{G, q, k, v[, mask]}`` through the VJP of the
// fused kernel.
inline std::vector<::mlx::core::array> sdpa_vjp_fused(const std::vector<::mlx::core::array>& in,
                                                      float scale,
                                                      const std::string& mask_mode,
                                                      bool additive) {
    // An additive mask is differentiable, so it has to enter the VJP as an
    // *input* rather than a closure capture — captured, MLX has nothing to
    // return a cotangent for and the bias table silently never trains.  A
    // bool keep-mask is captured.
    std::vector<::mlx::core::array> primals(in.begin() + 1, in.begin() + 4);
    std::optional<::mlx::core::array> keep_mask;
    if (additive)
        primals.push_back(in[4]);
    else if (in.size() > 4)
        keep_mask = in[4];
    auto fwd = [scale, &mask_mode, &keep_mask](
                   const std::vector<::mlx::core::array>& p) -> std::vector<::mlx::core::array> {
        return {::mlx::core::fast::scaled_dot_product_attention(
            p[0], p[1], p[2], scale, mask_mode,
            p.size() > 3 ? std::optional<::mlx::core::array>{p[3]} : keep_mask)};
    };
    auto grads = ::mlx::core::vjp(fwd, primals, {in[0]}).second;
    if (!additive)
        grads.push_back(::mlx::core::zeros({1}, in[0].dtype()));
    return grads;
}

}  // namespace lucid::gpu
