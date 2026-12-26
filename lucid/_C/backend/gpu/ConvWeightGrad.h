// lucid/_C/backend/gpu/ConvWeightGrad.h
//
// A convolution's weight gradient as one matrix product (LCD-1141).
//
// MLX's own weight gradient is a convolution of the input with the output
// gradient, the batch moved into the channel slot: the gradient's whole
// spatial extent becomes the kernel.  Its implicit GEMM then reduces over
// ``B * prod(O)`` values to fill an output of only ``Cout * Cin * prod(K)``
// elements, which is a handful of threadgroups each running one very long
// serial loop.  At the ResNet stem (B = 16: 200704 reduced values, 9408
// outputs) that is 11.4 ms against the reference's 2.3, and at a 3x3 layer
// over 56x56 maps 2.8 ms against 0.76.  Metal's matmul splits such a product
// along the reduction, so the same sum written as a matmul runs the whole GPU:
//
//     dW[co, (k, ci)] = sum over (b, o) of g[b, o, co] * patch[b, o, (k, ci)]
//
// ``patch`` is the im2col matrix of the input, a strided view of the padded
// channels-last input that one copy lays out, and ``g`` channels-last is the
// other operand, so ``dW = gᵀ · patch`` is a single GEMM.  Stride, padding
// and dilation only change the strides of that view; one to three spatial
// dimensions go through the same code.
//
// Where MLX's own kernel is still faster it is left alone.  Measured on an
// M1 Pro (batch 16, float32, fastest of nine runs), the matrix product gained
//   * 1x1, stride 2:                                  1.6-3.3x
//   * the 7x7 stem and stride-1 kernels whose weight
//     has at most 64k elements (<= 64 x 64 x 3 x 3):  1.2-3.7x (VGG's first
//                                                     3 -> 64 layer: 6.6x)
//   * strided or dilated 3x3 above 8192 reduced
//     values:                                         1.2x (64 -> 128, stride
//                                                     2, 56x56 input); a
//                                                     dilated 3x3 at 28x28
//                                                     4.3x
// and lost, by up to 1.5x, on the stride-1 3x3 and 5x5 layers whose weights are
// larger (128 -> 128 at 28x28, 256 -> 256 at 14x14, 5x5 64 -> 64 at 28x28),
// where the direct convolution already fills the GPU without the im2col
// traffic.  ``conv_weight_grad_prefers_gemm`` encodes that boundary; the Mac
// Studio per-layer table is what ``tools/bench_conv_pool_metal.py`` prints.
//
// The im2col matrix holds ``prod(K)`` copies of the input, so it is built a
// slice of the batch at a time: no slice holds more than ``kColsBudgetBytes``,
// and the slices' products are summed (in float32 when the operands are half).
// A single sample whose matrix would pass ``kMaxSampleColsBytes`` keeps the
// direct convolution.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/ops.h>

#include "IntConv.h"  // the conv family's integer forward

namespace lucid::gpu {

// The most one product's im2col matrix may hold; a larger batch is split.
inline constexpr std::int64_t kColsBudgetBytes = std::int64_t{256} << 20;

// One sample's im2col matrix past this is not built at all.
inline constexpr std::int64_t kMaxSampleColsBytes = std::int64_t{1} << 30;

// Below this many reduced values (``B * prod(O)``) the direct convolution is
// as fast, and the matrix product's extra kernels are not worth their launch.
inline constexpr std::int64_t kMinReduction = 8192;

// Up to this many weight elements the direct convolution cannot fill the GPU.
inline constexpr std::int64_t kMaxDirectOutput = 65536;

// Whether the matrix product beats the direct convolution for a weight
// gradient with this many reduced values, weight elements and kernel taps.
// ``unit_step`` is true when every stride and dilation is 1, the one case in
// which MLX's convolution runs its fast kernel.
inline bool conv_weight_grad_prefers_gemm(std::int64_t reduction,
                                          std::int64_t weight_elems,
                                          std::int64_t k_area,
                                          bool unit_step) noexcept {
    if (k_area == 1)
        return true;
    if (reduction < kMinReduction)
        return false;
    return !unit_step || weight_elems <= kMaxDirectOutput;
}

namespace conv_wgrad_detail {

// ``(B, C, S...)`` -> ``(B, S..., C)``.
inline std::vector<int> channels_last(int n) {
    std::vector<int> perm{0};
    for (int i = 0; i < n; ++i)
        perm.push_back(2 + i);
    perm.push_back(1);
    return perm;
}

inline ::mlx::core::array
batch_rows(const ::mlx::core::array& a, std::int64_t first, std::int64_t last) {
    namespace mx = ::mlx::core;
    mx::Shape begin(a.ndim(), 0);
    mx::Shape end = a.shape();
    begin[0] = static_cast<mx::ShapeElem>(first);
    end[0] = static_cast<mx::ShapeElem>(last);
    return mx::slice(a, std::move(begin), std::move(end));
}

// The input in row-major ``(B, S + 2 * pad..., Cin)`` layout, so the strides
// of the patch view can be written down from its shape.
inline ::mlx::core::array padded_channels_last(const ::mlx::core::array& x,
                                               const std::vector<int>& pad) {
    namespace mx = ::mlx::core;
    mx::array xn = mx::transpose(x, channels_last(static_cast<int>(pad.size())));
    std::vector<std::pair<int, int>> width;
    width.emplace_back(0, 0);
    bool any_pad = false;
    for (const int p : pad) {
        width.emplace_back(p, p);
        any_pad = any_pad || p > 0;
    }
    width.emplace_back(0, 0);
    if (!any_pad)
        return mx::contiguous(xn);
    return mx::pad(xn, width, mx::array(0.0f, xn.dtype()));
}

// ``(B, O..., K..., Cin)``: element (b, o, k, c) is ``xn[b, o * stride + k *
// dilation, c]``, a view of the row-major ``xn`` that one reshape copies out.
inline ::mlx::core::array patch_view(const ::mlx::core::array& xn,
                                     const ::mlx::core::array& g,
                                     const std::vector<int>& kernel,
                                     const std::vector<int>& stride,
                                     const std::vector<int>& dilation) {
    namespace mx = ::mlx::core;
    const int n = static_cast<int>(kernel.size());
    std::vector<std::int64_t> axis_stride(kernel.size());
    std::int64_t run = xn.shape(n + 1);
    for (int i = n - 1; i >= 0; --i) {
        axis_stride[static_cast<std::size_t>(i)] = run;
        run *= xn.shape(1 + i);
    }
    mx::Shape window{xn.shape(0)};
    mx::Strides strides{run};
    const auto append = [&](auto extent, const std::vector<int>& step) {
        for (int i = 0; i < n; ++i) {
            const auto u = static_cast<std::size_t>(i);
            window.push_back(extent(i));
            strides.push_back(static_cast<std::int64_t>(step[u]) * axis_stride[u]);
        }
    };
    append([&](int i) { return g.shape(2 + i); }, stride);
    append([&](int i) { return kernel[static_cast<std::size_t>(i)]; }, dilation);
    window.push_back(xn.shape(n + 1));
    strides.push_back(1);
    return mx::as_strided(xn, std::move(window), std::move(strides), 0);
}

// ``gᵀ · patch`` for one slice of the batch: ``(Cout, prod(K) * Cin)``.
inline ::mlx::core::array chunk_product(const ::mlx::core::array& x,
                                        const ::mlx::core::array& g,
                                        const std::vector<int>& kernel,
                                        const std::vector<int>& stride,
                                        const std::vector<int>& pad,
                                        const std::vector<int>& dilation) {
    namespace mx = ::mlx::core;
    const auto xn = padded_channels_last(x, pad);
    const auto view = patch_view(xn, g, kernel, stride, dilation);
    const mx::ShapeElem rows = static_cast<mx::ShapeElem>(g.size() / g.shape(1));
    const mx::ShapeElem taps_in = static_cast<mx::ShapeElem>(view.size() / rows);
    const auto cols = mx::reshape(view, mx::Shape{rows, taps_in});
    const auto gm = mx::reshape(mx::transpose(g, channels_last(static_cast<int>(kernel.size()))),
                                mx::Shape{rows, g.shape(1)});
    return mx::matmul(mx::transpose(gm, {1, 0}), cols);
}

// How many samples one product may take, or ``nullopt`` when MLX's
// convolution is the better route.
inline std::optional<std::int64_t> batch_step(const ::mlx::core::array& x,
                                              const ::mlx::core::array& g,
                                              const std::vector<int>& kernel,
                                              const std::vector<int>& stride,
                                              const std::vector<int>& dilation) {
    std::int64_t out_area = 1;
    std::int64_t k_area = 1;
    bool unit_step = true;
    for (std::size_t i = 0; i < kernel.size(); ++i) {
        out_area *= g.shape(2 + static_cast<int>(i));
        k_area *= kernel[i];
        unit_step = unit_step && stride[i] == 1 && dilation[i] == 1;
    }
    const std::int64_t batch = x.shape(0);
    const std::int64_t cin = x.shape(1);
    const std::int64_t cout = g.shape(1);
    if (batch * out_area * k_area * cin * cout == 0)
        return std::nullopt;
    if (!conv_weight_grad_prefers_gemm(batch * out_area, cout * cin * k_area, k_area, unit_step))
        return std::nullopt;
    const std::int64_t sample_bytes =
        out_area * k_area * cin * static_cast<std::int64_t>(x.itemsize());
    if (sample_bytes > kMaxSampleColsBytes)
        return std::nullopt;
    return std::min(batch, std::max<std::int64_t>(1, kColsBudgetBytes / sample_bytes));
}

// The sum of ``chunk_product`` over slices of ``step`` samples, in float32
// when there is more than one slice of a half-precision operand.
inline ::mlx::core::array sum_over_batch(const ::mlx::core::array& x,
                                         const ::mlx::core::array& g,
                                         std::int64_t step,
                                         const std::vector<int>& kernel,
                                         const std::vector<int>& stride,
                                         const std::vector<int>& pad,
                                         const std::vector<int>& dilation) {
    namespace mx = ::mlx::core;
    const std::int64_t batch = x.shape(0);
    if (step >= batch)
        return chunk_product(x, g, kernel, stride, pad, dilation);
    const bool half = x.dtype() == mx::float16 || x.dtype() == mx::bfloat16;
    std::optional<mx::array> total;
    for (std::int64_t lo = 0; lo < batch; lo += step) {
        const std::int64_t hi = std::min(batch, lo + step);
        mx::array part = chunk_product(batch_rows(x, lo, hi), batch_rows(g, lo, hi), kernel, stride,
                                       pad, dilation);
        if (half)
            part = mx::astype(part, mx::float32);
        total = total ? mx::add(*total, part) : std::move(part);
    }
    return half ? mx::astype(*total, x.dtype()) : std::move(*total);
}

}  // namespace conv_wgrad_detail

// The weight gradient ``(Cout, Cin, K...)`` of a one-group convolution of
// ``x`` ``(B, Cin, S...)`` whose output gradient is ``g`` ``(B, Cout, O...)``,
// or ``nullopt`` when MLX's convolution is the faster route (see the top of
// this file).  The operands must be non-empty.
inline std::optional<::mlx::core::array> conv_weight_grad_gemm(const ::mlx::core::array& x,
                                                               const ::mlx::core::array& g,
                                                               const std::vector<int>& kernel,
                                                               const std::vector<int>& stride,
                                                               const std::vector<int>& pad,
                                                               const std::vector<int>& dilation) {
    namespace mx = ::mlx::core;
    const auto step = conv_wgrad_detail::batch_step(x, g, kernel, stride, dilation);
    if (!step)
        return std::nullopt;
    auto dw = conv_wgrad_detail::sum_over_batch(x, g, *step, kernel, stride, pad, dilation);

    // ``(Cout, K..., Cin)`` -> ``(Cout, Cin, K...)``, the weight's layout.
    const int n = static_cast<int>(kernel.size());
    mx::Shape split{g.shape(1)};
    std::vector<int> back{0, n + 1};
    for (int i = 0; i < n; ++i) {
        split.push_back(kernel[static_cast<std::size_t>(i)]);
        back.push_back(1 + i);
    }
    split.push_back(x.shape(1));
    return mx::transpose(mx::reshape(std::move(dw), std::move(split)), std::move(back));
}

}  // namespace lucid::gpu
