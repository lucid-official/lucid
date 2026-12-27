// lucid/_C/backend/gpu/ComplexMatmul.h
//
// The complex64 matrix product on Metal: the one place that chooses how it is formed
// (LCD-1287).  MLX forms it from three real products, which is slow at two shape ranges
// (M1 Pro, complex64):
//
//   * a batch of small matrices: MLX spends about 1.15 us per matrix of the batch, so 10000
//     products of 8x8 take 11.4 ms where one kernel over all of them takes 0.4 ms;
//   * large matrices: 53 ms at 2048x2048, where four real products take 20 ms.
//
// Every other shape is MLX's own, which is the fastest there (one large product is 1.3x to 4x
// faster with it than with either form below up to 512, and at vector shapes).  Both forms here
// are the textbook sum of four products, so at an infinite or NaN operand they differ from MLX's
// three (``lucid.matmul``).
#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "BinaryKernelLoad.h"
#include "ComplexParts.h"

namespace lucid::backend {

enum class ComplexMatmulForm { Mlx, Batched, FourReal };

// A batch of at least this many products with no extent above ``kComplexMatmulSmall``, up to
// the element count the batched kernel indexes (``batched_takes``).
inline constexpr std::size_t kComplexMatmulBatch = 32;
inline constexpr int kComplexMatmulSmall = 32;
// Every one of M, K and N from here up.
inline constexpr int kComplexMatmulLarge = 768;

namespace gpu_complex_matmul_detail {

// The products the batched kernel would run, which reads one batch, or a single matrix for
// every member of it; 0 for operands whose batch shapes broadcast otherwise (``lucid.matmul``
// broadcasts its operands first, so it never gets there).
inline std::size_t batch_size(const ::mlx::core::array& a, const ::mlx::core::array& b) {
    const ::mlx::core::Shape a_batch(a.shape().begin(), a.shape().end() - 2);
    const ::mlx::core::Shape b_batch(b.shape().begin(), b.shape().end() - 2);
    if (!a_batch.empty() && !b_batch.empty() && a_batch != b_batch)
        return 0;
    std::size_t batch = 1;
    for (const auto extent : a_batch.empty() ? b_batch : a_batch)
        batch *= static_cast<std::size_t>(extent);
    return batch;
}

// Whether the batched kernel takes these operands: enough products, and ``a``, ``b`` and the
// output each at most ``kMaxMetalGridX`` elements.  Past it the guard of
// ``unary_elem_index_src`` drops output elements, and the 32-bit ``ia`` / ``ib`` would wrap
// past 2^32.
inline bool batched_takes(const ::mlx::core::array& a, const ::mlx::core::array& b) {
    const std::size_t batch = batch_size(a, b);
    const std::size_t out =
        batch * static_cast<std::size_t>(a.shape(-2)) * static_cast<std::size_t>(b.shape(-1));
    return batch >= kComplexMatmulBatch && std::max({a.size(), b.size(), out}) <= kMaxMetalGridX;
}

}  // namespace gpu_complex_matmul_detail

// The form of ``a @ b`` for complex64 operands of at least two dimensions.  Anything else,
// including shapes that do not conform, is MLX's, which also words the refusal.
inline ComplexMatmulForm complex_matmul_form(const ::mlx::core::array& a,
                                             const ::mlx::core::array& b) {
    namespace mx = ::mlx::core;
    if (a.dtype() != mx::complex64 || b.dtype() != mx::complex64 || a.ndim() < 2 || b.ndim() < 2)
        return ComplexMatmulForm::Mlx;
    const int m = a.shape(-2);
    const int k = a.shape(-1);
    const int n = b.shape(-1);
    if (k != b.shape(-2))
        return ComplexMatmulForm::Mlx;
    if (std::min({m, k, n}) >= kComplexMatmulLarge)
        return ComplexMatmulForm::FourReal;
    // Vector-shaped products (M or N of 1) are faster as MLX's.
    if (m < 2 || n < 2 || k < 1 || std::max({m, k, n}) > kComplexMatmulSmall)
        return ComplexMatmulForm::Mlx;
    return gpu_complex_matmul_detail::batched_takes(a, b) ? ComplexMatmulForm::Batched
                                                          : ComplexMatmulForm::Mlx;
}

namespace gpu_complex_matmul_detail {

namespace mx = ::mlx::core;

// One thread per output element over all the batches; an operand without batch dimensions is
// the same matrix for each.
inline mx::array batched(const mx::array& a, const mx::array& b) {
    static const std::string source = std::string(unary_elem_index_src()) + R"(
        // 32-bit indices, which ``batched_takes`` bounds the sizes to: 64-bit division costs 4x here.
        const uint M = a_shape[a_ndim - 2];
        const uint K = a_shape[a_ndim - 1];
        const uint N = b_shape[b_ndim - 1];
        const uint idx = uint(elem);
        const uint batch = idx / (M * N);
        const uint row = (idx / N) % M;
        const uint ia = (a_ndim == 2 ? 0 : batch * M * K) + row * K;
        const uint ib = (b_ndim == 2 ? 0 : batch * K * N) + idx % N;
        float re = 0.0f;
        float im = 0.0f;
        for (uint k = 0; k < K; ++k) {
            const complex64_t x = a[ia + k];
            const complex64_t y = b[ib + k * N];
            re += x.real * y.real - x.imag * y.imag;
            im += x.real * y.imag + x.imag * y.real;
        }
        out[elem] = complex64_t(re, im);
    )";
    static const auto kernel = mx::fast::metal_kernel(
        "lucid_cmatmul", {"a", "b"}, {"out"}, source, "", /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false, mx::CompileOptions{});
    const auto& batched_operand = a.ndim() >= b.ndim() ? a : b;
    mx::Shape shape(batched_operand.shape().begin(), batched_operand.shape().end() - 2);
    shape.push_back(a.shape(-2));
    shape.push_back(b.shape(-1));
    std::size_t count = 1;
    for (const auto extent : shape)
        count *= static_cast<std::size_t>(extent);
    const auto launch = metal_launch_1d(count);
    return kernel({mx::contiguous(a), mx::contiguous(b)}, {shape}, {mx::complex64}, launch.grid,
                  launch.threadgroup, {}, std::nullopt, false, {})[0];
}

inline mx::array four_real(const mx::array& a, const mx::array& b) {
    const auto ar = mx::real(a);
    const auto ai = mx::imag(a);
    const auto br = mx::real(b);
    const auto bi = mx::imag(b);
    return complex_from_parts(mx::subtract(mx::matmul(ar, br), mx::matmul(ai, bi)),
                              mx::add(mx::matmul(ar, bi), mx::matmul(ai, br)));
}

}  // namespace gpu_complex_matmul_detail

// ``mx::matmul``, with complex64 operands formed as ``complex_matmul_form`` says.
inline ::mlx::core::array gpu_matmul(const ::mlx::core::array& a, const ::mlx::core::array& b) {
    switch (complex_matmul_form(a, b)) {
    case ComplexMatmulForm::Batched:
        return gpu_complex_matmul_detail::batched(a, b);
    case ComplexMatmulForm::FourReal:
        return gpu_complex_matmul_detail::four_real(a, b);
    case ComplexMatmulForm::Mlx:
        break;
    }
    return ::mlx::core::matmul(a, b);
}

// The contraction of ``a`` and ``b`` over ``axes_a`` / ``axes_b`` through ``gpu_matmul``, when
// the operands flattened to matrices take a form other than MLX's; empty otherwise, and the
// caller keeps MLX's own contraction.
inline std::optional<::mlx::core::array> gpu_complex_contraction(const ::mlx::core::array& a,
                                                                 const ::mlx::core::array& b,
                                                                 const std::vector<int>& axes_a,
                                                                 const std::vector<int>& axes_b) {
    namespace mx = ::mlx::core;
    if (a.dtype() != mx::complex64 || b.dtype() != mx::complex64)
        return std::nullopt;
    // The dimensions of ``x`` with ``axes`` moved last (``a``) or first (``b``), as one matrix.
    const auto flatten = [](const mx::array& x, const std::vector<int>& axes, bool axes_last,
                            mx::Shape& free_shape) {
        const int rank = static_cast<int>(x.ndim());
        std::vector<bool> contracted(rank, false);
        std::vector<int> named;
        for (const int axis : axes) {
            const int d = axis < 0 ? axis + rank : axis;
            contracted[d] = true;
            named.push_back(d);
        }
        std::vector<int> free;
        std::int64_t free_size = 1;
        std::int64_t named_size = 1;
        for (int d = 0; d < rank; ++d)
            if (!contracted[d]) {
                free.push_back(d);
                free_shape.push_back(x.shape(d));
                free_size *= x.shape(d);
            }
        for (const int d : named)
            named_size *= x.shape(d);
        std::vector<int> order = axes_last ? free : named;
        const auto& rest = axes_last ? named : free;
        order.insert(order.end(), rest.begin(), rest.end());
        const mx::Shape matrix{static_cast<mx::ShapeElem>(axes_last ? free_size : named_size),
                               static_cast<mx::ShapeElem>(axes_last ? named_size : free_size)};
        return mx::reshape(mx::transpose(x, order), matrix);
    };
    mx::Shape shape;
    mx::Shape b_free;
    const auto lhs = flatten(a, axes_a, /*axes_last=*/true, shape);
    const auto rhs = flatten(b, axes_b, /*axes_last=*/false, b_free);
    if (complex_matmul_form(lhs, rhs) == ComplexMatmulForm::Mlx)
        return std::nullopt;
    shape.insert(shape.end(), b_free.begin(), b_free.end());
    return mx::reshape(gpu_matmul(lhs, rhs), shape);
}

}  // namespace lucid::backend
