// lucid/_C/backend/ComplexMatmulForm.h
//
// Which form a complex64 matrix product takes on Metal, from the operands' shapes alone: the
// one owner of the rule, for eager (``backend/gpu/ComplexMatmul.h``, LCD-1287) and for the
// compiled product (``compile/OpEmitters/_ComplexProduct.h``, LCD-1310), so that the two
// answer alike at infinite and NaN parts.
//
// MLX forms the product from three real products, which is slow at two shape ranges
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
//
// Limit: the forms agree on eager and compiled, the order of summation inside one need not.
// Where finite parts overflow inside a sum, that order decides between infinity and NaN.
//
// No MLX and no Metal here.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "gpu/BinaryKernelLoad.h"

namespace lucid::backend {

enum class ComplexMatmulForm { Mlx, Batched, FourReal };

// A batch of at least this many products with no extent above ``kComplexMatmulSmall``, up to
// the element count the batched kernel indexes.
inline constexpr std::int64_t kComplexMatmulBatch = 32;
inline constexpr std::int64_t kComplexMatmulSmall = 32;
// Every one of M, K and N from here up.
inline constexpr std::int64_t kComplexMatmulLarge = 768;

// The elements of an array of ``shape``, any container of extents.
template <typename Shape>
inline std::size_t complex_matmul_elements(const Shape& shape) {
    std::size_t count = 1;
    for (const auto extent : shape)
        count *= static_cast<std::size_t>(extent);
    return count;
}

namespace complex_matmul_form_detail {

// The products in one batch of ``a @ b``: 0 where the batch shapes differ (the batched kernel
// reads one batch, or a single matrix for every member of it), -1 where one is not known.
inline std::int64_t batch_count(const std::vector<std::int64_t>& a,
                                const std::vector<std::int64_t>& b) {
    const std::vector<std::int64_t> a_batch(a.begin(), a.end() - 2);
    const std::vector<std::int64_t> b_batch(b.begin(), b.end() - 2);
    if (!a_batch.empty() && !b_batch.empty() && a_batch != b_batch)
        return 0;
    std::int64_t batch = 1;
    for (const std::int64_t extent : a_batch.empty() ? b_batch : a_batch) {
        if (extent < 0)
            return -1;
        batch *= extent;
    }
    return batch;
}

// The form of a batch of small matrices.  ``a``, ``b`` and the output are each at most
// ``kMaxMetalGridX`` elements for the kernel: past it the guard of ``unary_elem_index_src``
// drops output elements, and the kernel's 32-bit indices would wrap past 2^32.
inline std::optional<ComplexMatmulForm> small_form(const std::vector<std::int64_t>& a,
                                                   const std::vector<std::int64_t>& b) {
    const std::int64_t batch = batch_count(a, b);
    if (batch < 0)
        return std::nullopt;
    if (batch < kComplexMatmulBatch)
        return ComplexMatmulForm::Mlx;
    const std::size_t out = static_cast<std::size_t>(batch * a[a.size() - 2] * b[b.size() - 1]);
    const bool taken =
        std::max({complex_matmul_elements(a), complex_matmul_elements(b), out}) <= kMaxMetalGridX;
    return taken ? ComplexMatmulForm::Batched : ComplexMatmulForm::Mlx;
}

}  // namespace complex_matmul_form_detail

// The form of ``a @ b`` for complex64 operands of shapes ``a`` and ``b``.  A negative extent is
// one not known yet; the answer is empty when the form depends on it.  Fewer than two axes and
// shapes that do not conform are MLX's.
inline std::optional<ComplexMatmulForm> complex_matmul_form_of(const std::vector<std::int64_t>& a,
                                                               const std::vector<std::int64_t>& b) {
    if (a.size() < 2 || b.size() < 2)
        return ComplexMatmulForm::Mlx;
    const std::int64_t m = a[a.size() - 2];
    const std::int64_t k = a[a.size() - 1];
    const std::int64_t k_b = b[b.size() - 2];
    const std::int64_t n = b[b.size() - 1];
    if (std::min({m, k, k_b, n}) < 0)
        return std::nullopt;
    if (k != k_b)
        return ComplexMatmulForm::Mlx;
    if (std::min({m, k, n}) >= kComplexMatmulLarge)
        return ComplexMatmulForm::FourReal;
    // Vector-shaped products (M or N of 1) are faster as MLX's.
    if (m < 2 || n < 2 || k < 1 || std::max({m, k, n}) > kComplexMatmulSmall)
        return ComplexMatmulForm::Mlx;
    return complex_matmul_form_detail::small_form(a, b);
}

}  // namespace lucid::backend
