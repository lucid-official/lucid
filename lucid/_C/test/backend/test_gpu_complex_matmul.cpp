// lucid/_C/test/backend/test_gpu_complex_matmul.cpp
//
// LCD-1287: the choice of the complex matrix product's form (backend/gpu/ComplexMatmul.h) at the
// element bound of the batched kernel.  The operands are lazy and never evaluated, so no memory
// of their size is allocated.

#include <gtest/gtest.h>
#include <mlx/array.h>
#include <mlx/device.h>
#include <mlx/ops.h>

#include "backend/gpu/ComplexMatmul.h"

namespace mx = ::mlx::core;
using lucid::backend::complex_matmul_form;
using lucid::backend::ComplexMatmulForm;
using lucid::backend::kMaxMetalGridX;

namespace {

ComplexMatmulForm form(const mx::Shape& a, const mx::Shape& b) {
    return complex_matmul_form(mx::zeros(a, mx::complex64, mx::Device::cpu),
                               mx::zeros(b, mx::complex64, mx::Device::cpu));
}

}  // namespace

TEST(GpuComplexMatmulForm, BatchedStopsAtTheElementsTheKernelIndexes) {
    // Four elements to each product in ``a`` and in the output.
    const int small = static_cast<int>(kMaxMetalGridX / 4);
    EXPECT_EQ(form({small, 2, 2}, {2, 2}), ComplexMatmulForm::Batched);
    EXPECT_EQ(form({small + 1, 2, 2}, {2, 2}), ComplexMatmulForm::Mlx);
    // 64 elements to each product in the output, in ``a``, and in ``b``.
    const int wide = static_cast<int>(kMaxMetalGridX / 64);
    EXPECT_EQ(form({wide, 2, 2}, {2, 32}), ComplexMatmulForm::Batched);
    EXPECT_EQ(form({wide + 1, 2, 2}, {2, 32}), ComplexMatmulForm::Mlx);
    EXPECT_EQ(form({wide, 2, 32}, {32, 2}), ComplexMatmulForm::Batched);
    EXPECT_EQ(form({wide + 1, 2, 32}, {32, 2}), ComplexMatmulForm::Mlx);
    EXPECT_EQ(form({2, 32}, {wide + 1, 32, 2}), ComplexMatmulForm::Mlx);
}
