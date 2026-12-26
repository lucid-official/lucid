// lucid/_C/test/backend/test_gpu_complex_libm.cpp
//
// LCD-1152: Metal's complex64 log2, trigonometric, hyperbolic and arc functions
// (backend/gpu/ComplexLibm.h) against libc++, which is what the CPU stream and the
// reference call, over every pair of the special lanes: the same NaN and infinity
// lanes, the same signs of zero, finite values within float rounding.

#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <mlx/array.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

#include "backend/cpu/ComplexArith.h"
#include "backend/gpu/ComplexLibm.h"

namespace mx = ::mlx::core;
using lucid::backend::ComplexLibmOp;
using Z = std::complex<float>;

namespace {

std::vector<Z> special_pool() {
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    constexpr float kQuietNan = std::numeric_limits<float>::quiet_NaN();
    const float lanes[] = {kInfinity, -kInfinity, kQuietNan, 0.0f, -0.0f, 1.0f, -2.0f, 0.25f};
    std::vector<Z> pool;
    for (const float re : lanes)
        for (const float im : lanes)
            pool.emplace_back(re, im);
    return pool;
}

void expect_lane(float got, float want, const char* name, Z z) {
    if (std::isnan(want)) {
        EXPECT_TRUE(std::isnan(got)) << name << z << " got " << got << ", want NaN";
    } else if (std::isinf(want) || want == 0.0f) {
        EXPECT_EQ(got, want) << name << z;
        EXPECT_EQ(std::signbit(got), std::signbit(want)) << name << z << " sign of " << want;
    } else {
        EXPECT_NEAR(got, want, 1e-5f * std::fabs(want) + 1e-6f) << name << z;
    }
}

template <typename Fn>
void expect_matches(ComplexLibmOp op, const char* name, Fn reference) {
    const std::vector<Z> pool = special_pool();
    std::vector<mx::complex64_t> data;
    for (const Z z : pool)
        data.push_back({z.real(), z.imag()});
    const mx::array x(data.data(), {static_cast<mx::ShapeElem>(data.size())}, mx::complex64);
    mx::array out = lucid::backend::gpu_libm(op, x);
    mx::eval(out);
    const auto* got = out.data<mx::complex64_t>();
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const Z want = reference(pool[i]);
        expect_lane(got[i].real(), want.real(), name, pool[i]);
        expect_lane(got[i].imag(), want.imag(), name, pool[i]);
    }
}

// Finite operands within a relative ``1e-5`` of the double-precision value, except where
// that value is small.  ``tan`` and ``tanh`` are held near their poles too.
template <typename Fn>
void expect_accurate(ComplexLibmOp op, const char* name, Fn reference) {
    std::mt19937 rng(1152);
    std::uniform_real_distribution<float> lane(-3.0f, 3.0f);
    std::vector<mx::complex64_t> data = {{1.5707964f, 1e-4f}, {1e-4f, 1.5707964f}, {25.0f, 1.0f}};
    while (data.size() < 4096)
        data.push_back({lane(rng), lane(rng)});
    const mx::array x(data.data(), {static_cast<mx::ShapeElem>(data.size())}, mx::complex64);
    mx::array out = lucid::backend::gpu_libm(op, x);
    mx::eval(out);
    const auto* got = out.data<mx::complex64_t>();
    for (std::size_t i = 0; i < data.size(); ++i) {
        const std::complex<double> want =
            reference(std::complex<double>(data[i].real(), data[i].imag()));
        const std::complex<double> have(got[i].real(), got[i].imag());
        EXPECT_LE(std::abs(have - want), 1e-5 * std::abs(want) + 1e-6)
            << name << data[i].real() << "," << data[i].imag();
    }
}

}  // namespace

TEST(GpuComplexLibm, FiniteValuesKeepTheirDigits) {
    using D = std::complex<double>;
    expect_accurate(ComplexLibmOp::Sin, "sin", [](D z) { return std::sin(z); });
    expect_accurate(ComplexLibmOp::Cos, "cos", [](D z) { return std::cos(z); });
    expect_accurate(ComplexLibmOp::Tan, "tan", [](D z) { return std::tan(z); });
    expect_accurate(ComplexLibmOp::Sinh, "sinh", [](D z) { return std::sinh(z); });
    expect_accurate(ComplexLibmOp::Cosh, "cosh", [](D z) { return std::cosh(z); });
    expect_accurate(ComplexLibmOp::Tanh, "tanh", [](D z) { return std::tanh(z); });
}

TEST(GpuComplexLibm, Log2) {
    expect_matches(ComplexLibmOp::Log2, "log2", [](Z z) {
        const Z ln = std::log(z);
        return lucid::backend::cpu::complex_div(ln, Z(std::log(2.0f), 0.0f));
    });
}

TEST(GpuComplexLibm, Trigonometric) {
    expect_matches(ComplexLibmOp::Sin, "sin", [](Z z) { return std::sin(z); });
    expect_matches(ComplexLibmOp::Cos, "cos", [](Z z) { return std::cos(z); });
    expect_matches(ComplexLibmOp::Tan, "tan", [](Z z) { return std::tan(z); });
}

TEST(GpuComplexLibm, Hyperbolic) {
    expect_matches(ComplexLibmOp::Sinh, "sinh", [](Z z) { return std::sinh(z); });
    expect_matches(ComplexLibmOp::Cosh, "cosh", [](Z z) { return std::cosh(z); });
    expect_matches(ComplexLibmOp::Tanh, "tanh", [](Z z) { return std::tanh(z); });
}

TEST(GpuComplexLibm, Arc) {
    expect_matches(ComplexLibmOp::Asin, "asin", [](Z z) { return std::asin(z); });
    expect_matches(ComplexLibmOp::Acos, "acos", [](Z z) { return std::acos(z); });
    expect_matches(ComplexLibmOp::Atan, "atan", [](Z z) { return std::atan(z); });
}
