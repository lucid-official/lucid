// lucid/_C/test/backend/test_gpu_complex_libm.cpp
//
// LCD-1152: Metal's complex64 log2, trigonometric, hyperbolic and arc functions
// (backend/gpu/ComplexLibm.h) against libc++, which is what the CPU stream and the
// reference call, over every pair of the special lanes: the same NaN and infinity
// lanes, the same signs of zero, finite values within float rounding.  The arc
// functions of both streams are also held, lane by lane, to complex128 from tiny
// to huge operands, where libc++'s own formulas cancel.

#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <mlx/array.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

#include "backend/cpu/ComplexMath.h"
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
void expect_matches(ComplexLibmOp op,
                    const char* name,
                    Fn reference,
                    const std::vector<Z>& pool = special_pool()) {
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

using D = std::complex<double>;

// Complex128 oracles that never subtract nearly equal numbers: libc++ ``asinh`` in the
// right half plane, ``acos`` for a non-negative real part, the ``atan`` series far out.
// On the real segment libm's real function is exact and libc++'s complex one leaves noise.
bool on_segment(D z) {
    return z.imag() == 0.0 && std::fabs(z.real()) <= 1.0;
}

D oracle_asin(D z) {
    if (on_segment(z))
        return {std::asin(z.real()), z.imag()};
    D s(-z.imag(), z.real());
    const bool flip = std::signbit(s.real());
    D w = std::asinh(flip ? -s : s);
    if (flip)
        w = -w;
    return {w.imag(), -w.real()};
}

D oracle_acos(D z) {
    if (on_segment(z))
        return {std::acos(z.real()), -z.imag()};
    if (!std::signbit(z.real()))
        return std::acos(z);
    const D w = std::acos(-z);
    return {std::acos(-1.0) - w.real(), -w.imag()};
}

D oracle_atan(D z) {
    if (z.imag() == 0.0)
        return {std::atan(z.real()), z.imag()};
    if (std::abs(z) < 1e3)
        return std::atan(z);
    const D r = 1.0 / z;
    const D r2 = r * r;
    const D tail = r * (1.0 - r2 * (1.0 / 3.0 - r2 / 5.0));
    return {std::copysign(std::acos(0.0), z.real()) - tail.real(), -tail.imag()};
}

// Every quadrant and both signed zeros of each axis, from 1e-4 to 1e15.
std::vector<Z> wide_pool() {
    const float radii[] = {1e-4f, 1e-2f, 0.5f, 0.999f, 1.0f, 1.5f,      2.0f,  45.0f, 1e3f,
                           1e4f,  1e6f,  8e6f, 9e6f,   1e8f, 1.6777e7f, 1e10f, 1e15f};
    const float angles[] = {0.02f, 0.5f, 0.785398f, 1.2f, 1.55f};
    std::vector<Z> pool;
    for (const float r : radii) {
        for (const float sx : {1.0f, -1.0f}) {
            for (const float sy : {1.0f, -1.0f}) {
                pool.emplace_back(sx * r, sy * 0.0f);
                pool.emplace_back(sx * 0.0f, sy * r);
                for (const float t : angles)
                    pool.emplace_back(sx * r * std::cos(t), sy * r * std::sin(t));
            }
        }
    }
    return pool;
}

void expect_relative(float got, double want, double floor, const char* name, Z z) {
    const float rounded = static_cast<float>(want);
    if (std::isinf(rounded) || rounded == 0.0f) {
        EXPECT_EQ(got, rounded) << name << z;
        EXPECT_EQ(std::signbit(got), std::signbit(rounded)) << name << z << " sign of " << want;
    } else {
        EXPECT_NEAR(got, want, 2e-6 * std::fabs(want) + floor) << name << z;
    }
}

std::vector<Z> on_metal(ComplexLibmOp op, const std::vector<Z>& pool) {
    std::vector<mx::complex64_t> data;
    for (const Z z : pool)
        data.push_back({z.real(), z.imag()});
    const mx::array x(data.data(), {static_cast<mx::ShapeElem>(data.size())}, mx::complex64);
    mx::array out = lucid::backend::gpu_libm(op, x);
    mx::eval(out);
    const auto* got = out.data<mx::complex64_t>();
    std::vector<Z> values;
    for (std::size_t i = 0; i < pool.size(); ++i)
        values.emplace_back(got[i].real(), got[i].imag());
    return values;
}

// ``floor`` is the absolute error a lane that passes through zero may have.
template <typename Fn>
void expect_wide(const std::vector<Z>& got, double floor, const char* name, Fn oracle) {
    const std::vector<Z> pool = wide_pool();
    ASSERT_EQ(got.size(), pool.size());
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const D want = oracle(D(pool[i].real(), pool[i].imag()));
        expect_relative(got[i].real(), want.real(), floor, name, pool[i]);
        expect_relative(got[i].imag(), want.imag(), floor, name, pool[i]);
    }
}

template <typename Fn>
std::vector<Z> on_cpu(Fn fn) {
    std::vector<Z> values;
    for (const Z z : wide_pool())
        values.push_back(fn(z));
    return values;
}

}  // namespace

TEST(ComplexArcAccuracy, Cpu) {
    namespace cpu = lucid::backend::cpu;
    expect_wide(on_cpu([](Z z) { return cpu::complex_asin(z); }), 0.0, "asin", oracle_asin);
    expect_wide(on_cpu([](Z z) { return cpu::complex_acos(z); }), 0.0, "acos", oracle_acos);
    expect_wide(on_cpu([](Z z) { return cpu::complex_atan(z); }), 0.0, "atan", oracle_atan);
}

TEST(GpuComplexLibm, ArcKeepsItsDigits) {
    expect_wide(on_metal(ComplexLibmOp::Asin, wide_pool()), 0.0, "asin", oracle_asin);
    expect_wide(on_metal(ComplexLibmOp::Acos, wide_pool()), 0.0, "acos", oracle_acos);
    expect_wide(on_metal(ComplexLibmOp::Atan, wide_pool()), 0.0, "atan", oracle_atan);
    // log|z| near the unit circle is 0 up to the rounding of |z|.
    expect_wide(on_metal(ComplexLibmOp::Log2, wide_pool()), 2e-7, "log2", [](D z) {
        // The quotient by ln 2 + 0j, as the reference takes it
        return lucid::backend::cpu::complex_div(std::log(z), D(std::log(2.0), 0.0));
    });
}

TEST(GpuComplexLibm, FiniteValuesKeepTheirDigits) {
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

TEST(GpuComplexLibm, Log) {
    const auto ln = [](Z z) { return std::log(z); };
    expect_matches(ComplexLibmOp::Log, "log", ln);
    // A NaN part beside one whose square is near 1: the near-circle form must not take it.
    constexpr float kQuietNan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Z> pool;
    for (const float other : {0.6f, -0.6f, 0.8f, -0.8f, 0.1f, 2.0f}) {
        pool.emplace_back(other, kQuietNan);
        pool.emplace_back(kQuietNan, other);
    }
    expect_matches(ComplexLibmOp::Log, "log", ln, pool);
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

// Past where ``tanh`` rounds to 1: an imaginary part that is not finite still counts, and
// the sign of the vanishing lane is libc++'s.
TEST(GpuComplexLibm, LargeTanh) {
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    constexpr float kQuietNan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Z> pool;
    for (const float big : {25.0f, -25.0f, 45.0f, -45.0f, 100.0f}) {
        for (const float other :
             {kInfinity, -kInfinity, kQuietNan, 0.0f, -0.0f, 1.0f, -2.0f, 45.0f}) {
            pool.emplace_back(big, other);
            pool.emplace_back(other, big);
        }
    }
    expect_matches(ComplexLibmOp::Tanh, "tanh", [](Z z) { return std::tanh(z); }, pool);
    expect_matches(ComplexLibmOp::Tan, "tan", [](Z z) { return std::tan(z); }, pool);
}

TEST(GpuComplexLibm, Arc) {
    expect_matches(ComplexLibmOp::Asin, "asin", [](Z z) { return std::asin(z); });
    expect_matches(ComplexLibmOp::Acos, "acos", [](Z z) { return std::acos(z); });
    expect_matches(ComplexLibmOp::Atan, "atan", [](Z z) { return std::atan(z); });
}
