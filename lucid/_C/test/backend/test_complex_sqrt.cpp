// lucid/_C/test/backend/test_complex_sqrt.cpp
// LCD-1163: the CPU stream's complex square root is the reference's own algorithm
// (``t = sqrt((|z| -+ x) / 2)`` on one lane, ``|y| / (2 t)`` on the other, the axes, the
// infinities and NaN written out), not libc++'s polar ``std::sqrt``: ``sqrt(-2 + 0j)`` is
// ``0 + 1.414j``, where the polar form leaves ``1.07e-07`` in the real lane.  Every row below was
// taken from the reference framework's own answer; ``backend/cpu/ComplexMath.h`` is the one place
// the algorithm is spelled.

#include <cmath>
#include <complex>
#include <limits>
#include <random>

#include <gtest/gtest.h>

#include "../../backend/cpu/ComplexArith.h"
#include "../../backend/cpu/ComplexMath.h"
#include "complex_assert.h"

namespace cpu = lucid::backend::cpu;

using lucid::test::C;
using lucid::test::expect_same_signed;
using lucid::test::kInf;
using lucid::test::kNan;

// The case of the report: the polar form answered ``1.07e-07 + 1.414j``.
TEST(ComplexSqrt, TheNegativeRealAxisHasAnExactZeroRealLane) {
    expect_same_signed(cpu::complex_sqrt(C{-2, 0.0}), C{0.0, 1.4142135623730951});
    expect_same_signed(cpu::complex_sqrt(C{-2, -0.0}), C{0.0, -1.4142135623730951});
    expect_same_signed(cpu::complex_sqrt(C{-4, 0.0}), C{0.0, 2.0});
    expect_same_signed(cpu::complex_sqrt(C{-4, -0.0}), C{0.0, -2.0});
}

TEST(ComplexSqrt, TheFloatWidthFollowsTheSameAlgorithm) {
    const std::complex<float> got = cpu::complex_sqrt(std::complex<float>{-2.0f, 0.0f});
    EXPECT_EQ(got.real(), 0.0f);
    EXPECT_FALSE(std::signbit(got.real()));
    EXPECT_EQ(got.imag(), 1.41421354f);
}

TEST(ComplexSqrt, ZerosKeepTheSignOfTheImaginaryLane) {
    expect_same_signed(cpu::complex_sqrt(C{0.0, 0.0}), C{0.0, 0.0});
    expect_same_signed(cpu::complex_sqrt(C{0.0, -0.0}), C{0.0, -0.0});
    expect_same_signed(cpu::complex_sqrt(C{-0.0, 0.0}), C{0.0, 0.0});
    expect_same_signed(cpu::complex_sqrt(C{-0.0, -0.0}), C{0.0, -0.0});
    expect_same_signed(cpu::complex_sqrt(C{0, 2}), C{1.0, 1.0});
    expect_same_signed(cpu::complex_sqrt(C{0, -2}), C{1.0, -1.0});
}

TEST(ComplexSqrt, ExactSquaresComeBackExact) {
    expect_same_signed(cpu::complex_sqrt(C{3, 4}), C{2.0, 1.0});
    expect_same_signed(cpu::complex_sqrt(C{-3, 4}), C{1.0, 2.0});
    expect_same_signed(cpu::complex_sqrt(C{-3, -4}), C{1.0, -2.0});
}

// An infinite lane wins over a NaN one in the lane it fills, and a NaN lane is NaN in both
// otherwise.
TEST(ComplexSqrt, InfinitiesAndNaN) {
    expect_same_signed(cpu::complex_sqrt(C{kInf, kNan}), C{kInf, kNan});
    expect_same_signed(cpu::complex_sqrt(C{-kInf, kNan}), C{kNan, kInf});
    expect_same_signed(cpu::complex_sqrt(C{-kInf, 1}), C{0.0, kInf});
    expect_same_signed(cpu::complex_sqrt(C{kInf, 1}), C{kInf, 0.0});
    expect_same_signed(cpu::complex_sqrt(C{kNan, kInf}), C{kInf, kInf});
    expect_same_signed(cpu::complex_sqrt(C{kInf, kInf}), C{kInf, kInf});
    expect_same_signed(cpu::complex_sqrt(C{-kInf, -kInf}), C{kInf, -kInf});
    expect_same_signed(cpu::complex_sqrt(C{1, kInf}), C{kInf, kInf});
    expect_same_signed(cpu::complex_sqrt(C{kNan, 1}), C{kNan, kNan});
    expect_same_signed(cpu::complex_sqrt(C{kNan, kNan}), C{kNan, kNan});
}

// ``rsqrt`` is the reference's ``1 / sqrt(z)``: the quotient by the root, through ``complex_div``.
TEST(ComplexSqrt, ReciprocalRootIsTheQuotientByTheRoot) {
    auto rsqrt = [](C z) { return cpu::complex_div(C{1, 0}, cpu::complex_sqrt(z)); };
    expect_same_signed(rsqrt(C{-2, 0.0}), C{0.0, -0.7071067811865475});
    expect_same_signed(rsqrt(C{-2, -0.0}), C{-0.0, 0.7071067811865475});
    expect_same_signed(rsqrt(C{-4, 0.0}), C{0.0, -0.5});
    expect_same_signed(rsqrt(C{-4, -0.0}), C{-0.0, 0.5});
    expect_same_signed(rsqrt(C{0, 2}), C{0.5, -0.5});
    expect_same_signed(rsqrt(C{0.0, 0.0}), C{kInf, kNan});
    expect_same_signed(rsqrt(C{-0.0, -0.0}), C{kInf, kNan});
    expect_same_signed(rsqrt(C{-kInf, 1}), C{0.0, -0.0});
    expect_same_signed(rsqrt(C{kInf, 1}), C{0.0, 0.0});
    expect_same_signed(rsqrt(C{kInf, kNan}), C{kNan, kNan});
    expect_same_signed(rsqrt(C{1, kInf}), C{kNan, kNan});
}

// A finite input has a finite root with a non-negative real lane, whose square is the input to a
// few ulp.
template <typename T>
void expect_roots_square_back(unsigned seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_int_distribution<int> decade(-12, 12);
    for (int i = 0; i < 4096; ++i) {
        const double scale = std::pow(10.0, decade(rng));
        const std::complex<T> z(static_cast<T>(normal(rng) * scale),
                                static_cast<T>(normal(rng) * scale));
        const std::complex<T> r = cpu::complex_sqrt(z);
        ASSERT_TRUE(std::isfinite(r.real()) && std::isfinite(r.imag())) << z;
        ASSERT_GE(r.real(), T(0)) << z;
        const std::complex<T> back{r.real() * r.real() - r.imag() * r.imag(),
                                   T(2) * r.real() * r.imag()};
        const T tol = T(8) * std::numeric_limits<T>::epsilon() * std::abs(z);
        ASSERT_LE(std::abs(back - z), tol) << z << " -> " << r;
    }
}

TEST(ComplexSqrt, FiniteRootsSquareBackToTheInput) {
    expect_roots_square_back<float>(1);
    expect_roots_square_back<double>(2);
}
