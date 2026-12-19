// lucid/_C/test/backend/test_complex_arith.cpp
// LCD-1091: the CPU stream's complex product and quotient are the plain formula and the
// reference's algorithm, not ``std::complex``'s C99 Annex G (which recovers an infinity from a NaN
// pair).  ``backend/cpu/ComplexArith.h`` is the one place both are spelled; every row below was
// taken from the reference framework's own answer.

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "../../backend/cpu/ComplexArith.h"

namespace cpu = lucid::backend::cpu;

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
using C = std::complex<double>;

// A lane is NaN, or equal (an infinity equal to the same infinity, a zero to a zero).
void expect_lane(double got, double want) {
    if (std::isnan(want))
        EXPECT_TRUE(std::isnan(got)) << "got " << got << ", want NaN";
    else
        EXPECT_EQ(got, want);
}

void expect_same(C got, C want) {
    expect_lane(got.real(), want.real());
    expect_lane(got.imag(), want.imag());
}

}  // namespace

// The case of the report: ``std::complex`` answered ``-inf + nan j`` and ``inf + inf j``.
TEST(ComplexArith, ProductOfAnInfinityAndANaNIsNaN) {
    const C inan{kInf, kNan};
    expect_same(cpu::complex_mul(C{-1, 0}, inan), C{kNan, kNan});
    expect_same(cpu::complex_mul(C{1, 1}, inan), C{kNan, kNan});
}

// Two infinite operands: the real lane is ``inf - inf`` and the imaginary one ``inf + inf`` or the
// other way round, so one lane is NaN.  Annex G recovered ``inf + inf j`` from all three.
TEST(ComplexArith, ProductOfTwoInfinitiesKeepsOnlyTheLaneThatIsDefined) {
    expect_same(cpu::complex_mul(C{kInf, kInf}, C{kInf, kInf}), C{kNan, kInf});
    expect_same(cpu::complex_mul(C{kInf, kInf}, C{kInf, -kInf}), C{kInf, kNan});
    expect_same(cpu::complex_mul(C{kInf, kInf}, C{kInf, 0}), C{kNan, kNan});
}

TEST(ComplexArith, ProductOfFiniteValuesIsTheTextbookOne) {
    expect_same(cpu::complex_mul(C{1, 2}, C{3, -1}), C{5, 5});
    expect_same(cpu::complex_mul(C{0, 1}, C{0, 1}), C{-1, 0});
    expect_same(cpu::complex_mul(C{2, 0}, C{kInf, 0}),
                C{kInf, kNan});  // 0 * inf in the imaginary lane
}

// The reference's quotient: Smith's scaling, with the divisor's own sign kept at a signed zero.
TEST(ComplexArith, QuotientFollowsTheReferenceAtSpecialDivisors) {
    expect_same(cpu::complex_div(C{kInf, kInf}, C{0, 0}), C{kInf, kInf});
    expect_same(cpu::complex_div(C{kInf, kInf}, C{0, -0.0}), C{kInf, -kInf});
    expect_same(cpu::complex_div(C{kInf, kInf}, C{0, 1}), C{kNan, kNan});
    expect_same(cpu::complex_div(C{1, 0}, C{kInf, kNan}), C{kNan, kNan});
    expect_same(cpu::complex_div(C{1, 1}, C{0, 0}), C{kInf, kInf});
}

// ``1 / z`` is the reference's reciprocal, and ``2.5 / z`` for a Python scalar is its reciprocal
// times ``2.5 + 0j``: at a zero divisor the first is ``inf + nan j`` and the second ``nan + nan j``
// (``inf * 0`` in the imaginary lane), where the quotient ``(2.5 + 0j) / z`` stays ``inf + nan j``.
TEST(ComplexArith, ReciprocalOfZeroIsInfPlusNaNAndTimesARealScalarIsNaN) {
    const C one{1, 0};
    for (const C zero : {C{0, 0}, C{0, -0.0}}) {
        const C r = cpu::complex_div(one, zero);
        expect_same(r, C{kInf, kNan});
        expect_same(cpu::complex_mul(r, C{2.5, 0}), C{kNan, kNan});
        expect_same(cpu::complex_div(C{2.5, 0}, zero), C{kInf, kNan});
    }
    expect_same(cpu::complex_div(one, C{-0.0, 0}), C{-kInf, kNan});
}

TEST(ComplexArith, QuotientOfFiniteValuesIsTheTextbookOne) {
    const C q = cpu::complex_div(C{5, 5}, C{3, -1});
    EXPECT_DOUBLE_EQ(q.real(), 1.0);
    EXPECT_DOUBLE_EQ(q.imag(), 2.0);
    const C unit = cpu::complex_div(C{0, 3}, C{0, 3});
    EXPECT_DOUBLE_EQ(unit.real(), 1.0);
    EXPECT_DOUBLE_EQ(unit.imag(), 0.0);
}

// The element type decides: a complex value takes the plain formula, a signed integer wraps, a
// float takes its own operator.  The first element of a running product is ``1 * x``, which is not
// ``x`` for a complex ``(inf, 0)``: the reference's cumprod does the same.
TEST(ComplexArith, ElementMultipliesDispatchesOnTheElementType) {
    const cpu::ElementMultiplies times;
    EXPECT_EQ(times(std::int32_t{6}, std::int32_t{7}), 42);
    EXPECT_EQ(times(std::numeric_limits<std::int32_t>::min(), std::int32_t{-1}),
              std::numeric_limits<std::int32_t>::min());
    EXPECT_FLOAT_EQ(times(1.5F, 2.0F), 3.0F);
    expect_same(times(C{-1, 0}, C{kInf, kNan}), C{kNan, kNan});
    EXPECT_EQ(times.first(std::int64_t{5}), 5);
    expect_same(times.first(C{3, 4}), C{3, 4});
    expect_same(times.first(C{kInf, 0}), C{kInf, kNan});
}

TEST(ComplexArith, SingleWidthAgreesWithDoubleWidth) {
    using F = std::complex<float>;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const F p = cpu::complex_mul(F{-1, 0}, F{inf, nan});
    EXPECT_TRUE(std::isnan(p.real()) && std::isnan(p.imag()));
    const F q = cpu::complex_div(F{inf, inf}, F{0, -0.0F});
    EXPECT_EQ(q.real(), inf);
    EXPECT_EQ(q.imag(), -inf);
}
