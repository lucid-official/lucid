// lucid/_C/test/helpers/complex_assert.h
//
// Lane-wise assertions for ``std::complex<double>`` rows copied from the reference framework's own
// answers (``test_complex_arith.cpp``, ``test_complex_sqrt.cpp``).  A NaN lane equals any NaN lane;
// an infinity equals the same infinity; ``expect_same_signed`` also holds a zero to the reference's
// sign.

#pragma once

#include <cmath>
#include <complex>
#include <limits>

#include <gtest/gtest.h>

namespace lucid::test {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
using C = std::complex<double>;

// A lane is NaN, or equal (an infinity equal to the same infinity, a zero to a zero).
inline void expect_lane(double got, double want) {
    if (std::isnan(want))
        EXPECT_TRUE(std::isnan(got)) << "got " << got << ", want NaN";
    else
        EXPECT_EQ(got, want);
}

inline void expect_same(C got, C want) {
    expect_lane(got.real(), want.real());
    expect_lane(got.imag(), want.imag());
}

// ``expect_same``, and a zero lane has the sign the reference's has.
inline void expect_same_signed(C got, C want) {
    expect_same(got, want);
    for (const auto [g, w] :
         {std::pair{got.real(), want.real()}, std::pair{got.imag(), want.imag()}})
        if (!std::isnan(w))
            EXPECT_EQ(std::signbit(g), std::signbit(w)) << "sign of " << w;
}

}  // namespace lucid::test
