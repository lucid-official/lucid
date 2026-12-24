// lucid/_C/test/core/test_arange.cpp
// LCD-1175: a float element of ``core/Arange.h`` is ``start + i * step`` rounded once to the
// dtype; an integer element and an int64 length are the reference's.

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "../../core/Arange.h"

using namespace lucid;

namespace {

std::vector<double> elements(Dtype dt, double start, double step, std::int64_t n) {
    std::vector<double> out(static_cast<std::size_t>(n));
    arange_rule::fill(dt, start, step, n, out.data());
    return out;
}

TEST(Arange, AFloatElementIsTheNearestNumberOfTheDtype) {
    EXPECT_EQ(elements(Dtype::F32, -3.5, 0.7, 20)[3], static_cast<double>(-0x1.666666p+0f));
    EXPECT_EQ(elements(Dtype::F16, 0.0, 0.3, 4),
              (std::vector<double>{0.0, 0.300048828125, 0.60009765625, 0.89990234375}));
    // Just above a tie: through float32 to nearest it would round down.
    EXPECT_EQ(elements(Dtype::BF16, 1.0 + 0x1p-8 + 0x1p-40, 1.0, 1)[0], 1.0 + 0x1p-7);
    EXPECT_EQ(elements(Dtype::F16, 1.0 + 0x1p-11 + 0x1p-40, 1.0, 1)[0], 1.0 + 0x1p-10);
}

TEST(Arange, IntegerArgumentsAreTruncatedAndElementsWrap) {
    EXPECT_EQ(elements(Dtype::I64, -3.5, 2.5, 4), (std::vector<double>{-3, -1, 1, 3}));
    EXPECT_EQ(elements(Dtype::I8, 0.0, 50.0, 4), (std::vector<double>{0, 50, 100, -106}));
}

TEST(Arange, AnInt64LengthIsCountedInIntegers) {
    EXPECT_EQ(arange_rule::integer_count(-3, 10, 2), 7U);
    EXPECT_EQ(arange_rule::integer_count(10, -3, -2), 7U);
    EXPECT_EQ(arange_rule::integer_count(0, 0, 1), 0U);
    EXPECT_EQ(arange_rule::integer_count(5, 0, 1), 0U);
    constexpr auto lo = std::numeric_limits<std::int64_t>::min();
    constexpr auto hi = std::numeric_limits<std::int64_t>::max();
    EXPECT_EQ(arange_rule::integer_count(lo, hi, hi), 3U);
}

}  // namespace
