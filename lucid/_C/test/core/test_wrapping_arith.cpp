// lucid/_C/test/core/test_wrapping_arith.cpp
// LCD-1123: an integer tensor wraps modulo 2^N, and a signed C++ operator does not -- it is
// undefined behaviour past the range, which the nightly UBSan job stops on.  The helpers in
// ``core/WrappingArith.h`` are the one place the wrap is spelled.  A ``static_assert`` over a
// ``constexpr`` helper is a proof that the helper has no undefined behaviour at that operand: a
// constant expression that overflows does not compile.

#include <cstdint>
#include <limits>
#include <type_traits>

#include <gtest/gtest.h>

#include "../../core/WrappingArith.h"

using namespace lucid;

namespace {

template <typename T>
constexpr T kMin = std::numeric_limits<T>::min();
template <typename T>
constexpr T kMax = std::numeric_limits<T>::max();

}  // namespace

// The word every integer kernel computes in, the integer GEMM's accumulator included: the
// operand's own width and never narrower than ``unsigned int``.
static_assert(std::is_same_v<UnsignedWord<std::int8_t>, unsigned int>);
static_assert(std::is_same_v<UnsignedWord<std::int16_t>, unsigned int>);
static_assert(std::is_same_v<UnsignedWord<std::int32_t>, std::uint32_t>);
static_assert(std::is_same_v<UnsignedWord<std::int64_t>, std::uint64_t>);

// The boundary of every signed width the dtypes have.
static_assert(wrapping_add<std::int8_t>(kMax<std::int8_t>, 1) == kMin<std::int8_t>);
static_assert(wrapping_add<std::int16_t>(kMax<std::int16_t>, 1) == kMin<std::int16_t>);
static_assert(wrapping_add<std::int32_t>(kMax<std::int32_t>, 1) == kMin<std::int32_t>);
static_assert(wrapping_add<std::int64_t>(kMax<std::int64_t>, 1) == kMin<std::int64_t>);

static_assert(wrapping_sub<std::int8_t>(kMin<std::int8_t>, 1) == kMax<std::int8_t>);
static_assert(wrapping_sub<std::int16_t>(kMin<std::int16_t>, 1) == kMax<std::int16_t>);
static_assert(wrapping_sub<std::int32_t>(kMin<std::int32_t>, 1) == kMax<std::int32_t>);
static_assert(wrapping_sub<std::int64_t>(kMin<std::int64_t>, 1) == kMax<std::int64_t>);

// 127 * 127 = 16129 = 0x3F01, whose low byte is 1; the 16-bit squares are the ones that overflow
// ``int`` when the operands promote.
static_assert(wrapping_mul<std::int8_t>(kMax<std::int8_t>, kMax<std::int8_t>) == 1);
static_assert(wrapping_mul<std::int16_t>(kMax<std::int16_t>, kMax<std::int16_t>) == 1);
static_assert(wrapping_mul<std::int16_t>(kMin<std::int16_t>, kMin<std::int16_t>) == 0);
static_assert(wrapping_mul<std::int32_t>(kMax<std::int32_t>, kMax<std::int32_t>) == 1);
static_assert(wrapping_mul<std::int32_t>(kMin<std::int32_t>, -1) == kMin<std::int32_t>);
static_assert(wrapping_mul<std::int64_t>(kMax<std::int64_t>, kMax<std::int64_t>) == 1);
static_assert(wrapping_mul<std::int64_t>(kMin<std::int64_t>, kMin<std::int64_t>) == 0);

static_assert(wrapping_neg<std::int8_t>(kMin<std::int8_t>) == kMin<std::int8_t>);
static_assert(wrapping_neg<std::int32_t>(kMin<std::int32_t>) == kMin<std::int32_t>);
static_assert(wrapping_neg<std::int64_t>(kMin<std::int64_t>) == kMin<std::int64_t>);
static_assert(wrapping_neg<std::int64_t>(kMax<std::int64_t>) == kMin<std::int64_t> + 1);

static_assert(wrapping_abs<std::int8_t>(kMin<std::int8_t>) == kMin<std::int8_t>);
static_assert(wrapping_abs<std::int64_t>(kMin<std::int64_t>) == kMin<std::int64_t>);
static_assert(wrapping_abs<std::int32_t>(-5) == 5);

static_assert(wrapping_div<std::int8_t>(kMin<std::int8_t>, -1) == kMin<std::int8_t>);
static_assert(wrapping_div<std::int32_t>(kMin<std::int32_t>, -1) == kMin<std::int32_t>);
static_assert(wrapping_div<std::int64_t>(kMin<std::int64_t>, -1) == kMin<std::int64_t>);
static_assert(wrapping_div<std::int32_t>(-7, 2) == -3, "truncates toward zero");
static_assert(wrapping_div<std::int32_t>(7, 0) == 0, "a zero divisor answers 0, as SDIV does");

TEST(WrappingArithTest, ResultsMatchModularArithmeticAtEveryWidth) {
    EXPECT_EQ(wrapping_add<std::int32_t>(kMax<std::int32_t>, kMax<std::int32_t>), -2);
    EXPECT_EQ(wrapping_sub<std::int32_t>(kMin<std::int32_t>, kMax<std::int32_t>), 1);
    EXPECT_EQ(wrapping_mul<std::int8_t>(100, 100), 16);
    EXPECT_EQ(wrapping_mul<std::int16_t>(30000, 30000), -5888);
    EXPECT_EQ(wrapping_mul<std::int64_t>(std::int64_t{1} << 62, 4), 0);
}

TEST(WrappingArithTest, GenericFunctorsWrapIntegersAndLeaveFloatsAlone) {
    EXPECT_EQ(WrappingPlus{}(kMax<std::int32_t>, std::int32_t{1}), kMin<std::int32_t>);
    EXPECT_EQ(WrappingMultiplies{}(kMin<std::int64_t>, std::int64_t{-1}), kMin<std::int64_t>);
    EXPECT_EQ(WrappingPlus{}(1.5F, 2.0F), 3.5F);
    EXPECT_EQ(WrappingMultiplies{}(1.5, 2.0), 3.0);
    EXPECT_EQ(WrappingMultiplies{}(std::uint8_t{200}, std::uint8_t{2}), std::uint8_t{144});
}
