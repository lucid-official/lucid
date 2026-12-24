// lucid/_C/test/core/test_linspace.cpp
// LCD-1172: the points of ``core/Linspace.h`` are the reference's, bit for bit.  The expected
// values were taken from it.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "../../core/Linspace.h"

using namespace lucid;

namespace {

std::vector<double> points(Dtype dt, double start, double stop, std::int64_t num) {
    std::vector<double> out(static_cast<std::size_t>(num));
    linear_space::fill(dt, start, stop, num, out.data());
    return out;
}

TEST(Linspace, Float64CountsFromTheNearerEnd) {
    const std::vector<double> want{0.0, 0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.6, 0.7,
                                   0.8, 0.9, 1.0};
    EXPECT_EQ(points(Dtype::F64, 0.0, 1.0, 11), want);
}

TEST(Linspace, Float32RoundsOnce) {
    const auto got = points(Dtype::F32, 0.1, 0.9, 9);
    EXPECT_EQ(got[1], 0x1.999998p-3);
    EXPECT_EQ(got[8], static_cast<double>(0.9f));
}

TEST(Linspace, HalfDtypesRoundAfterEveryOperation) {
    const std::vector<double> f16{0.0999755859375, 0.199951171875, 0.2998046875, 0.39990234375, 0.5,
                                  0.60009765625,   0.7001953125,   0.7998046875, 0.89990234375};
    const std::vector<double> bf16{0.10009765625, 0.19921875, 0.298828125, 0.3984375, 0.5,
                                   0.6015625,     0.69921875, 0.796875,    0.8984375};
    EXPECT_EQ(points(Dtype::F16, 0.1, 0.9, 9), f16);
    EXPECT_EQ(points(Dtype::BF16, 0.1, 0.9, 9), bf16);
}

TEST(Linspace, IntegerEndsAreTruncatedBeforeTheStep) {
    EXPECT_EQ(points(Dtype::I64, 14.0, -59.0, 3), (std::vector<double>{14, -22, -59}));
    EXPECT_EQ(points(Dtype::I8, 0.85, 3.55, 3), (std::vector<double>{0, 1, 3}));
}

TEST(Linspace, AnIntegerEndPastInt64Saturates) {
    std::vector<std::int64_t> out(3);
    linear_space::fill(Dtype::I64, -0x1p63, 0x1p63, 3, out.data());
    EXPECT_EQ(out, (std::vector<std::int64_t>{std::numeric_limits<std::int64_t>::min(), 0,
                                              std::numeric_limits<std::int64_t>::max()}));
}

TEST(Linspace, OnePointIsTheStart) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(points(Dtype::F32, 2.0, nan, 1), std::vector<double>{2.0});
    EXPECT_TRUE(points(Dtype::F32, 2.0, 5.0, 0).empty());
}

TEST(Linspace, AnInfiniteStepLeavesTheLastPointNotANumber) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const auto got = points(Dtype::F64, 0.0, inf, 5);
    EXPECT_TRUE(std::isnan(got[0]));
    EXPECT_EQ(got[1], inf);
    EXPECT_TRUE(std::isnan(got[4]));
}

}  // namespace
