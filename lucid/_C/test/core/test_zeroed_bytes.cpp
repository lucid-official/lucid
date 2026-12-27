// lucid/_C/test/core/test_zeroed_bytes.cpp
// LCD-1326: ``allocate_zeroed_bytes`` hands out zeros for a pooled block that was written before
// and for a large one that comes from the system, both aligned and both counted.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <gtest/gtest.h>

#include "../../core/Allocator.h"
#include "../../core/Error.h"
#include "../../core/MemoryStats.h"

using namespace lucid;

namespace {

bool all_zero(const std::byte* p, std::size_t n) {
    return std::all_of(p, p + n, [](std::byte b) { return b == std::byte{0}; });
}

}  // namespace

TEST(ZeroedBytesTest, NoBytesIsNoBlock) {
    EXPECT_EQ(allocate_zeroed_bytes(0), nullptr);
}

TEST(ZeroedBytesTest, EverySizeIsZeroAndAlignedAfterItsBlockWasWritten) {
    for (const std::size_t n : {std::size_t{1}, std::size_t{100}, std::size_t{4} << 20,
                                (std::size_t{4} << 20) + 1, std::size_t{20} << 20}) {
        for (int round = 0; round < 3; ++round) {
            auto block = allocate_zeroed_bytes(n);
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(block.get()) % kCpuAlignment, 0u);
            EXPECT_TRUE(all_zero(block.get(), n)) << n;
            std::memset(block.get(), 0xff, n);
        }
    }
}

TEST(ZeroedBytesTest, ALargeBlockIsCounted) {
    const std::size_t n = std::size_t{16} << 20;
    const auto before = MemoryTracker::get_stats(Device::CPU).current_bytes;
    {
        auto block = allocate_zeroed_bytes(n);
        EXPECT_EQ(MemoryTracker::get_stats(Device::CPU).current_bytes, before + n);
    }
    EXPECT_EQ(MemoryTracker::get_stats(Device::CPU).current_bytes, before);
}

TEST(ZeroedBytesTest, MoreThanTheMachineHoldsIsRefused) {
    EXPECT_THROW(allocate_zeroed_bytes(std::size_t{1} << 50), OutOfMemory);
}
