// lucid/_C/test/backend/test_null_buffer_bytes.cpp
//
// CPU kernels that copy or zero bytes on a buffer with no elements (LCD-1126).
//
// ``allocate_aligned_bytes(0)`` answers a null pointer, and ``std::memset`` /
// ``std::memcpy`` declare their pointers non-null whatever the count, so
// ``memcpy(dst, nullptr, 0)`` is undefined behaviour (UBSan ``nonnull-attribute``).
// ``detail::zero_bytes`` / ``detail::copy_bytes_if_nonempty`` skip a zero count; these
// tests call them, and the backend entry points LCD-1126 routed through them, with the
// null buffers an empty tensor holds.  A run under ASan + UBSan is what makes a miss
// fail: an ordinary build answers the same either way.

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include "../../backend/Dispatcher.h"
#include "../../backend/cpu/NullSafeBytes.h"
#include "../../core/Device.h"
#include "../../core/Dtype.h"
#include "../../core/Shape.h"
#include "../../core/Storage.h"

using namespace lucid;

namespace {

backend::IBackend& cpu() {
    return backend::Dispatcher::for_device(Device::CPU);
}

}  // namespace

TEST(NullBufferBytes, AZeroCountNeverReachesTheRoutine) {
    std::array<unsigned char, 4> buf{1, 2, 3, 4};
    backend::detail::zero_bytes(nullptr, 0);
    backend::detail::copy_bytes_if_nonempty(nullptr, nullptr, 0);
    backend::detail::copy_bytes_if_nonempty(buf.data(), nullptr, 0);
    backend::detail::copy_bytes_if_nonempty(nullptr, buf.data(), 0);
    EXPECT_EQ(buf[0], 1);
    EXPECT_EQ(buf[3], 4);
}

TEST(NullBufferBytes, ANonZeroCountStillWritesAndCopies) {
    std::array<unsigned char, 4> src{5, 6, 7, 8};
    std::array<unsigned char, 4> dst{};
    backend::detail::copy_bytes_if_nonempty(dst.data(), src.data(), src.size());
    EXPECT_EQ(dst, src);
    backend::detail::zero_bytes(dst.data(), 2);
    EXPECT_EQ(dst[0], 0);
    EXPECT_EQ(dst[1], 0);
    EXPECT_EQ(dst[2], 7);
}

TEST(NullBufferBytes, FactoriesAndCloneOfAnEmptyShape) {
    auto& be = cpu();
    for (const Shape& shape : {Shape{0}, Shape{0, 3}, Shape{3, 0}, Shape{2, 0, 3}}) {
        const Storage zeros = be.zeros(shape, Dtype::F32);
        EXPECT_EQ(storage_nbytes(zeros), 0u);
        const Storage copy = be.clone(zeros, shape, Dtype::F32);
        EXPECT_EQ(storage_nbytes(copy), 0u);
        EXPECT_EQ(storage_nbytes(be.ones(shape, Dtype::I64)), 0u);
    }
}

TEST(NullBufferBytes, EyeWithAZeroExtentIsEmpty) {
    auto& be = cpu();
    EXPECT_EQ(storage_nbytes(be.eye(0, 0, 0, Dtype::F32)), 0u);
    EXPECT_EQ(storage_nbytes(be.eye(0, 3, 0, Dtype::F32)), 0u);
    EXPECT_EQ(storage_nbytes(be.eye(3, 0, 0, Dtype::I64)), 0u);
}

TEST(NullBufferBytes, DiagOfAnEmptyVectorIsTheOffsetSquare) {
    auto& be = cpu();
    const Shape empty{0};
    const Storage v = be.zeros(empty, Dtype::F32);
    Shape out;
    const Storage d0 = be.diag(v, empty, 0, Dtype::F32, out);
    EXPECT_EQ(out, (Shape{0, 0}));
    EXPECT_EQ(storage_nbytes(d0), 0u);
    const Storage d2 = be.diag(v, empty, 2, Dtype::F32, out);
    EXPECT_EQ(out, (Shape{2, 2}));
    EXPECT_EQ(storage_nbytes(d2), 4 * sizeof(float));
}

TEST(NullBufferBytes, OneHotAndEmbeddingOfNoIndices) {
    auto& be = cpu();
    const Shape no_index{0};
    const Storage idx = be.zeros(no_index, Dtype::I64);
    const Storage hot = be.one_hot_forward(idx, no_index, 4, Dtype::F32);
    EXPECT_EQ(storage_nbytes(hot), 0u);

    const Shape table_shape{5, 0};  // rows with no width: a null table, a zero-byte row
    const Storage table = be.zeros(table_shape, Dtype::F32);
    const Storage rows =
        be.embedding_forward(table, idx, table_shape, no_index, Shape{0, 0}, -1, Dtype::F32);
    EXPECT_EQ(storage_nbytes(rows), 0u);
    const Storage grad = be.embedding_backward(rows, idx, table_shape, no_index, -1, Dtype::F32);
    EXPECT_EQ(storage_nbytes(grad), 0u);
}

TEST(NullBufferBytes, ScatterAddOfAnEmptyBaseAndIndex) {
    auto& be = cpu();
    const Shape base_shape{0, 3};
    const Storage base = be.zeros(base_shape, Dtype::F32);
    const Storage idx = be.zeros(base_shape, Dtype::I64);
    const Storage src = be.zeros(base_shape, Dtype::F32);
    const Storage out = be.scatter_add(base, idx, src, base_shape, base_shape, 0, Dtype::F32);
    EXPECT_EQ(storage_nbytes(out), 0u);
}
