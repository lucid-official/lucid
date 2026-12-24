// lucid/_C/backend/gpu/PoolBackward.h
//
// The gradient of N-d max and average pooling as a gather (LCD-1141).
//
// A pooling backward sends each output gradient back to the input elements
// of its window: all of them for an average, the one the forward chose for a
// maximum.  The scatter that did it, ``scatter_add``, pays collision atomics
// even when no two writes meet, and an overlapping window (ResNet's stem
// pool: 3x3, stride 2, pad 1) cost 12.1 ms at [16, 64, 112, 112] against the
// reference's 1.65.  Gathering turns it around: one thread owns one input
// element, finds the at most ``ceil(K / stride)`` windows per dimension that
// cover it, and sums the gradients of those that name it.
//
//   * Each element is written once, by one thread, in a fixed order: the sum
//     is deterministic, which the scatter's atomics were not.
//   * A max pool routes by the saved argmax (the window-local flat index the
//     forward kept), so a tie goes where the forward put it, exactly as the
//     scatter did.
//   * A window position in the padding, or past the input under ceil mode, has
//     no input element to gather to, so it is dropped as the crop of the old
//     padded scatter dropped it.
//   * Half-precision gradients are summed in float32 and rounded once.
//
// Every geometry is run as three spatial dimensions, the missing leading
// ones of extent 1, so one kernel serves 1-d, 2-d and 3-d pooling.  The
// kernel size, stride and padding are template constants (a model has a
// handful of pooling layers, so few specialisations compile), which lets the
// windows-per-dimension loops unroll; the input and output extents are read
// from an array, so a varying image size does not recompile.
//
// The kernel indexes with 32-bit unsigned integers and launches the plane
// rows on the grid's z axis: more than 2^32 elements on either side, or more
// than 2^31 plane rows, is refused.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "../../core/ErrorBuilder.h"

namespace lucid::gpu {

// ``(B, C, S...)`` read as ``planes`` planes of three spatial dimensions, the
// leading missing ones of extent 1 (kernel 1, stride 1, no padding).
struct PoolGeometry {
    std::int64_t planes = 0;
    ::mlx::core::Shape in_shape;
    std::array<int, 3> in{1, 1, 1};
    std::array<int, 3> out{1, 1, 1};
    std::array<int, 3> kernel{1, 1, 1};
    std::array<int, 3> stride{1, 1, 1};
    std::array<int, 3> pad{0, 0, 0};
    std::array<int, 3> dilation{1, 1, 1};  // Max pooling only.
};

inline PoolGeometry make_pool_geometry(int batch,
                                       int channels,
                                       const int* in,
                                       const int* out,
                                       const int* kernel,
                                       const int* stride,
                                       const int* pad,
                                       int n,
                                       const int* dilation = nullptr) {
    PoolGeometry geo;
    geo.planes = static_cast<std::int64_t>(batch) * channels;
    geo.in_shape = {batch, channels};
    for (int i = 0; i < n; ++i) {
        const auto d = static_cast<std::size_t>(3 - n + i);
        geo.in[d] = in[i];
        geo.out[d] = out[i];
        geo.kernel[d] = kernel[i];
        geo.stride[d] = stride[i];
        geo.pad[d] = pad[i];
        if (dilation != nullptr)
            geo.dilation[d] = dilation[i];
        geo.in_shape.push_back(in[i]);
    }
    return geo;
}

// The template constants of a pooling kernel: the dtype ``T`` and the window geometry ``K*``,
// ``ST*``, ``PD*`` and ``DL*`` (kernel, stride, padding, dilation per dimension).  A kernel that takes them
// compiles once per geometry, which unrolls its window loops.
inline std::vector<std::pair<std::string, ::mlx::core::fast::TemplateArg>>
pool_window_constants(::mlx::core::Dtype dtype, const PoolGeometry& geo) {
    std::vector<std::pair<std::string, ::mlx::core::fast::TemplateArg>> constants{{"T", dtype}};
    const auto add = [&constants](const char* prefix, const std::array<int, 3>& values) {
        for (std::size_t d = 0; d < 3; ++d)
            constants.emplace_back(prefix + std::to_string(d), values[d]);
    };
    add("K", geo.kernel);
    add("ST", geo.stride);
    add("PD", geo.pad);
    add("DL", geo.dilation);
    return constants;
}

namespace pool_bwd_detail {

// One thread per input element; ``thread_position_in_grid`` is (last spatial
// index, the one before it, plane * S0 + first spatial index).
inline constexpr const char* kPreamble = R"(
    const uint i2 = thread_position_in_grid.x;
    const uint i1 = thread_position_in_grid.y;
    const uint z = thread_position_in_grid.z;
    const int S0 = geo[0], S1 = geo[1], S2 = geo[2];
    const int O0 = geo[3], O1 = geo[4], O2 = geo[5];
    if (int(i2) >= S2 || int(i1) >= S1)
        return;
    const uint plane = z / uint(S0);
    const int i0 = int(z - plane * uint(S0));
    const int p0 = i0 + PD0, p1 = int(i1) + PD1, p2 = int(i2) + PD2;
    const int q0 = p0 / ST0, q1 = p1 / ST1, q2 = p2 / ST2;
    const int r0 = p0 - q0 * ST0, r1 = p1 - q1 * ST1, r2 = p2 - q2 * ST2;
    const uint gbase = plane * uint(O0) * uint(O1) * uint(O2);
    float acc = 0.0f;
)";

// Padded position ``p = q * ST + r`` sits at tap ``r + ST * j`` of window
// ``q - j``: the loops visit each covering window exactly once.  ``%BODY%`` is
// what a covering window adds.
inline constexpr const char* kWindows = R"(
    #pragma unroll
    for (int j0 = 0; j0 < (K0 + ST0 - 1) / ST0; ++j0) {
        const int o0 = q0 - j0, k0 = r0 + ST0 * j0;
        if (o0 < 0 || o0 >= O0 || k0 >= K0) continue;
        #pragma unroll
        for (int j1 = 0; j1 < (K1 + ST1 - 1) / ST1; ++j1) {
            const int o1 = q1 - j1, k1 = r1 + ST1 * j1;
            if (o1 < 0 || o1 >= O1 || k1 >= K1) continue;
            const uint row = gbase + uint(o0 * O1 + o1) * uint(O2);
            #pragma unroll
            for (int j2 = 0; j2 < (K2 + ST2 - 1) / ST2; ++j2) {
                const int o2 = q2 - j2, k2 = r2 + ST2 * j2;
                if (o2 < 0 || o2 >= O2 || k2 >= K2) continue;
                %BODY%
            }
        }
    }
    dx[(z * uint(S1) + i1) * uint(S2) + i2] = T(acc);
)";

// With a dilation the windows covering ``p`` are those with ``p - k * DL`` a whole number of
// strides for some tap ``k``.  Taps ascend, so windows descend, as in ``kWindows``.
inline constexpr const char* kDilatedWindows = R"(
    #pragma unroll
    for (int k0 = 0; k0 < K0; ++k0) {
        const int d0 = p0 - k0 * DL0;
        const int o0 = d0 / ST0;
        if (d0 < 0 || d0 % ST0 != 0 || o0 >= O0) continue;
        #pragma unroll
        for (int k1 = 0; k1 < K1; ++k1) {
            const int d1 = p1 - k1 * DL1;
            const int o1 = d1 / ST1;
            if (d1 < 0 || d1 % ST1 != 0 || o1 >= O1) continue;
            const uint row = gbase + uint(o0 * O1 + o1) * uint(O2);
            #pragma unroll
            for (int k2 = 0; k2 < K2; ++k2) {
                const int d2 = p2 - k2 * DL2;
                const int o2 = d2 / ST2;
                if (d2 < 0 || d2 % ST2 != 0 || o2 >= O2) continue;
                %BODY%
            }
        }
    }
    dx[(z * uint(S1) + i1) * uint(S2) + i2] = T(acc);
)";

inline constexpr const char* kMaxBody =
    "if (am[row + o2] == (k0 * K1 + k1) * K2 + k2) acc += float(g[row + o2]);";
inline constexpr const char* kAvgBody = "acc += float(g[row + o2]);";

inline ::mlx::core::fast::CustomKernelFunction make_kernel(bool with_argmax, bool dilated = false) {
    std::string windows = dilated ? kDilatedWindows : kWindows;
    windows.replace(windows.find("%BODY%"), 6, with_argmax ? kMaxBody : kAvgBody);
    std::vector<std::string> inputs{"g"};
    if (with_argmax)
        inputs.emplace_back("am");
    inputs.emplace_back("geo");
    return ::mlx::core::fast::metal_kernel(
        dilated ? "lucid_max_pool_backward_dilated"
                : (with_argmax ? "lucid_max_pool_backward" : "lucid_avg_pool_backward"),
        inputs, {"dx"}, std::string(kPreamble) + windows, "", /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false, ::mlx::core::CompileOptions{});
}

inline const ::mlx::core::fast::CustomKernelFunction& kernel(bool with_argmax, bool dilated) {
    static const auto max_kernel = make_kernel(true);
    static const auto avg_kernel = make_kernel(false);
    static const auto max_dilated_kernel = make_kernel(true, true);
    if (dilated)
        return max_dilated_kernel;  // Only a max pool is ever dilated.
    return with_argmax ? max_kernel : avg_kernel;
}

inline ::mlx::core::array run(bool with_argmax,
                              const ::mlx::core::array& grad,
                              const ::mlx::core::array* argmax,
                              const PoolGeometry& geo,
                              ::mlx::core::Dtype dtype) {
    namespace mx = ::mlx::core;
    const std::int64_t rows = geo.planes * geo.in[0];
    const std::int64_t n_in = rows * geo.in[1] * geo.in[2];
    const std::int64_t n_out = geo.planes * geo.out[0] * geo.out[1] * geo.out[2];
    if (n_in == 0 || n_out == 0)
        return mx::zeros(geo.in_shape, dtype);
    constexpr std::int64_t kLimit = std::numeric_limits<std::uint32_t>::max();
    if (rows > std::numeric_limits<int>::max() || n_in > kLimit || n_out > kLimit)
        ErrorBuilder("pool_backward")
            .not_implemented("pooling gradient over more than 2^32 elements");

    const std::vector<int> extents{geo.in[0],  geo.in[1],  geo.in[2],
                                   geo.out[0], geo.out[1], geo.out[2]};
    std::vector<mx::array> inputs{mx::astype(grad, dtype)};
    if (with_argmax)
        inputs.push_back(*argmax);
    inputs.emplace_back(extents.data(), mx::Shape{6}, mx::int32);

    const int tx = std::min(geo.in[2], 32);
    const int ty = std::min(geo.in[1], 256 / tx);
    const bool dilated = geo.dilation != std::array<int, 3>{1, 1, 1};
    return kernel(with_argmax, dilated)(
        inputs, {geo.in_shape}, {dtype}, {geo.in[2], geo.in[1], static_cast<int>(rows)},
        {tx, ty, 1}, pool_window_constants(dtype, geo), std::nullopt, false, {})[0];
}

}  // namespace pool_bwd_detail

// The input gradient ``(B, C, S...)`` of a max pool: output gradient ``grad``
// ``(B, C, O...)`` routed by ``argmax`` (int32, the flat index within the
// window of each output's maximum).
inline ::mlx::core::array max_pool_backward_gather(const ::mlx::core::array& grad,
                                                   const ::mlx::core::array& argmax,
                                                   const PoolGeometry& geo,
                                                   ::mlx::core::Dtype dtype) {
    return pool_bwd_detail::run(true, grad, &argmax, geo, dtype);
}

// The input gradient of an average pool, from ``grad`` already divided by
// each window's own divisor.
inline ::mlx::core::array avg_pool_backward_gather(const ::mlx::core::array& grad,
                                                   const PoolGeometry& geo,
                                                   ::mlx::core::Dtype dtype) {
    return pool_bwd_detail::run(false, grad, nullptr, geo, dtype);
}

}  // namespace lucid::gpu
