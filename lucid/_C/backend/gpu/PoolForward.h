// lucid/_C/backend/gpu/PoolForward.h
//
// The forward of N-d max and average pooling as one kernel each (LCD-1161).
//
// The forward used to build the windows as an ``as_strided`` view of the padded
// input and reduce it with MLX.  A reduction over that view materialises it: at
// the ResNet stem (3x3 window, stride 2, padding 1 over [16, 64, 112, 112]) the
// window tensor is nine copies of the output, 115 MB, written and read back.  A
// max pool also asked for the index of each maximum, the "argmax" its backward
// follows, and built that from the same view as a chain of nine slices, compares
// and ``where`` selects over the whole window tensor.  Nothing evaluates that
// argmax in the forward's own call, but ``synchronize`` runs every pending array
// that is still alive, the saved argmax included, and a training step needs it:
// the stem's max pool cost 11.0 ms against the reference's 0.34.
//
// One thread now owns one output element, reads its window straight from the
// input and writes the result, so the input is read once and the window tensor
// does not exist.
//
//   * Max.  The value and the argmax come out of the same pass, which is why the
//     two are one kernel: a second kernel for the index would read the input
//     again, and the index is wanted whenever a gradient is.  The winner is the
//     first maximum in row-major window order, and a NaN beats every number: the
//     first NaN of the window wins and stays (the rule of the CPU kernel, the
//     reference on MPS, and of the argmax chain this replaces).  Padding and the
//     overhang of a ceil-mode window are skipped, never compared, so a window of
//     real ``-inf`` values still names a real element.  The value is the winner's
//     own, so it is exact and bit-identical to what a reduction returns.  The
//     argmax is the window-local flat index the backward expects (its leading
//     missing dimensions have extent 1, so one index serves 1-d, 2-d and 3-d).
//   * Average.  The window's real elements are summed in float32 (a half input
//     too) and divided by the window's divisor, the product of per-dimension
//     spans that counts the padding or not as ``count_include_pad`` says and
//     never reaches past the padded extent: the divisor ``gpu_apply_pool_divisor``
//     built from host vectors is two lines of arithmetic here.  Summing in the
//     kernel's order can differ from MLX's reduction by an ulp; the rounding of
//     the quotient is the same.
//
// A dilated window reads every ``DL``-th element (max pooling only; the average reads plain
// windows), and the argmax stays the flat index among the window's taps.
//
// Every geometry is run as three spatial dimensions, the missing leading ones of
// extent 1 (``PoolGeometry``), so one kernel source serves all ranks.  The
// kernel, stride and padding are template constants while the window is small
// (the loops then unroll, which the hot 3x3 and 2x2 pools want) and read from
// the ``geo`` array once it is not: a global pool over a feature map has a
// window as large as the map, and a model that sees many image sizes would
// otherwise compile a kernel per size.  Both flavours are the same text with a
// different preamble, and tests run both.
//
// A window of more than 256 elements is declined: one thread walks its whole
// window, which is the right trade while there are many outputs to spread over the GPU, and
// wrong for a global pool of a large feature map (a few thousand threads, each reading
// thousands of elements in turn), where MLX's parallel reduction is the better tool.
//
// 32-bit indexing: more than 2^32 elements on either side, or more than 2^31
// output rows, an empty tensor, or a dtype the kernels do not take is declined as well
// (``std::nullopt``), and the caller keeps the MLX formulation for it.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "PoolBackward.h"

namespace lucid::gpu {

namespace pool_fwd_detail {

namespace mx = ::mlx::core;

// A window of at most this many elements gets its geometry as template constants.
inline constexpr std::int64_t kConstantWindowLimit = 36;

// A window of more than this many elements is left to MLX's reduction.
inline constexpr std::int64_t kWindowLimit = 256;

// ``geo`` layout: input extents, output extents, kernel, stride, padding, divisor flag,
// dilation.
inline constexpr std::size_t kGeoSize = 19;

// One thread per output element; ``thread_position_in_grid`` is (last spatial index, the one
// before it, plane * O0 + first spatial index).
inline constexpr const char* kPreamble = R"(
    const uint o2 = thread_position_in_grid.x;
    const uint o1 = thread_position_in_grid.y;
    const uint z = thread_position_in_grid.z;
    const int S0 = geo[0], S1 = geo[1], S2 = geo[2];
    const int O0 = geo[3], O1 = geo[4], O2 = geo[5];
    if (int(o2) >= O2 || int(o1) >= O1)
        return;
    const uint plane = z / uint(O0);
    const int o0 = int(z - plane * uint(O0));
    const uint xbase = plane * uint(S0) * uint(S1) * uint(S2);
    const uint out = (z * uint(O1) + o1) * uint(O2) + o2;
)";

// What the template constants are when the window is too large to specialise on.
inline constexpr const char* kRuntimeConstants = R"(
    const int K0 = geo[6], K1 = geo[7], K2 = geo[8];
    const int ST0 = geo[9], ST1 = geo[10], ST2 = geo[11];
    const int PD0 = geo[12], PD1 = geo[13], PD2 = geo[14];
    const bool CIP = geo[15] != 0;
    const int DL0 = geo[16], DL1 = geo[17], DL2 = geo[18];
)";

// The first maximum wins; a NaN displaces any number and is never displaced.  ``Limits<T>::min``
// is ``-inf`` for a float and the lowest value for an integer: what a window with no real
// element would hold, which a valid pool never has.
inline constexpr const char* kMaxBody = R"(
    T best = Limits<T>::min;
    int best_k = -1;
    for (int k0 = 0; k0 < K0; ++k0) {
        const int i0 = o0 * ST0 - PD0 + k0 * DL0;
        if (i0 < 0 || i0 >= S0) continue;
        for (int k1 = 0; k1 < K1; ++k1) {
            const int i1 = int(o1) * ST1 - PD1 + k1 * DL1;
            if (i1 < 0 || i1 >= S1) continue;
            const uint row = xbase + (uint(i0) * uint(S1) + uint(i1)) * uint(S2);
            for (int k2 = 0; k2 < K2; ++k2) {
                const int i2 = int(o2) * ST2 - PD2 + k2 * DL2;
                if (i2 < 0 || i2 >= S2) continue;
                const T v = x[row + uint(i2)];
                if (best_k < 0 || v > best || (v != v && best == best)) {
                    best = v;
                    best_k = (k0 * K1 + k1) * K2 + k2;
                }
            }
        }
    }
    y[out] = best;
    am[out] = best_k < 0 ? 0 : best_k;
)";

// Per dimension the window runs ``[start, end)`` with ``end`` clipped to the padded extent; the
// real elements are ``[lo, hi)``.  The divisor is the window's size, or its real part.
inline constexpr const char* kAvgBody = R"(
    const int s0 = o0 * ST0 - PD0;
    const int s1 = int(o1) * ST1 - PD1;
    const int s2 = int(o2) * ST2 - PD2;
    const int e0 = metal::min(s0 + K0, S0 + PD0);
    const int e1 = metal::min(s1 + K1, S1 + PD1);
    const int e2 = metal::min(s2 + K2, S2 + PD2);
    const int lo0 = metal::max(s0, 0), hi0 = metal::min(e0, S0);
    const int lo1 = metal::max(s1, 0), hi1 = metal::min(e1, S1);
    const int lo2 = metal::max(s2, 0), hi2 = metal::min(e2, S2);
    float acc = 0.0f;
    for (int i0 = lo0; i0 < hi0; ++i0) {
        for (int i1 = lo1; i1 < hi1; ++i1) {
            const uint row = xbase + (uint(i0) * uint(S1) + uint(i1)) * uint(S2);
            for (int i2 = lo2; i2 < hi2; ++i2)
                acc += float(x[row + uint(i2)]);
        }
    }
    const int n0 = CIP ? e0 - s0 : metal::max(hi0 - lo0, 0);
    const int n1 = CIP ? e1 - s1 : metal::max(hi1 - lo1, 0);
    const int n2 = CIP ? e2 - s2 : metal::max(hi2 - lo2, 0);
    y[out] = T(acc / (float(n0) * float(n1) * float(n2)));
)";

enum class Kind { Max, Avg };

inline mx::fast::CustomKernelFunction make_kernel(Kind kind, bool constant_window) {
    const bool max = kind == Kind::Max;
    std::string source = kPreamble;
    if (!constant_window)
        source += kRuntimeConstants;
    source += max ? kMaxBody : kAvgBody;
    const std::string name =
        std::string(max ? "lucid_max_pool_forward" : "lucid_avg_pool_forward") +
        (constant_window ? "" : "_runtime");
    std::vector<std::string> outputs{"y"};
    if (max)
        outputs.emplace_back("am");
    return mx::fast::metal_kernel(name, {"x", "geo"}, outputs, source, "",
                                  /*ensure_row_contiguous=*/true, /*atomic_outputs=*/false,
                                  mx::CompileOptions{});
}

inline const mx::fast::CustomKernelFunction& kernel(Kind kind, bool constant_window) {
    static const auto max_constant = make_kernel(Kind::Max, true);
    static const auto max_runtime = make_kernel(Kind::Max, false);
    static const auto avg_constant = make_kernel(Kind::Avg, true);
    static const auto avg_runtime = make_kernel(Kind::Avg, false);
    if (kind == Kind::Max)
        return constant_window ? max_constant : max_runtime;
    return constant_window ? avg_constant : avg_runtime;
}

// ``a * b`` held at ``cap + 1``, so a product of extents that overflows still compares as too big.
inline std::int64_t capped_product(std::int64_t a, std::int64_t b, std::int64_t cap) {
    if (a == 0 || b == 0)
        return 0;
    return a > cap / b ? cap + 1 : a * b;
}

inline std::int64_t
spatial_product(const std::array<int, 3>& extents, std::int64_t planes, std::int64_t cap) {
    std::int64_t n = planes;
    for (const int e : extents)
        n = capped_product(n, e, cap);
    return n;
}

// Whether the kernel takes the launch: a window it can walk, and arithmetic and a grid its
// 32-bit indices cover.
inline bool launchable(const PoolGeometry& geo) {
    constexpr std::int64_t kLimit = std::numeric_limits<std::uint32_t>::max();
    const std::int64_t window =
        static_cast<std::int64_t>(geo.kernel[0]) * geo.kernel[1] * geo.kernel[2];
    const std::int64_t n_in = spatial_product(geo.in, geo.planes, kLimit);
    const std::int64_t n_out = spatial_product(geo.out, geo.planes, kLimit);
    const std::int64_t rows = capped_product(geo.planes, geo.out[0], kLimit);
    return window <= kWindowLimit && n_in > 0 && n_out > 0 && n_in <= kLimit && n_out <= kLimit &&
           rows <= std::numeric_limits<int>::max();
}

inline bool max_takes(mx::Dtype dt) {
    return dt == mx::float32 || dt == mx::float16 || dt == mx::bfloat16 || dt == mx::int32 ||
           dt == mx::int64 || dt == mx::int16 || dt == mx::int8;
}

inline bool avg_takes(mx::Dtype dt) {
    return dt == mx::float32 || dt == mx::float16 || dt == mx::bfloat16;
}

inline mx::Shape output_shape(const PoolGeometry& geo) {
    const std::size_t n = geo.in_shape.size() - 2;
    mx::Shape shape{geo.in_shape[0], geo.in_shape[1]};
    for (std::size_t d = 3 - n; d < 3; ++d)
        shape.push_back(geo.out[d]);
    return shape;
}

inline std::vector<mx::array>
run(Kind kind, const mx::array& x, const PoolGeometry& geo, bool count_include_pad) {
    const std::int64_t window =
        static_cast<std::int64_t>(geo.kernel[0]) * geo.kernel[1] * geo.kernel[2];
    const bool constant_window = window <= kConstantWindowLimit;

    std::vector<int> extents{
        geo.in[0],       geo.in[1],       geo.in[2],      geo.out[0],
        geo.out[1],      geo.out[2],      geo.kernel[0],  geo.kernel[1],
        geo.kernel[2],   geo.stride[0],   geo.stride[1],  geo.stride[2],
        geo.pad[0],      geo.pad[1],      geo.pad[2],     count_include_pad ? 1 : 0,
        geo.dilation[0], geo.dilation[1], geo.dilation[2]};
    const mx::array geo_array(extents.data(), mx::Shape{static_cast<int>(kGeoSize)}, mx::int32);

    auto constants =
        constant_window
            ? pool_window_constants(x.dtype(), geo)
            : std::vector<std::pair<std::string, mx::fast::TemplateArg>>{{"T", x.dtype()}};
    if (constant_window && kind == Kind::Avg)
        constants.emplace_back("CIP", count_include_pad);

    const mx::Shape out_shape = output_shape(geo);
    std::vector<mx::Shape> shapes{out_shape};
    std::vector<mx::Dtype> dtypes{x.dtype()};
    if (kind == Kind::Max) {
        shapes.push_back(out_shape);
        dtypes.push_back(mx::int32);
    }
    const int tx = std::min(geo.out[2], 32);
    const int ty = std::min(geo.out[1], 256 / tx);
    return kernel(kind, constant_window)(
        {x, geo_array}, shapes, dtypes,
        {geo.out[2], geo.out[1], static_cast<int>(geo.planes * geo.out[0])}, {tx, ty, 1},
        std::move(constants), std::nullopt, false, {});
}

}  // namespace pool_fwd_detail

// The pooled values ``(B, C, O...)`` of ``x`` ``(B, C, S...)`` and, beside them, the window-local
// flat index (int32) of each window's winner.  ``std::nullopt`` when the kernel does not take
// the call; the caller then pools the MLX way.
inline std::optional<std::array<::mlx::core::array, 2>>
max_pool_forward(const ::mlx::core::array& x, const PoolGeometry& geo) {
    if (!pool_fwd_detail::max_takes(x.dtype()) || !pool_fwd_detail::launchable(geo))
        return std::nullopt;
    auto out = pool_fwd_detail::run(pool_fwd_detail::Kind::Max, x, geo, false);
    return std::array<::mlx::core::array, 2>{std::move(out[0]), std::move(out[1])};
}

// The average ``(B, C, O...)`` of each window, in ``x``'s dtype, summed in float32.
inline std::optional<::mlx::core::array>
avg_pool_forward(const ::mlx::core::array& x, const PoolGeometry& geo, bool count_include_pad) {
    if (!pool_fwd_detail::avg_takes(x.dtype()) || !pool_fwd_detail::launchable(geo))
        return std::nullopt;
    return std::move(
        pool_fwd_detail::run(pool_fwd_detail::Kind::Avg, x, geo, count_include_pad)[0]);
}

// Spread every positive value of a plane over a ``K x K`` square (LCD-1164): DropBlock's
// seed becomes its block mask.  Each output is the maximum of the window
// ``[y - K/2, y - K/2 + K)`` by the same in ``x``, everything outside the plane read as 0.
// A square window is separable, and a running maximum of width ``K`` doubles its way there
// (widths 1, 2, 4, ... then one overlapping step to ``K``), so an axis costs ``log2(K) + 1``
// element-wise maxima of two slices where the direct form was ``K * K`` of them.

namespace sliding_max_detail {

// ``a`` of extent ``n + k - 1`` on ``axis`` to the maxima of its ``n`` windows of width ``k``.
inline ::mlx::core::array running_max(::mlx::core::array a, int axis, int k) {
    namespace mx = ::mlx::core;
    // The maximum of each element and the one ``shift`` further on.
    const auto widen = [axis](const mx::array& x, int shift) {
        mx::Shape lo(x.shape().size(), 0), hi = x.shape(), from = lo, to = hi;
        hi[axis] -= shift;
        from[axis] = shift;
        return mx::maximum(mx::slice(x, lo, hi), mx::slice(x, from, to));
    };
    int width = 1;
    for (; 2 * width <= k; width *= 2)
        a = widen(a, width);
    return width < k ? widen(a, k - width) : a;
}

}  // namespace sliding_max_detail

// ``x`` ``(B, C, H, W)``; the result has the same shape.
inline ::mlx::core::array square_window_max(const ::mlx::core::array& x, int k) {
    namespace mx = ::mlx::core;
    const int pad = k / 2;
    const std::vector<std::pair<int, int>> widths{
        {0, 0}, {0, 0}, {pad, k - 1 - pad}, {pad, k - 1 - pad}};
    auto padded = mx::pad(x, widths, mx::array(0.0f, x.dtype()));
    return sliding_max_detail::running_max(sliding_max_detail::running_max(padded, 2, k), 3, k);
}

// The taps of a dilated window: a view of its ``dilation*(K-1)+1`` span, shaped
// ``[B, C, O..., span...]``, keeping every ``dilation``-th element of each window axis.
inline ::mlx::core::array dilated_taps(const ::mlx::core::array& view, const int* dilation, int N) {
    ::mlx::core::Shape lo(view.ndim(), 0), step(view.ndim(), 1);
    for (int i = 0; i < N; ++i)
        step[2 + N + i] = dilation[i];
    return ::mlx::core::slice(view, lo, view.shape(), step);
}

// A ``[1, 1, spatial...]`` plane that is ``true`` on the input and ``false`` on its padding.
inline ::mlx::core::array
padded_inside_plane(const int* spatial, const std::vector<std::pair<int, int>>& pad_widths, int N) {
    ::mlx::core::Shape plane{1, 1};
    plane.insert(plane.end(), spatial, spatial + N);
    const auto inside = ::mlx::core::full(plane, true, ::mlx::core::bool_);
    return ::mlx::core::contiguous(::mlx::core::pad(inside, pad_widths, ::mlx::core::array(false)));
}

}  // namespace lucid::gpu
