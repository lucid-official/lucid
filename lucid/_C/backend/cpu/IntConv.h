// lucid/_C/backend/cpu/IntConv.h
//
// The integer convolution on the CPU stream, exact at the dtype's width.
//
// Accelerate has no integer convolution or GEMM, so each output position
// gathers its ``Cin_g * K`` input patch and takes one wrapping dot product per
// output channel (``IntGemm.h``).  Nothing larger than one patch per task is
// materialised: an im2col matrix would hold ``Cin_g * K * O`` elements, past a
// gigabyte for an int64 batch of ordinary image size.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../core/WrappingArith.h"
#include "IntGemm.h"
#include "Parallel.h"

namespace lucid::backend::cpu {

// The geometry of an N-d convolution, padded in front to three spatial axes
// with axes of extent 1, so one loop nest serves N = 1, 2 and 3.
struct IntConvGeometry {
    std::size_t batch = 0;
    std::size_t groups = 1;
    std::size_t cin_g = 0;
    std::size_t cout_g = 0;
    std::array<std::int64_t, 3> in{1, 1, 1};
    std::array<std::int64_t, 3> kernel{1, 1, 1};
    std::array<std::int64_t, 3> out{1, 1, 1};
    std::array<std::int64_t, 3> stride{1, 1, 1};
    std::array<std::int64_t, 3> pad{0, 0, 0};
    std::array<std::int64_t, 3> dilation{1, 1, 1};
};

namespace int_conv_detail {

// The ``cin_g x K`` patch of one input group under output position ``o``,
// channel-major like a weight row.  Taps in the padding are zero.
template <typename T>
void gather_patch(const T* x,
                  const IntConvGeometry& c,
                  const std::array<std::int64_t, 3>& o,
                  std::size_t in_elems,
                  T* patch) {
    for (std::size_t ci = 0; ci < c.cin_g; ++ci) {
        const T* plane = x + ci * in_elems;
        for (std::int64_t k0 = 0; k0 < c.kernel[0]; ++k0) {
            const std::int64_t i0 = o[0] * c.stride[0] + k0 * c.dilation[0] - c.pad[0];
            for (std::int64_t k1 = 0; k1 < c.kernel[1]; ++k1) {
                const std::int64_t i1 = o[1] * c.stride[1] + k1 * c.dilation[1] - c.pad[1];
                for (std::int64_t k2 = 0; k2 < c.kernel[2]; ++k2) {
                    const std::int64_t i2 = o[2] * c.stride[2] + k2 * c.dilation[2] - c.pad[2];
                    const bool inside = i0 >= 0 && i0 < c.in[0] && i1 >= 0 && i1 < c.in[1] &&
                                        i2 >= 0 && i2 < c.in[2];
                    *patch++ = inside ? plane[(i0 * c.in[1] + i1) * c.in[2] + i2] : T{0};
                }
            }
        }
    }
}

}  // namespace int_conv_detail

// The geometry of an ``N``-d convolution (``N`` of 1, 2 or 3) from its per-axis
// extents, strides, padding and dilation.
inline IntConvGeometry int_conv_geometry(int batch,
                                         int groups,
                                         int cin_g,
                                         int cout_g,
                                         int N,
                                         const int* in,
                                         const int* kernel,
                                         const int* out,
                                         const int* stride,
                                         const int* pad,
                                         const int* dilation) {
    IntConvGeometry c;
    c.batch = static_cast<std::size_t>(batch);
    c.groups = static_cast<std::size_t>(groups);
    c.cin_g = static_cast<std::size_t>(cin_g);
    c.cout_g = static_cast<std::size_t>(cout_g);
    for (int i = 0; i < N; ++i) {
        const int axis = 3 - N + i;
        c.in[axis] = in[i];
        c.kernel[axis] = kernel[i];
        c.out[axis] = out[i];
        c.stride[axis] = stride[i];
        c.pad[axis] = pad[i];
        c.dilation[axis] = dilation[i];
    }
    return c;
}

// ``y = conv(x, w) + bias``, wrapped at ``T``'s width.
//
// Parameters
// ----------
// x : const T*
//     ``batch x (groups * cin_g) x in``, row-major and contiguous.
// w : const T*
//     ``(groups * cout_g) x cin_g x kernel``.
// bias : const T*
//     ``groups * cout_g`` elements.
// y : T*
//     ``batch x (groups * cout_g) x out``, written in full and never read.
// c : IntConvGeometry
//     Extents, strides, padding (zeros), dilation and the group split.
//
// Notes
// -----
// ``cin_g == 0`` is an empty sum: the output is the bias.
template <typename T>
void int_conv_nd(const T* x, const T* w, const T* bias, T* y, const IntConvGeometry& c) {
    const auto elems = [](const std::array<std::int64_t, 3>& d) {
        return static_cast<std::size_t>(d[0] * d[1] * d[2]);
    };
    const std::size_t in_elems = elems(c.in);
    const std::size_t out_elems = elems(c.out);
    const std::size_t patch_len = c.cin_g * elems(c.kernel);
    const std::size_t cout = c.groups * c.cout_g;

    const std::size_t items = c.batch * c.groups * out_elems;
    const std::size_t macs = std::max<std::size_t>(1, patch_len * c.cout_g);
    const std::size_t grain = std::max<std::size_t>(1, int_gemm_detail::kGrainMacs / macs);
    // Allocated here because a task cannot throw.
    std::vector<T> patches(parallel_chunk_count(items, grain) * patch_len);

    parallel_for(items, grain, [&](std::size_t chunk, std::size_t lo, std::size_t hi) {
        T* patch = patches.data() + chunk * patch_len;
        for (std::size_t r = lo; r < hi; ++r) {
            const std::size_t pos = r % out_elems;
            const std::size_t g = (r / out_elems) % c.groups;
            const std::size_t b = r / out_elems / c.groups;
            const auto at = static_cast<std::int64_t>(pos);
            const std::array<std::int64_t, 3> o{at / (c.out[1] * c.out[2]),
                                                (at / c.out[2]) % c.out[1], at % c.out[2]};
            int_conv_detail::gather_patch(x + (b * c.groups + g) * c.cin_g * in_elems, c, o,
                                          in_elems, patch);
            for (std::size_t co = g * c.cout_g; co < (g + 1) * c.cout_g; ++co) {
                const T dot = int_gemm_detail::dot_wrapped(w + co * patch_len, patch, patch_len);
                y[(b * cout + co) * out_elems + pos] = WrappingPlus{}(dot, bias[co]);
            }
        }
    });
}

// ``int_conv_nd`` for the dtype ``dt``, over raw buffers.
//
// Returns
// -------
// bool
//     ``false`` when ``dt`` is not a signed integer dtype, with nothing written.
inline bool int_conv_by_dtype(Dtype dt,
                              const std::byte* x,
                              const std::byte* w,
                              const std::byte* bias,
                              std::byte* y,
                              const IntConvGeometry& c) {
    return visit_int_dtype(dt, [&](auto tag) {
        using T = decltype(tag);
        int_conv_nd<T>(reinterpret_cast<const T*>(x), reinterpret_cast<const T*>(w),
                       reinterpret_cast<const T*>(bias), reinterpret_cast<T*>(y), c);
    });
}

}  // namespace lucid::backend::cpu
