// lucid/_C/backend/gpu/IntConv.h
//
// The integer convolution on the GPU stream, exact at the dtype's width.
//
// MLX convolves only inexact types, so the input patches are laid out by
// slicing (one strided slice of the padded input per kernel tap) and multiplied
// by the flattened weight with the exact ``int_matmul`` of ``IntGemm.h``.  The
// result equals the CPU kernel's (``backend/cpu/IntConv.h``) bit for bit.
//
// The patches of a whole convolution hold ``B * Cin * K * O`` elements, past a
// gigabyte for an int64 batch of ordinary image size, so they are formed a
// block of the batch and of the leading output axis at a time, each block at
// most ``kIntConvPatchElems`` elements -- except that a block is never smaller
// than one batch item's single step along that axis.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

#include "IntGemm.h"

namespace lucid::gpu {

// Most patch elements one block forms: 128 MiB of int64.
inline constexpr std::int64_t kIntConvPatchElems = std::int64_t{1} << 24;

namespace int_conv_detail {

inline ::mlx::core::array join(std::vector<::mlx::core::array> parts, int axis) {
    if (parts.size() == 1)
        return parts.front();
    return ::mlx::core::concatenate(std::move(parts), axis);
}

// The parts of one convolution that stay fixed across its blocks.  ``padded``
// is the input with its zero padding, ``B x Cin x spatial``.
struct Layout {
    ::mlx::core::array padded;
    std::vector<int> kernel;
    std::vector<int> out;
    std::vector<int> stride;
    std::vector<int> dilation;
    int cin_g;
};

// The patches of group ``g`` for batch items ``[b0, b1)`` and leading output
// positions ``[a0, a1)``, as ``(b1 - b0) x (cin_g * K) x positions``.  Its
// taps run channel-major, like a flattened weight row.
inline ::mlx::core::array patches(const Layout& l, int g, int b0, int b1, int a0, int a1) {
    const int N = static_cast<int>(l.kernel.size());
    int taps = 1;
    for (int k : l.kernel)
        taps *= k;
    std::int64_t positions = a1 - a0;
    for (int i = 1; i < N; ++i)
        positions *= l.out[i];

    std::vector<::mlx::core::array> slices;
    slices.reserve(static_cast<std::size_t>(taps));
    for (int t = 0; t < taps; ++t) {
        ::mlx::core::Shape start(N + 2, 0);
        ::mlx::core::Shape stop(N + 2, 0);
        ::mlx::core::Shape step(N + 2, 1);
        start[0] = b0;
        stop[0] = b1;
        start[1] = g * l.cin_g;
        stop[1] = (g + 1) * l.cin_g;
        int rest = t;
        for (int i = N - 1; i >= 0; --i) {
            const int k = rest % l.kernel[i];
            rest /= l.kernel[i];
            const int first = i == 0 ? a0 : 0;
            const int count = i == 0 ? a1 - a0 : l.out[i];
            start[i + 2] = first * l.stride[i] + k * l.dilation[i];
            stop[i + 2] = start[i + 2] + (count - 1) * l.stride[i] + 1;
            step[i + 2] = l.stride[i];
        }
        slices.push_back(::mlx::core::slice(l.padded, start, stop, step));
    }
    const ::mlx::core::Shape flat{static_cast<::mlx::core::ShapeElem>(b1 - b0),
                                  static_cast<::mlx::core::ShapeElem>(l.cin_g * taps),
                                  static_cast<::mlx::core::ShapeElem>(positions)};
    return ::mlx::core::reshape(::mlx::core::stack(slices, 2), flat);
}

}  // namespace int_conv_detail

// ``conv(x, w) + bias`` for the signed integer dtype of the operands, wrapped
// at that dtype's width.
//
// Parameters
// ----------
// x, w, bias : mlx::core::array
//     ``B x Cin x spatial``, ``Cout x Cin/groups x kernel`` and ``Cout``, of
//     one integer dtype, none of them empty.
// stride, pad, dilation, out : std::vector<int>
//     One entry per spatial axis; ``out`` is the output's spatial extents.
// groups : int
//     Divides ``Cin`` and ``Cout``.
//
// Returns
// -------
// mlx::core::array
//     ``B x Cout x out``, in the operands' dtype.
inline ::mlx::core::array int_conv_nd(const ::mlx::core::array& x,
                                      const ::mlx::core::array& w,
                                      const ::mlx::core::array& bias,
                                      const std::vector<int>& stride,
                                      const std::vector<int>& pad,
                                      const std::vector<int>& dilation,
                                      const std::vector<int>& out,
                                      int groups) {
    const int N = static_cast<int>(out.size());
    const int B = static_cast<int>(x.shape(0));
    const int cin_g = static_cast<int>(x.shape(1)) / groups;
    const int cout = static_cast<int>(w.shape(0));
    const int cout_g = cout / groups;

    std::vector<std::pair<int, int>> width(N + 2, {0, 0});
    std::vector<int> kernel(N);
    std::int64_t taps = 1;
    std::int64_t inner = 1;
    for (int i = 0; i < N; ++i) {
        width[i + 2] = {pad[i], pad[i]};
        kernel[i] = static_cast<int>(w.shape(i + 2));
        taps *= kernel[i];
        if (i > 0)
            inner *= out[i];
    }
    const int_conv_detail::Layout layout{
        ::mlx::core::pad(x, width, ::mlx::core::array(0, x.dtype())),
        kernel,
        out,
        stride,
        dilation,
        cin_g};

    // Elements of one batch item's patches for one step of the leading axis.
    const std::int64_t step_elems = std::max<std::int64_t>(1, cin_g * taps * inner);
    const int a_block =
        static_cast<int>(std::clamp<std::int64_t>(kIntConvPatchElems / step_elems, 1, out[0]));
    const int b_block = static_cast<int>(
        std::clamp<std::int64_t>(kIntConvPatchElems / (step_elems * a_block), 1, B));
    const bool blocked = a_block < out[0] || b_block < B;

    std::vector<::mlx::core::array> group_parts;
    for (int g = 0; g < groups; ++g) {
        ::mlx::core::Shape w_start(w.ndim(), 0);
        ::mlx::core::Shape w_stop = w.shape();
        w_start[0] = g * cout_g;
        w_stop[0] = (g + 1) * cout_g;
        const auto w_mat = ::mlx::core::reshape(
            ::mlx::core::slice(w, w_start, w_stop),
            ::mlx::core::Shape{static_cast<::mlx::core::ShapeElem>(cout_g),
                               static_cast<::mlx::core::ShapeElem>(cin_g * taps)});

        std::vector<::mlx::core::array> batch_parts;
        for (int b0 = 0; b0 < B; b0 += b_block) {
            const int b1 = std::min(B, b0 + b_block);
            std::vector<::mlx::core::array> a_parts;
            for (int a0 = 0; a0 < out[0]; a0 += a_block) {
                const int a1 = std::min(out[0], a0 + a_block);
                ::mlx::core::Shape shape{static_cast<::mlx::core::ShapeElem>(b1 - b0),
                                         static_cast<::mlx::core::ShapeElem>(cout_g),
                                         static_cast<::mlx::core::ShapeElem>(a1 - a0)};
                shape.insert(shape.end(), out.begin() + 1, out.end());
                auto y = ::mlx::core::reshape(
                    int_matmul(w_mat, int_conv_detail::patches(layout, g, b0, b1, a0, a1)), shape);
                // Left lazy, every block's patches could be live at once.
                if (blocked)
                    ::mlx::core::eval(y);
                a_parts.push_back(std::move(y));
            }
            batch_parts.push_back(int_conv_detail::join(std::move(a_parts), 2));
        }
        group_parts.push_back(int_conv_detail::join(std::move(batch_parts), 0));
    }

    ::mlx::core::Shape bias_shape(N + 2, 1);
    bias_shape[1] = static_cast<::mlx::core::ShapeElem>(cout);
    return ::mlx::core::add(int_conv_detail::join(std::move(group_parts), 1),
                            ::mlx::core::reshape(bias, bias_shape));
}

}  // namespace lucid::gpu
