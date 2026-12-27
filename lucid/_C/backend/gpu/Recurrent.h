// lucid/_C/backend/gpu/Recurrent.h
//
// What the Metal recurrences (``Lstm.h``, ``Gru.h``, ``Rnn.h``) share: the
// input's part of every step's pre-activation, made a chunk of steps at a
// time, and the launch of a one-thread-per-(row, unit) step kernel.

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "../../core/Dtype.h"
#include "../../core/Storage.h"
#include "../IBackend.h"
#include "BinaryKernelLoad.h"
#include "HalfAccumulation.h"
#include "MlxBridge.h"

namespace lucid::gpu::recurrent {

namespace mx = ::mlx::core;

inline Storage cast(const Storage& s, Dtype to) {
    return Storage{gpu::wrap_mlx_array(
        backend::narrow_to(*std::get<GpuStorage>(s).arr, gpu::to_mlx_dtype(to)), to)};
}

inline std::vector<Storage> cast(const std::vector<Storage>& v, Dtype to) {
    std::vector<Storage> out;
    out.reserve(v.size());
    for (const auto& s : v)
        out.push_back(cast(s, to));
    return out;
}

inline const mx::array& arr(const Storage& s) {
    return *std::get<GpuStorage>(s).arr;
}

inline Storage wrap(const mx::array& a, Dtype dt) {
    return Storage{gpu::wrap_mlx_array(mx::contiguous(a), dt)};
}

// Steps [first, first + n) of a (T, B, W) array.
inline mx::array step_range(const mx::array& a, int first, int n, int B, int W) {
    return mx::slice(a, mx::Shape{first, 0, 0}, mx::Shape{first + n, B, W});
}

// Block t of a (T, B, W) array, as (1, B, W).
inline mx::array step(const mx::array& a, int t, int B, int W) {
    return step_range(a, t, 1, B, W);
}

inline mx::array transposed(const mx::array& a) {
    return mx::transpose(a, std::vector<int>{1, 0});
}

// Bytes of input product a forward holds at once.
inline constexpr std::size_t kInputChunkBytes = std::size_t{4} << 20;

// ``x_t @ W.T + b`` for every step of a (T, B, I) ``x``, as (n, B, G) blocks of
// n steps: all T at once would be several times the size of the input.  Ask
// for the steps in order.
class InputProduct {
public:
    InputProduct(
        const mx::array& x, const mx::array& W, const mx::array& bias, int T, int B, int I, int G)
        : x_(x),
          W_T_(transposed(W)),
          bias_(bias),
          T_(T),
          B_(B),
          I_(I),
          G_(G),
          chunk_(static_cast<int>(std::max<std::size_t>(
              1,
              kInputChunkBytes /
                  std::max<std::size_t>(1, sizeof(float) * static_cast<std::size_t>(B) * G)))) {}

    // The block holding step t, and the step's index in it.
    std::pair<const mx::array&, int> at(int t) {
        if (t % chunk_ == 0) {
            const int n = std::min(chunk_, T_ - t);
            const auto x = mx::reshape(step_range(x_, t, n, B_, I_), mx::Shape{n * B_, I_});
            // ``addmm`` adds the bias into the product's own buffer.
            part_ = mx::contiguous(mx::reshape(mx::addmm(bias_, x, W_T_), mx::Shape{n, B_, G_}));
        }
        return {*part_, t % chunk_};
    }

private:
    mx::array x_, W_T_, bias_;
    int T_, B_, I_, G_, chunk_;
    std::optional<mx::array> part_;
};

// The sigmoid and tanh of MLX's own Metal ``Sigmoid`` and ``Tanh``, so that a
// gate rounds the same here as in ``mx::sigmoid`` / ``mx::tanh``.
inline const char* activation_src() {
    return R"(
inline float lucid_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return x < 0.0f ? y : 1.0f - y;
}
inline float lucid_tanh(float x) {
    return metal::precise::tanh(x);
}
)";
}

// One thread per (row, unit).  ``a`` is the (1, B, H) operand the grid is
// counted from; a body reads ``H``, ``B``, the unit ``k`` and the ``row``.
inline mx::fast::CustomKernelFunction make_kernel(const char* name,
                                                  const std::vector<std::string>& inputs,
                                                  const std::vector<std::string>& outputs,
                                                  const std::string& body) {
    return mx::fast::metal_kernel(name, inputs, outputs,
                                  std::string(backend::unary_elem_index_src()) + R"(
        const uint64_t H = uint64_t(uint(a_shape[a_ndim - 1]));
        const uint64_t B = uint64_t(uint(a_shape[a_ndim - 2]));
        const uint64_t k = elem % H;
        const uint64_t row = elem / H;
    )" + body,
                                  activation_src());
}

inline std::vector<mx::array> launch(const mx::fast::CustomKernelFunction& kernel,
                                     const std::vector<mx::array>& inputs,
                                     const std::vector<mx::Shape>& shapes,
                                     int B,
                                     int H) {
    // One thread per (row, unit), whatever the widths of the outputs.
    const std::size_t n = static_cast<std::size_t>(B) * static_cast<std::size_t>(H);
    std::vector<mx::Dtype> dtypes(shapes.size(), mx::float32);
    if (n == 0) {
        std::vector<mx::array> empty;
        for (const auto& shape : shapes)
            empty.push_back(mx::zeros(shape, mx::float32));
        return empty;
    }
    const auto grid = backend::metal_launch_1d(n);
    return kernel(inputs, shapes, dtypes, grid.grid, grid.threadgroup, {}, std::nullopt, false, {});
}

using Opts = backend::IBackend::RecurrentOpts;

// What a GRU or Elman layer is run on: ``weights`` is
// ``[W_ih, W_hh, b_ih, b_hh]``.
struct Operands {
    const Storage& input;
    const Storage& h0;
    const std::vector<Storage>& weights;
};

// A cell (``gru::Cell``, ``rnn::Cell``) is its two float32 halves:
// ``forward_f32(operands, opts, keep)`` returning {output[, kept...]} and
// ``backward_f32(grad_output, operands, kept, opts)`` returning
// {dX, dh0, dW_ih, dW_hh, db_ih, db_hh}.  16-bit operands run on float32
// copies and the results round back to ``dt``; what is kept stays float32.
template <class Cell>
std::vector<Storage>
forward(const Cell& cell, const Operands& in, const Opts& opts, bool keep, Dtype dt) {
    if (!is_half_float(dt))
        return cell.forward_f32(in, opts, keep);
    const auto input = cast(in.input, Dtype::F32), h0 = cast(in.h0, Dtype::F32);
    const auto weights = cast(in.weights, Dtype::F32);
    auto res = cell.forward_f32({input, h0, weights}, opts, keep);
    res[0] = cast(res[0], dt);
    return res;
}

template <class Cell>
std::vector<Storage> backward(const Cell& cell,
                              const Storage& grad_output,
                              const Operands& in,
                              const std::vector<Storage>& kept,
                              const Opts& opts,
                              Dtype dt) {
    if (!is_half_float(dt))
        return cell.backward_f32(grad_output, in, kept, opts);
    const auto input = cast(in.input, Dtype::F32), h0 = cast(in.h0, Dtype::F32);
    const auto weights = cast(in.weights, Dtype::F32);
    return cast(cell.backward_f32(cast(grad_output, Dtype::F32), {input, h0, weights}, kept, opts),
                dt);
}

// The forward over time of a one-state cell with ``gates`` pre-activations a
// unit.  ``step(h, p, t)`` returns {h_t} and, with ``keep``, what else the
// backward reads of that step; ``p`` block ``t`` holds that step's
// ``x @ W_ih.T + bias``.  Returns {output[, output, kept]}: the second
// ``output`` is a handle of its own for the backward to hold, so that a write
// into the caller's does not reach it.
template <class Step>
std::vector<Storage> run_steps(
    const Operands& in, const Opts& opts, const mx::array& bias, int gates, bool keep, Step step) {
    const int T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
    InputProduct from_input(arr(in.input), arr(in.weights[0]), bias, T, B, opts.input_size,
                            gates * H);
    auto h = mx::reshape(arr(in.h0), mx::Shape{1, B, H});
    std::vector<mx::array> outputs, kept;
    for (int t = 0; t < T; ++t) {
        const auto [p, local] = from_input.at(t);
        auto res = step(h, p, local);
        h = res[0];
        outputs.push_back(h);
        if (res.size() > 1)
            kept.push_back(res[1]);
    }
    const auto out = mx::contiguous(mx::concatenate(outputs, 0));
    std::vector<Storage> result{wrap(out, Dtype::F32)};
    if (keep)
        result.push_back(wrap(out, Dtype::F32));
    if (!kept.empty())
        result.push_back(wrap(mx::concatenate(kept, 0), Dtype::F32));
    return result;
}

// {dX, dh0, dW_ih, dW_hh, db_ih, db_hh} of a backward, from the arrays.
inline std::vector<Storage> gradients(const std::vector<mx::array>& grads) {
    std::vector<Storage> out;
    out.reserve(grads.size());
    for (const auto& a : grads)
        out.push_back(wrap(a, Dtype::F32));
    return out;
}

// What each step reads of the one before it: ``h0``, then the outputs of steps
// 0 .. T - 2, as (T, B, H).
inline mx::array previous_states(const Storage& h0, const mx::array& output, int T, int B, int H) {
    auto prev = mx::reshape(arr(h0), mx::Shape{1, B, H});
    if (T > 1)
        prev = mx::concatenate(std::vector<mx::array>{prev, mx::slice(output, mx::Shape{0, 0, 0},
                                                                      mx::Shape{T - 1, B, H})},
                               0);
    return mx::contiguous(prev);
}

}  // namespace lucid::gpu::recurrent
