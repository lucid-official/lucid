// lucid/_C/backend/gpu/Rnn.h
//
// Single-layer, single-direction Elman recurrence on the MLX (Metal) stream,
// float32:  h_t = act(X_t @ W_ih.T + h_{t-1} @ W_hh.T + b_ih + b_hh), act
// tanh or relu.  A step is two MLX ops after the input product, so it needs no
// kernel of its own.  BPTT reads nothing but the output.

#pragma once

#include <algorithm>
#include <vector>

#include "Recurrent.h"

namespace lucid::gpu::rnn {

namespace mx = ::mlx::core;
using recurrent::arr;

// The Elman cell, for ``recurrent::forward`` / ``backward``.
struct Cell {
    bool relu = false;

    std::vector<Storage>
    forward_f32(const recurrent::Operands& in, const recurrent::Opts& opts, bool keep) const {
        const int B = opts.batch_size, H = opts.hidden_size;
        const auto Whh_T = mx::contiguous(recurrent::transposed(arr(in.weights[1])));
        return recurrent::run_steps(
            in, opts, mx::add(arr(in.weights[2]), arr(in.weights[3])), 1, keep,
            [&](const mx::array& h, const mx::array& p, int t) {
                const auto pre = mx::addmm(recurrent::step(p, t, B, H), h, Whh_T);
                return std::vector<mx::array>{relu ? mx::maximum(pre, mx::array(0.0f))
                                                   : mx::tanh(pre)};
            });
    }

    // BPTT.  ``kept`` = {output}.
    std::vector<Storage> backward_f32(const Storage& grad_output,
                                      const recurrent::Operands& in,
                                      const std::vector<Storage>& kept,
                                      const recurrent::Opts& opts) const {
        const int T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
        const auto Go = arr(grad_output);
        const auto Out = arr(kept[0]);
        const auto& Whh = arr(in.weights[1]);
        const auto one = mx::array(1.0f);
        auto dh_next = mx::zeros(mx::Shape{1, B, H}, mx::float32);
        std::vector<mx::array> d_pre;  // filled from the last step down
        for (int t = T - 1; t >= 0; --t) {
            const auto h = recurrent::step(Out, t, B, H);
            const auto dh = mx::add(recurrent::step(Go, t, B, H), dh_next);
            // As ``relu``'s own backward: a NaN output passes the gradient on.
            const auto slope =
                relu ? mx::astype(mx::logical_not(mx::less_equal(h, mx::array(0.0f))), mx::float32)
                     : mx::subtract(one, mx::multiply(h, h));
            d_pre.push_back(mx::multiply(dh, slope));
            dh_next = mx::matmul(d_pre.back(), Whh);
        }
        std::reverse(d_pre.begin(), d_pre.end());

        const int N = T * B, I = opts.input_size;
        const auto dP = mx::reshape(mx::concatenate(d_pre, 0), mx::Shape{N, H});
        const auto dP_T = recurrent::transposed(dP);
        const auto h_prev = recurrent::previous_states(in.h0, Out, T, B, H);
        // b_ih and b_hh enter the pre-activation as one sum, so they share dB.
        const auto dB = mx::sum(dP, std::vector<int>{0});
        return recurrent::gradients(
            {mx::reshape(mx::matmul(dP, arr(in.weights[0])), mx::Shape{T, B, I}), dh_next,
             mx::matmul(dP_T, mx::reshape(arr(in.input), mx::Shape{N, I})),
             mx::matmul(dP_T, mx::reshape(h_prev, mx::Shape{N, H})), dB, dB});
    }
};

}  // namespace lucid::gpu::rnn
