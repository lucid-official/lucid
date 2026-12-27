// lucid/_C/backend/gpu/Gru.h
//
// Single-layer, single-direction GRU on the MLX (Metal) stream, float32.  Each
// step is one matmul (h_{t-1} @ W_hh.T) and one Metal kernel:
//   p = X_t @ W_ih.T + b_ih                      (B, 3H), for many steps at once
//   R = h_{t-1} @ W_hh.T                          (B, 3H)
//   r, z = sigmoid(p + R + b_hh) on the first two blocks
//   q = R + b_hh on the third;  n = tanh(p + r * q)
//   h_t = (1 - z) * n + z * h_{t-1}
// ``b_hh`` sits inside ``r * (...)``, so it cannot join the input product.  A
// forward that keeps saves {r, z, n, q} of every step in ``gates``, (T, B, 4H).
// BPTT runs one kernel and one matmul per step and takes dX, dW_ih, dW_hh and
// the bias gradients as one product each over all steps.

#pragma once

#include <algorithm>
#include <vector>

#include "Recurrent.h"

namespace lucid::gpu::gru {

namespace mx = ::mlx::core;
using recurrent::arr;

// One forward step.  ``a`` = h_{t-1}; returns {h_t[, gates]}.
inline std::vector<mx::array> cell_step(const mx::array& h_prev,
                                        const mx::array& p,
                                        const mx::array& R,
                                        const mx::array& bh,
                                        int t,
                                        int B,
                                        int H,
                                        bool keep) {
    static const std::string body = R"(
        const uint64_t at = (uint64_t(t) * B + row) * 3 * H;
        const uint64_t own = row * 3 * H;
        const float r = lucid_sigmoid(p[at + k] + R[own + k] + bh[k]);
        const float z = lucid_sigmoid(p[at + H + k] + R[own + H + k] + bh[H + k]);
        const float q = R[own + 2 * H + k] + bh[2 * H + k];
        const float n = lucid_tanh(p[at + 2 * H + k] + r * q);
        h_out[elem] = (1.0f - z) * n + z * a[elem];
    )";
    static const auto plain =
        recurrent::make_kernel("lucid_gru_step", {"a", "p", "R", "bh", "t"}, {"h_out"}, body);
    static const auto saving = recurrent::make_kernel(
        "lucid_gru_step_saving", {"a", "p", "R", "bh", "t"}, {"h_out", "gates"}, body + R"(
        gates[row * 4 * H + k] = r;
        gates[row * 4 * H + H + k] = z;
        gates[row * 4 * H + 2 * H + k] = n;
        gates[row * 4 * H + 3 * H + k] = q;
    )");
    std::vector<mx::Shape> shapes{{1, B, H}};
    if (keep)
        shapes.push_back({1, B, 4 * H});
    return recurrent::launch(keep ? saving : plain, {h_prev, p, R, bh, mx::array(t, mx::uint32)},
                             shapes, B, H);
}

// One backward step.  ``a`` is what reaches dL/dh_t from step t + 1, ``go``
// step t of which is added.  Returns {hidden-side gradient of the three
// pre-activations [r, z, n * r] (1, B, 3H), input-side gradient of n's
// (1, B, H), the part of dL/dh_{t-1} that passes through ``z`` (1, B, H)}.
inline std::vector<mx::array> gate_step(const mx::array& dh_next,
                                        const mx::array& gates,
                                        const mx::array& h_prev,
                                        const mx::array& go,
                                        int t,
                                        int B,
                                        int H) {
    static const auto kernel = recurrent::make_kernel(
        "lucid_gru_gate_grad", {"a", "gates", "hp", "go", "t"}, {"d_hidden", "d_n", "d_pass"},
        R"(
        const uint64_t at = (uint64_t(t) * B + row) * 4 * H;
        const uint64_t cell = uint64_t(t) * B * H + elem;
        const float r = gates[at + k];
        const float z = gates[at + H + k];
        const float n = gates[at + 2 * H + k];
        const float q = gates[at + 3 * H + k];
        const float d = go[cell] + a[elem];
        const float dn = d * (1.0f - z) * (1.0f - n * n);
        d_hidden[row * 3 * H + k] = dn * q * (r * (1.0f - r));
        d_hidden[row * 3 * H + H + k] = d * (hp[cell] - n) * (z * (1.0f - z));
        d_hidden[row * 3 * H + 2 * H + k] = dn * r;
        d_n[elem] = dn;
        d_pass[elem] = d * z;
    )");
    return recurrent::launch(kernel, {dh_next, gates, h_prev, go, mx::array(t, mx::uint32)},
                             {{1, B, 3 * H}, {1, B, H}, {1, B, H}}, B, H);
}

// The GRU cell, for ``recurrent::forward`` / ``backward``.
struct Cell {
    // Keeps the gates, (T, B, 4H).
    std::vector<Storage>
    forward_f32(const recurrent::Operands& in, const recurrent::Opts& opts, bool keep) const {
        const int B = opts.batch_size, H = opts.hidden_size;
        const auto Whh_T = mx::contiguous(recurrent::transposed(arr(in.weights[1])));  // (H, 3H)
        const auto bh = mx::contiguous(arr(in.weights[3]));
        return recurrent::run_steps(in, opts, arr(in.weights[2]), 3, keep,
                                    [&](const mx::array& h, const mx::array& p, int t) {
                                        return cell_step(h, p, mx::matmul(h, Whh_T), bh, t, B, H,
                                                         keep);
                                    });
    }

    // BPTT.  ``kept`` = {output, gates}.
    std::vector<Storage> backward_f32(const Storage& grad_output,
                                      const recurrent::Operands& in,
                                      const std::vector<Storage>& kept,
                                      const recurrent::Opts& opts) const {
        const int T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
        // Once here: a kernel would otherwise copy a strided operand at every step.
        const auto Go = mx::contiguous(arr(grad_output));
        const auto Gates = mx::contiguous(arr(kept[1]));
        const auto h_prev = recurrent::previous_states(in.h0, arr(kept[0]), T, B, H);
        const auto& Whh = arr(in.weights[1]);

        auto dh_next = mx::zeros(mx::Shape{1, B, H}, mx::float32);
        std::vector<mx::array> d_hidden, d_n;  // filled from the last step down
        for (int t = T - 1; t >= 0; --t) {
            auto grads = gate_step(dh_next, Gates, h_prev, Go, t, B, H);
            d_hidden.push_back(grads[0]);
            d_n.push_back(grads[1]);
            dh_next = mx::addmm(grads[2], grads[0], Whh);
        }
        std::reverse(d_hidden.begin(), d_hidden.end());
        std::reverse(d_n.begin(), d_n.end());

        const int N = T * B;  // rows of every step together
        const auto dH = mx::reshape(mx::concatenate(d_hidden, 0), mx::Shape{N, 3 * H});
        // The input side of r and z is the hidden side's; n's lacks the factor r.
        const auto dI = mx::concatenate(
            std::vector<mx::array>{mx::slice(dH, mx::Shape{0, 0}, mx::Shape{N, 2 * H}),
                                   mx::reshape(mx::concatenate(d_n, 0), mx::Shape{N, H})},
            1);
        const int I = opts.input_size;
        return recurrent::gradients(
            {mx::reshape(mx::matmul(dI, arr(in.weights[0])), mx::Shape{T, B, I}), dh_next,
             mx::matmul(recurrent::transposed(dI), mx::reshape(arr(in.input), mx::Shape{N, I})),
             mx::matmul(recurrent::transposed(dH), mx::reshape(h_prev, mx::Shape{N, H})),
             mx::sum(dI, std::vector<int>{0}), mx::sum(dH, std::vector<int>{0})});
    }
};

}  // namespace lucid::gpu::gru
