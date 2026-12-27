// lucid/_C/backend/gpu/Lstm.h
//
// Single-layer, single-direction LSTM on the MLX (Metal) stream, float32.
// :class:`GpuBackend` checks the configuration and runs the 16-bit formats
// through these in float32 (``cast`` below): the recurrence sums T steps of
// gradient into the weights, which half precision cannot hold.  The saved
// gate and cell trajectories therefore stay float32, exactly as on CPU.
//
// The input is multiplied by W_ih for many steps at once.  Each timestep is then one
// matmul (h_prev @ W_hh.T) and one Metal kernel that does the rest:
//   raw = (X_t @ W_ih.T + b_ih + b_hh) + h_prev @ W_hh.T        (B, 4H)
//   i, f = sigmoid(raw[:, :H]), sigmoid(raw[:, H:2H])
//   g    = tanh(raw[:, 2H:3H])
//   o    = sigmoid(raw[:, 3H:4H])
//   c    = f * c_prev + i * g
//   h_raw= o * tanh(c)
//   h    = (proj > 0) ? h_raw @ W_hr.T : h_raw
// Saved for BPTT: per-step gate post-activations (i, f, g, o concatenated)
// in ``gates_all`` of shape (T, B, 4H), and the cell trajectory in
// ``cells_all`` of shape (T+1, B, H) where cells_all[0] = c0 and
// cells_all[t+1] = c_t.  A forward that keeps nothing writes neither.
//
// BPTT runs one kernel and one matmul (into dh_{t-1}) per step, and takes
// dX, dW_ih, dW_hh and db as one product each over all steps afterwards.

#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "../IBackend.h"
#include "Recurrent.h"

namespace lucid::gpu::lstm {

namespace mx = ::mlx::core;
using recurrent::arr;
using recurrent::cast;
using recurrent::launch;
using recurrent::make_kernel;
using recurrent::step;
using recurrent::step_range;
using recurrent::transposed;
using recurrent::wrap;

// One forward step.  ``a`` = c_{t-1}, ``p`` = the input's part of every step's
// pre-activation (T, B, 4H), ``r`` = h_{t-1} @ W_hh.T.  Returns
// {o * tanh(c), c[, gates]}, each (1, B, ·).
inline std::vector<mx::array> cell_step(const mx::array& c_prev,
                                        const mx::array& p,
                                        const mx::array& r,
                                        int t,
                                        int B,
                                        int H,
                                        bool keep) {
    static const std::string body = R"(
        const uint64_t own = row * 4 * H;
        const uint64_t at = (uint64_t(t) * B + row) * 4 * H;
        const float i = lucid_sigmoid(p[at + k] + r[own + k]);
        const float f = lucid_sigmoid(p[at + H + k] + r[own + H + k]);
        const float g = lucid_tanh(p[at + 2 * H + k] + r[own + 2 * H + k]);
        const float o = lucid_sigmoid(p[at + 3 * H + k] + r[own + 3 * H + k]);
        const float c = f * a[elem] + i * g;
        c_out[elem] = c;
        h_out[elem] = o * lucid_tanh(c);
    )";
    static const auto plain =
        make_kernel("lucid_lstm_step", {"a", "p", "r", "t"}, {"h_out", "c_out"}, body);
    static const auto saving = make_kernel("lucid_lstm_step_saving", {"a", "p", "r", "t"},
                                           {"h_out", "c_out", "gates"}, body + R"(
        gates[own + k] = i;
        gates[own + H + k] = f;
        gates[own + 2 * H + k] = g;
        gates[own + 3 * H + k] = o;
    )");
    std::vector<mx::Shape> shapes{{1, B, H}, {1, B, H}};
    if (keep)
        shapes.push_back({1, B, 4 * H});
    return launch(keep ? saving : plain, {c_prev, p, r, mx::array(t, mx::uint32)}, shapes, B, H);
}

// One backward step: chain dL/dh_t (size-H basis) and the cell gradient ``a``
// carried from step t + 1 through the gates of step t.  dL/dh_t is ``dh``, plus
// step t of ``go`` where that is given.  Returns {d(pre-activation) for
// [i, f, g, o] (1, B, 4H), dL/dc_{t-1} (1, B, H)}.
inline std::vector<mx::array> gate_step(const mx::array& dc,
                                        const mx::array& gates,
                                        const mx::array& cells,
                                        const mx::array& dh,
                                        const std::optional<mx::array>& go,
                                        int t,
                                        int B,
                                        int H) {
    static const std::string body = R"(
        const uint64_t own = row * 4 * H;
        const uint64_t at = (uint64_t(t) * B + row) * 4 * H;
        const uint64_t cell = uint64_t(t) * B * H + elem;
        const float i = gates[at + k];
        const float f = gates[at + H + k];
        const float g = gates[at + 2 * H + k];
        const float o = gates[at + 3 * H + k];
        const float tc = lucid_tanh(cells[cell + B * H]);
        const float dc_k = hidden * o * (1.0f - tc * tc) + a[elem];
        d_gates[own + k] = dc_k * g * (i * (1.0f - i));
        d_gates[own + H + k] = dc_k * cells[cell] * (f * (1.0f - f));
        d_gates[own + 2 * H + k] = dc_k * i * (1.0f - g * g);
        d_gates[own + 3 * H + k] = hidden * tc * (o * (1.0f - o));
        dc_prev[elem] = dc_k * f;
    )";
    static const auto carried =
        make_kernel("lucid_lstm_gate_grad", {"a", "gates", "cells", "dh", "t"},
                    {"d_gates", "dc_prev"}, "const float hidden = dh[elem];\n" + body);
    static const auto summed =
        make_kernel("lucid_lstm_gate_grad_summed", {"a", "gates", "cells", "dh", "go", "t"},
                    {"d_gates", "dc_prev"},
                    "const float hidden = go[uint64_t(t) * B * H + elem] + dh[elem];\n" + body);
    std::vector<mx::array> inputs{dc, gates, cells, dh};
    if (go)
        inputs.push_back(*go);
    inputs.push_back(mx::array(t, mx::uint32));
    return launch(go ? summed : carried, inputs, {{1, B, 4 * H}, {1, B, H}}, B, H);
}

// ``forward`` on float32 operands.
inline std::vector<Storage> forward_f32(const Storage& input,
                                        const Storage& h0,
                                        const Storage& c0,
                                        const std::vector<Storage>& weights,
                                        const backend::IBackend::LstmOpts& opts,
                                        Dtype dt,
                                        bool keep) {
    const int T = opts.seq_len, B = opts.batch_size, I = opts.input_size;
    const int H = opts.hidden_size, P = opts.proj_size, Hrec = P > 0 ? P : H;

    // h0 / c0 arrive (1, B, ·), and the recurrence keeps that rank.
    auto h = mx::reshape(arr(h0), mx::Shape{1, B, Hrec});
    auto c = mx::reshape(arr(c0), mx::Shape{1, B, H});
    const auto Whh_T = mx::contiguous(transposed(arr(weights[1])));  // (Hrec, 4H)
    const auto bias = mx::add(arr(weights[2]), arr(weights[3]));
    std::optional<mx::array> Whr_T;
    if (P > 0)
        Whr_T = mx::contiguous(transposed(arr(weights[4])));  // (H, P)
    recurrent::InputProduct from_input(arr(input), arr(weights[0]), bias, T, B, I, 4 * H);

    std::vector<mx::array> outputs, gates_steps, cells_steps{c};
    for (int t = 0; t < T; ++t) {
        const auto [p, local] = from_input.at(t);
        auto cell = cell_step(c, p, mx::matmul(h, Whh_T), local, B, H, keep);
        c = cell[1];
        h = Whr_T ? mx::matmul(cell[0], *Whr_T) : cell[0];
        outputs.push_back(h);
        if (keep) {
            gates_steps.push_back(cell[2]);
            cells_steps.push_back(c);
        }
    }

    std::vector<Storage> result{wrap(mx::concatenate(outputs, 0), dt),
                                wrap(mx::reshape(h, mx::Shape{B, Hrec}), dt),
                                wrap(mx::reshape(c, mx::Shape{B, H}), dt)};
    if (keep) {
        result.push_back(wrap(mx::concatenate(gates_steps, 0), dt));
        result.push_back(wrap(mx::concatenate(cells_steps, 0), dt));
    }
    return result;
}

// Returns {output, hn, cn}, and with ``keep`` also {gates_all, cells_all}.  The
// 16-bit formats run in float32 and round {output, hn, cn}; the saved
// trajectories stay float32.
inline std::vector<Storage> forward(const Storage& input,
                                    const Storage& h0,
                                    const Storage& c0,
                                    const std::vector<Storage>& weights,
                                    const backend::IBackend::LstmOpts& opts,
                                    Dtype dt,
                                    bool keep) {
    if (!is_half_float(dt))
        return forward_f32(input, h0, c0, weights, opts, dt, keep);
    auto res = forward_f32(cast(input, Dtype::F32), cast(h0, Dtype::F32), cast(c0, Dtype::F32),
                           cast(weights, Dtype::F32), opts, Dtype::F32, keep);
    for (std::size_t i = 0; i < 3; ++i)
        res[i] = cast(res[i], dt);
    return res;
}

// BPTT.  Returns {dX, dh0, dc0, dW_ih, dW_hh, db_ih, db_hh[, dW_hr]}.
inline std::vector<Storage> backward(const Storage& grad_output,
                                     const Storage& grad_hn,
                                     const Storage& grad_cn,
                                     const Storage& input,
                                     const Storage& h0,
                                     const std::vector<Storage>& weights,
                                     const Storage& gates_all,
                                     const Storage& cells_all,
                                     const backend::IBackend::LstmOpts& opts,
                                     Dtype dt) {
    const int T = opts.seq_len, B = opts.batch_size, I = opts.input_size;
    const int H = opts.hidden_size, P = opts.proj_size, Hrec = P > 0 ? P : H, fH = 4 * H;
    // Once here: a kernel would otherwise copy a strided operand at every step.
    const auto Gates = mx::contiguous(arr(gates_all));  // (T, B, 4H)
    const auto Cells = mx::contiguous(arr(cells_all));  // (T+1, B, H)
    const auto Go = mx::contiguous(arr(grad_output));   // (T, B, Hrec)
    const auto& Wih = arr(weights[0]);
    const auto& Whh = arr(weights[1]);
    std::optional<mx::array> Whr;
    if (P > 0)
        Whr = arr(weights[4]);  // (P, H)

    auto dh_next = mx::contiguous(mx::reshape(arr(grad_hn), mx::Shape{1, B, Hrec}));
    auto dc_next = mx::contiguous(mx::reshape(arr(grad_cn), mx::Shape{1, B, H}));
    // Filled from the last step down to step 0.
    std::vector<mx::array> d_gates, d_hidden;
    for (int t = T - 1; t >= 0; --t) {
        std::vector<mx::array> grads;
        if (Whr) {
            d_hidden.push_back(mx::add(step(Go, t, B, Hrec), dh_next));
            const auto dh = mx::matmul(d_hidden.back(), *Whr);
            grads = gate_step(dc_next, Gates, Cells, dh, std::nullopt, t, B, H);
        } else {
            grads = gate_step(dc_next, Gates, Cells, dh_next, Go, t, B, H);
        }
        d_gates.push_back(grads[0]);
        dc_next = grads[1];
        dh_next = mx::matmul(grads[0], Whh);
    }
    std::reverse(d_gates.begin(), d_gates.end());
    std::reverse(d_hidden.begin(), d_hidden.end());

    const int N = T * B;  // rows of every step together
    const auto dG = mx::reshape(mx::concatenate(d_gates, 0), mx::Shape{N, fH});
    const auto dG_T = transposed(dG);
    const auto dX = mx::reshape(mx::matmul(dG, Wih), mx::Shape{T, B, I});
    const auto dWih = mx::matmul(dG_T, mx::reshape(arr(input), mx::Shape{N, I}));
    const auto dB = mx::sum(dG, std::vector<int>{0});

    // o_t * tanh(c_t) of every step, and from it the recurrent input of each:
    // h0, then the (possibly projected) value of the step before.
    const auto h_raw =
        mx::multiply(mx::slice(Gates, mx::Shape{0, 0, 3 * H}, mx::Shape{T, B, fH}),
                     mx::tanh(mx::slice(Cells, mx::Shape{1, 0, 0}, mx::Shape{T + 1, B, H})));
    auto h_prev = mx::reshape(arr(h0), mx::Shape{1, B, Hrec});
    if (T > 1) {
        auto earlier = mx::slice(h_raw, mx::Shape{0, 0, 0}, mx::Shape{T - 1, B, H});
        if (Whr)
            earlier = mx::matmul(earlier, transposed(*Whr));
        h_prev = mx::concatenate(std::vector<mx::array>{h_prev, earlier}, 0);
    }
    const auto dWhh = mx::matmul(dG_T, mx::reshape(h_prev, mx::Shape{N, Hrec}));

    // b_ih and b_hh enter the pre-activation as one sum, so they share dB.
    // dh0 / dc0 leave in the (1, B, ·) of the h0 / c0 they lead to: a rank-2
    // array reaching that tensor's slice or cat backward fails on its rank.
    std::vector<Storage> result{wrap(dX, dt),   wrap(dh_next, dt), wrap(dc_next, dt),
                                wrap(dWih, dt), wrap(dWhh, dt),    wrap(dB, dt),
                                wrap(dB, dt)};
    if (P > 0) {
        const auto dH = mx::reshape(mx::concatenate(d_hidden, 0), mx::Shape{N, P});
        result.push_back(wrap(mx::matmul(transposed(dH), mx::reshape(h_raw, mx::Shape{N, H})), dt));
    }
    return result;
}

}  // namespace lucid::gpu::lstm
