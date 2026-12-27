// lucid/_C/backend/cpu/Recurrent.h
//
// Single-layer, single-direction GRU and Elman recurrences for the CPU
// backend, in float32 or float64.  As on Metal (``backend/gpu/Recurrent.h``)
// the input's part of the pre-activations, ``x_t @ W_ih.T + bias``, is one
// product for many steps at once; a step then takes one product with the
// state.  Layouts (row-major, sequence-first): input (T, B, I), h0 (1, B, H),
// output (T, B, H), GRU gates (T, B, 4H) holding {r, z, n, q}.
//
//   GRU:    r, z = sigmoid(p + R + b_hh) on the first two blocks of H
//           q = R + b_hh on the third;  n = tanh(p + r * q)
//           h_t = (1 - z) * n + z * h_{t-1},  with R = h_{t-1} @ W_hh.T
//   Elman:  h_t = act(p + h_{t-1} @ W_hh.T)

#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "../../core/Dtype.h"
#include "../../core/Storage.h"
#include "../IBackend.h"
#include "Lstm.h"
#include "Vforce.h"

namespace lucid::backend::cpu::recurrent {

using lstm::alloc;
using lstm::gemm;
using lstm::in;
using lstm::n;
using lstm::out;

using Opts = IBackend::RecurrentOpts;

// Bytes of input product a forward holds at once.
inline constexpr std::size_t kInputChunkBytes = std::size_t{4} << 20;

struct Dims {
    int T, B, I, H;
};

inline Dims dims_of(const Opts& o) noexcept {
    return {o.seq_len, o.batch_size, o.input_size, o.hidden_size};
}

// ``x_t @ W_ih.T + bias`` of every step, a chunk of steps at a time: all T at
// once would be several times the size of the input.  Ask for the steps in
// order.
template <class S>
class InputProduct {
public:
    InputProduct(const Dims& d, const S* x, const S* w, std::vector<S> bias)
        : d_(d), x_(x), w_(w), bias_(std::move(bias)) {
        const std::size_t row = sizeof(S) * n(d.B, static_cast<int>(bias_.size()));
        chunk_ = static_cast<int>(std::clamp<std::size_t>(
            kInputChunkBytes / std::max<std::size_t>(1, row), 1, static_cast<std::size_t>(d.T)));
        part_.resize(n(chunk_, d.B, static_cast<int>(bias_.size())));
    }

    const S* at(int t) {
        const int G = static_cast<int>(bias_.size());
        if (t % chunk_ == 0) {
            const int rows = std::min(chunk_, d_.T - t) * d_.B;
            for (int r = 0; r < rows; ++r)
                std::copy_n(bias_.data(), bias_.size(), part_.data() + n(r, G));
            gemm(false, true, rows, G, d_.I, x_ + n(t, d_.B, d_.I), d_.I, w_, d_.I, S(1),
                 part_.data(), G);
        }
        return part_.data() + n(t % chunk_, d_.B, G);
    }

private:
    Dims d_;
    const S* x_;
    const S* w_;
    std::vector<S> bias_;
    std::vector<S> part_;
    int chunk_ = 1;
};

// Returns {output[, output, gates]}: the second ``output`` is a buffer of its
// own for the backward, so that a write into the caller's does not reach it.
template <class S>
std::vector<Storage> gru_forward(const Storage& input,
                                 const Storage& h0,
                                 const std::vector<Storage>& w,
                                 const Opts& opts,
                                 bool keep,
                                 Dtype dt) {
    const Dims d = dims_of(opts);
    const int B = d.B, H = d.H, G = 3 * H;

    CpuStorage out_s = alloc(n(d.T, B, H), dt);
    CpuStorage gates_s = alloc(keep ? n(d.T, B, 4 * H) : 0, dt);
    S* Y = out<S>(out_s);
    const S* Whh = in<S>(w[1]);
    const S* bh = in<S>(w[3]);

    InputProduct<S> from_input(d, in<S>(input), in<S>(w[0]),
                               std::vector<S>(in<S>(w[2]), in<S>(w[2]) + G));
    // {r, z} before their sigmoid, then {n}; q is read off R.
    std::vector<S> R(n(B, G)), rz(n(B, 2 * H)), nh(n(B, H)), scratch(keep ? 0 : n(B, 4 * H));
    const S* h_prev = in<S>(h0);
    for (int t = 0; t < d.T; ++t) {
        const S* p = from_input.at(t);
        gemm(false, true, B, G, H, h_prev, H, Whh, H, S(0), R.data(), G);
        for (int b = 0; b < B; ++b)
            for (int k = 0; k < 2 * H; ++k)
                rz[n(b, 2 * H) + k] = -(p[n(b, G) + k] + R[n(b, G) + k] + bh[k]);
        vexp(rz.data(), rz.data(), rz.size());
        for (auto& v : rz)
            v = S(1) / (S(1) + v);

        S* gates = keep ? out<S>(gates_s) + n(t, B, 4 * H) : scratch.data();
        for (int b = 0; b < B; ++b) {
            S* g = gates + n(b, 4 * H);
            for (int k = 0; k < H; ++k) {
                const S r = rz[n(b, 2 * H) + k];
                const S q = R[n(b, G) + 2 * H + k] + bh[2 * H + k];
                g[k] = r;
                g[H + k] = rz[n(b, 2 * H) + H + k];
                g[3 * H + k] = q;
                nh[n(b, H) + k] = p[n(b, G) + 2 * H + k] + r * q;
            }
        }
        vtanh(nh.data(), nh.data(), nh.size());
        S* yt = Y + n(t, B, H);
        for (int b = 0; b < B; ++b) {
            S* g = gates + n(b, 4 * H);
            for (int k = 0; k < H; ++k) {
                const std::size_t j = n(b, H) + static_cast<std::size_t>(k);
                const S z = g[H + k], fresh = nh[j];
                g[2 * H + k] = fresh;
                yt[j] = (S(1) - z) * fresh + z * h_prev[j];
            }
        }
        h_prev = yt;
    }

    std::vector<Storage> result;
    if (keep) {
        CpuStorage held = alloc(n(d.T, B, H), dt);
        std::copy_n(Y, n(d.T, B, H), out<S>(held));
        result = {Storage{std::move(out_s)}, Storage{std::move(held)}, Storage{std::move(gates_s)}};
    } else {
        result = {Storage{std::move(out_s)}};
    }
    return result;
}

// Returns {output[, output]}, as :func:`gru_forward`.
template <class S>
std::vector<Storage> rnn_forward(const Storage& input,
                                 const Storage& h0,
                                 const std::vector<Storage>& w,
                                 const Opts& opts,
                                 bool relu,
                                 bool keep,
                                 Dtype dt) {
    const Dims d = dims_of(opts);
    const int B = d.B, H = d.H;

    CpuStorage out_s = alloc(n(d.T, B, H), dt);
    S* Y = out<S>(out_s);
    const S* Whh = in<S>(w[1]);
    std::vector<S> bias(in<S>(w[2]), in<S>(w[2]) + H);
    for (int k = 0; k < H; ++k)
        bias[static_cast<std::size_t>(k)] += in<S>(w[3])[k];

    InputProduct<S> from_input(d, in<S>(input), in<S>(w[0]), std::move(bias));
    const S* h_prev = in<S>(h0);
    for (int t = 0; t < d.T; ++t) {
        S* yt = Y + n(t, B, H);
        std::copy_n(from_input.at(t), n(B, H), yt);
        gemm(false, true, B, H, H, h_prev, H, Whh, H, S(1), yt, H);
        if (relu)
            // A NaN is neither above nor at most zero, and stays.
            for (std::size_t j = 0; j < n(B, H); ++j)
                yt[j] = yt[j] <= S(0) ? S(0) : yt[j];
        else
            vtanh(yt, yt, n(B, H));
        h_prev = yt;
    }

    std::vector<Storage> result;
    if (keep) {
        CpuStorage held = alloc(n(d.T, B, H), dt);
        std::copy_n(Y, n(d.T, B, H), out<S>(held));
        result = {Storage{std::move(out_s)}, Storage{std::move(held)}};
    } else {
        result = {Storage{std::move(out_s)}};
    }
    return result;
}

// What a backward fills and returns: {dX, dh0, dW_ih, dW_hh, db_ih, db_hh}.
struct Grads {
    CpuStorage dx, dh0, dwih, dwhh, dbih, dbhh;

    Grads(const Dims& d, int G, Dtype dt)
        : dx(alloc(n(d.T, d.B, d.I), dt)),
          dh0(alloc(n(d.B, d.H), dt)),
          dwih(alloc(n(G, d.I), dt)),
          dwhh(alloc(n(G, d.H), dt)),
          dbih(alloc(n(G, 1), dt)),
          dbhh(alloc(n(G, 1), dt)) {}

    // ``dI`` and ``dH`` are the (T * B, G) gradients of the input's and the
    // state's parts of every step's pre-activation.
    template <class S>
    std::vector<Storage> finish(const Dims& d,
                                int G,
                                const std::vector<S>& dI,
                                const std::vector<S>& dH,
                                const std::vector<S>& dh_first,
                                const S* x,
                                const S* h0,
                                const S* output,
                                const S* w_ih) {
        const int N = d.T * d.B, H = d.H, I = d.I;
        gemm(false, false, N, I, G, dI.data(), G, w_ih, I, S(0), out<S>(dx), I);
        gemm(true, false, G, I, N, dI.data(), G, x, I, S(0), out<S>(dwih), I);
        // Each step reads the one before it: ``h0``, then the outputs.
        gemm(true, false, G, H, d.B, dH.data(), G, h0, H, S(0), out<S>(dwhh), H);
        if (d.T > 1)
            gemm(true, false, G, H, N - d.B, dH.data() + n(d.B, G), G, output, H, S(1),
                 out<S>(dwhh), H);
        std::fill_n(out<S>(dbih), n(G, 1), S(0));
        std::fill_n(out<S>(dbhh), n(G, 1), S(0));
        for (int r = 0; r < N; ++r)
            for (int k = 0; k < G; ++k) {
                out<S>(dbih)[k] += dI[n(r, G) + k];
                out<S>(dbhh)[k] += dH[n(r, G) + k];
            }
        std::copy_n(dh_first.data(), n(d.B, H), out<S>(dh0));
        return {Storage{std::move(dx)},   Storage{std::move(dh0)},  Storage{std::move(dwih)},
                Storage{std::move(dwhh)}, Storage{std::move(dbih)}, Storage{std::move(dbhh)}};
    }
};

template <class S>
std::vector<Storage> gru_backward(const Storage& grad_output,
                                  const Storage& input,
                                  const Storage& h0,
                                  const std::vector<Storage>& w,
                                  const Storage& output,
                                  const Storage& gates,
                                  const Opts& opts,
                                  Dtype dt) {
    const Dims d = dims_of(opts);
    const int B = d.B, H = d.H, G = 3 * H;
    const S* go = in<S>(grad_output);
    const S* Gt = in<S>(gates);
    const S* Y = in<S>(output);
    const S* Whh = in<S>(w[1]);

    std::vector<S> dI(n(d.T, B, G)), dH(n(d.T, B, G)), dh(n(B, H));
    for (int t = d.T - 1; t >= 0; --t) {
        const S* hp = t == 0 ? in<S>(h0) : Y + n(t - 1, B, H);
        for (int b = 0; b < B; ++b) {
            const S* g = Gt + n(t, B, 4 * H) + n(b, 4 * H);
            S* state = dH.data() + n(t, B, G) + n(b, G);
            S* from_x = dI.data() + n(t, B, G) + n(b, G);
            for (int k = 0; k < H; ++k) {
                const std::size_t j = n(b, H) + static_cast<std::size_t>(k);
                const S r = g[k], z = g[H + k], fresh = g[2 * H + k], q = g[3 * H + k];
                const S whole = go[n(t, B, H) + j] + dh[j];
                const S dn = whole * (S(1) - z) * (S(1) - fresh * fresh);
                state[k] = from_x[k] = dn * q * (r * (S(1) - r));
                state[H + k] = from_x[H + k] = whole * (hp[j] - fresh) * (z * (S(1) - z));
                // The input side of n lacks the factor r of the state's.
                state[2 * H + k] = dn * r;
                from_x[2 * H + k] = dn;
                dh[j] = whole * z;
            }
        }
        gemm(false, false, B, H, G, dH.data() + n(t, B, G), G, Whh, H, S(1), dh.data(), H);
    }
    Grads grads(d, G, dt);
    return grads.finish(d, G, dI, dH, dh, in<S>(input), in<S>(h0), Y, in<S>(w[0]));
}

template <class S>
std::vector<Storage> rnn_backward(const Storage& grad_output,
                                  const Storage& input,
                                  const Storage& h0,
                                  const std::vector<Storage>& w,
                                  const Storage& output,
                                  const Opts& opts,
                                  bool relu,
                                  Dtype dt) {
    const Dims d = dims_of(opts);
    const int B = d.B, H = d.H;
    const S* go = in<S>(grad_output);
    const S* Y = in<S>(output);
    const S* Whh = in<S>(w[1]);

    std::vector<S> dpre(n(d.T, B, H)), dh(n(B, H));
    for (int t = d.T - 1; t >= 0; --t) {
        S* at = dpre.data() + n(t, B, H);
        for (std::size_t j = 0; j < n(B, H); ++j) {
            const S y = Y[n(t, B, H) + j];
            // As ``relu``'s own backward: a NaN output passes the gradient on.
            const S slope = relu ? (y <= S(0) ? S(0) : S(1)) : S(1) - y * y;
            at[j] = (go[n(t, B, H) + j] + dh[j]) * slope;
        }
        gemm(false, false, B, H, H, at, H, Whh, H, S(0), dh.data(), H);
    }
    // ``b_ih`` and ``b_hh`` enter the pre-activation as one sum.
    Grads grads(d, H, dt);
    return grads.finish(d, H, dpre, dpre, dh, in<S>(input), in<S>(h0), Y, in<S>(w[0]));
}

}  // namespace lucid::backend::cpu::recurrent
