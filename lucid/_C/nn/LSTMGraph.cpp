// lucid/_C/nn/LSTMGraph.cpp

#include "LSTMGraph.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "../autograd/Engine.h"
#include "../core/AmpPolicy.h"
#include "../core/TensorImpl.h"
#include "../ops/bfunc/Add.h"
#include "../ops/bfunc/Mul.h"
#include "../ops/composite/Indexing.h"
#include "../ops/gfunc/Gfunc.h"
#include "../ops/ufunc/Activation.h"
#include "../ops/ufunc/Astype.h"
#include "../ops/ufunc/Hyperbolic.h"
#include "../ops/utils/Concat.h"
#include "../ops/utils/View.h"
#include "Linear.h"

namespace lucid {

namespace {

// {output, hn, cn} of the layer, by recorded ops in float32 on ``args``.
std::array<TensorImplPtr, 3> recorded_forward(std::vector<TensorImplPtr> args,
                                              const backend::IBackend::LstmOpts& opts) {
    const Dtype dt = args[0]->dtype();
    if (dt != Dtype::F32 && dt != Dtype::F64)
        for (auto& a : args)
            a = astype_op(a, Dtype::F32);

    const std::int64_t T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
    const std::int64_t I = opts.input_size;
    const std::int64_t rec = opts.proj_size > 0 ? opts.proj_size : H;
    const auto& w_ih = args[3];
    const auto& w_hh = args[4];
    // The input's part of every step's gates, as one product.
    const auto from_input =
        reshape_op(linear_op(reshape_op(args[0], {T * B, I}), w_ih, args[5]), {T, B, 4 * H});

    // ``linear_op`` takes a bias; the projection has none.
    TensorImplPtr no_bias;
    if (opts.proj_size > 0)
        no_bias = zeros_like_op(reshape_op(narrow_op(args[7], 1, 0, 1), {rec}));

    auto h = reshape_op(args[1], {B, rec});
    auto c = reshape_op(args[2], {B, H});
    std::vector<TensorImplPtr> outputs;
    outputs.reserve(static_cast<std::size_t>(T));
    for (std::int64_t t = 0; t < T; ++t) {
        const auto gates = add_op(reshape_op(narrow_op(from_input, 0, t, 1), {B, 4 * H}),
                                  linear_op(h, w_hh, args[6]));
        const auto gate = [&](int k) { return narrow_op(gates, 1, k * H, H); };
        const auto i = sigmoid_op(gate(0));
        const auto f = sigmoid_op(gate(1));
        const auto g = tanh_op(gate(2));
        const auto o = sigmoid_op(gate(3));
        c = add_op(mul_op(f, c), mul_op(i, g));
        h = mul_op(o, tanh_op(c));
        if (opts.proj_size > 0)
            h = linear_op(h, args[7], no_bias);
        outputs.push_back(h);
    }

    std::array<TensorImplPtr, 3> result{stack_op(outputs, 0), reshape_op(h, {1, B, rec}),
                                        reshape_op(c, {1, B, H})};
    if (result[0]->dtype() != dt)
        for (auto& r : result)
            r = astype_op(r, dt);
    return result;
}

}  // namespace

std::vector<TensorImplPtr> lstm_graph_grads(const std::vector<TensorImplPtr>& args,
                                            const std::array<TensorImplPtr, 3>& seeds,
                                            const backend::IBackend::LstmOpts& opts) {
    // The layer's dtype, whatever scope the backward was called in.
    std::optional<amp::AutocastGuard> autocast_off;
    if (const auto active = amp::active_dtype(args[0]->device()))
        autocast_off.emplace(*active, args[0]->device(), /*enabled=*/false);

    // A view per argument that takes a gradient, to differentiate with
    // respect to: two arguments that are one tensor each get their own share.
    std::vector<TensorImplPtr> operands = args;
    std::vector<TensorImplPtr> wanted;
    for (auto& a : operands) {
        if (!a->requires_grad())
            continue;
        a = reshape_op(a, a->shape());
        wanted.push_back(a);
    }

    const auto outputs = recorded_forward(operands, opts);
    std::vector<BackwardRoot> roots;
    for (std::size_t i = 0; i < outputs.size(); ++i)
        if (seeds[i])
            roots.push_back({outputs[i], seeds[i]});
    auto found = Engine::grad(roots, wanted, /*retain_graph=*/true, /*create_graph=*/true);

    std::vector<TensorImplPtr> grads(args.size());
    std::size_t next = 0;
    for (std::size_t k = 0; k < args.size(); ++k) {
        if (!args[k]->requires_grad())
            continue;
        grads[k] = std::move(found[next++]);
        // An argument these outputs do not depend on: zeros, as eager gives.
        if (!grads[k])
            grads[k] = zeros_like_op(args[k]);
    }
    return grads;
}

}  // namespace lucid
