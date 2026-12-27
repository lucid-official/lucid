// lucid/_C/nn/Recurrent.cpp
//
// The operand checks and backend calls of ``Recurrent.h``.  Nothing here
// records an autograd node or a trace op.

#include "Recurrent.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "../autograd/Helpers.h"
#include "../backend/Dispatcher.h"
#include "../core/ErrorBuilder.h"
#include "../core/Helpers.h"
#include "../core/Scope.h"
#include "../core/TensorImpl.h"
#include "CheckOperand.h"

namespace lucid {

namespace {

using detail::check_operand;
using RecurrentOpts = backend::IBackend::RecurrentOpts;

// The backends read every operand as a raw buffer sized from the extents, so
// one on another device, of another dtype or of another shape is refused here.
// ``gates`` = how many pre-activations a unit has (3 for GRU, 1 for Elman).
RecurrentOpts validate(const ErrorBuilder& err,
                       const TensorImplPtr& input,
                       const TensorImplPtr& h0,
                       const std::vector<TensorImplPtr>& weights,
                       std::int64_t gates) {
    if (!input)
        err.invalid_argument("input is null");
    if (input->shape().size() != 3 || input->shape()[0] < 1 || input->shape()[1] < 1)
        err.invalid_argument("input must be (seq_len, batch, input_size) with a step and a row");
    const Dtype dt = input->dtype();
    if (!is_floating_point(dt))
        throw DtypeMismatch("a floating-point dtype", std::string(dtype_name(dt)), "recurrent");
    if (weights.size() != 4 || !weights[0] || weights[0]->shape().size() != 2 || !weights[1] ||
        weights[1]->shape().size() != 2)
        err.invalid_argument("expected the weights {weight_ih, weight_hh, bias_ih, bias_hh}");

    const Device dev = input->device();
    const std::int64_t T = input->shape()[0], B = input->shape()[1], I = input->shape()[2];
    const std::int64_t H = weights[1]->shape()[1], G = gates * H;
    // Against ``weight_ih``'s columns first: a wrong input width is the
    // caller's input, not the weight.
    if (const std::int64_t want = weights[0]->shape()[1]; I != want)
        err.shape_mismatch(Shape{T, B, want}, input->shape(), "input's last dimension, input_size");
    check_operand(err, h0, "h0", Shape{1, B, H}, dt, dev);
    const std::array<const char*, 4> names{"weight_ih", "weight_hh", "bias_ih", "bias_hh"};
    const std::array<Shape, 4> shapes{Shape{G, I}, Shape{G, H}, Shape{G}, Shape{G}};
    for (std::size_t i = 0; i < weights.size(); ++i)
        check_operand(err, weights[i], names[i], shapes[i], dt, dev);

    RecurrentOpts opts;
    opts.input_size = static_cast<int>(I);
    opts.hidden_size = static_cast<int>(H);
    opts.seq_len = static_cast<int>(T);
    opts.batch_size = static_cast<int>(B);
    return opts;
}

std::vector<Storage> storages(const std::vector<TensorImplPtr>& tensors) {
    std::vector<Storage> out;
    out.reserve(tensors.size());
    for (const auto& t : tensors)
        out.push_back(t->storage());
    return out;
}

// Wraps the backend's buffers in tensors of the given shapes and dtypes.
std::vector<TensorImplPtr>
tensors(std::vector<Storage> res, const std::vector<std::pair<Shape, Dtype>>& want, Device dev) {
    if (res.size() != want.size())
        ErrorBuilder("recurrent").fail("backend returned the wrong number of outputs");
    std::vector<TensorImplPtr> out;
    out.reserve(res.size());
    for (std::size_t i = 0; i < res.size(); ++i)
        out.push_back(helpers::fresh(std::move(res[i]), want[i].first, want[i].second, dev));
    return out;
}

// The shapes of the six gradients, in the order the backends return them.
std::vector<std::pair<Shape, Dtype>> grad_shapes(const TensorImplPtr& input,
                                                 const TensorImplPtr& h0,
                                                 const std::vector<TensorImplPtr>& weights) {
    std::vector<std::pair<Shape, Dtype>> want{{input->shape(), input->dtype()},
                                              {h0->shape(), h0->dtype()}};
    for (const auto& w : weights)
        want.emplace_back(w->shape(), w->dtype());
    return want;
}

// The dtype of what a forward keeps for its backward: a 16-bit layer keeps
// float32.
Dtype kept_dtype(Dtype dt) {
    return dt == Dtype::F64 ? Dtype::F64 : Dtype::F32;
}

}  // namespace

std::vector<TensorImplPtr> gru_forward_op(const TensorImplPtr& input,
                                          const TensorImplPtr& h0,
                                          const std::vector<TensorImplPtr>& weights,
                                          bool keep) {
    const auto opts = validate(ErrorBuilder("gru"), input, h0, weights, 3);
    const Dtype dt = input->dtype();
    const Device dev = input->device();
    const std::int64_t T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
    OpScopeFull scope{"gru", dev, dt, Shape{T, B, H}};

    auto res = backend::Dispatcher::for_device(dev).gru_forward(input->storage(), h0->storage(),
                                                                storages(weights), opts, keep, dt);
    std::vector<std::pair<Shape, Dtype>> want{{Shape{T, B, H}, dt}};
    if (keep) {
        want.emplace_back(Shape{T, B, H}, kept_dtype(dt));
        want.emplace_back(Shape{T, B, 4 * H}, kept_dtype(dt));
    }
    return tensors(std::move(res), want, dev);
}

std::vector<TensorImplPtr> gru_backward_op(const TensorImplPtr& grad_output,
                                           const TensorImplPtr& input,
                                           const TensorImplPtr& h0,
                                           const std::vector<TensorImplPtr>& weights,
                                           const TensorImplPtr& output,
                                           const TensorImplPtr& gates) {
    const ErrorBuilder err("gru_backward");
    const auto opts = validate(err, input, h0, weights, 3);
    const Dtype dt = input->dtype();
    const Device dev = input->device();
    const std::int64_t T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
    check_operand(err, grad_output, "grad_output", Shape{T, B, H}, dt, dev);
    check_operand(err, output, "output", Shape{T, B, H}, kept_dtype(dt), dev);
    check_operand(err, gates, "gates", Shape{T, B, 4 * H}, kept_dtype(dt), dev);
    OpScopeFull scope{"gru_backward", dev, dt, input->shape()};

    auto res = backend::Dispatcher::for_device(dev).gru_backward(
        grad_output->storage(), input->storage(), h0->storage(), storages(weights),
        output->storage(), gates->storage(), opts, dt);
    return tensors(std::move(res), grad_shapes(input, h0, weights), dev);
}

std::vector<TensorImplPtr> rnn_forward_op(const TensorImplPtr& input,
                                          const TensorImplPtr& h0,
                                          const std::vector<TensorImplPtr>& weights,
                                          bool relu,
                                          bool keep) {
    const auto opts = validate(ErrorBuilder("rnn"), input, h0, weights, 1);
    const Dtype dt = input->dtype();
    const Device dev = input->device();
    const std::int64_t T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
    OpScopeFull scope{"rnn", dev, dt, Shape{T, B, H}};

    auto res = backend::Dispatcher::for_device(dev).rnn_forward(
        input->storage(), h0->storage(), storages(weights), opts, relu, keep, dt);
    std::vector<std::pair<Shape, Dtype>> want{{Shape{T, B, H}, dt}};
    if (keep)
        want.emplace_back(Shape{T, B, H}, kept_dtype(dt));
    return tensors(std::move(res), want, dev);
}

std::vector<TensorImplPtr> rnn_backward_op(const TensorImplPtr& grad_output,
                                           const TensorImplPtr& input,
                                           const TensorImplPtr& h0,
                                           const std::vector<TensorImplPtr>& weights,
                                           const TensorImplPtr& output,
                                           bool relu) {
    const ErrorBuilder err("rnn_backward");
    const auto opts = validate(err, input, h0, weights, 1);
    const Dtype dt = input->dtype();
    const Device dev = input->device();
    const std::int64_t T = opts.seq_len, B = opts.batch_size, H = opts.hidden_size;
    check_operand(err, grad_output, "grad_output", Shape{T, B, H}, dt, dev);
    check_operand(err, output, "output", Shape{T, B, H}, kept_dtype(dt), dev);
    OpScopeFull scope{"rnn_backward", dev, dt, input->shape()};

    auto res = backend::Dispatcher::for_device(dev).rnn_backward(
        grad_output->storage(), input->storage(), h0->storage(), storages(weights),
        output->storage(), opts, relu, dt);
    return tensors(std::move(res), grad_shapes(input, h0, weights), dev);
}

}  // namespace lucid
