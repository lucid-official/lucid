// lucid/_C/ops/bfunc/Dot.cpp
//
// Implements the 1-D dot product and its backward node.

#include "Dot.h"

#include <variant>

#include "../../autograd/AccumulateGrad.h"
#include "../../autograd/AutogradNode.h"
#include "../../autograd/ComplexGrad.h"
#include "../../autograd/Helpers.h"
#include "../../autograd/Node.h"
#include "../../backend/Dispatcher.h"
#include "../../core/Error.h"
#include "../../core/ErrorBuilder.h"
#include "../../core/GradMode.h"
#include "../../core/OpSchema.h"
#include "../../core/Profiler.h"
#include "../../core/Scope.h"
#include "../../core/TensorImpl.h"
#include "../../kernel/NaryKernel.h"
#include "../utils/Promote.h"
#include "Mul.h"
#include "_BinaryOp.h"
#include "_Detail.h"

namespace lucid {

namespace {

using bfunc_detail::fresh;
using bfunc_detail::validate_pair;

// Backward node for the 1-D inner product: c = sum(a * b).
//
// The forward output is a scalar (empty shape).  During backward, the scalar
// gradient is first broadcast back to the vector shape, then element-wise
// multiplied by the other operand to recover the per-element gradient:
//   dA[i] = grad_out * b[i]
//   dB[i] = grad_out * a[i]
class Dot1DBackward : public AutogradNode<Dot1DBackward, 2> {
public:
    static const OpSchema schema_v1;
    // Each operand's gradient reads the other operand alone.
    static constexpr GradReads<2> kGradReads{{{false, true}, {true, false}}};

    std::size_t numel_;  // Length of both input vectors.

    // Broadcast the scalar grad_out to [numel_], then multiply by the other
    // saved operand to get per-element gradients.  On a complex dtype the
    // products run between two conjugations (autograd/ComplexGrad.h):
    // dA = g conj(b), dB = g conj(a).
    std::vector<Storage> apply(Storage grad_out) override {
        Shape vec_shape{static_cast<std::int64_t>(numel_)};
        auto& be = backend::Dispatcher::for_device(device_);
        // Scalar gradient (shape {}) → vector shape {numel_}.
        Storage scaled_grad = be.broadcast(conj_if_complex(grad_out, Shape{}, dtype_, device_),
                                           Shape{}, vec_shape, dtype_);
        auto grad = [&](std::size_t other) {
            return conj_if_complex(be.mul(saved_inputs_[other], scaled_grad, vec_shape, dtype_),
                                   vec_shape, dtype_, device_);
        };
        Storage da = needs_input_grad(0) ? grad(1) : Storage{};
        Storage db = needs_input_grad(1) ? grad(0) : Storage{};
        return {std::move(da), std::move(db)};
    }

    // The same two products, recorded: each operand's gradient is the other
    // operand, so the second derivative of a dot is its cross term — the
    // one the storage path above cannot carry.
    std::vector<TensorImplPtr> apply_for_graph(const TensorImplPtr& grad_out) override {
        const auto& a = saved_impl_inputs_[0];
        const auto& b = saved_impl_inputs_[1];
        if ((needs_input_grad(0) && !b) || (needs_input_grad(1) && !a))
            ErrorBuilder("dot").fail("graph-mode backward is missing its saved inputs");
        const TensorImplPtr g = conj_if_complex(grad_out);
        TensorImplPtr da = needs_input_grad(0) ? conj_if_complex(mul_op(g, b)) : nullptr;
        TensorImplPtr db = needs_input_grad(1) ? conj_if_complex(mul_op(g, a)) : nullptr;
        return {std::move(da), std::move(db)};
    }
};

// AmpPolicy::KeepInput: do not promote dtype.  Dot products on integer types
// are valid; forcing FP promotion would silently change the result type.
const OpSchema Dot1DBackward::schema_v1{"dot_1d", 1, AmpPolicy::KeepInput, true};

void refuse_bool_dot(Dtype dt) {
    if (dt == Dtype::Bool)
        ErrorBuilder("dot").not_implemented("not implemented for bool");
}

}  // namespace

TensorImplPtr dot_op(const TensorImplPtr& a_in, const TensorImplPtr& b_in) {
    if (!a_in || !b_in || a_in->shape().size() != 1 || b_in->shape().size() != 1)
        ErrorBuilder("dot").not_implemented("only 1-D × 1-D");
    // The row is WIDEST under Metal autocast: a float16 and a float32 vector
    // meet in float32, as the reference's do, instead of failing the pair check.
    const auto operands = promote_for_schema(Dot1DBackward::schema_v1, {a_in, b_in});
    const TensorImplPtr& a = operands[0];
    const TensorImplPtr& b = operands[1];
    validate_pair(a, b, "dot");
    refuse_bool_dot(a->dtype());
    const Dtype dt = a->dtype();
    const Device device = a->device();
    OpScopeFull scope{"dot", device, dt, Shape{}};
    if (a->shape()[0] != b->shape()[0])
        throw ShapeMismatch(a->shape(), b->shape(), "dot");

    auto& be = backend::Dispatcher::for_device(device);
    Storage values = be.mul(a->storage(), b->storage(), a->shape(), dt);
    backend::ReduceOpts opts{{0}, false};
    auto out = fresh(be.reduce_sum(values, a->shape(), opts, dt), Shape{}, dt, device);
    auto node = std::make_shared<Dot1DBackward>();
    node->numel_ = static_cast<std::size_t>(a->shape()[0]);
    kernel::NaryKernel<Dot1DBackward, 2>::wire_autograd(std::move(node), {a, b}, out);
    return out;
}

}  // namespace lucid
