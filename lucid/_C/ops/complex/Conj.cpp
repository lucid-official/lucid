// lucid/_C/ops/complex/Conj.cpp
//
// Forward implementation of conj_op.

#include "Conj.h"

#include "../../backend/Dispatcher.h"
#include "../../core/OpRegistry.h"
#include "../../core/Profiler.h"
#include "../../core/Scope.h"
#include "../../core/TensorImpl.h"
#include "../../core/Validate.h"
#include "../../kernel/NaryKernel.h"
#include "_Detail.h"

namespace lucid {

TensorImplPtr conj_op(const TensorImplPtr& a) {
    Validator::input(a, "conj.a").non_null();
    // A real tensor is its own conjugate: hand back the operand, as the
    // reference does, so a write to the result is a write to it.
    if (!is_complex(a->dtype()))
        return a;
    OpScopeFull scope{"conj", a->device(), a->dtype(), a->shape()};
    Storage out = backend::Dispatcher::for_device(a->device())
                      .complex_conj(a->storage(), a->shape(), a->dtype());
    TensorImplPtr result =
        complex_detail::fresh(std::move(out), a->shape(), a->dtype(), a->device());

    auto bwd = std::make_shared<ConjBackward>();
    bwd->shape_ = a->shape();
    bwd->dtype_ = a->dtype();
    bwd->device_ = a->device();
    kernel::NaryKernel<ConjBackward, 1>::wire_autograd(std::move(bwd), {a}, result, false);
    return result;
}

const OpSchema ConjBackward::schema_v1{"conj", 1, AmpPolicy::KeepInput, true};

std::vector<Storage> ConjBackward::apply(Storage grad_out) {
    // Conjugation is its own inverse.
    auto& be = backend::Dispatcher::for_device(device_);
    return {be.complex_conj(grad_out, shape_, dtype_)};
}

std::vector<TensorImplPtr> ConjBackward::apply_for_graph(const TensorImplPtr& grad_out) {
    return {conj_op(grad_out)};
}

LUCID_REGISTER_OP(ConjBackward)

}  // namespace lucid
