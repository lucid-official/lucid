// lucid/_C/ops/ufunc/Exponential.cpp
//
// Gradient formulas and entry points for the exponential / logarithm family.
// AmpPolicy::ForceFP32 is applied to exp/log/log2 to keep numerical precision
// consistent with vForce, which operates in single precision on CPU.

#include "Exponential.h"

#include "../../autograd/Helpers.h"
#include "../../backend/Dispatcher.h"
#include "../../compile/Tracer.h"
#include "../../core/Helpers.h"
#include "../../core/OpRegistry.h"
#include "../../core/Profiler.h"
#include "../../core/Scope.h"
#include "../../core/TensorImpl.h"
#include "../../core/Validate.h"
#include "../bfunc/Add.h"
#include "../bfunc/Div.h"
#include "../bfunc/Mul.h"
#include "../bfunc/Sub.h"
#include "../gfunc/Gfunc.h"
#include "Arith.h"

namespace lucid {

// exp — ForceFP32 prevents half-precision underflow during exponentiation.
const OpSchema ExpBackward::schema_v1{"exp", 1, AmpPolicy::ForceFP32, true};

// dL/dx = dL/dy * y  (since d/dx e^x = e^x = y).
// Using saved_output_ avoids re-running the vForce exp kernel.  A complex dtype is
// ``g * conj(y)``, the reference's order (kComplexGrad is AsWritten; a real y is its own
// conjugate).
Storage ExpBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);

    return multiply_storages(g, conj_if_complex(saved_output_, out_shape_, dtype_, device_), n,
                             dtype_, device_);
}

TensorImplPtr ExpBackward::grad_formula_impl(const TensorImplPtr& g,
                                             const TensorImplPtr&,
                                             const TensorImplPtr& out) {
    // dx = g * conj(out)  (out = exp(x) was saved as the forward output)
    return mul_op(g, conj_if_complex(out));
}

TensorImplPtr exp_op(const TensorImplPtr& a) {
    return ExpBackward::forward(a);
}
LUCID_REGISTER_OP(ExpBackward)

// log — ForceFP32 for consistent behaviour with vvlogf.
const OpSchema LogBackward::schema_v1{"log", 1, AmpPolicy::ForceFP32, true};

// dL/dx = dL/dy / x.  A complex dtype divides by ``conj(x)``, as the reference does
// (kComplexGrad is AsWritten): at ``x = 0`` the quotient's lanes keep the sign of the divisor's
// zero, so conjugating the quotient instead puts the infinity on the other side.
Storage LogBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    return divide_storages(g, conj_if_complex(saved_inputs_[0], out_shape_, dtype_, device_), n,
                           dtype_, device_);
}

TensorImplPtr LogBackward::grad_formula_impl(const TensorImplPtr& g,
                                             const TensorImplPtr& x,
                                             const TensorImplPtr&) {
    return div_op(g, conj_if_complex(x));
}

TensorImplPtr log_op(const TensorImplPtr& a) {
    return LogBackward::forward(a);
}
LUCID_REGISTER_OP(LogBackward)

const OpSchema Log1pBackward::schema_v1{"log1p", 1, AmpPolicy::KeepInput, true};

Storage Log1pBackward::grad_formula(const Storage& g) {
    const auto n = shape_numel(out_shape_);
    auto denominator = add_scalar_storage(saved_inputs_[0], 1.0, n, dtype_, device_);
    return divide_storages(g, denominator, n, dtype_, device_);
}

TensorImplPtr Log1pBackward::grad_formula_impl(const TensorImplPtr& g,
                                               const TensorImplPtr& x,
                                               const TensorImplPtr&) {
    return div_op(g, add_op(x, ones_like_op(x)));
}

LUCID_REGISTER_OP(Log1pBackward)

namespace {

using UnaryBackendMethod = Storage (backend::IBackend::*)(const Storage&, const Shape&, Dtype);

// A value-only unary: the slope is the caller's (see ``asinh_value_op``).
TensorImplPtr value_only(const TensorImplPtr& a, const char* name, UnaryBackendMethod kernel) {
    Validator::input(a, name).non_null();
    const Dtype dt = a->dtype();
    if (dt != Dtype::F32 && !(dt == Dtype::F64 && a->device() == Device::CPU))
        ErrorBuilder(name).not_implemented("float32, or float64 on the CPU; got " +
                                           std::string(dtype_name(dt)));
    if (compile::current_tracer() != nullptr)
        ErrorBuilder(name).fail("the native kernel has no traced form");
    OpScopeFull scope{name, a->device(), dt, a->shape()};
    Storage out =
        a->is_phantom()
            ? phantom_storage(a->shape(), dt, a->device())
            : (backend::Dispatcher::for_device(a->device()).*kernel)(a->storage(), a->shape(), dt);
    return helpers::fresh(std::move(out), a->shape(), dt, a->device());
}

}  // namespace

TensorImplPtr asinh_value_op(const TensorImplPtr& a) {
    return value_only(a, "asinh", &backend::IBackend::asinh);
}
TensorImplPtr acosh_value_op(const TensorImplPtr& a) {
    return value_only(a, "acosh", &backend::IBackend::acosh);
}
TensorImplPtr atanh_value_op(const TensorImplPtr& a) {
    return value_only(a, "atanh", &backend::IBackend::atanh);
}

// log2 — ForceFP32; gradient includes the chain-rule factor 1/ln(2).
const OpSchema Log2Backward::schema_v1{"log2", 1, AmpPolicy::ForceFP32, true};

// dL/dx = dL/dy / (x * ln(2)).
// kLn2 is specified to 50 significant digits so that it rounds correctly to
// both float32 and float64 without rounding compensation.
//
// A complex dtype is ``g / (conj(x) * ln 2)``, the reference's order (kComplexGrad is AsWritten): the
// conjugate comes before the product by the real constant (a complex product by ``ln 2 + 0j``).
Storage Log2Backward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);

    constexpr double kLn2 = 0.69314718055994530941723212145817656807550013436;
    const Storage x = conj_if_complex(saved_inputs_[0], out_shape_, dtype_, device_);
    Storage x_ln2 = mul_scalar_storage(x, kLn2, n, dtype_, device_);
    return divide_storages(g, x_ln2, n, dtype_, device_);
}

TensorImplPtr log2_op(const TensorImplPtr& a) {
    return Log2Backward::forward(a);
}
TensorImplPtr Log2Backward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr& x,
                                              const TensorImplPtr&) {
    // 1 / (x ln 2)
    constexpr double kLn2 = 0.6931471805599453;
    return div_op(g, mul_op(conj_if_complex(x), full_like_op(x, kLn2)));
}

LUCID_REGISTER_OP(Log2Backward)

// sqrt — AmpPolicy::Promote (not ForceFP32) so that float64 inputs remain f64.
const OpSchema SqrtBackward::schema_v1{"sqrt", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = 0.5 * dL/dy / y  (since d/dx sqrt(x) = 1 / (2*sqrt(x)) = 1/(2*y)).
// Dividing by saved_output_ rather than recomputing sqrt(x) avoids a second
// vForce call and keeps the formula numerically stable near x = 0.
//
// A complex dtype is ``g / (conj(y) * 2)``, the reference's order (kComplexGrad is AsWritten).  The
// ``* 2`` is a complex product by ``2 + 0j``, not ``y + y``: at ``x = -0`` the conjugate's imaginary
// zero is ``-0`` and the product makes it ``+0`` where the sum keeps ``-0``, which signs the
// infinity the quotient by it returns.
Storage SqrtBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);

    if (is_complex(dtype_)) {
        const Storage two = mul_scalar_storage(make_ones_storage(out_shape_, dtype_, device_), 2.0,
                                               n, dtype_, device_);
        const Storage conj_y = conj_if_complex(saved_output_, out_shape_, dtype_, device_);
        return divide_storages(g, multiply_storages(conj_y, two, n, dtype_, device_), n, dtype_,
                               device_);
    }
    Storage half_g = mul_scalar_storage(g, 0.5, n, dtype_, device_);
    return divide_storages(half_g, saved_output_, n, dtype_, device_);
}

TensorImplPtr SqrtBackward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr&,
                                              const TensorImplPtr& out) {
    // Complex: dx = g / (conj(y) * 2), see grad_formula.
    if (is_complex(dtype_))
        return div_op(g, mul_op(conj_if_complex(out), full_like_op(out, 2.0)));
    // dx = g / (2*y) where y = sqrt(x) is the saved output
    return div_op(g, add_op(out, out));
}

TensorImplPtr sqrt_op(const TensorImplPtr& a) {
    return SqrtBackward::forward(a);
}
LUCID_REGISTER_OP(SqrtBackward)

// rsqrt — AmpPolicy::Promote so float64 inputs stay float64.
const OpSchema RsqrtBackward::schema_v1{"rsqrt", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = dL/dy * (-0.5) * y^3  where y = rsqrt(x) = x^(-1/2).
// Uses saved_output_ (y) to compute y^3 = y * y * y without re-running rsqrt.
//
// A complex dtype is ``(-0.5 * g) * conj(y^3)``, the reference's order (kComplexGrad is AsWritten):
// the constant multiplies the upstream gradient first (a complex product by ``-0.5 + 0j``), and
// the conjugate is of the cube.
Storage RsqrtBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    const Storage& y = saved_output_;
    Storage y2 = multiply_storages(y, y, n, dtype_, device_);
    Storage y3 = multiply_storages(y2, y, n, dtype_, device_);
    if (is_complex(dtype_))
        return multiply_storages(mul_scalar_storage(g, -0.5, n, dtype_, device_),
                                 conj_if_complex(y3, out_shape_, dtype_, device_), n, dtype_,
                                 device_);
    Storage neg_half_y3 = mul_scalar_storage(y3, -0.5, n, dtype_, device_);
    return multiply_storages(g, neg_half_y3, n, dtype_, device_);
}

TensorImplPtr rsqrt_op(const TensorImplPtr& a) {
    return RsqrtBackward::forward(a);
}
TensorImplPtr RsqrtBackward::grad_formula_impl(const TensorImplPtr& g,
                                               const TensorImplPtr&,
                                               const TensorImplPtr& out) {
    // Complex: dx = (-0.5 * g) * conj((out * out) * out), see grad_formula.
    if (is_complex(dtype_)) {
        auto cubed = mul_op(mul_op(out, out), out);
        return mul_op(mul_op(g, full_like_op(out, -0.5)), conj_if_complex(cubed));
    }
    // d/dx x^(-1/2) = -1/2 x^(-3/2) = -1/2 * out^3
    auto cubed = mul_op(out, mul_op(out, out));
    return mul_op(g, mul_op(full_like_op(out, -0.5), cubed));
}

LUCID_REGISTER_OP(RsqrtBackward)

// erf — AmpPolicy::Promote so float64 inputs remain float64.
const OpSchema ErfBackward::schema_v1{"erf", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = (2/√π) * exp(-x²) * dL/dy.
// Saves the input x to compute exp(-x²) in the backward pass.
static constexpr double kTwoOverSqrtPi = 1.1283791670955126;  // 2/sqrt(pi)

Storage ErfBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    const Storage& x = saved_inputs_[0];
    // x^2
    Storage x2 = multiply_storages(x, x, n, dtype_, device_);
    // -x^2
    Storage neg_x2 = mul_scalar_storage(x2, -1.0, n, dtype_, device_);
    // exp(-x^2)
    Storage ex2 = backend::Dispatcher::for_device(device_).exp(neg_x2, out_shape_, dtype_);
    // (2/sqrt(pi)) * exp(-x^2)
    Storage coeff = mul_scalar_storage(ex2, kTwoOverSqrtPi, n, dtype_, device_);
    // multiply by upstream gradient
    return multiply_storages(g, coeff, n, dtype_, device_);
}

TensorImplPtr ErfBackward::grad_formula_impl(const TensorImplPtr& g,
                                             const TensorImplPtr& x,
                                             const TensorImplPtr&) {
    // dx = (2/sqrt(pi)) * exp(-x^2) * g
    auto neg_x2 = neg_op(mul_op(x, x));
    auto ex2 = exp_op(neg_x2);
    // Multiply ex2 by the 2/sqrt(pi) constant via full_like
    auto scale = full_like_op(ex2, kTwoOverSqrtPi, /*requires_grad=*/false);
    return mul_op(g, mul_op(scale, ex2));
}

TensorImplPtr erf_op(const TensorImplPtr& a) {
    return ErfBackward::forward(a);
}
LUCID_REGISTER_OP(ErfBackward)

namespace {

void require_real_floating(const TensorImplPtr& a, const char* name) {
    Validator::input(a, std::string(name) + ".a").non_null();
    if (!is_floating_point(a->dtype()))
        ErrorBuilder(name).not_implemented("only real floating dtypes are supported");
}

}  // namespace

TensorImplPtr erfc_value_op(const TensorImplPtr& a) {
    require_real_floating(a, "erfc_value");
    OpScopeFull scope{"erfc_value", a->device(), a->dtype(), a->shape()};
    auto& be = backend::Dispatcher::for_device(a->device());
    auto out = helpers::fresh(be.erfc(a->storage(), a->shape(), a->dtype()), a->shape(), a->dtype(),
                              a->device());
    // A trace that reaches this has no emitter for it and says so by name.
    if (auto* trc = ::lucid::compile::current_tracer())
        trc->on_op_io({a}, out);
    return out;
}

TensorImplPtr erfc_backward_op(const TensorImplPtr& a, const TensorImplPtr& grad) {
    require_real_floating(a, "erfc_backward");
    Validator::input(grad, "erfc_backward.grad").non_null();
    if (grad->shape() != a->shape() || grad->dtype() != a->dtype() || grad->device() != a->device())
        ErrorBuilder("erfc_backward").fail("grad must have the input's shape, dtype and device");
    OpScopeFull scope{"erfc_backward", a->device(), a->dtype(), a->shape()};
    auto& be = backend::Dispatcher::for_device(a->device());
    auto out =
        helpers::fresh(be.erfc_backward(a->storage(), grad->storage(), a->shape(), a->dtype()),
                       a->shape(), a->dtype(), a->device());
    if (auto* trc = ::lucid::compile::current_tracer())
        trc->on_op_io({a, grad}, out);
    return out;
}

// Gamma-family KL (LCD-1050): the CPU and Metal float32 kernels under
// lucid/distributions/_stirling_kl.py.
namespace {

// The operands of one call: floating tensors of one shape, dtype and device (float32 on Metal).
void require_kl_operands(const std::vector<TensorImplPtr>& xs, const char* name) {
    for (const auto& x : xs) {
        Validator::input(x, name).non_null();
        if (x->dtype() != xs.front()->dtype() || x->device() != xs.front()->device() ||
            x->shape() != xs.front()->shape())
            ErrorBuilder(name).fail("operands must have one shape, dtype and device");
    }
    if (xs.front()->dtype() != Dtype::F32 && xs.front()->dtype() != Dtype::F64)
        ErrorBuilder(name).not_implemented("only float32 and float64 are supported");
    if (xs.front()->device() != Device::CPU && xs.front()->dtype() != Dtype::F32)
        ErrorBuilder(name).not_implemented("float32 only on Metal");
}

Shape batch_of(const TensorImplPtr& a, const TensorImplPtr& grad, const char* name) {
    if (a->shape().empty() || a->shape().front() < 1)
        ErrorBuilder(name).fail("operands must be (K, *batch) with K >= 1");
    Shape batch(a->shape().begin() + 1, a->shape().end());
    if (grad &&
        (grad->shape() != batch || grad->dtype() != a->dtype() || grad->device() != a->device()))
        ErrorBuilder(name).fail(
            "grad must have the batch shape, and the operands' dtype and device");
    return batch;
}

std::vector<TensorImplPtr> wrap_cotangents(std::vector<Storage>&& storages,
                                           const TensorImplPtr& like) {
    std::vector<TensorImplPtr> out;
    for (auto& s : storages)
        out.push_back(helpers::fresh(std::move(s), like->shape(), like->dtype(), like->device()));
    return out;
}

}  // namespace

TensorImplPtr dirichlet_kl_value_op(const TensorImplPtr& a, const TensorImplPtr& b) {
    require_kl_operands({a, b}, "dirichlet_kl_value");
    const Shape batch = batch_of(a, nullptr, "dirichlet_kl_value");
    OpScopeFull scope{"dirichlet_kl_value", a->device(), a->dtype(), a->shape()};
    auto& be = backend::Dispatcher::for_device(a->device());
    auto out = helpers::fresh(be.dirichlet_kl(a->storage(), b->storage(), a->shape(), a->dtype()),
                              batch, a->dtype(), a->device());
    if (auto* trc = ::lucid::compile::current_tracer())
        trc->on_op_io({a, b}, out);
    return out;
}

std::vector<TensorImplPtr> dirichlet_kl_backward_op(const TensorImplPtr& a,
                                                    const TensorImplPtr& b,
                                                    const TensorImplPtr& grad) {
    require_kl_operands({a, b}, "dirichlet_kl_backward");
    Validator::input(grad, "dirichlet_kl_backward.grad").non_null();
    batch_of(a, grad, "dirichlet_kl_backward");
    OpScopeFull scope{"dirichlet_kl_backward", a->device(), a->dtype(), a->shape()};
    auto& be = backend::Dispatcher::for_device(a->device());
    auto out = wrap_cotangents(be.dirichlet_kl_backward(a->storage(), b->storage(), grad->storage(),
                                                        a->shape(), a->dtype()),
                               a);
    if (auto* trc = ::lucid::compile::current_tracer())
        for (const auto& t : out)
            trc->on_op_io({a, b, grad}, t);
    return out;
}

TensorImplPtr gamma_kl_value_op(const TensorImplPtr& a_p,
                                const TensorImplPtr& b_p,
                                const TensorImplPtr& a_q,
                                const TensorImplPtr& b_q) {
    require_kl_operands({a_p, b_p, a_q, b_q}, "gamma_kl_value");
    OpScopeFull scope{"gamma_kl_value", a_p->device(), a_p->dtype(), a_p->shape()};
    auto& be = backend::Dispatcher::for_device(a_p->device());
    auto out =
        helpers::fresh(be.gamma_kl({a_p->storage(), b_p->storage(), a_q->storage(), b_q->storage()},
                                   a_p->shape(), a_p->dtype()),
                       a_p->shape(), a_p->dtype(), a_p->device());
    if (auto* trc = ::lucid::compile::current_tracer())
        trc->on_op_io({a_p, b_p, a_q, b_q}, out);
    return out;
}

std::vector<TensorImplPtr> gamma_kl_backward_op(const TensorImplPtr& a_p,
                                                const TensorImplPtr& b_p,
                                                const TensorImplPtr& a_q,
                                                const TensorImplPtr& b_q,
                                                const TensorImplPtr& grad) {
    require_kl_operands({a_p, b_p, a_q, b_q, grad}, "gamma_kl_backward");
    OpScopeFull scope{"gamma_kl_backward", a_p->device(), a_p->dtype(), a_p->shape()};
    auto& be = backend::Dispatcher::for_device(a_p->device());
    auto out = wrap_cotangents(
        be.gamma_kl_backward({a_p->storage(), b_p->storage(), a_q->storage(), b_q->storage()},
                             grad->storage(), a_p->shape(), a_p->dtype()),
        a_p);
    if (auto* trc = ::lucid::compile::current_tracer())
        for (const auto& t : out)
            trc->on_op_io({a_p, b_p, a_q, b_q, grad}, t);
    return out;
}

// erfinv — AmpPolicy::Promote so float64 inputs remain float64.
const OpSchema ErfinvBackward::schema_v1{"erfinv", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = (sqrt(π)/2) * exp(out²) * g   (out = erfinv(x) was saved as forward output).
static constexpr double kSqrtPiOver2 = 0.8862269254527580;  // sqrt(pi)/2

Storage ErfinvBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    const Storage& y = saved_output_;
    // y^2
    Storage y2 = multiply_storages(y, y, n, dtype_, device_);
    // exp(y^2)
    Storage ey2 = backend::Dispatcher::for_device(device_).exp(y2, out_shape_, dtype_);
    // sqrt(pi)/2 * exp(y^2)
    Storage coeff = mul_scalar_storage(ey2, kSqrtPiOver2, n, dtype_, device_);
    return multiply_storages(g, coeff, n, dtype_, device_);
}

TensorImplPtr ErfinvBackward::grad_formula_impl(const TensorImplPtr& g,
                                                const TensorImplPtr&,
                                                const TensorImplPtr& out) {
    // dx = sqrt(pi)/2 * exp(out^2) * g
    auto out2 = mul_op(out, out);
    auto ey2 = exp_op(out2);
    auto coeff = mul_op(full_like_op(ey2, kSqrtPiOver2), ey2);
    return mul_op(g, coeff);
}

TensorImplPtr erfinv_op(const TensorImplPtr& a) {
    return ErfinvBackward::forward(a);
}
LUCID_REGISTER_OP(ErfinvBackward)

}  // namespace lucid
