// lucid/_C/ops/ufunc/Trig.cpp
//
// Gradient formulas for the six trigonometric ops.  Each implementation only
// uses cheap storage-level primitives (cos_storage, square_storage, …) — no
// temporary TensorImpl allocations — to keep backward overhead minimal.

#include "Trig.h"

#include "../../backend/Dispatcher.h"
#include "../../core/OpRegistry.h"
#include "../bfunc/Add.h"
#include "../bfunc/Div.h"
#include "../bfunc/Mul.h"
#include "../bfunc/Sub.h"
#include "../gfunc/Gfunc.h"
#include "Arith.h"
#include "Exponential.h"

namespace lucid {

namespace {

// ``conj(rsqrt(-x * x + 1))``, the factor ``arcsin`` multiplies the upstream gradient by on a complex
// dtype and ``arccos`` negates, in the reference's order: ``-x`` first, the product, ``+ 1`` as a
// complex sum (a ``-0`` lane becomes ``+0``), then the reference's reciprocal root.
Storage complex_arc_slope(const Storage& x, const Shape& shape, Dtype dt, Device device) {
    const std::size_t n = shape_numel(shape);
    const Storage radicand =
        add_storages(multiply_storages(negate_storage(x, n, dt, device), x, n, dt, device),
                     make_ones_storage(shape, dt, device), n, dt, device);
    return conj_if_complex(backend::Dispatcher::for_device(device).rsqrt(radicand, shape, dt),
                           shape, dt, device);
}

// The graph-mode form of ``complex_arc_slope``.
TensorImplPtr complex_arc_slope(const TensorImplPtr& x) {
    return conj_if_complex(rsqrt_op(add_op(mul_op(neg_op(x), x), ones_like_op(x))));
}

}  // namespace

const OpSchema SinBackward::schema_v1{"sin", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = cos(x) * dL/dy.  A complex dtype is ``g * conj(cos(x))``, the reference's order
// (kComplexGrad is AsWritten; a real cos is its own conjugate).
Storage SinBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    Storage cosx = cos_storage(saved_inputs_[0], n, dtype_, device_);
    return multiply_storages(g, conj_if_complex(cosx, out_shape_, dtype_, device_), n, dtype_,
                             device_);
}

TensorImplPtr sin_op(const TensorImplPtr& a) {
    return SinBackward::forward(a);
}
TensorImplPtr SinBackward::grad_formula_impl(const TensorImplPtr& g,
                                             const TensorImplPtr& x,
                                             const TensorImplPtr&) {
    auto c = cos_op(x);
    return mul_op(g, conj_if_complex(c));
}

LUCID_REGISTER_OP(SinBackward)

const OpSchema CosBackward::schema_v1{"cos", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = -sin(x) * dL/dy.  A complex dtype is ``g * conj(-sin(x))`` (the lane negation and the
// conjugate commute), the reference's order (kComplexGrad is AsWritten).
Storage CosBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    Storage sinx = sin_storage(saved_inputs_[0], n, dtype_, device_);
    Storage neg_sin = negate_storage(sinx, n, dtype_, device_);
    return multiply_storages(g, conj_if_complex(neg_sin, out_shape_, dtype_, device_), n, dtype_,
                             device_);
}

TensorImplPtr cos_op(const TensorImplPtr& a) {
    return CosBackward::forward(a);
}
TensorImplPtr CosBackward::grad_formula_impl(const TensorImplPtr& g,
                                             const TensorImplPtr& x,
                                             const TensorImplPtr&) {
    auto s = sin_op(x);
    return mul_op(g, conj_if_complex(neg_op(s)));
}

LUCID_REGISTER_OP(CosBackward)

const OpSchema TanBackward::schema_v1{"tan", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = dL/dy / cos^2(x)  (equivalent to dL/dy * sec^2(x)).
//
// A complex dtype is ``g * conj(1 + tan(x)^2)``, the reference's order (kComplexGrad is AsWritten):
// the quotient by ``cos^2`` is NaN where ``cos`` is infinite and the sum is not.
Storage TanBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);

    if (is_complex(dtype_)) {
        const Storage t = tan_storage(saved_inputs_[0], n, dtype_, device_);
        const Storage slope =
            add_storages(make_ones_storage(out_shape_, dtype_, device_),
                         multiply_storages(t, t, n, dtype_, device_), n, dtype_, device_);
        return multiply_storages(g, conj_if_complex(slope, out_shape_, dtype_, device_), n, dtype_,
                                 device_);
    }
    Storage cosx = cos_storage(saved_inputs_[0], n, dtype_, device_);
    Storage cos_sq = square_storage(cosx, n, dtype_, device_);
    return divide_storages(g, cos_sq, n, dtype_, device_);
}

TensorImplPtr tan_op(const TensorImplPtr& a) {
    return TanBackward::forward(a);
}
TensorImplPtr TanBackward::grad_formula_impl(const TensorImplPtr& g,
                                             const TensorImplPtr& x,
                                             const TensorImplPtr&) {
    // 1 + tan^2(x) = sec^2(x)
    auto t = tan_op(x);
    if (is_complex(dtype_))
        return mul_op(g, conj_if_complex(add_op(ones_like_op(t), mul_op(t, t))));
    return mul_op(g, add_op(ones_like_op(t), square_op(t)));
}

LUCID_REGISTER_OP(TanBackward)

// ``real = true``: arcsin of an integer is not an integer.  Without it the
// op computed in the input dtype — arcsin(1) answered 1, arccos(-1) 3,
// arctan(1) 0 — while every other trig op promoted to float32.
const OpSchema AsinBackward::schema_v1{"arcsin", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = dL/dy / sqrt(1 - x^2).
// Building the radicand as (-x^2 + 1) with mul_scalar(-1) + add_scalar(1)
// avoids a separate subtract kernel.
//
// A complex dtype is ``g * conj(rsqrt(-x * x + 1))``, the reference's order (kComplexGrad is
// AsWritten); ``complex_arc_slope`` is the one place the factor is written.
Storage AsinBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);

    if (is_complex(dtype_))
        return multiply_storages(g,
                                 complex_arc_slope(saved_inputs_[0], out_shape_, dtype_, device_),
                                 n, dtype_, device_);
    Storage x_sq = square_storage(saved_inputs_[0], n, dtype_, device_);
    Storage one_min = mul_scalar_storage(x_sq, -1.0, n, dtype_, device_);
    Storage radicand = add_scalar_storage(one_min, 1.0, n, dtype_, device_);
    Storage root = sqrt_storage(radicand, n, dtype_, device_);
    return divide_storages(g, root, n, dtype_, device_);
}

TensorImplPtr arcsin_op(const TensorImplPtr& a) {
    return AsinBackward::forward(a);
}
TensorImplPtr AsinBackward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr& x,
                                              const TensorImplPtr&) {
    if (is_complex(dtype_))
        return mul_op(g, complex_arc_slope(x));
    // 1 / sqrt(1 - x^2)
    auto d = sqrt_op(sub_op(ones_like_op(x), square_op(x)));
    return div_op(g, d);
}

LUCID_REGISTER_OP(AsinBackward)

const OpSchema AcosBackward::schema_v1{"arccos", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = -dL/dy / sqrt(1 - x^2).
// Same radicand construction as arcsin, plus a final negation.
//
// A complex dtype is ``g * -conj(rsqrt(-x * x + 1))``, the reference's order (kComplexGrad is
// AsWritten).
Storage AcosBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    if (is_complex(dtype_))
        return multiply_storages(
            g,
            negate_storage(complex_arc_slope(saved_inputs_[0], out_shape_, dtype_, device_), n,
                           dtype_, device_),
            n, dtype_, device_);
    Storage x_sq = square_storage(saved_inputs_[0], n, dtype_, device_);
    Storage one_min = mul_scalar_storage(x_sq, -1.0, n, dtype_, device_);
    Storage radicand = add_scalar_storage(one_min, 1.0, n, dtype_, device_);
    Storage root = sqrt_storage(radicand, n, dtype_, device_);
    Storage q = divide_storages(g, root, n, dtype_, device_);
    return negate_storage(q, n, dtype_, device_);
}

TensorImplPtr arccos_op(const TensorImplPtr& a) {
    return AcosBackward::forward(a);
}
TensorImplPtr AcosBackward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr& x,
                                              const TensorImplPtr&) {
    if (is_complex(dtype_))
        return mul_op(g, neg_op(complex_arc_slope(x)));
    // -1 / sqrt(1 - x^2)
    auto d = sqrt_op(sub_op(ones_like_op(x), square_op(x)));
    return neg_op(div_op(g, d));
}

LUCID_REGISTER_OP(AcosBackward)

const OpSchema AtanBackward::schema_v1{"arctan", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = dL/dy / (1 + x^2).  A complex dtype is ``g / conj(x * x + 1)``, the reference's order
// (kComplexGrad is AsWritten).
Storage AtanBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);

    if (is_complex(dtype_)) {
        const Storage denom =
            add_storages(multiply_storages(saved_inputs_[0], saved_inputs_[0], n, dtype_, device_),
                         make_ones_storage(out_shape_, dtype_, device_), n, dtype_, device_);
        return divide_storages(g, conj_if_complex(denom, out_shape_, dtype_, device_), n, dtype_,
                               device_);
    }
    Storage x_sq = square_storage(saved_inputs_[0], n, dtype_, device_);
    Storage denom = add_scalar_storage(x_sq, 1.0, n, dtype_, device_);
    return divide_storages(g, denom, n, dtype_, device_);
}

TensorImplPtr arctan_op(const TensorImplPtr& a) {
    return AtanBackward::forward(a);
}
TensorImplPtr AtanBackward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr& x,
                                              const TensorImplPtr&) {
    if (is_complex(dtype_))
        return div_op(g, conj_if_complex(add_op(mul_op(x, x), ones_like_op(x))));
    // 1 / (1 + x^2)
    return div_op(g, add_op(ones_like_op(x), square_op(x)));
}

LUCID_REGISTER_OP(AtanBackward)

}  // namespace lucid
