// lucid/_C/ops/ufunc/Hyperbolic.cpp
//
// Gradient formulas and entry points for sinh, cosh, and tanh.
//
// sinh and cosh both save the input and call the complementary function in
// their backward pass (sinh→cosh_storage, cosh→sinh_storage).
// tanh saves the *output* instead of the input because the formula
// dL/dx = (1 - y^2) * dL/dy only needs y, which avoids a redundant vvtanhf
// call into vForce.  The sech^2 factor (1 - y^2) is reconstructed from
// storage primitives without a dedicated subtract kernel.

#include "Hyperbolic.h"

#include "../../core/OpRegistry.h"
#include "../bfunc/Mul.h"
#include "../bfunc/Sub.h"
#include "../gfunc/Gfunc.h"

namespace lucid {

const OpSchema SinhBackward::schema_v1{"sinh", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = cosh(x) * dL/dy.  A complex dtype is ``g * conj(cosh(x))``, the reference's order
// (kComplexGrad is AsWritten; a real cosh is its own conjugate).
Storage SinhBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    Storage cx = cosh_storage(saved_inputs_[0], n, dtype_, device_);
    return multiply_storages(g, conj_if_complex(cx, out_shape_, dtype_, device_), n, dtype_,
                             device_);
}

TensorImplPtr sinh_op(const TensorImplPtr& a) {
    return SinhBackward::forward(a);
}
TensorImplPtr SinhBackward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr& x,
                                              const TensorImplPtr&) {
    return mul_op(g, conj_if_complex(cosh_op(x)));
}

LUCID_REGISTER_OP(SinhBackward)

const OpSchema CoshBackward::schema_v1{"cosh", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = sinh(x) * dL/dy.  A complex dtype is ``g * conj(sinh(x))``, the reference's order
// (kComplexGrad is AsWritten; a real sinh is its own conjugate).
Storage CoshBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    Storage sx = sinh_storage(saved_inputs_[0], n, dtype_, device_);
    return multiply_storages(g, conj_if_complex(sx, out_shape_, dtype_, device_), n, dtype_,
                             device_);
}

TensorImplPtr cosh_op(const TensorImplPtr& a) {
    return CoshBackward::forward(a);
}
TensorImplPtr CoshBackward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr& x,
                                              const TensorImplPtr&) {
    return mul_op(g, conj_if_complex(sinh_op(x)));
}

LUCID_REGISTER_OP(CoshBackward)

const OpSchema TanhBackward::schema_v1{"tanh", 1, AmpPolicy::Promote, true, "", true};

// dL/dx = (1 - y^2) * dL/dy, computed as ((-y^2) + 1) * dL/dy.
// Building (1 - y^2) via mul_scalar(-1) + add_scalar(1) avoids a subtraction
// kernel call; the three-step sequence reuses existing storage primitives.
//
// A complex dtype is ``g * conj(1 - y * y)``, the reference's order (kComplexGrad is AsWritten): the
// one is a complex number and the difference is a complex subtraction, so the sign of a zero lane
// is what ``1 - y^2`` gives, not what ``-y^2 + 1`` does.
Storage TanhBackward::grad_formula(const Storage& g) {
    const std::size_t n = shape_numel(out_shape_);
    if (is_complex(dtype_)) {
        const Storage slope =
            subtract_storages(make_ones_storage(out_shape_, dtype_, device_),
                              multiply_storages(saved_output_, saved_output_, n, dtype_, device_),
                              n, dtype_, device_);
        return multiply_storages(g, conj_if_complex(slope, out_shape_, dtype_, device_), n, dtype_,
                                 device_);
    }
    Storage z_sq = square_storage(saved_output_, n, dtype_, device_);
    Storage neg_zsq = mul_scalar_storage(z_sq, -1.0, n, dtype_, device_);
    Storage one_minus = add_scalar_storage(neg_zsq, 1.0, n, dtype_, device_);
    return multiply_storages(g, one_minus, n, dtype_, device_);
}

TensorImplPtr TanhBackward::grad_formula_impl(const TensorImplPtr& g,
                                              const TensorImplPtr&,
                                              const TensorImplPtr& out) {
    // dx = (1 - out^2) * g; a complex dtype is g * conj(1 - out^2)
    auto out_sq = mul_op(out, out);
    auto one_minus = sub_op(ones_like_op(out), out_sq);
    return mul_op(g, conj_if_complex(one_minus));
}

TensorImplPtr tanh_op(const TensorImplPtr& a) {
    return TanhBackward::forward(a);
}
LUCID_REGISTER_OP(TanhBackward)

}  // namespace lucid
