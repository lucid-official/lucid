// lucid/_C/ops/linalg/Norm.cpp
//
// Implementation of the tensor norm op and its autograd backward node.
//
// Forward: dispatches to IBackend::linalg_norm() via Dispatcher.
//   CPU path: Apple Accelerate vDSP routines for dot products / sum-of-abs.
//   GPU path: MLX reduction ops (sum, abs, sqrt as needed).
//
// Backward:
//   ord=2: ∂L/∂A = (A / clip(N, ε, ∞)) ⊙ expand(∂L/∂N)
//          Derived from d/dA [sqrt(sum Aᵢ²)] = A / ‖A‖.
//   ord=1: ∂L/∂A = sign(A) ⊙ expand(∂L/∂N)
//          Derived from d/dA [sum |Aᵢ|] = sign(Aᵢ).
//
// The expand_back lambda inside grad_from() handles the general case of
// re-expanding the reduced gradient to the original shape regardless of
// whether keepdims was true/false or the reduction was partial/full.
//
// File-local reduced_shape() computes the output shape from the input shape
// and the (axes, keepdims) arguments; it is called both in norm_op (to
// construct the output TensorImpl) and implicitly drives the backward shape
// inference via out_shape_.

#include "Norm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <variant>
#include <vector>

#include "../../autograd/Engine.h"
#include "../../autograd/Helpers.h"
#include "../../backend/Dispatcher.h"
#include "../../compile/Tracer.h"
#include "../../core/Error.h"
#include "../../core/ErrorBuilder.h"
#include "../../core/GradMode.h"
#include "../../core/Helpers.h"
#include "../../core/OpRegistry.h"
#include "../../core/Profiler.h"
#include "../../core/SchemaGuard.h"
#include "../../core/Scope.h"
#include "../../core/TensorImpl.h"
#include "../../core/Validate.h"
#include "../../kernel/NaryKernel.h"
#include "../../ops/bfunc/Add.h"
#include "../../ops/bfunc/Compare.h"
#include "../../ops/bfunc/Div.h"
#include "../../ops/bfunc/Mul.h"
#include "../../ops/bfunc/Pow.h"
#include "../../ops/bfunc/Sub.h"
#include "../../ops/gfunc/Gfunc.h"
#include "../../ops/ufunc/Arith.h"
#include "../../ops/ufunc/Astype.h"
#include "../../ops/ufunc/Discrete.h"
#include "../../ops/ufunc/Exponential.h"
#include "../../ops/ufunc/Predicate.h"
#include "../../ops/ufunc/Reductions.h"
#include "../../ops/ufunc/ScalarParam.h"
#include "../../ops/utils/Layout.h"
#include "../../ops/utils/Select.h"
#include "../../ops/utils/View.h"
#include "_Detail.h"

namespace lucid {

// AmpPolicy::KeepInput: preserve the input dtype so that the A/N division in
// the backward does not silently lose precision through AMP downcasting.
const OpSchema NormBackward::schema_v1{"norm", 1, AmpPolicy::KeepInput, true, "", true};

namespace {

// ``t`` — shaped like a reduction over ``axis`` of a ``full``-shaped tensor — with
// every reduced axis present as size 1, so a binary op broadcasts it against the
// full shape.  Two cases:
//   - keepdims or a full reduction (axis empty): the dimensions are all
//     present (possibly all-ones), so ``t`` is already that.
//   - otherwise the missing axes are re-inserted.  Indices are normalised
//     (negative -> positive) and sorted ascending so that each unsqueeze_op
//     call inserts at the right logical position even as previously inserted
//     axes shift subsequent dimension indices.
TensorImplPtr keepdim_view(const TensorImplPtr& t,
                           const Shape& full,
                           const std::vector<int>& axis,
                           bool keepdims) {
    if (keepdims || axis.empty())
        return t;
    const int ndim = static_cast<int>(full.size());
    std::vector<int> sorted_axes;
    for (int a : axis)
        sorted_axes.push_back(a < 0 ? a + ndim : a);
    std::sort(sorted_axes.begin(), sorted_axes.end());
    auto result = t;
    for (int a : sorted_axes)
        result = unsqueeze_op(result, a);
    return result;
}

// ``t`` broadcast back to ``full``, re-inserting the reduced axes first.
TensorImplPtr expand_reduced(const TensorImplPtr& t,
                             const Shape& full,
                             const std::vector<int>& axis,
                             bool keepdims) {
    return broadcast_to_op(keepdim_view(t, full, axis, keepdims), full);
}

// The eager gradient of a norm node: ``grad_from`` over detached views of the
// saved input ``a``, the saved norm ``n`` and the incoming gradient.
template <class GradFrom>
std::vector<Storage> detached_norm_grad(const Storage& a,
                                        const Shape& a_shape,
                                        const Storage& n,
                                        const Shape& n_shape,
                                        Storage grad_out,
                                        Dtype dt,
                                        Device device,
                                        GradFrom&& grad_from) {
    NoGradGuard ng;
    using ::lucid::helpers::fresh;
    auto A = fresh(Storage{a}, a_shape, dt, device);
    auto N = fresh(Storage{n}, n_shape, dt, device);
    auto dN = fresh(std::move(grad_out), n_shape, dt, device);
    return {grad_from(A, N, dN)->storage()};
}

}  // namespace

// Backward pass for norm_op.
TensorImplPtr NormBackward::grad_from(const TensorImplPtr& A,
                                      const TensorImplPtr& N,
                                      const TensorImplPtr& dN) const {
    auto expand_back = [&](const TensorImplPtr& t) {
        return expand_reduced(t, input_shapes_[0], axis_, keepdims_);
    };

    if (ord_ == 2.0) {
        // L2 gradient: dA = (A / clip(N, ε)) * expand(dN)
        // The clip prevents NaN when A = 0 (‖A‖ = 0 means the gradient of ‖A‖
        // is technically undefined; we follow reference framework in returning 0 there).
        auto N_exp = expand_back(clip_op(N, 1e-12, 1e30));
        auto dN_exp = expand_back(dN);
        return mul_op(div_op(A, N_exp), dN_exp);
    }
    if (ord_ == 1.0) {
        // L1 gradient: dA = sign(A) * expand(dN)
        return mul_op(sign_op(A), expand_back(dN));
    }
    ErrorBuilder("norm_backward").not_implemented("gradient only implemented for ord=1 and ord=2");
    return nullptr;
}

std::vector<Storage> NormBackward::apply(Storage grad_out) {
    return detached_norm_grad(
        saved_inputs_[0], input_shapes_[0], saved_output_, out_shape_, std::move(grad_out), dtype_,
        device_,
        [this](const auto& A, const auto& N, const auto& dN) { return grad_from(A, N, dN); });
}

std::vector<TensorImplPtr> NormBackward::apply_for_graph(const TensorImplPtr& grad_out) {
    // The norm is recomputed from the tracked input so ord=2's A / N carries
    // N's own dependence on A into the second derivative; ord=1's sign(A)
    // has derivative zero but stays in the graph, as sign is an op of A.
    const auto& A = saved_impl_inputs_[0];
    if (!A)
        ErrorBuilder("norm").fail("graph-mode backward is missing its saved input");
    auto N = norm_op(A, ord_, axis_, keepdims_);
    return {zero_derivative_through(grad_from(A, N, grad_out), next_edges()[0])};
}

// Register NormBackward in the global op registry.
LUCID_REGISTER_OP(NormBackward)

namespace {

// Compute the output shape after reducing sh over axes with optional keepdims.
//
// If axes is empty the entire tensor collapses: to [] (scalar) without
// keepdims, or to a rank-N all-ones shape with keepdims.
// Otherwise, each reduced axis is removed or replaced by 1 depending on
// keepdims.  Negative axis values are normalised to positive here.
Shape reduced_shape(const Shape& sh, const std::vector<int>& axes, bool keepdims) {
    if (axes.empty()) {
        if (keepdims)
            return Shape(sh.size(), 1);  // keep all dims as size-1
        return Shape{};                  // global reduction to scalar
    }
    // Mark which dimensions are reduced.
    std::vector<bool> mask(sh.size(), false);
    for (int a : axes) {
        int p = a < 0 ? a + static_cast<int>(sh.size()) : a;
        mask[p] = true;
    }
    Shape out;
    for (std::size_t i = 0; i < sh.size(); ++i) {
        if (mask[i]) {
            if (keepdims)
                out.push_back(1);  // collapsed but kept as a stub
            // else: dimension is simply removed from the output shape
        } else {
            out.push_back(sh[i]);  // non-reduced dimension passes through
        }
    }
    return out;
}

}  // namespace

// Compute the p-norm of tensor a over the specified axes.
//
// The backward hyperparameters (ord, axis, keepdims) are stored on the
// NormBackward node so it can reconstruct expand_back at backward time.
// saved_output_ captures the forward norm value N so the backward can
// compute A/N without re-running the forward.
// save_inputs=true stores A in saved_inputs_[0] for the L2 numerator.
TensorImplPtr norm_op(const TensorImplPtr& a_in, double ord, std::vector<int> axis, bool keepdims) {
    using namespace linalg_detail;
    Validator::input(a_in, "norm.a").non_null();
    SchemaGuard sg{NormBackward::schema_v1, a_in->dtype(), a_in->device()};
    const TensorImplPtr a = astype_op(a_in, sg.effective_dtype());
    require_float(a->dtype(), "norm");
    // Checked here, for both devices: the CPU kernel took an axis the input
    // lacks without a word — ``dims=[1]`` on a 1-D input returned ``|x|``
    // unreduced — while Metal raised MLX's own "Invalid axis".
    // A 0-d input's one axis is notional (``wrap_dim``): norm over it is
    // the norm over nothing, the empty axis list.
    distinct_dims(axis, static_cast<int>(a->shape().size()), "norm");
    if (a->shape().empty())
        axis.clear();
    Shape out_shape = reduced_shape(a->shape(), axis, keepdims);
    OpScopeFull scope{"norm", a->device(), a->dtype(), out_shape};
    scope.set_attr("ord", ord);
    {
        std::vector<std::int64_t> ax_v;
        ax_v.reserve(axis.size());
        for (int v : axis)
            ax_v.push_back(static_cast<std::int64_t>(v));
        scope.set_attr("axis_list", std::move(ax_v));
    }
    scope.set_attr("keepdims", keepdims);

    Storage out_storage =
        backend::Dispatcher::for_device(a->device())
            .linalg_norm(a->storage(), a->shape(), ord, axis, keepdims, a->dtype());
    auto out = fresh(std::move(out_storage), out_shape, a->dtype(), a->device());
    if (auto* trc = ::lucid::compile::current_tracer()) {
        trc->on_op_io({a}, out);
    }
    auto bwd = std::make_shared<NormBackward>();
    // Copy the hyperparameters onto the backward node.
    bwd->ord_ = ord;
    bwd->axis_ = axis;
    bwd->keepdims_ = keepdims;
    bwd->keep_output(out->storage());
    // save_inputs=true: NormBackward reads A from saved_inputs_[0] for ord=2.
    kernel::NaryKernel<NormBackward, 1>::wire_autograd(std::move(bwd), {a}, out, true);
    return out;
}

// ``internal``: ``lucid.linalg.vector_norm`` is the one public entry, and it
// reaches this kernel only through ``_p_norm`` (H8: one canonical path).
const OpSchema PNormBackward::schema_v1{"p_norm", 1,   AmpPolicy::KeepInput, true, "", 1, 1, {},
                                        true,     true};

namespace {

// ``ln`` of ``n^(1/p)``, the bound on ``N / m`` for a slice of ``n`` entries: the sum of the
// ratios ``(|x| / m)^p``, each at most 1, is at most ``n``.
double log_ratio_bound(const Shape& full, const std::vector<int>& axis, double p) {
    const int ndim = static_cast<int>(full.size());
    double entries = 1.0;
    if (axis.empty()) {
        for (std::int64_t extent : full)
            entries *= static_cast<double>(extent);
    } else {
        for (int a : axis)
            entries *= static_cast<double>(full[a < 0 ? a + ndim : a]);
    }
    return std::log(std::max(entries, 1.0)) / p;
}

// ``x^e`` for a base of at most ``exp(log_base)``, the exponent split into its float32 head and
// the tail the head loses.  ``pow_scalar_op`` rounds ``e`` to float32 (relative 6e-8), which a
// base near 1e20 turns into a relative error of ``tail * ln(x)`` ~ 1e-6 in the power: 20 ulp for
// ``1 - p`` at p = 0.1.  The tail's power is ``1 + tail * ln(x)``, good to a float32 ulp of 1, so
// a second power of the reduced operand restores it where it is more than half an ulp.  That
// factor is a constant of the call: its slope is ``tail / x`` of the power's own ``e / x``
// (2e-8 of it), and with its graph the tail node would meet the cotangent times the power, an
// intermediate 1e6 above the answer, in a higher derivative.  A float64 exponent is exact as it
// is.
TensorImplPtr pow_by_parts(const TensorImplPtr& x, double e, double log_base) {
    const double head = static_cast<double>(static_cast<float>(e));
    constexpr double half_ulp = 3e-8;
    if (x->dtype() == Dtype::F64 || std::abs(e - head) * log_base < half_ulp)
        return pow_scalar_op(x, e);
    TensorImplPtr tail;
    {
        NoGradGuard ng;
        // An infinite base has the power ``inf`` for a positive tail and 0 for a negative one,
        // and the head's ``inf`` times that 0 is NaN: the correction is 1 where there is
        // nothing to correct.  A NaN base keeps its NaN through the head.
        tail = where_op(isfinite_op(x), pow_scalar_op(x, e - head), ones_like_op(x));
    }
    return mul_op(pow_scalar_op(x, head), tail);
}

// The largest magnitude of each slice of ``magnitude`` (``full``-shaped, reduced over ``axis`` with
// the reduced axes kept as size 1), without the graph; 1 where it is zero or not finite.
TensorImplPtr
slice_top(const TensorImplPtr& magnitude, const Shape& full, const std::vector<int>& axis) {
    NoGradGuard ng;
    TensorImplPtr top = magnitude;
    if (!full.empty()) {
        std::vector<int> axes = axis;
        if (axes.empty())
            for (int d = 0; d < static_cast<int>(full.size()); ++d)
                axes.push_back(d);
        top = max_op(magnitude, axes, true);
    }
    auto finite = where_op(isfinite_op(top), top, ones_like_op(top));
    return masked_fill_op(finite, equal_op(finite, zeros_like_op(finite)), 1.0);
}

// ``d * (n / m)^(1-p)`` for the reduced norm ``n`` and cotangent ``d`` and the slice's largest
// magnitude ``m``; ``log_bound`` is :func:`log_ratio_bound`.
//
// The ratio ``n / m`` is up to ``n_slice^(1/p)``: 1e40 for 1e4 entries at p = 0.1, past
// float32's 3.4e38, while the product (``n_slice^((1-p)/p)`` ~ 1e36) is a good float.  Where the
// bound is below 1e35 the ratio is formed and powered whole, and the cotangent multiplied in.
// Above it neither the ratio nor its power is: ``n / m = q q'`` with ``c = sqrt(n) / sqrt(m)``,
// ``q' = c`` and ``q = n / (m c)``, both factors the ratio's square root (at most 1e50, 1e19
// where the whole fits), and ``d`` is folded into the first power before the second:
// ``(d q^(1-p)) q'^(1-p)``, every partial product no larger than the answer (both powers are at
// least 1).  ``m c`` is a constant of the call, so the graph's only ``n`` is in ``q``, linear in
// it; ``c = 1`` where ``n = m``, as it must for a slice of one entry.  A non-finite norm gives
// ``m c`` the cap and ``q`` = inf, the answer the whole ratio had.
//
// The split is for the slices that need it because it costs more headroom in a higher
// derivative: the cotangent meets ``q'^(1-p)`` before the power's derivative divides by ``m c``,
// where the whole ratio's chain divides by ``m`` (a third derivative near 1e30 lost 1e3 of it).
TensorImplPtr quasi_scale(const TensorImplPtr& n,
                          const TensorImplPtr& d,
                          const TensorImplPtr& m,
                          double p,
                          double log_bound) {
    constexpr double kSplitAboveLog = 80.0;  // ln(1e35)
    if (log_bound <= kSplitAboveLog)
        return mul_op(pow_by_parts(div_op(n, m), 1.0 - p, log_bound), d);
    const double cap = n->dtype() == Dtype::F64 ? std::numeric_limits<double>::max()
                                                : std::numeric_limits<float>::max();
    TensorImplPtr pivot, tail;
    {
        NoGradGuard ng;
        auto root = div_op(sqrt_op(n), sqrt_op(m));
        pivot = clip_op(mul_op(m, root), 0.0, cap);
        tail = pow_by_parts(root, 1.0 - p, log_bound);
    }
    return mul_op(mul_op(d, pow_by_parts(div_op(n, pivot), 1.0 - p, log_bound)), tail);
}

// ``sign(A) (|A| / m)^(p-1)`` for the slice's largest magnitude ``m`` (``magnitude`` is ``|A|``).
// A zero entry has the slope 0 (its power is infinite there): the base 1 gives ``sign(0) * 1``.
TensorImplPtr quasi_slope(const TensorImplPtr& A,
                          const TensorImplPtr& magnitude,
                          const TensorImplPtr& m,
                          double p) {
    auto ratio = div_op(magnitude, m);
    auto base = masked_fill_op(ratio, equal_op(ratio, zeros_like_op(ratio)), 1.0);
    return mul_op(sign_op(A), pow_scalar_op(base, p - 1.0));
}

// ``dA`` of an order below 1: ``sign(A) (|A| / N)^(p-1) * dN``, formed relative to the slice's
// largest magnitude ``m`` instead of to the norm.
//
// ``N`` can exceed ``m`` by ``n^(1/p)`` (1e33 for 4096 entries at p = 0.1), so the ratio
// ``u = |A| / N`` of an ordinary entry is below float32's smallest normal (Metal flushes it to 0,
// which the zero-entry mask then reads as a zero entry: a silent 0 for a slope of 1e33) while
// the slope ``u^(p-1)`` is a perfectly good float.  ``(|A| / N)^(p-1) = (|A| / m)^(p-1) *
// (N / m)^(1-p)`` and both factors are at least 1: ``|A| / m`` is in (0, 1] and ``N / m`` in
// [1, n^(1/p)], so neither underflows, and their product is the slope (it overflows only where
// the slope does).  ``m`` is a constant of the call: the slope is homogeneous of degree 0 in the
// scale, so any positive constant gives the same function and the same derivatives.  A zero or
// non-finite ``m`` (an all-zero slice, an infinity, a NaN) is 1, as the norm's own zero is settled
// by the caller.
//
// ``n_safe`` and ``d_live`` are the norm and its gradient on the reduced shape with the zero
// slices settled; :func:`quasi_scale` multiplies the cotangent into the reduced ``(N / m)^(1-p)``
// before the full-size slope does (the slope is at least 1).
TensorImplPtr quasi_grad(const TensorImplPtr& A,
                         const TensorImplPtr& n_safe,
                         const TensorImplPtr& d_live,
                         double p,
                         const Shape& full,
                         const std::vector<int>& axis,
                         bool keepdims) {
    auto magnitude = abs_op(A);
    auto m = slice_top(magnitude, full, axis);
    auto scale = quasi_scale(keepdim_view(n_safe, full, axis, keepdims),
                             keepdim_view(d_live, full, axis, keepdims), m, p,
                             log_ratio_bound(full, axis, p));
    return mul_op(quasi_slope(A, magnitude, m, p), scale);
}

// ``sign(u) |u|^(p-1)`` of the ratio ``u = A / N`` for an order of at least 1, written
// ``u |u|^(p-2)`` where that is as good: one op fewer.  From p = 3 up, and from p > 2 when nothing
// is recorded, the slope of ``|u|^(p-2)`` is finite at 0 (or only the value is wanted).  In (2, 3)
// a recorded graph keeps ``|u|^(p-1)``, whose slope ``(p-1) |u|^(p-2)`` is finite there, where
// ``|u|^(p-2)``'s infinite slope would meet the zero factor ``u``.  Below 2 even ``|u|^(p-1)`` has
// an infinite slope at a zero entry, and that ``inf * 0`` (through ``sign``'s zero slope) is a NaN
// that the cotangent sum of ``N`` carries to every entry of the slice, so a recorded graph of
// ``p = 1`` takes the power of 1 at a zero entry instead (its slope is ``sign(0) = 0`` either way,
// the value is the same, and only that entry's own second derivative differs: 0, where the true
// Hessian is infinite).  A recorded graph of an order in (0, 1) or (1, 2) is
// :func:`recorded_grad`'s.
TensorImplPtr ratio_slope(const TensorImplPtr& u, double p, bool recorded) {
    if (p == 2.0)
        return u;
    if (p == 3.0)
        return mul_op(u, abs_op(u));
    if (p > 3.0 || (p > 2.0 && !recorded))
        return mul_op(u, pow_scalar_op(abs_op(u), p - 2.0));
    auto magnitude = abs_op(u);
    if (recorded && p < 2.0)
        magnitude = masked_fill_op(magnitude, equal_op(magnitude, zeros_like_op(magnitude)), 1.0);
    return mul_op(sign_op(u), pow_scalar_op(magnitude, p - 1.0));
}

// ``dA`` of an order in (0, 1) or (1, 2) as a recorded graph: ``sign(A) (|A| / N)^(p-1) * dN``
// written so that no backward of it forms an intermediate outside float32 when its answer is in.
//
// Below p = 2 the power ``|x|^(p-1)`` has the slope ``(p-1) |x|^(p-2)``, huge for an entry far
// below the norm, and the second derivative walks it.  Through the ratio ``u = |A| / N`` the
// cotangent ``w`` met ``|u|^(p-2)`` before the division by ``N`` that brings the product back
// (``w`` ~ 1e20, ``u`` = 1e-30, p = 1.1: 1e47 on the way to the answer 1e27).  Nothing that
// divides by ``N`` can come earlier in a chain that starts at ``u``.  A single unit per slice
// (the largest entry, ``N``; the smallest) only moves the failure: the smallest entry's partial
// product overflows in the first, the largest entry's underflows in the second (Metal flushes
// it: a slice from 1 to 1e-35 with a cotangent of 1e-3).  The unit that cannot fail is the
// entry's own.
//
// The slope is therefore written as the power law that agrees with it at the point:
//
//     sign(A) (|A| / N)^(p-1) = G * (|A| / |A_c|)^(p-1)    [* (N / N_c)^(1-p) for p > 1]
//
// where ``G`` is the eager slope and ``A_c``, ``N_c`` are the values of ``A`` and ``N``, constants
// of the call.  The identity holds for every ``A``, so the function, and with it every derivative
// order, is the gradient's.  The base ``|A| / |A_c|`` is 1: ``(p-1) 1^(p-2)`` is the power's
// slope whatever the entry's size, the cotangent meets the norm's factor and ``G`` first and
// ``1 / |A_c|`` last, and the largest partial product of an entry is its answer times ``|A_c|``
// (``w G`` for p > 1: at most ``w``).  For p < 1 that is an entry above 1 whose answer is within a
// factor of its size of float32's range, the one place a quasi-norm still overflows with an
// answer that fits.  A higher derivative differentiates the same factors and stays in each
// entry's own unit, so it is as scale-free as the ratio form was.  The value is ``G * 1 * scale``:
// the eager gradient, to the bit.
//
// What multiplies the slope is the norm's factor, the reduced ``scale``: :func:`quasi_scale` for
// p < 1 (the whole of LCD-1009's / LCD-1017's range handling, with the cotangent folded in where
// it keeps the partial products in range), ``(N / N_c)^(1-p) dN`` for p > 1, whose first factor
// is 1 and whose slope ``(1-p) / N_c`` is the norm's.  ``N_c`` is ``N`` where that is finite and 1
// where it is not: an infinite norm is divided by 1, which gives the factor 0, as the ratio form
// gave the gradient 0.
//
// ``G`` comes from the code the eager path runs (:func:`ratio_slope`, :func:`quasi_slope`).  A
// zero entry has ``G = 0`` and takes the base 1 (the power is infinite there): its slope is
// ``sign(0) = 0``, and its own second derivative is 0 where the true Hessian diagonal is infinite.
TensorImplPtr recorded_grad(const TensorImplPtr& A,
                            const TensorImplPtr& n_safe,
                            const TensorImplPtr& d_live,
                            double p,
                            const Shape& full,
                            const std::vector<int>& axis,
                            bool keepdims) {
    auto n = keepdim_view(n_safe, full, axis, keepdims);
    auto d = keepdim_view(d_live, full, axis, keepdims);
    auto magnitude = abs_op(A);
    TensorImplPtr slope, scale, zero, unit;
    {
        NoGradGuard ng;
        zero = equal_op(magnitude, zeros_like_op(magnitude));
        unit = masked_fill_op(magnitude, zero, 1.0);
    }
    if (p < 1.0) {
        auto top = slice_top(magnitude, full, axis);
        {
            NoGradGuard ng;
            slope = quasi_slope(A, magnitude, top, p);
        }
        scale = quasi_scale(n, d, top, p, log_ratio_bound(full, axis, p));
    } else {
        TensorImplPtr n_c;
        {
            NoGradGuard ng;
            slope = ratio_slope(div_op(A, n), p, false);
            n_c = mul_op(n, ones_like_op(n));
            n_c = where_op(isfinite_op(n_c), n_c, ones_like_op(n_c));
        }
        scale = mul_op(pow_scalar_op(div_op(n, n_c), 1.0 - p), d);
    }
    auto base = masked_fill_op(div_op(magnitude, unit), zero, 1.0);
    return mul_op(mul_op(slope, pow_scalar_op(base, p - 1.0)), scale);
}

// A linear map for the recorded p-norm gradient: the value is ``x * a`` and the backward is
// ``g * b``, ``a`` and ``b`` constants that broadcast into ``x``.  ``a != b`` moves a factor from
// the backward to the value (``PNormBackward::apply_for_graph``); the recorded backward is the map
// with the two swapped, so every derivative order moves it the other way again.  Not registered:
// no public op builds it.
class PNormScaleBackward : public FuncOp<PNormScaleBackward, 3> {
public:
    static const OpSchema schema_v1;
    static constexpr GradReads<3> kGradReads{{{false, true, true}, {}, {}}};

    std::vector<Storage> apply(Storage grad_out) override {
        NoGradGuard ng;
        using ::lucid::helpers::fresh;
        auto g = fresh(std::move(grad_out), out_shape_, dtype_, device_);
        auto b = fresh(Storage{saved_inputs_[2]}, input_shapes_[2], dtype_, device_);
        return {mul_op(g, b)->storage(), Storage{}, Storage{}};
    }

    std::vector<TensorImplPtr> apply_for_graph(const TensorImplPtr& grad_out) override;
};

const OpSchema PNormScaleBackward::schema_v1{"p_norm_scale", 1,  AmpPolicy::KeepInput,
                                             true,           "", true};

// A null ``a`` is 1: the value is ``x`` itself, an alias with no pass over it.
TensorImplPtr moved_factor(const TensorImplPtr& x, const TensorImplPtr& a, const TensorImplPtr& b) {
    TensorImplPtr out, forward = a;
    {
        NoGradGuard ng;
        if (a) {
            out = mul_op(x, a);
        } else {
            out = TensorImpl::make_view(x, x->shape(), x->stride(), 0, /*join_family=*/false);
            forward = ones_like_op(b);
        }
    }
    kernel::NaryKernel<PNormScaleBackward, 3>::wire_autograd(std::make_shared<PNormScaleBackward>(),
                                                             {x, forward, b}, out, true);
    out->set_grad_output_nr(0);
    return out;
}

std::vector<TensorImplPtr> PNormScaleBackward::apply_for_graph(const TensorImplPtr& grad_out) {
    return {moved_factor(grad_out, saved_impl_inputs_[2], saved_impl_inputs_[1]), TensorImplPtr{},
            TensorImplPtr{}};
}

// The power of two that brings each norm of ``n`` below 1 into [1, 2) (1 for a norm of 1 or
// more, a zero or a non-finite one), its exponent at most ``max_exponent``.
TensorImplPtr unit_factor(const TensorImplPtr& n, double max_exponent) {
    NoGradGuard ng;
    auto usable = where_op(isfinite_op(n), n, ones_like_op(n));
    usable = masked_fill_op(usable, equal_op(usable, zeros_like_op(usable)), 1.0);
    auto exponent = sub_op(zeros_like_op(usable), floor_op(log2_op(usable)));
    exponent = clip_op(exponent, 0.0, max_exponent);
    return pow_op(add_op(ones_like_op(n), ones_like_op(n)), exponent);
}

}  // namespace

TensorImplPtr PNormBackward::grad_from(const TensorImplPtr& A,
                                       const TensorImplPtr& N,
                                       const TensorImplPtr& dN) const {
    // A zero norm has the subgradient 0 (its ratio is 0 / 0); a NaN norm is not
    // zero and keeps its NaN.  Both are settled on the reduced shape: a zero
    // slice divides by 1 and takes a zero cotangent, so its gradient is
    // ``0 * 0`` with no full-size mask, and the derivative through the cotangent
    // and the norm is 0 there, as the masked gradient's was.
    auto zero = equal_op(N, zeros_like_op(N));
    auto n_safe = masked_fill_op(N, zero, 1.0);
    auto d_live = masked_fill_op(dN, zero, 0.0);
    const Shape& full = input_shapes_[0];
    const bool recorded = GradMode::is_enabled();
    // A recorded graph below p = 2 is walked by the second derivative, whose cotangent must
    // not meet ``|u|^(p-2)`` before the division by ``N`` (:func:`recorded_grad`).  Eager mode
    // has no second walk: the ratio form (p > 1) and :func:`quasi_grad` (p < 1) are cheaper.
    if (recorded && p_ < 2.0 && p_ != 1.0)
        return recorded_grad(A, n_safe, d_live, p_, full, axis_, keepdims_);
    if (p_ < 1.0)
        return quasi_grad(A, n_safe, d_live, p_, full, axis_, keepdims_);
    // ``u = A / N``, in [-1, 1]: the slope never forms a power of the norm.
    auto u = div_op(A, keepdim_view(n_safe, full, axis_, keepdims_));
    auto slope = ratio_slope(u, p_, recorded);
    return mul_op(slope, keepdim_view(d_live, full, axis_, keepdims_));
}

std::vector<Storage> PNormBackward::apply(Storage grad_out) {
    return detached_norm_grad(
        saved_inputs_[0], input_shapes_[0], saved_output_, out_shape_, std::move(grad_out), dtype_,
        device_,
        [this](const auto& A, const auto& N, const auto& dN) { return grad_from(A, N, dN); });
}

std::vector<TensorImplPtr> PNormBackward::apply_for_graph(const TensorImplPtr& grad_out) {
    // The norm is recomputed from the tracked input, so the ratio |A| / N
    // carries N's own dependence on A into the second derivative.
    const auto& A = saved_impl_inputs_[0];
    if (!A)
        ErrorBuilder("p_norm").fail("graph-mode backward is missing its saved input");
    // A slice with a norm below 1 is differentiated as ``lambda * A``, ``lambda`` a power of two
    // that brings its norm into [1, 2): the gradient is homogeneous of degree 0, so the value is
    // the same, and the second derivative is ``H(A) w = H(lambda A) (lambda w)``.  The cotangent
    // ``w`` must meet ``lambda`` before it meets the slope's ``|u|^(p-2)`` (1e-25 * 1e-20 is
    // not a float32), and a subnormal slice must be out of the subnormals before anything
    // divides by it.  So ``lambda`` is applied to the cotangent at the gradient's output (and
    // taken from ``dN``, which it must not reach), and to the value, not the cotangent, at the
    // input.  ``lambda`` can reach 1 / 1e-45, too much for a cotangent of 1, so the cotangent
    // takes at most ``2^cot_exponent`` of it and the input's backward the rest, which is where a
    // result past the dtype's range becomes a signed infinity.  Norms of 1 or more get factors
    // of 1.  ``p = 1`` has no power of the ratio, and half dtypes have no room for the factor.
    const bool wide = dtype_ == Dtype::F64;
    if (p_ == 1.0 || (!wide && dtype_ != Dtype::F32) || compile::current_tracer()) {
        auto N = p_norm_op(A, p_, axis_, keepdims_);
        return {zero_derivative_through(grad_from(A, N, grad_out), next_edges()[0])};
    }
    const double max_exponent = wide ? 1022.0 : 126.0;
    const double cot_exponent = wide ? 900.0 : 96.0;
    const Shape& full = input_shapes_[0];
    TensorImplPtr lambda, cot, rest, inverse_cot, eager_norm, subnormal;
    {
        NoGradGuard ng;
        using ::lucid::helpers::fresh;
        auto n = fresh(Storage{saved_output_}, out_shape_, dtype_, device_);
        auto reduced = unit_factor(n, max_exponent);
        auto capped = clip_op(reduced, 0.0, std::exp2(cot_exponent));
        inverse_cot = div_op(ones_like_op(capped), capped);
        lambda = keepdim_view(reduced, full, axis_, keepdims_);
        cot = keepdim_view(capped, full, axis_, keepdims_);
        rest = div_op(lambda, cot);
        eager_norm = mul_op(n, reduced);
        const double smallest =
            wide ? std::numeric_limits<double>::min() : std::numeric_limits<float>::min();
        subnormal = less_op(n, full_like_op(n, smallest));
    }
    auto scaled = moved_factor(A, lambda, rest);
    auto N = p_norm_op(scaled, p_, axis_, keepdims_);
    TensorImplPtr to_eager;
    {
        // The value of ``N`` is the forward's, times ``lambda``: the reduction of ``lambda * A``
        // can differ from it in the last bit, and the recorded gradient is the eager one to the
        // bit.  ``N + (target - N)`` is the target exactly; the slope is the reduction's.  A
        // subnormal norm has lost bits the scaled reduction keeps, so it stays.
        NoGradGuard ng;
        auto diff = sub_op(eager_norm, N);
        diff = masked_fill_op(diff, subnormal, 0.0);
        to_eager = where_op(isfinite_op(diff), diff, zeros_like_op(diff));
    }
    N = add_op(N, to_eager);
    auto dN = moved_factor(grad_out, TensorImplPtr{}, inverse_cot);
    auto grad = moved_factor(grad_from(scaled, N, dN), TensorImplPtr{}, cot);
    return {zero_derivative_through(grad, next_edges()[0])};
}

LUCID_REGISTER_OP(PNormBackward)

TensorImplPtr p_norm_op(const TensorImplPtr& a_in, double p, std::vector<int> axis, bool keepdims) {
    using namespace linalg_detail;
    Validator::input(a_in, "p_norm.a").non_null();
    if (!(p > 0.0) || !std::isfinite(p))
        ErrorBuilder("p_norm").invalid_argument("p must be finite and positive, got " +
                                                std::to_string(p));
    SchemaGuard sg{PNormBackward::schema_v1, a_in->dtype(), a_in->device()};
    const TensorImplPtr a = astype_op(a_in, sg.effective_dtype());
    require_float(a->dtype(), "p_norm");
    axis = normalize_axes(axis, static_cast<int>(a->shape().size()), "p_norm");
    const Shape out_shape = reduced_shape(a->shape(), axis, keepdims);
    OpScopeFull scope{"p_norm", a->device(), a->dtype(), out_shape};
    scope.set_attr("p", p);
    {
        std::vector<std::int64_t> ax_v(axis.begin(), axis.end());
        scope.set_attr("axis_list", std::move(ax_v));
    }
    scope.set_attr("keepdims", keepdims);

    Storage out_storage =
        backend::Dispatcher::for_device(a->device())
            .p_norm_forward(a->storage(), a->shape(), p, axis, keepdims, a->dtype());
    auto out = fresh(std::move(out_storage), out_shape, a->dtype(), a->device());
    if (auto* trc = ::lucid::compile::current_tracer()) {
        trc->on_op_io({a}, out);
    }
    auto bwd = std::make_shared<PNormBackward>();
    bwd->p_ = p;
    bwd->axis_ = axis;
    bwd->keepdims_ = keepdims;
    bwd->keep_output(out->storage());
    kernel::NaryKernel<PNormBackward, 1>::wire_autograd(std::move(bwd), {a}, out, true);
    return out;
}

}  // namespace lucid
