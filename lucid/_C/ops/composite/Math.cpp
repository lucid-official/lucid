// lucid/_C/ops/composite/Math.cpp
//
// Composition-based elementwise math ops.  Each entry function builds its
// forward graph from existing differentiable ``*_op`` calls; the chain rule
// is provided automatically by the primitives' backward nodes (LogBackward,
// ExpBackward, MulBackward, etc.) so no new schemas are registered here.  A
// composite that must turn a dtype away keeps an unregistered schema for the
// purpose (``frac``), so it refuses through the same helper as the primitives.
//
// Each opens with an :class:`AmpScope` under its own name, so autocast
// applies the composite's row once to its inputs and the primitives inside
// compute in that dtype.

#include "Math.h"

#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include "../../core/Dtype.h"
#include "../../core/ErrorBuilder.h"
#include "../../core/GradMode.h"
#include "../../core/OpSchema.h"
#include "../../core/SchemaGuard.h"
#include "../../core/TensorImpl.h"
#include "../bfunc/Add.h"
#include "../bfunc/Compare.h"
#include "../bfunc/Div.h"
#include "../bfunc/Mul.h"
#include "../bfunc/Pow.h"
#include "../bfunc/Sub.h"
#include "../complex/Conj.h"
#include "../gfunc/Gfunc.h"
#include "../ufunc/Arith.h"
#include "../ufunc/Astype.h"
#include "../ufunc/Discrete.h"
#include "../ufunc/Exponential.h"
#include "../ufunc/Predicate.h"
#include "../ufunc/Trig.h"
#include "../utils/Nextafter.h"
#include "../utils/Promote.h"
#include "../utils/Select.h"
#include "Logical.h"

namespace lucid {

namespace {

// The operand of a unary composite, null-checked before its device is read.
const TensorImplPtr& unary_input(const TensorImplPtr& a, const char* op) {
    if (!a)
        ErrorBuilder(op).fail("null input");
    return a;
}

// What ``frac`` refuses.  The reference has no kernel for a bool or an integer
// (``NotImplementedError``), and a composite has no registered schema to say so:
// this one is never registered, only asked.  Without it a bool reached ``trunc``
// and was refused there under the wrong name.
constexpr OpSchema kFracDtypes = OpSchema{"frac", 1, AmpPolicy::KeepInput, true}
                                     .refusing(kBoolAndSignedIntegers, DtypeRefusal::Kernel)
                                     .refusing_complex();

// ``atan2`` has no complex kernel in the reference either.  Asked of both
// operands, and never registered, as above.
constexpr OpSchema kAtan2Dtypes =
    OpSchema{"atan2", 1, AmpPolicy::KeepInput, true}.refusing_complex();

// The two operands of a binary composite, cast together by its scope.
std::pair<TensorImplPtr, TensorImplPtr>
cast_operands(const AmpScope& amp, const TensorImplPtr& a, const TensorImplPtr& b) {
    auto cast = amp.cast_widest({a, b});
    return {std::move(cast[0]), std::move(cast[1])};
}

// |a - b| of two integer operands, in float32 and without wrapping.  Taken in
// int64 from the larger operand to the smaller, the narrower dtypes cannot
// overflow.  An int64 pair can be up to 2**64 - 1 apart: the difference then
// reads negative, and is the true gap less 2**64.  The gap is rounded, not the
// operands (which would merge neighbours above 2**24); Metal has no float64 to
// keep more of it.
TensorImplPtr integer_gap(const TensorImplPtr& a, const TensorImplPtr& b) {
    const auto ai = astype_op(a, Dtype::I64);
    const auto bi = astype_op(b, Dtype::I64);
    const auto wrapped = where_op(greater_op(ai, bi), sub_op(ai, bi), sub_op(bi, ai));
    const auto gap = astype_op(wrapped, Dtype::F32);
    const auto past_int64 = less_op(wrapped, zeros_like_op(wrapped));
    return where_op(past_int64, add_op(gap, full_like_op(gap, 0x1p64)), gap);
}

// ``log1p(x) = log(1 + x)`` — but not by forming ``1 + x`` and taking the
// log of that, which is where the information goes.  Below the machine
// epsilon ``1 + x`` rounds to exactly 1 and the answer comes back 0 where
// it should be x: ``log1p(1e-30)`` was 0.0 against the reference's 1e-30,
// and everything under about 1e-8 had lost all of its digits.
//
// The standard repair takes the log at the rounded operand and rescales
// by the increment the rounding actually applied:
//
//     u = 1 + x;   log1p(x) = (u - 1 == 0) ? x : log(u) · x / (u - 1)
//
// ``u - 1`` recovers exactly what the addition put in — it is not
// algebraically ``x``, and that difference is the correction.
//
// The rescaling is a value correction only.  Differentiated, it is
// 0/0 or inf/inf wherever ``log(u)`` is not finite: the value at +inf was
// NaN (inf · inf / inf), and the gradient was NaN at x = -1 and below,
// where the derivative is 1 / (1 + x) — +inf at -1, finite beyond.  So
// the graph carries ``log(u)``, whose backward is exactly 1 / (1 + x),
// and the correction is added outside autograd, and only where
// ``log(u)`` is finite; elsewhere ``log(u)`` already is the answer
// (+inf, -inf at -1, NaN below -1 and at NaN).  ``x / (u - 1)`` is
// divided before it multiplies, since it is about 1 and ``log(u) · x``
// overflows float32 from x ≈ 4e36.
//
// Every lane — also where the increment vanished — keeps ``log(u)``'s graph.
// Those lanes used to return ``x`` itself, whose graph has the constant slope
// 1: right for the first derivative and 0 for every later one, so
// ``d²log1p(0)`` was -0 where it is -1 (and ``d³`` 0 where it is 2).
// There ``log(u)`` is exactly +0 and the correction is ``x``, so the sum is
// ``x`` — except for ``x = -0``, where ``(+0) + (-0)`` is +0.  The sum is
// therefore written ``correction - (0 - log(u))``: ``0 - (+0)`` is +0,
// ``(-0) - (+0)`` is -0, and ``0 - v`` is ``-v`` for every other ``v``, so the
// value is the one ``log(u) + correction`` would round to, with ``log1p(-0)``
// still -0 and the slope still +1 / (1 + x).  One value differs from the old
// ``where`` that copied ``x``: a subnormal ``x`` on Metal.  The GPU flushes the
// subtraction's subnormal result, so it comes back as a signed 0, where the
// copy kept its bits (the CPU is unchanged).
TensorImplPtr log1p_lanes(const TensorImplPtr& a) {
    const Dtype dtype = a->dtype();
    if (is_floating_point(dtype) && !is_half_float(dtype) && compile::current_tracer() == nullptr &&
        !a->is_phantom())
        return Log1pBackward::forward(a);

    auto ones = full_like_op(a, 1.0);
    auto zero = full_like_op(a, 0.0);
    auto u = add_op(a, ones);
    auto plain = log_op(u);
    TensorImplPtr correction;
    {
        NoGradGuard no_grad;
        auto increment = sub_op(u, ones);
        TensorImplPtr change, usable;
        if (is_complex(dtype)) {
            // ``log(u + d) = log(u) + d / u`` for the ``d`` the addition lost.
            // The quotient above is NaN for a subnormal complex increment.  A
            // ``d`` of zero is added as it is: it has the sign the real part of
            // ``log1p(-0)`` needs, and ``0 / u`` is NaN at a subnormal ``u``.
            // Where ``a`` itself is not zero, a real part of ``-0`` would give
            // that sign to ``+y²/2`` at ``a = -0 + yj``; ``conj(0)`` is
            // ``+0 - 0j``, which clears it and keeps the imaginary part's sign.
            auto lost = sub_op(a, increment);
            auto exact = where_op(equal_op(a, zero), lost, add_op(lost, conj_op(zero)));
            change = where_op(equal_op(lost, zero), exact, div_op(lost, u));
            usable = isfinite_op(change);
        } else {
            auto vanished = equal_op(increment, zero);
            // ``x / 0`` in the lanes ``vanished`` selects away is inf or NaN,
            // and never read.
            auto accurate = where_op(vanished, a, mul_op(plain, div_op(a, increment)));
            change = sub_op(accurate, plain);
            usable = isfinite_op(plain);
        }
        correction = where_op(usable, change, zero);
    }
    return sub_op(correction, sub_op(zero, plain));
}

}  // namespace

// ── unary compositions ──────────────────────────────────────────────────────

// ``log10(x) = log(x) / log(10)``.  Materialises ``log(10)`` as a same-shape
// constant so the divide kernel does not need scalar broadcasting.
TensorImplPtr log10_op(const TensorImplPtr& a_in) {
    const AmpScope amp{"log10", unary_input(a_in, "log10")->device()};
    const TensorImplPtr a = amp.cast(a_in);
    auto log_a = log_op(a);
    auto ln10 = full_like_op(log_a, std::log(10.0));
    return div_op(log_a, ln10);
}

TensorImplPtr log1p_op(const TensorImplPtr& a_in) {
    const AmpScope amp{"log1p", unary_input(a_in, "log1p")->device()};
    return log1p_lanes(amp.cast(a_in));
}

// ``exp2(x) = 2**x``.  Routing through ``pow_op(2, a)`` reaches the exact
// base-2 power path on CPU and Metal (so integer inputs are exact powers of
// two) while keeping the gradient chain visible to ``PowBackward``.
TensorImplPtr exp2_op(const TensorImplPtr& a_in) {
    const AmpScope amp{"exp2", unary_input(a_in, "exp2")->device()};
    const TensorImplPtr a = amp.cast(a_in);
    return pow_op(full_op({}, 2.0, a->dtype(), a->device()), a);
}

// Fractional part — the ``trunc`` term contributes zero gradient, so the
// gradient w.r.t. ``a`` is just the upstream gradient.
TensorImplPtr frac_op(const TensorImplPtr& a_in) {
    const TensorImplPtr& input = unary_input(a_in, "frac");
    check_schema_dtype(kFracDtypes, input->dtype());
    const AmpScope amp{"frac", input->device()};
    const TensorImplPtr a = amp.cast(a_in);
    return sub_op(a, trunc_op(a));
}

// ── binary compositions ─────────────────────────────────────────────────────

namespace {

// IEEE-754 sign bit of a floating-point tensor ``t`` as a Bool mask (true for
// negative values, ``-0.0``, and ``-nan``).  Under an active compile trace,
// ``_bitcast`` is not traced, so the sign of zero is read via ``1 / t < 0``.
TensorImplPtr float_signbit_mask(const TensorImplPtr& t) {
    if (compile::current_tracer() != nullptr || t->is_phantom()) {
        const auto zero = full_like_op(t, 0.0);
        return logical_or_op(less_op(t, zero),
                             logical_and_op(equal_op(t, zero), less_op(reciprocal_op(t), zero)));
    }
    NoGradGuard no_grad;
    const Dtype idt = (t->dtype() == Dtype::F16 || t->dtype() == Dtype::BF16)
                          ? Dtype::I16
                          : (t->dtype() == Dtype::F32 ? Dtype::I32 : Dtype::I64);
    const auto bits = bitcast_op(t, idt);
    return less_op(bits, full_like_op(bits, 0.0));
}

}  // namespace

// Quadrant-aware arctangent.  Patches ``arctan(y / x)`` with ±π/±0/±π/2/±π/4/±3π/4
// branches via ``where`` based on the IEEE-754 sign bits of the operands; the
// divide is guarded by substituting ±1 for x = ±0 or ±inf and ±1 for y = ±inf
// so the safe branch is always finite.
TensorImplPtr atan2_op(const TensorImplPtr& y_in, const TensorImplPtr& x_in) {
    constexpr double pi = 3.14159265358979323846;
    if (!y_in || !x_in)
        ErrorBuilder("atan2").fail("null input");
    check_schema_dtype(kAtan2Dtypes, y_in->dtype());
    check_schema_dtype(kAtan2Dtypes, x_in->dtype());
    const auto [y_dev, x_dev] = detail::align_binary_devices(y_in, x_in, "atan2");
    const AmpScope amp{"atan2", y_dev->device()};
    const auto [y_amp, x_amp] = cast_operands(amp, y_dev, x_dev);
    auto to_float = [](const TensorImplPtr& t) {
        return is_floating_point(t->dtype()) ? t : astype_op(t, Dtype::F32);
    };
    const TensorImplPtr y = to_float(y_amp);
    const TensorImplPtr x = to_float(x_amp);

    const auto zero_x = full_like_op(x, 0.0);
    const auto zero_y = full_like_op(y, 0.0);
    const auto ones_x = full_like_op(x, 1.0);
    const auto ones_y = full_like_op(y, 1.0);

    const auto x_neg = float_signbit_mask(x);
    const auto y_neg = float_signbit_mask(y);
    const auto x_is_zero = equal_op(x, zero_x);
    const auto y_is_zero = equal_op(y, zero_y);
    const auto x_is_inf = isinf_op(x);
    const auto y_is_inf = isinf_op(y);

    // x = ±0 beside a finite non-zero y keeps its tracked zero: the lane is
    // ±π/2, and ``-y / (x² + y²)`` is its slope in x (a substituted constant
    // gave it 0, and the mixed second derivative 0 where it is ``1 / y²``).
    // The ratio below is ``x / y`` there, so the divisor is the non-zero ``y``.
    const auto x_replaced =
        logical_or_op(x_is_inf, logical_and_op(x_is_zero, logical_or_op(y_is_zero, y_is_inf)));
    const auto safe_x = where_op(x_replaced, where_op(x_neg, neg_op(ones_x), ones_x), x);
    const auto safe_y = where_op(y_is_inf, where_op(y_neg, neg_op(ones_y), ones_y), y);

    // ``arctan(safe_y / safe_x)`` taken on the ratio that is at most 1 in
    // magnitude.  The quotient itself leaves float32 once the operands are
    // 1e20 apart (``q² = inf``, so the slope ``1 / (1 + q²)`` was 0 where the
    // derivative is 1e-10).  Past ``|y| > |x|`` the operands swap, and
    //
    //     arctan(y / x) = sign(y / x) · π/2 - arctan(x / y)
    //
    // — a ``where`` on the operands, not on two quotients: the quotient of the
    // unselected pair would still overflow and its zero cotangent times that
    // infinity is NaN.  Both forms are exact in a neighbourhood of the switch,
    // so a tie (``|y| = |x|``, ``q = ±1``) keeps its derivative.  The divisor
    // is never 0: ``safe_x`` is 0 only beside a non-zero ``safe_y``, and there
    // the operands swap.  A zero ``x`` also leaves its sign bit in ``x_neg``,
    // which the quadrant arithmetic below turns into the right ±π/2.
    const auto swapped = greater_op(abs_op(safe_y), abs_op(safe_x));
    const auto ratio = div_op(where_op(swapped, safe_x, safe_y), where_op(swapped, safe_y, safe_x));
    const auto arc = arctan_op(ratio);
    const auto half_pi = full_like_op(arc, 0.5 * pi);
    const auto swapped_arc =
        sub_op(where_op(logical_xor_op(x_neg, y_neg), neg_op(half_pi), half_pi), arc);
    const auto base = where_op(swapped, swapped_arc, arc);
    const auto pos_zero = full_like_op(base, 0.0);
    const auto neg_zero = neg_op(pos_zero);
    // Hardware arctan(-0.0) on Metal (and half on CPU) returns +0.0; adding -base
    // detached inside NoGradGuard turns base's +0.0 into 0.0 - (+0.0) = 0.0,
    // whereas selecting neg_zero when grad is not tracked or adding a zero-grad
    // -0.0 shift is needed.  Even simpler: ``sub_op(base, base_detached)`` is +0.0
    // with derivative 1 * base', and ``sub_op(neg_zero, sub_op(base_detached, base))``
    // is ``-0.0 - 0.0 = -0.0`` with derivative ``+base'``!
    TensorImplPtr base_detached;
    {
        NoGradGuard no_grad;
        base_detached = add_op(base, pos_zero);
    }
    const auto neg_zero_with_grad = sub_op(neg_zero, sub_op(base_detached, base));
    const auto base_signed =
        where_op(logical_and_op(logical_and_op(y_is_zero, y_neg), logical_not_op(x_neg)),
                 neg_zero_with_grad, base);

    const auto pi_t = full_like_op(base, pi);
    const auto quarter_pi = full_like_op(base, 0.25 * pi);
    const auto three_quarter_pi = full_like_op(base, 0.75 * pi);

    const auto signed_pi = where_op(y_neg, neg_op(pi_t), pi_t);
    const auto signed_half_pi = where_op(y_neg, neg_op(half_pi), half_pi);
    const auto signed_zero = where_op(y_neg, neg_zero, pos_zero);

    const auto x_neg_branch = where_op(y_neg, sub_op(base_signed, pi_t), add_op(base_signed, pi_t));
    const auto normal = where_op(x_neg, x_neg_branch, base_signed);

    const auto y0_branch = where_op(x_neg, signed_pi, signed_zero);
    const auto inf_inf_mag = where_op(x_neg, three_quarter_pi, quarter_pi);
    const auto inf_inf_branch = where_op(y_neg, neg_op(inf_inf_mag), inf_inf_mag);

    auto out = where_op(logical_and_op(x_is_inf, logical_not_op(y_is_inf)), y0_branch, normal);
    out = where_op(logical_and_op(y_is_inf, logical_not_op(x_is_inf)), signed_half_pi, out);
    out = where_op(logical_and_op(x_is_inf, y_is_inf), inf_inf_branch, out);
    out = where_op(logical_and_op(x_is_zero, y_is_zero), y0_branch, out);
    return where_op(logical_or_op(isnan_op(x), isnan_op(y)), base, out);
}

namespace {

// ``hypot`` and ``logaddexp`` are defined on real floating values only, as
// in the reference framework.  An integer or bool input used to fail deep
// inside the composition — a ``DtypeMismatch`` from an internal ``mul`` or
// ``add`` against a float constant — which named neither the op nor the
// reason.
void require_floating(const char* op, const TensorImplPtr& a, const TensorImplPtr& b) {
    for (const auto* t : {&a, &b}) {
        if (*t && !is_floating_point((*t)->dtype()))
            ErrorBuilder(op).not_implemented(std::string("not implemented for ") +
                                             std::string(dtype_name((*t)->dtype())) +
                                             "; cast to a floating dtype first");
    }
}

}  // namespace

// Pythagorean length, scaled so it cannot overflow on the way.
//
// The naive ``sqrt(a² + b²)`` squares first, so ``hypot(1e200, 1e200)``
// overflowed to inf while the answer, 1.41e200, is an ordinary double.
// Avoiding exactly that is what distinguishes ``hypot`` from writing the
// formula out, and the previous comment here said so and left it.
//
// Factoring out the larger magnitude gives ``m · sqrt(1 + (n/m)²)`` where
// the ratio is in [0, 1], so nothing squares above 2.  ``logaddexp``
// immediately below already does the same trick for the same reason.
//
// ``m == 0`` means both operands are zero and the answer is zero; the
// ratio would be 0/0, so the divisor is 1 there and the multiply by ``m``
// puts the zero back.  The divisor is ``m`` itself everywhere else, down
// into the subnormal range: an earlier ``max(m, FLT_MIN)`` floor changed
// the divisor but not the multiplier, so ``hypot(1e-40, 1e-40)`` came back
// 1.00004e-40 instead of 1.4142e-40.
//
// An infinite operand makes the result +inf even when the other is NaN
// (C99 Annex G, and the reference), which the ratio would propagate as NaN.
// That case is overridden last, so the arithmetic above may produce NaN for
// it (inf/inf) without consequence.
//
// The larger magnitude is picked by a ``where`` on the operands, not by
// ``maximum`` / ``minimum``.  ``m · sqrt(1 + (n/m)²)`` is the length for
// either choice, so at a tie (``|a| = |b|``) any pick differentiates it
// exactly; ``maximum`` and ``minimum`` split the tied cotangent between the
// two operands, and the ratio ``n / m`` then has slope 0 where it is not, so
// the second derivative at ``a = b`` was 0 for every scale
// (``hypot(1, 1)``: 0 against 0.354).  The smaller lane enters through the
// raw operand: its sign vanishes in the square, and ``abs`` has slope 0 at 0,
// which made the second derivative along an axis (``hypot(0, 1)``) 0 where it
// is 1.
//
// An infinite lane never reaches that arithmetic: both operands read 0 there,
// and the override answers with ``|inf|``.  Left in, ``0 · inf`` met a zero
// cotangent in the ``where`` that picks the override and every gradient of the
// pair was NaN.  The infinity's slope is its sign and the finite partner's is
// 0 (the reference's partner slope; its own is NaN); when both are infinite the
// second operand wins.
TensorImplPtr hypot_lanes(const TensorImplPtr& a, const TensorImplPtr& b) {
    auto a_inf = isinf_op(a);
    auto b_inf = isinf_op(b);
    auto any_inf = logical_or_op(a_inf, b_inf);
    auto zero = zeros_like_op(a);
    auto lane_a = where_op(any_inf, zero, a);
    auto lane_b = where_op(any_inf, zero, b);
    auto abs_a = abs_op(lane_a);
    auto abs_b = abs_op(lane_b);
    auto b_larger = greater_op(abs_b, abs_a);
    auto big = where_op(b_larger, abs_b, abs_a);
    auto small = where_op(b_larger, lane_a, lane_b);
    auto one = ones_like_op(big);
    auto safe = where_op(equal_op(big, zero), one, big);
    auto ratio = div_op(small, safe);
    auto out = mul_op(big, sqrt_op(add_op(one, square_op(ratio))));
    out = where_op(a_inf, abs_op(a), out);
    return where_op(b_inf, abs_op(b), out);
}

TensorImplPtr hypot_op(const TensorImplPtr& a_in, const TensorImplPtr& b_in) {
    if (!a_in || !b_in)
        ErrorBuilder("hypot").fail("null input");
    require_floating("hypot", a_in, b_in);
    const auto [a_dev, b_dev] = detail::align_binary_devices(a_in, b_in, "hypot");
    const AmpScope amp{"hypot", a_dev->device()};
    const auto [a, b] = cast_operands(amp, a_dev, b_dev);
    return hypot_lanes(a, b);
}

// Numerically-stable ``log(exp(a) + exp(b))``.  Factor out the larger operand,
//
//     hi + log1p(exp(lo - hi)),     lo - hi <= 0
//
// so only the partner's exponential, in [0, 1], is rounded, and ``log1p``
// keeps it: ``log(1 + t)`` returned 0 for every ``t`` under 6e-8 (float32),
// where ``logaddexp(0, -17)`` is 4.1e-8.  The slope, softmax's
// ``1 / (1 + exp(other - self))``, is what that graph differentiates to:
// ``1 - t / (1 + t)`` for the larger operand, ``t / (1 + t)`` for the other.
//
// ``hi`` is picked by a ``where`` on the operands, not ``maximum`` /
// ``minimum``: that split would give a tied pair the cotangent 1/2 each, and
// ``lo - hi`` then has slope 0 where it is not, so the second derivative at
// ``a == b`` was 0 where it is 1/4.  The expression is the function itself
// for either pick, so a tie differentiates exactly.
//
// ``lo - hi`` is NaN for a pair of equal infinities (``inf - inf``), where
// the answer is that infinity.  Those lanes take ``-inf`` instead — the
// partner's weight ``exp(-inf)`` is 0 and ``hi`` is the result — and every
// other lane keeps ``lo - hi``: already ``-inf`` for an infinite ``hi`` or
// ``lo`` beside a different value, NaN for a NaN operand.  Substituting the
// operand of ``exp`` (not the sum) keeps the slope of the infinite lanes
// finite: the finite partner of ``+inf`` has slope 0 and the infinity 1, as
// the weights ``1 / (1 + exp(other - self))`` have.
TensorImplPtr logaddexp_op(const TensorImplPtr& a_in, const TensorImplPtr& b_in) {
    if (!a_in || !b_in)
        ErrorBuilder("logaddexp").fail("null input");
    require_floating("logaddexp", a_in, b_in);
    const auto [a_dev, b_dev] = detail::align_binary_devices(a_in, b_in, "logaddexp");
    const AmpScope amp{"logaddexp", a_dev->device()};
    const auto [a, b] = cast_operands(amp, a_dev, b_dev);
    const auto b_larger = greater_op(b, a);
    auto hi = where_op(b_larger, b, a);
    auto lo = where_op(b_larger, a, b);
    auto equal_infinities = logical_and_op(isinf_op(hi), equal_op(lo, hi));
    auto gap = where_op(equal_infinities,
                        full_like_op(hi, -std::numeric_limits<double>::infinity()), sub_op(lo, hi));
    return add_op(hi, log1p_lanes(exp_op(gap)));
}

// Tolerance check via the standard formula.  We materialise the ``rtol``
// scalar as a same-shape constant tensor so the multiply doesn't depend on
// any scalar-broadcast support in the binary ops.
TensorImplPtr
isclose_op(const TensorImplPtr& a_in, const TensorImplPtr& b_in, double rtol, double atol) {
    if (!a_in || !b_in)
        ErrorBuilder("isclose").fail("null input");
    const auto [a_dev, b_dev] = detail::align_binary_devices(a_in, b_in, "isclose");
    const AmpScope amp{"isclose", a_dev->device()};
    const auto [a, b] = cast_operands(amp, a_dev, b_dev);
    TensorImplPtr diff;
    TensorImplPtr abs_b;
    const auto counts = [](Dtype dt) { return is_integral(dt) || dt == Dtype::Bool; };
    if (counts(a->dtype()) && counts(b->dtype())) {
        // The tolerances are fractions.  Built in an integer dtype they
        // truncate to 0 — ``isclose`` quietly became equality — and in bool
        // ``full_like(…, 1e-8)`` is True, so every pair of bools was "close".
        // They are compared in float32, as a floating input would be.
        diff = integer_gap(a, b);
        abs_b = abs_op(astype_op(b, Dtype::F32));
    } else {
        diff = abs_op(sub_op(a, b));
        abs_b = abs_op(b);
    }
    auto rtol_t = full_like_op(abs_b, rtol);
    auto scaled = mul_op(rtol_t, abs_b);
    auto atol_t = full_like_op(scaled, atol);
    auto tol = add_op(atol_t, scaled);
    auto within_tol = logical_and_op(isfinite_op(diff), less_equal_op(diff, tol));
    return logical_or_op(equal_op(a, b), within_tol);
}

}  // namespace lucid
