// lucid/_C/backend/gpu/Log1p.h
//
// ``log1p`` and softplus for ``mx::compile``-fused Metal graphs (LCD-1196).
//
// MLX's Metal ``log1p`` helper calls ``metal::log``.  The precompiled metallib
// is built with fast-math off and is within 2 ulp; the kernels ``mx::compile``
// builds at run time have it on, where that call is ``fast::log`` -- an absolute
// error bound, so near 1 it loses every relative digit (``log1p(1.2e-7)`` came
// back 40% off).  ``mx::log`` itself calls ``metal::precise::log`` in both.
// A fused graph must therefore not call ``mx::log1p`` or ``mx::logaddexp``.
//
// The same kernels do not hold float16 well either (``x * tanh(softplus(x))``
// passes through the half subnormals), so half operands are evaluated in
// float32 and rounded once, as the CPU stream does.

#pragma once

#include <mlx/array.h>
#include <mlx/ops.h>

namespace lucid {
namespace gpu {

// ``fn(x)`` with a float16 / bfloat16 ``x`` widened to float32 and the answer
// rounded back.
template <class Fn>
::mlx::core::array in_float32(const ::mlx::core::array& x, Fn fn) {
    namespace mx = ::mlx::core;
    if (x.dtype() != mx::float16 && x.dtype() != mx::bfloat16)
        return fn(x);
    return mx::astype(fn(mx::astype(x, mx::float32)), x.dtype());
}

// Two-operand form of :func:`in_float32`; ``y`` shares ``x``'s dtype.
template <class Fn>
::mlx::core::array in_float32(const ::mlx::core::array& x, const ::mlx::core::array& y, Fn fn) {
    namespace mx = ::mlx::core;
    if (x.dtype() != mx::float16 && x.dtype() != mx::bfloat16)
        return fn(x, y);
    return mx::astype(fn(mx::astype(x, mx::float32), mx::astype(y, mx::float32)), x.dtype());
}

// ``log(1 + t)`` for ``t`` in [0, 1].  ``u - 1`` is exact there, so
// ``t - (u - 1)`` is what rounding ``u = 1 + t`` dropped, and adding it to
// ``log u`` restores it (dividing it by ``u`` first moves less than an ulp and
// costs a fifth of the kernel's time).  Where ``u`` rounds to 1 the result is
// ``t``.  Within 1.6 ulp.
inline ::mlx::core::array log1p_fused(const ::mlx::core::array& t) {
    namespace mx = ::mlx::core;
    const mx::array one(1.0, t.dtype());
    const mx::array u = mx::add(one, t);
    return mx::add(mx::log(u), mx::subtract(t, mx::subtract(u, one)));
}

// ``log(1 + e^x) = max(x, 0) + log1p(q)`` with ``q = e^-|x|``, for a caller
// that needs ``q`` as well.
inline ::mlx::core::array softplus_from_q(const ::mlx::core::array& x,
                                          const ::mlx::core::array& q) {
    namespace mx = ::mlx::core;
    const mx::array zero(0.0, x.dtype());
    return mx::add(mx::maximum(x, zero), log1p_fused(q));
}

// ``log(1 + e^x)``.
inline ::mlx::core::array softplus_fused(const ::mlx::core::array& x) {
    namespace mx = ::mlx::core;
    return softplus_from_q(x, mx::exp(mx::negative(mx::abs(x))));
}

}  // namespace gpu
}  // namespace lucid
