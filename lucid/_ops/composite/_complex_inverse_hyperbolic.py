"""Principal inverse hyperbolic functions of complex tensors (both streams, both widths).

One owner for ``asinh`` / ``acosh`` / ``atanh`` of a complex tensor: the CPU and Metal streams
and ``complex64`` / ``complex128`` run the same graph of real ops, so every branch cut, signed zero,
infinity and huge value is decided in one place.  The naive ``log(z + sqrt(z * z + 1))`` this
replaced lands on the other sheet for ``Re z < 0``, cancels to ``-inf`` for a large negative
``Re z``, and returns NaN at the poles of ``atanh``.

Only the radii where a formula changes form depend on the width (:class:`_Reach`): they are set so
that the term a formula drops is far below the width's precision.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import lucid
from lucid._tensor.tensor import Tensor


@dataclass(frozen=True)
class _Reach:
    """The radii where a formula changes form, for one component width.

    ``far`` is the magnitude past which ``acosh z`` is ``log(2 z)`` and ``atanh z`` is ``1 / z``
    (plus ``i pi / 2``) to the last digit: the dropped terms go as ``1 / (4 |z|^2)``.
    ``small`` is the ratio ``y / x`` below which ``atan(y / x)`` and ``y / x`` round alike
    (``t^2 / 3`` is the relative gap, kept 2^9 under half an ulp).
    """

    far: float
    small: float


_REACH_32 = _Reach(far=2.0**20, small=2.0**-16)
_REACH_64 = _Reach(far=2.0**32, small=2.0**-32)


def _reach(x: Tensor) -> _Reach:
    """The radii of the width of ``x``, a real component or a complex tensor."""
    return _REACH_64 if x.dtype in (lucid.float64, lucid.complex128) else _REACH_32


def _root_components(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Cartesian components of the principal square root, including the lips of its cut."""
    # On the imaginary axis take the derivative of the selected square-root
    # formula. abs(x) at x=0 would incorrectly give zero in the second VJP.
    positive = x >= 0
    magnitude = lucid.where(positive, x, -x)
    hi = lucid.sqrt(0.5 * lucid.hypot(x, y) + 0.5 * magnitude)
    small = y / lucid.where(hi == 0, 1.0, 2.0 * hi)
    sign = lucid.copysign(lucid.ones_like(y), y)
    return (lucid.where(positive, hi, sign * small), lucid.where(positive, small, sign * hi))


def _ellipse(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Return sinh(u) and cosh(u)*sin(v), where cosh(u+i*v)=x+i*y in quadrant I."""
    pr, pi = _root_components(x + 1.0, y)
    mr, mi = _root_components(x - 1.0, y)
    # sqrt(z+1) = sqrt(2)*cosh(w/2), sqrt(z-1) = sqrt(2)*sinh(w/2).
    # The real part of conj(p)*m and imaginary part of p*m are sums of like signs.
    return pr * mr + pi * mi, pr * mi + pi * mr


def _tail_ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
    """Divide by a large positive number, rounding even a subnormal quotient on Metal."""
    scaled = numerator / (denominator * 2.0**-64)
    return lucid.ldexp(scaled, lucid.full_like(scaled, -64))


def _tail_angle(y: Tensor, x: Tensor) -> Tensor:
    small = (x > 0.0) & y.isfinite() & (y <= x * _reach(x).small)
    # Here atan(y/x) and y/x round alike, including below the smallest normal.
    ratio = _tail_ratio(lucid.where(small, y, 0.0), lucid.where(small, x, 1.0))
    return lucid.where(small, ratio, lucid.atan2(y, x))


def _inverse_cosh_coordinates(x: Tensor, y: Tensor, rotated: bool) -> tuple[Tensor, Tensor]:
    """Read the angle or its complement directly, including when it is smaller than one ulp of pi/2."""
    scale = lucid.maximum(x.abs(), y.abs())
    # Beyond this radius the correction to log(2*z) is O(1/|z|^2).
    far = scale >= _reach(x).far
    xx = lucid.where(far, 1.0, x.abs())
    yy = lucid.where(far, 1.0, y.abs())
    sinh_u, perpendicular = _ellipse(xx, yy)
    safe = lucid.where(far, scale, 1.0)
    ratio = lucid.minimum(x.abs(), y.abs()) / safe
    tail = math.log(2.0) + lucid.log(safe) + 0.5 * lucid.log1p(ratio * ratio)
    u = lucid.where(far, tail, lucid.asinh(sinh_u))
    if rotated:
        angle = lucid.where(far, _tail_angle(x.abs(), y.abs()), lucid.atan2(xx, perpendicular))
    else:
        cosine = lucid.copysign(xx, x)
        angle = lucid.where(far, _tail_angle(y.abs(), x), lucid.atan2(perpendicular, cosine))
    return lucid.where(x.isinf() | y.isinf(), math.inf, u), angle


def asinh_value(z: Tensor) -> Tensor:
    """Rotate the coordinates into the principal acosh half-plane. Recover the signs of both components from the original input, including signed zero on an axis."""
    u, angle = _inverse_cosh_coordinates(z.imag, z.real, True)
    angle = lucid.where(z.imag == 0, 0.0, angle)
    # ``asinh(nan + i*inf)`` is an infinity of either sign in the standard (C99 Annex G.6.2.2);
    # the reference takes the sign of the imaginary part, so a NaN real part cedes the sign to it.
    sign = lucid.where(z.real.isnan(), z.imag, z.real)
    return lucid.complex(lucid.copysign(u, sign), lucid.copysign(angle, z.imag))


def acosh_value(z: Tensor) -> Tensor:
    """Return the nonnegative real part and the principal angle in [-pi, pi]. The sign of the imaginary component selects the lip of the negative real cut."""
    u, angle = _inverse_cosh_coordinates(z.real, z.imag, False)
    angle = lucid.where((z.real == 0) & z.imag.isnan(), math.pi / 2, angle)
    return lucid.complex(u, lucid.copysign(angle, z.imag))


def atanh_value(z: Tensor) -> Tensor:
    """Evaluate the real logarithmic distance ratio and the signed half-angle separately. This preserves the small real component near both zero and infinity."""
    x, y = z.real.abs(), z.imag.abs()
    # Re atanh(z) = log1p(4*x/|1-z|^2)/4. Work with the square root of
    # the ratio until its size is known, so neither the pole nor the tail overflows.
    distance = lucid.hypot(1.0 - x, y)
    numerator = 2.0 * lucid.sqrt(x)
    large = distance < numerator * 2.0**-30
    scale = lucid.maximum(lucid.maximum(x, y), lucid.ones_like(x))
    xs, ys, one = x / scale, y / scale, 1.0 / scale
    dx = (1.0 - x) / scale
    norm_sq = lucid.where(large, 1.0, dx * dx + ys * ys)
    ratio_sq = 4.0 * (xs / scale) / norm_sq
    safe_n = lucid.where(large, numerator, 1.0)
    safe_d = lucid.where(large, distance, 1.0)
    real = lucid.where(
        large, 0.5 * (lucid.log(safe_n) - lucid.log(safe_d)), 0.25 * lucid.log1p(ratio_sq)
    )
    # Beyond this scale Re atanh(z) rounds to Re(1/z). Divide once
    # more using a scaled result so x/|z|^2 can be subnormal.
    far = scale >= _reach(x).far
    norm = lucid.where(far, xs * xs + ys * ys, 1.0)
    tail = _tail_ratio(xs / norm, scale)
    real = lucid.where(far, tail, real)
    angle = 0.5 * lucid.atan2((2.0 * ys) * one, dx * (one + xs) - ys * ys)
    infinite = x.isinf() | y.isinf()
    real = lucid.where(infinite | (x == 0), 0.0, real)
    angle = lucid.where(infinite & ~y.isnan(), math.pi / 2, angle)
    return lucid.complex(lucid.copysign(real, z.real), lucid.copysign(angle, z.imag))


def _reciprocal(x: Tensor, y: Tensor) -> Tensor:
    """Reciprocal without squaring a large or small component."""
    scale = lucid.maximum(x.abs(), y.abs())
    xs, ys = x / scale, y / scale
    norm = xs * xs + ys * ys
    return lucid.complex((xs / norm) / scale, (-ys / norm) / scale)


def _root(x: Tensor, y: Tensor) -> Tensor:
    return lucid.complex(*_root_components(x, y))


def asinh_slope(z: Tensor) -> Tensor:
    """Read the derivative from the two principal square roots of 1+i*z and 1-i*z. Their product fixes the sign on either side of the imaginary cuts."""
    # sqrt(1+i*z)*sqrt(1-i*z) selects the analytic root on both cuts.
    x, y = z.real, z.imag
    product = _root(1.0 - y, x) * _root(1.0 + y, -x)
    return _reciprocal(product.real, product.imag)


def acosh_slope(z: Tensor) -> Tensor:
    """Take the reciprocal of the product of the principal roots of z-1 and z+1. The separate roots retain the derivative's sheet to the left of the real cut."""
    x, y = z.real, z.imag
    product = _root(x - 1.0, y) * _root(x + 1.0, y)
    return _reciprocal(product.real, product.imag)


def atanh_slope(z: Tensor) -> Tensor:
    """Multiply the reciprocals of 1-z and 1+z. Forming their product first can overflow even when its reciprocal fits in the output."""
    x, y = z.real, z.imag
    # 1 / ((1-z)*(1+z)); a reciprocal of each factor keeps a huge z in range.
    return _reciprocal(1.0 - x, -y) * _reciprocal(1.0 + x, y)


# ── Gradients ──────────────────────────────────────────────────────────────
#
# The reference's formulas, in its operation order: they differ from ``g * conj(f'(z))`` by the
# accurate slopes above at a non-finite operand, at the branch points and in the sign of a zero
# lane.  Each is taken wherever it is itself right (LCD-1167).  It is not where it reads the
# wrong lip of a cut (``z * z`` and ``z + 1`` lose the sign of a zero), where it cancels next to
# a branch point and where ``z * z`` overflows; there the accurate slope answers.


def _complex_constant(z: Tensor, value: float) -> Tensor:
    """``value + 0j`` of the shape of ``z``: adding it turns a ``-0`` imaginary lane into ``+0``.

    Built from two real lanes: a one-element complex ``full_like`` on Metal reports its real
    part as its imaginary part to ``.imag``, and so does a ``where`` that takes it.
    """
    lane = z.real
    return lucid.complex(lucid.full_like(lane, value), lucid.zeros_like(lane))


def _asinh_reference(grad: Tensor, z: Tensor) -> Tensor:
    return grad * (z**2 + _complex_constant(z, 1.0)).rsqrt().conj()


def _acosh_reference(grad: Tensor, z: Tensor) -> Tensor:
    return (
        grad
        * (
            (z + _complex_constant(z, 1.0)).rsqrt() * (z + _complex_constant(z, -1.0)).rsqrt()
        ).conj()
    )


def _atanh_reference(grad: Tensor, z: Tensor) -> Tensor:
    # ``g * 1 / conj(1 - z^2)``; the reference's ``1 - w`` is ``1 + (-1 + 0j) * w``.
    return (grad * 1.0) / (_complex_constant(z, 1.0) + z**2 * -1.0).conj()


def _gradient(
    grad: Tensor,
    z: Tensor,
    accurate: Callable[[Tensor], Tensor],
    reference: Callable[[Tensor, Tensor], Tensor],
    branch: Tensor,
) -> Tensor:
    """``reference(grad, z)`` where its slope is the accurate one, else ``grad * conj(accurate(z))``.

    ``branch`` marks the branch points, where the reference's infinity is the answer.
    """
    eps = lucid.finfo(z.real.dtype).eps
    with lucid.no_grad():
        held = z.detach()
        exact = accurate(held)
        written = reference(_complex_constant(held, 1.0), held).conj()
        close = lucid.abs(written - exact) <= 64.0 * eps * lucid.abs(exact)
        use = close | branch | ~(held.real.isfinite() & held.imag.isfinite())
    # Each form runs on its own elements, so the other hands no inf or NaN to a second derivative.
    stand_in = _complex_constant(z, 2.0)
    out = reference(grad, lucid.where(use, z, stand_in))
    return lucid.where(use, out, grad * accurate(lucid.where(use, stand_in, z)).conj())


def asinh_gradient(grad: Tensor, z: Tensor) -> Tensor:
    """The gradient of complex ``asinh`` for an upstream ``grad``; its branch points are ``+-i``."""
    branch = (z.real == 0.0) & (z.imag.abs() == 1.0)
    return _gradient(grad, z, asinh_slope, _asinh_reference, branch)


def acosh_gradient(grad: Tensor, z: Tensor) -> Tensor:
    """The gradient of complex ``acosh`` for an upstream ``grad``; its branch points are ``+-1``."""
    branch = (z.imag == 0.0) & (z.real.abs() == 1.0)
    return _gradient(grad, z, acosh_slope, _acosh_reference, branch)


def atanh_gradient(grad: Tensor, z: Tensor) -> Tensor:
    """The gradient of complex ``atanh`` for an upstream ``grad``; its branch points are ``+-1``."""
    branch = (z.imag == 0.0) & (z.real.abs() == 1.0)
    return _gradient(grad, z, atanh_slope, _atanh_reference, branch)
