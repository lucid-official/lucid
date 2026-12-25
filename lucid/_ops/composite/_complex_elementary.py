"""``exp2``, ``expm1``, ``log10``, ``log1p`` and ``sinc`` of a complex tensor (LCD-1167).

Each value is composed from real and complex ops in the reference's operation order, and each
gradient is its written-out formula.  The textbook compositions they replace agree at an ordinary
operand and not at a zero, an infinite or a NaN lane, in the sign of a zero or in whether a lane
is NaN:

* a real constant scales a complex number lane by lane in the value (``x * ln 2`` through the
  complex product is ``inf + nan j`` at ``x = inf``), and as ``(c + 0j)`` in a gradient, which is
  what ``tensor * number`` is here;
* ``1 + z`` leaves the sign of ``Im z`` alone in the value (``atan2(y, x + 1)``) and adds ``+0``
  to it in a gradient (``z + (1 + 0j)``).

The value and the gradient are kept apart by a :class:`Function`, as in ``_complex_phase``: the
gradient is a graph of ordinary ops and of these classes, so every higher order follows, and a
``lucid.compile`` recording takes the value's composite (``_trace_form``).
"""

import math
from typing import final, override

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._ops.composite._complex_inverse_hyperbolic import _complex_constant
from lucid._ops.composite._sinc import _sin_over, _sin_over_slope
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx

_LN2 = math.log(2.0)
_LN10 = math.log(10.0)


def _scaled(z: Tensor, factor: float) -> Tensor:
    """``factor * z`` lane by lane."""
    return lucid.complex(z.real * factor, z.imag * factor)


def _plus_one(z: Tensor) -> Tensor:
    """``z + (1 + 0j)``."""
    return z + _complex_constant(z, 1.0)


def _exp2_value(x: Tensor) -> Tensor:
    return lucid.exp(_scaled(x, _LN2))


def _expm1_value(x: Tensor) -> Tensor:
    """``expm1(a) cos(b) - 2 sin(b/2)^2`` and ``exp(a) sin(b)`` of ``a + bj``."""
    a, b = x.real, x.imag
    half = lucid.sin(b * 0.5)
    return lucid.complex(
        lucid.expm1(a) * lucid.cos(b) - half * half * 2.0, lucid.exp(a) * lucid.sin(b)
    )


def _log10_value(x: Tensor) -> Tensor:
    y = lucid.log(x)
    return lucid.complex(y.real / _LN10, y.imag / _LN10)


def _log1p_value(x: Tensor) -> Tensor:
    # The engine's kernel for the modulus; the phase keeps the sign of ``Im x``.
    modulus = lucid.real(_wrap(_C_engine.log1p(_unwrap(x))))
    return lucid.complex(modulus, lucid.atan2(x.imag, x.real + 1.0))


def _sinc_value(x: Tensor) -> Tensor:
    return _sin_over(_scaled(x, math.pi))


@final
class _ComplexExp2(Function):
    """``exp2``: gradient ``(g * conj(y)) * ln 2``."""

    _trace_form = staticmethod(_exp2_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return _exp2_value(x)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        return (grad * _complex_exp2(x).conj()) * _LN2


@final
class _ComplexExpm1(Function):
    """``expm1``: gradient ``g * conj(y + 1)``.

    ``y + 1`` is what is left of ``exp(x)`` after the cancellation in ``y``: at ``Re x = -20``
    in float32 it is 0 where the slope is 2e-9, so where the two disagree at a finite ``x``
    ``exp(x)`` answers, as the real ``expm1``'s gradient does.
    """

    _trace_form = staticmethod(_expm1_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return _expm1_value(x)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        written = _plus_one(_complex_expm1(x).conj())
        eps = lucid.finfo(x.real.dtype).eps
        with lucid.no_grad():
            exact = lucid.exp(x.detach()).conj()
            cancelled = lucid.abs(written - exact) > 64.0 * eps * lucid.abs(exact)
            cancelled = cancelled & x.real.isfinite() & x.imag.isfinite()
        stand_in = lucid.where(cancelled, x, lucid.zeros_like(x))
        return grad * lucid.where(cancelled, lucid.exp(stand_in).conj(), written)


@final
class _ComplexLog10(Function):
    """``log10``: gradient ``g / (conj(x) * ln 10)``."""

    _trace_form = staticmethod(_log10_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return _log10_value(x)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        return grad / (x.conj() * _LN10)


@final
class _ComplexLog1p(Function):
    """``log1p``: gradient ``g / conj(x + 1)``."""

    _trace_form = staticmethod(_log1p_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return _log1p_value(x)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        return grad / _plus_one(x).conj()


@final
class _ComplexSinc(Function):
    """``sinc``: gradient ``g * conj((u cos u - sin u) / (u x))`` with ``u = pi x``, ``0`` at ``x = 0``.

    The quotient cancels below ``|u| = 1``, where the series of its derivative takes over, and
    ``u x`` overflows past the far radius, where the same number is divided in two steps.
    """

    _trace_form = staticmethod(_sinc_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return _sinc_value(x)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        u = _scaled(x, math.pi)
        at_zero = x == 0.0
        small = lucid.abs(u) < 1.0
        limit = 2.0**500 if x.dtype == lucid.complex128 else 2.0**60
        size = lucid.maximum(x.real.abs(), x.imag.abs())
        far = (size >= limit) & size.isfinite()
        # Each form runs on its own elements, so none hands an inf or a NaN to
        # the second derivative of an element it does not answer.
        one = _complex_constant(x, 1.0)
        near = ~(small | far)
        xn = lucid.where(near, x, one)
        un = lucid.where(near, u, one)
        uf = lucid.where(far, u, one)
        out = grad * ((un * lucid.cos(un) - lucid.sin(un)) / (un * xn)).conj()
        tail = (lucid.cos(uf) - lucid.sin(uf) / uf) / uf * math.pi
        out = lucid.where(far, grad * tail.conj(), out)
        series = _sin_over_slope(lucid.where(small, u, lucid.zeros_like(u))) * math.pi
        out = lucid.where(small, grad * series.conj(), out)
        return lucid.where(at_zero, lucid.zeros_like(out), out)


def _complex_exp2(x: Tensor) -> Tensor:
    out = _ComplexExp2.apply(x)
    assert isinstance(out, Tensor)
    return out


def _complex_expm1(x: Tensor) -> Tensor:
    out = _ComplexExpm1.apply(x)
    assert isinstance(out, Tensor)
    return out


def _complex_log10(x: Tensor) -> Tensor:
    out = _ComplexLog10.apply(x)
    assert isinstance(out, Tensor)
    return out


def _complex_log1p(x: Tensor) -> Tensor:
    out = _ComplexLog1p.apply(x)
    assert isinstance(out, Tensor)
    return out


def _complex_sinc(x: Tensor) -> Tensor:
    out = _ComplexSinc.apply(x)
    assert isinstance(out, Tensor)
    return out


#: The registry entries whose complex operand is answered here, by op name.
COMPLEX_UNARY = {"exp2": _complex_exp2, "log10": _complex_log10, "log1p": _complex_log1p}
