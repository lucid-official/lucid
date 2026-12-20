"""A complex tensor to one of the table's exponents, with the reference's gradient (LCD-1163).

``x ** e`` for the eight exponents of :data:`lucid._dispatch._COMPLEX_POWERS` (0, 1, 2, 3, -1,
-2, 0.5, -0.5) is composed from the engine's own ops (``mul``, ``reciprocal``, ``sqrt``,
``rsqrt``), so autograd through it is those ops': ``x * x`` sends ``g * conj(x)`` to each
operand and ``sqrt`` sends ``g / (2 * conj(y))``.  The numbers are the reference's at an
ordinary operand and not at a zero, an infinite or a NaN one, because the reference
differentiates the power, not the ops its kernel happens to use: ``g * conj(e * x ** (e - 1))``
with ``x ** (e - 1)`` taken by the same table (``x ** 0.5`` has the slope ``0.5 * rsqrt(x)``,
``x ** -1`` has ``-1 / (x * x)``), and ``0`` for ``e = 0`` whatever ``x`` and ``g`` are.
``g * conj(2 * x)`` at ``x = inf + 0j`` is ``inf`` times NaN where two copies of
``g * conj(x)`` are infinite.

So the value is the table's composite and the gradient is written out, as ``_Lerp`` keeps its
value and gradient apart: the slope is a graph of ordinary ops (the power it takes goes
through the same table, itself a node of this class), so every higher order follows.  A
``lucid.compile`` recording takes the composite (:attr:`_ComplexScalarPower._trace_form`).
"""

from typing import final, override

import lucid
from lucid._dispatch import _COMPLEX_POWERS, _unwrap, _wrap
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx


def _power_value(x: Tensor, exponent: float) -> Tensor:
    """``x ** exponent`` by the table's row for it: the engine's ops, which record a gradient."""
    return _wrap(_COMPLEX_POWERS[exponent](_unwrap(x)))


@final
class _ComplexScalarPower(Function):
    """``x ** exponent`` of a complex tensor, ``exponent`` a row of the table."""

    _trace_form = staticmethod(_power_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor, exponent: float) -> Tensor:
        ctx.exponent = exponent
        ctx.save_for_backward(x)
        return _power_value(x, exponent)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        exponent = ctx.exponent
        assert isinstance(exponent, float)
        if exponent == 0.0:
            return lucid.zeros_like(x)
        return grad * ((x ** (exponent - 1.0)) * exponent).conj()


def _complex_power(x: Tensor, exponent: complex) -> Tensor:
    """``x ** exponent`` for a complex ``x`` and an ``exponent`` in the table."""
    out = _ComplexScalarPower.apply(x, float(exponent.real))
    assert isinstance(out, Tensor)
    return out
