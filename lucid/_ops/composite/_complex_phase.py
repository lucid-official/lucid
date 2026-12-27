"""``sgn`` and ``angle`` of a complex tensor with the reference's value and gradient (LCD-1163).

Both take a complex number apart into its phase.  The values and the gradients agree with
the textbook at an ordinary point and differ from the reference at a zero, an infinite or a
NaN lane, in the sign of a zero or in whether a lane is NaN, so each is written out the way
the reference writes it.

``sgn``
    ``z / |z|`` for ``z != 0`` and ``0`` at zero, the quotient being the complex division
    by ``|z| + 0j``, not a lane-wise one: ``-2 - 0j`` is ``-1 + 0j`` and ``1 - 0j`` is
    ``1 - 0j`` (the division's scaling takes each zero's sign from the lane it meets).  The
    gradient is ``(g - sgn^2 * conj(g)) / (2 |z|)`` with the zero of ``z`` masked to ``0``.
    The reference subtracts a complex tensor as ``a + (-1 + 0j) * b`` (its ``sub`` multiplies
    ``b`` by ``alpha``), so a zero lane of the difference is ``+0`` where ``-0 - 0`` would
    give ``-0``; the same product is written out here.

``angle``
    ``atan2(Im z, Re z)``.  The gradient is ``g * z / |z|^2 * 1j`` (the complex quotient by
    ``|z|^2 + 0j``, as ``sgn``'s is), ``0`` at ``z = 0``: an infinite ``z`` gives ``inf / inf``
    in it and NaN lanes, where the chain rule through ``atan2`` and the two lane views gives
    a number.  A real input has no phase to differentiate and is left to the caller.

Both ``Function`` classes keep the value and the gradient apart, as ``_Lerp`` does: the
value is the plain composite (which a ``lucid.compile`` recording takes in place of the node,
:attr:`_trace_form`), the gradient is the reference's formula over ordinary ops, so every
higher order follows.
"""

from typing import final, override

import lucid
from lucid._C import engine as _C_engine
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx


def _sgn_value(z: Tensor) -> Tensor:
    """``z / |z|`` of a complex tensor, ``0`` where ``z`` is."""
    magnitude = lucid.abs(z)
    at_zero = magnitude == 0.0
    safe = lucid.where(at_zero, lucid.ones_like(magnitude), magnitude)
    return lucid.where(at_zero, lucid.zeros_like(z), z / safe)


def _angle_value(z: Tensor) -> Tensor:
    """``atan2(Im z, Re z)`` of a complex tensor."""
    # Metal's ``atan2`` reads a subnormal part as zero; the angle of its complex
    # logarithm is read off the scaled parts.  A trace keeps ``atan2``.
    if z.device.type == "metal" and _C_engine.compile.current_tracer() is None:
        return lucid.imag(lucid.log(z.detach()))
    return lucid.atan2(lucid.imag(z), lucid.real(z))


@final
class _Sgn(Function):
    """``sgn`` of a complex tensor with the reference's value and gradient."""

    _trace_form = staticmethod(_sgn_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, z: Tensor) -> Tensor:
        ctx.save_for_backward(z)
        return _sgn_value(z)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (z,) = ctx.saved_tensors
        sgn = _sgn_value(z)
        magnitude = lucid.abs(z)
        # ``g - sgn^2 * conj(g)`` as the reference's ``sub`` forms it: ``g + (-1 + 0j) * b``.
        numerator = grad + (sgn * sgn * grad.conj()) * -1.0
        quotient = numerator / (magnitude * 2.0)
        return lucid.where(magnitude == 0.0, lucid.zeros_like(quotient), quotient)


@final
class _Angle(Function):
    """``angle`` of a complex tensor with the reference's gradient."""

    _trace_form = staticmethod(_angle_value)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, z: Tensor) -> Tensor:
        ctx.save_for_backward(z)
        return _angle_value(z)

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (z,) = ctx.saved_tensors
        magnitude = lucid.abs(z)
        squared = lucid.complex(magnitude * magnitude, lucid.zeros_like(magnitude))
        lifted = lucid.complex(grad, lucid.zeros_like(grad))
        slope = lifted * z / squared * 1j
        return lucid.where(z == 0.0, lucid.zeros_like(slope), slope)


def _sgn_complex(z: Tensor) -> Tensor:
    out = _Sgn.apply(z)
    assert isinstance(out, Tensor)
    return out


def _angle_complex(z: Tensor) -> Tensor:
    out = _Angle.apply(z)
    assert isinstance(out, Tensor)
    return out
