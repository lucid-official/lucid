"""``erfc``: a tail that never subtracts, and the slope that goes with it.

Eager values and first gradients come from the engine's kernels
(``backend/cpu/Erfc.h``, ``backend/gpu/Erfc.h``).  The forms below are the
same arithmetic in plain ops, for what needs a graph: a compiled trace and a
derivative of the derivative.

Past the middle of the line the answer is ``exp(-z²)`` times a smooth factor.
``z²`` rounded once costs ``z²/2`` units in the last place, over 100 of them at
the far end of float32 (LCD-1209), so both the value and the slope split the
exponent into ``hi²``, exact because ``hi`` has few bits, and the rest.
"""

import math
from typing import final, override

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _wrap
from lucid._ops.composite._opmath import _in_float32, _real
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx

_SLOPE_AT_ZERO = -2.0 / math.sqrt(math.pi)


def _exp_neg_square(s: Tensor, steps: float, at: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """``exp(-s²)`` as the pair ``(exp(-hi²), exp(hi² - s²))``, to a few ulp.

    ``hi`` is ``s`` cut to a multiple of ``1 / steps``, so ``hi²`` is exact while
    ``|s|`` is within the dtype's bound below, which the caller clamps to:
    beyond it the product is 0, and the clamp keeps ``inf - inf`` out.  The
    factors are handed back apart so that a small third one can be multiplied
    in before the first underflows.  ``at`` is ``s`` unclamped on the lanes
    that are infinite, for the second factor alone.
    """
    hi = lucid.floor(s * steps) * (1.0 / steps)
    if at is None:
        return lucid.exp(-hi * hi), lucid.exp((hi - s) * (hi + s))
    rest = lucid.where(lucid.isinf(at), -(at * at), (hi - s) * (hi + s))
    return lucid.exp(-hi * hi), lucid.exp(rest)


# float32: erfc(10.1) is below the smallest subnormal, and ``hi`` has at most
# 10 bits up to 10.5.
_SINGLE_STEPS = 64.0
_SINGLE_BOUND = 10.5
# ``exp(z²) erfc(z) (z + 2)`` as a polynomial in ``u = z / (z + 2)``, highest power first: a
# Chebyshev fit at 40 digits on 0 <= z <= 10.1, 0.4 ulp.  The constant term is the 2 it must
# be, so the quotient is exactly 1 at ``z = 0``.
_SINGLE_SHIFT = 2.0
_SINGLE_FIT = (
    0.038900154662856054,
    -0.1993509746653866,
    0.3102300536986975,
    -0.12933505054814068,
    0.06032217303311199,
    -0.20344130804455243,
    -0.19588276354621778,
    0.4232481070401055,
    0.9729706913587156,
    -2.5135166852314224,
    _SINGLE_SHIFT,
)


def _erfc_single(x: Tensor) -> Tensor:
    """erfc in float32 to a few ulp: a fit of ``exp(z²) erfc(z)``, then ``exp(-z²)``."""
    s = lucid.clamp(lucid.abs(x), max=_SINGLE_BOUND)
    den = s + _SINGLE_SHIFT
    u = s / den
    # Opened with the top two terms so that no full-size constant is filled first.
    poly = u * _SINGLE_FIT[0] + _SINGLE_FIT[1]
    for c in _SINGLE_FIT[2:]:
        poly = poly * u + c
    head, rest = _exp_neg_square(s, _SINGLE_STEPS)
    tail = head * (rest * (poly / den))
    return lucid.where(x >= 0.0, tail, 2.0 - tail)


# Where float64 erfc changes form: below the head ``erf < 1/2`` and ``1 - erf``
# is exact to the last digit or two; from the far end the continued fraction
# converges; between them ``exp(z²) erfc(z)`` is a polynomial in ``z - 1.609375``.
_ERFC_HEAD = 0.46875
_ERFC_FAR = 2.75
_ERFC_MID_CENTRE = 1.609375
_DOUBLE_STEPS = 128.0
# erfc is 0 from 27.3 on.
_DOUBLE_BOUND = 30.0
# Highest power first: a Chebyshev fit at 50 digits on [0.46875, 2.75]; 1.5 ulp in Horner.
_ERFC_MID = (
    -2.9353092199098055e-14,
    1.3289780592530822e-13,
    -3.4470045326802984e-13,
    1.4817164181878603e-12,
    -7.186468933942973e-12,
    3.015119817282227e-11,
    -1.222565652572436e-10,
    4.937483961010261e-10,
    -1.9583495988008655e-09,
    7.601158928648647e-09,
    -2.8877050712890375e-08,
    1.0727847720539292e-07,
    -3.892304191902537e-07,
    1.3773697717111471e-06,
    -4.746701687034772e-06,
    1.590344062040365e-05,
    -5.170145916921874e-05,
    0.00016272423920960012,
    -0.0004945408887143886,
    0.0014467986995738743,
    -0.004059334767629673,
    0.010873387990378968,
    -0.027647695716090194,
    0.06624228627384046,
    -0.1480802230460973,
    0.3045588952386533,
)


def _erfc_double(x: Tensor) -> Tensor:
    """erfc in float64 to a few ulp: ``1 - erf``, a fit, or a continued fraction.

    ``1 - erf(z)`` cancels as erfc gets small (6.6e-13 off at 2.75 while it
    ran up to 3, LCD-1032), so only small ``z`` takes it.  Beyond that the
    answer is ``exp(-z²)`` times a smooth factor, and ``z²`` rounded once
    costs up to 700 ulp in the far tail: the exponent is split into ``hi²``,
    exact because ``hi`` has few bits, and the rest.
    """
    z = lucid.where(x >= 0.0, x, -x)
    head = 1.0 - lucid.erf(z)

    mid = lucid.clamp(z, min=_ERFC_HEAD, max=_ERFC_FAR) - _ERFC_MID_CENTRE
    poly = lucid.full_like(mid, _ERFC_MID[0])
    for c in _ERFC_MID[1:]:
        poly = poly * mid + c

    far = lucid.clamp(z, min=_ERFC_FAR)
    frac = lucid.zeros_like(far)
    for k in range(36, 0, -1):
        frac = (0.5 * k) / (far + frac)
    scaled = lucid.where(z < _ERFC_FAR, poly, 1.0 / (math.sqrt(math.pi) * (far + frac)))

    split_head, split_rest = _exp_neg_square(lucid.clamp(z, max=_DOUBLE_BOUND), _DOUBLE_STEPS)
    tail = split_head * (split_rest * scaled)
    value = lucid.where(z < _ERFC_HEAD, head, tail)
    return lucid.where(x >= 0.0, value, 2.0 - value)


def _erfc_value(x: Tensor) -> Tensor:
    """erfc of a float32 or float64 ``x``, as plain ops."""
    return _erfc_double(x) if x.dtype == lucid.float64 else _erfc_single(x)


def _erfc_slope(x: Tensor) -> Tensor:
    """:math:`-2/\\sqrt\\pi\\, e^{-x^2}`, the derivative, to a few ulp."""
    double = x.dtype == lucid.float64
    bound = _DOUBLE_BOUND if double else _SINGLE_BOUND
    steps = _DOUBLE_STEPS if double else _SINGLE_STEPS
    s = lucid.clamp(x, min=-bound, max=bound)
    # For the next derivative only (``create_graph``; a first backward runs with grad mode off
    # and does not pay): at ±inf the second factor is ``exp(-x²)`` itself, so that derivative is
    # the reference's ``inf * 0``, which the clamp's zero slope would answer 0.
    at = lucid.where(lucid.isinf(x), x, s) if _C_engine.grad_enabled() else None
    head, rest = _exp_neg_square(s, steps, at=at)
    return head * (rest * _SLOPE_AT_ZERO)


def _tracing() -> bool:
    """Whether ``lucid.compile`` is recording, which needs the plain ops."""
    return _C_engine.compile.current_tracer() is not None


@final
class _Erfc(Function):
    """``erfc`` with its own derivative.

    Differentiating the value's branches meets ``0 * inf`` at ±inf, and the
    engine's ``erf`` backward squares ``x`` in one rounding.  Eager runs take
    the engine's kernels; under ``create_graph`` the slope is plain
    differentiable ops, so every order above follows, and ``lucid.compile``
    traces both directions as written here.
    """

    _traced_backward = True

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        if _tracing():
            return _erfc_value(x.detach())
        return _wrap(_C_engine.erfc_value(x.detach()._impl))

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        if _tracing() or _C_engine.grad_enabled():
            return grad * _erfc_slope(x)
        return _wrap(_C_engine.erfc_backward(x._impl, grad.to(x.dtype)._impl))


def _erfc_wide(x: Tensor) -> Tensor:
    out = _Erfc.apply(x)
    assert isinstance(out, Tensor)
    return out


def _erfc(x: Tensor) -> Tensor:
    """erfc of a real ``x``; 16 bits go through float32 and round once."""
    return _in_float32(_erfc_wide, _real(x))
