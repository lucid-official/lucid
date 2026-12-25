"""``expm1``'s value: Kahan's ratio, kept apart from its gradient (LCD-772)."""

import math

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _REAL_FLOATS, _binary_operands, _float_operand, _unwrap, _wrap
from lucid._ops.composite._complex_elementary import _complex_expm1
from lucid._ops.composite._complex_phase import _sgn_complex
from lucid._tensor.tensor import Tensor
from lucid._types import TensorOrScalar


def _expm1(input: Tensor) -> Tensor:
    """:math:`e^x - 1` to full relative precision at every magnitude.

    The value is Kahan's form; the gradient is ``exp(x)``'s.
    """
    if not input.is_floating_point():
        if input.is_complex():
            return _complex_expm1(input)
        input = _wrap(_float_operand(_unwrap(input)))
    # Kahan's form: with u = exp(x), (u - 1) * x / log(u) cancels the rounding
    # of u against the same rounding in log(u), so it keeps full relative
    # precision near 0.  The ratio x / log(u) is grouped first: it is ~1 at
    # every magnitude, whereas (u - 1) * x leaves the dtype's range while the
    # answer is still finite (float16 at x = 10, float32 at 85, float64 at 705
    # all came back inf).  The guards take u == 1 (x underflowed), u == 0 and
    # u == inf, where the ratio is 0/0 or inf/inf.
    with lucid.no_grad():
        u = lucid.exp(input)
        accurate = lucid.where(u == 1.0, input, (u - 1.0) * (input / lucid.log(u)))
        # Kahan's second guard: once u - 1 rounds to -1, -1 is the answer.  The
        # ratio would take log(u) of a subnormal u, whose rounding is no longer
        # relative — expm1(-100) in float32 came out -1.000169.
        accurate = lucid.where(u - 1.0 == -1.0, u - 1.0, accurate)
        accurate = lucid.where((u == 0.0) | ~lucid.isfinite(u), u - 1.0, accurate)
    # The value is the accurate one; the gradient is exp(x)'s, carried by the
    # naive form under it, so the guards' 0/0 branches never reach backward.
    naive = lucid.exp(input) - 1.0
    with lucid.no_grad():
        correction = lucid.where(
            lucid.isfinite(naive), accurate - naive, lucid.zeros_like(accurate)
        )
    # Where exp(x) rounds to 1, x + 0.5 * c * (c - c.detach()) with clamped c
    # equals x bit-for-bit (preserving expm1(-0) = -0 and keeping ±inf finite
    # in MulBackward) while carrying both the unit slope and unit curvature of
    # exp(x) at the origin for higher-order autograd.
    c = lucid.where(u == 1.0, input, lucid.zeros_like(input))
    small_branch = input + 0.5 * c * (c - c.detach())
    return lucid.where(u == 1.0, small_branch, naive + correction)


def _erfc_single(input: Tensor) -> Tensor:
    """erfc by the Numerical Recipes Chebyshev fit, good to 1.2e-7."""
    z = lucid.where(input >= 0.0, input, -input)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = lucid.full_like(t, 0.17087277)
    for c in (
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
        -1.26551223,
    ):
        poly = c + t * poly
    tail = t * lucid.exp(poly - z * z)
    return lucid.where(input >= 0.0, tail, 2.0 - tail)


# Where float64 erfc changes form: below the head ``erf < 1/2`` and ``1 - erf``
# is exact to the last digit or two; from the far end the continued fraction
# converges; between them ``exp(z²) erfc(z)`` is a polynomial in ``z - 1.609375``.
_ERFC_HEAD = 0.46875
_ERFC_FAR = 2.75
_ERFC_MID_CENTRE = 1.609375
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

    # erfc is 0 from 27.3 on; the clamp keeps ``inf - inf`` out of the split.
    s = lucid.clamp(z, max=30.0)
    hi = lucid.floor(s * 128.0) / 128.0
    tail = lucid.exp(-hi * hi) * (lucid.exp((hi - s) * (hi + s)) * scaled)
    value = lucid.where(z < _ERFC_HEAD, head, tail)
    return lucid.where(x >= 0.0, value, 2.0 - value)


def _sgn(input: Tensor) -> Tensor:
    """Element-wise sign (z / |z| for complex, sign(x) for real/int)."""
    if not input.is_complex():
        return lucid.sign(input)
    return _sgn_complex(input)


def _logaddexp2(input: TensorOrScalar, other: TensorOrScalar) -> Tensor:
    """Base-2 logarithm of the sum of exponentiations of the inputs."""
    a_impl, b_impl = _binary_operands(input, other)
    if a_impl.dtype not in _REAL_FLOATS:
        raise _C_engine.NotImplementedError(
            f"logaddexp2: not implemented for {_wrap(a_impl).dtype}; cast to a floating dtype first"
        )
    a, b = _wrap(a_impl), _wrap(b_impl)
    # hi + log2(1 + 2^(lo - hi)): the gap goes to ``exp2`` as it is, not scaled by
    # ln 2 first, which rounds before the exponential (16 ulp at a gap of -28).
    larger = b > a
    hi, lo = lucid.where(larger, b, a), lucid.where(larger, a, b)
    # Two equal infinities have no gap: the smaller adds nothing.
    alike = lucid.isinf(hi) & (lo == hi)
    gap = lucid.where(alike, lucid.full_like(hi, -math.inf), lo - hi)
    return hi + lucid.log1p(lucid.exp2(gap)) * (1.0 / math.log(2.0))
