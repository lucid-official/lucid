"""``var``, ``logsumexp`` and ``logaddexp`` of complex operands (LCD-667).

The engine's kernels for the three are real only: a variance squares a distance from
the mean, and the two logarithms pick a largest term, which complex numbers do not
order.  Each is composed here as the reference composes it, from engine ops, so each
records its own gradient.
"""

from lucid._C import engine as _C_engine
from lucid._ops._real_lanes import _COMPLEX

_Impl = _C_engine.TensorImpl


def _complex_variance(x: _Impl, axes: list[int], keepdim: bool) -> _Impl:
    """``mean(|x - mean(x)|**2)`` over ``axes`` (empty: all of them), a real tensor."""
    away = _C_engine.sub(x, _C_engine.mean(x, axes, True))
    re, im = _C_engine.real(away), _C_engine.imag(away)
    square = _C_engine.add(_C_engine.mul(re, re), _C_engine.mul(im, im))
    return _C_engine.mean(square, axes, keepdim)


def _complex_logsumexp(x: _Impl, axes: list[int], keepdim: bool) -> _Impl:
    """``m + log(sum(exp(x - m)))`` with ``m`` the largest *real part* along ``axes``.

    An infinite ``m`` is taken as 0, so a slice holding ``+inf`` answers ``inf`` with
    the phase of its sum and a slice of ``-inf`` alone answers ``-inf``.  ``m`` is
    detached: the value does not depend on it, so neither does the gradient.
    """
    if not x.numel():
        return _C_engine.log(_C_engine.sum(_C_engine.exp(x), axes, keepdim))
    top = _C_engine.max(_C_engine.real(x), axes, True).data_alias()
    top = _C_engine.where(_C_engine.isinf(top), _C_engine.zeros_like(top), top)
    m = _C_engine.complex(top, _C_engine.zeros_like(top))
    total = _C_engine.sum(_C_engine.exp(_C_engine.sub(x, m)), axes, keepdim)
    return _C_engine.add(_C_engine.log(total), _C_engine.reshape(m, list(total.shape)))


def _complex_logaddexp(a: _Impl, b: _Impl) -> _Impl:
    """``big + log1p(exp(small - big))``, ``big`` the operand of the larger real part.

    ``a`` is ``big`` on a tie, which decides the branch of the imaginary part.  Two
    equal operands of infinite real part answer that operand, not ``inf - inf``.
    """
    second = _C_engine.greater(_C_engine.real(b), _C_engine.real(a))
    big = _C_engine.where(second, b, a)
    small = _C_engine.where(second, a, b)
    out = _C_engine.add(big, _C_engine.log1p(_C_engine.exp(_C_engine.sub(small, big))))
    same = _C_engine.logical_and(_C_engine.isinf(_C_engine.real(big)), _C_engine.equal(a, b))
    return _C_engine.where(same, big, out)


def logaddexp(a: _Impl, b: _Impl) -> _Impl:
    """The engine's ``logaddexp``, and the composed one for a complex pair.

    Named for the op: the arithmetic adapter that wraps it takes its name from here.

    Parameters
    ----------
    a, b : TensorImpl
        Operands of one dtype, broadcast against each other.

    Returns
    -------
    TensorImpl
        ``log(exp(a) + exp(b))``.
    """
    if a.dtype in _COMPLEX:
        return _complex_logaddexp(a, b)
    return _C_engine.logaddexp(a, b)
