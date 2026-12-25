"""``logaddexp`` of complex operands (LCD-667).

The engine's kernel is real only: it picks a largest term, which complex numbers do
not order.  The reference picks by the real part, and this is composed the same way
from engine ops, so it records its own gradient.
"""

from lucid._C import engine as _C_engine
from lucid._ops._real_lanes import _COMPLEX

_Impl = _C_engine.TensorImpl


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
