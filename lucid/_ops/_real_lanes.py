"""A complex operand computed on its two real lanes, by kernels that are real only (LCD-667).

One owner for "split, run the real kernel, join": :func:`_by_lanes` for a map that
is linear over the reals (``fold``, ``unfold``; :func:`_cpu_by_lanes`), :func:`_gauss_product` for one that
is a product of two operands (``conv``, ``conv_transpose``, ``bilinear``).  Every step is an
engine op, so the gradient is autograd's, in the conjugate-Wirtinger convention.
"""

from collections.abc import Callable

from lucid._C import engine as _C_engine
from lucid._ops._autocast import _autocast_suspended

_Impl = _C_engine.TensorImpl

#: The dtypes with two real lanes.
_COMPLEX = frozenset({_C_engine.C64, _C_engine.C128})


def _by_lanes(fn: Callable[[_Impl], _Impl], x: _Impl) -> _Impl:
    """``fn(x.real) + 1j * fn(x.imag)``: ``fn`` of a complex ``x`` for a real-linear ``fn``."""
    with _autocast_suspended(x.device):
        return _C_engine.complex(fn(_C_engine.real(x)), fn(_C_engine.imag(x)))


def _cpu_by_lanes(fn: Callable[[_Impl], _Impl], x: _Impl) -> _Impl:
    """``fn(x)``, by lanes for a complex ``x`` on the CPU: Metal's kernel takes it whole."""
    if x.dtype in _COMPLEX and x.device == _C_engine.Device.CPU:
        return _by_lanes(fn, x)
    return fn(x)


def _gauss_product(
    fn: Callable[[_Impl, _Impl, _Impl | None], _Impl], x: _Impl, w: _Impl, bias: _Impl | None
) -> _Impl:
    """``fn(x, w, bias)`` of complex operands from three real calls (Gauss's trick).

    ``fn`` is bilinear in ``x`` and ``w`` and adds its third operand.  With
    ``rr = fn(xr, wr, br)``, ``ii = fn(xi, wi, 0)`` and
    ``s = fn(xr + xi, wr + wi, br + bi)`` the answer is
    ``(rr - ii) + 1j * (s - rr - ii)``; the bias comes out as ``br + 1j * bi``.
    Autocast is off for the lanes: it leaves a complex operand alone, and would
    narrow the two halves of one.
    """
    with _autocast_suspended(x.device):
        xr, xi = _C_engine.real(x), _C_engine.imag(x)
        wr, wi = _C_engine.real(w), _C_engine.imag(w)
        br = none = both = None
        if bias is not None:
            br = _C_engine.real(bias)
            none = _C_engine.zeros_like(br)
            both = _C_engine.add(br, _C_engine.imag(bias))
        rr = fn(xr, wr, br)
        ii = fn(xi, wi, none)
        cross = fn(_C_engine.add(xr, xi), _C_engine.add(wr, wi), both)
        return _C_engine.complex(_C_engine.sub(rr, ii), _C_engine.sub(_C_engine.sub(cross, rr), ii))
