"""Integer and real scalar arguments read as the Python number they hold.

An integer argument -- a dim, a count, a length, a bin or window size, an offset -- may arrive as
a Python ``int``, a NumPy integer, or a 0-d integer tensor of any width (``int8`` included); a real
one -- a threshold, a margin, an order, a spacing -- as a Python number, a NumPy scalar, or a 0-d
tensor of any real dtype.  An op that compares, adds or iterates the raw value does it in the
tensor's own width (``200 - int8(1)`` wraps; ``len()`` of a 0-d tensor fails), where the reference
reads the number the tensor holds.  Every such op reads its argument through this module first, so
the rule -- which values are numbers, which are refused and with what error -- has one owner,
beside :mod:`lucid._scalar_cast` (the same job for a scale factor).

Pure Python + the engine: no external imports (H4).
"""

import operator
from typing import SupportsIndex

from lucid import _promotion
from lucid._C import engine as _C_engine

_D = _C_engine.Dtype

#: The range of a C ``long long``: what the reference's argument parser reads an integer into.
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _in_int64(op: str, name: str, number: int) -> int:
    """``number``, or ``ValueError`` when it does not fit a 64-bit integer (the reference's class)."""
    if not _INT64_MIN <= number <= _INT64_MAX:
        raise ValueError(
            f"{op}(): argument '{name}' must fit a 64-bit integer, got {number}: "
            "Overflow when unpacking long long"
        )
    return number


def _as_int(op: str, name: str, value: object) -> int:
    r"""Coerce an integer argument ``value`` to a plain Python ``int``.

    Single owner for every op that accepts a count, bound, length, offset or
    dimension (which may arrive as a Python ``int``, a NumPy integer scalar, or
    a single-element integer tensor of any width, ``int8`` through ``int64``).
    Extracting to a Python ``int`` before bounds checks and arithmetic prevents
    narrow-width tensor arithmetic from wrapping them against 64-bit limits.

    Raises
    ------
    TypeError
        For Python ``bool``, floats, complex values, floating/complex tensors,
        multi-element tensors, or non-indexable objects.
    ValueError
        For an integer outside the 64-bit range, as the reference's argument
        parser refuses it.
    lucid._C.engine.InvalidArgument
        For a single-element ``bool`` tensor (a ``RuntimeError``, matching the
        reference's integral-tensor check).
    """
    if type(value) is int:
        return _in_int64(op, name, value)
    if isinstance(value, bool):
        raise TypeError(f"{op}(): argument '{name}' must be int, not bool")
    impl = _promotion.try_unwrap(value)
    if impl is not None:
        if impl.numel() != 1:
            raise TypeError(f"{op}(): argument '{name}' must be int, not Tensor")
        if impl.dtype == _D.Bool:
            raise _C_engine.InvalidArgument(
                f"{op}(): argument '{name}' must be an integer tensor, not lucid.bool"
            )
        if not _promotion.is_integer(impl.dtype):
            raise TypeError(f"{op}(): argument '{name}' must be int, not Tensor")
        return _in_int64(op, name, int(impl.item()))
    if not isinstance(value, SupportsIndex):
        raise TypeError(f"{op}(): argument '{name}' must be int, not {type(value).__name__}")
    return _in_int64(op, name, operator.index(value))


def _as_float(op: str, name: str, value: object) -> float:
    r"""Coerce a real-valued scalar argument ``value`` to a plain Python ``float``.

    The float counterpart of :func:`_as_int`, for a threshold, margin, exponent
    or spacing that arrives as a Python number, a NumPy scalar, or a
    single-element tensor of any real dtype.  The reference reads a bool as
    0 / 1 and an integer as itself, so both pass; extracting the number first
    keeps the checks and arithmetic that follow out of the tensor's own dtype
    (an ``int8`` tensor in ``x - delta`` wraps; a ``float16`` one rounds).

    Raises
    ------
    TypeError
        For complex numbers, complex or multi-element tensors, or objects
        that are not numbers (``None``, strings, sequences).
    """
    if type(value) is float:
        return value
    impl = _promotion.try_unwrap(value)
    if impl is not None:
        if impl.numel() != 1 or _promotion.is_complex(impl.dtype):
            raise TypeError(f"{op}(): argument '{name}' must be float, not Tensor")
        return float(impl.item())
    number = _promotion.as_number(value)
    if isinstance(number, complex) or not isinstance(number, (bool, int, float)):
        raise TypeError(f"{op}(): argument '{name}' must be float, not {type(value).__name__}")
    return float(number)


def _read_tensor_scalar[T](op: str, name: str, value: T) -> T | float:
    r"""``value`` with a single-element tensor read out to a ``float``, anything else as is.

    For a check that must tell a Python ``bool`` from a number (it refuses the
    first, as the reference's loss and sampling arguments do) and so cannot
    take :func:`_as_float`'s bool-as-0/1 reading, yet must not compare or
    subtract a tensor in its own dtype.  A number, a NumPy scalar, ``None`` or
    a sequence comes back unchanged for the caller's own refusal.
    """
    value = _promotion.as_number(value)
    if _promotion.try_unwrap(value) is None:
        return value
    return _as_float(op, name, value)
