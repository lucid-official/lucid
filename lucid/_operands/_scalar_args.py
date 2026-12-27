"""Integer and real scalar arguments read as the Python number they hold.

An integer argument -- a dim, a count, a length, a bin or window size, an offset -- may arrive as
a Python ``int``, a NumPy integer, or a 0-d integer tensor of any width (``int8`` included); a real
one -- a threshold, a margin, an order, a spacing -- as a Python number, a NumPy scalar, or a 0-d
tensor of any real dtype.  An op that compares, adds or iterates the raw value does it in the
tensor's own width (``200 - int8(1)`` wraps; ``len()`` of a 0-d tensor fails), where the reference
reads the number the tensor holds.  Every such op reads its argument through this module first, so
the rule -- which values are numbers, which are refused and with what error -- has one owner,
beside :mod:`lucid._operands._scalar_cast` (the same job for a scale factor).

Pure Python + the engine: no external imports (H4).
"""

import operator
from typing import SupportsIndex

from lucid._operands import _promotion
from lucid._operands._scalar_cast import refuse_tracked_number
from lucid._C import engine as _C_engine

_D = _C_engine.Dtype

#: The range of a C ``long long``: what the reference's argument parser reads an integer into.
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _in_int64(op: str, name: str, number: int, in_list: bool) -> int:
    """``number``, or the reference's refusal when it does not fit a 64-bit integer.

    The reference parser raises ``ValueError`` for a scalar argument and ``TypeError``
    ("failed to unpack ...") for an element of an integer list, a size or a stride.
    """
    if _INT64_MIN <= number <= _INT64_MAX:
        return number
    if in_list:
        raise TypeError(
            f"{op}(): argument '{name}' failed to unpack an element of the list, got {number}, "
            'with error "Overflow when unpacking long long"'
        )
    raise ValueError(
        f"{op}(): argument '{name}' must fit a 64-bit integer, got {number}: "
        "Overflow when unpacking long long"
    )


def _as_int(
    op: str, name: str, value: object, *, sized: bool = False, in_list: bool = False
) -> int:
    r"""Coerce an integer argument ``value`` to a plain Python ``int``.

    Single owner for every op that accepts a count, bound, length, offset or
    dimension.  Extracting to a Python ``int`` before bounds checks and
    arithmetic prevents narrow-width tensor arithmetic from wrapping them
    against 64-bit limits.

    The reference reads an integer in one of two ways, and ``sized`` picks the
    one the parameter is declared with:

    * the default is its plain integer parser: a Python ``int``, a NumPy
      integer scalar, or a **0-d** integer tensor of any width (``int8``
      through ``int64``).  A one-element tensor with dimensions, a NumPy array
      and an object that merely has ``__index__`` are refused (``dim`` of a
      softmax, ``steps`` of ``linspace``, a window length, an offset, ...).
    * ``sized=True`` is its size / index / list parser, the slot of an
      ``select`` index, a ``topk`` ``k``, a stride or a ``dim`` list: it also
      reads a one-element integer tensor of any shape and anything with
      ``__index__``.

    ``in_list`` marks an element of an integer list (a shape, a stride): an
    integer beyond 64 bits is then a ``TypeError``, as it is for the reference.

    Raises
    ------
    TypeError
        For Python ``bool``, floats, complex values, floating/complex and (unless
        ``sized``) ``bool`` tensors, multi-element tensors, and (unless ``sized``)
        one-element tensors with dimensions, arrays and non-integer objects.
    ValueError
        For an integer outside the 64-bit range, as the reference's argument
        parser refuses it (``TypeError`` for a list element, see ``in_list``).
    lucid._C.engine.InvalidArgument
        For a single-element ``bool`` tensor given to a ``sized`` parameter (a
        ``RuntimeError``, as the reference's size / index parser raises; its
        plain parser answers ``TypeError``, like any non-integer tensor).
    """
    if type(value) is int:
        return _in_int64(op, name, value, in_list)
    if isinstance(value, bool):
        raise TypeError(f"{op}(): argument '{name}' must be int, not bool")
    impl = _promotion.try_unwrap(value)
    if impl is not None:
        if impl.numel() != 1 or (impl.shape and not sized):
            raise TypeError(f"{op}(): argument '{name}' must be int, not Tensor")
        if sized and impl.dtype == _D.Bool:
            raise _C_engine.InvalidArgument(
                f"{op}(): argument '{name}' must be an integer tensor, not lucid.bool"
            )
        if impl.dtype == _D.Bool or not _promotion.is_integer(impl.dtype):
            raise TypeError(f"{op}(): argument '{name}' must be int, not Tensor")
        return _in_int64(op, name, int(impl.item()), in_list)
    number = _promotion.as_number(value)
    if type(number) is int:
        return _in_int64(op, name, number, in_list)
    if not (sized and isinstance(value, SupportsIndex)) or isinstance(number, bool):
        raise TypeError(f"{op}(): argument '{name}' must be int, not {type(value).__name__}")
    return _in_int64(op, name, operator.index(value), in_list)


def _as_ints(op: str, **named: object) -> list[int]:
    """Each of the plain integer arguments ``named`` of ``op`` read through :func:`_as_int`."""
    return [_as_int(op, name, value) for name, value in named.items()]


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
        For complex numbers, complex or multi-element tensors, tensors that
        require grad, or objects
        that are not numbers (``None``, strings, sequences).
    """
    if type(value) is float:
        return value
    impl = _promotion.try_unwrap(value)
    if impl is not None:
        refuse_tracked_number(value, op, name)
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
