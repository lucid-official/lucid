"""Refusing the integers small operands would push past exactness (LCD-1244).

A MIL program declares integers as int32, and some chips compute them in
float32: an M4 Max rounds past ``2**24`` in almost every operation, on every
compute unit and with no error, where an M1 Pro is exact.  A package runs on
chips nobody measured, so the promise is the weaker one: exact within
``+-2**24``, and past it the result depends on the chip.

A matmul, linear, convolution or product reaches past that range from small
operands, so it is refused over integers (``conv`` refuses int32 anyway, only
when the package is compiled).  A sum is written by
:func:`lucid.coreml._convert.summed` as a running sum, which is within the
promise whenever its partial sums are.

:func:`checked` is asked about every operation on its way into the program,
so an emitter states nothing about it.  ``reduce_sum`` stays listed, so a
translation that reaches it with integers by another road is stopped.
"""

from collections.abc import Callable

from lucid.coreml import _spec

__all__ = ["checked"]

# MIL operator -> the parameters holding the numbers it computes with.  The
# others (axes, strides, groups) are int32 by MIL's own definition.
_FLOAT_COMPUTED: dict[str, tuple[str, ...]] = {
    "conv": ("x", "weight", "bias"),
    "linear": ("x", "weight", "bias"),
    "matmul": ("x", "y"),
    "reduce_prod": ("x",),
    "reduce_sum": ("x",),
}


def checked(
    lucid_op: str,
    mil_type: str,
    operands: list[tuple[str, list[str]]],
    dtype_of: Callable[[str], int | None],
) -> list[tuple[str, list[str]]]:
    """The operands, unless the operation would round integers in them.

    Parameters
    ----------
    lucid_op : str
        The traced operation being translated, named in the refusal.
    mil_type : str
        The MIL operator about to be appended.
    operands : list of tuple
        ``(parameter, value names)`` pairs, as the engine takes them.
    dtype_of : callable
        MIL element type of a value name, ``None`` when unrecorded.

    Returns
    -------
    list of tuple
        ``operands``, unchanged.

    Raises
    ------
    UnsupportedOp
        ``mil_type`` computes in floating point and a number it reads is an
        integer.
    """
    data = _FLOAT_COMPUTED.get(mil_type, ())
    if not any(
        dtype_of(value) == _spec.INT32
        for param, values in operands
        if param in data
        for value in values
    ):
        return operands

    from lucid.coreml._build import UnsupportedOp

    raise UnsupportedOp(
        lucid_op,
        f"{lucid_op} on integers becomes MIL's {mil_type}, which Core ML computes "
        "in float32 on some chips: results past 2**24 are rounded, with no "
        "error. Cast the operands to float before it, e.g. x.float(), "
        "if float32 precision is enough",
    )
