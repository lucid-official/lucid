"""Refusing the integers Core ML would compute in floating point (LCD-1244).

A MIL program declares these operations over int32 and Core ML runs them
in float32: a sum that does not fit 24 bits comes back rounded, and one
past int32 saturates, on every compute unit and with no error.  ``conv``
refuses int32 only when the package is compiled, long after the export
reported it written.

A sum has an exact form, so :func:`lucid.coreml._convert.summed` writes that
instead: the running
sum along each reduced axis, which Core ML computes in int32, and then its
last element.  A product has none and is refused.

:func:`checked` is asked about every operation on its way
into the program, so an emitter states nothing about it.  Integer ``add``,
``mul``, ``cumsum``, the extrema, the comparisons and the gathers were
measured exact over int32 and are not listed.  ``reduce_sum`` stays listed,
so a translation that reaches it with integers by another road is stopped.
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
        "in float32: results past 2**24 are rounded and past int32 saturate, "
        "with no error. Cast the operands to float before it, e.g. x.float(), "
        "if float32 precision is enough",
    )
