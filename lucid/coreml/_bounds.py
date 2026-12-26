"""Masks and extrema that have to stay exact in a package.

A hidden attention key is ``-inf`` in the score mask and a query with no
visible key is found by ``amax(mask) == -inf``; the causal triangle behind
that mask is bool.  :func:`triangle` and :func:`extremum` keep the two exact.
"""

from typing import TYPE_CHECKING

from lucid.coreml._convert import emit_cast, scalar_like

if TYPE_CHECKING:
    from lucid.coreml._build import Builder
    from lucid.coreml._emit import EmitResult, TracedOp

__all__ = ["extremum", "triangle"]

# MIL's element types for a comparison's result and for a count.
_MIL_BOOL = 1
_MIL_INT32 = 23


def extremum(
    b: Builder, op: TracedOp, operand: str, reduction: EmitResult, bound: float
) -> EmitResult:
    """``max`` / ``min`` over axes, exact where a whole slice is ``bound``.

    ``reduction`` is the plain MIL ``reduce_max`` / ``reduce_min``.  In float16
    Core ML answers ``-65504`` from the first for a slice that is all ``-inf``
    (``65504`` from the second for ``+inf``), so such slices are counted out.
    A ``nan`` is skipped by both, where eager propagates it; the export does not
    pay for a second reduction to find one.

    Parameters
    ----------
    b : Builder
        Builder that receives the helper operations.
    op : TracedOp
        The traced reduction, whose ``dims`` and result shape are followed.
    operand : str
        Name of the value being reduced.
    reduction : EmitResult
        The plain MIL reduction of ``operand`` over those axes.
    bound : float
        ``-inf`` for ``max``, ``+inf`` for ``min``.

    Returns
    -------
    EmitResult
        ``reduction`` itself for an integer result, the comparison that turns
        a counted bool reduction back into bool, else the ``select`` that
        restores ``bound``.
    """
    name, bindings = reduction
    wide, shape = b.shape_of(operand), b.result_dims(op).declared()
    if b.dtype_of(operand) == _MIL_BOOL:  # MIL reduces numbers only
        truth = b.emit(*emit_cast(b, operand, "int32"), wide, dtype=_MIL_INT32)
        best = b.emit(name, [("x", truth), *bindings[1:]], shape, dtype=_MIL_INT32)
        return "not_equal", [("x", best), ("y", b.const_int(0))]
    if not b.result_is_float(op):
        return reduction
    reduced = b.emit(name, bindings, shape)
    edge = scalar_like(b, operand, bound)  # an explicit half keeps its type in a wide body
    hit = b.emit("equal", [("x", operand), ("y", edge)], wide, dtype=_MIL_BOOL)
    counted = b.emit(*emit_cast(b, hit, "int32"), wide, dtype=_MIL_INT32)
    every = b.emit("reduce_min", [("x", counted), *bindings[1:]], shape, dtype=_MIL_INT32)
    whole = b.emit("not_equal", [("x", every), ("y", b.const_int(0))], shape, dtype=_MIL_BOOL)
    return "select", [("cond", whole), ("a", edge), ("b", reduced)]


def triangle(b: Builder, op: TracedOp, operand: str, offset: int, lower: bool) -> EmitResult:
    """Keep one triangle of the trailing two axes, zero the other.

    MIL has ``band_part``, but its bounds are "negative means unbounded", so it
    cannot say *strictly* upper — and ``triu(x, 1)`` is how a causal mask is
    built, which makes the unexpressible case the common one.  The mask depends
    only on the shape and the offset, both known while tracing, so it goes out
    as a constant: a float operand is multiplied by it, a bool or an integer
    one (a causal attention mask starts bool) selects with it.

    Parameters
    ----------
    b : Builder
        Builder that receives the mask constant.
    op : TracedOp
        The traced ``tril`` / ``triu``.
    operand : str
        Name of the matrix being masked.
    offset : int
        Diagonal offset ``k``.
    lower : bool
        Keep the lower triangle (``tril``), else the upper (``triu``).

    Returns
    -------
    EmitResult
        The MIL operation producing the masked matrix.

    Raises
    ------
    UnsupportedOp
        If the operand has fewer than two axes.
    """
    from lucid.coreml._build import UnsupportedOp

    shape = b.shape_of(operand)
    if len(shape) < 2:
        raise UnsupportedOp(f"{op.name}: needs at least two axes, got {len(shape)}")
    rows, cols = shape[-2:]
    if b.result_is_float(op):
        import lucid

        ones = lucid.ones(rows, cols)
        mask = lucid.tril(ones, offset) if lower else lucid.triu(ones, offset)
        return "mul", [("x", operand), ("y", b.const_from_tensor(mask))]
    keep = [
        int(j - i <= offset if lower else j - i >= offset) for i in range(rows) for j in range(cols)
    ]
    bits = b.const_ints_shaped(keep, [rows, cols])
    cond = b.emit(*emit_cast(b, bits, "bool"), [rows, cols], dtype=_MIL_BOOL)
    boolean = b.result_mil_dtype(op) == _MIL_BOOL
    zero = b.const_bool(False) if boolean else b.const_int(0)
    return "select", [("cond", cond), ("a", operand), ("b", zero)]
