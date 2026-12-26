"""Holding ``int8`` and ``int16`` values to their width (LCD-1248).

A MIL program holds every integer as int32, so nothing brings an ``int8``
result back into ``[-128, 127]`` by itself: ``127 + 1`` came out ``128``
where eager wraps to ``-128``, with no error.  :func:`holding_width` is asked
about every operation on its way into the program, so an emitter states
nothing about it.

The table lists the operations whose result cannot leave the width, because
they move, pick or bound values their operands already hold.  Everything else
is wrapped: an operation missing from the table costs speed, not correctness.

Core ML may compute int32 in float32, so no value built here from narrow
operands passes ``2**24``: an int16 product reaches ``2**30`` and is formed
from the bytes of one operand instead.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from lucid._dispatch import _wrap
from lucid.coreml import _flex, _spec

if TYPE_CHECKING:
    from lucid._C import engine as _C_engine
    from lucid.coreml._build import Builder, _BuildCtx
    from lucid.coreml._emit import EmitResult, TracedOp

__all__ = ["alias", "holding_width", "invert", "kept", "narrow_power", "narrow_products"]

#: Lucid dtype name, as the trace spells it, to the width MIL does not keep.
_WIDTHS = {"I8": 8, "I16": 16}

_KEEPS_WIDTH = frozenset(
    {
        # Values are moved.
        "broadcast_to",
        "concatenate",
        "contiguous",
        "detach",
        "diagonal",
        "embedding",
        "flip",
        "gather",
        "identity",
        "meshgrid",
        "permute",
        "repeat",
        "reshape",
        "roll",
        "scatter_set",
        "split",
        "split_at",
        "squeeze",
        "stack",
        "tile",
        "tril",
        "triu",
        "unbind",
        "unfold_dim",
        "unsqueeze",
        # One of the operands is picked, or the result lies between bounds
        # eager already holds to the width.
        "ceil",
        "clip",
        "floor",
        "fmod",
        "full",
        # ``-1 - x`` of a value inside the width stays inside it.
        "invert",
        "masked_fill",
        "max",
        "maximum",
        "min",
        "minimum",
        "ones",
        "pad",
        "relu",
        "relu6",
        "remainder",
        "round",
        "sign",
        "sort",
        "topk",
        "trunc",
        "where",
        "zeros",
    }
)


def _bits(dtype: object) -> int | None:
    return _WIDTHS.get(str(dtype).split(".")[-1])


def _int32(b: Builder, mil_type: str, x: str, y: str, shape: list[int]) -> str:
    return b.emit(mil_type, [("x", x), ("y", y)], shape, dtype=_spec.INT32)


def _wrapped(b: Builder, value: str, bits: int) -> str:
    """``value`` reduced to ``bits`` two's-complement bits, as eager wraps it.

    The first ``mod`` leaves ``(-2**bits, 2**bits)`` whatever its sign rule,
    so the shift and the second ``mod`` cannot overflow.
    """
    shape = b.shape_of(value).declared()
    size, half = 1 << bits, 1 << (bits - 1)
    r = _int32(b, "mod", value, b.const_int(size), shape)
    r = _int32(b, "add", r, b.const_int(size + half), shape)
    r = _int32(b, "mod", r, b.const_int(size), shape)
    return _int32(b, "sub", r, b.const_int(half), shape)


def _product(b: Builder, x: str, y: str, bits: int, dims: list[int]) -> str:
    """``x * y`` of two values inside the width, wrapped to it.

    An int8 product stays below ``2**24`` and is taken directly.  An int16
    one does not, so ``y`` is split into its bytes: ``x * low`` is below
    ``2**23``, and only the low byte of ``x * high`` survives the shift by
    eight bits.
    """
    if bits == 8:
        return _wrapped(b, _int32(b, "mul", x, y, dims), bits)
    y_shape, byte = b.shape_of(y).declared(), b.const_int(256)
    high = _int32(b, "floor_div", y, byte, y_shape)
    low = _int32(b, "sub", y, _int32(b, "mul", high, byte, y_shape), y_shape)
    upper = _int32(b, "mod", _int32(b, "mul", x, high, dims), byte, dims)
    upper = _int32(b, "mul", upper, byte, dims)
    total = _int32(b, "add", _int32(b, "mul", x, low, dims), upper, dims)
    return _wrapped(b, total, bits)


def _emit_product(ctx: _BuildCtx, op: _C_engine.compile.OpNode) -> None:
    """Write an int16 ``mul``, ``square`` or ``outer`` without the wide product."""
    b, out = ctx.builder, op.outputs[0]
    names = [ctx.names[i] for i in op.inputs]
    x, y = b.agree_on_dtype([names[0], names[-1]], _spec.INT32)
    recorded = [int(d) for d in out.shape][1 if out.id in b.thinned else 0 :]
    dims = _flex.flex(recorded, ctx.varying.get(out.id))
    if op.name == "outer":
        rows = b.shape_operand([dims[0], 1], operand=x)
        columns = b.shape_operand([1, dims[1]], operand=y)
        x = b.emit("reshape", [("x", x), ("shape", rows)], [dims[0], 1], dtype=_spec.INT32)
        y = b.emit("reshape", [("x", y), ("shape", columns)], [1, dims[1]], dtype=_spec.INT32)
    ctx.names[out.id] = held = _product(b, x, y, 16, dims)
    if out.id in b.thinned:
        b.unit_axis_dropped.add(held)


def _saturated(b: Builder, value: str, bits: int) -> str:
    """``value`` held to the width's range, as eager converts a float."""
    shape = b.shape_of(value).declared()
    half = 1 << (bits - 1)
    low = _int32(b, "maximum", value, b.const_int(-half), shape)
    return _int32(b, "minimum", low, b.const_int(half - 1), shape)


def kept(b: Builder, value: str) -> EmitResult:
    """``value`` itself, as an operation that gives it a new name.

    Not MIL's ``identity`` for an int32: copying a program input with it
    returned int32's largest value for anything past ``2**23`` on the paths
    that allow the Neural Engine.  Adding zero is exact.

    Parameters
    ----------
    b : Builder
        Builder minting the constant.
    value : str
        The value to copy.

    Returns
    -------
    EmitResult
        The operation, for the caller to append and declare.
    """
    if b.dtype_of(value) == _spec.INT32:
        return "add", [("x", value), ("y", b.const_int(0))]
    return "identity", [("x", value)]


def invert(b: Builder, op: TracedOp, ins: list[str]) -> EmitResult:
    """``~x``: ``logical_not`` for booleans, ``-1 - x`` for signed integers.

    MIL has nothing at the bit level, and in two's complement ``~x`` is
    ``-1 - x``, which stays within the width of ``x`` and within ``+-2**24``
    when ``x`` does.

    Parameters
    ----------
    b : Builder
        Builder minting the constant.
    op : TracedOp
        The traced inversion; its result type decides.
    ins : list of str
        The operand.

    Returns
    -------
    EmitResult
        The operation, for the caller to append and declare.

    Raises
    ------
    UnsupportedOp
        The result is neither a boolean nor an integer.
    """
    kind = b.result_mil_dtype(op)
    if kind == _spec.BOOL:
        return "logical_not", [("x", ins[0])]
    if kind != _spec.INT32:
        from lucid.coreml._build import UnsupportedOp

        raise UnsupportedOp(op.name, "``~`` is exportable over booleans and integers")
    return "sub", [("x", b.const_int(-1)), ("y", ins[0])]


def alias(ctx: _BuildCtx, value: str, name: str, kind: tuple[int, list[int]]) -> None:
    """Declare ``value`` again as ``name``, the output feature.

    Parameters
    ----------
    ctx : _BuildCtx
        The build in progress.
    value : str
        The value an output is.
    name : str
        The output's name.
    kind : tuple of (int, list of int)
        MIL element type and shape of the output.
    """
    mil_type, bindings = kept(ctx.builder, value)
    operands = [(param, [str(operand)]) for param, operand in bindings]
    ctx.program.add_op(mil_type, operands, name, kind)


def _constant_exponent(ctx: _BuildCtx, op: _C_engine.compile.OpNode) -> int | None:
    """The largest exponent of a power, or ``None`` if it follows the input."""
    if op.name == "pow_scalar":
        scalar = op.attrs["exp"]
        return int(scalar) if isinstance(scalar, (int, float)) else None
    made = {out.id: node for node in ctx.graph.ops for out in node.outputs}
    tid = op.inputs[1]
    while tid in made and made[tid].name in ("broadcast_to", "reshape"):
        tid = made[tid].inputs[0]
    node = made.get(tid)
    if node is not None and node.name == "full":
        fill = node.attrs["fill_value"]
        return int(fill) if isinstance(fill, (int, float)) else None
    if tid in ctx.precomputed:
        return int(_wrap(ctx.traced_values[tid]).amax().item())
    if tid in ctx.feeds and tid not in ctx.input_ids:
        return int(_wrap(ctx.feeds[tid]).amax().item())
    return None


def holding_width(
    ctx: _BuildCtx,
    op: _C_engine.compile.OpNode,
    emit: Callable[[_BuildCtx, _C_engine.compile.OpNode], None],
) -> None:
    """``emit`` the operation, then bring its narrow results into their width.

    Parameters
    ----------
    ctx : _BuildCtx
        The build in progress; its value names are redirected.
    op : OpNode
        The traced operation.
    emit : callable
        Writes ``op`` into the program.
    """
    if op.name in ("mul", "square", "outer") and _bits(op.outputs[0].dtype) == 16:
        _emit_product(ctx, op)
        return
    b = ctx.builder
    if op.name in ("pow", "pow_scalar"):
        b.exponent = _constant_exponent(ctx, op)
    emit(ctx, op)
    if op.name in _KEEPS_WIDTH:
        return
    bring = _wrapped
    if op.name == "astype":
        source = b.dtype_of(ctx.names[op.inputs[0]])
        if source == _spec.BOOL:
            return
        if source != _spec.INT32:
            bring = _saturated
    for out in op.outputs:
        bits = _bits(out.dtype)
        if bits is None:
            continue
        name = ctx.names[out.id]
        ctx.names[out.id] = held = bring(b, name, bits)
        if b.leading_axis_dropped(name):
            b.unit_axis_dropped.add(held)


def narrow_power(b: Builder, op: TracedOp, base: str, exponent: str) -> str | None:
    """``base ** exponent`` at a narrow width, for a non-negative exponent.

    Core ML's ``pow`` rounds past ``2**24`` on some chips, and ``127**4`` is
    past it, so the power is built by squaring, wrapping at every step.  A
    constant exponent gets only the rounds its highest set bit needs.

    Parameters
    ----------
    b : Builder
        Builder appending the operations.
    op : TracedOp
        The traced power; its result type decides.
    base, exponent : str
        int32 operands already inside the width, ``exponent >= 0``.

    Returns
    -------
    str or None
        The result, or ``None`` when the result is not a narrow integer.

    Raises
    ------
    UnsupportedOp
        An int16 power whose exponent is not a constant: its fifteen rounds
        over an open axis never returned from ``predict`` on an M4 Max's GPU.
    """
    bits = _bits(op.outputs[0].dtype)
    if bits is None:
        return None
    most = b.exponent
    if most is None and bits == 16:
        from lucid.coreml._build import UnsupportedOp

        raise UnsupportedOp(
            op.name,
            "an int16 power needs a constant exponent: with a tensor exponent "
            "Core ML's predict can hang on some chips. Cast the operands first, "
            "e.g. x.int() or x.float()",
        )
    # A non-negative narrow exponent has one bit fewer than its type.
    rounds = bits - 1 if most is None else min(bits - 1, max(most, 0).bit_length())
    dims = b.result_dims(op).declared()
    x_shape, y_shape = b.shape_of(base).declared(), b.shape_of(exponent).declared()
    zero, one, two = b.const_int(0), b.const_int(1), b.const_int(2)
    nothing = _int32(
        b,
        "add",
        _int32(b, "mul", base, zero, x_shape),
        _int32(b, "mul", exponent, zero, y_shape),
        dims,
    )
    result = _int32(b, "add", nothing, one, dims)
    for k in range(rounds):
        digit = _int32(b, "floor_div", exponent, b.const_int(1 << k), y_shape)
        digit = _int32(b, "mod", digit, two, y_shape)
        # ``base`` where the bit is set and 1 where it is not.
        less_one = _int32(b, "sub", base, one, x_shape)
        factor = _int32(b, "mul", digit, less_one, dims)
        factor = _int32(b, "add", factor, one, dims)
        result = _product(b, result, factor, bits, dims)
        if k < rounds - 1:
            base = _product(b, base, base, bits, x_shape)
    return result


def narrow_products(b: Builder, op: TracedOp, left: str, right: str) -> str:
    """The terms of a dot product, wrapped before they are summed if narrow.

    Core ML sums int32 in float32, so the total has to stay within
    ``+-2**24``.  Wrapped terms leave the wrapped total unchanged and bound
    it by the number of them.

    Parameters
    ----------
    b : Builder
        Builder appending the operations.
    op : TracedOp
        The traced product; its result type decides.
    left, right : str
        The two vectors.

    Returns
    -------
    str
        Their elementwise product.

    Raises
    ------
    UnsupportedOp
        A narrow result has too many terms to sum exactly, or their number
        follows the input.
    """
    bits = _bits(op.outputs[0].dtype)
    shape = b.shape_of(left)
    if bits is None:
        return b.emit("mul", [("x", left), ("y", right)], shape)
    length = shape.declared()[0]
    most = _spec.EXACT_INTEGER_LIMIT >> (bits - 1)
    if not 0 <= length <= most:
        from lucid.coreml._build import UnsupportedOp

        raise UnsupportedOp(
            op.name,
            f"an int{bits} dot product is summed exactly only for a fixed length "
            f"of at most {most}. Cast the operands to int32 first, e.g. x.int(), "
            "if partial sums stay within 2**24",
        )
    return _product(b, left, right, bits, shape.declared())
