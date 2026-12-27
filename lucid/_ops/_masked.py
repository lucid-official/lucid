"""The registry adapters of the masked ops that take a mask of any broadcastable shape."""

import math
from typing import TYPE_CHECKING

import lucid
from lucid._operands import _promotion
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._dtype import _ENGINE_TO_DTYPE
from lucid._factories._build import _fill
from lucid._ops._bool_refusal import refuse_unless_bool
from lucid._operands._scalar_cast import cast_scalar

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

_Impl = _C_engine.TensorImpl


def _broadcast_with_mask(op: str, a_impl: _Impl, mask: _Impl) -> tuple[_Impl, _Impl]:
    """``a_impl`` and ``mask`` broadcast to their common shape, as the reference's are.

    The engine's masked kernels walk the two buffers side by side, so each
    operand has to arrive at the shape the other one sees.
    """
    a_shape = list(a_impl.shape)
    m_shape = list(mask.shape)
    rank = max(len(a_shape), len(m_shape))
    a_full = [1] * (rank - len(a_shape)) + a_shape
    m_full = [1] * (rank - len(m_shape)) + m_shape
    shape: list[int] = []
    for i, (x, y) in enumerate(zip(a_full, m_full, strict=True)):
        if x != y and 1 not in (x, y):
            raise ValueError(
                f"{op}: input shape {tuple(a_shape)} and mask shape "
                f"{tuple(m_shape)} do not broadcast (dimension {i}: {x} vs {y})"
            )
        shape.append(0 if 0 in (x, y) else max(x, y))
    if a_shape != shape:
        a_impl = _C_engine.broadcast_to(a_impl, shape)
    if m_shape != shape:
        mask = _C_engine.broadcast_to(mask, shape)
    return a_impl, mask


def _masked_select_adapter(a_impl: _Impl, mask: _Impl) -> _Impl:
    """masked_select(a, mask) — ``a``'s elements where ``mask`` holds, as 1-D.

    Both operands broadcast to their common shape first, as the reference
    framework's do.  The engine kernel did not: given a mask of a different
    shape it walked the two buffers side by side, so a row mask returned
    the first row's picks only and a broadcast input read past its end.
    The kernel also records no graph, so an input that tracks gradients
    goes through boolean indexing instead, which scatters the gradient
    back to the selected positions.
    """
    refuse_unless_bool("masked_select", mask, "mask")
    a_impl, mask = _broadcast_with_mask("masked_select", a_impl, mask)
    if a_impl.requires_grad and _C_engine.grad_enabled():
        return _unwrap(_wrap(a_impl)[_wrap(mask)])
    return _C_engine.masked_select(_C_engine.contiguous(a_impl), _C_engine.contiguous(mask))


def _refuse_tracked_integer_fill(op: str, dtype: _C_engine.Dtype, value: object) -> None:
    """Refuse a value that requires grad written into an integer or bool tensor.

    The result cannot carry its gradient; the reference refuses the out-of-place fill while
    autograd records, and answers the in-place one (:func:`_in_place_fill_value`).

    Raises
    ------
    RuntimeError
        ``value`` requires grad, ``dtype`` is integral or bool, and autograd records.
    """
    if (
        isinstance(value, lucid.Tensor)
        and value.requires_grad
        and _promotion.is_integral(dtype)
        and lucid.is_grad_enabled()
    ):
        name = _ENGINE_TO_DTYPE.get(dtype, dtype)
        raise _C_engine.InvalidArgument(f"{op}: autograd does not support dtype {name}")


def _in_place_fill_value[V](target: Tensor, value: V) -> V | Tensor:
    """``value`` as an in-place fill of ``target`` reads it: untracked for integers."""
    if isinstance(value, lucid.Tensor) and _promotion.is_integral(target._impl.dtype):
        return value.detach()
    return value


def _fill_from_tensor(x_impl: _Impl, mask: _Impl, value: Tensor) -> _Impl:
    """``masked_fill`` of a tensor ``value``: a selection, so its gradient reaches it.

    The kernel takes a ``double``, which would cut the value out of the graph.
    The fill is the one ``index_fill`` writes.

    Raises
    ------
    RuntimeError
        ``value`` is not 0-d, or has no value in ``x``'s dtype.
    lucid._C.engine.DeviceMismatch
        ``value`` is on the GPU and ``x`` is on the CPU (a CPU value moves to
        ``x``'s device).
    """
    from lucid._ops.composite.indexing import _fill_values

    x = _wrap(x_impl)
    if value.device.type != x.device.type and x.device.type == "cpu":
        raise _C_engine.DeviceMismatch(
            f"masked_fill: value must be on input's device cpu, got {value.device.type}"
        )
    fill = _fill_values(x, value, "masked_fill_")
    return _unwrap(lucid.where(_wrap(mask), fill, x))


def _masked_fill_adapter(x_impl: _Impl, mask: Tensor, value: float | complex | Tensor) -> _Impl:
    """masked_fill(x, mask, value) — auto-cast mask to bool.

    ``x`` and the mask broadcast to their common shape, as the reference's
    do: the engine kernel reads them side by side, so a ``[2, 1, 1, 4]``,
    ``[4]`` or 0-d mask against a ``[2, 3, 4, 4]`` input raised
    ``ShapeMismatch`` instead.

    A number is read by value as ``x``'s element type, as every scalar that is
    written into a tensor is (:mod:`lucid._operands._scalar_cast`); a 0-d tensor stays
    in the graph.

    An integer or bool tensor has no infinity and no NaN, and the engine's
    cast wrote whatever the conversion gave: ``-inf`` became ``INT64_MIN``
    with nothing to say so, which then reads as a huge negative number
    rather than a mask.  The reference refuses such a value, and so does
    this; a finite one is cast to the tensor's dtype as before.
    """
    m = _unwrap(mask)
    if m.dtype != _C_engine.Bool:
        m = _C_engine.astype(m, _C_engine.Bool)
    x_impl, m = _broadcast_with_mask("masked_fill", x_impl, m)
    _refuse_tracked_integer_fill("masked_fill", x_impl.dtype, value)
    if isinstance(value, lucid.Tensor):
        return _fill_from_tensor(x_impl, m, value)
    number: complex = _promotion.as_number(value)
    if (
        isinstance(number, float)
        and not math.isfinite(number)
        and _promotion.is_integral(x_impl.dtype)
    ):
        dtype = _ENGINE_TO_DTYPE.get(x_impl.dtype, x_impl.dtype)
        raise RuntimeError(
            f"masked_fill: {number} cannot be written into a {dtype} tensor, "
            "which has no infinity or NaN — cast it to a floating dtype first"
        )
    number = cast_scalar(x_impl.dtype, number)
    if isinstance(number, complex):
        # Only a complex tensor keeps the imaginary part; the kernel takes a double.
        fill_impl = _fill(list(x_impl.shape), number, x_impl.dtype, x_impl.device)
        return _C_engine.where(m, fill_impl, x_impl)
    return _C_engine.masked_fill(x_impl, m, float(number))
