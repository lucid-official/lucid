"""``repeat_interleave``: the method, the free function and the counts-only form."""

import annotationlib
import inspect
from typing import TYPE_CHECKING

from lucid._operands import _promotion
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap
from lucid._ops._dims import _wrap_dim
from lucid._operands._scalar_args import _as_int
from lucid._operands._tensor_args import require_tensor

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

_Impl = _C_engine.TensorImpl


def _repeat_interleave_tensor(base: _Impl, rep_impl: _Impl, axis: int) -> _Impl:
    """Interleave ``base`` along ``axis`` by a 0-D or 1-D integer tensor ``rep_impl``."""
    if not _promotion.is_integer(rep_impl.dtype) or rep_impl.dtype == _C_engine.Bool:
        raise RuntimeError("repeats has to be Long or Int tensor")
    if not rep_impl.shape:
        return _C_engine.repeat(base, int(rep_impl.item()), axis)
    if len(rep_impl.shape) != 1:
        raise RuntimeError("repeats must be 0-dim or 1-dim tensor")
    raw_list = rep_impl.tolist()
    assert isinstance(raw_list, list)
    counts = [int(c) for c in raw_list if isinstance(c, (int, float))]
    axis_len = int(base.shape[axis])
    if len(counts) == 1 and axis_len != 1:
        counts = counts * axis_len
    if len(counts) != axis_len:
        raise RuntimeError("repeats must have the same size as input along dim")
    if any(c < 0 for c in counts):
        raise RuntimeError("repeats can not be negative")
    pieces = [
        _C_engine.repeat(_C_engine.narrow(base, axis, i, 1), c, axis)
        for i, c in enumerate(counts)
        if c > 0
    ]
    if pieces:
        return _C_engine.concatenate(pieces, axis)
    empty_shape = list(base.shape)
    empty_shape[axis] = 0
    return _C_engine.zeros(empty_shape, base.dtype, base.device)


def _repeat_interleave_adapter(
    a_impl: _Impl, repeats: int | Tensor, dim: int | None = None, *, output_size: int | None = None
) -> _Impl:
    """``x.repeat_interleave(repeats, dim=None, *, output_size=None)``."""
    expected = _read_output_size(output_size)
    base = _C_engine.reshape(a_impl, [int(a_impl.numel())]) if dim is None else a_impl
    axis = 0 if dim is None else _wrap_dim(dim, len(a_impl.shape), "repeat_interleave")
    repeats = _promotion.as_builtin(repeats)
    out = (
        _C_engine.repeat(base, int(repeats), axis)
        if isinstance(repeats, int)
        else _repeat_interleave_tensor(base, _unwrap(repeats), axis)
    )
    return _require_output_size(out, axis, expected)


def _read_output_size(output_size: int | None) -> int | None:
    if output_size is None:
        return None
    return _as_int("repeat_interleave", "output_size", output_size, sized=True)


def _require_output_size(out: _Impl, axis: int, expected: int | None) -> _Impl:
    if expected is not None and int(out.shape[axis]) != expected:
        raise RuntimeError(
            f"Allocated size does not match required size: expected {out.shape[axis]} but got {expected}"
        )
    return out


def _repeated_indices(counts: _Impl, output_size: int | None) -> _Impl:
    """``i`` repeated ``counts[i]`` times, in the dtype of ``counts``: the one-tensor form."""
    if not isinstance(counts, _C_engine.TensorImpl):
        raise TypeError(f"repeat_interleave: repeats must be a tensor, got {type(counts).__name__}")
    if counts.dtype not in (_C_engine.I32, _C_engine.I64):
        raise NotImplementedError(
            f"repeat_interleave: repeats must be int32 or int64, got {counts.dtype}"
        )
    if len(counts.shape) != 1:
        raise RuntimeError("repeat_interleave only accept 1D vector as repeat")
    expected = _read_output_size(output_size)
    n = int(counts.shape[0])
    total = 0
    if n:
        if int(_C_engine.min(counts, [], False).item()) < 0:
            raise RuntimeError("repeats can not be negative")
        total = int(_C_engine.sum(counts, [], False).item())
    if total:
        # Position p belongs to the first index whose running total passes p.
        positions = _C_engine.arange(0, total, 1, _C_engine.I64, counts.device)
        running = _C_engine.cumsum(_C_engine.astype(counts, _C_engine.I64), 0)
        out = _C_engine.astype(_C_engine.searchsorted(running, positions, True), counts.dtype)
    else:
        out = _C_engine.zeros([0], counts.dtype, counts.device)
    return _require_output_size(out, 0, expected)


class _Omitted:
    """``repeats`` left out, which an explicit ``None`` is not."""


_OMITTED = _Omitted()


def _repeat_interleave_free_adapter(
    a_impl: _Impl | None = None,
    repeats: int | Tensor | _Omitted = _OMITTED,
    dim: int | None = None,
    *,
    output_size: int | None = None,
    input: Tensor | _Omitted = _OMITTED,
) -> _Impl:
    """``lucid.repeat_interleave(input, repeats, ...)``, or ``(repeats)`` alone.

    One integer tensor is the counts themselves: ``[1, 2, 3]`` gives ``[0, 1, 1, 2, 2, 2]``.
    """
    if not isinstance(input, _Omitted):
        # ``input=`` names the tensor to repeat, never the counts.
        if a_impl is not None:
            raise TypeError("repeat_interleave() got multiple values for argument 'input'")
        require_tensor("repeat_interleave", "input", input)
        if isinstance(repeats, _Omitted):
            raise TypeError("repeat_interleave() missing required argument 'repeats'")
        a_impl = _unwrap(input)
    if not isinstance(repeats, _Omitted):
        if a_impl is None:
            if dim is None:
                # ``repeats=t``: the one-tensor form by keyword.
                if isinstance(repeats, int):
                    raise TypeError("repeat_interleave: repeats must be a tensor, got int")
                return _repeated_indices(_unwrap(repeats), output_size)
            raise TypeError("repeat_interleave() missing required argument 'input'")
        return _repeat_interleave_adapter(a_impl, repeats, dim, output_size=output_size)
    if a_impl is None or dim is not None:
        raise TypeError("repeat_interleave() missing required argument 'repeats'")
    return _repeated_indices(a_impl, output_size)


# The counts form leaves ``repeats`` out, so only the first argument is required.
_repeat_interleave_free_adapter.__dict__["__signature__"] = inspect.signature(
    _repeat_interleave_adapter, annotation_format=annotationlib.Format.FORWARDREF
).replace(
    parameters=[
        p.replace(default=None) if p.name == "repeats" else p
        for p in inspect.signature(
            _repeat_interleave_adapter, annotation_format=annotationlib.Format.FORWARDREF
        ).parameters.values()
    ]
)
