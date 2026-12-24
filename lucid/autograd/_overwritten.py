"""The graph node an in-place overwrite leaves behind, and the writers that land it.

``y.fill_(v)``, ``y.zero_()`` and ``y.copy_(s)`` replace every value of ``y``,
so what ``y`` holds afterwards no longer depends on what it held before.  The
reference framework keeps ``y`` in the graph anyway: the derivative toward its
old position is zero, and the source's gradient — when the source requires
one — goes to the source.  So a loss built from ``y`` can still be
differentiated, sends zeros upstream, and reaches ``s``.  Lucid cut ``y`` off
instead (``copy_`` of a constant) or left the old position out (a source with a
graph), which made the same loss impossible to differentiate once
``backward()`` started refusing roots with no graph, and left ``.grad`` ``None``
where the reference fills zeros.

The rule is one: an overwrite of a tensor in the graph keeps it there.  This
module is where it is decided.  :func:`land` is the one door every overwriting
writer goes through (``copy_``, ``fill_``, ``zero_``); the engine's own entry
points (``TensorImpl.assign_from``, ``assign_inplace``) no longer cut a tensor
that is in the graph, they keep it or refuse the write.

The node is a Python :class:`~lucid.autograd.function.Function` because it
saves nothing: an engine op applied to ``y`` records ``y``'s version, and the
assignment that follows bumps it, so its backward would report an in-place
modification that the node does not care about.

A compile recording cannot run that node, so it takes the plain ops for it
(:attr:`~lucid.autograd.function.Function._trace_form`): a ``where`` that
never picks ``y``, whose derivative with respect to ``y`` is that same zero.
Recording only the values, a compiled backward would find no path to what
computed ``y`` and leave its gradient ``None`` where eager leaves zeros, a
difference a weight decay or a momentum reads.  A multiply by zero would not
do: it turns ``inf`` and ``NaN`` into ``NaN``.
"""

from typing import final, override

from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._factories._build import _fill_scalar
from lucid._factories.creation import zeros_like
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx


def _written(old: Tensor, new: Tensor) -> Tensor:
    """An overwrite in a recording: ``new``'s values, with a zero derivative to ``old``.

    Reads a copy of ``old``: the ``where`` saves what it reads, and the write
    that follows bumps ``old``'s version.  ``new`` keeps its own graph, so its
    gradient reaches whatever computed it.
    """
    target = _unwrap(new)
    never = _C_engine.zeros(list(target.shape), _C_engine.Dtype.Bool, target.device)
    return _wrap(_C_engine.where(never, _unwrap(old.clone()), target))


@final
class _Overwritten(Function):
    """``new``'s values, with a zero derivative with respect to ``old``."""

    _trace_form = staticmethod(_written)

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, old: Tensor, new: Tensor) -> Tensor:
        # As-is, not detached: see the module notes.
        return new

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor, Tensor | None]:
        return zeros_like(grad), grad if ctx.needs_input_grad[1] else None


def overwritten(old: Tensor, new: Tensor) -> Tensor:
    """``new``'s values, standing in for ``old`` in the graph.

    Parameters
    ----------
    old : Tensor
        The tensor being overwritten; it requires grad and has a graph.
    new : Tensor
        The values written over it.  It may carry a graph of its own, which
        then receives the gradient; a tensor that does not receives none.  The
        result is a view of it, so the caller's tensor is left as it was.

    Returns
    -------
    Tensor
        ``new``'s values with a zero derivative with respect to ``old``.
    """
    out = _Overwritten.apply(old, new)
    assert isinstance(out, Tensor)
    return out


def land(dst: Tensor, src: _C_engine.TensorImpl, name: str) -> None:
    """Make ``src``'s values ``dst``'s, in place, keeping ``dst`` where it stood in the graph.

    ``src`` has ``dst``'s shape, dtype and device.  Its graph is where ``dst``
    ends up: a tensor in the graph is written through :func:`overwritten`, so
    it stays there with a zero derivative toward its old position and the
    source's gradient going to the source — a constant source included, which
    the engine's assignment would otherwise take for the end of the graph.  A
    tensor with live views is written through the engine's in-place entry,
    which moves its views along with it.

    Parameters
    ----------
    dst : Tensor
        The tensor written.  A leaf that requires grad is refused by the
        engine while autograd records, as for every in-place op.
    src : TensorImpl
        The values.
    name : str
        The in-place op's name, for errors.
    """
    impl = dst._impl
    if _C_engine.grad_enabled() and impl.requires_grad and not impl.is_leaf:
        src = overwritten(dst, _wrap(src))._impl
    if impl.is_aliased():
        _C_engine.assign_inplace(impl, src, name)
    else:
        impl.assign_from(src, name)


def _on(src: _C_engine.TensorImpl, device: _C_engine.Device) -> _C_engine.TensorImpl:
    """``src`` on ``device``, as it is when it is already there."""
    return src if src.device == device else _C_engine.to_device(src, device)


def _conformed(src: _C_engine.TensorImpl, dst: _C_engine.TensorImpl) -> _C_engine.TensorImpl:
    """``src`` on ``dst``'s device, in its dtype, broadcast to its shape.

    A CPU target takes the values over first, so the cast runs on the CPU
    side; a GPU target casts where the values are and moves them last.
    """
    if dst.device == _C_engine.Device.CPU:
        src = _on(src, dst.device)
    if src.dtype != dst.dtype:
        src = _C_engine.astype(src, dst.dtype)
    src = _on(src, dst.device)
    if list(src.shape) != list(dst.shape):
        src = _C_engine.broadcast_to(src, list(dst.shape))
    return src


def copy_into(dst: Tensor, other: Tensor, name: str) -> None:
    """Copy ``other`` into ``dst`` in place, broadcasting and casting it to ``dst``.

    ``dst`` takes ``other``'s place in the graph when ``other`` has one, so a
    backward pass through ``dst`` reaches ``other``.

    Parameters
    ----------
    dst : Tensor
        The tensor written.
    other : Tensor
        The source; the caller's tensor is not modified.
    name : str
        The in-place op's name, for errors.
    """
    src = _conformed(other._impl, dst._impl)
    if src.requires_grad:
        if not _C_engine.grad_enabled():
            src = src.clone_with_grad(False)
        elif src is other._impl:
            src = _C_engine.contiguous(src)
    land(dst, src, name)


def scalar_value(value: Tensor, name: str) -> Tensor:
    """``value`` as the 0-d tensor a fill takes — one that is not 0-d is refused.

    The one place the rule is written, so ``fill_`` and ``index_fill`` word
    the refusal alike, as the reference does.

    Parameters
    ----------
    value : Tensor
        The value tensor; it keeps its graph.
    name : str
        The in-place op's name, for the error.

    Returns
    -------
    Tensor
        ``value``.

    Raises
    ------
    RuntimeError
        ``value`` is not 0-d.
    """
    if value.ndim != 0:
        raise RuntimeError(
            f"{name} only supports a 0-dimensional value tensor, "
            f"but got tensor with {value.ndim} dimension(s)."
        )
    return value


def fill_into(dst: Tensor, value: Tensor | float) -> None:
    """Fill ``dst`` with ``value`` in place.

    Parameters
    ----------
    dst : Tensor
        The tensor written.
    value : Tensor or float
        The value.  A tensor must be 0-d; one that requires grad sends its
        gradient the sum over the filled positions, as the reference's does.

    Raises
    ------
    RuntimeError
        ``value`` is a tensor that is not 0-d.
    """
    if isinstance(value, Tensor):
        copy_into(dst, scalar_value(value, "fill_"), "fill_")
        return
    impl = dst._impl
    land(dst, _fill_scalar(list(impl.shape), value, impl.dtype, impl.device), "fill_")
