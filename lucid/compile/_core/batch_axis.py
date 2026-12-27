"""Which tensors of a ``dynamic=True`` call carry its batch (LCD-1285).

The builder gives them a symbolic leading axis and the cache key wildcards them;
every other feed keeps the shape it was traced with, in both.  A batch of one is
lowered that way too but keyed by its size (:func:`shared_batch`), and its trace
proves nothing about other sizes: it cannot tell the batch from another axis of
length one (:func:`with_batch`).
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

__all__ = [
    "batch_carriers",
    "batch_of",
    "carries",
    "kept_call",
    "shared_batch",
    "with_batch",
]


def batch_of(args: Sequence[object]) -> int | None:
    """The batch size a dynamic call is lowered for: the first argument's leading size.

    Parameters
    ----------
    args : sequence
        The call's positional arguments.

    Returns
    -------
    int or None
        The size, or ``None`` without a tensor of at least one axis there.
    """
    from lucid._tensor.tensor import Tensor

    first = args[0] if args else None
    if not isinstance(first, Tensor) or not first.shape:
        return None
    return int(first.shape[0])


def shared_batch(args: Sequence[object]) -> int | None:
    """The batch size a dynamic key wildcards: one executable serves every size.

    A batch of one is keyed by its size instead: its views are contiguous where
    another batch's are not (``x[:, :2]``), ``squeeze`` drops its axis, and its
    trace cannot say which axis of length one is the batch.

    Parameters
    ----------
    args : sequence
        The call's positional arguments.

    Returns
    -------
    int or None
        :func:`batch_of`, or ``None`` for a batch of one and for no batch.
    """
    batch = batch_of(args)
    return None if batch == 1 else batch


def carries(t: Tensor, batch: int | None) -> bool:
    """Whether ``t`` carries the batch: as long on axis 0 as it.

    Parameters
    ----------
    t : Tensor
        One of the call's tensors.
    batch : int or None
        The call's batch size (:func:`batch_of`).

    Returns
    -------
    bool
        ``False`` without a batch.
    """
    return batch is not None and bool(t.shape) and t.shape[0] == batch


def batch_carriers(args: Sequence[object], kwargs: dict[str, object]) -> list[Tensor]:
    """The call's tensors that carry its batch (:func:`carries`).

    A dynamic executable takes these at any batch size and every other tensor
    at the shape it was traced with, which is what the key says too: a call
    where two arguments' batches part gets its own executable.

    Parameters
    ----------
    args : sequence
        The call's positional arguments.
    kwargs : dict
        The call's keyword arguments.

    Returns
    -------
    list of Tensor
        The carriers, the first argument first.
    """
    from lucid.compile._core.signature import leaf_tensors

    batch = batch_of(args)
    return [t for t in leaf_tensors(args, kwargs) if carries(t, batch)]


def _map_tensors(value: object, fn: Callable[[Tensor], Tensor]) -> object:
    """``value`` with ``fn`` applied to every tensor :func:`leaf_tensors` walks."""
    from lucid._tensor.tensor import Tensor

    if isinstance(value, Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_map_tensors(v, fn) for v in value]
        if hasattr(value, "_make"):  # a named tuple takes its fields apart
            return value._make(items)
        return type(value)(items)
    return value


def _mapped_call(
    args: Sequence[object],
    kwargs: dict[str, object],
    fn: Callable[[Tensor], Tensor],
) -> tuple[tuple[object, ...], dict[str, object]]:
    """The call with ``fn`` applied once per distinct tensor, so aliases stay one."""
    done: dict[int, Tensor] = {}

    def once(t: Tensor) -> Tensor:
        if id(t) not in done:
            done[id(t)] = fn(t)
        return done[id(t)]

    return (
        tuple(_map_tensors(a, once) for a in args),
        {k: _map_tensors(v, once) for k, v in kwargs.items()},
    )


def kept_call(
    args: Sequence[object], kwargs: dict[str, object]
) -> tuple[tuple[object, ...], dict[str, object]]:
    """The call as an entry may keep it, to be traced again later.

    The carriers are copied, so that a row of a large tensor does not keep all
    of it alive, and no tensor keeps an autograd graph alive.

    Parameters
    ----------
    args : sequence
        The call's positional arguments.
    kwargs : dict
        The call's keyword arguments.

    Returns
    -------
    tuple
        ``(args, kwargs)``.
    """
    batch = batch_of(args)

    def keep(t: Tensor) -> Tensor:
        if carries(t, batch):
            return t.detach().clone()
        return t if t.is_leaf else t.detach()

    return _mapped_call(args, kwargs, keep)


def with_batch(
    args: Sequence[object], kwargs: dict[str, object], size: int
) -> tuple[tuple[object, ...], dict[str, object]]:
    """A batch-1 call at batch ``size``: its carriers repeated along axis 0.

    Parameters
    ----------
    args : sequence
        The positional arguments of a call with a batch of one.
    kwargs : dict
        Its keyword arguments.
    size : int
        The batch size wanted.

    Returns
    -------
    tuple
        ``(args, kwargs)``; tensors without the batch are the same objects.
    """
    import lucid

    batch = batch_of(args)

    def grow(t: Tensor) -> Tensor:
        return lucid.repeat_interleave(t, size, dim=0) if carries(t, batch) else t

    return _mapped_call(args, kwargs, grow)
