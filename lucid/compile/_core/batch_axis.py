"""Which tensors of a ``dynamic=True`` call carry its batch (LCD-1285).

The builder gives them a symbolic leading axis and the cache key wildcards them;
every other feed keeps the shape it was traced with, in both.  A batch of one is
lowered that way too but keyed by its size (:func:`shared_batch`).  Whether an
executable takes sizes other than its trace's is for
:mod:`~lucid.compile._core.batch_proof`.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

__all__ = ["batch_carriers", "batch_of", "carries", "shared_batch"]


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
