"""Which tensors of a ``dynamic=True`` call carry its batch (LCD-1285).

The cache key wildcards them and the builder gives them a symbolic leading axis;
every other feed keeps the shape it was traced with, in both.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

__all__ = ["batch_carriers", "batch_of"]


def batch_of(args: Sequence[object]) -> int | None:
    """The batch size a dynamic call shares: the first argument's leading size.

    ``None`` — nothing to share — without a tensor of at least one axis there,
    and for a batch of one, which keeps its own size: its views are contiguous
    where another batch's are not (``x[:, :2]``), and ``squeeze`` drops its
    axis, so no trace of another batch stands for it, nor it for them.

    Parameters
    ----------
    args : sequence
        The call's positional arguments.

    Returns
    -------
    int or None
        The batch size, never 1.
    """
    from lucid._tensor.tensor import Tensor

    first = args[0] if args else None
    if not isinstance(first, Tensor) or not first.shape or first.shape[0] == 1:
        return None
    return int(first.shape[0])


def batch_carriers(args: Sequence[object], kwargs: dict[str, object]) -> list[Tensor]:
    """The call's tensors that carry its batch: those as long on axis 0 as it.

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
        The carriers, the first argument first; empty without a batch
        (:func:`batch_of`).
    """
    from lucid.compile._core.signature import leaf_tensors

    batch = batch_of(args)
    if batch is None:
        return []
    return [t for t in leaf_tensors(args, kwargs) if t.shape and t.shape[0] == batch]
