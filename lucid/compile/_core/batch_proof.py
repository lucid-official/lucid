"""When a symbolic executable may answer a batch size it was not traced at.

One trace cannot say: ``x / x.shape[0]``, ``x * len(x)``, ``x[:2]`` and
``x.reshape(2, -1)`` each record a graph that lowers with a symbolic batch and
holds only for the size it was recorded at (LCD-1288).  So such an executable is
unproven, and answers its own size.  The first call at a second size is traced as
any first call is, and the two recordings are compared (:func:`proves`):
equal but for the batch on axis 0, the executable takes every size; otherwise the
function keeps one executable per size.

Two sizes cannot rule out every function: any use of the size that records the
same graph at both of them passes, whether a threshold (``if x.shape[0] > 100``),
a slice that clamps (``x[:4]`` proven at 2 and 3), padding up to a minimum, or
parity and integer division (``x * (x.shape[0] % 2)`` proven at 2 and 4).
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from operator import is_
from typing import TYPE_CHECKING

from lucid._C import engine as _C_engine

from lucid.compile._core.batch_axis import batch_of
from lucid.compile._core.return_spec import same_result, same_value
from lucid.compile._core.signature import leaf_tensors

if TYPE_CHECKING:
    from lucid.compile._core.buffer_writes import CarriedWrites
    from lucid.compile._core.signature import CacheKey

__all__ = ["BatchAxes", "Recording", "proves", "record", "refuse_unproven"]


@dataclass(frozen=True, slots=True)
class Recording:
    """What one trace did, as :func:`proves` compares it.

    Attributes
    ----------
    batch : int
        The batch size it was recorded at.
    graph_json : str
        The recorded ops (:func:`~lucid.compile._debug.trace_dump.trace_to_json`).
    feeds : mapping of int to TensorImpl
        Every tensor the graph is fed, by trace id.
    sources : mapping of int to (int or None)
        For each of them, its place among the call's tensors, or ``None``: the
        model's state, a tensor from outside, a constant the call made.
    outputs : tuple of int
        The trace ids the executable returns.
    return_spec : object
        The shape of the call's result.
    made : frozenset of int
        The feeds the call built itself, compared by value.  Every other one is a
        tensor from outside, and both traces must read the same one.
    written : tuple of TensorImpl
        The tensors each run writes back: in place, and a batch norm's statistics.
    counted : tuple of (int, int)
        The ``id`` of each batch norm whose counter a run advances, and by how much.
    """

    batch: int
    graph_json: str
    feeds: Mapping[int, _C_engine.TensorImpl]
    sources: Mapping[int, int | None]
    outputs: tuple[int, ...]
    return_spec: object
    made: frozenset[int]
    written: tuple[_C_engine.TensorImpl, ...]
    counted: tuple[tuple[int, int], ...]


@dataclass(slots=True)
class BatchAxes:
    """What a ``dynamic=True`` module knows of each signature's batch axis.

    A signature is named by its key with the batch wildcarded.

    Attributes
    ----------
    waiting : dict
        The key, of its own size, of the unproven executable.
    by_size : set
        Signatures whose recordings differed: an executable per size.
    failed : set
        Signatures that did not compile at one size.  A second size that does not
        either says so for them all.
    """

    waiting: dict[CacheKey, CacheKey] = field(default_factory=dict)
    by_size: set[CacheKey] = field(default_factory=set)
    failed: set[CacheKey] = field(default_factory=set)

    def differed(self, key: CacheKey) -> None:
        """The second size recorded something else: an executable per size."""
        self.waiting.pop(key, None)
        self.by_size.add(key)

    def fails_again(self, key: CacheKey) -> bool:
        """Note that ``key`` did not compile at a size; whether it had not at another."""
        again = key in self.failed
        self.failed.add(key)
        return again

    def clear(self) -> None:
        """Forget everything, with the executables it was about."""
        self.waiting.clear()
        self.by_size.clear()
        self.failed.clear()


def _same_shape(first: Sequence[int], second: Sequence[int], a: int, b: int) -> bool:
    """Whether the shapes differ only by the batch on axis 0."""
    if len(first) != len(second) or list(first[1:]) != list(second[1:]):
        return False
    return not first or first[0] == second[0] or (first[0], second[0]) == (a, b)


def _same_ops(first: str, second: str, a: int, b: int) -> bool:
    """Whether two recorded graphs have the same ops, wiring, attributes, dtypes
    and shapes, but for the batch on axis 0 of an output."""
    one, two = json.loads(first), json.loads(second)
    if one["next_id"] != two["next_id"] or len(one["ops"]) != len(two["ops"]):
        return False
    for x, y in zip(one["ops"], two["ops"], strict=True):
        # As text: ``nan`` equals itself, and ``2`` is not ``2.0``.
        head = ("name", "inputs", "attrs")
        if json.dumps([x[k] for k in head], sort_keys=True) != json.dumps(
            [y[k] for k in head], sort_keys=True
        ):
            return False
        if len(x["outputs"]) != len(y["outputs"]):
            return False
        for p, q in zip(x["outputs"], y["outputs"], strict=True):
            if any(p[k] != q[k] for k in ("id", "dtype", "device")):
                return False
            if not _same_shape(p["shape"], q["shape"], a, b):
                return False
    return True


def record(
    args: tuple[object, ...],
    kwargs: dict[str, object],
    graph_json: str,
    tracer: _C_engine.compile.Tracer,
    outputs: Sequence[int],
    return_spec: object,
    carried: CarriedWrites,
) -> Recording | None:
    """The call's trace as a :class:`Recording`, ``None`` for a call without a batch.

    Parameters
    ----------
    args : tuple
        The call's positional arguments.
    kwargs : dict
        Its keyword arguments.
    graph_json : str
        The recorded ops.
    tracer : Tracer
        The finished trace, which knows what the call made.
    outputs : sequence of int
        The trace ids the executable returns.
    return_spec : object
        The shape of the call's result.
    carried : CarriedWrites
        What a run writes back.

    Returns
    -------
    Recording or None
        A tensor passed twice is recorded at its first place among the call's.
    """
    from lucid._dispatch import _unwrap

    batch = batch_of(args)
    if batch is None:
        return None
    places: dict[int, int] = {}
    for i, t in enumerate(leaf_tensors(args, kwargs)):
        places.setdefault(id(_unwrap(t)), i)
    feeds = tracer.external_feeds
    return Recording(
        batch=batch,
        graph_json=graph_json,
        feeds=dict(feeds),
        sources={tid: places.get(id(impl)) for tid, impl in feeds.items()},
        outputs=tuple(outputs),
        return_spec=return_spec,
        made=frozenset(tid for tid, impl in feeds.items() if tracer.made_here(impl)),
        written=(*carried.targets, *carried.bn.buffers),
        counted=tuple((id(layer), times) for layer, times in carried.bn.counters),
    )


def _same_feeds(first: Recording, second: Recording) -> bool:
    """Whether both are fed alike: the arguments but for the batch on axis 0, the
    constants the call made by value, a tensor from outside only if it is the same."""
    if dict(first.sources) != dict(second.sources) or first.made != second.made:
        return False
    for tid, source in first.sources.items():
        one, two = first.feeds[tid], second.feeds[tid]
        if source is None:
            # A parameter, a buffer or a closure's tensor is read when a run
            # starts: one that only holds the same value now is another tensor.
            if one is not two and not (tid in first.made and same_value(one, two)):
                return False
        elif one.dtype != two.dtype or not _same_shape(
            one.shape, two.shape, first.batch, second.batch
        ):
            return False
    return True


def proves(first: Recording | None, second: Recording | None, drew: bool) -> bool:
    """Whether two recordings, at two batch sizes, are of one computation.

    Parameters
    ----------
    first : Recording or None
        The one an unproven executable was built from.
    second : Recording or None
        The call's own, at another batch size.
    drew : bool
        Whether the second trace drew from the default random stream.  The
        recipe of a draw is not part of the graph, so nothing compares it.  (A
        first trace that drew leaves no unproven executable.)

    Returns
    -------
    bool
        ``True`` when nothing but the batch on axis 0 differs: not an op, a wire,
        an attribute, a constant or a part of the result.  ``False`` without both,
        and after a draw.
    """
    if first is None or second is None or drew:
        return False
    return (
        first.outputs == second.outputs
        and first.counted == second.counted
        and len(first.written) == len(second.written)
        and all(map(is_, first.written, second.written, strict=True))
        and _same_feeds(first, second)
        and _same_ops(first.graph_json, second.graph_json, first.batch, second.batch)
        and same_result(first.return_spec, second.return_spec)
    )


def refuse_unproven(first: Recording | None) -> None:
    """Refuse to write an unproven executable to a file, which takes any size.

    Parameters
    ----------
    first : Recording or None
        The entry's recording while it is unproven.

    Raises
    ------
    ValueError
        ``first`` is a recording: its executable has answered one batch size.
    """
    if first is not None:
        raise ValueError(
            f"save_compiled: this dynamic=True executable has answered a batch of "
            f"{first.batch} only, which does not show that it takes any other. Call "
            "the module at two different batch sizes above 1, then save; for a file "
            "of one size, compile with dynamic=False."
        )
