"""
lucid.compile._core.trace_reads — what an executable is fed that its call does not hand it.

Read off a finished trace: the feeds no argument supplies, whether one of them
requires grad, and every tensor taken from outside, which the identity record
of :class:`~lucid.compile._core.signature.ParamFingerprint` is settled with.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import final

from lucid._C import engine as _C_engine

__all__ = ["TraceReads", "outside_feeds"]


def outside_feeds(tracer: _C_engine.compile.Tracer) -> tuple[_C_engine.TensorImpl, ...]:
    """Every tensor a finished trace was fed from outside — none it made itself.

    A constant the trace built and folded is a feed too, but no slot of the
    model held it before the call.
    """
    return tuple(impl for impl in tracer.external_feeds.values() if not tracer.made_here(impl))


@final
@dataclass(frozen=True, slots=True)
class TraceReads:
    """What a traced executable reads that its call does not hand it.

    Under grad mode, a call that reads a tensor requiring grad runs eagerly:
    its result must require grad (LCD-582).  The arguments are checked on each
    call; this covers the rest — the tensors the executable is fed from its
    own record (parameters, buffers, a closure's or a global's tensors), and
    one the call makes requiring grad itself.  And what the trace was fed from
    outside goes to :meth:`ParamFingerprint.settle` (LCD-606).

    Attributes
    ----------
    pinned : tuple of TensorImpl
        The feeds no argument supplies.
    grad_leaf : bool
        The trace made a tensor that requires grad from no feed — a factory
        given ``requires_grad=True`` inside the forward, which eager hands to
        autograd as a leaf.  Every call of the signature makes it again, so
        this is decided once.
    fed : tuple of TensorImpl
        Every feed from outside the trace (:func:`outside_feeds`), and what
        the call answers with unread.
    """

    pinned: tuple[_C_engine.TensorImpl, ...] = ()
    grad_leaf: bool = False
    fed: tuple[_C_engine.TensorImpl, ...] = ()

    @classmethod
    def of(
        cls,
        tracer: _C_engine.compile.Tracer,
        input_ids: Iterable[int],
        sources: Iterable[object],
        unread: Iterable[_C_engine.TensorImpl] = (),
    ) -> TraceReads:
        """Read them off a finished trace.

        Parameters
        ----------
        tracer : Tracer
            The trace the executable was lowered from.
        input_ids : iterable of int
            The executable's inputs, by trace id.
        sources : iterable of object
            For each of ``input_ids``, where a call takes it from — ``None``
            for a feed the executable's own record supplies.
        unread : iterable of TensorImpl, optional
            Tensors from outside that the call answers with though no traced
            op read them: a replacement makes the answer stale all the same.

        Returns
        -------
        TraceReads
            What the executable reads besides the call.
        """
        feeds = tracer.external_feeds
        ids = {id(impl) for impl in feeds.values()}
        held = tracer.retained_values.values()
        pairs = zip(input_ids, sources, strict=True)
        return cls(
            pinned=tuple(feeds[tid] for tid, src in pairs if src is None),
            grad_leaf=any(
                impl.requires_grad and impl.is_leaf and id(impl) not in ids for impl in held
            ),
            fed=(*outside_feeds(tracer), *unread),
        )

    def require_grad(self) -> bool:
        """Whether one of them requires grad — read now, as freezing one moves
        no version."""
        return self.grad_leaf or any(impl.requires_grad for impl in self.pinned)
