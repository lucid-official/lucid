"""Which executable ``save_compiled`` writes for an entry traced at batch 1.

A batch of one cannot say which axis of length one is the batch:
``x.unsqueeze(0)`` and ``x.unsqueeze(1)`` record the same graph, and the
symbolic executable lowered from it puts the batch on axis 0 at every size.
The process that compiled it keys it by that size, but a file is loaded to
answer others, so the call is traced once more at another batch size before it
is written.
"""

import json
from typing import TYPE_CHECKING

from lucid._C import engine as _C_engine

from lucid.autograd._grad_mode import no_grad
from lucid.compile._core.batch_axis import with_batch
from lucid.compile._core.trace_context import compile_attempt

if TYPE_CHECKING:
    from lucid.compile._core.signature import CacheKey
    from lucid.compile._entry.module import CompiledModule, _CacheEntry

__all__ = ["executable_to_save"]

# What of a key decides the graph a trace records, besides the call's own tensors.
_TRACE_SETTINGS = ("training", "param_fingerprint", "module_state", "autocast", "policy")


def _unused_size(entry: _CacheEntry) -> int:
    """A batch size that is no other extent of ``entry``'s graph or feeds, so an
    axis of that length in the new trace is the batch."""
    used = {d for impl in entry.external_feeds.values() for d in impl.shape}
    for op in json.loads(entry.graph_json)["ops"]:
        used.update(d for out in op["outputs"] for d in out["shape"])
    size = 2
    while size in used:
        size += 1
    return size


def _traced_and_run(
    compiled: CompiledModule[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    *,
    shared: bool,
) -> _CacheEntry | None:
    """An entry for the call that has run once, leaving nothing behind: no cache
    entry, no buffer write, no random draw, no Python state.  ``None`` if the
    function takes no such call."""
    from lucid.compile._entry.module import _CacheEntry

    with compile_attempt() as attempt:
        try:
            built = compiled._compile_for(args, kwargs, shared=shared)
            if isinstance(built, _CacheEntry):
                feeds = compiled._bound_feeds(built, args, kwargs)
                if feeds is None:
                    built = None
                else:
                    _C_engine.compile.run_executable(built.exe, feeds)
        except (RuntimeError, ValueError, IndexError):
            # The function refuses the size, or MPSGraph the graph.
            built = None
    attempt.undo()
    return built if isinstance(built, _CacheEntry) else None


def executable_to_save(
    compiled: object, key: CacheKey, entry: _CacheEntry
) -> _C_engine.compile.CompiledExecutable:
    """The executable of ``entry`` as a file may hold it.

    Parameters
    ----------
    compiled : CompiledModule
        The wrapper that owns ``entry``; anything else raises ``TypeError``
        where the call has to be traced again.
    key : CacheKey
        The key ``entry`` is cached under.
    entry : _CacheEntry
        An entry that has run.

    Returns
    -------
    CompiledExecutable
        ``entry``'s own unless it was traced at batch 1 with a symbolic batch.
        Then the call is traced at another size: that executable if it keeps
        the batch symbolic, else one for the batch of one alone, which a loaded
        file refuses other sizes of.

    Raises
    ------
    TypeError
        ``compiled`` is not a :class:`CompiledModule`.
    RuntimeError
        The settings a trace reads differ from the call's, or neither trace
        compiles.
    """
    if entry.batch_one_call is None:
        return entry.exe
    from lucid.compile._entry.module import CompiledModule

    if not isinstance(compiled, CompiledModule):
        raise TypeError(
            f"save_compiled: expected a CompiledModule, got {type(compiled).__name__}"
        )
    args, kwargs = entry.batch_one_call
    now = compiled._param_fp.key_of(args, kwargs, dynamic=False)
    changed = [n for n in _TRACE_SETTINGS if getattr(now, n) != getattr(key, n)]
    if changed:
        raise RuntimeError(
            f"save_compiled: {', '.join(changed)} changed since the call that was "
            "compiled. Save under the settings of that call, or call the module "
            "once with a batch above 1 and then save."
        )
    with no_grad():
        grown = with_batch(args, kwargs, _unused_size(entry))
        proven = _traced_and_run(compiled, *grown, shared=True)
        if proven is not None and proven.any_batch:
            return proven.exe
        own = _traced_and_run(compiled, args, kwargs, shared=False)
    if own is None:
        raise RuntimeError(
            "save_compiled: a batch of one does not show which axis is the batch, "
            "and the function could not be compiled again to find out. Call the "
            "module once with a batch above 1 and then save."
        )
    return own.exe
