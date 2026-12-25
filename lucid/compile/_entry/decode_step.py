"""
lucid.compile._entry.decode_step — compiled single-token decode for StaticCache.

``compiled_decode_step(forward_fn, static_cache)`` returns a ``step(input_ids,
cache_position)`` callable that compiles the decode forward ONCE into a reused
:class:`MPSGraphExecutable` and rolls the cache forward in place.

Why it compiles where :class:`DynamicCache` does not
----------------------------------------------------
``DynamicCache`` grows its K/V by concatenation, so the tensor shape changes
every token and ``lucid.compile``'s shape-keyed signature forces a recompile per
step.  :class:`StaticCache` writes each token into a fixed
``(B, H, max_cache_len, D)`` buffer at a runtime ``cache_position`` via the
traceable :func:`lucid.index_copy`, so the signature is constant and one
executable serves every step (the ``cache_position`` is a fixed-shape ``(T,)``
int64 runtime feed, not a Python int — an int would be baked into the signature
and recompile every step).

Buffer write-back
-----------------
The ``index_copy`` write produces a NEW buffer tensor inside the executable; it
is surfaced as an explicit output (alongside the model output) and rebound onto
the live ``StaticCache`` buffer list after each run (a zero-copy pointer swap,
no ``copy_`` kernel dispatch).  Because the cache buffers are fed per call from
``static_cache.key_cache`` / ``value_cache``, the next step reads the
rolled-forward value directly.

Writes to anything else
-----------------------
A forward that also updates a tensor it did not create (a running tally, a view
of a buffer, a batch norm's running statistics) has that write carried like
:func:`lucid.compile` carries it (:class:`CarriedWrites`): put back after the
trace, asked of the executable as extra outputs, copied into the tensor after
every run.  The cache's own buffers are not such a write — ``index_copy`` makes
new buffers and the step rebinds them — so they stay on the rebind path.  A
write that lands in one of the call's own arguments has nowhere to go, and the
step runs eagerly (LCD-860).

Under grad mode a step that reads a tensor requiring grad — the model's
parameters included — runs ``forward_fn`` eagerly, as a :func:`lucid.compile`
call does: the executable records no autograd graph (LCD-618).
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, final

from lucid._C import engine as _C_engine
from lucid.compile._core.bn_runstats import model_has_cumulative_bn
from lucid.compile._core.buffer_writes import (
    CarriedWrites,
    carried_writes,
    eager_rerun,
    held_writes,
    refuse,
)
from lucid.compile._core.fallback import _fallback_notice, no_undo, run_or_answer_eagerly
from lucid.compile._core.index_strict import declines_for_strict_index
from lucid.compile._core.rebound_slots import REBOUND_MARK
from lucid.compile._core.signature import TraceReads, tree_requires_grad
from lucid.compile._core.signature_cache import SignatureCache

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor
    from lucid.compile._core.signature import CacheKey
    from lucid.nn.module import Module
    from lucid.utils.cache import DynamicCache, EncoderDecoderCache, StaticCache

__all__ = ["compiled_decode_step", "is_compiled_decode_tracing"]

# Thread-local flag set while ``compiled_decode_step`` is tracing the decode
# graph.  A StaticCache-aware attention (GPT-2, …) checks it to attend over the
# FULL fixed-shape ``max_cache_len`` buffer (so the signature is constant and the
# decode compiles once) instead of its eager ``read_len``-narrowed view (which
# grows each step and would recompile).  Off → eager → the fast narrowed path.
_tls = threading.local()


def is_compiled_decode_tracing() -> bool:
    """Return ``True`` while ``compiled_decode_step`` is tracing the decode graph.

    A StaticCache-aware attention checks this to attend over the full fixed-shape
    ``max_cache_len`` buffer (so the decode compiles once) instead of its eager
    ``read_len``-narrowed view (which grows each step).  See the module docstring.
    """
    return bool(getattr(_tls, "tracing", False))


@final
@dataclass(slots=True)
class _DecodeEntry:
    """One compiled decode executable + the plan to invoke / roll forward.

    The cache buffers are fed PER-CALL (not pinned) and the executable's updated
    buffers are rebound onto ``static_cache`` — a pointer swap, no data copy.  So
    the only per-step write-back cost is a Python rebind, not ``copy_``-ing every
    ``(B,H,max_cache_len,D)`` buffer back (24 dispatches ≈ 0.6 ms on a 12-layer
    model).
    """

    exe: _C_engine.compile.CompiledExecutable
    external_feeds: dict[int, _C_engine.TensorImpl]
    # Per ``exe.input_ids[i]``: 0 → input_ids arg, 1 → cache_position arg,
    # ("buf", slot) → the current cache buffer at flat slot (2*layer + {0:key,
    # 1:value}), None → a pinned param/constant in ``external_feeds``.
    input_source: tuple[object, ...]
    # Number of trailing executable outputs that are updated cache buffers
    # (== 2 * n_layers); they follow the model output at outs[1:].
    n_buffers: int = 0
    n_hits: int = 0
    compile_ms: float = 0.0
    last_run_ms: float = 0.0
    # What it reads besides the call's tensors and the cache buffers: under
    # grad mode one requiring grad sends the call eager (LCD-618).
    reads: TraceReads = TraceReads()
    # Pre-built template of feed ``TensorImpl``s with static feeds already
    # populated, and index tables for dynamic argument / cache-buffer slots so
    # ``_run_decode_entry`` only patches dynamic slots per step.
    feed_template: tuple[_C_engine.TensorImpl | None, ...] = ()
    ids_feed_indices: tuple[int, ...] = ()
    cp_feed_indices: tuple[int, ...] = ()
    key_buf_feeds: tuple[tuple[int, int], ...] = ()
    val_buf_feeds: tuple[tuple[int, int], ...] = ()
    # Outside tensors the call wrote and the batch norm statistics it handed
    # out: the executable's outputs after the cache buffers (LCD-860).
    carried: CarriedWrites = CarriedWrites()
    # Estimated bytes the executable keeps pinned (``retained_bytes_estimate`` of its
    # graph): what :class:`SignatureCache` bounds the step's entries by.
    retained: int = 0


def _needs_gradients(
    arguments: tuple[Tensor, Tensor],
    static_cache: StaticCache,
    cross_cache: DynamicCache | StaticCache | None,
    entry: _DecodeEntry | None,
    adapter: Module,
) -> bool:
    """Whether, grad mode on, the eager step would record an autograd graph.

    It does when a tensor it reads requires grad: an argument, a cache buffer,
    or one the executable reads besides them.  Before the first trace those
    are not known, and the tree's parameters and buffers stand in for them —
    ``adapter`` names ``forward_fn``'s modules.
    """
    if not _C_engine.grad_enabled():
        return False
    cross_bufs = (
        (*cross_cache.key_cache, *cross_cache.value_cache) if cross_cache is not None else ()
    )
    buffers = (*static_cache.key_cache, *static_cache.value_cache, *cross_bufs)
    if any(t.requires_grad for t in (*arguments, *buffers)):
        return True
    if entry is not None:
        return entry.reads.require_grad()
    return tree_requires_grad(adapter)


type _CacheSnapshot = tuple[list[Tensor], list[Tensor], list[int], int]


def _restore_cache(static_cache: StaticCache, snap: _CacheSnapshot) -> None:
    """Undo every cache mutation the trace caused (buffer rebinds + counters),
    so the real run starts from the pre-trace state."""
    orig_key, orig_val, orig_cumlen, orig_seen = snap
    static_cache.key_cache[:] = orig_key
    static_cache.value_cache[:] = orig_val
    static_cache._cumulative_length[:] = orig_cumlen
    static_cache._seen_tokens = orig_seen


def _trace_decode_step(
    forward_fn: Callable[[Tensor, Tensor], Tensor],
    call: tuple[Tensor, Tensor],
    adapter: Module,
    static_cache: StaticCache,
    snap: _CacheSnapshot,
) -> tuple[_C_engine.compile.Tracer, Tensor] | None:
    """Record ``forward_fn(*call)`` under ``recording`` and validate the output."""
    from lucid._tensor.tensor import Tensor
    from lucid.compile._core.buffer_writes import completes_on_raise
    from lucid.compile._core.trace_context import is_tensor_hook_error, recording

    _tls.tracing = True
    try:
        with (
            recording(watch=call, module=adapter, grad_mode=False) as tracer,
            completes_on_raise(tracer, adapter),
        ):
            out = forward_fn(*call)
    except RuntimeError as why:
        _restore_cache(static_cache, snap)
        if not is_tensor_hook_error(why):
            raise
        return None
    finally:
        _tls.tracing = False

    if not tracer.graph.ops or not isinstance(out, Tensor):
        _restore_cache(static_cache, snap)
        refuse(tracer)
        return None
    return tracer, out


def _carry_writes(
    tracer: _C_engine.compile.Tracer, adapter: Module, call: tuple[Tensor, Tensor]
) -> CarriedWrites | None:
    """What the executable must write back besides the cache buffers, or ``None``
    when the step has to run eagerly.

    Puts every outside tensor the trace wrote back to its value from before it:
    the eager call that follows applies them once, as a compiled run would.  The
    slots it rebound go back when the attempt ends without an entry
    (``CompileAttempt.concluded``).  Call with the trace's result held by the
    tracer (``keep_answer``), not by Python: a result made and written in place
    would otherwise count as a tensor the call kept.
    """
    from lucid._dispatch import _unwrap

    held = held_writes(tracer, stands=False)
    carried = carried_writes(tracer, adapter, [_unwrap(t) for t in call], held)
    if held:
        why = str(tracer.graph.unsupported)
        _fallback_notice("rebound-slot" if why.startswith(REBOUND_MARK) else "held-write", why)
        return None
    if isinstance(carried, str):
        _fallback_notice("uncarried-write", carried)
        return None
    return carried


def _collect_cache_write_ids(
    tracer: _C_engine.compile.Tracer,
    out: Tensor,
    static_cache: StaticCache,
    orig_key: list[Tensor],
    orig_val: list[Tensor],
) -> tuple[list[int], dict[int, int]] | None:
    """Collect the output and per-layer cache write trace IDs and buffer slot map."""
    from lucid._dispatch import _unwrap

    out_id = tracer.read_id(_unwrap(out))
    if out_id is None:
        return None
    write_ids: list[int] = [int(out_id)]
    buf_slot: dict[int, int] = {}
    for i in range(len(static_cache.key_cache)):
        for slot_kv, (buf_after, buf_before) in enumerate(
            ((static_cache.key_cache[i], orig_key[i]), (static_cache.value_cache[i], orig_val[i]))
        ):
            wid = tracer.read_id(_unwrap(buf_after))
            if wid is None:
                return None
            write_ids.append(int(wid))
            buf_slot[id(_unwrap(buf_before))] = 2 * i + slot_kv
    return write_ids, buf_slot


def _build_decode_feed_plan(
    exe: _C_engine.compile.CompiledExecutable,
    ext: dict[int, _C_engine.TensorImpl],
    ids_impl: int,
    cp_impl: int,
    buf_slot: dict[int, int],
) -> (
    tuple[
        tuple[object, ...],
        tuple[_C_engine.TensorImpl | None, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[tuple[int, int], ...],
        tuple[tuple[int, int], ...],
    ]
    | None
):
    """Build the static feed template and dynamic feed slot tables for ``exe``."""
    input_source: list[object] = []
    feed_template: list[_C_engine.TensorImpl | None] = []
    ids_feed_indices: list[int] = []
    cp_feed_indices: list[int] = []
    key_buf_feeds: list[tuple[int, int]] = []
    val_buf_feeds: list[tuple[int, int]] = []
    for idx, tid in enumerate(exe.input_ids):
        impl = ext.get(tid)
        if impl is None:
            return None
        iid = id(impl)
        if iid == ids_impl:
            input_source.append(0)
            feed_template.append(None)
            ids_feed_indices.append(idx)
        elif iid == cp_impl:
            input_source.append(1)
            feed_template.append(None)
            cp_feed_indices.append(idx)
        elif iid in buf_slot:
            slot = buf_slot[iid]
            input_source.append(("buf", slot))
            feed_template.append(None)
            layer, kv = divmod(slot, 2)
            (key_buf_feeds if kv == 0 else val_buf_feeds).append((idx, layer))
        else:
            input_source.append(None)
            feed_template.append(impl)
    return (
        tuple(input_source),
        tuple(feed_template),
        tuple(ids_feed_indices),
        tuple(cp_feed_indices),
        tuple(key_buf_feeds),
        tuple(val_buf_feeds),
    )


def _compile_decode_entry(
    forward_fn: Callable[[Tensor, Tensor], Tensor],
    static_cache: StaticCache,
    adapter: Module,
    input_ids: Tensor,
    cache_position: Tensor,
) -> _DecodeEntry | None:
    """Trace + compile one decode step for this signature."""
    from lucid._dispatch import _unwrap
    from lucid.compile._core.attention_probe import maybe_probe_for_graph

    if model_has_cumulative_bn(adapter):
        # Its update needs the batch count on the host: no executable carries it.
        _fallback_notice(
            "batch-norm-cumulative",
            "a BatchNorm with momentum=None (cumulative average) cannot have its "
            "statistics carried by a compiled decode step",
        )
        return None
    t0 = time.perf_counter()
    n_layers = len(static_cache.key_cache)
    snap = (
        list(static_cache.key_cache),
        list(static_cache.value_cache),
        list(static_cache._cumulative_length),
        static_cache._seen_tokens,
    )
    orig_key, orig_val = snap[0], snap[1]
    traced = _trace_decode_step(
        forward_fn, (input_ids, cache_position), adapter, static_cache, snap
    )
    if traced is None:
        return None
    tracer, out = traced
    graph = tracer.graph
    maybe_probe_for_graph(graph)
    ext = tracer.external_feeds

    collected = _collect_cache_write_ids(tracer, out, static_cache, orig_key, orig_val)
    tracer.keep_answer([_unwrap(out)])
    del traced, out
    _restore_cache(static_cache, snap)
    carried = _carry_writes(tracer, adapter, (input_ids, cache_position))
    if collected is None or carried is None or declines_for_strict_index(graph):
        return None
    write_ids, buf_slot = collected

    try:
        exe = _C_engine.compile.compile_or_cached(
            graph, dict(ext), False, [], [*write_ids, *carried.out_ids]
        )
    except RuntimeError:  # an op with no emitter: this step runs eagerly
        exe = None
    if exe is None:
        return None

    plan = _build_decode_feed_plan(
        exe, ext, id(_unwrap(input_ids)), id(_unwrap(cache_position)), buf_slot
    )
    if plan is None:
        return None
    (
        input_source,
        feed_template,
        ids_feed_indices,
        cp_feed_indices,
        key_buf_feeds,
        val_buf_feeds,
    ) = plan

    return _DecodeEntry(
        exe=exe,
        external_feeds=dict(ext),
        input_source=input_source,
        n_buffers=2 * n_layers,
        compile_ms=(time.perf_counter() - t0) * 1000.0,
        reads=TraceReads.of(tracer, exe.input_ids, list(input_source)),
        carried=carried,
        feed_template=feed_template,
        ids_feed_indices=ids_feed_indices,
        cp_feed_indices=cp_feed_indices,
        key_buf_feeds=key_buf_feeds,
        val_buf_feeds=val_buf_feeds,
        retained=_C_engine.compile.retained_bytes_estimate(graph),
    )


def _run_decode_entry(
    entry: _DecodeEntry, static_cache: StaticCache, input_ids: Tensor, cache_position: Tensor
) -> Tensor:
    """Run one cached decode step + roll the cache forward (rebind, no copy)."""
    from lucid._dispatch import _unwrap, _wrap

    ids_impl, cp_impl = _unwrap(input_ids), _unwrap(cache_position)
    key_cache = static_cache.key_cache
    val_cache = static_cache.value_cache
    feed_impls = list(entry.feed_template)
    for idx in entry.ids_feed_indices:
        feed_impls[idx] = ids_impl
    for idx in entry.cp_feed_indices:
        feed_impls[idx] = cp_impl
    for idx, layer in entry.key_buf_feeds:
        feed_impls[idx] = key_cache[layer]._impl
    for idx, layer in entry.val_buf_feeds:
        feed_impls[idx] = val_cache[layer]._impl
    feeds = [impl for impl in feed_impls if impl is not None]
    if len(feeds) != len(feed_impls):
        raise RuntimeError("compiled_decode_step: a feed slot was left unfilled")

    t0 = time.perf_counter()
    outs = _C_engine.compile.run_executable(entry.exe, feeds)
    entry.last_run_ms = (time.perf_counter() - t0) * 1000.0
    entry.n_hits += 1

    n_expected = 1 + entry.n_buffers
    if len(outs) != n_expected + len(entry.carried):
        raise RuntimeError(
            f"compiled_decode_step: executable returned {len(outs)} outputs, "
            f"expected {n_expected + len(entry.carried)} (1 output + {entry.n_buffers} cache "
            f"buffers + {len(entry.carried)} batch norm statistics and outside writes)"
        )
    entry.carried.apply(outs[n_expected:])
    n_layers = entry.n_buffers // 2
    for layer in range(n_layers):
        base = 1 + 2 * layer
        key_cache[layer] = _wrap(outs[base])
        val_cache[layer] = _wrap(outs[base + 1])
    t_new = int(input_ids.shape[1])
    cum_len = static_cache._cumulative_length
    for layer in range(len(cum_len)):
        cum_len[layer] += t_new
    static_cache._seen_tokens += t_new
    return _wrap(outs[0])


def _unwrap_decode_caches(
    static_cache: StaticCache | EncoderDecoderCache,
) -> tuple[StaticCache, DynamicCache | StaticCache | None]:
    """Extract ``(self_attention_cache, cross_attention_cache)`` for compiled decode."""
    from lucid.utils.cache import EncoderDecoderCache, StaticCache

    if isinstance(static_cache, EncoderDecoderCache):
        self_cache = static_cache.self_attention_cache
        cross_cache: DynamicCache | StaticCache | None = static_cache.cross_attention_cache
    else:
        self_cache = static_cache
        cross_cache = None
    if not isinstance(self_cache, StaticCache):
        raise TypeError(
            "compiled_decode_step requires a StaticCache or an EncoderDecoderCache "
            f"whose self_attention_cache is a StaticCache, got {type(self_cache).__name__}"
        )
    return self_cache, cross_cache


def _drop_entry(
    cache: SignatureCache[CacheKey, _DecodeEntry], eager_sigs: set[CacheKey], key: CacheKey | None
) -> None:
    """Forget ``key``'s executable and answer its signature eagerly from now on."""
    if key is not None:
        cache.pop(key, None)
        eager_sigs.add(key)


def _eagerly(
    forward_fn: Callable[[Tensor, Tensor], Tensor], input_ids: Tensor, cache_position: Tensor
) -> Tensor:
    """The step's forward, run eagerly: what a refused trace put back is written once."""
    with eager_rerun():
        return forward_fn(input_ids, cache_position)


def compiled_decode_step(
    forward_fn: Callable[[Tensor, Tensor], Tensor], static_cache: StaticCache | EncoderDecoderCache
) -> Callable[[Tensor, Tensor], Tensor]:
    """Return a ``step(input_ids, cache_position)`` running one compiled decode.

    Parameters
    ----------
    forward_fn : callable
        ``forward_fn(input_ids, cache_position) -> output`` — one decode forward
        that reads/writes ``static_cache`` internally (e.g. a model's
        single-token path).  Must return a single Tensor (the decode logits /
        hidden state).
    static_cache : StaticCache or EncoderDecoderCache
        The cache whose per-layer self-attention buffers ``forward_fn`` writes
        via :func:`lucid.index_copy`.  Its buffers are rolled forward in place.

    Returns
    -------
    callable
        ``step(input_ids, cache_position) -> Tensor``.  ``input_ids`` is the new
        token(s); ``cache_position`` is a fixed-shape ``(T,)`` int64 Tensor of
        absolute write indices.  On a signature miss it (re)traces + compiles;
        otherwise it is a pure run + buffer write-back.  Falls back to a plain
        eager ``forward_fn`` call if the decode graph cannot be compiled, and
        under grad mode when the step needs gradients (see the module notes).
    """
    from lucid.compile import _CallableModule
    from lucid.compile._core.signature import ParamFingerprint
    from lucid.compile._core.trace_context import compile_attempt

    self_cache, cross_cache = _unwrap_decode_caches(static_cache)

    cache: SignatureCache[Any, _DecodeEntry] = SignatureCache()
    eager_sigs: set[Any] = set()
    adapter = _CallableModule(forward_fn)  # names forward_fn's modules
    fingerprint = ParamFingerprint(adapter, cache.clear)

    def step(input_ids: Tensor, cache_position: Tensor) -> Tensor:
        """Run one compiled decode step (or eager fallback)."""
        if len(self_cache.key_cache) == 0:
            return forward_fn(input_ids, cache_position)

        try:  # ``key_of`` drops what read replaced tensors
            raw_key = fingerprint.key_of((input_ids, cache_position), {}, dynamic=False)
            key = replace(raw_key, grad_mode=False) if raw_key.grad_mode else raw_key
        except (TypeError, AttributeError):
            key = None

        if key is not None and key in eager_sigs:
            return forward_fn(input_ids, cache_position)

        call = (input_ids, cache_position)
        entry = cache.lookup(key) if key is not None else None
        undo = no_undo
        if entry is None and not _needs_gradients(call, self_cache, cross_cache, None, adapter):
            with compile_attempt() as attempt:
                before = fingerprint.outside_slots(call)
                entry = _compile_decode_entry(
                    forward_fn, self_cache, adapter, input_ids, cache_position
                )
                attempt.concluded(entry)
            undo = attempt.undo
            fingerprint.settle(() if entry is None else entry.reads.fed, before)
            if key is not None:
                key = fingerprint.rekey(key, call, {})
                if entry is None:
                    eager_sigs.add(key)
                else:
                    cache[key] = entry
        if entry is None or _needs_gradients(call, self_cache, cross_cache, entry, adapter):
            undo()  # an entry made now, the call run eagerly over its trace's writes
            with eager_rerun():  # what a refused trace put back, written once
                return forward_fn(input_ids, cache_position)
        return run_or_answer_eagerly(
            lambda: _run_decode_entry(entry, self_cache, input_ids, cache_position),
            warm=entry.n_hits > 0,
            drop=lambda: _drop_entry(cache, eager_sigs, key),
            eagerly=lambda: _eagerly(forward_fn, input_ids, cache_position),
            undo=undo,
        )

    step.cache = cache  # type: ignore[attr-defined]
    return step
