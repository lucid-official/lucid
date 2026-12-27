"""
lucid.compile._core.outer_state — what a traced call reads that no argument hands it.

A compiled call runs no Python, so every plain value the forward or the loss read
from outside at its trace is baked into the executable.  :class:`OuterState`
records which of the caller's functions a trace runs
(:mod:`~lucid.compile._core.recorder`), takes the chains of names each of them
reads (:mod:`~lucid.compile._core.outer_reads`) and puts what those hold into the
call's key (:attr:`~lucid.compile._core.signature.CacheKey.outer_state`).  A
branch the trace did not take depends on a value it did read, so another value
there is another key and another trace.

What the model's own walk already keys (the plain attributes, parameters, buffers
and children of its modules) is not read again.  A module met outside the tree is
keyed by its whole state.

A value the traced call writes and reads (a counter, a list it appends to) cannot
be replayed: the trace is refused and the value put back, as for a rebound tensor
slot (:mod:`~lucid.compile._core.rebound_slots`, which drives the
:class:`OuterWatch`).  Written by a second traced call, it leaves the wrapper
eager.  So does a value that cannot be keyed (:class:`~.outer_values.Over`), and
a wrapper keeps at most :data:`MAX_STATES` distinct sets of values: a call with
another runs eagerly.  Each of these warns once per wrapper.
"""

import builtins
import gc
import inspect
import itertools
import os
import sys
import threading
import warnings
import weakref
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from types import CellType, CodeType, FrameType, FunctionType, ModuleType
from typing import final

from lucid._C import engine as _C_engine
from lucid._tensor.tensor import Tensor
from lucid._runtime._tree_version import _tree_version
from lucid.compile._core import recorder
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.compile._core.module_state import StateContract
from lucid.compile._core.outer_reads import Hop, Read, Unreadable, reads_of
from lucid.compile._core.outer_values import (
    ABSENT,
    Followed,
    Held,
    Over,
    Signer,
    Whole,
    plain_object,
    quick_sign,
    tensors_only,
    walk,
)
from lucid.nn.module import Module

__all__ = ["EAGER", "MAX_STATES", "OuterState", "OuterWatch"]

#: Distinct sets of outside values one wrapper compiles for.
MAX_STATES = 8
#: The state of a call that runs eagerly for what it reads outside.
EAGER: tuple[object, ...] = ("eager",)

# Chains one wrapper follows, and sets of chains it has keyed by.
_MAX_CHAINS = 512
_MAX_TOKENS = 64

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MUTABLE = (dict, list, set)
_UNCONSTRUCTED = frozenset({"__init__", "__post_init__", "__new__"})

# Where a chain starts: ``(kind, holder, name)``.  "global": the namespace and
# the name.  "cell": the cell.  "object": a weak reference.  "module": its name.
type _Root = tuple[str, object, str]
type _Verdict = Callable[[object, object, set[int]], str | None]


@dataclass(slots=True, eq=False)
class _Chain:
    """One chain the wrapper follows."""

    uid: int
    root: _Root
    hops: tuple[Hop, ...]
    whole: bool
    #: Only written: watched, and no part of the key.
    stored: bool
    #: Handed to a function by name: what no parameter records is read here.
    handed: bool
    #: For a cell: its function, whose death ends the chain.
    owner: weakref.ref[FunctionType] | None
    #: The wrapped callable's own cell or global: a tensor there is checked by
    #: identity (:class:`~.signature.ParamFingerprint`), not keyed.
    own: bool = False

    def start(self) -> object:
        """What the root holds now."""
        kind, holder, name = self.root
        if kind == "global":
            assert isinstance(holder, dict)
            return holder.get(name, ABSENT)
        if kind == "cell":
            assert isinstance(holder, CellType)
            try:
                return holder.cell_contents
            except ValueError:
                return ABSENT
        if kind == "module":
            return sys.modules.get(name, ABSENT)
        assert isinstance(holder, (weakref.ref, Held))
        found: object = holder()
        return ABSENT if found is None else found

    def dead(self) -> bool:
        kind, holder, _ = self.root
        if self.owner is not None and self.owner() is None:
            # The function is gone; the variable may not be: one the call made
            # a function over is still the enclosing function's.
            if not _closed_over(holder):
                return True
            self.owner = None
        return kind == "object" and isinstance(holder, weakref.ref) and holder() is None

    def label(self) -> str:
        kind, holder, name = self.root
        if kind == "object":
            assert isinstance(holder, (weakref.ref, Held))
            found: object = holder()
            words = (found.__name__ if isinstance(found, type) else type(found).__name__) or name
        else:
            words = f"{'closure cell' if kind == 'cell' else kind} {name!r}"
        for step, key in self.hops:
            words += f".{key}" if step == "attr" else f"[{key!r}]" if step == "item" else " len"
        return words


@dataclass(slots=True)
class _Snap:
    """What one chain held before the call ran the code that reads it."""

    chain: _Chain
    value: object
    signature: object
    #: Puts back what the chain leads to and through, or does nothing.
    undo: Callable[[], None]


def _nothing() -> None:
    return None


def _refill(value: object) -> Callable[[], None]:
    """What puts a mutable container back as it is now."""
    if isinstance(value, dict):
        kept_dict = dict(value)

        def refill_dict() -> None:
            value.clear()
            value.update(kept_dict)

        return refill_dict
    if isinstance(value, list):
        kept_list = list(value)

        def refill_list() -> None:
            value[:] = kept_list

        return refill_list
    if isinstance(value, set):
        kept_set = set(value)

        def refill_set() -> None:
            value.clear()
            value.update(kept_set)

        return refill_set
    attrs = getattr(value, "__dict__", None)
    if isinstance(attrs, dict) and not isinstance(value, (type, ModuleType, FunctionType, Module)):
        return _refill(attrs)
    return _nothing


def _slot(chain: _Chain, holder: object, value: object) -> Callable[[], None]:
    """What puts the last step of ``chain`` back to ``value``."""
    if not chain.hops:
        kind, space, name = chain.root
        if kind == "global" and isinstance(space, dict):
            return partial(_put_item, space, name, value)
        return partial(_put_cell, space, value) if kind == "cell" else _nothing
    step, key = chain.hops[-1]
    if step != "attr" or holder is None or isinstance(holder, (*_MUTABLE, Tensor)):
        return _nothing
    own = vars(holder) if hasattr(holder, "__dict__") else None
    if own is None:
        return partial(_put_attr, holder, str(key), value)
    if isinstance(holder, type):
        return partial(_put_attr, holder, str(key), own.get(str(key), ABSENT))
    return partial(_put_item, own, str(key), own.get(str(key), ABSENT))


def _put_item(space: object, name: str, value: object) -> None:
    assert isinstance(space, dict)
    if value is ABSENT:
        space.pop(name, None)
    else:
        space[name] = value


def _put_cell(cell: object, value: object) -> None:
    if value is not ABSENT:
        assert isinstance(cell, CellType)
        cell.cell_contents = value


def _put_attr(holder: object, name: str, value: object) -> None:
    if value is ABSENT:
        if name in getattr(holder, "__dict__", ()):
            delattr(holder, name)
    elif getattr(holder, name, ABSENT) is not value:
        setattr(holder, name, value)


@final
class OuterState:
    """The plain values one compiled wrapper's call reads from outside.

    Parameters
    ----------
    losses : tuple of callable, optional
        Functions traced with the forward: a step's ``loss_fn``.
    """

    def __init__(self, losses: tuple[object, ...] = ()) -> None:
        self.losses = losses
        self.signer = Signer()
        self._chains: dict[tuple[object, ...], _Chain] = {}
        self._keyed: tuple[_Chain, ...] = ()
        #: Stands for the chains keyed by, in the key.
        self._token = -1
        self._tokens: dict[tuple[int, ...], int] = {}
        self._uid = itertools.count()
        # The states executables were stored under.
        self._seen: dict[tuple[object, ...], None] = {}
        self._writes: dict[int, int] = {}
        self._eager = False
        #: A call was refused for want of room among the states.
        self._spent = False
        #: What this wrapper has announced.
        self.warned: set[str] = set()
        self._tree_version = -1
        self._rooted: object = ABSENT
        #: What the chains the last traced call changed held before it ran,
        #: and whether tensors were all it changed.
        self._before: dict[int, object] = {}
        self._built = False
        # A state with tensors a traced call built, and the one it was before.
        self._carried: dict[tuple[object, ...], tuple[object, ...]] = {}
        self._watches: weakref.WeakSet[OuterWatch] = weakref.WeakSet()
        self._lock = threading.RLock()

    # ── The key ──────────────────────────────────────────────────

    def state(
        self,
        fn: object,
        modules: Callable[[], list[Module]],
        *,
        traced: bool = False,
    ) -> tuple[object, ...]:
        """What the chains hold now, for the key.

        Parameters
        ----------
        fn : object or None
            The wrapped callable, or ``None`` for a module.
        modules : callable
            Returns the modules of the tree; asked only after it changed.
        traced : bool, keyword-only, optional
            The key is that of the call just traced: what it wrote counts as it
            was before the call.  A state that differs in tensors the call built
            (a table filled on its first run) is from then on the same key, the
            tensors being checked by identity.

        Returns
        -------
        tuple
            Empty when the code reads nothing outside; :data:`EAGER` when the
            call is to run eagerly.
        """
        if self._eager:
            return EAGER
        if _tree_version() != self._tree_version or fn is not self._rooted:
            self._take_roots(fn, modules())
        if not self._keyed:
            why = recorder.unavailable()
            return () if why is None else self._give_up(why)
        self.signer.begin()
        state = self._current_state(traced)
        if traced and self._before and state is not EAGER:
            before = self._read_state(self._before)
            if self._built and before != state:
                if len(self._carried) >= _MAX_TOKENS:
                    self._carried.clear()
                self._carried[state] = before
            state = before
        state = self._carried.get(state, state)
        if state is not EAGER and state not in self._seen and len(self._seen) >= MAX_STATES:
            self._spent = True
            self.signer.give_back()
            self._warn(
                "budget",
                f"{self._changed(state)} keeps changing: {MAX_STATES} distinct values were "
                "compiled for and a new one is not; pass it as an argument, or keep it in a "
                "tensor or a module attribute",
            )
            return EAGER
        return state

    def _sweep(self) -> bool:
        """Let go of the objects only this record still holds, asked when another
        object that takes no weak reference is met; whether a chain went."""
        roots = [c.root[1] for c in self._chains.values()]
        gone = self.signer.sweep(Counter(id(h.value) for h in roots if isinstance(h, Held)))
        del roots
        stale = [
            ident
            for ident, chain in self._chains.items()
            if isinstance(holder := chain.root[1], Held) and id(holder.value) in gone
        ]
        for ident in stale:
            del self._chains[ident]
        if stale:
            self._renew()
        return bool(stale)

    def _current_state(self, traced: bool) -> tuple[object, ...]:
        """What the chains hold now; an object met for the first time lets go of
        the held ones that are gone, which a traced call's records still keep."""
        state = self._read_state({})
        if not (traced or self._spent) and self.signer.fresh and self._sweep():
            return self._read_state({})
        return state

    def admit(self, state: tuple[object, ...]) -> tuple[object, ...]:
        """Count ``state`` among the :data:`MAX_STATES` an executable is kept for."""
        if state and state != EAGER:
            if state not in self._seen and len(self._seen) >= MAX_STATES:
                return EAGER
            self._seen[state] = None
        return state

    def _read_state(self, before: dict[int, object]) -> tuple[object, ...]:
        if any(chain.dead() for chain in self._keyed):
            self._prune()
        sigs: list[object] = [self._token]
        for chain in self._keyed:
            if chain.uid in before:
                sigs.append(before[chain.uid])
                continue
            # Most are a number an object or a dict holds: told in one look.
            quick = quick_sign(chain.start(), chain.hops)
            if quick is not None:
                sigs.append(quick)
                continue
            try:
                sigs.append(self.signature(chain)[2])
            except Over as why:
                return self._give_up(
                    f"{chain.label()} cannot be keyed ({why}); pass what the call needs of "
                    "it as an argument"
                )
        return tuple(sigs) if self._keyed else ()

    def signature(self, chain: _Chain) -> tuple[object, object, object]:
        """``(holder, value, signature)`` of ``chain`` now.

        Raises
        ------
        Over
            What it reaches cannot be keyed.
        """
        holder, value, receiver = walk(chain.start(), chain.hops)
        sign = self.signer.sign
        signed: object
        if isinstance(value, Followed):
            signed = "object", self.signer.serial(value.value)
        elif isinstance(value, Tensor) and chain.own and not chain.hops:
            signed = "tensor"
        elif chain.whole or isinstance(value, Whole):
            signed = sign(value)
        else:
            signed = self._signed_in_part(chain, value)
        if receiver is not None and not isinstance(receiver, (Module, tuple, frozenset)):
            signed = (signed, self.signer.serial(receiver))
        return holder, value, signed

    def _signed_in_part(self, chain: _Chain, value: object) -> object:
        """The signature of a value the chain does not read all of: passed on, or
        kept in a local, and read by chains of their own.  A value handed to a
        function whose parameters record nothing of it is read here."""
        if chain.handed and not _recorded_as_parameter(value):
            return self.signer.sign(value)
        if isinstance(value, _MUTABLE):
            return type(value).__name__
        if plain_object(value):
            return "object", self.signer.serial(value)
        return self.signer.sign(value)

    def _changed(self, state: tuple[object, ...]) -> str:
        """The first chain that holds what no stored state had."""
        for i, chain in enumerate(self._keyed, start=1):
            stored = {seen[i] for seen in self._seen if len(seen) > i}
            if i < len(state) and state[i] not in stored:
                return chain.label()
        return "a value read from outside"

    def _warn(self, what: str, detail: str) -> None:
        if os.environ.get("LUCID_COMPILE_VERBOSE") == "1":
            print(f"[compile] eager fallback: {detail}", file=sys.stderr)
        elif what not in self.warned:
            self.warned.add(what)
            warnings.warn(
                f"lucid.compile: {detail}; running eagerly. The result is correct",
                CompileFallbackWarning,
                stacklevel=2,
                skip_file_prefixes=(_HERE,),
            )

    def _give_up(self, why: str) -> tuple[object, ...]:
        """Leave the wrapper eager from here on, keeping nothing."""
        self._eager = True
        self._warn("eager", why)
        self._chains.clear()
        self._keyed = ()
        self._seen.clear()
        self._carried.clear()
        self._before = {}
        self.signer.clear()
        return EAGER

    # ── The chains ───────────────────────────────────────────────

    def _take_roots(self, fn: object, modules: list[Module]) -> None:
        """The tree as it is now, and what is read whatever the code does."""
        self._tree_version = _tree_version()
        self.signer.tree = frozenset(id(module) for module in modules)
        if fn is self._rooted:
            return
        self._rooted = fn
        for root in (fn, *self.losses):
            if isinstance(root, (Module, partial)) or (
                isinstance(root, FunctionType)
                and (root.__defaults__, root.__kwdefaults__) != (None, None)
            ):
                if root is fn and isinstance(root, Module):
                    continue
                chain = self._chain(("object", weakref.ref(root), type(root).__name__), ())
                if chain is not None:
                    chain.whole, chain.stored = True, False
        self._renew()

    def chains_of(
        self, read: Read, code: CodeType, frame: FrameType, born: dict[int, object]
    ) -> list[_Chain]:
        """The chains ``read`` stands for in the function running in ``frame``.

        Parameters
        ----------
        read : Read
            What the function's bytecode reads.
        code : types.CodeType
            The function's code.
        frame : types.FrameType
            Its frame, as it starts.
        born : dict
            The objects the traced call constructed, by ``id``.

        Returns
        -------
        list of _Chain
            Empty for what is not outside state.
        """
        if not read.whole and not all(_takes_by_name(kind, name, frame) for kind, name in read.callees):  # fmt: skip
            # Handed to what is not recorded: all of it may be read there.
            read = replace(read, whole=True)
        if read.kind == "global":
            space = frame.f_globals
            if read.name not in space and hasattr(builtins, read.name):
                return []
            return self._add(("global", space, read.name), read)
        if read.kind == "module":
            return self._add(("module", None, read.name), read)
        value = frame.f_locals.get(read.name, ABSENT)
        if read.kind == "param":
            if code.co_varnames[:1] == (read.name,) and code.co_name in _UNCONSTRUCTED:
                return []
            return [] if id(value) in born else self._on_object(value, read)
        found: list[_Chain] = []
        for function in _functions_of(code, frame):
            cells = dict(zip(code.co_freevars, function.__closure__ or (), strict=False))
            own = function is self._rooted
            cell = cells.get(read.name)
            if cell is not None:
                found += self._add(("cell", cell, read.name), read, owner=function, own=own)
        return found

    def _on_object(self, value: object, read: Read) -> list[_Chain]:
        """The chain ``read`` starts at a parameter that holds a user's object."""
        if not _recorded_as_parameter(value):
            return []
        kept = weakref.ref(value) if type(value).__weakrefoffset__ else Held(value)
        return self._add(("object", kept, read.name), read)

    def _add(
        self,
        root: _Root,
        read: Read,
        *,
        owner: FunctionType | None = None,
        own: bool = False,
    ) -> list[_Chain]:
        kind, holder, name = root
        hops = read.hops
        value = _Chain(0, root, (), False, False, False, None).start()
        if kind in ("global", "module") and _library_value(value, hops):
            return []
        if isinstance(value, Module):
            followed = self._through_modules(value, root, hops)
            if followed is None:
                return []
            root, hops = followed
        fn = self._rooted
        own = own or (
            kind == "global"
            and isinstance(fn, FunctionType)
            and holder is fn.__globals__
            and name in fn.__code__.co_names
        )
        chain = self._chain(root, hops, owner=owner, own=own)
        if chain is None:
            return []
        chain.whole = chain.whole or read.whole
        chain.stored = chain.stored and read.stored
        chain.handed = chain.handed or bool(read.callees)
        return [chain]

    def _through_modules(
        self, module: Module, root: _Root, hops: tuple[Hop, ...]
    ) -> tuple[_Root, tuple[Hop, ...]] | None:
        """The chain from the last module ``hops`` leads through, or ``None``
        when the walk over the modules keys what it reads."""
        while hops and hops[0][0] == "attr":
            name = str(hops[0][1])
            attrs = vars(module)
            child = attrs.get("_modules", {}).get(name, attrs.get(name))
            if not isinstance(child, Module):
                break
            module, hops = child, hops[1:]
            root = ("object", weakref.ref(module), name)
        if not hops:
            # A module of the tree used as it is; another is keyed by its state.
            return None if id(module) in self.signer.tree else (root, hops)
        if hops[0][0] != "attr":
            return root, hops
        return self._on_attribute(module, str(hops[0][1]), root, hops)

    def _on_attribute(
        self, module: Module, name: str, root: _Root, hops: tuple[Hop, ...]
    ) -> tuple[_Root, tuple[Hop, ...]] | None:
        attrs = vars(module)
        registered = name in attrs.get("_parameters", {}) or name in attrs.get("_buffers", {})
        if name not in attrs and not registered:
            # The class's: one chain for every instance of it.  A method or a
            # property runs, and is recorded then.
            cls = type(module)
            raw = next((vars(c)[name] for c in cls.__mro__ if name in vars(c)), ABSENT)
            if (
                raw is ABSENT
                or hasattr(raw, "__get__")
                or recorder.is_library_module(cls.__module__)
            ):
                return None
            return ("object", weakref.ref(cls), cls.__name__), hops
        value = attrs.get(name)
        # The walk over the tree keys it, or checks it by identity, all of it.
        covered = (
            registered or isinstance(value, Tensor) or StateContract.value_sig(value) is not None
        )
        return None if covered and id(module) in self.signer.tree else (root, hops)

    def _chain(
        self,
        root: _Root,
        hops: tuple[Hop, ...],
        *,
        owner: FunctionType | None = None,
        own: bool = False,
    ) -> _Chain | None:
        """The one chain from ``root`` along ``hops``; a new one is only written
        until a read says otherwise."""
        kind, holder, name = root
        if kind == "object":
            assert isinstance(holder, (weakref.ref, Held))
            ident: tuple[object, ...] = (kind, self.signer.serial(holder()), hops)
        else:
            ident = (kind, id(holder), name, hops)
        chain = self._chains.get(ident)
        if chain is None:
            if len(self._chains) >= _MAX_CHAINS:
                self._give_up(f"the call reads more than {_MAX_CHAINS} values from outside")
                return None
            ref = None if owner is None else weakref.ref(owner)
            chain = _Chain(next(self._uid), root, hops, False, True, False, ref, own)
            self._chains[ident] = chain
        return chain

    def _prune(self) -> None:
        for ident, chain in list(self._chains.items()):
            if chain.dead():
                del self._chains[ident]
        self._renew()

    def _renew(self) -> None:
        """The chains keyed by, and the token that stands for them."""
        self._keyed = tuple(c for c in self._chains.values() if not c.stored)
        ids = tuple(c.uid for c in self._keyed)
        self._token = self._tokens.setdefault(ids, len(self._tokens))
        if len(self._tokens) > _MAX_TOKENS:
            self._give_up("what the call reads from outside keeps changing")

    # ── One traced call ──────────────────────────────────────────

    def watch(self) -> OuterWatch | None:
        """A record for one traced call, or ``None`` once the wrapper is eager."""
        if self._eager:
            return None
        watch = OuterWatch(self)
        self._watches.add(watch)
        return watch

    def noted(self, snap: _Snap) -> None:
        """Hand ``snap`` to every record still held, the first one kept."""
        for watch in tuple(self._watches):
            watch.snaps.setdefault(snap.chain.uid, snap)

    def closed(self, before: dict[int, object], *, built: bool) -> None:
        """A traced call ended: take in what it was found to read and change."""
        with self._lock:
            self._before, self._built = before, built
            if not self._eager:
                self._prune()

    def wrote(self, chain: _Chain) -> None:
        """Count a traced call that wrote ``chain``; a second ends compiling."""
        self._writes[chain.uid] = self._writes.get(chain.uid, 0) + 1
        if self._writes[chain.uid] > 1:
            self._give_up(
                f"the call writes {chain.label()}, which it also reads: a compiled call "
                "runs no Python; return the value instead, or keep it in a tensor"
            )


def _recorded_as_parameter(value: object) -> bool:
    """Whether the chains a function reads of ``value``, taken as a parameter,
    are followed.  A tensor, a built-in container, a library object and
    ``None`` in place of nothing are not: who hands one over reads it."""
    if value is ABSENT or isinstance(value, (Tensor, *_MUTABLE, tuple, frozenset)):
        return False
    cls = value if isinstance(value, type) else type(value)
    return isinstance(value, Module) or not recorder.is_library_module(cls.__module__)


def _takes_by_name(kind: str, name: str, frame: FrameType) -> bool:
    """Whether what ``frame`` calls by ``name`` is a function of the caller's
    that names every parameter: what ``*args`` and ``**kwargs`` collect is in a
    tuple or a dict of the call's own, which no chain starts at."""
    space = frame.f_globals if kind == "global" else frame.f_locals
    called = space.get(name)
    if not isinstance(called, FunctionType) or recorder.is_library_module(called.__module__):
        return False
    return not called.__code__.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)


def _closed_over(cell: object) -> bool:
    """Whether a function that is alive closes over ``cell``."""
    return any(
        isinstance(held, tuple)
        and any(
            isinstance(f, FunctionType) and f.__closure__ is held for f in gc.get_referrers(held)
        )
        for held in gc.get_referrers(cell)
    )


def _library_value(value: object, hops: tuple[Hop, ...]) -> bool:
    """Whether a chain from ``value`` reads a library, which is not followed."""
    if isinstance(value, ModuleType):
        if not recorder.is_library_module(value.__name__):
            return False
        # The process's environment is the one library value that is a setting.
        return not (value.__name__ == "os" and hops[:1] == (("attr", "environ"),))
    if isinstance(value, (type, FunctionType)):
        return recorder.is_library_module(value.__module__)
    return type(value).__name__ == "builtin_function_or_method"


def _functions_of(code: CodeType, frame: FrameType) -> list[FunctionType]:
    """The functions that could be running ``code`` in ``frame``.

    A factory makes many functions over one code object; the one running is
    the one whose cells hold what the frame's free variables do.
    """
    local = frame.f_locals
    held = [local.get(name, ABSENT) for name in code.co_freevars]
    return [
        f
        for f in gc.get_referrers(code)
        if isinstance(f, FunctionType)
        and f.__code__ is code
        and f.__globals__ is frame.f_globals
        and all(_content(c) is v for c, v in zip(f.__closure__ or (), held, strict=True))
    ]


def _content(cell: CellType) -> object:
    try:
        return cell.cell_contents
    except ValueError:
        return ABSENT


@final
class OuterWatch:
    """What one traced call read, as it was before the code that read it ran.

    It is told of each function of the caller's that starts while it records
    (:class:`~.recorder.Observer`) and keeps the value of each chain that
    function reads, to judge and put back what the call wrote.

    Parameters
    ----------
    owner : OuterState
        The wrapper's record of chains.
    """

    def __init__(self, owner: OuterState) -> None:
        self._owner = owner
        self.snaps: dict[int, _Snap] = {}
        self._met: set[tuple[int, ...]] = set()
        self._counted: set[int] = set()
        self._thread = 0
        #: Objects the traced call constructed, held so their addresses stay.
        self._born: dict[int, object] = {}

    @property
    def said(self) -> set[str]:
        """What the wrapper has announced."""
        return self._owner.warned

    def start(self) -> None:
        """Record what runs on this thread from now on."""
        self._thread = threading.get_ident()
        recorder.start(self)

    def close(self) -> None:
        """Stop recording; a second call does nothing."""
        recorder.stop(self)
        self._born.clear()
        before: dict[int, object] = {}
        built = True
        for uid, snap in self.snaps.items():
            if snap.chain.dead():
                continue
            now = self._now(snap)
            if now is ABSENT or now != snap.signature:
                before[uid] = snap.signature
                built = built and now is not ABSENT and tensors_only(snap.signature, now)
        self._owner.closed(before, built=built)

    def _now(self, snap: _Snap) -> object:
        """What ``snap``'s chain signs as now; ``ABSENT`` when it no longer can."""
        try:
            return self._owner.signature(snap.chain)[2]
        except Over:
            return ABSENT

    def saw(self, code: CodeType, frame: FrameType) -> None:
        """A function of the caller's started: look at what it reads."""
        if code.co_name in _UNCONSTRUCTED and code.co_name != "__new__" and code.co_argcount:
            # What the call constructs is not outside state.
            made = frame.f_locals.get(code.co_varnames[0])
            self._born[id(made)] = made
        try:
            reads = reads_of(code)
        except Unreadable as why:
            self._owner._give_up(str(why))
            return
        if not reads or self._owner._eager:
            return
        # What runs on the trace's own thread with no tracer installed is not the
        # traced call: a hook around the compile, whose values are in no graph.
        if threading.get_ident() == self._thread and _C_engine.compile.current_tracer() is None:
            return
        # A thread the call started is recorded beside the trace's own.
        with self._owner._lock:
            try:
                self._record(code, frame, reads)
            except (ArithmeticError, AttributeError, LookupError, RuntimeError, TypeError, ValueError) as why:  # fmt: skip
                # What raises here would raise in the caller's own function.
                self._owner._give_up(
                    f"what {code.co_qualname} reads could not be recorded "
                    f"({type(why).__name__}: {why})"
                )

    def _record(self, code: CodeType, frame: FrameType, reads: tuple[Read, ...]) -> None:
        names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        local = frame.f_locals
        met = (id(code), *(id(local.get(n)) for n in (*names, *code.co_freevars)))
        if met in self._met:
            return
        self._met.add(met)
        for read in reads:
            for chain in self._owner.chains_of(read, code, frame, self._born):
                self._look(chain)
        self._owner._renew()

    def _look(self, chain: _Chain) -> None:
        if chain.uid in self.snaps:
            return
        try:
            holder, value, signature = self._owner.signature(chain)
        except Over as why:
            self._owner._give_up(f"{chain.label()} cannot be keyed ({why})")
            return
        inner = value.value if isinstance(value, (Followed, Whole)) else value
        undos = (_slot(chain, holder, inner), _refill(holder), _refill(inner))

        def undo() -> None:
            for each in undos:
                each()

        self._owner.noted(_Snap(chain, inner, signature, undo))

    def written(self, fed: set[int], verdict: _Verdict) -> list[str]:
        """What the call traced since the last look wrote that a replay would not.

        Parameters
        ----------
        fed : set of int
            ``id`` of every tensor the trace was fed from outside.
        verdict : callable
            Why a slot that held a tensor, or holds one now, is a rebinding a
            compiled run would get wrong, ``None`` when it is not.

        Returns
        -------
        list of str
            One sentence for each chain written.
        """
        why: list[str] = []
        for uid, snap in list(self.snaps.items()):
            # A value the code only assigns is no input of the graph: compiling
            # is not given up for it, as for any other side effect of Python.
            if snap.chain.stored or snap.chain.dead():
                continue
            found = self._judge(snap, fed, verdict)
            if found is None:
                continue
            why.append(snap.chain.label() + found)
            if uid not in self._counted:
                self._counted.add(uid)
                self._owner.wrote(snap.chain)
        return why

    def _judge(self, snap: _Snap, fed: set[int], verdict: _Verdict) -> str | None:
        try:
            _, value, signature = self._owner.signature(snap.chain)
        except Over:
            return ", which grew past what can be keyed"
        value = value.value if isinstance(value, (Followed, Whole)) else value
        if isinstance(snap.value, Tensor) or isinstance(value, Tensor):
            found = verdict(snap.value, value, fed)
            if found is not None and isinstance(snap.value, Tensor) and isinstance(value, Tensor):
                # Which tensor is there moves with every call, so no key would
                # find this one again.
                self._owner._give_up(
                    f"the traced call replaces {snap.chain.label()}, which it reads"
                )
            return found
        return None if tensors_only(snap.signature, signature) else ", which the code reads"

    def restore(self) -> None:
        """Put back what the call wrote since the record was begun.

        A tensor the call built where a chain leads stays, as the slot watch
        leaves it: the trace after this one finds it, and refuses a write to it.
        """
        for snap in self.snaps.values():
            if snap.chain.stored or snap.chain.dead():
                continue
            if snap.chain.uid in self._counted or self._plainly_written(snap):
                snap.undo()

    def _plainly_written(self, snap: _Snap) -> bool:
        try:
            _, value, signature = self._owner.signature(snap.chain)
        except Over:
            return True
        inner = value.value if isinstance(value, (Followed, Whole)) else value
        if isinstance(snap.value, Tensor) or isinstance(inner, Tensor):
            return False
        return not tensors_only(snap.signature, signature)
