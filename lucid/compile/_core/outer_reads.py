"""
lucid.compile._core.outer_reads — the chains of names one function reads.

A chain starts at a name the function did not make (a global, a closure cell, a
parameter, a local import) and goes on through attributes and constant items:
``cfg.lr``, ``TABLE["a"][0]``, ``self.config.scale``.  It is taken from the
bytecode of a function that really ran (:mod:`~lucid.compile._core.recorder`);
what it holds is read again on every call
(:mod:`~lucid.compile._core.outer_state`).

Which instruction consumes a chain
----------------------------------
A chain takes exactly the attribute loads and constant subscripts that follow
its load directly: each consumes the value on top of the stack, which is the
chain.  The instruction after the last of them consumes it, and the whole of it
counts as read unless that is one of these:

* ``COPY 1`` then a local store (``(t := chain)``, ``a = b = chain``): the local
  holds it, and the value left on the stack goes on as the chain;
* ``COPY 1`` then ``LOAD_ATTR``, and ``COPY 2`` twice before a subscript (the
  read half of ``chain.n += 1`` and ``chain["k"] += 1``): the copy goes on as
  the chain;

* ``STORE_ATTR`` / ``DELETE_ATTR``: the chain is the object written to;
* one name or constant load and then ``STORE_SUBSCR`` / ``DELETE_SUBSCR``: the
  chain is the container written to (a value stored *into* something is read);
* ``STORE_FAST``: a local holds it, and every load of that local goes on with
  the chain, also one earlier in a loop body;
* ``len(chain)`` and ``getattr(chain, "name")`` written as that call, whose
  argument is the chain and nothing else;
* ``LOAD_SUPER_ATTR``;
* the argument of a call of a plain name, noted in :attr:`Read.callees`: when
  the name is a function of the caller's, what that function reads of its
  parameter is recorded as it runs.

``COPY`` and ``SWAP`` are the interpreter's instructions that duplicate or
reorder the stack; any other use of them leaves the whole chain read.

An instruction the walk does not know makes the function unreadable
(:class:`Unreadable`), and the wrapper that meets it runs eagerly.
"""

import dis
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from types import CodeType

__all__ = ["Hop", "Read", "Unreadable", "reads_of"]

#: One step of a chain: ``("attr", name)``, ``("item", key)`` or ``("len", None)``.
type Hop = tuple[str, object]
# Where a chain starts: ``(kind, name)``, kind one of "global", "free", "param",
# "module".
type _Root = tuple[str, str]
type _Chain = tuple[_Root, tuple[Hop, ...]]


class Unreadable(Exception):
    """A function holds an instruction the walk does not know.

    Parameters
    ----------
    message : str
        Which function, and which instruction.
    """


@dataclass(frozen=True, slots=True)
class Read:
    """One chain a function reads or writes.

    Parameters
    ----------
    kind : str
        Where it starts: ``"global"``, ``"free"`` (a closure cell), ``"param"``
        or ``"module"`` (imported inside the function).
    name : str
        The name it starts at.
    hops : tuple of Hop
        The attributes and constant items after it.
    whole : bool
        The value is used as it is, so all of it is read.
    stored : bool, optional
        The chain is only written here.
    callees : frozenset of (str, str), optional
        ``(kind, name)`` of the functions it is handed to, ``whole`` apart.
    """

    kind: str
    name: str
    hops: tuple[Hop, ...]
    #: The value is used as it is, not followed further: all of it is read.
    whole: bool
    #: Only written here: watched, and no part of the key.
    stored: bool = False
    callees: frozenset[_Root] = frozenset()


_LOADS_GLOBAL = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})
_LOADS_CELL = frozenset({"LOAD_DEREF", "LOAD_FROM_DICT_OR_DEREF"})
_LOADS_LOCAL = frozenset(
    {
        "LOAD_FAST",
        "LOAD_FAST_AND_CLEAR",
        "LOAD_FAST_BORROW",
        "LOAD_FAST_BORROW_LOAD_FAST_BORROW",
        "LOAD_FAST_CHECK",
        "LOAD_FAST_LOAD_FAST",
        "STORE_FAST_LOAD_FAST",
    }
)
_LOADS_CONSTANT = frozenset({"LOAD_CONST", "LOAD_SMALL_INT"})
_SKIPPED = frozenset({"CACHE", "EXTENDED_ARG", "NOT_TAKEN"})
_STORES_NAME = {"STORE_GLOBAL": "global", "DELETE_GLOBAL": "global", "STORE_DEREF": "free"}
# Every other instruction of the interpreter: none of them puts a value the
# function did not make on the stack, so none needs more than to consume.
_OTHER = frozenset(
    {
        "ANNOTATIONS_PLACEHOLDER",
        "BINARY_OP",
        "BINARY_SLICE",
        "BUILD_INTERPOLATION",
        "BUILD_LIST",
        "BUILD_MAP",
        "BUILD_SET",
        "BUILD_SLICE",
        "BUILD_STRING",
        "BUILD_TEMPLATE",
        "BUILD_TUPLE",
        "CALL",
        "CALL_FUNCTION_EX",
        "CALL_INTRINSIC_1",
        "CALL_INTRINSIC_2",
        "CALL_KW",
        "CHECK_EG_MATCH",
        "CHECK_EXC_MATCH",
        "CLEANUP_THROW",
        "COMPARE_OP",
        "CONTAINS_OP",
        "CONVERT_VALUE",
        "COPY",
        "COPY_FREE_VARS",
        "DELETE_ATTR",
        "DELETE_DEREF",
        "DELETE_FAST",
        "DELETE_NAME",
        "DELETE_SUBSCR",
        "DICT_MERGE",
        "DICT_UPDATE",
        "END_ASYNC_FOR",
        "END_FOR",
        "END_SEND",
        "ENTER_EXECUTOR",
        "EXIT_INIT_CHECK",
        "FORMAT_SIMPLE",
        "FORMAT_WITH_SPEC",
        "FOR_ITER",
        "GET_AITER",
        "GET_ANEXT",
        "GET_AWAITABLE",
        "GET_ITER",
        "GET_LEN",
        "GET_YIELD_FROM_ITER",
        "INTERPRETER_EXIT",
        "IS_OP",
        "JUMP",
        "JUMP_BACKWARD",
        "JUMP_BACKWARD_NO_INTERRUPT",
        "JUMP_FORWARD",
        "JUMP_IF_FALSE",
        "JUMP_IF_TRUE",
        "JUMP_NO_INTERRUPT",
        "LIST_APPEND",
        "LIST_EXTEND",
        "LOAD_ATTR",
        "LOAD_BUILD_CLASS",
        "LOAD_CLOSURE",
        "LOAD_COMMON_CONSTANT",
        "LOAD_LOCALS",
        "LOAD_SPECIAL",
        "LOAD_SUPER_ATTR",
        "MAKE_CELL",
        "MAKE_FUNCTION",
        "MAP_ADD",
        "MATCH_CLASS",
        "MATCH_KEYS",
        "MATCH_MAPPING",
        "MATCH_SEQUENCE",
        "NOP",
        "POP_BLOCK",
        "POP_EXCEPT",
        "POP_ITER",
        "POP_JUMP_IF_FALSE",
        "POP_JUMP_IF_NONE",
        "POP_JUMP_IF_NOT_NONE",
        "POP_JUMP_IF_TRUE",
        "POP_TOP",
        "PUSH_EXC_INFO",
        "PUSH_NULL",
        "RAISE_VARARGS",
        "RERAISE",
        "RESERVED",
        "RESUME",
        "RETURN_GENERATOR",
        "RETURN_VALUE",
        "SEND",
        "SETUP_ANNOTATIONS",
        "SETUP_CLEANUP",
        "SETUP_FINALLY",
        "SETUP_WITH",
        "SET_ADD",
        "SET_FUNCTION_ATTRIBUTE",
        "SET_UPDATE",
        "STORE_ATTR",
        "STORE_FAST",
        "STORE_FAST_MAYBE_NULL",
        "STORE_FAST_STORE_FAST",
        "STORE_NAME",
        "STORE_SLICE",
        "STORE_SUBSCR",
        "SWAP",
        "TO_BOOL",
        "UNARY_INVERT",
        "UNARY_NEGATIVE",
        "UNARY_NOT",
        "UNPACK_EX",
        "UNPACK_SEQUENCE",
        "WITH_EXCEPT_START",
        "YIELD_VALUE",
    }
)
_KNOWN = frozenset(
    _LOADS_GLOBAL
    | _LOADS_CELL
    | _LOADS_LOCAL
    | _LOADS_CONSTANT
    | _SKIPPED
    | _STORES_NAME.keys()
    | {"IMPORT_NAME", "IMPORT_FROM"}
    | _OTHER
)

# By address: hashing a code object is slow.
_CACHE: dict[int, tuple[weakref.ref[CodeType], tuple[Read, ...]]] = {}


def reads_of(code: CodeType) -> tuple[Read, ...]:
    """The chains ``code`` reads and writes.

    Parameters
    ----------
    code : types.CodeType
        A function's code.

    Returns
    -------
    tuple of Read
        One for each distinct chain.
    """
    key = id(code)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit[1]
    found = tuple(_Scan(code).run())
    gone = partial(_CACHE.pop, key, None)
    _CACHE[key] = (weakref.ref(code, lambda _: gone()), found)
    return found


def _params(code: CodeType) -> frozenset[str]:
    count = code.co_argcount + code.co_kwonlyargcount
    count += bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
    return frozenset(code.co_varnames[:count])


class _Scan:
    """The passes over a function's instructions."""

    def __init__(self, code: CodeType) -> None:
        self.code = code
        self.params = _params(code)
        self.ops = []
        for op in dis.get_instructions(code):
            if op.opname not in _KNOWN:
                raise Unreadable(f"{code.co_qualname} uses {op.opname}, which is not known")
            if op.opname not in _SKIPPED:
                self.ops.append(op)
        self.at = 0
        #: The chains each local was assigned from.
        self.alias: dict[str, set[_Chain]] = {}
        self.found: dict[_Chain, tuple[bool, bool, frozenset[_Root]]] = {}
        self.imported = ""
        #: The function each argument's last instruction hands it to.
        self.handed = self._calls()

    def run(self) -> Iterator[Read]:
        """Every chain, each once."""
        # Again while a local gained a chain: a loop reads it before the store.
        while True:
            held = sum(len(chains) for chains in self.alias.values())
            self.at = 0
            while self.at < len(self.ops):
                op = self.ops[self.at]
                self.at += 1
                self._one(op)
            if sum(len(chains) for chains in self.alias.values()) == held:
                break
        for (root, hops), (whole, stored, callees) in self.found.items():
            yield Read(root[0], root[1], hops, whole, stored, callees)

    def _one(self, op: dis.Instruction) -> None:
        name = op.opname
        if name in ("IMPORT_NAME", "IMPORT_FROM"):
            self._import(op)
        elif name in _STORES_NAME:
            self._store_name(_STORES_NAME[name], str(op.argval))
        else:
            roots = self._roots(op)
            if roots:
                self._chain(roots, self.at - 1)

    def _name(self, at: int) -> str:
        return self.ops[at].opname if 0 <= at < len(self.ops) else ""

    def _add(
        self,
        chain: _Chain,
        *,
        whole: bool,
        stored: bool = False,
        callee: _Root | None = None,
    ) -> None:
        old_whole, old_stored, callees = self.found.get(chain, (False, True, frozenset()))
        if callee is not None:
            callees = callees | {callee}
        self.found[chain] = (old_whole or whole, old_stored and stored, callees)

    def _store_name(self, kind: str, name: str) -> None:
        if kind == "global" or name in self.code.co_freevars:
            self._add(((kind, name), ()), whole=True, stored=True)

    def _import(self, op: dis.Instruction) -> None:
        """``import m`` and ``from m import n`` inside a function."""
        stored = self._name(self.at).startswith("STORE_")
        target = str(self.ops[self.at].argval) if stored else ""
        if op.opname == "IMPORT_NAME":
            self.imported = str(op.argval)
            if stored:
                top = self.imported.split(".")[0]
                self.alias.setdefault(target, set()).add((("module", top), ()))
            return
        chain: _Chain = (("module", self.imported), (("attr", op.argval),))
        self._add(chain, whole=True)
        if stored:
            self.alias.setdefault(target, set()).add(chain)

    def _roots(self, op: dis.Instruction) -> list[_Chain]:
        """The chains ``op`` puts on the stack, the last one on top."""
        name, value = op.opname, op.argval
        if name in _LOADS_GLOBAL:
            return [(("global", str(value)), ())]
        if name in _LOADS_CELL and value in self.code.co_freevars:
            return [(("free", str(value)), ())]
        if not (name in _LOADS_LOCAL or name in _LOADS_CELL):
            return []
        names = value if isinstance(value, tuple) else (value,)
        if name == "STORE_FAST_LOAD_FAST":
            names = names[1:]
        out: list[_Chain] = []
        for local in names:
            if local in self.params:
                out.append((("param", local), ()))
            out.extend(self.alias.get(local, ()))
        return out

    def _step(self, at: int) -> tuple[Hop, int] | None:
        """The attribute or constant item that consumes the value on top at
        ``at``, and the instructions it takes."""
        name = self._name(at)
        if name == "LOAD_ATTR":
            return ("attr", self.ops[at].argval), 1
        if name not in _LOADS_CONSTANT:
            return None
        # ``x["k"] += v`` copies the container and the key before it subscripts.
        width = 4 if self._copies(at + 1, 2) and self._copies(at + 2, 2) else 2
        op = at + width - 1
        if self._name(op) == "BINARY_OP" and self.ops[op].argrepr.startswith("["):
            return ("item", self.ops[at].argval), width
        return None

    def _copies(self, at: int, depth: int) -> bool:
        """Whether the instruction at ``at`` is ``COPY depth``."""
        return self._name(at) == "COPY" and self.ops[at].arg == depth

    def _hops(self) -> tuple[Hop, ...]:
        """The steps that follow the load just read."""
        hops: list[Hop] = []
        while (step := self._step(self.at)) is not None:
            hops.append(step[0])
            self.at += step[1]
        return tuple(hops)

    def _calls(self) -> dict[int, _Root]:
        """The callee of every argument of ``name(a, b.c, 1)``, by where the
        argument's load begins; only calls whose arguments are all that plain."""
        handed: dict[int, _Root] = {}
        for at, op in enumerate(self.ops):
            if op.opname in _LOADS_GLOBAL:
                callee: _Root = ("global", str(op.argval))
            elif op.opname in _LOADS_CELL and op.argval in self.code.co_freevars:
                callee = ("free", str(op.argval))
            else:
                continue
            self._arguments(at + 1, callee, handed)
        return handed

    def _arguments(self, at: int, callee: _Root, handed: dict[int, _Root]) -> None:
        at += self._name(at) == "PUSH_NULL"
        starts: list[int] = []
        count = 0
        while (name := self._name(at)) not in ("CALL", "CALL_KW"):
            if name in _LOADS_CONSTANT:
                count, at = count + 1, at + 1
            elif name in _LOADS_GLOBAL or name in _LOADS_LOCAL or name in _LOADS_CELL:
                value = self.ops[at].argval
                count += len(value) if isinstance(value, tuple) else 1
                starts.append(at)
                at += 1
            else:
                return
            while (step := self._step(at)) is not None:
                at += step[1]
        # ``CALL_KW`` also takes the tuple of the keywords' names.
        if self.ops[at].arg != count - (self._name(at) == "CALL_KW"):
            return
        for start in starts:
            handed[start] = callee

    def _chain(self, roots: list[_Chain], start: int) -> None:
        more = self._hops()
        for root, before in roots[:-1]:
            # Below the top of the stack: the value is used as it is.
            chain = (root, before)
            if self.at == start + 1 and self._name(self.at) in ("STORE_SUBSCR", "DELETE_SUBSCR"):
                # ``LOAD_FAST_LOAD_FAST (container, key)``.
                self._add(chain, whole=True, stored=True)
            else:
                self._add(chain, whole=True, callee=None)
        root, before = roots[-1]
        self._consume((root, before + more), start)

    def _consume(self, chain: _Chain, start: int) -> None:
        """Say what becomes of the chain on top, and of a copy of it."""
        if not (self._copies(self.at, 1) and self._duplicated(chain, start)):
            self._end(chain, start)

    def _end(self, chain: _Chain, start: int) -> None:
        """What the instruction at :attr:`at` makes of the chain on top."""
        root, hops = chain
        after = self._name(self.at)
        builtin = self._sole_argument_of(start)
        if builtin == "len" and after == "CALL" and self.ops[self.at].arg == 1:
            self._add((root, (*hops, ("len", None))), whole=False)
            return
        if builtin == "getattr" and (name := self._getattr_name()) is not None:
            self.at += 1
            self._add((root, (*hops, ("attr", name))), whole=True)
            return
        if after in ("STORE_ATTR", "DELETE_ATTR"):
            written = (root, (*hops, ("attr", self.ops[self.at].argval)))
            self._add(written, whole=True, stored=True)
            return
        if self._is_key(self.at) and self._name(self.at + 1) in ("STORE_SUBSCR", "DELETE_SUBSCR"):
            self._add(chain, whole=True, stored=True)
            return
        if after == "STORE_FAST":
            self.alias.setdefault(str(self.ops[self.at].argval), set()).add(chain)
            self._add(chain, whole=False)
            return
        if start in self.handed:
            self._add(chain, whole=False, callee=self.handed[start])
            return
        self._add(chain, whole=after != "LOAD_SUPER_ATTR")

    def _duplicated(self, chain: _Chain, start: int) -> bool:
        """Follow both values of a ``COPY 1`` of the chain on top; ``False``
        where the second consumer is not one of those that can be followed."""
        then = self._name(self.at + 1)
        if then == "STORE_FAST":
            self.alias.setdefault(str(self.ops[self.at + 1].argval), set()).add(chain)
            self._add(chain, whole=False)
            self.at += 2
            root, hops = chain
            more = self._hops()
            self._consume((root, hops + more), start)
            return True
        if then == "STORE_FAST_STORE_FAST":
            # ``a = b = chain``: each local takes one of the two.
            for local in self.ops[self.at + 1].argval:
                self.alias.setdefault(str(local), set()).add(chain)
            self._add(chain, whole=False)
            self.at += 2
            return True
        if then == "LOAD_ATTR":
            # ``x.n += v``: the copy is read from, the value itself written to.
            self.at += 1
            root, hops = chain
            more = self._hops()
            self._consume((root, hops + more), start)
            return True
        return False

    def _is_key(self, at: int) -> bool:
        """Whether the instruction at ``at`` pushes one name or constant."""
        name = self._name(at)
        if name in _LOADS_CONSTANT or name in _LOADS_GLOBAL or name in _LOADS_CELL:
            return True
        return name in _LOADS_LOCAL and not isinstance(self.ops[at].argval, tuple)

    def _sole_argument_of(self, start: int) -> str:
        """The global called with what is loaded at ``start`` as first argument."""
        at = start - 1
        at -= self._name(at) == "PUSH_NULL"
        return str(self.ops[at].argval) if self._name(at) == "LOAD_GLOBAL" else ""

    def _getattr_name(self) -> str | None:
        """The constant name of a ``getattr`` whose object is on top."""
        op = self.ops[self.at] if self.at < len(self.ops) else None
        if op is None or op.opname != "LOAD_CONST" or not isinstance(op.argval, str):
            return None
        # ``getattr(x, "n")`` or ``getattr(x, "n", default)``.
        if self._name(self.at + 1) == "CALL" or self._name(self.at + 2) == "CALL":
            return op.argval
        return None
