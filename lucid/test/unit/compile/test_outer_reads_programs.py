"""Small programs, compiled against eager, while what they read outside changes.

Each program is one source of an outside value written into one way of using it
(through a local, ``len``, ``getattr``, a subscript, a store, a slot, a
temporary object, a helper), so a read the bytecode walk loses shows as a stale
answer (LCD-1291).
"""

import dis
import warnings

import pytest

import lucid
import lucid.compile as lc
from lucid.compile._core import outer_reads

from lucid.test.unit.compile.test_outer_state import _close, _x

_PRELUDE = """
class Holder:
    k = 2.0
    def __init__(self):
        self.k = 2.0
        self.sub = None
    def get(self):
        return self.k

class Slotted:
    __slots__ = ("k",)
    def __init__(self):
        self.k = 2.0
    def get(self):
        return self.k

class Scaler:
    def __init__(self, k):
        self.k = k
    def __call__(self, v):
        return v * self.k

class Kept:
    k = 2.0

G = 2.0
TABLE = [2.0]
NAMED = {"k": 2.0}
OBJ = Holder()
NEST = Holder()
NEST.sub = Holder()
SLOT = Slotted()
GROW = [0.0, 0.0]

def held(o):
    return o.k

def mul(v, k):
    return v * k
"""

# name: (the object, what follows it, how to give it the value ``v``).
_SOURCES = {
    "global": ("G", "", "G = v"),
    "list_item": ("TABLE", "[0]", "TABLE[0] = v"),
    "dict_item": ("NAMED", "['k']", "NAMED['k'] = v"),
    "class_attribute": ("Kept", ".k", "Kept.k = v"),
    "attribute": ("OBJ", ".k", "OBJ.k = v"),
    "nested": ("NEST", ".sub.k", "NEST.sub.k = v"),
    "slot": ("SLOT", ".k", "SLOT.k = v"),
    "method": ("OBJ", ".get()", "OBJ.k = v"),
    "slot_method": ("SLOT", ".get()", "SLOT.k = v"),
    "length": ("len(GROW)", "", "GROW[:] = [0.0] * int(v)"),
}

# ``{E}`` is the value read, ``{base}`` and ``{tail}`` its two halves.
_FORMS = {
    "direct": "return x * {E}",
    "local": "v = {E}\nreturn x * v",
    "kept_object": "a = {base}\nreturn x * a{tail}",
    "len_before": "n = len((x,))\nreturn x * {E} * n",
    "len_then_local": "y = [x]\nn = len(y)\nw = {base}\nreturn x * w{tail} * n",
    "stored_in_dict": "d = {{}}\nd['s'] = {E}\nreturn x * d['s']",
    "stored_in_list": "o = [None]\no[0] = {E}\nreturn x * o[0]",
    "stored_by_key": "d = {{}}\nfor k in ('a',):\n    d[k] = {E}\nreturn x * d['a']",
    "stored_in_tensor": "y = x * 1.0\ny[0] = {E}\nreturn y",
    "stored_on_object": "h = Holder()\nh.k = {E}\nreturn x * h.k",
    "temporary": "return x * Scaler({E}).k",
    "temporary_call": "return Scaler({E})(x)",
    "helper_argument": "return mul(x, {E})",
    "loop_carried": (
        "w = y = None\nfor i in range(2):\n    if i:\n        y = w{tail}\n"
        "    w = {base}\nreturn x * y"
    ),
    "comprehension": "return x * [{E} for _ in (0,)][0]",
    "nested_function": "def inner():\n    return {E}\nreturn x * inner()",
    "augmented": "v = 1.0\nv *= {E}\nreturn x * v",
    "unpacked": "a, b = {E}, 1.0\nreturn x * a * b",
}

_HANDED = {
    "handed_to_helper": "return x * held({base})",
    "getattr": "return x * getattr({base}, 'k')",
    "getattr_default": "return x * getattr({base}, 'k', 1.0)",
    "vars": "return x * vars({base})['k']",
    "kept_then_handed": "a = {base}\nreturn x * held(a)",
}

_PROGRAMS = [(source, form) for source in _SOURCES for form in _FORMS] + [
    (source, form)
    for source in ("attribute", "slot")
    for form in _HANDED
    if not (source == "slot" and form == "vars")
]


@pytest.mark.parametrize("source, form", _PROGRAMS, ids=[f"{s}-{f}" for s, f in _PROGRAMS])
def test_a_compiled_program_reads_what_eager_reads(source: str, form: str) -> None:
    base, tail, change = _SOURCES[source]
    body = (_FORMS | _HANDED)[form].format(E=base + tail, base=base, tail=tail)
    text = _PRELUDE + "\ndef fn(x):\n" + "".join(f"    {line}\n" for line in body.split("\n"))
    space: dict[str, object] = {"__name__": "outer_programs"}
    exec(compile(text, "<program>", "exec"), space)
    fn = space["fn"]
    assert callable(fn)
    compiled = lc.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for value in (2.0, 3.0, 5.0):
            space["v"] = value
            exec(change.replace("G = v", "globals()['G'] = v"), space)
            _close(compiled(_x()), fn(_x()))
            _close(compiled(_x()), fn(_x()))


# ── Kind of value x how it reaches the read x how it is read ─────

_KINDS_PRELUDE = """
import collections
import functools

class AD(dict):
    pass

class UD(collections.UserDict):
    pass

class Bag:
    def __init__(self, c):
        self.c = c
    def __getitem__(self, i):
        return self.c[i]
    def __len__(self):
        return len(self.c)
    def __iter__(self):
        return iter(self.c)
    def __contains__(self, q):
        return q in self.c
    def first(self):
        return self.c[0]

class SBag:
    __slots__ = ("c",)
    __init__ = Bag.__init__
    __getitem__ = Bag.__getitem__
    __len__ = Bag.__len__
    __iter__ = Bag.__iter__
    __contains__ = Bag.__contains__
    first = Bag.first

class Outer:
    def __init__(self, c):
        self.inner = Bag(c)

def ident(o):
    return o
"""

# kind: (how ``V`` is made of the list ``c``, how it is given a new ``c``).
_VALUE_KINDS = {
    "object": ("Bag(list(c))", "V.c = list(c)"),
    "dict": ("dict(enumerate(c))", "V.clear(); V.update(enumerate(c))"),
    "list": ("list(c)", "V[:] = c"),
    "tuple": ("tuple(c)", "globals()['V'] = tuple(c)"),
    "set": ("set(c)", "V.clear(); V.update(c)"),
    "dict_subclass": ("AD(enumerate(c))", "V.clear(); V.update(enumerate(c))"),
    "slots_object": ("SBag(list(c))", "V.c = list(c)"),
    "nested": ("Outer(list(c))", "V.inner.c[:] = c"),
    "user_dict": (
        "collections.UserDict(dict(enumerate(c)))",
        "V.clear(); V.update(enumerate(c))",
    ),
    "user_dict_subclass": ("UD(dict(enumerate(c)))", "V.clear(); V.update(enumerate(c))"),
    # A type the walk cannot index: the call has to run eagerly.
    "unindexed": ("bytearray(map(int, c))", "V[:] = bytes(map(int, c))"),
}

_DICTS = ("dict", "dict_subclass", "user_dict", "user_dict_subclass")


def _read_of(kind: str, how: str) -> str:
    """The lines that read ``{w}``, written once, into ``r``."""
    w = "{w}.inner" if kind == "nested" else "{w}"
    values = f"{w}.values()" if kind in _DICTS else w
    if how == "item":
        return f"r = max({w})" if kind == "set" else f"r = {w}[0]"
    if how == "method":
        if kind in ("list", "tuple"):
            return f"r = {w}.count(0.0)"
        if kind == "unindexed":
            return f"r = {w}.count(0)"
        if kind == "set":
            return f"r = len({w}.union())"
        return f"r = {w}.get(0)" if kind in _DICTS else f"r = {w}.first()"
    if how == "iteration":
        return f"r = 0.0\nfor q in {values}:\n    r = r + q"
    if how == "unpacking":
        return f"head, *rest = {values}\nr = head + len(rest)"
    return {
        "sum": f"r = sum({values})",
        "max": f"r = max({values})",
        "len": f"r = len({w})",
        "in": f"r = 1.0 + (3 in {w})",
    }[how]


_READS = ("item", "method", "sum", "max", "len", "iteration", "in", "unpacking")


def _indent(lines: str) -> str:
    return "".join(f"    {line}\n" for line in lines.split("\n"))


def _reached(reach: str, read: str) -> str:
    """``fn`` (and what it calls) reading ``V`` by way of ``reach``."""
    of_w = read.format(w="w")
    if reach in ("direct", "walrus"):
        body = read.format(w="V" if reach == "direct" else "(t := V)")
        return "def fn(x):\n" + _indent(body + "\nreturn x * r")
    if reach == "alias":
        return "def fn(x):\n" + _indent("a = V\n" + read.format(w="a") + "\nreturn x * r")
    if reach == "identity_helper":
        return "def fn(x):\n" + _indent(read.format(w="ident(V)") + "\nreturn x * r")
    if reach == "closure_cell":
        inner = "def fn(x):\n" + _indent(of_w + "\nreturn x * r")
        return "def make():\n" + _indent("w = V\n" + inner + "return fn") + "fn = make()\n"
    signature, first, call, last = {
        "helper_positional": ("w", "", "read(V)", "return r"),
        "helper_keyword": ("w", "", "read(w=V)", "return r"),
        "star_args": ("*a", "w = a[0]\n", "read(V)", "return r"),
        "star_kwargs": ("**k", "w = k['w']\n", "read(w=V)", "return r"),
        "generator_helper": ("w", "", "next(read(V))", "yield r"),
        "partial": ("w", "", "functools.partial(read, V)()", "return r"),
    }[reach]
    helper = f"def read({signature}):\n" + _indent(f"{first}{of_w}\n{last}")
    return helper + f"def fn(x):\n    return x * {call}\n"


_REACHES = (
    "direct",
    "alias",
    "walrus",
    "helper_positional",
    "helper_keyword",
    "star_args",
    "star_kwargs",
    "identity_helper",
    "generator_helper",
    "partial",
    "closure_cell",
)


@pytest.mark.parametrize("how", _READS)
@pytest.mark.parametrize("reach", _REACHES)
@pytest.mark.parametrize("kind", _VALUE_KINDS)
def test_a_value_of_any_kind_is_read_however_it_is_reached(kind: str, reach: str, how: str) -> None:
    make, change = _VALUE_KINDS[kind]
    text = (
        _KINDS_PRELUDE
        + f"\nc = [2.0, 0.0, 0.0]\nV = {make}\n"
        + _reached(reach, _read_of(kind, how))
    )
    space: dict[str, object] = {"__name__": "outer_programs"}
    exec(compile(text, "<program>", "exec"), space)
    fn = space["fn"]
    assert callable(fn)
    compiled = lc.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for value in (2.0, 3.0, 5.0):
            # Its items, their number and whether 3 is one all go with ``value``.
            space["c"] = [value] + [0.0] * int(value)
            exec(change, space)
            _close(compiled(_x()), fn(_x()))
            _close(compiled(_x()), fn(_x()))


def test_every_instruction_of_the_interpreter_is_classified() -> None:
    names = {name for name in dis.opmap if not name.startswith("INSTRUMENTED")}
    assert not names - outer_reads._KNOWN


def test_an_unknown_instruction_leaves_the_wrapper_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(outer_reads, "_KNOWN", outer_reads._KNOWN - {"BINARY_OP"})
    monkeypatch.setattr(outer_reads, "_CACHE", {})
    scale = [2.0]

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        return x * scale[0]

    compiled = lc.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        for value in (2.0, 3.0):
            scale[0] = value
            _close(compiled(_x()), _x() * value)
    assert len(told) == 1 and "is not known" in str(told[0].message)
    assert compiled._param_fp._outer.watch() is None  # type: ignore[attr-defined]
