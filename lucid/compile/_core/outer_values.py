"""
lucid.compile._core.outer_values — reading a chain and signing what it holds.

A signature is what enters a call's key for one chain
(:mod:`~lucid.compile._core.outer_state`): a number by its value, a tensor, a
function or an object by a serial number that no other object is ever given, a
container by what it holds.  No user code runs while a chain is read.

Nothing here keeps a value alive, but for an object whose class has
``__slots__`` and no ``__weakref__``: its address is its own only while it is
held.  Such an object is let go when another of the kind is met and nothing
but this record refers to it, or when the wrapper gives up; at most 64 are
held, and more leave the wrapper eager.
"""

import array
import collections
import contextvars
import enum
import decimal
import fractions
import itertools
import os
import struct
import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Sized
from functools import partial
from operator import methodcaller
from pathlib import PurePath
from types import (
    BuiltinMethodType,
    FunctionType,
    MappingProxyType,
    MemberDescriptorType,
    MethodType,
    ModuleType,
    SimpleNamespace,
)

from lucid._tensor.tensor import Tensor
from lucid.compile._core.module_state import StateContract
from lucid.compile._core.outer_reads import Hop
from lucid.compile._core.recorder import is_library_module
from lucid.nn.module import Module

__all__ = [
    "ABSENT",
    "Followed",
    "Over",
    "Signer",
    "Whole",
    "tensors_only",
    "walk",
]

#: What a chain that leads nowhere holds.
ABSENT: object = object()

# Items of one container, and containers inside one another.
_MAX_ITEMS = 64
_MAX_DEPTH = 4
_MAX_KEPT = 64

_SCALARS: frozenset[type] = frozenset({bool, int, str, type(None)})
_ATOMS = (complex, bytes, range, slice, PurePath, enum.Enum, fractions.Fraction, decimal.Decimal)
_ARRAYS = (collections.deque, array.array)
# The standard library's containers written in Python: what they hold is in
# their attributes.
_WRAPPERS = (
    collections.UserDict,
    collections.UserList,
    collections.UserString,
    collections.ChainMap,
)
# What a subscript reads straight out of.
_INDEXED = (dict, list, tuple, str, bytes, os._Environ, MappingProxyType, *_ARRAYS)
_pack = struct.Struct("<d").pack
# Objects of these library types only hold the caller's data.
_DATA_HOLDERS: frozenset[type] = frozenset({SimpleNamespace, *_WRAPPERS})
# A method called on one of these reads all of it.
_HOLDERS = (
    dict,
    list,
    tuple,
    set,
    frozenset,
    str,
    bytes,
    contextvars.ContextVar,
    MappingProxyType,
    *_ARRAYS,
    *_WRAPPERS,
)


# What a chain goes on into though its class is a library's.
_OPEN = (
    *_HOLDERS,
    type,
    ModuleType,
    Module,
    FunctionType,
    partial,
    MappingProxyType,
    SimpleNamespace,
    threading.local,
    os._Environ,
)


class Over(Exception):
    """A value that cannot be keyed.

    It is longer than the items a key takes, nested too deep, or an object that
    cannot be told from a new one.  The wrapper that meets one runs eagerly.
    """


class Held:
    """A strong reference called like a weak one, for what takes none.

    Parameters
    ----------
    value : object
        The object to hold, of a class with ``__slots__`` and no
        ``__weakref__``.
    """

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value

    def __call__(self) -> object:
        return self.value


def plain_object(value: object) -> bool:
    """Whether ``value`` is an instance of a class of the caller's that the
    walk reads nothing of by itself."""
    cls = type(value)
    return not (
        isinstance(value, (Tensor, Module, type, ModuleType, FunctionType, *_OPEN, *_ATOMS))
        or cls in _SCALARS
        or cls is float
        or is_library_module(cls.__module__)
    )


# What ``sys.getrefcount`` gives of an object that one :class:`Held` alone refers to.
_ONE = Held(object())
_ALONE = sys.getrefcount(_ONE.value)


class Whole:
    """A value a chain reads all of, though its hops went on.

    Parameters
    ----------
    value : object
        What the whole of is read: a container a method is called on, or an
        object whose ``__getattr__`` answers the next step.
    """

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value


class Followed:
    """An object whose own method answers the next step.

    The method is the caller's, so what it reads is recorded as it runs; the
    chain only has to tell which object it is.

    Parameters
    ----------
    value : object
        The object subscripted.
    """

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value


def _attribute(value: object, name: str) -> object:
    """``value.name`` without running a property or ``__getattr__``."""
    found = ABSENT if isinstance(value, type) else _own(value, name)
    if found is not ABSENT or isinstance(value, ModuleType):
        return found
    owners = value.__mro__ if isinstance(value, type) else type(value).__mro__
    for owner in owners:
        raw = vars(owner).get(name, ABSENT)
        if raw is not ABSENT:
            return _bound(value, raw)
    return ABSENT


def _own(value: object, name: str) -> object:
    """``name`` in what the object itself holds: a module's registries too."""
    attrs = getattr(value, "__dict__", None)
    if not isinstance(attrs, dict):
        return ABSENT
    if name in attrs:
        return attrs[name]
    if isinstance(value, Module):
        for registry in ("_parameters", "_buffers", "_modules"):
            held = attrs.get(registry)
            if held is not None and name in held:
                return held[name]
    return ABSENT


def _bound(value: object, raw: object) -> object:
    """What ``value`` sees of the class's ``raw``."""
    if isinstance(raw, MemberDescriptorType):
        return raw if isinstance(value, type) else raw.__get__(value)
    if isinstance(raw, (staticmethod, classmethod)):
        return raw.__func__
    if isinstance(value, tuple) and hasattr(raw, "__get__"):
        return raw.__get__(value)
    return raw


def _item(value: object, key: object) -> object:
    """``value[key]``, or what stands for it where the walk cannot look.

    :data:`ABSENT` says it looked and found nothing.

    Raises
    ------
    Over
        ``value`` is of a type whose items cannot be read.
    """
    if isinstance(value, dict):
        found = dict.get(value, key, ABSENT)
        if found is ABSENT and isinstance(value, collections.defaultdict):
            # A read makes the item: until then it is the factory's to give.
            return value.default_factory
        return found
    if isinstance(value, _INDEXED):
        # The key is the chain's constant, of whatever type the holder takes.
        return methodcaller("__getitem__", key)(value)
    method = _method(value, "__getitem__")
    if isinstance(value, _WRAPPERS) and not _is_callers(method):
        return _wrapped_item(value, key)
    return _answered(value, method, "items")


def _wrapped_item(value: object, key: object) -> object:
    held = vars(value)
    if isinstance(value, collections.ChainMap):
        for layer in held["maps"]:
            found = _item(layer, key)
            if found is not ABSENT:
                return found
        return ABSENT
    return _item(held["data"], key)


def _method(value: object, name: str) -> object:
    """What the class of ``value`` answers ``name`` with, ``None`` for nothing."""
    return next((vars(c)[name] for c in type(value).__mro__ if name in vars(c)), None)


def _is_callers(method: object) -> bool:
    """Whether ``method`` is a function of the caller's, recorded as it runs."""
    return isinstance(method, FunctionType) and not is_library_module(method.__module__)


def _answered(value: object, method: object, what: str) -> object:
    """What stands for a subscript or ``len`` of ``value``, which its class
    answers with ``method``."""
    if isinstance(value, (type, *_ATOMS)):
        return Followed(value)
    if method is None:
        # Eager raises too.
        return ABSENT
    if isinstance(value, Module):
        return Whole(value)
    if _is_callers(method):
        return Followed(value) if what == "items" else Whole(value)
    if isinstance(method, FunctionType) and not is_library_module(type(value).__module__):
        # Inherited from a library's Python: its state is in the attributes.
        return Whole(value)
    raise Over(f"the {what} of a {type(value).__name__} cannot be read")


def _holds_unseen(value: object) -> bool:
    """Whether ``value`` is a container of a type written in C that the walk does
    not know: what it holds is in none of its attributes."""
    if isinstance(value, (*_HOLDERS, *_ATOMS)) or hasattr(type(value), "__next__"):
        return False
    answers = (_method(value, name) for name in ("__getitem__", "__iter__", "__len__"))
    return any(m is not None and not isinstance(m, FunctionType) for m in answers)


def _length(value: object) -> object:
    if isinstance(value, (*_HOLDERS, os._Environ)) and isinstance(value, Sized):
        return len(value)
    method = _method(value, "__len__")
    return _answered(value, method, "length")


def _step(value: object, hop: Hop) -> object:
    kind, key = hop
    try:
        if kind == "item":
            return _item(value, key)
        if kind == "len":
            return _length(value)
        name = str(key)
        if isinstance(value, threading.local):
            return getattr(value, name, ABSENT)
        return _attribute(value, name)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):  # fmt: skip
        # Gone, or an unbound slot: the signature says it is absent.
        return ABSENT


def walk(value: object, hops: tuple[Hop, ...]) -> tuple[object, object, object]:
    """Follow ``hops`` from ``value``.

    Parameters
    ----------
    value : object
        The chain's root.
    hops : tuple of Hop
        The steps after it.

    Returns
    -------
    tuple
        ``(holder, end, receiver)``: the value the last hop was taken from, what
        the chain reaches (a :class:`Whole` when all of it is read), and the
        object a method at the end is bound to.
    """
    holder: object = None
    for hop in hops:
        if isinstance(value, Tensor) or (hop[0] == "attr" and _opaque(value)):
            # What a tensor gives (``.shape``, ``.sum``) goes with which it is,
            # and a library object's attributes are its own affair.
            return holder, value, None
        if _calls_into(value, hop):
            return holder, Whole(value), None
        found = _step(value, hop)
        if found is ABSENT and hop[0] == "attr" and hasattr(type(value), "__getattr__"):
            return holder, Whole(value), None
        holder, value = value, found
        if isinstance(value, (Followed, Whole)) or value is ABSENT:
            break
    method = isinstance(value, FunctionType) and holder is not None
    receiver = holder if method and not isinstance(holder, (dict, list, ModuleType)) else None
    return holder, value, receiver


def quick_sign(value: object, hops: tuple[Hop, ...]) -> object:
    """:meth:`Signer.sign` of a number or string at the end of ``hops``, for
    the plain case of a key lookup or an attribute an object holds itself.

    Parameters
    ----------
    value : object
        The chain's root.
    hops : tuple of Hop
        The steps after it.

    Returns
    -------
    object
        The signature, or ``None`` when it takes :func:`walk` to tell.
    """
    for kind, key in hops:
        cls = value.__class__
        if kind == "item" and type(value) is dict:
            value = value.get(key, ABSENT)
        elif (
            kind == "attr"
            and not isinstance(value, _OPEN)
            and not is_library_module(cls.__module__)
        ):
            attrs = getattr(value, "__dict__", None)
            if attrs.__class__ is not dict or key not in attrs:
                return None
            value = attrs[key]
        else:
            return None
    cls = value.__class__
    if cls in _SCALARS:
        return cls, value
    return (cls, _pack(value)) if cls is float else None


def _opaque(value: object) -> bool:
    """Whether ``value`` is a library object whose attributes are its own affair."""
    return not isinstance(value, _OPEN) and is_library_module(type(value).__module__)


def _calls_into(value: object, hop: Hop) -> bool:
    """Whether ``hop`` is a method of a container, which reads all of it."""
    kind, key = hop
    if kind != "attr" or not isinstance(value, _HOLDERS):
        return False
    if isinstance(value, _WRAPPERS) and _is_callers(_method(value, str(key))):
        return False
    return not hasattr(type(value), str(key)) or callable(getattr(type(value), str(key)))


def _is_tensor(signature: object) -> bool:
    return isinstance(signature, tuple) and signature[:1] == ("tensor",)


def tensors_only(was: object, is_: object) -> bool:
    """Whether two signatures of one chain differ in nothing but tensors.

    Parameters
    ----------
    was, is_ : object
        What :meth:`Signer.sign` gave before and after.

    Returns
    -------
    bool
        ``True`` also where a tensor stands in place of nothing, or of a value
        that was none: the tensor is what was put there.
    """
    if was == is_ or _is_tensor(was) or _is_tensor(is_):
        return True
    if not (isinstance(was, tuple) and isinstance(is_, tuple) and was[:2] == is_[:2]):
        return False
    if was[0] == "object":
        return len(was) == 3 and tensors_only(was[2], is_[2])
    return was[0] == "items" and _items_differ_in_tensors(dict(was[2]), dict(is_[2]))


def _items_differ_in_tensors(before: dict[object, object], after: dict[object, object]) -> bool:
    for name in before.keys() | after.keys():
        old, new = before.get(name, ABSENT), after.get(name, ABSENT)
        if old is ABSENT or new is ABSENT:
            if not _is_tensor(new if old is ABSENT else old):
                return False
        elif not tensors_only(old, new):
            return False
    return True


class Signer:
    """Signs values, telling objects apart by a serial number kept only while
    they live, so no new object is taken for one that died."""

    def __init__(self) -> None:
        self._serials: dict[int, tuple[Callable[[], object], int]] = {}
        #: Objects held for want of a weak reference.
        self._kept = 0
        #: One was taken since the last :meth:`sweep`.
        self.fresh = False
        #: The ones taken since :meth:`begin`.
        self._taken: list[int] = []
        self._next = itertools.count()
        #: The signature of a module that is not of the model's own tree.
        self.tree: frozenset[int] = frozenset()

    def serial(self, value: object) -> int:
        """The number of ``value``.

        Raises
        ------
        Over
            ``value`` takes no weak reference, so it cannot be told from a new one.
        """
        key = id(value)
        hit = self._serials.get(key)
        if hit is not None and hit[0]() is value:
            return hit[1]
        drop = partial(self._serials.pop, key, None)
        ref: Callable[[], object]
        if type(value).__weakrefoffset__:
            ref = weakref.ref(value, lambda _: drop())
        elif self._kept < _MAX_KEPT:
            # ``__slots__``: only holding it keeps its address its own.
            self._kept += 1
            self.fresh = True
            self._taken.append(key)
            ref = Held(value)
        else:
            raise Over(f"more than {_MAX_KEPT} objects that take no weak reference")
        number = next(self._next)
        self._serials[key] = (ref, number)
        return number

    def sweep(self, also: dict[int, int]) -> set[int]:
        """Let go of the held objects that nothing else refers to.

        Told by their reference counts, so the cost is that of the few held.

        Parameters
        ----------
        also : dict
            By ``id``, the references the caller holds itself.

        Returns
        -------
        set of int
            The ``id`` of each one let go.
        """
        self.fresh = False
        gone = {
            key
            for key, (ref, _) in self._serials.items()
            if isinstance(ref, Held) and sys.getrefcount(ref.value) <= _ALONE + also.get(key, 0)
        }
        self._forget(gone)
        return gone

    def begin(self) -> None:
        """Note from here which objects are taken."""
        self._taken.clear()

    def give_back(self) -> None:
        """Let go of what was taken since :meth:`begin`."""
        self._forget(self._taken)
        self._taken.clear()
        self.fresh = False

    def _forget(self, keys: Iterable[int]) -> None:
        for key in list(keys):
            if self._serials.pop(key, None) is not None:
                self._kept -= 1

    def clear(self) -> None:
        """Let go of every object."""
        self._serials.clear()
        self._kept = 0
        self.fresh = False

    def sign(self, value: object, depth: int = 0) -> object:
        """What ``value`` adds to a key.

        Parameters
        ----------
        value : object
            What a chain reaches.
        depth : int, optional
            How many containers or objects it is inside.

        Returns
        -------
        object
            Hashable, holding no reference to ``value``.

        Raises
        ------
        Over
            ``value`` is longer or deeper than what can be keyed.
        """
        kind = value.__class__
        if kind in _SCALARS:
            return kind, value
        if kind is float:
            return kind, _pack(value)
        if depth > _MAX_DEPTH:
            raise Over(f"a value nested more than {_MAX_DEPTH} deep")
        if isinstance(value, Whole):
            return self.sign(value.value, depth)
        if isinstance(value, Tensor):
            return "tensor", self.serial(value)
        return self._other(value, depth)

    def _other(self, value: object, depth: int) -> object:
        if value is ABSENT:
            return "absent"
        if isinstance(value, _ATOMS):
            return value.__class__.__qualname__, repr(value)
        if isinstance(value, Module):
            return self.module(value)
        if isinstance(value, (FunctionType, MethodType, BuiltinMethodType, partial)):
            return self._callable(value, depth)
        return self._holder(value, depth)

    def _holder(self, value: object, depth: int) -> object:
        if isinstance(value, (dict, os._Environ, MappingProxyType)):
            items: object = self._items(value, value.items(), len(value), depth)
            if isinstance(value, collections.defaultdict):
                factory = self.sign(value.default_factory, depth + 1)
                items = "default", factory, items
            return items
        if isinstance(value, (list, tuple, *_ARRAYS)):
            return self._items(value, enumerate(value), len(value), depth)
        if isinstance(value, (set, frozenset)):
            if len(value) > _MAX_ITEMS:
                raise Over(f"a {type(value).__name__} of {len(value)} items")
            return "set", frozenset(self.sign(item, depth + 1) for item in value)
        if isinstance(value, contextvars.ContextVar):
            return "context", self.sign(value.get(ABSENT), depth + 1)
        if isinstance(value, threading.local):
            return self._items(value, vars(value).items(), len(vars(value)), depth)
        return self._object(value, depth)

    def _items(
        self,
        holder: object,
        items: Iterable[tuple[object, object]],
        size: int,
        depth: int,
    ) -> tuple[str, str, tuple[tuple[object, object], ...]]:
        if size > _MAX_ITEMS:
            raise Over(f"a {type(holder).__name__} of {size} items")
        signed = tuple((self._name(key), self.sign(item, depth + 1)) for key, item in items)
        return "items", type(holder).__name__, signed

    def _name(self, key: object) -> object:
        if key.__class__ in _SCALARS or isinstance(key, (float, *_ATOMS, tuple)):
            return repr(key)
        return "object", self.serial(key)

    def _object(self, value: object, depth: int) -> object:
        """An instance: its own attributes, when its class is the user's."""
        cls = type(value)
        if isinstance(value, (type, ModuleType)):
            return "object", self.serial(value)
        if _holds_unseen(value):
            raise Over(f"what a {cls.__name__} holds cannot be read")
        if is_library_module(cls.__module__) and cls not in _DATA_HOLDERS:
            # A library object's state is not followed.
            if cls.__weakrefoffset__:
                return "object", self.serial(value)
            # An iterator's repr counts how far it is.
            shown = "" if hasattr(cls, "__next__") else repr(value)
            return "library", cls.__qualname__, shown
        attrs = dict(getattr(value, "__dict__", {}))
        for owner in cls.__mro__:
            for name, raw in vars(owner).items():
                if isinstance(raw, MemberDescriptorType) and name not in attrs:
                    attrs[name] = _attribute(value, name)
        return (
            "object",
            self.serial(value),
            self._items(value, attrs.items(), len(attrs), depth),
        )

    def _callable(self, value: object, depth: int) -> object:
        if isinstance(value, partial):
            return (
                "partial",
                self.serial(value.func),
                self.sign(value.args, depth + 1),
                self.sign(value.keywords, depth + 1),
            )
        if isinstance(value, MethodType):
            return "method", self.serial(value.__func__), self.serial(value.__self__)
        if isinstance(value, FunctionType):
            defaults = value.__defaults__, value.__kwdefaults__
            if defaults == (None, None):
                return "function", self.serial(value)
            return "function", self.serial(value), self.sign(defaults, depth + 1)
        bound = getattr(value, "__self__", None)
        if bound is None or isinstance(bound, ModuleType):
            return "builtin", str(getattr(value, "__qualname__", ""))
        return "builtin", str(getattr(value, "__name__", "")), self.sign(bound, depth + 1)

    def module(self, module: Module) -> object:
        """A module met on a chain: which it is when the model's own walk
        covers it, and its whole state when it does not."""
        if id(module) in self.tree:
            return "module", self.serial(module)
        parts: list[object] = []
        for sub in module.modules():
            held = (*sub._parameters.items(), *sub._buffers.items())
            parts.append(
                (
                    self.serial(sub),
                    tuple(sorted((n, repr(v)) for n, v in StateContract.attrs(sub))),
                    tuple((n, None if t is None else self.serial(t)) for n, t in held),
                    tuple(sub._modules),
                )
            )
        return "module", tuple(parts)
