"""The type rules every model config is held to on construction.

A count or a width is an integer, and a per-stage field is a sequence.  The value
rules (positive, divisible, a rate below one) stay with each config; these run
first, so that a float, a ``bool``, a tensor or a lone value is named where it
was written.
"""

import annotationlib
import inspect
import numbers
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import fields, is_dataclass
from functools import cache
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Protocol,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    runtime_checkable,
)

from lucid._operands._promotion import as_builtin, is_integer, try_unwrap

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def _atoms(annotation: object) -> Iterator[object]:
    """What the unions and tuples of ``annotation`` are made of (types, ``Literal`` values)."""
    inner = get_args(annotation)
    if not inner:
        yield annotation
    for part in inner:
        yield from _atoms(part)


def _holds_integers(value: object) -> bool:
    """Whether ``value`` is a tensor or an array of an integer dtype (``bool`` is not one)."""
    impl = try_unwrap(value)
    if impl is not None:
        return is_integer(impl.dtype)
    return getattr(getattr(value, "dtype", None), "kind", None) in ("i", "u")


def _non_integers(path: str, value: object) -> Iterator[tuple[str, object]]:
    """Each ``bool``, string or non-integral number in ``value``, with the index path to it.

    A tensor or an array counts by its dtype: one of integers is left as it is.
    """
    if isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            yield from _non_integers(f"{path}[{i}]", item)
        return
    number = as_builtin(value)  # another library's bool is no ``bool``
    if (
        isinstance(number, (bool, str, bytes))
        or (isinstance(number, numbers.Number) and not isinstance(number, numbers.Integral))
        or (hasattr(number, "ndim") and not _holds_integers(number))
    ):
        yield path, value


@runtime_checkable
class _Listable(Protocol):
    """A tensor, an array or an array scalar: its values come out as Python numbers."""

    def tolist(self) -> object: ...


def plain_integers(value: object) -> object:
    """``value`` with each integer tensor, array and foreign integer as a plain ``int``.

    Looks inside lists, tuples and dicts, so the result can be written as JSON.
    Anything else comes back as it is.
    """
    if isinstance(value, dict):
        return {key: plain_integers(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        items = [plain_integers(item) for item in value]
        return items if isinstance(value, list) else tuple(items)
    if isinstance(value, _Listable) and _holds_integers(value):
        return value.tolist()
    return value


def _tuple_members(annotation: object) -> tuple[list[object], bool]:
    """The tuple types ``annotation`` is made of and whether it admits ``None``.

    Empty when it admits anything besides tuples and ``None``.
    """
    union = get_origin(annotation) in (Union, UnionType)
    members = get_args(annotation) if union else (annotation,)
    kept = [m for m in members if m is not type(None)]
    if any(get_origin(m) is not tuple for m in kept):
        return [], False
    return kept, len(kept) < len(members)


def _check_sequences(owner: str, path: str, value: object, annotation: object) -> None:
    """Refuse a lone value where ``annotation`` admits nothing but tuples (and ``None``).

    Looks inside a list or tuple as far as the annotation nests tuples.
    """
    tuples, optional = _tuple_members(annotation)
    if not tuples or (value is None and optional):
        return
    lone = isinstance(value, (str, bytes)) or not isinstance(value, Iterable)
    if lone or getattr(value, "ndim", None) == 0:  # a 0-d tensor claims to be iterable
        raise TypeError(f"{owner}: {path} must be a sequence, got {value!r}")
    if not isinstance(value, (tuple, list)):
        return  # walking a one-shot iterable would use it up
    entries = [a for m in tuples for a in get_args(m) if a is not Ellipsis]
    if entries and all(get_origin(a) is tuple for a in entries):
        for i, item in enumerate(value):
            _check_sequences(owner, f"{path}[{i}]", item, entries[0])


@cache
def _typed_fields(
    config_class: type[DataclassInstance],
) -> tuple[tuple[str, ...], dict[str, object], frozenset[str]]:
    """A config's ``__init__`` parameters in order, its field hints, and its integer-only fields.

    The order is the signature's, not the fields': an ``InitVar`` or an ``__init__`` of the
    class's own puts others between them.
    """
    hints = get_type_hints(config_class, format=annotationlib.Format.FORWARDREF)
    integer_only = set()
    for f in fields(config_class):
        # Not a set: a name imported for type checking alone is a ForwardRef, which has no hash.
        atoms = list(_atoms(hints[f.name]))
        if f.init and int in atoms and all(a in (int, type(None), Ellipsis) for a in atoms):
            integer_only.add(f.name)
    signature = inspect.signature(
        config_class.__init__, annotation_format=annotationlib.Format.FORWARDREF
    )
    order = [p.name for p in signature.parameters.values() if p.kind is p.POSITIONAL_OR_KEYWORD]
    init_hints = {f.name: hints[f.name] for f in fields(config_class) if f.init}
    return tuple(order[1:]), init_hints, frozenset(integer_only)


def check_field_types(
    config_class: type, args: Sequence[object], kwargs: Mapping[str, object]
) -> None:
    """Refuse a wrong kind of value in a tuple field or an integer field.

    Runs before ``__init__`` and ``__post_init__``, so a ``layers`` of ``12``, a
    width of ``8.5`` or a depth of ``True`` is named where it was written instead
    of failing inside a ``tuple()``, an arithmetic check or a layer.  A field
    annotated as a tuple (optionally ``None``) takes a sequence.  A field
    annotated ``int``, optionally ``None``, or a tuple of them, holds integers:
    a float, a ``bool``, a string or a complex number is refused, alone or as the
    dtype of a tensor or an array.  An integer one is taken as it is.  Defaults are
    the class's own and are not looked at.  A field that also takes a float, a
    ``bool`` or a named choice is its config's to check.

    Parameters
    ----------
    config_class : type
        The config dataclass being constructed.
    args : Sequence[object]
        Its positional constructor arguments.
    kwargs : Mapping[str, object]
        Its keyword constructor arguments.  Unknown names are left for the
        constructor to refuse.

    Raises
    ------
    TypeError
        On the first such value, naming the field (and the index in a tuple).

    Examples
    --------
    >>> from dataclasses import dataclass
    >>> from lucid.models._utils._config_types import check_field_types
    >>> @dataclass(frozen=True)
    ... class Cfg:
    ...     widths: tuple[int, ...] = (8, 16)
    >>> check_field_types(Cfg, (), {"widths": (8, 16)})
    >>> check_field_types(Cfg, (), {"widths": (8.5, 16)})
    Traceback (most recent call last):
        ...
    TypeError: Cfg: widths[0] must be an integer, got 8.5
    >>> check_field_types(Cfg, (), {"widths": 8})
    Traceback (most recent call last):
        ...
    TypeError: Cfg: widths must be a sequence, got 8
    """
    if not is_dataclass(config_class):
        return
    positional, hints, integer_only = _typed_fields(config_class)
    given = dict(zip(positional, args, strict=False))  # extras are __init__'s to refuse
    given.update(kwargs)
    for name, value in given.items():
        if isinstance(value, (str, bytes)) and name in hints:
            # A lone string for a tuple field is a missing sequence, which names it better.
            _check_sequences(config_class.__name__, name, value, hints[name])
        if name in integer_only:
            for where, entry in _non_integers(name, value):
                raise TypeError(
                    f"{config_class.__name__}: {where} must be an integer, got {entry!r}"
                )
        if name in hints:
            _check_sequences(config_class.__name__, name, value, hints[name])
