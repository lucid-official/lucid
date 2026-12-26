"""The type rule every model config is held to on construction.

A count or a width is an integer.  The value rules (positive, divisible, a rate
below one) stay with each config; this one runs first, so that a float or a
``bool`` is named where it was written.
"""

import annotationlib
import inspect
import numbers
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import fields, is_dataclass
from functools import cache
from typing import TYPE_CHECKING, get_args, get_type_hints

from lucid._promotion import as_builtin

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def _atoms(annotation: object) -> Iterator[object]:
    """What the unions and tuples of ``annotation`` are made of (types, ``Literal`` values)."""
    inner = get_args(annotation)
    if not inner:
        yield annotation
    for part in inner:
        yield from _atoms(part)


def _non_integers(path: str, value: object) -> Iterator[tuple[str, object]]:
    """Each ``bool`` or non-integral number in ``value``, with the index path to it."""
    if isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            yield from _non_integers(f"{path}[{i}]", item)
        return
    number = as_builtin(value)  # another library's bool is no ``bool``
    if isinstance(number, bool) or (
        isinstance(number, numbers.Real) and not isinstance(number, numbers.Integral)
    ):
        yield path, value


@cache
def _integer_fields(
    config_class: type[DataclassInstance],
) -> tuple[tuple[str, ...], frozenset[str]]:
    """The parameters of a config's ``__init__`` in order, and its integer-only fields.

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
    return tuple(order[1:]), frozenset(integer_only)


def check_integer_fields(
    config_class: type, args: Sequence[object], kwargs: Mapping[str, object]
) -> None:
    """Refuse a float or a ``bool`` given to a field that holds integers.

    Runs before ``__init__`` and ``__post_init__``, so a width of ``8.5`` or a
    depth of ``True`` is named where it was written instead of failing inside
    an arithmetic check or a layer.  A field annotated ``int``, optionally
    ``None``, or a tuple of them, holds integers.  Defaults are the class's own
    and are not looked at.  A field that also takes a float, a ``bool`` or a
    named choice is its config's to check.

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
    >>> from lucid.models._utils._config_types import check_integer_fields
    >>> @dataclass(frozen=True)
    ... class Cfg:
    ...     widths: tuple[int, ...] = (8, 16)
    >>> check_integer_fields(Cfg, (), {"widths": (8, 16)})
    >>> check_integer_fields(Cfg, (), {"widths": (8.5, 16)})
    Traceback (most recent call last):
        ...
    TypeError: Cfg: widths[0] must be an integer, got 8.5
    """
    if not is_dataclass(config_class):
        return
    positional, integer_only = _integer_fields(config_class)
    given = dict(zip(positional, args, strict=False))  # extras are __init__'s to refuse
    given.update(kwargs)
    for name, value in given.items():
        if name not in integer_only:
            continue
        for where, entry in _non_integers(name, value):
            raise TypeError(f"{config_class.__name__}: {where} must be an integer, got {entry!r}")
