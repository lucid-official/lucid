"""The documentation text of the registry ops and of the ``Tensor`` methods.

A registry op is built from an engine function or an adapter, so it has no
source of its own to carry a docstring.  Its text is here, and only here:
``lucid.<name>.__doc__`` reads it, the ``Tensor`` method adapts it, and
``tools/gen_pyi.py`` writes the stubs from those runtime docstrings.  A
function written in Python keeps its docstring on the ``def`` and has no
entry.

The tables beside this module are prose: ops that take the same arguments
document them alike, so each table is marked as exempt from clone detection,
and a test holds the tables to string constants and the marker to them.

Under ``python -OO`` nothing is attached, as no docstring survives there.
"""

import inspect
import sys
from collections.abc import Callable

from lucid._ops._aliases import ALIASES

_STRIPPED = sys.flags.optimize >= 2

#: Name (``"sum"``, ``"Tensor.gelu"``) to text.
TEXTS: dict[str, str] = {}

if not _STRIPPED:
    from lucid._ops._docs import _binary, _indexing, _logic, _math, _reductions, _shape, _tensor

    for _family in (_binary, _indexing, _logic, _math, _reductions, _shape, _tensor):
        TEXTS.update(_family.TEXTS)

_ALIAS_TARGETS = {a.name: a.target for a in ALIASES if not a.differs}

#: Methods that also take their first argument after ``self`` spread out,
#: ``x.view(2, 3)``.
_SPREAD = {
    "broadcast_to": "size",
    "expand": "size",
    "flip": "dims",
    "permute": "dims",
    "reshape": "shape",
    "tile": "dims",
    "view": "size",
}


def op_doc(name: str) -> str | None:
    """The text of the registry op ``lucid.<name>``.

    An alias with no text of its own reads its target's
    (:mod:`lucid._ops._aliases`).
    """
    if name in TEXTS:
        return TEXTS[name]
    target = _ALIAS_TARGETS.get(name)
    if target is None or target not in TEXTS:
        return None
    return f"Alias of :func:`lucid.{target}`.\n\n{TEXTS[target]}"


def _without_entry(entries: list[str], name: str) -> list[str]:
    """The lines of a ``Parameters`` section, less the entry of ``name``."""
    kept: list[str] = []
    dropping = False
    for line in entries:
        if line and not line[0].isspace():
            names, colon, kind = line.partition(":")
            listed = [n.strip() for n in names.split(",")]
            others = [n for n in listed if n != name]
            dropping = not others
            if others and others != listed:
                line = f"{', '.join(others)} {colon}{kind}"
        if not dropping:
            kept.append(line)
    return kept


def _without_parameter(text: str, name: str) -> str:
    """``text`` with ``name`` gone from its ``Parameters`` section.

    The section goes too when ``name`` was all it listed.
    """
    lines = text.split("\n")
    headings = [
        i for i in range(len(lines) - 1) if lines[i] and lines[i + 1] == "-" * len(lines[i])
    ]
    for start, end in zip(headings, [*headings, len(lines)][1:], strict=False):
        if lines[start] == "Parameters":
            kept = _without_entry(lines[start + 2 : end], name)
            section = lines[start : start + 2] + kept if any(kept) else []
            return "\n".join(lines[:start] + section + lines[end:]).rstrip()
    return text


def _method_doc(name: str, function: Callable[..., object]) -> str | None:
    """``function``'s text as that of the method ``Tensor.<name>``."""
    text = function.__doc__
    if text is None:
        return None
    # This runs on every ``import lucid``, so it avoids ``inspect``'s signature
    # and ``cleandoc``: the compiler has already dedented a docstring.
    signature = function.__dict__.get("__signature__")
    first = (
        next(iter(signature.parameters))
        if signature is not None
        else inspect.unwrap(function).__code__.co_varnames[0]
    )
    text = _without_parameter(text.rstrip(), first)
    summary, _, rest = text.partition("\n\n")
    note = (
        f"Method form: ``x.{name}(...)`` is ``lucid.{name}(x, ...)``, so ``self`` "
        f"is its ``{first}``."
    )
    if name in _SPREAD:
        note += f"  ``{_SPREAD[name]}`` may also be given as separate integers."
    return "\n\n".join(part for part in (summary, note, rest) if part)


def _inplace_doc(base: Callable[..., object]) -> str | None:
    """The text of the in-place form of the method ``base``."""
    text = base.__doc__
    if text is None:
        return None
    other = base.__name__
    summary = text.partition("\n\n")[0]
    return (
        f"In-place form of :meth:`Tensor.{other}`: ``self`` takes the result "
        f"and is returned.\n\n{summary}\n\nThe arguments are those of "
        f"``x.{other}(...)``."
    )


def document_methods(tensor_cls: type, namespace: object) -> None:
    """Give every public ``Tensor`` method that has no docstring its text.

    A ``"Tensor.<name>"`` entry is used as it is; otherwise the method takes
    the text of ``namespace.<name>``, and an in-place ``<name>_`` that of the
    method ``<name>``.  A method written with a docstring keeps it.

    Parameters
    ----------
    tensor_cls : type
        The ``Tensor`` class, with every method it is going to have.
    namespace : object
        The ``lucid`` module, whose functions the methods are named after.
    """
    if _STRIPPED:
        return
    bare = {
        name: method
        for name, method in vars(tensor_cls).items()
        if not name.startswith("_") and inspect.isfunction(method) and not method.__doc__
    }
    for name, method in bare.items():
        method.__doc__ = TEXTS.get(f"Tensor.{name}")
        if method.__doc__ is None and not name.endswith("_"):
            method.__doc__ = _method_doc(name, getattr(namespace, name))
    # The in-place forms read the methods documented above.
    for name, method in bare.items():
        if method.__doc__ is None:
            method.__doc__ = _inplace_doc(getattr(tensor_cls, name[:-1]))
