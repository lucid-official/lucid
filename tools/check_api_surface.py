#!/usr/bin/env python3
"""tools/check_api_surface.py — Hard Rules that compare one file's names with another's.

The public surface is read from ``__all__`` lists and stubs by syntax tree,
so nothing is imported, no engine is needed and a run takes under a second:

* **H8** (``one-path``) — a name ``lucid.linalg`` or ``lucid.einops`` exports
  is neither a ``lucid.`` name nor a ``Tensor`` method: each op has one path.
  Only equal names are seen, not an alias under another name.
* **S7** (``tier-two``) — ``lucid.*`` holds no class that ``lucid.nn``,
  ``lucid.optim`` or ``lucid.utils.data`` exports.
* **S9** (``shadowed-builtin``) — ``from lucid import *`` shadows no builtin;
  ``float``, ``int`` and ``bool`` are dtype attributes left out of ``__all__``.

Names released before the check are in ``EXEMPTIONS``; one that no longer
matches anything is itself a violation.

Usage::

    python3 tools/check_api_surface.py

Exit 1 on a violation, 2 when a surface cannot be read (a missing file, an
``__all__`` that is not a literal list), which is never a pass.  Standard
library only.
"""

import ast
import builtins
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.check_source_rules import Exemption, Violation, reconcile

TOP: Final = "lucid/__init__.py"
TOP_STUB: Final = "lucid/__init__.pyi"
TENSOR_STUB: Final = "lucid/_tensor/tensor.pyi"
NAMESPACES: Final = ("lucid/linalg/__init__.py", "lucid/einops/__init__.py")
TIER_TWO: Final = (
    "lucid/nn/__init__.py",
    "lucid/nn/modules/__init__.py",
    "lucid/optim/__init__.py",
    "lucid/utils/data/__init__.py",
)


class Unreadable(RuntimeError):
    """A surface that cannot be read; nothing is judged on half of it."""


def _exempt(rule: str, path: str, reason: str, *symbols: str) -> Iterator[Exemption]:
    for symbol in symbols:
        yield Exemption(rule, path, symbol, "2026-12-25", reason, "LCD-841")


_BOTH: Final = "released, and the reference has this path too"

EXEMPTIONS: tuple[Exemption, ...] = (
    *_exempt("one-path", TOP_STUB, _BOTH, "lucid.diagonal"),
    *_exempt(
        "one-path",
        TOP_STUB,
        "released; block tiling, unlike einops.repeat; the reference has no lucid.repeat twin",
        "lucid.repeat",
    ),
    *_exempt(
        "one-path",
        TENSOR_STUB,
        _BOTH,
        "Tensor.diagonal",
        "Tensor.dot",
        "Tensor.inner",
        "Tensor.outer",
        "Tensor.repeat",
    ),
    *_exempt(
        "shadowed-builtin",
        TOP,
        "released, and the reference exports the same name",
        "abs",
        "all",
        "any",
        "compile",
        "complex",
        "max",
        "min",
        "pow",
        "round",
        "sum",
    ),
    *_exempt(
        "shadowed-builtin",
        TOP,
        "released: evaluates the lazy graph; the reference has no lucid.eval twin",
        "eval",
    ),
)


@dataclass(frozen=True)
class Name:
    """A public name, and where it is declared."""

    name: str
    path: str
    line: int


@dataclass(frozen=True)
class Surface:
    """The files under ``root``, parsed as they are asked for."""

    root: Path

    def _module(self, path: str) -> ast.Module:
        try:
            return ast.parse((self.root / path).read_text(encoding="utf-8"), filename=path)
        except (OSError, SyntaxError) as e:
            raise Unreadable(f"{path}: {e}") from e

    def exported(self, path: str) -> list[Name]:
        """The strings of the module's literal ``__all__``."""
        found: list[Name] = []
        for node in self._module(path).body:
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            else:
                continue
            if not any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                continue
            if not isinstance(node.value, (ast.List, ast.Tuple)):
                raise Unreadable(f"{path}:{node.lineno}: __all__ is not a literal list")
            for item in node.value.elts:
                if not (isinstance(item, ast.Constant) and isinstance(item.value, str)):
                    raise Unreadable(f"{path}:{item.lineno}: __all__ holds a computed name")
                found.append(Name(item.value, path, item.lineno))
        if not found:
            raise Unreadable(f"{path}: no __all__")
        return found

    def stubbed(self, path: str) -> list[Name]:
        """Every public name a stub's top level declares."""
        return list(_declared(self._module(path).body, path))

    def methods(self, path: str, class_name: str) -> list[Name]:
        for node in self._module(path).body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                return list(_declared(node.body, path))
        raise Unreadable(f"{path}: no class {class_name}")


def _declared(statements: list[ast.stmt], path: str) -> Iterator[Name]:
    for node in statements:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.asname or a.name.partition(".")[0] for a in node.names]
        elif isinstance(node, ast.AnnAssign):
            names = [node.target.id] if isinstance(node.target, ast.Name) else []
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        else:
            continue
        for name in names:
            if not name.startswith("_"):
                yield Name(name, path, node.lineno)


def violations(surface: Surface) -> Iterator[Violation]:
    """Every H8, S7 and S9 violation, exempt or not."""
    listed = surface.exported(TOP)
    top = [*listed, *surface.stubbed(TOP_STUB)]
    owned = {n.name: n.path for path in NAMESPACES for n in surface.exported(path)}
    tensor = surface.methods(TENSOR_STUB, "Tensor")
    for prefix, names in (("lucid", top), ("Tensor", tensor)):
        seen: set[str] = set()
        for n in names:
            if n.name in owned and n.name not in seen:
                seen.add(n.name)
                # A name in __all__ and the stub is one path: report the stub's.
                path = TOP_STUB if prefix == "lucid" else n.path
                text = f"{prefix}.{n.name} duplicates the one in {owned[n.name]}"
                yield Violation(path, n.line, "one-path", text, f"{prefix}.{n.name}")

    classes = {
        n.name: n.path
        for path in TIER_TWO
        for n in surface.exported(path)
        if n.name[:1].isupper()
    }
    for n in {n.name: n for n in top}.values():
        if n.name in classes:
            text = f"lucid.{n.name} is a class of {classes[n.name]}; it stays there"
            yield Violation(n.path, n.line, "tier-two", text, n.name)

    for n in listed:
        if n.name in vars(builtins):
            text = f"__all__ lists {n.name!r}, which shadows the builtin"
            yield Violation(n.path, n.line, "shadowed-builtin", text, n.name)


def check(
    root: Path = REPO_ROOT, exemptions: tuple[Exemption, ...] = EXEMPTIONS
) -> list[Violation]:
    """Violations in the tree at ``root``, less the exemptions, plus stale ones."""
    judged = {e.path for e in exemptions}
    return reconcile(violations(Surface(root)), exemptions, judged)


def main() -> int:
    try:
        found = check()
    except Unreadable as e:
        print(f"cannot read the public surface: {e}", file=sys.stderr)
        return 2
    for violation in found:
        print(violation, file=sys.stderr)
    if found:
        print(
            f"\n{len(found)} api-surface violation(s) — ``python -m tools.rules show <ID>``"
            " says why each rule holds.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
