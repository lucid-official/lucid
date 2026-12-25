"""Every public function and ``Tensor`` method is documented at runtime (LCD-1187).

``help(lucid.sum)`` showed nothing: a registry op is built from an engine
function, and its text lived only in the hand-kept stub.  The runtime
``__doc__`` is now the one owner of the text — the ``def`` it is written on,
or :mod:`lucid._ops._docs` — and the stubs are generated from it.
"""

import ast
import functools
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

import lucid
from lucid._ops._aliases import ALIASES
from lucid._ops._docs import TEXTS

_ROOT = Path(__file__).resolve().parents[2]


@functools.cache
def _stub(path: str, scope: str | None = None) -> dict[str, str | None]:
    """Name to docstring of the definitions of a stub, ``None`` for none."""
    body = ast.parse((_ROOT / path).read_text(encoding="utf-8")).body
    if scope is not None:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == scope).body
    docs: dict[str, str | None] = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            docs[node.name] = ast.get_docstring(node) or docs.get(node.name)
    return docs


_FUNCTIONS = [n for n in lucid.__all__ if callable(getattr(lucid, n))]
_METHODS = [
    n
    for n in dir(lucid.Tensor)
    if not n.startswith("_")
    and (
        callable(getattr(lucid.Tensor, n))
        or isinstance(inspect.getattr_static(lucid.Tensor, n), property)
    )
]


@pytest.mark.parametrize("name", _FUNCTIONS)
def test_function_docstring_is_its_stubs(name: str) -> None:
    doc = inspect.getdoc(getattr(lucid, name))
    assert doc and doc.strip(), f"lucid.{name} has no docstring"
    stub = _stub("__init__.pyi")
    # A re-exported class has no definition in the stub: the import is it.
    if name in stub:
        assert stub[name] == doc, f"run tools/gen_pyi.py: lucid.{name} differs"


@pytest.mark.parametrize("name", _METHODS)
def test_method_docstring_is_its_stubs(name: str) -> None:
    member = inspect.getattr_static(lucid.Tensor, name)
    owner = member.fget if isinstance(member, property) else getattr(lucid.Tensor, name)
    doc = inspect.getdoc(owner)
    assert doc and doc.strip(), f"Tensor.{name} has no docstring"
    stub = _stub("_tensor/tensor.pyi", "Tensor")
    assert stub[name] == doc, f"run tools/gen_pyi.py: Tensor.{name} differs"


def test_every_text_is_read_by_something() -> None:
    """A ``lucid._ops._docs`` entry names an object, and that object shows it."""
    for key, text in TEXTS.items():
        owner, _, name = key.rpartition(".")
        target = getattr(lucid.Tensor if owner else lucid, name)
        assert target.__doc__ == text, f"{key} has a second owner or no reader"


def test_an_alias_reads_the_text_of_its_op() -> None:
    for alias in ALIASES:
        if not alias.derived or alias.name in TEXTS:
            continue
        doc = getattr(lucid, alias.name).__doc__
        assert doc == (
            f"Alias of :func:`lucid.{alias.target}`.\n\n" f"{getattr(lucid, alias.target).__doc__}"
        ), alias.name


@pytest.mark.parametrize("name", _METHODS)
def test_method_with_borrowed_text_takes_the_same_arguments(name: str) -> None:
    """A method that reads ``lucid.<name>``'s text binds that function's names.

    One that does not needs a ``"Tensor.<name>"`` text of its own.
    """
    doc = inspect.getdoc(getattr(lucid.Tensor, name)) or ""
    if f"Method form: ``x.{name}(...)``" not in doc:
        return

    def parameters(path: str, scope: str | None) -> list[list[str]]:
        body = ast.parse((_ROOT / path).read_text(encoding="utf-8")).body
        if scope is not None:
            body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == scope).body
        return [
            [a.arg for a in n.args.args + n.args.kwonlyargs][1:]
            for n in body
            if isinstance(n, ast.FunctionDef) and n.name == name
        ]

    method = parameters("_tensor/tensor.pyi", "Tensor")
    function = parameters("__init__.pyi", None)
    # ``x.view(2, 3)``: the overload that spreads ``size`` over ``*size`` has
    # no parameter of that name, and the note on such a method says so.
    if "may also be given as separate integers" in doc:
        spread = function[0][0]
        method = [p for p in method if spread in p]
    assert method == function, f"Tensor.{name} needs a text of its own"


def test_import_and_help_without_docstrings() -> None:
    code = "import lucid; assert lucid.sum.__doc__ is None"
    subprocess.run([sys.executable, "-OO", "-c", code], check=True)


_TABLES = sorted((_ROOT / "_ops" / "_docs").glob("_[a-z]*.py"))

# A Metal source is a string that cannot include the C++ header it restates.
_RESTATED_IN_METAL = {_ROOT / "_C" / "backend" / "gpu" / "GammaKl.h"}


@pytest.mark.parametrize("path", _TABLES, ids=lambda p: p.stem)
def test_a_text_table_holds_text_only(path: Path) -> None:
    """The tables are exempt from clone detection, so they may hold no code."""
    body = ast.parse(path.read_text(encoding="utf-8")).body
    assert len(body) == 2, f"{path.name}: a module docstring and TEXTS only"
    docstring, table = body
    assert isinstance(docstring, ast.Expr)
    assert isinstance(docstring.value, ast.Constant)
    assert isinstance(table, ast.AnnAssign)
    assert isinstance(table.target, ast.Name) and table.target.id == "TEXTS"
    assert isinstance(table.value, ast.Dict)
    for node in [*table.value.keys, *table.value.values]:
        assert isinstance(node, ast.Constant) and type(node.value) is str


def test_only_the_named_files_are_exempt_from_clone_detection() -> None:
    marker = "jscpd" + ":ignore"
    repo = _ROOT.parent
    marked = {
        path
        for top in (_ROOT, repo / "tools")
        for suffix in ("py", "pyi", "cpp", "h", "mm", "toml", "json", "md")
        for path in top.rglob(f"*.{suffix}")
        if not path.is_relative_to(repo / "tools" / "quality_gate")
        and marker in path.read_text(encoding="utf-8", errors="ignore")
    }
    assert marked == set(_TABLES) | _RESTATED_IN_METAL
