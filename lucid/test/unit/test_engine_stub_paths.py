"""Every name in ``engine.pyi`` is where the built engine has it (LCD-1186).

The stub once declared ``BlobWriter``, ``MilProgram`` and ``PackagePaths`` at
the top level while the engine held them under ``engine.coreml``, so an
annotation spelled after the stub resolved nowhere.  This walks the stub's
syntax tree on its own, so it holds whatever the generator and its checker
agree on.
"""

import ast
import types
from collections.abc import Iterator
from pathlib import Path

from lucid._C import engine as _C_engine

_STUB = Path(__file__).resolve().parents[2] / "_C" / "engine.pyi"


def _declared(body: list[ast.stmt], path: str) -> Iterator[str]:
    """The dotted name of every class, function and attribute under *body*."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield path + node.name
            yield from _declared(node.body, f"{path}{node.name}.")
        elif isinstance(node, ast.FunctionDef):
            yield path + node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield path + node.target.id


def _exists(dotted: str) -> bool:
    owner: object = _C_engine
    for part in dotted.split("."):
        if not hasattr(owner, part):
            return False
        owner = getattr(owner, part)
    return True


def _submodule_classes(module: types.ModuleType, path: str) -> Iterator[str]:
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if isinstance(value, types.ModuleType):
            yield path + name
            yield from _submodule_classes(value, f"{path}{name}.")
        elif isinstance(value, type):
            yield path + name


def test_every_stub_name_exists_in_the_engine_at_that_path() -> None:
    names = list(_declared(ast.parse(_STUB.read_text(encoding="utf-8")).body, ""))
    assert "coreml.MilProgram" in names and "compile.Tracer" in names
    assert [n for n in names if not _exists(n)] == []


def test_every_public_submodule_class_is_in_the_stub() -> None:
    declared = set(_declared(ast.parse(_STUB.read_text(encoding="utf-8")).body, ""))
    have = list(_submodule_classes(_C_engine, ""))
    assert "utils.tokenizer.BPE" in have
    assert [n for n in have if n not in declared] == []
