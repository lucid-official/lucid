"""Every annotation under ``lucid.compile`` and ``lucid.coreml`` resolves (LCD-1186).

Public and private alike: ``inspect.signature`` on ``Builder`` and on
``_FusedStep._key`` raised, one for an engine type spelled at a path the
engine lacks and one for a type alias bound only for type checkers.
"""

import importlib
import inspect
import pkgutil
import typing
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import lucid.compile
import lucid.coreml
from tools import gen_annotation_names


def _defined() -> Iterator[tuple[str, Callable[..., object]]]:
    """Each class and function defined in either package, with its methods."""
    for package in (lucid.compile, lucid.coreml):
        walk = pkgutil.walk_packages(package.__path__, package.__name__ + ".")
        for module_name in (package.__name__, *(info.name for info in walk)):
            module = importlib.import_module(module_name)
            for name, value in list(vars(module).items()):
                if not (inspect.isclass(value) or inspect.isfunction(value)):
                    continue
                if value.__module__ != module_name:
                    continue
                qualified = f"{module_name}.{name}"
                yield qualified, value
                if not inspect.isclass(value):
                    continue
                for attr, member in vars(value).items():
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    elif isinstance(member, property):
                        member = member.fget
                    if inspect.isfunction(member):
                        yield f"{qualified}.{attr}", member


def _takes_no_signature(value: object) -> bool:
    """An exception that adds no constructor: CPython publishes no signature."""
    return (
        isinstance(value, type)
        and issubclass(value, BaseException)
        and not any(
            {"__init__", "__new__"} & vars(base).keys()
            for base in value.__mro__
            if base.__module__ != "builtins"
        )
    )


def test_every_signature_and_hint_resolves() -> None:
    failures: list[str] = []
    seen = 0
    for name, value in _defined():
        seen += 1
        try:
            typing.get_type_hints(value)
            if not _takes_no_signature(value):
                inspect.signature(value)
        except (AttributeError, NameError, TypeError, ValueError) as why:
            failures.append(f"{name}: {type(why).__name__}: {why}")
    assert seen > 500, f"only {seen} objects walked"
    assert failures == []


def test_a_type_statement_for_checkers_only_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resolver binds imports; an alias left there would never be bound."""
    monkeypatch.setattr(gen_annotation_names, "ROOT", tmp_path)
    module = tmp_path / "aliased.py"
    module.write_text("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    type A = int\n")
    with pytest.raises(ValueError, match="aliased.py:3"):
        gen_annotation_names._entries(module)
