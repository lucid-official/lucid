"""``tools/check_dead_config_fields``: a ``ClassVar`` is not a config field (LCD-1151).

The check asks whether a model reads each field a config declares.  A ``ClassVar``
(``model_type``, and since LCD-1132 the text configs' ``token_id_fields`` /
``signed_token_ids``) is a class-level table the registry or a validator reads off the
class: ``dataclasses.fields`` does not list it and no model is built from it, so it was
reported dead for the wrong reason.  It is skipped in every spelling, on seeded configs
and on the three real ones the LCD-1132 tables were reported on.
"""

import ast
import sys
import textwrap
from pathlib import Path

import pytest

from tools import check_dead_config_fields as dead

_MODELS = Path(dead.MODELS_ROOT)

_CONFIG = """
import typing
import typing as t
from dataclasses import dataclass
from typing import ClassVar

@dataclass(frozen=True)
class WidgetConfig(ModelConfig):
    model_type: ClassVar[str] = "widget"
    a: typing.ClassVar[tuple[str, ...]] = ("x",)
    b: t.ClassVar[int] = 1
    c: ClassVar = 2
    d: ClassVar[int]
    width: int = 8
    names: tuple[str, ...] = ()
    _private: int = 0
"""


def _family(root: Path, config: str, model: str = "cfg.width\n") -> Path:
    family = root / "vision" / "widget"
    family.mkdir(parents=True)
    (family / "_config.py").write_text(textwrap.dedent(config))
    (family / "_model.py").write_text(model)
    return family


def test_a_class_var_is_not_a_declared_field_in_any_spelling(tmp_path: Path) -> None:
    family = _family(tmp_path, _CONFIG)
    assert dead._declared_fields(family / "_config.py") == ["width", "names"]


@pytest.mark.parametrize(
    "annotation",
    ["ClassVar[str]", "typing.ClassVar[str]", "ClassVar", "t.ClassVar[tuple[int, ...]]"],
)
def test_the_spellings_of_class_var(annotation: str) -> None:
    node = ast.parse(f"x: {annotation}").body[0]
    assert isinstance(node, ast.AnnAssign) and dead._is_class_var(node.annotation)


@pytest.mark.parametrize(
    "annotation", ["int", "tuple[int, ...]", "Literal['a']", "list[ClassVar]", "Final[int]"]
)
def test_an_ordinary_annotation_is_not_a_class_var(annotation: str) -> None:
    node = ast.parse(f"x: {annotation}").body[0]
    assert isinstance(node, ast.AnnAssign) and not dead._is_class_var(node.annotation)


def _run(monkeypatch: pytest.MonkeyPatch, root: Path) -> int:
    monkeypatch.setattr(dead, "MODELS_ROOT", root)
    monkeypatch.setattr(sys, "argv", ["check_dead_config_fields"])
    return dead.main()


def test_an_unread_class_var_is_not_reported_dead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _family(tmp_path, _CONFIG, "cfg.width\ncfg.names\n")
    assert _run(monkeypatch, tmp_path) == 0
    assert "OK" in capsys.readouterr().out


def test_an_unread_field_beside_the_class_vars_still_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The skip is for ``ClassVar`` only: a real field nothing reads is still the failure the tool exists for."""
    _family(tmp_path, _CONFIG, "cfg.width\n")
    assert _run(monkeypatch, tmp_path) == 1
    reported = capsys.readouterr().err
    assert "widget.names" in reported
    for skipped in ("model_type", "widget.a", "widget.b", "widget.c", "widget.d"):
        assert skipped not in reported


@pytest.mark.parametrize(
    ("family", "class_var"),
    [
        ("text/bert", "signed_token_ids"),
        ("text/roformer", "signed_token_ids"),
        ("text/t5", "token_id_fields"),
    ],
)
def test_the_lcd_1132_token_id_tables_are_no_longer_reported(family: str, class_var: str) -> None:
    """The three names the tool reported: each is a ``ClassVar`` on a real config, and a real
    field (``pad_token_id``) of the same config is still counted."""
    declared = dead._declared_fields(_MODELS / family / "_config.py")
    assert class_var not in declared and "model_type" not in declared
    assert "pad_token_id" in declared
