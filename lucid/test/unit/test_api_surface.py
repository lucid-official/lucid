"""H8, S7 and S9 hold on the public surface, read without importing it.

The rules live in ``tools/check_api_surface.py``; each is shown able to fail
on a small tree written here.
"""

from pathlib import Path

import pytest

from tools import check_api_surface as surface

_TREE = {
    surface.TOP: "__all__ = ['add']\n",
    surface.TOP_STUB: "def add() -> None: ...\n",
    surface.TENSOR_STUB: "class Tensor:\n    def add(self) -> None: ...\n",
    surface.NAMESPACES[0]: "__all__ = ['solve']\n",
    surface.NAMESPACES[1]: "__all__ = ['rearrange']\n",
    **{path: "__all__ = ['Linear', 'relu', 'SGD']\n" for path in surface.TIER_TWO},
}

# id: (file replaced, its text, the symbol reported)
_BROKEN = {
    "h8-top": (surface.TOP_STUB, "def solve() -> None: ...\n", "lucid.solve"),
    "h8-method": (
        surface.TENSOR_STUB,
        "class Tensor:\n    def rearrange(self) -> None: ...\n",
        "Tensor.rearrange",
    ),
    "s7-listed": (surface.TOP, "__all__ = ['Linear']\n", "Linear"),
    "s7-imported": (surface.TOP_STUB, "from lucid.optim import SGD as SGD\n", "SGD"),
    "s9-float": (surface.TOP, "__all__ = ['float']\n", "float"),
}


def _write(root: Path, changed: dict[str, str]) -> None:
    for path, text in (_TREE | changed).items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)


def test_the_small_tree_is_clean(tmp_path: Path) -> None:
    _write(tmp_path, {})
    assert surface.check(tmp_path, ()) == []


@pytest.mark.parametrize("path,text,symbol", _BROKEN.values(), ids=list(_BROKEN))
def test_each_rule_reports_its_violation(tmp_path: Path, path: str, text: str, symbol: str) -> None:
    _write(tmp_path, {path: text})
    assert [v.symbol for v in surface.check(tmp_path, ())] == [symbol]


@pytest.mark.parametrize("text", ["__all__ = sorted(globals())\n", "__all__ = [name]\n", "x = 1\n"])
def test_an_unreadable_surface_is_not_a_pass(tmp_path: Path, text: str) -> None:
    _write(tmp_path, {surface.TOP: text})
    with pytest.raises(surface.Unreadable):
        surface.check(tmp_path, ())


def test_an_exemption_nothing_needs_is_reported(tmp_path: Path) -> None:
    _write(tmp_path, {})
    stale = surface.Exemption(
        "one-path", surface.TOP_STUB, "lucid.gone", "2026-12-25", "why", "LCD-841"
    )
    assert [v.rule for v in surface.check(tmp_path, (stale,))] == ["stale-exemption"]


def test_the_tree_has_no_unexempted_violation() -> None:
    assert [str(v) for v in surface.check()] == []


def test_the_dtype_names_are_never_exempt() -> None:
    assert not {"float", "int", "bool"} & {e.symbol for e in surface.EXEMPTIONS}
