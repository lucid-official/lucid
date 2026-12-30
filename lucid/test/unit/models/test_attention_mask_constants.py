"""No model file writes its own mask constant (LCD-1251).

``lucid.models._utils._attention_mask.attention_bias`` is the one place that
says what a hidden position is.  A finite stand-in of a model's own
(``-1e4``, ``-100``) leaks the hidden position once the scores are large, so
every model source is read and each spelling of such a constant refused.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

import lucid.models

_ROOT = Path(lucid.models.__file__).parent

#: A magnitude nobody subtracts or negates for any other purpose in a model.
_LARGE = 100.0

#: ``(file, source of the expression)`` pairs that are not attention masks.
_ALLOWED: dict[tuple[str, str], str] = {
    ("_sampling.py", "-1000000000.0"): "logit filtering before sampling",
    ("_sampling.py", "float('-inf')"): "logit filtering before sampling",
    (
        "_search.py",
        "-1000000000.0",
    ): "a beam's score out of the running, finite as in the reference",
    ("vision/yolo/_v3.py", "float('-inf')"): "pad fill of a max-pool",
}

_INFINITIES = ("float('-inf')", "-math.inf", "-lucid.inf", "float('-infinity')")


def _number(node: ast.expr) -> float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    return None


def _label_skips(tree: ast.Module) -> set[int]:
    """Ids of the ``-100`` nodes that are a loss's ``ignore_index``, or compared against."""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            found |= {id(k.value) for k in node.keywords if k.arg == "ignore_index"}
        elif isinstance(node, ast.Compare):
            found |= {id(side) for side in (node.left, *node.comparators)}
        elif isinstance(node, ast.IfExp) and ast.unparse(node.orelse) == "ignore_index":
            found.add(id(node.body))
        elif isinstance(node, ast.arguments):
            args = [*node.posonlyargs, *node.args]
            pairs = [
                *zip(args[len(args) - len(node.defaults) :], node.defaults, strict=True),
                *zip(node.kwonlyargs, node.kw_defaults, strict=True),
            ]
            found |= {id(default) for arg, default in pairs if arg.arg == "ignore_index"}
    return found


def _mask_constants(tree: ast.Module) -> Iterator[ast.expr]:
    """Expressions that spell a "hidden" score by hand."""
    ignored = _label_skips(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.expr) or id(node) in ignored:
            continue
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = _number(node.operand)
            if value is not None and value >= _LARGE:
                yield node
        # ``(mask - 1) * 1e9``
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for factor, other in ((node.left, node.right), (node.right, node.left)):
                value = _number(factor)
                if value is not None and value >= _LARGE and isinstance(other, ast.BinOp):
                    if isinstance(other.op, ast.Sub):
                        yield node
        if ast.unparse(node) in _INFINITIES:
            yield node
        if isinstance(node, ast.Attribute) and node.attr == "min":
            inner = node.value
            if isinstance(inner, ast.Call) and ast.unparse(inner.func).endswith("finfo"):
                yield node


def _spelled(tree: ast.Module) -> list[tuple[str, int]]:
    return [(ast.unparse(node), node.lineno) for node in _mask_constants(tree)]


def test_no_model_file_writes_a_mask_constant() -> None:
    found: list[str] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted(_ROOT.rglob("*.py")):
        name = path.relative_to(_ROOT).as_posix()
        for source, line in _spelled(ast.parse(path.read_text(encoding="utf-8"))):
            seen.add((name, source))
            if (name, source) not in _ALLOWED:
                found.append(f"{name}:{line}: {source}")
    assert not found, (
        "a hidden attention position is -inf from "
        "lucid.models._utils._attention_mask.attention_bias, not a constant:\n" + "\n".join(found)
    )
    assert set(_ALLOWED) <= seen, f"stale allow-list entries: {set(_ALLOWED) - seen}"


@pytest.mark.parametrize(
    "source",
    [
        "bias = (1.0 - mask) * -1e4",
        "bias = (mask - 1) * 1e9",
        "bias = nonzero * (-100.0)",
        "bias = lucid.full(shape, -10000.0)",
        "bias = lucid.where(keep, 0.0, float('-inf'))",
        "bias = lucid.finfo(x.dtype).min",
    ],
)
def test_the_scan_sees_each_spelling(source: str) -> None:
    assert _spelled(ast.parse(source))


@pytest.mark.parametrize(
    "source",
    [
        "loss = f(x, ignore_index=-100)",
        "def f(x, *, ignore_index: int = -100): pass",
        "skip = -100 if ignore_index is None else ignore_index",
        "keep = x == -100",
        "y = x * 100.0",
        "z = x[-1]",
    ],
)
def test_the_scan_leaves_other_numbers_alone(source: str) -> None:
    assert not _spelled(ast.parse(source))
