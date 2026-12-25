"""A default a stub states is the default the runtime binds (LCD-1193).

``lucid/__init__.pyi`` and ``lucid/_tensor/tensor.pyi`` once gave
``Tensor.cummax`` the form ``dim: int | None = None``, which the runtime
refused, and ``lucid.cummax`` the form ``dim: int = ...``, which hid the
value.  The reference requires ``dim`` for the scans and the normalisers.
"""

import annotationlib
import ast
import inspect
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import lucid

_ROOT = Path(__file__).parents[2]
_LITERALS = (bool, int, float, str, type(None))


def _definitions(path: Path, scope: str | None) -> Iterator[ast.FunctionDef]:
    body = ast.parse(path.read_text()).body
    if scope is not None:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == scope).body
    for node in body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            if not any(
                "property" in ast.unparse(d) or "setter" in ast.unparse(d)
                for d in node.decorator_list
            ):
                yield node


def _defaults(node: ast.FunctionDef) -> Iterator[tuple[str, ast.expr | None]]:
    args = node.args
    positional = args.posonlyargs + args.args
    first = len(positional) - len(args.defaults)
    for i, arg in enumerate(positional):
        if arg.arg != "self":
            yield arg.arg, args.defaults[i - first] if i >= first else None
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        yield arg.arg, default


def _signature(obj: Callable[..., object]) -> inspect.Signature | None:
    """The runtime signature, or ``None`` when the callable reads a catch-all."""
    sig = inspect.signature(obj, annotation_format=annotationlib.Format.STRING)
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return sig


def _runtime_parameters(
    name: str, scope: str | None
) -> tuple[dict[str, inspect.Parameter], bool] | None:
    """``name``'s runtime parameters, and whether they are the method's own.

    A ``Tensor`` method that reads a catch-all forwards to ``lucid.<name>``,
    so it is held to that signature after the first parameter.
    """
    owner = lucid if scope is None else lucid.Tensor
    obj = getattr(owner, name, None)
    if not callable(obj):
        return None
    sig = _signature(obj)
    if sig is not None:
        return dict(sig.parameters), True
    free = getattr(lucid, name, None)
    if scope is None or free is None or (sig := _signature(free)) is None:
        return None
    return dict(list(sig.parameters.items())[1:]), False


def _mismatches(path: Path, scope: str | None) -> list[str]:
    nodes = list(_definitions(path, scope))
    overloaded = {n.name for n in nodes if sum(m.name == n.name for m in nodes) > 1}
    found = []
    for node in nodes:
        runtime = _runtime_parameters(node.name, scope)
        if runtime is None:
            continue
        parameters, own = runtime
        for name, written in _defaults(node):
            param = parameters.get(name)
            where = f"{node.name}({name})"
            if param is None:
                if own:
                    found.append(f"{where}: no such runtime parameter")
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            value = param.default
            if written is None:
                # An overload may require what another one defaults.
                if value is not param.empty and node.name not in overloaded:
                    found.append(f"{where}: stub requires it, runtime has {value!r}")
            elif value is param.empty:
                found.append(f"{where}: runtime requires it, stub has a default")
            elif type(value) not in _LITERALS:
                if ast.unparse(written) != "...":
                    found.append(f"{where}: stub writes a value for {value!r}")
            else:
                text = ast.unparse(written)
                stated = ast.literal_eval(written)
                # ``1.0`` states an ``int`` default of 1; ``True`` does not.
                if stated != value or isinstance(stated, bool) != isinstance(value, bool):
                    found.append(f"{where}: stub has {text}, runtime {value!r}")
    return found


@pytest.mark.parametrize(
    ("stub", "scope"),
    [("__init__.pyi", None), ("_tensor/tensor.pyi", "Tensor")],
    ids=["functions", "methods"],
)
def test_stub_defaults_are_the_runtime_defaults(stub: str, scope: str | None) -> None:
    assert _mismatches(_ROOT / stub, scope) == []


_REQUIRES_DIM = ("cumsum", "cumprod", "cummax", "cummin", "logsumexp", "softmax", "log_softmax")


@pytest.mark.parametrize("name", _REQUIRES_DIM)
def test_dim_is_required(name: str) -> None:
    x = lucid.ones((2, 3))
    function, method = getattr(lucid, name), getattr(x, name)
    with pytest.raises(TypeError):
        function(x)
    with pytest.raises(TypeError):
        method()
    with pytest.raises(TypeError):
        function(x, None)
    with pytest.raises(TypeError):
        method(None)
    function(x, 0)
    method(dim=-1)


@pytest.mark.parametrize("name", ("cumsum_", "cumprod_"))
def test_dim_is_required_in_place(name: str) -> None:
    x = lucid.ones((2, 3))
    with pytest.raises(TypeError):
        getattr(x, name)()
    getattr(x, name)(0)
