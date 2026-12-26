"""A default a stub states is the default the runtime binds (LCD-1193).

``lucid/__init__.pyi`` and ``lucid/_tensor/tensor.pyi`` once gave
``Tensor.cummax`` the form ``dim: int | None = None``, which the runtime
refused, and ``lucid.cummax`` the form ``dim: int = ...``, which hid the
value.  The reference requires ``dim`` for the scans and the normalisers.

The last section holds the whole class (LCD-1200): no public op may require
fewer, or more, arguments than the reference does.
"""

import annotationlib
import ast
import inspect
import re
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

import lucid
import lucid.autograd
import lucid.fft
import lucid.func
import lucid.linalg
import lucid.nn.functional
import lucid.nn.init
import lucid.nn.utils.rnn
import lucid.signal.windows
import lucid.special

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


#: Methods that do not read as their free function with the first argument taken off.
_OWN_METHOD_FORM = {
    "repeat_interleave": "the free function's counts form leaves repeats out; the method does not"
}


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
    free = None if name in _OWN_METHOD_FORM else getattr(lucid, name, None)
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


# ── required arguments, against the reference ─────────────────────────────

_NO_SIZE = "Lucid reads no size as (), so zeros(*x.shape) works for a 0-d x"

#: Ops whose number of required arguments differs from the reference's, and why.
_REQUIRED_DIFFERS = {
    **dict.fromkeys(
        ("lucid.zeros", "lucid.ones", "lucid.empty", "lucid.rand", "lucid.randn"), _NO_SIZE
    ),
    **dict.fromkeys(
        ("Tensor.new_zeros", "Tensor.new_ones", "Tensor.new_empty", "Tensor.sum_to_size"), _NO_SIZE
    ),
    "Tensor.view": "size or dtype: the signature shows both as optional; neither is refused",
    "lucid.randint": "randint(high, size) is accepted; the signature shows the (low, high, size) form",
    "lucid.randint_like": "low has a default; the body refuses a call with no bound",
    "nn.functional.multi_head_attention_forward": (
        "wider: a projection weight left out is made by the function"
    ),
}

#: The reference refuses a call with no arguments for another reason, so its
#: required arguments cannot be read.
_UNREADABLE = {
    "lucid.cartesian_prod",
    "lucid.meshgrid",
    "Tensor.bincount",
    "Tensor.clamp",
    "Tensor.clamp_",
    "Tensor.clip",
    "Tensor.clip_",
    "Tensor.pin_memory",
}


_UNSIGNED = (TypeError, ValueError)
_REFUSED_OTHERWISE = (RuntimeError, NotImplementedError)


def _split_parameters(text: str) -> list[str]:
    parts, depth, current = [], 0, ""
    for char in text:
        depth += (char in "([{") - (char in ")]}")
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    return [part for part in (*parts, current.strip()) if part not in ("", "*", "...")]


def _required_in(overload: str) -> int:
    inner = overload[overload.index("(") + 1 : overload.rindex(")")]
    return sum(1 for part in _split_parameters(inner) if "=" not in part)


def _reference_required(obj: Callable[..., object]) -> int | None:
    """How many arguments ``obj`` requires, or ``None`` when it does not say.

    A builtin of the reference has no signature: it states one in the message
    that refuses a call with no arguments.
    """
    try:
        parameters = inspect.signature(obj).parameters.values()
    except _UNSIGNED:
        pass
    else:
        if not any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
            return sum(p.default is p.empty for p in parameters)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj()
    except TypeError as error:
        message = str(error)
        if missing := re.search(r"missing (\d+) required", message):
            return int(missing[1])
        if "expected one of:" in message:
            overloads = message.split("expected one of:", 1)[1].split("\n")
            return min(_required_in(line) for line in overloads if "(" in line)
        if "but expected (" in message:
            return _required_in(message.split("but expected ", 1)[1])
        return None
    except _REFUSED_OTHERWISE:
        return None
    return 0


def _lucid_required(obj: object) -> int | None:
    if not callable(obj) or (sig := _signature(obj)) is None:
        return None
    return sum(
        p.default is p.empty and p.kind is not p.VAR_POSITIONAL for p in sig.parameters.values()
    )


def _stub_required() -> dict[str, int]:
    """Required arguments of the ``Tensor`` stubs, for methods read through a catch-all."""
    found: dict[str, int] = {}
    for node in _definitions(_ROOT / "_tensor/tensor.pyi", "Tensor"):
        count = sum(default is None for _, default in _defaults(node))
        found[node.name] = min(count, found.get(node.name, count))
    return found


def _public_ops(ref: ModuleType) -> Iterator[tuple[str, int, int | None]]:
    """``(name, required by Lucid, required by the reference)`` for every shared op."""
    spaces = [
        ("lucid", lucid, ref),
        ("nn.functional", lucid.nn.functional, ref.nn.functional),
        ("nn.init", lucid.nn.init, ref.nn.init),
        ("nn.utils", lucid.nn.utils, ref.nn.utils),
        ("nn.utils.rnn", lucid.nn.utils.rnn, ref.nn.utils.rnn),
        ("linalg", lucid.linalg, ref.linalg),
        ("fft", lucid.fft, ref.fft),
        ("special", lucid.special, ref.special),
        ("signal.windows", lucid.signal.windows, ref.signal.windows),
        ("autograd", lucid.autograd, ref.autograd),
        ("func", lucid.func, ref.func),
    ]
    for prefix, ours, theirs in spaces:
        for name in sorted(getattr(ours, "__all__", dir(ours))):
            obj, other = getattr(ours, name, None), getattr(theirs, name, None)
            if name.startswith("_") or isinstance(obj, type) or isinstance(other, type):
                continue
            if callable(other) and (required := _lucid_required(obj)) is not None:
                yield f"{prefix}.{name}", required, _reference_required(other)
    stubs, x = _stub_required(), lucid.ones((2, 2))
    for name in sorted(dir(lucid.Tensor)):
        if name.startswith("_") or isinstance(inspect.getattr_static(lucid.Tensor, name), property):
            continue
        # A fresh tensor each time: some of these calls change the one they are on.
        other = getattr(ref.ones(2, 2), name, None)
        if not callable(other) or not callable(getattr(lucid.Tensor, name)):
            continue
        required = _lucid_required(getattr(x, name))
        if required is None:
            free = _lucid_required(getattr(lucid, name, None))
            read_stub = free is None or name in _OWN_METHOD_FORM
            required = stubs.get(name) if read_stub else free - 1
        assert required is not None, f"Tensor.{name}: no signature to read"
        yield f"Tensor.{name}", required, _reference_required(other)


def test_required_arguments_are_the_reference_ones(ref: ModuleType) -> None:
    differs, unreadable, compared = {}, set(), 0
    for name, ours, theirs in _public_ops(ref):
        if theirs is None:
            unreadable.add(name)
            continue
        compared += 1
        if ours != theirs:
            differs[name] = (ours, theirs)
    assert compared > 1000
    assert unreadable <= _UNREADABLE
    assert {k: v for k, v in differs.items() if k not in _REQUIRED_DIFFERS} == {}
    assert set(_REQUIRED_DIFFERS) - set(differs) == set(), "stale allowlist entries"
