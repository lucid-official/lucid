"""Writes through one view of an alias, read through another, against the reference.

An alias that leaves the original's graph (``detach``, ``.data``,
``view(dtype)``, ``detach_``, what a custom ``Function`` hands back) is a new
base: its views are tracked among themselves and against it, and the original
never sees them.
"""

from types import ModuleType
from typing import Any, Callable

import pytest

import lucid

pytestmark = pytest.mark.parity


def _function(lib: ModuleType, body: Callable[[Any], Any]) -> Any:
    def forward(ctx: object, x: Any) -> Any:
        return body(x)

    def backward(ctx: object, g: Any) -> Any:
        return g.reshape(4)

    hooks = {"forward": staticmethod(forward), "backward": staticmethod(backward)}
    return type("_Node", (lib.autograd.Function,), hooks)


def _detach_in_place(lib: ModuleType, y: Any) -> Any:
    x = y * 1.0
    x.detach_()
    return x


def _under_no_grad(lib: ModuleType, y: Any) -> Any:
    with lib.no_grad():
        return y[0:]


def _function_under_no_grad(lib: ModuleType, y: Any) -> Any:
    node = _function(lib, lambda x: x)
    with lib.no_grad():
        return node.apply(y)


def _function_of_detach(lib: ModuleType, y: Any) -> Any:
    return _function(lib, lambda x: x.detach()[0:]).apply(y)


_ALIASES: dict[str, Callable[[ModuleType, Any], Any]] = {
    "detach": lambda lib, y: y.detach(),
    "data": lambda lib, y: y.data,
    "view_dtype": lambda lib, y: y.view(lib.float32),
    "detach_": _detach_in_place,
    "no_grad_view": _under_no_grad,
    "function_no_grad": _function_under_no_grad,
    "function_detach": _function_of_detach,
}


# A write the reference refuses on principle and that is not about which graph
# an alias belongs to (any view a ``Function`` returns).  Lucid allows it, so
# what it computes is held to the reference's answer for the nearest form it
# does allow.
def _function_copy(lib: ModuleType, y: Any) -> Any:
    return _function(lib, lambda x: x.detach().clone()).apply(y)


def _allowed_form(alias: str, read: str) -> Callable[[ModuleType, Any], Any] | None:
    if alias == "function_detach":
        # ``y`` still shares the buffer the output was written through.
        return _ALIASES["detach"] if read == "original" else _function_copy
    return None


def _setitem(v: Any, src: Any) -> None:
    v[:] = src


_WRITES: dict[str, Callable[[Any, Any], None]] = {
    "copy_": lambda v, src: v.copy_(src),
    "add_": lambda v, src: v.add_(src),
    "mul_": lambda v, src: v.mul_(src),
    "setitem": _setitem,
    "zero_": lambda v, src: v.zero_(),
}


def _grad(t: Any) -> object:
    return None if t.grad is None else t.grad.tolist()


def _run(
    lib: ModuleType, device: str, make: Callable[[ModuleType, Any], Any], write: str, read: str
) -> list[object]:
    """What a reader sees after a write: values, graph membership and gradients."""
    w = lib.ones(4, device=device, requires_grad=True)
    y = w * 2.0
    leaf = lib.full((3,), 3.0, device=device, requires_grad=True)
    seen: list[object] = []
    try:
        d = make(lib, y)
        target = d[1:]
        sibling = d[0:3]
        seen.append("write")
        _WRITES[write](target, leaf * 1.0)
        seen.append("read")
        t = {"sibling": sibling, "alias": d, "original": y}[read]
        seen.append((bool(t.requires_grad), t.tolist()))
        if t.requires_grad:
            seen.append("backward")
            t.sum().backward()
        seen.append((_grad(leaf), _grad(w)))
    except RuntimeError:
        seen.append("refused")
    return seen


@pytest.mark.parametrize("read", ["sibling", "alias", "original"])
@pytest.mark.parametrize("write", _WRITES)
@pytest.mark.parametrize("alias", _ALIASES)
def test_parity(ref: ModuleType, device: str, alias: str, write: str, read: str) -> None:
    mine = _run(lucid, device, _ALIASES[alias], write, read)
    theirs = _run(ref, "cpu", _ALIASES[alias], write, read)
    allowed = _allowed_form(alias, read)
    if allowed is not None:
        assert theirs == ["write", "refused"]
        theirs = _run(ref, "cpu", allowed, write, read)
    assert mine == theirs


def _leaf(lib: ModuleType, device: str, n: int) -> Any:
    return lib.ones(n, device=device, requires_grad=True)


def _second_write_through_a_view_of_a_view(lib: ModuleType, device: str) -> object:
    y = _leaf(lib, device, 4) * 1
    src = _leaf(lib, device, 3)
    v = y.detach()[1:]
    v.add_(src * 1)
    u = v[0:3]
    u.mul_(3)
    v.sum().backward()
    return _grad(src)


def _copy_read_through_a_longer_sibling(lib: ModuleType, device: str) -> object:
    y = _leaf(lib, device, 4) * 1
    src = _leaf(lib, device, 2)
    d = y.detach()
    a, b = d[0:2], d[0:4]
    a.copy_(src * 2)
    b.sum().backward()
    return _grad(src)


def _state_buffer_after_detach_(lib: ModuleType, device: str) -> object:
    x = lib.zeros(4, device=device)
    x.detach_()
    src = _leaf(lib, device, 2)
    a, b = x[0:2], x[0:4]
    a.copy_(src * 2)
    b.sum().backward()
    return _grad(src)


def _reshape_after_detach_(lib: ModuleType, device: str) -> object:
    x = _leaf(lib, device, 4) * 1
    x.detach_()
    src = _leaf(lib, device, 4)
    r = x.reshape(2, 2)
    x.add_(src * 1)
    r.sum().backward()
    return _grad(src)


def _view_made_before_detach_(lib: ModuleType, device: str) -> object:
    x = _leaf(lib, device, 4) * 1
    v = x[1:]
    x.detach_()
    src = _leaf(lib, device, 3)
    x[1:].add_(src * 1)
    v.sum().backward()
    return (bool(v.requires_grad), bool(x.requires_grad), _grad(src))


def _function_output_under_no_grad(lib: ModuleType, device: str) -> object:
    node = _function(lib, lambda x: x * 1)
    with lib.no_grad():
        x = node.apply(_leaf(lib, device, 4))
    src = _leaf(lib, device, 2)
    a, b = x[0:2], x[0:4]
    a.copy_(src * 2)
    b.sum().backward()
    return _grad(src)


def _function_returning_a_view_of_detach(lib: ModuleType, device: str) -> object:
    w = _leaf(lib, device, 4)
    d = _function(lib, lambda x: x.detach().reshape(2, 2)).apply(w * 2)
    d.sum().backward()
    return (bool(d.requires_grad), _grad(w))


def _write_through_reaches_the_alias(lib: ModuleType, device: str) -> object:
    y = _leaf(lib, device, 4) * 1
    d = y.detach()
    d[1:].add_(_leaf(lib, device, 3) * 1)
    return (bool(d.requires_grad), bool(y.requires_grad), d.tolist())


def _views_of_an_alias_that_asks_for_grad(lib: ModuleType, device: str) -> object:
    d = (_leaf(lib, device, 4) * 1).detach()
    d.requires_grad_(True)
    try:
        d[1:].mul_(2)
    except RuntimeError:
        return "refused"
    return "written"


def _data_of_a_leaf(lib: ModuleType, device: str) -> object:
    w = _leaf(lib, device, 4)
    w.data[1:].mul_(2)
    w.sum().backward()
    return (w.tolist(), _grad(w))


def _detached_gradient(lib: ModuleType, device: str) -> object:
    w = _leaf(lib, device, 4)
    w.sum().backward()
    w.grad.detach()[1:].mul_(0.5)
    return _grad(w)


def _alias_detached_again_then_written(lib: ModuleType, device: str, name: str) -> object:
    w = _leaf(lib, device, 4)
    d = _ALIASES[name](lib, w * 2)
    v = d[0:2]
    d.detach_()
    d.copy_(w * 5)
    (v.sum() + d.sum() * 0).backward()
    return (bool(v.requires_grad), _grad(w))


def _view_of_a_detached_again_alias_written(lib: ModuleType, device: str, name: str) -> object:
    w = _leaf(lib, device, 4)
    d = _ALIASES[name](lib, w * 2)
    v = d[0:2]
    d.detach_()
    v.copy_(w[0:2] * 5)
    d.sum().backward()
    return (bool(d.requires_grad), _grad(w))


# The reference refuses ``detach_`` on a view, which these aliases are there.
_DETACHABLE = [n for n in _ALIASES if n not in ("no_grad_view", "function_detach")]


@pytest.mark.parametrize("name", _DETACHABLE)
@pytest.mark.parametrize(
    "case",
    [_alias_detached_again_then_written, _view_of_a_detached_again_alias_written],
    ids=["write_alias", "write_view"],
)
def test_detach_in_place_keeps_the_views(
    ref: ModuleType, device: str, name: str, case: Callable[[ModuleType, str, str], object]
) -> None:
    try:
        theirs = case(ref, "cpu", name)
    except RuntimeError:
        pytest.skip("the reference refuses detach_ on this form")
    assert case(lucid, device, name) == theirs


def _stranded_view(lib: ModuleType, device: str, grad_write: bool) -> object:
    w = _leaf(lib, device, 4)
    y = w * 2
    u = y.sum()
    d = y.detach()
    v = y.reshape(4)
    y.detach_()
    if grad_write:
        y.add_(_leaf(lib, device, 4) * 1)
    d[0:4].mul_(1.5)
    (u + (v * v).sum() * 0.01).backward()
    return _grad(w)


@pytest.mark.parametrize("grad_write", [False, True])
def test_a_view_its_base_left_loses_the_old_graph(
    ref: ModuleType, device: str, grad_write: bool
) -> None:
    assert _stranded_view(lucid, device, grad_write) == _stranded_view(ref, "cpu", grad_write)


@pytest.mark.parametrize("source", ["constant", "leaf"])
@pytest.mark.parametrize("through", ["view", "view_of_view"])
def test_a_write_through_a_no_grad_view_is_refused(
    ref: ModuleType, device: str, source: str, through: str
) -> None:
    def case(lib: ModuleType, dev: str) -> str:
        y = _leaf(lib, dev, 4) * 2
        with lib.no_grad():
            d = y[0:]
        target = d if through == "view" else d[1:]
        src = 1.0 if source == "constant" else _leaf(lib, dev, 4)[: target.shape[0]]
        try:
            target.add_(src)
        except RuntimeError:
            return "refused"
        return "written"

    assert case(lucid, device) == case(ref, "cpu") == "refused"


_CASES = [
    _second_write_through_a_view_of_a_view,
    _copy_read_through_a_longer_sibling,
    _state_buffer_after_detach_,
    _reshape_after_detach_,
    _view_made_before_detach_,
    _function_output_under_no_grad,
    _function_returning_a_view_of_detach,
    _write_through_reaches_the_alias,
    _views_of_an_alias_that_asks_for_grad,
    _data_of_a_leaf,
    _detached_gradient,
]


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.__name__.lstrip("_"))
def test_case_parity(
    ref: ModuleType, device: str, case: Callable[[ModuleType, str], object]
) -> None:
    assert case(lucid, device) == case(ref, "cpu")
