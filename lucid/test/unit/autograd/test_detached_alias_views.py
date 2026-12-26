"""A detached alias is the base of its own graph (LCD-1269).

``y.detach()``, ``y.data`` and ``y.view(dtype)`` read ``y``'s buffer without
its graph.  Views taken from one of them are followed against it, never
against ``y``: a write through them leaves ``y``'s gradient alone, and a write
to ``y`` gives them none.
"""

from typing import Callable

import pytest

import lucid
from lucid._tensor.tensor import Tensor

ALIASES: dict[str, Callable[[Tensor], Tensor]] = {
    "detach": lambda y: y.detach(),
    "data": lambda y: y.data,
    "view_dtype": lambda y: y.view(lucid.float32),
}
SUBS: dict[str, Callable[[Tensor], Tensor]] = {
    "slice": lambda a: a[0:1],
    "reshape": lambda a: a.reshape(16),
    "strided": lambda a: a[::2],
    "view_of_view": lambda a: a.reshape(16)[0:8][::2],
}


def _graph(device: str) -> tuple[Tensor, Tensor]:
    w = lucid.ones(4, 4, device=device, requires_grad=True)
    return w, w * 2


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("alias", ALIASES)
def test_a_write_through_leaves_the_gradient(device: str, alias: str, sub: str) -> None:
    w, y = _graph(device)
    s = SUBS[sub](ALIASES[alias](y))
    assert not s.requires_grad and s.grad_fn is None
    s.zero_()
    assert y.sum().item() == 32 - 2 * s.numel()
    y.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [[2.0] * 4] * 4


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("alias", ALIASES)
def test_a_write_to_the_base_gives_the_view_no_graph(device: str, alias: str, sub: str) -> None:
    w, y = _graph(device)
    s = SUBS[sub](ALIASES[alias](y))
    y.mul_(3)
    assert not s.requires_grad and s.grad_fn is None
    assert s.tolist() == lucid.full_like(s, 6.0).tolist()
    y.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [[6.0] * 4] * 4


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("alias", ALIASES)
def test_copy_from_a_source_with_grad_routes_nothing(device: str, alias: str, sub: str) -> None:
    w, y = _graph(device)
    s = SUBS[sub](ALIASES[alias](y))
    leaf = lucid.full_like(s, 5.0).requires_grad_(True)
    s.copy_(leaf * 1)
    y.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [[2.0] * 4] * 4
    assert leaf.grad is None


@pytest.mark.parametrize("alias", ALIASES)
def test_an_alias_that_asks_for_grad_has_ordinary_views(device: str, alias: str) -> None:
    _, y = _graph(device)
    a = ALIASES[alias](y)
    before = a[0:1]
    a.requires_grad_(True)
    after = a[0:1]
    assert after.requires_grad and after.grad_fn is not None
    assert not before.requires_grad
    with pytest.raises(RuntimeError):
        after.zero_()


@pytest.mark.parametrize("alias", ALIASES)
def test_a_saved_tensor_still_sees_a_write_through_a_sub_view(device: str, alias: str) -> None:
    w = lucid.ones(4, device=device, requires_grad=True)
    y = w * 2
    out = (y * y).sum()
    with pytest.raises(RuntimeError, match="shares storage|VersionMismatch"):
        ALIASES[alias](y)[0:1].zero_()
        out.backward()


def test_an_integer_view_stays_without_grad(device: str) -> None:
    w = lucid.ones(4, device=device, requires_grad=True)
    y = w * 2
    u = y.view(lucid.int32)[0:2]
    y.mul_(3)
    assert not u.requires_grad and u.grad_fn is None


def test_a_strided_half_view_survives_a_base_write(device: str) -> None:
    w = lucid.ones(4, device=device, requires_grad=True)
    y = w * 2
    u = y.view(lucid.float16)[::2]
    y.mul_(3)
    assert not u.requires_grad
    y.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [6.0] * 4


@pytest.mark.parametrize("alias", ALIASES)
def test_a_write_through_one_sub_view_reaches_a_sibling(device: str, alias: str) -> None:
    _, y = _graph(device)
    a = ALIASES[alias](y)
    first, whole = a[0:1], a[0:2]
    src = lucid.full((1, 4), 5.0, device=device, requires_grad=True)
    first.copy_(src * 1)
    whole.sum().backward()
    assert src.grad is not None
    assert src.grad.tolist() == [[1.0] * 4]


@pytest.mark.parametrize("alias", ALIASES)
@pytest.mark.parametrize("through", ["alias", "view"])
def test_detach_in_place_keeps_an_alias_and_its_views(
    device: str, alias: str, through: str
) -> None:
    w = lucid.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
    d = ALIASES[alias](w * 2)
    v = d[0:2]
    d.detach_()
    if through == "alias":
        d.copy_(w * 5)
        (v.sum() + d.sum() * 0).backward()
    else:
        v.copy_(w[0:2] * 5)
        d.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [5.0, 5.0, 0.0, 0.0]


@pytest.mark.parametrize("grad_write", [False, True])
def test_a_view_its_base_left_loses_the_old_graph(device: str, grad_write: bool) -> None:
    w = lucid.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
    y = w * 2
    u = y.sum()
    d = y.detach()
    v = y.reshape(4)
    y.detach_()
    if grad_write:
        y.add_(lucid.ones(4, device=device, requires_grad=True) * 1)
    d[0:4].mul_(1.5)
    (u + (v * v).sum() * 0.01).backward()
    assert w.grad is not None
    assert w.grad.tolist() == [2.0] * 4


@pytest.mark.parametrize("source", ["constant", "leaf"])
@pytest.mark.parametrize("through", ["view", "view_of_view"])
def test_a_write_through_a_no_grad_view_is_refused(device: str, source: str, through: str) -> None:
    y = lucid.ones(4, device=device, requires_grad=True) * 2
    with lucid.no_grad():
        d = y[0:]
    target = d if through == "view" else d[1:]
    src = (
        lucid.ones(target.shape[0], device=device, requires_grad=True) if source == "leaf" else 1.0
    )
    with pytest.raises(RuntimeError, match="under no_grad"):
        target.add_(src)


def test_a_write_to_a_custom_function_view_is_refused(device: str) -> None:
    class Same(lucid.autograd.Function):
        @staticmethod
        def forward(ctx: object, a: Tensor) -> Tensor:
            return a.view(-1)

        @staticmethod
        def backward(ctx: object, g: Tensor) -> Tensor:
            return g

    y = lucid.ones(4, device=device, requires_grad=True) * 2
    out = Same.apply(y)
    with pytest.raises(RuntimeError, match="custom Function"):
        out.add_(1.0)


def _frozen_leaf(device: str) -> Tensor:
    w = lucid.ones(4, device=device, requires_grad=True)
    with lucid.no_grad():
        v = w[0:2]
    w.requires_grad_(False)
    v.add_(1.0)
    return w[0:2]


def _frozen_weight_view(device: str) -> Tensor:
    w = lucid.nn.Linear(2, 2, device=device).weight
    with lucid.no_grad():
        v = w.view(-1)
    w.requires_grad_(False)
    v.zero_()
    return w + 2.0


def _parameter_made_frozen(device: str) -> Tensor:
    h = lucid.ones(4, device=device, requires_grad=True) * 2
    with lucid.no_grad():
        p = lucid.nn.Parameter(h, requires_grad=False)
    p.add_(1.0)
    return p - 1.0


def _parameter_then_frozen(device: str) -> Tensor:
    h = lucid.ones(4, device=device, requires_grad=True) * 2
    with lucid.no_grad():
        p = lucid.nn.Parameter(h)
    p.requires_grad_(False)
    p.mul_(2.0)
    return p - 2.0


def _data_swapped(device: str) -> Tensor:
    h = lucid.ones(4, device=device, requires_grad=True) * 2
    t = lucid.zeros(4, device=device)
    with lucid.no_grad():
        t.data = h
    t.add_(1.0)
    return t - 1.0


def _base_detached(device: str) -> Tensor:
    h = lucid.ones(4, device=device, requires_grad=True) * 2
    with lucid.no_grad():
        v = h[0:2]
    h.detach_()
    v.add_(1.0)
    return h[0:2] - 1.0


def _parameter_detached(device: str) -> Tensor:
    w = lucid.ones(4, device=device, requires_grad=True)
    p = lucid.nn.Parameter(w, requires_grad=False)
    p.detach_()
    p.add_(1.0)
    return p


def _data_swapped_then_detached(device: str) -> Tensor:
    w = lucid.ones(4, device=device, requires_grad=True)
    o = lucid.zeros(4, device=device)
    with lucid.no_grad():
        o.data = w
    o.detach_()
    o.add_(1.0)
    return o


@pytest.mark.parametrize(
    "case",
    [
        _frozen_leaf,
        _frozen_weight_view,
        _parameter_made_frozen,
        _parameter_then_frozen,
        _data_swapped,
        _base_detached,
        _parameter_detached,
        _data_swapped_then_detached,
    ],
    ids=lambda c: c.__name__.lstrip("_"),
)
def test_a_write_that_loses_no_gradient_is_allowed(
    device: str, case: Callable[[str], Tensor]
) -> None:
    out = case(device)
    assert out.tolist() == lucid.full_like(out, 2.0).tolist()


@pytest.mark.parametrize("frozen_in_no_grad", [False, True])
def test_a_parameter_made_of_a_computed_tensor_leaves_its_graph(
    device: str, frozen_in_no_grad: bool
) -> None:
    w = lucid.ones(4, device=device, requires_grad=True)
    h = w * 2
    with lucid.set_grad_enabled(not frozen_in_no_grad):
        p = lucid.nn.Parameter(h, requires_grad=False)
    p.mul_(2.0)
    h.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [2.0] * 4
