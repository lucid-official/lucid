"""``detach_`` on a view, and what views report afterwards (LCD-1280).

Where this differs from the reference the difference is intended; each case
says so.
"""

from typing import Callable

import pytest

import lucid
from lucid._tensor.tensor import Tensor


def _leaf(device: str) -> Tensor:
    return lucid.ones(4, device=device, requires_grad=True)


@pytest.mark.parametrize("of_a_view", [False, True], ids=["view", "base"])
def test_detach_in_place_on_either_side_of_a_view(device: str, of_a_view: bool) -> None:
    # The reference refuses to detach a view in place.  Here it is allowed and
    # acts as ``detach``: the other side keeps its graph, and a write through
    # it carries its gradient.  Many ops hand out a reshape of a temporary,
    # which must detach.
    w = _leaf(device)
    y = (w * 2).reshape(2, 2)
    row = y[0]
    cut, kept = (row, y) if of_a_view else (y, row)
    cut.detach_()
    assert not cut.requires_grad and kept.requires_grad
    kept.mul_(3.0)
    kept.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [6.0, 6.0, 0.0 + 6.0 * of_a_view, 0.0 + 6.0 * of_a_view]


OUTPUTS: dict[str, Callable[[Tensor], Tensor]] = {
    "matmul_vectors": lambda x: x @ x,
    "flatten": lambda x: x.flatten(),
    "max_pool": lambda x: lucid.nn.functional.max_pool2d(x.reshape(1, 2, 2), 2),
}


@pytest.mark.parametrize("out", OUTPUTS)
def test_an_op_output_detaches_in_place(device: str, out: str) -> None:
    y = OUTPUTS[out](_leaf(device) * 2)
    y.detach_()
    assert not y.requires_grad


@pytest.mark.parametrize("before", [True, False], ids=["before", "after"])
def test_a_view_of_a_detached_alias_of_a_parameter(device: str, before: bool) -> None:
    w = _leaf(device)
    p = lucid.nn.Parameter(w, requires_grad=False)
    if before:
        v = p[0:2]
    p.detach_()
    if not before:
        v = p[0:2]
    v.add_(1.0)
    assert p.tolist() == [2.0, 2.0, 1.0, 1.0]


def test_a_view_keeps_reporting_the_graph_its_base_left(device: str) -> None:
    w = _leaf(device)
    y = w * 2
    v = y[0:2]
    y.detach_()
    assert not y.requires_grad
    assert v.requires_grad
    v.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [2.0, 2.0, 0.0, 0.0]


def test_a_view_does_not_follow_its_base_asking_for_grad(device: str) -> None:
    # The reference reports True for ``v`` and then leaves ``d.grad`` unset.
    # Here ``v`` says what it is: nothing reaches ``d`` through it.
    d = (_leaf(device) * 2).detach()
    v = d[1:]
    d.requires_grad_(True)
    assert not v.requires_grad


def test_a_custom_function_view_can_be_written(device: str) -> None:
    # The reference refuses the write.  Here it is followed, and the gradient
    # is the one of the written value.
    class Same(lucid.autograd.Function):
        @staticmethod
        def forward(ctx: object, a: Tensor) -> Tensor:
            return a.view(-1)

        @staticmethod
        def backward(ctx: object, g: Tensor) -> Tensor:
            return g

    w = _leaf(device)
    out = Same.apply(w * 2)
    out.mul_(3.0)
    out.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [6.0] * 4


@pytest.mark.parametrize("through", ["view", "base"])
def test_a_no_grad_view_of_a_tensor_without_a_graph_follows_a_write(
    device: str, through: str
) -> None:
    # The reference refuses both the write and the read afterwards.  Here the
    # view is re-derived, so the gradient reaches what was written.
    w = _leaf(device)
    h = lucid.ones(4, device=device)
    with lucid.no_grad():
        v = h[0:2]
    if through == "view":
        v.add_(w[0:2] * 3.0)
        h.sum().backward()
    else:
        h.add_(w * 3.0)
        v.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [3.0, 3.0, 0.0, 0.0]


@pytest.mark.parametrize("contiguous", [True, False])
def test_conj_of_a_real_tensor_is_the_tensor(device: str, contiguous: bool) -> None:
    w = _leaf(device)
    h = (w * 2).reshape(2, 2)
    if not contiguous:
        h = h.T
    assert h.conj() is h
    assert lucid.conj(h).is_contiguous() == contiguous
    with lucid.no_grad():
        c = h.conj()
    c.mul_(3.0)
    h.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [6.0] * 4
