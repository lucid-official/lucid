"""``backward`` through an order-0 norm runs and leaves the input's ``grad`` at None."""

from types import ModuleType

import pytest

import lucid


def _seen(fw: ModuleType, name: str, where: str, **kwargs: object) -> object:
    data = [1.0, 0.0, 2.0] if name == "norm" and not kwargs else [[1.0, 0.0], [2.0, 3.0]]
    x = fw.tensor(data, device=where, requires_grad=True)
    out = getattr(fw.linalg, name)(x, ord=0, **kwargs)
    out.sum().backward()
    again = getattr(fw.linalg, name)(x, ord=0, **kwargs)
    (grad,) = fw.autograd.grad(again.sum(), x, allow_unused=True)
    return out.tolist(), out.requires_grad, x.grad, grad


@pytest.mark.parity
@pytest.mark.parametrize("name", ["norm", "vector_norm"])
@pytest.mark.parametrize("kwargs", [{}, {"dim": 1}, {"dim": 1, "keepdim": True}])
def test_backward_as_the_reference(
    ref: ModuleType, device: str, name: str, kwargs: dict[str, object]
) -> None:
    assert _seen(lucid, name, device, **kwargs) == _seen(ref, name, "cpu", **kwargs)


def test_the_rest_of_the_graph_keeps_its_gradient(device: str) -> None:
    x = lucid.tensor([1.0, 0.0, 2.0], device=device, requires_grad=True)
    (lucid.linalg.vector_norm(x, 0) + (x * x).sum()).backward()
    assert x.grad is not None and x.grad.tolist() == [2.0, 0.0, 4.0]


def test_untaped_count_stays_untaped(device: str) -> None:
    x = lucid.tensor([1.0, 0.0], device=device)
    assert not lucid.linalg.vector_norm(x, 0).requires_grad
    with lucid.no_grad():
        assert not lucid.linalg.vector_norm(x.requires_grad_(True), 0).requires_grad
