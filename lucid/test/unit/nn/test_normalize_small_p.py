"""LCD-1229: order below 1 in ``F.normalize``, and order 0 in ``cdist`` / ``pdist``.

``|x|^p`` has an infinite slope at 0 for ``p < 1``; the one-dim kernel of
``normalize`` met it with a zero factor and answered ``nan`` (everywhere at
``p=0``, whose value was wrong too).  The count ``cdist(p=0)`` returns was off
the graph, so ``backward`` raised.  The expected numbers are the reference's.
"""

import pytest

import lucid
import lucid.nn.functional as F

X = [[1.0, 0.0, -2.0], [3.0, 4.0, 0.0]]
W = [[1.0, 1.0, -2.0], [0.0, 4.0, 5.0]]
Y = [[1.0, 0.0, 2.0], [0.0, 4.0, 5.0]]

EXPECTED = {
    0.0: ([[0.5, 0.0, -1.0], [1.5, 2.0, 0.0]], [[0.5, 0.5, -1.0], [0.0, 2.0, 2.5]]),
    0.5: (
        [[0.17157285, 0.0, -0.3431457], [0.21539031, 0.28718707, 0.0]],
        [[-0.18376614, 0.17157285, -0.0918831], [-0.17771198, 0.13328399, 0.35898384]],
    ),
}


def _flat(t: lucid.Tensor) -> list[float]:
    return [v for row in t.tolist() for v in row]


def _same(t: lucid.Tensor, rows: list[list[float]]) -> None:
    assert _flat(t) == pytest.approx([v for row in rows for v in row], abs=1e-6)


@pytest.mark.parametrize("p", sorted(EXPECTED))
@pytest.mark.parametrize("dim", [1, -1, (1,)])
def test_normalize_small_order_value_and_gradient(device: str, p: float, dim: object) -> None:
    value, grad = EXPECTED[p]
    x = lucid.tensor(X, device=device, requires_grad=True)
    out = F.normalize(x, p=p, dim=dim)
    (out * lucid.tensor(W, device=device)).sum().backward()
    _same(out, value)
    _same(x.grad, grad)


@pytest.mark.parametrize("p", [-2.0, -0.5, 0.0, 0.5])
def test_normalize_small_order_zero_slice_takes_the_floor(device: str, p: float) -> None:
    """A slice of norm 0 divides by ``eps``, so its gradient is ``w / eps``."""
    x = lucid.zeros(1, 3, device=device, requires_grad=True)
    out = F.normalize(x, p=p, eps=0.5)
    (out * lucid.tensor([[1.0, 2.0, 3.0]], device=device)).sum().backward()
    _same(out, [[0.0, 0.0, 0.0]])
    _same(x.grad, [[2.0, 4.0, 6.0]])


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16])
def test_normalize_small_order_half(device: str, dtype: lucid.dtype) -> None:
    value, grad = EXPECTED[0.0]
    x = lucid.tensor(X, dtype=dtype, device=device, requires_grad=True)
    out = F.normalize(x, p=0)
    (out * lucid.tensor(W, dtype=dtype, device=device)).sum().backward()
    assert out.dtype == dtype
    _same(out, value)
    _same(x.grad, grad)


def test_normalize_small_order_create_graph(device: str) -> None:
    x = lucid.tensor(X, device=device, requires_grad=True)
    out = F.normalize(x, p=0)
    (first,) = lucid.autograd.grad((out * out).sum(), x, create_graph=True)
    first.sum().backward()
    # out = x / 2: the first derivative is x / 2 and its sum's is 1 / 2.
    _same(first, [[0.5, 0.0, -1.0], [1.5, 2.0, 0.0]])
    _same(x.grad, [[0.5] * 3] * 2)


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, float("inf"), float("nan")])
def test_normalize_orders_from_one_stay_on_the_kernel(
    monkeypatch: pytest.MonkeyPatch, p: float
) -> None:
    from lucid._C import engine as _C_engine

    calls: list[float] = []
    kernel = _C_engine.nn.lp_normalize

    def counting(x: object, order: float, dim: int, eps: float) -> object:
        calls.append(order)
        return kernel(x, order, dim, eps)

    monkeypatch.setattr(_C_engine.nn, "lp_normalize", counting)
    F.normalize(lucid.tensor(X), p=p)
    F.normalize(lucid.tensor(X), p=0.5)
    assert len(calls) == 1


@pytest.mark.parametrize("op", ["cdist", "pdist"])
def test_order_zero_distance_has_zero_gradients(device: str, op: str) -> None:
    a = lucid.tensor(X, device=device, requires_grad=True)
    b = lucid.tensor(Y, device=device, requires_grad=True)
    if op == "cdist":
        out = lucid.cdist(a, b, p=0)
        _same(out, [[1.0, 3.0], [3.0, 2.0]])
        leaves = [a, b]
    else:
        out = F.pdist(a, p=0)
        assert out.tolist() == [3.0]
        leaves = [a]
    out.sum().backward()
    for leaf in leaves:
        _same(leaf.grad, [[0.0] * 3] * 2)


def test_order_zero_cdist_one_grad_input_and_no_grad_mode() -> None:
    a = lucid.tensor(X, requires_grad=True)
    b = lucid.tensor(Y)
    lucid.cdist(a, b, p=0).sum().backward()
    _same(a.grad, [[0.0] * 3] * 2)
    assert b.grad is None
    with lucid.no_grad():
        assert not lucid.cdist(a, b, p=0).requires_grad
    assert not lucid.cdist(b, b, p=0).requires_grad


@pytest.mark.parametrize("rows", [0, 1])
def test_pdist_without_pairs_is_still_on_the_graph(device: str, rows: int) -> None:
    x = lucid.zeros(rows, 3, device=device, requires_grad=True)
    out = F.pdist(x, p=2)
    assert out.shape == (0,) and out.dtype == x.dtype
    out.sum().backward()
    assert x.grad.shape == (rows, 3)
    assert x.grad.sum().item() == 0.0
