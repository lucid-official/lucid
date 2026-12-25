"""LCD-1214: an infinite incoming gradient through ``linalg.norm``.

``norm`` rescales by the largest magnitude; taped, the scale's two zero-sum contributions were
``inf - inf``, so every entry came out ``nan``.  The class is every dispatch of ``norm`` beside
the norms it calls.
"""

import math
from collections.abc import Callable
from types import ModuleType

import pytest

import lucid

_INF = float("inf")
_X = [0.1, 0.5, -0.5, 0.0] * 20

_ROWS: dict[str, tuple[Callable[[ModuleType, object], object], tuple[int, ...]]] = {
    "norm": (lambda fw, t: fw.linalg.norm(t), (80,)),
    **{
        f"norm-ord-{o}": (lambda fw, t, o=o: fw.linalg.norm(t, ord=o), (80,))
        for o in (1, 2, 3, 1.5, 0.5, _INF, -_INF)
    },
    "norm-dim": (lambda fw, t: fw.linalg.norm(t, dim=1), (20, 4)),
    "norm-two-dims": (lambda fw, t: fw.linalg.norm(t, dim=(0, 1)), (8, 10)),
    "vector-norm": (lambda fw, t: fw.linalg.vector_norm(t), (80,)),
    "matrix-norm-fro": (lambda fw, t: fw.linalg.matrix_norm(t), (8, 10)),
    "norm-matrix-1": (lambda fw, t: fw.linalg.norm(t, ord=1), (8, 10)),
}


@pytest.mark.parity
@pytest.mark.parametrize("row", list(_ROWS))
def test_infinite_incoming_gradient(ref: ModuleType, device: str, row: str) -> None:
    call, shape = _ROWS[row]

    def run(fw: ModuleType, where: str) -> list[float]:
        x = fw.tensor(_X, device=where).reshape(shape).detach()
        x.requires_grad_(True)
        out = call(fw, x)
        (g,) = fw.autograd.grad(out, x, fw.full_like(out, _INF))
        return g.reshape(-1).tolist()

    got, want = run(lucid, device), run(ref, "cpu")
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        same = (math.isnan(g) and math.isnan(w)) or g == w
        assert same, f"{row}[{i}]: {g} != {w}"


@pytest.mark.parametrize("ord", [None, 1, 2, 3])
def test_rescaled_norm_keeps_first_and_second_derivatives(device: str, ord: int | None) -> None:
    x = lucid.tensor([3.0, -4.0, 0.5], device=device, requires_grad=True)
    out = lucid.linalg.norm(x) if ord is None else lucid.linalg.norm(x, ord=ord)
    (g,) = lucid.autograd.grad(out, x, create_graph=True)
    (h,) = lucid.autograd.grad(g.sum(), x)
    y = x.detach().requires_grad_(True)
    plain = lucid.linalg.vector_norm(y, ord=2 if ord is None else ord)
    (g2,) = lucid.autograd.grad(plain, y, create_graph=True)
    (h2,) = lucid.autograd.grad(g2.sum(), y)
    assert lucid.allclose(g, g2, atol=1e-6)
    assert lucid.allclose(h, h2, atol=1e-6)
