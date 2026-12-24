"""The backward of ``eig`` and ``eigvals`` against answers it did not compute (LCD-1079).

The eigenvalues: ``sum(w ** 2)`` is ``tr(A @ A)``, whose gradient is ``2 Aᵀ``.  The eigenvectors:
a weighted sum of ``|V| ** 2`` does not depend on a phase, and is compared with central
differences in float64.  Both matrices have a complex conjugate pair in their spectrum.
"""

import pytest

import lucid

_PAIR = [[1.0, -2.0, 0.5], [2.0, 1.0, 0.0], [0.25, -0.5, -1.0]]
_WEIGHT = [[1.0, -2.0, 0.5], [0.0, 3.0, 1.0], [-1.0, 0.25, 2.0]]


def test_the_square_sum_of_eigenvalues_has_twice_the_transpose(device: str) -> None:
    a = lucid.tensor([_PAIR, _WEIGHT], device=device, requires_grad=True)
    w = lucid.linalg.eigvals(a)
    lucid.real(w * w).sum().backward()
    assert a.grad is not None
    assert lucid.allclose(a.grad, 2 * a.detach().mT, atol=1e-4)


def _vector_loss(a: lucid.Tensor) -> lucid.Tensor:
    v = lucid.linalg.eig(a)[1]
    weight = lucid.tensor(_WEIGHT, dtype=a.dtype, device=a.device)
    return ((lucid.real(v) ** 2 + lucid.imag(v) ** 2) * weight).sum()


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float64])
def test_the_eigenvector_gradient_is_the_central_difference(
    device: str, dtype: lucid.dtype
) -> None:
    if device == "metal" and dtype == lucid.float64:
        pytest.skip("Metal has no float64")
    a = lucid.tensor(_PAIR, dtype=dtype, device=device, requires_grad=True)
    _vector_loss(a).backward()
    assert a.grad is not None
    step = 1e-5
    for i in range(3):
        for j in range(3):
            ends = []
            for sign in (1.0, -1.0):
                moved = [row[:] for row in _PAIR]
                moved[i][j] += sign * step
                ends.append(_vector_loss(lucid.tensor(moved, dtype=lucid.float64)).item())
            difference = (ends[0] - ends[1]) / (2 * step)
            assert a.grad[i, j].item() == pytest.approx(difference, abs=1e-4), (i, j)
