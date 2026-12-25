"""Each 2-D ``affine_grid`` base coordinate is the exact one rounded once (LCD-1177)."""

import warnings
from fractions import Fraction

import pytest

import lucid
import lucid.nn.functional as F
from lucid.compile._core.fallback import CompileFallbackWarning

_IDENTITY = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
_SIZES = [(1, 2), (5, 7), (13, 224)]


def _axis(n: int, align_corners: bool) -> list[float]:
    if n == 1:
        return [0.0]
    d = n - 1 if align_corners else n
    return [float(Fraction(2 * i + 1 - n, d)) for i in range(n)]


def _expected(
    h: int, w: int, align_corners: bool, dtype: lucid.dtype
) -> list[list[list[list[float]]]]:
    grid = [[[x, y] for x in _axis(w, align_corners)] for y in _axis(h, align_corners)]
    return lucid.tensor([grid], dtype=dtype).tolist()


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("h, w", _SIZES)
@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float16, lucid.bfloat16])
def test_coordinates_are_correctly_rounded(
    device: str, dtype: lucid.dtype, h: int, w: int, align_corners: bool
) -> None:
    theta = lucid.tensor(_IDENTITY, dtype=dtype, device=device)
    got = F.affine_grid(theta, (1, 1, h, w), align_corners=align_corners)
    assert got.tolist() == _expected(h, w, align_corners, dtype)


@pytest.mark.parametrize("align_corners", [True, False])
def test_backward_reads_the_same_coordinates(device: str, align_corners: bool) -> None:
    h, w = 5, 7
    xs = lucid.tensor(_axis(w, align_corners)).tolist()
    ys = lucid.tensor(_axis(h, align_corners)).tolist()
    theta = lucid.tensor(_IDENTITY, device=device, requires_grad=True)
    grid = F.affine_grid(theta, (1, 1, h, w), align_corners=align_corners)
    for row, col in [(0, 1), (3, 4), (4, 6)]:
        for create_graph in (False, True):
            (got,) = lucid.autograd.grad(
                grid[0, row, col, 0], theta, retain_graph=True, create_graph=create_graph
            )
            assert got.tolist() == [[[xs[col], ys[row], 1.0], [0.0, 0.0, 0.0]]]


@pytest.mark.parametrize("align_corners", [True, False])
def test_compiled_coordinates(align_corners: bool) -> None:
    if not lucid.metal.is_available():
        pytest.skip("compiles on Metal only")
    theta = lucid.tensor(_IDENTITY, device="metal")
    compiled = lucid.compile(
        lambda t: F.affine_grid(t, (1, 1, 13, 224), align_corners=align_corners)
    )
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        compiled(theta)
        got = compiled(theta)
    assert got.tolist() == _expected(13, 224, align_corners, lucid.float32)
