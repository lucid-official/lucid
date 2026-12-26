"""A linear or cubic resize weighs its taps as exact arithmetic says (LCD-1177).

The position of output sample ``d`` is a ratio of integers, and each of the
two linear weights is rounded once.  Placing it in floating point instead,
in several rounded steps, moves a weight by 1e-4 on an axis a few thousand
long.  The input alternates 0 and 1, so a resized value *is* one of the two
weights and can be held to it exactly.
"""

import warnings
from fractions import Fraction

import pytest

import lucid
import lucid.nn.functional as F
from lucid.compile._core.fallback import CompileFallbackWarning

_AXES = [(7, 13), (13, 7), (2155, 5387), (5387, 2155), (9000, 9001)]
# mode -> (spatial rank, resampled axis is the last one)
_MODES = {"linear": 1, "bilinear": 2, "trilinear": 3}


def _step(n: int, m: int, align_corners: bool, scale: float | None) -> Fraction:
    if align_corners:
        return Fraction(n - 1, m - 1)
    return 1 / Fraction(scale) if scale is not None else Fraction(n, m)


def _tap(
    n: int, d: int, step: Fraction, align_corners: bool, cubic: bool = False
) -> tuple[int, Fraction]:
    """The sample left of output ``d``'s exact position and the distance to it."""
    position = d * step
    if not align_corners:
        position = (d + Fraction(1, 2)) * step - Fraction(1, 2)
        if not cubic:
            position = max(position, Fraction(0))
    base = min(position.__floor__(), n - 1)
    return base, min(position - base, Fraction(1))


def _linear(n: int, m: int, align_corners: bool, scale: float | None) -> list[float]:
    """Each output of the alternating input: one weight, rounded once."""
    step = _step(n, m, align_corners, scale)
    out = []
    for d in range(m):
        base, frac = _tap(n, d, step, align_corners)
        if base == n - 1:
            out.append(float(base % 2))
        else:
            out.append(float(1 - frac if base % 2 else frac))
    return out


def _alternating(n: int, rank: int, device: str, dtype: lucid.dtype) -> lucid.Tensor:
    values = lucid.tensor([float(i % 2) for i in range(n)], dtype=dtype, device=device)
    return values.reshape(1, 1, *([1] * (rank - 1)), n)


def _rounded(values: list[float], dtype: lucid.dtype) -> list[float]:
    return lucid.tensor(values, dtype=dtype).tolist()


def _dtypes(device: str) -> list[lucid.dtype]:
    return [lucid.float32] if device == "metal" else [lucid.float32, lucid.float64]


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("n, m", _AXES)
@pytest.mark.parametrize("mode", list(_MODES))
def test_weights_are_rounded_once(
    device: str, mode: str, n: int, m: int, align_corners: bool
) -> None:
    rank = _MODES[mode]
    for dtype in _dtypes(device):
        got = F.interpolate(
            _alternating(n, rank, device, dtype),
            size=(1,) * (rank - 1) + (m,),
            mode=mode,
            align_corners=align_corners,
        )
        want = _linear(n, m, align_corners, None)
        assert got.reshape(-1).tolist() == _rounded(want, dtype)


@pytest.mark.parametrize("n, scale", [(7, 13 / 7), (2835, 0.379), (4521, 1.1)])
@pytest.mark.parametrize("mode", list(_MODES))
def test_a_scale_factor_is_placed_the_same_way(
    device: str, mode: str, n: int, scale: float
) -> None:
    rank = _MODES[mode]
    for dtype in _dtypes(device):
        got = F.interpolate(
            _alternating(n, rank, device, dtype),
            scale_factor=(1.0,) * (rank - 1) + (scale,),
            mode=mode,
            align_corners=False,
        )
        m = got.shape[-1]
        # A factor that agrees with ``m / n`` in the accumulation type is
        # read as that ratio, as the engine kernel reads it.
        same = lucid.tensor(1.0 / scale, dtype=dtype).item() == (
            lucid.tensor(n / m, dtype=dtype).item()
        )
        want = _linear(n, m, False, None if same else scale)
        assert got.reshape(-1).tolist() == pytest.approx(
            _rounded(want, dtype), rel=0, abs=0.0 if dtype == lucid.float32 else 1e-15
        )


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("mode", list(_MODES))
def test_backward_uses_the_same_weights(device: str, mode: str, align_corners: bool) -> None:
    n, m, rank = 2155, 5387, _MODES[mode]
    x = _alternating(n, rank, device, lucid.float32).requires_grad_(True)
    out = F.interpolate(
        x, size=(1,) * (rank - 1) + (m,), mode=mode, align_corners=align_corners
    ).reshape(-1)
    step = _step(n, m, align_corners, None)
    for d in (1, 2001, 5380):
        (grad,) = lucid.autograd.grad(out[d], x, retain_graph=True)
        base, frac = _tap(n, d, step, align_corners)
        want = _rounded([float(1 - frac), float(frac)], lucid.float32)
        assert grad.reshape(-1)[base : base + 2].tolist() == want


@pytest.mark.parametrize("align_corners", [True, False])
def test_cubic_taps_sit_at_the_exact_position(device: str, align_corners: bool) -> None:
    n, m = 2155, 5387
    got = F.interpolate(
        _alternating(n, 2, device, lucid.float32),
        size=(1, m),
        mode="bicubic",
        align_corners=align_corners,
    )
    step = _step(n, m, align_corners, None)
    a = Fraction(-3, 4)

    def kernel(t: Fraction) -> Fraction:
        t = abs(t)
        if t <= 1:
            return ((a + 2) * t - (a + 3)) * t * t + 1
        return ((a * t - 5 * a) * t + 8 * a) * t - 4 * a

    want = []
    for d in range(m):
        base, frac = _tap(n, d, step, align_corners, cubic=True)
        want.append(
            float(sum(kernel(frac - k) * (min(max(base + k, 0), n - 1) % 2) for k in (-1, 0, 1, 2)))
        )
    assert got.reshape(-1).tolist() == pytest.approx(want, rel=0, abs=5e-7)


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("mode", list(_MODES))
def test_compiled_weights(mode: str, align_corners: bool) -> None:
    if not lucid.metal.is_available():
        pytest.skip("compiles on Metal only")
    n, m, rank = 2155, 5387, _MODES[mode]
    x = _alternating(n, rank, "metal", lucid.float32)
    size = (1,) * (rank - 1) + (m,)
    compiled = lucid.compile(
        lambda t: F.interpolate(t, size=size, mode=mode, align_corners=align_corners)
    )
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        compiled(x)
        got = compiled(x)
    assert got.reshape(-1).tolist() == _rounded(_linear(n, m, align_corners, None), lucid.float32)
