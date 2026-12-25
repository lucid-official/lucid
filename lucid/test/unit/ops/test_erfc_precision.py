"""erfc keeps its relative precision in the tail.

Written as ``1 - erf(x)`` it lost everything past x ≈ 4: ``erfc(4)`` came back
0, where the answer is 1.54e-8.
"""

import math

import pytest

import lucid

_XS = [-6.0, -2.0, -0.5, 0.0, 0.3, 1.0, 2.5, 4.0, 6.0, 9.0]


def test_erfc_matches_double_precision_relatively() -> None:
    got = lucid.erfc(lucid.tensor(_XS)).tolist()
    for x, value in zip(_XS, got):
        assert value == pytest.approx(math.erfc(x), rel=3e-6, abs=0), x


def test_erfc_gradient_is_the_gaussian_slope() -> None:
    xs = [-1.0, 0.0, 0.5, 3.0]
    x = lucid.tensor(xs, requires_grad=True)
    lucid.erfc(x).sum().backward()
    assert x.grad is not None
    for xi, gi in zip(xs, x.grad.tolist()):
        want = -2.0 / math.sqrt(math.pi) * math.exp(-xi * xi)
        assert gi == pytest.approx(want, rel=1e-4, abs=1e-9), xi


def test_erfc_in_float64_is_double_precision() -> None:
    # The Chebyshev fit is float32 grade; float64 has its own three forms.
    got = lucid.erfc(lucid.tensor(_XS, dtype=lucid.float64)).tolist()
    for x, value in zip(_XS, got):
        assert value == pytest.approx(math.erfc(x), rel=1e-10, abs=0), x


def _ulps(got: float, want: float) -> float:
    return abs(got - want) / math.ulp(want)


# ``math.erfc`` is itself up to 5 ulp from the exact value, which is what the
# bound has to leave room for.
_ULP_BOUND = 8.0


def test_erfc_float64_is_within_a_few_ulp_everywhere() -> None:
    # Dense around the places the form changes; the far end stops short of the
    # subnormal range, which the next test holds.
    spans = [(-6.0, 0.0), (0.0, 0.46875), (0.46875, 1.0), (1.0, 2.75), (2.75, 6.0)]
    xs = [lo + (hi - lo) * i / 4000 for lo, hi in spans for i in range(4000)]
    xs += [6.0 + 20.0 * i / 4000 for i in range(4001)]
    got = lucid.erfc(lucid.tensor(xs, dtype=lucid.float64)).tolist()
    worst = max((_ulps(v, math.erfc(x)), x) for x, v in zip(xs, got))
    assert worst[0] <= _ULP_BOUND, worst


def test_erfc_float64_special_values_and_underflow() -> None:
    xs = [math.inf, -math.inf, 30.0, 1e300, -1e300, 0.0, -0.0, math.nan]
    got = lucid.erfc(lucid.tensor(xs, dtype=lucid.float64)).tolist()
    assert got[:7] == [0.0, 2.0, 0.0, 0.0, 2.0, 1.0, 1.0]
    assert math.isnan(got[7])
    tiny = [26.5, 26.75, 27.0, 27.2]
    got = lucid.erfc(lucid.tensor(tiny, dtype=lucid.float64)).tolist()
    for x, value in zip(tiny, got):
        assert value == pytest.approx(math.erfc(x), rel=1e-11, abs=2e-323), x


def test_erfcx_float64_below_two_is_within_a_few_ulp() -> None:
    # On a grid of 2**-12 ``x²`` is exact, so ``math``'s product is a fair
    # reference; with any other ``x`` its ``exp`` carries the rounding.
    grid = [1.5 + i / 2**12 for i in range(2**11)]
    got = lucid.special.erfcx(lucid.tensor(grid, dtype=lucid.float64)).tolist()
    worst = max((_ulps(v, math.exp(x * x) * math.erfc(x)), x) for x, v in zip(grid, got))
    assert worst[0] <= _ULP_BOUND, worst
