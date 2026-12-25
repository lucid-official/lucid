"""LCD-1214: ``polygamma`` of a large argument forms ``(n-1)! / x^n`` without ``exp(n log x)``.

Reference values are mpmath's at 60 digits.  Through ``exp(lgamma(n) - n log x)`` the error of the
exponent's rounding grew with ``n log x`` (tens of epsilons at ``x = 1e5``, a ``nan`` once ``n!``
left float32).
"""

import math

import pytest

import lucid
from lucid.special import polygamma

# (n, x, value at x in float64, value at float32(x))
_ROWS = [
    (1, 100000.0, 0.000010000050000166666667, 0.000010000050000166666667),
    (3, 100000.0, 2.0000300002e-15, 2.0000300002e-15),
    (3, 99999.5, 2.0000600011000150002e-15, 2.0000600011000150002e-15),
    (4, 100000.0, -6.0001200009999999999e-20, -6.0001200009999999999e-20),
    (8, 100000.0, -5.0402016030239999994e-37, -5.0402016030239999994e-37),
    (3, 1e16, 2.0000000000000003e-48, 1.999999836461474815e-48),
    (20, 1e16, -1.2164510040883212165e-303, -1.2164503409664630702e-303),
    (8, 1e17, -5.0400000000000002016e-133, -5.0400006327519074655e-133),
    (36, 31.625, -1.7290201154708128869e-14, -1.7290201154708128869e-14),
    (36, 100.0, -1.2307530340109277807e-32, -1.2307530340109277807e-32),
    (50, 31.625, -1.2085759094009831462e-12, -1.2085759094009831462e-12),
    (2, 0.5, -16.828796644234319996, -16.828796644234319996),
    (8, 56234.0, -5.0404535357504522085e-35, -5.0404535357504522085e-35),
    (13, 3162.0, 1.5195857582560326404e-37, 1.5195857582560326404e-37),
    (3, 5623413.5, 1.1246828015227884013e-20, 1.1246828015227884013e-20),
    (5, 5623413.5, 4.2678715399999122667e-33, 4.2678715399999122667e-33),
    (8, 7.5, -0.00082398346884921813584, -0.00082398346884921813584),
    (13, 0.05, 1.0202350878719992074e28, 1.0202348750343987868e28),
]
_EPS = {lucid.float32: 2.0**-23, lucid.float64: 2.0**-52}
_TINY = {lucid.float32: 1.2e-38, lucid.float64: 2.3e-308}


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float64], ids=["f32", "f64"])
def test_values_to_a_few_epsilons(device: str, dtype: lucid.dtype) -> None:
    if device == "metal" and dtype == lucid.float64:
        pytest.skip("no float64 on the GPU")
    for n, x, wide, narrow in _ROWS:
        want = narrow if dtype == lucid.float32 else wide
        if abs(want) < _TINY[dtype]:
            continue
        got = polygamma(n, lucid.tensor([x] * 70, dtype=dtype, device=device)).tolist()
        bound = (8 + n) * _EPS[dtype]
        for g in got:
            assert abs(g - want) <= bound * abs(want), (n, x, g, want)


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float64], ids=["f32", "f64"])
def test_range_ends(device: str, dtype: lucid.dtype) -> None:
    if device == "metal" and dtype == lucid.float64:
        pytest.skip("no float64 on the GPU")
    tiny, huge = (1e-30, 1e30) if dtype == lucid.float32 else (1e-300, 1e300)
    x = lucid.tensor([tiny, huge, float("inf"), float("nan")], dtype=dtype, device=device)
    for n in (2, 3, 8):
        small, large, at_inf, at_nan = polygamma(n, x).tolist()
        assert math.isinf(small) and (small > 0) == (n % 2 == 1)
        assert large == 0.0 and at_inf == 0.0
        assert math.isnan(at_nan)


@pytest.mark.parametrize("n", [35, 36, 50, 100])
def test_orders_past_float32_factorials_are_not_nan(device: str, n: int) -> None:
    x = lucid.tensor([1e-10, 0.5, 31.625, 1e38], dtype=lucid.float32, device=device)
    got = polygamma(n, x).tolist()
    assert not any(math.isnan(v) for v in got)
    assert math.isinf(got[0])
