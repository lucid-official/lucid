"""Every window sample is the exact value rounded to the dtype (LCD-1177).

Evaluated in float32 the argument of the cosine or power was rounded first,
and samples near a zero were thousands of ulp off.
"""

import math
from collections.abc import Callable

import numpy as np
import pytest

import lucid
from lucid.signal import windows as W

_PI = math.pi


def _cosine_sum(coefficients: list[float]) -> Callable[[int, int], float]:
    def at(n: int, N: int) -> float:
        base = 2.0 * _PI * n / (N - 1)
        return math.fsum((-1) ** k * c * math.cos(k * base) for k, c in enumerate(coefficients))

    return at


# name -> (keywords, sample ``n`` of the symmetric window of length ``N`` in float64)
_WINDOWS: dict[str, tuple[dict[str, object], Callable[[int, int], float]]] = {
    "bartlett": ({}, lambda n, N: 1.0 - abs(2.0 * n / (N - 1) - 1.0)),
    "cosine": ({}, lambda n, N: math.sin(_PI * (n + 0.5) / N)),
    "hann": ({}, _cosine_sum([0.5, 0.5])),
    "hamming": ({}, _cosine_sum([0.54, 0.46])),
    "blackman": ({}, _cosine_sum([0.42, 0.50, 0.08])),
    "nuttall": ({}, _cosine_sum([0.3635819, 0.4891775, 0.1365995, 0.0106411])),
    "gaussian": (
        {"std": 7.0},
        lambda n, N: math.exp(-0.5 * ((n - 0.5 * (N - 1)) / 7.0) ** 2),
    ),
    "exponential": (
        {"tau": 3.0},
        lambda n, N: math.exp(-abs(n - 0.5 * (N - 1)) / 3.0),
    ),
}


@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("name", sorted(_WINDOWS))
def test_float32_window_is_the_rounded_exact_value(name: str, sym: bool, device: str) -> None:
    keywords, exact = _WINDOWS[name]
    for M in (16, 401):
        N = M if sym else M + 1
        window = getattr(W, name)(M, sym=sym, device=device, **keywords)
        assert window.dtype == lucid.float32
        assert str(window.device) == str(lucid.device(device))
        for n, got in enumerate(window.tolist()):
            want = np.float32(exact(n, N))
            # ``math`` carries its own float64 error, which near a zero of the
            # window is large next to float32's spacing there.
            slack = float(np.spacing(abs(want))) * 0.5 if abs(want) > 1e-7 else 1e-15
            assert abs(got - float(want)) <= slack, (name, M, n, got, want)


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16, lucid.float32])
def test_window_dtype_device_and_leaf(dtype: lucid.dtype, device: str) -> None:
    w = lucid.hann_window(8, dtype=dtype, device=device, requires_grad=True)
    assert w.dtype == dtype and w.is_leaf and w.requires_grad
    assert str(w.device) == str(lucid.device(device))


def test_general_hamming_keeps_a_tensor_alpha_differentiable(device: str) -> None:
    alpha = lucid.tensor(0.5, device=device, requires_grad=True)
    w = W.general_hamming(5, alpha=alpha, device=device)
    assert w.dtype == lucid.float32 and str(w.device) == str(lucid.device(device))
    w.sum().backward()
    # d/da of a - (1 - a) cos(t) summed: 5 + sum(cos(2 pi n / 4)) = 6.
    assert alpha.grad is not None
    assert alpha.grad.item() == pytest.approx(6.0, rel=1e-6)
