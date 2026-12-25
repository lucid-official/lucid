"""``digamma`` and float32 ``erfc`` to a few units in the last place (LCD-1208, LCD-1209).

``digamma`` in float64 cut its asymptotic series after six terms and read it as a difference of two
numbers of size 2: 19 epsilons at 0.63, and trigamma, its gradient, 16.  ``erfc`` in float32 was a
fit good to 1.2e-7 relative times ``exp(poly - z²)`` with ``z²`` rounded once: 120 ulp by z = 8,
and the gradient, ``erf``'s, squared the same way.

The oracles are the standard library's: ``math.erfc`` (float64, so exact beside float32) and, for
the polygammas, the recurrence and asymptotic series in 40-digit ``decimal``.
"""

import decimal
import math
from decimal import Decimal
from fractions import Fraction

import pytest

import lucid
from lucid._C import engine as _C_engine
from lucid._ops.composite._erfc import _erfc_value
from lucid.distributions import _stirling_kl, _stirling_math
from lucid.test._fixtures.devices import device_dtype_params, metal_available

_FLOATS = device_dtype_params([lucid.float32, lucid.float64])
_F32 = device_dtype_params([lucid.float32])
_EPS = {lucid.float32: 2.0**-23, lucid.float64: 2.0**-52}

_BERNOULLI = (
    Fraction(1, 6),
    Fraction(-1, 30),
    Fraction(1, 42),
    Fraction(-1, 30),
    Fraction(5, 66),
    Fraction(-691, 2730),
    Fraction(7, 6),
    Fraction(-3617, 510),
    Fraction(43867, 798),
    Fraction(-174611, 330),
)


def _polygamma(order: int, x: float) -> float:
    """``digamma`` (0) or trigamma (1) of ``x > 0`` to double precision."""
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        z = Decimal(x)
        total = Decimal(0)
        while z < 30:
            total += 1 / z ** (order + 1)
            z += 1
        series = (z.ln() - 1 / (2 * z)) if order == 0 else (1 / z + 1 / (2 * z * z))
        for k, b in enumerate(_BERNOULLI, start=1):
            value = Decimal(b.numerator) / Decimal(b.denominator)
            if order == 0:
                series -= value / (2 * k * z ** (2 * k))
            else:
                series += value / z ** (2 * k + 1)
        return float(series - total if order == 0 else series + total)


def _points(lo: float, hi: float, n: int, dtype: lucid.dtype) -> list[float]:
    """``n`` points of ``(lo, hi]`` as the dtype holds them."""
    return lucid.tensor([lo + (hi - lo) * (i + 1) / n for i in range(n)], dtype=dtype).tolist()


@pytest.mark.parametrize("device,dtype", _FLOATS)
def test_digamma_and_its_slope_on_the_positive_line(device: str, dtype: lucid.dtype) -> None:
    xs = _points(0.0, 2.0, 700, dtype) + _points(2.0, 20.0, 500, dtype)
    x = lucid.tensor(xs, dtype=dtype, device=device, requires_grad=True)
    y = lucid.digamma(x)
    y.sum().backward()
    assert x.grad is not None
    # Around the root at 1.4616 the answer is near 0: the error is counted against 1 there.
    for order, got, bound in (
        (0, y.tolist(), 3.0 if dtype == lucid.float32 else 6.0),
        (1, x.grad.tolist(), 4.0),
    ):
        worst = max(
            (abs(g - _polygamma(order, v)) / max(abs(_polygamma(order, v)), 1.0), v)
            for g, v in zip(got, xs)
        )
        assert worst[0] <= bound * _EPS[dtype], (order, worst[0] / _EPS[dtype], worst[1])


@pytest.mark.parametrize("device,dtype", _FLOATS)
def test_digamma_special_values(device: str, dtype: lucid.dtype) -> None:
    x = lucid.tensor([0.0, -0.0, math.inf, -math.inf, math.nan, -3.0], dtype=dtype, device=device)
    got = lucid.digamma(x).tolist()
    assert got[:3] == [-math.inf, math.inf, math.inf]
    assert all(math.isnan(v) for v in got[3:])


def _ulps32(got: float, want: float) -> float:
    exponent = max(math.frexp(want)[1], -125) if want else -125
    return abs(got - want) / 2.0 ** (exponent - 24)


@pytest.mark.parametrize("device,dtype", _F32)
def test_erfc_float32_value_and_gradient(device: str, dtype: lucid.dtype) -> None:
    # To 9.19, where the answer leaves the normal range (a GPU flushes there).
    xs = (
        _points(-6.0, -0.5, 500, dtype)
        + _points(-0.5, 2.0, 1500, dtype)
        + _points(2.0, 9.19, 2000, dtype)
    )
    x = lucid.tensor(xs, dtype=dtype, device=device, requires_grad=True)
    y = lucid.erfc(x)
    y.sum().backward()
    assert x.grad is not None
    value = max((_ulps32(g, math.erfc(v)), v) for g, v in zip(y.tolist(), xs))
    slope = max(
        (_ulps32(g, -2.0 / math.sqrt(math.pi) * math.exp(-v * v)), v)
        for g, v in zip(x.grad.tolist(), xs)
    )
    assert value[0] <= 8.0, value
    assert slope[0] <= 6.0, slope


@pytest.mark.parametrize("device,dtype", _FLOATS)
def test_erfc_special_values(device: str, dtype: lucid.dtype) -> None:
    x = lucid.tensor(
        [0.0, -0.0, math.inf, -math.inf, 1e30, -1e30, math.nan],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    y = lucid.erfc(x)
    y.sum().backward()
    assert x.grad is not None
    assert y.tolist()[:6] == [1.0, 1.0, 0.0, 2.0, 0.0, 2.0]
    assert math.isnan(y.tolist()[6]) and math.isnan(x.grad.tolist()[6])
    assert x.grad.tolist()[2:6] == [0.0] * 4


def test_erfc_float64_gradient() -> None:
    # Points whose square does not fit 53 bits: the slope has to split it.
    xs = _points(-6.0, 26.0, 1500, lucid.float64)
    x = lucid.tensor(xs, dtype=lucid.float64, requires_grad=True)
    lucid.erfc(x).sum().backward()
    assert x.grad is not None
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        scale = Decimal(-2.0 / math.sqrt(math.pi))
        wants = [float(scale * (-Decimal(v) ** 2).exp()) for v in xs]
    worst = max(
        (abs(g - want) / math.ulp(want), v) for g, v, want in zip(x.grad.tolist(), xs, wants)
    )
    assert worst[0] <= 8.0, worst


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16])
def test_erfc_half_dtype_rounds_the_float32_answer_once(dtype: lucid.dtype) -> None:
    x = lucid.linspace(-3.0, 9.0, 97).to(dtype)
    want = lucid.erfc(x.to(lucid.float32)).to(dtype)
    assert lucid.erfc(x).dtype == dtype
    assert lucid.erfc(x).tolist() == want.tolist()


@pytest.mark.parametrize("device,dtype", _FLOATS)
def test_erfc_kernels_match_the_plain_ops(device: str, dtype: lucid.dtype) -> None:
    # A compiled trace and create_graph take the graph form: it must not drift from eager.
    x = lucid.tensor(
        _points(-9.0, 9.0, 2000, lucid.float32), dtype=dtype, device=device, requires_grad=True
    )
    eager = lucid.erfc(x)
    eager.sum().backward()
    assert x.grad is not None
    (graph,) = lucid.autograd.grad(lucid.erfc(x).sum(), x, create_graph=True)
    bits = 1e-14 if dtype == lucid.float64 else 2e-6
    for got, want in ((eager, _erfc_value(x.detach())), (x.grad, graph)):
        apart = [
            abs(a - b) - bits * abs(b) for a, b in zip(got.tolist(), want.tolist(), strict=True)
        ]
        assert max(apart) <= 1e-37, max(apart)


def test_eager_erfc_runs_the_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    # The plain ops give nearly the same values at many times the cost, so a
    # silent fall back to them would show only here.
    calls: list[str] = []
    for name in ("erfc_value", "erfc_backward"):
        kernel = getattr(_C_engine, name)
        monkeypatch.setattr(
            _C_engine, name, lambda *a, _n=name, _k=kernel: (calls.append(_n), _k(*a))[1]
        )
    x = lucid.tensor([0.5, 2.0], requires_grad=True)
    lucid.erfc(x).sum().backward()
    assert calls == ["erfc_value", "erfc_backward"]
    lucid.autograd.grad(lucid.erfc(x).sum(), x, create_graph=True)
    assert calls == ["erfc_value", "erfc_backward", "erfc_value"]


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize("shape", [(), (0,), (3, 0), (4, 5)])
def test_erfc_keeps_shapes_and_reads_views(device: str, shape: tuple[int, ...]) -> None:
    if device == "metal" and not metal_available():
        pytest.skip("metal unavailable")
    x = lucid.full(shape, 0.5, device=device).requires_grad_()
    y = lucid.erfc(x)
    y.sum().backward()
    assert x.grad is not None and y.shape == shape and x.grad.shape == shape
    base = lucid.arange(20, dtype=lucid.float32, device=device).reshape(4, 5) * 0.2
    for view in (base.t(), base[1:3], base[:, ::2]):
        assert lucid.erfc(view).tolist() == lucid.erfc(view.contiguous()).tolist()


def test_erfc_kernels_refuse_what_they_do_not_compute() -> None:
    with pytest.raises(NotImplementedError):
        _C_engine.erfc_value(lucid.arange(3)._impl)
    x = lucid.ones(3)
    with pytest.raises((ValueError, RuntimeError)):
        _C_engine.erfc_backward(x._impl, lucid.ones(4)._impl)


def test_erfc_second_derivative() -> None:
    x = lucid.tensor([-1.0, 0.0, 0.5, 3.0], dtype=lucid.float64, requires_grad=True)
    (first,) = lucid.autograd.grad(lucid.erfc(x).sum(), x, create_graph=True)
    (second,) = lucid.autograd.grad(first.sum(), x)
    for v, got in zip(x.tolist(), second.tolist()):
        want = 4.0 * v / math.sqrt(math.pi) * math.exp(-v * v)
        assert got == pytest.approx(want, rel=1e-14, abs=1e-15), v


@pytest.mark.parametrize("device,dtype", _F32)
@pytest.mark.parametrize("a,b", [(1e-30, 1e30), (1e30, 1e-30), (1e-10, 1e38)])
def test_beta_density_when_a_share_underflows(
    device: str, dtype: lucid.dtype, a: float, b: float
) -> None:
    ta = lucid.tensor(a, device=device, requires_grad=True)
    tb = lucid.tensor(b, device=device, requires_grad=True)
    value = _stirling_math._beta_log_prob(ta, tb, lucid.tensor(0.3, device=device))
    value.backward()
    # (a - 1) log x + (b - 1) log(1 - x) - log B, where log B of a far-apart pair is
    # -log(small) - small log(large) to every digit float32 holds.
    a, b = ta.item(), tb.item()
    small, large = min(a, b), max(a, b)
    log_b = -math.log(small) - small * math.log(large)
    want = (a - 1) * math.log(0.3) + (b - 1) * math.log1p(-0.3) - log_b
    assert value.item() == pytest.approx(want, rel=1e-6)
    assert ta.grad is not None and tb.grad is not None
    slope = ta.grad if a < b else tb.grad
    assert slope.item() == pytest.approx(1.0 / small, rel=1e-6)
    pair = _stirling_math._dirichlet_log_prob(
        lucid.stack([ta, tb]).detach(), lucid.tensor([0.3, 0.7], device=device)
    )
    assert pair.item() == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("device,dtype", _F32)
@pytest.mark.parametrize("tiny", [1e-30, 1e-20])
def test_beta_kl_gradient_when_trigamma_overflows(
    device: str, dtype: lucid.dtype, tiny: float
) -> None:
    params = [
        lucid.tensor(v, device=device, requires_grad=True) for v in (tiny, tiny, 2 * tiny, tiny)
    ]
    _stirling_kl._beta_kl(*params).backward()
    got = [p.grad.item() for p in params if p.grad is not None]
    want = [-0.75 / tiny, 0.25 / tiny, 1 / (3 * tiny), -1 / (6 * tiny)]
    assert got == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("device,dtype", _F32)
def test_digamma_cotangent_of_the_size_of_its_argument(device: str, dtype: lucid.dtype) -> None:
    xs = [1e-30, -1e-30, 1e-20, 0.5]
    x = lucid.tensor(xs, device=device, requires_grad=True)
    held = x.detach()
    (lucid.digamma(x) * held).sum().backward()
    assert x.grad is not None
    for got, v in zip(x.grad.tolist()[:3], held.tolist()):
        assert got == pytest.approx(1.0 / v, rel=1e-6), v
    assert x.grad.tolist()[3] == pytest.approx(0.5 * _polygamma(1, 0.5), rel=1e-6)
