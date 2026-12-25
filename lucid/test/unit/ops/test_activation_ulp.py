"""The activations built as run-time Metal kernels keep float64's digits.

MLX's Metal ``log1p`` loses every relative digit near 0 once ``mx::compile``
has fused it, so the fused softplus, logsigmoid and mish kernels answered 6e-6
to 2e-5 off where the CPU was within 1e-7 (LCD-1196).  MLX's Metal ``erf`` was
13 ulp off near -0.956, and ``1 - tanh^2`` 11 ulp in mish's CPU derivative
(LCD-1198).
"""

import math
import struct
from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.compile import make_step
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.skipif(not metal_available(), reason="Metal")

_Op = Callable[[lucid.Tensor], lucid.Tensor]
_Ref = Callable[[float], float]

# Small, moderate and saturated arguments of both signs.  -15.95 and -9.9 are
# where the fused log1p was worst; none sits on a root of a derivative.
_ARGS = (
    -30.0, -20.0, -15.95, -9.9, -6.2, -5.0, -4.7, -3.5, -0.3, -1e-3, -1e-7,
    0.0, 1e-7, 1e-3, 0.35, 1.0, 4.9, 5.0, 8.3, 12.0, 20.0, 30.0,
)  # fmt: skip
# log1p's domain: next to the pole, next to 0, and far out.
_LOG1P_ARGS = (
    -0.99, -0.7, -0.3, -1e-3, -1e-8, -1e-30, 0.0, 1e-30, 1e-8, 1e-3, 0.5,
    1.0, 5.0, 1e5, 1e30,
)  # fmt: skip


def _softplus(x: float) -> float:
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def _sigmoid(x: float) -> float:
    q = math.exp(-abs(x))
    return q / (1.0 + q) if x < 0 else 1.0 / (1.0 + q)


def _mish_slope(x: float) -> float:
    sp = _softplus(x)
    return math.tanh(sp) + x * _sigmoid(x) / math.cosh(sp) ** 2


_SELU_SCALE, _SELU_ALPHA = 1.0507009873554805, 1.6732632423543772


def _selu(x: float) -> float:
    return _SELU_SCALE * (x if x >= 0 else _SELU_ALPHA * math.expm1(x))


def _selu_slope(x: float) -> float:
    return _SELU_SCALE * (1.0 if x > 0 else _SELU_ALPHA * math.exp(x))


def _gelu_tanh(x: float) -> float:
    c, a = math.sqrt(2.0 / math.pi), 0.044715
    return x * _sigmoid(2.0 * c * (x + a * x**3))


def _gelu_tanh_slope(x: float) -> float:
    c, a = math.sqrt(2.0 / math.pi), 0.044715
    u = c * (x + a * x**3)
    s, rest = _sigmoid(2.0 * u), _sigmoid(-2.0 * u)
    return s + 2.0 * x * c * (1.0 + 3.0 * a * x * x) * s * rest


def _phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _gelu_exact_slope(x: float) -> float:
    return _phi(x) + x * math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi)


def _bce(y: float) -> _Op:
    return lambda x: F.binary_cross_entropy_with_logits(x, lucid.full_like(x, y), reduction="none")


# name -> (op, value, slope, arguments)
_CASES: dict[str, tuple[_Op, _Ref, _Ref, tuple[float, ...]]] = {
    "softplus": (F.softplus, _softplus, _sigmoid, _ARGS),
    "softplus_method": (
        lambda x: F.softplus(x, beta=2.0),
        lambda v: _softplus(2.0 * v) / 2.0 if 2.0 * v <= 20.0 else v,
        lambda v: _sigmoid(2.0 * v) if 2.0 * v <= 20.0 else 1.0,
        _ARGS,
    ),
    "logsigmoid": (
        F.logsigmoid,
        lambda v: -_softplus(-v),
        lambda v: _sigmoid(-v),
        _ARGS,
    ),
    "mish": (F.mish, lambda v: v * math.tanh(_softplus(v)), _mish_slope, _ARGS),
    "silu": (
        F.silu,
        lambda v: v * _sigmoid(v),
        lambda v: _sigmoid(v) * (1.0 + v * _sigmoid(-v)),
        _ARGS,
    ),
    "selu": (F.selu, _selu, _selu_slope, _ARGS),
    # Past -1.5 the float32 rounding of u is what the answer carries, not the
    # kernel; the tail has its own test below.
    "gelu_tanh": (
        lambda x: F.gelu(x, approximate="tanh"),
        _gelu_tanh,
        _gelu_tanh_slope,
        (-0.3, -1e-3, -1e-7, 0.0, 1e-7, 1e-3, 0.35, 1.0, 4.9, 5.0, 8.3, 20.0),
    ),
    "rsqrt": (
        lucid.rsqrt,
        lambda v: 1.0 / math.sqrt(v),
        lambda v: -0.5 / (v * math.sqrt(v)),
        (1e-7, 1e-3, 0.35, 1.0, 4.9, 12.0, 1e5),
    ),
    # erf's slope amplifies the rounding of x^2, so |x| stays small here.
    "erf": (
        lucid.erf,
        math.erf,
        lambda v: 2.0 / math.sqrt(math.pi) * math.exp(-v * v),
        (-1.5, -1.0, -0.956, -0.93, -0.3, -1e-7, 0.0, 1e-7, 0.35, 0.956, 1.0, 1.5),
    ),
    # 1 + erf cancels further out, on both streams (not this file's subject).
    "gelu_exact": (
        F.gelu,
        lambda v: v * _phi(v),
        _gelu_exact_slope,
        (-0.3, -1e-7, 0.0, 1e-7, 0.35, 0.956, 1.0, 1.5),
    ),
    "log1p": (lucid.log1p, math.log1p, lambda v: 1.0 / (1.0 + v), _LOG1P_ARGS),
    "logaddexp": (
        lambda x: lucid.logaddexp(lucid.zeros_like(x), x),
        _softplus,
        _sigmoid,
        _ARGS,
    ),
    "bce_target_0": (_bce(0.0), _softplus, _sigmoid, _ARGS),
    "bce_target_1": (
        _bce(1.0),
        lambda v: _softplus(-v),
        lambda v: -_sigmoid(-v),
        _ARGS,
    ),
}


def _float32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def _ulps(got: float, want: float, mantissa: int, min_exponent: int) -> float:
    exponent = math.frexp(want)[1] - 1 if want != 0.0 else min_exponent
    return abs(got - want) / 2.0 ** (max(exponent, min_exponent) - mantissa)


def _assert_within(
    got: list[float],
    args: list[float],
    ref: _Ref,
    bound: float,
    mantissa: int = 23,
    min_exponent: int = -126,
) -> None:
    worst = max(
        (_ulps(g, ref(x), mantissa, min_exponent), x, g, ref(x))
        for x, g in zip(args, got, strict=True)
    )
    assert worst[0] <= bound, "(ulp, argument, got, float64)"


@pytest.mark.parametrize("name", sorted(_CASES))
def test_metal_value_and_gradient_match_float64(name: str) -> None:
    op, value, slope, raw = _CASES[name]
    args = [_float32(v) for v in raw]
    x = lucid.tensor(args, dtype=lucid.float32, device="metal", requires_grad=True)
    out = op(x)
    _assert_within(out.tolist(), args, value, 4.0)
    out.sum().backward()
    assert x.grad is not None
    _assert_within(x.grad.tolist(), args, slope, 4.0)


@pytest.mark.parametrize(
    ("dtype", "mantissa", "min_exponent"),
    [(lucid.float16, 10, -14), (lucid.bfloat16, 7, -126)],
    ids=["float16", "bfloat16"],
)
@pytest.mark.parametrize("name", ["softplus", "logsigmoid", "mish"])
def test_metal_half_value_is_the_rounded_one(
    name: str, dtype: lucid.dtype, mantissa: int, min_exponent: int
) -> None:
    op, value, _, raw = _CASES[name]
    x = lucid.tensor(list(raw), dtype=dtype, device="metal")
    args = x.to(dtype=lucid.float32).tolist()
    out = op(x)
    assert out.dtype == dtype
    got = out.to(dtype=lucid.float32).tolist()
    _assert_within(got, args, value, 1.0, mantissa, min_exponent)


@pytest.mark.parametrize("name", ["softplus", "logsigmoid", "mish", "log1p"])
def test_metal_special_values_are_the_cpu_ones(name: str) -> None:
    op = _CASES[name][0]
    values = [0.0, -0.0, math.inf, -math.inf, math.nan, -1.0, -2.0, 1e20, -1e20]
    cpu = op(lucid.tensor(values, dtype=lucid.float32)).tolist()
    metal = op(lucid.tensor(values, dtype=lucid.float32, device="metal")).tolist()
    for value, got, want in zip(values, metal, cpu, strict=True):
        if math.isfinite(want) and want != 0.0:
            assert _ulps(got, want, 23, -126) <= 4.0, value
        else:  # NaN, the infinities and the sign of a zero
            assert repr(got) == repr(want), value


def test_metal_logaddexp2_far_tail_matches_float64() -> None:
    args = [_float32(v) for v in (-28.07, -26.54, -20.3, -5.0, 0.0, 5.0)]
    x = lucid.tensor(args, dtype=lucid.float32, device="metal")
    out = lucid.logaddexp2(lucid.zeros_like(x), x)
    _assert_within(out.tolist(), args, lambda v: math.log1p(2.0**v) / math.log(2.0), 4.0)


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float16], ids=["f32", "f16"])
def test_gelu_tanh_keeps_the_negative_tail(device: str, dtype: lucid.dtype) -> None:
    # 0.5 x (1 + tanh u) answered -0 at -5, where u = -8.45.
    c, a = math.sqrt(2.0 / math.pi), 0.044715

    def value(v: float) -> float:
        return v / (1.0 + math.exp(-2.0 * c * (v + a * v**3)))

    def slope(v: float) -> float:
        u = c * (v + a * v**3)
        s, rest = _sigmoid(2.0 * u), _sigmoid(-2.0 * u)
        return s + 2.0 * v * c * (1.0 + 3.0 * a * v * v) * s * rest

    args = [-5.0, -3.0, -2.0, 0.5, 3.0]
    # u's own rounding is amplified by 2 |u| in the tail.
    rel = 2e-5 if dtype == lucid.float32 else 2e-2
    x = lucid.tensor(args, dtype=dtype, device=device, requires_grad=True)
    out = F.gelu(x, approximate="tanh")
    out.sum().backward()
    assert x.grad is not None
    if dtype == lucid.float32:
        assert out.tolist() == pytest.approx([value(v) for v in args], rel=rel, abs=0.0)
        assert x.grad.tolist() == pytest.approx([slope(v) for v in args], rel=rel, abs=0.0)
    else:
        assert out.tolist() == pytest.approx([value(v) for v in args], rel=rel, abs=1e-7)


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_gelu_tanh_second_derivative_matches_a_difference(device: str) -> None:
    args = [-3.0, -0.5, 0.0, 1.0]
    h = 1e-2
    x = lucid.tensor(args, dtype=lucid.float32, device=device, requires_grad=True)
    (first,) = lucid.autograd.grad(F.gelu(x, approximate="tanh").sum(), [x], create_graph=True)
    (second,) = lucid.autograd.grad(first.sum(), [x])

    def slope(at: float) -> float:
        y = lucid.tensor([at], dtype=lucid.float64, requires_grad=True)
        F.gelu(y, approximate="tanh").sum().backward()
        assert y.grad is not None
        return y.grad.item()

    want = [(slope(v + h) - slope(v - h)) / (2.0 * h) for v in args]
    assert second.tolist() == pytest.approx(want, abs=1e-3)


# MLX's erf was 13 ulp off for 0.93 < |x| < 1.5, which a handful of points can
# straddle; the fused sigmoid of another MLX release is off in its far tail only.
@pytest.mark.parametrize(
    ("name", "low", "high", "value_bound", "slope_bound"),
    [
        ("erf", -3.0, 3.0, 2.0, None),
        ("silu", -87.0, 0.0, 5.0, 5.0),
        ("softplus", -87.0, 30.0, 4.0, 4.0),
    ],
)
def test_metal_dense_sweep_matches_float64(
    name: str, low: float, high: float, value_bound: float, slope_bound: float | None
) -> None:
    op, value, slope, _ = _CASES[name]
    # 7919 is prime to the count, so the points are not evenly rounded ones.
    args = [_float32(low + (high - low) * ((i * 7919) % 20011) / 20011) for i in range(20011)]
    x = lucid.tensor(args, dtype=lucid.float32, device="metal", requires_grad=True)
    out = op(x)
    _assert_within(out.tolist(), args, value, value_bound)
    out.sum().backward()
    assert x.grad is not None
    if slope_bound is None:
        return
    # silu's slope has a root at -1.278, where ulps of the answer say nothing.
    kept = [(a, g) for a, g in zip(args, x.grad.tolist(), strict=True) if abs(a + 1.278) > 0.5]
    _assert_within([g for _, g in kept], [a for a, _ in kept], slope, slope_bound)


@pytest.mark.parametrize("create_graph", [False, True], ids=["kernel", "graph"])
@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_mish_slope_does_not_cancel(device: str, create_graph: bool) -> None:
    args = [_float32(v) for v in (0.35, 4.9, 5.0, 6.7, 7.9, 8.3, 8.8, 9.4, 12.0)]
    x = lucid.tensor(args, dtype=lucid.float32, device=device, requires_grad=True)
    (got,) = lucid.autograd.grad(F.mish(x).sum(), [x], create_graph=create_graph)
    _assert_within(got.tolist(), args, _mish_slope, 3.0)


def _compiled_value_and_slope(op: _Op, args: list[float]) -> tuple[list[float], list[float]]:
    x = lucid.tensor(args, dtype=lucid.float32, device="metal")
    forward = lucid.compile(op)
    with lucid.no_grad():
        forward(x)
        value = forward(x).tolist()
    model = _Holds(x.clone(), op)
    one = lucid.ones_like(x)
    step = make_step(model, lambda out, weight: (out * weight).sum())
    step(one, one).backward()
    assert not forward.cache_info()["eager_only"] and not step.eager_only
    assert model.a.grad is not None
    return value, model.a.grad.tolist()


class _Holds(nn.Module):
    def __init__(self, x: lucid.Tensor, op: _Op) -> None:
        super().__init__()
        self.a = nn.Parameter(x)
        self._op = op

    def forward(self, _: lucid.Tensor) -> lucid.Tensor:
        return self._op(self.a)


def test_compiled_gelu_tanh_keeps_the_negative_tail() -> None:
    # 1 + tanh u was 3e4 ulp off at x = -3.  What is left is u's own rounding,
    # amplified by 2 |u|.
    args = [_float32(v) for v in (-3.9, -3.3, -2.8, -2.1, -0.3, 1.0, 5.0)]
    value, slope = _compiled_value_and_slope(lambda t: F.gelu(t, approximate="tanh"), args)
    _assert_within(value, args, _gelu_tanh, 40.0)
    _assert_within(slope, args, _gelu_tanh_slope, 40.0)


def test_compiled_mish_slope_does_not_cancel() -> None:
    args = [_float32(v) for v in (4.9, 5.0, 6.7, 7.9, 8.3, 8.8, 9.4)]
    _, slope = _compiled_value_and_slope(F.mish, args)
    _assert_within(slope, args, _mish_slope, 4.0)
