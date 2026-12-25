"""softplus and its family keep float64's digits on Metal, not only on the CPU.

MLX's Metal ``log1p`` loses every relative digit near 0 once ``mx::compile``
has fused it, so the fused softplus, logsigmoid and mish kernels answered 6e-6
to 2e-5 off where the CPU was within 1e-7 (LCD-1196).
"""

import math
import struct
from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.nn.functional as F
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


@pytest.mark.xfail(
    strict=True,
    reason="LCD-1196: (x - m) ln 2 rounds before the exponential, 16 ulp at -28",
)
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


def test_no_fused_metal_graph_calls_mlx_log1p() -> None:
    # The run-time kernels ``mx::compile`` builds get fast-math, which is what
    # breaks MLX's log1p: a fused lambda takes ``log1p_fused`` (Log1p.h).
    offenders = []
    methods = Path(lucid.__file__).parent / "_C" / "backend" / "gpu" / "methods"
    for source in sorted(methods.glob("*.cpp")):
        text = source.read_text()
        start = text.find("_fused(")
        while start != -1:
            depth, end = 1, start + len("_fused(")
            while depth and end < len(text):
                depth += {"(": 1, ")": -1}.get(text[end], 0)
                end += 1
            body = text[start:end]
            if "core::log1p" in body or "core::logaddexp" in body:
                offenders.append(f"{source.name}:{text.count(chr(10), 0, start) + 1}")
            start = text.find("_fused(", end)
    assert offenders == []
