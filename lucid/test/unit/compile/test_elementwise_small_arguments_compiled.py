"""Compiled elementwise lowerings keep small arguments, in relative error (LCD-1191).

MPSGraph's own ``tanh`` answered 0 for 1e-9 and was 40% off at 1e-7, within an
absolute tolerance of everything that compared compiled with eager.  Here each
elementwise function is compiled, value and gradient, and compared with eager
element by element over 1e-30 .. 90 of both signs, the zeros, the infinities and
NaN.

A new emitter under ``OpEmitters/elementwise`` fails ``test_every_emitter_is_listed``
until it has a case here or a reason not to.
"""

import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.compile import make_step
from lucid.compile._core.fallback import CompileFallbackWarning

_MAGNITUDES = (
    1e-30,
    1e-20,
    1e-12,
    1e-9,
    1e-7,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    0.1,
    0.4999,
    0.5,
    0.5001,
    1.0,
    5.0,
    9.0,
    20.0,
    90.0,
)
_POINTS = (
    *(sign * m for m in _MAGNITUDES for sign in (1.0, -1.0)),
    0.0,
    -0.0,
    math.inf,
    -math.inf,
    math.nan,
)


@dataclass(frozen=True)
class _Dtype:
    name: str
    rtol: float
    eps: float
    smallest_normal: float


_DTYPES = (
    _Dtype("float32", 1e-6, 2.0**-23, 2.0**-126),
    _Dtype("float16", 2e-3, 2.0**-10, 2.0**-14),
)

_Fn = Callable[[lucid.Tensor], lucid.Tensor]


@dataclass(frozen=True)
class _Case:
    fn: _Fn
    # Where the gradient is compared; the reason stands beside each narrowing.
    grad_at: Callable[[float], bool] = lambda x: True
    # Absolute slack on the value, as a multiple of eps * |x|.
    value_slack: float = 0.0
    # Absolute slack on the gradient, as a multiple of eps: a derivative such
    # as 1 - y^2 carries the rounding of y.
    grad_slack: float = 4.0


def _finite(x: float) -> bool:
    return math.isfinite(x)


# Keyed by emitter name, then by public functions that lower to several ops.
_CASES: dict[str, _Case] = {
    "neg": _Case(lucid.neg),
    "abs": _Case(lucid.abs),
    "exp": _Case(lucid.exp),
    "log": _Case(lucid.log),
    "log2": _Case(lucid.log2),
    "sqrt": _Case(lucid.sqrt),
    "rsqrt": _Case(lucid.rsqrt),
    "square": _Case(lucid.square),
    "reciprocal": _Case(lucid.reciprocal),
    "sin": _Case(lucid.sin),
    "cos": _Case(lucid.cos),
    "tan": _Case(lucid.tan),
    "sinh": _Case(lucid.sinh),
    "cosh": _Case(lucid.cosh),
    "tanh": _Case(lucid.tanh),
    "arcsin": _Case(lucid.arcsin),
    "arccos": _Case(lucid.arccos),
    "arctan": _Case(lucid.arctan),
    "erf": _Case(lucid.erf),
    "erfinv": _Case(lucid.erfinv),
    "sign": _Case(lucid.sign),
    "ceil": _Case(lucid.ceil),
    "floor": _Case(lucid.floor),
    "trunc": _Case(lucid.trunc),
    "round": _Case(lucid.round),
    "cube": _Case(lambda t: t**3),
    "cube_root": _Case(lambda t: t ** (1.0 / 3.0)),
    "pow_scalar": _Case(lambda t: t**2),
    "rpow_scalar": _Case(lambda t: 2.0**t),
    "clip": _Case(lambda t: lucid.clamp(t, -1.0, 1.0)),
    "relu": _Case(F.relu),
    "relu6": _Case(F.relu6),
    "leaky_relu": _Case(F.leaky_relu),
    "elu": _Case(F.elu),
    "selu": _Case(F.selu),
    "sigmoid": _Case(lucid.sigmoid),
    "silu": _Case(F.silu),
    "mish": _Case(F.mish),
    "softplus": _Case(F.softplus),
    "hard_sigmoid": _Case(F.hardsigmoid),
    "hard_swish": _Case(F.hardswish),
    # Where tanh has saturated, x (1 + tanh) / 2 is one rounding of tanh, and
    # its slope x^3 times one.
    "gelu": _Case(lambda t: F.gelu(t, approximate="tanh"), value_slack=1.0, grad_slack=32.0),
    "gelu_exact": _Case(F.gelu, value_slack=1.0),
    # Composed of the lowerings above (no emitter of their own).
    "expm1": _Case(lucid.expm1),
    "log1p": _Case(lucid.log1p),
    "logsigmoid": _Case(F.logsigmoid),
    "softsign": _Case(F.softsign),
    "celu": _Case(F.celu),
    # x - tanh(x) cancels, so one rounding of tanh(x) is all of a small answer.
    "tanhshrink": _Case(F.tanhshrink, value_slack=2.0),
    # The gradients of the next three differ from eager's at the ends of their
    # domain and at NaN (their recorded recipes, not an emitter).
    "asinh": _Case(lucid.asinh, grad_at=_finite),
    "acosh": _Case(lucid.acosh, grad_at=lambda x: x > 1.0),
    "atanh": _Case(lucid.atanh, grad_at=lambda x: abs(x) < 1.0),
}

# Emitters with no case, each with why.
_TWO_OPERANDS = "two operands; no single small argument"
_PREDICATE = "answers bool; no magnitude to compare"
_NOT_A_NUMBER = "a change of dtype, not a function of the value"
_AXIS = "normalises along an axis; not elementwise"
_LEFT_OUT: dict[str, str] = {
    **dict.fromkeys(
        (
            "add",
            "sub",
            "mul",
            "div",
            "pow",
            "maximum",
            "minimum",
            "floordiv",
            "remainder",
            "fmod",
            "nextafter",
        ),
        _TWO_OPERANDS,
    ),
    **dict.fromkeys(
        (
            "isnan",
            "isinf",
            "isfinite",
            "invert",
            "equal",
            "not_equal",
            "greater",
            "greater_equal",
            "less",
            "less_equal",
        ),
        _PREDICATE,
    ),
    **dict.fromkeys(("astype", "bitcast"), _NOT_A_NUMBER),
    **dict.fromkeys(("softmax", "log_softmax"), _AXIS),
}


def test_every_emitter_is_listed() -> None:
    folder = Path(__file__).parents[3] / "_C" / "compile" / "OpEmitters" / "elementwise"
    if not folder.is_dir():
        pytest.skip("needs the C++ sources")
    source = "".join(path.read_text() for path in sorted(folder.glob("*.mm")))
    names = set(re.findall(r'op_name\(\) const override \{\s*return "(\w+)"', source))
    assert {"tanh", "sinh", "add"} <= names, "the pattern no longer finds emitters"
    unlisted = names - set(_CASES) - set(_LEFT_OUT)
    assert not unlisted, f"add a case, or a reason to leave it out: {sorted(unlisted)}"


def _agrees(got: float, want: float, rtol: float, atol: float, tiny: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    if got == want:
        return want != 0.0 or atol > 0.0 or math.copysign(1.0, got) == math.copysign(1.0, want)
    if math.isnan(got) or math.isinf(got) or math.isinf(want):
        return False
    # A subnormal result is flushed or kept as the kernel happens to do.
    if abs(want) < tiny and abs(got) < tiny:
        return True
    return abs(got - want) <= max(rtol * abs(want), atol)


class _Holds(nn.Module):
    def __init__(self, x: lucid.Tensor, fn: _Fn) -> None:
        super().__init__()
        self.a = nn.Parameter(x)
        self._fn = fn

    def forward(self, _: lucid.Tensor) -> lucid.Tensor:
        return self._fn(self.a)


def _weighted_sum(out: lucid.Tensor, weight: lucid.Tensor) -> lucid.Tensor:
    return (out * weight).sum()


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
@pytest.mark.parametrize("name", list(_CASES))
def test_compiled_value_is_eagers_at_small_arguments(
    name: str, dtype: _Dtype, device_gpu_only: str
) -> None:
    case = _CASES[name]
    x = lucid.tensor(_POINTS, dtype=getattr(lucid, dtype.name), device=device_gpu_only)
    compiled = lucid.compile(case.fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        want = case.fn(x)
        compiled(x)
        got = compiled(x)
        # Where eager's own kernel is off, the double-precision answer decides.
        exact = case.fn(x.to("cpu").to(lucid.float64)).to(want.dtype)
    assert not compiled.cache_info()["eager_only"]

    off = []
    for at, g, w, e in zip(x.tolist(), got.tolist(), want.tolist(), exact.tolist(), strict=True):
        atol = case.value_slack * dtype.eps * abs(at) if math.isfinite(at) else 0.0
        if not any(_agrees(g, ref, dtype.rtol, atol, dtype.smallest_normal) for ref in (w, e)):
            off.append((at, g, w))
    assert not off, f"(x, compiled, eager): {off}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
@pytest.mark.parametrize("name", list(_CASES))
def test_compiled_gradient_is_eagers_at_small_arguments(
    name: str, dtype: _Dtype, device_gpu_only: str
) -> None:
    case = _CASES[name]
    points = [p for p in _POINTS if case.grad_at(p)]
    x = lucid.tensor(points, dtype=getattr(lucid, dtype.name), device=device_gpu_only)
    ones = lucid.ones(len(points), dtype=x.dtype, device=device_gpu_only)

    eager = _Holds(x.clone(), case.fn)
    _weighted_sum(eager(ones), ones).backward()
    model = _Holds(x.clone(), case.fn)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        step = make_step(model, _weighted_sum)
        step(ones, ones).backward()
    assert not step.eager_only
    if eager.a.grad is None:  # a step function: eager records no gradient
        assert model.a.grad is None or not any(model.a.grad.tolist())
        return
    assert model.a.grad is not None

    # At small arguments the slopes held to this are near 1.
    atol = case.grad_slack * dtype.eps
    off = [
        (at, g, w)
        for at, g, w in zip(x.tolist(), model.a.grad.tolist(), eager.a.grad.tolist(), strict=True)
        if not _agrees(g, w, dtype.rtol, atol, dtype.smallest_normal)
    ]
    assert not off, f"(x, compiled, eager): {off}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
def test_compiled_tanh_stays_within_one_and_keeps_the_sign_of_zero(
    dtype: _Dtype, device_gpu_only: str
) -> None:
    # MPSGraph's tanh answers 1 + 2^-23 for some arguments between 8 and 10.
    near = lucid.arange(-2000, 2001, device=device_gpu_only).to(lucid.float32) * 0.005
    x = lucid.cat([near, lucid.tensor([0.0, -0.0], device=device_gpu_only)], dim=0).to(
        getattr(lucid, dtype.name)
    )
    compiled = lucid.compile(lucid.tanh)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        compiled(x)
        got = compiled(x).tolist()
    assert max(abs(v) for v in got) <= 1.0
    assert [math.copysign(1.0, v) for v in got[-2:]] == [1.0, -1.0]
