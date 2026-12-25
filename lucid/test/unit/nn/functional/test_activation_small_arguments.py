"""Activations keep a normal answer at small and saturated arguments (LCD-1031).

``elu`` / ``selu`` / ``celu`` built their negative side as ``exp(x) - 1``, which
is 0 below half an ulp of 1, and the second derivative of ``softplus`` (and of
``logsigmoid``, which is ``-softplus(-x)``) was ``z (1 - z)`` of a ``z`` that
had rounded to 1.  Expected values are computed in float64.
"""

import math
import warnings
from collections.abc import Callable

import pytest

import lucid
import lucid.nn.functional as F
from lucid.compile._core.fallback import CompileFallbackWarning

_Fn = Callable[[lucid.Tensor], lucid.Tensor]

_RTOL = 1e-6  # a few float32 ulp
_ALPHA = 1.6732632423543772
_SCALE = 1.0507009873554805

# name -> (function, alpha, scale): ``scale * alpha * expm1(x / width)`` below 0.
_ELU_LIKE: dict[str, tuple[_Fn, float, float, float]] = {
    "elu": (F.elu, 1.0, 1.0, 1.0),
    "elu-alpha": (lambda t: F.elu(t, 2.5), 2.5, 1.0, 1.0),
    "selu": (F.selu, _ALPHA, _SCALE, 1.0),
    "celu": (F.celu, 1.0, 1.0, 1.0),
    "celu-alpha": (lambda t: F.celu(t, 2.0), 2.0, 1.0, 2.0),
    "elu_": (lambda t: F.elu_(t.clone()), 1.0, 1.0, 1.0),
    "selu-inplace": (lambda t: F.selu(t.clone(), inplace=True), _ALPHA, _SCALE, 1.0),
    "celu_": (lambda t: F.celu_(t.clone(), 2.0), 2.0, 1.0, 2.0),
}

_NEGATIVE = [-1e-30, -1e-8, -1e-6, -3e-4, -0.5, -3.0, -40.0]


def _close(got: list[float], want: list[float], rtol: float = _RTOL) -> None:
    assert got == pytest.approx(want, rel=rtol, abs=0.0)


@pytest.mark.parametrize("name", list(_ELU_LIKE))
def test_negative_side_value_and_derivatives(name: str, device: str) -> None:
    fn, alpha, scale, width = _ELU_LIKE[name]
    x = lucid.tensor(_NEGATIVE, device=device, requires_grad=True)
    seen = [float(v) for v in x.tolist()]
    out = fn(x)
    _close(out.tolist(), [scale * alpha * math.expm1(v / width) for v in seen])
    (first,) = lucid.autograd.grad(out.sum(), x, create_graph=True)
    slope = [scale * alpha / width * math.exp(v / width) for v in seen]
    _close(first.tolist(), slope)
    (second,) = lucid.autograd.grad(first.sum(), x)
    _close(second.tolist(), [s / width for s in slope])


def test_negative_side_in_float64() -> None:
    x = lucid.tensor(_NEGATIVE, dtype=lucid.float64)
    _close(F.elu(x).tolist(), [math.expm1(v) for v in _NEGATIVE], 1e-15)
    _close(F.selu(x).tolist(), [_SCALE * _ALPHA * math.expm1(v) for v in _NEGATIVE], 1e-15)


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16])
def test_negative_side_in_half(device: str, dtype: lucid.dtype) -> None:
    x = lucid.tensor([-1e-4, -2e-3, -0.5], dtype=dtype, device=device)
    seen = [float(v) for v in x.tolist()]
    _close(F.elu(x).tolist(), [math.expm1(v) for v in seen], 1e-2)
    _close(F.selu(x).tolist(), [_SCALE * _ALPHA * math.expm1(v) for v in seen], 1e-2)


def _sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v))


# e^-80 is still a normal float32.
_SATURATED = [-80.0, -50.0, -20.0, -17.0, -1.0, 0.0, 1.0, 17.0, 20.0, 50.0, 80.0]


@pytest.mark.parametrize(
    "fn, sign",
    [(F.softplus, 1.0), (lambda t: F.softplus(t, threshold=100.0), 1.0), (F.logsigmoid, -1.0)],
    ids=["softplus", "softplus-kernel", "logsigmoid"],
)
def test_second_derivative_of_softplus(fn: _Fn, sign: float, device: str) -> None:
    x = lucid.tensor(_SATURATED, device=device, requires_grad=True)
    (first,) = lucid.autograd.grad(fn(x).sum(), x, create_graph=True)
    (second,) = lucid.autograd.grad(first.sum(), x)
    # Past the default threshold ``softplus`` is linear, as the reference's is.
    linear = fn is F.softplus
    _close(first.tolist(), [1.0 if linear and v > 20 else _sigmoid(sign * v) for v in _SATURATED])
    _close(
        second.tolist(),
        [0.0 if linear and v > 20 else sign * _sigmoid(v) * _sigmoid(-v) for v in _SATURATED],
    )


def _compiled(fn: _Fn, x: lucid.Tensor) -> list[float]:
    compiled = lucid.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        compiled(x)
        got = compiled(x)
    info = compiled.cache_info()
    assert info["entries"] == 1 and not info["eager_only"], info
    return [float(v) for v in got.tolist()]


@pytest.mark.parametrize("name", ["elu", "elu-alpha", "selu", "celu-alpha"])
def test_compiled_negative_side(name: str) -> None:
    if not lucid.metal.is_available():
        pytest.skip("compiles on Metal only")
    fn, alpha, scale, width = _ELU_LIKE[name]
    x = lucid.tensor(_NEGATIVE, device="metal")
    want = [scale * alpha * math.expm1(float(v) / width) for v in x.tolist()]
    _close(_compiled(fn, x), want, 2e-6)


def test_compiled_softplus_family() -> None:
    if not lucid.metal.is_available():
        pytest.skip("compiles on Metal only")
    x = lucid.tensor([-80.0, -20.0, -1.0, 0.0, 1.0, 20.0, 100.0], device="metal")
    seen = [float(v) for v in x.tolist()]
    softplus = [max(v, 0.0) + math.log1p(math.exp(-abs(v))) for v in seen]
    _close(_compiled(lambda t: F.softplus(t, threshold=1000.0), x), softplus, 2e-6)
    log_sigmoid = [min(v, 0.0) - math.log1p(math.exp(-abs(v))) for v in seen[:-1]]
    _close(_compiled(F.logsigmoid, x)[:-1], log_sigmoid, 2e-6)
    _close(
        _compiled(F.mish, x), [v * math.tanh(s) for v, s in zip(seen, softplus, strict=True)], 2e-6
    )
