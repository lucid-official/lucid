"""The value-only native kernels behind ``asinh`` / ``acosh`` / ``atanh`` (LCD-1057).

Eager real input takes its value from vForce (CPU) or MLX (Metal) through the private
``engine._asinh`` / ``_acosh`` / ``_atanh``; the slopes stay in the composite, which every
16-bit, complex, recorded or compiled call still runs end to end.
``test_inverse_hyperbolic_range.py`` holds the values and derivatives over the whole range.
"""

import math
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import lucid
from lucid._C import engine as _C_engine
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.test._fixtures.devices import metal_available

_OPS = ("asinh", "acosh", "atanh")
_MATH: dict[str, Callable[[float], float]] = {
    "asinh": math.asinh,
    "acosh": math.acosh,
    "atanh": math.atanh,
}
_DEVICES = ["cpu", "metal"] if metal_available() else ["cpu"]
_PLACEMENTS = [("cpu", "float32"), ("cpu", "float64")] + [
    (d, "float32") for d in _DEVICES if d == "metal"
]
#: The issue's measured bounds: 2 ulp on the CPU, 4 on Metal.
_ULP = {"cpu": 2, "metal": 4}


def _operands(op: str, dtype: str) -> np.ndarray:
    """Ordinary, tiny, huge and boundary operands inside each function's domain."""
    info = np.finfo(dtype)
    rng = np.random.default_rng(0)
    wide = 10.0 ** rng.uniform(math.log10(float(info.tiny)), 30.0, 400)
    near = np.linspace(-3.0, 3.0, 601)
    base = np.concatenate([wide, -wide, near, [float(info.tiny), float(info.max) / 4]])
    if op == "acosh":
        base = np.concatenate([1.0 + np.abs(base), [1.0, 1.0 + float(info.eps)]])
    elif op == "atanh":
        inside = base[np.abs(base) < 1.0]
        edge = 1.0 - float(info.eps)
        base = np.concatenate([inside, [edge, -edge]])
    return np.unique(base.astype(dtype))


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("op", _OPS)
def test_the_value_is_within_a_few_ulp(op: str, device: str, dtype: str) -> None:
    x = _operands(op, dtype)
    if device == "metal":  # MLX flushes subnormals on the GPU
        x = x[(np.abs(x) >= np.finfo(dtype).tiny) & (np.abs(x) < 1e30)]
    t = lucid.tensor(x, dtype=getattr(lucid, dtype), device=device)
    got = np.asarray(getattr(lucid, op)(t).to("cpu").numpy())
    want = np.array([_MATH[op](float(v)) for v in x]).astype(dtype)
    ulp = np.abs(got - want) / np.spacing(np.maximum(np.abs(want), np.finfo(dtype).tiny))
    assert float(ulp.max()) <= _ULP[device] + 1, (x[ulp.argmax()], float(ulp.max()))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("op", ["asinh", "atanh"])
def test_a_signed_zero_stays(op: str, device: str) -> None:
    out = getattr(lucid, op)(lucid.tensor([0.0, -0.0], device=device)).to("cpu").numpy()
    assert np.signbit(out).tolist() == [False, True]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("op", _OPS)
def test_views_scalars_and_empties_are_read_as_they_stand(op: str, device: str) -> None:
    low = 1.5 if op == "acosh" else -0.9
    base = lucid.linspace(low, low + 0.8, 24, device=device).reshape(4, 6)
    before = base.tolist()
    f = getattr(lucid, op)
    want = f(base).to("cpu").numpy()
    np.testing.assert_array_equal(f(base.mT).to("cpu").numpy(), want.T)
    np.testing.assert_array_equal(f(base[1:, ::2]).to("cpu").numpy(), want[1:, ::2])
    assert f(base[2, 3]).shape == ()
    assert tuple(f(base[:0]).shape) == (0, 6)
    assert base.tolist() == before


@pytest.mark.parametrize("dtype", [lucid.int32, lucid.float16, lucid.bfloat16])
@pytest.mark.parametrize("op", _OPS)
def test_the_kernel_refuses_other_dtypes_by_name(op: str, dtype: lucid.dtype) -> None:
    x = lucid.ones(2, dtype=dtype)
    with pytest.raises(NotImplementedError, match=rf"{op}.*float32"):
        getattr(_C_engine, f"_{op}")(x._impl)


def _count_kernel_calls(op: str, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """One entry per call of the private kernel: whether a tracer was recording."""
    calls: list[bool] = []
    kernel = getattr(_C_engine, f"_{op}")

    def counting(impl: _C_engine.TensorImpl) -> _C_engine.TensorImpl:
        calls.append(_C_engine.compile.current_tracer() is not None)
        return kernel(impl)

    monkeypatch.setattr(_C_engine, f"_{op}", counting)
    return calls


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("op", _OPS)
def test_a_half_or_complex_call_keeps_the_composite(
    op: str, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_kernel_calls(op, monkeypatch)
    values = [1.5, 2.5] if op == "acosh" else [0.25, -0.5]
    for dtype in (lucid.float16, lucid.bfloat16):
        getattr(lucid, op)(lucid.tensor(values, dtype=dtype, device=device))
    assert calls == []
    # complex asinh evaluates a real float32 asinh inside; the kernel never sees complex
    getattr(lucid, op)(lucid.tensor(values, dtype=lucid.complex64, device=device))
    assert calls == ([False] if op == "asinh" else [])
    calls.clear()
    getattr(lucid, op)(lucid.tensor(values, device=device))
    assert calls == [False]


@pytest.mark.skipif(not metal_available(), reason="compile traces Metal only")
@pytest.mark.parametrize("op", _OPS)
def test_a_compiled_call_keeps_the_composite(op: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recording holds the composite's ops: nothing opaque, nothing dropped."""
    values = [1.5, 2.5] if op == "acosh" else [0.25, -0.5]
    x = lucid.tensor(values, device="metal")
    eager = getattr(lucid, op)(x).to("cpu").numpy()
    calls = _count_kernel_calls(op, monkeypatch)
    compiled = lucid.compile(lambda t: getattr(lucid, op)(t))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        for _ in range(2):
            np.testing.assert_allclose(compiled(x).to("cpu").numpy(), eager, rtol=1e-6)
    assert calls == []


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("op", _OPS)
def test_the_gradient_is_the_composites_slope(op: str, device: str) -> None:
    value = 2.0 if op == "acosh" else 0.5
    x = lucid.tensor([value], device=device, requires_grad=True)
    getattr(lucid, op)(x).sum().backward()
    square = value * value
    want = 1.0 - square if op == "atanh" else math.sqrt(square + (1.0 if op == "asinh" else -1.0))
    assert x.grad is not None
    assert x.grad.item() == pytest.approx(1.0 / want, rel=1e-6)
