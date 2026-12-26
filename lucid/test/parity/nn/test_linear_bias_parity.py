"""``F.linear`` and ``F.bilinear`` take the biases the reference takes (LCD-1242)."""

import itertools
import math
from types import ModuleType

import pytest

import lucid
from lucid.nn.functional import bilinear, linear

pytestmark = pytest.mark.parity

_BATCHES = [(), (1,), (2,), (5,), (5, 2), (1, 1), (0,), (0, 2), (1, 0)]


def _bias_shapes(batch: tuple[int, ...], out: int) -> list[tuple[int, ...]]:
    sizes = sorted({0, 1, 2, out, math.prod(batch), *batch})
    return [s for r in range(4) for s in itertools.product(sizes, repeat=r)]


def _ramp(lib: ModuleType, shape: tuple[int, ...]) -> object:
    values = [float(i % 7 - 2) for i in range(math.prod(shape))]
    return lib.tensor(values, dtype=lib.float32).reshape(shape)


def _run(lib: ModuleType, apply: object, shapes: tuple[tuple[int, ...], ...]) -> object:
    try:
        out = apply(*[_ramp(lib, s) for s in shapes])  # type: ignore[operator]
    except (RuntimeError, IndexError):
        return "refused"
    return tuple(out.shape), out.tolist()


@pytest.mark.parametrize("out", (3, 1))
@pytest.mark.parametrize("batch", _BATCHES, ids=str)
@pytest.mark.parametrize("vector", (False, True), ids=("matrix", "vector"))
def test_linear(batch: tuple[int, ...], out: int, vector: bool, ref: ModuleType) -> None:
    weight = (4,) if vector else (out, 4)
    differ = []
    for bias in _bias_shapes(batch, out):
        shapes = (batch + (4,), weight, bias)
        expected = _run(ref, ref.nn.functional.linear, shapes)
        if _run(lucid, linear, shapes) != expected:
            differ.append(bias)
    assert not differ


@pytest.mark.parametrize("out", (3, 1))
@pytest.mark.parametrize("batch", _BATCHES, ids=str)
def test_bilinear(batch: tuple[int, ...], out: int, ref: ModuleType) -> None:
    differ = []
    for bias in _bias_shapes(batch, out):
        shapes = (batch + (2,), batch + (4,), (out, 2, 4), bias)
        expected = _run(ref, ref.nn.functional.bilinear, shapes)
        if _run(lucid, bilinear, shapes) != expected:
            differ.append(bias)
    assert not differ


@pytest.mark.parametrize("bias_dtype", ("float16", "float32", "int32", "int8", "complex64"))
@pytest.mark.parametrize("dtype", ("float16", "float32", "int32", "int8", "complex64"))
@pytest.mark.parametrize(
    ("shape", "bias_shape"),
    [((2, 4), (3,)), ((2, 4), ()), ((5, 2, 4), (3,)), ((5, 2, 4), ())],
    ids=str,
)
def test_linear_dtypes(
    shape: tuple[int, ...],
    bias_shape: tuple[int, ...],
    dtype: str,
    bias_dtype: str,
    ref: ModuleType,
) -> None:
    def call(lib: ModuleType, apply: object) -> object:
        x = lib.ones(shape, dtype=getattr(lib, dtype))
        w = lib.ones((3, 4), dtype=getattr(lib, dtype))
        bias = lib.ones(bias_shape, dtype=getattr(lib, bias_dtype))
        try:
            out = apply(x, w, bias)  # type: ignore[operator]
        except RuntimeError:
            return "refused"
        return str(out.dtype).split(".")[-1], out.tolist()

    assert call(lucid, linear) == call(ref, ref.nn.functional.linear)


@pytest.mark.parametrize(
    ("shape", "bias_shape"),
    [((2, 4), ()), ((2, 4), (2, 1)), ((5, 2, 4), (10, 1)), ((5, 2, 4), (1, 3))],
    ids=str,
)
def test_linear_gradients(
    shape: tuple[int, ...], bias_shape: tuple[int, ...], ref: ModuleType
) -> None:
    def call(lib: ModuleType, apply: object) -> list[object]:
        operands = [_ramp(lib, s) for s in (shape, (3, 4), bias_shape)]
        for t in operands:
            t.requires_grad_(True)  # type: ignore[attr-defined]
        out = apply(*operands)  # type: ignore[operator]
        grads = lib.autograd.grad((out * out).sum(), operands)
        return [g.tolist() for g in grads]

    assert call(lucid, linear) == call(ref, ref.nn.functional.linear)
