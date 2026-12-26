"""int8 and int16 results of a package are eager's, at their own width (LCD-1248).

A MIL program holds them as int32, so ``127 + 1`` came out ``128`` and a cast
to int8 changed nothing, on every compute unit and with no error.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.coreml as cml
import lucid.nn.functional as F
from lucid._C import engine as _C_engine

pytestmark = pytest.mark.skipif(
    not hasattr(_C_engine, "coreml"), reason="the engine was built without the Core ML writer"
)

_NARROW = [lucid.int8, lucid.int16]
_Tensors = Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]


def _limits(dtype: lucid.dtype) -> tuple[int, int]:
    half = 2**7 if dtype == lucid.int8 else 2**15
    return -half, half - 1


def _operands(dtype: lucid.dtype) -> tuple[lucid.Tensor, lucid.Tensor]:
    """Two int32 rows at the limits of ``dtype``; the second holds no zero."""
    low, high = _limits(dtype)
    x = [[high, high, low, low], [3, -1, 0, high - 27]]
    y = [[1, 2, -1, low], [5, -1, 7, high]]
    return lucid.tensor(x, dtype=lucid.int32), lucid.tensor(y, dtype=lucid.int32)


_OPERATIONS: dict[str, _Tensors] = {
    "cast": lambda a, b: a,
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "reverse-sub": lambda a, b: 100 - a,
    "mul": lambda a, b: a * b,
    "mul-scalar": lambda a, b: a * 100,
    "neg": lambda a, b: -a,
    "abs": lambda a, b: a.abs(),
    "square": lambda a, b: a.square(),
    "floordiv": lambda a, b: a // b,
    "floordiv-minus-one": lambda a, b: a // -1,
    "remainder": lambda a, b: a % b,
    "fmod": lambda a, b: lucid.fmod(a, b),
    "pow-zero": lambda a, b: a**0,
    "pow-two": lambda a, b: a**2,
    "pow-three": lambda a, b: a**3,
    "pow-constant-tensor": lambda a, b: a ** lucid.tensor([2, 0, 5, 3], dtype=a.dtype),
    "pow-negative-constant": lambda a, b: a ** lucid.tensor([-1, 2, -3, 0], dtype=a.dtype),
    "pow-five": lambda a, b: a**5,
    "pow-tensor": lambda a, b: a ** b.abs().clamp(0, 100),
    "pow-base-scalar": lambda a, b: 3 ** b.abs().clamp(0, 100),
    "addcmul": lambda a, b: lucid.addcmul(a, a, b),
    "diff": lambda a, b: lucid.diff(a),
    "outer": lambda a, b: lucid.linalg.outer(a[0], b[0]),
    "kron": lambda a, b: lucid.kron(a[:1], b[:1]),
    "dot": lambda a, b: lucid.linalg.dot(a[0], b[0]),
    "arange": lambda a, b: a + lucid.arange(4, dtype=a.dtype),
    "after-a-wrap": lambda a, b: lucid.maximum(a + b, b),
    "compare-a-wrap": lambda a, b: (a + b) > 0,
    "divide-a-wrap": lambda a, b: (a + b) // 3,
    "sum-a-wrap": lambda a, b: (a + b).sum(dim=1),
    "cumsum": lambda a, b: a.cumsum(dim=1),
    "trace": lambda a, b: lucid.trace(a[:, :2] + b[:, :2]),
    "scatter-add": lambda a, b: a.scatter_add(1, (a * 0).long(), b),
    "pad": lambda a, b: F.pad(a + b, (1, 2), value=2),
    "clamp": lambda a, b: (a + b).clamp(-5, 5),
    "where": lambda a, b: lucid.where(a > 0, a + b, b),
    "amax": lambda a, b: (a * b).amax(dim=1),
    "sort": lambda a, b: lucid.sort(a * b, 1)[0],
}


class _Narrow(nn.Module):
    """``fn`` of the two inputs cast to ``dtype``, read back as int32."""

    def __init__(self, dtype: lucid.dtype, fn: _Tensors) -> None:
        super().__init__()
        self.dtype = dtype
        self.fn = fn

    def forward(self, x: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
        return self.fn(x.to(self.dtype), y.to(self.dtype)).to(lucid.int32)


class _Of(nn.Module):
    def __init__(self, fn: Callable[[lucid.Tensor], lucid.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.fn(x)


def _assert_eager(
    model: nn.Module, inputs: object, path: Path, units: cml.ComputeUnits | None = None
) -> None:
    kwargs = {} if units is None else {"compute_units": units}
    with cml.export(model.eval(), inputs, str(path), **kwargs) as package:
        answer = package.predict(inputs)
    assert isinstance(answer, lucid.Tensor)
    want = model(*inputs) if isinstance(inputs, tuple) else model(inputs)
    assert answer.shape == want.shape
    assert answer.tolist() == want.tolist()


#: Powers by a tensor: int8 only.
_TENSOR_POWERS = ("pow-tensor", "pow-base-scalar")


@pytest.mark.parametrize("dtype", _NARROW, ids=["int8", "int16"])
@pytest.mark.parametrize("name", list(_OPERATIONS))
def test_a_narrow_result_is_eagers(name: str, dtype: lucid.dtype, tmp_path: Path) -> None:
    if dtype == lucid.int16 and name in _TENSOR_POWERS:
        pytest.skip("refused: see test_an_int16_tensor_exponent_is_refused")
    model = _Narrow(dtype, _OPERATIONS[name])
    _assert_eager(model, _operands(dtype), tmp_path / "m.mlpackage")


@pytest.mark.parametrize("units", list(cml.ComputeUnits), ids=lambda u: u.name)
@pytest.mark.parametrize("name", ["mul", "pow-five"])
def test_every_compute_unit_wraps(name: str, units: cml.ComputeUnits, tmp_path: Path) -> None:
    model = _Narrow(lucid.int16, _OPERATIONS[name])
    _assert_eager(model, _operands(lucid.int16), tmp_path / "m.mlpackage", units)


@pytest.mark.parametrize("dtype", _NARROW, ids=["int8", "int16"])
def test_a_negative_exponent_at_a_narrow_width(dtype: lucid.dtype, tmp_path: Path) -> None:
    powers = [-2, -3, -2, 3, 0]
    model = _Of(lambda x: (x.to(dtype) ** lucid.tensor(powers, dtype=dtype)).to(lucid.int32))
    x = lucid.tensor([1, -1, -1, 2, 5], dtype=lucid.int32)
    _assert_eager(model, x, tmp_path / "m.mlpackage")


@pytest.mark.parametrize("name", _TENSOR_POWERS)
@pytest.mark.parametrize("open_axis", [False, True], ids=["fixed", "open"])
def test_an_int16_tensor_exponent_is_refused(name: str, open_axis: bool, tmp_path: Path) -> None:
    fn = _OPERATIONS[name]
    model = _Of(lambda x: fn(x.to(lucid.int16), x.to(lucid.int16)).to(lucid.int32)).eval()
    path = tmp_path / "m.mlpackage"
    x, _ = _operands(lucid.int16)
    bounds = {1: (2, 8)} if open_axis else None
    with pytest.raises(cml.UnsupportedOp, match=r"constant exponent.*x\.int\(\)"):
        cml.export(model, x, str(path), shape_range=bounds)
    assert not path.exists()


@pytest.mark.parametrize("dtype", _NARROW, ids=["int8", "int16"])
@pytest.mark.parametrize("precision", [cml.Precision.FLOAT16, cml.Precision.FLOAT32])
def test_a_float_saturates_into_a_narrow_type(
    dtype: lucid.dtype, precision: cml.Precision, tmp_path: Path
) -> None:
    class Cast(nn.Module):
        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            return x.to(dtype).to(lucid.int32)

    x = lucid.tensor([127.5, 300.0, -129.5, -0.5, 6e4, -6e4, float("nan"), float("inf")])
    model = Cast().eval()
    path = str(tmp_path / "m.mlpackage")
    with cml.export(model, x, path, precision=precision) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    want = model(x.half().float() if precision is cml.Precision.FLOAT16 else x)
    assert answer.tolist() == want.tolist()


@pytest.mark.parametrize("dtype", _NARROW, ids=["int8", "int16"])
@pytest.mark.parametrize("source", [lucid.int64, lucid.int16, lucid.bool_], ids=str)
def test_a_cast_from_another_integer_type(
    dtype: lucid.dtype, source: lucid.dtype, tmp_path: Path
) -> None:
    class Cast(nn.Module):
        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            return x.to(source).to(dtype).to(lucid.int32)

    x = lucid.tensor([127, 128, -129, 40000, 0], dtype=lucid.int32)
    _assert_eager(Cast(), x, tmp_path / "m.mlpackage")


@pytest.mark.parametrize("dtype", _NARROW, ids=["int8", "int16"])
def test_a_narrow_result_over_a_flexible_axis(dtype: lucid.dtype, tmp_path: Path) -> None:
    def forward(x: lucid.Tensor) -> lucid.Tensor:
        held = x.to(dtype)
        return F.pad(held * held + held**2, (1, 1), value=-3).to(lucid.int32)

    model = _Of(forward).eval()
    x, _ = _operands(dtype)
    with cml.export(model, x, str(tmp_path / "m.mlpackage"), shape_range={1: (1, 8)}) as package:
        for length in (1, 3, 4):
            answer = package.predict(x[:, :length].contiguous())
            assert isinstance(answer, lucid.Tensor)
            assert answer.tolist() == model(x[:, :length]).tolist()


_UNCHANGED: dict[str, Callable[[lucid.Tensor], lucid.Tensor]] = {
    "detach": lambda x: x.detach(),
    "no-pad": lambda x: F.pad(x, (0, 0)),
    "no-roll": lambda x: lucid.roll(x, 4, 1),
}


@pytest.mark.parametrize("units", list(cml.ComputeUnits), ids=lambda u: u.name)
@pytest.mark.parametrize("name", list(_UNCHANGED))
def test_an_integer_passed_through_is_unchanged(
    name: str, units: cml.ComputeUnits, tmp_path: Path
) -> None:
    """MIL ``identity`` of an int32 input saturated anything past ``2**23``."""
    model = _Of(_UNCHANGED[name])
    x = lucid.tensor([[3, 2**23 + 1, 2**24 - 1, -(2**24 - 1)]], dtype=lucid.int32)
    _assert_eager(model, x, tmp_path / "m.mlpackage", units)


@pytest.mark.parametrize(("dtype", "most"), [(lucid.int8, 131072), (lucid.int16, 512)])
def test_a_narrow_dot_product_up_to_the_exact_length(
    dtype: lucid.dtype, most: int, tmp_path: Path
) -> None:
    low, _ = _limits(dtype)
    model = _Narrow(dtype, lambda a, b: lucid.linalg.dot(a, b))
    x = lucid.full((most,), low, dtype=lucid.int32)
    _assert_eager(model, (x, x), tmp_path / "m.mlpackage")
    longer = lucid.full((most + 1,), low, dtype=lucid.int32)
    refused = tmp_path / "longer.mlpackage"
    with pytest.raises(cml.UnsupportedOp, match=rf"at most {most}"):
        cml.export(model.eval(), (longer, longer), str(refused))
    assert not refused.exists()


_PADS: dict[str, Callable[[lucid.Tensor], lucid.Tensor]] = {
    "constant": lambda x: F.pad(x, (1, 2), value=7),
    "both-axes": lambda x: F.pad(x, (0, 1, 2, 0), value=-4),
    "truncated": lambda x: F.pad(x, (1, 0), value=-2.7),
    "crop": lambda x: F.pad(x, (-1, 2), value=1),
    "nothing": lambda x: F.pad(x, (0, 0)),
    "int64": lambda x: F.pad(x.long(), (2, 2)),
    "reflect": lambda x: F.pad(x.reshape(1, 2, 4), (1, 1), mode="reflect"),
    "replicate": lambda x: F.pad(x.reshape(1, 2, 4), (1, 1), mode="replicate"),
    "circular": lambda x: F.pad(x.reshape(1, 2, 4), (1, 1), mode="circular"),
}


@pytest.mark.parametrize("name", list(_PADS))
def test_an_integer_pad_exports_and_is_eagers(name: str, tmp_path: Path) -> None:
    x = lucid.tensor([[1, 2, 3, 2**24 - 1], [-5, 6, -7, 8]], dtype=lucid.int32)
    _assert_eager(_Of(_PADS[name]), x, tmp_path / "m.mlpackage")


@pytest.mark.parametrize("dim", [0, 1])
def test_an_integer_pad_over_a_flexible_axis(dim: int, tmp_path: Path) -> None:
    pads = (2, 1) if dim else (0, 0, 2, 1)
    model = _Of(lambda x: F.pad(x, pads, value=9)).eval()
    x = lucid.arange(6, dtype=lucid.int32).reshape(2, 3)
    with cml.export(model, x, str(tmp_path / "m.mlpackage"), shape_range={1: (1, 8)}) as package:
        for length in (1, 3, 8):
            fed = lucid.arange(2 * length, dtype=lucid.int32).reshape(2, length)
            answer = package.predict(fed)
            assert isinstance(answer, lucid.Tensor)
            assert answer.tolist() == model(fed).tolist()


#: The operations whose shapes can follow an open axis.
_OVER_AN_OPEN_AXIS = [
    "add",
    "mul",
    "mul-scalar",
    "neg",
    "square",
    "floordiv",
    "remainder",
    "pow-two",
    "pow-three",
    "pow-tensor",
    "addcmul",
    "sum-a-wrap",
    "cumsum",
    "scatter-add",
    "pad",
]


@pytest.mark.parametrize("dtype", _NARROW, ids=["int8", "int16"])
@pytest.mark.parametrize("name", _OVER_AN_OPEN_AXIS)
def test_a_narrow_result_over_an_open_axis(name: str, dtype: lucid.dtype, tmp_path: Path) -> None:
    if dtype == lucid.int16 and name in _TENSOR_POWERS:
        pytest.skip("refused: see test_an_int16_tensor_exponent_is_refused")
    fn = _OPERATIONS[name]

    class Open(nn.Module):
        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            a = x.to(dtype)
            # A divisor read off the same input, never zero.
            return fn(a, a * 2 + 1).to(lucid.int32)

    model = Open().eval()
    x, _ = _operands(dtype)
    with cml.export(model, x, str(tmp_path / "m.mlpackage"), shape_range={1: (2, 8)}) as package:
        for length in (2, 3, 4):
            fed = x[:, :length].contiguous()
            answer = package.predict(fed)
            assert isinstance(answer, lucid.Tensor)
            assert answer.tolist() == model(fed).tolist()


@pytest.mark.parametrize("dtype", _NARROW, ids=["int8", "int16"])
def test_a_narrow_dot_product_over_an_open_axis_is_refused(
    dtype: lucid.dtype, tmp_path: Path
) -> None:
    model = _Of(lambda x: lucid.linalg.dot(x.to(dtype), x.to(dtype)).to(lucid.int32)).eval()
    path = tmp_path / "m.mlpackage"
    with pytest.raises(cml.UnsupportedOp, match="fixed length"):
        cml.export(model, lucid.ones((4,), dtype=lucid.int32), str(path), shape_range={0: (1, 8)})
    assert not path.exists()


@pytest.mark.parametrize("units", list(cml.ComputeUnits), ids=lambda u: u.name)
def test_an_integer_passed_through_is_unchanged_on_an_open_axis(
    units: cml.ComputeUnits, tmp_path: Path
) -> None:
    model = _Of(lambda x: x.detach()).eval()
    row = [3, 2**23 + 1, 2**24 - 1, -(2**24 - 1), 2**23, -(2**23) - 1, 0, 2**24]
    x = lucid.tensor([row], dtype=lucid.int32)
    with cml.export(
        model, x, str(tmp_path / "m.mlpackage"), shape_range={1: (1, 8)}, compute_units=units
    ) as package:
        for length in (1, 3, 8):
            fed = x[:, :length].contiguous()
            answer = package.predict(fed)
            assert isinstance(answer, lucid.Tensor)
            assert answer.tolist() == fed.tolist()
