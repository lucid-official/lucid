"""Integers Core ML would compute in float: refused, or kept in range (LCD-1244).

Some chips compute int32 in float32 and round past ``2**24``, so every value
that has to be exact here stays within that range, partial sums included, and
the file holds on any chip.  The refused operations reach past it from small
operands.
"""

import warnings
from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.coreml as cml
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.coreml._exact import checked

pytestmark = pytest.mark.skipif(
    not hasattr(_C_engine, "coreml"), reason="the engine was built without the Core ML writer"
)

#: The last integer every chip computes exactly, and one past it.
_LIMIT = 2**24
_WIDE = _LIMIT + 1

_INTEGER_TYPES = [lucid.int32, lucid.int64]

_REFUSED: dict[str, Callable[[lucid.Tensor], lucid.Tensor]] = {
    "linear-constant-weight": lambda x: F.linear(x, lucid.ones((2, 3), dtype=x.dtype)),
    "linear-computed-weight": lambda x: F.linear(x, x),
    "matmul": lambda x: x @ x.permute(1, 0),
    "bilinear": lambda x: F.bilinear(x, x, lucid.ones((1, 3, 3), dtype=x.dtype)),
    "tensordot": lambda x: lucid.tensordot(x, x, dims=([1], [1])),
    "prod": lambda x: x.prod(dim=1),
}

_EXACT: dict[str, Callable[[lucid.Tensor], lucid.Tensor]] = {
    "add": lambda x: x + x,
    "sub": lambda x: x - 2,
    "mul": lambda x: x * 3,
    "floordiv": lambda x: x // 3,
    "remainder": lambda x: x % 7,
    "maximum": lambda x: lucid.maximum(x, x - 1),
    "amax": lambda x: x.amax(dim=1),
    "cumsum": lambda x: x.cumsum(dim=1),
}


class _Of(nn.Module):
    def __init__(self, fn: Callable[[lucid.Tensor], lucid.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.fn(x)


class _Add(nn.Module):
    def forward(self, x: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
        return x + y


@pytest.mark.parametrize("dtype", _INTEGER_TYPES, ids=["int32", "int64"])
@pytest.mark.parametrize("name", list(_REFUSED))
def test_an_integer_operand_core_ml_would_round_is_refused(
    name: str, dtype: lucid.dtype, tmp_path: Path
) -> None:
    x = lucid.tensor([[_WIDE, 2, 3]], dtype=dtype)
    path = tmp_path / "m.mlpackage"
    with pytest.raises(cml.UnsupportedOp, match=r"float32.*x\.float\(\)"):
        cml.export(_Of(_REFUSED[name]).eval(), x, str(path))
    assert not path.exists()


def test_the_suggested_float_cast_exports(tmp_path: Path) -> None:
    model = _Of(lambda x: x.float() @ x.float().permute(1, 0)).eval()
    x = lucid.tensor([[1, 2, 3]], dtype=lucid.int32)
    with cml.export(model, x, str(tmp_path / "m.mlpackage")) as package:
        assert package.verify(model, x) == 0.0


@pytest.mark.parametrize("name", list(_EXACT))
def test_the_integer_operations_that_still_export(name: str, tmp_path: Path) -> None:
    model = _Of(_EXACT[name]).eval()
    third = _LIMIT // 3
    x = lucid.tensor([[third, third - 2, -third]], dtype=lucid.int32)
    with cml.export(model, x, str(tmp_path / "m.mlpackage")) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    assert answer.tolist() == model(x).tolist()


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_an_integer_convolution_is_refused(rank: int, tmp_path: Path) -> None:
    conv = (F.conv1d, F.conv2d, F.conv3d)[rank - 1]
    x = lucid.ones((1, 1) + (3,) * rank, dtype=lucid.int32)
    try:
        conv(x, x)
    except NotImplementedError:
        pytest.skip("eager does not compute integer convolutions on this engine")
    with pytest.raises(cml.UnsupportedOp, match=r"x\.float\(\)"):
        cml.export(_Of(lambda t: conv(t, t)).eval(), x, str(tmp_path / "m.mlpackage"))


def test_the_check_covers_conv_by_its_mil_operator() -> None:
    int32 = _C_engine.coreml.DTYPE_INT32
    with pytest.raises(cml.UnsupportedOp, match="conv2d"):
        checked("conv2d", "conv", [("x", ["x"]), ("strides", ["s"])], lambda _: int32)
    # A convolution's strides are int32 whatever it computes over.
    checked(
        "conv2d",
        "conv",
        [("x", ["x"]), ("strides", ["s"])],
        {"x": _C_engine.coreml.DTYPE_FLOAT32, "s": int32}.get,
    )


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1, 2**40])
def test_an_int64_input_outside_int32_is_refused(value: int, tmp_path: Path) -> None:
    model = _Of(lambda x: x + 0).eval()
    example = lucid.tensor([[1, 2]], dtype=lucid.int64)
    with cml.export(model, example, str(tmp_path / "m.mlpackage")) as package:
        with pytest.raises(ValueError, match="int32"):
            package.predict(lucid.tensor([[value, 0]], dtype=lucid.int64))


_SUMS: dict[str, Callable[[lucid.Tensor], lucid.Tensor]] = {
    "every-axis": lambda x: x.sum(),
    "one-axis": lambda x: x.sum(dim=1),
    "negative-axis": lambda x: x.sum(dim=-1),
    "several-axes": lambda x: x.sum(dim=(0, -1)),
    "keepdim": lambda x: x.sum(dim=1, keepdim=True),
    "every-axis-keepdim": lambda x: x.sum(dim=(0, 1, 2), keepdim=True),
    "size-one-axis": lambda x: x[:, :1].sum(dim=1),
    "int64": lambda x: x.long().sum(dim=-1),
    "count": lambda x: (x > 0).sum(dim=-1),
    "count-every": lambda x: (x > 0).sum(),
    "count-float": lambda x: (x > 0).sum(dim=-1, keepdim=True).float(),
    "dot": lambda x: lucid.linalg.dot(x[0, 1], x[1, 1]),
}


@pytest.mark.parametrize("name", list(_SUMS))
def test_an_integer_sum_is_exact(name: str, tmp_path: Path) -> None:
    model = _Of(_SUMS[name]).eval()
    big = 2**22
    x = lucid.tensor([[[big, 2, -5], [1, 0, 7]], [[-big, -2, 0], [3, big, 1]]], dtype=lucid.int32)
    with cml.export(model, x, str(tmp_path / "m.mlpackage")) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    expected = model(x)
    assert answer.shape == expected.shape
    assert answer.tolist() == expected.tolist()


@pytest.mark.parametrize(
    "rows", [[[_LIMIT - 2, 1, 1, 0, 0]], [[-(_LIMIT - 2), -1, -1, 0, 0]], [[2**23, 2**22, 5, 0, 0]]]
)
def test_a_sum_up_to_the_exact_limit(rows: list[list[int]], tmp_path: Path) -> None:
    model = _Of(lambda x: x.sum(dim=1)).eval()
    x = lucid.tensor(rows, dtype=lucid.int32)
    with cml.export(model, x, str(tmp_path / "m.mlpackage")) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    assert answer.tolist() == model(x).tolist()


def test_a_long_integer_sum_is_exact_at_rank_five(tmp_path: Path) -> None:
    model = _Of(lambda x: x.sum(dim=(1, 4))).eval()
    x = lucid.full((1, 2, 2, 2, 5000), 2**10 + 1, dtype=lucid.int32)
    with cml.export(model, x, str(tmp_path / "m.mlpackage")) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    assert answer.tolist() == model(x).tolist()


@pytest.mark.parametrize("dim", [0, 1])
def test_an_integer_sum_over_a_flexible_axis(dim: int, tmp_path: Path) -> None:
    model = _Of(lambda x: x.sum(dim=dim)).eval()
    x = lucid.full((2, 3), 2**20 + 1, dtype=lucid.int32)
    with cml.export(model, x, str(tmp_path / "m.mlpackage"), shape_range={1: (1, 8)}) as package:
        for length in (1, 3, 8):
            fed = lucid.full((2, length), 2**20 + 1, dtype=lucid.int32)
            answer = package.predict(fed)
            assert isinstance(answer, lucid.Tensor)
            assert answer.tolist() == model(fed).tolist()


def test_an_integer_trace_is_exact(tmp_path: Path) -> None:
    model = _Of(lambda x: lucid.trace(x)).eval()
    x = lucid.tensor([[_LIMIT - 2, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=lucid.int32)
    with cml.export(model, x, str(tmp_path / "m.mlpackage")) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    assert answer.item() == _LIMIT


@pytest.mark.parametrize("dtype", _INTEGER_TYPES, ids=["int32", "int64"])
def test_an_integer_input_past_the_exact_limit_warns_once(
    dtype: lucid.dtype, tmp_path: Path
) -> None:
    model = _Add().eval()
    small = lucid.tensor([[1, 2]], dtype=dtype)
    with cml.export(model, (small, small), str(tmp_path / "m.mlpackage")) as package:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            package.predict((lucid.tensor([[_LIMIT, -_LIMIT]], dtype=dtype), small))
        for value in (_WIDE, -_WIDE):
            wide = lucid.tensor([[value, 0]], dtype=dtype)
            with pytest.warns(UserWarning, match=r"'input_0', 'input_1'.*chip") as caught:
                package.predict((wide, wide))
            assert len(caught) == 1
