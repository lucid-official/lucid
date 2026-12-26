"""Compiled ``nan_to_num`` replaces what eager replaces, in every dtype (LCD-1275).

The emitter compared with FLT_MAX cast to the input's dtype.  In float16 and bfloat16
that is infinity, which nothing exceeds, so an infinity stayed and ``posinf`` and
``neginf`` were ignored.
"""

import warnings

import pytest

import lucid
import lucid.nn as nn
from lucid._types import DTypeLike
from lucid.compile._entry.function import compiled_step

pytestmark = pytest.mark.skipif(
    not lucid.metal.is_available(), reason="the compiler targets the Metal stream"
)

_INF = float("inf")
_ARGUMENTS: dict[str, dict[str, float]] = {
    "defaults": {},
    "nan": {"nan": 3.0},
    "posinf": {"posinf": 5.0},
    "neginf": {"neginf": -5.0},
    "all": {"nan": 3.0, "posinf": 5.0, "neginf": -5.0},
    "swapped": {"posinf": -7.0, "neginf": 7.0},
    "to-infinity": {"nan": _INF, "posinf": -_INF, "neginf": _INF},
}


@pytest.mark.parametrize("arguments", list(_ARGUMENTS.values()), ids=list(_ARGUMENTS))
@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16, lucid.float32], ids=str)
def test_compiled_replaces_what_eager_replaces(
    dtype: DTypeLike, arguments: dict[str, float]
) -> None:
    top = lucid.finfo(dtype).max
    values = [_INF, -_INF, float("nan"), top, -top, 1.5, 0.0, -0.0]
    x = lucid.tensor(values, dtype=dtype, device="metal")
    fn = lucid.compile.compile(lambda t: lucid.nan_to_num(t, **arguments))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = fn(x)
    want = lucid.nan_to_num(x, **arguments)
    assert got.dtype == want.dtype
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("dtype", [lucid.int8, lucid.int32, lucid.int64, lucid.bool_], ids=str)
def test_an_integer_passes_unchanged(dtype: DTypeLike) -> None:
    x = lucid.tensor([0, 1, 1, 0], dtype=dtype, device="metal")
    got = lucid.compile.compile(lambda t: lucid.nan_to_num(t, nan=9.0, posinf=9.0))(x)
    assert got.dtype == x.dtype
    assert got.tolist() == x.tolist()


class _Replaced(nn.Module):
    def __init__(self, dtype: DTypeLike) -> None:
        super().__init__()
        self.w = nn.Parameter(lucid.tensor([_INF, -_INF, float("nan"), 1.5], dtype=dtype))

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return lucid.nan_to_num(self.w, nan=1.0, posinf=2.0, neginf=3.0) * x


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16, lucid.float32], ids=str)
def test_the_gradient_stops_at_a_replaced_value(dtype: DTypeLike) -> None:
    model = _Replaced(dtype).to("metal")
    x = lucid.full((4,), 2.0, dtype=dtype, device="metal")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss = compiled_step(model, x, lambda y: y.sum())
    assert loss.item() == 15.0
    assert model.w.grad is not None
    assert model.w.grad.tolist() == [0.0, 0.0, 0.0, 2.0]
