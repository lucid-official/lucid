"""A NaN scalar bound makes every element of a clamp NaN (LCD-1192).

The CPU kernel compares elements with the bounds and so dropped a NaN one, answering the
input, while Metal and the reference answer NaN.  Every spelling of a clamp is held to the
same rule, on every device and floating width; the gradient of ``clamp`` there is zero.  An
integer tensor cannot hold the NaN: ``clamp`` promotes it to float, and ``hardtanh``, which
keeps the integer dtype, refuses the bound.
"""

import math
from collections.abc import Callable

import pytest

import lucid
import lucid.nn.functional as F

_NAN = math.nan
_INF = math.inf
_VALUES = [-1.5, 0.0, 2.0, _NAN, _INF, -_INF]
_DTYPES = ["float32", "float16", "bfloat16"]

_BOUNDS = [(_NAN, None), (None, _NAN), (_NAN, 1.0), (-1.0, _NAN), (_NAN, _NAN)]
_PAIRS = [(lo, hi) for lo, hi in _BOUNDS if lo is not None and hi is not None]

_Op = Callable[[lucid.Tensor, float | None, float | None], lucid.Tensor]

_CLAMPS: dict[str, _Op] = {
    "clamp": lambda x, lo, hi: lucid.clamp(x, min=lo, max=hi),
    "clip": lambda x, lo, hi: lucid.clip(x, min=lo, max=hi),
    "method": lambda x, lo, hi: x.clamp(lo, hi),
    "clamp_": lambda x, lo, hi: x.clone().clamp_(lo, hi),
    "clip_": lambda x, lo, hi: x.clone().clip_(lo, hi),
}

_HARDTANHS: dict[str, _Op] = {
    "hardtanh": lambda x, lo, hi: F.hardtanh(x, lo, hi),
    "hardtanh-inplace": lambda x, lo, hi: F.hardtanh(x.clone(), lo, hi, inplace=True),
    "hardtanh_": lambda x, lo, hi: F.hardtanh_(x.clone(), lo, hi),
}


def _tensor(values: object, dtype: str, device: str) -> lucid.Tensor:
    return lucid.tensor(values, dtype=getattr(lucid, dtype), device=device)


def _all_nan(out: lucid.Tensor) -> None:
    assert bool(lucid.isnan(out).all().item()), out


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", list(_CLAMPS))
@pytest.mark.parametrize(("lo", "hi"), _BOUNDS, ids=str)
def test_a_nan_bound_makes_every_element_nan(
    device: str, dtype: str, name: str, lo: float | None, hi: float | None
) -> None:
    out = _CLAMPS[name](_tensor(_VALUES, dtype, device), lo, hi)
    assert out.dtype == getattr(lucid, dtype)
    _all_nan(out)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", list(_HARDTANHS))
@pytest.mark.parametrize(("lo", "hi"), _PAIRS, ids=str)
def test_a_nan_bound_makes_every_hardtanh_element_nan(
    device: str, dtype: str, name: str, lo: float, hi: float
) -> None:
    _all_nan(_HARDTANHS[name](_tensor(_VALUES, dtype, device), lo, hi))


@pytest.mark.parametrize(
    "op",
    [
        lambda x: lucid.clamp_min(x, _NAN),
        lambda x: lucid.clamp_max(x, _NAN),
        lambda x: x.clone().clamp_min_(_NAN),
        lambda x: x.clone().clamp_max_(_NAN),
    ],
    ids=["clamp_min", "clamp_max", "clamp_min_", "clamp_max_"],
)
def test_a_one_sided_nan_bound(device: str, op: Callable[[lucid.Tensor], lucid.Tensor]) -> None:
    _all_nan(op(_tensor(_VALUES, "float32", device)))


def test_a_nan_bound_on_a_double_tensor() -> None:
    _all_nan(lucid.clamp(_tensor(_VALUES, "float64", "cpu"), min=_NAN))


@pytest.mark.parametrize("shape", [(), (0,), (2, 0)], ids=str)
def test_a_nan_bound_keeps_the_shape(device: str, shape: tuple[int, ...]) -> None:
    out = lucid.clamp(lucid.zeros(shape, device=device), max=_NAN)
    assert out.shape == shape
    _all_nan(out)


def test_a_nan_bound_on_a_non_contiguous_view(device: str) -> None:
    x = lucid.arange(6, dtype=lucid.float32, device=device).reshape((2, 3)).T
    _all_nan(lucid.clamp(x, min=_NAN))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("lo", "hi"), _BOUNDS, ids=str)
def test_the_gradient_at_a_nan_bound_is_zero(
    device: str, dtype: str, lo: float | None, hi: float | None
) -> None:
    x = _tensor(_VALUES, dtype, device)
    x.requires_grad = True
    lucid.clamp(x, lo, hi).sum().backward()
    assert x.grad is not None and x.grad.tolist() == [0.0] * len(_VALUES)


def test_an_integer_input_is_promoted_and_answers_nan(device: str) -> None:
    out = lucid.clamp(lucid.tensor([-1, 0, 2], device=device), min=_NAN)
    assert out.dtype == lucid.float32
    _all_nan(out)


@pytest.mark.parametrize(
    ("lo", "hi"), [(_NAN, 1.0), (-_INF, 1.0), (-1.0, _INF), (-1e30, 1.0)], ids=str
)
def test_an_integer_hardtanh_refuses_a_bound_int64_cannot_hold(
    device: str, lo: float, hi: float
) -> None:
    with pytest.raises(ValueError, match="int64 holds"):
        F.hardtanh(lucid.tensor([-1, 0, 2], device=device), lo, hi)


def test_an_integer_hardtanh_takes_the_int64_limits(device: str) -> None:
    x = lucid.tensor([-1, 0, 2], device=device)
    assert F.hardtanh(x, -(2**63), 2**63 - 1).tolist() == [-1, 0, 2]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_clip_grad_value_with_a_nan_value(device: str, dtype: str) -> None:
    p = lucid.nn.Parameter(_tensor(_VALUES, dtype, device))
    p.grad = _tensor(_VALUES, dtype, device)
    lucid.nn.utils.clip_grad_value_([p], _NAN)
    _all_nan(p.grad)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_hardshrink_keeps_every_element_at_a_nan_threshold(device: str, dtype: str) -> None:
    x = _tensor(_VALUES, dtype, device)
    x.requires_grad = True
    out = F.hardshrink(x, _NAN)
    out.sum().backward()
    got = out.tolist()
    assert math.isnan(got[3])
    assert got[:3] + got[4:] == [-1.5, 0.0, 2.0, _INF, -_INF]
    assert x.grad is not None and x.grad.tolist() == [0.0] * len(_VALUES)


@pytest.mark.parametrize("lambd", [_NAN, _INF, -1.0], ids=str)
def test_softshrink_refuses_a_threshold_out_of_range(device: str, lambd: float) -> None:
    with pytest.raises(ValueError, match="no less than 0.0"):
        F.softshrink(_tensor(_VALUES, "float32", device), lambd)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_infinite_bounds_leave_the_values(device: str, dtype: str) -> None:
    got = lucid.clamp(_tensor(_VALUES, dtype, device), -_INF, _INF).tolist()
    assert [v for v in got if not math.isnan(v)] == [-1.5, 0.0, 2.0, _INF, -_INF]
    assert math.isnan(got[3])
