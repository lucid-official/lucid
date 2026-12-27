"""A number an integer dtype cannot hold is refused wherever it is written (LCD-1065).

One rule, owned by ``lucid._operands._scalar_cast``: every entry that stores, fills or clamps
with a Python number reads it at the destination's width and refuses one outside it,
instead of saturating or wrapping into a different number.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn.functional as F

_Write = Callable[[object, int, str], lucid.Tensor]


def _zeros(dtype: object, device: str) -> lucid.Tensor:
    return lucid.zeros(2, dtype=dtype, device=device)


def _set_item(dtype: object, value: int, device: str) -> lucid.Tensor:
    x = _zeros(dtype, device)
    x[0] = value
    return x


def _set_mask(dtype: object, value: int, device: str) -> lucid.Tensor:
    x = _zeros(dtype, device)
    x[_zeros(dtype, device) == 0] = value
    return x


def _scatter(dtype: object, value: int, device: str) -> lucid.Tensor:
    x = _zeros(dtype, device)
    x.scatter_(0, lucid.tensor([0], device=device), value)
    return x


def _fill_diagonal(dtype: object, value: int, device: str) -> lucid.Tensor:
    x = lucid.zeros(2, 2, dtype=dtype, device=device)
    x.fill_diagonal_(value)
    return x


_WRITES: dict[str, _Write] = {
    "tensor": lambda d, v, dev: lucid.tensor([v], dtype=d, device=dev),
    "full": lambda d, v, dev: lucid.full((2,), v, dtype=d, device=dev),
    "full_like": lambda d, v, dev: lucid.full_like(_zeros(d, dev), v),
    "new_full": lambda d, v, dev: _zeros(d, dev).new_full((2,), v),
    "fill_": lambda d, v, dev: _zeros(d, dev).fill_(v),
    "setitem-int": _set_item,
    "setitem-mask": _set_mask,
    "masked_fill": lambda d, v, dev: _zeros(d, dev).masked_fill(_zeros(d, dev) == 0, v),
    "where": lambda d, v, dev: lucid.where(_zeros(d, dev) == 0, v, _zeros(d, dev)),
    "index_fill": lambda d, v, dev: _zeros(d, dev).index_fill(0, lucid.tensor([0], device=dev), v),
    "scatter_": _scatter,
    "fill_diagonal_": _fill_diagonal,
    "clamp-min": lambda d, v, dev: _zeros(d, dev).clamp(min=v),
    "clamp_-max": lambda d, v, dev: _zeros(d, dev).clamp_(max=v),
    "pad": lambda d, v, dev: F.pad(_zeros(d, dev), (1, 1), value=v),
}

_WIDTHS: dict[str, int] = {"int8": 8, "int16": 16, "int32": 32, "int64": 64}


@pytest.mark.parametrize("write", _WRITES)
@pytest.mark.parametrize("dtype", _WIDTHS)
def test_number_outside_the_width_is_refused(device: str, write: str, dtype: str) -> None:
    top = 2 ** (_WIDTHS[dtype] - 1)
    outside = (top, -top - 1)
    if write == "pad" and dtype == "int64":
        # ``pad`` reads its fill as a float, and int64 takes the float 2**63.
        outside = (2 * top, -2 * top)
    for value in outside:
        # Past int64 the number has no scalar form at all: an OverflowError on most
        # routes, a ValueError through ``tensor`` and assignment, as the reference's.
        with pytest.raises((RuntimeError, OverflowError, ValueError)):
            _WRITES[write](getattr(lucid, dtype), value, device)


@pytest.mark.parametrize("write", _WRITES)
@pytest.mark.parametrize("dtype", _WIDTHS)
def test_the_ends_of_the_width_are_accepted(device: str, write: str, dtype: str) -> None:
    top = 2 ** (_WIDTHS[dtype] - 1)
    for value in (top - 1, -top):
        _WRITES[write](getattr(lucid, dtype), value, device)


@pytest.mark.parametrize("write", _WRITES)
def test_the_refusal_is_the_reference_class(write: str) -> None:
    with pytest.raises(RuntimeError) as caught:
        _WRITES[write](lucid.int8, 128, "cpu")
    assert type(caught.value) is RuntimeError


def test_pad_saturates_the_float_two_to_the_63_as_the_reference_does() -> None:
    out = F.pad(lucid.zeros(1, dtype=lucid.int64), (0, 1), value=2**63)
    assert out.tolist() == [0, 2**63 - 1]
