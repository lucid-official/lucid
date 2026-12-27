"""LCD-1228: ``where`` over tensors of one dtype goes straight to the engine.

The general path ranks and casts its operands, several times the cost of the
select on a small tensor.  Tensors of one dtype under a bool condition need
none of it; everything else must still take it.
"""

import pytest

import lucid
from lucid._operands import _promotion


@pytest.fixture
def ranked(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry per call of the dtype ranking the general path starts with."""
    calls: list[int] = []
    result_type = _promotion.result_type

    def counting(*operands: object, **kwargs: object) -> object:
        calls.append(len(operands))
        return result_type(*operands, **kwargs)

    monkeypatch.setattr(_promotion, "result_type", counting)
    return calls


@pytest.mark.parametrize("form", ["function", "method", "keywords"])
def test_one_dtype_skips_the_ranking(device: str, ranked: list[int], form: str) -> None:
    c = lucid.tensor([True, False, True], device=device)
    x = lucid.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
    y = lucid.tensor([10.0], device=device, requires_grad=True)
    ranked.clear()
    if form == "function":
        out = lucid.where(c, x, y)
    elif form == "method":
        out = x.where(c, y)
    else:
        out = lucid.where(condition=c, input=x, other=y)
    assert not ranked
    assert out.tolist() == [1.0, 10.0, 3.0]
    out.sum().backward()
    assert x.grad.tolist() == [1.0, 0.0, 1.0]
    assert y.grad.tolist() == [1.0]


@pytest.mark.parametrize(
    ("other", "dtype"),
    [
        (lambda d: lucid.tensor([0, 0], device=d), lucid.float32),
        (lambda d: lucid.tensor([0.0, 0.0], dtype=lucid.float16, device=d), lucid.float32),
        (lambda d: 0.0, lucid.float32),
    ],
    ids=["int64", "float16", "scalar"],
)
def test_other_operands_take_the_general_path(
    device: str, ranked: list[int], other: object, dtype: lucid.dtype
) -> None:
    c = lucid.tensor([True, False], device=device)
    x = lucid.tensor([1.5, 2.5], device=device)
    out = lucid.where(c, x, other(device))
    assert ranked
    assert out.dtype == dtype
    assert out.tolist() == [1.5, 0.0]


def test_a_non_bool_condition_is_still_cast(device: str) -> None:
    c = lucid.tensor([2, 0], device=device)
    x = lucid.tensor([1.0, 2.0], device=device)
    assert lucid.where(c, x, x + 1).tolist() == [1.0, 3.0]


def test_shapes_that_do_not_broadcast_are_refused(device: str) -> None:
    c = lucid.tensor([True, False], device=device)
    x = lucid.ones(2, device=device)
    with pytest.raises(RuntimeError):
        lucid.where(c, x, lucid.ones(3, device=device))


_BIG = float(2**63)


@pytest.mark.parametrize("swap", [False, True], ids=["input", "other"])
@pytest.mark.parametrize("dtype", [lucid.float16, lucid.float32, lucid.complex64], ids=str)
def test_an_int_past_int64_keeps_its_sign(
    device: str, ranked: list[int], dtype: lucid.dtype, swap: bool
) -> None:
    """It went through an int64 of its own first, and came back as -2**63."""
    c = lucid.tensor([swap, not swap], device=device)
    branches = (2**63, lucid.ones(2, dtype=dtype, device=device))
    out = lucid.where(c, *(branches[::-1] if swap else branches))
    want = float("inf") if dtype == lucid.float16 else _BIG
    assert out.dtype == dtype
    assert out.tolist() == [1.0, want]
    assert len(ranked) == 1


def test_two_numbers_take_the_dtype_the_device_holds(device: str) -> None:
    c = lucid.tensor([True, False], device=device)
    before = lucid.get_default_dtype()
    lucid.set_default_dtype(lucid.float64)
    try:
        out = lucid.where(c, 1.5, 2)
    finally:
        lucid.set_default_dtype(before)
    assert out.dtype == (lucid.float32 if device == "metal" else lucid.float64)
    assert out.device.type == device
    assert out.tolist() == [1.5, 2.0]
    assert lucid.where(c, 1, True).dtype == lucid.int64
    assert lucid.where(c, False, True).dtype == lucid.bool_


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), 3, True, 2**70 * 1.0])
def test_a_real_number_beside_a_complex_tensor_has_no_imaginary_part(
    device: str, value: float
) -> None:
    """Metal gave an infinity a NaN imaginary part."""
    z = lucid.zeros(2, dtype=lucid.complex64, device=device)
    want = complex(value, 0.0)
    assert (z + value).tolist() == [want] * 2
    assert lucid.where(z.real == 0, value, z).tolist() == [want] * 2
