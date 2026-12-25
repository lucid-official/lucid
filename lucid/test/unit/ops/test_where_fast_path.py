"""LCD-1228: ``where`` over tensors of one dtype goes straight to the engine.

The general path ranks and casts its operands, several times the cost of the
select on a small tensor.  Tensors of one dtype under a bool condition need
none of it; everything else must still take it.
"""

import pytest

import lucid
from lucid import _promotion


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
