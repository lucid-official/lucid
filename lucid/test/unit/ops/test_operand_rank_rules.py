"""Operands are ranked by their own dtypes, and what has no result is refused (LCD-1084).

``cosine_similarity``, ``poisson_nll_loss``, ``gammainc``, ``addcmul`` / ``addcdiv`` and
the trapezoid pair each cast an operand before ranking it.  The full dtype x rank sweep
against the reference is ``parity/ops/test_operand_rank_parity.py``; these rows run
without it, on every device.
"""

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._fixtures.dtypes import _FLOAT_DTYPES


@pytest.mark.parametrize("other", _FLOAT_DTYPES, ids=str)
def test_cosine_similarity_promotes_an_integer_beside_a_float(
    device: str, other: lucid.dtype
) -> None:
    if device == "metal" and other == lucid.float64:
        pytest.skip("Metal holds no float64")
    a = lucid.tensor([1, 2], dtype=lucid.int64, device=device)
    b = lucid.tensor([1.0, 3.0], dtype=other, device=device)
    out = F.cosine_similarity(a, b, dim=0)
    assert out.dtype == other
    assert out.item() == pytest.approx(0.9899, abs=1e-3)


@pytest.mark.parametrize(
    "first, second",
    [(lucid.int32, lucid.int64), (lucid.bool_, lucid.bool_), (lucid.complex64, lucid.float32)],
    ids=["integer-pair", "bool-pair", "complex"],
)
def test_cosine_similarity_refuses_a_pair_with_no_floating_dtype(
    device: str, first: lucid.dtype, second: lucid.dtype
) -> None:
    a = lucid.ones(2, dtype=first, device=device)
    b = lucid.ones(2, dtype=second, device=device)
    with pytest.raises(RuntimeError, match="cosine_similarity"):
        F.cosine_similarity(a, b, dim=0)


def test_poisson_nll_ranks_the_integer_input_it_multiplies() -> None:
    x = lucid.tensor([1, 2], dtype=lucid.int32)
    target = lucid.tensor(2.0, dtype=lucid.float64)
    assert F.poisson_nll_loss(x, target).dtype == lucid.float64
    # ``target * log(x)`` does not multiply the raw input, so the 0-d target stays weak.
    assert F.poisson_nll_loss(x, target, log_input=False).dtype == lucid.float32
    half = lucid.tensor(2.0, dtype=lucid.float16)
    assert F.poisson_nll_loss(x, half).dtype == lucid.float32


@pytest.mark.parametrize("name", ["gammainc", "gammaincc"])
def test_an_integer_beside_a_half_is_half(device: str, name: str) -> None:
    a = lucid.tensor([1, 2], dtype=lucid.int32, device=device)
    x = lucid.tensor([1.0], dtype=lucid.float16, device=device)
    out = getattr(lucid.special, name)(a, x)
    assert out.dtype == lucid.float16
    wide = getattr(lucid.special, name)(a.to(lucid.float32), x.to(lucid.float32))
    assert out.tolist() == wide.to(lucid.float16).tolist()


def test_an_integral_gamma_pair_is_still_refused() -> None:
    with pytest.raises(RuntimeError):
        lucid.special.gammainc(lucid.tensor([1]), lucid.tensor([2]))


def test_addcmul_answers_in_the_dtype_its_three_operands_rank_to(device: str) -> None:
    base = lucid.tensor([1, 2], dtype=lucid.int32, device=device)
    flags = lucid.tensor([True, False], device=device)
    out = lucid.addcmul(base, flags, flags)
    assert out.dtype == lucid.int32
    assert out.tolist() == [2, 2]


@pytest.mark.parametrize("name", ["addcmul", "addcdiv"])
def test_a_0d_half_ranks_with_the_other_0d_operand(device: str, name: str) -> None:
    head = lucid.tensor(1.0, dtype=lucid.float16, device=device)
    flags = lucid.tensor([True, True], device=device)
    tail = lucid.tensor(2.0, dtype=lucid.bfloat16, device=device)
    assert getattr(lucid, name)(head, flags, tail).dtype == lucid.float32


@pytest.mark.parametrize("name", ["trapezoid", "cumulative_trapezoid"])
@pytest.mark.parametrize("half", [lucid.float16, lucid.bfloat16], ids=str)
def test_an_integer_y_beside_a_half_x_is_half(device: str, name: str, half: lucid.dtype) -> None:
    y = lucid.tensor([1, 2], device=device)
    x = lucid.tensor([1.0, 2.0], dtype=half, device=device)
    out = getattr(lucid, name)(y, x)
    assert out.dtype == half
    assert out.reshape([-1]).tolist() == [1.5]


@pytest.mark.parametrize("name", ["trapezoid", "cumulative_trapezoid"])
def test_an_integral_trapezoid_pair_takes_the_default_float(name: str) -> None:
    out = getattr(lucid, name)(lucid.tensor([1, 2]), lucid.tensor([0, 1]))
    assert out.dtype == lucid.float32


@pytest.mark.parametrize("target", [0.5, [0.5, 0.5], [0, 1]], ids=str)
def test_cross_entropy_refuses_a_0d_input_with_an_index_error(
    device: str, target: float | list[float]
) -> None:
    with pytest.raises(IndexError, match="no dimensions"):
        F.cross_entropy(lucid.tensor(0.5, device=device), lucid.tensor(target, device=device))


def test_multilabel_soft_margin_refuses_a_0d_input_on_every_device(device: str) -> None:
    scalar = lucid.tensor(0.5, device=device)
    with pytest.raises(IndexError, match="no dimensions"):
        F.multilabel_soft_margin_loss(scalar, scalar)


@pytest.mark.parametrize("name", ["rtol", "atol"])
@pytest.mark.parametrize("value", [-1.0, float("nan")], ids=str)
@pytest.mark.parametrize("op", ["isclose", "allclose"])
def test_a_negative_or_nan_tolerance_is_refused(
    device: str, op: str, value: float, name: str
) -> None:
    x = lucid.tensor([1.0], device=device)
    with pytest.raises(RuntimeError, match=f"{name} must be greater than or equal to zero"):
        getattr(lucid, op)(x, x, **{name: value})


@pytest.mark.parametrize("value", [0.0, -0.0, float("inf")], ids=str)
def test_a_zero_or_infinite_tolerance_is_taken(value: float) -> None:
    x = lucid.tensor([1.0])
    assert lucid.allclose(x, x, rtol=value, atol=value, equal_nan=True)
    assert lucid.isclose(x, x, rtol=value, atol=value).tolist() == [True]


@pytest.mark.parametrize("scalar", [2**64, -(2**63) - 1])
def test_a_number_argument_past_64_bits_is_refused(scalar: int) -> None:
    x = lucid.ones(2)
    with pytest.raises(OverflowError, match="int too big to convert"):
        x.fill_(scalar)


@pytest.mark.parametrize("scalar", [2**64 - 1, -(2**63)])
def test_the_edges_of_the_scalar_range_are_taken(scalar: int) -> None:
    assert (lucid.ones(1) * scalar).item() == pytest.approx(float(scalar))


@pytest.mark.parametrize(
    "call",
    [
        lambda x, v: lucid.moveaxis(x, v, 0),
        lambda x, v: lucid.split(x, v),
        lambda x, v: lucid.tensor_split(x, v),
        lambda x, v: lucid.repeat_interleave(x, v),
        lambda x, v: lucid.tensordot(x, x, v),
        lambda x, v: x.var(v),
        lambda x, v: lucid.histc(x, v),
    ],
    ids=["moveaxis", "split", "tensor_split", "repeat_interleave", "tensordot", "var", "histc"],
)
def test_an_integer_argument_past_64_bits_is_not_a_scalar_overflow(call: object) -> None:
    """A dim or a count keeps its own refusal; ``OverflowError`` is for scalar operands."""
    assert callable(call)
    with pytest.raises(Exception) as caught:  # noqa: PT011 -- only the class matters here
        call(lucid.ones(2, 3), 2**70)
    assert "scalar must lie" not in str(caught.value)


def test_a_flag_after_the_dim_is_still_unbiased() -> None:
    x = lucid.tensor([[1.0, 3.0]])
    assert x.var(1, False).tolist() == [1.0]


@pytest.mark.parametrize(
    "scalar", [np.bool_(True), np.int64(2), np.float32(2.0), np.complex64(2.0)], ids=repr
)
def test_another_library_s_scalar_is_still_a_number(scalar: object) -> None:
    assert (lucid.ones(1) * scalar).item() == pytest.approx(complex(scalar))
