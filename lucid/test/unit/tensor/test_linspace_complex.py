"""``linspace`` between complex ends (LCD-1177)."""

import math

import pytest

import lucid


def test_complex_end_makes_a_complex_sequence(device: str) -> None:
    for start, end in ((0, 1 + 0j), (0j, 1), (0, lucid.tensor(1 + 0j))):
        t = lucid.linspace(start, end, 3, device=device)
        assert t.dtype == lucid.complex64 and str(t.device) == str(lucid.device(device))
        assert t.tolist() == [0j, 0.5 + 0j, 1 + 0j]
    t = lucid.linspace(1 + 2j, 3 - 4j, 5, device=device)
    assert t.tolist() == [1 + 2j, 1.5 + 0.5j, 2 - 1j, 2.5 - 2.5j, 3 - 4j]


@pytest.mark.parametrize("steps", [0, 1])
def test_complex_ends_short_sequences(steps: int, device: str) -> None:
    t = lucid.linspace(1j, 2j, steps, device=device)
    assert t.dtype == lucid.complex64 and t.tolist() == [1j] * steps


def test_complex_ends_take_the_width_asked_for() -> None:
    t = lucid.linspace(0, 1 + 1j, 3, dtype=lucid.complex128)
    assert t.dtype == lucid.complex128 and t.tolist() == [0j, 0.5 + 0.5j, 1 + 1j]
    old = lucid.get_default_dtype()
    lucid.set_default_dtype(lucid.float64)
    try:
        assert lucid.linspace(0, 1j, 2).dtype == lucid.complex128
    finally:
        lucid.set_default_dtype(old)


def test_complex_linspace_is_a_leaf(device: str) -> None:
    t = lucid.linspace(0, 1j, 3, device=device, requires_grad=True)
    assert t.is_leaf and t.requires_grad


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float16, lucid.int64, lucid.bool_])
def test_complex_ends_need_a_complex_dtype(dtype: lucid.dtype) -> None:
    with pytest.raises(RuntimeError, match="complex"):
        lucid.linspace(0, 1 + 0j, 3, dtype=dtype)


def test_complex_end_past_the_dtype_is_refused() -> None:
    with pytest.raises(RuntimeError, match="without overflow"):
        lucid.linspace(0, 1e300j, 3)
    t = lucid.linspace(0, complex(math.inf, 1.0), 3)
    assert [v.imag for v in t.tolist()] == [0.0, 0.5, 1.0]
