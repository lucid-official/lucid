"""Which of these ops take float16 / bfloat16 (LCD-1104).

The reference is the authority for every row but ``cdist``, whose half answer is
a superset Lucid keeps.
"""

import pytest

import lucid
from lucid._C import engine as _C_engine
from lucid.amp import autocast
from lucid._dispatch import _unwrap, _wrap
from lucid._dtype import to_engine_dtype
from lucid.test._fixtures.devices import device_supports


def test_complex_refuses_bfloat16(device: str) -> None:
    x = lucid.tensor([1.0], dtype=lucid.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="bfloat16") as caught:
        lucid.complex(x, x)
    assert isinstance(caught.value, TypeError)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_polar_under_cpu_autocast_answers_in_float32(dtype: str) -> None:
    x = lucid.tensor([1.0], dtype=getattr(lucid, dtype))
    with autocast(device_type="cpu", dtype=lucid.bfloat16):
        assert lucid.polar(x, x).dtype == lucid.complex64


@pytest.mark.parametrize("name", ["complex", "polar"])
def test_bfloat16_is_refused_where_autocast_keeps_it(name: str) -> None:
    x = lucid.tensor([1.0], dtype=lucid.bfloat16)
    if name == "complex":
        with autocast(device_type="cpu", dtype=lucid.bfloat16):
            with pytest.raises(RuntimeError, match="bfloat16"):
                lucid.complex(x, x)
    else:
        with pytest.raises(RuntimeError, match="bfloat16"):
            lucid.polar(x, x)


# ``(x, y, result)`` as bit patterns: a step off zero, a step each way, equal
# values, signed zeros, the step past the largest finite value, and NaNs.
_NEXTAFTER_BITS = {
    "float16": [
        (0x0000, 0x3C00, 0x0001),
        (0x8000, 0x3C00, 0x0001),
        (0x0000, 0xBC00, 0x8001),
        (0x0000, 0x8000, 0x8000),
        (0x8000, 0x0000, 0x0000),
        (0x3C00, 0x4000, 0x3C01),
        (0x3C00, 0x0000, 0x3BFF),
        (0xBC00, 0x0000, 0xBBFF),
        (0x0001, 0x0000, 0x0000),
        (0x3C00, 0x3C00, 0x3C00),
        (0x7BFF, 0x7C00, 0x7C00),
        (0x7C00, 0x0000, 0x7BFF),
        (0x7E05, 0x7E01, 0x7E05),
        (0x7E00, 0x7D01, 0x7F01),
        (0x3C00, 0xFC01, 0xFE01),
    ],
    "bfloat16": [
        (0x0000, 0x3F80, 0x0001),
        (0x8000, 0x0000, 0x0000),
        (0x3F80, 0x4000, 0x3F81),
        (0x3F80, 0x0000, 0x3F7F),
        (0x7F7F, 0x7F80, 0x7F80),
        (0x7F81, 0x0000, 0x7FC0),
        (0x0000, 0xFFC3, 0x7FC0),
    ],
}


def _as_bits(t: lucid.Tensor, dtype: lucid.dtype) -> lucid.Tensor:
    """The elements' bits read as ``dtype``, a type of the same width."""
    return _wrap(_C_engine._bitcast(_unwrap(t), to_engine_dtype(dtype)))


def _from_bits(bits: list[int], dtype: str, device: str) -> lucid.Tensor:
    signed = [b - 0x10000 if b >= 0x8000 else b for b in bits]
    words = lucid.tensor(signed, dtype=lucid.int16, device=device)
    return _as_bits(words, getattr(lucid, dtype))


@pytest.mark.parametrize("dtype", _NEXTAFTER_BITS)
def test_nextafter_steps_the_bits_of_a_half(device: str, dtype: str) -> None:
    if not device_supports(device, getattr(lucid, dtype)):
        pytest.skip(f"{device} cannot hold {dtype}")
    xs, ys, wants = (list(col) for col in zip(*_NEXTAFTER_BITS[dtype]))
    out = lucid.nextafter(_from_bits(xs, dtype, device), _from_bits(ys, dtype, device))
    assert out.dtype == getattr(lucid, dtype)
    got = [v & 0xFFFF for v in _as_bits(out, lucid.int16).to("cpu").tolist()]
    assert got == wants


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_cdist_answers_a_half_dtype(device: str, dtype: str) -> None:
    """A documented superset: the reference has no half ``cdist``, while
    ``nn.VectorQuantizer`` (``F.nearest_codebook``) and ``F.pdist`` are built on it."""
    if not device_supports(device, getattr(lucid, dtype)):
        pytest.skip(f"{device} cannot hold {dtype}")
    x = lucid.tensor([[0.0, 0.0], [3.0, 4.0]], dtype=getattr(lucid, dtype), device=device)
    out = lucid.cdist(x, x)
    assert out.to("cpu").tolist() == [[0.0, 5.0], [5.0, 0.0]]
