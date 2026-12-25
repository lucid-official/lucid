"""``nextafter`` on float16 and bfloat16, bit for bit against the reference."""

from types import ModuleType

import pytest

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._dtype import to_engine_dtype
from lucid.test._fixtures.devices import device_supports

pytestmark = pytest.mark.parity

# Zeros, the subnormals and their border, one, the largest finite values,
# infinities and NaNs of both formats, each with both signs.
_EDGES = [
    magnitude | sign
    for magnitude in (
        0x0000,
        0x0001,
        0x007F,
        0x0080,
        0x03FF,
        0x0400,
        0x3C00,
        0x3F80,
        0x7BFF,
        0x7C00,
        0x7C01,
        0x7D01,
        0x7E00,
        0x7F7F,
        0x7F80,
        0x7F81,
        0x7FC0,
    )
    for sign in (0x0000, 0x8000)
]


def _as_bits(t: lucid.Tensor, dtype: lucid.dtype) -> lucid.Tensor:
    """The elements' bits read as ``dtype``, a type of the same width."""
    return _wrap(_C_engine._bitcast(_unwrap(t), to_engine_dtype(dtype)))


def _signed(bits: list[int]) -> list[int]:
    return [b - 0x10000 if b >= 0x8000 else b for b in bits]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_every_first_operand_steps_as_the_reference_does(
    ref: ModuleType, device: str, dtype: str
) -> None:
    if not device_supports(device, getattr(lucid, dtype)):
        pytest.skip(f"{device} cannot hold {dtype}")
    xs = list(range(0x10000))
    x = _as_bits(lucid.tensor(_signed(xs), dtype=lucid.int16, device=device), getattr(lucid, dtype))
    rx = ref.tensor(_signed(xs), dtype=ref.int16).view(getattr(ref, dtype))
    for edge in _EDGES:
        ys = [edge] * len(xs)
        y = _as_bits(
            lucid.tensor(_signed(ys), dtype=lucid.int16, device=device), getattr(lucid, dtype)
        )
        ry = ref.tensor(_signed(ys), dtype=ref.int16).view(getattr(ref, dtype))
        got = _as_bits(lucid.nextafter(x, y), lucid.int16).to("cpu").tolist()
        assert got == ref.nextafter(rx, ry).view(ref.int16).tolist(), hex(edge)
