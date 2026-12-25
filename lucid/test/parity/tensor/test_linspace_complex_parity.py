"""``linspace`` between complex ends, point for point against the reference."""

from typing import Any

import pytest

import lucid

_ENDS = [
    (0, 1 + 0j),
    (0.1 - 0.7j, 2.3 + 1.9j),
    (-1e3 + 1e-3j, 7.77 - 123.456j),
    (1 / 3, 2 / 7 * 1j),
]


@pytest.mark.parity
@pytest.mark.parametrize("width", ["complex64", "complex128"])
@pytest.mark.parametrize("steps", [1, 2, 7, 101])
def test_complex_linspace(ref: Any, width: str, steps: int) -> None:
    for start, end in _ENDS:
        got = lucid.linspace(start, end, steps, dtype=getattr(lucid, width))
        want = ref.linspace(start, end, steps, dtype=getattr(ref, width))
        assert got.tolist() == want.tolist(), (start, end)
