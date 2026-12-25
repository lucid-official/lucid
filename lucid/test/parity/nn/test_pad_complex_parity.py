"""``F.pad`` of a complex tensor: values and gradients against the reference."""

from typing import Any

import pytest

import lucid
import lucid.nn.functional as F

_DATA = [[[1 + 2j, -1 + 0.25j, 0.5 - 0.125j, -3 - 1j]]]


@pytest.mark.parity
@pytest.mark.parametrize("mode", ["reflect", "replicate", "circular"])
def test_complex_pad_gradient(ref: Any, mode: str) -> None:
    x = lucid.tensor(_DATA, dtype=lucid.complex64, requires_grad=True)
    r = ref.tensor(_DATA, dtype=ref.complex64, requires_grad=True)
    y = F.pad(x, (1, 2), mode=mode)
    ry = ref.nn.functional.pad(r, (1, 2), mode=mode)
    assert y.tolist() == ry.tolist()
    # A loss that reads both parts, with a different weight on each position.
    weight = [float(i + 1) for i in range(7)]
    (y * y * lucid.tensor(weight).to(lucid.complex64)).real.sum().backward()
    (ry * ry * ref.tensor(weight)).real.sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == r.grad.tolist()
