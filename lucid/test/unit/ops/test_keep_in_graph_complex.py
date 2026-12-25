"""``F.pad`` reflect / replicate of a complex tensor that requires a gradient.

The zero that ties those composites to their input was built from ``clip`` and
``relu``, which have no complex form, so the call raised (LCD-1188).
"""

import math

import pytest

import lucid
import lucid.nn.functional as F
from lucid.nn.functional._inplace import _keep_in_graph

_NONFINITE = [
    complex(math.nan, math.inf),
    complex(-math.inf, 1.0),
    complex(2.0, math.nan),
    1.0 + 1.0j,
]
# Gradient of ``sum(real) + sum(imag)`` over the padded row: (1 + 1j) per use
# of each element.
_USES = {"reflect": [1, 3, 2, 1], "replicate": [2, 1, 1, 3]}


def _complex_dtypes(device: str) -> list[lucid.dtype]:
    return [lucid.complex64] + ([lucid.complex128] if device == "cpu" else [])


@pytest.mark.parametrize("mode", sorted(_USES))
def test_complex_pad_trains_with_nonfinite_inputs(mode: str, device: str) -> None:
    for dtype in _complex_dtypes(device):
        x = lucid.tensor([_NONFINITE], dtype=dtype, device=device, requires_grad=True)
        y = F.pad(x.reshape(1, 1, 4), (1, 2), mode=mode)
        assert y.dtype == dtype
        (g,) = lucid.autograd.grad(y.real.sum() + y.imag.sum(), [x], create_graph=True)
        assert g.tolist() == [[n * (1 + 1j) for n in _USES[mode]]]
        # The tie keeps the gradient in the graph, with derivative zero.
        assert g.requires_grad
        (gg,) = lucid.autograd.grad(g.real.sum(), [x])
        assert gg.tolist() == [[0j] * 4]


@pytest.mark.parametrize("out_complex", [False, True])
@pytest.mark.parametrize("rows", [1, 2])
def test_complex_input_adds_an_exact_zero(out_complex: bool, rows: int, device: str) -> None:
    for dtype in _complex_dtypes(device):
        x = lucid.tensor([_NONFINITE], dtype=dtype, device=device, requires_grad=True)
        out = lucid.ones((rows, 4), device=device)
        if out_complex:
            out = out.to(dtype)
        y = _keep_in_graph(out, x)
        assert y.dtype == out.dtype
        assert y.tolist() == out.tolist()
        (y.real.sum() if out_complex else y.sum()).backward()
        assert x.grad is not None
        assert x.grad.tolist() == [[0j] * 4]


def test_real_input_beside_a_complex_output(device: str) -> None:
    x = lucid.tensor([1.0, math.nan], device=device, requires_grad=True)
    y = _keep_in_graph(lucid.ones((2,), dtype=lucid.complex64, device=device), x)
    assert y.tolist() == [1 + 0j, 1 + 0j]
    y.real.sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [0.0, 0.0]
