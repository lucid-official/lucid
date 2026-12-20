"""``scatter_reduce`` gradients of a complex input follow the conjugate convention (LCD-1138).

``scatter_prod``'s backward is the real-dtype chain rule, "g times the product of the others", and a
node with its own ``apply`` has to conjugate around it itself (``autograd/ComplexGrad.h``).  This
one did not, so ``scatter_reduce(a, 0, idx, s, "prod")`` with distinct indices returned ``g * s``
for ``a`` where the same product written as ``a * s`` gives ``g * conj(s)``.  The reference refuses
the autograd of a complex ``scatter_reduce``, so the oracle is Lucid's own element-wise ``*``,
``+`` and ``/``, whose gradients ``test_complex_gradient_convention.py`` holds to the reference.

Each case builds the expected result position by position from those ops, in the order the kernel
combines them (``base`` first, then the updates in index order), and compares both gradients.
"""

from collections.abc import Callable

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import metal_available

_METAL = pytest.mark.skipif(not metal_available(), reason="needs Metal")

#: Position 0 is hit three times, 1 and 3 once, and 2 not at all.
_BASE = [1 + 2j, 0.5 - 1j, -1.5 + 0.25j, 2 + 0j]
_SRC = [3 - 1j, 2 + 2j, -0.5 + 1j, 1 + 1j, 0.75 - 2j]
_INDEX = [0, 1, 0, 3, 0]
#: Not all equal, so a missing conjugate (which swaps the sign of the imaginary lane) shows.
_WEIGHT_RE = [1.0, -2.0, 0.5, 3.0]
_WEIGHT_IM = [2.0, 1.0, -1.5, 0.25]

#: A zero among the factors, which the product's gradient takes out of the division: ``_SRC[2]``
#: is the only zero at position 0, and the base at position 3 is zero.
_BASE_ZERO_AT = 3
_SRC_ZERO_AT = 2

_REDUCES = ["prod", "sum", "mean"]
_DEVICES = ["cpu", pytest.param("metal", marks=_METAL)]


def _expected(
    base: lucid.Tensor, src: lucid.Tensor, reduce: str, include_self: bool
) -> lucid.Tensor:
    """The scatter, one position at a time, from ``*`` / ``+`` / ``/`` on the leaves."""
    out = []
    for pos in range(len(_BASE)):
        hits = [k for k, i in enumerate(_INDEX) if i == pos]
        if not hits:
            out.append(base[pos])
            continue
        terms = ([base[pos]] if include_self else []) + [src[k] for k in hits]
        acc = terms[0]
        for term in terms[1:]:
            acc = acc * term if reduce == "prod" else acc + term
        out.append(acc / len(terms) if reduce == "mean" else acc)
    return lucid.stack(out)


def _scatter(
    base: lucid.Tensor, src: lucid.Tensor, reduce: str, include_self: bool
) -> lucid.Tensor:
    index = lucid.tensor(_INDEX, dtype=lucid.int64, device=base.device)
    return lucid.scatter_reduce(base, 0, index, src, reduce, include_self=include_self)


def _grads(
    build: Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor], device: str, zeros: bool
) -> list[np.ndarray]:
    base_values, src_values = list(_BASE), list(_SRC)
    if zeros:
        base_values[_BASE_ZERO_AT] = 0j
        src_values[_SRC_ZERO_AT] = 0j
    base = lucid.tensor(base_values, dtype=lucid.complex64, device=device).requires_grad_(True)
    src = lucid.tensor(src_values, dtype=lucid.complex64, device=device).requires_grad_(True)
    out = build(base, src)
    wr = lucid.tensor(_WEIGHT_RE, dtype=lucid.float32, device=device)
    wi = lucid.tensor(_WEIGHT_IM, dtype=lucid.float32, device=device)
    loss = (lucid.real(out) * wr).sum() + (lucid.imag(out) * wi).sum()
    return [np.asarray(g.numpy()) for g in lucid.autograd.grad(loss, [base, src])]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("zeros", [False, True], ids=["finite", "a-zero-factor"])
@pytest.mark.parametrize("include_self", [True, False])
@pytest.mark.parametrize("reduce", _REDUCES)
def test_complex_scatter_reduce_gradient_matches_the_element_wise_ops(
    device: str, reduce: str, include_self: bool, zeros: bool
) -> None:
    got = _grads(lambda b, s: _scatter(b, s, reduce, include_self), device, zeros)
    want = _grads(lambda b, s: _expected(b, s, reduce, include_self), device, zeros)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_scatter_prod_with_distinct_indices_has_the_gradient_of_mul(device: str) -> None:
    """The case of the report: ``a = [1+2j, 0.5-1j]``, ``s = [3-1j, 2+2j]``, one update each."""
    index = lucid.tensor([0, 1], dtype=lucid.int64, device=device)

    def grads(build: Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]) -> list[np.ndarray]:
        a = lucid.tensor([1 + 2j, 0.5 - 1j], dtype=lucid.complex64, device=device)
        s = lucid.tensor([3 - 1j, 2 + 2j], dtype=lucid.complex64, device=device)
        a.requires_grad_(True)
        s.requires_grad_(True)
        out = build(a, s)
        loss = lucid.real(out).sum() + 2 * lucid.imag(out).sum()
        return [np.asarray(g.numpy()) for g in lucid.autograd.grad(loss, [a, s])]

    got = grads(lambda a, s: lucid.scatter_reduce(a, 0, index, s, "prod"))
    want = grads(lambda a, s: a * s)
    np.testing.assert_allclose(want[0], [1 + 7j, 6 + 2j], rtol=1e-6)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_a_real_scatter_prod_gradient_is_unchanged(device: str) -> None:
    """The conjugation is for a complex dtype only: a real input takes the same path as before."""
    base = lucid.tensor([1.5, -2.0, 0.5, 2.0], device=device).requires_grad_(True)
    src = lucid.tensor([3.0, 2.0, -0.5, 1.0, 0.75], device=device).requires_grad_(True)
    index = lucid.tensor(_INDEX, dtype=lucid.int64, device=device)
    out = lucid.scatter_reduce(base, 0, index, src, "prod")
    gb, gs = lucid.autograd.grad(
        (out * lucid.tensor([1.0, 2.0, 3.0, 4.0], device=device)).sum(), [base, src]
    )
    # Position 0 holds 1.5 * 3.0 * -0.5 * 0.75, weighted 1; the others as the products of the rest.
    assert gb.tolist() == pytest.approx([3.0 * -0.5 * 0.75, 2.0 * 2.0, 3.0, 4.0 * 1.0])
    assert gs.tolist() == pytest.approx(
        [1.5 * -0.5 * 0.75, 2.0 * -2.0, 1.5 * 3.0 * 0.75, 4.0 * 2.0, 1.5 * 3.0 * -0.5]
    )
