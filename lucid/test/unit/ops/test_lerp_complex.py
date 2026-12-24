"""``lerp`` of complex tensors (LCD-1079).

The two forms are the real ones, chosen by the magnitude of the weight, and the gradient is
``grad * conj(1 - w)`` for ``start``, ``grad * conj(w)`` for ``end`` and
``grad * conj(end - start)`` for ``w``.
"""

import itertools
from types import ModuleType
from typing import Any

import pytest

import lucid
from lucid._C import engine as _C_engine
from lucid.test._fixtures.devices import devices_supporting

_CELLS = [
    pytest.param(dtype, device, id=f"{dtype}-{device}")
    for dtype in ("complex64", "complex128")
    for device in devices_supporting(getattr(lucid, dtype))
]
_START = [1 + 2j, 3 - 1j, -0.5 + 0.25j]
_END = [2 - 1j, -1 + 1j, 0.75 - 2j]
_UPSTREAM = [1 - 2j, 0.5 + 0.5j, -1 + 0.25j]
#: A number, or the elements of a tensor weight (one element broadcasts).  ``0.3 + 0.4j`` has
#: magnitude 0.5, the edge of the split, with both parts below it.
_WEIGHTS: list[tuple[str, Any]] = [
    ("number", 0.3),
    ("number", 0.7),
    ("number", 0.3 + 0.3j),
    ("number", 0.3 + 0.4j),
    ("number", 1j),
    ("number", 0j),
    ("number", True),
    ("tensor", [0.2 + 0.3j, 0.9 - 0.4j, -0.1j]),
    ("tensor", [0.3 + 0.4j]),
    ("0-d", 0.2 + 0.1j),
    ("0-d", 0.9j),
]


def _close(got: list[complex], want: list[complex]) -> None:
    assert got == pytest.approx(want, abs=2e-5)


def _run(lib: Any, dtype: str, spelling: str, kind: str, value: Any, **where: Any) -> Any:
    """The answer, and the gradient of every tensor operand."""

    def build(values: Any) -> Any:
        return lib.tensor(values, dtype=getattr(lib, dtype), requires_grad=True, **where)

    start, end = build(_START), build(_END)
    weight = value if kind == "number" else build(value)
    if spelling == "function":
        out = lib.lerp(start, end, weight)
    elif spelling == "method":
        out = start.lerp(end, weight)
    else:
        out = (start * 1).lerp_(end, weight)
    out.backward(lib.tensor(_UPSTREAM, dtype=out.dtype, **where))
    leaves = [start, end] + ([] if kind == "number" else [weight])
    return out, [leaf.grad for leaf in leaves]


@pytest.mark.parametrize(("dtype", "device"), _CELLS)
def test_a_complex_weight_picks_the_form_by_its_magnitude(dtype: str, device: str) -> None:
    where = {"dtype": getattr(lucid, dtype), "device": device}
    start = lucid.tensor([0j], **where)
    end = lucid.tensor([2 + 2j], **where)
    # |0.5j| is 0.5, so end + (w - 1) * (end - start) = (2+2j) + (-1+0.5j)(2+2j).
    out = lucid.lerp(start, end, 0.5j)
    assert out.dtype is getattr(lucid, dtype)
    assert out.device.type == device
    assert out.tolist() == [-1 + 1j]
    # A weight of one gives ``end`` exactly, which the other form would round away.
    tiny = lucid.tensor([2.0**-60 + 0j], **where)
    assert lucid.lerp(lucid.tensor([1 + 0j], **where), tiny, 1).tolist() == tiny.tolist()


@pytest.mark.parametrize(("dtype", "device"), _CELLS)
def test_the_gradient_conjugates_the_coefficient(dtype: str, device: str) -> None:
    where = {"dtype": getattr(lucid, dtype), "device": device, "requires_grad": True}
    start = lucid.tensor([1 + 0j], **where)
    end = lucid.tensor([3 + 0j], **where)
    weight = lucid.tensor([1j], **where)
    lucid.lerp(start, end, weight).backward(
        lucid.tensor([1 + 0j], dtype=start.dtype, device=device)
    )
    assert start.grad is not None and end.grad is not None and weight.grad is not None
    assert start.grad.tolist() == [1 + 1j]
    assert end.grad.tolist() == [-1j]
    assert weight.grad.tolist() == [2 + 0j]


@pytest.mark.parametrize(("dtype", "device"), _CELLS)
def test_an_empty_complex_lerp_is_empty(dtype: str, device: str) -> None:
    empty = lucid.zeros(0, dtype=getattr(lucid, dtype), device=device)
    assert lucid.lerp(empty, empty, 0.3j).shape == (0,)


@pytest.mark.parametrize("device", devices_supporting(lucid.complex64))
def test_complex_lerp_refusals(device: str) -> None:
    real = lucid.ones(2, device=device)
    cplx = lucid.ones(2, dtype=lucid.complex64, device=device)
    ints = lucid.ones(2, dtype=lucid.int64, device=device)
    for start, end in itertools.permutations((real, cplx, ints), 2):
        with pytest.raises(_C_engine.DtypeMismatch):
            lucid.lerp(start, end, 0.5)
    # A weight with a dimension shares the dtype of the ends.
    with pytest.raises(_C_engine.DtypeMismatch):
        lucid.lerp(cplx, cplx, real)
    with pytest.raises(RuntimeError, match="without overflow"):
        lucid.lerp(real, real, 1j)
    with pytest.raises(RuntimeError, match="without overflow"):
        lucid.lerp(cplx, cplx, 1e39)
    with pytest.raises(NotImplementedError):
        lucid.lerp(ints, ints, 0.5)


@pytest.mark.parity
@pytest.mark.parametrize("spelling", ["function", "method", "in-place"])
@pytest.mark.parametrize(("dtype", "device"), _CELLS)
def test_complex_lerp_is_the_references(
    dtype: str, device: str, spelling: str, ref: ModuleType
) -> None:
    for kind, value in _WEIGHTS:
        out, grads = _run(lucid, dtype, spelling, kind, value, device=device)
        want, want_grads = _run(ref, dtype, spelling, kind, value)
        _close(out.tolist(), want.tolist())
        for got, expected in zip(grads, want_grads, strict=True):
            assert got is not None
            if expected.ndim:
                _close(got.tolist(), expected.tolist())
            else:
                _close([got.item()], [expected.item()])


@pytest.mark.parity
@pytest.mark.parametrize(("dtype", "device"), _CELLS)
def test_complex_lerp_double_backward_is_the_references(
    dtype: str, device: str, ref: ModuleType
) -> None:
    def second(lib: Any, **where: Any) -> list[list[complex]]:
        leaves = [
            lib.tensor(v, dtype=getattr(lib, dtype), requires_grad=True, **where)
            for v in (_START, _END, [0.2 + 0.3j, 0.9 - 0.4j, -0.1j])
        ]
        out = lib.lerp(*leaves)
        upstream = lib.tensor(_UPSTREAM, dtype=out.dtype, **where)
        firsts = lib.autograd.grad(out, leaves, upstream, create_graph=True)
        loss = sum((g * g.conj()).real.sum() for g in firsts)
        return [g.tolist() for g in lib.autograd.grad(loss, leaves)]

    for got, want in zip(second(lucid, device=device), second(ref), strict=True):
        assert got == pytest.approx(want, rel=1e-5, abs=2e-5)
