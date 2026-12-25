"""The real and imaginary lanes of a one-element complex Metal tensor (LCD-1199).

A Metal tensor made from one scalar is that element broadcast at stride 0.
MLX counts an axis of length one as contiguous at any stride and keeps the
stride when it splits the element into its two ``float32`` lanes, so both
lanes read the first: ``full((1,), 1+2j).imag`` answered 1.  Every way to
reach a one-element complex tensor is held to the CPU here, through every
reader and writer of its lanes.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.optim as optim
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.skipif(not metal_available(), reason="metal unavailable")

_Z = 1 + 2j
_SHAPES: list[tuple[int, ...]] = [(), (1,), (1, 1), (1, 1, 1)]


def _full(shape: tuple[int, ...], device: str) -> lucid.Tensor:
    return lucid.full(shape, _Z, dtype=lucid.complex64, device=device)


def _one(shape: tuple[int, ...], device: str) -> lucid.Tensor:
    """``_Z`` laid out element by element, the value every case starts from."""
    return lucid.tensor([_Z], device=device).reshape(shape).clone()


_SOURCES: dict[str, Callable[[tuple[int, ...], str], lucid.Tensor]] = {
    "full": _full,
    "zeros": lambda s, d: lucid.zeros(*s, dtype=lucid.complex64, device=d),
    "ones": lambda s, d: lucid.ones(*s, dtype=lucid.complex64, device=d),
    "full_like": lambda s, d: lucid.full_like(_one(s, d), _Z),
    "expand": lambda s, d: _full((), d).expand(s),
    "broadcast_to": lambda s, d: lucid.broadcast_to(_full((), d), s),
    "where": lambda s, d: lucid.where(
        lucid.ones(*s, dtype=lucid.bool_, device=d), _full(s, d), _one(s, d)
    ),
    "masked_fill": lambda s, d: _one(s, d).masked_fill(
        lucid.ones(*s, dtype=lucid.bool_, device=d), _Z
    ),
    "keepdim_sum": lambda s, d: _full((*s, 1), d).sum(dim=-1, keepdim=True).reshape(s),
    "slice": lambda s, d: _full((3,), d)[1:2].reshape(s),
    "index": lambda s, d: _full((2, 1), d)[1].reshape(s),
    "repeat": lambda s, d: _full((), d).reshape((1,)).repeat(1).reshape(s),
}


def _values(t: lucid.Tensor) -> object:
    return t.tolist()


def _set_imag(t: lucid.Tensor) -> object:
    t.imag.fill_(5.0)
    return _values(t)


def _set_real(t: lucid.Tensor) -> object:
    t.real.copy_(lucid.full(t.shape, 7.0, device=t.device.type))
    return _values(t)


def _assign_imag(t: lucid.Tensor) -> object:
    t.imag = 9.0
    return _values(t)


def _set_pairs(t: lucid.Tensor) -> object:
    pairs = lucid.view_as_real(t)
    pairs.add_(1.0)
    return _values(t), _values(pairs)


def _step_pairs(t: lucid.Tensor) -> object:
    """An engine writer on the float view of a complex buffer."""
    pairs = lucid.view_as_real(t)
    pairs.requires_grad_(True)
    pairs.grad = lucid.ones_like(pairs.detach())
    optim.SGD([pairs], lr=1.0).step()
    return _values(t), _values(pairs.detach())


_LANES: dict[str, Callable[[lucid.Tensor], object]] = {
    "real": lambda t: _values(t.real),
    "imag": lambda t: _values(t.imag),
    "view_as_real": lambda t: _values(lucid.view_as_real(t)),
    "view_as_complex": lambda t: _values(lucid.view_as_complex(lucid.view_as_real(t))),
    "abs": lambda t: _values(lucid.abs(t)),
    "angle": lambda t: _values(lucid.angle(t)),
    "imag_fill": _set_imag,
    "real_copy": _set_real,
    "imag_assign": _assign_imag,
    "pairs_add": _set_pairs,
    "pairs_optimizer_step": _step_pairs,
}


@pytest.mark.parametrize("lane", list(_LANES))
@pytest.mark.parametrize("shape", _SHAPES, ids=str)
@pytest.mark.parametrize("source", list(_SOURCES))
def test_lanes_of_one_element_match_the_cpu(source: str, shape: tuple[int, ...], lane: str) -> None:
    make, use = _SOURCES[source], _LANES[lane]
    assert use(make(shape, "metal")) == use(make(shape, "cpu"))


@pytest.mark.parametrize("shape", _SHAPES, ids=str)
@pytest.mark.parametrize("part", ["real", "imag", "abs", "angle"])
def test_backward_through_a_lane_matches_the_cpu(part: str, shape: tuple[int, ...]) -> None:
    grads = []
    for device in ("cpu", "metal"):
        z = _full(shape, device).requires_grad_(True)
        getattr(lucid, part)(z).sum().backward()
        assert z.grad is not None
        grads.append((z.grad.real.tolist(), z.grad.imag.tolist()))
    assert grads[1] == pytest.approx(grads[0])


@pytest.mark.parametrize("shape", _SHAPES, ids=str)
def test_a_complex_scalar_written_through_a_float_buffer_keeps_both_lanes(
    shape: tuple[int, ...],
) -> None:
    """The other narrowing: a one-element complex value into a ``float32`` root."""
    results = []
    for device in ("cpu", "metal"):
        pairs = lucid.zeros(*shape, 2, device=device)
        lucid.view_as_complex(pairs)[...] = _full(shape, device)
        results.append(pairs.tolist())
    assert results[1] == results[0]
