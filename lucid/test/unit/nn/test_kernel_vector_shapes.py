"""Direct engine calls with a per-channel or per-class operand of the wrong shape.

The kernels read as many elements as the other operands say, whatever the shape of the
vector they are handed: a short one was read past its end (``bilinear_layer`` answered
with stray memory, LCD-1249) and a long one lost its tail without a word.  The public
functions check above the engine; these calls go to the engine itself.
"""

from collections.abc import Callable

import pytest

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _wrap

_Call = Callable[[lucid.Tensor, str], _C_engine.TensorImpl]


def _ones(device: str, *shape: int) -> _C_engine.TensorImpl:
    return lucid.ones(list(shape), device=device)._impl


def _indices(device: str, *values: int) -> _C_engine.TensorImpl:
    return lucid.tensor(list(values), dtype=lucid.int64, device=device)._impl


# name -> call taking the vector under test (3 channels or classes wherever the
# op has them) and the device.
_VECTOR_OPS: dict[str, _Call] = {
    "bilinear_layer": lambda v, d: _C_engine.nn.bilinear_layer(
        _ones(d, 2, 2), _ones(d, 2, 4), _ones(d, 3, 2, 4), v._impl
    ),
    "cross_entropy_loss": lambda v, d: _C_engine.nn.cross_entropy_loss(
        _ones(d, 2, 3), _indices(d, 0, 2), v._impl, 0
    ),
    "nll_loss": lambda v, d: _C_engine.nn.nll_loss(_ones(d, 2, 3), _indices(d, 0, 2), v._impl, 0),
}

# Short, long, two wrong ranks of the right element count, and no axis at all.
_WRONG = [(1,), (2,), (4,), (3, 1), (1, 3), ()]


@pytest.mark.parametrize("shape", _WRONG)
@pytest.mark.parametrize("name", list(_VECTOR_OPS))
def test_wrong_vector_shape_is_refused(name: str, shape: tuple[int, ...], device: str) -> None:
    vector = lucid.ones(list(shape), device=device)
    with pytest.raises(_C_engine.ShapeMismatch):
        _VECTOR_OPS[name](vector, device)


@pytest.mark.parametrize("name", list(_VECTOR_OPS))
def test_right_vector_shape_is_answered(name: str, device: str) -> None:
    out = _wrap(_VECTOR_OPS[name](lucid.ones([3], device=device), device))
    assert out.shape[0] == 2


@pytest.mark.parametrize("op", ["cross_entropy_loss", "nll_loss"])
@pytest.mark.parametrize("target", [(0,), (0, 1, 2), ()])
def test_wrong_class_target_count_is_refused(op: str, target: tuple[int, ...], device: str) -> None:
    indices = lucid.zeros(list(target), dtype=lucid.int64, device=device)._impl
    with pytest.raises(_C_engine.ShapeMismatch):
        getattr(_C_engine.nn, op)(_ones(device, 2, 3), indices, None, 0)


# ── BCE weights ──────────────────────────────────────────────────────────────


def _bce(name: str, x: lucid.Tensor, weight: lucid.Tensor) -> lucid.Tensor:
    half = lucid.full_like(x, 0.5)
    if name == "bce_loss":
        return _wrap(_C_engine.nn.bce_loss(half._impl, half._impl, weight._impl, 0))
    ones = lucid.ones_like(x)._impl
    w, pw = (weight._impl, ones) if name == "weight" else (ones, weight._impl)
    return _wrap(_C_engine.nn.bce_with_logits(x._impl, half._impl, w, pw, 0))


_BCE = ["bce_loss", "weight", "pos_weight"]


@pytest.mark.parametrize("shape", [(2,), (4,), (3, 1), (1, 2, 3)])
@pytest.mark.parametrize("name", _BCE)
def test_bce_weight_that_does_not_broadcast_is_refused(
    name: str, shape: tuple[int, ...], device: str
) -> None:
    x = lucid.ones([2, 3], device=device)
    with pytest.raises(_C_engine.ShapeMismatch):
        _bce(name, x, lucid.ones(list(shape), device=device))


@pytest.mark.parametrize("shape", [(3,), (2, 1), (1,), ()])
@pytest.mark.parametrize("name", _BCE)
def test_bce_weight_that_broadcasts_is_the_expanded_one(
    name: str, shape: tuple[int, ...], device: str
) -> None:
    x = lucid.arange(6, dtype=lucid.float32, device=device).reshape(2, 3) * 0.1
    weight = lucid.full(list(shape), 2.0, device=device, requires_grad=True)
    out = _bce(name, x, weight)
    full = lucid.full([2, 3], 2.0, device=device, requires_grad=True)
    want = _bce(name, x, full)
    assert out.tolist() == want.tolist()
    out.sum().backward()
    want.sum().backward()
    assert weight.grad is not None and full.grad is not None
    assert tuple(weight.grad.shape) == shape
    assert float(weight.grad.sum()) == pytest.approx(float(full.grad.sum()), rel=1e-6)
