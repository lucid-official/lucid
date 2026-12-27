"""A compiled call answers with this call's tensors, read by an op or not.

``return out, labels`` hands back a tensor no traced op ever read.  It has no
trace id, so the compiled call kept the tensor of the call that was traced and
answered with it from then on: every later batch came back with the first
batch's labels, without a word.  A tensor that a closure or a global held and
the function returned unread was as stale once it was replaced.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid._tensor.tensor import Tensor

# Compiled forwards under grad mode run eagerly (LCD-582); these test them.
pytestmark = pytest.mark.usefixtures("inference")


def _full(value: float, device: str) -> Tensor:
    return lucid.ones(2, device=device) * value


class _Forward(nn.Module):
    """A module whose forward is ``fn``: one may answer with any structure."""

    def __init__(self, fn: Callable[..., object]) -> None:
        super().__init__()
        self._fn = fn

    def forward(self, x: Tensor, y: Tensor) -> object:
        return self._fn(x, y)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, y: (x * 2, y),
        lambda x, y: [x * 2, (y, None)],
        lambda x, y: {"out": x * 2, "labels": y},
        lambda x, y: (y, x * 2, y),
    ],
    ids=["tuple", "nested", "dict", "twice"],
)
def test_an_argument_is_this_calls(fn: Callable[..., object], device: str) -> None:
    compiled = lucid.compile(_Forward(fn))
    for value in (1.0, 5.0, 9.0):
        x, y = _full(value, device), _full(value + 100, device)
        got = compiled(x, y)
        leaves = _tensors(got)
        want = _tensors(fn(x, y))
        assert [t.tolist() for t in leaves] == [t.tolist() for t in want]
        # As eager does, it answers with the caller's own tensor, not a copy.
        assert any(t is y for t in leaves)


def test_a_compiled_functions_argument(device: str) -> None:
    compiled = lucid.compile(lambda x, y: (x * 2, y))
    for value in (1.0, 5.0):
        y = _full(value + 100, device)
        out, got = compiled(_full(value, device), y)
        assert out.tolist() == [2 * value] * 2
        assert got is y


def test_a_keyword_and_a_nested_argument(device: str) -> None:
    compiled = lucid.compile(lambda x, *, batch: (x * 2, batch["mask"], batch["ids"][1]))
    for value in (1.0, 5.0):
        mask, ids = _full(value, device), [_full(7.0, device), _full(value + 1, device)]
        out, got_mask, got_id = compiled(_full(value, device), batch={"mask": mask, "ids": ids})
        assert out.tolist() == [2 * value] * 2
        assert got_mask is mask
        assert got_id is ids[1]


def test_one_tensor_passed_twice_then_two(device: str) -> None:
    compiled = lucid.compile(lambda x, y, z: (x * 2, y, z))
    x, one, two = (_full(v, device) for v in (1.0, 2.0, 3.0))
    _, y, z = compiled(x, one, one)
    assert (y is one, z is one) == (True, True)
    _, y, z = compiled(x, one, two)
    assert (y is one, z is two) == (True, True)


def test_a_closures_tensor_that_is_replaced(device: str) -> None:
    held = _full(3.0, device)

    def fn(x: Tensor) -> tuple[Tensor, Tensor]:
        return x * 2, held

    compiled = lucid.compile(fn)
    x = _full(1.0, device)
    assert compiled(x)[1].tolist() == [3.0, 3.0]
    held = _full(7.0, device)
    assert compiled(x)[1].tolist() == [7.0, 7.0]
    assert compiled(x)[1].tolist() == [7.0, 7.0]


_GLOBAL: Tensor


def _returns_the_global(x: Tensor) -> tuple[Tensor, Tensor]:
    return x * 2, _GLOBAL


def test_a_globals_tensor_that_is_replaced(device: str) -> None:
    global _GLOBAL
    compiled = lucid.compile(_returns_the_global)
    x = _full(1.0, device)
    for value in (3.0, 7.0, 3.0):
        _GLOBAL = _full(value, device)
        assert compiled(x)[1].tolist() == [value] * 2


class _Holder(nn.Module):
    """Answers with a tensor of its own and with its argument, reading neither."""

    def __init__(self, held: Tensor) -> None:
        super().__init__()
        self.held = held

    def forward(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return x * 2, self.held, y


def test_an_attribute_and_an_argument_that_was_it(device: str) -> None:
    held, other = _full(3.0, device), _full(4.0, device)
    model = _Holder(held)
    compiled = lucid.compile(model)
    x = _full(1.0, device)
    # The first call passes the module's own tensor: the two answers are one
    # tensor there, and must not be taken for one on a call that passes another.
    for y in (held, other, held):
        _, got_held, got_y = compiled(x, y)
        assert got_held.tolist() == [3.0, 3.0]
        assert got_y.tolist() == y.tolist()
    model.held = _full(5.0, device)
    _, got_held, got_y = compiled(x, other)
    assert got_held.tolist() == [5.0, 5.0]
    assert got_y.tolist() == [4.0, 4.0]


def _tensors(value: object) -> list[Tensor]:
    if isinstance(value, Tensor):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _tensors(v)]
    return []
