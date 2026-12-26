"""``F.linear`` with a 1-D weight accepts and answers as the reference does."""

from types import ModuleType

import pytest

import lucid
from lucid.nn.functional import linear

pytestmark = pytest.mark.parity

_INPUTS = [(4,), (1, 4), (2, 4), (3, 2, 4), (2, 3, 2, 4), (), (3,)]
_BIASES = [None, (), (1,), (2,), (4,), (1, 1), (3, 2), (1, 3, 2), (2, 3, 2), (2, 3)]


@pytest.mark.parametrize("bias_shape", _BIASES, ids=str)
@pytest.mark.parametrize("shape", _INPUTS, ids=str)
def test_accepts_and_refuses_as_the_reference(
    shape: tuple[int, ...], bias_shape: tuple[int, ...] | None, ref: ModuleType
) -> None:
    size = 1
    for n in shape:
        size *= n
    values = [float(i) for i in range(size)]
    weight = [1.0, -2.0, 3.0, 0.5]

    def call(lib: ModuleType, apply: object) -> object:
        x = lib.tensor(values, dtype=lib.float32).reshape(shape)
        bias = None if bias_shape is None else lib.full(bias_shape, 2.0)
        return apply(x, lib.tensor(weight), bias)  # type: ignore[operator]

    try:
        expected = call(ref, ref.nn.functional.linear)
    except RuntimeError:
        with pytest.raises(RuntimeError):
            call(lucid, linear)
        return
    out = call(lucid, linear)
    assert tuple(out.shape) == tuple(expected.shape)  # type: ignore[attr-defined]
    assert out.tolist() == expected.tolist()  # type: ignore[attr-defined]
