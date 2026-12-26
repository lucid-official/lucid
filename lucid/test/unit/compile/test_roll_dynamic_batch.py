"""``lucid.compile(..., dynamic=True)`` rolls every row of every batch (LCD-1283)."""

from collections.abc import Callable

import numpy as np
import pytest

import lucid


@pytest.mark.parametrize("first", [2, 5, 1])
@pytest.mark.parametrize(
    "fn",
    [
        lambda t: lucid.roll(t, [1], [1]),
        lambda t: lucid.roll(t, [-1], [1]),
        lambda t: lucid.roll(t, [1, -2], [1, 2]),
        lambda t: lucid.roll(t, [-5, 1], [1, 2]),
        lambda t: lucid.roll(t, [1], [0]),
        lambda t: lucid.roll(t, [1, 1], [0, 1]),
    ],
    ids=["axis1", "negative", "axes12", "wrap12", "axis0", "axes01"],
)
def test_roll_of_a_dynamic_batch_answers_as_eager(
    first: int, fn: Callable[[lucid.Tensor], lucid.Tensor], device_gpu_only: str
) -> None:
    compiled = lucid.compile(fn, dynamic=True)
    for batch in (first, first, 3, 7, first):
        x = lucid.arange(batch * 3 * 4, device=device_gpu_only).reshape(batch, 3, 4)
        np.testing.assert_array_equal(compiled(x).numpy(), fn(x).numpy())
