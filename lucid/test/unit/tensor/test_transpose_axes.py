"""``transpose`` takes the reference framework's two axes, both required.

The engine op takes no axes and reverses them all, as NumPy's does, so
``x.transpose(0, 1)`` — the reference's only form — raised a TypeError.
Its docstring meanwhile said the no-axis form swapped the last two; it
reverses them all, as ``.T`` does.  The no-axis form is gone (LCD-1200):
``.T`` is the spelling of the full reversal.
"""

import numpy as np
import pytest

import lucid

DEVICES = ["cpu", "metal"]
_A = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dims", [(0, 1), (1, 2), (0, -1), (-1, -2)], ids=str)
def test_two_axes_are_swapped(device: str, dims: tuple[int, int]) -> None:
    x = lucid.tensor(_A, device=device)
    want = np.swapaxes(_A, *dims)
    np.testing.assert_array_equal(x.transpose(*dims).numpy(), want)
    np.testing.assert_array_equal(lucid.transpose(x, *dims).numpy(), want)


@pytest.mark.parametrize("dims", [(), (0,), (None, None), (0, None)], ids=str)
def test_fewer_than_two_axes_are_refused(dims: tuple[int | None, ...]) -> None:
    x = lucid.tensor(_A)
    with pytest.raises(TypeError):
        x.transpose(*dims)
    with pytest.raises(TypeError):
        lucid.transpose(x, *dims)


@pytest.mark.parametrize("device", DEVICES)
def test_t_reverses_every_axis(device: str) -> None:
    np.testing.assert_array_equal(lucid.tensor(_A, device=device).T.numpy(), _A.T)


def test_the_swap_is_differentiable() -> None:
    x = lucid.tensor(_A, requires_grad=True)
    (x.transpose(0, 2) * lucid.tensor(np.swapaxes(_A, 0, 2))).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), _A)
