"""Parity: dilated max pooling and ``return_indices`` against the reference (LCD-1164).

Ties, signed zeros, ``-inf`` windows, ``ceil_mode`` and padding are where a kernel can
drift.  NaN is left out on purpose: the reference's CPU kernel keeps the *last* NaN of a
window and Lucid keeps the first, on both devices, as the reference does on its GPU.
"""

from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F

pytestmark = pytest.mark.parity

_CASES: list[tuple[int, tuple[int, ...], dict[str, Any]]] = [
    (1, (2, 3, 17), {"kernel_size": 3, "stride": 2, "padding": 1, "dilation": 2}),
    (1, (2, 3, 16), {"kernel_size": 2, "dilation": 3, "ceil_mode": True}),
    (2, (2, 2, 9, 11), {"kernel_size": 3, "stride": 1, "dilation": 2}),
    (2, (2, 2, 10, 9), {"kernel_size": 3, "stride": 2, "padding": 1, "dilation": 2}),
    (2, (1, 2, 11, 11), {"kernel_size": 2, "stride": 2, "ceil_mode": True, "dilation": 2}),
    (2, (2, 3, 8, 10), {"kernel_size": 3, "stride": 2, "padding": 1}),
    (3, (1, 2, 7, 8, 7), {"kernel_size": 2, "stride": 2, "padding": 1, "dilation": 2}),
]


def _data(shape: tuple[int, ...], kind: str) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape)
    if kind == "ties":
        x = np.round(x * 2.0) / 2.0
    elif kind == "neg_inf":
        x[rng.random(shape) < 0.8] = -np.inf
    return x.astype(np.float32)


@pytest.mark.parametrize("kind", ["random", "ties", "neg_inf"])
@pytest.mark.parametrize(
    ("n", "shape", "kwargs"), _CASES, ids=[f"{c[0]}d-{i}" for i, c in enumerate(_CASES)]
)
def test_values_indices_and_gradient(
    ref: Any, n: int, shape: tuple[int, ...], kwargs: dict[str, Any], kind: str, device: str
) -> None:
    op = f"max_pool{n}d"
    x = _data(shape, kind)
    leaf = lucid.tensor(x, device=device, requires_grad=True)
    y, idx = getattr(F, op)(leaf, return_indices=True, **kwargs)
    theirs = ref.from_numpy(x.copy()).requires_grad_(True)
    want, want_idx = getattr(ref.nn.functional, op)(theirs, return_indices=True, **kwargs)
    np.testing.assert_array_equal(y.numpy(), want.detach().numpy())
    np.testing.assert_array_equal(np.signbit(y.numpy()), np.signbit(want.detach().numpy()))
    np.testing.assert_array_equal(idx.numpy(), want_idx.numpy())

    weight = np.arange(1, y.numel() + 1, dtype=np.float32).reshape(tuple(y.shape))
    (y * lucid.tensor(weight, device=device)).sum().backward()
    (want * ref.from_numpy(weight)).sum().backward()
    assert leaf.grad is not None
    np.testing.assert_array_equal(leaf.grad.numpy(), theirs.grad.numpy())
