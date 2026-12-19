"""BatchNorm training backward vs the reference framework, at production sizes (LCD-1140).

The CPU kernel is parallel across channels and reduces in blocks, so the shapes that
matter are the large ones a vision network runs: one layer of ResNet-50's first stage at
batch 32, the 112x112 stem output, and the 7x7 tail where a row of 49 elements takes the
kernel's short-row path.  ``unit/nn/test_batch_norm_backward_kernel.py`` checks the
thresholds against the closed form; this compares the answer a user would actually get
with the reference's, for ``dx``, ``dgamma`` and ``dbeta`` of a float32 layer.
"""

from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale

_EPS = 1e-5

# (batch, channels, height, width): the three the CPU benchmark times, plus a small one.
_SHAPES = [
    pytest.param((32, 64, 56, 56), id="32x64x56x56"),
    pytest.param((16, 64, 112, 112), id="16x64x112x112"),
    pytest.param((16, 512, 7, 7), id="16x512x7x7"),
    pytest.param((4, 8, 9, 9), id="4x8x9x9"),
]


@pytest.mark.parity
@pytest.mark.parametrize("shape", _SHAPES)
def test_backward_matches_the_reference(ref: Any, shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(sum(shape))
    channels = shape[1]
    x, g = (rng.standard_normal(shape).astype(np.float32) for _ in range(2))
    gamma, beta = (rng.standard_normal(channels).astype(np.float32) for _ in range(2))

    tx, tw, tb = (lucid.tensor(a, requires_grad=True) for a in (x, gamma, beta))
    F.batch_norm(tx, None, None, tw, tb, training=True, eps=_EPS).backward(lucid.tensor(g))

    rx, rw, rb = (ref.tensor(a.copy(), requires_grad=True) for a in (x, gamma, beta))
    ref.nn.functional.batch_norm(rx, None, None, rw, rb, True, 0.1, _EPS).backward(
        ref.tensor(g.copy())
    )

    for name, ours, theirs in (("dx", tx, rx), ("dgamma", tw, rw), ("dbeta", tb, rb)):
        assert_close_to_scale(ours.grad, theirs.grad, rtol=1e-5, msg=name)
