"""CPU pool backwards give the same bits for one task and for many (LCD-1183).

The kernels split a batch by plane (max) or by input line (average), and each element takes
its terms in the order of the outputs.  A lone 56x56 plane stays on the calling thread and a
batch of them does not, so the gradient of the batch must equal, bit for bit, the gradients of
its planes taken one at a time.
"""

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F

_POOLS = [
    pytest.param(F.max_pool2d, (3, 2, 1), id="max-k3-s2-p1"),
    pytest.param(F.max_pool2d, (2,), id="max-k2"),
    pytest.param(F.avg_pool2d, (3, 2, 1), id="avg-k3-s2-p1"),
    pytest.param(F.avg_pool2d, (3, 2, 1, True, False), id="avg-ceil-exclude-pad"),
]


def _grad(fn, x, g, args):
    tx = lucid.tensor(x, requires_grad=True)
    fn(tx, *args).backward(lucid.tensor(g))
    return tx.grad.numpy()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("fn, args", _POOLS)
def test_batch_gradient_is_the_planes_gradients_bit_for_bit(fn, args, dtype):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((4, 32, 56, 56)).astype(dtype)
    # ties and NaNs, so that the winner rule is part of what must agree
    x = np.round(x * 2) / 2
    x[rng.random(x.shape) < 0.01] = np.nan
    out = fn(lucid.tensor(x), *args).shape
    g = (rng.standard_normal(tuple(out)) * 1000.0 ** rng.uniform(-1, 1, tuple(out))).astype(dtype)

    batch = _grad(fn, x, g, args)
    alone = np.concatenate(
        [
            np.concatenate(
                [
                    _grad(fn, x[b : b + 1, c : c + 1], g[b : b + 1, c : c + 1], args)
                    for c in range(x.shape[1])
                ],
                axis=1,
            )
            for b in range(x.shape[0])
        ]
    )
    assert batch.dtype == dtype
    assert batch.tobytes() == alone.tobytes()


@pytest.mark.parametrize("fn", [F.max_pool2d, F.avg_pool2d])
def test_empty_batch_gradient(fn):
    x = lucid.zeros(0, 3, 8, 8, requires_grad=True)
    fn(x, 2).sum().backward()
    assert tuple(x.grad.shape) == (0, 3, 8, 8)
