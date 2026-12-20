"""Max and average pooling forward vs the reference framework (LCD-1161).

``unit/nn/test_pool_forward_kernel.py`` checks the Metal forward against the definition on
small shapes; this compares what a user gets with the reference's, on CPU and Metal: the
values, the gradient (which names each window's winner, so a tie has to fall where the
reference puts it) and the indices ``return_indices`` reports, at the sizes a ResNet runs and
across kernel / stride / padding / ceil-mode / rank.  Inputs are random, full of exact ties,
and carry ``+-inf``; a NaN input is compared by value only, because the reference's own CPU and
MPS kernels pick different NaNs of a window as the winner.
"""

from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale, assert_equal_int

_LUCID_MAX = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}
_LUCID_AVG = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}

# (input shape, kernel, stride, padding, ceil_mode)
_POOLS = [
    pytest.param((2, 16, 112, 112), 3, 2, 1, False, id="stem-k3-s2-p1"),
    pytest.param((2, 16, 113, 113), 3, 2, 1, True, id="odd-k3-s2-p1-ceil"),
    pytest.param((2, 16, 112, 112), 2, 2, 0, False, id="tiling-k2-s2"),
    pytest.param((2, 8, 28, 28), 3, 1, 1, False, id="k3-s1-p1"),
    pytest.param((2, 8, 30, 30), 3, 3, 0, False, id="k3-s3-remainder"),
    pytest.param((2, 4, 15, 15), 7, 1, 3, False, id="k7-s1-p3-large-window"),
    pytest.param((2, 4, 9, 9), 9, 9, 0, False, id="global-9x9"),
    pytest.param((2, 8, 33), 3, 2, 1, False, id="1d-k3-s2-p1"),
    pytest.param((2, 8, 32), 4, 2, 1, True, id="1d-k4-s2-p1-ceil"),
    pytest.param((1, 4, 9, 9, 9), 3, 2, 1, False, id="3d-k3-s2-p1"),
    pytest.param((1, 4, 8, 9, 7), 2, 2, 0, True, id="3d-k2-s2-ceil"),
]


def _values(shape: tuple[int, ...], kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    if kind in ("ties", "inf", "nan"):
        x = np.round(x * 2.0) / 2.0
    draw = rng.random(shape)
    if kind == "inf":
        x[draw < 0.1] = -np.inf
        x[(draw >= 0.1) & (draw < 0.2)] = np.inf
    elif kind == "nan":
        x[draw < 0.2] = np.nan
    return x.astype(np.float32)


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["random", "ties", "inf", "nan"])
@pytest.mark.parametrize("shape, kernel, stride, pad, ceil", _POOLS)
def test_max_pool_matches_the_reference(
    ref: Any,
    device: str,
    kind: str,
    shape: tuple[int, ...],
    kernel: int,
    stride: int,
    pad: int,
    ceil: bool,
) -> None:
    n = len(shape) - 2
    x = _values(shape, kind, sum(shape))
    rx = ref.tensor(x.copy(), requires_grad=True)
    ry = getattr(ref.nn.functional, f"max_pool{n}d")(rx, kernel, stride, pad, 1, ceil)

    tx = lucid.tensor(x, device=device, requires_grad=True)
    y = _LUCID_MAX[n](tx, kernel, stride, pad, 1, ceil)
    np.testing.assert_array_equal(y.numpy(), ry.detach().numpy())
    if kind == "nan":
        return
    g = np.random.default_rng(2).standard_normal(tuple(y.shape)).astype(np.float32)
    y.backward(lucid.tensor(g, device=device))
    ry.backward(ref.tensor(g.copy()))
    assert_close_to_scale(tx.grad, rx.grad, rtol=1e-5)


@pytest.mark.parity
@pytest.mark.parametrize("count_include_pad", [True, False])
@pytest.mark.parametrize("shape, kernel, stride, pad, ceil", _POOLS)
def test_avg_pool_matches_the_reference(
    ref: Any,
    device: str,
    count_include_pad: bool,
    shape: tuple[int, ...],
    kernel: int,
    stride: int,
    pad: int,
    ceil: bool,
) -> None:
    n = len(shape) - 2
    x = _values(shape, "random", sum(shape))
    ry = getattr(ref.nn.functional, f"avg_pool{n}d")(
        ref.tensor(x.copy()), kernel, stride, pad, ceil, count_include_pad
    )
    y = _LUCID_AVG[n](lucid.tensor(x, device=device), kernel, stride, pad, ceil, count_include_pad)
    assert_close_to_scale(y, ry, rtol=1e-5)


@pytest.mark.parity
@pytest.mark.parametrize("n, shape, kernel", [(1, (2, 8, 33), 3), (2, (2, 8, 28, 28), 3)])
def test_max_pool_indices_match_the_reference(
    ref: Any, device: str, n: int, shape: tuple[int, ...], kernel: int
) -> None:
    """``return_indices`` on tied input names the reference's first-maximum element."""
    x = _values(shape, "ties", 5)
    fn = getattr(ref.nn.functional, f"max_pool{n}d")
    _, ridx = fn(ref.tensor(x.copy()), kernel, 2, 1, 1, False, True)
    _, idx = _LUCID_MAX[n](lucid.tensor(x, device=device), kernel, 2, 1, 1, False, True)
    assert_equal_int(idx, ridx.numpy())


@pytest.mark.parity
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("pool", ["max", "avg"])
def test_half_precision_pool_matches_the_reference(
    ref: Any, device_gpu_only: str, pool: str, dtype: str
) -> None:
    """Half inputs are widened for the reference, so the maximum is compared exactly."""
    half = lucid.float16 if dtype == "float16" else lucid.bfloat16
    x = _values((2, 16, 56, 56), "random", 9)
    t = lucid.tensor(x, device=device_gpu_only).to(half)
    rounded = t.to(lucid.float32).numpy()
    if pool == "max":
        ry = ref.nn.functional.max_pool2d(ref.tensor(rounded.copy()), 3, 2, 1)
        y = F.max_pool2d(t, 3, 2, 1)
        np.testing.assert_array_equal(y.to(lucid.float32).numpy(), ry.numpy())
    else:
        ry = ref.nn.functional.avg_pool2d(ref.tensor(rounded.copy()), 3, 2, 1)
        y = F.avg_pool2d(t, 3, 2, 1)
        assert_close_to_scale(y.to(lucid.float32), ry, rtol=1e-2)
