"""Metal weight gradient and pooling backward vs the reference framework, at ResNet sizes (LCD-1141).

``unit/nn/test_conv_weight_grad_gemm.py`` and ``unit/nn/test_pool_backward_gather.py`` check
the answer against the definition on small shapes; this compares what a user training a
ResNet on Metal gets with the reference's, at the layers whose backward was rewritten: the
7x7 stride-2 stem, a 3x3 stride-1 body layer, the 1x1 stride-2 projection, and the stem's
overlapping 3x3 stride-2 pad-1 max pool -- on random inputs, on inputs full of exact ties
(every window then has to pick the same winner the reference does), and on an all-equal one.
"""

from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale

# (input shape, weight shape, stride, padding)
_CONVS = [
    pytest.param((8, 3, 224, 224), (64, 3, 7, 7), 2, 3, id="stem-7x7-s2"),
    pytest.param((8, 64, 56, 56), (64, 64, 3, 3), 1, 1, id="body-3x3-s1"),
    pytest.param((8, 64, 56, 56), (128, 64, 3, 3), 2, 1, id="down-3x3-s2"),
    pytest.param((8, 64, 56, 56), (128, 64, 1, 1), 2, 0, id="proj-1x1-s2"),
    pytest.param((8, 128, 28, 28), (128, 128, 3, 3), 1, 1, id="small-body-3x3-s1"),
]


@pytest.mark.parity
@pytest.mark.parametrize("xs, ws, stride, pad", _CONVS)
def test_conv_weight_grad_matches_the_reference(
    ref: Any, device_gpu_only: str, xs: tuple[int, ...], ws: tuple[int, ...], stride: int, pad: int
) -> None:
    rng = np.random.default_rng(sum(xs) + sum(ws))
    x = rng.standard_normal(xs).astype(np.float32)
    w = rng.standard_normal(ws).astype(np.float32) * 0.1
    out = (xs[2] + 2 * pad - ws[2]) // stride + 1
    g = rng.standard_normal((xs[0], ws[0], out, out)).astype(np.float32)

    tx = lucid.tensor(x, device=device_gpu_only, requires_grad=True)
    tw = lucid.tensor(w, device=device_gpu_only, requires_grad=True)
    F.conv2d(tx, tw, None, stride, pad).backward(lucid.tensor(g, device=device_gpu_only))

    rx = ref.tensor(x.copy(), requires_grad=True)
    rw = ref.tensor(w.copy(), requires_grad=True)
    ref.nn.functional.conv2d(rx, rw, None, stride, pad).backward(ref.tensor(g.copy()))

    assert_close_to_scale(tw.grad, rw.grad, rtol=2e-4, msg="dW")
    assert_close_to_scale(tx.grad, rx.grad, rtol=2e-4, msg="dx")


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["random", "ties", "equal"])
@pytest.mark.parametrize(
    "shape, kernel, stride, pad",
    [
        pytest.param((4, 16, 56, 56), 3, 2, 1, id="stem-k3-s2-p1"),
        pytest.param((4, 16, 57, 57), 3, 2, 1, id="odd-k3-s2-p1"),
        pytest.param((2, 8, 28, 28), 3, 1, 1, id="k3-s1-p1"),
        pytest.param((2, 8, 30, 30), 3, 3, 0, id="k3-s3-remainder"),
    ],
)
def test_max_pool_backward_matches_the_reference(
    ref: Any,
    device_gpu_only: str,
    kind: str,
    shape: tuple[int, ...],
    kernel: int,
    stride: int,
    pad: int,
) -> None:
    rng = np.random.default_rng(sum(shape))
    if kind == "equal":
        x = np.zeros(shape, np.float32)
    else:
        x = rng.standard_normal(shape).astype(np.float32)
        if kind == "ties":
            x = (np.round(x * 2.0) / 2.0).astype(np.float32)

    tx = lucid.tensor(x, device=device_gpu_only, requires_grad=True)
    y = F.max_pool2d(tx, kernel, stride, pad)
    g = rng.standard_normal(tuple(y.shape)).astype(np.float32)
    y.backward(lucid.tensor(g, device=device_gpu_only))

    rx = ref.tensor(x.copy(), requires_grad=True)
    ref.nn.functional.max_pool2d(rx, kernel, stride, pad).backward(ref.tensor(g.copy()))

    assert_close_to_scale(tx.grad, rx.grad, rtol=1e-5)


@pytest.mark.parity
@pytest.mark.parametrize("count_include_pad", [True, False])
def test_avg_pool_backward_matches_the_reference(
    ref: Any, device_gpu_only: str, count_include_pad: bool
) -> None:
    rng = np.random.default_rng(9)
    x = rng.standard_normal((4, 16, 57, 57)).astype(np.float32)
    tx = lucid.tensor(x, device=device_gpu_only, requires_grad=True)
    y = F.avg_pool2d(tx, 3, 2, 1, False, count_include_pad)
    g = rng.standard_normal(tuple(y.shape)).astype(np.float32)
    y.backward(lucid.tensor(g, device=device_gpu_only))

    rx = ref.tensor(x.copy(), requires_grad=True)
    ref.nn.functional.avg_pool2d(rx, 3, 2, 1, False, count_include_pad).backward(
        ref.tensor(g.copy())
    )

    assert_close_to_scale(tx.grad, rx.grad, rtol=1e-5)
