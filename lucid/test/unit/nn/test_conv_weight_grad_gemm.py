"""A convolution's weight gradient against its definition, across the Metal dispatch (LCD-1141).

On Metal the weight gradient takes one of two routes.  MLX's own convolution (the
gradient's spatial extent as the kernel) is kept where it already fills the GPU; an im2col
matrix product replaces it where it does not -- the 7x7 stem, 1x1 strided projections,
strided or dilated kernels, anything whose weight is small next to the values it sums.
``conv_weight_grad_prefers_gemm`` draws that line from the number of reduced values
(``batch * prod(out)``), the weight's element count and the stride/dilation, so a case
only exercises the matrix product when it sits on the right side of it.  Each case below
says which side, and the last group steps over the other (the direct convolution, and
groups, which never take the matrix product) so a change to the boundary cannot leave one
route unchecked.

The answer is the definition,

    dW[o, c, k] = sum over (b, p) of g[b, o, p] * xpad[b, c, p * stride + k * dilation]

evaluated in float64 on the host (no second kernel), for one to three spatial dimensions.
"""

import itertools

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale

_CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}


def _out_size(size, kernel, stride, pad, dilation):
    return (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1


def _definition(x, g, kernel, stride, pad, dilation, groups=1):
    """``dW`` of shape ``(Cout, Cin / groups, *kernel)``, summed tap by tap in float64."""
    n = len(kernel)
    cout, cin = g.shape[1], x.shape[1]
    cout_g, cin_g = cout // groups, cin // groups
    xp = np.pad(x, [(0, 0), (0, 0)] + [(p, p) for p in pad])
    out = g.shape[2:]
    dw = np.zeros((cout, cin_g) + tuple(kernel))
    sum_axes = (0, *range(2, 2 + n))
    for grp in range(groups):
        gg = g[:, grp * cout_g : (grp + 1) * cout_g]
        xx = xp[:, grp * cin_g : (grp + 1) * cin_g]
        for k in itertools.product(*(range(s) for s in kernel)):
            window = tuple(
                slice(
                    k[i] * dilation[i], k[i] * dilation[i] + (out[i] - 1) * stride[i] + 1, stride[i]
                )
                for i in range(n)
            )
            patch = xx[(slice(None), slice(None)) + window]
            dw[(slice(grp * cout_g, (grp + 1) * cout_g), slice(None)) + k] = np.tensordot(
                gg, patch, axes=(sum_axes, sum_axes)
            )
    return dw


def _case(xs, ws, stride, pad, dilation, dtype, seed):
    n = len(xs) - 2
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(xs).astype(dtype)
    w = rng.standard_normal(ws).astype(dtype)
    out = tuple(_out_size(xs[2 + i], ws[2 + i], stride[i], pad[i], dilation[i]) for i in range(n))
    g = rng.standard_normal((xs[0], ws[0]) + out).astype(dtype)
    return x, w, g


def _weight_grad(x, w, g, stride, pad, dilation, groups, device):
    n = x.ndim - 2
    tx = lucid.tensor(x, device=device)
    tw = lucid.tensor(w, device=device, requires_grad=True)
    y = _CONV[n](tx, tw, None, tuple(stride), tuple(pad), tuple(dilation), groups)
    y.backward(lucid.tensor(g, device=device))
    return tw.grad


def _check(xs, ws, stride, pad, dilation, groups, dtype, device, rtol, seed=3):
    stride, pad, dilation = (tuple(v) for v in (stride, pad, dilation))
    x, w, g = _case(xs, ws, stride, pad, dilation, dtype, seed)
    want = _definition(
        x.astype(np.float64), g.astype(np.float64), ws[2:], stride, pad, dilation, groups
    )
    got = _weight_grad(x, w, g, stride, pad, dilation, groups, device)
    assert tuple(got.shape) == want.shape
    assert_close_to_scale(got, want, rtol=rtol)


def _rtol(device, dtype):
    if dtype == np.float16:
        return 1e-2
    return 1e-4 if device == "cpu" else 2e-4


# (input shape, weight shape, stride, pad, dilation, id).  Every case below reduces at
# least 8192 values per weight element (or has a 1x1 kernel), the matrix product's side.
_GEMM = [
    pytest.param((8, 3, 64, 64), (8, 3, 7, 7), (2, 2), (3, 3), (1, 1), id="stem-7x7-s2-p3"),
    pytest.param((8, 16, 32, 32), (16, 16, 3, 3), (1, 1), (1, 1), (1, 1), id="3x3-s1-p1"),
    pytest.param((8, 8, 64, 64), (16, 8, 3, 3), (2, 2), (1, 1), (1, 1), id="3x3-s2-p1"),
    pytest.param((4, 16, 16, 16), (8, 16, 1, 1), (2, 2), (0, 0), (1, 1), id="1x1-s2"),
    pytest.param((4, 16, 8, 8), (8, 16, 1, 1), (1, 1), (0, 0), (1, 1), id="1x1-s1"),
    pytest.param((8, 8, 32, 32), (8, 8, 3, 3), (1, 1), (2, 2), (2, 2), id="3x3-dilated-2"),
    pytest.param((8, 4, 40, 64), (5, 4, 3, 5), (1, 2), (1, 2), (1, 1), id="asymmetric-3x5"),
    pytest.param((1, 3, 96, 96), (8, 3, 7, 7), (1, 1), (3, 3), (1, 1), id="single-sample-7x7"),
    pytest.param((16, 4, 1024), (6, 4, 5), (2,), (2,), (1,), id="1d-k5-s2"),
    pytest.param((8, 4, 2048), (6, 4, 3), (1,), (1,), (3,), id="1d-k3-dilated"),
    pytest.param((2, 2, 16, 16, 16), (4, 2, 3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), id="3d-k3"),
    pytest.param(
        (6, 2, 24, 24, 24), (3, 2, 3, 3, 3), (2, 2, 2), (1, 1, 1), (1, 1, 1), id="3d-k3-s2"
    ),
]


@pytest.mark.parametrize("xs, ws, stride, pad, dilation", _GEMM)
def test_matches_the_definition(xs, ws, stride, pad, dilation, device):
    _check(xs, ws, stride, pad, dilation, 1, np.float32, device, _rtol(device, np.float32))


@pytest.mark.parametrize("xs, ws, stride, pad, dilation", _GEMM[:4])
def test_half_precision_matches_the_definition(xs, ws, stride, pad, dilation, device_gpu_only):
    _check(xs, ws, stride, pad, dilation, 1, np.float16, device_gpu_only, 1e-2)


# The direct convolution's side of the line, and the groups that never leave it.
_DIRECT = [
    pytest.param((2, 3, 16, 16), (8, 3, 7, 7), (2, 2), (3, 3), (1, 1), 1, id="below-8192-values"),
    pytest.param((8, 96, 32, 32), (96, 96, 3, 3), (1, 1), (1, 1), (1, 1), 1, id="large-weight"),
    pytest.param((4, 8, 32, 32), (8, 4, 3, 3), (1, 1), (1, 1), (1, 1), 2, id="groups-2"),
    pytest.param((4, 6, 32, 32), (6, 1, 3, 3), (2, 2), (1, 1), (1, 1), 6, id="depthwise-s2"),
    pytest.param((4, 6, 20, 20), (9, 2, 1, 1), (1, 1), (0, 0), (1, 1), 3, id="groups-3-1x1"),
]


@pytest.mark.parametrize("xs, ws, stride, pad, dilation, groups", _DIRECT)
def test_direct_convolution_and_groups_still_match(xs, ws, stride, pad, dilation, groups, device):
    _check(xs, ws, stride, pad, dilation, groups, np.float32, device, _rtol(device, np.float32))


def test_a_batch_larger_than_one_matrix_is_summed_over_slices(device_gpu_only):
    """40 stem-sized samples are 295 MB of im2col, past the 256 MB one product may hold.

    The slices' products are added, so a slice dropped, doubled or cut at the wrong sample
    changes the answer by a whole sample's share -- far above rounding.
    """
    _check(
        (40, 3, 224, 224),
        (8, 3, 7, 7),
        (2, 2),
        (3, 3),
        (1, 1),
        1,
        np.float32,
        device_gpu_only,
        2e-4,
    )


def test_half_slices_are_summed_in_float32(device_gpu_only):
    """80 half-precision samples are two slices; adding their float16 outputs would round twice.

    The partial products widen to float32 before they are added and the sum is rounded once,
    so the result is as close to the float64 answer as a single float16 rounding allows.
    """
    _check(
        (80, 3, 224, 224),
        (8, 3, 7, 7),
        (2, 2),
        (3, 3),
        (1, 1),
        1,
        np.float16,
        device_gpu_only,
        1e-2,
    )


def test_the_input_and_bias_gradients_are_untouched(device_gpu_only):
    """The weight-gradient route does not change which other gradients come back."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((8, 3, 64, 64)).astype(np.float32)
    w = rng.standard_normal((8, 3, 7, 7)).astype(np.float32)
    b = rng.standard_normal(8).astype(np.float32)
    tx = lucid.tensor(x, device=device_gpu_only, requires_grad=True)
    tw = lucid.tensor(w, device=device_gpu_only, requires_grad=True)
    tb = lucid.tensor(b, device=device_gpu_only, requires_grad=True)
    F.conv2d(tx, tw, tb, (2, 2), (3, 3)).sum().backward()
    cx, cw, cb = (lucid.tensor(a, requires_grad=True) for a in (x, w, b))
    F.conv2d(cx, cw, cb, (2, 2), (3, 3)).sum().backward()
    assert_close_to_scale(tx.grad, cx.grad, rtol=1e-4, msg="dx")
    assert_close_to_scale(tw.grad, cw.grad, rtol=2e-4, msg="dW")
    assert_close_to_scale(tb.grad, cb.grad, rtol=1e-4, msg="db")
