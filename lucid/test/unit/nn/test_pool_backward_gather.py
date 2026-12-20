"""Max and average pooling backward against its definition, with overlap and padding (LCD-1141).

A pooling window that overlaps its neighbours (a 3x3 window at stride 2, the ResNet stem) or
reaches into the padding sends gradient to an element from more than one window.  On Metal
the backward gathers: each input element visits the windows that cover it and adds the
gradient of those whose recorded winner it is (or all of them, for an average), rather than
scattering with atomics.  Two things can then go wrong that a non-overlapping pool never
shows: a window the element sits in is missed or counted twice (the arithmetic that finds
the covering windows, at every kernel/stride/padding/ceil combination and rank), and a tie
resolves to a different element than the forward chose.

The definitions below are evaluated in float64 on the host, window by window:

* max: the gradient of a window goes to its first maximal element in row-major window order
  (the rule of the CPU kernel and of the reference), padding never wins;
* average: the gradient of a window, divided by its divisor, goes to every real element in it,
  the divisor counting the padding or not as ``count_include_pad`` says and never past the
  padded extent.

Inputs carry many exact ties (values quantised to halves), all-equal inputs (every window a
tie), and plain random ones.  Half-precision inputs run on Metal only.
"""

import itertools

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale

_MAX = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}
_AVG = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}


def _tuple(v, n):
    return tuple(v) if isinstance(v, (tuple, list)) else (v,) * n


def _windows(out_shape, kernel, stride, pad):
    """``(output index, per-dimension window start)`` over every output position."""
    for o in itertools.product(*(range(s) for s in out_shape)):
        yield o, tuple(o[i] * stride[i] - pad[i] for i in range(len(o)))


def _max_pool_grad(x, g, kernel, stride, pad):
    n = x.ndim - 2
    size = x.shape[2:]
    dx = np.zeros(x.shape)
    for b, c in itertools.product(range(x.shape[0]), range(x.shape[1])):
        for o, lo in _windows(g.shape[2:], kernel, stride, pad):
            reach = [range(max(lo[i], 0), min(lo[i] + kernel[i], size[i])) for i in range(n)]
            best, best_value = None, None
            for pos in itertools.product(*reach):  # row-major: the first maximum wins a tie
                value = x[(b, c) + pos]
                if best is None or value > best_value:
                    best, best_value = pos, value
            if best is not None:
                dx[(b, c) + best] += g[(b, c) + o]
    return dx


def _avg_pool_grad(x, g, kernel, stride, pad, count_include_pad):
    n = x.ndim - 2
    size = x.shape[2:]
    dx = np.zeros(x.shape)
    for b, c in itertools.product(range(x.shape[0]), range(x.shape[1])):
        for o, lo in _windows(g.shape[2:], kernel, stride, pad):
            real = tuple(slice(max(lo[i], 0), min(lo[i] + kernel[i], size[i])) for i in range(n))
            if count_include_pad:
                extent = [min(lo[i] + kernel[i], size[i] + pad[i]) - lo[i] for i in range(n)]
            else:
                extent = [s.stop - s.start for s in real]
            dx[(b, c) + real] += g[(b, c) + o] / float(np.prod(extent))
    return dx


def _values(shape, kind, dtype, seed):
    rng = np.random.default_rng(seed)
    if kind == "equal":
        return np.zeros(shape, dtype)
    x = rng.standard_normal(shape)
    return (np.round(x * 2.0) / 2.0 if kind == "ties" else x).astype(dtype)


def _grad(fn, x, g, device, *args):
    tx = lucid.tensor(x, device=device, requires_grad=True)
    y = fn(tx, *args)
    assert tuple(y.shape) == g.shape
    y.backward(lucid.tensor(g, device=device))
    return tx.grad


def _out_shape(fn, x, args):
    return tuple(fn(lucid.tensor(x), *args).shape)


# (input shape, kernel, stride, padding, ceil_mode)
_POOLS = [
    pytest.param((2, 3, 9, 9), 3, 2, 1, False, id="2d-k3-s2-p1-stem"),
    pytest.param((2, 3, 10, 10), 3, 2, 1, True, id="2d-k3-s2-p1-ceil"),
    pytest.param((2, 2, 8, 8), 3, 1, 1, False, id="2d-k3-s1-p1"),
    pytest.param((2, 2, 9, 7), (3, 2), (2, 1), (1, 0), False, id="2d-asymmetric"),
    pytest.param((2, 2, 9, 9), 2, 1, 0, False, id="2d-k2-s1"),
    pytest.param((1, 3, 12, 12), 4, 2, 2, False, id="2d-k4-s2-p2"),
    pytest.param((2, 2, 8, 8), 3, 3, 0, False, id="2d-k3-s3-remainder"),
    pytest.param((2, 2, 8, 8), 2, 2, 0, False, id="2d-k2-s2-tiling"),
    pytest.param((2, 2, 7, 7), 5, 1, 2, False, id="2d-k5-s1-p2"),
    pytest.param((2, 3, 17), 3, 2, 1, False, id="1d-k3-s2-p1"),
    pytest.param((2, 2, 16), 4, 2, 1, True, id="1d-k4-s2-p1-ceil"),
    pytest.param((2, 2, 15), 2, 2, 0, False, id="1d-k2-s2"),
    pytest.param((1, 2, 7, 7, 7), 3, 2, 1, False, id="3d-k3-s2-p1"),
    pytest.param((1, 2, 6, 7, 5), (2, 3, 2), (2, 1, 2), 0, True, id="3d-mixed-ceil"),
]

_KINDS = ["ties", "equal", "random"]


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("shape, kernel, stride, pad, ceil", _POOLS)
def test_max_pool_backward_matches_the_definition(shape, kernel, stride, pad, ceil, kind, device):
    n = len(shape) - 2
    args = (kernel, stride, pad, 1, ceil)
    x = _values(shape, kind, np.float32, sum(shape))
    out = _out_shape(_MAX[n], x, args)
    g = np.random.default_rng(7).standard_normal(out).astype(np.float32)
    want = _max_pool_grad(
        x.astype(np.float64),
        g.astype(np.float64),
        _tuple(kernel, n),
        _tuple(stride, n),
        _tuple(pad, n),
    )
    got = _grad(_MAX[n], x, g, device, *args)
    assert_close_to_scale(got, want, rtol=1e-5)


@pytest.mark.parametrize("count_include_pad", [True, False])
@pytest.mark.parametrize("shape, kernel, stride, pad, ceil", _POOLS)
def test_avg_pool_backward_matches_the_definition(
    shape, kernel, stride, pad, ceil, count_include_pad, device
):
    n = len(shape) - 2
    args = (kernel, stride, pad, ceil, count_include_pad)
    x = _values(shape, "random", np.float32, sum(shape))
    out = _out_shape(_AVG[n], x, args)
    g = np.random.default_rng(11).standard_normal(out).astype(np.float32)
    want = _avg_pool_grad(
        x.astype(np.float64),
        g.astype(np.float64),
        _tuple(kernel, n),
        _tuple(stride, n),
        _tuple(pad, n),
        count_include_pad,
    )
    got = _grad(_AVG[n], x, g, device, *args)
    assert_close_to_scale(got, want, rtol=1e-5)


@pytest.mark.parametrize("pool", ["max", "avg"])
def test_half_precision_backward_matches_the_definition(pool, device_gpu_only):
    """The covering windows' gradients are added in float32 and rounded once."""
    dtype = np.float16
    shape, kernel, stride, pad = (2, 3, 13, 13), 3, 2, 1
    x = _values(shape, "ties", dtype, 3)
    if pool == "max":
        args = (kernel, stride, pad, 1, False)
        out = _out_shape(_MAX[2], x.astype(np.float32), args)
        g = np.random.default_rng(5).standard_normal(out).astype(dtype)
        want = _max_pool_grad(x.astype(np.float64), g.astype(np.float64), (3, 3), (2, 2), (1, 1))
        got = _grad(F.max_pool2d, x, g, device_gpu_only, *args)
    else:
        args = (kernel, stride, pad, False, True)
        out = _out_shape(_AVG[2], x.astype(np.float32), args)
        g = np.random.default_rng(5).standard_normal(out).astype(dtype)
        want = _avg_pool_grad(
            x.astype(np.float64), g.astype(np.float64), (3, 3), (2, 2), (1, 1), True
        )
        got = _grad(F.avg_pool2d, x, g, device_gpu_only, *args)
    assert_close_to_scale(got, want, rtol=1e-2)


def test_ties_pick_the_element_the_forward_picked(device_gpu_only):
    """The backward follows the forward's recorded winner, not a rule of its own.

    Every window of an all-equal input is a tie, and the winner is the first real element of
    the window (padding never wins), so a 3x3 window at stride 2 over 5x5 with padding 1 sends
    each output's gradient to one known cell: the window's top-left corner, or the border
    cell where that corner lies in the padding.
    """
    x = np.zeros((1, 1, 5, 5), np.float32)
    g = np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3)
    got = _grad(F.max_pool2d, x, g, device_gpu_only, 3, 2, 1, 1, False).numpy()[0, 0]
    want = np.zeros((5, 5))
    for oi, oj in itertools.product(range(3), range(3)):
        want[max(2 * oi - 1, 0), max(2 * oj - 1, 0)] += g[0, 0, oi, oj]
    np.testing.assert_array_equal(got, want)


def test_nan_windows_follow_the_cpu_kernel(device_gpu_only):
    """A NaN in a window is that window's winner on both backends (one answer per window)."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 3, 11, 11)).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    g = rng.standard_normal((2, 3, 6, 6)).astype(np.float32)
    args = (3, 2, 1, 1, False)
    on_gpu = _grad(F.max_pool2d, x, g, device_gpu_only, *args)
    on_cpu = _grad(F.max_pool2d, x, g, "cpu", *args)
    assert_close_to_scale(on_gpu, on_cpu, rtol=1e-5)


def test_the_gradient_lands_in_the_input_shape_and_dtype(device_gpu_only):
    x = lucid.tensor(
        np.random.default_rng(0).standard_normal((2, 3, 14, 15)).astype(np.float32),
        device=device_gpu_only,
        requires_grad=True,
    )
    F.max_pool2d(x, 3, 2, 1).sum().backward()
    assert tuple(x.grad.shape) == (2, 3, 14, 15)
    assert x.grad.dtype == x.dtype
    # every output's gradient is one, and each lands on exactly one element
    assert float(x.grad.sum().item()) == 2 * 3 * 7 * 8
