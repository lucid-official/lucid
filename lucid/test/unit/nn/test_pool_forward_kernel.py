"""Max and average pooling forward against its definition (LCD-1161).

On Metal the forward is one kernel per op: a thread owns one output element and reads its
window from the input, instead of reducing a materialised window tensor.  A max pool also
leaves the kernel with the index of each window's winner, the one its backward follows, so
what can go wrong is the window arithmetic (every kernel / stride / padding / ceil
combination and rank), the choice of winner on a tie or a NaN, and the dtypes the kernel
takes.  The kernel keeps its window geometry as template constants for a small window and
reads it from an array for a large one (more than 36 elements); a window of more than 256
elements is left to MLX's reduction.  The sweep below crosses both lines on purpose, because a
global pool over a feature map sits on the far side of them.

The definitions are evaluated in float64 on the host, window by window:

* max: the winner of a window is its first maximal element in row-major window order, a NaN
  beats every number and the first NaN stays, and padding never wins (a window of real
  ``-inf`` values still names a real element).  The output is the winner's value; the
  winner's index is observed through the gradient, which goes to it alone;
* average: the sum of the window's real elements over its divisor, which counts the padding
  or not as ``count_include_pad`` says and never reaches past the padded extent.

Half-precision and integer inputs run on Metal only.
"""

import itertools

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale
from lucid.test.unit.nn.test_pool_backward_gather import (
    _AVG,
    _MAX,
    _POOLS,
    _out_shape,
    _tuple,
    _values,
    _windows,
)

# Windows of more than 36 elements: the kernel reads its geometry from an array there; of more
# than 256, MLX pools them.
_LARGE_WINDOWS = [
    pytest.param((2, 2, 11, 11), 7, 1, 3, False, id="2d-k7-s1-p3-runtime"),
    pytest.param((2, 3, 9, 9), 9, 9, 0, False, id="2d-global-9x9-runtime"),
    pytest.param((1, 2, 10, 10), 7, 2, 3, True, id="2d-k7-s2-p3-ceil-runtime"),
    pytest.param((1, 2, 9, 9, 9), 4, 2, 2, True, id="3d-k4-s2-p2-ceil-runtime"),
    pytest.param((2, 2, 50), 40, 3, 20, False, id="1d-k40-s3-p20-runtime"),
    pytest.param((1, 2, 17, 17), 16, 1, 0, False, id="2d-k16-at-the-window-limit"),
    pytest.param((1, 2, 20, 20), 17, 3, 0, False, id="2d-k17-over-the-limit-left-to-mlx"),
]
_SWEEP = _POOLS + _LARGE_WINDOWS

_FLOAT_KINDS = ["random", "ties", "equal", "nan", "inf"]


def _inputs(shape, kind, dtype, seed):
    """Random, tied or all-equal values; ``nan`` and ``inf`` plant non-finite ones in a tied set."""
    if kind in ("random", "ties", "equal"):
        return _values(shape, kind, dtype, seed)
    rng = np.random.default_rng(seed)
    x = np.round(rng.standard_normal(shape) * 2.0) / 2.0
    draw = rng.random(shape)
    if kind == "nan":
        x[draw < 0.25] = np.nan
    else:
        x[draw < 0.2] = -np.inf
        x[(draw >= 0.2) & (draw < 0.4)] = np.inf
    return x.astype(dtype)


def _max_pool(x, g, kernel, stride, pad):
    """``(values, gradient)`` of max pooling by the definition in the module docstring."""
    n = x.ndim - 2
    size = x.shape[2:]
    y = np.zeros(g.shape)
    dx = np.zeros(x.shape)
    for b, c in itertools.product(range(x.shape[0]), range(x.shape[1])):
        for o, lo in _windows(g.shape[2:], kernel, stride, pad):
            reach = [range(max(lo[i], 0), min(lo[i] + kernel[i], size[i])) for i in range(n)]
            best, best_value = None, None
            for pos in itertools.product(*reach):
                value = x[(b, c) + pos]
                if (
                    best is None
                    or value > best_value
                    or (np.isnan(value) and not np.isnan(best_value))
                ):
                    best, best_value = pos, value
            y[(b, c) + o] = best_value
            dx[(b, c) + best] += g[(b, c) + o]
    return y, dx


def _avg_pool(x, out_shape, kernel, stride, pad, count_include_pad):
    n = x.ndim - 2
    size = x.shape[2:]
    y = np.zeros(out_shape)
    for b, c in itertools.product(range(x.shape[0]), range(x.shape[1])):
        for o, lo in _windows(out_shape[2:], kernel, stride, pad):
            real = tuple(slice(max(lo[i], 0), min(lo[i] + kernel[i], size[i])) for i in range(n))
            if count_include_pad:
                extent = [min(lo[i] + kernel[i], size[i] + pad[i]) - lo[i] for i in range(n)]
            else:
                extent = [s.stop - s.start for s in real]
            y[(b, c) + o] = x[(b, c) + real].sum() / float(np.prod(extent))
    return y


@pytest.mark.parametrize("kind", _FLOAT_KINDS)
@pytest.mark.parametrize("shape, kernel, stride, pad, ceil", _SWEEP)
def test_max_pool_matches_the_definition(shape, kernel, stride, pad, ceil, kind, device):
    n = len(shape) - 2
    args = (kernel, stride, pad, 1, ceil)
    x = _inputs(shape, kind, np.float32, sum(shape))
    out = _out_shape(_MAX[n], x, args)
    g = np.random.default_rng(7).standard_normal(out).astype(np.float32)
    want_y, want_dx = _max_pool(
        x.astype(np.float64),
        g.astype(np.float64),
        _tuple(kernel, n),
        _tuple(stride, n),
        _tuple(pad, n),
    )
    tx = lucid.tensor(x, device=device, requires_grad=True)
    y = _MAX[n](tx, *args)
    y.backward(lucid.tensor(g, device=device))
    np.testing.assert_array_equal(y.numpy(), want_y.astype(np.float32))
    assert_close_to_scale(tx.grad, want_dx, rtol=1e-5)


@pytest.mark.parametrize("count_include_pad", [True, False])
@pytest.mark.parametrize("kind", ["random", "ties"])
@pytest.mark.parametrize("shape, kernel, stride, pad, ceil", _SWEEP)
def test_avg_pool_matches_the_definition(
    shape, kernel, stride, pad, ceil, kind, count_include_pad, device
):
    n = len(shape) - 2
    args = (kernel, stride, pad, ceil, count_include_pad)
    x = _values(shape, kind, np.float32, sum(shape))
    got = _AVG[n](lucid.tensor(x, device=device), *args)
    want = _avg_pool(
        x.astype(np.float64),
        tuple(got.shape),
        _tuple(kernel, n),
        _tuple(stride, n),
        _tuple(pad, n),
        count_include_pad,
    )
    assert_close_to_scale(got, want, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float16, "bfloat16", np.int32, np.int16, np.int8])
@pytest.mark.parametrize("kernel, stride, pad", [(3, 2, 1), (2, 2, 0), (7, 1, 3)])
def test_max_pool_is_exact_in_every_dtype(kernel, stride, pad, dtype, device_gpu_only):
    """A maximum is one of the inputs, so the answer carries no rounding at any width."""
    shape = (2, 3, 13, 13)
    rng = np.random.default_rng(3)
    if dtype in (np.int32, np.int16, np.int8):
        x = rng.integers(-20, 20, shape).astype(dtype)
        t = lucid.tensor(x, device=device_gpu_only)
    else:
        x = np.round(rng.standard_normal(shape) * 3.0).astype(np.float32)
        t = lucid.tensor(x, device=device_gpu_only).to(
            lucid.bfloat16 if dtype == "bfloat16" else lucid.float16
        )
        x = t.to(lucid.float32).numpy()
    y = F.max_pool2d(t, kernel, stride, pad)
    assert y.dtype == t.dtype
    g = np.zeros(tuple(y.shape))
    want, _ = _max_pool(x.astype(np.float64), g, (kernel,) * 2, (stride,) * 2, (pad,) * 2)
    np.testing.assert_array_equal(y.to(lucid.float32).numpy(), want)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("count_include_pad", [True, False])
@pytest.mark.parametrize("kernel, stride, pad", [(3, 2, 1), (7, 1, 3)])
def test_avg_pool_sums_half_precision_in_float32(
    kernel, stride, pad, count_include_pad, dtype, device_gpu_only
):
    """The window is summed in float32 and rounded once: a half sum of 49 values would not do."""
    shape = (2, 3, 13, 13)
    x = np.random.default_rng(5).standard_normal(shape).astype(np.float32) * 30.0
    half = lucid.float16 if dtype == "float16" else lucid.bfloat16
    t = lucid.tensor(x, device=device_gpu_only).to(half)
    got = F.avg_pool2d(t, kernel, stride, pad, False, count_include_pad)
    assert got.dtype == half
    want = _avg_pool(
        t.to(lucid.float32).numpy().astype(np.float64),
        tuple(got.shape),
        (kernel,) * 2,
        (stride,) * 2,
        (pad,) * 2,
        count_include_pad,
    )
    assert_close_to_scale(got.to(lucid.float32), want, rtol=1e-2 if dtype == "float16" else 2e-2)


def test_a_window_of_negative_infinity_still_names_a_real_element(device_gpu_only):
    """The padding is skipped, not compared: an all ``-inf`` input sends each gradient to the
    window's first real element, not to a padded position (which has none to receive it)."""
    x = np.full((1, 1, 5, 5), -np.inf, np.float32)
    g = np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3)
    tx = lucid.tensor(x, device=device_gpu_only, requires_grad=True)
    y = F.max_pool2d(tx, 3, 2, 1)
    assert np.isneginf(y.numpy()).all()
    y.backward(lucid.tensor(g, device=device_gpu_only))
    want = np.zeros((5, 5))
    for oi, oj in itertools.product(range(3), range(3)):
        want[max(2 * oi - 1, 0), max(2 * oj - 1, 0)] += g[0, 0, oi, oj]
    np.testing.assert_array_equal(tx.grad.numpy()[0, 0], want)


@pytest.mark.parametrize("kind", ["random", "ties", "nan"])
@pytest.mark.parametrize(
    "shape, kernel, stride, pad",
    [
        pytest.param((2, 8, 112, 112), 3, 2, 1, id="stem-k3-s2-p1"),
        pytest.param((2, 8, 112, 112), 2, 2, 0, id="tiling-k2-s2"),
        pytest.param((2, 4, 15, 15), 7, 1, 3, id="large-window"),
    ],
)
def test_metal_forward_equals_the_cpu_forward(shape, kernel, stride, pad, kind, cross_device_pair):
    """A maximum is exact, so the two streams agree bit for bit, values and gradient."""
    cpu, gpu = cross_device_pair
    x = _inputs(shape, kind, np.float32, 11)
    g = None
    got = {}
    for dev in (cpu, gpu):
        tx = lucid.tensor(x, device=dev, requires_grad=True)
        y = F.max_pool2d(tx, kernel, stride, pad)
        if g is None:
            g = np.random.default_rng(1).standard_normal(tuple(y.shape)).astype(np.float32)
        y.backward(lucid.tensor(g, device=dev))
        got[dev] = (y.numpy(), tx.grad.numpy())
    np.testing.assert_array_equal(got[gpu][0], got[cpu][0])
    assert_close_to_scale(got[gpu][1], got[cpu][1], rtol=1e-5)


def test_no_grad_forward_gives_the_same_values(device):
    """What the forward keeps for a gradient does not change what it returns."""
    x = _inputs((2, 3, 17, 17), "ties", np.float32, 4)
    t = lucid.tensor(x, device=device)
    with_grad = F.max_pool2d(t.requires_grad_(True), 3, 2, 1)
    with lucid.no_grad():
        without = F.max_pool2d(t, 3, 2, 1)
    np.testing.assert_array_equal(without.numpy(), with_grad.numpy())


@pytest.mark.parametrize("pool", ["max", "avg"])
def test_a_non_contiguous_input_pools_its_logical_values(pool, device):
    base = np.random.default_rng(8).standard_normal((2, 3, 14, 17)).astype(np.float32)
    view = lucid.tensor(base, device=device).permute(0, 1, 3, 2)[:, :, ::2, :]
    dense = np.ascontiguousarray(base.transpose(0, 1, 3, 2)[:, :, ::2, :])
    fn = F.max_pool2d if pool == "max" else F.avg_pool2d
    np.testing.assert_array_equal(
        fn(view, 3, 2, 1).numpy(), fn(lucid.tensor(dense, device=device), 3, 2, 1).numpy()
    )


@pytest.mark.parametrize("pool", ["max", "avg"])
def test_an_empty_batch_keeps_its_pooled_shape(pool, device):
    """The kernel declines a tensor with no elements; the MLX formulation answers it."""
    fn = F.max_pool2d if pool == "max" else F.avg_pool2d
    out = fn(lucid.tensor(np.zeros((0, 3, 8, 8), np.float32), device=device), 3, 2, 1)
    assert tuple(out.shape) == (0, 3, 4, 4)
