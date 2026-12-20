"""BatchNorm training backward against its closed form (LCD-1140, LCD-1145).

The CPU kernel reduces each channel over ``batch * spatial`` elements, and how it
does so depends on how long a row of ``spatial`` elements is: short rows run a plain
loop, longer ones go through vDSP a block at a time, and the channels are split across
cores.  A bug in any of those shows up only at the row length or channel count that
reaches it, so the shapes below sit on both sides of each threshold (a row of 63, 64
and 65 elements; of one block and one element either side of it) and the channel counts
cross the point where the work is chunked.

What the answer is checked against is the textbook gradient

    dbeta  = sum(g)
    dgamma = sum(g * xhat)
    dx     = gamma * rstd * (g - mean(g) - xhat * mean(g * xhat))

evaluated in float64 from the same input — no second implementation of the kernel — so
a formula wrong in both dtypes cannot hide behind agreement between them.  Every subset
of the three gradients is requested in turn: the kernel takes a null pointer for each
one it was not asked for, and the operands only that gradient reads (x, mean, gamma) are
null with it.
"""

import itertools

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale

_EPS = 1e-5

# (N, C, *spatial).  The product of ``spatial`` is the row length the kernel sees.
_SHAPES = [
    pytest.param((1, 3, 4, 4), id="n1-s16"),
    pytest.param((8, 64), id="rows-of-1"),
    pytest.param((3, 5, 7, 7), id="rows-of-49"),
    pytest.param((2, 6, 7, 9), id="rows-of-63"),
    pytest.param((2, 6, 8, 8), id="rows-of-64"),
    pytest.param((2, 6, 13, 5), id="rows-of-65"),
    pytest.param((2, 3, 2047), id="rows-of-2047"),
    pytest.param((2, 3, 2048), id="rows-of-2048"),
    pytest.param((2, 3, 2049), id="rows-of-2049"),
    pytest.param((2, 4, 5000), id="rows-of-5000"),
    pytest.param((16, 300, 70), id="many-channels"),
    # LCD-1145.  A row of one element (BatchNorm1d's [N, C]) is swept 64 channels at a time:
    # counts either side of the tile, then a batch long enough that the sweep is cut into
    # blocks of samples.  Few channels over a long batch is the other cut: the kernel
    # splits each channel's reduction over blocks of the batch so the cores have work.
    pytest.param((5, 63), id="rows-of-1-c63"),
    pytest.param((5, 65), id="rows-of-1-c65"),
    pytest.param((70, 130), id="rows-of-1-c130"),
    pytest.param((2100, 3), id="rows-of-1-three-blocks"),
    pytest.param((2, 1, 300), id="one-channel"),
    pytest.param((16, 3, 100, 100), id="three-channels-three-blocks"),
    pytest.param((3, 2, 150, 150), id="two-channels-two-blocks"),
]

# Which of (x, gamma, beta) want a gradient; the empty set has no backward to run.
_WANTS = [w for w in itertools.product((False, True), repeat=3) if any(w)]


def _closed_form(x, gamma, g):
    axes = (0, *range(2, x.ndim))
    bshape = [1, x.shape[1]] + [1] * (x.ndim - 2)
    mean = x.mean(axis=axes, keepdims=True)
    rstd = 1.0 / np.sqrt(x.var(axis=axes, keepdims=True) + _EPS)
    xhat = (x - mean) * rstd
    dbeta = g.sum(axis=axes)
    dgamma = (g * xhat).sum(axis=axes)
    dx = (
        gamma.reshape(bshape)
        * rstd
        * (g - g.mean(axis=axes, keepdims=True) - xhat * (g * xhat).mean(axis=axes, keepdims=True))
    )
    return dx, dgamma, dbeta


def _case(shape, offset, dtype):
    rng = np.random.default_rng(sum(shape) + 17)
    x = rng.standard_normal(shape) + offset
    g = rng.standard_normal(shape)
    gamma = rng.standard_normal(shape[1])
    beta = rng.standard_normal(shape[1])
    return [a.astype(dtype) for a in (x, g, gamma, beta)]


def _lucid_grads(x, g, gamma, beta, wants, device):
    want_x, want_gamma, want_beta = wants
    tx = lucid.tensor(x, device=device, requires_grad=want_x)
    tw = lucid.tensor(gamma, device=device, requires_grad=want_gamma)
    tb = lucid.tensor(beta, device=device, requires_grad=want_beta)
    y = F.batch_norm(tx, None, None, tw, tb, training=True, eps=_EPS)
    y.backward(lucid.tensor(g, device=device))
    return tx.grad, tw.grad, tb.grad


def _check(shape, offset, wants, dtype, device, rtol):
    x, g, gamma, beta = _case(shape, offset, dtype)
    want = _closed_form(x.astype(np.float64), gamma.astype(np.float64), g.astype(np.float64))
    got = _lucid_grads(x, g, gamma, beta, wants, device)
    for name, requested, have, expected in zip(("dx", "dgamma", "dbeta"), wants, got, want):
        if not requested:
            assert have is None, f"{name} was not asked for and came back"
            continue
        assert have is not None, f"{name} was asked for and did not come back"
        assert_close_to_scale(have, expected, rtol=rtol, msg=name)


@pytest.mark.parametrize("wants", _WANTS, ids=lambda w: "".join("xwb"[i] for i in range(3) if w[i]))
@pytest.mark.parametrize("shape", _SHAPES)
def test_float32_matches_the_closed_form(shape, wants, device):
    _check(shape, 0.0, wants, np.float32, device, rtol=1e-5 if device == "cpu" else 1e-4)


@pytest.mark.parametrize("wants", _WANTS, ids=lambda w: "".join("xwb"[i] for i in range(3) if w[i]))
@pytest.mark.parametrize("shape", _SHAPES)
def test_float64_matches_the_closed_form(shape, wants, device_cpu_only):
    _check(shape, 0.0, wants, np.float64, device_cpu_only, rtol=1e-9)


@pytest.mark.parametrize("shape", _SHAPES)
def test_a_mean_far_from_zero_does_not_cost_the_gradient(shape, device_cpu_only):
    """The reduction is over ``x - mean``, formed before it is multiplied by anything.

    Reduced as ``sum(g * x) - mean * sum(g)`` the two terms grow with the mean while
    their difference does not.  The forward saves its mean in float32, so the input's own
    rounding bounds what is achievable here (about 1e-5 at a mean of 100); a kernel that
    cancelled would miss it by orders of magnitude.
    """
    _check(shape, 100.0, (True, True, True), np.float32, device_cpu_only, rtol=1e-4)


def test_without_affine_parameters_only_dx_is_computed(device):
    """``weight=None, bias=None`` is the ``affine=False`` layer: gamma is one, nothing else owes a gradient."""
    x, g, _, _ = _case((4, 8, 6, 6), 0.0, np.float32)
    tx = lucid.tensor(x, device=device, requires_grad=True)
    y = F.batch_norm(tx, None, None, None, None, training=True, eps=_EPS)
    y.backward(lucid.tensor(g, device=device))
    ones = np.ones(8)
    dx, _, _ = _closed_form(x.astype(np.float64), ones, g.astype(np.float64))
    assert_close_to_scale(tx.grad, dx, rtol=1e-5 if device == "cpu" else 1e-4, msg="dx")


def test_a_constant_upstream_gradient_gives_no_input_gradient(device_cpu_only):
    """``sum(y)`` is constant under normalisation, so dx is zero up to rounding.

    The two terms of dx cancel exactly in exact arithmetic and the kernel gets there by
    different roads for ``dx`` and ``dbeta``; this is the case where a wrong coefficient
    in either leaves a residue far above rounding.
    """
    x, _, gamma, beta = _case((8, 16, 14, 14), 0.0, np.float32)
    tx = lucid.tensor(x, requires_grad=True)
    tw = lucid.tensor(gamma, requires_grad=True)
    tb = lucid.tensor(beta, requires_grad=True)
    F.batch_norm(tx, None, None, tw, tb, training=True, eps=_EPS).sum().backward()
    assert float(np.abs(tx.grad.numpy()).max()) < 1e-4
    # dbeta is the element count per channel when every gradient is one
    np.testing.assert_allclose(tb.grad.numpy(), np.full(16, 8 * 14 * 14, dtype=np.float32))


def test_a_million_element_channel_is_as_accurate_as_a_small_one(device_cpu_only):
    """The error must not grow with the reduction (the shape of the defect, not a number).

    ``test_norm_reduction_accuracy`` pins this for the forward and for GroupNorm; the
    backward's sums are float partials added in double, so what grows with the length is
    the number of partials, not their size.
    """

    def drift(shape):
        x, g, gamma, beta = _case(shape, 0.0, np.float32)
        want = _closed_form(x.astype(np.float64), gamma.astype(np.float64), g.astype(np.float64))
        got = _lucid_grads(x, g, gamma, beta, (True, True, True), "cpu")
        return [float(np.abs(h.numpy() - w).max() / np.abs(w).max()) for h, w in zip(got, want)]

    small = drift((1, 64, 8, 8))
    large = drift((1, 64, 256, 256))
    for name, s, big in zip(("dx", "dgamma", "dbeta"), small, large):
        assert big < 5e-6, f"{name}: {big:.2e}"
        assert big < max(s, 1e-8) * 20.0, f"{name} error grew from {s:.2e} to {big:.2e}"
