"""BatchNorm's forward and eval passes, and GroupNorm's forward, against their definitions (LCD-1145).

The CPU kernels reduce a channel (BatchNorm) or a group of channels (GroupNorm) over a long
run of values, and how they do it depends on the shape.  A row of ``spatial`` elements under
64 is summed in a plain loop; a longer one goes through vDSP a block at a time.  ``[N, C]``
(``spatial == 1``) is swept 64 channels at a time.  A layer with few channels is cut over
blocks of the batch so more than one core has work, and one with many channels gives each
core whole channels.  A bug in any of those shows only at the shape that reaches it, so the
shapes below sit on both sides of each threshold.

What each result is checked against is the definition, evaluated in float64 from the same
input, never a second implementation of the kernel:

    y      = gamma * (x - mean) / sqrt(var + eps) + beta
    eval   = the same with the running mean and variance in place of the batch's
    dx     = gamma * rstd * g                                    (eval)
    dgamma = sum(g * xhat),  dbeta = sum(g)
    dmean  = -gamma * rstd * sum(g),  dvar = -gamma * rstd^3 / 2 * sum(g * (x - mean))

The training forward's saved statistics are read back through the running-statistics
update (momentum one), so the mean and the variance the kernel computes are checked on
their own and not only through ``y``.

The last section pins what the cut promises: the same input gives the same bits on every
run, and a channel's result does not depend on how many other channels share the layer, so
the core count and the schedule cannot change a number.
"""

import itertools

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._helpers.compare import assert_close_to_scale

_EPS = 1e-5

# (N, C, *spatial) for BatchNorm.  The product of ``spatial`` is the row length the kernel sees.
_BN_SHAPES = [
    pytest.param((1, 3, 4, 4), id="n1-s16"),
    pytest.param((8, 64), id="rows-of-1"),
    pytest.param((5, 63), id="rows-of-1-c63"),
    pytest.param((5, 65), id="rows-of-1-c65"),
    pytest.param((70, 130), id="rows-of-1-c130"),
    pytest.param((2100, 3), id="rows-of-1-three-blocks"),
    pytest.param((2, 1, 300), id="one-channel"),
    pytest.param((3, 5, 7, 7), id="rows-of-49"),
    pytest.param((2, 6, 7, 9), id="rows-of-63"),
    pytest.param((2, 6, 8, 8), id="rows-of-64"),
    pytest.param((2, 6, 13, 5), id="rows-of-65"),
    pytest.param((2, 3, 2047), id="rows-of-2047"),
    pytest.param((2, 3, 2048), id="rows-of-2048"),
    pytest.param((2, 3, 2049), id="rows-of-2049"),
    pytest.param((16, 3, 100, 100), id="three-channels-three-blocks"),
    pytest.param((3, 2, 150, 150), id="two-channels-two-blocks"),
    pytest.param((16, 300, 70), id="many-channels"),
]

# (N, C, *spatial, groups) for GroupNorm: the group is ``C / groups`` channels of one sample.
_GN_SHAPES = [
    pytest.param((4, 12), 3, id="rows-of-1"),
    pytest.param((2, 6, 7), 2, id="group-of-21"),
    pytest.param((3, 6, 7, 9), 3, id="rows-of-63"),
    pytest.param((2, 8, 8, 8), 2, id="rows-of-64"),
    pytest.param((2, 4, 13, 5), 4, id="rows-of-65"),
    pytest.param((2, 6, 1000), 3, id="rows-of-1000"),
    pytest.param((1, 8, 2048), 2, id="rows-of-2048"),
    pytest.param((1, 4, 2049), 1, id="rows-of-2049"),
    pytest.param((2, 32, 4, 4), 8, id="group-of-64"),
    pytest.param((2, 64, 32, 32), 32, id="many-groups"),
    pytest.param((1, 32, 128, 128), 8, id="large-group"),
]


def _rtol(dtype, device):
    if dtype == np.float64:
        return 1e-9
    return 1e-5 if device == "cpu" else 1e-4


def _tensor(a, device, grad=False):
    return lucid.tensor(a, device=device, requires_grad=grad)


def _axes(x):
    return (0, *range(2, x.ndim))


def _per_channel(a, x):
    return a.reshape([1, -1] + [1] * (x.ndim - 2))


def _inputs(shape, offset, dtype, seed=0):
    """x, gamma, beta, upstream gradient — float32 or float64 values, from one seed."""
    rng = np.random.default_rng(sum(shape) + seed)
    x = rng.standard_normal(shape) + offset
    g = rng.standard_normal(shape)
    gamma = rng.standard_normal(shape[1])
    beta = rng.standard_normal(shape[1])
    return [a.astype(dtype) for a in (x, gamma, beta, g)]


def _wide(*arrays):
    return [a.astype(np.float64) for a in arrays]


# ── BatchNorm, training forward ───────────────────────────────────────────


def _batch_forward(x, gamma, beta, device):
    """``y`` and the batch statistics the kernel computed (read back through the EMA)."""
    c = x.shape[1]
    running_mean = _tensor(np.zeros(c, dtype=x.dtype), device)
    running_var = _tensor(np.ones(c, dtype=x.dtype), device)
    y = F.batch_norm(
        _tensor(x, device),
        running_mean,
        running_var,
        _tensor(gamma, device),
        _tensor(beta, device),
        training=True,
        momentum=1.0,
        eps=_EPS,
    )
    return y.numpy(), running_mean.numpy(), running_var.numpy()


def _batch_definition(x, gamma, beta):
    axes = _axes(x)
    mean = x.mean(axis=axes)
    var = x.var(axis=axes)
    rstd = 1.0 / np.sqrt(var + _EPS)
    y = _per_channel(gamma * rstd, x) * (x - _per_channel(mean, x)) + _per_channel(beta, x)
    n = x.size // x.shape[1]
    return y, mean, var * n / (n - 1)


def _check_training_forward(shape, offset, dtype, device, rtol, mean_atol=None):
    x, gamma, beta, _ = _inputs(shape, offset, dtype)
    y, mean, var = _batch_forward(x, gamma, beta, device)
    want_y, want_mean, want_var = _batch_definition(*_wide(x, gamma, beta))
    assert_close_to_scale(y, want_y, rtol=rtol, msg="y")
    if mean_atol is None:
        assert_close_to_scale(mean, want_mean, rtol=rtol, msg="mean")
    else:
        np.testing.assert_allclose(mean, want_mean, rtol=0, atol=mean_atol, err_msg="mean")
    assert_close_to_scale(var, want_var, rtol=rtol, msg="var")


@pytest.mark.parametrize("shape", _BN_SHAPES)
def test_batch_norm_float32_forward_matches_the_definition(shape, device):
    _check_training_forward(shape, 0.0, np.float32, device, _rtol(np.float32, device))


@pytest.mark.parametrize("shape", _BN_SHAPES)
def test_batch_norm_float64_forward_matches_the_definition(shape, device_cpu_only):
    _check_training_forward(shape, 0.0, np.float64, device_cpu_only, _rtol(np.float64, "cpu"))


@pytest.mark.parametrize("shape", _BN_SHAPES)
def test_batch_norm_forward_mean_far_from_zero_is_rounded_once(shape, device_cpu_only):
    """The saved mean is within half a float32 step of the exact mean, however it is summed.

    Summing the values in float32 blocks and dividing loses a step or more of the mean at
    a mean of 100 (a block of 2048 values near 100 is worth 2e5, whose own step is 0.015);
    the kernel takes the mean from a correction about a first estimate instead, so the one
    rounding left is the float32 it saves.  Half a step at 100 is 3.8e-6.
    """
    _check_training_forward(shape, 100.0, np.float32, device_cpu_only, rtol=1e-4, mean_atol=4.5e-6)


# ── BatchNorm, eval ───────────────────────────────────────────────────────


def _frozen(shape, dtype, offset=0.0):
    """x, running mean, running variance, gamma, beta, upstream gradient."""
    x, gamma, beta, g = _inputs(shape, offset, dtype, seed=3)
    rng = np.random.default_rng(sum(shape) + 11)
    c = shape[1]
    mean = (rng.standard_normal(c) * 0.5 + offset).astype(dtype)
    var = (np.abs(rng.standard_normal(c)) + 0.25).astype(dtype)
    return x, mean, var, gamma, beta, g


def _eval_definition(x, mean, var, gamma, beta, g):
    """y and the five gradients of the frozen normalisation, in float64."""
    axes = _axes(x)
    rstd = 1.0 / np.sqrt(var + _EPS)
    xhat = (x - _per_channel(mean, x)) * _per_channel(rstd, x)
    y = _per_channel(gamma, x) * xhat + _per_channel(beta, x)
    sum_g = g.sum(axis=axes)
    sum_gc = (g * (x - _per_channel(mean, x))).sum(axis=axes)
    dx = _per_channel(gamma * rstd, x) * g
    dmean = -gamma * rstd * sum_g
    dvar = -0.5 * gamma * rstd**3 * sum_gc
    dgamma = (g * xhat).sum(axis=axes)
    return y, (dx, dmean, dvar, dgamma, sum_g)


_EVAL_WANTS = [w for w in itertools.product((False, True), repeat=5) if any(w)]
_EVAL_NAMES = ("dx", "dmean", "dvar", "dgamma", "dbeta")


def _eval_ids(w):
    return "".join(("x", "m", "v", "w", "b")[i] for i in range(5) if w[i])


def _eval_run(arrays, wants, device):
    x, mean, var, gamma, beta, g = arrays
    leaves = [_tensor(a, device, grad=want) for a, want in zip((x, mean, var, gamma, beta), wants)]
    y = F.batch_norm(
        leaves[0], leaves[1], leaves[2], leaves[3], leaves[4], training=False, eps=_EPS
    )
    if any(wants):
        y.backward(_tensor(g, device))
    return y.numpy(), [t.grad for t in leaves]


@pytest.mark.parametrize("shape", _BN_SHAPES)
def test_batch_norm_eval_float32_forward_matches_the_definition(shape, device):
    arrays = _frozen(shape, np.float32)
    y, _ = _eval_run(arrays, (False,) * 5, device)
    want, _ = _eval_definition(*_wide(*arrays))
    assert_close_to_scale(y, want, rtol=_rtol(np.float32, device), msg="y")


@pytest.mark.parametrize("shape", _BN_SHAPES)
def test_batch_norm_eval_float64_forward_matches_the_definition(shape, device_cpu_only):
    arrays = _frozen(shape, np.float64)
    y, _ = _eval_run(arrays, (False,) * 5, device_cpu_only)
    want, _ = _eval_definition(*arrays)
    assert_close_to_scale(y, want, rtol=1e-12, msg="y")


@pytest.mark.parametrize("shape", _BN_SHAPES)
def test_batch_norm_eval_forward_with_statistics_far_from_zero(shape, device_cpu_only):
    """``x - mean`` is formed before it is scaled, so a large offset does not cost the result."""
    arrays = _frozen(shape, np.float32, offset=100.0)
    y, _ = _eval_run(arrays, (False,) * 5, device_cpu_only)
    want, _ = _eval_definition(*_wide(*arrays))
    assert_close_to_scale(y, want, rtol=1e-5, msg="y")


_EVAL_GRAD_SHAPES = [
    pytest.param((8, 64), id="rows-of-1"),
    pytest.param((70, 130), id="rows-of-1-c130"),
    pytest.param((2100, 3), id="rows-of-1-three-blocks"),
    pytest.param((2, 1, 300), id="one-channel"),
    pytest.param((2, 6, 7, 9), id="rows-of-63"),
    pytest.param((2, 6, 8, 8), id="rows-of-64"),
    pytest.param((2, 3, 2049), id="rows-of-2049"),
    pytest.param((16, 3, 100, 100), id="three-channels-three-blocks"),
]


@pytest.mark.parametrize("wants", _EVAL_WANTS, ids=_eval_ids)
@pytest.mark.parametrize("shape", _EVAL_GRAD_SHAPES)
def test_batch_norm_eval_float32_gradients_match_the_definition(shape, wants, device):
    """Every subset of the five gradients: the kernel gets a null pointer for each one not owed."""
    arrays = _frozen(shape, np.float32)
    _, got = _eval_run(arrays, wants, device)
    _, want = _eval_definition(*_wide(*arrays))
    rtol = _rtol(np.float32, device)
    for name, requested, have, expected in zip(_EVAL_NAMES, wants, got, want):
        if not requested:
            assert have is None, f"{name} was not asked for and came back"
            continue
        assert have is not None, f"{name} was asked for and did not come back"
        assert_close_to_scale(have, expected, rtol=rtol, msg=name)


@pytest.mark.parametrize("wants", _EVAL_WANTS, ids=_eval_ids)
@pytest.mark.parametrize("shape", _EVAL_GRAD_SHAPES)
def test_batch_norm_eval_float64_gradients_match_the_definition(shape, wants, device_cpu_only):
    arrays = _frozen(shape, np.float64)
    _, got = _eval_run(arrays, wants, device_cpu_only)
    _, want = _eval_definition(*arrays)
    for name, requested, have, expected in zip(_EVAL_NAMES, wants, got, want):
        if requested:
            assert_close_to_scale(have, expected, rtol=1e-9, msg=name)


@pytest.mark.parametrize("shape", [(0, 4, 3), (2, 4, 0), (0, 4)], ids=str)
def test_batch_norm_eval_with_nothing_to_sum_has_zero_gradients(shape, device_cpu_only):
    """An empty batch (or empty rows) sums nothing: every per-channel gradient is exactly zero."""
    arrays = _frozen(shape, np.float32)
    y, got = _eval_run(arrays, (True,) * 5, device_cpu_only)
    assert y.shape == shape
    assert got[0].shape == shape
    for name, have in zip(_EVAL_NAMES[1:], got[1:]):
        np.testing.assert_array_equal(have.numpy(), np.zeros(4, dtype=np.float32), err_msg=name)


def test_batch_norm_eval_gradient_sums_do_not_lose_accuracy_over_a_long_reduction(device_cpu_only):
    """``dgamma`` and ``dvar`` sum a million terms with mean zero; float32 partials added in double.

    The error is judged against the float64 result, not against a number: a serial float
    sum over a million terms is off by about 1e-4 of the total, this one by about 1e-6.
    """
    arrays = _frozen((1, 4, 512, 512), np.float32)
    _, got = _eval_run(arrays, (False, True, True, True, True), device_cpu_only)
    _, want = _eval_definition(*_wide(*arrays))
    for name, have, expected in zip(_EVAL_NAMES[1:], got[1:], want[1:]):
        assert_close_to_scale(have, expected, rtol=5e-6, msg=name)


# ── GroupNorm, forward ────────────────────────────────────────────────────


def _group_definition(x, gamma, beta, groups):
    b, c = x.shape[:2]
    grouped = x.reshape(b, groups, -1)
    mean = grouped.mean(axis=2, keepdims=True)
    var = grouped.var(axis=2, keepdims=True)
    normed = ((grouped - mean) / np.sqrt(var + _EPS)).reshape(x.shape)
    return normed * _per_channel(gamma, x) + _per_channel(beta, x)


def _check_group_forward(shape, groups, offset, dtype, device, rtol):
    x, gamma, beta, _ = _inputs(shape, offset, dtype)
    got = F.group_norm(
        _tensor(x, device), groups, _tensor(gamma, device), _tensor(beta, device), eps=_EPS
    ).numpy()
    want = _group_definition(*_wide(x, gamma, beta), groups)
    assert_close_to_scale(got, want, rtol=rtol, msg="y")


@pytest.mark.parametrize(("shape", "groups"), _GN_SHAPES)
def test_group_norm_float32_forward_matches_the_definition(shape, groups, device):
    _check_group_forward(shape, groups, 0.0, np.float32, device, _rtol(np.float32, device))


@pytest.mark.parametrize(("shape", "groups"), _GN_SHAPES)
def test_group_norm_float64_forward_matches_the_definition(shape, groups, device_cpu_only):
    _check_group_forward(shape, groups, 0.0, np.float64, device_cpu_only, 1e-9)


@pytest.mark.parametrize(("shape", "groups"), _GN_SHAPES)
def test_group_norm_forward_mean_far_from_zero(shape, groups, device_cpu_only):
    """The group's mean is corrected about a first estimate, so a mean of 100 costs no more
    than the float32 rounding of the mean the kernel saves (half a step, 3.8e-6)."""
    _check_group_forward(shape, groups, 100.0, np.float32, device_cpu_only, 1e-4)


# ── the cut does not change a number ──────────────────────────────────────


def _batch_run(x, gamma, beta, g):
    """Training forward and backward on the CPU: y, running mean and variance, dx, dgamma, dbeta."""
    tx = _tensor(x, "cpu", grad=True)
    tw = _tensor(gamma, "cpu", grad=True)
    tb = _tensor(beta, "cpu", grad=True)
    c = x.shape[1]
    rm = _tensor(np.zeros(c, dtype=x.dtype), "cpu")
    rv = _tensor(np.ones(c, dtype=x.dtype), "cpu")
    y = F.batch_norm(tx, rm, rv, tw, tb, training=True, momentum=1.0, eps=_EPS)
    y.backward(_tensor(g, "cpu"))
    return [y.numpy(), rm.numpy(), rv.numpy(), tx.grad.numpy(), tw.grad.numpy(), tb.grad.numpy()]


def _same_bits(a, b):
    return a.shape == b.shape and a.tobytes() == b.tobytes()


# Layers whose reductions are cut over blocks of the batch (long rows, a long batch of
# single-element rows), and one with a single block.
_CUT_SHAPES = [
    pytest.param((16, 3, 100, 100), id="long-rows-three-blocks"),
    pytest.param((2100, 3), id="rows-of-1-three-blocks"),
    pytest.param((4, 3, 40, 40), id="one-block"),
]


@pytest.mark.parametrize("shape", _CUT_SHAPES)
def test_batch_norm_is_bitwise_repeatable(shape, device_cpu_only):
    x, gamma, beta, g = _inputs(shape, 3.0, np.float32)
    first = _batch_run(x, gamma, beta, g)
    second = _batch_run(x, gamma, beta, g)
    for name, a, b in zip(("y", "mean", "var", "dx", "dgamma", "dbeta"), first, second):
        assert _same_bits(a, b), f"{name} changed between two identical runs"


@pytest.mark.parametrize(
    ("small", "wide"),
    [
        pytest.param((3, 3, 150, 150), (3, 72, 150, 150), id="long-rows"),
        pytest.param((2100, 3), (2100, 4160), id="rows-of-1"),
    ],
)
def test_a_channels_result_does_not_depend_on_the_other_channels(small, wide, device_cpu_only):
    """The same three channels, alone and inside a layer with far more of them.

    Few channels run each pass over blocks of the batch with a barrier between passes; many
    give each core whole channels that run every pass back to back.  Both fold a channel's
    block sums in the same order, so the three channels must come out bit for bit alike.
    """
    x, gamma, beta, g = _inputs(wide, 3.0, np.float32, seed=5)
    take = lambda a: np.ascontiguousarray(a[:, :3])  # noqa: E731
    alone = _batch_run(take(x), gamma[:3], beta[:3], take(g))
    inside = _batch_run(x, gamma, beta, g)
    names = ("y", "mean", "var", "dx", "dgamma", "dbeta")
    for name, a, b in zip(names, alone, inside):
        b = b[:, :3] if b.ndim == len(wide) else b[:3]
        assert _same_bits(a, np.ascontiguousarray(b)), f"{name} depends on the other channels"


def test_eval_and_group_norm_are_bitwise_repeatable(device_cpu_only):
    arrays = _frozen((16, 3, 100, 100), np.float32)
    _, first = _eval_run(arrays, (True,) * 5, device_cpu_only)
    _, second = _eval_run(arrays, (True,) * 5, device_cpu_only)
    for name, a, b in zip(_EVAL_NAMES, first, second):
        assert _same_bits(a.numpy(), b.numpy()), f"eval {name} changed between two identical runs"

    x, gamma, beta, _ = _inputs((4, 32, 40, 40), 1.0, np.float32)

    def run():
        return F.group_norm(
            _tensor(x, "cpu"), 8, _tensor(gamma, "cpu"), _tensor(beta, "cpu"), eps=_EPS
        ).numpy()

    assert _same_bits(run(), run()), "group_norm changed between two identical runs"
