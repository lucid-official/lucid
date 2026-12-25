"""A region without a slope drops the gradient; it does not scale it by 0.

A backward written as ``0/1 mask * incoming`` turns an infinite or NaN
incoming gradient outside the active region into NaN, where the reference
selects and answers 0 (LCD-1212).  The values pinned here are the reference's.

Every tensor holds 64 elements on purpose.  The reference has a vectorised
kernel and a scalar one for the tail, and at a NaN input they disagree: a
3 or 5 element probe runs only the scalar kernel and reads off the wrong rule.
"""

import math
import re
from pathlib import Path

import pytest

import lucid
import lucid.distributions as dist
import lucid.nn.functional as F

_NAN = float("nan")
_INF = float("inf")
_INCOMING = [_INF, _NAN, -3.0]

_PERIOD = [5.0, -5.0, 0.0, 0.5, _NAN, 2.0, -2.0, 3.0, -3.0, 6.0, 1.0, -1.0, 0.2, 0.3, 7.0, -7.0]
_POINTS = _PERIOD * 4
_NO_NAN = [0.25 if math.isnan(v) else v for v in _POINTS]

# ``None`` marks a flat point: the gradient there is +0 whatever comes in.
# Any other entry is the slope, which multiplies the incoming gradient.
_Slope = float | None


def _within(low: float, high: float, x: float, slope: float = 1.0) -> _Slope:
    return slope if low <= x <= high else None


def _hard_swish(x: float) -> _Slope:
    if x <= -3.0:
        return None
    return 1.0 if x >= 3.0 else x / 3.0 + 0.5


def _huber(x: float) -> _Slope:
    r = x - _float32(0.2)
    return math.copysign(1.0, r) if abs(r) > 1.0 else r


def _float32(x: float) -> float:
    return float(lucid.tensor(x).item())


_ELEMENTWISE = {
    "clamp": (lambda x: lucid.clamp(x, 0.0, 1.0), lambda x: _within(0.0, 1.0, x)),
    "clamp_min": (lambda x: lucid.clamp(x, min=0.0), lambda x: _within(0.0, _INF, x)),
    "clamp_max": (lambda x: lucid.clamp(x, max=1.0), lambda x: _within(-_INF, 1.0, x)),
    "hardtanh": (F.hardtanh, lambda x: 1.0 if -1.0 < x < 1.0 else None),
    "relu6": (F.relu6, lambda x: 1.0 if 0.0 < x < 6.0 else None),
    "hardsigmoid": (F.hardsigmoid, lambda x: 1.0 / 6.0 if -3.0 < x < 3.0 else None),
    "hardswish": (F.hardswish, _hard_swish),
    "maximum": (
        lambda x: lucid.maximum(x, lucid.full_like(x, 0.2)),
        lambda x: None if x < _float32(0.2) else 0.5 if x == _float32(0.2) else 1.0,
    ),
    "minimum": (
        lambda x: lucid.minimum(x, lucid.full_like(x, 0.2)),
        lambda x: None if x > _float32(0.2) else 0.5 if x == _float32(0.2) else 1.0,
    ),
    "huber": (lambda x: F.huber_loss(x, lucid.full_like(x, 0.2), reduction="none"), _huber),
    # A product in the reference too: a replaced element keeps ``0 * g``.
    "nan_to_num": (lucid.nan_to_num, lambda x: 1.0 if math.isfinite(x) else 0.0),
}


def _extreme(points: list[float], pick: float) -> list[_Slope]:
    hits = [math.isnan(v) if math.isnan(pick) else v == pick for v in points]
    return [1.0 / sum(hits) if hit else None for hit in hits]


def _pool_winners(points: list[float]) -> list[_Slope]:
    out: list[_Slope] = []
    for a, b in zip(points[::2], points[1::2], strict=True):
        out += [1.0, None] if a >= b else [None, 1.0]
    return out


_DIAGONAL: list[_Slope] = [1.0 if i % 9 == 0 else None for i in range(64)]

# name -> (call, input points, slope per point)
_STRUCTURED = {
    "max": (lucid.max, _NO_NAN, _extreme(_NO_NAN, max(_NO_NAN))),
    "min": (lucid.min, _NO_NAN, _extreme(_NO_NAN, min(_NO_NAN))),
    "max_nan": (lucid.max, _POINTS, _extreme(_POINTS, _NAN)),
    "max_pool": (
        lambda x: F.max_pool1d(x.reshape(1, 1, -1), 2, 2),
        _NO_NAN,
        _pool_winners(_NO_NAN),
    ),
    "trace": (lambda x: lucid.trace(x.reshape(8, 8)), _NO_NAN, _DIAGONAL),
    "diagonal": (lambda x: lucid.diagonal(x.reshape(8, 8)), _NO_NAN, _DIAGONAL),
    "diag_embed": (lucid.diag_embed, _NO_NAN, [1.0] * 64),
}


def _assert_same(got: list[float], want: list[float]) -> None:
    """Equal including NaN, infinity and the sign of a zero."""
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if math.isnan(w):
            assert math.isnan(g), (i, g, w)
        elif w == 0.0:
            assert g == 0.0 and math.copysign(1.0, g) == math.copysign(1.0, w), (i, g, w)
        else:
            assert math.isclose(g, w, rel_tol=1e-6), (i, g, w)


def _check(call, points, slopes, incoming: float, create_graph: bool, device: str):
    x = lucid.tensor(points, device=device, requires_grad=True)
    y = call(x)
    seed = lucid.full_like(y, incoming)
    (got,) = lucid.autograd.grad(y, [x], [seed], create_graph=create_graph)
    want = [0.0 if s is None else s * incoming for s in slopes]
    _assert_same(got.tolist(), want)


@pytest.mark.parametrize("create_graph", [False, True], ids=["eager", "create_graph"])
@pytest.mark.parametrize("incoming", _INCOMING)
@pytest.mark.parametrize("name", list(_ELEMENTWISE))
def test_elementwise(name, incoming, create_graph, device):
    call, slope = _ELEMENTWISE[name]
    slopes = [slope(_float32(v)) for v in _POINTS]
    _check(call, _POINTS, slopes, incoming, create_graph, device)


@pytest.mark.parametrize("create_graph", [False, True], ids=["eager", "create_graph"])
@pytest.mark.parametrize("incoming", _INCOMING)
@pytest.mark.parametrize("name", list(_STRUCTURED))
def test_structured(name, incoming, create_graph, device):
    call, points, slopes = _STRUCTURED[name]
    _check(call, points, slopes, incoming, create_graph, device)


@pytest.mark.parametrize("create_graph", [False, True], ids=["eager", "create_graph"])
@pytest.mark.parametrize("name", ["diagonal", "diag", "diag_embed"])
def test_complex_mask(name, create_graph, device):
    """The identity that picks the diagonal is complex here, and has no order."""
    x = lucid.tensor([[1 + 1j, 2j], [3 + 0j, 4 - 1j]], device=device, requires_grad=True)
    y = getattr(lucid, name)(x)
    (got,) = lucid.autograd.grad((y * y.conj()).real.sum(), [x], create_graph=create_graph)
    want = 2.0 * x.detach()
    if name != "diag_embed":
        want = want * lucid.eye(2, dtype=x.dtype, device=device)
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("create_graph", [False, True], ids=["eager", "create_graph"])
def test_embedding_bag_max_empty_bag(create_graph, device):
    """A bag of padding only takes no gradient."""
    w = lucid.tensor([[1.0, 2.0], [3.0, 0.0], [0.0, 5.0]], device=device, requires_grad=True)
    bags = lucid.tensor([[0, 1, 2], [1, 1, 1]], device=device)
    y = F.embedding_bag(bags, w, mode="max", padding_idx=1)
    seed = lucid.tensor([[2.0, 3.0], [_INF, _INF]], device=device)
    (got,) = lucid.autograd.grad(y, [w], [seed], create_graph=create_graph)
    _assert_same(got.reshape(-1).tolist(), [2.0, 0.0, 0.0, 0.0, 0.0, 3.0])


@pytest.mark.parametrize("loss", [F.cross_entropy, F.nll_loss], ids=["ce", "nll"])
def test_ignored_row_takes_no_gradient(loss, device):
    x = lucid.zeros(3, 4, device=device, requires_grad=True)
    target = lucid.tensor([0, -100, 1], device=device)
    out = loss(x, target, reduction="none")
    seed = lucid.tensor([1.0, _INF, 1.0], device=device)
    (got,) = lucid.autograd.grad(out, [x], [seed])
    _assert_same(got[1].tolist(), [0.0] * 4)


@pytest.mark.parametrize("create_graph", [False, True], ids=["eager", "create_graph"])
def test_grid_sample_source_outside_takes_nothing(create_graph, device):
    image = lucid.ones(1, 1, 2, 2, device=device, requires_grad=True)
    grid = lucid.tensor([[[[5.0, 5.0]]]], device=device)
    out = F.grid_sample(image, grid, align_corners=False)
    seed = lucid.full_like(out, _INF)
    (got,) = lucid.autograd.grad(out, [image], [seed], create_graph=create_graph)
    _assert_same(got.reshape(-1).tolist(), [0.0] * 4)


# ── composites built on a clamp ─────────────────────────────────────────────


def _scalar(like: lucid.Tensor, value: float) -> lucid.Tensor:
    return lucid.full((), value, dtype=like.dtype, device=like.device.type)


_NAN_SLOPE = {
    "gamma_cdf": lambda x: dist.Gamma(_scalar(x, 2.0), 1.0).cdf(x),
    "inverse_gamma_cdf": lambda x: dist.InverseGamma(_scalar(x, 2.0), 1.0).cdf(x),
    "kumaraswamy_cdf": lambda x: dist.Kumaraswamy(_scalar(x, 2.0), 3.0).cdf(x),
    "log_normal_cdf": lambda x: dist.LogNormal(_scalar(x, 0.0), 1.0).cdf(x),
    "pareto_cdf": lambda x: dist.Pareto(_scalar(x, 1.0), 2.0).cdf(x),
    "weibull_cdf": lambda x: dist.Weibull(_scalar(x, 1.0), 2.0).cdf(x),
    "poisson_log_prob": lambda x: dist.Poisson(_scalar(x, 2.0)).log_prob(x),
    "log_ndtr": lucid.special.log_ndtr,
    "i0e": lucid.special.i0e,
    "i1": lucid.special.i1,
    "i1e": lucid.special.i1e,
    "bessel_j0": lucid.special.bessel_j0,
    "bessel_j1": lucid.special.bessel_j1,
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", list(_NAN_SLOPE))
def test_nan_input_has_a_nan_slope(name, dtype, device):
    """A clamp drops the gradient at NaN, so these must not be built on one."""
    if dtype == "float64" and device == "metal":
        pytest.skip("Metal has no float64")
    x = lucid.tensor(
        [_NAN, 0.5] * 32, dtype=getattr(lucid, dtype), device=device, requires_grad=True
    )
    dist.Distribution.set_default_validate_args(False)
    try:
        (got,) = lucid.autograd.grad(_NAN_SLOPE[name](x).sum(), [x])
    finally:
        dist.Distribution.set_default_validate_args(True)
    got = got.tolist()
    assert all(math.isnan(v) for v in got[0::2]), got[:4]
    assert all(math.isfinite(v) for v in got[1::2]), got[:4]


def test_count_below_the_support_keeps_its_nan_slope(device):
    """``lgamma``'s argument is held at the pole there, not clamped flat."""
    x = lucid.tensor([-2.0, -3.0] * 32, device=device, requires_grad=True)
    dist.Distribution.set_default_validate_args(False)
    try:
        out = dist.Poisson(_scalar(x, 2.0)).log_prob(x)
        (got,) = lucid.autograd.grad(out.sum(), [x])
    finally:
        dist.Distribution.set_default_validate_args(True)
    assert all(math.isnan(v) for v in got.tolist()), got.tolist()[:4]


# ── the hand-written form does not come back ────────────────────────────────

# Products of the incoming gradient with a mask that the reference forms too.
_MASK_PRODUCTS = {
    "nn/Dropout.cpp": 5,  # its backward multiplies by the scaled keep mask
    "ops/ufunc/Activation.cpp": 1,  # leaky_relu: the mask holds the slope
    "ops/ufunc/ScalarParam.cpp": 1,  # nan_to_num
}
_PRODUCT = re.compile(r"multiply_storages\(\s*(?:g|grad|grad_out)\s*,\s*\w*(?:mask|keep)\w*")


def test_no_new_mask_times_gradient_kernel():
    root = Path(lucid.__file__).parent / "_C"
    found = {}
    for folder in ("ops", "nn", "autograd"):
        for path in (root / folder).rglob("*.cpp"):
            count = len(_PRODUCT.findall(path.read_text()))
            if count:
                found[path.relative_to(root).as_posix()] = count
    assert found == _MASK_PRODUCTS, (
        "A backward multiplies a mask into its gradient.  Where the mask means "
        "'no slope here', use select_grad_storage (ops/autograd) instead."
    )
