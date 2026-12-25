"""LCD-1153: the Lp and Global Response normalisation kernels against their definitions.

The CPU kernels reduce a slice (``lp_normalize``) or a (sample, channel) plane (GRN) and
then rewrite every element, in parallel.  How a slice is summed depends on the shape: a
wide trailing extent is swept a tile of columns at a time, a long slice in fixed blocks, a
plane through vDSP a block at a time.  The shapes below reach each of those, and every
result is compared with the definition evaluated in float64, never with another kernel.

The last section pins what the cut promises: a sample gives the same bits alone as inside
a batch large enough to run on several cores.
"""

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._tensor.tensor import Tensor
from lucid.test._helpers.compare import assert_close_to_scale

_EPS = 1e-6

# (shape, dim) for lp_normalize.
_LP_SHAPES = [
    pytest.param((5, 7), 1, id="rows"),
    pytest.param((4, 9, 11), 1, id="columns"),
    pytest.param((2, 9, 3), 1, id="few-columns"),
    pytest.param((3, 130, 70), 0, id="leading-axis"),
    pytest.param((40000,), 0, id="one-long-slice"),
    pytest.param((40000, 3), 0, id="long-strided-slices"),
    pytest.param((64, 16, 8, 8), 1, id="many-slices"),
]
_ORDERS = [1.0, 1.3, 2.0, 2.7, 3.0]


def _values(shape: tuple[int, ...], seed: int, dtype: type = np.float32) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(dtype)


def _lp_truth(x: np.ndarray, g: np.ndarray, p: float, dim: int) -> tuple[np.ndarray, np.ndarray]:
    wide = x.astype(np.float64)
    d = np.maximum((np.abs(wide) ** p).sum(axis=dim, keepdims=True) ** (1 / p), _EPS)
    u = wide / d
    along = (g * u).sum(axis=dim, keepdims=True)
    return u, (g - np.sign(u) * np.abs(u) ** (p - 1) * along) / d


def _lp_run(
    x: np.ndarray, g: np.ndarray, p: float, dim: int, device: str
) -> tuple[np.ndarray, np.ndarray]:
    leaf = lucid.tensor(x, device=device, requires_grad=True)
    y = F.normalize(leaf, p, dim, _EPS)
    y.backward(lucid.tensor(g, device=device))
    return y.numpy(), leaf.grad.numpy()


@pytest.mark.parametrize("p", _ORDERS)
@pytest.mark.parametrize("shape, dim", _LP_SHAPES)
def test_lp_normalize_matches_the_definition(
    device: str, shape: tuple[int, ...], dim: int, p: float
) -> None:
    x, g = _values(shape, 1), _values(shape, 2)
    y, dx = _lp_run(x, g, p, dim, device)
    want_y, want_dx = _lp_truth(x, g, p, dim)
    assert_close_to_scale(y, want_y, rtol=2e-6)
    assert_close_to_scale(dx, want_dx, rtol=2e-5)


@pytest.mark.parametrize("p", _ORDERS)
@pytest.mark.parametrize("shape, dim", [((6, 1), 1), ((1, 1), 0)])
def test_lp_normalize_of_a_single_entry(
    device: str, shape: tuple[int, ...], dim: int, p: float
) -> None:
    """``x / |x|`` is a sign, so its gradient is what is left of ``g/d`` after cancelling."""
    x, g = _values(shape, 1), _values(shape, 2)
    y, dx = _lp_run(x, g, p, dim, device)
    assert_close_to_scale(y, np.sign(x), rtol=2e-6)
    assert np.all(np.abs(dx) <= 2e-6 * np.abs(g / x))


@pytest.mark.parametrize("p", [1.0, 2.0, 2.7])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_lp_normalize_keeps_a_non_finite_slice_to_itself(device: str, bad: float, p: float) -> None:
    x = _values((4, 12), 3)
    x[1, 5] = bad
    g = _values((4, 12), 4)
    y, dx = _lp_run(x, g, p, 1, device)
    clean = [0, 2, 3]
    want_y, want_dx = _lp_truth(x[clean], g[clean], p, 1)
    assert_close_to_scale(y[clean], want_y, rtol=2e-6)
    assert_close_to_scale(dx[clean], want_dx, rtol=2e-5)
    assert np.isnan(y[1, 5])


@pytest.mark.parametrize("shape, dim", [((0, 4), 1), ((4, 0), 1), ((2, 0, 3), 1)])
def test_lp_normalize_of_nothing(device: str, shape: tuple[int, ...], dim: int) -> None:
    y, dx = _lp_run(np.zeros(shape, np.float32), np.zeros(shape, np.float32), 2.0, dim, device)
    assert y.shape == shape and dx.shape == shape


@pytest.mark.parametrize("p", [1.3, 2.0])
def test_lp_normalize_of_half_values(device: str, p: float) -> None:
    x = _values((5, 40), 5, np.float16)
    g = _values((5, 40), 6, np.float16)
    y, dx = _lp_run(x, g, p, 1, device)
    want_y, want_dx = _lp_truth(x, g, p, 1)
    assert y.dtype == np.float16 and dx.dtype == np.float16
    assert_close_to_scale(y, want_y, rtol=2e-3)
    assert_close_to_scale(dx, want_dx, rtol=4e-3)


# ── Global Response Normalization ───────────────────────────────────────────


def _grn(x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
    return _wrap(_C_engine.nn.global_response_norm(_unwrap(x), _unwrap(gamma), _unwrap(beta), _EPS))


def _grn_truth(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, g: np.ndarray
) -> list[np.ndarray]:
    """``[y, dx, dgamma, dbeta]`` in float64."""
    wide = x.astype(np.float64)
    norm = np.sqrt((wide**2).sum(axis=(2, 3), keepdims=True))
    denom = norm.mean(axis=1, keepdims=True) + _EPS
    nx = norm / denom
    ga, be = gamma.reshape(1, -1, 1, 1), beta.reshape(1, -1, 1, 1)
    y = ga * (wide * nx) + be * wide
    dot = (g * wide).sum(axis=(2, 3), keepdims=True)
    a = dot * ga
    slope = a / denom - (a * norm).sum(axis=1, keepdims=True) / denom**2 / x.shape[1]
    unit = np.divide(wide, norm, out=np.zeros_like(wide), where=norm > 0)
    dx = ga * nx * g + be * g + slope * unit
    return [y, dx, (dot * nx).sum(axis=(0, 2, 3)), dot.sum(axis=(0, 2, 3))]


def _grn_run(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, g: np.ndarray, device: str
) -> list[np.ndarray]:
    leaves = [lucid.tensor(a, device=device, requires_grad=True) for a in (x, gamma, beta)]
    y = _grn(*leaves)
    y.backward(lucid.tensor(g, device=device))
    return [y.numpy(), *(leaf.grad.numpy() for leaf in leaves)]


def _grn_inputs(shape: tuple[int, ...], dtype: type = np.float32) -> list[np.ndarray]:
    c = shape[1]
    return [
        _values(shape, 7, dtype),
        _values((c,), 8, dtype),
        _values((c,), 9, dtype),
        _values(shape, 10, dtype),
    ]


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1, 1),
        (2, 3, 1, 7),
        (2, 64, 7, 7),
        (1, 3, 200, 200),
        (8, 32, 16, 16),
        (3, 5, 1, 2049),
    ],
)
def test_grn_matches_the_definition(device: str, shape: tuple[int, ...]) -> None:
    x, gamma, beta, g = _grn_inputs(shape)
    got = _grn_run(x, gamma, beta, g, device)
    for name, have, want in zip(
        ("y", "dx", "dgamma", "dbeta"), got, _grn_truth(x, gamma, beta, g), strict=True
    ):
        assert_close_to_scale(have, want, rtol=2e-5, floor=2e-5, msg=name)


@pytest.mark.parametrize("shape", [(0, 3, 4, 4), (2, 3, 0, 4), (2, 0, 3, 3)])
def test_grn_of_nothing(device: str, shape: tuple[int, ...]) -> None:
    x, gamma, beta, g = _grn_inputs(shape)
    y, dx, dgamma, dbeta = _grn_run(x, gamma, beta, g, device)
    assert y.shape == shape and dx.shape == shape
    np.testing.assert_array_equal(dgamma, np.zeros_like(gamma))
    np.testing.assert_array_equal(dbeta, np.zeros_like(beta))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_grn_keeps_a_non_finite_sample_to_itself(device: str, bad: float) -> None:
    x, gamma, beta, g = _grn_inputs((3, 4, 5, 5))
    x[1, 2, 0, 0] = bad
    y = _grn_run(x, gamma, beta, g, device)[0]
    clean = [0, 2]
    want = _grn_truth(x[clean], gamma, beta, g[clean])[0]
    assert_close_to_scale(y[clean], want, rtol=2e-5)
    assert not np.isfinite(y[1]).all()


def test_grn_gradients_pass_the_finite_difference_check() -> None:
    inputs = [
        lucid.tensor(a, requires_grad=True) for a in _grn_inputs((2, 3, 3, 3), np.float64)[:3]
    ]
    weight = lucid.tensor(_values((2, 3, 3, 3), 13, np.float64))

    def scalar(x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        return (_grn(x, gamma, beta) * weight).sum()

    assert lucid.autograd.gradcheck(scalar, inputs)


# ── one sample alone and inside a large batch ───────────────────────────────


@pytest.mark.parametrize("p", [1.3, 2.0])
@pytest.mark.parametrize(
    "shape, dim",
    [((96, 512), 1), ((24, 64, 14, 14), 1), ((3, 40000, 2), 1)],
)
def test_lp_normalize_bits_do_not_depend_on_the_split(
    shape: tuple[int, ...], dim: int, p: float
) -> None:
    x, g = _values(shape, 11), _values(shape, 12)
    y, dx = _lp_run(x, g, p, dim, "cpu")
    for i in (0, shape[0] - 1):
        one_y, one_dx = _lp_run(x[i : i + 1], g[i : i + 1], p, dim, "cpu")
        np.testing.assert_array_equal(y[i : i + 1], one_y)
        np.testing.assert_array_equal(dx[i : i + 1], one_dx)


def test_grn_bits_do_not_depend_on_the_split() -> None:
    x, gamma, beta, g = _grn_inputs((12, 16, 24, 24))
    y, dx, _, _ = _grn_run(x, gamma, beta, g, "cpu")
    again = _grn_run(x, gamma, beta, g, "cpu")
    np.testing.assert_array_equal(y, again[0])
    np.testing.assert_array_equal(dx, again[1])
    for i in (0, 11):
        one_y, one_dx, _, _ = _grn_run(x[i : i + 1], gamma, beta, g[i : i + 1], "cpu")
        np.testing.assert_array_equal(y[i : i + 1], one_y)
        np.testing.assert_array_equal(dx[i : i + 1], one_dx)


# ── GRN of tiny values (LCD-1179) ───────────────────────────────────────────

_TINY_EPS = 1e-30


def _grn_eps(x: Tensor, gamma: Tensor, beta: Tensor, eps: float) -> Tensor:
    return _wrap(_C_engine.nn.global_response_norm(_unwrap(x), _unwrap(gamma), _unwrap(beta), eps))


@pytest.mark.parametrize("value", [1e-20, 1e-18, 1e-14, 1e-12])
def test_grn_of_a_tiny_input_with_a_tiny_eps(device: str, value: float) -> None:
    """Every plane norm is ``2 |x|`` and so is the mean: ``y = 2x`` and ``dx = 2``.

    ``1e-40``, the square of the first value, is subnormal and Metal flushes it.
    """
    x = lucid.full((1, 2, 2, 2), value, device=device, requires_grad=True)
    one = lucid.ones((2,), device=device)
    y = _grn_eps(x, one, one, _TINY_EPS)
    y.sum().backward()
    np.testing.assert_allclose(y.numpy(), np.full((1, 2, 2, 2), 2 * value), rtol=2e-5)
    np.testing.assert_allclose(x.grad.numpy(), np.full((1, 2, 2, 2), 2.0), rtol=2e-5)


@pytest.mark.parametrize("shape", [(2, 3, 5, 5), (1, 4, 40, 40)])
def test_grn_at_a_tiny_scale_is_the_unit_scale_answer(device: str, shape: tuple[int, ...]) -> None:
    """With ``eps`` negligible, ``y`` scales with ``x`` and ``dx`` does not change."""
    scale = 1e-18
    x, gamma, beta, g = _grn_inputs(shape)
    norm = np.sqrt((x.astype(np.float64) ** 2).sum(axis=(2, 3), keepdims=True))
    nx = norm / norm.mean(axis=1, keepdims=True)
    ga, be = gamma.reshape(1, -1, 1, 1), beta.reshape(1, -1, 1, 1)
    dot = (g * x.astype(np.float64)).sum(axis=(2, 3), keepdims=True) * ga
    mean = norm.mean(axis=1, keepdims=True)
    slope = dot / mean - (dot * nx).mean(axis=1, keepdims=True) / mean

    leaf = lucid.tensor(x * np.float32(scale), device=device, requires_grad=True)
    y = _grn_eps(leaf, lucid.tensor(gamma, device=device), lucid.tensor(beta, device=device), 0.0)
    y.backward(lucid.tensor(g, device=device))
    assert_close_to_scale(y.numpy() / scale, ga * x * nx + be * x, rtol=2e-5, floor=2e-5)
    assert_close_to_scale(
        leaf.grad.numpy(), ga * nx * g + be * g + slope * x / norm, rtol=2e-5, floor=2e-5
    )


@pytest.mark.parametrize("eps", [1e-30, 1e-6])
def test_grn_of_zeros(device: str, eps: float) -> None:
    x = lucid.zeros((2, 2, 3, 3), device=device, requires_grad=True)
    one = lucid.ones((2,), device=device)
    y = _grn_eps(x, one, one, eps)
    y.sum().backward()
    np.testing.assert_array_equal(y.numpy(), 0.0)
    np.testing.assert_array_equal(x.grad.numpy(), 1.0)


@pytest.mark.parametrize("value", [1e-20, 1.0])
def test_grn_of_a_tiny_input_compiled(value: float) -> None:
    def run(x: Tensor, gamma: Tensor) -> Tensor:
        return _grn_eps(x, gamma, gamma, _TINY_EPS)

    compiled = lucid.compile(run, fullgraph=True)
    one = lucid.ones((2,), device="metal")
    for _ in range(2):
        y = compiled(lucid.full((1, 2, 2, 2), value, device="metal"), one)
        np.testing.assert_allclose(y.numpy(), np.full((1, 2, 2, 2), 2 * value), rtol=2e-5)
