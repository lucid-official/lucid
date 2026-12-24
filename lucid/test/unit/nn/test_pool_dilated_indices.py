"""Dilated max pooling and ``return_indices``, against a brute-force definition (LCD-1164).

The definition, window by window in row-major order: the winner is the first maximal element
inside the input (a tie, ``-0.0`` against ``+0.0`` included, goes to the first one), a NaN
beats every number and the first NaN stays, and padding never wins.  The value is the winner's
own bits, the index is flat into the unpadded spatial extent, and the whole gradient of an
output goes to its winner.  A compiled program reads the same windows in ops of its own, so
the same values, indices and gradients are asked of it.

Both are small on purpose: one definition loop per output element.
"""

import itertools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.compile import make_step
from lucid.compile._core.fallback import CompileFallbackWarning

_MAX: dict[int, Callable[..., Any]] = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}

# (input shape, kernel, stride, padding, dilation, ceil_mode)
_GEOMETRIES = [
    pytest.param((2, 2, 13), 3, 2, 1, 2, False, id="1d-k3-s2-p1-d2"),
    pytest.param((2, 2, 12), 2, 3, 0, 3, True, id="1d-k2-s3-d3-ceil"),
    pytest.param((2, 1, 11), 3, 2, 1, 1, False, id="1d-k3-s2-p1"),
    pytest.param((2, 2, 7, 8), 3, 1, 0, 2, False, id="2d-k3-s1-d2"),
    pytest.param((1, 3, 9, 7), (2, 3), (2, 1), (1, 1), (3, 2), True, id="2d-asym-d-ceil"),
    pytest.param((2, 2, 8, 9), 3, 2, 1, 1, False, id="2d-k3-s2-p1"),
    pytest.param((2, 2, 8, 8), 2, 2, 0, 1, False, id="2d-k2-s2"),
    pytest.param((1, 2, 7, 6), 2, 2, 1, 2, True, id="2d-k2-s2-p1-d2-ceil"),
    pytest.param((1, 1, 6, 7, 6), 2, 2, 1, 2, False, id="3d-k2-s2-p1-d2"),
    pytest.param((1, 2, 5, 6, 5), 3, 2, 1, 1, True, id="3d-k3-s2-p1-ceil"),
    # Over 256 taps: Metal leaves these windows to MLX's reduction.
    pytest.param((1, 1, 35, 36), 17, 1, 0, 2, False, id="2d-k17-d2-over-the-kernel-limit"),
    pytest.param((1, 1, 34, 34), 17, 2, 8, 2, True, id="2d-k17-d2-over-the-limit-padded"),
]

_KINDS = ["random", "ties", "signed_zeros", "nan", "neg_inf"]


def _tuple(v: int | tuple[int, ...], n: int) -> tuple[int, ...]:
    return tuple(v) if isinstance(v, tuple) else (v,) * n


def _data(shape: tuple[int, ...], kind: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    if kind == "ties":
        x = np.round(x * 2.0) / 2.0
    elif kind == "signed_zeros":
        x = np.where(rng.random(shape) < 0.5, -0.0, 0.0)
        x[rng.random(shape) < 0.3] = -1.0
    elif kind == "nan":
        x[rng.random(shape) < 0.2] = np.nan
    elif kind == "neg_inf":
        x[rng.random(shape) < 0.85] = -np.inf
    return x.astype(np.float32)


def _by_definition(
    x: np.ndarray,
    kernel: tuple[int, ...],
    stride: tuple[int, ...],
    pad: tuple[int, ...],
    dil: tuple[int, ...],
    ceil: bool,
    weight_of: Callable[[tuple[int, ...]], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(values, flat indices, gradient)`` with output weights ``weight_of(out_shape)``."""
    n = x.ndim - 2
    size = x.shape[2:]
    out = []
    for i in range(n):
        span = dil[i] * (kernel[i] - 1) + 1
        o = (size[i] + 2 * pad[i] - span + (stride[i] - 1 if ceil else 0)) // stride[i] + 1
        if ceil and (o - 1) * stride[i] >= size[i] + pad[i]:
            o -= 1
        out.append(o)
    shape = x.shape[:2] + tuple(out)
    values = np.zeros(shape, x.dtype)
    indices = np.zeros(shape, np.int64)
    grad = np.zeros(x.shape, np.float32)
    g = np.ones(shape, np.float32) if weight_of is None else weight_of(shape)
    for b, c in itertools.product(range(x.shape[0]), range(x.shape[1])):
        for o in itertools.product(*(range(v) for v in out)):
            taps = [
                [
                    p
                    for k in range(kernel[i])
                    if 0 <= (p := o[i] * stride[i] - pad[i] + k * dil[i]) < size[i]
                ]
                for i in range(n)
            ]
            best: tuple[int, ...] | None = None
            for pos in itertools.product(*taps):
                v = x[(b, c) + pos]
                if best is None:
                    best = pos
                    continue
                top = x[(b, c) + best]
                if v > top or (np.isnan(v) and not np.isnan(top)):
                    best = pos
            assert best is not None, "a valid window holds an input element"
            values[(b, c) + o] = x[(b, c) + best]
            indices[(b, c) + o] = np.ravel_multi_index(best, size)
            grad[(b, c) + best] += g[(b, c) + o]
    return values, indices, grad


def _weights(shape: tuple[int, ...]) -> np.ndarray:
    return np.arange(1, int(np.prod(shape)) + 1, dtype=np.float32).reshape(shape)


def _same_bits(got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)
    finite_zero = want == 0
    np.testing.assert_array_equal(np.signbit(got[finite_zero]), np.signbit(want[finite_zero]))


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(("shape", "kernel", "stride", "pad", "dil", "ceil"), _GEOMETRIES)
def test_values_indices_and_gradient_are_the_definition(
    shape: tuple[int, ...],
    kernel: int | tuple[int, ...],
    stride: int | tuple[int, ...],
    pad: int | tuple[int, ...],
    dil: int | tuple[int, ...],
    ceil: bool,
    kind: str,
    device: str,
) -> None:
    n = len(shape) - 2
    k, s, p, d = (_tuple(v, n) for v in (kernel, stride, pad, dil))
    x = _data(shape, kind)
    want, want_idx, want_grad = _by_definition(x, k, s, p, d, ceil, _weights)

    leaf = lucid.tensor(x, device=device, requires_grad=True)
    y, idx = _MAX[n](leaf, k, s, p, d, ceil_mode=ceil, return_indices=True)
    plain = _MAX[n](leaf, k, s, p, d, ceil_mode=ceil)
    assert idx.dtype == lucid.int64
    _same_bits(y.numpy(), want)
    _same_bits(plain.numpy(), want)
    np.testing.assert_array_equal(idx.numpy(), want_idx)

    weight = lucid.tensor(_weights(want.shape), device=device)
    for out in (y, plain):
        leaf.grad = None
        (out * weight).sum().backward(retain_graph=True)
        assert leaf.grad is not None
        np.testing.assert_array_equal(leaf.grad.numpy(), want_grad)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_on_metal(dtype: str, device_gpu_only: str) -> None:
    x = lucid.tensor(_data((2, 2, 9, 9), "ties"), device=device_gpu_only)
    want, want_idx, _ = _by_definition(x.numpy(), (3, 3), (2, 2), (1, 1), (2, 2), False)
    y, idx = F.max_pool2d(x.to(getattr(lucid, dtype)), 3, 2, 1, 2, return_indices=True)
    assert y.dtype == getattr(lucid, dtype)
    _same_bits(y.to(lucid.float32).numpy(), want)
    np.testing.assert_array_equal(idx.numpy(), want_idx)


@pytest.mark.parametrize("dtype", ["int8", "int32", "int64"])
def test_integers_answer_with_their_indices(dtype: str, device: str) -> None:
    x = (lucid.tensor(_data((2, 2, 8, 8), "ties"), device=device) * 4).to(getattr(lucid, dtype))
    want, want_idx, _ = _by_definition(x.numpy(), (3, 3), (1, 1), (0, 0), (2, 2), False)
    y, idx = F.max_pool2d(x, 3, 1, dilation=2, return_indices=True)
    assert y.dtype == x.dtype
    np.testing.assert_array_equal(y.numpy(), want)
    np.testing.assert_array_equal(idx.numpy(), want_idx)


@pytest.mark.parametrize(("shape", "kernel", "stride", "pad", "dil", "ceil"), _GEOMETRIES)
def test_the_second_derivative_of_a_pooled_square(
    shape: tuple[int, ...],
    kernel: int | tuple[int, ...],
    stride: int | tuple[int, ...],
    pad: int | tuple[int, ...],
    dil: int | tuple[int, ...],
    ceil: bool,
    device: str,
) -> None:
    n = len(shape) - 2
    k, s, p, d = (_tuple(v, n) for v in (kernel, stride, pad, dil))
    x = _data(shape, "random")
    _, _, count = _by_definition(x, k, s, p, d, ceil)
    leaf = lucid.tensor(x, device=device, requires_grad=True)
    y = _MAX[n](leaf, k, s, p, d, ceil_mode=ceil)
    (first,) = lucid.autograd.grad((y * y).sum(), leaf, create_graph=True)
    (second,) = lucid.autograd.grad(first.sum(), leaf)
    # d(y^2)/dx = 2 x per window the element wins, so the second derivative is twice that count.
    np.testing.assert_array_equal(second.numpy(), 2.0 * count)


class _Indices(nn.Module):
    def __init__(self, op: Callable[[lucid.Tensor], Any]) -> None:
        super().__init__()
        self.op = op

    def forward(self, x: lucid.Tensor) -> Any:
        return self.op(x)


class _Weighted(nn.Module):
    """``pool(x + p)`` against fixed weights, so ``-grad p`` is one SGD step of ``p``."""

    def __init__(self, op: Callable[[lucid.Tensor], Any], x: lucid.Tensor, w: lucid.Tensor) -> None:
        super().__init__()
        self.p = nn.Parameter(lucid.zeros_like(x))
        self.register_buffer("x", x)
        self.register_buffer("w", w)
        self.op = op

    def forward(self, s: lucid.Tensor) -> lucid.Tensor:
        return (self.op(self.x + self.p)[0] * self.w * s).sum().reshape(1)


_TRACED = [
    pytest.param((2, 2, 13), 3, 2, 1, 2, False, id="1d-dilated"),
    pytest.param((2, 2, 8, 9), 3, 2, 1, 2, True, id="2d-dilated-ceil"),
    pytest.param((2, 2, 8, 9), 3, 2, 1, 1, False, id="2d-indices"),
    pytest.param((1, 2, 6, 7, 6), 2, 2, 1, 2, False, id="3d-dilated"),
]


@pytest.mark.parametrize("kind", ["ties", "signed_zeros", "nan", "neg_inf"])
@pytest.mark.parametrize(("shape", "kernel", "stride", "pad", "dil", "ceil"), _TRACED)
def test_compiled_is_the_eager_answer(
    shape: tuple[int, ...],
    kernel: int,
    stride: int,
    pad: int,
    dil: int,
    ceil: bool,
    kind: str,
    device_gpu_only: str,
    request: pytest.FixtureRequest,
) -> None:
    n = len(shape) - 2
    if n == 2 and dil == 1 and kind in ("ties", "signed_zeros"):
        # The compiled undilated pool is MPSGraph's own, which may answer the other
        # zero of a -0/+0 tie; eager keeps the winner's sign.
        request.applymarker(
            pytest.mark.xfail(
                strict=True, reason="compiled max_pool2d signed zero (LCD-1164 FOUND)"
            )
        )

    def op(t: lucid.Tensor) -> Any:
        return _MAX[n](t, kernel, stride, pad, dil, ceil_mode=ceil, return_indices=True)

    x = lucid.tensor(_data(shape, kind), device=device_gpu_only)
    with lucid.no_grad():
        want, want_idx = op(x)
        compiled = lucid.compile(_Indices(op))
        with warnings.catch_warnings():
            warnings.simplefilter("error", CompileFallbackWarning)
            got, got_idx = compiled(x)
    assert not compiled.cache_info()["eager_only"]
    _same_bits(got.numpy(), want.numpy())
    np.testing.assert_array_equal(got_idx.numpy(), want_idx.numpy())

    w = lucid.tensor(_weights(tuple(want.shape)), device=device_gpu_only)
    s = lucid.ones(1, device=device_gpu_only)

    eager = _Weighted(op, x, w)
    eager(s).sum().backward()
    assert eager.p.grad is not None

    model = _Weighted(op, x, w)
    step = make_step(model, lambda out, _t: out.sum())
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        step(s, s).backward()
    assert not step.eager_only
    assert model.p.grad is not None
    np.testing.assert_array_equal(model.p.grad.numpy(), eager.p.grad.numpy())


def _dilated_seed_mask(seed: np.ndarray, block: int) -> np.ndarray:
    """``seed`` with every set element spread over a ``block`` square, cut at the border."""
    h, w = seed.shape[2:]
    pad = block // 2
    out = np.zeros_like(seed)
    for i, j in itertools.product(range(h), range(w)):
        window = seed[:, :, max(i - pad, 0) : i - pad + block, max(j - pad, 0) : j - pad + block]
        out[:, :, i, j] = window.max(axis=(2, 3))
    return out


@pytest.mark.parametrize("block", [1, 2, 3, 4, 5, 7])
def test_drop_block_spreads_its_seed_over_the_block(block: int, device: str) -> None:
    from lucid._C import engine as _C_engine
    from lucid._dispatch import _unwrap, _wrap

    h, w, p = 9, 8, 0.2
    x = lucid.ones(2, 3, h, w, device=device)

    def run(size: int, rate: float) -> np.ndarray:
        gen = _C_engine.Generator(7)
        return _wrap(_C_engine.nn.drop_block(_unwrap(x), size, rate, 0.0, gen)).numpy()

    # A block of one is the seed itself, drawn with the probability the block of
    # ``block`` draws its seed with.
    gamma = p * (h * w) / (block * block) / ((h - block + 1) * (w - block + 1))
    seed = (run(1, gamma) == 0).astype(np.float32)
    want = (1.0 - _dilated_seed_mask(seed, block)) * np.float32(1.0 / (1.0 - p))
    np.testing.assert_allclose(run(block, p), want, rtol=1e-7, atol=0)
    assert seed.any(), "the draw must drop something, or nothing was checked"


def test_a_window_that_holds_no_element(device: str) -> None:
    # Nine inputs, padding 1, taps ten apart: both taps of the one window miss.
    x = lucid.arange(9.0, device=device).reshape(1, 1, 9).requires_grad_(True)
    y, idx = F.max_pool1d(x, 2, 1, 1, 10, return_indices=True)
    assert y.tolist() == [[[float("-inf")]]]
    assert idx.tolist() == [[[-1]]]
    y.sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [[[0.0] * 9]]


def test_a_window_that_holds_no_element_when_compiled(device_gpu_only: str) -> None:
    x = lucid.arange(9.0, device=device_gpu_only).reshape(1, 1, 9)
    with lucid.no_grad():
        y, idx = lucid.compile(
            _Indices(lambda t: F.max_pool1d(t, 2, 1, 1, 10, return_indices=True))
        )(x)
    assert y.tolist() == [[[float("-inf")]]]
    assert idx.tolist() == [[[-1]]]


def test_int64_values_keep_every_bit() -> None:
    top = 2**62
    x = lucid.tensor([[[top, top + 1, top + 2, top + 3, top + 4]]], dtype=lucid.int64)
    y, idx = F.max_pool1d(x, 2, 1, dilation=2, return_indices=True)
    assert y.tolist() == [[[top + 2, top + 3, top + 4]]]
    assert idx.tolist() == [[[2, 3, 4]]]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_an_empty_batch_pools_to_nothing(n: int, device: str) -> None:
    x = lucid.zeros((0, 2) + (5,) * n, device=device)
    y, idx = _MAX[n](x, 2, 1, dilation=2, return_indices=True)
    assert tuple(y.shape) == tuple(idx.shape) == (0, 2) + (3,) * n


def test_the_engine_refuses_the_call_it_cannot_trace(device_gpu_only: str) -> None:
    from lucid._C import engine as _C_engine
    from lucid._dispatch import _unwrap
    from lucid.compile import _tracing

    x = lucid.ones(1, 1, 8, device=device_gpu_only)
    with _tracing(), pytest.raises(NotImplementedError, match="traced"):
        _C_engine.nn.max_pool_with_indices(_unwrap(x), [2], [1], [0], [2], False)
