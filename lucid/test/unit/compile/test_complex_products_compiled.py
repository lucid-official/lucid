"""Compiled complex matmul, outer, inner and mean, and diagonal's signed zeros (LCD-1281, 1295)."""

from collections.abc import Callable

import numpy as np
import pytest

import lucid

_INF, _NAN = float("inf"), float("nan")
_LANES = [_INF, -_INF, _NAN, 0.0, -0.0, 1.0, -2.0]
_SPECIAL = np.array([complex(r, i) for r in _LANES for i in _LANES], dtype=np.complex64)


def _operand(shape: tuple[int, ...], rng: np.random.Generator, device: str) -> lucid.Tensor:
    x = np.array(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), dtype=np.complex64)
    picked = rng.random(shape) < rng.choice([0.6, 0.1, 0.0])
    x[picked] = _SPECIAL[rng.integers(0, len(_SPECIAL), int(np.sum(picked)))]
    return lucid.tensor(x, device=device)


def _assert_as_eager(got: lucid.Tensor, want: lucid.Tensor) -> None:
    for part in ("real", "imag"):
        g = np.atleast_1d(getattr(got.numpy(), part))
        w = np.atleast_1d(getattr(want.numpy(), part))
        np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-4)
        zero = (g == 0) & (w == 0)
        np.testing.assert_array_equal(np.signbit(g[zero]), np.signbit(w[zero]))


_PRODUCTS: list[tuple[str, Callable[..., lucid.Tensor], list[tuple[int, ...]]]] = [
    ("matmul", lambda a, b: a @ b, [(2, 3), (3, 4)]),
    ("matmul-batch", lambda a, b: a @ b, [(2, 1, 3, 4), (1, 5, 4, 2)]),
    ("outer", lambda a, b: lucid.linalg.outer(a, b), [(3,), (4,)]),
    ("inner", lambda a, b: lucid.linalg.inner(a, b), [(3, 4), (5, 4)]),
    ("inner-batch", lambda a, b: lucid.linalg.inner(a, b), [(2, 3, 4), (5, 4)]),
    ("inner-one-term", lambda a, b: lucid.linalg.inner(a, b), [(3, 1), (2, 1)]),
    ("mean", lambda a: a.mean(), [(7,)]),
    ("mean-dims", lambda a: a.mean((0, 2)), [(3, 5, 4)]),
    ("diagonal", lambda a: lucid.diagonal(a), [(2, 3, 4)]),
]


@pytest.mark.parametrize(
    ("fn", "shapes"),
    [case[1:] for case in _PRODUCTS],
    ids=[case[0] for case in _PRODUCTS],
)
def test_complex_product_compiles_and_answers_as_eager(
    fn: Callable[..., lucid.Tensor], shapes: list[tuple[int, ...]], device_gpu_only: str
) -> None:
    compiled = lucid.compile(fn)
    rng = np.random.default_rng(0)
    for _ in range(30):
        args = [_operand(shape, rng, device_gpu_only) for shape in shapes]
        _assert_as_eager(compiled(*args), fn(*args))
    assert not compiled.cache_info()["eager_only"]


@pytest.mark.parametrize(
    "shapes", [[(1, 4), (4, 3)], [(3, 4), (4, 1)]], ids=["one-row", "one-column"]
)
def test_vector_shaped_complex_product_runs_eagerly(
    shapes: list[tuple[int, ...]], device_gpu_only: str
) -> None:
    compiled = lucid.compile(lambda a, b: a @ b)
    rng = np.random.default_rng(1)
    args = [_operand(shape, rng, device_gpu_only) for shape in shapes]
    _assert_as_eager(compiled(*args), args[0] @ args[1])
    assert compiled.cache_info()["eager_only"]


@pytest.mark.parametrize(
    "shapes",
    [[(4,), (4,)], [(3, 4), (4,)], [(4,), (3, 4)], [(1, 4), (3, 4)]],
    ids=["vectors", "matrix-vector", "vector-matrix", "one-row"],
)
def test_vector_shaped_complex_inner_compiles_and_answers_as_eager(
    shapes: list[tuple[int, ...]], device_gpu_only: str
) -> None:
    compiled = lucid.compile(lambda a, b: lucid.linalg.inner(a, b))
    rng = np.random.default_rng(2)
    for _ in range(30):
        args = [_operand(shape, rng, device_gpu_only) for shape in shapes]
        _assert_as_eager(compiled(*args), lucid.linalg.inner(*args))
    assert not compiled.cache_info()["eager_only"]


def test_compiled_diagonal_keeps_a_negative_zero(device_gpu_only: str) -> None:
    x = lucid.tensor([[-0.0, 1.0], [2.0, -0.0]], device=device_gpu_only)
    compiled = lucid.compile(lambda a: lucid.diagonal(a))
    assert np.signbit(compiled(x).numpy()).all()
    assert not compiled.cache_info()["eager_only"]
