"""The forms of the complex64 matrix product on Metal (``backend/gpu/ComplexMatmul.h``, LCD-1287).

MLX's three real products answer most shapes; a batch of small matrices and large matrices take
the textbook sum of four.  The finite values are the CPU's either way, and an infinity shows
which form ran: the textbook sum keeps the infinite imaginary part that three products lose.
"""

from collections.abc import Callable

import numpy as np
import pytest

import lucid

_INF = float("inf")


def _operand(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = rng.standard_normal((2, *shape)).astype(np.float32)
    return (parts[0] + 1j * parts[1]).astype(np.complex64)


def _both(fn: Callable[..., lucid.Tensor], *arrays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cpu, metal = (fn(*(lucid.tensor(x, device=d) for x in arrays)) for d in ("cpu", "metal"))
    assert metal.device.type == "metal" and metal.dtype == lucid.complex64
    return cpu.numpy(), metal.numpy()


def _assert_close(got: np.ndarray, want: np.ndarray, terms: int) -> None:
    # Against the largest value: a sum of ``terms`` products rounds at the size of its terms.
    assert got.shape == want.shape
    assert np.abs(got - want).max() <= 4e-7 * terms**0.5 * max(np.abs(want).max(), 1.0)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ((32, 2, 2), (32, 2, 2)),
        ((40, 3, 5), (40, 5, 4)),
        ((64, 8, 8), (8, 8)),
        ((8, 8), (64, 8, 8)),
        ((4, 8, 3, 3), (4, 8, 3, 3)),
        ((33, 32, 32), (33, 32, 32)),
        ((32, 4, 1), (32, 1, 4)),
        # ``matmul`` broadcasts the batches before the backend, so this is a batch of 1024.
        ((32, 1, 4, 4), (1, 32, 4, 4)),
        # Just outside the batched range: a batch of 31, a side of 33.
        ((31, 4, 4), (31, 4, 4)),
        ((32, 33, 33), (32, 33, 33)),
    ],
    ids=str,
)
def test_batched_complex_matmul_is_the_cpus(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    want, got = _both(lucid.matmul, _operand(a, 0), _operand(b, 1))
    _assert_close(got, want, a[-1])


def test_batched_complex_matmul_of_transposed_and_strided_operands() -> None:
    a, b = _operand((40, 6, 4), 0), _operand((80, 6, 5), 1)
    want, got = _both(lambda x, y: x.mT @ y[::2], a, b)
    _assert_close(got, want, 6)


@pytest.mark.parametrize(
    ("a", "b"),
    [((768, 768), (768, 768)), ((2, 768, 800), (2, 800, 768)), ((769, 800), (800, 771))],
    ids=str,
)
def test_large_complex_matmul_is_the_cpus(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    want, got = _both(lucid.matmul, _operand(a, 0), _operand(b, 1))
    _assert_close(got, want, a[-1])


def test_large_complex_contractions_are_the_cpus() -> None:
    a, b = _operand((24, 32, 800), 0), _operand((800, 32, 24), 1)
    want, got = _both(lambda x, y: lucid.tensordot(x, y, dims=1), a, b)
    _assert_close(got, want, 800)
    want, got = _both(lucid.linalg.inner, _operand((2, 400, 800), 2), _operand((768, 800), 3))
    _assert_close(got, want, 800)


def test_batched_complex_matrix_power_and_gradient_are_the_cpus() -> None:
    a = _operand((40, 4, 4), 0) / 4
    want, got = _both(lambda x: lucid.linalg.matrix_power(x, 3), a)
    _assert_close(got, want, 16)

    def gradient(x: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
        leaf = x.detach().requires_grad_(True)
        (leaf @ y).abs().sum().backward()
        assert leaf.grad is not None
        return leaf.grad

    want, got = _both(gradient, a, _operand((40, 4, 4), 1))
    _assert_close(got, want, 16)


@pytest.mark.parametrize("batch", [(32, 2, 2), (2, 768, 768)], ids=["batched", "large"])
def test_complex_matmul_at_an_infinity_takes_the_textbook_sum(batch: tuple[int, ...]) -> None:
    a = np.zeros(batch, dtype=np.complex64)
    b = np.zeros(batch, dtype=np.complex64)
    a[..., 0, 0] = _INF
    b[..., 0, 0] = 1 + 1j
    cpu, metal = _both(lucid.matmul, a, b)
    # Part by part: a complex comparison takes any value with a NaN part for any other.
    for got in (cpu, metal):
        assert np.all(got[..., 0, 0].real == _INF) and np.all(got[..., 0, 0].imag == _INF)
