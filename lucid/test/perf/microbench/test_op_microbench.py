"""Microbenchmarks — per-op timing on a fixed shape.

These tests are tagged ``@pytest.mark.perf`` so the default fast tier
skips them.  Run explicitly with::

    python3 -m pytest lucid/test/perf/ -m perf

When ``pytest-benchmark`` is installed each test reports min / mean /
stddev; otherwise the ``bench`` fixture falls back to a one-shot
``time.perf_counter`` so the suite still runs end-to-end.

A golden ``_thresholds.json`` next to this file pins the upper bound
each timing must stay under (with a 25 % tolerance applied).  Tests
without an entry simply record their timing without asserting a
limit — useful while a baseline is being established.
"""

from pathlib import Path

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.perf import assert_no_regression, load_thresholds

_THRESHOLDS = load_thresholds(Path(__file__).parent)


@pytest.mark.perf
class TestArithMicrobench:
    def test_add_2048(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((2048,)).astype(np.float32), device=device)
        b = lucid.tensor(np.random.standard_normal((2048,)).astype(np.float32), device=device)
        bench(lambda: a + b)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"add_2048_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_mul_2048(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((2048,)).astype(np.float32), device=device)
        b = lucid.tensor(np.random.standard_normal((2048,)).astype(np.float32), device=device)
        bench(lambda: a * b)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"mul_2048_{device}", bench.last_elapsed, _THRESHOLDS)


@pytest.mark.perf
class TestMatmulMicrobench:
    def test_matmul_64x64(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((64, 64)).astype(np.float32), device=device)
        b = lucid.tensor(np.random.standard_normal((64, 64)).astype(np.float32), device=device)
        bench(lambda: a @ b)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"matmul_64x64_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_matmul_256x256(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((256, 256)).astype(np.float32), device=device)
        b = lucid.tensor(np.random.standard_normal((256, 256)).astype(np.float32), device=device)
        bench(lambda: a @ b)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"matmul_256x256_{device}", bench.last_elapsed, _THRESHOLDS)


@pytest.mark.perf
class TestReductionMicrobench:
    def test_sum_4096(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((4096,)).astype(np.float32), device=device)
        bench(lambda: lucid.sum(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"sum_4096_{device}", bench.last_elapsed, _THRESHOLDS)


@pytest.mark.perf
class TestActivationMicrobench:
    def test_softmax_1024(self, bench, device: str) -> None:
        from lucid.nn.functional import softmax

        a = lucid.tensor(np.random.standard_normal((32, 1024)).astype(np.float32), device=device)
        bench(lambda: softmax(a, dim=-1))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"softmax_1024_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_tanh_1m(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((1_048_576,)).astype(np.float32), device=device)
        bench(lambda: lucid.tanh(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"tanh_1m_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_gelu_tanh_1m(self, bench, device: str) -> None:
        from lucid.nn.functional import gelu

        a = lucid.tensor(np.random.standard_normal((1_048_576,)).astype(np.float32), device=device)
        bench(lambda: gelu(a, approximate="tanh"))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"gelu_tanh_1m_{device}", bench.last_elapsed, _THRESHOLDS)


@pytest.mark.perf
class TestSortMicrobench:
    def test_argsort_100k(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((100_000,)).astype(np.float32), device=device)
        bench(lambda: lucid.argsort(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"argsort_100k_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_unique_100k(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((100_000,)).astype(np.float32), device=device)
        bench(lambda: lucid.unique(a, return_inverse=True, return_counts=True))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"unique_100k_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_argsort_16384x64_int64(self, bench, device: str) -> None:
        rng = np.random.default_rng(0)
        a = lucid.tensor(
            rng.integers(-10_000, 10_000, size=(16_384, 64), dtype=np.int64), device=device
        )
        bench(lambda: lucid.argsort(a, dim=-1))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(
                f"argsort_16384x64_int64_{device}", bench.last_elapsed, _THRESHOLDS
            )


@pytest.mark.perf
class TestFftAndSignalMicrobench:
    def test_roll_256x4096(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((256, 4096)).astype(np.float32), device=device)
        bench(lambda: lucid.roll(a, shifts=(100, 1000), dims=(0, 1)))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"roll_256x4096_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_fftshift_256x4096(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((256, 4096)).astype(np.float32), device=device)
        bench(lambda: lucid.fft.fftshift(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"fftshift_256x4096_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_fft_64(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((64,)).astype(np.float32), device=device)
        bench(lambda: lucid.fft.fft(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"fft_64_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_fft_256x4096(self, bench, device: str) -> None:
        a = lucid.tensor(np.random.standard_normal((256, 4096)).astype(np.float32), device=device)
        bench(lambda: lucid.fft.fft(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"fft_256x4096_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_ifft_256x4096(self, bench, device: str) -> None:
        a = lucid.fft.fft(
            lucid.tensor(np.random.standard_normal((256, 4096)).astype(np.float32), device=device)
        )
        bench(lambda: lucid.fft.ifft(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"ifft_256x4096_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_kaiser_64(self, bench, device: str) -> None:
        from lucid.signal import windows

        bench(lambda: windows.kaiser(64, device=device))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"kaiser_64_{device}", bench.last_elapsed, _THRESHOLDS)


@pytest.mark.perf
class TestBatchNormMicrobench:
    """Training BatchNorm at the size of a ResNet-50 stage, batch 32 (LCD-1140).

    The CPU backward was a serial scalar loop, 6.0 ms here where the reference needed
    0.6; channels now run in parallel through vDSP.  The ceiling is the backward alone,
    taken through ``autograd.grad`` so each call is one backward and nothing else (a
    ``.backward()`` would also accumulate into the leaves).  The forward is timed
    without one: it moves with the same cores, and its history is what a ceiling is
    recorded from.  Both return a corner of their result rather than the tensor, so the
    timed call does not include a sum over 6.4M elements.
    """

    _SHAPE = (32, 64, 56, 56)

    def _operands(self, device: str):
        rng = np.random.default_rng(0)
        x = lucid.tensor(
            rng.standard_normal(self._SHAPE).astype(np.float32), device=device, requires_grad=True
        )
        gamma = lucid.tensor(rng.standard_normal(64).astype(np.float32), device=device)
        beta = lucid.tensor(rng.standard_normal(64).astype(np.float32), device=device)
        gamma.requires_grad = True
        beta.requires_grad = True
        return x, gamma, beta

    def test_batch_norm_forward_32x64x56x56(self, bench, device: str) -> None:
        from lucid.nn.functional import batch_norm

        x, gamma, beta = self._operands(device)
        bench(lambda: batch_norm(x, None, None, gamma, beta, training=True)[0, 0, 0, 0])

    def test_batch_norm_backward_32x64x56x56(self, bench, device: str) -> None:
        from lucid.nn.functional import batch_norm

        x, gamma, beta = self._operands(device)
        y = batch_norm(x, None, None, gamma, beta, training=True)
        seed = lucid.tensor(
            np.random.default_rng(1).standard_normal(self._SHAPE).astype(np.float32), device=device
        )

        def step():
            dx, dgamma, dbeta = lucid.autograd.grad(
                y, [x, gamma, beta], grad_outputs=seed, retain_graph=True
            )
            return dx[0, 0, 0, 0], dgamma, dbeta

        bench(step)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(
                f"batch_norm_backward_32x64x56x56_{device}", bench.last_elapsed, _THRESHOLDS
            )
