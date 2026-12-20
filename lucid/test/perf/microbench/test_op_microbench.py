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
class TestLargeReductionMicrobench:
    """Reductions big enough to be split over the cores (LCD-1142).

    The CPU kernels ran on one core, so a 16M-element ``sum`` moved ~100 GB/s where the
    reference moved ~250, and ``argmax`` along a strided axis walked one element per cache
    line.  They now hand fixed-size tiles and blocks to ``cpu::parallel_for`` above about
    half a million elements, and the strided arg-extreme sweeps whole rows with a running
    best and index.  Each case returns a scalar or a short vector so the timed call does
    not include copying a result out.

    The ceilings are hand-set from the Mac Studio targets with room for a slower or
    busier host, so they guard against falling back to the serial kernels rather than
    against small drifts; re-record them with ``tools/record_perf_ceilings.py`` once CI
    history exists.
    """

    @staticmethod
    def _matrix(shape: tuple[int, ...], device: str):
        data = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
        return lucid.tensor(data, device=device)

    def test_sum_4096x4096(self, bench, device: str) -> None:
        a = self._matrix((4096, 4096), device)
        bench(lambda: lucid.sum(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"sum_4096x4096_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_sum_dim0_4096x4096(self, bench, device: str) -> None:
        a = self._matrix((4096, 4096), device)
        bench(lambda: lucid.sum(a, dim=0))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"sum_dim0_4096x4096_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_mean_last_64x512x768(self, bench, device: str) -> None:
        a = self._matrix((64, 512, 768), device)
        bench(lambda: lucid.mean(a, dim=-1))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"mean_last_64x512x768_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_argmax_dim0_4096x4096(self, bench, device: str) -> None:
        a = self._matrix((4096, 4096), device)
        bench(lambda: lucid.argmax(a, dim=0))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"argmax_dim0_4096x4096_{device}", bench.last_elapsed, _THRESHOLDS)

    def test_var_1024x1024(self, bench, device: str) -> None:
        a = self._matrix((1024, 1024), device)
        bench(lambda: lucid.var(a))
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(f"var_1024x1024_{device}", bench.last_elapsed, _THRESHOLDS)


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


@pytest.mark.perf
class TestMetalConvPoolBackwardMicrobench:
    """The ResNet-18 backward layers that cost Metal its training step (LCD-1141), batch 16.

    On the Mac Studio the stem's weight gradient took 11.4 ms (the reference 2.3), a 3x3
    body layer 2.8 (0.76), a 1x1 stride-2 projection 0.91 (0.24), and the overlapping
    3x3 stride-2 max pool's backward 12.1 (1.65): MLX's own convolution reduces the whole
    batch in a few threadgroups, and the pool scattered with atomics.  Each ceiling sits
    below the time before that change, so it fails if the old formulation comes back.
    Backward only, through ``autograd.grad`` for just the gradient that is timed (a
    ``.backward()`` would also compute the input gradient and accumulate into the leaves);
    the forward is evaluated, and one backward run, beforehand.
    """

    def _weight_grad(self, bench, device, name, x_shape, w_shape, stride, padding):
        from lucid.nn.functional import conv2d

        rng = np.random.default_rng(0)
        x = lucid.tensor(rng.standard_normal(x_shape).astype(np.float32), device=device)
        w = lucid.tensor(
            rng.standard_normal(w_shape).astype(np.float32), device=device, requires_grad=True
        )
        y = conv2d(x, w, None, stride, padding)
        seed = lucid.tensor(rng.standard_normal(tuple(y.shape)).astype(np.float32), device=device)
        y[0, 0, 0, 0].item()

        def step():
            (dw,) = lucid.autograd.grad(y, [w], grad_outputs=seed, retain_graph=True)
            return dw

        step()  # the first call compiles the kernels; the timed ones should not
        bench(step)

    def test_conv2d_weight_grad_stem_16x3x224x224(self, bench, device_gpu_only: str) -> None:
        device = device_gpu_only
        self._weight_grad(bench, device, (16, 3, 224, 224), (64, 3, 7, 7), 2, 3)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(
                f"conv2d_weight_grad_stem_16x3x224x224_{device}", bench.last_elapsed, _THRESHOLDS
            )

    def test_conv2d_weight_grad_3x3_16x64x56x56(self, bench, device_gpu_only: str) -> None:
        device = device_gpu_only
        self._weight_grad(bench, device, (16, 64, 56, 56), (64, 64, 3, 3), 1, 1)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(
                f"conv2d_weight_grad_3x3_16x64x56x56_{device}", bench.last_elapsed, _THRESHOLDS
            )

    def test_conv2d_weight_grad_1x1s2_16x64x56x56(self, bench, device_gpu_only: str) -> None:
        device = device_gpu_only
        self._weight_grad(bench, device, (16, 64, 56, 56), (128, 64, 1, 1), 2, 0)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(
                f"conv2d_weight_grad_1x1s2_16x64x56x56_{device}", bench.last_elapsed, _THRESHOLDS
            )

    def test_max_pool2d_backward_16x64x112x112(self, bench, device_gpu_only: str) -> None:
        from lucid.nn.functional import max_pool2d

        device = device_gpu_only

        rng = np.random.default_rng(0)
        x = lucid.tensor(
            rng.standard_normal((16, 64, 112, 112)).astype(np.float32),
            device=device_gpu_only,
            requires_grad=True,
        )
        y = max_pool2d(x, 3, 2, 1)
        seed = lucid.tensor(
            rng.standard_normal(tuple(y.shape)).astype(np.float32), device=device_gpu_only
        )
        y[0, 0, 0, 0].item()

        def step():
            (dx,) = lucid.autograd.grad(y, [x], grad_outputs=seed, retain_graph=True)
            return dx

        step()  # the first call compiles the kernels; the timed ones should not
        bench(step)
        if hasattr(bench, "last_elapsed"):
            assert_no_regression(
                f"max_pool2d_backward_16x64x112x112_{device}", bench.last_elapsed, _THRESHOLDS
            )
