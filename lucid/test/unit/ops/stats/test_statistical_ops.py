"""Statistics-flavored ops: quantile / cov / corrcoef / cdist /
histogram* / multinomial / poisson."""

from types import ModuleType

import numpy as np
import pytest

import lucid
from lucid._C import engine as _C_engine


class TestQuantile:
    def test_median(self, device: str) -> None:
        t = lucid.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=device)
        out = lucid.quantile(t, 0.5).item()
        assert abs(out - 3.0) < 1e-6

    def test_p25(self, device: str) -> None:
        t = lucid.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=device)
        out = lucid.quantile(t, 0.25).item()
        assert abs(out - 2.0) < 1e-6

    def test_with_dim(self, device: str) -> None:
        # quantile along a dim builds index tensors internally; those must land
        # on the input's device (regression: the metal path previously crashed
        # with bad_variant_access from a CPU index against a metal tensor).
        t = lucid.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
        out = lucid.quantile(t, 0.5, dim=1)
        assert out.shape == (2,)
        np.testing.assert_allclose(out.numpy(), [2.0, 5.0], atol=1e-6)

    def test_with_dim_all_nan(self, device: str) -> None:
        t = lucid.full((2, 3), float("nan"), device=device)
        out = lucid.quantile(t, 0.5, dim=1)
        assert out.shape == (2,)
        assert bool(lucid.isnan(out).all().item())


class TestCov:
    def test_basic(self, device: str) -> None:
        # Two-row matrix: (3, 4) — covariance is a 3×3 matrix.
        x = lucid.tensor(
            [[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], [0.0, 1.0, 0.0, 1.0]], device=device
        )
        out = lucid.cov(x).numpy()
        # Variances on the diagonal must be non-negative.
        assert np.all(np.diag(out) >= 0)

    @pytest.mark.parametrize("width", ["int8", "int16", "int32", "int64"])
    def test_correction_from_an_integer_tensor_is_the_integer(
        self, device: str, width: str
    ) -> None:
        """``200 - correction`` ran in the tensor's width: ``200 - int8(1)`` wrapped to -57, and the
        covariance of ``0..199`` came out 199x too large (666650 instead of 3350)."""
        x = lucid.arange(200, dtype=lucid.float32, device=device)
        correction = lucid.tensor(1, dtype=getattr(lucid, width), device=device)
        out = lucid.cov(x, correction=correction)
        assert out.item() == pytest.approx(3350.0)
        assert out.item() == lucid.cov(x, correction=1).item()

    def test_correction_takes_an_integer_only(self, device: str) -> None:
        x = lucid.arange(20, dtype=lucid.float32, device=device)
        for bad in (
            True,
            1.0,
            lucid.tensor(1.0, device=device),
            lucid.tensor([1, 1], device=device),
        ):
            with pytest.raises(TypeError, match="correction"):
                lucid.cov(x, correction=bad)


class TestCorrcoef:
    def test_perfect_positive(self, device: str) -> None:
        # Two perfectly-correlated rows.
        x = lucid.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]], device=device)
        out = lucid.corrcoef(x).numpy()
        assert abs(out[0, 1] - 1.0) < 1e-3


class TestCdist:
    def test_l2(self, device: str) -> None:
        a = lucid.tensor([[0.0, 0.0]], device=device)
        b = lucid.tensor([[3.0, 4.0]], device=device)
        out = lucid.cdist(a, b).item()
        assert abs(out - 5.0) < 1e-4


class TestBincount:
    def test_basic(self, device: str) -> None:
        t = lucid.tensor([0, 1, 1, 2, 2, 2, 3], dtype=lucid.int64, device=device)
        out = lucid.bincount(t).numpy()
        np.testing.assert_array_equal(out, [1, 2, 3, 1])

    @pytest.mark.parametrize("width", ["int8", "int16", "int32", "int64"])
    def test_minlength_from_an_integer_tensor_does_not_wrap(self, device: str, width: str) -> None:
        # The largest value + 1 (151) beside an ``int8`` minlength (100): the comparison ran in
        # ``int8``, where 151 wraps to -105, and the output was cut to the wrong length.
        t = lucid.tensor([0, 150, 150], dtype=lucid.int64, device=device)
        minlength = lucid.tensor(100, dtype=getattr(lucid, width), device=device)
        out = lucid.bincount(t, minlength=minlength)
        assert out.shape == (151,)
        assert out[150].item() == 2

    def test_minlength_takes_an_integer_only(self, device: str) -> None:
        t = lucid.tensor([0, 1], dtype=lucid.int64, device=device)
        for bad in (True, 2.0, lucid.tensor(2.0, device=device)):
            with pytest.raises(TypeError, match="minlength"):
                lucid.bincount(t, minlength=bad)


class TestHistogram:
    # ``lucid.histogram`` has a known parameter-shadowing issue when
    # ``range=(lo, hi)`` is passed positionally — work around by
    # passing explicit bin edges via the ``bins`` argument.

    def test_basic(self, device: str) -> None:
        t = lucid.tensor([0.5, 1.5, 1.5, 2.5], device=device)
        counts, edges = lucid.histogram(t, bins=[0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(counts.numpy().astype(np.int32), [1, 2, 1])

    def test_density(self, device: str) -> None:
        t = lucid.tensor([0.5, 1.5, 2.5, 0.5], device=device)
        counts, edges = lucid.histogram(t, bins=[0.0, 1.0, 2.0, 3.0], density=True)
        bw = edges[1].item() - edges[0].item()
        assert abs(counts.sum().item() * bw - 1.0) < 1e-5


class TestHistogram2d:
    def test_basic(self, device: str) -> None:
        x = lucid.tensor([0.0, 1.0, 1.0, 2.0], device=device)
        y = lucid.tensor([0.0, 0.0, 1.0, 1.0], device=device)
        counts, xe, ye = lucid.histogram2d(x, y, bins=2, range=((0.0, 2.0), (0.0, 1.0)))
        assert counts.shape == (2, 2)
        assert xe.shape == (3,)
        assert ye.shape == (3,)

    def test_bins_from_integer_tensors(self, device: str) -> None:
        x = lucid.tensor([0.0, 1.0, 1.0, 2.0], device=device)
        y = lucid.tensor([0.0, 0.0, 1.0, 1.0], device=device)
        three = lucid.tensor(3, dtype=lucid.int8, device=device)
        counts, _, _ = lucid.histogram2d(x, y, bins=three)
        assert counts.shape == (3, 3)
        counts, _, _ = lucid.histogram2d(x, y, bins=(three, lucid.tensor(2, device=device)))
        assert counts.shape == (3, 2)


class TestHistogramdd:
    def test_3d(self, device: str) -> None:
        np.random.seed(0)
        data_np = np.random.uniform(-1.0, 1.0, size=(50, 3)).astype(np.float32)
        data = lucid.tensor(data_np.copy(), device=device)
        counts, edges = lucid.histogramdd(data, bins=3)
        assert counts.shape == (3, 3, 3)
        assert int(counts.sum().item()) == 50

    @pytest.mark.parametrize("width", ["int8", "int64"])
    def test_bins_from_an_integer_tensor(self, device: str, width: str) -> None:
        """A 0-d tensor ``bins`` is one count for every axis, as the reference reads it; it used to
        be iterated (``TypeError: iteration over a 0-d tensor``)."""
        data = lucid.rand(50, 3, device=device)
        bins = lucid.tensor(4, dtype=getattr(lucid, width), device=device)
        counts, edges = lucid.histogramdd(data, bins=bins)
        assert counts.shape == (4, 4, 4)
        assert [e.shape for e in edges] == [(5,)] * 3

    def test_per_axis_bins_may_be_integer_tensors(self, device: str) -> None:
        data = lucid.rand(50, 2, device=device)
        two = lucid.tensor(2, dtype=lucid.int8, device=device)
        counts, _ = lucid.histogramdd(data, bins=[two, 3])
        assert counts.shape == (2, 3)

    def test_bins_take_integers_only(self, device: str) -> None:
        data = lucid.rand(50, 2, device=device)
        for bad in (True, 3.0, lucid.tensor([3, 3], device=device)):
            with pytest.raises(TypeError, match="bins"):
                lucid.histogramdd(data, bins=bad)


class TestMultinomial:
    def test_shape(self, device: str) -> None:
        probs = lucid.tensor([0.2, 0.3, 0.5], device=device)
        out = lucid.multinomial(probs, num_samples=10, replacement=True)
        assert out.shape == (10,)
        arr = out.numpy()
        assert (arr >= 0).all() and (arr < 3).all()

    def test_stays_on_the_input_device_as_int64(self, device: str) -> None:
        for replacement in (True, False):
            probs = lucid.tensor([[1.0, 2.0, 3.0]] * 2, device=device)
            out = lucid.multinomial(probs, 2, replacement)
            assert out.shape == (2, 2)
            assert out.dtype == lucid.int64 and out.device == device

    @pytest.mark.parametrize("replacement", [True, False])
    def test_draws_follow_the_generator(self, device: str, replacement: bool) -> None:
        # Draws came from the host's own random module, which ignored both
        # the generator and manual_seed.
        probs = lucid.tensor([[0.1, 0.2, 0.7], [0.5, 0.25, 0.25]], device=device)

        def draw(seed: int) -> list[list[int]]:
            gen = lucid.Generator(seed=seed)
            return lucid.multinomial(probs, 3, replacement, generator=gen).tolist()

        assert draw(7) == draw(7)
        lucid.manual_seed(3)
        first = lucid.multinomial(probs, 3, replacement).tolist()
        lucid.manual_seed(3)
        assert lucid.multinomial(probs, 3, replacement).tolist() == first

    def test_frequencies_follow_the_weights(self, device: str) -> None:
        lucid.manual_seed(0)
        probs = lucid.tensor([1.0, 0.0, 3.0], device=device)
        arr = lucid.multinomial(probs, 4000, replacement=True).numpy()
        assert (arr != 1).all()  # a zero weight is never drawn
        assert abs((arr == 2).mean() - 0.75) < 0.03

    def test_without_replacement_draws_distinct_positive_categories(self, device: str) -> None:
        lucid.manual_seed(0)
        probs = lucid.tensor([[1.0, 0.0, 2.0, 3.0]] * 2000, device=device)
        rows = lucid.multinomial(probs, 3).tolist()
        assert all(sorted(row) == [0, 2, 3] for row in rows)
        # The first pick is an ordinary draw: category 3 holds half the weight.
        assert abs(sum(row[0] == 3 for row in rows) / len(rows) - 0.5) < 0.05

    def test_invalid_requests_raise(self, device: str) -> None:
        with pytest.raises(ValueError, match="without replacement"):
            lucid.multinomial(lucid.tensor([1.0, 0.0, 1.0], device=device), 3)
        with pytest.raises(ValueError, match="non-negative"):
            lucid.multinomial(lucid.tensor([1.0, -1.0], device=device), 1, True)
        with pytest.raises(ValueError, match="positive weight"):
            lucid.multinomial(lucid.tensor([0.0, 0.0], device=device), 1, True)

    @pytest.mark.parametrize("num_samples", [0, -1, 3])
    def test_a_count_out_of_range_is_an_invalid_argument(
        self, device: str, num_samples: int
    ) -> None:
        """The reference raises ``RuntimeError``; the engine's class is both that and ``ValueError``."""
        probs = lucid.tensor([0.2, 0.8], device=device)
        with pytest.raises(_C_engine.InvalidArgument) as caught:
            lucid.multinomial(probs, num_samples)
        assert isinstance(caught.value, (RuntimeError, ValueError))

    @pytest.mark.parity
    @pytest.mark.parametrize("num_samples", [0, 3])
    def test_a_count_out_of_range_matches_reference(
        self, ref: ModuleType, num_samples: int
    ) -> None:
        with pytest.raises(RuntimeError):
            ref.multinomial(ref.tensor([0.2, 0.8]), num_samples)
        with pytest.raises(RuntimeError):
            lucid.multinomial(lucid.tensor([0.2, 0.8]), num_samples)

    @pytest.mark.parametrize("dtype_name", ["int8", "int16", "int32", "int64"])
    @pytest.mark.parametrize("replacement", [False, True])
    def test_integer_tensor_num_samples_does_not_wrap(
        self, device: str, dtype_name: str, replacement: bool
    ) -> None:
        """All 4 signed integer tensor widths work when k=200 exceeds int8 range (LCD-1121)."""
        mod: ModuleType = lucid
        dtype = getattr(lucid, dtype_name)
        weights = lucid.ones(200, device=device)
        for num in (
            lucid.tensor(5, dtype=dtype, device=device),
            lucid.tensor([5], dtype=dtype, device=device),
            getattr(np, dtype_name)(5),
        ):
            out = mod.multinomial(weights, num, replacement=replacement)
            assert out.shape == (5,)
            assert out.dtype == lucid.int64
            assert out.device == device
            method_out = getattr(weights, "multinomial")(num, replacement=replacement)
            assert method_out.shape == (5,)
            assert method_out.dtype == lucid.int64
            assert method_out.device == device

    def test_non_integer_num_samples_refusals(self, device: str) -> None:
        """Bool tensor raises InvalidArgument; float/bool/complex/empty/multi-elem raise TypeError."""
        mod: ModuleType = lucid
        weights = lucid.ones(10, device=device)
        with pytest.raises(_C_engine.InvalidArgument):
            mod.multinomial(weights, lucid.tensor(True, dtype=lucid.bool_, device=device))

        for bad in (
            True,
            5.0,
            5 + 0j,
            lucid.tensor(5.0, dtype=lucid.float32, device=device),
            lucid.tensor(5 + 0j, dtype=lucid.complex64, device=device),
            lucid.tensor([], dtype=lucid.int64, device=device),
            lucid.tensor([2, 3], dtype=lucid.int64, device=device),
        ):
            with pytest.raises(TypeError):
                mod.multinomial(weights, bad)

        # Argument parsing runs before input-dtype refusal (matching reference order).
        with pytest.raises(TypeError):
            mod.multinomial(lucid.ones(10, dtype=lucid.int64, device=device), 5.0)

    @pytest.mark.parity
    @pytest.mark.parametrize("dtype_name", ["int8", "int16", "int32", "int64"])
    @pytest.mark.parametrize("replacement", [False, True])
    def test_integer_tensor_num_samples_parity(
        self, device: str, dtype_name: str, replacement: bool, ref: ModuleType
    ) -> None:
        mod: ModuleType = lucid
        out = mod.multinomial(
            lucid.ones(200, device=device),
            lucid.tensor(5, dtype=getattr(lucid, dtype_name), device=device),
            replacement=replacement,
        )
        ref_out = ref.multinomial(
            ref.ones(200), ref.tensor(5, dtype=getattr(ref, dtype_name)), replacement=replacement
        )
        assert out.shape == tuple(ref_out.shape)

    @pytest.mark.parity
    def test_non_integer_num_samples_refusals_parity(self, device: str, ref: ModuleType) -> None:
        mod: ModuleType = lucid
        weights = lucid.ones(10, device=device)
        with pytest.raises(RuntimeError):
            mod.multinomial(weights, lucid.tensor(True, dtype=lucid.bool_, device=device))
        with pytest.raises(RuntimeError):
            ref.multinomial(ref.ones(10), ref.tensor(True, dtype=ref.bool))

        for bad_lucid, bad_ref in (
            (True, True),
            (5.0, 5.0),
            (lucid.tensor(5.0, dtype=lucid.float32, device=device), ref.tensor(5.0)),
            (
                lucid.tensor(5 + 0j, dtype=lucid.complex64, device=device),
                ref.tensor(5 + 0j, dtype=ref.complex64),
            ),
            (
                lucid.tensor([2, 3], dtype=lucid.int64, device=device),
                ref.tensor([2, 3], dtype=ref.int64),
            ),
        ):
            with pytest.raises(TypeError):
                mod.multinomial(weights, bad_lucid)
            with pytest.raises(TypeError):
                ref.multinomial(ref.ones(10), bad_ref)


class TestPoissonOp:
    def test_zero_rate(self, device: str) -> None:
        rates = lucid.tensor([0.0, 0.0, 0.0], device=device)
        out = lucid.poisson(rates).numpy()
        np.testing.assert_array_equal(out, [0, 0, 0])

    def test_positive_samples(self, device: str) -> None:
        lucid.manual_seed(0)
        rates = lucid.tensor([5.0] * 200, device=device)
        out = lucid.poisson(rates).numpy()
        assert (out >= 0).all()
        # Mean should be near 5 with this many samples.
        assert abs(out.mean() - 5.0) < 1.0
