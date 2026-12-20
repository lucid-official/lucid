"""CPU reductions split over the cores answer as the serial loop did (LCD-1142).

``sum`` / ``mean`` / ``max`` / ``min`` / ``prod`` / ``var`` and ``argmax`` / ``argmin`` run
through ``backend/cpu/Reduce.cpp``, which hands the work to ``cpu::parallel_for`` once a
reduction has about half a million elements.  Two promises hold whatever the core count,
and the tests below hold the kernels to them:

* **A strided axis folds in row order.**  Each task owns a tile of output columns and sweeps
  the rows, so a column is the same bits as the serial left-to-right loop.  ``np.cumsum`` /
  ``np.cumprod`` are exactly that loop, so they are the oracle, bit for bit.
* **A contiguous row longer than ``2**18`` elements is cut into fixed blocks.**  Each block is
  one ``vDSP_sve`` pass, the block sums are added first to last in a double, and the answer is
  rounded once: a function of the row length alone.  The oracle recomputes it from the
  engine's own sums of the same blocks.

The engine's thread pool has no size control, so "the same at any core count" is shown the
only way it can be: the answer equals a serial oracle built from the partition rule, and
repeated runs of a parallel-sized input agree to the bit.  The index tests take ties and NaN
to the rule every reduction shares: of equal values the first index wins, and a NaN beats every
number with the first NaN staying (``max`` of such a slice is NaN, so ``argmax`` must name where
it is) — which is also what the oracle, ``numpy``, answers.
"""

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import device_dtype_params

# ``kRowBlock`` in backend/cpu/Reduce.cpp.
_ROW_BLOCK = 1 << 18


def _np(dtype: lucid.dtype) -> np.dtype:
    return np.dtype(str(dtype).removeprefix("lucid."))


def _normal(shape: tuple[int, ...], dtype: type, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(dtype)


# ── a strided axis is the left-to-right fold ───────────────────────────────────

# (shape, axis): the narrow and wide tiles, an odd lane count, and shapes past the
# half-million elements where the work is split.
_STRIDED = [
    pytest.param((1, 70, 33), 1, id="narrow"),
    pytest.param((3, 50, 1000), 1, id="wide"),
    pytest.param((2, 64, 513), 1, id="odd-lanes"),
    pytest.param((1, 600, 1000), 1, id="split-1x600x1000"),
    pytest.param((4, 150, 1024), 1, id="split-4x150x1024"),
    pytest.param((2000, 300), 0, id="split-leading-axis"),
    pytest.param((5, 2, 3), 1, id="two-rows"),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("shape", "axis"), _STRIDED)
def test_a_strided_sum_and_prod_fold_in_row_order(
    shape: tuple[int, ...], axis: int, dtype: type
) -> None:
    x = _normal(shape, dtype, seed=1)
    t = lucid.tensor(x)
    last = [slice(None)] * x.ndim
    last[axis] = -1
    np.testing.assert_array_equal(
        t.sum(dim=axis).numpy(), np.cumsum(x, axis=axis, dtype=dtype)[tuple(last)]
    )
    near_one = (1.0 + 0.01 * x).astype(dtype)
    np.testing.assert_array_equal(
        lucid.tensor(near_one).prod(dim=axis).numpy(),
        np.cumprod(near_one, axis=axis, dtype=dtype)[tuple(last)],
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("shape", "axis"), _STRIDED)
def test_a_strided_extreme_keeps_nan_and_inf(shape: tuple[int, ...], axis: int, dtype: type) -> None:
    x = _normal(shape, dtype, seed=2)
    flat = x.reshape(-1)
    rng = np.random.default_rng(3)
    flat[rng.choice(flat.size, max(2, flat.size // 500), replace=False)] = np.nan
    flat[rng.choice(flat.size, 3, replace=False)] = np.inf
    flat[rng.choice(flat.size, 3, replace=False)] = -np.inf
    t = lucid.tensor(x)
    np.testing.assert_array_equal(t.amax(dim=axis).numpy(), np.max(x, axis=axis))
    np.testing.assert_array_equal(t.amin(dim=axis).numpy(), np.min(x, axis=axis))


# ── a long contiguous row is summed in fixed blocks ────────────────────────────

_LONG = [
    _ROW_BLOCK - 1,
    _ROW_BLOCK,
    _ROW_BLOCK + 1,
    2 * _ROW_BLOCK + 5,
    3 * _ROW_BLOCK,
]


def _blocked_sum(row: np.ndarray, dtype: type) -> float:
    """What the kernel computes for one row: block sums added in order in a double."""
    total = 0.0
    for at in range(0, row.size, _ROW_BLOCK):
        total += float(lucid.tensor(row[at : at + _ROW_BLOCK]).sum().item())
    return float(dtype(total))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", _LONG)
def test_a_long_row_is_summed_in_blocks_joined_in_order(n: int, dtype: type) -> None:
    x = _normal((n,), dtype, seed=4)
    assert lucid.tensor(x).sum().item() == _blocked_sum(x, dtype)


@pytest.mark.parametrize("n", [_ROW_BLOCK + 7, 2 * _ROW_BLOCK + 1])
def test_every_row_of_a_batch_of_long_rows_is_its_own_blocked_sum(n: int) -> None:
    x = _normal((3, n), np.float32, seed=5)
    t = lucid.tensor(x)
    assert t.sum(dim=1).tolist() == [_blocked_sum(row, np.float32) for row in x]
    mean = t.mean(dim=1).tolist()
    assert mean == [float(np.float32(_blocked_sum(row, np.float32)) / np.float32(n)) for row in x]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_long_rows_extreme_and_index_join_across_blocks(dtype: type) -> None:
    n = 2 * _ROW_BLOCK + 11
    x = _normal((2, n), dtype, seed=6)
    x[0, _ROW_BLOCK + 3] = 9.0  # the largest, in the second block
    x[0, 2 * _ROW_BLOCK + 9] = 9.0  # a tie in the third: the earlier index wins
    x[1, 5] = np.nan  # a NaN in the first block, another later
    x[1, _ROW_BLOCK + 1] = np.nan
    t = lucid.tensor(x)
    np.testing.assert_array_equal(t.argmax(dim=1).numpy(), np.argmax(x, axis=1))
    np.testing.assert_array_equal(t.argmin(dim=1).numpy(), np.argmin(x, axis=1))
    np.testing.assert_array_equal(t.amax(dim=1).numpy(), np.max(x, axis=1))
    np.testing.assert_array_equal(t.amin(dim=1).numpy(), np.min(x, axis=1))


# ── repeat-run equality ────────────────────────────────────────────────────────

_REPEATED = {
    "sum": lambda t: t.sum(),
    "sum0": lambda t: t.sum(dim=0),
    "sum1": lambda t: t.sum(dim=1),
    "mean": lambda t: t.mean(dim=-1),
    "prod": lambda t: (1.0 + 0.001 * t).prod(dim=0),
    "amax": lambda t: t.amax(dim=0),
    "argmax0": lambda t: t.argmax(dim=0),
    "argmin1": lambda t: t.argmin(dim=1),
    "var": lambda t: t.var(),
    "var0": lambda t: t.var(dim=0),
}


@pytest.mark.parametrize("name", sorted(_REPEATED))
def test_a_parallel_sized_reduction_repeats_to_the_bit(name: str) -> None:
    t = lucid.tensor(_normal((1500, 700), np.float32, seed=7))
    first = _REPEATED[name](t).numpy().tobytes()
    for _ in range(4):
        assert _REPEATED[name](t).numpy().tobytes() == first


# ── ties and NaN on a strided axis, on both devices ────────────────────────────

# (shape, axis): lane counts either side of a register, a tile boundary (64 / 65), more
# than one tile (513), a leading axis, and shapes past the half-million elements.
_SLABS = [
    pytest.param((1, 7, 3), 1, id="3-lanes"),
    pytest.param((2, 33, 5), 1, id="5-lanes"),
    pytest.param((3, 17, 64), 1, id="64-lanes"),
    pytest.param((1, 40, 65), 1, id="65-lanes"),
    pytest.param((4, 9, 513), 1, id="513-lanes"),
    pytest.param((6, 4, 40), 0, id="leading-axis"),
    pytest.param((50, 130), 0, id="matrix-axis0"),
    pytest.param((1, 600, 1000), 1, id="split-1x600x1000"),
    pytest.param((300, 2048), 0, id="split-300x2048"),
]


def _slab(shape: tuple[int, ...], dtype: np.dtype, specials: bool, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.integers(-3, 4, shape).astype(dtype)  # seven values: ties everywhere
    if specials and np.issubdtype(dtype, np.floating):
        flat = x.reshape(-1)
        flat[rng.choice(flat.size, max(2, flat.size // 40), replace=False)] = np.nan
        flat[rng.choice(flat.size, 3, replace=False)] = np.inf
        flat[rng.choice(flat.size, 3, replace=False)] = -np.inf
        flat[rng.choice(flat.size, 3, replace=False)] = -0.0
    return x


def _check_extremum_indices(x: np.ndarray, axis: int, device: str) -> None:
    t = lucid.tensor(x, device=device)
    for name, ref in (("argmax", np.argmax), ("argmin", np.argmin)):
        want = ref(x, axis=axis)
        got = getattr(lucid, name)(t, dim=axis)
        np.testing.assert_array_equal(got.numpy(), want, err_msg=name)
        kept = getattr(lucid, name)(t, dim=axis, keepdim=True)
        np.testing.assert_array_equal(kept.numpy(), np.expand_dims(want, axis), err_msg=name)
    for name, ref, ref_index in (("max", np.max, np.argmax), ("min", np.min, np.argmin)):
        values, indices = getattr(lucid, name)(t, dim=axis)
        np.testing.assert_array_equal(values.numpy(), ref(x, axis=axis), err_msg=name)
        np.testing.assert_array_equal(indices.numpy(), ref_index(x, axis=axis), err_msg=name)


@pytest.mark.parametrize(
    ("device", "dtype"), device_dtype_params([lucid.float32, lucid.float64, lucid.int64])
)
@pytest.mark.parametrize("specials", [False, True], ids=["ties", "nan-inf-zero"])
@pytest.mark.parametrize(("shape", "axis"), _SLABS)
def test_arg_extremes_on_a_strided_axis_take_the_first_tie_and_the_first_nan(
    shape: tuple[int, ...], axis: int, specials: bool, device: str, dtype: lucid.dtype
) -> None:
    _check_extremum_indices(_slab(shape, _np(dtype), specials, seed=11), axis, device)


@pytest.mark.parametrize(
    ("device", "dtype"), device_dtype_params([lucid.float32, lucid.float64])
)
def test_a_nan_at_either_end_of_a_strided_axis_wins(device: str, dtype: lucid.dtype) -> None:
    x = np.zeros((5, 9, 7), _np(dtype))
    x[:, 0, 0] = np.nan  # the first row
    x[:, 8, 1] = np.nan  # the last row
    x[:, 3, 2] = np.nan  # two NaNs: the first stays
    x[:, 5, 2] = np.nan
    x[:, 4, 3] = 1.0  # an ordinary maximum
    x[:, 6, 3] = 1.0  # tied with it: the earlier row
    x[:, 1, 4] = -2.0  # an ordinary minimum, tied below
    x[:, 7, 4] = -2.0
    _check_extremum_indices(x, 1, device)
    got = lucid.argmax(lucid.tensor(x, device=device), dim=1).numpy()
    assert got[0].tolist() == [0, 8, 3, 4, 0, 0, 0]


@pytest.mark.parametrize(
    ("device", "dtype"), device_dtype_params([lucid.float32, lucid.float64])
)
def test_signed_zeros_tie_on_a_strided_axis(device: str, dtype: lucid.dtype) -> None:
    x = np.zeros((1, 6, 70), _np(dtype))
    x[0, 0, ::2] = -0.0
    x[0, 3, 1::2] = -0.0
    t = lucid.tensor(x, device=device)
    np.testing.assert_array_equal(t.argmax(dim=1).numpy(), np.argmax(x, axis=1))
    np.testing.assert_array_equal(t.argmin(dim=1).numpy(), np.argmin(x, axis=1))


# ── the int64 reductions ───────────────────────────────────────────────────────

_INT_SHAPES = [
    pytest.param((1, 600_000), 1, id="long-row"),
    pytest.param((3, 300_000), 1, id="rows-over-a-block"),
    pytest.param((700, 900), 0, id="leading-axis"),
    pytest.param((700, 900), 1, id="rows"),
    pytest.param((4, 150, 1024), 1, id="middle-axis"),
    pytest.param((3, 5), 0, id="small"),
]


@pytest.mark.parametrize(("shape", "axis"), _INT_SHAPES)
def test_int64_sums_wrap_and_extremes_are_exact(shape: tuple[int, ...], axis: int) -> None:
    x = np.random.default_rng(8).integers(-(2**62), 2**62, shape, dtype=np.int64)
    t = lucid.tensor(x)
    np.testing.assert_array_equal(t.sum(dim=axis).numpy(), x.sum(axis=axis))
    np.testing.assert_array_equal(t.amax(dim=axis).numpy(), x.max(axis=axis))
    np.testing.assert_array_equal(t.amin(dim=axis).numpy(), x.min(axis=axis))
    np.testing.assert_array_equal(t.argmax(dim=axis).numpy(), x.argmax(axis=axis))


def test_counting_a_mask_is_exact() -> None:
    x = np.random.default_rng(9).standard_normal(1_500_000).astype(np.float32)
    assert (lucid.tensor(x) > 0).sum().item() == int((x > 0).sum())


# ── variance ───────────────────────────────────────────────────────────────────

# Reduced axes side by side take the kernel; the (0, 2) pair does not, and keeps the old walk.
_VARIANCE = [
    pytest.param((1024, 1024), None, id="all"),
    pytest.param((1024, 1024), -1, id="rows"),
    pytest.param((1024, 1024), 0, id="columns"),
    pytest.param((3, 4, 5), (0, 1), id="leading-pair"),
    pytest.param((3, 4, 5), (1, 2), id="trailing-pair"),
    pytest.param((3, 4, 5), 1, id="middle"),
    pytest.param((2, 700, 33), 1, id="middle-wide"),
    pytest.param((3, 300_000), 1, id="rows-over-a-block"),
    pytest.param((2, 5, 40), (0, 2), id="not-side-by-side"),
    pytest.param((6, 7), (0, 1), id="small"),
]


@pytest.mark.parametrize("shift", [0.0, 1000.0], ids=["centred", "offset"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("shape", "dims"), _VARIANCE)
def test_variance_agrees_with_a_float64_two_pass(
    shape: tuple[int, ...], dims: object, dtype: type, shift: float
) -> None:
    x = (np.random.default_rng(10).standard_normal(shape) + shift).astype(dtype)
    t = lucid.tensor(x)
    got = (lucid.var(t, correction=0) if dims is None else lucid.var(t, dims, correction=0)).numpy()
    want = np.var(x.astype(np.float64), axis=dims)
    np.testing.assert_allclose(got, want, rtol=4e-7 if dtype is np.float32 else 1e-12, atol=0)


def test_the_variance_of_an_empty_run_is_nan_as_numpy_answers() -> None:
    with pytest.warns(UserWarning, match="degrees of freedom"):
        got = lucid.var(lucid.zeros(3, 0, 4), 1, correction=0)
    assert tuple(got.shape) == (3, 4)
    assert bool(np.isnan(got.numpy()).all())
