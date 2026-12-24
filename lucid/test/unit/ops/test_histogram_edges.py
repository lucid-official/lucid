"""Bin edges and on-edge samples of the histogram family (LCD-1133).

``histogramdd`` counted its edges up from ``lo`` by ``k * step``, which put
``0.5000000000000001`` in the middle of ``[0.2, 0.8]`` and a sample on 0.5 in
the bin below.  The reference's edges are its ``linspace``: the lower half
from ``lo``, the upper half from ``hi``, each rounded once.  ``histogram``,
``histogramdd`` and ``histogram2d`` now take them from one rule and place
every sample against them: ``core/UniformBins.h`` in the kernels, its tensor
form where ``histogram`` bins on the device.
"""

from collections.abc import Callable
from types import ModuleType

import pytest

import lucid

# (lo, hi, bins): spans whose plain ``lo + k * step`` edges differ from the reference's.
_GRIDS = [
    (0.2, 0.8, 2),
    (0.1, 0.9, 8),
    (0.0, 1.0, 10),
    (0.0, 1.0, 5),
    (-1.3, 2.9, 7),
    (0.1, 0.7, 3),
    (-3.7, 11.3, 37),
    (1000.0, 1001.0, 49),
    (-1.0, 1.0, 1),
    (0.0, 1.0, 5000),
]
_DTYPES = ["float32", "float64"]


def _skip_metal_f64(dtype: str, device: str) -> None:
    if dtype == "float64" and device == "metal":
        pytest.skip("Metal has no float64")


def _on_edges(lo: float, hi: float, bins: int) -> list[float]:
    """Samples on both the decimal grid and ``lo + k * step``, ends included."""
    step = (hi - lo) / bins
    count = min(bins, 100)
    return [lo + k * step for k in range(count + 1)] + [
        round(lo + k * step, 6) for k in range(count + 1)
    ]


# ── exact answers, no reference needed ──────────────────────────────────────


def test_a_sample_on_the_middle_edge_opens_the_upper_bin(device: str) -> None:
    samples = lucid.tensor([[0.1, 0.2], [0.4, 0.8], [0.9, 0.5]], device=device)
    counts, edges = lucid.histogramdd(samples, bins=[2, 2])
    assert counts.tolist() == [[1.0, 1.0], [0.0, 1.0]]
    assert edges[1].tolist()[1] == 0.5


def test_histogramdd_float64_edges_are_counted_from_the_nearer_end() -> None:
    samples = lucid.tensor([[0.2], [0.5], [0.8]], dtype=lucid.float64)
    counts, edges = lucid.histogramdd(samples, bins=[2])
    assert edges[0].tolist() == [0.2, 0.5, 0.8]
    assert counts.tolist() == [1.0, 2.0]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("lo", "hi", "bins"), _GRIDS)
def test_every_edge_opens_its_own_bin(
    device: str, dtype: str, lo: float, hi: float, bins: int
) -> None:
    _skip_metal_f64(dtype, device)
    seed = lucid.zeros(1, dtype=getattr(lucid, dtype), device=device)
    _, edges = lucid.histogram(seed, bins=bins, range=(lo, hi))
    want = [1.0] * (bins - 1) + [2.0]  # the last bin holds its right edge
    assert lucid.histogram(edges, bins=bins, range=(lo, hi))[0].tolist() == want
    counts, dd_edges = lucid.histogramdd(edges.reshape(-1, 1), [bins], range=[(lo, hi)])
    assert dd_edges[0].tolist() == edges.tolist()
    assert counts.tolist() == want


@pytest.mark.parametrize(("lo", "hi", "bins"), _GRIDS)
def test_histogram2d_places_samples_against_the_edges_it_returns(
    lo: float, hi: float, bins: int
) -> None:
    seed = lucid.zeros(1, dtype=lucid.float64)
    _, edges = lucid.histogram(seed, bins=bins, range=(lo, hi))
    counts, ex, ey = lucid.histogram2d(edges, edges, bins=(bins, 1), range=((lo, hi), (lo, hi)))
    assert ex.tolist() == edges.tolist()
    assert ey.tolist() == [lo, hi]
    assert counts.reshape(-1).tolist() == [1.0] * (bins - 1) + [2.0]


def test_a_point_range_is_widened_by_a_half_either_side() -> None:
    samples = lucid.tensor([[1.0], [1.0]])
    counts, edges = lucid.histogramdd(samples, [4])
    assert edges[0].tolist() == [0.5, 0.75, 1.0, 1.25, 1.5]
    assert counts.tolist() == [0.0, 0.0, 2.0, 0.0]
    column = samples.reshape(-1)
    joint, x_edges, _ = lucid.histogram2d(column, column, bins=2)
    assert x_edges.tolist() == [0.5, 1.0, 1.5]
    assert joint.tolist() == [[0.0, 0.0], [0.0, 2.0]]


def test_density_divides_by_what_was_counted() -> None:
    samples = lucid.tensor([[1.0], [5.0]])
    counts, _ = lucid.histogramdd(samples, [2], range=[(0.0, 2.0)], density=True)
    assert counts.tolist() == [0.0, 1.0]
    column = samples.reshape(-1)
    joint, _, _ = lucid.histogram2d(
        column, column, bins=2, range=((0.0, 2.0), (0.0, 2.0)), density=True
    )
    assert joint.tolist() == [[0.0, 0.0], [0.0, 1.0]]


def test_no_samples_give_zero_counts_over_the_unit_range() -> None:
    counts, edges = lucid.histogramdd(lucid.zeros(0, 2), [2, 2])
    assert counts.tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert [e.tolist() for e in edges] == [[0.0, 0.5, 1.0]] * 2


@pytest.mark.parametrize(
    ("samples", "bounds"),
    [([[1.0], [float("nan")]], None), ([[1.0]], [(float("-inf"), 1.0)]), ([[1.0]], [(2.0, 1.0)])],
)
def test_histogramdd_refuses_a_range_it_cannot_bin(
    samples: list[list[float]], bounds: list[tuple[float, float]] | None
) -> None:
    with pytest.raises(ValueError, match="histogramdd: the range"):
        lucid.histogramdd(lucid.tensor(samples), [2], range=bounds)


# ── parity ──────────────────────────────────────────────────────────────────


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("lo", "hi", "bins"), _GRIDS)
@pytest.mark.parametrize("given", [True, False], ids=["range", "auto"])
def test_histogram_on_edges_matches_the_reference(
    ref: ModuleType, device: str, dtype: str, lo: float, hi: float, bins: int, given: bool
) -> None:
    _skip_metal_f64(dtype, device)
    values = _on_edges(lo, hi, bins)
    kwargs = {"range": (lo, hi)} if given else {}
    want_hist, want_edges = ref.histogram(
        ref.tensor(values, dtype=getattr(ref, dtype)), bins=bins, **kwargs
    )
    x = lucid.tensor(values, dtype=getattr(lucid, dtype), device=device)
    hist, edges = lucid.histogram(x, bins=bins, **kwargs)
    assert edges.tolist() == want_edges.tolist()
    assert hist.tolist() == want_hist.tolist()


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("lo", "hi", "bins"), _GRIDS)
@pytest.mark.parametrize("given", [True, False], ids=["range", "auto"])
@pytest.mark.parametrize("density", [False, True], ids=["count", "density"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unit", "weight"])
def test_histogramdd_on_edges_matches_the_reference(
    ref: ModuleType,
    device: str,
    dtype: str,
    lo: float,
    hi: float,
    bins: int,
    given: bool,
    density: bool,
    weighted: bool,
) -> None:
    _skip_metal_f64(dtype, device)
    first = _on_edges(lo, hi, bins)
    rows = [list(pair) for pair in zip(first, reversed(first), strict=True)]
    weights = [float(1 + i % 3) for i in range(len(rows))]
    shape = [min(bins, 200), 3]
    bounds = [lo, hi, lo, hi]

    want = ref.histogramdd(
        ref.tensor(rows, dtype=getattr(ref, dtype)),
        shape,
        range=bounds if given else None,
        weight=ref.tensor(weights, dtype=getattr(ref, dtype)) if weighted else None,
        density=density,
    )
    counts, edges = lucid.histogramdd(
        lucid.tensor(rows, dtype=getattr(lucid, dtype), device=device),
        shape,
        range=[(lo, hi), (lo, hi)] if given else None,
        weight=(
            lucid.tensor(weights, dtype=getattr(lucid, dtype), device=device) if weighted else None
        ),
        density=density,
    )
    assert [e.tolist() for e in edges] == [e.tolist() for e in want.bin_edges]
    if density:  # a chain of divisions; the edges above are the exact part
        got = ref.tensor(counts.tolist(), dtype=getattr(ref, dtype))
        ref.testing.assert_close(got, want.hist, rtol=1e-6, atol=0.0)
    else:
        assert counts.tolist() == want.hist.tolist()


@pytest.mark.parity
@pytest.mark.parametrize("dtype", [*_DTYPES, "float16", "bfloat16"])
@pytest.mark.parametrize(("lo", "hi", "bins"), _GRIDS)
def test_histc_on_edges_matches_the_reference(
    ref: ModuleType, device: str, dtype: str, lo: float, hi: float, bins: int
) -> None:
    _skip_metal_f64(dtype, device)
    values = _on_edges(lo, hi, bins)
    want = ref.histc(ref.tensor(values, dtype=getattr(ref, dtype)), bins=bins, min=lo, max=hi)
    x = lucid.tensor(values, dtype=getattr(lucid, dtype), device=device)
    assert lucid.histc(x, bins=bins, min=lo, max=hi).tolist() == want.tolist()


@pytest.mark.parametrize(
    ("dtype", "bins", "value", "bin_"),
    [("float64", 5, 0.6, 3), ("float32", 6, 0.8333333134651184, 5)],
)
def test_histc_places_a_value_by_its_position(
    dtype: str, bins: int, value: float, bin_: int
) -> None:
    x = lucid.tensor([value], dtype=getattr(lucid, dtype))
    want = [float(k == bin_) for k in range(bins)]
    assert lucid.histc(x, bins=bins, min=0, max=1).tolist() == want


# ── counts past 2**24, where adding 1.0 in float32 stops ────────────────────

_MANY = 2**24 + 1000


@pytest.mark.parametrize(
    "count",
    [
        lambda x: lucid.histc(x, bins=1, min=0, max=1),
        lambda x: lucid.histogram(x, bins=1, range=(0.0, 1.0))[0],
        lambda x: lucid.histogramdd(x.reshape(-1, 1), [1], range=[(0.0, 1.0)])[0],
        lambda x: lucid.histogram2d(x, x, bins=1, range=((0.0, 1.0), (0.0, 1.0)))[0],
    ],
    ids=["histc", "histogram", "histogramdd", "histogram2d"],
)
def test_a_count_past_the_float32_integers_is_exact(
    count: Callable[[lucid.Tensor], lucid.Tensor],
) -> None:
    assert count(lucid.zeros(_MANY)).reshape(-1).tolist() == [float(_MANY)]
