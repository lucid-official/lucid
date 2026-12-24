"""Uniform histogram bins: the range, the edges, and each sample's place.

The one owner for ``histogram``, ``histogramdd`` and ``histogram2d``.  Edges
are rounded as the reference rounds them, and every sample is placed against
those edges, so the counts and the returned edges cannot disagree.
"""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import lucid
from lucid._C import engine as _C_engine
from lucid._ops.composite.indexing import _scatter_add

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor


def _outer_range(op: str, lo: float, hi: float) -> tuple[float, float]:
    """A range held on the host, checked, a zero width widened by 0.5 either side."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{op}: the range [{lo}, {hi}] is not finite")
    if lo > hi:
        raise ValueError(f"{op}: the range's lo {lo} exceeds its hi {hi}")
    return (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)


def _uniform_edges(lo: float | Tensor, hi: float | Tensor, bins: int, like: Tensor) -> Tensor:
    """``bins + 1`` equally spaced edges from ``lo`` to ``hi``, as the reference rounds them.

    The step is taken in ``like``'s dtype; the lower half counts up from
    ``lo`` and the upper half down from ``hi``, each edge rounded once.
    Counting every edge up from ``lo`` in two roundings put
    ``0.5000000000000001`` between 0.2 and 0.8, and a sample on 0.5 in the
    bin below.
    """
    dtype, device = like.dtype, like.device
    start, end = (
        v if isinstance(v, lucid.Tensor) else lucid.tensor(v, dtype=dtype, device=device)
        for v in (lo, hi)
    )
    step = (end - start) / bins
    index = lucid.arange(bins + 1, dtype=lucid.int64, device=device)
    lower = index < (bins + 1) // 2
    from_end = lucid.where(lower, index, bins - index).to(dtype)
    return _fused_multiply_add(
        lucid.where(lower, step, -step), from_end, lucid.where(lower, start, end)
    )


def _fused_multiply_add(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """``a * b + c`` with one rounding, from tensor ops that each round.

    The reference's edges are fused multiply-adds, and there is no fused op
    (nor a float64 to fall back to on Metal).  The product's rounding error
    is recovered by splitting each factor in half (Dekker), the sum's by
    two-sum, and both are added back once.
    """
    splitter = 2.0 ** (12 if a.dtype == lucid.float32 else 27) + 1.0

    def split(v: Tensor) -> tuple[Tensor, Tensor]:
        scaled = v * splitter
        high = scaled - (scaled - v)
        return high, v - high

    product = a * b
    ah, al = split(a)
    bh, bl = split(b)
    product_error = ((ah * bh - product) + ah * bl + al * bh) + al * bl
    total = c + product
    back = total - c
    sum_error = (c - (total - back)) + (product - back)
    fused = total + (sum_error + product_error)
    # Splitting overflows near the dtype's largest value; the plain sum stands there.
    return lucid.where(lucid.isfinite(fused), fused, total)


def _uniform_bucket(values: Tensor, edges: Tensor, bins: int) -> Tensor:
    """The bin of each value on ``bins`` equal bins between ``edges``' ends.

    The position on the grid, ``(v - lo) * bins / (hi - lo)``, rounds: a
    value on an edge can land one bin off from what the edges say.  So it
    is checked against the edges either side and moved by one where they
    disagree, as the reference corrects it — the edges are the truth.
    """
    lo, hi = edges[0], edges[-1]
    scaled = (values - lo) * (bins / (hi - lo))
    scaled = lucid.where(lucid.isfinite(scaled), scaled, lucid.zeros_like(scaled))
    bucket = scaled.floor().to(lucid.int64).clamp(0, bins - 1)
    below = values < edges[bucket]
    above = (values >= edges[(bucket + 1).clamp(max=bins)]) & (bucket < bins - 1)
    return bucket - below.to(lucid.int64) + above.to(lucid.int64)


def _sample_range(
    op: str, column: Tensor, given: tuple[float, float] | None
) -> tuple[float, float]:
    """One axis' range: the caller's, else the samples' extremes, else ``[0, 1]``."""
    if given is not None:
        return _outer_range(op, float(given[0]), float(given[1]))
    if not column.numel():
        return 0.0, 1.0
    return _outer_range(op, float(column.min().item()), float(column.max().item()))


def _density(counts: Tensor, edges: list[Tensor]) -> Tensor:
    """``counts`` over their total and over each cell's volume."""
    counts = counts / counts.sum()
    for d, axis_edges in enumerate(edges):
        shape = [-1 if i == d else 1 for i, _ in enumerate(edges)]
        counts = counts / (axis_edges[1:] - axis_edges[:-1]).reshape(shape)
    return counts


def _histogram_nd(
    op: str,
    columns: list[Tensor],
    bins: list[int],
    ranges: Sequence[tuple[float, float]] | None,
    weight: Tensor | None,
    density: bool,
) -> tuple[Tensor, list[Tensor]]:
    """Joint histogram of ``columns``, one 1-D tensor of samples per axis.

    Counts, edges and the arithmetic are in the columns' dtype and on their
    device.
    """
    if min(bins, default=1) <= 0:
        raise _C_engine.InvalidArgument(f"{op}: bins must be > 0, got {bins}")
    if ranges is not None and len(ranges) != len(columns):
        raise ValueError(
            f"{op}: range must be a length-{len(columns)} sequence, got length {len(ranges)}"
        )
    n_samples = int(columns[0].numel()) if columns else 0
    dtype = columns[0].dtype if columns else lucid.get_default_dtype()
    device = columns[0].device if columns else "cpu"
    if weight is not None and tuple(weight.shape) != (n_samples,):
        raise ValueError(
            f"{op}: weight shape {tuple(weight.shape)} must match sample count ({n_samples},)"
        )
    # Allocated before any edge, so an impossible bin product is refused first.
    hist = lucid.zeros(tuple(bins), dtype=dtype, device=device).reshape(-1)
    flat_idx = lucid.zeros(n_samples, dtype=lucid.int64, device=device)
    inside = lucid.ones(n_samples, dtype=lucid.bool, device=device)
    edges: list[Tensor] = []
    for d, (column, count) in enumerate(zip(columns, bins, strict=True)):
        lo, hi = _sample_range(op, column, None if ranges is None else ranges[d])
        axis_edges = _uniform_edges(lo, hi, count, column)
        edges.append(axis_edges)
        inside = inside & (column >= axis_edges[0]) & (column <= axis_edges[-1])
        flat_idx = flat_idx * count + _uniform_bucket(column, axis_edges, count).clamp(0, count - 1)
    mass = lucid.ones(n_samples, dtype=dtype, device=device) if weight is None else weight.to(dtype)
    mass = lucid.where(inside, mass, lucid.zeros_like(mass))
    counts = _scatter_add(hist, 0, flat_idx, mass).reshape(bins)
    return (_density(counts, edges) if density else counts), edges
