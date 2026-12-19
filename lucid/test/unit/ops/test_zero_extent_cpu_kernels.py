"""CPU kernels on a zero-length axis with other axes around it (LCD-1047).

A CPU tensor with no elements has a null buffer.  A kernel that walks ``outer`` x ``len`` x
``inner`` and offsets its input by the *inner* index before looking at ``len`` forms
``nullptr + index`` when ``len`` is 0 -- undefined behaviour, whatever the loop then does with
the pointer.  The answer is right every time (``p_norm`` over ``(2, 0, 3)`` was 0 in every
nightly that halted on it), so a value assertion alone cannot catch it: the nightly sanitizer job
runs this directory under UBSan, and what is asserted here is what each op must give.

``test_an_empty_reduction_is_zero`` in ``unit/linalg/test_p_norm_cpu_kernel.py`` is the engine-level
case.  This is the class: every reduction, normalisation, scan, sort, shuffle and contraction the
CPU stream has, on shapes that put the empty axis in the middle (outer and inner both non-trivial,
the inner one wide enough to take a kernel's tiled path), first, and last, forward and backward.

Reductions that refuse an empty axis (``max``, ``argmax``, ``median``) must keep refusing: a
kernel that never ran cannot read past nothing.

The second half is the other face of the same null buffer (LCD-1126): ``memset`` / ``memcpy`` declare
their pointers non-null whatever the byte count, so ``memcpy(dst, nullptr, 0)`` is undefined
behaviour as well.  ``clone``, ``eye``, ``diag``, ``scatter_add``, ``one_hot``, ``embedding``,
``embedding_bag`` and the pooling, resampling and grid-sampling backwards each did it on an empty
input.  Those cases run on both compute streams (what Metal answers is the same contract) and the
nightly sanitizer job reaches them on the CPU stream.
"""

import math
import warnings
from collections.abc import Callable

import pytest

import lucid
import lucid.linalg as LA
import lucid.nn.functional as F
from lucid.test._fixtures.devices import device_dtype_params

Op = Callable[[lucid.Tensor, int], lucid.Tensor]

#: ``(shape, the empty axis)``: the empty axis in the middle with a narrow and a wide inner extent,
#: leading, trailing, and a rank-4 pair.  The wide inner (16) is where a kernel tiles its columns.
EMPTY_AXIS = [
    ((2, 0, 3), 1),
    ((3, 0, 16), 1),
    ((1, 0, 9), 1),
    ((0, 3), 0),
    ((0, 16), 0),
    ((3, 4, 0), 2),
    ((2, 0, 3, 4), 1),
    ((2, 3, 0, 4), 2),
]


def _poison() -> None:
    """Leave 7.0 in every small block the allocator will hand out next.

    A kernel that skips writing a result it owes then returns 7.0, not the 0.0 a fresh page
    would happen to give.
    """
    for numel in range(1, 65):
        lucid.full((numel,), 7.0)


def _same_values(got: lucid.Tensor, want: float | bool) -> bool:
    values = got.reshape(-1).tolist()
    if isinstance(want, float) and math.isnan(want):
        return all(math.isnan(v) for v in values)
    return all(v == want for v in values)


def _reduced_shape(shape: tuple[int, ...], axis: int) -> tuple[int, ...]:
    return shape[:axis] + shape[axis + 1 :]


def _vector_norm(p: float) -> Op:
    return lambda x, d: LA.vector_norm(x, p, dim=d)


#: Reductions over the empty axis and what the empty sum of each is.
REDUCTIONS: dict[str, tuple[Op, float | bool]] = {
    "sum": (lambda x, d: lucid.sum(x, dim=d), 0.0),
    "prod": (lambda x, d: lucid.prod(x, dim=d), 1.0),
    "logsumexp": (lambda x, d: lucid.logsumexp(x, dim=d), -math.inf),
    "any": (lambda x, d: lucid.any(x, dim=d), False),
    "all": (lambda x, d: lucid.all(x, dim=d), True),
    "count_nonzero": (lambda x, d: lucid.count_nonzero(x, dim=d), 0),
    **{
        f"vector_norm[{p}]": (_vector_norm(p), 0.0)
        for p in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.7, 3.0, 4.0, 6.0, 7.5)
    },
}

#: Means and variances of nothing are NaN.
NAN_REDUCTIONS: dict[str, Op] = {
    "mean": lambda x, d: lucid.mean(x, dim=d),
    "var": lambda x, d: lucid.var(x, dim=d),
    "std": lambda x, d: lucid.std(x, dim=d),
}

#: Ops that keep the shape (an empty one) or build one from the empty axis.
SHAPE_KEEPING: dict[str, Op] = {
    "normalize[1]": lambda x, d: F.normalize(x, p=1.0, dim=d),
    "normalize[2]": lambda x, d: F.normalize(x, p=2.0, dim=d),
    "normalize[3]": lambda x, d: F.normalize(x, p=3.0, dim=d),
    "normalize[0.5]": lambda x, d: F.normalize(x, p=0.5, dim=d),
    "softmax": lambda x, d: F.softmax(x, dim=d),
    "log_softmax": lambda x, d: F.log_softmax(x, dim=d),
    "cumsum": lambda x, d: lucid.cumsum(x, dim=d),
    "cumprod": lambda x, d: lucid.cumprod(x, dim=d),
    "cummax": lambda x, d: lucid.cummax(x, dim=d)[0],
    "cummin": lambda x, d: lucid.cummin(x, dim=d)[0],
    "sort": lambda x, d: lucid.sort(x, dim=d)[0],
    "argsort": lambda x, d: lucid.argsort(x, dim=d),
    "topk[0]": lambda x, d: lucid.topk(x, 0, dim=d)[0],
    "flip": lambda x, d: lucid.flip(x, [d]),
    "roll": lambda x, d: lucid.roll(x, 1, d),
    "diff": lambda x, d: lucid.diff(x, dim=d),
    "tril": lambda x, d: lucid.tril(x),
    "clone": lambda x, d: x.clone(),
    "cat": lambda x, d: lucid.cat([x, x], dim=d),
    "narrow": lambda x, d: x.narrow(d, 0, 0),
}

#: Ops that refuse to reduce nothing.
REFUSING: dict[str, Op] = {
    "amax": lambda x, d: lucid.amax(x, dim=d),
    "argmax": lambda x, d: lucid.argmax(x, dim=d),
    "median": lambda x, d: lucid.median(x, dim=d),
    "vector_norm[inf]": _vector_norm(math.inf),
}


@pytest.mark.parametrize(("shape", "axis"), EMPTY_AXIS)
@pytest.mark.parametrize("name", list(REDUCTIONS))
def test_a_reduction_over_nothing_is_its_identity(
    device_cpu_only: str, name: str, shape: tuple[int, ...], axis: int
) -> None:
    op, identity = REDUCTIONS[name]
    x = lucid.zeros(*shape)
    _poison()
    got = op(x, axis)
    assert tuple(got.shape) == _reduced_shape(shape, axis)
    assert _same_values(got, identity), got.reshape(-1).tolist()


@pytest.mark.parametrize(("shape", "axis"), EMPTY_AXIS)
@pytest.mark.parametrize("name", list(NAN_REDUCTIONS))
def test_a_mean_or_variance_of_nothing_is_nan(
    device_cpu_only: str, name: str, shape: tuple[int, ...], axis: int
) -> None:
    x = lucid.zeros(*shape)
    _poison()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # var and std warn that no degree of freedom is left
        got = NAN_REDUCTIONS[name](x, axis)
    assert tuple(got.shape) == _reduced_shape(shape, axis)
    assert _same_values(got, math.nan)


@pytest.mark.parametrize(("shape", "axis"), EMPTY_AXIS)
@pytest.mark.parametrize("name", list(SHAPE_KEEPING))
def test_an_op_over_a_zero_length_axis_answers_empty(
    device_cpu_only: str, name: str, shape: tuple[int, ...], axis: int
) -> None:
    x = lucid.zeros(*shape)
    _poison()
    got = SHAPE_KEEPING[name](x, axis)
    assert tuple(got.shape) == shape
    assert got.numel() == 0


@pytest.mark.parametrize(("shape", "axis"), EMPTY_AXIS)
@pytest.mark.parametrize("name", list(REFUSING))
def test_a_reduction_that_has_no_identity_refuses_nothing_to_reduce(
    device_cpu_only: str, name: str, shape: tuple[int, ...], axis: int
) -> None:
    with pytest.raises(IndexError):
        REFUSING[name](lucid.zeros(*shape), axis)


@pytest.mark.parametrize(("shape", "axis"), EMPTY_AXIS)
@pytest.mark.parametrize(
    "name", ["sum", "prod", "logsumexp", "vector_norm[1.5]", "vector_norm[3.0]", "vector_norm[0.5]"]
)
def test_a_reduction_over_nothing_has_an_empty_gradient(
    device_cpu_only: str, name: str, shape: tuple[int, ...], axis: int
) -> None:
    op, _ = REDUCTIONS[name]
    x = lucid.zeros(*shape, requires_grad=True)
    _poison()
    op(x, axis).sum().backward()
    assert x.grad is not None
    assert tuple(x.grad.shape) == shape


@pytest.mark.parametrize(("shape", "axis"), EMPTY_AXIS)
@pytest.mark.parametrize(
    "name",
    [
        "normalize[1]",
        "normalize[2]",
        "normalize[3]",
        "normalize[0.5]",
        "softmax",
        "log_softmax",
        "cumsum",
        "cumprod",
        "flip",
        "roll",
    ],
)
def test_an_op_over_a_zero_length_axis_has_an_empty_gradient(
    device_cpu_only: str, name: str, shape: tuple[int, ...], axis: int
) -> None:
    x = lucid.zeros(*shape, requires_grad=True)
    _poison()
    SHAPE_KEEPING[name](x, axis).sum().backward()
    assert x.grad is not None
    assert tuple(x.grad.shape) == shape


@pytest.mark.parametrize(
    ("shape", "axes", "kept"),
    [
        # reduced axes that are one contiguous run, and ones that are not (gathered first)
        ((2, 0, 3, 4), [1, 3], (2, 3)),
        ((2, 0, 3, 4), [0, 1, 3], (3,)),
        ((2, 3, 0, 4), [0, 2], (3, 4)),
        ((2, 3, 0, 4), [0, 3], (3, 0)),
        ((2, 0, 3, 4), [0, 2], (0, 4)),
        ((0, 3, 2, 4), [1, 3], (0, 2)),
    ],
)
@pytest.mark.parametrize("p", [0.5, 1.5, 3.0, 7.5])
def test_a_norm_over_axes_that_are_not_a_run_and_include_an_empty_one(
    device_cpu_only: str, shape: tuple[int, ...], axes: list[int], kept: tuple[int, ...], p: float
) -> None:
    """The kept axes' extent is the number of slices, not ``numel / reduced length``: the quotient
    is 0 once a reduced axis is empty, and the slices were then never written."""
    x = lucid.zeros(*shape)
    _poison()
    got = LA.vector_norm(x, p, dim=axes)
    assert tuple(got.shape) == kept
    assert _same_values(got, 0.0)


@pytest.mark.parametrize(("batch", "rows", "cols"), [(2, 3, 3), (3, 16, 16), (1, 1, 9), (2, 5, 2)])
def test_a_contraction_over_a_zero_length_axis_is_zero(
    device_cpu_only: str, batch: int, rows: int, cols: int
) -> None:
    left = lucid.zeros(batch, rows, 0)
    right = lucid.zeros(batch, 0, cols)
    _poison()
    got = lucid.matmul(left, right)
    assert tuple(got.shape) == (batch, rows, cols)
    assert _same_values(got, 0.0)
    flat = lucid.matmul(lucid.zeros(rows, 0), lucid.zeros(0, cols))
    assert tuple(flat.shape) == (rows, cols)
    assert _same_values(flat, 0.0)


@pytest.mark.parametrize("batch_first", [False, True])
def test_an_lstm_over_an_empty_batch_answers_empty(device_cpu_only: str, batch_first: bool) -> None:
    # The CPU kernel's gate buffer is null for a zero batch; the output-gate slice of every
    # step (forward and backward) once offset it, which UBSan reports in the nightly job.
    _poison()
    lstm = lucid.nn.LSTM(3, 4, num_layers=2, batch_first=batch_first)
    x = lucid.zeros(0, 5, 3) if batch_first else lucid.zeros(5, 0, 3)
    x.requires_grad_(True)
    out, (h, c) = lstm(x)
    assert tuple(out.shape) == ((0, 5, 4) if batch_first else (5, 0, 4))
    assert tuple(h.shape) == (2, 0, 4) and tuple(c.shape) == (2, 0, 4)
    out.sum().backward()
    assert x.grad is not None and tuple(x.grad.shape) == tuple(x.shape)
    weight = lstm.weight_hh_l0.grad
    assert weight is not None and all(v == 0.0 for v in weight.reshape(-1).tolist())


@pytest.mark.parametrize("dtype", [lucid.complex64])
def test_a_conjugate_of_nothing_is_empty(device_cpu_only: str, dtype: lucid.dtype) -> None:
    # ``vzconj_c64`` negated the imag halves through ``out + 1`` on a null buffer.
    got = lucid.conj_physical(lucid.zeros(0, 3, dtype=dtype))
    assert tuple(got.shape) == (0, 3) and got.dtype == dtype


# ---------------------------------------------------------------------------------------------
# memset / memcpy on a null buffer (LCD-1126)
# ---------------------------------------------------------------------------------------------

#: Dtypes the buffer routines see: every width the CPU kernels branch on.
_BYTE_DTYPES = [
    lucid.float32,
    lucid.float64,
    lucid.float16,
    lucid.bfloat16,
    lucid.int32,
    lucid.int64,
    lucid.bool,
    lucid.complex64,
]

#: A zero extent in every position of ranks 1 to 3.
_EMPTY_SHAPES = [(0,), (0, 3), (3, 0), (0, 0), (0, 2, 3), (2, 0, 3), (2, 3, 0)]

_INDEX = lucid.int64


def _is_zero(t: lucid.Tensor) -> bool:
    return all(v == 0 for v in t.reshape(-1).tolist())


def _grad_of(t: lucid.Tensor) -> lucid.Tensor:
    assert t.grad is not None
    return t.grad


@pytest.mark.parametrize(("device", "dtype"), device_dtype_params(_BYTE_DTYPES))
@pytest.mark.parametrize("shape", _EMPTY_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_clone_of_an_empty_tensor_copies_nothing(
    device: str, dtype: lucid.dtype, shape: tuple[int, ...]
) -> None:
    x = lucid.zeros(shape, dtype=dtype, device=device)
    _poison()
    got = x.clone()
    assert tuple(got.shape) == shape and got.dtype == dtype and got.numel() == 0
    assert got.device == x.device


@pytest.mark.parametrize(("device", "dtype"), device_dtype_params(_BYTE_DTYPES))
@pytest.mark.parametrize(
    ("n", "m"), [(0, None), (0, 3), (3, 0), (0, 0), (1, 1), (2, 3), (3, 2)], ids=str
)
def test_eye_with_a_zero_extent_allocates_and_zeroes_nothing(
    device: str, dtype: lucid.dtype, n: int, m: int | None
) -> None:
    _poison()
    got = lucid.eye(n, m, dtype=dtype, device=device)
    cols = n if m is None else m
    assert tuple(got.shape) == (n, cols) and got.dtype == dtype
    expected = [[1 if i == j else 0 for j in range(cols)] for i in range(n)]
    assert got.tolist() == expected


_DIAG_DTYPES = [
    lucid.float32,
    lucid.float64,
    lucid.float16,
    lucid.bfloat16,
    lucid.int32,
    lucid.int64,
]


@pytest.mark.parametrize(("device", "dtype"), device_dtype_params(_DIAG_DTYPES))
@pytest.mark.parametrize("k", [0, 2, -2])
def test_diag_of_an_empty_vector_is_a_zero_matrix_of_the_offset_side(
    device: str, dtype: lucid.dtype, k: int
) -> None:
    # ``diag`` of a vector with no elements still lays out a (|k|, |k|) matrix: it zeroes a buffer
    # that is itself empty for k == 0, and reads a source that is null throughout.
    got = lucid.diag(lucid.zeros(0, dtype=dtype, device=device), k)
    assert tuple(got.shape) == (abs(k), abs(k)) and got.dtype == dtype
    assert _is_zero(got)


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float16, lucid.int32, lucid.int64])
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)], ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("k", [0, 1, -1, 5])
def test_diag_of_an_empty_matrix_extracts_nothing(
    device: str, dtype: lucid.dtype, shape: tuple[int, ...], k: int
) -> None:
    got = lucid.diag(lucid.zeros(*shape, dtype=dtype, device=device), k)
    assert tuple(got.shape) == (0,) and got.dtype == dtype


#: ``(base shape, dim, index shape)``: the base, the index, or both empty, the walk's three
#: extents (outer, index axis, inner) in turn zero.
SCATTER_CASES = [
    ((0, 3), 0, (0, 3)),
    ((3, 0), 1, (3, 0)),
    ((2, 3), 0, (0, 3)),
    ((2, 3), 1, (2, 0)),
    ((2, 0, 3), 1, (2, 0, 3)),
    ((2, 3, 0), 0, (1, 3, 0)),
    ((0, 3, 2), 2, (0, 3, 1)),
]


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.int32, lucid.int64])
@pytest.mark.parametrize(("base", "dim", "index"), SCATTER_CASES, ids=str)
@pytest.mark.parametrize("name", ["scatter_add", "scatter", "scatter_amax", "scatter_prod"])
def test_a_scatter_with_nothing_to_write_returns_the_base(
    device: str,
    dtype: lucid.dtype,
    base: tuple[int, ...],
    dim: int,
    index: tuple[int, ...],
    name: str,
) -> None:
    # The result starts as a copy of the base (a ``memcpy`` of a null buffer when the base has no
    # elements, ``memset`` for the accumulator) and then walks an index that has none.
    ops = {
        "scatter_add": lambda b, i, s: lucid.scatter_add(b, dim, i, s),
        "scatter": lambda b, i, s: lucid.scatter(b, dim, i, s),
        "scatter_amax": lambda b, i, s: lucid.scatter_reduce(b, dim, i, s, "amax"),
        "scatter_prod": lambda b, i, s: lucid.scatter_reduce(b, dim, i, s, "prod"),
    }
    x = lucid.ones(*base, dtype=dtype, device=device)
    idx = lucid.zeros(*index, dtype=_INDEX, device=device)
    src = lucid.zeros(*index, dtype=dtype, device=device)
    _poison()
    got = ops[name](x, idx, src)
    assert tuple(got.shape) == base and got.dtype == dtype
    assert got.reshape(-1).tolist() == [1] * x.numel()


@pytest.mark.parametrize(("base", "dim", "index"), SCATTER_CASES, ids=str)
def test_scatter_add_with_nothing_to_write_has_a_gradient_for_each_operand(
    device: str, base: tuple[int, ...], dim: int, index: tuple[int, ...]
) -> None:
    x = lucid.ones(*base, device=device, requires_grad=True)
    src = lucid.ones(*index, device=device, requires_grad=True)
    idx = lucid.zeros(*index, dtype=_INDEX, device=device)
    lucid.scatter_add(x, dim, idx, src).sum().backward()
    assert tuple(_grad_of(x).shape) == base
    assert tuple(_grad_of(src).shape) == index
    assert _grad_of(x).reshape(-1).tolist() == [1.0] * x.numel()


@pytest.mark.parametrize(
    "shape", [(0,), (2, 0), (0, 3), (0, 0)], ids=lambda s: "x".join(map(str, s))
)
@pytest.mark.parametrize("classes", [1, 4])
def test_one_hot_of_no_indices_is_empty(device: str, shape: tuple[int, ...], classes: int) -> None:
    got = F.one_hot(lucid.zeros(*shape, dtype=_INDEX, device=device), classes)
    assert tuple(got.shape) == (*shape, classes) and got.numel() == 0
    assert got.dtype == _INDEX


def test_one_hot_still_sets_the_hot_entry_beside_the_empty_cases(device: str) -> None:
    got = F.one_hot(lucid.tensor([2, 0], dtype=_INDEX, device=device), 3)
    assert got.tolist() == [[0, 0, 1], [1, 0, 0]]


#: ``(index shape, weight shape)``: no indices, a zero-width table, a table of no rows, both.
EMBEDDING_CASES = [
    ((0,), (5, 4)),
    ((2, 0), (5, 4)),
    ((3,), (5, 0)),
    ((2, 3), (5, 0)),
    ((0,), (0, 4)),
    ((0,), (5, 0)),
    ((0, 2), (0, 0)),
]


@pytest.mark.parametrize(
    ("index", "weight", "padding_idx"),
    [
        (index, weight, padding_idx)
        for index, weight in EMBEDDING_CASES
        for padding_idx in (None, 0)
        if padding_idx is None or weight[0] > 0  # a padding row needs a table row
    ],
    ids=str,
)
def test_embedding_over_nothing_gathers_and_scatters_nothing(
    device: str, index: tuple[int, ...], weight: tuple[int, ...], padding_idx: int | None
) -> None:
    # Forward copies a row of ``D * itemsize`` bytes per index (0 for D == 0), backward zeroes the
    # (N, D) gradient before adding rows into it: both pass a buffer that is null here.
    table = lucid.ones(*weight, device=device, requires_grad=True)
    ids = lucid.zeros(*index, dtype=_INDEX, device=device)
    _poison()
    out = F.embedding(ids, table, padding_idx=padding_idx)
    assert tuple(out.shape) == (*index, weight[1])
    out.sum().backward()
    assert tuple(_grad_of(table).shape) == weight
    if weight[1] == 0 or 0 in index:
        assert _is_zero(_grad_of(table))


def test_embedding_still_copies_rows_beside_the_empty_cases(device: str) -> None:
    table = lucid.arange(12.0, device=device).reshape(4, 3)
    got = F.embedding(lucid.tensor([3, 1], dtype=_INDEX, device=device), table)
    assert got.tolist() == [[9.0, 10.0, 11.0], [3.0, 4.0, 5.0]]


#: ``(indices, offsets, weight shape)``: no indices with no bags, with one empty bag, with two,
#: and a table whose rows have no width.
EMBEDDING_BAG_CASES = [
    ([], [], (5, 4)),
    ([], [0], (5, 4)),
    ([], [0, 0], (5, 4)),
    ([1, 2, 3], [0], (5, 0)),
    ([], [0], (0, 4)),
    ([], [0, 0], (5, 0)),
]


@pytest.mark.parametrize(("indices", "offsets", "weight"), EMBEDDING_BAG_CASES, ids=str)
@pytest.mark.parametrize("mode", ["sum", "mean", "max"])
def test_embedding_bag_of_empty_bags_is_zero_and_has_a_gradient(
    device: str, indices: list[int], offsets: list[int], weight: tuple[int, ...], mode: str
) -> None:
    table = lucid.ones(*weight, device=device, requires_grad=True)
    ids = lucid.tensor(indices, dtype=_INDEX, device=device).reshape(len(indices))
    offs = lucid.tensor(offsets, dtype=_INDEX, device=device).reshape(len(offsets))
    _poison()
    out = F.embedding_bag(ids, table, offs, mode=mode)
    assert tuple(out.shape) == (len(offsets), weight[1])
    if not indices:
        assert _is_zero(out)
    out.sum().backward()
    assert tuple(_grad_of(table).shape) == weight
    if weight[1] == 0 or not indices:
        assert _is_zero(_grad_of(table))


#: Spatial inputs with a zero batch or a zero channel count, by number of spatial axes.  The pooling
#: window and the resampling factor are valid for the spatial extent; only B or C is empty.
SPATIAL_EMPTY = [
    ((0, 3, 8), 1),
    ((2, 0, 8), 1),
    ((0, 3, 8, 6), 2),
    ((2, 0, 8, 6), 2),
    ((0, 3, 4, 6, 6), 3),
    ((2, 0, 4, 6, 6), 3),
]

_POOLS: dict[str, Callable[[lucid.Tensor, int], lucid.Tensor]] = {
    "max_pool": lambda x, n: getattr(F, f"max_pool{n}d")(x, 2),
    "avg_pool": lambda x, n: getattr(F, f"avg_pool{n}d")(x, 2),
    "avg_pool_padded": lambda x, n: getattr(F, f"avg_pool{n}d")(x, 3, 2, 1),
    "max_pool_padded": lambda x, n: getattr(F, f"max_pool{n}d")(x, 3, 2, 1),
}

#: Resampling modes by the number of spatial axes they accept.
_RESAMPLE = {1: ["nearest", "linear"], 2: ["nearest", "bilinear"], 3: ["nearest", "trilinear"]}


@pytest.mark.parametrize(("shape", "spatial"), SPATIAL_EMPTY, ids=lambda v: str(v))
@pytest.mark.parametrize("name", list(_POOLS))
def test_a_pooling_backward_over_an_empty_batch_or_channel_is_empty(
    device: str, shape: tuple[int, ...], spatial: int, name: str
) -> None:
    # Backward allocates a zeroed (B, C, *spatial) gradient: no bytes, and no pointer.
    x = lucid.ones(*shape, device=device, requires_grad=True)
    _poison()
    out = _POOLS[name](x, spatial)
    assert out.numel() == 0 and out.shape[:2] == x.shape[:2]
    out.sum().backward()
    assert tuple(_grad_of(x).shape) == shape


@pytest.mark.parametrize(("shape", "spatial"), SPATIAL_EMPTY, ids=lambda v: str(v))
def test_a_resampling_backward_over_an_empty_batch_or_channel_is_empty(
    device: str, shape: tuple[int, ...], spatial: int
) -> None:
    for mode in _RESAMPLE[spatial]:
        x = lucid.ones(*shape, device=device, requires_grad=True)
        kwargs = {} if mode == "nearest" else {"align_corners": False}
        out = F.interpolate(x, scale_factor=2.0, mode=mode, **kwargs)
        assert out.numel() == 0 and out.shape[:2] == x.shape[:2]
        out.sum().backward()
        assert tuple(_grad_of(x).shape) == shape


#: ``(input shape, grid shape)``: a zero batch, a zero channel count, and a grid with no
#: samples over an input that has some -- whose gradient is then a non-empty block of zeros.
GRID_CASES = [
    ((0, 3, 4, 4), (0, 5, 5, 2)),
    ((2, 0, 4, 4), (2, 5, 5, 2)),
    ((2, 3, 4, 4), (2, 0, 5, 2)),
    ((2, 3, 4, 4), (2, 5, 0, 2)),
]


@pytest.mark.parametrize(("x_shape", "grid_shape"), GRID_CASES, ids=str)
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_grid_sample_backward_with_nothing_to_sample_zeroes_the_input_gradient(
    device: str,
    x_shape: tuple[int, ...],
    grid_shape: tuple[int, ...],
    align_corners: bool,
    mode: str,
) -> None:
    x = lucid.ones(*x_shape, device=device, requires_grad=True)
    grid = lucid.zeros(*grid_shape, device=device, requires_grad=True)
    _poison()
    out = F.grid_sample(x, grid, mode=mode, align_corners=align_corners)
    assert out.numel() == 0
    out.sum().backward()
    assert tuple(_grad_of(x).shape) == x_shape and _is_zero(_grad_of(x))
    assert tuple(_grad_of(grid).shape) == grid_shape


@pytest.mark.parametrize("size", [(0, 3, 4, 4), (2, 3, 0, 4), (2, 3, 4, 0)], ids=str)
def test_affine_grid_refuses_a_size_with_no_samples(device: str, size: tuple[int, ...]) -> None:
    # Reached only through this refusal: ``affine_grid_backward`` zeroes ``N * 6`` values, which is
    # no bytes for a zero batch, and the op never gets that far.
    theta = lucid.zeros(size[0], 2, 3, device=device, requires_grad=True)
    with pytest.raises(ValueError, match="positive"):
        F.affine_grid(theta, size, align_corners=False)


def _z(
    device: str, *shape: int, dtype: lucid.dtype = lucid.float32, grad: bool = False
) -> lucid.Tensor:
    return lucid.zeros(*shape, dtype=dtype, device=device, requires_grad=grad)


def _grad_through(
    device: str, shape: tuple[int, ...], op: Callable[[lucid.Tensor], lucid.Tensor]
) -> lucid.Tensor:
    """The gradient ``op`` sends back to a zero input of ``shape``."""
    x = _z(device, *shape, grad=True)
    op(x).sum().backward()
    return _grad_of(x)


def _no_index(device: str, *shape: int) -> lucid.Tensor:
    return _z(device, *shape, dtype=_INDEX)


#: The other raw ``memset`` / ``memcpy`` sites LCD-1126 routed through the owners, each driven with
#: an operand that has no elements: ``name -> (what it computes on a device, the shape it answers)``.
#: Forward ops answer their output; the ``*_backward`` rows answer the gradient of the input.
OTHER_BYTE_SITES: dict[str, tuple[Callable[[str], lucid.Tensor], tuple[int, ...]]] = {
    "meshgrid[ij]": (lambda d: lucid.meshgrid(_z(d, 0), _z(d, 3), indexing="ij")[1], (0, 3)),
    "meshgrid[xy]": (lambda d: lucid.meshgrid(_z(d, 0), _z(d, 3), indexing="xy")[0], (3, 0)),
    "contiguous[transposed]": (lambda d: _z(d, 0, 3).mT.contiguous(), (3, 0)),
    "to[same dtype, copy]": (lambda d: _z(d, 0, 3).to(lucid.float32, copy=True), (0, 3)),
    "nan_to_num[int]": (lambda d: lucid.nan_to_num(_z(d, 0, 3, dtype=lucid.int32)), (0, 3)),
    "nan_to_num[float]": (lambda d: lucid.nan_to_num(_z(d, 0, 3)), (0, 3)),
    "reshape": (lambda d: _z(d, 0, 3).reshape(3, 0), (3, 0)),
    "roll[no shift]": (lambda d: lucid.roll(_z(d, 0, 3), 0, 0), (0, 3)),
    "masked_select[empty]": (
        lambda d: lucid.masked_select(_z(d, 0, 3), _z(d, 0, 3, dtype=lucid.bool)),
        (0,),
    ),
    "masked_select[none true]": (
        lambda d: lucid.masked_select(_z(d, 2, 3), _z(d, 2, 3, dtype=lucid.bool)),
        (0,),
    ),
    "gather": (lambda d: lucid.gather(_z(d, 0, 3), 0, _no_index(d, 0, 3)), (0, 3)),
    "index_select": (lambda d: lucid.index_select(_z(d, 0, 3), 0, _no_index(d, 0)), (0, 3)),
    "take_along_dim": (lambda d: lucid.take_along_dim(_z(d, 2, 3), _no_index(d, 2, 0), 1), (2, 0)),
    "index_add": (lambda d: lucid.index_add(_z(d, 2, 3), 0, _no_index(d, 0), _z(d, 0, 3)), (2, 3)),
    "histc": (lambda d: lucid.histc(_z(d, 0), bins=4, min=0, max=1), (4,)),
    "unfold": (lambda d: F.unfold(_z(d, 0, 3, 8, 8), 3), (0, 27, 36)),
    "fold": (lambda d: F.fold(_z(d, 0, 27, 36), (8, 8), 3), (0, 3, 8, 8)),
    "pad[reflect]": (lambda d: F.pad(_z(d, 0, 3, 4), (1, 1), mode="reflect"), (0, 3, 6)),
    "pad[replicate]": (lambda d: F.pad(_z(d, 0, 3, 4), (1, 1), mode="replicate"), (0, 3, 6)),
    "bmm[no contraction]": (lambda d: lucid.bmm(_z(d, 2, 3, 0), _z(d, 2, 0, 2)), (2, 3, 2)),
    "trace_backward": (lambda d: _grad_through(d, (0, 3), lucid.trace), (0, 3)),
    "broadcast_backward": (
        lambda d: _grad_through(d, (0, 1), lambda x: x + _z(d, 1, 3, grad=True)),
        (0, 1),
    ),
    "mm_backward[no contraction]": (
        lambda d: _grad_through(d, (3, 0), lambda x: lucid.mm(x, _z(d, 0, 2, grad=True))),
        (3, 0),
    ),
    "conv2d_backward[empty batch]": (
        lambda d: _grad_through(d, (0, 3, 8, 8), lambda x: F.conv2d(x, _z(d, 4, 3, 3, 3))),
        (0, 3, 8, 8),
    ),
    "conv1d_backward[empty batch]": (
        lambda d: _grad_through(d, (0, 3, 8), lambda x: F.conv1d(x, _z(d, 4, 3, 3))),
        (0, 3, 8),
    ),
    "conv_transpose2d_backward[empty batch]": (
        lambda d: _grad_through(
            d, (0, 3, 8, 8), lambda x: F.conv_transpose2d(x, _z(d, 3, 4, 3, 3))
        ),
        (0, 3, 8, 8),
    ),
    "cross_entropy_backward[mean]": (
        lambda d: _grad_through(d, (0, 5), lambda x: F.cross_entropy(x, _no_index(d, 0))),
        (0, 5),
    ),
    "cross_entropy_backward[none]": (
        lambda d: _grad_through(
            d, (0, 5), lambda x: F.cross_entropy(x, _no_index(d, 0), reduction="none")
        ),
        (0, 5),
    ),
    "nll_loss_backward[mean]": (
        lambda d: _grad_through(d, (0, 5), lambda x: F.nll_loss(x, _no_index(d, 0))),
        (0, 5),
    ),
    "nll_loss_backward[none]": (
        lambda d: _grad_through(
            d, (0, 5), lambda x: F.nll_loss(x, _no_index(d, 0), reduction="none")
        ),
        (0, 5),
    ),
    "layer_norm_backward[empty batch]": (
        lambda d: _grad_through(
            d, (0, 4), lambda x: F.layer_norm(x, (4,), lucid.ones(4, device=d), _z(d, 4))
        ),
        (0, 4),
    ),
    "layer_norm_backward[empty feature]": (
        lambda d: _grad_through(d, (2, 0), lambda x: F.layer_norm(x, (0,))),
        (2, 0),
    ),
    "group_norm_backward[empty batch]": (
        lambda d: _grad_through(
            d, (0, 4, 3), lambda x: F.group_norm(x, 2, lucid.ones(4, device=d), _z(d, 4))
        ),
        (0, 4, 3),
    ),
    "batch_norm_backward[empty batch]": (
        lambda d: _grad_through(
            d,
            (0, 4, 3),
            lambda x: F.batch_norm(x, None, None, lucid.ones(4, device=d), _z(d, 4), training=True),
        ),
        (0, 4, 3),
    ),
    "rms_norm_backward[empty batch]": (
        lambda d: _grad_through(d, (0, 4), lambda x: F.rms_norm(x, (4,), lucid.ones(4, device=d))),
        (0, 4),
    ),
    "sdpa_backward[no keys]": (
        lambda d: _grad_through(
            d,
            (2, 3, 4),
            lambda q: F.scaled_dot_product_attention(q, _z(d, 2, 0, 4), _z(d, 2, 0, 4)),
        ),
        (2, 3, 4),
    ),
    "sdpa_backward[no batch]": (
        lambda d: _grad_through(
            d,
            (0, 3, 4),
            lambda q: F.scaled_dot_product_attention(q, _z(d, 0, 3, 4), _z(d, 0, 3, 4)),
        ),
        (0, 3, 4),
    ),
    "sdpa_backward[no queries]": (
        lambda d: _grad_through(
            d, (2, 3, 4), lambda k: F.scaled_dot_product_attention(_z(d, 2, 0, 4), k, k)
        ),
        (2, 3, 4),
    ),
}


@pytest.mark.parametrize("name", list(OTHER_BYTE_SITES))
def test_the_other_buffer_routines_leave_an_empty_operand_alone(device: str, name: str) -> None:
    build, shape = OTHER_BYTE_SITES[name]
    _poison()
    got = build(device)
    assert tuple(got.shape) == shape, name


#: Factorisations of a matrix with no rows or no columns.  The matrix routines copy their result
#: out of a staging vector whose ``data()`` is null for no elements.
FACTORISATIONS: dict[str, tuple[Callable[[str], lucid.Tensor], tuple[int, ...]]] = {
    "qr[no rows]": (lambda d: LA.qr(_z(d, 0, 3))[1], (0, 3)),
    "qr[no columns]": (lambda d: LA.qr(_z(d, 3, 0))[0], (3, 0)),
    "svd[no rows]": (lambda d: LA.svd(_z(d, 0, 3))[1], (0,)),
    "svd[no columns]": (lambda d: LA.svd(_z(d, 3, 0))[1], (0,)),
    "inv": (lambda d: LA.inv(_z(d, 0, 0)), (0, 0)),
    "solve": (lambda d: LA.solve(_z(d, 0, 0), _z(d, 0, 2)), (0, 2)),
    "cholesky": (lambda d: LA.cholesky(_z(d, 0, 0)), (0, 0)),
    "det": (lambda d: LA.det(_z(d, 0, 0)), ()),
}


@pytest.mark.parametrize("name", list(FACTORISATIONS))
def test_a_factorisation_of_an_empty_matrix_answers_empty(device: str, name: str) -> None:
    build, shape = FACTORISATIONS[name]
    assert tuple(build(device).shape) == shape, name
