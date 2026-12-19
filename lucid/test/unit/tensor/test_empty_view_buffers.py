"""An empty view's storage offset against a buffer that is null (LCD-1047).

A CPU tensor with no elements has no buffer (``allocate_aligned_bytes(0)`` is a null pointer), and
a view of one still carries the offset its slice or ``as_strided`` gave it: ``empty(2, 0, 3)[:, :, 1:]``
starts one element in, ``as_strided((0,), (1,), 17)`` seventeen.  ``nullptr + offset`` is undefined
behaviour for any non-zero offset, read or not.  Every route that turns a view's buffer and offset
into a pointer -- NumPy and DLPack (which goes through NumPy), ``repr``, ``tolist``, pickling, a
copy, a ``.grad`` assignment, an in-place write -- has to leave an empty view's pointer alone.
``core/PointerOffset.h`` is where that is decided; the nightly sanitizer job runs this directory
under UBSan, and what is asserted here is the answer each route must still give.

The second half (LCD-1126) feeds those views to the kernels that copy or zero bytes -- ``clone``,
``diag``, ``scatter_add``, ``one_hot``, ``embedding`` and ``embedding_bag``, and the pooling,
resampling and grid-sampling backwards -- on both compute streams.  A view's pointer is the base
plus its offset, and ``memset`` / ``memcpy`` take neither a null base nor a null source whatever the
count, so each op has to skip the call, not just the arithmetic.
"""

import pickle
from collections.abc import Callable

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._fixtures.devices import device_dtype_params

#: Empty views at a non-zero offset.  The first four are views of an empty tensor, whose buffer is
#: null; the last is a control, an empty view into a buffer that exists.
VIEWS: dict[str, Callable[[], lucid.Tensor]] = {
    "slice-from-1": lambda: lucid.empty(2, 0, 3)[:, :, 1:],
    "slice-from-2": lambda: lucid.empty(2, 0, 3)[:, :, 2:],
    "narrow-wide": lambda: lucid.empty(4, 0, 3).narrow(2, 1, 2),
    "transposed-slice": lambda: lucid.empty(0, 5).mT[2:],
    "as_strided-17": lambda: lucid.empty(0).as_strided((0,), (1,), 17),
    "as_strided-5": lambda: lucid.empty(2, 0, 3).as_strided((0, 3), (3, 1), 5),
    "control-live-buffer": lambda: lucid.arange(12.0).reshape(3, 4)[1:2, 3:3],
}


def _nested_empty(shape: tuple[int, ...]) -> list[object]:
    """``tolist`` of an empty tensor of ``shape``: lists down to the first axis of length 0."""
    if shape[0] == 0:
        return []
    return [_nested_empty(shape[1:]) for _ in range(shape[0])]


@pytest.fixture(params=list(VIEWS))
def empty_view(request: pytest.FixtureRequest, device_cpu_only: str) -> lucid.Tensor:
    view = VIEWS[request.param]()
    assert view.numel() == 0
    assert view.storage_offset() > 0, "the case no longer exercises an offset into nothing"
    return view


def test_numpy_of_an_empty_view_is_an_empty_array(empty_view: lucid.Tensor) -> None:
    got = empty_view.numpy()
    assert got.shape == tuple(empty_view.shape)
    assert got.dtype == np.float32
    assert got.size == 0


def test_dlpack_of_an_empty_view_reaches_the_consumer(empty_view: lucid.Tensor) -> None:
    capsule = empty_view.__dlpack__()
    assert type(capsule).__name__ == "PyCapsule"
    got = np.from_dlpack(empty_view)
    assert got.shape == tuple(empty_view.shape)
    assert got.size == 0


def test_repr_str_and_tolist_of_an_empty_view(empty_view: lucid.Tensor) -> None:
    shape = tuple(empty_view.shape)
    assert repr(empty_view).startswith("tensor(")
    assert str(empty_view).startswith("tensor(")
    assert empty_view.tolist() == _nested_empty(shape)


def test_a_copy_of_an_empty_view_keeps_its_shape_and_dtype(empty_view: lucid.Tensor) -> None:
    shape = tuple(empty_view.shape)
    for copied in (
        empty_view.clone(),
        empty_view.contiguous(),
        empty_view.detach(),
        empty_view.to(lucid.float64),
        pickle.loads(pickle.dumps(empty_view)),
    ):
        assert tuple(copied.shape) == shape
        assert copied.numel() == 0
    assert empty_view.to(lucid.float64).dtype == lucid.float64


def test_an_empty_view_can_be_written_in_place(empty_view: lucid.Tensor) -> None:
    shape = tuple(empty_view.shape)
    empty_view.fill_(1.0)
    empty_view.zero_()
    empty_view.copy_(lucid.zeros(*shape))
    empty_view.add_(1.0)
    empty_view.mul_(2.0)
    empty_view[...] = 0.0
    assert tuple(empty_view.shape) == shape
    assert empty_view.numel() == 0


def test_an_empty_view_can_be_assigned_as_a_gradient(empty_view: lucid.Tensor) -> None:
    """``Tensor.grad = view`` keeps a contiguous view's own bytes: a window at its offset."""
    shape = tuple(empty_view.shape)
    param = lucid.zeros(*shape, requires_grad=True)
    param.grad = empty_view
    assert param.grad is not None
    assert tuple(param.grad.shape) == shape


def test_an_op_on_an_empty_view_answers_as_on_a_dense_empty(empty_view: lucid.Tensor) -> None:
    shape = tuple(empty_view.shape)
    assert float(empty_view.sum().item()) == 0.0
    assert tuple((empty_view + 1.0).shape) == shape
    assert tuple(empty_view.reshape(-1).shape) == (0,)
    assert tuple(empty_view.unsqueeze(0).shape) == (1, *shape)


# ---------------------------------------------------------------------------------------------
# the byte routines (memset / memcpy) on an empty view (LCD-1126)
# ---------------------------------------------------------------------------------------------

_INDEX = lucid.int64

#: Empty integer views at a non-zero offset: of an empty tensor (null buffer) and, as a control,
#: of one that has a buffer.  ``device`` is where the tensor lives.
INDEX_VIEWS: dict[str, Callable[[str], lucid.Tensor]] = {
    "slice": lambda d: lucid.zeros(2, 0, 3, dtype=_INDEX, device=d)[:, :, 1:],
    "as_strided": lambda d: lucid.zeros(0, dtype=_INDEX, device=d).as_strided((0,), (1,), 17),
    "live-buffer": lambda d: lucid.zeros(5, dtype=_INDEX, device=d)[5:],
}

#: Empty float views at a non-zero offset, with batch (or channel) and a spatial axis cut.
PLANE_VIEWS: dict[str, Callable[[str], lucid.Tensor]] = {
    "batch": lambda d: lucid.zeros(0, 3, 8, 8, device=d)[:, :, 2:],
    "channel": lambda d: lucid.zeros(2, 0, 8, 8, device=d)[:, :, 1:],
    "live-buffer": lambda d: lucid.zeros(4, 3, 8, 8, device=d)[4:, :, 2:],
}


def _require_offset(view: lucid.Tensor) -> lucid.Tensor:
    assert view.numel() == 0
    assert view.storage_offset() > 0, "the case no longer exercises an offset into nothing"
    return view


@pytest.mark.parametrize("name", list(INDEX_VIEWS))
def test_one_hot_of_an_empty_index_view(device: str, name: str) -> None:
    view = _require_offset(INDEX_VIEWS[name](device))
    got = F.one_hot(view, 4)
    assert tuple(got.shape) == (*view.shape, 4) and got.numel() == 0


@pytest.mark.parametrize("name", list(INDEX_VIEWS))
@pytest.mark.parametrize("width", [0, 4])
def test_embedding_of_an_empty_index_view(device: str, name: str, width: int) -> None:
    view = _require_offset(INDEX_VIEWS[name](device))
    table = lucid.ones(5, width, device=device, requires_grad=True)
    out = F.embedding(view, table)
    assert tuple(out.shape) == (*view.shape, width)
    out.sum().backward()
    assert table.grad is not None and tuple(table.grad.shape) == (5, width)
    assert all(v == 0.0 for v in table.grad.reshape(-1).tolist())


def test_embedding_over_an_empty_table_view(device: str) -> None:
    """The table is the view: no rows and a column slice, so its pointer is null plus a column."""
    table = _require_offset(lucid.zeros(0, 4, device=device)[:, 1:])
    out = F.embedding(lucid.zeros(0, dtype=_INDEX, device=device), table)
    assert tuple(out.shape) == (0, 3)


@pytest.mark.parametrize("mode", ["sum", "mean", "max"])
def test_embedding_bag_of_an_empty_index_view(device: str, mode: str) -> None:
    view = _require_offset(INDEX_VIEWS["as_strided"](device))
    offsets = lucid.zeros(1, dtype=_INDEX, device=device)
    table = lucid.ones(5, 4, device=device, requires_grad=True)
    out = F.embedding_bag(view, table, offsets, mode=mode)
    assert tuple(out.shape) == (1, 4)
    assert all(v == 0.0 for v in out.reshape(-1).tolist())
    out.sum().backward()
    assert table.grad is not None and tuple(table.grad.shape) == (5, 4)


@pytest.mark.parametrize("name", ["slice", "as_strided"])
def test_scatter_add_of_empty_index_and_source_views(device: str, name: str) -> None:
    index = _require_offset(INDEX_VIEWS[name](device))
    src = lucid.ones(*index.shape, device=device, requires_grad=True)
    base = lucid.ones(*([2] * (index.ndim - 1)), 3, device=device, requires_grad=True)
    got = lucid.scatter_add(base, -1, index, src)
    assert tuple(got.shape) == tuple(base.shape)
    assert all(v == 1.0 for v in got.reshape(-1).tolist())
    got.sum().backward()
    assert src.grad is not None and tuple(src.grad.shape) == tuple(src.shape)


@pytest.mark.parametrize(("device", "dtype"), device_dtype_params([lucid.float32, lucid.int64]))
def test_diag_of_an_empty_view(device: str, dtype: lucid.dtype) -> None:
    vector = _require_offset(lucid.zeros(0, dtype=dtype, device=device).as_strided((0,), (1,), 4))
    assert tuple(lucid.diag(vector, 1).shape) == (1, 1)
    matrix = _require_offset(lucid.zeros(0, 3, dtype=dtype, device=device)[:, 1:])
    assert tuple(lucid.diag(matrix).shape) == (0,)


@pytest.mark.parametrize("name", list(PLANE_VIEWS))
def test_pooling_and_resampling_backward_of_an_empty_view(device: str, name: str) -> None:
    for build in (
        lambda x: F.max_pool2d(x, 2),
        lambda x: F.avg_pool2d(x, 2),
        lambda x: F.interpolate(x, scale_factor=2.0, mode="nearest"),
        lambda x: F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False),
    ):
        view = PLANE_VIEWS[name](device)
        if name != "live-buffer":
            _require_offset(view)
        view.requires_grad_(True)
        build(view).sum().backward()
        assert view.grad is not None and tuple(view.grad.shape) == tuple(view.shape)


@pytest.mark.parametrize("name", ["batch", "channel"])
def test_grid_sample_backward_of_an_empty_view(device: str, name: str) -> None:
    view = _require_offset(PLANE_VIEWS[name](device))
    view.requires_grad_(True)
    grid = lucid.zeros(view.shape[0], 5, 5, 2, device=device, requires_grad=True)
    F.grid_sample(view, grid, align_corners=False).sum().backward()
    assert view.grad is not None and tuple(view.grad.shape) == tuple(view.shape)


@pytest.mark.parametrize("name", ["slice", "as_strided"])
def test_clone_of_an_empty_integer_view_on_each_device(device: str, name: str) -> None:
    view = _require_offset(INDEX_VIEWS[name](device))
    copy = view.clone()
    assert tuple(copy.shape) == tuple(view.shape) and copy.dtype == _INDEX and copy.numel() == 0
