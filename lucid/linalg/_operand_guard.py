"""Which operands the ``linalg`` solvers and factorisations refuse, in the reference's order.

``solve``, ``solve_ex`` and ``lstsq`` read a 1-D right-hand side as one vector.
``solve_triangular``, ``lu_solve`` and ``ldl_solve`` do not: the reference takes a
matrix ``B`` of at least two dimensions there and refuses anything else, so a
vector has to be given its column (``b.unsqueeze(-1)``) first.  The engine's
right-hand-side contract is the wider one ``solve`` needs, so a public wrapper
that is narrower says so here, before the engine reads the operands.

With two things wrong, which one is reported is part of the contract, so each
entry runs its checks in the reference's order.  Every check reads shapes and
dtypes only, never values, so none of them syncs a device.

A refusal is a ``ShapeMismatch`` (a ``RuntimeError`` and a ``ValueError``) or a
``DtypeMismatch`` (a ``RuntimeError`` and a ``TypeError``) with the reference's
message; ``ldl_solve``'s vector right-hand side and a 0-d pivot vector are an
``IndexError``, which is what the reference raises there.
"""

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._dtype import bool_, int8, int16, int32, int64
from lucid._ops._bool_refusal import refuse, refuse_declared
from lucid._tensor._indexing import broadcast_shapes
from lucid._tensor.tensor import Tensor

_PIVOT_DTYPES = (int8, int16, int32, int64)


def _name(t: Tensor) -> str:
    """``t``'s dtype as a refusal spells it: ``float32``, not ``lucid.float32``."""
    return str(t.dtype).removeprefix("lucid.")


def _require_matrix(op: str, name: str, t: Tensor) -> None:
    """Refuse ``t`` of fewer than two dimensions."""
    if len(t.shape) < 2:
        raise _C_engine.ShapeMismatch(
            f"{op}: The input tensor {name} must have at least 2 dimensions."
        )


def _require_square(op: str, a: Tensor) -> None:
    """Refuse an ``a`` that is not a matrix or a batch of square ones."""
    _require_matrix(op, "A", a)
    n, cols = a.shape[-2], a.shape[-1]
    if n != cols:
        raise _C_engine.ShapeMismatch(
            f"{op}: A must be batches of square matrices, but they are {n} by {cols} matrices"
        )


def _require_lu_input(op: str, a: Tensor) -> None:
    """Refuse what ``lu`` and ``lu_factor`` cannot factor, in their reference's words."""
    if len(a.shape) < 2:
        raise _C_engine.ShapeMismatch(
            f"{op}: Expected tensor with 2 or more dimensions. "
            f"Got size: {list(a.shape)} instead"
        )


def _require_same_dtype(op: str, name: str, a: Tensor, b: Tensor) -> None:
    """Refuse a right-hand side of another dtype than the factor it is solved against."""
    if a.dtype != b.dtype:
        raise _C_engine.DtypeMismatch(
            f"{op}: expected {name} and B to have the same dtype, "
            f"but found {_name(a)} and {_name(b)}"
        )


def _require_broadcastable(matrix_batch: tuple[int, ...], rhs_batch: tuple[int, ...]) -> None:
    """Refuse batch shapes that do not broadcast, naming the last axis that disagrees.

    The reference words it as tensor ``a`` = the right-hand side and tensor ``b`` = the
    matrix, and counts the axis in the broadcast batch.
    """
    ndim = max(len(matrix_batch), len(rhs_batch))
    matrix_pad, rhs_pad = ndim - len(matrix_batch), ndim - len(rhs_batch)
    for axis in range(ndim - 1, -1, -1):
        matrix_size = matrix_batch[axis - matrix_pad] if axis >= matrix_pad else 1
        rhs_size = rhs_batch[axis - rhs_pad] if axis >= rhs_pad else 1
        if matrix_size != rhs_size and matrix_size != 1 and rhs_size != 1:
            raise _C_engine.ShapeMismatch(
                f"The size of tensor a ({rhs_size}) must match the size of tensor b "
                f"({matrix_size}) at non-singleton dimension {axis}"
            )


def _require_extent(op: str, n: int, rows: int, cols: int, *, left: bool) -> None:
    """Refuse a ``rows × cols`` right-hand side that does not fit an ``n × n`` matrix."""
    if (rows if left else cols) != n:
        equation = "AX = B" if left else "XA = B"
        raise _C_engine.ShapeMismatch(
            f"{op}: Incompatible shapes of A and B for the equation {equation} "
            f"({n}x{n} and {rows}x{cols})"
        )


def _require_triangular_system(op: str, a: Tensor, b: Tensor, *, left: bool) -> None:
    """Refuse the operands of ``solve_triangular(a, b, left=left)`` the reference refuses.

    Checked in the reference's order: the matrix's rank, then that it is square, the
    right-hand side's rank, whether its rows (columns, for ``left=False``) fit the
    matrix, and last whether the batch dimensions broadcast.
    """
    _require_square(op, a)
    _require_matrix(op, "B", b)
    _require_extent(op, a.shape[-1], b.shape[-2], b.shape[-1], left=left)
    _require_broadcastable(tuple(a.shape[:-2]), tuple(b.shape[:-2]))


def _check_solve_shapes(a: Tensor, b: Tensor, *, left: bool) -> None:
    """Refuse the shapes ``solve(a, b, left=left)`` cannot read.

    ``b`` is a vector (or a batch of them) when it is 1-D or shaped ``a.shape[:-1]``,
    and a vector is read as one column, which ``left=False`` has no use for.
    """
    op = "linalg.solve"
    _require_square(op, a)
    if len(b.shape) == 0:
        _require_matrix(op, "B", b)
    a_shape, b_shape = tuple(a.shape), tuple(b.shape)
    n = a_shape[-1]
    vector = len(b_shape) == 1 or b_shape == a_shape[:-1]
    rows, cols = (b_shape[-1], 1) if vector else (b_shape[-2], b_shape[-1])
    if vector and not left and n == 1 and rows == 1:
        raise _C_engine.ShapeMismatch(
            f"{op}: Vector broadcasting of the left hand side is not supported for "
            f"left=False. In this case linalg.solve is equivalent to B / A.squeeze(-1)"
        )
    _require_extent(op, n, rows, cols, left=left)
    _require_broadcastable(a_shape[:-2], b_shape[: -1 if vector else -2])


def _check_lu_solve_operands(lu: Tensor, pivots: Tensor, b: Tensor, *, left: bool) -> None:
    """Refuse the operands ``lu_solve`` cannot read, in the reference's order.

    The factor's and the pivots' dtypes come first, then the factor's shape, the
    right-hand side's, and last the pivots' shape and the batch.  The pivots' *values*
    are not read here.
    """
    op = "linalg.lu_solve"
    # A bool factor is left to the engine, which words it as a missing kernel.
    if lu.dtype != bool_:
        refuse_declared("lu_solve", lu)
    _require_same_dtype(op, "LU", lu, b)
    if pivots.dtype not in _PIVOT_DTYPES:
        raise _C_engine.DtypeMismatch(
            f"{op}: pivots should be a Tensor of scalar type int32, got {_name(pivots)}; "
            f"pass the vector returned by lu_factor"
        )
    _require_square(op, lu)
    _require_matrix(op, "B", b)
    n = lu.shape[-1]
    _require_extent(op, n, b.shape[-2], b.shape[-1], left=left)
    if len(pivots.shape) == 0:
        raise _C_engine.IndexError("Dimension specified as -1 but tensor has no dimensions")
    if pivots.shape[-1] != n:
        raise _C_engine.ShapeMismatch(
            f"{op}: Number of pivots per batch should be same as the dimension of the matrix"
        )
    if tuple(pivots.shape) != tuple(lu.shape[:-1]):
        raise _C_engine.ShapeMismatch(
            f"{op}: Expected LU.shape[:-1] and pivots.shape to be the same, "
            f"but got pivots with shape {list(pivots.shape)} instead"
        )
    _require_broadcastable(tuple(lu.shape[:-2]), tuple(b.shape[:-2]))


def _require_ldl_rhs(b: Tensor) -> None:
    """Refuse the right-hand side ``ldl_solve`` cannot read, as the reference's index error."""
    if b.ndim == 0:
        raise _C_engine.IndexError("Dimension specified as -2 but tensor has no dimensions")
    if b.ndim == 1:
        raise _C_engine.IndexError(
            "Dimension out of range (expected to be in range of [-1, 0], but got -2)"
        )


def _check_ldl_solve_operands(ld: Tensor, pivots: Tensor, b: Tensor) -> tuple[int, ...]:
    """Refuse the operands ``ldl_solve`` cannot read; the batch ``ld`` and ``b`` broadcast to."""
    op = "linalg.ldl_solve"
    _require_square(op, ld)
    refuse("ldl_solve", ld)
    _require_same_dtype(op, "LD", ld, b)
    _require_ldl_rhs(b)
    n, rows = ld.shape[-1], b.shape[-2]
    if rows != n:
        raise _C_engine.ShapeMismatch(
            f"Incompatible matrix sizes for {op}: each A matrix is {n} by {n} but "
            f"each b matrix is {rows} by {b.shape[-1]}"
        )
    if tuple(pivots.shape) != tuple(ld.shape[:-1]):
        raise _C_engine.ShapeMismatch(
            f"{op}: Expected LD.shape[:-1] and pivots.shape to be the same, "
            f"but got pivots with shape {list(pivots.shape)} instead"
        )
    if pivots.dtype not in _PIVOT_DTYPES:
        raise _C_engine.DtypeMismatch(
            f"{op}: Expected pivots to be integers. Got {pivots.dtype}; "
            f"pass the vector returned by ldl_factor"
        )
    ld_batch, b_batch = tuple(ld.shape[:-2]), tuple(b.shape[:-2])
    _require_broadcastable(ld_batch, b_batch)
    return tuple(broadcast_shapes(ld_batch, b_batch))


def _check_lstsq_operands(a: Tensor, b: Tensor) -> tuple[bool, tuple[int, ...]]:
    """Refuse the operands ``lstsq`` cannot read; ``(vec_rhs, b's batch shape)``.

    The dtype of ``a`` itself (bool, integer) is judged by the caller, after these
    checks and before the batch: that is where the reference reaches its kernel.
    """
    op = "linalg.lstsq"
    a_shape, b_shape = tuple(a.shape), tuple(b.shape)
    a_ndim, b_ndim = len(a_shape), len(b_shape)
    if a_ndim < 2:
        raise _C_engine.ShapeMismatch(f"{op}: input must have at least 2 dimensions.")
    if b_ndim < 1:
        raise _C_engine.ShapeMismatch(f"{op}: other must have at least 1 dimension.")
    if a.dtype != b.dtype:
        raise _C_engine.DtypeMismatch(
            f"{op}: Expected input and other to have the same dtype, but got input's "
            f"dtype {_name(a)} and other's dtype {_name(b)}"
        )
    if not 0 <= a_ndim - b_ndim <= 1:
        raise _C_engine.ShapeMismatch(
            f"{op}: input.dim() must be greater or equal to other.dim() and "
            f"(input.dim() - other.dim()) <= 1"
        )
    vec_rhs = b_ndim == 1 or (a_ndim - 1 == b_ndim and a_shape[:-2] == b_shape[:-1])
    axis = -1 if vec_rhs else -2
    if b_shape[axis] != a_shape[-2]:
        raise _C_engine.ShapeMismatch(f"{op}: input.size(-2) should match other.size({axis})")
    return vec_rhs, b_shape[:-1] if a_ndim > b_ndim else b_shape[:-2]


def _check_multi_dot(tensors: list[Tensor]) -> None:
    """Refuse a chain ``multi_dot`` cannot multiply.

    The two ends may be vectors, everything between them a matrix; then the dtypes
    have to agree, then each pair of neighbouring extents.
    """
    if len(tensors) == 0:
        raise _C_engine.ShapeMismatch("multi_dot(): expected at least 2 tensors but got 0")
    if len(tensors) == 1:
        return
    last = len(tensors) - 1
    for i in (0, last, *range(1, last)):
        rank = len(tensors[i].shape)
        if i in (0, last) and rank not in (1, 2):
            end = "first" if i == 0 else "last"
            raise _C_engine.ShapeMismatch(
                f"multi_dot(): the {end} tensor must be 1D or 2D but got {rank}D"
            )
        if i not in (0, last) and rank != 2:
            raise _C_engine.ShapeMismatch(f"multi_dot(): tensor {i} must be 2D but got {rank}D")
    for i, t in enumerate(tensors[1:], 1):
        if t.dtype != tensors[0].dtype:
            raise _C_engine.DtypeMismatch(
                f"multi_dot(): all tensors must have the same dtype but tensor 0 is "
                f"{_name(tensors[0])} and tensor {i} {_name(t)}"
            )
    for i in range(last):
        left, right = tensors[i].shape, tensors[i + 1].shape
        if left[-1] != right[0]:
            raise _C_engine.ShapeMismatch(
                f"multi_dot(): tensors {i} and {i + 1} with shapes {list(left)} and "
                f"{list(right)} cannot be multiplied"
            )


def _chain_product(x: Tensor, y: Tensor) -> Tensor:
    """``x @ y``, answering the empty bool product the engine has no kernel for."""
    if x.dtype == lucid.bool_ and not (x.numel() and y.numel()):
        shape = (*x.shape[:-1], *y.shape[1:])
        return lucid.zeros(*shape, dtype=x.dtype, device=x.device)
    return _wrap(_C_engine.matmul(_unwrap(x), _unwrap(y)))
