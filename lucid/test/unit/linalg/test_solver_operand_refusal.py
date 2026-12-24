"""The triangular, LU and LDL solves refuse the operands the reference refuses (LCD-1083).

``solve``, ``solve_ex`` and ``lstsq`` read a 1-D right-hand side as a vector.
``solve_triangular``, ``lu_solve`` and ``ldl_solve`` do not: the reference takes a
matrix ``B`` of two or more dimensions there, and Lucid answered a vector anyway
(``solve_triangular(A, ones(3), upper=True)`` returned a ``(3,)`` solution where the
reference raises).  Each refusal here is held to the reference's exception class and
message, on every device and dtype the op holds; the spellings that stay legal are held
to the reference's result shape, so a guard that over-refuses fails as loudly as one that
under-refuses.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
import lucid.linalg as LA
from lucid.test._fixtures.devices import device_dtype_params

_REAL = (lucid.float32, lucid.float64)
_COMPLEX = (lucid.complex64, lucid.complex128)
_REAL_PLACEMENTS = device_dtype_params(_REAL)
_PLACEMENTS = device_dtype_params(_REAL + _COMPLEX)

N = 3


def _array(shape: tuple[int, ...], dtype_name: str) -> np.ndarray:
    """Operands whose values rarely matter: a refusal is raised before they are read.

    The accepted spellings do read them, so a matrix is ``3 I`` (its leading block, when
    not square) — full rank, and triangular whichever triangle is read.
    """
    np_dtype = np.complex128 if dtype_name.startswith("complex") else np.float64
    if len(shape) < 2:
        return np.ones(shape, dtype=np_dtype)
    return np.broadcast_to(3 * np.eye(shape[-2], shape[-1], dtype=np_dtype), shape).copy()


def _tensor(lib: ModuleType, shape: tuple[int, ...], dtype_name: str, device: str) -> Any:
    arr = _array(shape, dtype_name)
    if lib is lucid:
        return lucid.tensor(arr, dtype=getattr(lucid, dtype_name), device=device)
    return lib.tensor(arr, dtype=getattr(lib, dtype_name))


def _pivots(lib: ModuleType, batch: tuple[int, ...], device: str) -> Any:
    """The identity permutation, in LAPACK's 1-based ``int32``."""
    arr = np.broadcast_to(np.arange(1, N + 1, dtype=np.int32), (*batch, N)).copy()
    if lib is lucid:
        return lucid.tensor(arr, dtype=lucid.int32, device=device)
    return lib.tensor(arr, dtype=lib.int32)


@dataclass(frozen=True)
class _Case:
    """One call: the operands' shapes, and the options the op takes."""

    name: str
    a: tuple[int, ...]
    b: tuple[int, ...]
    options: dict[str, Any] = field(default_factory=dict)


def _solve_triangular(lib: ModuleType, case: _Case, name: str, device: str) -> Any:
    a, b = _tensor(lib, case.a, name, device), _tensor(lib, case.b, name, device)
    return lib.linalg.solve_triangular(a, b, upper=True, **case.options)


def _lu_solve(lib: ModuleType, case: _Case, name: str, device: str) -> Any:
    lu, b = _tensor(lib, case.a, name, device), _tensor(lib, case.b, name, device)
    return lib.linalg.lu_solve(lu, _pivots(lib, case.a[:-2], device), b, **case.options)


def _ldl_solve(lib: ModuleType, case: _Case, name: str, device: str) -> Any:
    ld, b = _tensor(lib, case.a, name, device), _tensor(lib, case.b, name, device)
    return lib.linalg.ldl_solve(ld, _pivots(lib, case.a[:-2], device), b, **case.options)


_Call = Callable[[ModuleType, _Case, str, str], Any]

#: Operand shapes the reference refuses for ``solve_triangular``, in its order of checks:
#: the matrix's rank, that it is square, the right-hand side's rank, its extent, the batch.
_TRIANGULAR_REFUSALS = [
    _Case("B 1-D", (N, N), (N,)),
    _Case("B 0-d", (N, N), ()),
    _Case("B 1-D, left=False", (N, N), (N,), {"left": False}),
    _Case("B 1-D against a batch of A", (2, N, N), (N,)),
    _Case("A 1-D", (N,), (N, 1)),
    _Case("A 0-d", (), (N, 1)),
    _Case("A 1-D, left=False", (N,), (N, 1), {"left": False}),
    _Case("A 1-D, B 1-D: A is read first", (N,), (N,)),
    _Case("A 0-d, B 0-d: A is read first", (), ()),
    _Case("A wide", (N, N + 1), (N, 2)),
    _Case("A tall", (N + 1, N), (N + 1, 2)),
    _Case("A wide, left=False", (N, N + 1), (N, 2), {"left": False}),
    _Case("A batched, wide", (2, N, N + 1), (2, N, 2)),
    _Case("A wide, B 1-D: squareness is read first", (N, N + 1), (N,)),
    _Case("B has too many rows", (N, N), (N + 1, 2)),
    _Case("B has too few rows", (N, N), (N - 1, 2)),
    _Case("B has too many columns, left=False", (N, N), (2, N + 1), {"left": False}),
    _Case("B holds one vector per matrix", (2, N, N), (2, N)),
    _Case("extent and batch both wrong: the extent is read first", (2, N, N), (5, N + 1, 2)),
    _Case("batch, B is longer", (2, N, N), (4, N, N, 2)),
    _Case("batch, A is longer", (2, N, N, N), (5, N, N, 2)),
    _Case("batch, last axis disagrees first", (4, 2, N, N), (5, N, N, 2)),
    _Case("batch, left=False", (N, N, N), (2, 2, N), {"left": False}),
]

_LU_REFUSALS = [
    _Case("B 1-D", (N, N), (N,)),
    _Case("B 0-d", (N, N), ()),
    _Case("B 1-D, left=False", (N, N), (N,), {"left": False}),
    _Case("B 1-D, adjoint", (N, N), (N,), {"adjoint": True}),
    _Case("B 1-D against a batch of LU", (2, N, N), (N,)),
    _Case("LU 0-d", (), (N, 1)),
    _Case("LU 1-D", (N,), (N, 1)),
    _Case("LU 1-D, B 1-D: LU is read first", (N,), (N,)),
    _Case("LU wide", (N, N + 1), (N, 2)),
    _Case("LU wide, B 1-D: squareness is read first", (N, N + 1), (N,)),
    _Case("B has too many rows", (N, N), (N + 1, 2)),
    _Case("B has too many rows, adjoint", (N, N), (N + 1, 2), {"adjoint": True}),
    _Case("B has too many columns, left=False", (N, N), (2, N + 1), {"left": False}),
    _Case("batch", (2, N, N), (5, N, 2)),
    _Case("batch, adjoint", (2, N, N), (5, N, 2), {"adjoint": True}),
    _Case("batch, left=False", (2, N, N), (5, 2, N), {"left": False}),
]

_LDL_REFUSALS = [
    _Case("B 1-D", (N, N), (N,)),
    _Case("B 0-d", (N, N), ()),
    _Case("B 1-D against a batch of LD", (2, N, N), (N,)),
    _Case("LD 0-d", (), (N, 1)),
    _Case("LD 1-D, B 1-D: LD is read first", (N,), (N,)),
    _Case("LD wide", (N, N + 1), (N, 2)),
    _Case("LD wide, B 1-D: squareness is read first", (N, N + 1), (N,)),
    _Case("B has too many rows", (N, N), (N + 1, 2)),
    _Case("batch", (2, N, N), (5, N, 2)),
]

_REFUSALS: list[tuple[str, _Call, _Case]] = [
    *[("solve_triangular", _solve_triangular, c) for c in _TRIANGULAR_REFUSALS],
    *[("lu_solve", _lu_solve, c) for c in _LU_REFUSALS],
    *[("ldl_solve", _ldl_solve, c) for c in _LDL_REFUSALS],
]
_REFUSAL_PARAMS = [pytest.param(op, call, c, id=f"{op}-{c.name}") for op, call, c in _REFUSALS]


def _reference_refusal(call: _Call, case: _Case, name: str, ref: ModuleType) -> Exception:
    """What the reference raises for ``case`` — a failure of the test if it answers instead."""
    try:
        call(ref, case, name, "cpu")
    except (RuntimeError, IndexError) as err:
        return err
    raise AssertionError(f"the reference answered {case.name!r}; it is not a refusal")


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize(("op", "call", "case"), _REFUSAL_PARAMS)
def test_refusal_matches_the_reference(
    ref: ModuleType, op: str, call: _Call, case: _Case, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    want = _reference_refusal(call, case, name, ref)
    with pytest.raises(type(want)) as got:
        call(lucid, case, name, device)
    # The reference names its own module in some messages; Lucid's begin at ``linalg``.
    assert str(got.value) == str(want).replace(f"{ref.__name__}.", ""), op


# Spellings the reference accepts, and the shape it answers with: the guard must not
# turn them away, and the ops whose reference reads a vector must keep reading one.
_TRIANGULAR_ACCEPTED = [
    _Case("matrix", (N, N), (N, 2)),
    _Case("one column", (N, N), (N, 1)),
    _Case("no columns", (N, N), (N, 0)),
    _Case("left=False", (N, N), (2, N), {"left": False}),
    _Case("batched", (4, N, N), (4, N, 2)),
    _Case("single A against a batch of B", (N, N), (4, N, 2)),
    _Case("batch against a single B", (2, N, N), (N, 2)),
    _Case("broadcast batch", (2, 1, N, N), (3, N, 2)),
    _Case("B equal to A.shape[:-1] is a matrix", (N, N, N), (N, N)),
    _Case("empty system", (0, 0), (0, 2)),
    _Case("empty batch", (0, N, N), (N, 2)),
    _Case("left=False, batch", (2, N, N), (2, 5, N), {"left": False}),
]


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("case", _TRIANGULAR_ACCEPTED, ids=lambda c: c.name)
def test_solve_triangular_still_answers_a_matrix_rhs(
    ref: ModuleType, case: _Case, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    want = _solve_triangular(ref, case, name, "cpu")
    got = _solve_triangular(lucid, case, name, device)
    assert got.shape == tuple(want.shape)
    assert got.dtype == dtype


def _solve(lib: ModuleType, case: _Case, name: str, device: str) -> Any:
    a, b = _tensor(lib, case.a, name, device), _tensor(lib, case.b, name, device)
    return lib.linalg.solve(a, b)


def _solve_ex(lib: ModuleType, case: _Case, name: str, device: str) -> Any:
    a, b = _tensor(lib, case.a, name, device), _tensor(lib, case.b, name, device)
    return lib.linalg.solve_ex(a, b).result


def _lstsq(lib: ModuleType, case: _Case, name: str, device: str) -> Any:
    a, b = _tensor(lib, case.a, name, device), _tensor(lib, case.b, name, device)
    return lib.linalg.lstsq(a, b).solution


_VECTOR_RHS = [
    _Case("B 1-D", (N, N), (N,)),
    _Case("B 1-D against a batch of A", (2, N, N), (N,)),
    _Case("one vector per matrix", (2, N, N), (2, N)),
    _Case("B a matrix", (N, N), (N, 2)),
]
_VECTOR_OPS: list[tuple[str, _Call, list[_Case]]] = [
    ("solve", _solve, _VECTOR_RHS),
    ("solve_ex", _solve_ex, _VECTOR_RHS),
    ("lstsq", _lstsq, [_Case("B 1-D", (4, N), (4,)), _Case("B a matrix", (4, N), (4, 2))]),
]
_VECTOR_PARAMS = [
    pytest.param(call, c, id=f"{op}-{c.name}") for op, call, cases in _VECTOR_OPS for c in cases
]


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _REAL_PLACEMENTS)
@pytest.mark.parametrize(("call", "case"), _VECTOR_PARAMS)
def test_solve_solve_ex_and_lstsq_still_read_a_vector_rhs(
    ref: ModuleType, call: _Call, case: _Case, device: str, dtype: lucid.dtype
) -> None:
    """The reference reads a 1-D ``B`` as a vector for these three, so the shape rule is theirs alone."""
    name = str(dtype).removeprefix("lucid.")
    want = call(ref, case, name, "cpu")
    got = call(lucid, case, name, device)
    assert got.shape == tuple(want.shape)


def test_a_vector_rhs_is_one_column_away_from_a_legal_call() -> None:
    """The refusal's remedy works: ``b.unsqueeze(-1)`` solves, and ``.squeeze(-1)`` undoes it."""
    a = lucid.triu(lucid.ones(N, N, dtype=lucid.float64)) + lucid.eye(N, dtype=lucid.float64)
    b = lucid.tensor([1.0, 2.0, 3.0], dtype=lucid.float64)
    x = LA.solve_triangular(a, b.unsqueeze(-1), upper=True).squeeze(-1)
    np.testing.assert_allclose(x.numpy(), np.linalg.solve(np.triu(a.numpy()), b.numpy()))
    with pytest.raises(RuntimeError, match="at least 2 dimensions"):
        LA.solve_triangular(a, b, upper=True)


def _given(
    lib: ModuleType, shape: tuple[int, ...], device: str, dtype_name: str = "float32"
) -> Any:
    """An operand of one faulty call: float32 unless the fault is its dtype."""
    return _tensor(lib, shape, dtype_name, device)


def _piv(lib: ModuleType, shape: tuple[int, ...], device: str, dtype_name: str = "int32") -> Any:
    """Pivots of any shape and dtype: ones, which are in range for every order."""
    arr = np.ones(shape)
    if lib is lucid:
        return lucid.tensor(arr, dtype=getattr(lucid, dtype_name), device=device)
    return lib.tensor(arr, dtype=getattr(lib, dtype_name))


_Make = Callable[[ModuleType, str], Any]


def _on(op: str, *operands: tuple[Any, ...], **options: Any) -> _Make:
    """``lib.linalg.<op>`` over operands given as ``(maker, shape, dtype)``."""

    def call(lib: ModuleType, device: str) -> Any:
        made = [maker(lib, shape, device, *dtype) for maker, shape, *dtype in operands]
        return getattr(lib.linalg, op)(*made, **options)

    return call


def _a(shape: tuple[int, ...], *dtype: str) -> tuple[Any, ...]:
    return (_given, shape, *dtype)


def _p(shape: tuple[int, ...], *dtype: str) -> tuple[Any, ...]:
    return (_piv, shape, *dtype)


def _chain(*operands: tuple[Any, ...]) -> _Make:
    def call(lib: ModuleType, device: str) -> Any:
        made = [maker(lib, shape, device, *dtype) for maker, shape, *dtype in operands]
        return lib.linalg.multi_dot(made)

    return call


# One or two faults per call.  ``worded`` rows are held to the reference's message
# too; the others differ only in how a dtype is spelled, or in a refusal the engine
# words, and are held to its class.
def _worded(name: str, call: _Make) -> Any:
    return pytest.param(call, True, id=name)


def _classed(name: str, call: _Make) -> Any:
    return pytest.param(call, False, id=name)


_M, _V, _WIDE = (N, N), (N,), (N, N + 1)
_BATCH, _LDB = (2, N, N), (N, 2)

_FAULTS = [
    # ldl_solve: LD rank, square, dtype, B's dtype, B's rank, rows, pivots, batch.
    _classed("ldl-float-pivots", _on("ldl_solve", _a(_M), _p(_V, "float32"), _a(_LDB))),
    _worded("ldl-short-pivots", _on("ldl_solve", _a(_M), _p((2,)), _a(_LDB))),
    _worded("ldl-0d-pivots", _on("ldl_solve", _a(_M), _p(()), _a(_LDB))),
    _worded("ldl-float-pivots-1d-B", _on("ldl_solve", _a(_M), _p(_V, "float32"), _a(_V))),
    _worded("ldl-short-pivots-1d-B", _on("ldl_solve", _a(_M), _p((2,)), _a(_V))),
    _worded("ldl-short-pivots-rows", _on("ldl_solve", _a(_M), _p((2,)), _a((N + 1, 2)))),
    _classed("ldl-float-pivots-batch", _on("ldl_solve", _a(_BATCH), _p(_V), _a((5, N, 2)))),
    _classed("ldl-B-dtype", _on("ldl_solve", _a(_M), _p(_V), _a(_LDB, "int32"))),
    _classed("ldl-B-dtype-1d", _on("ldl_solve", _a(_M), _p(_V), _a(_V, "int32"))),
    _classed("ldl-int-LD-1d-B", _on("ldl_solve", _a(_M, "int32"), _p(_V), _a(_V))),
    _worded("ldl-int-wide-LD", _on("ldl_solve", _a(_WIDE, "int32"), _p(_V), _a(_LDB))),
    _worded("ldl-int-1d-LD", _on("ldl_solve", _a(_V, "int32"), _p(_V), _a(_LDB))),
    # lu_solve: LU's dtype, B's dtype, pivots' dtype, LU's shape, B's, pivots' shape.
    _classed("lu-int-LU-1d-B", _on("lu_solve", _a(_M, "int32"), _p(_V), _a(_V))),
    _classed("lu-int-LU-adjoint", _on("lu_solve", _a(_M, "int32"), _p(_V), _a(_LDB), adjoint=True)),
    _classed("lu-B-dtype-0d-LU", _on("lu_solve", _a(()), _p(_V), _a(_LDB, "int32"))),
    _classed(
        "lu-B-dtype-adjoint", _on("lu_solve", _a(_M), _p(_V), _a(_LDB, "int32"), adjoint=True)
    ),
    _classed("lu-float-pivots", _on("lu_solve", _a(_M), _p(_V, "float32"), _a(_LDB))),
    _classed("lu-float-pivots-0d-LU", _on("lu_solve", _a(()), _p(_V, "float32"), _a(_LDB))),
    _worded("lu-short-pivots", _on("lu_solve", _a(_M), _p((2,)), _a(_LDB))),
    _worded("lu-0d-pivots", _on("lu_solve", _a(_M), _p(()), _a(_LDB))),
    _worded("lu-short-pivots-1d-B", _on("lu_solve", _a(_M), _p((2,)), _a(_V))),
    _worded("lu-short-pivots-rows", _on("lu_solve", _a(_M), _p((2,)), _a((N + 1, 2)))),
    _worded("lu-unbatched-pivots", _on("lu_solve", _a(_BATCH), _p(_V), _a(_LDB))),
    _worded(
        "lu-unbatched-pivots-adjoint",
        _on("lu_solve", _a(_BATCH), _p(_V), _a((5, N, 2)), adjoint=True),
    ),
    # solve: A's dtype, B's dtype, A's shape, B's rank, rows, batch.
    _worded("solve-0d-B", _on("solve", _a(_M), _a(()))),
    _worded("solve-rows", _on("solve", _a(_M), _a((N + 1, 2)))),
    _worded("solve-vector-rows", _on("solve", _a(_M), _a((N + 1,)))),
    _worded("solve-1d-A-0d-B", _on("solve", _a(_V), _a(()))),
    _worded("solve-wide-A", _on("solve", _a(_WIDE), _a(_LDB))),
    _worded("solve-batch", _on("solve", _a(_BATCH), _a((5, N, 2)))),
    _worded("solve-right-1d-B", _on("solve", _a(_M), _a(_V), left=False)),
    _worded("solve-right-0d-B", _on("solve", _a(_M), _a(()), left=False)),
    _worded("solve-right-stacked-vectors", _on("solve", _a(_BATCH), _a((2, N)), left=False)),
    _worded("solve-right-order-1", _on("solve", _a((1, 1)), _a((1,)), left=False)),
    _worded("solve-right-wide-A-1d-B", _on("solve", _a(_WIDE), _a(_V), left=False)),
    _worded("solve_ex-rows", _on("solve_ex", _a(_M), _a((N + 1, 2)))),
    _classed("solve-int-1d-A", _on("solve", _a(_V, "int32"), _a(_LDB))),
    # lstsq: A's rank, B's rank, the dtypes, the ranks' gap, rows, A's kind, batch.
    _worded("lstsq-1d-A-0d-B", _on("lstsq", _a(_V), _a(()))),
    _worded("lstsq-0d-B", _on("lstsq", _a(_M), _a(()))),
    _worded("lstsq-ndim-gap", _on("lstsq", _a(_M), _a((5, N, 2)))),
    _worded("lstsq-rows", _on("lstsq", _a(_M), _a((N + 1, 2)))),
    _worded("lstsq-vector-rows", _on("lstsq", _a(_M), _a((N + 1,)))),
    _worded("lstsq-batch", _on("lstsq", _a(_BATCH), _a(_LDB))),
    _classed("lstsq-dtypes-rows", _on("lstsq", _a(_M), _a((N + 1, 2), "int32"))),
    _classed("lstsq-int-batch", _on("lstsq", _a(_BATCH, "int32"), _a(_LDB, "int32"))),
    _worded("lstsq-int-rows", _on("lstsq", _a(_M, "int32"), _a((N + 1, 2), "int32"))),
    # inv, and the factorisations that read a shape before a dtype.
    _worded("inv-empty-wide", _on("inv", _a((N, 0)))),
    _worded("inv-empty-tall-int", _on("inv", _a((0, N), "int32"))),
    _worded("inv_ex-empty-wide", _on("inv_ex", _a((N, 0)))),
    *[
        _worded(f"{op}-int-{len(shape)}d", _on(op, _a(shape, "int32")))
        for op in ("det", "slogdet", "ldl_factor", "ldl_factor_ex", "matrix_exp", "inv")
        for shape in ((), _V, _WIDE)
    ],
    *[
        _classed(f"{op}-int-{len(shape)}d", _on(op, _a(shape, "int32")))
        for op in ("pinv", "eig", "eigvals")
        for shape in ((), _V)
    ],
    _classed("eig-int-wide", _on("eig", _a(_WIDE, "int32"))),
    _worded("matrix_norm-int-1d", _on("matrix_norm", _a(_V, "int32"))),
    _worded("norm-fro-int-1d", _on("norm", _a(_V, "int32"), ord="fro")),
    _worded("norm-fro-1d", _on("norm", _a(_V), ord="fro")),
    *[
        _worded(f"{op}-int-{len(shape)}d", _on(op, _a(shape, "int32")))
        for op in ("lu", "lu_factor_ex")
        for shape in ((), _V)
    ],
    # multi_dot: the ranks, then the dtypes, then neighbouring extents.
    _worded("chain-3d-ends", _chain(_a(_BATCH), _a(_BATCH))),
    _worded("chain-3d-last", _chain(_a(_M), _a(_BATCH, "int32"))),
    _worded("chain-3d-middle", _chain(_a(_M), _a(_BATCH), _a(_M))),
    _worded("chain-1d-middle", _chain(_a(_V), _a(_V), _a(_V))),
    _worded("chain-0d-first", _chain(_a(()), _a(_V, "int32"))),
    _worded("chain-extents", _chain(_a(_M), _a((4, 4)))),
    _classed("chain-dtypes-extents", _chain(_a(_M, "int32"), _a((4, 4)))),
]


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), device_dtype_params((lucid.float32,)))
@pytest.mark.parametrize(("call", "worded"), _FAULTS)
def test_the_fault_reported_is_the_reference_s(
    ref: ModuleType, call: _Make, worded: bool, device: str, dtype: lucid.dtype
) -> None:
    with pytest.raises((RuntimeError, IndexError)) as want:
        call(ref, "cpu")
    with pytest.raises(want.type) as got:
        call(lucid, device)
    if worded:
        message = str(want.value).replace(f"{ref.__name__}.", "")
        assert str(got.value).startswith(message)


# A refusal that used to be a ``ValueError`` still is one: the engine class raised is both.
_STILL_VALUE_ERRORS = [
    pytest.param(_on("ldl_solve", _a(_M), _p((2,)), _a(_LDB)), id="ldl_solve"),
    pytest.param(_on("lstsq", _a(_M), _a((N + 1, 2))), id="lstsq"),
    pytest.param(_on("matrix_exp", _a(_WIDE)), id="matrix_exp"),
    pytest.param(_on("lu", _a(_V)), id="lu"),
    pytest.param(_on("norm", _a(_V), ord="fro"), id="norm"),
    pytest.param(_chain(), id="multi_dot-empty"),
]


@pytest.mark.parametrize("call", _STILL_VALUE_ERRORS)
def test_a_shape_refusal_is_still_a_value_error(call: _Make) -> None:
    with pytest.raises(ValueError):
        call(lucid, "cpu")


# Empty operands the reference answers although it holds no kernel for the dtype.
_EMPTY_ANSWERS = [
    *[
        pytest.param(_on(op, _a(shape, name)), id=f"{op}-{shape}-{name}")
        for op in ("lu", "lu_factor", "lu_factor_ex")
        for shape in ((0, 0), (0, N), (N, 0), (2, 0, N), (0, N, N))
        for name in ("int32", "bool")
    ],
    pytest.param(_chain(_a((0, 0), "bool"), _a((0, 0), "bool")), id="chain-bool-0x0"),
    pytest.param(_chain(_a((N, 0), "bool"), _a((0, N), "bool")), id="chain-bool-3x0"),
    pytest.param(_chain(_a((0,), "bool"), _a((0,), "bool")), id="chain-bool-vectors"),
]


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), device_dtype_params((lucid.float32,)))
@pytest.mark.parametrize("call", _EMPTY_ANSWERS)
def test_an_empty_integral_operand_is_answered(
    ref: ModuleType, call: _Make, device: str, dtype: lucid.dtype
) -> None:
    want, got = call(ref, "cpu"), call(lucid, device)
    if not isinstance(want, tuple):
        want, got = (want,), (got,)
    for mine, theirs in zip(got, want, strict=True):
        assert tuple(mine.shape) == tuple(theirs.shape)
        assert str(mine.dtype).split(".")[-1] == str(theirs.dtype).split(".")[-1]


@pytest.mark.parametrize(("device", "dtype"), _REAL_PLACEMENTS)
@pytest.mark.parametrize(
    ("ld", "b", "want"),
    [((N, N), (N, 0), (N, 0)), ((0, N, N), (N, 2), (0, N, 2))],
    ids=["no-columns", "empty-batch"],
)
def test_ldl_solve_answers_an_empty_system(
    ld: tuple[int, ...], b: tuple[int, ...], want: tuple[int, ...], device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    out = LA.ldl_solve(
        _tensor(lucid, ld, name, device),
        _pivots(lucid, ld[:-2], device),
        _tensor(lucid, b, name, device),
    )
    assert tuple(out.shape) == want and out.dtype == dtype
