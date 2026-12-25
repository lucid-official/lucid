"""``linalg`` operand refusals held against the reference, op x dtype x shape (LCD-1116, -1180).

Every cell calls one op on both frameworks and compares the outcome: an answer by its dtype
and shape, a refusal by its exception class.  ``linalg_refusal_grid_deviations.json`` lists the
cells that differ on purpose or for want of a kernel (complex and half operands, mostly), and
the set must match exactly, so a fixed cell has to leave the file in the same commit.

No bool cell is listed.  The bool refusal of the factorisations is the engine's, so a build of
the engine older than the sources fails the bool cells rather than passing them.
"""

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

import lucid

pytestmark = [pytest.mark.parity, pytest.mark.filterwarnings("ignore")]

DEVIATIONS = Path(__file__).with_name("linalg_refusal_grid_deviations.json")

DTYPES = ("bool", "int8", "int32", "float32", "float64", "float16", "bfloat16", "complex64")
SHAPES: dict[str, tuple[int, ...]] = {
    "ok": (2, 2),
    "rect": (2, 3),
    "vec": (2,),
    "scalar": (),
    "empty": (0, 0),
    "batch0": (0, 2, 2),
}

Call = Callable[[ModuleType, tuple[int, ...], str, str], object]


def _dtype(fw: ModuleType, name: str) -> object:
    return getattr(fw, "bool_" if name == "bool" and fw is lucid else name)


def _operand(fw: ModuleType, shape: tuple[int, ...], dtype: str, device: str) -> object:
    """A well-conditioned operand: ``2 I`` for a square matrix, ones otherwise."""
    kwargs = {"dtype": _dtype(fw, dtype)}
    if fw is lucid:
        kwargs["device"] = device
    if len(shape) >= 2 and shape[-1] == shape[-2] and 0 not in shape:
        rows = [[2.0 if i == j else 0.0 for j in range(shape[-1])] for i in range(shape[-1])]
        for extent in reversed(shape[:-2]):
            rows = [rows] * extent
        return fw.tensor(rows, **kwargs)
    return fw.ones(shape, **kwargs)


def _rhs(fw: ModuleType, shape: tuple[int, ...], dtype: str, device: str) -> object:
    out = (shape[:-1] + (1,)) if len(shape) >= 2 else (2, 1)
    return _operand(fw, out, dtype, device)


def _pivots(fw: ModuleType, shape: tuple[int, ...], device: str) -> object:
    n = shape[-1] if shape else 1
    rows: object = list(range(1, n + 1))
    for extent in reversed(shape[:-1]):
        rows = [rows] * extent
    kwargs = {"dtype": fw.int32}
    if fw is lucid:
        kwargs["device"] = device
    if 0 in shape:
        return fw.zeros(shape[:-1] + (n,), **kwargs)
    return fw.tensor(rows if shape else 1, **kwargs)


def _unary(name: str, **options: object) -> Call:
    return lambda fw, s, d, dev: getattr(fw.linalg, name)(_operand(fw, s, d, dev), **options)


def _solver(name: str) -> Call:
    return lambda fw, s, d, dev: getattr(fw.linalg, name)(
        _operand(fw, s, d, dev), _rhs(fw, s, d, dev)
    )


def _pivoted(name: str) -> Call:
    return lambda fw, s, d, dev: getattr(fw.linalg, name)(
        _operand(fw, s, d, dev), _pivots(fw, s, dev), _rhs(fw, s, d, dev)
    )


OPS: dict[str, Call] = {
    name: _unary(name)
    for name in (
        "cholesky",
        "cholesky_ex",
        "inv",
        "inv_ex",
        "det",
        "slogdet",
        "qr",
        "svd",
        "svdvals",
        "cond",
        "eig",
        "eigvals",
        "eigh",
        "eigvalsh",
        "ldl_factor",
        "ldl_factor_ex",
        "pinv",
        "matrix_rank",
        "lu_factor",
        "lu",
    )
}
OPS |= {
    "pinv_hermitian": _unary("pinv", hermitian=True),
    "matrix_rank_hermitian": _unary("matrix_rank", hermitian=True),
    "logdet": lambda fw, s, d, dev: fw.logdet(_operand(fw, s, d, dev)),
    "tensorinv": lambda fw, s, d, dev: fw.linalg.tensorinv(_operand(fw, s, d, dev), ind=1),
    "solve": _solver("solve"),
    "solve_ex": _solver("solve_ex"),
    "lu_solve": _pivoted("lu_solve"),
    "ldl_solve": _pivoted("ldl_solve"),
}


def _outcome(call: Callable[[], object]) -> tuple[str, str, tuple[int, ...]] | Exception:
    try:
        result = call()
        first = result[0] if isinstance(result, (tuple, list)) else result
        if first.numel():
            first.sum().item()  # force a lazy kernel to raise here
        return ("ok", str(first.dtype).rsplit(".", 1)[-1].rstrip("_"), tuple(first.shape))
    except Exception as error:  # the class is what is compared
        return error


def _same(theirs: object, ours: object) -> bool:
    """Whether Lucid's outcome is the reference's: the same answer or the same error class."""
    if not isinstance(theirs, Exception) or not isinstance(ours, Exception):
        return theirs == ours
    if isinstance(theirs, NotImplementedError) != isinstance(ours, NotImplementedError):
        return False
    for base in (IndexError, ValueError, TypeError, RuntimeError):
        if isinstance(theirs, base):
            return isinstance(ours, base)
    return True


def _mismatches(ref: ModuleType, op: str, device: str) -> set[str]:
    out: set[str] = set()
    for shape_name, shape in SHAPES.items():
        for dtype in DTYPES:
            if device == "metal" and dtype == "float64":
                continue  # no float64 on Metal
            theirs = _outcome(lambda: OPS[op](ref, shape, dtype, "cpu"))
            ours = _outcome(lambda: OPS[op](lucid, shape, dtype, device))
            if not _same(theirs, ours):
                out.add(f"{shape_name}/{dtype}")
    return out


@pytest.mark.parametrize("op", sorted(OPS))
def test_outcomes_match_the_reference(ref: ModuleType, device: str, op: str) -> None:
    kept = set(json.loads(DEVIATIONS.read_text())["deviations"].get(op, ()))
    if device == "metal":
        kept = {cell for cell in kept if not cell.endswith("/float64")}
    found = _mismatches(ref, op, device)
    assert found == kept, f"new: {sorted(found - kept)}; fixed: {sorted(kept - found)}"


def test_the_deviations_name_no_bool_cell_and_no_unknown_op() -> None:
    listed = json.loads(DEVIATIONS.read_text())["deviations"]
    assert set(listed) <= set(OPS)
    assert not [(op, c) for op, cells in listed.items() for c in cells if c.endswith("/bool")]


# ── the leftovers: pivots, shape errors, autocast, isin ──────────────────────


def _matrix(fw: ModuleType) -> object:
    return fw.tensor([[3.0, 1.0], [1.0, 2.0]])


@pytest.mark.parametrize("pivots", [[0, 2], [3, 2], [1, 5], [-3, -3]])
@pytest.mark.parametrize("op", ["lu_solve", "lu_unpack", "ldl_solve"])
def test_an_out_of_range_pivot_is_a_runtime_error(
    ref: ModuleType, op: str, pivots: list[int]
) -> None:
    for fw in (ref, lucid):
        piv = fw.tensor(pivots, dtype=fw.int32)
        unpack = getattr(fw, "lu_unpack", None) or fw.linalg.lu_unpack
        with pytest.raises(RuntimeError):
            if op == "lu_unpack":
                unpack(_matrix(fw), piv)
            else:
                getattr(fw.linalg, op)(_matrix(fw), piv, fw.ones((2, 1)))


@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (2, 3, 2), (0, 3)])
@pytest.mark.parametrize(
    "op", ["cholesky", "cholesky_ex", "eigh", "eigvalsh", "svd", "svdvals", "qr"]
)
def test_a_shape_error_has_the_reference_class(
    ref: ModuleType, op: str, shape: tuple[int, ...]
) -> None:
    theirs = _outcome(lambda: getattr(ref.linalg, op)(ref.ones(shape)))
    ours = _outcome(lambda: getattr(lucid.linalg, op)(lucid.ones(shape)))
    assert _same(theirs, ours), (theirs, ours)
    if isinstance(theirs, Exception):
        assert str(ours) == str(theirs)


@pytest.mark.parametrize("p", [None, 2, -2, 1, "fro", "nuc"])
@pytest.mark.parametrize("shape", [(), (2,), (2, 3)])
def test_cond_shape_errors_match(ref: ModuleType, p: object, shape: tuple[int, ...]) -> None:
    theirs = _outcome(lambda: ref.linalg.cond(ref.ones(shape), p))
    ours = _outcome(lambda: lucid.linalg.cond(lucid.ones(shape), p))
    assert _same(theirs, ours), (theirs, ours)


_AUTOCAST: dict[str, Callable[[ModuleType, object, object], object]] = {
    "solve": lambda fw, a, b: fw.linalg.solve(a, b),
    "solve_left_false": lambda fw, a, b: fw.linalg.solve(a, b.mT, left=False),
    "solve_ex": lambda fw, a, b: fw.linalg.solve_ex(a, b),
    "tensorsolve": lambda fw, a, b: fw.linalg.tensorsolve(a, b.squeeze(-1)),
    "lu_solve": lambda fw, a, b: fw.linalg.lu_solve(a, fw.tensor([1, 2], dtype=fw.int32), b),
    "lu_solve_adjoint": lambda fw, a, b: fw.linalg.lu_solve(
        a, fw.tensor([1, 2], dtype=fw.int32), b, adjoint=True
    ),
    "lu_solve_left_false": lambda fw, a, b: fw.linalg.lu_solve(
        a, fw.tensor([1, 2], dtype=fw.int32), b.mT, left=False
    ),
}


# bf16 x bf16 is left out: the reference has no half LU kernel there and Lucid's cast answers.
@pytest.mark.parametrize(
    "dtypes",
    [("float32", "float32"), ("float32", "bfloat16"), ("bfloat16", "float32")],
    ids="-".join,
)
@pytest.mark.parametrize("name", sorted(_AUTOCAST))
def test_autocast_solves_match(ref: ModuleType, name: str, dtypes: tuple[str, str]) -> None:
    def build(fw: ModuleType) -> object:
        a = _matrix(fw).to(getattr(fw, dtypes[0]))
        b = fw.ones((2, 1)).to(getattr(fw, dtypes[1]))
        return _AUTOCAST[name](fw, a, b)

    with ref.autocast("cpu", dtype=ref.bfloat16):
        theirs = _outcome(lambda: build(ref))
    with lucid.amp.autocast(device_type="cpu", dtype=lucid.bfloat16):
        ours = _outcome(lambda: build(lucid))
    assert _same(theirs, ours), (theirs, ours)


@pytest.mark.parametrize(
    "pair",
    [
        ("complex64", "complex64"),
        ("complex128", "complex64"),
        ("float32", "complex64"),
        ("complex64", "int32"),
        ("bool", "complex64"),
    ],
    ids="-".join,
)
def test_isin_refuses_a_complex_operand(ref: ModuleType, pair: tuple[str, str]) -> None:
    def build(fw: ModuleType) -> object:
        elements, test = (fw.ones(2, dtype=_dtype(fw, name)) for name in pair)
        return fw.isin(elements, test)

    theirs, ours = _outcome(lambda: build(ref)), _outcome(lambda: build(lucid))
    assert isinstance(theirs, Exception)
    assert _same(theirs, ours), (theirs, ours)
