"""Complex multiply, divide and product at infinite, NaN and zero operands (LCD-1091).

``std::complex``'s ``*`` and ``/`` follow C99 Annex G: where the plain formula is NaN in both
lanes they recover an infinity from the operands, so the CPU stream answered
``(-1) * (inf + nan j) = -inf + nan j`` where the reference and Metal answer ``nan + nan j``.
The CPU kernels now take the plain product and the reference's quotient from one owner
(``backend/cpu/ComplexArith.h``), in every kernel that multiplies or divides complex values: the
element-wise ops, ``prod``, ``cumprod``, ``scatter_reduce(prod)``, ``inner`` and ``tensordot``.

The matrix is every ordered pair over ``{inf, -inf, nan, 0, -0, 1, -2}`` for each lane, 2401
pairs, compared with the reference lane by lane (a NaN beside an infinity is checked as such).
Gradients are compared too: the gradient of ``pow`` at a zero base multiplies by ``inf + nan j``
(``dtype/test_complex_kernel_tables.py``).

A Python number divided by a complex tensor (``2.5 / a``) is, in the reference, ``a.reciprocal() *
2.5``: at a divisor that is zero in both lanes that is ``nan + nan j``, where the quotient of a 0-d
tensor by it is ``inf + nan j``.  ``Tensor.__rtruediv__`` takes the reference's route for a complex
tensor, and ``CpuBackend::reciprocal`` runs the reference's ``1 / z``.

Metal's complex divide, reciprocal, square root and reciprocal square root are one owner too
(``backend/gpu/ComplexDiv.h``, LCD-1137).  MLX's own kernels evaluate the textbook quotient, which is
NaN where the reference's scaled quotient is an infinity (a zero divisor, an infinite lane), and
``sqrt`` forms ``(|z| + Re z) / 2``, which is NaN for ``-inf + y j``.  The CPU stream has no complex
``sqrt`` or ``rsqrt`` (they are refused), so those cases run on Metal alone.

Two differences are not CPU kernel arithmetic and stay strict expected failures:

* MLX's complex ``cumprod`` (Metal) scans from an identity and answers NaN in both lanes for an
  infinite lane in the first element (and beyond), where the reference's ``1 * x`` is ``inf + nan j``.
* Accelerate's ``cblas_cgemm`` / ``cblas_zgemm`` takes a different path for a 1x1 product, and
  there it is not the plain formula at an infinite or NaN operand (544 of the 2401 pairs differ in
  which lane is NaN).  At ``(49, 1) @ (1, 49)`` it is the plain formula, and the reference's own
  ``mm`` / ``tensordot`` / ``inner`` are the ones that are not (the same 544 pairs differ from the
  textbook), so the BLAS products are held to the formula, not to the reference, below.  A BLAS is
  not rewritten for operands that are already non-finite; the finite products agree.

The gradient of a quotient is compared at divisors that are not zero in both lanes: at a zero
divisor the reference conjugates the divisor before dividing and Lucid conjugates the quotient
(``autograd/ComplexGrad.h``), which differ in the sign of the infinity, and that is a convention of
the gradient machinery, not of the kernel.
"""

import operator
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import device_dtype_params

_INF, _NAN = float("inf"), float("nan")
_LANE = [_INF, -_INF, _NAN, 0.0, -0.0, 1.0, -2.0]
_VALUES = np.array([complex(re, im) for re in _LANE for im in _LANE], dtype=np.complex128)
_N = len(_VALUES)
#: Every ordered pair of ``_VALUES``: ``_LEFT[k], _RIGHT[k]`` for ``k`` in ``_N * _N``.
_LEFT = np.repeat(_VALUES, _N)
_RIGHT = np.tile(_VALUES, _N)
_PLACEMENTS = device_dtype_params([lucid.complex64, lucid.complex128])

_TOL = {"complex64": {"rtol": 2e-4, "atol": 2e-5}, "complex128": {"rtol": 1e-11, "atol": 1e-12}}

_METAL_CUMPROD = (
    "LCD-1137: MLX's complex cumprod answers NaN in both lanes at an infinite first element where "
    "the reference's 1 * x is inf + nan j (16 distinct operands, 992 of the 4802 lanes); the CPU "
    "stream follows the reference"
)
_CPU_GEMM = (
    "LCD-1091: Accelerate cblas_cgemm / cblas_zgemm takes a different path for a 1x1 product, "
    "which is not the plain formula at an infinite or NaN operand (544 of the 2401 pairs differ "
    "in which lane is NaN); decision: a BLAS is not rewritten for non-finite operands"
)


def _tensor(lib: ModuleType, arr: np.ndarray, name: str, device: str) -> Any:
    if lib is lucid:
        return lucid.tensor(arr, dtype=getattr(lucid, name), device=device)
    return lib.tensor(arr, dtype=getattr(lib, name))


def _numpy(t: Any) -> np.ndarray:
    if isinstance(t, lucid.Tensor):
        return np.asarray(t.detach().to("cpu").numpy())
    return np.asarray(t.detach().resolve_conj().resolve_neg().numpy())


def _assert_same(got: np.ndarray, want: np.ndarray, name: str) -> None:
    """Real and imaginary lanes apart: NaN equals NaN, an infinity equals the same infinity."""
    assert got.shape == want.shape
    np.testing.assert_allclose(got.real, want.real, **_TOL[name])
    np.testing.assert_allclose(got.imag, want.imag, **_TOL[name])


def _index(lib: ModuleType, n: int, device: str) -> Any:
    if lib is lucid:
        return lucid.arange(n, dtype=lucid.int64, device=device)
    return lib.arange(n, dtype=lib.int64)


def _pairs_stack(lib: ModuleType, a: Any, b: Any) -> Any:
    return lib.stack([a, b], dim=1)


@dataclass(frozen=True)
class _Case:
    """One op over the ``_N * _N`` pairs, element for element: ``fn(lib, a, b, device)``."""

    name: str
    fn: Callable[[ModuleType, Any, Any, str], Any]
    metal_xfail: str | None = None
    cpu_xfail: str | None = None
    #: Metal's scatter has no complex kernel (an engine refusal, not arithmetic).
    cpu_only: bool = False
    #: The CPU stream refuses complex ``sqrt`` and ``rsqrt``.
    metal_only: bool = False


_CASES = [
    _Case("mul", lambda lib, a, b, dev: a * b),
    _Case("div", lambda lib, a, b, dev: a / b),
    _Case("mul-real-scalar", lambda lib, a, b, dev: a * 2.5),
    _Case("div-by-real-scalar", lambda lib, a, b, dev: a / 2.5),
    # The reference reflects a Python number as ``a.reciprocal() * number``, not as a quotient: the
    # two differ at a divisor that is zero in both lanes (``__rtruediv__``).
    _Case("real-scalar-div", lambda lib, a, b, dev: 2.5 / a),
    _Case("complex-scalar-div", lambda lib, a, b, dev: (1 + 2j) / a),
    _Case("reciprocal", lambda lib, a, b, dev: lib.reciprocal(a)),
    _Case("sqrt", lambda lib, a, b, dev: lib.sqrt(a), metal_only=True),
    _Case("rsqrt", lambda lib, a, b, dev: lib.rsqrt(a), metal_only=True),
    _Case("prod", lambda lib, a, b, dev: lib.prod(_pairs_stack(lib, a, b), dim=1)),
    _Case(
        "cumprod",
        lambda lib, a, b, dev: lib.cumprod(_pairs_stack(lib, a, b), dim=1),
        metal_xfail=_METAL_CUMPROD,
    ),
    _Case(
        "scatter-reduce-prod",
        lambda lib, a, b, dev: lib.scatter_reduce(
            a, 0, _index(lib, a.shape[0], dev), b, reduce="prod", include_self=True
        ),
        cpu_only=True,
    ),
    _Case(
        "matmul-batch-of-1x1",
        lambda lib, a, b, dev: a.reshape(-1, 1, 1) @ b.reshape(-1, 1, 1),
        cpu_xfail=_CPU_GEMM,
    ),
]


def _params(cases: list[_Case]) -> list[Any]:
    out = []
    for case in cases:
        for placement in _PLACEMENTS:
            device, dtype = placement.values
            if (case.cpu_only and device == "metal") or (case.metal_only and device == "cpu"):
                continue
            reason = case.metal_xfail if device == "metal" else case.cpu_xfail
            marks = (
                [pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)]
                if reason
                else []
            )
            out.append(
                pytest.param(case, device, dtype, marks=marks, id=f"{case.name}-{placement.id}")
            )
    return out


@pytest.mark.parity
@pytest.mark.parametrize(("case", "device", "dtype"), _params(_CASES))
def test_complex_op_matches_the_reference_at_every_special_pair(
    ref: ModuleType, case: _Case, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    got = case.fn(
        lucid, _tensor(lucid, _LEFT, name, device), _tensor(lucid, _RIGHT, name, device), device
    )
    want = case.fn(
        ref, _tensor(ref, _LEFT, name, device), _tensor(ref, _RIGHT, name, device), device
    )
    _assert_same(_numpy(got), _numpy(want), name)


def _plain_outer(x: np.ndarray, y: np.ndarray, name: str) -> np.ndarray:
    """``x_i * y_j`` by the plain formula (no recovery), from operands rounded to the dtype."""
    xr, yr = x.astype(name), y.astype(name)
    with np.errstate(invalid="ignore"):
        re = np.multiply.outer(xr.real, yr.real) - np.multiply.outer(xr.imag, yr.imag)
        im = np.multiply.outer(xr.real, yr.imag) + np.multiply.outer(xr.imag, yr.real)
    out = np.empty(re.shape, dtype=np.complex128)
    out.real, out.imag = re, im
    return out


_DOT_PRODUCTS: dict[str, Callable[[Any, Any], Any]] = {
    "matmul": lambda x, y: x.reshape(_N, 1) @ y.reshape(1, _N),
    "inner": lambda x, y: lucid.linalg.inner(x.reshape(_N, 1), y.reshape(_N, 1)),
    "tensordot": lambda x, y: lucid.tensordot(x.reshape(_N, 1), y.reshape(1, _N), dims=1),
}


@pytest.mark.parametrize("op", list(_DOT_PRODUCTS))
@pytest.mark.parametrize("dtype", [lucid.complex64, lucid.complex128])
def test_cpu_dot_products_take_the_plain_product(op: str, dtype: lucid.dtype) -> None:
    """``inner`` and ``tensordot`` are hand loops on the CPU, so the plain formula is what they must
    give; ``matmul`` is Accelerate's GEMM, which is the plain formula at this shape.  The reference's
    own ``mm``, ``inner`` and ``tensordot`` run its BLAS here, which is not the formula at
    non-finite operands, so the oracle is the formula, not the reference."""
    name = str(dtype).removeprefix("lucid.")
    got = _numpy(
        _DOT_PRODUCTS[op](
            _tensor(lucid, _VALUES, name, "cpu"), _tensor(lucid, _VALUES, name, "cpu")
        )
    )
    _assert_same(got, _plain_outer(_VALUES, _VALUES, name), name)


@dataclass(frozen=True)
class _GradCase:
    name: str
    fn: Callable[[Any, Any], Any]
    #: Divisors that are zero in both lanes are left out (see the module docstring).
    nonzero_divisor: bool = False


_GRAD_CASES = [
    _GradCase("mul", lambda a, b: a * b),
    _GradCase("div", lambda a, b: a / b, nonzero_divisor=True),
]


def _grad_params() -> list[Any]:
    out = []
    for case in _GRAD_CASES:
        for placement in _PLACEMENTS:
            out.append(pytest.param(case, *placement.values, id=f"{case.name}-{placement.id}"))
    return out


@pytest.mark.parity
@pytest.mark.parametrize(("case", "device", "dtype"), _grad_params())
def test_complex_gradient_matches_the_reference_at_every_special_pair(
    ref: ModuleType, case: _GradCase, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    keep = (_RIGHT != 0) if case.nonzero_divisor else np.ones(len(_RIGHT), dtype=bool)
    left, right = _LEFT[keep], _RIGHT[keep]

    def grads(lib: ModuleType) -> list[np.ndarray]:
        a = _tensor(lib, left, name, device).requires_grad_(True)
        b = _tensor(lib, right, name, device).requires_grad_(True)
        out = case.fn(a, b)
        loss = lib.real(out).sum() + lib.imag(out).sum()
        return [_numpy(g) for g in lib.autograd.grad(loss, [a, b])]

    for g, w in zip(grads(lucid), grads(ref), strict=True):
        _assert_same(g, w, name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_number_over_complex_gradient_matches_the_reference(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    """``2.5 / a`` is a reciprocal and a product, so its gradient runs through both nodes."""
    name = str(dtype).removeprefix("lucid.")
    rng = np.random.default_rng(0)
    values = (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(np.complex128)

    def grad(lib: ModuleType) -> np.ndarray:
        a = _tensor(lib, values, name, device).requires_grad_(True)
        out = (2.5 - 1.5j) / a
        loss = lib.real(out).sum() + lib.imag(out).sum()
        return _numpy(lib.autograd.grad(loss, [a])[0])

    _assert_same(grad(lucid), grad(ref), name)


@pytest.mark.parametrize("number", [2.5, 1 + 2j, 3])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_every_spelling_of_number_over_complex_answers_alike(
    number: complex, device: str, dtype: lucid.dtype
) -> None:
    """``/``, ``div``, ``divide`` and ``true_divide`` with the number first are one division, at
    every special divisor.  (The reference's own function spellings take the quotient and differ
    from its ``/`` at a divisor that is zero in both lanes; Lucid's spellings do not disagree.)"""
    name = str(dtype).removeprefix("lucid.")
    x = _tensor(lucid, _VALUES, name, device)
    want = _numpy(number / x)
    for spelling in (lucid.div, lucid.divide, lucid.true_divide):
        _assert_same(_numpy(spelling(number, x)), want, name)
    for spelling in (lucid.div, lucid.divide):
        _assert_same(_numpy(spelling(number, x, rounding_mode=None)), want, name)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_infinity_times_nan_is_nan(device: str, dtype: lucid.dtype) -> None:
    """The case of the report: ``(-1) * (inf + nan j)`` was ``-inf + nan j`` on the CPU stream."""
    inan = complex(_INF, _NAN)
    a = lucid.tensor([-1 + 0j, 1 + 1j], dtype=dtype, device=device)
    b = lucid.tensor([inan, inan], dtype=dtype, device=device)
    for lane in (v for z in (a * b).tolist() for v in (z.real, z.imag)):
        assert lane != lane


_BINARY_LAYOUT_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "mul": operator.mul,
    "div": operator.truediv,
}


@pytest.mark.parity
@pytest.mark.parametrize("op", list(_BINARY_LAYOUT_OPS))
@pytest.mark.parametrize(
    "layout",
    ["broadcast", "transposed-view", "zero-d", "empty"],
)
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_special_pairs_through_broadcast_strided_zero_d_and_empty_operands(
    ref: ModuleType, op: str, layout: str, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    fn = _BINARY_LAYOUT_OPS[op]

    def run(lib: ModuleType) -> list[np.ndarray]:
        col = _tensor(lib, _VALUES, name, device)
        grid = _tensor(lib, _RIGHT, name, device).reshape(_N, _N)
        if layout == "broadcast":
            return [_numpy(fn(col.reshape(_N, 1), col.reshape(1, _N)))]
        if layout == "transposed-view":
            left = _tensor(lib, _LEFT, name, device).reshape(_N, _N)
            return [_numpy(fn(left.transpose(0, 1), grid))]
        if layout == "zero-d":
            one = _tensor(lib, _VALUES[:1], name, device).reshape(())
            return [_numpy(fn(one, col[3])), _numpy(fn(col[7], col[5]))]
        empty = _tensor(lib, _VALUES[:0], name, device)
        return [
            _numpy(fn(empty, empty)),
            _numpy(fn(empty.reshape(0, 1), empty.reshape(1, 0))),
            _numpy(lib.prod(empty.reshape(0, 2), dim=1)),
        ]

    for g, w in zip(run(lucid), run(ref), strict=True):
        _assert_same(g, w, name)


#: ``(name, function, Metal only)``: the CPU stream refuses complex ``sqrt`` and ``rsqrt``.
_UNARY_OPS: list[tuple[str, Callable[[Any], Any], bool]] = [
    ("reciprocal", lambda x: x.reciprocal(), False),
    ("sqrt", lambda x: x.sqrt(), True),
    ("rsqrt", lambda x: x.rsqrt(), True),
]


def _unary_params() -> list[Any]:
    out = []
    for name, fn, metal_only in _UNARY_OPS:
        for placement in _PLACEMENTS:
            device, dtype = placement.values
            if metal_only and device == "cpu":
                continue
            out.append(pytest.param(fn, device, dtype, id=f"{name}-{placement.id}"))
    return out


@pytest.mark.parity
@pytest.mark.parametrize("layout", ["transposed-view", "broadcast-view", "zero-d", "empty"])
@pytest.mark.parametrize(("fn", "device", "dtype"), _unary_params())
def test_unary_special_values_through_strided_zero_d_and_empty_operands(
    ref: ModuleType, fn: Callable[[Any], Any], layout: str, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")

    def run(lib: ModuleType) -> list[np.ndarray]:
        x = _tensor(lib, _VALUES, name, device)
        if layout == "transposed-view":
            return [_numpy(fn(x.reshape(7, 7).transpose(0, 1)))]
        if layout == "broadcast-view":
            return [_numpy(fn(x[:7].reshape(1, 7).expand(3, 7)))]
        if layout == "zero-d":
            return [_numpy(fn(x[3].reshape(()))), _numpy(fn(x[17].reshape(())))]
        return [_numpy(fn(x[:0])), _numpy(fn(x[:0].reshape(0, 3)))]

    for g, w in zip(run(lucid), run(ref), strict=True):
        _assert_same(g, w, name)


_FINITE_OPS: list[tuple[str, Callable[[Any, Any], Any], bool]] = [
    ("div", lambda a, b: a / b, False),
    ("reciprocal", lambda a, b: a.reciprocal(), False),
    ("sqrt", lambda a, b: a.sqrt(), True),
    ("rsqrt", lambda a, b: a.rsqrt(), True),
]
_FINITE_REL_TOL = {"complex64": 2e-6, "complex128": 1e-13}


def _finite_params() -> list[Any]:
    out = []
    for name, fn, metal_only in _FINITE_OPS:
        for placement in _PLACEMENTS:
            device, dtype = placement.values
            if metal_only and device == "cpu":
                continue
            out.append(pytest.param(fn, device, dtype, id=f"{name}-{placement.id}"))
    return out


@pytest.mark.parity
@pytest.mark.parametrize("spread", [0, 20], ids=["unit-scale", "wide-range"])
@pytest.mark.parametrize(("fn", "device", "dtype"), _finite_params())
def test_complex_quotient_and_roots_are_accurate_at_finite_operands(
    ref: ModuleType, fn: Callable[[Any, Any], Any], spread: int, device: str, dtype: lucid.dtype
) -> None:
    """The reference rounds each of these to a few ulp.  On normal samples MLX's own ``sqrt`` is
    1.4e-4 off (``(|z| - Re z) / 2`` cancels), and on samples scaled by 1e-20 .. 1e20 its quotient
    and reciprocal are NaN or far off (``c^2 + d^2`` leaves float32), where the operands' ratio is
    of order one."""
    name = str(dtype).removeprefix("lucid.")
    rng = np.random.default_rng(0)
    scale = 10.0 ** rng.integers(-spread, spread + 1, size=4096)

    def operand() -> np.ndarray:
        return (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)) * scale

    left, right = operand(), operand()
    got = _numpy(fn(_tensor(lucid, left, name, device), _tensor(lucid, right, name, device)))
    want = _numpy(fn(_tensor(ref, left, name, device), _tensor(ref, right, name, device)))
    assert np.isfinite(want).all()
    np.testing.assert_array_less(np.abs(got - want), _FINITE_REL_TOL[name] * np.abs(want) + 1e-300)
