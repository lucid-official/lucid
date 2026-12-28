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
``sqrt`` forms ``(|z| + Re z) / 2``, which is NaN for ``-inf + y j``.  The CPU stream's complex ``sqrt``
is the reference's own algorithm (``backend/cpu/ComplexMath.h``, LCD-1163), not libc++'s polar form
(``sqrt(-2 + 0j)`` is ``0 + 1.414j``, not ``1.07e-07 + 1.414j``), and ``rsqrt`` is ``1 / sqrt``
through the reference's quotient, so the same cases run on both streams.

One difference is not CPU kernel arithmetic and stays a strict expected failure:

* Accelerate's ``cblas_cgemm`` / ``cblas_zgemm`` takes a different path for a 1x1 product, and
  there it is not the plain formula at an infinite or NaN operand (544 of the 2401 pairs differ in
  which lane is NaN).  At ``(49, 1) @ (1, 49)`` it is the plain formula, and the reference's own
  ``mm`` / ``tensordot`` / ``inner`` are the ones that are not (the same 544 pairs differ from the
  textbook), so the BLAS products are held to the formula, not to the reference, below.  A BLAS is
  not rewritten for operands that are already non-finite; the finite products agree.

Metal's ``cumprod`` is MLX's scan with the non-finite lanes rewritten (``backend/gpu/ComplexCumprod.h``,
LCD-1281).  Subnormal parts, which Metal flushes to zero, and ``tan`` at ``pi / 2`` and ``log2`` near
the unit circle, where the CPU stream lost its digits, are at the end of this file.

Gradients (LCD-1139).  ``z.grad`` is the reference's ``dL/dx + i dL/dy`` (``autograd/ComplexGrad.h``),
and its backward formulas are written ``g / conj(b)``, ``-g * conj((a / b) / b)``, ``g * conj(other)``,
``-g * conj(y * y)`` and so on, not the real chain rule between two conjugations.  The two are the
same number at a finite operand and differ at the special ones: the quotient by a divisor that is zero
in both lanes divides each lane by its own ``|.|`` (so ``-0`` keeps its sign), which puts the sign of
the infinity on the other side when the divisor is conjugated last instead of first, and a product
with a zero lane signs it by the order of the factors.  The gradient tests run every special pair
against several upstream gradients (``_UPSTREAM``, signed zeros and an infinity among them) and compare
the sign of every zero lane as well.  Complex ``neg`` is a lane negation: ``-(0+0j)`` is ``-0-0j``,
where the CPU stream computed ``0 - z`` and answered ``+0+0j``.

The same holds for the rest of the unary table (LCD-1163): ``rsqrt``, ``square``, ``sin``, ``cos``,
``tan``, ``sinh``, ``cosh``, ``tanh``, ``asin``, ``acos``, ``atan``, ``log2`` and the table powers
(``x ** 2`` and the others of ``_COMPLEX_POWERS``) take the reference's formula in the reference's
operation order (``g * conj(cos x)``, ``(-0.5 * g) * conj(y * y * y)``, ``g * conj(e * x ** (e - 1))``),
not the real chain rule between two conjugations.  ``sgn`` and ``angle`` write the reference's
quotients (``(g - sgn^2 * conj(g)) / (2 |z|)`` and ``g * z / |z|^2 * 1j``).

``exp2``, ``expm1``, ``log10``, ``log1p``, ``sinc`` and the gradients of the inverse hyperbolic
functions follow the reference too (LCD-1167).  The elements left different are asserted with
their reason (``_Difference``): ``acosh`` of ``+-0 + nan j`` is the standard's ``nan + i pi / 2``;
the reference reads ``asinh`` / ``acosh``'s slope on the wrong lip of a cut; ``expm1``'s slope at
``-inf`` depends on the last bit of the platform's ``cos``; and the reference's ``complex64``
``sinc`` signs one zero imaginary lane the other way.
"""

import cmath
import math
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


def _assert_same_signed(got: np.ndarray, want: np.ndarray, name: str) -> None:
    """``_assert_same``, and a zero lane has the sign the reference's has."""
    _assert_same(got, want, name)
    for lane in ("real", "imag"):
        g, w = getattr(got, lane), getattr(want, lane)
        wrong = (g == 0) & (w == 0) & (np.signbit(g) != np.signbit(w))
        assert not wrong.any(), (
            f"{int(wrong.sum())} zero lanes of the {lane} part have the wrong sign, "
            f"first at {np.flatnonzero(wrong)[0]}: got {g[wrong][0]!r}, want {w[wrong][0]!r}"
        )


def _where(*values: complex) -> np.ndarray:
    """The elements of ``_VALUES`` that are one of ``values``, the sign of each zero lane included."""
    mask = np.zeros(_N, dtype=bool)
    for z in values:
        same = np.ones(_N, dtype=bool)
        for part, lane in ((_VALUES.real, z.real), (_VALUES.imag, z.imag)):
            if np.isnan(lane):
                same &= np.isnan(part)
            else:
                same &= (part == lane) & (np.signbit(part) == np.signbit(lane))
        assert same.sum() == 1, z
        mask |= same
    return mask


@dataclass(frozen=True)
class _Difference:
    """Elements of ``_VALUES`` where an op is not the reference, and what it is there.

    ``check(got, z, upstream, name)`` receives Lucid's numbers at those elements.
    """

    reason: str
    values: tuple[complex, ...]
    check: Callable[[np.ndarray, np.ndarray, complex, str], None]


def _lip_gradient(slope: Callable[[complex], complex]) -> Callable[..., None]:
    """``g * conj(f'(z))`` with ``f'`` read on the lip the signs of ``z``'s zeros name."""

    def check(got: np.ndarray, z: np.ndarray, upstream: complex, name: str) -> None:
        conj = np.array([slope(complex(v)).conjugate() for v in z])
        g = lucid.tensor(np.full(len(z), upstream), dtype=getattr(lucid, name))
        want = g * lucid.tensor(conj, dtype=getattr(lucid, name))
        _assert_same(got, _numpy(want), name)

    return check


def _acosh_slope_on_the_lip(z: complex) -> complex:
    root = cmath.sqrt(complex(z.real - 1.0, z.imag)) * cmath.sqrt(complex(z.real + 1.0, z.imag))
    return 1.0 / root


def _asinh_slope_on_the_lip(z: complex) -> complex:
    root = cmath.sqrt(complex(1.0 - z.imag, z.real)) * cmath.sqrt(complex(1.0 + z.imag, -z.real))
    return 1.0 / root


def _expm1_gradient_at_minus_infinity(
    got: np.ndarray, z: np.ndarray, upstream: complex, name: str
) -> None:
    """``y + 1`` is 0 or one ulp by the platform's ``cos``: the slope is 0 to rounding, and an
    infinite ``g`` gives NaN or inf."""
    if np.isinf(upstream):
        assert not np.isfinite(got).any()
    else:
        assert (np.abs(got) < 1e-6).all()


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


_CASES = [
    _Case("pow", lambda lib, a, b, dev: a**b),
    _Case("mul", lambda lib, a, b, dev: a * b),
    _Case("div", lambda lib, a, b, dev: a / b),
    _Case("mul-real-scalar", lambda lib, a, b, dev: a * 2.5),
    _Case("div-by-real-scalar", lambda lib, a, b, dev: a / 2.5),
    # The reference reflects a Python number as ``a.reciprocal() * number``, not as a quotient: the
    # two differ at a divisor that is zero in both lanes (``__rtruediv__``).
    _Case("real-scalar-div", lambda lib, a, b, dev: 2.5 / a),
    _Case("complex-scalar-div", lambda lib, a, b, dev: (1 + 2j) / a),
    _Case("reciprocal", lambda lib, a, b, dev: lib.reciprocal(a)),
    _Case("sqrt", lambda lib, a, b, dev: lib.sqrt(a)),
    _Case("rsqrt", lambda lib, a, b, dev: lib.rsqrt(a)),
    # The phase of a number: ``sgn`` is ``z / |z|`` by the complex quotient (the sign of each zero
    # lane comes from the scaling), ``angle`` is the real ``atan2``.  (LCD-1163)
    _Case("sgn", lambda lib, a, b, dev: lib.sgn(a)),
    _Case("angle", lambda lib, a, b, dev: lib.angle(a)),
    _Case("prod", lambda lib, a, b, dev: lib.prod(_pairs_stack(lib, a, b), dim=1)),
    _Case("cumprod", lambda lib, a, b, dev: lib.cumprod(_pairs_stack(lib, a, b), dim=1)),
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
            if case.cpu_only and device == "metal":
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


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_mean_is_the_quotient_of_the_sum_by_the_count(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    """Every ordered pair averaged, and every value alone (0-d): an infinite sum is divided by
    ``count + 0j``, which makes the other lane NaN."""
    name = str(dtype).removeprefix("lucid.")
    pairs = np.stack([_LEFT, _RIGHT], axis=1)

    def means(lib: ModuleType) -> np.ndarray:
        return _numpy(_tensor(lib, pairs, name, device).mean(dim=1))

    _assert_same(means(lucid), means(ref), name)
    for value in _VALUES:
        one = np.array(value)
        _assert_same(
            _numpy(_tensor(lucid, one, name, device).mean()),
            _numpy(_tensor(ref, one, name, device).mean()),
            name,
        )


_POW_EXPONENTS = [-4, -3, -1.5, -1, -0.5, 0.5, 1.5, 2, 2.5, 3, 1 - 2j, complex(_INF, 0.0)]


@pytest.mark.parity
@pytest.mark.parametrize("exponent", _POW_EXPONENTS, ids=repr)
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_scalar_power_matches_the_reference_at_every_special_value(
    ref: ModuleType, exponent: complex, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    got = _tensor(lucid, _VALUES, name, device) ** exponent
    want = _tensor(ref, _VALUES, name, device) ** exponent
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


#: The gradient the output receives: a finite pair, a pair with a signed zero in one lane or both,
#: and an infinite lane.
_UPSTREAM = [
    complex(1.0, 1.0),
    complex(-2.0, 0.5),
    complex(1.0, -2.0),
    complex(0.0, 1.0),
    complex(1.0, -0.0),
    complex(-0.0, -0.0),
    complex(_INF, 1.0),
]
#: The same for an op whose output is real.
_UPSTREAM_REAL = [1.0, -2.0, 0.5, 0.0, -0.0, _INF, _NAN]


def _upstream_id(g: complex) -> str:
    return f"g={g.real!r}{g.imag:+}j".replace(" ", "")


@dataclass(frozen=True)
class _GradCase:
    name: str
    fn: Callable[[Any, Any], Any]


_GRAD_CASES = [
    _GradCase("add", lambda a, b: a + b),
    _GradCase("sub", lambda a, b: a - b),
    _GradCase("mul", lambda a, b: a * b),
    _GradCase("div", lambda a, b: a / b),
]


def _grad_params() -> list[Any]:
    out = []
    for case in _GRAD_CASES:
        for placement in _PLACEMENTS:
            for g in _UPSTREAM:
                out.append(
                    pytest.param(
                        case,
                        g,
                        *placement.values,
                        id=f"{case.name}-{placement.id}-{_upstream_id(g)}",
                    )
                )
    return out


@pytest.mark.parity
@pytest.mark.parametrize(("case", "upstream", "device", "dtype"), _grad_params())
def test_complex_gradient_matches_the_reference_at_every_special_pair(
    ref: ModuleType, case: _GradCase, upstream: complex, device: str, dtype: lucid.dtype
) -> None:
    """Every ordered pair, zero and ``-0`` divisors included, for each upstream gradient."""
    name = str(dtype).removeprefix("lucid.")
    gradient = np.full(len(_LEFT), upstream, dtype=np.complex128)

    def grads(lib: ModuleType) -> list[np.ndarray]:
        a = _tensor(lib, _LEFT, name, device).requires_grad_(True)
        b = _tensor(lib, _RIGHT, name, device).requires_grad_(True)
        out = case.fn(a, b)
        return [
            _numpy(g)
            for g in lib.autograd.grad(
                out, [a, b], grad_outputs=[_tensor(lib, gradient, name, device)]
            )
        ]

    for g, w in zip(grads(lucid), grads(ref), strict=True):
        _assert_same_signed(g, w, name)


@dataclass(frozen=True)
class _UnaryGradCase:
    name: str
    fn: Callable[[ModuleType, Any], Any]
    differs: _Difference | None = None


def _power(exponent: float) -> Callable[[ModuleType, Any], Any]:
    return lambda lib, x: x**exponent


_POWER_ROWS = [2, 3, -1, -2, 0.5, -0.5, 1, 0]
_UNARY_GRAD_CASES = [
    _UnaryGradCase("reciprocal", lambda lib, x: lib.reciprocal(x)),
    _UnaryGradCase("log", lambda lib, x: lib.log(x)),
    _UnaryGradCase("exp", lambda lib, x: lib.exp(x)),
    _UnaryGradCase("sqrt", lambda lib, x: lib.sqrt(x)),
    # The reference's operation order, LCD-1163: each backward is written as the reference writes it
    # and is not the real chain rule between two conjugations.
    _UnaryGradCase("rsqrt", lambda lib, x: lib.rsqrt(x)),
    _UnaryGradCase("square", lambda lib, x: lib.square(x)),
    _UnaryGradCase("sin", lambda lib, x: lib.sin(x)),
    _UnaryGradCase("cos", lambda lib, x: lib.cos(x)),
    _UnaryGradCase("tan", lambda lib, x: lib.tan(x)),
    _UnaryGradCase("sinh", lambda lib, x: lib.sinh(x)),
    _UnaryGradCase("cosh", lambda lib, x: lib.cosh(x)),
    _UnaryGradCase("tanh", lambda lib, x: lib.tanh(x)),
    _UnaryGradCase("asin", lambda lib, x: lib.asin(x)),
    _UnaryGradCase("acos", lambda lib, x: lib.acos(x)),
    _UnaryGradCase("atan", lambda lib, x: lib.atan(x)),
    _UnaryGradCase("log2", lambda lib, x: lib.log2(x)),
    _UnaryGradCase("sgn", lambda lib, x: lib.sgn(x)),
    # LCD-1167
    _UnaryGradCase("exp2", lambda lib, x: lib.exp2(x)),
    _UnaryGradCase(
        "expm1",
        lambda lib, x: lib.expm1(x),
        differs=_Difference(
            "the last bit of cos at -inf",
            (complex(-_INF, 0.0), complex(-_INF, -0.0), complex(-_INF, 1.0), complex(-_INF, -2.0)),
            _expm1_gradient_at_minus_infinity,
        ),
    ),
    _UnaryGradCase("log10", lambda lib, x: lib.log10(x)),
    _UnaryGradCase("log1p", lambda lib, x: lib.log1p(x)),
    _UnaryGradCase("sinc", lambda lib, x: lib.sinc(x)),
    _UnaryGradCase(
        "asinh",
        lambda lib, x: lib.asinh(x),
        differs=_Difference(
            "the reference's z * z loses the sign of a zero lane and reads the other lip",
            (complex(0.0, -2.0),),
            _lip_gradient(_asinh_slope_on_the_lip),
        ),
    ),
    _UnaryGradCase(
        "acosh",
        lambda lib, x: lib.acosh(x),
        differs=_Difference(
            "the reference's z + 1 turns -0 into +0 and reads the upper lip",
            (complex(0.0, -0.0), complex(-0.0, -0.0)),
            _lip_gradient(_acosh_slope_on_the_lip),
        ),
    ),
    _UnaryGradCase("atanh", lambda lib, x: lib.atanh(x)),
    *(_UnaryGradCase(f"pow{e}", _power(e)) for e in _POWER_ROWS),
]


def _unary_grad_params() -> list[Any]:
    out = []
    for case in _UNARY_GRAD_CASES:
        for placement in _PLACEMENTS:
            device, dtype = placement.values
            for g in _UPSTREAM:
                out.append(
                    pytest.param(
                        case, g, device, dtype, id=f"{case.name}-{placement.id}-{_upstream_id(g)}"
                    )
                )
    return out


@pytest.mark.parity
@pytest.mark.parametrize(("case", "upstream", "device", "dtype"), _unary_grad_params())
def test_complex_unary_gradient_matches_the_reference_at_every_special_value(
    ref: ModuleType, case: _UnaryGradCase, upstream: complex, device: str, dtype: lucid.dtype
) -> None:
    """``reciprocal`` at a zero, ``log`` at a zero, ``sqrt`` at ``-0`` are the unary cases of the
    quotient above: a division by an input or its function, conjugated first.  The rest are the
    reference's formulas in its operation order (``g * conj(cos x)``, ``g * conj(e * x ** (e - 1))``).
    """
    name = str(dtype).removeprefix("lucid.")
    gradient = np.full(len(_VALUES), upstream, dtype=np.complex128)

    def grad(lib: ModuleType) -> np.ndarray:
        x = _tensor(lib, _VALUES, name, device).requires_grad_(True)
        out = case.fn(lib, x)
        return _numpy(
            lib.autograd.grad(out, [x], grad_outputs=[_tensor(lib, gradient, name, device)])[0]
        )

    got, want = grad(lucid), grad(ref)
    if case.differs is not None:
        apart = _where(*case.differs.values)
        case.differs.check(got[apart], _VALUES[apart], upstream, name)
        got, want = got[~apart], want[~apart]
    _assert_same_signed(got, want, name)


def _acosh_of_nan_on_the_imaginary_axis(
    got: np.ndarray, z: np.ndarray, upstream: complex, name: str
) -> None:
    assert np.isnan(got.real).all()
    np.testing.assert_allclose(got.imag, np.pi / 2, **_TOL[name])


def _zero_of_either_sign(got: np.ndarray, z: np.ndarray, upstream: complex, name: str) -> None:
    assert (np.abs(got) < 1e-6).all() and (got.imag == 0).all()


_VALUE_OPS = [
    "exp",
    "log",
    "log2",
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
    "asin",
    "acos",
    "atan",
    "exp2",
    "expm1",
    "log10",
    "log1p",
    "sinc",
    "asinh",
    "acosh",
    "atanh",
]
_VALUE_DIFFERENCES: dict[tuple[str, str], _Difference] = {
    **{
        ("acosh", name): _Difference(
            "the standard's nan + i pi / 2 where the reference has nan + i nan (LCD-1149)",
            (complex(0.0, _NAN), complex(-0.0, _NAN)),
            _acosh_of_nan_on_the_imaginary_axis,
        )
        for name in ("complex64", "complex128")
    },
    ("sinc", "complex64"): _Difference(
        "the reference's float32 sinc signs this zero imaginary lane the other way",
        (complex(-2.0, 0.0),),
        _zero_of_either_sign,
    ),
}


@pytest.mark.parity
@pytest.mark.parametrize("op", _VALUE_OPS)
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_unary_value_matches_the_reference_at_every_special_value(
    ref: ModuleType, op: str, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    got = _numpy(getattr(lucid, op)(_tensor(lucid, _VALUES, name, device)))
    want = _numpy(getattr(ref, op)(_tensor(ref, _VALUES, name, device)))
    differs = _VALUE_DIFFERENCES.get((op, name))
    if differs is not None:
        apart = _where(*differs.values)
        differs.check(got[apart], _VALUES[apart], 0j, name)
        got, want = got[~apart], want[~apart]
    _assert_same_signed(got, want, name)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_slopes_keep_their_digits_where_the_reference_formula_loses_them(
    device: str, dtype: lucid.dtype
) -> None:
    """``expm1``'s ``y + 1`` cancels to 0 at a very negative real part, ``sinc``'s quotient
    cancels next to 0 and ``z * z`` overflows: there the accurate slope answers."""
    name = str(dtype).removeprefix("lucid.")

    def grad(op: str, z: complex) -> complex:
        x = lucid.tensor([z], dtype=dtype, device=device).requires_grad_(True)
        g = lucid.tensor([1 + 0j], dtype=dtype, device=device)
        return lucid.autograd.grad(getattr(lucid, op)(x), [x], grad_outputs=[g])[0].item()

    rtol = _TOL[name]["rtol"]
    z = complex(-40.0, 0.5)
    np.testing.assert_allclose(grad("expm1", z), cmath.exp(z).conjugate(), rtol=rtol)
    z = complex(1e-6, 2e-6)
    np.testing.assert_allclose(
        grad("sinc", z), (-(np.pi**2) * z / 3).conjugate(), rtol=max(rtol, 1e-9)
    )
    big = complex(1e20, 1e19)
    np.testing.assert_allclose(grad("asinh", big), (1 / big).conjugate(), rtol=rtol)
    np.testing.assert_allclose(grad("acosh", big), (1 / big).conjugate(), rtol=rtol)


#: Ops of a complex tensor with a real output, whose upstream gradient is real.
_REAL_OUTPUT_OPS: dict[str, Callable[[ModuleType, Any], Any]] = {
    "abs": lambda lib, x: lib.abs(x),
    "angle": lambda lib, x: lib.angle(x),
}


@pytest.mark.parity
@pytest.mark.parametrize("upstream", _UPSTREAM_REAL, ids=lambda g: f"g={g!r}")
@pytest.mark.parametrize("op", list(_REAL_OUTPUT_OPS))
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_real_output_gradient_matches_the_reference_at_every_special_value(
    ref: ModuleType, op: str, upstream: float, device: str, dtype: lucid.dtype
) -> None:
    """``abs`` takes ``g * sgn(z)``: the real ``g`` becomes ``g + 0j`` and multiplies the complex
    ``z / |z|`` (zero at ``z = 0``), so an infinite lane gives a NaN pair, not ``nan + 0j``.
    ``angle`` takes ``g * z / |z|^2 * 1j`` the same way, and ``0`` at ``z = 0`` (LCD-1163)."""
    name = str(dtype).removeprefix("lucid.")
    lane = "float32" if name == "complex64" else "float64"
    gradient = np.full(len(_VALUES), upstream, dtype=np.float64)

    def grad(lib: ModuleType) -> np.ndarray:
        x = _tensor(lib, _VALUES, name, device).requires_grad_(True)
        g = _tensor(lib, gradient, lane, device)
        return _numpy(lib.autograd.grad(_REAL_OUTPUT_OPS[op](lib, x), [x], grad_outputs=[g])[0])

    _assert_same_signed(grad(lucid), grad(ref), name)


_FINITE_GRAD_OPS: dict[str, Callable[[ModuleType, Any, Any], Any]] = {
    "div": lambda lib, a, b: a / b,
    "mul": lambda lib, a, b: a * b,
    "reciprocal": lambda lib, a, b: lib.reciprocal(b),
    "log": lambda lib, a, b: lib.log(b),
    "exp": lambda lib, a, b: lib.exp(a * b),
    "sqrt": lambda lib, a, b: lib.sqrt(b),
    # LCD-1163: the graph form of each backward written in the reference's order.
    "rsqrt": lambda lib, a, b: lib.rsqrt(b),
    "square": lambda lib, a, b: lib.square(b),
    "sin": lambda lib, a, b: lib.sin(b),
    "cos": lambda lib, a, b: lib.cos(b),
    "tan": lambda lib, a, b: lib.tan(b),
    "sinh": lambda lib, a, b: lib.sinh(b),
    "cosh": lambda lib, a, b: lib.cosh(b),
    "tanh": lambda lib, a, b: lib.tanh(b),
    "asin": lambda lib, a, b: lib.asin(b),
    "acos": lambda lib, a, b: lib.acos(b),
    "atan": lambda lib, a, b: lib.atan(b),
    "log2": lambda lib, a, b: lib.log2(b),
    "sgn": lambda lib, a, b: lib.sgn(b),
    # LCD-1167
    "exp2": lambda lib, a, b: lib.exp2(b),
    "expm1": lambda lib, a, b: lib.expm1(b),
    "log10": lambda lib, a, b: lib.log10(b),
    "log1p": lambda lib, a, b: lib.log1p(b),
    "sinc": lambda lib, a, b: lib.sinc(b),
    "asinh": lambda lib, a, b: lib.asinh(b),
    "acosh": lambda lib, a, b: lib.acosh(b),
    "atanh": lambda lib, a, b: lib.atanh(b),
    # ``x ** 0`` has the constant ``1``: its gradient is a plain zero tensor with nothing to differentiate.
    **{f"pow{e}": (lambda lib, a, b, e=e: b**e) for e in _POWER_ROWS if e != 0},
}


@pytest.mark.parity
@pytest.mark.parametrize("op", list(_FINITE_GRAD_OPS))
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_second_order_gradient_matches_the_reference(
    ref: ModuleType, op: str, device: str, dtype: lucid.dtype
) -> None:
    """The graph form of each rewritten backward (``create_graph=True``) differentiates again to the
    reference's second derivative at ordinary operands."""
    name = str(dtype).removeprefix("lucid.")
    rng = np.random.default_rng(7)

    def sample() -> np.ndarray:
        return rng.standard_normal(24) + 1j * rng.standard_normal(24) + (1.5 + 0.5j)

    left, right, upstream = sample(), sample(), sample()
    fn = _FINITE_GRAD_OPS[op]

    def second(lib: ModuleType) -> list[np.ndarray]:
        a = _tensor(lib, left, name, device).requires_grad_(True)
        b = _tensor(lib, right, name, device).requires_grad_(True)
        out = fn(lib, a, b)
        g = _tensor(lib, upstream, name, device)
        first = lib.autograd.grad(
            out, [a, b], grad_outputs=[g], create_graph=True, allow_unused=True
        )
        live = [t for t in first if t is not None]
        scalar = sum(lib.real(t).sum() + lib.imag(t).sum() * 0.5 for t in live)
        return [
            _numpy(t) if t is not None else np.zeros(24, dtype=np.complex128)
            for t in lib.autograd.grad(scalar, [a, b], allow_unused=True)
        ]

    for g, w in zip(second(lucid), second(ref), strict=True):
        _assert_same(g, w, name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_angle_second_order_gradient_matches_the_reference(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    """``angle`` has a real output, so its upstream gradient is real; the graph form of its backward
    differentiates again to the reference's second derivative (LCD-1163)."""
    name = str(dtype).removeprefix("lucid.")
    lane = "float32" if name == "complex64" else "float64"
    rng = np.random.default_rng(11)
    values = rng.standard_normal(24) + 1j * rng.standard_normal(24) + (1.5 + 0.5j)
    upstream = rng.standard_normal(24)

    def second(lib: ModuleType) -> np.ndarray:
        x = _tensor(lib, values, name, device).requires_grad_(True)
        first = lib.autograd.grad(
            lib.angle(x),
            [x],
            grad_outputs=[_tensor(lib, upstream, lane, device)],
            create_graph=True,
        )[0]
        scalar = lib.real(first).sum() + lib.imag(first).sum() * 0.5
        return _numpy(lib.autograd.grad(scalar, [x])[0])

    _assert_same(second(lucid), second(ref), name)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_complex_neg_is_a_lane_negation(ref: ModuleType, device: str, dtype: lucid.dtype) -> None:
    """``-(0+0j)`` is ``-0-0j``: the CPU stream computed ``0 - z``, which is ``+0+0j``."""
    name = str(dtype).removeprefix("lucid.")

    def run(lib: ModuleType) -> list[np.ndarray]:
        x = _tensor(lib, _VALUES, name, device)
        grid = x.reshape(7, 7).transpose(0, 1)
        return [
            _numpy(-x),
            _numpy(lib.neg(x)),
            _numpy(x.neg()),
            _numpy(-grid),
            _numpy(-x[3].reshape(())),
            _numpy(-x[:0]),
        ]

    for g, w in zip(run(lucid), run(ref), strict=True):
        _assert_same_signed(g, w, name)
    for z in (complex(0.0, 0.0), complex(0.0, -0.0), complex(-0.0, 0.0), complex(-0.0, -0.0)):
        t = lucid.tensor([z], dtype=dtype, device=device)
        got = (-t).tolist()[0]
        assert (np.signbit(got.real), np.signbit(got.imag)) == (
            not np.signbit(z.real),
            not np.signbit(z.imag),
        )


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float64])
def test_real_neg_keeps_the_sign_of_zero(dtype: lucid.dtype, device: str) -> None:
    """The real negation was already a lane negation; the complex one now agrees with it."""
    if device == "metal" and dtype is lucid.float64:
        pytest.skip("Metal holds no float64")
    t = lucid.tensor([0.0, -0.0], dtype=dtype, device=device)
    assert [bool(np.signbit(v)) for v in (-t).tolist()] == [True, False]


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
@pytest.mark.parametrize("layout", ["broadcast", "transposed-view", "zero-d", "empty"])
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


_UNARY_OPS: list[tuple[str, Callable[[Any], Any]]] = [
    ("reciprocal", lambda x: x.reciprocal()),
    ("sqrt", lambda x: x.sqrt()),
    ("rsqrt", lambda x: x.rsqrt()),
]


def _unary_params() -> list[Any]:
    return [
        pytest.param(fn, *placement.values, id=f"{name}-{placement.id}")
        for name, fn in _UNARY_OPS
        for placement in _PLACEMENTS
    ]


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


def _bits(values: np.ndarray, name: str) -> np.ndarray:
    """Both lanes of ``values`` as raw bits, every NaN one NaN (its payload and sign are not the point)."""
    lane = np.float32 if name == "complex64" else np.float64
    word = np.uint32 if name == "complex64" else np.uint64
    out = []
    for part in (values.real, values.imag):
        part = part.astype(lane)
        out.append(np.where(np.isnan(part), lane(np.nan), part).view(word))
    return np.stack(out)


@pytest.mark.parity
@pytest.mark.parametrize("op", ["sqrt", "rsqrt"])
@pytest.mark.parametrize("sample", ["special", "normal", "wide-range", "axes"])
@pytest.mark.parametrize("dtype", [lucid.complex64, lucid.complex128])
def test_cpu_complex_sqrt_and_rsqrt_are_the_references_to_the_last_bit(
    ref: ModuleType, op: str, sample: str, dtype: lucid.dtype
) -> None:
    """The reference's complex ``sqrt`` is neither ``csqrt`` nor libc++'s polar ``std::sqrt``
    (``sqrt(-2 + 0j)`` is ``0 + 1.414j``, where the polar form leaves ``1.07e-07`` in the real
    lane): ``t = sqrt((|z| -+ x) / 2)`` on one lane, ``|y| / (2 t)`` on the other, with the axes,
    the infinities and NaN written out (LCD-1163).  ``rsqrt`` is the reference's ``1 / sqrt``.
    The comparison is bitwise, signed zeros and infinities included."""
    name = str(dtype).removeprefix("lucid.")
    rng = np.random.default_rng(3)
    if sample == "special":
        values = _VALUES
    elif sample == "normal":
        values = rng.standard_normal(4096) + 1j * rng.standard_normal(4096)
    elif sample == "wide-range":
        scale = 10.0 ** rng.integers(-18, 19, size=(2, 4096))
        values = rng.standard_normal(4096) * scale[0] + 1j * rng.standard_normal(4096) * scale[1]
    else:
        # Zero and signed-zero lanes beside every finite one: the cases of the algorithm's branches.
        lanes = np.array([0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 1e-30, -1e-30, 1e30, -1e30])
        values = np.array([complex(re, im) for re in lanes for im in lanes])
    got = _numpy(getattr(_tensor(lucid, values, name, "cpu"), op)())
    want = _numpy(getattr(_tensor(ref, values, name, "cpu"), op)())
    np.testing.assert_array_equal(_bits(got, name), _bits(want, name))


_FINITE_OPS: list[tuple[str, Callable[[Any, Any], Any]]] = [
    ("div", lambda a, b: a / b),
    ("reciprocal", lambda a, b: a.reciprocal()),
    ("sqrt", lambda a, b: a.sqrt()),
    ("rsqrt", lambda a, b: a.rsqrt()),
]
_FINITE_REL_TOL = {"complex64": 2e-6, "complex128": 1e-13}


def _finite_params() -> list[Any]:
    return [
        pytest.param(fn, *placement.values, id=f"{name}-{placement.id}")
        for name, fn in _FINITE_OPS
        for placement in _PLACEMENTS
    ]


@pytest.mark.parity
@pytest.mark.parametrize("spread", [0, 20], ids=["unit-scale", "wide-range"])
@pytest.mark.parametrize(("fn", "device", "dtype"), _finite_params())
def test_complex_quotient_and_roots_are_accurate_at_finite_operands(
    ref: ModuleType, fn: Callable[[Any, Any], Any], spread: int, device: str, dtype: lucid.dtype
) -> None:
    """The reference rounds each of these to a few ulp.  On normal samples MLX's own ``sqrt`` is
    1.4e-4 off (``(|z| - Re z) / 2`` cancels), and on samples scaled by 1e-20 .. 1e20 its quotient
    and reciprocal are NaN or far off (``c^2 + d^2`` leaves float32), where the operands' ratio is
    of order one.  The CPU ``sqrt`` is the reference's algorithm and agrees to the last bit."""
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


@pytest.mark.parametrize("shape", [(1,), ()], ids=["one-element", "zero-d"])
@pytest.mark.parametrize("op", [name for name in _VALUE_OPS if name not in ("exp", "log")])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_one_element_value_and_gradient_are_those_of_a_longer_tensor(
    device: str, op: str, shape: tuple[int, ...], dtype: lucid.dtype
) -> None:
    """A one-element complex fill on Metal reports its real part to ``.imag``, and so does a
    ``where`` that takes it: the composites build their constants from two real lanes."""
    name = str(dtype).removeprefix("lucid.")

    def run(values: np.ndarray, shape: tuple[int, ...]) -> list[np.ndarray]:
        x = _tensor(lucid, values, name, device).reshape(*shape).detach().requires_grad_(True)
        out = getattr(lucid, op)(x)
        seed = _tensor(lucid, values, name, device).reshape(*shape)
        (gradient,) = lucid.autograd.grad(out, [x], grad_outputs=[seed])
        return [_numpy(out), _numpy(gradient)]

    # Ordinary points and both sides of ``sinc``'s and ``expm1``'s changes of form.
    for z in (0.3 + 0.4j, 1e-3 + 2e-3j, -30.0 + 0.5j, -2.0 + 0j):
        longer = run(np.full(3, z), (3,))
        for got, want in zip(run(np.full(1, z), shape), longer, strict=True):
            for lane in ("real", "imag"):
                np.testing.assert_allclose(
                    getattr(got.reshape(-1), lane),
                    getattr(want[:1], lane),
                    rtol=_TOL[name]["rtol"],
                    atol=0,
                )


# LCD-1281: cumprod, subnormal parts, and two places where the digits were lost.

_DEVICES = ["cpu", "metal"]


def _sequential(x: np.ndarray, axis: int) -> np.ndarray:
    """``(1 + 0j) * x0 * x1 ...`` by the plain product, in float32."""
    moved = np.moveaxis(x.astype(np.complex64), axis, -1)
    out = np.empty_like(moved)
    for line in np.ndindex(moved.shape[:-1]):
        acc = (np.float32(1), np.float32(0))
        for k, z in enumerate(moved[line]):
            re = acc[0] * z.real - acc[1] * z.imag
            im = acc[0] * z.imag + acc[1] * z.real
            acc = (re, im)
            out[line + (k,)] = complex(float(re), float(im))
    return np.moveaxis(out, -1, axis)


@pytest.mark.parametrize("device", _DEVICES)
def test_complex_cumprod_starts_from_one_and_follows_the_sequential_product(device: str) -> None:
    x = lucid.tensor([complex(_INF, 0), 1, 2], dtype=lucid.complex64, device=device)
    got = _numpy(lucid.cumprod(x, dim=0))
    assert np.isinf(got[0].real) and np.isnan(got[0].imag)
    assert np.isnan(got[1:].real).all() and np.isnan(got[1:].imag).all()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_complex_cumprod_rewrites_only_the_non_finite_lines(device: str, axis: int) -> None:
    rng = np.random.default_rng(0)
    base = (rng.standard_normal((5, 6, 7)) + 1j * rng.standard_normal((5, 6, 7))).astype(
        np.complex64
    )
    base[1, 2, 3] = complex(_INF, 0)
    base[4, 0, 0] = complex(0, _NAN)
    base[2, 3] = 1e30  # finite operands, overflowing product
    x = lucid.tensor(base, device=device)
    got = _numpy(lucid.cumprod(x, dim=axis))
    want = _sequential(base, axis)
    np.testing.assert_allclose(got.real, want.real, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got.imag, want.imag, rtol=1e-4, atol=1e-5)
    # A permuted (non-contiguous) operand takes the same road.
    turned = _numpy(lucid.cumprod(x.permute(2, 0, 1), dim=(axis + 1) % 3))
    want_turned = np.transpose(want, (2, 0, 1))
    np.testing.assert_allclose(turned.real, want_turned.real, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(turned.imag, want_turned.imag, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_complex_cumprod_of_a_large_operand_with_and_without_a_non_finite_line(device: str) -> None:
    n = 1 << 20  # from here Metal checks the last values before rewriting
    theta = lucid.linspace(0.0, 50.0, n, device=device)
    unit = lucid.complex(lucid.cos(theta), lucid.sin(theta))
    finite = _numpy(lucid.cumprod(unit, dim=0))
    assert np.isfinite(finite.real).all() and np.isfinite(finite.imag).all()
    bad = _numpy(unit).copy()
    bad[n // 2] = complex(_INF, 0)
    got = _numpy(lucid.cumprod(lucid.tensor(bad, device=device), dim=0))
    np.testing.assert_array_equal(got[: n // 2], finite[: n // 2])
    assert np.isnan(got[n // 2 + 3 :].real).all() and np.isnan(got[n // 2 + 3 :].imag).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_complex_cumprod_of_empty_and_zero_d_operands(device: str) -> None:
    empty = lucid.zeros((3, 0), dtype=lucid.complex64, device=device)
    assert _numpy(lucid.cumprod(empty, dim=1)).shape == (3, 0)
    scalar = lucid.tensor(2 + 1j, dtype=lucid.complex64, device=device)
    assert _numpy(lucid.cumprod(scalar, dim=0)) == 2 + 1j


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("fn", "z", "want"),
    [
        ("cosh", complex(100, 1e-40), complex(_INF, _INF)),
        ("cosh", complex(100, -1e-40), complex(_INF, -_INF)),
        ("cosh", complex(-100, 1e-40), complex(_INF, -_INF)),
        ("sinh", complex(100, 1e-40), complex(_INF, _INF)),
        ("sinh", complex(-100, -1e-40), complex(-_INF, -_INF)),
    ],
)
def test_subnormal_part_beside_an_overflow(device: str, fn: str, z: complex, want: complex) -> None:
    x = lucid.tensor([z], dtype=lucid.complex64, device=device)
    got = _numpy(getattr(lucid, fn)(x))[0]
    assert got.real == want.real and got.imag == want.imag


@pytest.mark.parametrize("device", _DEVICES)
def test_cos_of_a_subnormal_has_a_negative_zero_imaginary_part(device: str) -> None:
    x = lucid.tensor([complex(1e-40, 0.0)], dtype=lucid.complex64, device=device)
    got = _numpy(lucid.cos(x))[0]
    assert got.real == 1.0 and got.imag == 0.0 and np.signbit(got.imag)


# The documented limit (``lucid.exp``, ``lucid.expm1``): Metal flushes the subnormal imaginary
# part before the exponential's overflow meets it.  MLX's kernel answers ``exp``; a Lucid one
# doubled the cost of a small call (LCD-1287).
@pytest.mark.parametrize(
    ("device", "fn", "want"),
    [
        ("cpu", "exp", complex(_INF, _INF)),
        ("cpu", "expm1", complex(_INF, _INF)),
        ("metal", "exp", complex(_INF, 0.0)),
        ("metal", "expm1", complex(_INF, _NAN)),
    ],
)
def test_exponential_of_a_subnormal_beside_an_overflow(device: str, fn: str, want: complex) -> None:
    x = lucid.tensor([complex(100, 1e-40)], dtype=lucid.complex64, device=device)
    got = _numpy(getattr(lucid, fn)(x))[0]
    # Part by part: a complex comparison takes any value with a NaN part for any other.
    np.testing.assert_array_equal(got.real, want.real)
    np.testing.assert_array_equal(got.imag, want.imag)
    doc = str(getattr(lucid, fn).__doc__)
    assert "subnormal" in doc


def _assert_parts(got: np.ndarray, want: list[complex]) -> None:
    """Each part of ``got`` is that of ``want`` in complex64; a subnormal part may read 0."""
    expected = np.array(want, dtype=np.complex64)
    for part, ideal in ((got.real, expected.real), (got.imag, expected.imag)):
        flushed = (np.abs(ideal) < np.finfo(np.float32).tiny) & (part == 0)
        np.testing.assert_allclose(np.where(flushed, ideal, part), ideal, rtol=1e-5, atol=0)


_TINY = 1e-45  # the smallest subnormal float32
_SUB = 1e-40
#: Operands whose subnormal part decides the value, by function, on both devices.
_SUBNORMAL_OPERANDS: dict[str, list[complex]] = {
    **{
        name: [
            complex(_TINY, 0),
            complex(-_TINY, 0),
            complex(_SUB, -_SUB),
            complex(-_SUB, 0),
            complex(1e-30, _SUB),
            complex(_SUB, 1e-30),
            complex(1e-10, -_SUB),
        ]
        for name in ("log", "log2", "log10", "sqrt", "rsqrt")
    },
    "asin": [complex(1, _SUB), complex(-1, _SUB), complex(1, -_SUB)],
    "acos": [complex(1, _SUB), complex(-1, _SUB), complex(1, -_SUB)],
    # ``sinh`` / ``cosh`` of 80 are finite; times the subnormal sine they are normal.
    "sinh": [complex(80, _SUB), complex(-80, -_SUB)],
    "cosh": [complex(80, _SUB), complex(-80, -_SUB)],
}
#: Ones where the CPU's float32 rounds the modulus of the operand, or overflows, so that only
#: Metal's scaled operand gives the exact value.
_METAL_ONLY_OPERANDS: dict[str, list[complex]] = {
    **{
        name: [complex(0, _TINY), complex(_TINY, _TINY)]
        for name in ("log", "log2", "log10", "sqrt", "rsqrt")
    },
    "atan": [complex(_SUB, 1), complex(_SUB, -1)],
}
_EXACT: dict[str, Callable[[complex], complex]] = {
    "log": cmath.log,
    "log2": lambda z: cmath.log(z) / float(np.log(2.0)),
    "log10": cmath.log10,
    "sqrt": cmath.sqrt,
    "rsqrt": lambda z: 1 / cmath.sqrt(z),
    **{name: getattr(cmath, name) for name in ("asin", "acos", "atan", "sinh", "cosh")},
    **{name: getattr(cmath, name) for name in ("asinh", "acosh", "atanh")},
}


def _check_exact(device: str, fn: str, operands: list[complex]) -> None:
    exact = [_EXACT[fn](complex(z)) for z in np.array(operands, dtype=np.complex64)]
    x = lucid.tensor(operands, dtype=lucid.complex64, device=device)
    _assert_parts(_numpy(getattr(lucid, fn)(x)), exact)


@pytest.mark.parametrize("fn", sorted(_SUBNORMAL_OPERANDS))
@pytest.mark.parametrize("device", _DEVICES)
def test_complex_function_reads_a_subnormal_part(device: str, fn: str) -> None:
    _check_exact(device, fn, _SUBNORMAL_OPERANDS[fn])


@pytest.mark.parametrize("fn", sorted(_METAL_ONLY_OPERANDS))
def test_metal_complex_function_of_the_smallest_parts(fn: str) -> None:
    _check_exact("metal", fn, _METAL_ONLY_OPERANDS[fn])


# The inverse hyperbolic functions are composites of real ops, which flush (their docstrings).
@pytest.mark.parametrize(
    ("fn", "z", "want"),
    [
        ("acosh", complex(1, _SUB), complex(0.0, 0.0)),
        ("asinh", complex(_SUB, 1), complex(0.0, np.pi / 2)),
        ("atanh", complex(1, _SUB), complex(_INF, 0.0)),
    ],
)
def test_metal_inverse_hyperbolic_of_a_subnormal_part_is_the_documented_limit(
    fn: str, z: complex, want: complex
) -> None:
    x = lucid.tensor([z], dtype=lucid.complex64, device="metal")
    got = _numpy(getattr(lucid, fn)(x))[0]
    np.testing.assert_array_equal(got.real, np.float32(want.real))
    np.testing.assert_array_equal(got.imag, np.float32(want.imag))
    assert "subnormal" in str(getattr(lucid, "arc" + fn[1:]).__doc__)


@pytest.mark.parametrize("exponent", [0.01, 0.5 + 1j, -0.25])
@pytest.mark.parametrize("device", _DEVICES)
def test_complex_power_of_a_subnormal_base(device: str, exponent: complex) -> None:
    bases = [complex(0, _TINY), complex(_SUB, 0), complex(-_SUB, _SUB), complex(1e-10, _SUB)]
    if device == "cpu":
        bases = bases[1:]  # the CPU rounds the modulus of the smallest one
    x = lucid.tensor(bases, dtype=lucid.complex64, device=device)
    y = lucid.full_like(x, exponent)
    want = [
        cmath.exp(complex(y_) * cmath.log(complex(z)))
        for z, y_ in zip(np.array(bases, dtype=np.complex64), _numpy(y), strict=True)
    ]
    np.testing.assert_allclose(_numpy(x**y), np.array(want, dtype=np.complex64), rtol=2e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_complex_quotient_by_a_subnormal_is_the_cpus(device: str) -> None:
    parts = [
        complex(_TINY, 0),
        complex(0, _TINY),
        complex(_SUB, _SUB),
        complex(_SUB, 0),
        complex(1, 0),
        complex(1e-30, 1e-30),
        complex(1e-30, _SUB),
        complex(1e10, _SUB),
        complex(1e30, 0),
    ]
    left = [z for z in parts for _ in parts]
    right = [w for _ in parts for w in parts]

    def quotient(where: str) -> np.ndarray:
        a = lucid.tensor(left, dtype=lucid.complex64, device=where)
        return _numpy(a / lucid.tensor(right, dtype=lucid.complex64, device=where))

    want, got = quotient("cpu"), quotient(device)
    finite = np.isfinite(want)
    for part, ideal in ((got.real, want.real), (got.imag, want.imag)):
        np.testing.assert_array_equal(part[~finite], ideal[~finite])
    # Against the modulus: a part far below the other carries only the rounding of the other,
    # and the CPU loses some that Metal's scaled operands keep (``1e-40 / (1e-30 + 1e-40j)``).
    # A subnormal result is flushed.
    error = np.abs(got[finite] - want[finite])
    assert (error <= 3e-6 * np.abs(want[finite]) + np.finfo(np.float32).tiny).all()
    reciprocal = lucid.reciprocal(lucid.tensor(parts, dtype=lucid.complex64, device=device))
    # ``1 / z`` is the block of the quotients whose dividend is 1 (``parts[4]``).
    np.testing.assert_allclose(
        _numpy(reciprocal), want[4 * len(parts) : 5 * len(parts)], rtol=3e-6, atol=0
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_complex_tan_at_half_pi(device: str) -> None:
    half_pi = float(np.float32(np.pi / 2))
    x = lucid.tensor([complex(half_pi, 0.0)], dtype=lucid.complex64, device=device)
    got = _numpy(lucid.tan(x))[0]
    np.testing.assert_allclose(got.real, np.tan(np.float64(half_pi)), rtol=1e-6)
    assert got.imag == 0.0
    turned = _numpy(
        lucid.tanh(lucid.tensor([complex(0.0, half_pi)], dtype=lucid.complex64, device=device))
    )
    np.testing.assert_allclose(turned.imag[0], np.tan(np.float64(half_pi)), rtol=1e-6)


def test_complex128_tan_at_half_pi() -> None:
    x = lucid.tensor([complex(np.pi / 2, 0.0)], dtype=lucid.complex128)
    np.testing.assert_allclose(_numpy(lucid.tan(x))[0].real, np.tan(np.pi / 2), rtol=1e-12)


# ``log10`` divides ``log`` and ``log1p`` corrects it, so both share its near-circle form.
_LOGARITHMS = [
    ("log", 1.0),
    ("log2", float(np.log(2.0))),
    ("log10", float(np.log(10.0))),
    ("log1p", 1.0),
]


@pytest.mark.parametrize(("fn", "unit"), _LOGARITHMS)
@pytest.mark.parametrize("device", _DEVICES)
def test_complex_logarithm_keeps_its_digits_near_the_unit_circle(
    device: str, fn: str, unit: float
) -> None:
    # One part near +-1: ``|z|^2 - 1`` is exact there.  Away from the axes it cancels and is only
    # as good as the float32 sum (both streams).
    z = np.array([1 + 1e-4j, 1e-3j + 1, -1 + 1e-4j, 1e-4 + 1j, 1.0001 - 0.001j], dtype=np.complex64)
    # ``log1p`` takes ``z - 1``; the circle it is near is that of its argument plus one.
    x = z - np.complex64(1) if fn == "log1p" else z
    w = x.astype(np.complex128) + (1 if fn == "log1p" else 0)
    big, small = np.maximum(abs(w.real), abs(w.imag)), np.minimum(abs(w.real), abs(w.imag))
    want = 0.5 * np.log1p((big - 1) * (big + 1) + small**2) / unit
    got = _numpy(getattr(lucid, fn)(lucid.tensor(x, device=device))).real
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=0)


@pytest.mark.parametrize("fn", [name for name, _ in _LOGARITHMS])
@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", lucid.complex64), ("cpu", lucid.complex128), ("metal", lucid.complex64)],
    ids=["cpu-c64", "cpu-c128", "metal-c64"],
)
def test_complex_logarithm_of_a_nan_part_is_nan_in_both(
    device: str, dtype: lucid.dtype, fn: str
) -> None:
    # A finite part whose square is within 0.5 of 1 (0.6, 0.8), and ones where it is not.
    finite = [sign * v for v in (0.1, 0.6, 0.8, 2.0) for sign in (1.0, -1.0)]
    z = [complex(v, _NAN) for v in finite] + [complex(_NAN, v) for v in finite]
    if fn == "log1p":
        z = [w - 1 for w in z]
    got = _numpy(getattr(lucid, fn)(lucid.tensor(z, dtype=dtype, device=device)))
    assert np.isnan(got.real).all(), got
    assert np.isnan(got.imag).all(), got


# The documented limit of the complex matrix product (``lucid.matmul``): at an infinity the
# two devices form the sum differently.  The vector-shaped pair is the docstring's, and the
# CPU's BLAS answers it by the version of macOS (26: inf, 27: nan); in the matrix pair
# Metal's three real products lose the infinite imaginary part.
@pytest.mark.parametrize(
    ("a", "b", "cpu", "metal"),
    [
        ([[1, _INF]], [[1], [2]], [complex(_NAN, _NAN), complex(_INF, _NAN)], complex(_INF, _NAN)),
        ([[_INF, 0], [0, 1]], [[1 + 1j, 0], [0, 1]], [complex(_INF, _INF)], complex(_INF, _NAN)),
    ],
    ids=["vector-shaped", "matrix"],
)
def test_complex_matmul_at_an_infinity_is_the_documented_limit(
    a: list[list[complex]], b: list[list[complex]], cpu: list[complex], metal: complex
) -> None:
    def product(device: str) -> np.ndarray:
        x = lucid.tensor(a, dtype=lucid.complex64, device=device)
        return _numpy(x @ lucid.tensor(b, dtype=lucid.complex64, device=device))

    on_cpu, on_metal = product("cpu"), product("metal")
    # Part by part: a complex comparison takes any value with a NaN part for any other.
    for got, answers in ((on_cpu[0, 0], cpu), (on_metal[0, 0], [metal])):
        parts = str((float(got.real), float(got.imag)))
        assert parts in [str((want.real, want.imag)) for want in answers]
    finite = np.isfinite(on_cpu) & np.isfinite(on_metal)
    np.testing.assert_array_equal(on_metal[finite], on_cpu[finite])
    assert "``[[1, inf]] @ [[1], [2]]``" in str(lucid.matmul.__doc__)


# LCD-1293: subnormal parts.  ``1e-40`` is subnormal in float32 and normal in
# float64, so each operand is asked for in both.
_SUB = 1e-40
_SMALL_LOG1P = [
    complex(1e-20, _SUB),
    complex(0.0, _SUB),
    complex(-0.0, -_SUB),
    complex(_SUB, _SUB),
    complex(1e-20, -1e-20),
]


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_log1p_of_a_tiny_complex_operand_is_the_operand(dtype: str, device: str) -> None:
    if device == "metal" and dtype == "complex128":
        pytest.skip("Metal has no complex128")
    z = lucid.tensor(_SMALL_LOG1P, dtype=getattr(lucid, dtype), device=device)
    z.requires_grad = True
    out = lucid.log1p(z)
    out.real.sum().backward()
    # Metal flushes a subnormal result.
    for got, want, grad in zip(out.tolist(), _SMALL_LOG1P, z.grad.tolist()):
        assert got.real == pytest.approx(want.real, rel=1e-6, abs=1e-37), want
        assert got.imag == pytest.approx(want.imag, rel=1e-6, abs=1e-37), want
        assert grad == pytest.approx(1.0, abs=1e-6), want


@pytest.mark.parametrize("sub", [1e-310, 5e-324])
def test_log1p_of_a_subnormal_complex128_operand_is_the_operand(sub: float) -> None:
    # Compared exactly: an absolute tolerance would pass a zero.
    given = [complex(sub, sub), complex(0.0, sub), complex(-0.0, -sub), complex(1e-20, sub)]
    z = lucid.tensor(given, dtype=lucid.complex128, requires_grad=True)
    out = lucid.log1p(z)
    out.real.sum().backward()
    assert out.tolist() == given
    assert z.grad.tolist() == pytest.approx([1.0] * len(given))


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_log1p_beside_a_negative_zero_real_part_is_not_negative(dtype: str, device: str) -> None:
    # The real part is +y^2/2, which rounds to +0 here; -0 would be its negation.
    if device == "metal" and dtype == "complex128":
        pytest.skip("Metal has no complex128")
    # Metal reads a subnormal part as zero, and answers as for a zero operand.
    subs = [1e-40] if dtype == "complex64" else [1e-310, 5e-324]
    if device == "metal":
        subs = []
    ys = [sign * y for y in [1e-30, *subs] for sign in (1.0, -1.0)]
    z = lucid.tensor([complex(-0.0, y) for y in ys], dtype=getattr(lucid, dtype), device=device)
    for y, got in zip(ys, lucid.log1p(z).tolist()):
        assert math.copysign(1.0, got.real) == 1.0, y
        assert math.copysign(1.0, got.imag) == math.copysign(1.0, y), y


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_log1p_keeps_the_signs_of_a_zero_operand(dtype: str, device: str) -> None:
    if device == "metal" and dtype == "complex128":
        pytest.skip("Metal has no complex128")
    zeros = [complex(-0.0, 0.0), complex(-0.0, -0.0), complex(0.0, -0.0)]
    z = lucid.tensor(zeros, dtype=getattr(lucid, dtype), device=device)
    for want, got in zip(zeros, lucid.log1p(z).tolist()):
        assert math.copysign(1.0, got.imag) == math.copysign(1.0, want.imag), want


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_log1p_of_a_huge_imaginary_part_keeps_the_real_part(dtype: str, device: str) -> None:
    if device == "metal" and dtype == "complex128":
        pytest.skip("Metal has no complex128")
    z = lucid.tensor([complex(0.0, 3e38)], dtype=getattr(lucid, dtype), device=device)
    (got,) = lucid.log1p(z).tolist()
    assert got.real == pytest.approx(math.log(3e38), rel=1e-6)
    assert got.imag == pytest.approx(math.pi / 2, rel=1e-6)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_atan_and_atanh_beside_their_poles_stay_finite(dtype: str, sign: float) -> None:
    # CPU: the Metal kernels are ``ComplexLibm.h``'s.  The last two offsets are
    # sqrt(min), from where 4 / y^2 overflows.
    offsets = [_SUB, 2.0**-149, 2.0**-63 if dtype == "complex64" else 2.0**-511]
    of = getattr(lucid, dtype)
    for offset in offsets:
        big = 0.5 * (math.log(2.0) - math.log(offset))
        (got,) = lucid.atan(lucid.tensor([complex(sign * offset, 1.0)], dtype=of)).tolist()
        assert got.real == pytest.approx(sign * math.pi / 4, rel=1e-6), offset
        assert got.imag == pytest.approx(big, rel=1e-6), offset
        (got,) = lucid.atanh(lucid.tensor([complex(sign, offset)], dtype=of)).tolist()
        assert got.real == pytest.approx(sign * big, rel=1e-6), offset
        assert got.imag == pytest.approx(math.pi / 4, rel=1e-6), offset


# LCD-1325: the smallest normal float32, where half a part is subnormal though no part is.
_NORMAL = 2.0**-126
_TINY_OPERANDS = [
    complex(re, im)
    for re in (_NORMAL, -_NORMAL, 0.0, -0.0)
    for im in (_NORMAL, -_NORMAL, 0.0, -0.0)
    if re != 0.0 or im != 0.0
]


@pytest.mark.parametrize("fn", ["sqrt", "rsqrt"])
def test_complex_root_of_smallest_normal_parts(fn: str, device: str) -> None:
    def root(where: str) -> list[complex]:
        z = lucid.tensor(_TINY_OPERANDS, dtype=lucid.complex64, device=where)
        return getattr(lucid, fn)(z).tolist()

    # The CPU signs the zeros as the reference does.
    for operand, got, cpu in zip(_TINY_OPERANDS, root(device), root("cpu")):
        want = cmath.sqrt(operand)
        if fn == "rsqrt":
            want = want.conjugate() / abs(operand)
        for part in ("real", "imag"):
            have = getattr(got, part)
            assert have == pytest.approx(getattr(want, part), rel=1e-6, abs=0.0), operand
            sign = math.copysign(1.0, getattr(cpu, part))
            assert math.copysign(1.0, have) == sign, (operand, part)


@pytest.mark.parametrize("fn", ["log", "log2", "log10"])
def test_complex_log_beside_a_subnormal_part(fn: str, device: str) -> None:
    subs = [2.0**-149, -(2.0**-149), 1e-40, -1e-40]
    given = [complex(x, s) for x in (0.5, -0.5, 2.0, -2.0) for s in subs]
    given += [complex(s, y) for y in (0.5, -0.5, 2.0, -2.0) for s in subs]
    unit = {"log": 1.0, "log2": math.log(2.0), "log10": math.log(10.0)}[fn]
    z = lucid.tensor(given, dtype=lucid.complex64, device=device)
    for operand, got in zip(z.tolist(), getattr(lucid, fn)(z).tolist()):
        want = cmath.log(operand) / unit
        assert got.real == pytest.approx(want.real, rel=5e-7), operand
        # A subnormal angle is written as zero on Metal; its sign stays.
        assert got.imag == pytest.approx(want.imag, rel=5e-7, abs=_NORMAL), operand
        assert math.copysign(1.0, got.imag) == math.copysign(1.0, want.imag), operand


def test_complex_power_one_keeps_tiny_parts(device: str) -> None:
    z = complex(-2 * _NORMAL, -_NORMAL)
    x = lucid.tensor([z], dtype=lucid.complex64, device=device)
    got = (x ** lucid.full_like(x, 1.0)).item()
    assert math.isclose(got.real, z.real, rel_tol=1e-5)
    assert math.isclose(got.imag, z.imag, rel_tol=1e-5)


def test_complex_angle_of_subnormal_parts(device: str) -> None:
    tiny = _NORMAL / 8
    operands = [complex(0.0, tiny), complex(-tiny, tiny), complex(tiny, -tiny)]
    x = lucid.tensor(operands, dtype=lucid.complex64, device=device)
    for got, z in zip(lucid.angle(x).tolist(), operands):
        assert math.isclose(got, cmath.phase(z), rel_tol=1e-6), z
