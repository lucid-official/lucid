"""Complex square, sqrt, rsqrt, exp and the libm families on the CPU stream (LCD-1136).

The CPU unary table had no complex row for these ops: ``lucid.exp`` of a complex tensor raised
``NotImplementedError: exp: dtype not supported`` where Metal and the reference answered.  They
now take one loop over the element (``cpu::vz_apply``, ``backend/cpu/ComplexMath.h``):

* ``sqrt``, ``exp``, ``sin``, ``cos``, ``tan``, ``sinh``, ``cosh``, ``tanh``, ``asin``, ``acos``,
  ``atan`` are the ``std::`` function of the element, the call the reference's CPU kernel makes;
* ``square`` is ``x * x`` by the plain product, the kernel ``a * a`` takes;
* ``rsqrt`` is ``1 / sqrt(x)`` and ``log2`` is ``log(x) / (ln 2 + 0j)``, both through
  ``complex_div`` (``ComplexArith.h``), the reference's quotient: ``std::complex``'s ``/`` differs
  at an infinite or NaN lane, and so does scaling each lane of ``log2``.

The backward formulas of ``sqrt``, ``rsqrt``, ``square`` and the trigonometric family multiply by
a real chain-rule constant, so ``mul_scalar`` took complex64 / complex128 as a complex product by
``scalar + 0j`` as well.

Guards: every op against a closed form and its gradient against the conjugate derivative
(``autograd/ComplexGrad.h``), the reference at every value of ``{inf, -inf, nan, 0, -0, 1, -2}^2``
(49 values, per lane, both widths), the reference's gradient, and the layouts of the CPU kernel:
empty, 0-d, a transposed view, and a run past the parallel grain.

Metal's answers at the non-finite values are not compared: they differ from the reference for most
of these ops (``sqrt`` at 14 of the 49 values, ``sin`` at 18, ``log2`` at 28), which is MLX's
arithmetic and not the CPU stream's.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import device_dtype_params
from lucid.test._fixtures.tolerance_guard import noise_when_below

_PLACEMENTS = device_dtype_params([lucid.complex64, lucid.complex128])
_CPU_PLACEMENTS = device_dtype_params([lucid.complex64, lucid.complex128], devices=["cpu"])

#: dtype name -> comparison tolerance.  The closed forms are taken from the inputs rounded to the
#: dtype, so what is left is the kernel's own rounding.
_TOL = {"complex64": {"rtol": 2e-4, "atol": 2e-5}, "complex128": {"rtol": 1e-11, "atol": 1e-12}}

_INF, _NAN = float("inf"), float("nan")
_LANE = [_INF, -_INF, _NAN, 0.0, -0.0, 1.0, -2.0]
_POOL = np.array([complex(re, im) for re in _LANE for im in _LANE], dtype=np.complex128)

#: No point is on a branch cut or a pole: every one has a non-zero imaginary part and a
#: real part clear of the poles of ``tan`` and the cuts of ``asin`` / ``acos``.
_Z = np.array([1 + 2j, -0.5 + 0.3j, 0.7 - 1.1j, 2.0 - 0.5j, -1.5 - 0.2j])

#: Elements of a run split across cores: past ``kComplexMathGrain`` (4096) several times over.
_LARGE = 3 * 4096 + 17


@dataclass(frozen=True)
class _Unary:
    name: str
    #: NumPy's function and its derivative, both on complex128.
    fn: Callable[[np.ndarray], np.ndarray]
    slope: Callable[[np.ndarray], np.ndarray]


_OPS = [
    _Unary("square", np.square, lambda z: 2 * z),
    _Unary("sqrt", np.sqrt, lambda z: 0.5 / np.sqrt(z)),
    _Unary("rsqrt", lambda z: 1 / np.sqrt(z), lambda z: -0.5 / (z * np.sqrt(z))),
    _Unary("exp", np.exp, np.exp),
    _Unary("sin", np.sin, np.cos),
    _Unary("cos", np.cos, lambda z: -np.sin(z)),
    _Unary("tan", np.tan, lambda z: 1 / np.cos(z) ** 2),
    _Unary("sinh", np.sinh, np.cosh),
    _Unary("cosh", np.cosh, np.sinh),
    _Unary("tanh", np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    _Unary("asin", np.arcsin, lambda z: 1 / np.sqrt(1 - z * z)),
    _Unary("acos", np.arccos, lambda z: -1 / np.sqrt(1 - z * z)),
    _Unary("atan", np.arctan, lambda z: 1 / (1 + z * z)),
    _Unary("log2", np.log2, lambda z: 1 / (z * np.log(2))),
]
_IDS = [op.name for op in _OPS]


def _rounded(arr: np.ndarray, name: str) -> np.ndarray:
    """``arr`` as the dtype stores it, read back as complex128."""
    return arr.astype(name).astype(np.complex128)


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
    for g, w in ((got.real, want.real), (got.imag, want.imag)):
        # A lane that is zero in the closed form (the imaginary part of ``|f|^2``, say) is roundoff.
        with noise_when_below(w, _TOL[name]["atol"], "a lane that is analytically zero"):
            np.testing.assert_allclose(g, w, **_TOL[name])


def _apply(lib: ModuleType, op: _Unary, x: Any) -> Any:
    return getattr(lib, op.name)(x)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("op", _OPS, ids=_IDS)
def test_forward_matches_the_closed_form(op: _Unary, device: str, dtype: lucid.dtype) -> None:
    name = str(dtype).removeprefix("lucid.")
    z = _rounded(_Z, name)
    got = _numpy(_apply(lucid, op, _tensor(lucid, z, name, device)))
    assert got.dtype == np.dtype(name)
    _assert_same(got, op.fn(z), name)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("op", _OPS, ids=_IDS)
def test_gradient_is_the_conjugate_derivative(op: _Unary, device: str, dtype: lucid.dtype) -> None:
    """For ``L = |f(z)|^2``, ``z.grad = 2 f(z) conj(f'(z))``: the convention of ``ComplexGrad.h``."""
    name = str(dtype).removeprefix("lucid.")
    z = _rounded(_Z, name)
    leaf = _tensor(lucid, z, name, device).requires_grad_(True)
    out = _apply(lucid, op, leaf)
    lucid.real(out * lucid.conj(out)).sum().backward()
    _assert_same(_numpy(leaf.grad), 2 * op.fn(z) * np.conj(op.slope(z)), name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _CPU_PLACEMENTS)
@pytest.mark.parametrize("op", _OPS, ids=_IDS)
def test_cpu_matches_the_reference_at_every_special_value(
    ref: ModuleType, op: _Unary, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    got = _numpy(_apply(lucid, op, _tensor(lucid, _POOL, name, device)))
    want = _numpy(_apply(ref, op, _tensor(ref, _POOL, name, device)))
    _assert_same(got, want, name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("op", _OPS, ids=_IDS)
def test_gradient_matches_the_reference(
    ref: ModuleType, op: _Unary, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")

    def grad(lib: ModuleType) -> np.ndarray:
        leaf = _tensor(lib, _Z, name, device).requires_grad_(True)
        out = _apply(lib, op, leaf)
        loss = lib.real(out).sum() + lib.imag(out).sum()
        return _numpy(lib.autograd.grad(loss, [leaf])[0])

    _assert_same(grad(lucid), grad(ref), name)


@pytest.mark.parametrize(("device", "dtype"), _CPU_PLACEMENTS)
def test_square_is_the_product_of_the_value_with_itself(device: str, dtype: lucid.dtype) -> None:
    """``square(x)`` and ``x * x`` run the same kernel, so they agree bit for bit at every value."""
    name = str(dtype).removeprefix("lucid.")
    x = _tensor(lucid, _POOL, name, device)
    got, want = _numpy(lucid.square(x)), _numpy(x * x)
    np.testing.assert_array_equal(got.real, want.real)
    np.testing.assert_array_equal(got.imag, want.imag)


def _samples(name: str) -> np.ndarray:
    """``_LARGE`` values with ``|im| >= 0.2``: off the real axis, where asin / acos / tan are not
    smooth."""
    rng = np.random.default_rng(1136)
    re = rng.standard_normal(_LARGE) * 0.8
    im = rng.choice([-1.0, 1.0], _LARGE) * (0.2 + np.abs(rng.standard_normal(_LARGE)) * 0.5)
    return _rounded(re + 1j * im, name)


@pytest.mark.parametrize(("device", "dtype"), _CPU_PLACEMENTS)
@pytest.mark.parametrize("layout", ["empty", "zero-d", "transposed", "large"])
@pytest.mark.parametrize("op", _OPS, ids=_IDS)
def test_layouts(op: _Unary, layout: str, device: str, dtype: lucid.dtype) -> None:
    name = str(dtype).removeprefix("lucid.")
    if layout == "empty":
        out = _apply(lucid, op, _tensor(lucid, np.zeros(0, np.complex128), name, device))
        assert out.shape == (0,)
        assert out.dtype == dtype
        return
    if layout == "zero-d":
        arr = _rounded(np.array(0.7 - 1.1j), name)
        x = _tensor(lucid, arr, name, device)
        assert x.shape == ()
        out = _apply(lucid, op, x)
        assert out.shape == ()
        _assert_same(_numpy(out), op.fn(arr), name)
        return
    arr = _samples(name)
    if layout == "transposed":
        arr = arr[:12].reshape(3, 4)
        x = _tensor(lucid, arr, name, device).transpose(0, 1)
        assert not x.is_contiguous()
        _assert_same(_numpy(_apply(lucid, op, x)), op.fn(arr.T), name)
        return
    _assert_same(_numpy(_apply(lucid, op, _tensor(lucid, arr, name, device))), op.fn(arr), name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _CPU_PLACEMENTS)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="LCD-1149: CPU complex acosh is the naive log(x + sqrt(x*x - 1)) "
    "(_inverse_hyperbolic._acosh), which lands on the other sheet for Re z < 0; it raised "
    "'sqrt: dtype not supported' until LCD-1136 gave the CPU a complex sqrt",
)
def test_cpu_complex_acosh_in_the_left_half_plane(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    name = str(dtype).removeprefix("lucid.")
    z = np.array([-2 + 1j, -0.5 + 0.5j, -1 - 2j])
    got = _numpy(lucid.acosh(_tensor(lucid, z, name, device)))
    want = _numpy(ref.acosh(_tensor(ref, z, name, device)))
    _assert_same(got, want, name)
