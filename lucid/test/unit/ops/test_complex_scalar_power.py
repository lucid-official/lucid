"""A complex tensor raised to a Python number takes the reference's operations (LCD-1090).

The reference's tensor-scalar power does not reach the general ``pow`` for eight exponents; it
fills 1 (``0``), copies (``1``), or runs the operation the exponent is::

    0 -> ones     1 -> copy      2 -> x * x        3 -> x * x * x
    -1 -> 1 / x   -2 -> 1 / (x * x)   0.5 -> sqrt(x)   -0.5 -> rsqrt(x)

For a real dtype ``pow_scalar`` has had the same table in C++ for some time.  A complex one had
none: its power went through ``std::pow`` on the CPU and the MLX power on Metal, which answer NaN
for ``0 ** 0`` and for every non-finite element where the operations above do not, and whose
derivative of ``x ** 1`` at a zero base is NaN where the reference's is 1.  The table now lives in
``lucid._dispatch._COMPLEX_POWERS``, read by every spelling of the power: ``lucid.pow``,
``Tensor.pow``, ``**``, ``pow_``, ``**=`` and ``float_power``.

A reflected power has the same rule for a base of 1 (``1 ** z`` is ones whatever ``z``), and a real
tensor raised to a complex number is computed in a complex dtype, so it takes the table too.

Three things are checked apart, so that a failure names its owner:

* the **dispatch**: ``x ** e`` is bit for bit the named operation of ``x``, on every device, with
  no reference in the loop (``test_exponent_is_the_named_operation``);
* the **values** at every ``{inf, -inf, nan, 0, -0, 1, -2}^2`` element against the reference;
* the **derivative**, at a zero base for the exponents 0 and 1 and at finite points for all eight.

Metal's ``sqrt``, ``rsqrt``, ``reciprocal`` are MLX's, and differ from the reference at non-finite
elements and at a zero base (LCD-1137); the exponents that are those operations (-2, -1, -0.5,
0.5) carry a strict expected failure on Metal until that owner is fixed.  ``x ** 2`` and ``x ** 3`` are products, and agree.
"""

from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import device_dtype_params, devices_supporting

_INF, _NAN = float("inf"), float("nan")
_LANE = [_INF, -_INF, _NAN, 0.0, -0.0, 1.0, -2.0]
#: The 49 elements ``re + im j`` over the lane pool, in both widths below.
_GRID = np.array([complex(re, im) for re in _LANE for im in _LANE], dtype=np.complex128)
#: Finite points away from a pole and a branch cut, for the derivative.
_FINITE = np.array([1 + 2j, -0.5 + 0.3j, 0.7 - 1.1j, 2.0 - 0.5j, -1.5 - 0.2j])
_WEIGHT = np.array([1 + 0.5j, 0.3 - 1j, 2 + 1j, -1 + 2j, 0.5 + 0.5j])
#: A zero base in each sign, a NaN, an infinity beside a NaN, and a finite one.
_SPECIAL_BASES = np.array([0j, -0.0 + 0j, _NAN + 0j, complex(_INF, _NAN), 2 - 1j])

#: The reference's eight exponents.
_EXPONENTS = [0, 1, 2, 3, -2, 0.5, -0.5, -1]
#: The exponents that are an MLX complex ``sqrt`` / ``rsqrt`` / ``reciprocal`` on Metal.
_MLX_EXPONENTS = {-2, 0.5, -0.5, -1}

_PLACEMENTS = device_dtype_params([lucid.complex64, lucid.complex128])
_TOL = {"complex64": {"rtol": 2e-4, "atol": 2e-5}, "complex128": {"rtol": 1e-11, "atol": 1e-12}}

_METAL_MLX = (
    "LCD-1137: Metal complex reciprocal/rsqrt at a zero base, and sqrt / reciprocal / rsqrt at "
    "non-finite operands, are MLX's: NaN where the reference answers an infinity; the exponent "
    "is that operation, so the power inherits it"
)


def _ipow(x: Any, e: complex) -> Any:
    x **= e
    return x


#: Every spelling of ``x ** e`` for a Python number ``e``; the in-place ones work on a copy.
_SPELLINGS: dict[str, Callable[[ModuleType, Any, complex], Any]] = {
    "pow": lambda lib, x, e: lib.pow(x, e),
    "method": lambda lib, x, e: x.pow(e),
    "operator": lambda lib, x, e: x**e,
    "pow_": lambda lib, x, e: x.clone().pow_(e),
    "ipow": lambda lib, x, e: _ipow(x.clone(), e),
}

_IN_PLACE = {"pow_", "ipow"}

#: What each exponent is, as the operations of ``lucid`` itself.
_NAMED: dict[float, Callable[[Any], Any]] = {
    2: lambda x: x * x,
    3: lambda x: x * x * x,
    -2: lambda x: lucid.reciprocal(x * x),
    0.5: lucid.sqrt,
    -0.5: lucid.rsqrt,
    -1: lucid.reciprocal,
}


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


def _name(dtype: lucid.dtype) -> str:
    return str(dtype).removeprefix("lucid.")


def _value_params() -> list[Any]:
    out = []
    for spelling in _SPELLINGS:
        for e in _EXPONENTS:
            for placement in _PLACEMENTS:
                device, _ = placement.values
                marks = (
                    [pytest.mark.xfail(strict=True, raises=AssertionError, reason=_METAL_MLX)]
                    if device == "metal" and e in _MLX_EXPONENTS
                    else []
                )
                out.append(
                    pytest.param(
                        spelling,
                        e,
                        *placement.values,
                        marks=marks,
                        id=f"{spelling}-{e}-{placement.id}",
                    )
                )
    return out


@pytest.mark.parity
@pytest.mark.parametrize(("spelling", "e", "device", "dtype"), _value_params())
def test_power_matches_the_reference_at_every_special_value(
    ref: ModuleType, spelling: str, e: float, device: str, dtype: lucid.dtype
) -> None:
    """``0 ** 0`` was NaN, ``inf ** 2`` and ``nan ** 0`` were not what ``x * x`` and ones are."""
    name = _name(dtype)
    got = _SPELLINGS[spelling](lucid, _tensor(lucid, _GRID, name, device), e)
    want = _SPELLINGS[spelling](ref, _tensor(ref, _GRID, name, device), e)
    assert got.dtype == dtype
    _assert_same(_numpy(got), _numpy(want), name)


@pytest.mark.parity
@pytest.mark.parametrize("e", _EXPONENTS)
def test_float_power_matches_the_reference_at_every_special_value(
    ref: ModuleType, e: float
) -> None:
    """``float_power`` of a complex tensor is a complex128 power; it kept the scalar as a 0-d tensor
    and so missed the table.  Metal holds no complex128, which ``float_power`` always casts to."""
    got = lucid.float_power(_tensor(lucid, _GRID, "complex64", "cpu"), e)
    want = ref.float_power(_tensor(ref, _GRID, "complex64", "cpu"), e)
    assert got.dtype == lucid.complex128
    _assert_same(_numpy(got), _numpy(want), "complex128")


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
@pytest.mark.parametrize("e", _EXPONENTS)
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_exponent_is_the_named_operation(
    spelling: str, e: float, device: str, dtype: lucid.dtype
) -> None:
    """The dispatch, with the arithmetic out of it: ``x ** e`` is the same bits as the operation
    the exponent names.  Whatever a device's ``sqrt`` does at an infinity, the power does too."""
    name = _name(dtype)
    x = _tensor(lucid, _GRID, name, device)
    got = _numpy(_SPELLINGS[spelling](lucid, x, e))
    if e == 0:
        want = np.ones_like(got)
    elif e == 1:
        want = _numpy(x)
    else:
        want = _numpy(_NAMED[e](x))
    assert got.tobytes() == want.tobytes()


#: Numbers the reference reads as one exponent, spelled several ways (``Scalar::equal``).
_ALIASES = {
    0: [0, 0.0, -0.0, False, 0j],
    1: [1, 1.0, True, 1 + 0j],
    2: [2, 2.0, 2 + 0j],
    3: [3.0, 3 + 0j],
    -1: [-1, -1.0, -1 + 0j],
    -2: [-2, -2.0, -2 + 0j],
    0.5: [0.5, 0.5 + 0j],
    -0.5: [-0.5, -0.5 + 0j],
}


@pytest.mark.parametrize(("canonical", "alias"), [(c, a) for c, a in _ALIASES.items() for a in a])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_equal_numbers_find_the_same_operation(
    canonical: float, alias: complex, device: str, dtype: lucid.dtype
) -> None:
    """``2``, ``2.0`` and ``2 + 0j`` are one exponent, and so are ``True`` and ``1``."""
    x = _tensor(lucid, _GRID, _name(dtype), device)
    got = _numpy(lucid.pow(x, alias))
    assert got.tobytes() == _numpy(lucid.pow(x, canonical)).tobytes()


@pytest.mark.parametrize("e", [2.5, 4, -3, 2.0000001, 0.5001, 1 + 1j, 1e-3, _NAN, _INF, -_INF])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_any_other_exponent_keeps_the_general_power(
    e: complex, device: str, dtype: lucid.dtype
) -> None:
    """The table is the eight exponents and no neighbour of them: the rest is the tensor power."""
    x = _tensor(lucid, _GRID, _name(dtype), device)
    general = lucid.pow(x, lucid.tensor(e, dtype=dtype, device=device))
    assert _numpy(lucid.pow(x, e)).tobytes() == _numpy(general).tobytes()


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
@pytest.mark.parametrize(("e", "derivative"), [(0, 0j), (1, 1 + 0j)])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_zero_exponent_has_derivative_zero_and_one_has_derivative_one(
    spelling: str, e: float, derivative: complex, device: str, dtype: lucid.dtype
) -> None:
    """``x ** 0`` is 1 at a NaN and an infinity with derivative 0 at every base, and ``x ** 1`` has
    derivative 1 at every base, a zero one included, where the general power's was NaN (the
    ``0 ** 0`` inside ``1 * x ** 0``).  The result is in the graph either way, as the reference's."""
    x = _tensor(lucid, _SPECIAL_BASES, _name(dtype), device).requires_grad_(True)
    y = _SPELLINGS[spelling](lucid, x * 1 if spelling in _IN_PLACE else x, e)
    assert y.requires_grad
    (g,) = lucid.autograd.grad(lucid.real(y).sum(), [x])
    np.testing.assert_array_equal(_numpy(g), np.full(len(_SPECIAL_BASES), derivative))


@pytest.mark.parity
@pytest.mark.parametrize("spelling", ["pow", "operator", "pow_"])
@pytest.mark.parametrize("e", _EXPONENTS)
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_gradient_matches_the_reference_at_finite_points(
    ref: ModuleType, spelling: str, e: float, device: str, dtype: lucid.dtype
) -> None:
    """The conjugate convention (``autograd/ComplexGrad.h``), through the operations the table
    names; an in-place power is read off a non-leaf, as the reference's must be."""
    name = _name(dtype)

    def grad(lib: ModuleType) -> np.ndarray:
        x = _tensor(lib, _FINITE, name, device).requires_grad_(True)
        w = _tensor(lib, _WEIGHT, name, device)
        base = x * 1 if spelling == "pow_" else x
        y = _SPELLINGS[spelling](lib, base, e)
        loss = lib.real(y * w).sum() + 0.7 * lib.imag(y * w).sum()
        return _numpy(lib.autograd.grad(loss, [x])[0])

    _assert_same(grad(lucid), grad(ref), name)


@pytest.mark.parity
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_gradient_at_a_zero_base_matches_the_reference(
    ref: ModuleType, e: float, device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)

    def grad(lib: ModuleType) -> np.ndarray:
        x = _tensor(lib, np.array([0j, 1 + 1j]), name, device).requires_grad_(True)
        loss = lib.real(x**e).sum() + lib.imag(x**e).sum()
        return _numpy(lib.autograd.grad(loss, [x])[0])

    _assert_same(grad(lucid), grad(ref), name)


# ── the in-place spellings ─────────────────────────────────────────────────


@pytest.mark.parametrize("e", [0, 1, 2, -1])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_in_place_power_refuses_a_leaf_that_requires_grad_and_writes_it_without_the_graph(
    e: float, device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    leaf = _tensor(lucid, _FINITE, name, device).requires_grad_(True)
    expected = _numpy(leaf.detach() ** e)
    with pytest.raises(RuntimeError, match="leaf"):
        leaf.pow_(e)
    with pytest.raises(RuntimeError, match="leaf"):
        leaf **= e
    np.testing.assert_array_equal(_numpy(leaf), _FINITE.astype(name))
    with lucid.no_grad():
        leaf.pow_(e)
    assert leaf.is_leaf and leaf.requires_grad
    assert _numpy(leaf).tobytes() == expected.tobytes()


def _apply_in_place(spelling: str, t: Any, e: float) -> None:
    if spelling == "pow_":
        t.pow_(e)
    else:
        t **= e


@pytest.mark.parametrize("layout", ["whole", "transposed", "row"])
@pytest.mark.parametrize("e", [0, 1, 2, -1])
@pytest.mark.parametrize("spelling", sorted(_IN_PLACE))
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_in_place_power_writes_through_views_and_strides(
    spelling: str, e: float, layout: str, device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    values = _FINITE[:4].reshape(2, 2)
    base = _tensor(lucid, values, name, device)
    expected = _numpy(lucid.pow(_tensor(lucid, values, name, device), e))
    target = {"whole": base, "transposed": base.t(), "row": base[0]}[layout]
    _apply_in_place(spelling, target, e)
    if layout == "row":
        np.testing.assert_array_equal(_numpy(base)[0], expected[0])
        np.testing.assert_array_equal(_numpy(base)[1], values[1].astype(name))
    else:
        np.testing.assert_array_equal(_numpy(base), expected)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_power_of_one_is_a_copy_not_the_input(device: str, dtype: lucid.dtype) -> None:
    x = _tensor(lucid, _FINITE, _name(dtype), device)
    y = x**1
    y.add_(1)
    np.testing.assert_array_equal(_numpy(x), _FINITE.astype(_name(dtype)))


@pytest.mark.parametrize("e", _EXPONENTS)
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_power_of_an_empty_and_a_zero_d_tensor(e: float, device: str, dtype: lucid.dtype) -> None:
    """The fill and the operations keep the shape: empty, 0-d, and a row of a matrix."""
    name = _name(dtype)
    empty = lucid.zeros(0, 3, dtype=dtype, device=device)
    assert (empty**e).shape == (0, 3)
    scalar = _tensor(lucid, np.array(1 + 1j), name, device)
    assert (scalar**e).shape == ()
    # a 0-d result is the element of the 1-element tensor's
    one = _tensor(lucid, np.array([1 + 1j]), name, device)
    assert _numpy(scalar**e).tobytes() == _numpy(one**e).tobytes()


# ── a base of 1, and a real tensor with a complex number ───────────────────


@pytest.mark.parity
@pytest.mark.parametrize("base", [1, 1.0, 1 + 0j])
@pytest.mark.parametrize("spelling", ["reflected", "pow"])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_one_to_a_complex_tensor_is_ones(
    ref: ModuleType, base: complex, spelling: str, device: str, dtype: lucid.dtype
) -> None:
    """``1 ** nan`` is 1 for a real dtype from the C library already; ``std::pow`` of a complex 1 is
    NaN at a NaN or an infinite lane, where the reference fills 1."""
    name = _name(dtype)

    def power(lib: ModuleType) -> np.ndarray:
        x = _tensor(lib, _GRID, name, device)
        return _numpy(base**x if spelling == "reflected" else lib.pow(base, x))

    got = power(lucid)
    assert got.tobytes() == np.ones_like(got).tobytes()
    _assert_same(got, power(ref), name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_a_bool_base_is_not_a_one(ref: ModuleType, device: str, dtype: lucid.dtype) -> None:
    """The reference's ``Scalar::equal`` does not take ``True`` for 1 as a base (it does as an
    exponent), so ``True ** z`` is the general power in both libraries."""
    name = _name(dtype)
    got = _numpy(True ** _tensor(lucid, _GRID, name, device))
    _assert_same(got, _numpy(True ** _tensor(ref, _GRID, name, device)), name)
    general = _numpy(
        lucid.pow(
            lucid.tensor(1 + 0j, dtype=dtype, device=device), _tensor(lucid, _GRID, name, device)
        )
    )
    assert got.tobytes() == general.tobytes()


@pytest.mark.parity
@pytest.mark.parametrize("alias", [False, -0.0, 0j, True, 1 + 0j, 2 + 0j])
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_aliases_of_an_exponent_match_the_reference(
    ref: ModuleType, alias: complex, device: str, dtype: lucid.dtype
) -> None:
    """``x ** True`` is a copy and ``x ** False`` is ones in the reference as well."""
    name = _name(dtype)
    got = _numpy(lucid.pow(_tensor(lucid, _GRID, name, device), alias))
    _assert_same(got, _numpy(ref.pow(_tensor(ref, _GRID, name, device), alias)), name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_one_to_a_complex_tensor_has_a_zero_gradient(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)

    def grad(lib: ModuleType) -> np.ndarray:
        x = _tensor(lib, _FINITE, name, device).requires_grad_(True)
        y = 1**x
        return _numpy(lib.autograd.grad(lib.real(y).sum() + lib.imag(y).sum(), [x])[0])

    got = grad(lucid)
    np.testing.assert_array_equal(got, np.zeros(len(_FINITE), dtype=got.dtype))
    _assert_same(got, grad(ref), name)


def _real_base_params() -> list[Any]:
    out = []
    for e in [0j, 1 + 0j, 2 + 0j, 3 + 0j, -2 + 0j, -1 + 0j, 0.5 + 0j, -0.5 + 0j]:
        for device in devices_supporting(lucid.float32):
            marks = (
                [pytest.mark.xfail(strict=True, raises=AssertionError, reason=_METAL_MLX)]
                if device == "metal" and e.real in _MLX_EXPONENTS
                else []
            )
            out.append(pytest.param(e, device, marks=marks, id=f"{e}-{device}"))
    return out


@pytest.mark.parity
@pytest.mark.parametrize(("e", "device"), _real_base_params())
def test_real_tensor_to_a_complex_number_is_computed_in_a_complex_dtype(
    ref: ModuleType, e: complex, device: str
) -> None:
    """``x ** (2 + 0j)`` of a float32 tensor is a complex64 ``x * x``, and ``x ** 0j`` is ones."""
    values = np.array([_NAN, _INF, -_INF, 0.0, -0.0, 1.5, -2.0], dtype=np.float32)
    got = lucid.pow(lucid.tensor(values, device=device), e)
    want = ref.pow(ref.tensor(values), e)
    assert got.dtype == lucid.complex64
    _assert_same(_numpy(got), _numpy(want), "complex64")


@pytest.mark.parity
@pytest.mark.parametrize("e", [0, 1, 2, 3, -1, -2, 0.5, -0.5, 2.5])
def test_float_power_of_a_real_tensor_matches_the_reference(ref: ModuleType, e: float) -> None:
    """The scalar stays a number through the cast, so ``x ** 2`` is ``x * x`` in float64 as the
    reference's is, not a vForce power one ulp from it."""
    rng = np.random.default_rng(0)
    values = np.abs(rng.standard_normal(256).astype(np.float32)) + 0.1
    got = lucid.float_power(lucid.tensor(values), e)
    want = ref.float_power(ref.tensor(values), e)
    assert got.dtype == lucid.float64
    np.testing.assert_allclose(_numpy(got), _numpy(want), rtol=1e-13)
