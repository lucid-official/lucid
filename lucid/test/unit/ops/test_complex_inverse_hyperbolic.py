"""Principal complex ``asinh`` / ``acosh`` / ``atanh`` on both streams and both widths (LCD-1149).

Metal's complex64 had the principal value (``_complex_inverse_hyperbolic``); the CPU, and so
complex128, took the textbook ``log(z + sqrt(z * z + 1))`` and its two siblings.  That form lands
on the other sheet for ``Re z < 0`` (``acosh(-2+1j)`` was ``-1.469-2.634j``), cancels to ``-inf``
for a large negative real part (``acosh(-1e4)``), takes the wrong sign of a zero real part
(``asinh(-0+2j)``), and is NaN at the poles of ``atanh``.  One composite now serves
{CPU, Metal} x {complex64, complex128}, with the radii where a formula changes form set per width.

Two oracles:

* ``cmath``, the principal value of C99 Annex G (in double, to a few ulp), for values;
* the reference, wherever it is itself right: every special value, every cut, and large
  magnitudes off its cancelling half-plane.  It computes the textbook formula, so it is wrong
  where that cancels (``asinh`` / ``acosh`` for ``Re z <= -1e4``, ``asinh`` / ``atanh`` below
  1e-8 in float32), and at ``acosh(+-0 + i nan)`` it answers ``nan + i nan`` where the standard
  says ``nan +- i pi / 2``.  ``cmath`` decides all of those.
"""

import cmath
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import device_dtype_params, metal_available

_PLACEMENTS = device_dtype_params([lucid.complex64, lucid.complex128])
_NAMES = ["asinh", "acosh", "atanh"]
_CMATH: dict[str, Callable[[complex], complex]] = {
    "asinh": cmath.asinh,
    "acosh": cmath.acosh,
    "atanh": cmath.atanh,
}


@dataclass(frozen=True)
class _Width:
    """What one complex width is compared with."""

    #: ``struct`` format of one component, to read the bit pattern.
    fmt: str
    #: Magnitudes of the value lattice: a tiny one, the branch points' neighbours, and past
    #: where ``z * z`` overflows.
    lattice: tuple[float, ...]
    #: Reference tolerance of a value (relative, absolute).
    value_tol: tuple[float, float]
    #: Relative tolerance of a derivative.
    slope_tol: float
    #: The radius where a formula changes form (``_complex_inverse_hyperbolic._Reach.far``).
    far: float


_WIDTH = {
    "complex64": _Width(
        ">f",
        (0.0, 1e-20, 1e-8, 0.3, 0.5, 1.0 - 2**-24, 1.0, 1.0 + 2**-23, 2.0, 3.0, 1e5, 1e20),
        (2e-4, 2e-5),
        8e-7,
        2.0**20,
    ),
    "complex128": _Width(
        ">d",
        (0.0, 1e-200, 1e-20, 1e-8, 0.3, 0.5, 1.0 - 2**-53, 1.0, 1.0 + 2**-52, 2.0, 3.0, 1e5)
        + (1e18, 1e150, 1e300),
        (1e-11, 1e-12),
        1e-13,
        2.0**32,
    ),
}

#: Distance from ``cmath`` in units of the last place of the component.  The lattice is within 3.
_ULPS = 5

_INF, _NAN = math.inf, math.nan
_LANE = [_INF, -_INF, _NAN, 0.0, -0.0, 1.0, -2.0]
#: ``acosh(+-0 + i nan)``: the standard's ``nan +- i pi / 2``, where the reference answers NaN.
_STANDARD_OVER_REFERENCE = {("acosh", 0.0), ("acosh", -0.0)}


def _name(dtype: lucid.dtype) -> str:
    return str(dtype).removeprefix("lucid.")


def _tensor(points: list[complex] | np.ndarray, dtype: lucid.dtype, device: str) -> lucid.Tensor:
    return lucid.tensor(points, dtype=dtype, device=device)


def _round(x: float, fmt: str) -> float:
    return float(struct.unpack(fmt, struct.pack(fmt, x))[0])


def _bits(x: float, fmt: str) -> int:
    return int.from_bytes(struct.pack(fmt, x), "big")


def _component(got: float, expected: float, fmt: str) -> None:
    """``got`` is ``expected`` to a few ulp, with the same sign, zero, infinity or NaN."""
    want = _round(expected, fmt)
    if math.isnan(want):
        assert math.isnan(got), (got, want)
        return
    if want == 0.0 or math.isinf(want):
        assert got == want and math.copysign(1.0, got) == math.copysign(1.0, want), (got, want)
        return
    assert math.copysign(1.0, got) == math.copysign(1.0, want), (got, want)
    distance = abs(_bits(got, fmt) - _bits(want, fmt))
    assert distance <= _ULPS, (got, want, distance)


def _expected(name: str, z: complex) -> complex:
    """The principal value at ``z``; a pole of ``atanh``, where ``cmath`` refuses, is its infinity."""
    try:
        value = _CMATH[name](z)
    except ValueError:
        return complex(math.copysign(_INF, z.real), math.copysign(0.0, z.imag))
    if name == "asinh" and math.isnan(z.real) and math.isinf(z.imag):
        # C99 Annex G.6.2.2 leaves the sign of this infinity open; the reference's is ``Im z``'s
        return complex(math.copysign(value.real, z.imag), value.imag)
    return value


def _check(name: str, z: complex, value: complex, fmt: str) -> None:
    z = complex(_round(z.real, fmt), _round(z.imag, fmt))
    expected = _expected(name, z)
    try:
        _component(value.real, expected.real, fmt)
        _component(value.imag, expected.imag, fmt)
    except AssertionError as exc:
        raise AssertionError((name, z, value, expected)) from exc


def _against_cmath(
    name: str, points: list[complex], device: str, dtype: lucid.dtype, fmt: str
) -> None:
    out = getattr(lucid, name)(_tensor(points, dtype, device)).tolist()
    for z, value in zip(points, out, strict=True):
        _check(name, z, value, fmt)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_principal_values(name: str, device: str, dtype: lucid.dtype) -> None:
    """The lattice: both signs of every component, a representable neighbour on each side of
    either branch point, and the non-finite lanes."""
    width = _WIDTH[_name(dtype)]
    lattice = width.lattice
    points = [
        complex(sx * x, sy * y)
        for x in lattice
        for y in lattice
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    ]
    special = [0.0, -0.0, 2.0, -2.0, _INF, -_INF, _NAN]
    points.extend(
        complex(x, y)
        for x in special
        for y in special
        if not (math.isfinite(x) and math.isfinite(y))
    )
    _against_cmath(name, points, device, dtype, width.fmt)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_the_formula_changeover_is_continuous(name: str, device: str, dtype: lucid.dtype) -> None:
    """Around the radius where ``log(2 z)`` (``1 / z``) takes over.  The radius is a width's own:
    float32's, applied to complex128, was 6e5 ulp off here."""
    width = _WIDTH[_name(dtype)]
    # also hugging each axis: the ratio y / x at which ``atan`` and the quotient round alike
    tilt = [2.0**-k for k in (10, 14, 18, 22, 28, 30, 34)]
    angles = [0.3, 0.9, 1.4, *tilt, *(math.pi / 2 - t for t in tilt)]
    points = [
        complex(sx * radius * math.cos(angle), sy * radius * math.sin(angle))
        for radius in (
            *(width.far * k for k in (0.25, 1 / 1.01, 1.0, 1.01, 4.0)),
            2.0
            ** 20,  # the other width's radius: float32's, where complex128 must still use the exact form
            2.0**26,
        )
        for angle in angles
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    ]
    _against_cmath(name, points, device, dtype, width.fmt)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize(
    ("name", "z"),
    [
        ("acosh", -2 + 1j),  # the other sheet: -1.469-2.634j
        ("acosh", -0.5 - 0.5j),
        ("acosh", -1e4 + 0j),  # a cancellation: -inf
        ("acosh", -1e4 - 0j),
        ("asinh", -1e4 + 3j),
        ("asinh", complex(-0.0, 2.0)),  # the sign of a zero real part: the cut's left lip
        ("asinh", complex(0.0, 2.0)),
        ("asinh", complex(-0.0, -2.0)),
        ("atanh", complex(3.0, 0.0)),  # the cuts: the sign of a zero imaginary part
        ("atanh", complex(3.0, -0.0)),
        ("atanh", complex(-3.0, 0.0)),
        ("atanh", complex(-3.0, -0.0)),
    ],
)
def test_the_textbook_formula_failures(
    name: str, z: complex, device: str, dtype: lucid.dtype
) -> None:
    _against_cmath(name, [z], device, dtype, _WIDTH[_name(dtype)].fmt)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_atanh_poles_are_infinite_on_the_lip_of_the_zero(device: str, dtype: lucid.dtype) -> None:
    """``atanh(+-1 +- 0j)`` is ``+-inf +- 0j`` (the textbook formula gave NaN)."""
    points = [complex(x, y) for x in (-1.0, 1.0) for y in (-0.0, 0.0)]
    for z, value in zip(points, lucid.atanh(_tensor(points, dtype, device)).tolist(), strict=True):
        assert value.real == math.copysign(_INF, z.real), (z, value)
        assert value.imag == 0.0 and math.copysign(1.0, value.imag) == math.copysign(1.0, z.imag)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_empty_zero_d_and_non_contiguous(name: str, device: str, dtype: lucid.dtype) -> None:
    op = getattr(lucid, name)
    fmt = _WIDTH[_name(dtype)].fmt
    empty = op(_tensor(np.zeros(0, np.complex128), dtype, device))
    assert empty.shape == (0,)
    assert empty.dtype == dtype
    z = complex(-2.0, 0.5)
    zero_d = op(_tensor(np.array(z), dtype, device))
    assert zero_d.shape == ()
    _check(name, z, complex(zero_d.item()), fmt)
    grid = np.array([[-2 + 1j, 0.5 - 0.25j, 3 + 3j], [-0.5 - 2j, 1 + 0.5j, -3 + 0.1j]])
    view = _tensor(grid, dtype, device).transpose(0, 1)
    assert not view.is_contiguous()
    got = op(view).tolist()
    for row, values in zip(grid.T.tolist(), got, strict=True):
        for z, value in zip(row, values, strict=True):
            _check(name, z, value, fmt)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_conjugate_derivative(name: str, device: str, dtype: lucid.dtype) -> None:
    """The cotangent is the seed times the conjugate of ``f'``, with ``f'`` read on the lip of a cut."""
    tol = _WIDTH[_name(dtype)].slope_tol
    points = [complex(x, y) for x in (-1e5, -2.0, -0.5, 0.5, 2.0, 1e5) for y in (-0.25, 0.25)]
    points.extend(complex(x, y) for x in (-2.0, -0.5, 0.5, 2.0) for y in (-0.0, 0.0))
    points.extend(complex(x, y) for x in (-0.0, 0.0) for y in (-2.0, -0.5, 0.5, 2.0))
    points.extend([complex(1e-20, -1e-20), complex(-1e-8, 1e-8)])
    z = _tensor(points, dtype, device).requires_grad_(True)
    seed = complex(0.625, -0.875)
    cotangent = lucid.full_like(z, seed)
    (gradient,) = lucid.autograd.grad(getattr(lucid, name)(z), [z], grad_outputs=cotangent)
    assert gradient is not None
    for item, got in zip(points, gradient.tolist(), strict=True):
        if name == "asinh":
            # Construct the rotated components directly to retain the side of a cut at -0.
            p = cmath.sqrt(complex(1.0 - item.imag, item.real))
            m = cmath.sqrt(complex(1.0 + item.imag, -item.real))
            slope = 1.0 / (p * m)
        elif name == "acosh":
            slope = 1.0 / (cmath.sqrt(item - 1.0) * cmath.sqrt(item + 1.0))
        else:
            slope = 1.0 / ((1.0 - item) * (1.0 + item))
        expected = seed * slope.conjugate()
        assert abs(got - expected) <= tol * abs(expected), (item, got, expected)


@pytest.mark.skipif(not metal_available(), reason="compile traces the GPU stream only")
@pytest.mark.parametrize("name", _NAMES)
def test_compiled_principal_values(name: str) -> None:
    op = getattr(lucid, name)
    points = [complex(-0.0, -0.0), -0.5 + 0.3j, -1e5 + 0j, 1e-8 + 1e-8j, 1e20 + 1e-20j]
    x = lucid.tensor(points, dtype=lucid.complex64, device="metal")
    values = lucid.compile(lambda z: op(z))(x).tolist()
    for z, value in zip(x.tolist(), values, strict=True):
        expect = _CMATH[name](z)
        _component(value.real, expect.real, ">f")
        _component(value.imag, expect.imag, ">f")


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_second_derivative_where_a_square_root_operand_is_imaginary(
    name: str, device: str, dtype: lucid.dtype
) -> None:
    # At Re z=1, z-1 is imaginary. At Im z=1, so is 1+i*z.
    points = [1 + 2j, 2 + 1j, -1 + 2j, 2 - 1j]
    z = _tensor(points, dtype, device).requires_grad_(True)
    (first,) = lucid.autograd.grad(getattr(lucid, name)(z).real.sum(), z, create_graph=True)
    assert first is not None
    (second,) = lucid.autograd.grad(first.real.sum(), z)
    assert second is not None
    for x, value in zip(points, second.tolist(), strict=True):
        if name == "asinh":
            slope = 1 / (cmath.sqrt(1 + 1j * x) * cmath.sqrt(1 - 1j * x))
            expected = -x * slope**3
        elif name == "acosh":
            slope = 1 / (cmath.sqrt(x + 1) * cmath.sqrt(x - 1))
            expected = -x * slope**3
        else:
            expected = 2 * x / (1 - x * x) ** 2
        assert abs(value - expected.conjugate()) <= 1.5 * _WIDTH[_name(dtype)].slope_tol * abs(
            expected
        )


# ── The reference ──────────────────────────────────────────────────────────


def _lanes_equal(got: np.ndarray, want: np.ndarray, width: _Width) -> None:
    """Each lane to the width's tolerance, NaN with NaN and an infinity with its own sign, and the
    sign of a zero where both are zero."""
    rtol, atol = width.value_tol
    for g, w in ((got.real, want.real), (got.imag, want.imag)):
        np.testing.assert_allclose(g, w, rtol=rtol, atol=atol)
        both_zero = (g == 0) & (w == 0)
        np.testing.assert_array_equal(np.signbit(g)[both_zero], np.signbit(w)[both_zero])


def _both(
    ref: ModuleType, name: str, points: np.ndarray, device: str, dtype: lucid.dtype
) -> tuple[np.ndarray, np.ndarray]:
    """``(lucid's answer, the reference's)`` at ``points``."""
    got = getattr(lucid, name)(_tensor(points, dtype, device))
    want = getattr(ref, name)(ref.tensor(points, dtype=getattr(ref, _name(dtype))))
    return np.asarray(got.to("cpu").numpy()), np.asarray(want.resolve_conj().numpy())


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_every_special_value_matches_the_reference(
    ref: ModuleType, name: str, device: str, dtype: lucid.dtype
) -> None:
    """``{inf, -inf, nan, 0, -0, 1, -2}^2``, the 49 values, lane by lane.  The standard decides the
    two ``acosh(+-0 + i nan)``; their value is in ``test_principal_values``."""
    points = np.array([complex(x, y) for x in _LANE for y in _LANE])
    keep = np.array(
        [(name, p.real) not in _STANDARD_OVER_REFERENCE or not math.isnan(p.imag) for p in points]
    )
    got, want = _both(ref, name, points, device, dtype)
    _lanes_equal(got[keep], want[keep], _WIDTH[_name(dtype)])


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_every_cut_and_its_lips_match_the_reference(
    ref: ModuleType, name: str, device: str, dtype: lucid.dtype
) -> None:
    """A grid that crosses the real axis and the imaginary axis, with both zeros on each axis
    and both branch points: every lip of every cut."""
    res = [-3.0, -1.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5, 3.0]
    ims = [-2.0, -0.5, -0.0, 0.0, 0.5, 2.0]
    points = np.array([complex(x, y) for x in res for y in ims])
    got, want = _both(ref, name, points, device, dtype)
    _lanes_equal(got, want, _WIDTH[_name(dtype)])


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_large_magnitudes_match_the_reference(
    ref: ModuleType, name: str, device: str, dtype: lucid.dtype
) -> None:
    """1e4 and 1e18 on either axis and off them, where ``z * z`` is 1e8 and 1e36.  Only ``Re z >= +0``
    for ``asinh`` and ``acosh``: on the other half-plane (and at ``-0 + i 1e4``, where ``z * z`` has
    a ``-0`` imaginary part and the root lands on the cut's lower lip) the reference's
    ``z + sqrt(z * z +- 1)`` cancels (``cmath`` is the oracle there, ``test_principal_values``)."""
    res = [0.0, 1e4, 1e18]
    if name == "atanh":
        res += [-0.0, -1e4, -1e18]
    ims = [0.0, -0.0, 1e4, -1e4, 1e18, -1e18]
    points = np.array([complex(x, y) for x in res for y in ims])
    got, want = _both(ref, name, points, device, dtype)
    _lanes_equal(got, want, _WIDTH[_name(dtype)])


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("name", _NAMES)
def test_gradient_matches_the_reference_off_the_cuts(
    ref: ModuleType, name: str, device: str, dtype: lucid.dtype
) -> None:
    """Both lanes non-zero, so off every cut: on a lip the reference reads ``f'`` through
    ``z * z``, which loses the sign of a zero (``test_conjugate_derivative`` reads the lip)."""
    seed = 0.625 - 0.875j
    points = np.array(
        [
            complex(x, y)
            for x in (-3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 1e4)
            for y in (-2.0, -0.5, 0.5, 2.0)
        ]
    )

    leaf = _tensor(points, dtype, device).requires_grad_(True)
    out = getattr(lucid, name)(leaf)
    (got,) = lucid.autograd.grad(out, [leaf], grad_outputs=lucid.full_like(out, seed))
    ref_leaf = ref.tensor(points, dtype=getattr(ref, _name(dtype))).requires_grad_(True)
    ref_out = getattr(ref, name)(ref_leaf)
    (want,) = ref.autograd.grad(ref_out, [ref_leaf], grad_outputs=ref.full_like(ref_out, seed))
    _lanes_equal(
        np.asarray(got.to("cpu").numpy()),
        np.asarray(want.resolve_conj().numpy()),
        _WIDTH[_name(dtype)],
    )
