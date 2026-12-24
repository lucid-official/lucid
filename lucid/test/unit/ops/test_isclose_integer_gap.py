"""``isclose`` / ``allclose`` on integers take the gap without wrapping (LCD-1048).

The gap was ``a - b`` in the operands' own width, so a pair at opposite ends of an int32 or
int64 range was 1 apart: ``isclose(2**31 - 1, -2**31, rtol=0, atol=1)`` answered ``True``.

The gap is now exact and rounded to float32 once.  The reference rounds the *operands* first,
which agrees up to ``2**24`` and merges neighbours above it; that part is not reproduced.
"""

from types import ModuleType

import pytest

import lucid

_DTYPES = ["bool", "int8", "int16", "int32", "int64"]

#: ``(rtol, atol)``; the float32 range of the gap is covered up to the int64 width.
_TOLERANCES: list[tuple[float, float]] = [
    (0.0, 0.0),
    (0.0, 0.5),
    (0.0, 1.0),
    (0.0, 2.0),
    (1e-5, 1e-8),
    (0.01, 0.0),
    (1.0, 0.0),
    (1.0, 1.0),
    (2.0, 0.0),
    (0.0, 255.0),
    (0.0, 256.0),
    (0.0, 65536.0),
    (0.0, 2.0**32),
    (0.0, 2.0**64),
    (0.0, float("inf")),
]


def _bounds(dtype: str) -> tuple[int, int]:
    if dtype == "bool":
        return 0, 1
    bits = int(dtype.removeprefix("int"))
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def _pairs(dtype: str) -> tuple[list[int], list[int]]:
    """Every pair of the type limits, their neighbours and a few small values."""
    low, high = _bounds(dtype)
    near = {low, low + 1, -100, -2, -1, 0, 1, 2, 100, 101, high - 1, high}
    values = sorted(v for v in near if low <= v <= high)
    return [x for x in values for _ in values], [y for _ in values for y in values]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_opposite_ends_of_the_range_are_not_close(device: str, dtype: str) -> None:
    low, high = _bounds(dtype)
    a = lucid.tensor([high, low], dtype=getattr(lucid, dtype), device=device)
    b = lucid.tensor([low, high], dtype=getattr(lucid, dtype), device=device)
    near = 0.0 if dtype == "bool" else 1.0
    assert lucid.isclose(a, b, rtol=0.0, atol=near).tolist() == [False, False]
    assert not lucid.allclose(a, b, rtol=0.0, atol=near)
    assert lucid.isclose(a, b, rtol=0.0, atol=float(high - low)).tolist() == [True, True]
    assert lucid.allclose(a, a, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64"])
def test_the_tolerance_boundary_is_inclusive(device: str, dtype: str) -> None:
    low, high = _bounds(dtype)
    a = lucid.tensor([low + 3, high - 3, -1], dtype=getattr(lucid, dtype), device=device)
    b = lucid.tensor([low, high, 2], dtype=getattr(lucid, dtype), device=device)
    assert lucid.isclose(a, b, rtol=0.0, atol=3.0).tolist() == [True, True, True]
    assert lucid.isclose(a, b, rtol=0.0, atol=2.5).tolist() == [False, False, False]


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_rtol_scales_with_a_large_other(device: str, dtype: str) -> None:
    kind = getattr(lucid, dtype)
    a = lucid.tensor([2**30 + 2**20, 2**30 + 2**22], dtype=kind, device=device)
    b = lucid.tensor([2**30, 2**30], dtype=kind, device=device)
    assert lucid.isclose(a, b, rtol=2.0**-10, atol=0.0).tolist() == [True, False]


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_neighbours_above_float32_precision_keep_their_gap(device: str, dtype: str) -> None:
    kind = getattr(lucid, dtype)
    a = lucid.tensor([2**25 + 2], dtype=kind, device=device)
    b = lucid.tensor([2**25], dtype=kind, device=device)
    assert not lucid.allclose(a, b, rtol=0.0, atol=1.0)
    assert lucid.allclose(a, b, rtol=0.0, atol=2.0)


def test_int64_gaps_either_side_of_two_to_the_63(device: str) -> None:
    a = lucid.tensor([2**62, 2**62], dtype=lucid.int64, device=device)
    b = lucid.tensor([-(2**61), -(2**62) - 2**61], dtype=lucid.int64, device=device)
    assert lucid.isclose(a, b, rtol=0.0, atol=2.0**62 * 1.5).tolist() == [True, False]
    assert lucid.isclose(a, b, rtol=0.0, atol=2.0**63 * 1.25).tolist() == [True, True]


def test_broadcast_and_empty_operands(device: str) -> None:
    low, high = _bounds("int64")
    a = lucid.tensor([[high], [low]], dtype=lucid.int64, device=device)
    b = lucid.tensor([low, high], dtype=lucid.int64, device=device)
    assert lucid.isclose(a, b, rtol=0.0, atol=1.0).tolist() == [
        [False, True],
        [True, False],
    ]
    empty = lucid.zeros((0, 3), dtype=lucid.int64, device=device)
    assert lucid.isclose(empty, empty).shape == (0, 3)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _DTYPES)
def test_the_reference_answers_the_same(ref: ModuleType, device: str, dtype: str) -> None:
    # Up to 2**24, where float32 holds every integer, the two agree at any tolerance.
    xs, ys = _pairs(dtype)
    kept = [(x, y) for x, y in zip(xs, ys, strict=True) if max(abs(x), abs(y)) <= 2**24]
    a = lucid.tensor([x for x, _ in kept], dtype=getattr(lucid, dtype), device=device)
    b = lucid.tensor([y for _, y in kept], dtype=getattr(lucid, dtype), device=device)
    ra = ref.tensor([x for x, _ in kept], dtype=getattr(ref, dtype))
    rb = ref.tensor([y for _, y in kept], dtype=getattr(ref, dtype))
    for rtol, atol in _TOLERANCES:
        got = lucid.isclose(a, b, rtol=rtol, atol=atol).tolist()
        want = ref.isclose(ra, rb, rtol=rtol, atol=atol).tolist()
        assert got == want, (rtol, atol)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64"])
def test_the_reference_does_not_wrap_at_the_type_limits(
    ref: ModuleType, device: str, dtype: str
) -> None:
    low, high = _bounds(dtype)
    a = lucid.tensor([high, low], dtype=getattr(lucid, dtype), device=device)
    b = lucid.tensor([low, high], dtype=getattr(lucid, dtype), device=device)
    ra = ref.tensor([high, low], dtype=getattr(ref, dtype))
    rb = ref.tensor([low, high], dtype=getattr(ref, dtype))
    for rtol, atol in [(0.0, 1.0), (1.0, 1.0), (0.0, float(high - low))]:
        got = lucid.isclose(a, b, rtol=rtol, atol=atol).tolist()
        assert got == ref.isclose(ra, rb, rtol=rtol, atol=atol).tolist(), (rtol, atol)


@pytest.mark.parity
def test_the_reference_rounds_the_operands_first(ref: ModuleType) -> None:
    # The pinned difference: a gap of 2 passes the reference's tolerance of 1.
    a, b = [2**25 + 2], [2**25]
    assert ref.isclose(ref.tensor(a), ref.tensor(b), rtol=0.0, atol=1.0).tolist() == [True]
    got = lucid.isclose(lucid.tensor(a), lucid.tensor(b), rtol=0.0, atol=1.0)
    assert got.tolist() == [False]
