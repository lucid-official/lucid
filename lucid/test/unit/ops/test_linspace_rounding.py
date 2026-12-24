"""Every point of ``linspace`` is rounded as the reference rounds it (LCD-1172).

Each point was counted up from ``start`` with two roundings and the last one
pinned, so ``linspace(0, 1, 11)[6]`` was ``0.6000000000000001``.  The rule now
has one owner, ``core/Linspace.h``: the lower half counts up from ``start`` and
the upper half down from ``end``, rounded as often as the dtype's arithmetic
rounds.
"""

import math
import random
from types import ModuleType

import pytest

import lucid

# Every dtype ``linspace`` makes; Metal has no double-width one.
_FLOATS = ["float16", "bfloat16", "float32", "float64", "complex64"]
_INTS = ["int8", "int16", "int32", "int64"]
_WIDE = frozenset({"float64", "complex128"})

_LENGTHS = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 100, 101, 1000, 4097]


def _skip_metal_wide(dtype: str, device: str) -> None:
    if dtype in _WIDE and device == "metal":
        pytest.skip("Metal has no float64")


def _points(start: float, end: float, steps: int, dtype: str, device: str) -> list[float]:
    values = lucid.linspace(start, end, steps, dtype=getattr(lucid, dtype), device=device).tolist()
    return [v.real for v in values]


def _same(got: list[float], want: list[float]) -> bool:
    return len(got) == len(want) and all(
        (math.isnan(a) and math.isnan(b))
        or (a == b and math.copysign(1.0, a) == math.copysign(1.0, b))
        for a, b in zip(got, want, strict=True)
    )


# ── exact answers, no reference needed ──────────────────────────────────────


def test_float64_points_count_from_the_nearer_end() -> None:
    t = lucid.linspace(0.0, 1.0, 11, dtype=lucid.float64)
    assert t.tolist() == [0.0, 0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def test_float32_points_are_rounded_once(device: str) -> None:
    want = [
        "0x1.99999a0000000p-4",
        "0x1.9999980000000p-3",
        "0x1.3333320000000p-2",
        "0x1.9999980000000p-2",
        "0x1.0000000000000p-1",
        "0x1.3333340000000p-1",
        "0x1.6666660000000p-1",
        "0x1.9999980000000p-1",
        "0x1.cccccc0000000p-1",
    ]
    assert _points(0.1, 0.9, 9, "float32", device) == [float.fromhex(v) for v in want]


@pytest.mark.parametrize(
    ("dtype", "want"),
    [
        (
            "float16",
            [0.0999755859375, 0.199951171875, 0.2998046875, 0.39990234375, 0.5,
             0.60009765625, 0.7001953125, 0.7998046875, 0.89990234375],
        ),
        (
            "bfloat16",
            [0.10009765625, 0.19921875, 0.298828125, 0.3984375, 0.5,
             0.6015625, 0.69921875, 0.796875, 0.8984375],
        ),
    ],
)  # fmt: skip
def test_half_points_round_after_every_operation(
    dtype: str, want: list[float], device: str
) -> None:
    assert _points(0.1, 0.9, 9, dtype, device) == want


@pytest.mark.parametrize(
    ("start", "end", "steps", "dtype", "want"),
    [
        (14.0, -59.0, 3, "int64", [14, -22, -59]),
        (0.85, 3.55, 3, "int8", [0, 1, 3]),
        (-10.0, 10.0, 4, "int32", [-10, -3, 3, 10]),
    ],
)
def test_integer_ends_are_truncated_before_the_step(
    start: float, end: float, steps: int, dtype: str, want: list[int], device: str
) -> None:
    assert _points(start, end, steps, dtype, device) == want


@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize("steps", [2, 5, 8])
def test_an_infinite_step_gives_what_the_arithmetic_gives(
    dtype: str, steps: int, device: str
) -> None:
    _skip_metal_wide(dtype, device)
    # ``end - step * 0`` is NaN for an infinite step: the last point is not pinned.
    assert math.isnan(_points(0.0, math.inf, steps, dtype, device)[-1])


@pytest.mark.parametrize("dtype", _FLOATS + _INTS)
def test_zero_and_one_step(dtype: str, device: str) -> None:
    _skip_metal_wide(dtype, device)
    assert _points(2.0, 5.0, 0, dtype, device) == []
    assert _points(2.0, 5.0, 1, dtype, device) == [2.0]


@pytest.mark.parametrize(
    ("end", "dtype"),
    [
        (128.0, "int8"),
        (3e9, "int32"),
        (math.inf, "int64"),
        (math.nan, "int64"),
        (1e6, "float16"),
        (1e39, "float32"),
    ],
)
def test_an_end_the_dtype_cannot_hold_is_refused(end: float, dtype: str) -> None:
    with pytest.raises(ValueError, match="cannot be held"):
        lucid.linspace(0.0, end, 3, dtype=getattr(lucid, dtype))


def test_logspace_exponents_are_the_linspace_points() -> None:
    got = lucid.logspace(0.1, 2.7, 9, dtype=lucid.float64).tolist()
    points = lucid.linspace(0.1, 2.7, 9, dtype=lucid.float64).tolist()
    assert got == [math.pow(10.0, x) for x in points]


# ── parity ──────────────────────────────────────────────────────────────────


def _sweep(dtype: str, steps: int) -> list[tuple[float, float]]:
    rng = random.Random(f"{dtype}-{steps}")
    if dtype in _INTS:
        bound = 127.0 if dtype == "int8" else 30000.0
        return [(rng.uniform(-bound, bound), rng.uniform(-bound, bound)) for _ in range(8)] + [
            (float(rng.randint(-100, 100)), float(rng.randint(-100, 100))) for _ in range(8)
        ]
    pairs = []
    for _ in range(12):
        scale = rng.choice([1e-3, 1.0, 10.0, 1000.0])
        pairs.append((rng.uniform(-10, 10) * scale, rng.uniform(-10, 10) * scale))
    return pairs + [(-3.0, -3.0), (5.0, -5.0), (0.0, 1.0)]


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _FLOATS + ["complex128"] + _INTS)
@pytest.mark.parametrize("steps", _LENGTHS)
def test_linspace_matches_the_reference_bit_for_bit(
    ref: ModuleType, device: str, dtype: str, steps: int
) -> None:
    _skip_metal_wide(dtype, device)
    for start, end in _sweep(dtype, steps):
        want = ref.linspace(start, end, steps, dtype=getattr(ref, dtype)).tolist()
        got = _points(start, end, steps, dtype, device)
        assert _same(got, [v.real for v in want]), (start, end, steps)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0.0, math.inf),
        (-math.inf, 0.0),
        (-math.inf, math.inf),
        (math.nan, 1.0),
        (0.0, math.nan),
        (-6e4, 6e4),
        (-3e38, 3e38),
    ],
)
def test_linspace_nonfinite_and_overflowing_spans_match_the_reference(
    ref: ModuleType, dtype: str, start: float, end: float
) -> None:
    if dtype == "float16" and math.isfinite(end) and abs(end) > 65504:
        pytest.skip("the ends do not fit float16")
    for steps in (1, 2, 5, 8):
        want = ref.linspace(start, end, steps, dtype=getattr(ref, dtype)).tolist()
        assert _same(_points(start, end, steps, dtype, "cpu"), want), steps


@pytest.mark.parity
@pytest.mark.parametrize("steps", _LENGTHS)
def test_float64_logspace_matches_the_reference_bit_for_bit(ref: ModuleType, steps: int) -> None:
    for start, end in _sweep("logspace", steps):
        lo, hi = start % 3.0, end % 3.0
        want = ref.logspace(lo, hi, steps, dtype=ref.float64).tolist()
        assert lucid.logspace(lo, hi, steps, dtype=lucid.float64).tolist() == want
