"""``arange`` gives the reference's elements, lengths and refusals (LCD-1175).

Every element was ``start + i * step`` in double precision, so a float
sequence could be a last bit off and an integer one with a fractional argument
had other values and another length.  The rule now has one owner,
``core/Arange.h``.  Integer ``logspace`` converted a power past its dtype with
undefined behaviour; it saturates as the reference does.

The reference cuts a sequence longer than 32768 elements between its threads,
which changes last bits, so the sweep compares against its single-threaded
answer.
"""

import math
import random
from collections.abc import Callable, Iterator
from types import ModuleType

import pytest

import lucid

_FLOATS = ["float16", "bfloat16", "float32", "float64"]
_INTS = ["int8", "int16", "int32", "int64"]


def _skip_metal_wide(dtype: str, device: str) -> None:
    if dtype == "float64" and device == "metal":
        pytest.skip("Metal has no float64")


def _arange(start: float, end: float, step: float, dtype: str, device: str) -> list[float]:
    return lucid.arange(start, end, step, dtype=getattr(lucid, dtype), device=device).tolist()


# ── exact answers, no reference needed ──────────────────────────────────────


@pytest.mark.parametrize(
    ("args", "dtype", "want"),
    [
        ((-3.5, 10.0, 2.5), "int64", [-3, -1, 1, 3, 5, 7, 9]),
        ((-3.5, 10.0, 2.5), "int32", [-3, -1, 1, 3, 5, 7]),
        ((10.0, -3.5, -2.5), "int64", [10, 8, 6, 4, 2, 0, -2]),
        ((0.0, 200.0, 50.0), "int8", [0, 50, 100, -106]),
        ((0.5, 0.6, 1.0), "int64", []),
        ((0.5, 0.6, 1.0), "int16", [0]),
    ],
)
def test_integer_sequences_truncate_their_arguments(
    args: tuple[float, float, float], dtype: str, want: list[int], device: str
) -> None:
    assert _arange(*args, dtype, device) == want


@pytest.mark.parametrize(
    ("args", "dtype", "index", "want"),
    [
        ((-3.5, 10.0, 0.7), "float32", 3, -1.4000000953674316),
        ((0.0, 1.0, 0.3), "float16", 1, 0.300048828125),
    ],
)
def test_elements_are_stepped_in_the_sequences_precision(
    args: tuple[float, float, float], dtype: str, index: int, want: float, device: str
) -> None:
    assert _arange(*args, dtype, device)[index] == want


@pytest.mark.parametrize(
    ("args", "dtype", "error", "message"),
    [
        ((0, 5, 0), "int64", RuntimeError, "step must be nonzero"),
        ((0, 5, math.nan), "float32", RuntimeError, "step must be nonzero"),
        ((0, 5, -1), "float32", RuntimeError, "inconsistent with step sign"),
        ((5, 0, 1), "int64", RuntimeError, "inconsistent with step sign"),
        ((0, math.inf, 1), "float32", RuntimeError, "unsupported range: 0 -> inf"),
        ((0, 5, 0.5), "int64", ValueError, "step must be nonzero"),
        ((0, 1e20, 1e19), "int64", RuntimeError, "type int64_t without overflow"),
        ((0, 5, math.inf), "int32", RuntimeError, "type int64_t without overflow"),
        ((0, 5, 1e39), "bfloat16", RuntimeError, "type float without overflow"),
    ],
)
def test_refusals(
    args: tuple[float, float, float], dtype: str, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        lucid.arange(*args, dtype=getattr(lucid, dtype))


@pytest.mark.parametrize(
    ("dtype", "want"),
    [
        ("int64", [1, 100000, 10000000000]),
        ("int32", [1, 100000, 2147483647]),
        ("int16", [1, -31072, -1]),
        ("int8", [1, -96, -1]),
    ],
)
def test_an_integer_logspace_past_its_dtype_saturates(dtype: str, want: list[int]) -> None:
    assert lucid.logspace(0, 10, 3, dtype=getattr(lucid, dtype)).tolist() == want


# ── parity ──────────────────────────────────────────────────────────────────


def _sequences(dtype: str) -> Iterator[tuple[float, float, float]]:
    rng = random.Random(dtype)
    if dtype in _INTS:
        for _ in range(200):
            start = rng.choice([rng.uniform(-100, 100), float(rng.randint(-100, 100))])
            step = rng.choice([rng.uniform(1, 7), float(rng.randint(1, 7)), rng.uniform(0.1, 3)])
            step *= rng.choice([1, -1])
            end = start + step * rng.randint(0, 200) + rng.uniform(-0.9, 0.9)
            yield start, end if (end - start) * step >= 0 else start, step
        return
    for _ in range(150):
        start = rng.uniform(-10, 10) * rng.choice([1, 100])
        step = rng.uniform(0.001, 2) * rng.choice([1, -1])
        end = start + step * rng.choice([rng.randint(0, 40), rng.randint(0, 3000)])
        yield start, end, step
    for count in (1, 7, 8, 15, 16, 31, 32, 33, 4097, 40000, 100001):
        yield -3.5, -3.5 + 0.0007 * count, 0.0007


def _outcome(call: Callable[[], list[float]]) -> object:
    """The elements, or the refusal's class and message."""
    try:
        return call()
    except (RuntimeError, ValueError) as error:
        kind = ValueError if isinstance(error, ValueError) else RuntimeError
        return kind.__name__, str(error)


@pytest.fixture
def one_thread(ref: ModuleType) -> Iterator[None]:
    threads = ref.get_num_threads()
    ref.set_num_threads(1)
    yield
    ref.set_num_threads(threads)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _FLOATS + _INTS)
def test_arange_matches_the_reference_bit_for_bit(
    ref: ModuleType, one_thread: None, device: str, dtype: str
) -> None:
    _skip_metal_wide(dtype, device)
    for start, end, step in _sequences(dtype):
        want = _outcome(lambda: ref.arange(start, end, step, dtype=getattr(ref, dtype)).tolist())
        got = _outcome(lambda: _arange(start, end, step, dtype, device))
        assert got == want, (start, end, step)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _FLOATS + _INTS)
def test_arange_refuses_where_the_reference_refuses(ref: ModuleType, dtype: str) -> None:
    cases = [
        (0, 5, 0),
        (0, 5, math.nan),
        (0, 5, -1),
        (5, 0, 0.5),
        (0, 0, 0.5),
        (0, math.inf, 1),
        (math.nan, 1, 1),
        (0, 5, math.inf),
        (0, 5, 1e39),
        (1e39, 1e39, 1.0),
        (0, 1e20, 1e19),
        (0, 5, 0.5),
    ]
    for args in cases:
        want = _outcome(lambda: ref.arange(*args, dtype=getattr(ref, dtype)).tolist())
        got = _outcome(lambda: lucid.arange(*args, dtype=getattr(lucid, dtype)).tolist())
        assert got == want, args


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _INTS)
@pytest.mark.parametrize("base", [10.0, -10.0, 2.0])
def test_integer_logspace_matches_the_reference(ref: ModuleType, dtype: str, base: float) -> None:
    for start, end, steps in [
        (0, 10, 3),
        (1, 101, 3),
        (0, 100, 21),
        (0.5, 2.5, 3),
        (-1.5, 1.5, 4),
        (2.5, 9, 1),
    ]:
        args = (start, end, steps)
        want = _outcome(lambda: ref.logspace(*args, base=base, dtype=getattr(ref, dtype)).tolist())
        got = _outcome(
            lambda: lucid.logspace(*args, base=base, dtype=getattr(lucid, dtype)).tolist()
        )
        assert got == want, args
