"""``arange``'s elements, lengths and refusals (LCD-1175).

A float element is ``start + i * step`` rounded once in double and once to the
dtype.  The reference's vector loop steps on from the first element of each
SIMD vector, so its last bits differ and depend on the vector width and the
thread count; floats are compared with the exact value, and with the reference
within the error that loop can make.  Integers, lengths and refusals are the
reference's.  The rule has one owner, ``core/Arange.h``.  Integer ``logspace``
converted a power past its dtype with undefined behaviour; it saturates as the
reference does.
"""

import math
import random
from collections.abc import Callable, Iterator
from fractions import Fraction
from types import ModuleType

import pytest

import lucid
import lucid.nn as nn

_FLOATS = ["float16", "bfloat16", "float32", "float64"]
_INTS = ["int8", "int16", "int32", "int64"]
# Significand bits and smallest normal exponent.
_FORMAT = {
    "float16": (11, -14),
    "bfloat16": (8, -126),
    "float32": (24, -126),
    "float64": (53, -1022),
}


def _rounded(value: float, dtype: str) -> float:
    """``value`` to the nearest number of ``dtype``, ties to even."""
    bits, lowest = _FORMAT[dtype]
    if value == 0.0 or bits == 53:
        return value
    quantum = 2.0 ** (max(math.frexp(value)[1] - 1, lowest) - bits + 1)
    return round(value / quantum) * quantum


def _exact_element(start: float, step: float, index: int, dtype: str) -> float:
    return _rounded(float(Fraction(start) + index * Fraction(step)), dtype)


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
        ((-3.5, 10.0, 0.7), "float32", 3, -1.399999976158142),
        ((0.0, 1.0, 0.3), "float16", 1, 0.300048828125),
        # Just above a tie: through float32 to nearest it would round down.
        ((1.0 + 2.0**-8 + 2.0**-40, 2.0, 1.0), "bfloat16", 0, 1.0 + 2.0**-7),
        ((1.0 + 2.0**-11 + 2.0**-40, 2.0, 1.0), "float16", 0, 1.0 + 2.0**-10),
    ],
)
def test_a_float_element_is_rounded_once(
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


class _Sequence(nn.Module):
    def __init__(self, args: tuple[float, float, float], dtype: str) -> None:
        super().__init__()
        self._args, self._dtype = args, getattr(lucid, dtype)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x + lucid.arange(*self._args, dtype=self._dtype, device=x.device.type)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", *_INTS])
def test_a_compiled_sequence_is_the_eager_one(dtype: str, device_gpu_only: str) -> None:
    args = (-3.5, 40.0, 0.7) if dtype in _FLOATS else (0.0, 200.0, 3.0)
    module = _Sequence(args, dtype)
    count = lucid.arange(*args, dtype=getattr(lucid, dtype)).shape[0]
    x = lucid.zeros(count, dtype=getattr(lucid, dtype), device=device_gpu_only)
    compiled = lucid.compile(module)
    out = compiled(x)
    assert not compiled.cache_info()["eager_only"]
    assert out.tolist() == module(x).tolist()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", *_INTS])
def test_both_devices_hold_the_same_sequence(dtype: str, device_gpu_only: str) -> None:
    args = (-3.5, 40.0, 0.7) if dtype in _FLOATS else (0.0, 200.0, 3.0)
    assert _arange(*args, dtype, device_gpu_only) == _arange(*args, dtype, "cpu")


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


def _outcome(call: Callable[[], list[float]]) -> list[float] | Exception:
    """The elements, or the refusal."""
    try:
        return call()
    except (RuntimeError, ValueError) as error:
        return error


def _assert_same(got: object, want: object, args: object) -> None:
    """Equal elements, or a refusal with ``want``'s message that ``want``'s class catches.

    An engine refusal is a ``ValueError`` as well as a ``RuntimeError``.
    """
    if isinstance(want, Exception):
        assert isinstance(got, type(want)) and str(got) == str(want), (args, got, want)
    else:
        assert got == want, args


@pytest.fixture
def one_thread(ref: ModuleType) -> Iterator[None]:
    threads = ref.get_num_threads()
    ref.set_num_threads(1)
    yield
    ref.set_num_threads(threads)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _INTS)
def test_integer_arange_matches_the_reference(
    ref: ModuleType, one_thread: None, device: str, dtype: str
) -> None:
    for start, end, step in _sequences(dtype):
        want = _outcome(lambda: ref.arange(start, end, step, dtype=getattr(ref, dtype)).tolist())
        got = _outcome(lambda: _arange(start, end, step, dtype, device))
        _assert_same(got, want, (start, end, step))


def _reference_slack(start: float, step: float, index: int, value: float, dtype: str) -> float:
    """How far the reference's element may be from the correctly rounded one.

    Its vector loop computes ``base + k * step`` in the dtype, ``k < 16`` (two
    SIMD vectors): the base, the sum and this element round by ``u * |value|``
    each, the step and the product by ``k * u * |step|`` each.  Among the
    subnormals a rounding is off by half the smallest one instead.  A half
    dtype reads ``start`` and ``step`` in float32 as well.
    """
    bits, lowest = _FORMAT[dtype]
    unit = 2.0**-bits
    slack = unit * (3 * abs(value) + 31 * abs(step)) + 9 * 2.0 ** (lowest - bits + 1)
    if bits < 24:
        slack += 2.0**-23 * (abs(start) + index * abs(step))
    return slack


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _FLOATS)
def test_float_arange_is_exact_and_near_the_reference(
    ref: ModuleType, one_thread: None, device: str, dtype: str
) -> None:
    _skip_metal_wide(dtype, device)
    for start, end, step in _sequences(dtype):
        want = ref.arange(start, end, step, dtype=getattr(ref, dtype)).tolist()
        got = _arange(start, end, step, dtype, device)
        assert len(got) == len(want), (start, end, step)
        # Every element of a short sequence, a spread of a long one.
        for i in range(0, len(got), max(1, len(got) // 512) | 1):
            assert got[i] == _exact_element(start, step, i, dtype), (start, end, step, i)
        for i, (mine, theirs) in enumerate(zip(got, want)):
            slack = _reference_slack(start, step, i, mine, dtype)
            assert abs(mine - theirs) <= slack, (start, end, step, i)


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
        if dtype in _FLOATS and isinstance(want, list):
            assert isinstance(got, list) and len(got) == len(want), args
        else:
            _assert_same(got, want, args)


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
        _assert_same(got, want, args)
