"""``isclose`` / ``allclose`` compare the whole of a complex value.

Complex operands took the integer path: both were cast to int64, which drops the
imaginary part and the fraction, so ``isclose(0j, 1j)`` was ``True`` and ``allclose``
passed for unrelated spectra.
"""

import itertools
from types import ModuleType

import pytest

import lucid
from lucid._C import engine as _C_engine

_INF, _NAN = float("inf"), float("nan")
_PARTS = [0.0, 0.5, 0.500001, -0.5, 3.0, _INF, -_INF, _NAN]
_VALUES = [complex(re, im) for re in _PARTS for im in _PARTS]


@pytest.fixture(params=["complex64-cpu", "complex64-metal", "complex128-cpu"])
def placed(request: pytest.FixtureRequest) -> tuple[str, str]:
    dtype, _, device = request.param.partition("-")
    return dtype, device


def _pairs(module: ModuleType, dtype: str, **where: str) -> tuple[object, object]:
    left, right = zip(*itertools.product(_VALUES, repeat=2))
    kind = getattr(module, dtype)
    return module.tensor(left, dtype=kind, **where), module.tensor(right, dtype=kind, **where)


@pytest.mark.parametrize("other", [1j, 0.5 + 0j, 0.25 + 0.25j, -0.9j])
def test_a_difference_under_one_is_seen(placed: tuple[str, str], other: complex) -> None:
    dtype, device = placed
    a = lucid.tensor([0j, other], dtype=getattr(lucid, dtype), device=device)
    b = lucid.tensor([other, other], dtype=getattr(lucid, dtype), device=device)
    assert lucid.isclose(a, b).tolist() == [False, True]
    assert not lucid.allclose(a, b)
    assert lucid.allclose(b, b)


def test_the_gap_is_the_modulus(placed: tuple[str, str]) -> None:
    dtype, device = placed
    a = lucid.tensor([3 + 4j], dtype=getattr(lucid, dtype), device=device)
    b = lucid.zeros_like(a)
    assert not lucid.isclose(a, b, rtol=0.0, atol=4.9).item()
    assert lucid.isclose(a, b, rtol=0.0, atol=5.1).item()


@pytest.mark.parity
@pytest.mark.parametrize("equal_nan", [False, True])
@pytest.mark.parametrize("tolerance", [(1e-5, 1e-8), (0.0, 0.0), (0.0, 0.75), (0.5, 0.0)])
def test_every_pair_answers_as_the_reference(
    ref: ModuleType, placed: tuple[str, str], tolerance: tuple[float, float], equal_nan: bool
) -> None:
    dtype, device = placed
    rtol, atol = tolerance
    ours = lucid.isclose(
        *_pairs(lucid, dtype, device=device), rtol=rtol, atol=atol, equal_nan=equal_nan
    )
    theirs = ref.isclose(*_pairs(ref, dtype), rtol=rtol, atol=atol, equal_nan=equal_nan)
    assert ours.tolist() == theirs.tolist()


@pytest.mark.parametrize("dtype", ["int64", "bool", "float32"])
def test_operands_of_two_kinds_are_refused(device: str, dtype: str) -> None:
    one = lucid.ones(1, dtype=getattr(lucid, dtype), device=device)
    other = lucid.ones(1, dtype=lucid.complex64, device=device)
    for a, b in ((one, other), (other, one)):
        with pytest.raises(_C_engine.DtypeMismatch):
            lucid.isclose(a, b)
