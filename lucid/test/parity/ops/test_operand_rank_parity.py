"""Which dtype a multi-operand op ranks to, and what it refuses, against the reference.

One defect class: an operand cast (to the default float, or to int64) before its dtype
was ranked against the others, or a pair accepted that the reference refuses.  Each row
below is swept over every dtype pair and both ranks, 0-d and 1-d.
"""

import itertools
import warnings
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F

pytestmark = pytest.mark.parity

_REAL = ("bool", "int32", "int64", "float16", "bfloat16", "float32", "float64")
_ALL = (*_REAL, "complex64")

Call = Callable[[Any, Any, list[Any]], Any]


def _functional(lib: Any) -> Any:
    return F if lib is lucid else lib.nn.functional


def _make(lib: Any, dtype: str, rank: int) -> Any:
    values: Any = 1 if rank == 0 else ([True, False] if dtype == "bool" else [1, 2])
    return lib.tensor(values, dtype=getattr(lib, dtype))


def _outcome(run: Callable[[], Any]) -> tuple[Any, ...]:
    try:
        out = run()
    except Exception as error:  # noqa: BLE001 -- the refusal is the thing compared
        return ("raise", error)
    values = out.tolist()
    return ("ok", str(out.dtype).rsplit(".", 1)[-1], list(out.shape), values)


# name, call, operand count, dtypes, ranks
_ROWS: list[tuple[str, Call, int, tuple[str, ...], tuple[int, ...]]] = [
    (
        "cosine_similarity",
        lambda lib, f, t: f.cosine_similarity(t[0], t[1], dim=0),
        2,
        _ALL,
        (0, 1),
    ),
    ("poisson_nll", lambda lib, f, t: f.poisson_nll_loss(t[0], t[1]), 2, _REAL, (0, 1)),
    (
        "poisson_nll_linear",
        lambda lib, f, t: f.poisson_nll_loss(t[0], t[1], log_input=False, full=True),
        2,
        _REAL,
        (0, 1),
    ),
    ("gammainc", lambda lib, f, t: lib.special.gammainc(t[0], t[1]), 2, _REAL, (0, 1)),
    ("gammaincc", lambda lib, f, t: lib.special.gammaincc(t[0], t[1]), 2, _REAL, (0, 1)),
    ("trapezoid", lambda lib, f, t: lib.trapezoid(t[0], t[1]), 2, _ALL, (1,)),
    ("cumulative_trapezoid", lambda lib, f, t: lib.cumulative_trapezoid(t[0], t[1]), 2, _ALL, (1,)),
    ("addcmul", lambda lib, f, t: lib.addcmul(t[0], t[1], t[2]), 3, _REAL, (0, 1)),
    ("addcdiv", lambda lib, f, t: lib.addcdiv(t[0], t[1], t[2]), 3, _REAL, (0, 1)),
]


@pytest.mark.parametrize("row", _ROWS, ids=[r[0] for r in _ROWS])
def test_the_result_dtype_and_the_refusals_match(
    ref: ModuleType, row: tuple[str, Call, int, tuple[str, ...], tuple[int, ...]]
) -> None:
    name, call, arity, dtypes, ranks = row
    differences: list[str] = []
    cells = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kinds in itertools.product(dtypes, repeat=arity):
            for shapes in itertools.product(ranks, repeat=arity):
                want, got = (
                    _outcome(
                        lambda lib=lib: call(
                            lib,
                            _functional(lib),
                            [_make(lib, d, r) for d, r in zip(kinds, shapes, strict=True)],
                        )
                    )
                    for lib in (ref, lucid)
                )
                cells += 1
                cell = f"{kinds} ranks {shapes}"
                if want[0] == "raise" or got[0] == "raise":
                    if want[0] != got[0] or not isinstance(got[1], type(want[1])):
                        differences.append(f"{cell}: {want[1]!r} | {got[1]!r}")
                elif want[1:3] != got[1:3] or not np.allclose(
                    # The reference rounds ``exp`` of a bfloat16 input before the sum.
                    want[3],
                    got[3],
                    rtol=5e-3,
                    equal_nan=True,
                ):
                    differences.append(f"{cell}: {want[1:]} | {got[1:]}")
    assert cells == len(dtypes) ** arity * len(ranks) ** arity
    assert not differences, f"{name}: {len(differences)} of {cells}\n" + "\n".join(differences[:20])


@pytest.mark.parametrize("loss", ["cross_entropy", "multilabel_soft_margin_loss", "nll_loss"])
@pytest.mark.parametrize("target", [0.5, 1, [0.5, 0.5], [0, 1]], ids=str)
def test_a_0d_input_is_refused_as_the_reference_refuses_it(
    ref: ModuleType, loss: str, target: float | list[float]
) -> None:
    with pytest.raises(Exception) as want:  # noqa: PT011 -- the class is read below
        getattr(ref.nn.functional, loss)(ref.tensor(0.5), ref.tensor(target))
    with pytest.raises(want.type):
        getattr(F, loss)(lucid.tensor(0.5), lucid.tensor(target))


@pytest.mark.parametrize("name", ["rtol", "atol"])
@pytest.mark.parametrize("op", ["isclose", "allclose"])
@pytest.mark.parametrize("value", [-1.0, -1e-30, float("nan"), float("-inf")], ids=str)
def test_a_negative_or_nan_tolerance_has_the_reference_s_message(
    ref: ModuleType, op: str, name: str, value: float
) -> None:
    with pytest.raises(RuntimeError) as want:
        getattr(ref, op)(ref.tensor([1.0]), ref.tensor([1.0]), **{name: value})
    with pytest.raises(RuntimeError) as got:
        getattr(lucid, op)(lucid.tensor([1.0]), lucid.tensor([1.0]), **{name: value})
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("scalar", [2**64, -(2**63) - 1, 2**100], ids=["past", "below", "far"])
@pytest.mark.parametrize(
    "call",
    [
        lambda lib, x, s: x * s,
        lambda lib, x, s: s - x,
        lambda lib, x, s: x == s,
        lambda lib, x, s: x**s,
        lambda lib, x, s: x.clone().fill_(s),
        lambda lib, x, s: x.masked_fill(x > 0, s),
        lambda lib, x, s: lib.clamp(x, min=s),
        lambda lib, x, s: lib.add(x, x, alpha=s),
        lambda lib, x, s: lib.full_like(x, s),
        lambda lib, x, s: lib.where(x > 0, x, s),
    ],
    ids=[
        "mul",
        "rsub",
        "eq",
        "pow",
        "fill_",
        "masked_fill",
        "clamp",
        "alpha",
        "full_like",
        "where",
    ],
)
def test_a_python_int_past_64_bits_is_refused_by_both(
    ref: ModuleType, call: Callable[[Any, Any, int], Any], scalar: int
) -> None:
    with pytest.raises(OverflowError):
        call(ref, ref.ones(2), scalar)
    with pytest.raises(OverflowError):
        call(lucid, lucid.ones(2), scalar)
