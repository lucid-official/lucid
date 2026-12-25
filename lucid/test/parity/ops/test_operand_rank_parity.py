"""Which dtype a multi-operand op ranks to, and what it refuses, against the reference.

One defect class: an operand cast (to the default float, or to int64) before its dtype
was ranked against the others, or a pair accepted that the reference refuses.  Each row
below is swept over every dtype pair and both ranks, 0-d and 1-d.

One documented difference: a float16 operand beside a complex64 one meets at complex32
in the reference, which Lucid does not have.  Lucid answers complex64 there, including
where the reference refuses only for want of a complex32 kernel.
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


def _is_complex32(outcome: tuple[Any, ...]) -> bool:
    if outcome[0] == "raise":
        return "ComplexHalf" in str(outcome[1])
    return bool(outcome[1] == "complex32")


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
    ("poisson_nll", lambda lib, f, t: f.poisson_nll_loss(t[0], t[1]), 2, _ALL, (0, 1)),
    (
        "poisson_nll_linear",
        lambda lib, f, t: f.poisson_nll_loss(t[0], t[1], log_input=False),
        2,
        _ALL,
        (0, 1),
    ),
    (
        "poisson_nll_full",
        lambda lib, f, t: f.poisson_nll_loss(t[0], t[1], full=True),
        2,
        _ALL,
        (0, 1),
    ),
    (
        "poisson_nll_linear_full",
        lambda lib, f, t: f.poisson_nll_loss(t[0], t[1], log_input=False, full=True),
        2,
        _ALL,
        (0, 1),
    ),
    ("gammainc", lambda lib, f, t: lib.special.gammainc(t[0], t[1]), 2, _ALL, (0, 1)),
    ("gammaincc", lambda lib, f, t: lib.special.gammaincc(t[0], t[1]), 2, _ALL, (0, 1)),
    ("trapezoid", lambda lib, f, t: lib.trapezoid(t[0], t[1]), 2, _ALL, (0, 1)),
    (
        "cumulative_trapezoid",
        lambda lib, f, t: lib.cumulative_trapezoid(t[0], t[1]),
        2,
        _ALL,
        (0, 1),
    ),
    ("addcmul", lambda lib, f, t: lib.addcmul(t[0], t[1], t[2]), 3, _ALL, (0, 1)),
    ("addcdiv", lambda lib, f, t: lib.addcdiv(t[0], t[1], t[2]), 3, _ALL, (0, 1)),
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
                if _is_complex32(want) and got[0] == "ok":
                    if got[1] != "complex64":
                        differences.append(f"{cell}: complex32 in the reference | {got[1]!r}")
                    elif want[0] == "ok" and not np.allclose(want[3], got[3], rtol=5e-3):
                        differences.append(f"{cell}: {want[1:]} | {got[1:]}")
                elif want[0] == "raise" or got[0] == "raise":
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


_DEVICES = ("cpu", "metal")


def _same(ref: ModuleType, call: Callable[[Any], Any]) -> None:
    """``call`` answers the same dtype, shape and values under both, or both refuse it
    with the reference's class."""
    want, got = (_outcome(lambda lib=lib: call(lib)) for lib in (ref, lucid))
    if want[0] == "raise":
        assert got[0] == "raise", f"reference refuses ({want[1]!r}), lucid answers {got[1:]}"
        assert isinstance(got[1], type(want[1])), f"{want[1]!r} | {got[1]!r}"
        return
    assert got[0] == "ok", f"reference answers {want[1:]}, lucid raises {got[1]!r}"
    assert got[1:3] == want[1:3]
    assert np.allclose(got[3], want[3], rtol=5e-3, equal_nan=True), (want[3], got[3])


@pytest.mark.parametrize("dtype", [d for d in _ALL if d != "bool"])
@pytest.mark.parametrize("other", [d for d in _ALL if d != "bool"])
@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 3), (1,)], ids=str)
@pytest.mark.parametrize("op", ["trapezoid", "cumulative_trapezoid"])
def test_no_or_one_sample_has_the_reference_s_dtype(
    ref: ModuleType, op: str, shape: tuple[int, ...], other: str, dtype: str
) -> None:
    def call(lib: Any) -> Any:
        y = lib.zeros(shape, dtype=getattr(lib, dtype))
        x = lib.zeros(shape, dtype=getattr(lib, other))
        return getattr(lib, op)(y, x)

    _same(ref, call)
    _same(ref, lambda lib: getattr(lib, op)(lib.zeros(shape, dtype=getattr(lib, dtype))))


# ``y``, ``x`` and the keywords of a call that is wrong in two ways: which check is first.
_TRAPEZOID_ORDER: dict[str, tuple[Any, Any, dict[str, Any]]] = {
    "bool y, dim past the rank": ([True, False], None, {"dim": 5}),
    "bool 0-d y, dx": (True, None, {"dx": 1.0}),
    "bool 0-d y, dim past the rank": (True, None, {"dim": 3}),
    "bool y, x and dx": ([True, False], [True, False], {"dx": 1.0}),
    "0-d y, bool x": (1.0, True, {}),
    "0-d y, bool x, dim past the rank": (1.0, True, {"dim": 5}),
    "0-d y, x of another length": (1.0, [1.0, 2.0, 3.0], {}),
    "float y, bool x, dim past the rank": ([1.0, 2.0], [True, False], {"dim": 5}),
}


@pytest.mark.parametrize("case", _TRAPEZOID_ORDER)
@pytest.mark.parametrize("op", ["trapezoid", "cumulative_trapezoid"])
def test_trapezoid_checks_in_the_reference_s_order(ref: ModuleType, op: str, case: str) -> None:
    y, x, options = _TRAPEZOID_ORDER[case]

    def call(lib: Any) -> Any:
        rest = () if x is None else (lib.tensor(x),)
        return getattr(lib, op)(lib.tensor(y), *rest, **options)

    _same(ref, call)


_PAST_INT64 = [2**63, 2**64 - 1, 2**64, -(2**63) - 1, 2**100, 10**400]
_PAST_IDS = ["2^63", "2^64-1", "2^64", "-2^63-1", "2^100", "10^400"]


@pytest.mark.parametrize("value", _PAST_INT64, ids=_PAST_IDS)
@pytest.mark.parametrize("dtype", ["bool", "int8", "int32", "int64", "float16", "float32"])
@pytest.mark.parametrize("key", ["index", "slice", "mask"])
def test_assigning_a_python_int_past_int64_is_refused(
    ref: ModuleType, key: str, dtype: str, value: int
) -> None:
    def call(lib: Any) -> Any:
        x = lib.zeros(2, dtype=getattr(lib, dtype))
        x[{"index": 0, "slice": slice(None, 1), "mask": x == 0}[key]] = value
        return x

    _same(ref, call)


@pytest.mark.parametrize("value", _PAST_INT64, ids=_PAST_IDS)
@pytest.mark.parametrize(
    "dtype", [None, "bool", "int32", "int64", "float16", "bfloat16", "float32", "complex64"]
)
def test_building_a_tensor_from_a_python_int_past_int64(
    ref: ModuleType, dtype: str | None, value: int
) -> None:
    for data in (value, [1, value], [0.5, value], [True, value]):
        _same(
            ref,
            lambda lib: lib.tensor(data, dtype=None if dtype is None else getattr(lib, dtype)),
        )


_MARGIN_LOSSES = ["multi_margin_loss", "multilabel_margin_loss"]


@pytest.mark.parametrize("target", [0, 1, -1, [0], [-1], [0, 0], [[0]]], ids=str)
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("loss", _MARGIN_LOSSES)
def test_a_0d_input_to_a_margin_loss(
    ref: ModuleType, loss: str, device: str, reduction: str, target: int | list[Any]
) -> None:
    def run(lib: Any, where: str) -> tuple[list[int], float, list[int], float]:
        x = lib.tensor(0.3, device=where, requires_grad=True)
        labels = lib.tensor(target, device=where)
        out = _functional(lib).__dict__[loss](x, labels, reduction=reduction)
        out.sum().backward()
        return list(out.shape), float(out.sum().item()), list(x.grad.shape), float(x.grad.item())

    try:
        want = run(ref, "cpu")
    except RuntimeError:
        # A bad label or target shape.  Metal does not read a label back: it is NaN there.
        if device == "cpu" or lucid.tensor(target).ndim > 1 or lucid.tensor(target).numel() > 1:
            with pytest.raises(RuntimeError):
                run(lucid, device)
        else:
            assert np.isnan(run(lucid, device)[1])
        return
    assert run(lucid, device) == want


@pytest.mark.parametrize(
    "call",
    [
        lambda lib, f, z, r: f.nll_loss(z, lib.tensor([0, 1])),
        lambda lib, f, z, r: f.nll_loss(z, r),
        lambda lib, f, z, r: f.nll_loss(r, z),
        lambda lib, f, z, r: f.cross_entropy(z, lib.tensor([0, 1])),
        lambda lib, f, z, r: f.cross_entropy(r, z),
        lambda lib, f, z, r: f.multi_margin_loss(z, lib.tensor([0, 1])),
        lambda lib, f, z, r: f.multilabel_margin_loss(z, lib.tensor([[0, -1], [1, -1]])),
        lambda lib, f, z, r: f.kl_div(z, r),
        lambda lib, f, z, r: f.kl_div(r, z),
        lambda lib, f, z, r: f.huber_loss(z, r),
        lambda lib, f, z, r: f.huber_loss(r, z),
        lambda lib, f, z, r: f.soft_margin_loss(r, z),
        lambda lib, f, z, r: f.gaussian_nll_loss(r, r, z),
        lambda lib, f, z, r: f.margin_ranking_loss(z, r, r),
        lambda lib, f, z, r: f.cosine_embedding_loss(z, r, lib.ones(2)),
        lambda lib, f, z, r: lib.special.i0e(z),
        lambda lib, f, z, r: lib.special.ndtri(z),
        lambda lib, f, z, r: lib.special.entr(z),
        lambda lib, f, z, r: lib.special.zeta(z, r),
        lambda lib, f, z, r: lib.special.polygamma(1, z),
        lambda lib, f, z, r: lib.special.chebyshev_polynomial_t(z, 2),
        lambda lib, f, z, r: lib.lgamma(z),
        lambda lib, f, z, r: lib.deg2rad(z),
        lambda lib, f, z, r: lib.rad2deg(z),
    ],
)
def test_a_complex_operand_with_no_kernel_is_refused_with_the_reference_s_class(
    ref: ModuleType, call: Callable[[Any, Any, Any, Any], Any]
) -> None:
    def run(lib: Any) -> Any:
        r = lib.tensor([[0.2, 0.3], [0.4, 0.5]])
        z = lib.tensor([[0.2 + 1j, 0.3], [0.4, 0.5 - 1j]])
        return call(lib, _functional(lib), z, r)

    with pytest.raises(Exception) as want:  # noqa: PT011 -- the class is read below
        run(ref)
    with pytest.raises(want.type):
        run(lucid)


@pytest.mark.parametrize("target_dtype", ["int64", "float32", "float16"])
@pytest.mark.parametrize("log_input", [True, False])
@pytest.mark.parametrize("device", _DEVICES)
def test_full_poisson_nll_of_a_complex_input_and_a_real_target(
    ref: ModuleType, device: str, log_input: bool, target_dtype: str
) -> None:
    def run(lib: Any, where: str) -> tuple[Any, Any]:
        x = lib.tensor([0.5 + 1j, 1.5 - 0.5j, 2.0], device=where, requires_grad=True)
        y = lib.tensor([0, 3, 7], dtype=getattr(lib, target_dtype), device=where)
        out = _functional(lib).poisson_nll_loss(x, y, log_input=log_input, full=True)
        out.real.backward()
        return out.detach().tolist(), x.grad.tolist()

    want, got = run(ref, "cpu"), run(lucid, device)
    # The reference rounds Stirling's term of a float16 target in float16.
    assert np.allclose(got[0], want[0], rtol=5e-3 if target_dtype == "float16" else 1e-5)
    assert np.allclose(got[1], want[1], rtol=1e-5)
