"""``histogram``, ``histogramdd``, ``quantile`` and ``nanquantile`` refuse the dtypes the reference does (LCD-1066).

The reference's histogram has no half kernel (``NotImplementedError`` for float16 and bfloat16,
autocast included), and its quantile is a dtype ``RuntimeError`` for anything but a float or a
double.  Lucid answered a half histogram, answered ``histogramdd`` in float64 whatever the input,
and sent a complex quantile into a sort that has no complex kernel (``NotImplementedError`` from
``argsort``, a class the reference does not raise).

The refusals are rows of ``lucid._ops._bool_refusal`` (``half=`` and ``complexes=``) read by
``refuse_half`` / ``refuse_complex`` from the entries; ``q`` outside ``[0, 1]`` is refused where
the reference refuses it, at the op's boundary, for a scalar and for every element of a tensor.

``median`` and ``nanmedian`` already refuse a complex tensor in the reference's class, and are
held there.
"""

from types import ModuleType

import pytest

import lucid

_HALVES = ["float16", "bfloat16"]
_VECTOR = [1.0, 2.0, 3.0, 4.0]
_SAMPLES = [[0.1, 0.2], [0.4, 0.8], [0.9, 0.5]]


def _of(values: object, dtype: str, device: str = "cpu") -> lucid.Tensor:
    return lucid.tensor(values, dtype=getattr(lucid, dtype), device=device)


def _complex_vector(device: str) -> lucid.Tensor:
    return lucid.tensor([1 + 1j, 2 + 2j, 3 + 0j], dtype=lucid.complex64, device=device)


# ── histogram: no half kernel ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", _HALVES)
def test_histogram_refuses_a_half_input(device: str, dtype: str) -> None:
    with pytest.raises(NotImplementedError, match=f"histogram does not accept {dtype}"):
        lucid.histogram(_of(_VECTOR, dtype, device), 2)


@pytest.mark.parametrize("dtype", _HALVES)
def test_histogramdd_refuses_a_half_input(device: str, dtype: str) -> None:
    with pytest.raises(NotImplementedError, match=f"histogramdd does not accept {dtype}"):
        lucid.histogramdd(_of(_SAMPLES, dtype, device), [2, 2])


@pytest.mark.parametrize("dtype", _HALVES)
def test_a_half_histogram_is_refused_under_autocast_too(dtype: str) -> None:
    # The reference's autocast has no row for it: the half tensor reaches the kernel.
    x = _of(_VECTOR, dtype)
    with lucid.amp.autocast("cpu", dtype=getattr(lucid, dtype)):
        with pytest.raises(NotImplementedError):
            lucid.histogram(x, 2)


def test_a_float_histogram_still_answers_in_its_own_dtype(device: str) -> None:
    hist, edges = lucid.histogram(_of(_VECTOR, "float32", device), 2)
    assert hist.dtype == edges.dtype == lucid.float32
    assert hist.tolist() == [2.0, 2.0]


def test_histc_answers_a_half_input_as_the_reference_does(device: str) -> None:
    # ``histc`` is a different kernel and the reference has a half one for it.
    out = lucid.histc(_of(_VECTOR, "float16", device), bins=4)
    assert out.dtype == lucid.float16


# ── histogramdd: the result is in the input's dtype and on its device ───────────────────────────


def test_histogramdd_answers_in_the_input_dtype_on_the_input_device(device: str) -> None:
    x = _of(_SAMPLES, "float32", device)
    for kwargs in ({}, {"density": True}, {"weight": _of([1.0, 2.0, 3.0], "float32", device)}):
        hist, edges = lucid.histogramdd(x, [2, 2], **kwargs)
        assert hist.dtype == lucid.float32
        assert hist.device == x.device
        assert [e.dtype for e in edges] == [lucid.float32, lucid.float32]
        assert [e.device for e in edges] == [x.device, x.device]


def test_histogramdd_float64_stays_float64() -> None:
    hist, edges = lucid.histogramdd(_of(_SAMPLES, "float64"), [2, 2])
    assert hist.dtype == lucid.float64
    assert [e.dtype for e in edges] == [lucid.float64, lucid.float64]


# ── quantile: float or double only ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_a_complex_quantile_is_a_dtype_guard_not_a_missing_kernel(device: str, op: str) -> None:
    with pytest.raises(RuntimeError, match=f"{op} does not accept complex64") as caught:
        getattr(lucid, op)(_complex_vector(device), 0.5)
    assert not isinstance(caught.value, NotImplementedError)


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_the_tensor_method_refuses_a_complex_input_alike(device: str, op: str) -> None:
    with pytest.raises(RuntimeError, match=f"{op} does not accept complex64"):
        getattr(_complex_vector(device), op)(0.5)


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("dtype", _HALVES)
def test_a_half_quantile_is_a_dtype_guard(device: str, op: str, dtype: str) -> None:
    with pytest.raises(RuntimeError, match=f"{op} does not accept {dtype}") as caught:
        getattr(lucid, op)(_of(_VECTOR, dtype, device), 0.5)
    assert not isinstance(caught.value, NotImplementedError)


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_autocast_widens_a_half_quantile_before_the_guard(op: str) -> None:
    # The reference's quantile is on its autocast float32 list: the half tensor is cast first.
    x = _of(_VECTOR, "bfloat16")
    with lucid.amp.autocast("cpu", dtype=lucid.bfloat16):
        assert getattr(lucid, op)(x, 0.5).dtype == lucid.float32


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_float_or_double_quantile_still_answers(op: str, dtype: str) -> None:
    out = getattr(lucid, op)(_of(_VECTOR, dtype), 0.5)
    assert out.dtype == getattr(lucid, dtype)
    assert out.item() == pytest.approx(2.5)


@pytest.mark.parametrize("op", ["median", "nanmedian"])
def test_a_complex_median_is_the_missing_kernel_the_reference_reports(device: str, op: str) -> None:
    with pytest.raises(NotImplementedError, match=f"{op} does not accept"):
        getattr(lucid, op)(_complex_vector(device))


# ── q outside [0, 1] ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("q", [-1, -0.1, 1.5, 2])
def test_a_scalar_q_outside_the_unit_interval_is_refused(device: str, op: str, q: float) -> None:
    # ``-1`` used to read the sorted sequence from its far end and answer ``2.0``, and ``-0.1``
    # answered ``1.9``: a silent wrong number.  ``2`` reached an index error from the gather.
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(_of(_VECTOR, "float32", device), q)


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("bad", [-0.5, 1.5])
def test_every_element_of_a_tensor_q_is_checked(device: str, op: str, bad: float) -> None:
    x = _of(_VECTOR, "float32", device)
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(x, lucid.tensor([0.25, bad, 0.75], device=device))
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(x, [0.25, 0.5, bad])
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(x, lucid.tensor(bad, device=device))


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_the_refusal_names_a_number_and_not_a_tensor(op: str) -> None:
    x = _of(_VECTOR, "float32")
    with pytest.raises(RuntimeError, match=r"q must be in the range \[0, 1\] but got -1$"):
        getattr(lucid, op)(x, -1.0)
    with pytest.raises(RuntimeError, match=r"q must be in the range \[0, 1\] but got 1\.5$"):
        getattr(lucid, op)(x, 1.5)
    with pytest.raises(RuntimeError, match=r"q values must be in the range \[0, 1\]$"):
        getattr(lucid, op)(x, lucid.tensor([0.5, 2.0]))


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_a_nan_q_is_outside_the_unit_interval(op: str) -> None:
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(_of(_VECTOR, "float32"), float("nan"))


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_q_is_read_before_the_input(op: str) -> None:
    # The reference checks ``q`` first: a bad ``q`` beside a bad dtype, a bad ``dim`` or an empty
    # input is the range error, not the dtype one.
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(_of([1, 2, 3], "int32"), -1.0)
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(_of(_VECTOR, "float32"), -1.0, dim=3)
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(lucid, op)(lucid.zeros(0), -1.0)


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("q", [0.0, 0.5, 1.0])
def test_the_ends_of_the_unit_interval_are_answered(device: str, op: str, q: float) -> None:
    out = getattr(lucid, op)(_of(_VECTOR, "float32", device), q)
    assert out.item() == pytest.approx(1.0 + 3.0 * q)


# ── against the reference ───────────────────────────────────────────────────────────────────────


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _HALVES)
def test_the_reference_has_no_half_histogram(ref: ModuleType, dtype: str) -> None:
    with pytest.raises(NotImplementedError):
        ref.histogram(ref.tensor(_VECTOR, dtype=getattr(ref, dtype)), 2)
    with pytest.raises(NotImplementedError):
        ref.histogramdd(ref.tensor(_SAMPLES, dtype=getattr(ref, dtype)), [2, 2])
    # The reference's autocast does not change that.
    with ref.autocast("cpu", dtype=getattr(ref, dtype)):
        with pytest.raises(NotImplementedError):
            ref.histogram(ref.tensor(_VECTOR, dtype=getattr(ref, dtype)), 2)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_histogramdd_answers_in_the_input_dtype_as_the_reference_does(
    ref: ModuleType, device: str, dtype: str
) -> None:
    if device == "metal" and dtype == "float64":
        pytest.skip("Metal has no float64")
    got = lucid.histogramdd(_of(_SAMPLES, dtype, device), [2, 2], range=[(0.0, 1.0), (0.0, 1.0)])
    want = ref.histogramdd(
        ref.tensor(_SAMPLES, dtype=getattr(ref, dtype)), [2, 2], range=[0.0, 1.0, 0.0, 1.0]
    )
    assert got[0].dtype == getattr(lucid, dtype)
    assert str(want.hist.dtype).endswith(dtype)
    assert got[0].tolist() == want.hist.tolist()


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_the_reference_refuses_a_complex_or_half_quantile_with_a_plain_runtime_error(
    ref: ModuleType, op: str
) -> None:
    for dtype in (ref.complex64, ref.float16, ref.bfloat16):
        x = ref.tensor([1.0, 2.0, 3.0]).to(dtype)
        with pytest.raises(RuntimeError) as caught:
            getattr(ref, op)(x, 0.5)
        assert not isinstance(caught.value, NotImplementedError)


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_the_reference_widens_a_half_quantile_under_autocast(ref: ModuleType, op: str) -> None:
    x = ref.tensor([1.0, 2.0, 3.0], dtype=ref.bfloat16)
    with ref.autocast("cpu", dtype=ref.bfloat16):
        assert getattr(ref, op)(x, 0.5).dtype == ref.float32


@pytest.mark.parity
@pytest.mark.parametrize("op", ["median", "nanmedian"])
def test_the_reference_has_no_complex_median(ref: ModuleType, op: str) -> None:
    with pytest.raises(NotImplementedError):
        getattr(ref, op)(ref.tensor([1 + 1j, 2 + 2j]))


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("q", [-1, -0.1, 1.5, 2])
def test_the_reference_refuses_q_outside_the_unit_interval(
    ref: ModuleType, op: str, q: float
) -> None:
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(ref, op)(ref.tensor(_VECTOR), q)
    with pytest.raises(RuntimeError, match="must be in the range"):
        getattr(ref, op)(ref.tensor(_VECTOR), ref.tensor([0.25, q]))


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("q", [-1.0, -0.1, 1.5, 2.0, float("nan")])
def test_a_q_outside_the_unit_interval_is_refused_alike(ref: ModuleType, op: str, q: float) -> None:
    with pytest.raises(RuntimeError) as theirs:
        getattr(ref, op)(ref.tensor(_VECTOR), q)
    with pytest.raises(RuntimeError) as mine:
        getattr(lucid, op)(_of(_VECTOR, "float32"), q)
    assert str(mine.value).endswith(str(theirs.value).removeprefix("quantile() "))
