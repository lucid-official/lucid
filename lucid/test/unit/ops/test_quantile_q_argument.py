"""``quantile`` / ``nanquantile`` read ``q`` as the reference does: a number or a tensor (LCD-1135).

The reference takes ``q`` as a ``float`` or a ``Tensor`` — no sequence — and a tensor ``q`` is a
scalar or a vector of the input's dtype and device.  Lucid answered a 2-D ``q`` with an ``item()`` error from
the middle of the reader, a ``q`` tensor of another dtype than the input (the result took the
input's dtype and the values of ``q`` rounded to it), and a list or tuple ``q`` that the reference's
argument parser refuses before it looks at anything else.

``_parse_q`` is the one reader of ``q``, so all four spellings (``lucid.quantile``,
``lucid.nanquantile`` and the two Tensor methods) take the refusals from it; the dtype is held
where the input's is known, after autocast has cast both operands (the reference's autocast casts
every floating tensor an op is handed, so a half ``q`` beside a half input is answered).

Every case runs through the four spellings, and ``-m parity`` holds the classes and the messages
to the reference.

A ``q`` that requires grad is differentiated (LCD-1176), and the upper sample of a position is its
ceiling, so ``'higher'`` and ``'midpoint'`` at a position that lands on a sample answer it.
"""

from collections.abc import Callable
from types import ModuleType

import pytest

import lucid
from lucid.test._fixtures.devices import device_supports, metal_available

_VECTOR = [1.0, 2.0, 3.0, 4.0]
# The linear quantiles of ``_VECTOR``: position ``q * 3``.
_AT = {0.25: 1.75, 0.5: 2.5, 0.75: 3.25}

_Spelling = Callable[..., lucid.Tensor]

_SPELLINGS: list[object] = [
    pytest.param(lambda x, q, **kw: lucid.quantile(x, q, **kw), id="quantile"),
    pytest.param(lambda x, q, **kw: lucid.nanquantile(x, q, **kw), id="nanquantile"),
    pytest.param(lambda x, q, **kw: x.quantile(q, **kw), id="Tensor.quantile"),
    pytest.param(lambda x, q, **kw: x.nanquantile(q, **kw), id="Tensor.nanquantile"),
]


def _of(values: object, dtype: str, device: str = "cpu") -> lucid.Tensor:
    return lucid.tensor(values, dtype=getattr(lucid, dtype), device=device)


def _need(device: str, *dtypes: str) -> None:
    for dtype in dtypes:
        if not device_supports(device, getattr(lucid, dtype)):
            pytest.skip(f"{device} has no {dtype}")


# ── a number, a 0-d tensor and a 1-D tensor of the input's dtype are answered ───────────────────


@pytest.mark.parametrize("spelling", _SPELLINGS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_number_a_0d_tensor_and_a_1d_tensor_of_the_inputs_dtype_are_answered(
    device: str, spelling: _Spelling, dtype: str
) -> None:
    _need(device, dtype)
    x = _of(_VECTOR, dtype, device)

    number = spelling(x, 0.25)
    assert (number.shape, number.dtype) == ((), getattr(lucid, dtype))
    assert number.item() == pytest.approx(_AT[0.25])

    scalar = spelling(x, _of(0.75, dtype, device))
    assert (scalar.shape, scalar.dtype) == ((), getattr(lucid, dtype))
    assert scalar.item() == pytest.approx(_AT[0.75])

    vector = spelling(x, _of([0.25, 0.5, 0.75], dtype, device))
    assert (vector.shape, vector.dtype) == ((3,), getattr(lucid, dtype))
    assert vector.tolist() == pytest.approx([_AT[0.25], _AT[0.5], _AT[0.75]])

    one = spelling(x, _of([0.5], dtype, device))
    assert one.shape == (1,)
    assert one.tolist() == pytest.approx([_AT[0.5]])


@pytest.mark.parametrize("spelling", _SPELLINGS)
@pytest.mark.parametrize("q", [1, True, 0.5])
def test_an_int_or_a_bool_number_is_a_number(spelling: _Spelling, q: float) -> None:
    # The reference reads them as floats: ``q=1`` is the maximum, ``q=True`` too.
    assert spelling(_of(_VECTOR, "float32"), q).item() == pytest.approx(_VECTOR[0] + 3.0 * q)


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_a_vector_q_along_a_dim_keeps_the_leading_quantile_axis(
    device: str, spelling: _Spelling
) -> None:
    x = _of([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], "float32", device)
    out = spelling(x, _of([0.25, 0.75], "float32", device), dim=1)
    assert out.shape == (2, 2)
    # Row ``i`` of the answer is quantile ``q[i]`` of each of the two rows.
    for got, want in zip(out.tolist(), [[1.75, 5.75], [3.25, 7.25]], strict=True):
        assert got == pytest.approx(want)


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_a_0d_input_along_dim_zero_answers_with_a_vector_q(spelling: _Spelling) -> None:
    # The 0-d input's notional axis is the whole of it: the quantile of its one-element view.
    out = spelling(_of(2.5, "float32"), _of([0.25, 0.75], "float32"), dim=0)
    assert out.shape == (2,)
    assert out.tolist() == pytest.approx([2.5, 2.5])


# ── a q of more than one dimension ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("spelling", _SPELLINGS)
@pytest.mark.parametrize("values", [[[0.25, 0.75]], [[0.25], [0.75]], [[[0.5]]]])
def test_a_q_tensor_of_more_than_one_dimension_is_refused(
    device: str, spelling: _Spelling, values: object
) -> None:
    # It was an ``item()`` error from the middle of the reader for one row and a silent
    # misreading for a one-column matrix.
    with pytest.raises(RuntimeError, match=r"^quantile\(\) q must be a scalar or 1D tensor$"):
        spelling(_of(_VECTOR, "float32", device), _of(values, "float32", device))


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_the_rank_is_refused_before_the_range(spelling: _Spelling) -> None:
    # As in the reference: a matrix ``q`` of out-of-range values is a rank error.
    with pytest.raises(RuntimeError, match="must be a scalar or 1D tensor"):
        spelling(_of(_VECTOR, "float32"), _of([[2.0, 3.0]], "float32"))


# ── a q tensor of another dtype than the input ──────────────────────────────────────────────────

# (q dtype, input dtype).  A half input is left out: it is refused first, for its own dtype.
_MISMATCH = [
    ("float16", "float32"),
    ("float64", "float32"),
    ("float32", "float64"),
    ("int32", "float32"),
    ("int64", "float64"),
    ("bool_", "float32"),
]


def _one_of(dtype: str, device: str, rank: int) -> lucid.Tensor:
    """A tensor of ``dtype`` holding one quantile-looking value, 0-d or a vector of one."""
    value = {"int32": 1, "int64": 1, "bool_": True}.get(dtype, 0.5)
    return _of(value if rank == 0 else [value], dtype, device)


@pytest.mark.parametrize("spelling", _SPELLINGS)
@pytest.mark.parametrize(("q_dtype", "x_dtype"), _MISMATCH)
@pytest.mark.parametrize("rank", [0, 1])
def test_a_q_tensor_of_another_dtype_is_refused(
    device: str, spelling: _Spelling, q_dtype: str, x_dtype: str, rank: int
) -> None:
    _need(device, q_dtype, x_dtype)
    with pytest.raises(RuntimeError, match=r"^quantile\(\) q tensor must be same dtype as the"):
        spelling(_of(_VECTOR, x_dtype, device), _one_of(q_dtype, device, rank))


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_the_input_dtype_is_refused_before_the_q_dtype(spelling: _Spelling) -> None:
    # An integer input beside a float64 ``q``: the input is the one the reference names.
    with pytest.raises(RuntimeError, match="does not accept int32"):
        spelling(_of([1, 2, 3, 4], "int32"), _of([0.5], "float64"))


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_a_number_takes_the_dtype_of_the_input(device: str, op: str) -> None:
    _need(device, "float64")
    assert getattr(lucid, op)(_of(_VECTOR, "float64", device), 0.5).dtype == lucid.float64


# ── a q tensor on another device than the input ─────────────────────────────────────────────────


@pytest.mark.skipif(not metal_available(), reason="Metal unavailable")
@pytest.mark.parametrize("spelling", _SPELLINGS)
@pytest.mark.parametrize(("x_device", "q_device"), [("metal", "cpu"), ("cpu", "metal")])
@pytest.mark.parametrize("rank", [0, 1])
def test_a_q_tensor_on_another_device_is_refused(
    spelling: _Spelling, x_device: str, q_device: str, rank: int
) -> None:
    # The values were read through the host, so a CPU ``q`` beside a Metal input was answered.
    with pytest.raises(RuntimeError, match=r"^quantile\(\) q tensor must be on the same device"):
        spelling(_of(_VECTOR, "float32", x_device), _one_of("float32", q_device, rank))


@pytest.mark.skipif(not metal_available(), reason="Metal unavailable")
@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_a_q_tensor_of_another_dtype_and_device_is_the_dtype_refusal(spelling: _Spelling) -> None:
    # The reference asks the dtype first.
    with pytest.raises(RuntimeError, match="must be same dtype"):
        spelling(_of(_VECTOR, "float32", "metal"), _of([0.5], "float64"))


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_a_number_beside_any_device_is_answered(device: str, spelling: _Spelling) -> None:
    assert spelling(_of(_VECTOR, "float32", device), 0.5).item() == pytest.approx(_AT[0.5])


# ── autocast casts both operands, then the dtypes are held ──────────────────────────────────────


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize(
    ("x_dtype", "q_dtype"),
    [("bfloat16", "bfloat16"), ("bfloat16", "float32"), ("float32", "bfloat16")],
)
def test_autocast_widens_a_half_q_with_the_input(op: str, x_dtype: str, q_dtype: str) -> None:
    # The reference answers all three in float32: its autocast casts every floating tensor.
    x, q = _of(_VECTOR, x_dtype), _of([0.25, 0.75], q_dtype)
    with lucid.amp.autocast("cpu", dtype=lucid.bfloat16):
        out = getattr(lucid, op)(x, q)
    assert out.dtype == lucid.float32
    assert out.tolist() == pytest.approx([_AT[0.25], _AT[0.75]])


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize(("x_dtype", "q_dtype"), [("float64", "float32"), ("float32", "float64")])
def test_autocast_does_not_hide_a_float64_mismatch(op: str, x_dtype: str, q_dtype: str) -> None:
    # A double is not cast by the float32 row, so it still meets a float32 operand as itself.
    with lucid.amp.autocast("cpu", dtype=lucid.bfloat16):
        with pytest.raises(RuntimeError, match="q tensor must be same dtype"):
            getattr(lucid, op)(_of(_VECTOR, x_dtype), _of([0.5], q_dtype))


# ── a list, a tuple or any other non-number ─────────────────────────────────────────────────────

_NOT_A_QUANTILE: list[object] = [[0.25, 0.75], (0.25, 0.75), [0.5], [], range(2), "0.5", None]


@pytest.mark.parametrize("spelling", _SPELLINGS)
@pytest.mark.parametrize("q", _NOT_A_QUANTILE, ids=repr)
def test_a_sequence_or_any_non_number_q_is_a_type_error(spelling: _Spelling, q: object) -> None:
    with pytest.raises(TypeError, match=r"argument 'q'"):
        spelling(_of(_VECTOR, "float32"), q)


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_a_complex_q_is_a_type_error(spelling: _Spelling) -> None:
    with pytest.raises(TypeError):
        spelling(_of(_VECTOR, "float32"), 0.5 + 0j)


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_a_sequence_q_is_refused_before_anything_reads_the_input(spelling: _Spelling) -> None:
    # The reference's argument parser raises first, so a bad input beside a list is the list's.
    with pytest.raises(TypeError, match=r"argument 'q'"):
        spelling(_of([1, 2, 3], "int32"), [0.5])
    with pytest.raises(TypeError, match=r"argument 'q'"):
        spelling(lucid.zeros(0), [0.5])
    with pytest.raises(TypeError, match=r"argument 'q'"):
        spelling(_of(_VECTOR, "float32"), [0.5], dim=3)


# ── against the reference ───────────────────────────────────────────────────────────────────────


def _their(ref: ModuleType, values: object, dtype: str) -> object:
    return ref.tensor(values, dtype=getattr(ref, dtype))


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("values", [[[0.25, 0.75]], [[0.25], [0.75]], [[[0.5]]]])
def test_a_q_of_more_than_one_dimension_is_refused_alike(
    ref: ModuleType, op: str, values: object
) -> None:
    with pytest.raises(RuntimeError) as theirs:
        getattr(ref, op)(_their(ref, _VECTOR, "float32"), _their(ref, values, "float32"))
    with pytest.raises(RuntimeError) as mine:
        getattr(lucid, op)(_of(_VECTOR, "float32"), _of(values, "float32"))
    assert str(mine.value) == str(theirs.value)


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize(
    ("q_dtype", "x_dtype"),
    [("float64", "float32"), ("float32", "float64"), ("float16", "float32"), ("int64", "float32")],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_a_q_tensor_of_another_dtype_is_refused_alike(
    ref: ModuleType, op: str, q_dtype: str, x_dtype: str, rank: int
) -> None:
    value = 1 if q_dtype.startswith("int") else 0.5
    value = value if rank == 0 else [value]
    with pytest.raises(RuntimeError) as theirs:
        getattr(ref, op)(_their(ref, _VECTOR, x_dtype), _their(ref, value, q_dtype))
    with pytest.raises(RuntimeError) as mine:
        getattr(lucid, op)(_of(_VECTOR, x_dtype), _of(value, q_dtype))
    assert str(mine.value) == str(theirs.value)


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("q", _NOT_A_QUANTILE, ids=repr)
def test_a_sequence_or_any_non_number_q_is_refused_alike(
    ref: ModuleType, op: str, q: object
) -> None:
    # The classes match; the reference's message is its argument parser's boilerplate.
    with pytest.raises(TypeError):
        getattr(ref, op)(_their(ref, _VECTOR, "float32"), q)
    with pytest.raises(TypeError):
        getattr(lucid, op)(_of(_VECTOR, "float32"), q)


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_the_tensor_methods_are_refused_alike(ref: ModuleType, op: str) -> None:
    cases = [
        (TypeError, [0.25], [0.25]),
        (RuntimeError, _their(ref, [[0.25]], "float32"), _of([[0.25]], "float32")),
        (RuntimeError, _their(ref, [0.25], "float64"), _of([0.25], "float64")),
    ]
    for error, theirs_q, mine_q in cases:
        with pytest.raises(error):
            getattr(_their(ref, _VECTOR, "float32"), op)(theirs_q)
        with pytest.raises(error):
            getattr(_of(_VECTOR, "float32"), op)(mine_q)


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("form", ["number", "0-d", "1-d"])
def test_a_number_a_0d_tensor_and_a_1d_tensor_are_answered_alike(
    ref: ModuleType, device: str, op: str, dtype: str, form: str
) -> None:
    _need(device, dtype)
    value = {"number": 0.25, "0-d": 0.75, "1-d": [0.25, 0.5, 0.75]}[form]
    theirs_q = value if form == "number" else _their(ref, value, dtype)
    mine_q = value if form == "number" else _of(value, dtype, device)
    want = getattr(ref, op)(_their(ref, _VECTOR, dtype), theirs_q)
    got = getattr(lucid, op)(_of(_VECTOR, dtype, device), mine_q)
    assert got.dtype == getattr(lucid, dtype)
    assert tuple(got.shape) == tuple(want.shape)
    assert got.tolist() == pytest.approx(want.tolist())


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize(("x_device", "q_device"), [("metal", "cpu"), ("cpu", "metal")])
def test_a_q_tensor_on_another_device_is_refused_alike(
    ref: ModuleType, op: str, x_device: str, q_device: str
) -> None:
    ref_device = {"cpu": "cpu", "metal": "mps"}
    if not (metal_available() and ref.backends.mps.is_available()):
        pytest.skip("both frameworks need their Metal device")
    theirs_x = ref.tensor(_VECTOR, device=ref_device[x_device])
    theirs_q = ref.tensor([0.25], device=ref_device[q_device])
    with pytest.raises(RuntimeError) as theirs:
        getattr(ref, op)(theirs_x, theirs_q)
    with pytest.raises(RuntimeError) as mine:
        getattr(lucid, op)(_of(_VECTOR, "float32", x_device), _of([0.25], "float32", q_device))
    assert str(mine.value) == str(theirs.value)


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize(
    ("x_dtype", "q_dtype"),
    [("bfloat16", "bfloat16"), ("bfloat16", "float32"), ("float32", "bfloat16")],
)
def test_autocast_casts_both_operands_alike(
    ref: ModuleType, op: str, x_dtype: str, q_dtype: str
) -> None:
    with ref.autocast("cpu", dtype=ref.bfloat16):
        want = getattr(ref, op)(_their(ref, _VECTOR, x_dtype), _their(ref, [0.25, 0.75], q_dtype))
    with lucid.amp.autocast("cpu", dtype=lucid.bfloat16):
        got = getattr(lucid, op)(_of(_VECTOR, x_dtype), _of([0.25, 0.75], q_dtype))
    assert str(want.dtype).endswith(str(got.dtype).removeprefix("lucid."))
    assert got.tolist() == pytest.approx(want.tolist())


# ── gradient of q, and the upper sample (LCD-1176) ──────────────────────────────────────────────


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
def test_the_linear_rule_differentiates_q(device: str, op: str) -> None:
    x = _of([3.0, 0.0, 2.0, 7.0], "float32", device)
    q = _of([0.5, 0.0, 1.0], "float32", device)
    q.requires_grad_(True)
    out = getattr(lucid, op)(x, q)
    assert out.tolist() == [2.5, 0.0, 7.0]
    out.sum().backward()
    # Samples 2 and 3 bracket the middle; an end of the range is a sample, where the slope is 0.
    assert q.grad is not None
    assert q.grad.tolist() == [3.0, 0.0, 0.0]


@pytest.mark.parametrize("interpolation", ["lower", "higher", "nearest", "midpoint"])
def test_a_piecewise_constant_rule_leaves_q_grad_none(interpolation: str) -> None:
    x = _of(_VECTOR, "float32")
    x.requires_grad_(True)
    q = _of(0.5, "float32")
    q.requires_grad_(True)
    lucid.quantile(x, q, interpolation=interpolation).backward()
    assert q.grad is None


def test_a_nan_sample_gives_q_no_gradient() -> None:
    x = _of([[1.0, float("nan"), 4.0], [1.0, 2.0, 4.0]], "float32")
    q = _of([0.25, 0.6], "float32")
    q.requires_grad_(True)
    out = lucid.quantile(x, q, 1)
    out.nansum().backward()
    assert q.grad is not None
    assert q.grad.tolist() == pytest.approx([2.0, 4.0])


@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize(
    ("data", "q", "interpolation", "expected"),
    [
        ([0.0, 1.0, 2.0], 0.5, "higher", 1.0),
        ([0.0, 1.0, 2.0], 0.0, "midpoint", 0.0),
        ([0.0, 1.0, float("inf")], 0.5, "linear", 1.0),
        # 7 / 13 is sample 7 in a double and a hair past it in float32, the input's precision.
        (list(map(float, range(14))), 7 / 13, "higher", 8.0),
    ],
)
def test_the_position_is_taken_in_the_inputs_precision(
    op: str, data: list[float], q: float, interpolation: str, expected: float
) -> None:
    out = getattr(lucid, op)(_of(data, "float32"), q, interpolation=interpolation)
    assert out.item() == expected


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "nearest", "midpoint"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_values_and_q_gradient_match_the_reference(
    ref: ModuleType, op: str, interpolation: str, dtype: str
) -> None:
    data = [[3.0, 0.0, 2.0, 7.0, -1.0], [9.0, 4.0, 4.0, 1.0, 5.0]]
    points = [0.0, 0.2, 0.25, 0.3, 0.6, 0.75, 1.0]

    def answer(fw: ModuleType) -> tuple[list[object], object]:
        x = fw.tensor(data, dtype=getattr(fw, dtype))
        q = fw.tensor(points, dtype=getattr(fw, dtype))
        q.requires_grad_(True)
        out = getattr(fw, op)(x, q, 1, interpolation=interpolation)
        if out.requires_grad:
            out.sum().backward()
        return out.tolist(), None if q.grad is None else q.grad.tolist()

    values, grad = answer(lucid)
    expected_values, expected_grad = answer(ref)
    assert values == [pytest.approx(row, abs=1e-5) for row in expected_values]
    assert grad == (None if expected_grad is None else pytest.approx(expected_grad, abs=1e-4))


@pytest.mark.parity
@pytest.mark.parametrize("op", ["quantile", "nanquantile"])
@pytest.mark.parametrize("interpolation", ["linear", "midpoint"])
@pytest.mark.parametrize("q", [0.0, 0.2, 0.25, 0.5, 0.75, 1.0])
def test_an_infinite_sample_mixes_as_the_reference_mixes_it(
    ref: ModuleType, device: str, op: str, interpolation: str, q: float
) -> None:
    inf = float("inf")
    for data in ([1.0, 2.0, inf], [-inf, 1.0, 2.0], [inf], [1.0, inf, inf], [-inf, 0.0, inf]):
        mine = getattr(lucid, op)(_of(data, "float32", device), q, interpolation=interpolation)
        theirs = getattr(ref, op)(_their(ref, data, "float32"), q, interpolation=interpolation)
        assert mine.item() == pytest.approx(theirs.item(), nan_ok=True), data
