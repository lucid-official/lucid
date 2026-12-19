"""An integer argument that arrives as a 0-d tensor or a NumPy integer reads as the number it holds (LCD-1122).

The reference reads ``cov(x, correction=tensor(1, dtype=int8))`` as ``correction=1``.  Lucid
subtracted the tensor from the sample count -- ``200 - int8(1)`` is computed in ``int8``, where 200
wraps to ``-56`` -- and answered 199x too large.  The same shape recurs wherever an op does Python
arithmetic, a comparison or an iteration on a count, length, dim, bin, window size or offset it was
handed: ``bincount(minlength=)``, ``histogramdd(bins=)``, ``slice_scatter``, ``diag_embed``, the
windows and ``stft``, the pooling and convolution arguments, ``local_response_norm``, ``ctc_loss``,
``embedding(padding_idx=)``.  ``lucid._scalar_args._as_int`` reads the number out first and is
the one owner of the rule (an integer, a NumPy integer or a one-element integer tensor passes; a
bool, a float, a float tensor and a many-element tensor are refused); the shared owners
(``_dims._wrap_dim``, ``_spatial_args._ntuple``, ``_index_checks._padding_row``) apply it for the
ops that route through them.

The table behind these tests is ``_scalar_argument_table.py``: every public op with such an argument,
one :class:`Pair` each, sized so that a wrapped value changes the answer.  The tests are grouped by
what they hold:

* an integer tensor of any width, and a NumPy integer, give the answer of the Python integer
  (on every device);
* an op that reads its argument through ``_as_int`` refuses a bool, a float, a float tensor and a
  many-element tensor with ``TypeError``, and a bool tensor with an error;
* the same calls on the reference: the value the integer tensor gives, and the refusals the
  reference makes too;
* the inventory in ``_scalar_argument_inventory.py`` names every live ``int`` / ``float`` parameter
  and who answers for it, and is pinned in size, so a new parameter must be added to the table or
  given a reason (the guard on the guard).
"""

import numpy as np
import pytest

import lucid
from lucid.test.unit.ops._scalar_argument_inventory import (
    LIVE_COUNT,
    OTHER_ANSWERS,
    OUT_OF_ENUMERATION,
    live_scalar_parameters,
)
from lucid.test.unit.ops._scalar_argument_table import (
    INT8_MAX,
    INT_WIDTHS,
    PAIRS,
    REAL_PAIRS,
    Pair,
    Side,
)

_KINDS_NUMPY = ("np.int8", "np.int64")


def _ids(pairs: tuple[Pair, ...]) -> list[str]:
    return [p.key for p in pairs]


def _values(result: object) -> object:
    """``result`` as plain arrays / lists, whichever library produced it."""
    if hasattr(result, "detach"):
        return np.asarray(result.detach().cpu().numpy())
    if hasattr(result, "numpy"):
        return np.asarray(result.numpy())
    if isinstance(result, (tuple, list)):
        return [_values(r) for r in result]
    return result


def _same(a: object, b: object, *, exact: bool, random: bool = False) -> None:
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y, exact=exact, random=random)
        return
    assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
    assert a.shape == b.shape and a.dtype == b.dtype
    if random:
        return
    if exact and a.dtype.kind in "biu":
        np.testing.assert_array_equal(a, b)
    else:
        # The same call twice may differ in the last ulp (a parallel reduction); a wrapped or
        # misread integer changes the answer by far more.
        scale = float(np.nanmax(np.abs(b))) if b.size else 0.0
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5 * scale, equal_nan=True)


def _as_kind(side: Side, value: int, kind: str) -> object:
    if kind == "py":
        return value
    if kind.startswith("np."):
        return getattr(np, kind[3:])(value)
    return side.scalar(value, kind)


class TestIntegerTensorReadsAsInteger:
    """The answer for an integer in a tensor or a NumPy scalar is the answer for the Python integer."""

    @pytest.mark.parametrize("kind", [*_KINDS_NUMPY, *INT_WIDTHS])
    @pytest.mark.parametrize("pair", PAIRS, ids=_ids(PAIRS))
    def test_matches_python_integer(self, device: str, pair: Pair, kind: str) -> None:
        if pair.cpu_only and device != "cpu":
            pytest.skip("no Metal kernel for this op")
        assert pair.value <= INT8_MAX
        side = Side(lucid, device)
        expected = _values(pair.call(side, pair.value))
        got = _values(pair.call(side, _as_kind(side, pair.value, kind)))
        _same(got, expected, exact=True, random=pair.random)


_STRICT = tuple(p for p in PAIRS if p.strict)
_REFUSED = {
    "py_bool": lambda s, v: True,
    "py_float": lambda s, v: float(v),
    "float_0d": lambda s, v: s.scalar(float(v), "float32"),
    "two_elements": lambda s, v: s.ints(v, v),
}


class TestRefusesNonIntegers:
    """An argument read through ``_as_int`` takes an integer and nothing else."""

    @pytest.mark.parametrize("kind", list(_REFUSED))
    @pytest.mark.parametrize("pair", _STRICT, ids=_ids(_STRICT))
    def test_refused(self, device: str, pair: Pair, kind: str) -> None:
        side = Side(lucid, device)
        with pytest.raises(TypeError):
            pair.call(side, _REFUSED[kind](side, pair.value))

    @pytest.mark.parametrize("pair", _STRICT, ids=_ids(_STRICT))
    def test_bool_tensor_refused(self, device: str, pair: Pair) -> None:
        side = Side(lucid, device)
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            pair.call(side, side.scalar(True, "bool"))


_HUGE = 2**70  # beyond a C ``long long``: no tensor extent, index or count can hold it
_FACTORY_CALLS = {
    "eye": lambda s, v: s.lib.eye(v, **s.kw),
    "zeros": lambda s, v: s.lib.zeros(v, **s.kw),
    "zeros_tuple": lambda s, v: s.lib.zeros((v, 2), **s.kw),
    "full": lambda s, v: s.lib.full((v,), 1.0, **s.kw),
    "linspace": lambda s, v: s.lib.linspace(0, 1, v, **s.kw),
    "logspace": lambda s, v: s.lib.logspace(0, 1, v, **s.kw),
    "randperm": lambda s, v: s.lib.randperm(v, **s.kw),
}


class TestIntegerBeyondSixtyFourBits:
    """An integer that does not fit 64 bits is a ``ValueError``, whichever op it reaches.

    It reached the engine as-is and came back as a binding "incompatible function arguments"
    ``TypeError`` -- the class an argument of the wrong *kind* gets -- from every factory and
    every spatial argument alike.
    """

    @pytest.mark.parametrize("name", list(_FACTORY_CALLS))
    def test_factories(self, device: str, name: str) -> None:
        with pytest.raises(ValueError, match="unpacking long long"):
            _FACTORY_CALLS[name](Side(lucid, device), _HUGE)

    @pytest.mark.parametrize("pair", _STRICT, ids=_ids(_STRICT))
    def test_every_op_that_reads_an_integer(self, device: str, pair: Pair) -> None:
        with pytest.raises(ValueError, match="unpacking long long"):
            pair.call(Side(lucid, device), _HUGE)

    @pytest.mark.parametrize("edge", [2**63, -(2**63) - 1])
    def test_the_range_is_that_of_a_signed_64_bit_integer(self, edge: int) -> None:
        with pytest.raises(ValueError, match="unpacking long long"):
            lucid.eye(edge)
        # The extremes themselves are in range: refused for being sizes, not for being wide.
        for inside in (2**63 - 1, -(2**63)):
            with pytest.raises(Exception) as caught:
                lucid.eye(inside)
            assert "unpacking long long" not in str(caught.value)

    @pytest.mark.parametrize("name", list(_FACTORY_CALLS))
    @pytest.mark.parity
    def test_factories_against_reference(self, ref: object, name: str) -> None:
        theirs = Side(ref, "cpu")
        try:
            _FACTORY_CALLS[name](theirs, _HUGE)
        except ValueError:
            with pytest.raises(ValueError):
                _FACTORY_CALLS[name](Side(lucid, "cpu"), _HUGE)
        except (TypeError, OverflowError, RuntimeError):
            pytest.skip("the reference answers this one with another class")
        else:
            pytest.fail("the reference accepted an integer beyond 64 bits")


class TestOffsetOfAMatrixItBuilds:
    """``diag(vector, offset)`` builds an ``n + |offset|`` square: the sum was formed in the
    width of an ``int8`` offset tensor, where 200 wraps to a negative size."""

    @pytest.mark.parametrize("kind", ["int8", "int16", "int32", "int64"])
    def test_diag_of_a_vector(self, device: str, kind: str) -> None:
        side = Side(lucid, device)
        vector = lucid.arange(200.0, device=device)
        out = lucid.diag(vector, side.scalar(1, kind))
        assert out.shape == (201, 201)
        assert out.tolist() == lucid.diag(vector, 1).tolist()

    @pytest.mark.parametrize("op", ["diag", "diagflat", "diag_embed"])
    def test_every_builder(self, device: str, op: str) -> None:
        side = Side(lucid, device)
        vector = lucid.arange(200.0, device=device)
        out = getattr(lucid, op)(vector, side.scalar(1, "int8"))
        assert out.shape == (201, 201)


_REAL_KINDS = ("np.float32", "np.float64", "float16", "bfloat16", "float32", "float64")
_REAL_STRICT = tuple(p for p in REAL_PAIRS if p.strict)


class TestRealTensorReadsAsNumber:
    """A real argument in a 0-d tensor of any dtype, or a NumPy scalar, is the number it holds.

    A threshold, a margin, an order or a spacing is checked and then used in arithmetic: an
    ``int8`` tensor in ``x - delta`` wraps, and a ``float16`` one rounds the result; a check that
    only knows ``int`` and ``float`` refuses the tensor outright.
    """

    @pytest.mark.parametrize("kind", [*_REAL_KINDS, "int8", "int64"])
    @pytest.mark.parametrize("pair", REAL_PAIRS, ids=_ids(REAL_PAIRS))
    def test_matches_python_number(self, device: str, pair: Pair, kind: str) -> None:
        if kind == "float64" and device != "cpu":
            pytest.skip("Metal holds no float64")
        if kind.startswith("int") and not float(pair.value).is_integer():
            pytest.skip("the integer dtypes hold only whole numbers")
        side = Side(lucid, device)
        arg = (
            getattr(np, kind[3:])(pair.value)
            if kind.startswith("np.")
            else side.scalar(pair.value, kind)
        )
        expected = _values(pair.call(side, pair.value))
        got = _values(pair.call(side, arg))
        _same(got, expected, exact=True, random=pair.random)

    @pytest.mark.parametrize("pair", _REAL_STRICT, ids=_ids(_REAL_STRICT))
    def test_many_element_tensor_refused(self, device: str, pair: Pair) -> None:
        side = Side(lucid, device)
        with pytest.raises(TypeError):
            pair.call(side, side.vector([pair.value, pair.value]))


_ON_REFERENCE = tuple(p for p in PAIRS if p.ref)
_REFERENCE_STRICT = tuple(p for p in _STRICT if p.ref)


@pytest.mark.parity
class TestAgainstReference:
    """The reference's answer for the integer is the answer for the tensor, and what it refuses
    Lucid refuses."""

    @pytest.mark.parametrize("kind", ["py", "int8", "int64"])
    @pytest.mark.parametrize("pair", _ON_REFERENCE, ids=_ids(_ON_REFERENCE))
    def test_value_matches(self, ref: object, pair: Pair, kind: str) -> None:
        mine, theirs = Side(lucid, "cpu"), Side(ref, "cpu")
        got = _values(pair.call(mine, _as_kind(mine, pair.value, kind)))
        want = _values(pair.call(theirs, pair.value))
        _same(got, want, exact=False, random=pair.random)

    @pytest.mark.parametrize("kind", list(_REFUSED))
    @pytest.mark.parametrize("pair", _REFERENCE_STRICT, ids=_ids(_REFERENCE_STRICT))
    def test_refusal_matches(self, ref: object, pair: Pair, kind: str) -> None:
        mine, theirs = Side(lucid, "cpu"), Side(ref, "cpu")
        try:
            pair.call(theirs, _REFUSED[kind](theirs, pair.value))
        except (TypeError, ValueError, RuntimeError, IndexError):  # the reference's class varies
            with pytest.raises(TypeError):
                pair.call(mine, _REFUSED[kind](mine, pair.value))
        else:
            pytest.skip("the reference takes this one")


_REAL_ON_REFERENCE = tuple(p for p in REAL_PAIRS if p.ref)


@pytest.mark.parity
class TestRealAgainstReference:
    """The reference's answer for the number is the answer for a 0-d tensor holding it."""

    @pytest.mark.parametrize("kind", ["float32", "float16", "int64"])
    @pytest.mark.parametrize("pair", _REAL_ON_REFERENCE, ids=_ids(_REAL_ON_REFERENCE))
    def test_value_matches(self, ref: object, pair: Pair, kind: str) -> None:
        if kind.startswith("int") and not float(pair.value).is_integer():
            pytest.skip("the integer dtypes hold only whole numbers")
        mine, theirs = Side(lucid, "cpu"), Side(ref, "cpu")
        got = _values(pair.call(mine, mine.scalar(pair.value, kind)))
        want = _values(pair.call(theirs, pair.value))
        _same(got, want, exact=False, random=pair.random)


_LIVE = sorted(live_scalar_parameters())
_IN_TABLE = {p.key for p in (*PAIRS, *REAL_PAIRS)}
_LISTED = {key for _, keys in OTHER_ANSWERS.values() for key in keys}


class TestInventoryIsComplete:
    """The guard on the guard: every live integer / real parameter has an answer, and the count is
    pinned, so a new public op with such a parameter cannot slip in unexamined."""

    @pytest.mark.parametrize("key", _LIVE)
    def test_every_live_parameter_is_answered_for(self, key: str) -> None:
        """One test per public parameter: a new one shows up as a new failing test."""
        assert key in _IN_TABLE | _LISTED, (
            f"{key} has no pair in _scalar_argument_table.py and no reason in "
            "_scalar_argument_inventory.py"
        )

    def test_nothing_answered_for_is_gone(self) -> None:
        stale = sorted((_IN_TABLE | _LISTED) - set(_LIVE) - set(OUT_OF_ENUMERATION))
        assert not stale, f"table / inventory entries that name no live parameter: {stale}"

    def test_a_parameter_has_one_answer(self) -> None:
        everything = [
            *(p.key for p in (*PAIRS, *REAL_PAIRS)),
            *(k for _, ks in OTHER_ANSWERS.values() for k in ks),
        ]
        duplicated = sorted({k for k in everything if everything.count(k) > 1})
        assert not duplicated, f"answered for twice: {duplicated}"

    def test_out_of_enumeration_keys_exist(self) -> None:
        assert set(OUT_OF_ENUMERATION) <= _IN_TABLE
        assert not set(OUT_OF_ENUMERATION) & set(
            _LIVE
        ), "now enumerated: drop it from OUT_OF_ENUMERATION"

    def test_size_is_pinned(self) -> None:
        assert len(_LIVE) == LIVE_COUNT

    def test_every_reason_is_used(self) -> None:
        for reason, (why, keys) in OTHER_ANSWERS.items():
            assert why and keys, reason
