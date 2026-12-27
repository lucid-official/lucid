"""An integer argument that arrives as a 0-d tensor or a NumPy integer reads as the number it holds (LCD-1122).

The reference reads ``cov(x, correction=tensor(1, dtype=int8))`` as ``correction=1``.  Lucid
subtracted the tensor from the sample count -- ``200 - int8(1)`` is computed in ``int8``, where 200
wraps to ``-56`` -- and answered 199x too large.  The same shape recurs wherever an op does Python
arithmetic, a comparison or an iteration on a count, length, dim, bin, window size or offset it was
handed: ``bincount(minlength=)``, ``histogramdd(bins=)``, ``slice_scatter``, ``diag_embed``, the
windows and ``stft``, the pooling and convolution arguments, ``local_response_norm``, ``ctc_loss``,
``embedding(padding_idx=)``.  ``lucid._operands._scalar_args._as_int`` reads the number out first and is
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
* the reference has two integer parsers and ``_as_int`` has both: the plain one (an ``int``, a
  NumPy integer scalar, a 0-d integer tensor -- nothing else) is the default, and the size / index
  / list parser (``sized=True``: also a one-element tensor of any shape, an array, an ``__index__``
  object) is the named exception, applied to the parameters the reference declares that way
  (``SIZED`` in the table);
* the same calls on the reference: the value the integer tensor gives, and the refusals the
  reference makes too;
* the inventory in ``_scalar_argument_inventory.py`` names every live ``int`` / ``float`` parameter
  and who answers for it, and is pinned in size, so a new parameter must be added to the table or
  given a reason (the guard on the guard).
"""

from typing import Any

import numpy as np
import pytest

import lucid
from lucid.test.unit.ops._scalar_argument_inventory import (
    LIVE_COUNT,
    OTHER_ANSWERS,
    OUT_OF_ENUMERATION,
    OUT_OF_ENUMERATION_METHODS,
    live_scalar_parameters,
)
from lucid.test.unit.ops._scalar_argument_table import (
    INT8_MAX,
    INT_WIDTHS,
    LENIENT,
    PAIRS,
    REAL_PAIRS,
    SIZED,
    Pair,
    Side,
)

_KINDS_NUMPY = ("np.int8", "np.int64")


def _ids(pairs: tuple[Pair, ...]) -> list[str]:
    return [p.key for p in pairs]


def _values(result: object) -> object:
    """``result`` as plain arrays / lists, whichever library produced it."""
    if hasattr(result, "detach"):
        detached = result.detach().cpu()
        if hasattr(
            detached, "resolve_conj"
        ):  # an inverse transform answers a lazily conjugated view
            detached = detached.resolve_conj()
        return np.asarray(detached.numpy())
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


class _Indexable:
    """An object that is an integer only by ``__index__``: no ``int``, no tensor, no array."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


#: The ways an integer can be spelled that are not a Python ``int``, a NumPy scalar or a 0-d tensor.
_SPELLINGS = {
    "one_element_1d": lambda s, v: s.ints(v, dtype="int32"),
    "one_element_2d": lambda s, v: s.lib.tensor([[v]], dtype=s.lib.int32, **s.kw),
    "array_0d": lambda s, v: np.array(v),
    "index_object": lambda s, v: _Indexable(v),
}
_SIZED_PAIRS = tuple(p for p in PAIRS if p.sized)
_PLAIN_PAIRS = tuple(p for p in PAIRS if p.strict and not p.sized)


class TestSizedParameterReadsOneElementSpellings:
    """A size, an index or an integer list takes a one-element tensor of any shape, an array and an
    ``__index__`` object as the integer it holds (the reference's size / index / list parser)."""

    @pytest.mark.parametrize("spelling", list(_SPELLINGS))
    @pytest.mark.parametrize("pair", _SIZED_PAIRS, ids=_ids(_SIZED_PAIRS))
    def test_matches_python_integer(self, device: str, pair: Pair, spelling: str) -> None:
        side = Side(lucid, device)
        expected = _values(pair.call(side, pair.value))
        got = _values(pair.call(side, _SPELLINGS[spelling](side, pair.value)))
        _same(got, expected, exact=True, random=pair.random)


class TestPlainParameterReadsNothingElse:
    """A dim, a window length, an offset, a ``steps`` is read by the plain integer parser: a
    one-element tensor with dimensions, an array and an ``__index__`` object are refused, where
    ``linspace`` / ``logspace`` once took all three."""

    @pytest.mark.parametrize("spelling", list(_SPELLINGS))
    @pytest.mark.parametrize("pair", _PLAIN_PAIRS, ids=_ids(_PLAIN_PAIRS))
    def test_refused(self, device: str, pair: Pair, spelling: str) -> None:
        side = Side(lucid, device)
        with pytest.raises(TypeError):
            pair.call(side, _SPELLINGS[spelling](side, pair.value))

    @pytest.mark.parametrize("spelling", list(_SPELLINGS))
    @pytest.mark.parametrize("op", ["linspace", "logspace"])
    def test_steps_refuse_them(self, device: str, op: str, spelling: str) -> None:
        side = Side(lucid, device)
        with pytest.raises(TypeError):
            getattr(lucid, op)(0, 1, _SPELLINGS[spelling](side, 5), device=device)

    @pytest.mark.parametrize("op", ["linspace", "logspace"])
    def test_steps_read_a_zero_dim_tensor_and_a_numpy_integer(self, device: str, op: str) -> None:
        side = Side(lucid, device)
        want = getattr(lucid, op)(0, 1, 5, device=device).tolist()
        for steps in (side.scalar(5, "int8"), side.scalar(5, "int64"), np.int8(5), np.int64(5)):
            assert getattr(lucid, op)(0, 1, steps, device=device).tolist() == want

    def test_every_integer_pair_is_one_or_the_other(self) -> None:
        assert not {p.key for p in _SIZED_PAIRS} & {p.key for p in _PLAIN_PAIRS}
        assert {p.key for p in PAIRS if p.strict} | set(LENIENT) == {p.key for p in PAIRS}
        assert {p.key for p in PAIRS if p.sized} == set(SIZED)
        assert set(LENIENT) <= {p.key for p in PAIRS}


_HUGE = 2**70  # beyond a C ``long long``: no tensor extent, index or count can hold it
#: A count, a length or a bound that is one integer: beyond 64 bits it is a ``ValueError``.
_SCALAR_FACTORY_CALLS = {
    "eye": lambda s, v: s.lib.eye(v, **s.kw),
    "linspace": lambda s, v: s.lib.linspace(0, 1, v, **s.kw),
    "logspace": lambda s, v: s.lib.logspace(0, 1, v, **s.kw),
    "randperm": lambda s, v: s.lib.randperm(v, **s.kw),
}
#: A shape: each extent is an element of an integer list, so beyond 64 bits it is a ``TypeError``
#: ("failed to unpack an element of the list"), as the reference reads a size.
_SIZE_LIST_FACTORY_CALLS = {
    "zeros": lambda s, v: s.lib.zeros(v, **s.kw),
    "zeros_tuple": lambda s, v: s.lib.zeros((v, 2), **s.kw),
    "ones": lambda s, v: s.lib.ones((v,), **s.kw),
    "empty": lambda s, v: s.lib.empty((v,), **s.kw),
    "full": lambda s, v: s.lib.full((v,), 1.0, **s.kw),
    "rand": lambda s, v: s.lib.rand((v,), **s.kw),
    "randn": lambda s, v: s.lib.randn((v,), **s.kw),
    "randint": lambda s, v: s.lib.randint(0, 5, (v,), **s.kw),
    "normal": lambda s, v: s.lib.normal(0.0, 1.0, (v,), **s.kw),
    "empty_strided": lambda s, v: s.lib.empty_strided((v,), (1,), **s.kw),
}
_FACTORY_CALLS = {
    **{name: (call, ValueError) for name, call in _SCALAR_FACTORY_CALLS.items()},
    **{name: (call, TypeError) for name, call in _SIZE_LIST_FACTORY_CALLS.items()},
}


class TestIntegerBeyondSixtyFourBits:
    """An integer that does not fit 64 bits is refused, whichever op it reaches: a ``ValueError``
    for one integer, a ``TypeError`` for an element of an integer list (a size, a stride).

    It reached the engine as-is and came back as a binding "incompatible function arguments"
    ``TypeError`` from every factory and every spatial argument alike.
    """

    @pytest.mark.parametrize("name", list(_FACTORY_CALLS))
    def test_factories(self, device: str, name: str) -> None:
        call, error = _FACTORY_CALLS[name]
        with pytest.raises(error, match="unpacking long long"):
            call(Side(lucid, device), _HUGE)

    @pytest.mark.parametrize("pair", _STRICT, ids=_ids(_STRICT))
    def test_every_op_that_reads_an_integer(self, device: str, pair: Pair) -> None:
        error = TypeError if pair.in_list else ValueError
        with pytest.raises(error, match="unpacking long long"):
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
        call, _ = _FACTORY_CALLS[name]
        try:
            call(Side(ref, "cpu"), _HUGE)
        except (ValueError, TypeError) as error:
            with pytest.raises(type(error)):
                call(Side(lucid, "cpu"), _HUGE)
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


class TestConvolutionModulesReadSizes:
    """``nn.Conv2d(1, 2, np.int64(3))``: the module reads its sizes as the functional does."""

    @pytest.mark.parametrize("module", ["Conv1d", "Conv2d", "Conv3d"])
    @pytest.mark.parametrize("kind", ["np.int64", "np.int8", "int8", "int64"])
    def test_every_size_argument(self, module: str, kind: str) -> None:
        side = Side(lucid, "cpu")
        layer = getattr(lucid.nn, module)
        three = _as_kind(side, 3, kind)
        one = _as_kind(side, 1, kind)
        made = layer(1, 2, three, stride=one, padding=one, dilation=one)
        plain = layer(1, 2, 3, stride=1, padding=1, dilation=1)
        for name in ("kernel_size", "stride", "padding", "dilation"):
            assert getattr(made, name) == getattr(plain, name)
        assert made.weight.shape == plain.weight.shape

    @pytest.mark.parametrize("module", ["ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"])
    def test_transposed_output_padding(self, module: str) -> None:
        made = getattr(lucid.nn, module)(
            1, 2, np.int64(3), stride=np.int8(2), output_padding=np.int8(1)
        )
        assert made.stride == getattr(lucid.nn, module)(1, 2, 3, stride=2, output_padding=1).stride

    @pytest.mark.parametrize("bad", [True, 1.5, np.float32(3.0)])
    def test_refuses_what_is_not_an_integer(self, bad: Any) -> None:
        with pytest.raises(TypeError):
            lucid.nn.Conv2d(1, 2, bad)

    def test_a_one_element_kernel_is_still_not_spread(self) -> None:
        with pytest.raises(ValueError, match="kernel_size"):
            lucid.nn.Conv2d(1, 2, (3,))
        assert lucid.nn.Conv2d(1, 2, 3, stride=(2,)).stride == (2, 2)

    def test_beyond_sixty_four_bits(self) -> None:
        with pytest.raises(TypeError, match="unpacking long long"):
            lucid.nn.Conv2d(1, 2, (2**70, 3))
        with pytest.raises(ValueError, match="unpacking long long"):
            lucid.nn.Conv2d(1, 2, 2**70)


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


#: What the reference raises for an argument it refuses: a binding ``TypeError`` or ``ValueError``,
#: a ``RuntimeError`` / ``IndexError`` from a check, an ``AssertionError`` from a Python-level one
#: (``multi_head_attention_forward``).
_REFERENCE_REFUSALS = (TypeError, ValueError, RuntimeError, IndexError, AssertionError)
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
        except _REFERENCE_REFUSALS:  # the reference's class varies
            with pytest.raises(TypeError):
                pair.call(mine, _REFUSED[kind](mine, pair.value))
        else:
            pytest.skip("the reference takes this one")


#: Parameters where Lucid reads a one-element tensor with dimensions although the reference's parser
#: for *that* parameter refuses it.  The reference has no one rule: ``sum(dim=)`` takes such a tensor
#: and ``prod(dim=)`` refuses it, ``narrow(start=)`` refuses what ``narrow(length=)`` takes.  Lucid
#: reads one family through one reader, so it takes the superset; the list is pinned so the
#: superset cannot grow unnoticed, and the other direction -- the reference reads it, Lucid refuses
#: -- has no exception at all.
_TENSOR_SUPERSET = frozenset(
    {
        "F.cosine_similarity:dim",
        "F.embedding_bag:padding_idx",
        "F.fold:kernel_size",
        "F.lp_pool2d:kernel_size",
        "F.max_unpool1d:kernel_size",
        "F.multi_margin_loss:p",
        "F.unfold:kernel_size",
        "F.unfold:stride",
        "linalg.tensorinv:ind",
        "lucid.all:dim",
        "lucid.any:dim",
        "lucid.count_nonzero:dim",
        "lucid.dsplit:indices_or_sections",
        "lucid.gradient:dim",
        "lucid.hsplit:indices_or_sections",
        "lucid.moveaxis:destination",
        "lucid.moveaxis:source",
        "lucid.movedim:destination",
        "lucid.movedim:source",
        "lucid.narrow:start",
        "lucid.prod:dim",
        "lucid.squeeze:dim",
        "lucid.tensor_split:indices_or_sections",
        "lucid.vsplit:indices_or_sections",
    }
)
#: The same for a NumPy array and an ``__index__`` object, which the reference reads only for a
#: size / index / list that is not one of these (a convolution's or a reduction's list refuses
#: them, and takes the tensor).
_ARRAY_SUPERSET = _TENSOR_SUPERSET | frozenset(
    {
        "F.avg_pool1d:kernel_size",
        "F.avg_pool2d:kernel_size",
        "F.avg_pool3d:kernel_size",
        "F.conv1d:dilation",
        "F.conv1d:padding",
        "F.conv1d:stride",
        "F.conv2d:stride",
        "F.conv3d:stride",
        "F.conv_transpose1d:output_padding",
        "F.conv_transpose2d:stride",
        "F.embedding:padding_idx",
        "F.local_response_norm:size",
        "F.lp_pool1d:kernel_size",
        "F.max_pool1d:dilation",
        "F.max_pool1d:kernel_size",
        "F.max_pool1d:padding",
        "F.max_pool1d:stride",
        "F.max_pool1d_with_indices:kernel_size",
        "F.max_pool2d:kernel_size",
        "F.max_pool3d:stride",
        "F.multi_head_attention_forward:embed_dim_to_check",
        "F.multi_head_attention_forward:num_heads",
        "fft.fftshift:dim",
        "fft.ifftshift:dim",
        "linalg.norm:dim",
        "linalg.vector_norm:dim",
        "lucid.amax:dim",
        "lucid.amin:dim",
        "lucid.logsumexp:dim",
        "lucid.mean:dim",
        "lucid.nanmean:dim",
        "lucid.nansum:dim",
        "lucid.roll:dims",
        "lucid.roll:shifts",
        "lucid.split:split_size_or_sections",
        "lucid.sum:dim",
        "lucid.tensordot:dims",
        "nn.init.dirac_:groups",
    }
)
_SUPERSET = {
    "one_element_1d": _TENSOR_SUPERSET,
    "one_element_2d": _TENSOR_SUPERSET,
    "array_0d": _ARRAY_SUPERSET,
    "index_object": _ARRAY_SUPERSET,
}


#: Where a ``bool`` tensor is refused with the other kind of error than the reference's: the
#: superset parameters (Lucid reads them with the size / index parser the reference reads them
#: with only for some of the family) and the windows and the attention width, whose refusal the
#: reference raises from its own arithmetic, not from argument parsing.
_BOOL_TENSOR_ERROR_EXEMPT = _TENSOR_SUPERSET | frozenset(
    {
        "F.multi_head_attention_forward:embed_dim_to_check",
        "signal.windows.cosine:M",
        "signal.windows.exponential:M",
        "signal.windows.gaussian:M",
    }
)


def _accepts(side: Side, pair: Pair, spelling: str) -> bool:
    try:
        pair.call(side, _SPELLINGS[spelling](side, pair.value))
    except _REFERENCE_REFUSALS:  # whichever refusal: only accepted-or-not is compared
        return False
    return True


@pytest.mark.parity
class TestSpellingsAgainstReference:
    """What the reference reads as an integer of a one-element tensor, an array or an ``__index__``
    object, Lucid reads too; what the reference refuses, Lucid refuses -- but for the pinned
    supersets above."""

    @pytest.mark.parametrize("spelling", list(_SPELLINGS))
    @pytest.mark.parametrize("pair", _ON_REFERENCE, ids=_ids(_ON_REFERENCE))
    def test_same_acceptance(self, ref: object, pair: Pair, spelling: str) -> None:
        mine, theirs = Side(lucid, "cpu"), Side(ref, "cpu")
        if _accepts(theirs, pair, spelling):
            assert _accepts(mine, pair, spelling), "the reference reads it, Lucid refuses"
        elif _accepts(mine, pair, spelling):
            assert pair.key in _SUPERSET[spelling], "Lucid reads it, the reference refuses"

    @pytest.mark.parametrize("pair", _REFERENCE_STRICT, ids=_ids(_REFERENCE_STRICT))
    def test_bool_tensor_is_refused_with_the_same_kind_of_error(
        self, ref: object, pair: Pair
    ) -> None:
        """A ``bool`` tensor is a ``TypeError`` to the reference's plain parser (a ``dim``) and a
        ``RuntimeError`` to its size / index parser (a ``topk`` ``k``, a ``select`` index): one
        error class per parser, so Lucid's ``sized`` flag also decides this one."""
        mine, theirs = Side(lucid, "cpu"), Side(ref, "cpu")
        try:
            pair.call(theirs, theirs.scalar(True, "bool"))
        except _REFERENCE_REFUSALS as refusal:
            want = TypeError if isinstance(refusal, TypeError) else RuntimeError
        else:
            pytest.skip("the reference reads a bool tensor here")
        if pair.key in _BOOL_TENSOR_ERROR_EXEMPT:
            pytest.skip("pinned: Lucid reads the superset, or the reference refuses off its parser")
        with pytest.raises(want):
            pair.call(mine, mine.scalar(True, "bool"))

    @pytest.mark.parametrize("key", sorted(_ARRAY_SUPERSET))
    def test_every_superset_entry_is_still_one(self, ref: object, key: str) -> None:
        """A parameter left on the list that now matches the reference would hide a regression."""
        pair = next(p for p in PAIRS if p.key == key)
        mine, theirs = Side(lucid, "cpu"), Side(ref, "cpu")
        assert any(
            _accepts(mine, pair, spelling) and not _accepts(theirs, pair, spelling)
            for spelling in _SPELLINGS
        ), f"{key} no longer differs from the reference: drop it from the superset"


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


def _method_twins() -> list[tuple[str, Pair, str]]:
    """``(Tensor.cumsum_:dim, the pair of lucid.cumsum:dim, "_")`` for every live tensor-method
    parameter whose free function has a pair: the method is the op's other entry point, so it is
    held to the same table (the in-place twin by its name without the trailing underscore)."""
    by_key = {p.key: p for p in (*PAIRS, *REAL_PAIRS)}
    twins: list[tuple[str, Pair, str]] = []
    for key in sorted({*_LIVE, *OUT_OF_ENUMERATION_METHODS}):
        if not key.startswith("Tensor."):
            continue
        name, param = key.removeprefix("Tensor.").split(":")
        for free, suffix in ((name, ""), (name.removesuffix("_"), "_")):
            pair = by_key.get(f"lucid.{free}:{param}")
            if pair is not None and (suffix == "" or name.endswith("_")):
                twins.append((key, pair, suffix))
                break
    return twins


_METHOD_TWINS = _method_twins()
_METHOD_ID = [key for key, _, _ in _METHOD_TWINS]
_METHOD_KEYS = set(_METHOD_ID)


def _method_side(device: str, suffix: str) -> Side:
    return Side(lucid, device, method=suffix)


class TestTensorMethodsAreTheSameEntryPoint:
    """``x.sum(dim=1)`` reads ``dim`` exactly as ``lucid.sum(x, dim=1)`` does -- and so does the
    in-place twin ``x.cumsum_(dim=1)`` -- for every tensor-method parameter whose free function is in
    the table: the table is run again with the op spelled as a method."""

    @pytest.mark.parametrize("kind", ["np.int64", "int8", "int64"])
    @pytest.mark.parametrize("twin", _METHOD_TWINS, ids=_METHOD_ID)
    def test_reads_the_number_it_holds(
        self, device: str, twin: tuple[str, Pair, str], kind: str
    ) -> None:
        _, pair, suffix = twin
        if pair in REAL_PAIRS or (pair.cpu_only and device != "cpu"):
            pytest.skip("integer pairs only (reals are held by the real table)")
        side = _method_side(device, suffix)
        expected = _values(pair.call(Side(lucid, device), pair.value))
        got = _values(pair.call(side, _as_kind(side, pair.value, kind)))
        assert side.lib.used, "the call never went through a tensor method"
        _same(got, expected, exact=True, random=pair.random)

    @pytest.mark.parametrize("kind", list(_REFUSED))
    @pytest.mark.parametrize("twin", _METHOD_TWINS, ids=_METHOD_ID)
    def test_refuses_what_the_function_refuses(
        self, device: str, twin: tuple[str, Pair, str], kind: str
    ) -> None:
        _, pair, suffix = twin
        if pair in REAL_PAIRS or not pair.strict:
            pytest.skip("a lenient or real argument: held by its own pair")
        side = _method_side(device, suffix)
        with pytest.raises(TypeError):
            pair.call(side, _REFUSED[kind](side, pair.value))

    @pytest.mark.parametrize("spelling", list(_SPELLINGS))
    @pytest.mark.parametrize("twin", _METHOD_TWINS, ids=_METHOD_ID)
    def test_reads_the_same_spellings(
        self, device: str, twin: tuple[str, Pair, str], spelling: str
    ) -> None:
        _, pair, suffix = twin
        if pair in REAL_PAIRS or not pair.strict:
            pytest.skip("a lenient or real argument: held by its own pair")
        side = _method_side(device, suffix)
        arg = _SPELLINGS[spelling](side, pair.value)
        if pair.sized:
            _same(
                _values(pair.call(side, arg)),
                _values(pair.call(Side(lucid, device), pair.value)),
                exact=True,
                random=pair.random,
            )
        else:
            with pytest.raises(TypeError):
                pair.call(side, arg)

    def test_the_method_run_is_not_empty(self) -> None:
        assert len(_METHOD_TWINS) >= 70


class TestInventoryIsComplete:
    """The guard on the guard: every live integer / real parameter has an answer, and the count is
    pinned, so a new public op with such a parameter cannot slip in unexamined."""

    @pytest.mark.parametrize("key", _LIVE)
    def test_every_live_parameter_is_answered_for(self, key: str) -> None:
        """One test per public parameter: a new one shows up as a new failing test."""
        assert key in _IN_TABLE | _LISTED | _METHOD_KEYS, (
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

    def test_out_of_enumeration_methods_have_a_pair_to_run(self) -> None:
        assert set(OUT_OF_ENUMERATION_METHODS) <= _METHOD_KEYS
        assert not set(OUT_OF_ENUMERATION_METHODS) & set(
            _LIVE
        ), "now enumerated: drop it from OUT_OF_ENUMERATION_METHODS"

    def test_size_is_pinned(self) -> None:
        assert len(_LIVE) == LIVE_COUNT

    @pytest.mark.parametrize(
        "key", sorted(OTHER_ANSWERS["alias"][1]), ids=lambda key: key.removeprefix("nn.")
    )
    def test_aliases_are_the_function_they_name(self, key: str) -> None:
        namespace, name = key.removeprefix("nn.").split(":")[0].split(".")
        owner = {"init": lucid.nn.init, "utils": lucid.nn.utils}[namespace]
        assert getattr(owner, name) is getattr(owner, f"{name}_")

    def test_every_reason_is_used(self) -> None:
        for reason, (why, keys) in OTHER_ANSWERS.items():
            assert why and keys, reason
