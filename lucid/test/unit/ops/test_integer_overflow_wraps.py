"""Integer arithmetic wraps modulo ``2**width`` where the dtype ends, and C++ defines it (LCD-1123).

An integer tensor wraps at its width: int32 ``INT_MAX + 1`` is ``INT_MIN``, as the reference
framework answers.  In C++ only the unsigned types wrap.  A signed ``+``, ``-``, ``*`` or unary
``-`` that leaves the range, ``abs(INT_MIN)`` and ``INT_MIN / -1`` are undefined behaviour, so a
kernel written with the plain operator is right only by the accident of the instruction the
compiler picks -- and UBSan, which the nightly native job runs this tree under, stops the process
at the first one (``vadd_i32`` on an integer ``addmm``, run 50330667679).

``core/WrappingArith.h`` is the one owner of the rule and every CPU integer kernel that can leave
its dtype's range calls it.  This drives each of those ops over the edges of every integer width
-- ``MAX + 1``, ``MIN - 1``, ``MIN * -1``, ``MIN * MIN``, ``abs(MIN)``, ``MIN // -1`` -- so a
sanitized run reaches every site, and a release run sees the value.  Two oracles, because the
sanitizer job does not always have the reference framework installed: exact Python integers
reduced modulo the width of the result dtype (always on), and the reference framework itself
(``parity``, skipped when it is missing).

An op is listed once, for the dtype family the engine runs it at:

* elementwise ``add`` / ``sub`` / ``mul`` / ``neg`` / ``abs`` / ``square`` / ``pow`` /
  ``floor_divide`` / ``remainder``, and the operators against a Python int, at each of int8,
  int16, int32 and int64 (the narrow ones widen to int32 inside the CPU kernel and narrow back);
* ``sum`` / ``prod`` / ``cumsum`` / ``cumprod``, which the engine runs in int64, and ``trace`` and
  ``scatter_add``, which keep the dtype of their operand;
* ``addmm``, whose add is the one the sanitizer job found.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import pytest

import lucid
from lucid.test._fixtures.devices import device_dtype_params

type Nested = int | list[Nested]

_INT_DTYPES = [lucid.int8, lucid.int16, lucid.int32, lucid.int64]
_BITS = {lucid.int8: 8, lucid.int16: 16, lucid.int32: 32, lucid.int64: 64}


def _wrap(value: int, bits: int) -> int:
    """``value`` as a two's-complement integer of ``bits`` bits."""
    half = 1 << (bits - 1)
    return ((value + half) % (1 << bits)) - half


def _wrap_all(x: Nested, bits: int) -> Nested:
    if isinstance(x, int):
        return _wrap(x, bits)
    return [_wrap_all(e, bits) for e in x]


def _edges(bits: int) -> list[int]:
    """The values around both ends of a ``bits``-bit integer and around zero."""
    hi = (1 << (bits - 1)) - 1
    lo = -(1 << (bits - 1))
    return [lo, lo + 1, -1, 0, 1, hi - 1, hi, hi // 2 + 1]


def _pairs(xs: list[int], ys: list[int]) -> tuple[list[int], list[int]]:
    """Every ``(x, y)``: ``x`` repeated along ``ys`` and ``ys`` tiled along ``xs``."""
    return [x for x in xs for _ in ys], [y for _ in xs for y in ys]


def _dtype_name(dtype: lucid.dtype) -> str:
    return str(dtype).split(".")[-1]


def _lucid_tensor(values: Nested, dtype: lucid.dtype, device: str) -> lucid.Tensor:
    return lucid.tensor(values, dtype=dtype, device=device)


@dataclass(frozen=True)
class _Case:
    """One op over one dtype's edges.

    ``operands`` builds the Python-integer operands from the width; ``call`` is the op, written
    against a framework module so the same line runs on Lucid and on the reference; ``exact`` is
    the answer in unbounded Python integers, which ``_wrap_all`` reduces to the result's width.
    """

    name: str
    operands: Callable[[int], tuple[Nested, ...]]
    call: Callable[..., Any]
    exact: Callable[..., Nested]


def _binary(
    name: str, op: Callable[[ModuleType, Any, Any], Any], exact: Callable[[int, int], int]
) -> _Case:
    return _Case(
        name,
        lambda bits: _pairs(_edges(bits), _edges(bits)),
        op,
        lambda a, b: [exact(x, y) for x, y in zip(a, b, strict=True)],
    )


def _divisions(
    name: str, op: Callable[[ModuleType, Any, Any], Any], exact: Callable[[int, int], int]
) -> _Case:
    """A division by zero has no answer (the op refuses it), so no divisor here is zero."""

    def operands(bits: int) -> tuple[Nested, ...]:
        return _pairs(_edges(bits), [y for y in _edges(bits) if y != 0])

    return _Case(name, operands, op, lambda a, b: [exact(x, y) for x, y in zip(a, b, strict=True)])


def _unary(name: str, op: Callable[[ModuleType, Any], Any], exact: Callable[[int], int]) -> _Case:
    return _Case(name, lambda bits: (_edges(bits),), op, lambda a: [exact(x) for x in a])


def _nonzero_edges(bits: int) -> list[int]:
    """``_edges`` without the zero a running product would never leave."""
    return [x for x in _edges(bits) if x != 0]


def _product(values: list[int]) -> int:
    out = 1
    for v in values:
        out *= v
    return out


def _accumulate(values: list[int], f: Callable[[int, int], int]) -> list[int]:
    out = [values[0]]
    for v in values[1:]:
        out.append(f(out[-1], v))
    return out


# Exponents the integer ``pow`` runs by squaring; ``64`` overflows every width several times over.
_EXPONENTS = [0, 1, 2, 3, 5, 7, 31, 64]


def _diagonal(values: list[int]) -> list[list[int]]:
    return [[v if i == j else 0 for j in range(len(values))] for i, v in enumerate(values)]


def _scalar(name: str, op: Callable[[Any], Any], exact: Callable[[int], int]) -> _Case:
    """An operator against a Python int, which the engine takes as a tensor of the operand's dtype."""
    return _Case(
        name, lambda bits: (_edges(bits),), lambda m, a: op(a), lambda a: [exact(x) for x in a]
    )


_CASES = [
    _binary("add", lambda m, a, b: m.add(a, b), lambda x, y: x + y),
    _binary("sub", lambda m, a, b: m.sub(a, b), lambda x, y: x - y),
    _binary("mul", lambda m, a, b: m.mul(a, b), lambda x, y: x * y),
    _unary("neg", lambda m, a: m.neg(a), lambda x: -x),
    _unary("abs", lambda m, a: m.abs(a), abs),
    _unary("square", lambda m, a: m.square(a), lambda x: x * x),
    _Case(
        "pow",
        lambda bits: _pairs(_edges(bits), _EXPONENTS),
        lambda m, a, b: m.pow(a, b),
        lambda a, b: [x**y for x, y in zip(a, b, strict=True)],
    ),
    _scalar("add_scalar", lambda a: a + 1, lambda x: x + 1),
    _scalar("sub_scalar", lambda a: a - 1, lambda x: x - 1),
    _scalar("rsub_scalar", lambda a: 1 - a, lambda x: 1 - x),
    _scalar("mul_scalar", lambda a: a * -1, lambda x: x * -1),
    _scalar("pow_scalar", lambda a: a**3, lambda x: x**3),
    _divisions("floor_divide", lambda m, a, b: m.floor_divide(a, b), lambda x, y: x // y),
    _divisions("remainder", lambda m, a, b: m.remainder(a, b), lambda x, y: x % y),
    _Case("sum", lambda bits: (_edges(bits),), lambda m, a: m.sum(a), lambda a: sum(a)),
    _Case(
        "prod", lambda bits: (_nonzero_edges(bits),), lambda m, a: m.prod(a), lambda a: _product(a)
    ),
    _Case(
        "cumsum",
        lambda bits: (_edges(bits),),
        lambda m, a: m.cumsum(a, 0),
        lambda a: _accumulate(a, lambda x, y: x + y),
    ),
    _Case(
        "cumprod",
        lambda bits: (_nonzero_edges(bits),),
        lambda m, a: m.cumprod(a, 0),
        lambda a: _accumulate(a, lambda x, y: x * y),
    ),
    _Case(
        "trace",
        lambda bits: (_diagonal(_edges(bits)),),
        lambda m, a: m.trace(a),
        lambda a: sum(a[i][i] for i in range(len(a))),
    ),
]


def _bits_of(out: lucid.Tensor) -> int:
    return _BITS[out.dtype]


@pytest.mark.parametrize(("device", "dtype"), device_dtype_params(_INT_DTYPES))
@pytest.mark.parametrize("case", _CASES, ids=[c.name for c in _CASES])
def test_integer_ops_wrap_at_the_edges_of_every_width(
    case: _Case, device: str, dtype: lucid.dtype
) -> None:
    operands = case.operands(_BITS[dtype])
    out = case.call(lucid, *(_lucid_tensor(x, dtype, device) for x in operands))
    assert out.dtype in _BITS
    assert out.tolist() == _wrap_all(case.exact(*operands), _bits_of(out))


@pytest.mark.parametrize(("device", "dtype"), device_dtype_params(_INT_DTYPES))
def test_scatter_add_wraps_where_it_accumulates(device: str, dtype: lucid.dtype) -> None:
    bits = _BITS[dtype]
    values = _edges(bits)
    base = lucid.zeros((1,), dtype=dtype, device=device)
    index = lucid.zeros((len(values),), dtype=lucid.int64, device=device)
    out = lucid.scatter_add(base, 0, index, _lucid_tensor(values, dtype, device))
    assert out.dtype == dtype
    assert out.tolist() == [_wrap(sum(values), bits)]


@pytest.mark.parametrize(("device", "dtype"), device_dtype_params(_INT_DTYPES))
def test_addmm_adds_the_wrapped_product_without_overflowing_the_sum(
    device: str, dtype: lucid.dtype
) -> None:
    """``c + a @ b`` with ``a @ b`` already at the dtype's edge: the add is the one UBSan found."""
    bits = _BITS[dtype]
    hi = (1 << (bits - 1)) - 1
    c = [[hi, hi], [-hi - 1, -hi - 1]]
    a = [[1, 0], [0, 1]]
    b = [[hi, hi], [-hi - 1, -hi - 1]]
    out = lucid.addmm(
        _lucid_tensor(c, dtype, device),
        _lucid_tensor(a, dtype, device),
        _lucid_tensor(b, dtype, device),
    )
    assert out.dtype == dtype
    assert out.tolist() == [[_wrap(hi + hi, bits)] * 2, [_wrap(-2 * hi - 2, bits)] * 2]


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _INT_DTYPES, ids=[_dtype_name(d) for d in _INT_DTYPES])
@pytest.mark.parametrize("case", _CASES, ids=[c.name for c in _CASES])
def test_integer_ops_at_the_edges_match_the_reference(
    ref: ModuleType, case: _Case, dtype: lucid.dtype
) -> None:
    """The same edges through the reference framework, reduced to the width Lucid answers at.

    The reference promotes some integer reductions to int64 where Lucid keeps the operand's width
    (``trace``), so the reference's answer is cut to the width of Lucid's result before comparing.
    """
    operands = case.operands(_BITS[dtype])
    ref_dtype = getattr(ref, _dtype_name(dtype))
    out = case.call(lucid, *(_lucid_tensor(x, dtype, "cpu") for x in operands))
    want = case.call(ref, *(ref.tensor(x, dtype=ref_dtype) for x in operands))
    assert out.tolist() == _wrap_all(want.tolist(), _bits_of(out))
