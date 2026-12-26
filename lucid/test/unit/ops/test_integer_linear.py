"""``F.linear`` and ``F.bilinear`` of integer operands (LCD-1059).

Both streams compute in the operand dtype and wrap at its width, as the reference CPU
does.  The expected values are computed here in Python integers, which do not overflow,
and reduced modulo ``2**width`` afterwards.
"""

import random
import warnings
from collections.abc import Sequence
from types import ModuleType

import pytest

import lucid
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.test._fixtures.devices import metal_available

_WIDTHS = {"int8": 8, "int16": 16, "int32": 32, "int64": 64}

_needs_metal = pytest.mark.skipif(not metal_available(), reason="Metal unavailable")


def _wrap(value: int, dtype: str) -> int:
    half = 1 << (_WIDTHS[dtype] - 1)
    return (value + half) % (2 * half) - half


def _values(n: int, dtype: str, seed: int) -> list[int]:
    """``n`` integers over the whole range of ``dtype``, both extremes first."""
    half = 1 << (_WIDTHS[dtype] - 1)
    rng = random.Random(seed)
    picked = [half - 1, -half, half - 2, -1]
    picked += [rng.randrange(-half, half) for _ in range(n)]
    return picked[:n]


def _rows(flat: Sequence[int], rows: int, cols: int) -> list[list[int]]:
    return [list(flat[r * cols : (r + 1) * cols]) for r in range(rows)]


def _tensor(data: object, dtype: str, device: str) -> lucid.Tensor:
    return lucid.tensor(data, dtype=getattr(lucid, dtype), device=device)


def _linear(
    x: list[list[int]], w: list[list[int]], b: list[int] | None, dtype: str
) -> list[list[int]]:
    return [
        [
            _wrap(
                sum(a * c for a, c in zip(row, w_row, strict=True)) + (0 if b is None else b[n]),
                dtype,
            )
            for n, w_row in enumerate(w)
        ]
        for row in x
    ]


def _bilinear(
    x1: list[list[int]],
    x2: list[list[int]],
    w: list[list[list[int]]],
    b: list[int] | None,
    dtype: str,
) -> list[list[int]]:
    return [
        [
            _wrap(
                sum(p * w_o[i][j] * q for i, p in enumerate(row1) for j, q in enumerate(row2))
                + (0 if b is None else b[o]),
                dtype,
            )
            for o, w_o in enumerate(w)
        ]
        for row1, row2 in zip(x1, x2, strict=True)
    ]


def _check(out: lucid.Tensor, want: object, dtype: str, device: str) -> None:
    assert out.dtype is getattr(lucid, dtype)
    assert out.device.type == device
    assert out.to("cpu").tolist() == want


# ── linear ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("lead", [(), (3,), (2, 3)])
def test_linear(dtype: str, bias: bool, lead: tuple[int, ...], device: str) -> None:
    n_in, n_out = 4, 5
    m = 1
    for d in lead:
        m *= d
    x = _rows(_values(m * n_in, dtype, 1), m, n_in)
    w = _rows(_values(n_out * n_in, dtype, 2), n_out, n_in)
    b = _values(n_out, dtype, 3) if bias else None
    x_t = _tensor(x, dtype, device).reshape(*lead, n_in)
    out = F.linear(x_t, _tensor(w, dtype, device), None if b is None else _tensor(b, dtype, device))
    want_t = _tensor(_linear(x, w, b, dtype), dtype, "cpu").reshape(*lead, n_out)
    assert tuple(out.shape) == (*lead, n_out)
    _check(out, want_t.tolist(), dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_linear_bias_addition_wraps(dtype: str, device: str) -> None:
    top = (1 << (_WIDTHS[dtype] - 1)) - 1
    out = F.linear(
        _tensor([[1]], dtype, device), _tensor([[top]], dtype, device), _tensor([1], dtype, device)
    )
    _check(out, [[-top - 1]], dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_linear_of_a_transposed_view(dtype: str, device: str) -> None:
    x = _rows(_values(12, dtype, 4), 3, 4)
    w = _rows(_values(8, dtype, 5), 2, 4)
    x_view = _tensor([list(c) for c in zip(*x, strict=True)], dtype, device).mT
    w_view = _tensor([list(c) for c in zip(*w, strict=True)], dtype, device).mT
    _check(F.linear(x_view, w_view), _linear(x, w, None, dtype), dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_linear_empty_operands(dtype: str, device: str) -> None:
    kind = getattr(lucid, dtype)

    def zeros(*shape: int) -> lucid.Tensor:
        return lucid.zeros(list(shape), dtype=kind, device=device)

    bias = _tensor([3, -4], dtype, device)
    no_rows = F.linear(zeros(0, 3), zeros(2, 3), bias)
    assert tuple(no_rows.shape) == (0, 2) and no_rows.dtype is kind
    no_outputs = F.linear(zeros(2, 3), zeros(0, 3), zeros(0))
    assert tuple(no_outputs.shape) == (2, 0) and no_outputs.dtype is kind
    # No input features: an empty sum, so each row is the bias.
    _check(F.linear(zeros(2, 0), zeros(2, 0), bias), [[3, -4], [3, -4]], dtype, device)
    _check(F.linear(zeros(2, 0), zeros(2, 0)), [[0, 0], [0, 0]], dtype, device)


# ── bilinear ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("lead", [(), (3,), (2, 2)])
def test_bilinear(dtype: str, bias: bool, lead: tuple[int, ...], device: str) -> None:
    d1, d2, n_out = 3, 4, 5
    m = 1
    for d in lead:
        m *= d
    x1 = _rows(_values(m * d1, dtype, 6), m, d1)
    x2 = _rows(_values(m * d2, dtype, 7), m, d2)
    flat = _values(n_out * d1 * d2, dtype, 8)
    w = [_rows(flat[o * d1 * d2 : (o + 1) * d1 * d2], d1, d2) for o in range(n_out)]
    b = _values(n_out, dtype, 9) if bias else None
    out = F.bilinear(
        _tensor(x1, dtype, device).reshape(*lead, d1),
        _tensor(x2, dtype, device).reshape(*lead, d2),
        _tensor(w, dtype, device),
        None if b is None else _tensor(b, dtype, device),
    )
    want_t = _tensor(_bilinear(x1, x2, w, b, dtype), dtype, "cpu").reshape(*lead, n_out)
    assert tuple(out.shape) == (*lead, n_out)
    _check(out, want_t.tolist(), dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_bilinear_empty_operands(dtype: str, device: str) -> None:
    kind = getattr(lucid, dtype)

    def zeros(*shape: int) -> lucid.Tensor:
        return lucid.zeros(list(shape), dtype=kind, device=device)

    bias = _tensor([3, -4], dtype, device)
    no_rows = F.bilinear(zeros(0, 3), zeros(0, 4), zeros(2, 3, 4), bias)
    assert tuple(no_rows.shape) == (0, 2) and no_rows.dtype is kind
    for d1, d2 in ((0, 4), (3, 0)):
        out = F.bilinear(zeros(2, d1), zeros(2, d2), zeros(2, d1, d2), bias)
        _check(out, [[3, -4], [3, -4]], dtype, device)


# ── dtype rules ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_autocast_leaves_the_integer_dtype(dtype: str, device: str) -> None:
    x = _tensor([[2, 3]], dtype, device)
    w = _tensor([[4, 5]], dtype, device)
    b = _tensor([1], dtype, device)
    cube = _tensor([[[1, 0], [0, 1]]], dtype, device)
    with lucid.amp.autocast(device):
        _check(F.linear(x, w, b), [[24]], dtype, device)
        _check(F.bilinear(x, x, cube, b), [[14]], dtype, device)


def test_mixed_widths_are_refused(device: str) -> None:
    narrow = _tensor([[1, 2]], "int32", device)
    wide = _tensor([[1, 2]], "int64", device)
    cube = _tensor([[[1, 0], [0, 1]]], "int32", device)
    with pytest.raises(_C_engine.DtypeMismatch):
        F.linear(narrow, wide)
    with pytest.raises(_C_engine.DtypeMismatch):
        F.bilinear(wide, narrow, cube)


# ── compile ──────────────────────────────────────────────────────────────────
#
# MPSGraph does not decline an integer matmul, it aborts the process, so the
# emitters have to: each of these ran to the end only because they do.


def _run_compiled(fn: object, *args: lucid.Tensor) -> list[object]:
    compiled = lucid.compile(fn)  # type: ignore[arg-type]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        got = [compiled(*args) for _ in range(2)]
    info = compiled.cache_info()
    assert len(info["eager_only"]) > 0, info
    return [g.to("cpu").tolist() for g in got] + [got[0].dtype]


@_needs_metal
@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("bias", [True, False])
def test_compiled_linear(dtype: str, bias: bool) -> None:
    x = _rows(_values(12, dtype, 10), 3, 4)
    w = _rows(_values(8, dtype, 11), 2, 4)
    b = _values(2, dtype, 12) if bias else None
    args = [_tensor(x, dtype, "metal"), _tensor(w, dtype, "metal")]
    if b is not None:
        args.append(_tensor(b, dtype, "metal"))
    want = _linear(x, w, b, dtype)
    assert _run_compiled(F.linear, *args) == [want, want, getattr(lucid, dtype)]


@_needs_metal
@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("bias", [True, False])
def test_compiled_bilinear(dtype: str, bias: bool) -> None:
    x1 = _rows(_values(6, dtype, 13), 2, 3)
    x2 = _rows(_values(8, dtype, 14), 2, 4)
    flat = _values(24, dtype, 15)
    w = [_rows(flat[o * 12 : (o + 1) * 12], 3, 4) for o in range(2)]
    b = _values(2, dtype, 16) if bias else None
    args = [_tensor(x1, dtype, "metal"), _tensor(x2, dtype, "metal"), _tensor(w, dtype, "metal")]
    if b is not None:
        args.append(_tensor(b, dtype, "metal"))
    want = _bilinear(x1, x2, w, b, dtype)
    assert _run_compiled(F.bilinear, *args) == [want, want, getattr(lucid, dtype)]


@_needs_metal
def test_compiled_linear_with_captured_weights() -> None:
    w = _tensor([[2, 3], [4, 5]], "int32", "metal")
    x = _tensor([[1, 1]], "int32", "metal")

    def fn(t: lucid.Tensor) -> lucid.Tensor:
        return F.linear(t, w) + 1

    assert _run_compiled(fn, x) == [[[6, 10]], [[6, 10]], lucid.int32]


# ── against the reference ────────────────────────────────────────────────────


@pytest.mark.parity
@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("bias", [True, False])
def test_linear_and_bilinear_match_the_reference(
    ref: ModuleType, dtype: str, bias: bool, device: str
) -> None:
    x1 = _rows(_values(12, dtype, 17), 3, 4)
    x2 = _rows(_values(15, dtype, 18), 3, 5)
    w = _rows(_values(24, dtype, 19), 6, 4)
    flat = _values(40, dtype, 20)
    cube = [_rows(flat[o * 20 : (o + 1) * 20], 4, 5) for o in range(2)]
    b_lin = _values(6, dtype, 21) if bias else None
    b_bil = _values(2, dtype, 22) if bias else None

    def ours(data: object) -> lucid.Tensor | None:
        return None if data is None else _tensor(data, dtype, device)

    def theirs(data: object) -> object:
        return None if data is None else ref.tensor(data, dtype=getattr(ref, dtype))

    got = F.linear(ours(x1), ours(w), ours(b_lin))
    want = ref.nn.functional.linear(theirs(x1), theirs(w), theirs(b_lin))
    _check(got, want.tolist(), dtype, device)
    got = F.bilinear(ours(x1), ours(x2), ours(cube), ours(b_bil))
    want = ref.nn.functional.bilinear(theirs(x1), theirs(x2), theirs(cube), theirs(b_bil))
    _check(got, want.tolist(), dtype, device)
