"""``F.conv1d`` / ``conv2d`` / ``conv3d`` and their transposes on integers (LCD-1059).

Both streams compute in the operand dtype and wrap at its width, as the reference CPU
does.  The expected values are computed here by brute force in Python integers, which
do not overflow, and reduced modulo ``2**width`` afterwards.

A dilation above 1 is computed for int64 only: the reference refuses it for the narrower
widths, and so does Lucid.  A transposed convolution is computed for int64 only, as
in the reference.
"""

import itertools
import math
import random
import warnings
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import NamedTuple

import pytest

import lucid
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.test._fixtures.devices import metal_available

_WIDTHS = {"int8": 8, "int16": 16, "int32": 32, "int64": 64}
_NARROW = ["int8", "int16", "int32"]
_CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
_TRANSPOSE = {1: F.conv_transpose1d, 2: F.conv_transpose2d, 3: F.conv_transpose3d}

_needs_metal = pytest.mark.skipif(not metal_available(), reason="Metal unavailable")


class _Case(NamedTuple):
    """One convolution: ``N`` is ``len(size)``."""

    size: tuple[int, ...]
    kernel: tuple[int, ...]
    stride: int = 1
    padding: int = 0
    groups: int = 1
    batch: int = 2
    cin: int = 4
    cout: int = 6


_CASES = {
    "1d-plain": _Case((7,), (3,)),
    "1d-stride-padding": _Case((8,), (3,), stride=2, padding=1),
    "1d-groups": _Case((6,), (2,), groups=2),
    "1d-pointwise": _Case((5,), (1,)),
    "1d-padding-past-kernel": _Case((3,), (2,), padding=3),
    "2d-plain": _Case((5, 6), (3, 2)),
    "2d-stride-padding": _Case((6, 5), (3, 3), stride=2, padding=2),
    "2d-groups": _Case((4, 4), (3, 3), padding=1, groups=2),
    "2d-depthwise": _Case((4, 5), (2, 2), groups=4, cout=8),
    "2d-pointwise": _Case((3, 4), (1, 1)),
    "3d-plain": _Case((3, 4, 5), (2, 3, 2), batch=1),
    "3d-stride-padding": _Case((4, 3, 4), (3, 2, 2), stride=2, padding=1),
    "3d-grouped": _Case((3, 3, 4), (2, 2, 3), padding=1, groups=2),
}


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


def _offset(index: Sequence[int], shape: Sequence[int]) -> int:
    flat = 0
    for i, extent in zip(index, shape, strict=True):
        flat = flat * extent + i
    return flat


def _brute(
    x: list[int],
    w: list[int],
    bias: list[int] | None,
    case: _Case,
    dtype: str,
    dilation: tuple[int, ...] | None = None,
) -> tuple[list[int], tuple[int, ...]]:
    """The convolution of ``case`` as ``(flat values, output shape)``."""
    dil = dilation or (1,) * len(case.size)
    out = tuple(
        (s + 2 * case.padding - d * (k - 1) - 1) // case.stride + 1
        for s, k, d in zip(case.size, case.kernel, dil, strict=True)
    )
    cin_g = case.cin // case.groups
    cout_g = case.cout // case.groups
    x_shape = (case.batch, case.cin, *case.size)
    w_shape = (case.cout, cin_g, *case.kernel)
    taps = list(itertools.product(*map(range, case.kernel)))
    values: list[int] = []
    for b, co in itertools.product(range(case.batch), range(case.cout)):
        first = (co // cout_g) * cin_g
        for o in itertools.product(*map(range, out)):
            total = 0 if bias is None else bias[co]
            for ci, tap in itertools.product(range(cin_g), taps):
                at = [
                    oi * case.stride + ki * d - case.padding
                    for oi, ki, d in zip(o, tap, dil, strict=True)
                ]
                if all(0 <= i < s for i, s in zip(at, case.size, strict=True)):
                    total += (
                        x[_offset((b, first + ci, *at), x_shape)]
                        * w[_offset((co, ci, *tap), w_shape)]
                    )
            values.append(_wrap(total, dtype))
    return values, (case.batch, case.cout, *out)


def _tensor(flat: list[int], shape: Sequence[int], dtype: str, device: str) -> lucid.Tensor:
    t = lucid.tensor(flat, dtype=getattr(lucid, dtype), device=device)
    return t.reshape(*shape)


def _operands(
    case: _Case, dtype: str, device: str, bias: bool, seed: int = 0
) -> tuple[list[int], list[int], list[int] | None, list[lucid.Tensor | None]]:
    x_shape = (case.batch, case.cin, *case.size)
    w_shape = (case.cout, case.cin // case.groups, *case.kernel)
    x = _values(math.prod(x_shape), dtype, seed + 1)
    w = _values(math.prod(w_shape), dtype, seed + 2)
    b = _values(case.cout, dtype, seed + 3) if bias else None
    tensors = [
        _tensor(x, x_shape, dtype, device),
        _tensor(w, w_shape, dtype, device),
        None if b is None else _tensor(b, (case.cout,), dtype, device),
    ]
    return x, w, b, tensors


def _check(
    out: lucid.Tensor,
    want: tuple[list[int], tuple[int, ...]],
    dtype: str,
    device: str,
) -> None:
    values, shape = want
    assert out.dtype is getattr(lucid, dtype)
    assert out.device.type == device
    assert tuple(out.shape) == shape
    assert out.to("cpu").reshape(-1).tolist() == values


# ── values ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("name", list(_CASES))
@pytest.mark.parametrize("bias", [True, False])
def test_conv(dtype: str, name: str, bias: bool, device: str) -> None:
    case = _CASES[name]
    x, w, b, (x_t, w_t, b_t) = _operands(case, dtype, device, bias)
    conv = _CONV[len(case.size)]
    out = conv(x_t, w_t, b_t, case.stride, case.padding, 1, case.groups)
    _check(out, _brute(x, w, b, case, dtype), dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_conv_wraps_at_the_width(dtype: str, device: str) -> None:
    top = (1 << (_WIDTHS[dtype] - 1)) - 1
    one = _tensor([1], (1, 1, 1), dtype, device)
    w = _tensor([top], (1, 1, 1), dtype, device)
    out = F.conv1d(one, w, _tensor([1], (1,), dtype, device))
    _check(out, ([-top - 1], (1, 1, 1)), dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("name", ["1d-plain", "2d-groups", "3d-plain"])
def test_conv_unbatched(dtype: str, name: str, device: str) -> None:
    case = _CASES[name]._replace(batch=1)
    x, w, b, (x_t, w_t, b_t) = _operands(case, dtype, device, True)
    conv = _CONV[len(case.size)]
    assert x_t is not None
    out = conv(x_t.reshape(case.cin, *case.size), w_t, b_t, 1, case.padding, 1, case.groups)
    values, shape = _brute(x, w, b, case, dtype)
    _check(out, (values, shape[1:]), dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_conv_of_a_transposed_view(dtype: str, device: str) -> None:
    case = _Case((4, 4), (3, 3), padding=1)
    x, w, b, (x_t, w_t, b_t) = _operands(case, dtype, device, True)
    assert x_t is not None and w_t is not None
    x_view = x_t.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2)
    w_view = w_t.permute(1, 0, 3, 2).contiguous().permute(1, 0, 3, 2)
    out = F.conv2d(x_view, w_view, b_t, padding=1)
    _check(out, _brute(x, w, b, case, dtype), dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_conv_same_and_valid(dtype: str, device: str) -> None:
    case = _Case((5,), (2,))
    x, w, b, (x_t, w_t, b_t) = _operands(case, dtype, device, True)
    _check(F.conv1d(x_t, w_t, b_t, padding="valid"), _brute(x, w, b, case, dtype), dtype, device)
    # An even kernel pads by one in total, at the end.
    longer = []
    for start in range(0, len(x), 5):
        longer += x[start : start + 5] + [0]
    want = _brute(longer, w, b, case._replace(size=(6,)), dtype)
    _check(F.conv1d(x_t, w_t, b_t, padding="same"), want, dtype, device)


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_conv_empty_operands(dtype: str, device: str) -> None:
    kind = getattr(lucid, dtype)

    def zeros(*shape: int) -> lucid.Tensor:
        return lucid.zeros(list(shape), dtype=kind, device=device)

    bias = _tensor([3, -4], (2,), dtype, device)
    no_rows = F.conv2d(zeros(0, 1, 4, 4), zeros(2, 1, 3, 3), bias)
    assert tuple(no_rows.shape) == (0, 2, 2, 2) and no_rows.dtype is kind


# ── dilation ─────────────────────────────────────────────────────────────────

_DILATED = {
    "1d": (_Case((8,), (3,), padding=1), (2,)),
    "2d": (_Case((6, 7), (3, 2)), (2, 3)),
    "2d-asymmetric": (_Case((5, 6), (2, 3), groups=2), (1, 2)),
    "3d": (_Case((5, 4, 5), (2, 2, 2), batch=1, padding=1), (2, 1, 3)),
}


@pytest.mark.parametrize("name", list(_DILATED))
def test_int64_dilated_conv(name: str, device: str) -> None:
    case, dil = _DILATED[name]
    x, w, b, (x_t, w_t, b_t) = _operands(case, "int64", device, True)
    conv = _CONV[len(case.size)]
    out = conv(x_t, w_t, b_t, case.stride, case.padding, dil, case.groups)
    _check(out, _brute(x, w, b, case, "int64", dil), "int64", device)


@pytest.mark.parametrize("dtype", _NARROW)
@pytest.mark.parametrize(
    "size, kernel, dil",
    [
        ((6,), (3,), (2,)),
        ((6,), (1,), (2,)),
        ((5, 5), (1, 1), (1, 2)),
        ((5, 5), (3, 3), (2, 1)),
        ((5, 5, 5), (1, 1, 1), (1, 1, 2)),
    ],
)
def test_narrow_dilated_conv_is_refused(
    dtype: str,
    size: tuple[int, ...],
    kernel: tuple[int, ...],
    dil: tuple[int, ...],
    device: str,
) -> None:
    case = _Case(size, kernel)
    _, _, _, (x_t, w_t, b_t) = _operands(case, dtype, device, True)
    with pytest.raises(NotImplementedError, match="dilation"):
        _CONV[len(size)](x_t, w_t, b_t, dilation=dil)


@pytest.mark.parametrize("dtype", _NARROW)
def test_narrow_dilated_conv_of_an_empty_batch_is_answered(dtype: str, device: str) -> None:
    kind = getattr(lucid, dtype)
    x = lucid.zeros([0, 1, 5], dtype=kind, device=device)
    w = lucid.zeros([2, 1, 3], dtype=kind, device=device)
    out = F.conv1d(x, w, dilation=2)
    assert tuple(out.shape) == (0, 2, 1) and out.dtype is kind


# ── blocked Metal path ───────────────────────────────────────────────────────


@_needs_metal
def test_metal_conv_past_one_patch_block() -> None:
    # 8 channels x 9 taps x 512 x 512 positions is past 2**24 patch elements for
    # one batch item, so both the batch and the leading output axis are split.
    def filled(*shape: int) -> lucid.Tensor:
        n = math.prod(shape)
        return (lucid.arange(n, dtype=lucid.int32) * 16777619).reshape(*shape)

    x, w, b = filled(2, 8, 1024, 1024), filled(2, 8, 3, 3), filled(2)
    cpu = F.conv2d(x, w, b, stride=2, padding=1)
    gpu = F.conv2d(x.to("metal"), w.to("metal"), b.to("metal"), stride=2, padding=1)
    assert tuple(gpu.shape) == (2, 2, 512, 512) and gpu.dtype is lucid.int32
    assert int((gpu.to("cpu") != cpu).sum().item()) == 0


# ── transposed, int64 ────────────────────────────────────────────────────────


class _Up(NamedTuple):
    """One transposed convolution: ``N`` is ``len(size)``, every knob per axis."""

    size: tuple[int, ...]
    kernel: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[int, ...]
    output_padding: tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int = 1
    batch: int = 2
    cin: int = 4
    cout: int = 6

    @property
    def out(self) -> tuple[int, ...]:
        axes = zip(
            self.size,
            self.kernel,
            self.stride,
            self.padding,
            self.output_padding,
            self.dilation,
            strict=True,
        )
        return tuple((n - 1) * s - 2 * p + d * (k - 1) + 1 + op for n, k, s, p, op, d in axes)


_UP = {
    "1d-plain": _Up((5,), (3,), (1,), (0,), (0,), (1,)),
    "1d-stride-output-padding": _Up((4,), (3,), (3,), (1,), (2,), (1,)),
    "1d-dilated-output-padding": _Up((4,), (2,), (2,), (0,), (2,), (3,)),
    "1d-groups": _Up((4,), (3,), (2,), (1,), (1,), (1,), groups=2),
    "1d-padding-past-kernel": _Up((6,), (2,), (2,), (3,), (0,), (1,)),
    "1d-stride-past-kernel": _Up((3,), (1,), (3,), (0,), (0,), (1,)),
    "2d-plain": _Up((3, 4), (3, 2), (1, 1), (0, 0), (0, 0), (1, 1)),
    "2d-stride": _Up((3, 3), (3, 3), (2, 3), (1, 2), (1, 2), (1, 1)),
    "2d-dilated": _Up((4, 3), (2, 3), (1, 2), (1, 1), (0, 1), (3, 2)),
    "2d-groups": _Up((3, 3), (2, 2), (2, 2), (0, 0), (0, 0), (1, 1), groups=2),
    "2d-depthwise": _Up((3, 4), (2, 3), (1, 2), (0, 1), (0, 1), (1, 1), groups=4, cout=8),
    "3d-plain": _Up((2, 3, 3), (2, 2, 3), (1, 1, 1), (0, 0, 0), (0, 0, 0), (1, 1, 1), batch=1),
    "3d-everything": _Up((3, 2, 3), (2, 3, 2), (2, 1, 3), (1, 1, 0), (1, 0, 2), (1, 2, 1), 2),
}


def _brute_up(x: list[int], w: list[int], bias: list[int] | None, up: _Up) -> list[int]:
    """The int64 transposed convolution of ``up``, scattered input by input."""
    cin_g = up.cin // up.groups
    cout_g = up.cout // up.groups
    x_shape = (up.batch, up.cin, *up.size)
    w_shape = (up.cin, cout_g, *up.kernel)
    y_shape = (up.batch, up.cout, *up.out)
    values = [0] * math.prod(y_shape)
    if bias is not None:
        step = math.prod(up.out)
        values = [bias[(i // step) % up.cout] for i in range(len(values))]
    for b, ci in itertools.product(range(up.batch), range(up.cin)):
        first = (ci // cin_g) * cout_g
        for at in itertools.product(*map(range, up.size)):
            value = x[_offset((b, ci, *at), x_shape)]
            for co, tap in itertools.product(
                range(cout_g), itertools.product(*map(range, up.kernel))
            ):
                o = [
                    i * s + k * d - p
                    for i, k, s, p, d in zip(
                        at, tap, up.stride, up.padding, up.dilation, strict=True
                    )
                ]
                if all(0 <= j < n for j, n in zip(o, up.out, strict=True)):
                    values[_offset((b, first + co, *o), y_shape)] += (
                        value * w[_offset((ci, co, *tap), w_shape)]
                    )
    return [_wrap(v, "int64") for v in values]


def _up_operands(
    up: _Up, device: str, bias: bool, seed: int = 0
) -> tuple[list[int], list[int], list[int] | None, list[lucid.Tensor | None]]:
    x_shape = (up.batch, up.cin, *up.size)
    w_shape = (up.cin, up.cout // up.groups, *up.kernel)
    x = _values(math.prod(x_shape), "int64", seed + 1)
    w = _values(math.prod(w_shape), "int64", seed + 2)
    b = _values(up.cout, "int64", seed + 3) if bias else None
    tensors = [
        _tensor(x, x_shape, "int64", device),
        _tensor(w, w_shape, "int64", device),
        None if b is None else _tensor(b, (up.cout,), "int64", device),
    ]
    return x, w, b, tensors


def _upsample(up: _Up, *tensors: lucid.Tensor | None) -> lucid.Tensor:
    x, w, b = tensors
    assert x is not None and w is not None
    return _TRANSPOSE[len(up.size)](
        x, w, b, up.stride, up.padding, up.output_padding, up.groups, up.dilation
    )


@pytest.mark.parametrize("name", list(_UP))
@pytest.mark.parametrize("bias", [True, False])
def test_int64_conv_transpose(name: str, bias: bool, device: str) -> None:
    up = _UP[name]
    x, w, b, tensors = _up_operands(up, device, bias)
    want = (_brute_up(x, w, b, up), (up.batch, up.cout, *up.out))
    _check(_upsample(up, *tensors), want, "int64", device)


@pytest.mark.parametrize("name", ["1d-groups", "2d-stride", "3d-plain"])
def test_int64_conv_transpose_unbatched(name: str, device: str) -> None:
    up = _UP[name]._replace(batch=1)
    x, w, b, (x_t, w_t, b_t) = _up_operands(up, device, True)
    assert x_t is not None
    out = _upsample(up, x_t.reshape(up.cin, *up.size), w_t, b_t)
    _check(out, (_brute_up(x, w, b, up), (up.cout, *up.out)), "int64", device)


def test_int64_conv_transpose_of_transposed_views(device: str) -> None:
    up = _UP["2d-plain"]
    x, w, b, (x_t, w_t, b_t) = _up_operands(up, device, True)
    assert x_t is not None and w_t is not None
    x_view = x_t.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2)
    w_view = w_t.permute(1, 0, 3, 2).contiguous().permute(1, 0, 3, 2)
    want = (_brute_up(x, w, b, up), (up.batch, up.cout, *up.out))
    _check(_upsample(up, x_view, w_view, b_t), want, "int64", device)


def test_int64_conv_transpose_wraps(device: str) -> None:
    top = (1 << 63) - 1
    one = _tensor([1], (1, 1, 1), "int64", device)
    w = _tensor([top], (1, 1, 1), "int64", device)
    out = F.conv_transpose1d(one, w, _tensor([1], (1,), "int64", device))
    _check(out, ([-top - 1], (1, 1, 1)), "int64", device)


def test_int64_conv_transpose_empty_operands(device: str) -> None:
    def zeros(*shape: int) -> lucid.Tensor:
        return lucid.zeros(list(shape), dtype=lucid.int64, device=device)

    bias = _tensor([3, -4], (2,), "int64", device)
    no_rows = F.conv_transpose2d(zeros(0, 1, 4, 4), zeros(1, 2, 3, 3), bias)
    assert tuple(no_rows.shape) == (0, 2, 6, 6) and no_rows.dtype is lucid.int64
    # A weight without input channels is refused, as for a float.
    with pytest.raises(ValueError, match="positive channel dimensions"):
        F.conv_transpose1d(zeros(1, 0, 3), zeros(0, 2, 2), bias)


def test_int64_conv_transpose_under_autocast(device: str) -> None:
    up = _UP["2d-stride"]
    x, w, b, tensors = _up_operands(up, device, True)
    with lucid.amp.autocast(device):
        out = _upsample(up, *tensors)
    _check(out, (_brute_up(x, w, b, up), (up.batch, up.cout, *up.out)), "int64", device)


@_needs_metal
def test_metal_conv_transpose_past_one_patch_block() -> None:
    def filled(*shape: int) -> lucid.Tensor:
        n = math.prod(shape)
        return (lucid.arange(n, dtype=lucid.int64) * 16777619).reshape(*shape)

    x, w, b = filled(2, 8, 512, 512), filled(8, 2, 3, 3), filled(2)
    cpu = F.conv_transpose2d(x, w, b, stride=2, padding=1)
    gpu = F.conv_transpose2d(x.to("metal"), w.to("metal"), b.to("metal"), stride=2, padding=1)
    assert tuple(gpu.shape) == (2, 2, 1023, 1023) and gpu.dtype is lucid.int64
    assert int((gpu.to("cpu") != cpu).sum().item()) == 0


# ── dtype rules ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", list(_WIDTHS))
def test_autocast_leaves_the_integer_dtype(dtype: str, device: str) -> None:
    case = _CASES["2d-plain"]
    x, w, b, (x_t, w_t, b_t) = _operands(case, dtype, device, True)
    with lucid.amp.autocast(device):
        _check(F.conv2d(x_t, w_t, b_t), _brute(x, w, b, case, dtype), dtype, device)


def test_mixed_widths_are_refused(device: str) -> None:
    x = _tensor([1, 2, 3], (1, 1, 3), "int32", device)
    w = _tensor([1], (1, 1, 1), "int64", device)
    with pytest.raises(_C_engine.DtypeMismatch):
        F.conv1d(x, w)


# ── compile ──────────────────────────────────────────────────────────────────
#
# MPSGraph does not decline an integer convolution it cannot build, it may abort
# the process, so the emitters have to.


def _run_compiled(
    fn: Callable[..., lucid.Tensor], *args: lucid.Tensor
) -> list[tuple[list[int], tuple[int, ...]]]:
    compiled = lucid.compile(fn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        got = [compiled(*args) for _ in range(2)]
    info = compiled.cache_info()
    assert len(info["eager_only"]) > 0, info
    assert all(g.dtype is args[0].dtype for g in got)
    return [(g.to("cpu").reshape(-1).tolist(), tuple(g.shape)) for g in got]


@_needs_metal
@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("name", ["1d-stride-padding", "2d-groups", "3d-plain"])
@pytest.mark.parametrize("bias", [True, False])
def test_compiled_conv(dtype: str, name: str, bias: bool) -> None:
    case = _CASES[name]
    x, w, b, tensors = _operands(case, dtype, "metal", bias)
    conv = _CONV[len(case.size)]

    def fn(*args: lucid.Tensor) -> lucid.Tensor:
        return conv(
            args[0],
            args[1],
            args[2] if len(args) == 3 else None,
            case.stride,
            case.padding,
            1,
            case.groups,
        )

    want = _brute(x, w, b, case, dtype)
    assert _run_compiled(fn, *[t for t in tensors if t is not None]) == [want, want]


@_needs_metal
@pytest.mark.parametrize("name", ["1d-stride-output-padding", "2d-groups", "3d-plain"])
def test_compiled_int64_conv_transpose(name: str) -> None:
    up = _UP[name]
    x, w, b, tensors = _up_operands(up, "metal", True)
    want = (_brute_up(x, w, b, up), (up.batch, up.cout, *up.out))
    got = _run_compiled(lambda *args: _upsample(up, *args), *[t for t in tensors if t is not None])
    assert got == [want, want]


@_needs_metal
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_compiled_narrow_transposed_conv_raises_like_eager(ndim: int) -> None:
    x = lucid.ones([1, 2] + [3] * ndim, dtype=lucid.int32, device="metal")
    w = lucid.ones([2, 2] + [2] * ndim, dtype=lucid.int32, device="metal")
    compiled = lucid.compile(lambda a, b: _TRANSPOSE[ndim](a, b))
    with pytest.raises(NotImplementedError):
        compiled(x, w)


# ── against the reference ────────────────────────────────────────────────────


def _theirs(ref: ModuleType, t: lucid.Tensor | None, dtype: str) -> object:
    if t is None:
        return None
    flat = t.to("cpu").reshape(-1).tolist()
    return ref.tensor(flat, dtype=getattr(ref, dtype)).reshape(tuple(t.shape))


def _match_reference(
    ref: ModuleType,
    case: _Case,
    dil: tuple[int, ...],
    dtype: str,
    device: str,
) -> None:
    ndim = len(case.size)
    _, _, _, (x_t, w_t, b_t) = _operands(case, dtype, device, True, seed=30)
    args = (case.stride, case.padding, dil, case.groups)
    theirs = getattr(ref.nn.functional, f"conv{ndim}d")
    want = theirs(*(_theirs(ref, t, dtype) for t in (x_t, w_t, b_t)), *args)
    got = _CONV[ndim](x_t, w_t, b_t, *args)
    _check(got, (want.reshape(-1).tolist(), tuple(want.shape)), dtype, device)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", list(_WIDTHS))
@pytest.mark.parametrize("name", list(_CASES))
def test_conv_matches_the_reference(ref: ModuleType, dtype: str, name: str, device: str) -> None:
    case = _CASES[name]
    _match_reference(ref, case, (1,) * len(case.size), dtype, device)


@pytest.mark.parity
@pytest.mark.parametrize("name", list(_DILATED))
def test_int64_dilated_conv_matches_the_reference(ref: ModuleType, name: str, device: str) -> None:
    case, dil = _DILATED[name]
    _match_reference(ref, case, dil, "int64", device)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", _NARROW)
@pytest.mark.parametrize("kernel, dil", [((1,), (2,)), ((1, 1), (1, 2))])
def test_the_reference_refuses_narrow_dilation_too(
    ref: ModuleType, dtype: str, kernel: tuple[int, ...], dil: tuple[int, ...]
) -> None:
    kind = getattr(ref, dtype)
    x = ref.ones((1, 1) + (5,) * len(kernel), dtype=kind)
    w = ref.ones((1, 1) + kernel, dtype=kind)
    with pytest.raises(NotImplementedError):
        getattr(ref.nn.functional, f"conv{len(kernel)}d")(x, w, dilation=dil)


@pytest.mark.parity
@pytest.mark.parametrize("name", list(_UP))
def test_int64_conv_transpose_matches_the_reference(
    ref: ModuleType, name: str, device: str
) -> None:
    up = _UP[name]
    _, _, _, tensors = _up_operands(up, device, True, seed=30)
    theirs = getattr(ref.nn.functional, f"conv_transpose{len(up.size)}d")
    want = theirs(
        *(_theirs(ref, t, "int64") for t in tensors),
        up.stride,
        up.padding,
        up.output_padding,
        up.groups,
        up.dilation,
    )
    _check(_upsample(up, *tensors), (want.reshape(-1).tolist(), tuple(want.shape)), "int64", device)
