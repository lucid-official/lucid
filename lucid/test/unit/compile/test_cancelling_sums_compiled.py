"""A compiled graph rounds a sum before it subtracts a term of it, as eager does (LCD-1033).

MPSGraph's simplifier cancels ``(a + b) - a`` to ``b``, ``a - (a - b)`` to ``b``,
``(a - b) + b`` to ``a`` and ``(x + C) - C`` to ``x``.  In float32 the left side is
the rounding error of the sum, which is what error-compensating code is after, and
the right side is not: Kahan's compensation, Fast2Sum / TwoSum, the
``(x + 1.5 * 2**23) - 1.5 * 2**23`` round-to-integer trick, and the ``log1p`` that
eager builds from ``(1 + x) - 1`` all lost it under ``lucid.compile``.

The add / sub emitters commit the rounding of a sum that a later add / sub would
cancel against (``_CancellingSums.h``).  Each pattern here is compiled and compared
with eager bit for bit over 4096 float32 pairs spread across eight decades; before
the fix 1400 .. 4096 of them differed, by up to the whole error term.
"""

import math
import platform
import struct
import warnings
from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid.autograd import Function
from lucid.compile import make_step
from lucid.compile._core.fallback import CompileFallbackWarning

_N = 4096

_Fn = Callable[..., lucid.Tensor]


def _kahan_step(s: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
    t = s + y
    return (t - s) - y


def _two_sum_error(a: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
    s = a + b
    bb = s - a
    return (a - (s - bb)) + (b - bb)


def _fast_two_sum_error(a: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
    s = a + b
    return b - (s - a)


def _split(a: lucid.Tensor) -> lucid.Tensor:
    c = a * 4097.0
    return a - (c - (c - a))


_PATTERNS: dict[str, tuple[_Fn, int]] = {
    "(a+b)-a": (lambda a, b: (a + b) - a, 2),
    "(a+b)-b": (lambda a, b: (a + b) - b, 2),
    "(b+a)-a": (lambda a, b: (b + a) - a, 2),
    "a-(a-b)": (lambda a, b: a - (a - b), 2),
    "(a-b)+b": (lambda a, b: (a - b) + b, 2),
    "b+(a-b)": (lambda a, b: b + (a - b), 2),
    "(a+1)-1": (lambda a: (a + 1.0) - 1.0, 1),
    "C-(C-a)": (lambda a: 1.0 - (1.0 - a), 1),
    "C-(C-a)-large": (lambda a: 1e6 - (1e6 - a), 1),
    "(a+C)-C": (lambda a: (a + 3.5) - 3.5, 1),
    "(a-C)+C": (lambda a: (a - 1e6) + 1e6, 1),
    "(a+C)+(-C)": (lambda a: (a + 1e6) + (-1e6), 1),
    "(a+C)-C-shifted": (lambda a: (a + 1e6) - 2e6, 1),
    "(a+1)+2": (lambda a: (a + 1.0) + 2.0, 1),
    "round-trick": (lambda a: (a + 12582912.0) - 12582912.0, 1),
    "kahan-step": (_kahan_step, 2),
    "two-sum-error": (_two_sum_error, 2),
    "fast-two-sum-error": (_fast_two_sum_error, 2),
    "dekker-split": (_split, 1),
    "kahan-chain": (lambda a, b, c: _kahan_step(a + b, c), 3),
}


def _operands(device: str, count: int) -> list[lucid.Tensor]:
    lucid.manual_seed(0)
    decade = 10.0 ** (lucid.rand(_N, device=device) * 8.0 - 4.0)
    return [lucid.randn(_N, device=device) * decade for _ in range(count)]


def _compiled(fn: _Fn, args: list[lucid.Tensor]) -> lucid.Tensor:
    compiled = lucid.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        compiled(*args)
        got = compiled(*args)
    info = compiled.cache_info()
    assert info["entries"] == 1 and not info["eager_only"], info
    return got


def _differing(got: lucid.Tensor, want: lucid.Tensor) -> int:
    return sum(1 for g, w in zip(got.tolist(), want.tolist(), strict=True) if g != w)


@pytest.mark.parametrize("name", list(_PATTERNS))
def test_a_compiled_sum_keeps_its_rounding_for_the_term_taken_off(
    name: str, device_gpu_only: str
) -> None:
    fn, arity = _PATTERNS[name]
    args = _operands(device_gpu_only, arity)
    with lucid.no_grad():
        want = fn(*args)
    got = _compiled(fn, args)
    assert _differing(got, want) == 0, f"{name}: compiled differs from eager"


def test_the_gradient_through_a_cancelling_pair_is_eagers(device_gpu_only: str) -> None:
    """``d/da (a + b) - a`` is 0 either way; the committed sum must not change a gradient."""

    class _Pair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Parameter(lucid.tensor([1e-8, 0.5, -3.0, 1e6], device=device_gpu_only))

        def forward(self, b: lucid.Tensor) -> lucid.Tensor:
            return (((self.a + b) - b) * (self.a - (self.a - b)) * 3.0).sum().reshape(1)

    def loss(out: lucid.Tensor, target: lucid.Tensor) -> lucid.Tensor:
        return (out * target).sum()

    b = lucid.tensor([1.0, 2.0, 0.25, 7.0], device=device_gpu_only)
    target = lucid.ones(1, device=device_gpu_only)
    eager = _Pair()
    loss(eager(b), target).backward()
    model = _Pair()
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        step = make_step(model, loss)
        step(b, target).backward()
    assert not step.eager_only
    assert model.a.grad is not None and eager.a.grad is not None
    assert model.a.grad.tolist() == eager.a.grad.tolist()


# MPSGraph's simplifier folds these graphs from macOS 27 on; on the hosted
# runner's macOS 26 they pass without the guard.
_SIMPLIFIER_FOLDS = int((platform.mac_ver()[0] or "0").split(".")[0]) >= 27


def _eager_and_compiled(fn: _Fn, args: list[lucid.Tensor]) -> tuple[lucid.Tensor, lucid.Tensor]:
    with lucid.no_grad():
        want = fn(*args)
    return want, _compiled(fn, args)


def _is_eager(fn: _Fn, args: list[lucid.Tensor]) -> bool:
    want, got = _eager_and_compiled(fn, args)
    return _differing(got.to(lucid.float32), want.to(lucid.float32)) == 0


# A term or a sum computed twice rather than reused: two nodes in the trace, one
# after MPSGraph merges them, which it does before it simplifies (LCD-1038).
def _matmul_term(a: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
    a, b = a.reshape(64, 64), b.reshape(64, 64)
    return (a @ b + 1.0) - a @ b


def _whole(a: lucid.Tensor) -> lucid.Tensor:
    return a.clamp(-1e6, 1e6).to(lucid.int32).to(lucid.float32)


_RECOMPUTED: dict[str, tuple[_Fn, int]] = {
    "dekker-two-products": (lambda a: (a * 4097.0) - ((a * 4097.0) - a), 1),
    "sum-of-three": (lambda a, b, c: ((a + b) + c) - (a + b), 3),
    "commuted-sum": (lambda a, b: (a + b) - (b + a) + ((a + b) - b), 2),
    "commuted-term": (lambda a, b: ((a * b) + a) - (b * a), 2),
    "term-through-a-view": (lambda a, b: (a * 3.0 + b) - (a * 3.0).reshape(-1), 2),
    "exp-term": (lambda a: ((a * 1e-4).exp() + 1.0) - (a * 1e-4).exp(), 1),
    "constant-recomputed": (lambda a: (a + (a * 0.0 + 1e6)) - (a * 0.0 + 1e6), 1),
    "matmul-term": (_matmul_term, 2),
    "term-through-an-integer": (lambda a, b: (_whole(a) + b) - _whole(a), 2),
    "argsort-term": (
        lambda a, b: (a.argsort().to(lucid.float32) + b) - a.argsort().to(lucid.float32),
        2,
    ),
}


@pytest.mark.parametrize("name", list(_RECOMPUTED))
def test_a_recomputed_term_is_seen_to_cancel(name: str, device_gpu_only: str) -> None:
    fn, arity = _RECOMPUTED[name]
    want, got = _eager_and_compiled(fn, _operands(device_gpu_only, arity))
    assert _differing(got.reshape(-1), want.reshape(-1)) == 0, name


def test_the_gradient_through_a_recomputed_term_is_eagers(device_gpu_only: str) -> None:
    def fn(p: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
        return ((p * 4097.0 + b) - p * 4097.0) * p

    _compiled_gradient_is_eagers(fn, [1e-8, 0.5, -3.0, 1e6], [1.0, 2.0, 0.25, 7.0], device_gpu_only)


# A moves-only op between the sum and the subtraction, or on the term taken off:
# MPSGraph sees through it, so the guard has to as well (LCD-1038).
_VIEWS: dict[str, Callable[[lucid.Tensor], lucid.Tensor]] = {
    "reshape-round-trip": lambda t: t.reshape(64, 64).reshape(-1),
    "full-slice": lambda t: t[:],
    "detach": lambda t: t.detach(),
    "contiguous": lambda t: t.contiguous(),
    "unsqueeze-squeeze": lambda t: t.unsqueeze(0).squeeze(0),
    "permute-round-trip": lambda t: t.reshape(64, 64).permute(1, 0).permute(1, 0).reshape(-1),
    "flip-twice": lambda t: t.flip(0).flip(0),
    "flatten": lambda t: t.reshape(64, 64).flatten(),
}


@pytest.mark.parametrize("view", list(_VIEWS))
@pytest.mark.parametrize("side", ["sum", "term", "difference"])
def test_a_sum_seen_through_a_view_keeps_its_rounding(
    view: str, side: str, device_gpu_only: str
) -> None:
    through = _VIEWS[view]

    def fn(a: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
        if side == "sum":
            return through(a + b) - a
        if side == "term":
            return (a + b) - through(a)
        return a - through(a - b)

    assert _is_eager(fn, _operands(device_gpu_only, 2))


def _half_operands(device: str, count: int, dtype: lucid.dtype) -> list[lucid.Tensor]:
    return [(x * 1e-3).to(dtype) for x in _operands(device, count)]


_HALF: dict[str, tuple[_Fn, int]] = {
    "(a+1)-1": (lambda a: (a + 1.0) - 1.0, 1),
    "(a+b)-a": (lambda a, b: (a + b) - a, 2),
    "a-(a-b)": (lambda a, b: a - (a - b), 2),
    "(a-b)+b": (lambda a, b: (a - b) + b, 2),
    "C-(C-a)": (lambda a: 1.0 - (1.0 - a), 1),
    "two-sum-error": (_two_sum_error, 2),
    "view": (lambda a, b: (a + b).reshape(64, 64).reshape(-1) - a, 2),
}


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16], ids=["float16", "bfloat16"])
@pytest.mark.parametrize("name", list(_HALF))
def test_a_half_precision_sum_is_rounded_before_the_subtraction(
    name: str, dtype: lucid.dtype, device_gpu_only: str
) -> None:
    fn, arity = _HALF[name]
    args = _half_operands(device_gpu_only, arity, dtype)
    assert _is_eager(fn, args), name


# What is left in half needs a rounding where nothing cancels: ``t - s`` of the
# Kahan step is read by a subtraction of another value, and the ``a + b`` inside
# the outer sum is not read by the term that cancels.  Of 4096 pairs, 529 / 888
# (float16 / bfloat16) and 641 / 1025 still differ.
@pytest.mark.skipif(
    not _SIMPLIFIER_FOLDS, reason="what a fused half chain keeps was measured on macOS 27"
)
@pytest.mark.xfail(
    strict=True,
    reason="LCD-1272: a fused half chain keeps a value nothing cancels against at float32",
)
@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16], ids=["float16", "bfloat16"])
@pytest.mark.parametrize("name", ["kahan-step", "recomputed-sum"])
def test_a_half_chain_is_not_yet_rounded_op_by_op(
    name: str, dtype: lucid.dtype, device_gpu_only: str
) -> None:
    fn, arity = {"kahan-step": (_kahan_step, 2), "recomputed-sum": _RECOMPUTED["sum-of-three"]}[
        name
    ]
    assert _is_eager(fn, _half_operands(device_gpu_only, arity, dtype))


@pytest.mark.skipif(
    not _SIMPLIFIER_FOLDS, reason="what a fused half chain keeps was measured on macOS 27"
)
@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16], ids=["float16", "bfloat16"])
def test_an_ordinary_sum_is_not_committed(dtype: lucid.dtype, device_gpu_only: str) -> None:
    """The control: a commit would round ``a + b`` early and make this eager's.

    A sum with no term to cancel stays inside the fused kernel, which is what
    makes a compiled chain fast; it rounds once where eager rounds twice.
    """

    def fn(a: lucid.Tensor, b: lucid.Tensor, c: lucid.Tensor) -> lucid.Tensor:
        return (a + b) + c

    assert not _is_eager(fn, _half_operands(device_gpu_only, 3, dtype))


@pytest.mark.skipif(
    not _SIMPLIFIER_FOLDS, reason="what a fused half chain keeps was measured on macOS 27"
)
@pytest.mark.parametrize("name", ["softplus", "elu"])
def test_a_half_activation_keeps_its_wide_intermediate(name: str, device_gpu_only: str) -> None:
    """``softplus`` and ``elu`` commit an inner ``1 + e^x`` that no user wrote.

    It stays at the fused kernel's float32 width: over every finite float16 input the
    result is the float32 one, rounded once.  Rounding the inner sum to half moved 2388
    and 1616 of them (LCD-1038 review).
    """
    fn = getattr(nn.functional, name)
    every = struct.unpack("<65536e", struct.pack("<65536H", *range(65536)))
    x = lucid.tensor(
        [v for v in every if math.isfinite(v)], dtype=lucid.float16, device=device_gpu_only
    )
    got = _compiled(fn, [x]).to(lucid.float32)
    want = fn(x.to(lucid.float32)).to(lucid.float16).to(lucid.float32)
    assert int((got != want).sum().item()) <= 4


def _complex_operands(device: str) -> list[lucid.Tensor]:
    a, b, c = _operands(device, 3)
    return [lucid.complex(a, b), lucid.complex(b, c)]


_COMPLEX: dict[str, _Fn] = {
    "(z+w)-z": lambda z, w: (z + w) - z,
    "(z+w)-w": lambda z, w: (z + w) - w,
    "z-(z-w)": lambda z, w: z - (z - w),
    "(z-w)+w": lambda z, w: (z - w) + w,
    "(z+1)-1": lambda z, w: (z + 1.0) - 1.0,
    "(z+c)-c": lambda z, w: (z + (1e6 + 2e6j)) - (1e6 + 2e6j),
    "c-(c-z)": lambda z, w: (1e6 + 2e6j) - ((1e6 + 2e6j) - z),
    "(z+r)-r": lambda z, w: (z + w.real) - w.real,
    "view": lambda z, w: (z + w).reshape(64, 64).reshape(-1) - z,
    "real-of": lambda z, w: (z + w).real - z.real,
    "imag-of": lambda z, w: (z + w).imag - z.imag,
}


@pytest.mark.parametrize("name", list(_COMPLEX))
def test_a_complex_sum_keeps_its_rounding(name: str, device_gpu_only: str) -> None:
    want, got = _eager_and_compiled(_COMPLEX[name], _complex_operands(device_gpu_only))
    if want.dtype == lucid.complex64:
        assert _differing(got.real, want.real) == 0, f"{name}: real lane"
        assert _differing(got.imag, want.imag) == 0, f"{name}: imaginary lane"
    else:
        assert _differing(got, want) == 0, name


def _compiled_gradient_is_eagers(fn: _Fn, values: list[float], b: list[float], device: str) -> None:
    """``make_step`` of ``sum(fn(p, b) * target)`` gives eager's gradient of ``p``."""

    class _Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(lucid.tensor(values, device=device))

        def forward(self, b: lucid.Tensor) -> lucid.Tensor:
            return fn(self.p, b).sum().reshape(1)

    def loss(out: lucid.Tensor, target: lucid.Tensor) -> lucid.Tensor:
        return (out * target).sum()

    other = lucid.tensor(b, device=device)
    target = lucid.ones(1, device=device)
    eager = _Probe()
    loss(eager(other), target).backward()
    model = _Probe()
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        step = make_step(model, loss)
        step(other, target).backward()
    assert not step.eager_only
    assert model.p.grad is not None and eager.p.grad is not None
    assert model.p.grad.tolist() == eager.p.grad.tolist()


def test_the_gradient_through_a_viewed_sum_is_eagers(device_gpu_only: str) -> None:
    def fn(p: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
        return ((p + b).reshape(2, 2).reshape(-1) - p) * p

    _compiled_gradient_is_eagers(fn, [1e-8, 0.5, -3.0, 1e6], [1.0, 2.0, 0.25, 7.0], device_gpu_only)


class _CancellingBackward(Function):
    """The backward is ``(x + g).reshape(...) - x``: a cancelling sum seen through views."""

    _traced_backward = True

    @staticmethod
    def forward(ctx, h: lucid.Tensor) -> lucid.Tensor:
        ctx.save_for_backward(h)
        return h * 1.0

    @staticmethod
    def backward(ctx, g: lucid.Tensor) -> lucid.Tensor:
        (h,) = ctx.saved_tensors
        return (h + g).reshape(2, 2).reshape(-1) - h


def test_a_custom_backward_region_keeps_the_rounding_of_a_cancelling_sum(
    device_gpu_only: str,
) -> None:
    """With ``g = 1e-8`` eager rounds ``x + g`` to ``x`` and answers 0; folded, it is ``g``."""

    def fn(p: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
        return _CancellingBackward.apply(p) * b

    _compiled_gradient_is_eagers(fn, [1.0, 2.0, 3.0, 4.0], [1e-8] * 4, device_gpu_only)
