"""Matrix rows, losses, arg reductions, stages and backward regions at rank 5+ (LCD-1267).

``RankCanon`` (``lucid/_C/compile/RankCanon.h``) reads the leading axes of ``linear`` as one
row index, the operands of ``mse_loss`` / ``huber_loss`` / ``all`` / ``any`` flat, ``argmax``
/ ``argmin`` between two merged runs; runs a ``flip`` / ``roll`` of separated axes one group
at a time; rewrites the ops of a custom-backward region, forward and backward; and names a
rank-5+ output that carries a symbolic batch at rank 4.

The IR is read with no GPU; values and gradients compare the rewritten graph with eager and
with the unrewritten one.
"""

import math
import os
import warnings
from collections.abc import Callable
from unittest import mock

import pytest

import lucid
import lucid.compile as lc
import lucid.nn as nn
import lucid.nn.functional as F
import lucid.optim as optim
from lucid._C import engine as _C_engine
from lucid.compile import fused_step, make_step
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.compile._core.trace_context import recording
from lucid.compile._entry.decode_step import compiled_decode_step
from lucid.test._fixtures.devices import metal_available
from lucid.test.unit.compile.test_compiled_decode import _D, _L, _MaskedDecoder
from lucid.test.unit.compile._helpers import COMPILE_DEVICE, to_metal
from lucid.test.unit.compile._rank_twins import Side, _filled, emitted
from lucid.test.unit.compile.test_rank_canonical_movement import (
    _TOL,
    _canon,
    _check_step,
    _close,
    _default_gate,
    _forward,
    _named,
    _on_metal,
    _only,
    _same,
    _shape,
)
from lucid.utils.cache import StaticCache

__all__ = ["_default_gate"]  # the autouse fixture that pins the lead gate

ENV = "LUCID_COMPILE_RANK_CANON_MIN_LEAD"

needs_metal = pytest.mark.skipif(not metal_available(), reason="compile needs Metal")

pytestmark = pytest.mark.filterwarnings(
    "error::lucid.compile._core.fallback.CompileFallbackWarning"
)

Shape = tuple[int, ...]
Op = Callable[[lucid.Tensor], lucid.Tensor]

R5: Shape = (3, 4, 2, 3, 4)
R6: Shape = (3, 2, 4, 3, 2, 4)
_SHAPES = {"rank5": R5, "rank6": R6}
_DTYPES = [lucid.float32, lucid.float16, lucid.bfloat16]


def _weights(t: lucid.Tensor, out: int = 5) -> tuple[lucid.Tensor, lucid.Tensor]:
    """A weight and a bias for ``t``'s last axis, on its device and in its dtype."""
    in_ = t.shape[-1]
    w = lucid.arange(out * in_, dtype=lucid.float32).reshape(out, in_) * 0.07 - 0.3
    b = lucid.arange(out, dtype=lucid.float32) * 0.11 - 0.2
    return w.to(t.device).to(t.dtype), b.to(t.device).to(t.dtype)


def _linear(t: lucid.Tensor) -> lucid.Tensor:
    return F.linear(t, *_weights(t))


def _linear_no_bias(t: lucid.Tensor) -> lucid.Tensor:
    return F.linear(t, _weights(t)[0])


def _target(t: lucid.Tensor) -> lucid.Tensor:
    return t * 0.5 + 1.0


def _scaled(flag: Callable[[lucid.Tensor], lucid.Tensor]) -> Op:
    return lambda t: t * flag(t).to(t.dtype)


# ── the IR ────────────────────────────────────────────────────────────────────────────


def test_linear_reads_its_leading_axes_as_one() -> None:
    node = _only(_canon(_linear, _filled(R5)), "linear")
    assert _shape(node) == (72, 5)
    fused = _canon(_linear, _filled(R5), dynamic=True)
    assert _shape(_only(fused, "linear")) == (3, 24, 5)


@pytest.mark.parametrize("name", ["mse_loss", "huber_loss"])
def test_a_loss_reads_its_operands_flat(name: str) -> None:
    loss = getattr(F, name)
    x = _filled(R5)
    none = _canon(lambda t: loss(t, _target(t), reduction="none"), x)
    assert _shape(_only(none, name)) == (288,)
    mean = _canon(lambda t: loss(t, _target(t)), x)
    node = _only(mean, name)
    assert _shape(node) == ()
    # the reduced loss keeps its id: nothing is viewed back
    assert mean[-1].name == name


@pytest.mark.parametrize("name", ["argmax", "argmin"])
def test_an_arg_reduction_runs_between_two_merged_runs(name: str) -> None:
    reduce = getattr(lucid, name)
    x = _filled(R5)
    node = _only(_canon(lambda t: reduce(t, 2), x), name)
    assert _shape(node) == (12, 12) and node.attrs["axis"] == 1
    kept = _only(_canon(lambda t: reduce(t, -1, keepdim=True), x), name)
    assert _shape(kept) == (72, 1) and kept.attrs["axis"] == 1


def test_a_truth_reduction_reads_its_operand_flat() -> None:
    ops = _canon(lambda t: lucid.all(t > 1.0), _filled(R5))
    assert _shape(_only(ops, "greater")) == (288,)
    assert _only(ops, "all").inputs[0] == _only(ops, "greater").outputs[0].id


def test_a_flip_of_separated_axes_is_one_flip_per_group() -> None:
    ops = _canon(lambda t: lucid.flip(t, [0, 2, 4]), _filled(R5))
    flips = _named(ops, "flip")
    assert [_shape(n) for n in flips] == [(3, 96), (12, 2, 12), (72, 4)]
    assert [list(n.attrs["dims"]) for n in flips] == [[0], [1], [1]]


def test_a_roll_of_separated_axes_is_one_roll_per_axis() -> None:
    ops = _canon(lambda t: lucid.roll(t, [1, -1], [1, 3]), _filled(R5))
    rolls = _named(ops, "roll")
    assert [_shape(n) for n in rolls] == [(3, 4, 24), (24, 3, 4)]
    assert [list(n.attrs["shifts"]) for n in rolls] == [[1], [2]]


@pytest.mark.parametrize(
    "fn",
    [
        lambda t: lucid.flip(t, [1, 3]),
        lambda t: lucid.roll(t, [1, 1], [1, 3]),
    ],
    ids=["flip", "roll"],
)
def test_the_stages_need_the_costly_lead(fn: Op) -> None:
    # lead 96 passes the free gate (64) and not the costly one (256)
    ops = _canon(fn, _filled((96, 2, 2, 2, 2)), gate=None)
    name = "flip" if _named(ops, "flip") else "roll"
    assert _shape(_only(ops, name)) == (96, 2, 2, 2, 2)


def test_a_flag_of_a_reduced_loss_keeps_its_own_shape() -> None:
    """A scalar result is no layout for the rank-5 reader behind it to take."""
    ops = _canon(lambda t: F.mse_loss(t, _target(t)) * t, _filled(R5))
    assert [len(_shape(n)) for n in _named(ops, "mul")][-1] <= 4
    assert _shape(ops[-1]) == R5


# ── custom-backward regions ──────────────────────────────────────────────────────────


class _Scaled(lucid.autograd.Function):
    _traced_backward = True

    @staticmethod
    def forward(ctx: lucid.autograd.FunctionCtx, h: lucid.Tensor) -> lucid.Tensor:
        ctx.save_for_backward(h)
        return h * 2.0 + h * h

    @staticmethod
    def backward(ctx: lucid.autograd.FunctionCtx, g: lucid.Tensor) -> lucid.Tensor:
        (h,) = ctx.saved_tensors
        return g * (h * 2.0 + 2.0)


def _through_a_region(t: lucid.Tensor) -> lucid.Tensor:
    """A region between two rewritten ops, with a reader of its forward's operand."""
    y = t * 1.0
    return _Scaled.apply(y) + y


def test_a_region_is_rewritten_forward_and_backward() -> None:
    x = _on_metal(_filled(R5), lucid.float32)
    x.requires_grad_(True)
    with mock.patch.dict(os.environ, {ENV: "0"}):
        with recording(watch=(x,)) as tracer:
            _through_a_region(x).sum()
        graph, feeds = tracer.graph, tracer.external_feeds
        result = _C_engine.compile.canonicalize_rank(graph, feeds, False)
    (region,) = result.vjp_regions
    computed = [n for n in region.bwd_ops if n.name in ("mul", "add")]
    assert computed and all(len(n.outputs[0].shape) <= 4 for n in computed)
    inside = result.ops[region.fwd_begin : region.fwd_end]
    assert all(len(n.outputs[0].shape) <= 4 for n in inside if n.name in ("mul", "add"))
    # No view made inside the region is read outside it: it would pass no gradient on.
    made = {m.id for n in inside if n.name == "reshape" for m in n.outputs}
    declared = {m.id for n in graph.ops for m in n.outputs}
    outside = result.ops[: region.fwd_begin] + result.ops[region.fwd_end :]
    assert not (made - declared) & {i for n in outside for i in n.inputs}


# ── values and gradients ──────────────────────────────────────────────────────────────

#: ``(op, the recorded op, exact)``; ``exact`` ops are bit-identical to eager.  A loss is
#: held bit-identical to the unrewritten graph only: compiled, a half loss is computed in
#: half precision whatever the rank.
_OPS: dict[str, tuple[Op, str, bool]] = {
    "linear": (_linear, "linear", False),
    "linear_no_bias": (_linear_no_bias, "linear", False),
    "mse_none": (lambda t: F.mse_loss(t, _target(t), reduction="none"), "mse_loss", False),
    "mse_sum": (lambda t: F.mse_loss(t, _target(t), reduction="sum"), "mse_loss", False),
    "mse_mean": (lambda t: F.mse_loss(t, _target(t)), "mse_loss", False),
    "huber_none": (
        lambda t: F.huber_loss(t, _target(t), reduction="none", delta=0.7),
        "huber_loss",
        False,
    ),
    "huber_mean": (lambda t: F.huber_loss(t, _target(t)), "huber_loss", False),
    "argmax_mid": (_scaled(lambda t: lucid.argmax(t, 2, keepdim=True)), "argmax", True),
    "argmin_last": (_scaled(lambda t: lucid.argmin(t, -1, keepdim=True)), "argmin", True),
    "argmax_first": (_scaled(lambda t: lucid.argmax(t, 0, keepdim=True)), "argmax", True),
    "all": (_scaled(lambda t: lucid.all(t > -100.0)), "all", True),
    "any": (_scaled(lambda t: lucid.any(t > 2.0)), "any", True),
    "flip_apart": (lambda t: lucid.flip(t, [1, 3]), "flip", True),
    "flip_thrice": (lambda t: lucid.flip(t, [0, 2, 4]), "flip", True),
    "roll_apart": (lambda t: lucid.roll(t, [1, -1], [1, 3]), "roll", True),
}


@needs_metal
@pytest.mark.usefixtures("inference")
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("shape_name", sorted(_SHAPES))
@pytest.mark.parametrize("name", sorted(_OPS))
def test_the_forward_matches_eager_and_the_unrewritten_graph(
    name: str, shape_name: str, dtype: lucid.dtype
) -> None:
    op, _, exact = _OPS[name]
    x = _on_metal(_filled(_SHAPES[shape_name], 0.3), dtype)
    fn: Op = lambda t: op(t * 1.0) + 0.0
    want = fn(x)
    on = _forward(fn, (x,), "0")
    off = _forward(fn, (x,), "-1")
    if exact:
        _same(on, want, "rewritten vs eager")
        _same(on, off, "rewritten vs unrewritten")
    else:
        if name in ("mse_none", "huber_none"):
            _same(on, off, "rewritten vs unrewritten")
        else:
            _close(on, off, _TOL[dtype] * 4, "rewritten vs unrewritten")
        _close(on, want, _TOL[dtype] * 8, "rewritten vs eager")


@needs_metal
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("shape_name", sorted(_SHAPES))
@pytest.mark.parametrize("name", sorted(n for n in _OPS if not n.startswith("linear")))
def test_the_step_matches_eager_and_the_unrewritten_graph(
    name: str, shape_name: str, dtype: lucid.dtype
) -> None:
    op, _, _ = _OPS[name]
    _check_step(op, False, _SHAPES[shape_name], dtype)


class _Head(nn.Module):
    """A rank-5+ ``linear``, so the step differentiates its input, weight and bias."""

    def __init__(self, shape: Shape, dtype: lucid.dtype, bias: bool) -> None:
        super().__init__()
        self.x = nn.Parameter(_on_metal(_filled(shape, 0.2), dtype))
        lin = nn.Linear(shape[-1], 5, bias=bias)
        w, b = _weights(self.x)
        lin.weight = nn.Parameter(w)
        if bias:
            lin.bias = nn.Parameter(b)
        self.lin = lin

    def forward(self, s: lucid.Tensor) -> lucid.Tensor:
        return self.lin(self.x * s)


def _square_sum(y: lucid.Tensor) -> lucid.Tensor:
    return (y * y).sum()


def _train_one(
    make: Callable[[], nn.Module],
    loss_fn: Callable[[lucid.Tensor], lucid.Tensor],
    arg: lucid.Tensor,
    gate: str | None,
) -> tuple[lucid.Tensor, dict[str, lucid.Tensor]]:
    """One forward and backward, compiled at ``gate`` or eager when it is None."""
    model = to_metal(make())
    if gate is None:
        loss = loss_fn(model(arg))
        loss.backward()
    else:
        with mock.patch.dict(os.environ, {ENV: gate}):
            _C_engine.compile.session_cache_clear()
            loss = make_step(model, loss_fn)(arg)
            loss.backward()
    return loss, {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def _agree(
    make: Callable[[], nn.Module],
    dtype: lucid.dtype,
    loss_fn: Callable[[lucid.Tensor], lucid.Tensor] = _square_sum,
) -> None:
    arg = _on_metal(lucid.ones(1), dtype)
    want, want_grads = _train_one(make, loss_fn, arg, None)
    for gate in ("0", "-1"):
        loss, grads = _train_one(make, loss_fn, arg, gate)
        _close(loss, want, _TOL[dtype] * 8, f"loss, gate {gate}")
        assert grads.keys() == want_grads.keys()
        for pname, grad in grads.items():
            scale = max(float(want_grads[pname].to(lucid.float32).abs().max().item()), 1.0)
            _close(grad / scale, want_grads[pname] / scale, _TOL[dtype] * 8, f"{pname} {gate}")


@needs_metal
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("shape_name", sorted(_SHAPES))
def test_a_rank_5_linear_trains_like_eager(
    shape_name: str, dtype: lucid.dtype, bias: bool
) -> None:
    _agree(lambda: _Head(_SHAPES[shape_name], dtype, bias), dtype)


class _Region(nn.Module):
    def __init__(self, fn: Op, shape: Shape, dtype: lucid.dtype) -> None:
        super().__init__()
        self.fn = fn
        self.x = nn.Parameter(_on_metal(_filled(shape, 0.4), dtype))

    def forward(self, s: lucid.Tensor) -> lucid.Tensor:
        return self.fn(self.x * s)


@needs_metal
@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float16], ids=str)
@pytest.mark.parametrize("shape_name", sorted(_SHAPES))
@pytest.mark.parametrize("fn", [_through_a_region, lucid.lgamma], ids=["region", "lgamma"])
def test_a_region_trains_like_eager(fn: Op, shape_name: str, dtype: lucid.dtype) -> None:
    _agree(lambda: _Region(fn, _SHAPES[shape_name], dtype), dtype)


@needs_metal
@pytest.mark.usefixtures("inference")
def test_the_fused_linear_kernels_match_eager() -> None:
    x = _on_metal(_filled(R5, 0.3), lucid.float32)
    w, b = _weights(x)
    for kind in ("relu", "gelu"):
        model = to_metal(nn.FusedLinear(R5[-1], 5, activation=kind)).eval()
        model.weight = nn.Parameter(w, requires_grad=False)
        model.bias = nn.Parameter(b, requires_grad=False)
        fn: Op = lambda t, m=model: m(t * 1.0) + 0.0
        _close(_forward(fn, (x,), "0"), fn(x), 3e-4, kind)


# ── NaN, ties, int64, empty, views ────────────────────────────────────────────────────


def _awkward(dtype: lucid.dtype) -> lucid.Tensor:
    """Rows holding ties, both zeros, NaN and both infinities."""
    row = [0.0, -0.0, 1.0, float("nan"), -0.0, 1.0, float("inf"), 1.0, float("-inf"), 0.0]
    values = [row[(k * 7) % 10] for k in range(math.prod(R5))]
    return _on_metal(lucid.tensor(values).reshape(*R5), dtype)


@needs_metal
@pytest.mark.usefixtures("inference")
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("axis", [0, 2, -1])
@pytest.mark.parametrize("name", ["argmax", "argmin"])
def test_ties_zeros_and_nan_pick_eagers_index(
    name: str, axis: int, dtype: lucid.dtype
) -> None:
    x = _awkward(dtype)
    fn: Op = lambda t: getattr(lucid, name)(t * 1.0, axis)
    want = fn(x)
    for gate in ("0", "-1"):
        _same(_forward(fn, (x,), gate), want, gate)


@needs_metal
@pytest.mark.usefixtures("inference")
def test_int64_values_keep_their_width() -> None:
    n = math.prod(R5)
    x = (lucid.arange(n, dtype=lucid.int64) % 17 + 2**40).reshape(*R5).to(COMPILE_DEVICE)
    fns: list[Op] = [
        lambda t: lucid.argmax(t + 0, 2),
        lambda t: lucid.flip(t + 0, [1, 3]),
        lambda t: lucid.roll(t + 0, [1, 1], [1, 3]),
        lambda t: lucid.all(t > 2**40),
    ]
    for fn in fns:
        want = fn(x)
        got = _forward(fn, (x,), "0")
        assert got.dtype == want.dtype
        assert got.reshape(-1).tolist() == want.reshape(-1).tolist()


@needs_metal
@pytest.mark.usefixtures("inference")
def test_views_and_both_readers_of_one_value() -> None:
    x = _on_metal(_filled((4, 3, 2, 3, 4), 0.5), lucid.float32)

    def fn(t: lucid.Tensor) -> lucid.Tensor:
        y = t.transpose(1, 2) * 1.0
        z = lucid.flip(y, [1, 3])
        return z.reshape(4, -1) + lucid.argmax(y, -1, keepdim=True).to(t.dtype).reshape(4, -1).sum()

    _same(_forward(fn, (x,), "0"), fn(x), "views")


def test_an_empty_operand_is_left_alone() -> None:
    x = lucid.zeros((3, 0, 2, 3, 4))
    ops = _canon(lambda t: lucid.all(t > 0.0), x)
    assert len(_only(ops, "all").inputs) == 1
    assert not _named(ops, "reshape")


# ── AOT and a symbolic batch ──────────────────────────────────────────────────────────


@needs_metal
@pytest.mark.usefixtures("inference")
def test_an_aot_round_trip_of_staged_and_row_ops(tmp_path: object) -> None:
    x = _on_metal(_filled((64, 2, 3, 2, 4), 0.2), lucid.float32)

    def fn(t: lucid.Tensor) -> lucid.Tensor:
        # one feed: a reloaded package with several of differing shapes is refused anyway
        y = lucid.flip(t * 1.0, [1, 3])
        return F.mse_loss(y, _target(y), reduction="none") * lucid.argmax(y, 2, keepdim=True)

    with mock.patch.dict(os.environ, {ENV: "0"}):
        compiled = lc.compile(fn)
        want = compiled(x)
        path = os.path.join(str(tmp_path), "rows")
        assert lc.save_compiled(compiled, path) is True
        got = lc.load_compiled(path)(x)
    _same(got, want, "restored")
    _close(got, fn(x), 3e-4, "eager")


@needs_metal
@pytest.mark.usefixtures("inference")
@pytest.mark.parametrize("gate", [None, "0"], ids=["default", "gate0"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_a_symbolic_batch_rank_5_output(dtype: lucid.dtype, gate: str | None) -> None:
    def fn(t: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
        y = t * 2.0 - 3.0
        return y, y.sum()

    with mock.patch.dict(os.environ, {} if gate is None else {ENV: gate}):
        _C_engine.compile.session_cache_clear()
        compiled = lc.compile(fn, dynamic=True)
        for batch in (96, 96, 7, 128, 96, 1, 2):
            x = _on_metal(_filled((batch, 3, 2, 4, 2), 0.01 * batch), dtype)
            got, total = compiled(x)
            want, want_total = fn(x)
            assert tuple(got.shape) == (batch, 3, 2, 4, 2)
            _same(got, want, f"batch {batch}")
            _close(total, want_total, _TOL[dtype] * 8, f"sum {batch}")


@needs_metal
def test_a_dynamic_output_is_named_at_rank_4_behind_its_batch() -> None:
    """The result's type in the emitted graph: ``[-1, lead, a, b]``, not the rank-5 one."""
    x = _on_metal(_filled((96, 3, 2, 4, 2)), lucid.float32)
    nodes = emitted(Side(lambda t: t * 2.0, (x,)), "0", dynamic=True)
    assert [shape for _, shape in nodes[0][3]] == [[-1, 6, 4, 2]]


@needs_metal
@pytest.mark.usefixtures("inference")
def test_a_zero_batch_after_the_first_call_runs_eagerly() -> None:
    """MPSGraph aborts the process on a zero-size buffer; every entry answers eagerly."""

    def fn(t: lucid.Tensor) -> lucid.Tensor:
        return t * 2.0

    _C_engine.compile.session_cache_clear()
    compiled = lc.compile(fn, dynamic=True)
    for batch, inner in ((6, 3), (0, 3), (6, 0), (6, 3), (0, 3)):
        x = _on_metal(lucid.ones(batch, inner, 2, 4, 2), lucid.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CompileFallbackWarning)
            got = compiled(x)
        assert tuple(got.shape) == (batch, inner, 2, 4, 2)
        _same(got, fn(x), f"batch {batch}")


@needs_metal
@pytest.mark.usefixtures("inference")
def test_a_zero_batch_is_refused_by_a_loaded_dynamic_executable(tmp_path: object) -> None:
    compiled = lc.compile(lambda t: t * 2.0, dynamic=True)
    for batch in (5, 3):
        compiled(_on_metal(lucid.ones(batch, 3, 2, 4, 2), lucid.float32))
    path = os.path.join(str(tmp_path), "zero")
    assert lc.save_compiled(compiled, path) is True
    restored = lc.load_compiled(path)
    for shape in ((0, 3, 2, 4, 2), (5, 0, 2, 4, 2)):
        with pytest.raises(ValueError, match="zero-size|expects shape"):
            restored(_on_metal(lucid.zeros(*shape), lucid.float32))


@needs_metal
@pytest.mark.usefixtures("inference")
def test_one_output_off_the_batch_axis_leaves_the_others_named() -> None:
    """The gate keeps such a call static today; past it, each result binds by its own type."""

    def fn(t: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
        return t * 2.0, t.transpose(0, 1) * 3.0

    _C_engine.compile.session_cache_clear()
    compiled = lc.compile(fn, dynamic=True)
    x = _on_metal(_filled((96, 3, 2, 4, 2)), lucid.float16)
    with mock.patch.object(type(compiled), "_want_symbolic", return_value=True):
        for _ in range(2):
            for got, want in zip(compiled(x), fn(x), strict=True):
                _same(got, want, "two outputs")
    (entry,) = [e for _, e in compiled._cache.items()]
    assert entry.exe is not None


@needs_metal
@pytest.mark.parametrize("entry", ["make_step", "fused_step", "compiled_step"])
@pytest.mark.parametrize("shape", [(0, 3, 2, 4, 2), (6, 0, 2, 4, 2)], ids=["batch", "inner"])
def test_a_zero_size_second_call_of_a_step_does_not_abort(
    entry: str, shape: tuple[int, ...]
) -> None:
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(_on_metal(lucid.ones(4, 2), lucid.float32))

        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            return x * self.p

    model = to_metal(_M())
    if entry == "make_step":
        step: Callable[[lucid.Tensor], object] = make_step(model, _square_sum, dynamic=True)
    elif entry == "fused_step":
        opt = optim.SGD(model.parameters(), lr=0.1)
        step = fused_step(model, _square_sum, opt)
    else:
        step = lambda x: lc.compiled_step(model, x, _square_sum)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        for dims in ((6, 3, 2, 4, 2), shape, (6, 3, 2, 4, 2)):
            x = _on_metal(lucid.ones(*dims), lucid.float32)
            if entry == "compiled_step" and 0 in dims:  # no eager twin to fall back to
                with pytest.raises(RuntimeError, match="zero-size"):
                    step(x)
            else:
                step(x)


@needs_metal
@pytest.mark.usefixtures("inference")
def test_a_symbolic_batch_aot_round_trip_of_a_rank_5_output(tmp_path: object) -> None:
    def fn(t: lucid.Tensor) -> lucid.Tensor:
        return t * 2.0 + 1.0

    with mock.patch.dict(os.environ, {ENV: "0"}):
        compiled = lc.compile(fn, dynamic=True)
        for batch in (5, 3):
            compiled(_on_metal(_filled((batch, 3, 2, 4, 2)), lucid.float32))
        path = os.path.join(str(tmp_path), "dyn")
        if not lc.save_compiled(compiled, path):
            pytest.skip("a dynamic-batch entry is not exported")
        restored = lc.load_compiled(path)
        for batch in (5, 9):
            x = _on_metal(_filled((batch, 3, 2, 4, 2), 0.1), lucid.float32)
            got = restored(x)
            assert tuple(got.shape) == (batch, 3, 2, 4, 2)
            _same(got, fn(x), f"batch {batch}")


@needs_metal
def test_a_symbolic_batch_step_on_rank_5_matches_eager() -> None:
    """The step's loss and rank-5 output under a symbolic batch, at two batch sizes."""

    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(_on_metal(_filled((3, 2, 4, 2), 0.3), lucid.float32))

        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            return x * self.p

    with mock.patch.dict(os.environ, {ENV: "0"}):
        _C_engine.compile.session_cache_clear()
        model = to_metal(_M())
        step = make_step(model, _square_sum, dynamic=True)
        for batch in (6, 6, 11):
            x = _on_metal(_filled((batch, 3, 2, 4, 2), 0.02 * batch), lucid.float32)
            model.zero_grad()
            loss = step(x)
            loss.backward()
            ref = _M()
            ref = to_metal(ref)
            want = _square_sum(ref(x))
            want.backward()
            _close(loss, want, 3e-4, f"loss {batch}")
            _close(model.p.grad / 100.0, ref.p.grad / 100.0, 3e-3, f"grad {batch}")


@needs_metal
@pytest.mark.usefixtures("inference")
def test_a_zero_batch_after_a_compiled_decode_step_does_not_abort() -> None:
    """A batch-0 token on a warm step ends as the eager call does: an answer or an exception."""
    lucid.manual_seed(0)
    model = _MaskedDecoder().to(COMPILE_DEVICE).eval()
    cache = StaticCache(_L)

    def fwd(h: lucid.Tensor, cp: lucid.Tensor) -> lucid.Tensor:
        return model(h, cache, cp)

    step = compiled_decode_step(fwd, cache)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        for pos in range(3):
            cp = lucid.tensor([pos], device=COMPILE_DEVICE).long()
            step(lucid.ones(1, 1, _D, device=COMPILE_DEVICE), cp).eval()
        empty = lucid.zeros(0, 1, _D, device=COMPILE_DEVICE)
        cp = lucid.tensor([3], device=COMPILE_DEVICE).long()
        try:
            out = step(empty, cp)
        except (RuntimeError, ValueError):
            return
        assert out.shape[0] == 0
