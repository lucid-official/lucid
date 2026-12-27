"""``lucid.compile(fn, dynamic=True)`` answers as eager at every batch size (LCD-1283).

One symbolic executable serves every batch, so a size read off a tensor at build time,
an op that moves or resizes axis 0, or a result the runner resizes by a wrong rule shows
only at a batch other than the traced one, or when the traced batch equals another axis.
"""

import io
from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.compile as lc
from lucid.compile._entry.module import CompiledModule
from lucid._C import engine as _C_engine
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.test._fixtures.devices import metal_available

pytestmark = [
    pytest.mark.skipif(not metal_available(), reason="compile needs Metal"),
    pytest.mark.usefixtures("inference"),
    pytest.mark.filterwarnings("ignore::lucid.compile._core.fallback.CompileFallbackWarning"),
]

Op = Callable[[lucid.Tensor], object]
Shape = tuple[int, ...]

#: Batch sizes of the calls in order; the first one is traced.  1, 3 and 4 equal other
#: axes of the operands below.
_ORDERS = ((2, 5, 1, 5), (1, 5, 2), (3, 4, 2), (4, 1, 3))


def _product(shape: Shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _batch(n: int, shape: Shape) -> lucid.Tensor:
    x = (lucid.arange(n * _product(shape), dtype=lucid.float32) * 0.37) % 1.9 - 0.4
    return x.reshape(n, *shape).to("metal")


def w(*shape: int) -> lucid.Tensor:
    x = (lucid.arange(_product(shape), dtype=lucid.float32) * 0.13) % 1.0 - 0.5
    return x.reshape(*shape).to("metal")


def shifted(t: lucid.Tensor) -> lucid.Tensor:
    """A shifted-window block: roll, window partition, attention in the window, reverse."""
    b, h, wd, c = t.shape
    r = lucid.roll(t, [-1, -1], [1, 2])
    q = r.reshape(b, h // 2, 2, wd // 2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, 4, c)
    a = lucid.softmax(q @ q.mT, -1) @ q
    y = a.reshape(b, h // 2, wd // 2, 2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, wd, c)
    return lucid.roll(y, [1, 1], [1, 2])


_V, _IMG, _M2, _SQ = (3, 4), (3, 8, 8), (6,), (4, 4)
_CASES: dict[str, tuple[Shape, Op]] = {}
for name, fn in {
    "roll1": lambda t: lucid.roll(t, [1], [1]),
    "rollneg": lambda t: lucid.roll(t, [-1], [-1]),
    "roll2": lambda t: lucid.roll(t, [1, 1], [1, 2]),
    "roll_zero": lambda t: lucid.roll(t, [4], [2]),
    "roll0": lambda t: lucid.roll(t, [1], [0]),
    "roll01": lambda t: lucid.roll(t, [1, 1], [0, 1]),
    "rollflat": lambda t: lucid.roll(t, 3),
    "flip1": lambda t: lucid.flip(t, [1]),
    "flip0": lambda t: lucid.flip(t, [0]),
    "cumsum0": lambda t: lucid.cumsum(t, 0),
    "cumsum1": lambda t: lucid.cumsum(t, 1),
    "cumprod0": lambda t: lucid.cumprod(t, 0),
    "cumprod2": lambda t: lucid.cumprod(t, 2),
    "cummax0": lambda t: lucid.cummax(t, 0)[0],
    "diff1": lambda t: lucid.diff(t, dim=1),
    "sort0": lambda t: lucid.sort(t, 0)[0],
    "sort1": lambda t: lucid.sort(t, 1)[0],
    "argsort0": lambda t: lucid.argsort(t, 0),
    "topk0": lambda t: lucid.topk(t, 1, 0)[0],
    "topk1": lambda t: lucid.topk(t, 2, 1)[1],
    "kth0": lambda t: lucid.kthvalue(t, 1, 0)[0],
    "median0": lambda t: lucid.median(t, 0)[0],
    "median1": lambda t: lucid.median(t, 1)[0],
    "argmax0": lambda t: lucid.argmax(t, 0),
    "softmax0": lambda t: lucid.softmax(t, 0),
    "slice1": lambda t: t[:, 1:, ::2],
    "slice0": lambda t: t[1:],
    "sel": lambda t: t[:, -1],
    "split1": lambda t: lucid.split(t, 1, 1)[2],
    "chunk2": lambda t: lucid.chunk(t, 2, 2)[1],
    "unbind1": lambda t: lucid.unbind(t, 1)[1],
    "cat1": lambda t: lucid.cat([t, t * 2], 1),
    "stack1": lambda t: lucid.stack([t, t + 1], 1),
    "tile1": lambda t: lucid.tile(t, (1, 2, 1)),
    "repint1": lambda t: lucid.repeat_interleave(t, 2, 1),
    "repint0": lambda t: lucid.repeat_interleave(t, 2, 0),
    "gather2": lambda t: lucid.gather(t, (t > 0).long(), 2),
    "gather0": lambda t: lucid.gather(t, (t * 0).long(), 0),
    "isel1": lambda t: lucid.index_select(t, 1, lucid.tensor([2, 0]).long().to("metal")),
    "diag": lambda t: lucid.diagonal(t, 0, 1, 2),
    "diag0": lambda t: lucid.diagonal(t, 0, 0, 1),
    "perm": lambda t: t.permute(0, 2, 1),
    "perm0": lambda t: t.permute(2, 0, 1),
    "flat": lambda t: t.flatten(1),
    "flat0": lambda t: t.flatten(0, 1),
    "unfold2": lambda t: t.unfold(2, 2, 1),
    "unfold0": lambda t: t.unfold(0, 1, 1),
    "tril": lucid.tril,
    "triu": lucid.triu,
    "unsq0": lambda t: t.unsqueeze(0),
    "movedim": lambda t: lucid.movedim(t, 1, 2),
    "reshape": lambda t: t.reshape(-1, 4),
    "pad": lambda t: F.pad(t, (1, 2)),
    "pad0": lambda t: F.pad(t, (0, 0, 0, 0, 1, 1)),
    "padr": lambda t: F.pad(t, (1, 1), mode="reflect"),
    "padp": lambda t: F.pad(t, (1, 1), mode="replicate"),
    "padc": lambda t: F.pad(t, (1, 1), mode="circular"),
    "outer_b": lambda t: lucid.einsum("bij,bkj->bik", t, t),
    "einsum0": lambda t: lucid.einsum("bij->ij", t),
    "tdot0": lambda t: lucid.tensordot(t, t, dims=([0, 2], [0, 2])),
    "matmul": lambda t: t @ w(4, 5),
    "linear": lambda t: F.linear(t, w(5, 4)),
    "layernorm": lambda t: F.layer_norm(t, [4]),
    "l2n": lambda t: F.normalize(t, dim=0),
    "vnorm0": lambda t: lucid.linalg.norm(t, dim=0),
    "var0": lambda t: lucid.var(t, 0),
    "lgamma": lambda t: lucid.lgamma(t.abs() + 1.0),
    "rot90": lambda t: lucid.rot90(t, 1, [1, 2]),
    "where": lambda t: lucid.where(t > 0, t, -t),
    "conv1d": lambda t: F.conv1d(t, w(2, 3, 3), padding=1),
    "mha": lambda t: F.scaled_dot_product_attention(t, t, t),
    "sdpa_causal": lambda t: F.scaled_dot_product_attention(t, t, t, is_causal=True),
    "maxpool1d": lambda t: F.max_pool1d(t, 2),
    "avgpool1d": lambda t: F.avg_pool1d(t, 2),
}.items():
    _CASES[name] = (_V, fn)
for name, fn in {
    "conv2d": lambda t: F.conv2d(t, w(4, 3, 3, 3), padding=1),
    "convT2d": lambda t: F.conv_transpose2d(t, w(3, 2, 3, 3)),
    "maxpool2d": lambda t: F.max_pool2d(t, 2),
    "avgpool2d": lambda t: F.avg_pool2d(t, 3, 2, 1),
    "adaptive": lambda t: F.adaptive_avg_pool2d(t, (2, 2)),
    "nearest": lambda t: F.interpolate(t, scale_factor=2, mode="nearest"),
    "bilinear": lambda t: F.interpolate(t, size=(5, 7), mode="bilinear"),
    "pixunshuf": lambda t: F.pixel_unshuffle(t, 2),
    "gnorm": lambda t: F.group_norm(t, 3),
    "inorm": lambda t: F.instance_norm(t),
    "unfoldF": lambda t: F.unfold(t, 2),
    "foldF": lambda t: F.fold(F.unfold(t, 2), (8, 8), 2),
    "gap": lambda t: t.mean((2, 3)),
    "reflect2d": lambda t: F.pad(t, (1, 1, 1, 1), mode="reflect"),
}.items():
    _CASES[name] = (_IMG, fn)
for name, fn in {
    "mm2": lambda t: t @ w(6, 3),
    "qr2": lambda t: lucid.linalg.qr(t + lucid.sin(t * 7.0))[1],
    "svd2": lambda t: lucid.linalg.svd(t + lucid.sin(t * 7.0))[1],
    "norm2": lambda t: lucid.linalg.norm(t),
    "tdot2": lambda t: lucid.tensordot(t, w(6, 2), dims=1),
    "diag2": lucid.diagonal,
    "outer": lambda t: lucid.outer(t.sum(1), t[0]),
    "bilinear2": lambda t: F.bilinear(t, t, w(2, 6, 6)),
    "cmean0": lambda t: lucid.complex(t, t * 0.5).mean(0).abs(),
    "cmean1": lambda t: lucid.complex(t, t * 0.5).mean(1).abs(),
}.items():
    _CASES[name] = (_M2, fn)
for name, fn in {
    "inv": lambda t: lucid.linalg.inv(t + 5.0 * lucid.eye(4, device="metal")),
    "det": lambda t: lucid.linalg.det(t + 2.0 * lucid.eye(4, device="metal")),
    "chol": lambda t: lucid.linalg.cholesky(t @ t.mT + lucid.eye(4, device="metal")),
    "matpow": lambda t: lucid.linalg.matrix_power(t, 3),
    "diag3": lambda t: lucid.diagonal(t, 0, 1, 2),
    "diag01": lambda t: lucid.diagonal(t, 0, 0, 1),
    "solve": lambda t: lucid.linalg.solve(t + 5.0 * lucid.eye(4, device="metal"), t),
}.items():
    _CASES[name] = (_SQ, fn)
_CASES["shifted_window"] = ((4, 4, 3), shifted)


def _same(got: object, want: object, why: str) -> None:
    gots = got if isinstance(got, tuple) else (got,)
    wants = want if isinstance(want, tuple) else (want,)
    assert len(gots) == len(wants), why
    for g, e in zip(gots, wants, strict=True):
        assert g.shape == e.shape, why
        if e.numel():
            a, b = g.to(lucid.float32), e.to(lucid.float32)
            # NaN is an answer (a one-element variance): both must give it there.
            both = lucid.isnan(a) & lucid.isnan(b)
            worst = float(lucid.where(both, lucid.zeros_like(a), a - b).abs().max().item())
            assert worst <= 2e-4, f"{why}: max abs diff {worst}"


@pytest.mark.parametrize("order", _ORDERS, ids=lambda o: "-".join(map(str, o)))
@pytest.mark.parametrize("name", sorted(_CASES))
def test_a_dynamic_compile_answers_as_eager(name: str, order: tuple[int, ...]) -> None:
    shape, fn = _CASES[name]
    compiled = lc.compile(fn, dynamic=True)
    for call, n in enumerate(order):
        x = _batch(n, shape)
        try:
            want = fn(x)
            lucid.eval(want)
        except Exception:  # the op has no answer at this batch size
            continue
        got = compiled(x)
        lucid.eval(got)
        _same(got, want, f"{name}: call {call}, batch {n}")


#: Cases whose one executable must keep serving every batch size.
_SYMBOLIC = ("linear", "sort1", "cumsum1", "softmax0", "slice1", "cat1", "mha", "pad")


@pytest.mark.parametrize("name", _SYMBOLIC)
def test_an_op_that_keeps_the_batch_stays_symbolic(name: str) -> None:
    shape, fn = _CASES[name]
    compiled = lc.compile(fn, dynamic=True)
    for n in (2, 5):
        compiled(_batch(n, shape))
    assert compiled.cache_info()["entries"] == 1


def test_a_batch_of_one_first_does_not_settle_the_other_sizes() -> None:
    compiled = lc.compile(lambda t: t * 2.0, dynamic=True)
    for n in (1, 3, 5):
        compiled(_batch(n, (3, 4)))
    assert compiled.cache_info()["entries"] == 2  # batch 1, and every other size


def test_a_lowering_declined_after_the_first_moves_to_per_shape_keys() -> None:
    # Traced at batch 1 the axis-0 unsqueeze settles nothing; at 5 its
    # symbolic lowering declines, and the static entry must not answer 2.
    compiled = lc.compile(lambda t: t.unsqueeze(0), dynamic=True)
    for n in (1, 5, 2, 3):
        x = _batch(n, (3, 4))
        _same(compiled(x), x.unsqueeze(0), f"batch {n}")
    assert compiled.cache_info()["entries"] == 4


class _WithParameter(nn.Module):
    """A result that is no batch at all, as long as the traced batch."""

    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(lucid.ones(4).to("metal"))

    def forward(self, x: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
        return x * self.p, self.p + 1.0


def test_a_result_as_long_as_the_traced_batch_keeps_its_own_length() -> None:
    model = _WithParameter().eval()
    compiled = lc.compile(model, dynamic=True)
    for n in (4, 6, 2):
        x = _batch(n, (3, 4))
        _same(compiled(x), model(x), f"batch {n}")


# Results that are no batch: what a buffer or a fixed argument gives keeps its
# own size, however long the traced batch was (LCD-1285).


class _Buffered(nn.Module):
    """``fn(x, buffer)``, with a linear layer for the cases that want one."""

    def __init__(
        self, buffer: lucid.Tensor, fn: Callable[[nn.Module, lucid.Tensor], object]
    ) -> None:
        super().__init__()
        self.register_buffer("b", buffer)
        self.linear = nn.Linear(4, 4)
        self.fn = fn

    def forward(self, x: lucid.Tensor) -> object:
        return self.fn(self, x)


def _ramp(*shape: int) -> lucid.Tensor:
    return w(*shape).to("cpu")


#: name → (buffer shape, function, sample shape, whether one executable serves).
_BUFFERED: dict[str, tuple[Shape, Callable[..., object], Shape, bool]] = {
    "buffer-alone": ((4,), lambda m, x: (x * m.b, m.b * 2), (4,), True),
    "times-buffer": ((4,), lambda m, x: x * m.b, (4,), True),
    "matrix-buffer": ((3, 4), lambda m, x: m.b * x, (3, 4), True),
    "beside-linear": ((4,), lambda m, x: (m.linear(x), m.b * 2), (4,), True),
    "positions": ((4, 6), lambda m, x: m.linear(x.mT + m.b.mT[:, :4]), (4, 6), False),
    "joined": ((4, 4), lambda m, x: lucid.cat([x, m.b], 0), (4,), False),
    "statistic": ((4,), lambda m, x: (x.mean(0) + m.b, x), (4,), False),
}


@pytest.mark.parametrize("order", ((4, 6, 2, 4), (6, 4, 2), (1, 4, 6)), ids=str)
@pytest.mark.parametrize("name", sorted(_BUFFERED))
def test_a_buffer_keeps_its_own_size(name: str, order: tuple[int, ...]) -> None:
    buffer, fn, shape, one_executable = _BUFFERED[name]
    model = _Buffered(_ramp(*buffer), fn).to("metal").eval()
    compiled = lc.compile(model, dynamic=True)
    for n in order:
        x = _batch(n, shape)
        _same(compiled(x), model(x), f"{name}: batch {n}")
    if one_executable and 1 not in order:
        assert compiled.cache_info()["entries"] == 1


def test_batch_norm_statistics_as_long_as_the_batch() -> None:
    model = nn.BatchNorm1d(4).to("metal").eval()
    compiled = lc.compile(model, dynamic=True)
    for n in (4, 6, 2):
        x = _batch(n, (4,))
        _same(compiled(x), model(x), f"batch {n}")


def test_reloaded_state_and_a_compiled_module_inside_another() -> None:
    model = _Buffered(_ramp(4), lambda m, x: (m.linear(x), m.b * 2)).to("metal")
    inner = lc.compile(model.eval(), dynamic=True)
    outer = lc.compile(lambda x: inner(x), dynamic=True)
    other = _Buffered(_ramp(4) * 3.0, model.fn).to("metal").eval()
    for state in (model.state_dict(), other.state_dict()):
        inner.load_state_dict(state)
        for n in (4, 6, 2):
            x = _batch(n, (4,))
            _same(inner(x), model(x), f"batch {n}")
            _same(outer(x), model(x), f"nested, batch {n}")


def test_a_saved_executable_keeps_which_results_follow_the_batch(tmp_path: Path) -> None:
    model = _Buffered(_ramp(4, 4), lambda m, x: (x * m.b.sum(0), m.b * 2)).to("metal").eval()
    compiled = lc.compile(model, dynamic=True)
    # A package keeps its feed order only when the feeds share a shape.
    compiled(_batch(4, (4,)))
    ((_, entry),) = compiled._cache.items()
    path = str(tmp_path / "dynamic")
    assert _C_engine.compile.save_executable(entry.exe, path)
    loaded = _C_engine.compile.load_executable(path)
    x = _batch(6, (4,))
    feeds = [
        x._impl if source is not None else entry.external_feeds[tid]
        for tid, source in zip(entry.exe.input_ids, entry.input_source, strict=True)
    ]
    shapes = [tuple(o.shape) for o in _C_engine.compile.run_executable(loaded, feeds)]
    assert shapes == [(6, 4), (4, 4)]


#: name → (function of two arguments, the batch each takes call by call).
_Calls = tuple[tuple[int, int], ...]
_PAIRS: dict[str, tuple[Callable[..., object], _Calls]] = {
    "fixed": (lambda a, b: (a * 2, b + 1), ((2, 2), (5, 2), (3, 2), (2, 2))),
    "fixed-as-long": (lambda a, b: (a * 2, b + 1), ((4, 4), (6, 4), (4, 4), (2, 4))),
    "fixed-first": (lambda b, a: (a * 2, b + 1), ((4, 4), (4, 6), (4, 2))),
    "together": (lambda a, b: a + b, ((3, 3), (5, 5), (1, 1), (2, 2))),
    "parting-join": (lambda a, b: lucid.cat([a, b], 0), ((3, 3), (5, 3), (3, 5), (2, 2))),
    "parting-product": (lambda a, b: a @ b.mT, ((3, 3), (5, 3), (3, 5), (2, 2))),
}


@pytest.mark.parametrize("backwards", (False, True), ids=("forwards", "backwards"))
@pytest.mark.parametrize("name", sorted(_PAIRS))
def test_two_arguments_answer_as_eager_whatever_their_batches(name: str, backwards: bool) -> None:
    fn, calls = _PAIRS[name]
    compiled = lc.compile(fn, dynamic=True)
    for na, nb in calls[::-1] if backwards else calls:
        a, b = _batch(na, (4,)), _batch(nb, (4,))
        want, got = fn(a, b), compiled(a, b)
        if isinstance(want, dict):
            want, got = tuple(want.values()), tuple(got[k] for k in want)
        _same(got, want, f"{name}: batches {na}, {nb}")


def test_a_keyword_argument_keeps_its_own_batch() -> None:
    def fn(a: lucid.Tensor, b: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
        return a * 2, b * 3

    compiled = lc.compile(fn, dynamic=True)
    for na, nb in ((3, 3), (5, 3), (3, 3), (1, 3), (6, 1)):
        a, b = _batch(na, (4,)), _batch(nb, (4,))
        _same(compiled(a, b=b), fn(a, b), f"batches {na}, {nb}")


# A size that happens to equal another costs that size alone, not the module.


@pytest.mark.parametrize("order", ((2, 4, 5, 2, 4, 6, 7), (5, 2, 4, 5, 6)), ids=str)
def test_a_coincidence_at_one_batch_size_leaves_the_others_shared(order: tuple[int, ...]) -> None:
    weights = lucid.ones(5).to("metal")

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        return x * 2 + weights.sum()

    compiled = lc.compile(fn, dynamic=True)
    for n in order:
        x = _batch(n, (3,))
        _same(compiled(x), fn(x), f"batch {n}")
    # One for every size; one more only when the coincidence was traced first.
    assert compiled.cache_info()["entries"] == (1 if order[0] != 5 else 2)


def test_a_constant_as_long_as_a_later_batch_does_not_end_the_sharing() -> None:
    def fn(x: lucid.Tensor) -> lucid.Tensor:
        mean = lucid.tensor([0.1, 0.2, 0.3], device="metal").reshape(1, 3, 1, 1)
        return (x - mean) * 2

    compiled = lc.compile(fn, dynamic=True)
    for n, side in ((2, 8), (5, 8), (3, 10), (2, 8), (5, 10), (7, 10), (6, 8)):
        x = _batch(n, (3, side, side))
        _same(compiled(x), fn(x), f"batch {n}, {side}")
    # 8 wide, 10 wide at the coincidence, 10 wide.
    assert compiled.cache_info()["entries"] == 3


# A number read off the batch must be the call's, not the trace's.


def _positive(x: lucid.Tensor) -> lucid.Tensor:
    return lucid.sigmoid(x)


_VALUES: dict[str, Op] = {
    "var": lambda t: lucid.var(t, 0),
    "var-all": lucid.var,
    "std-uncorrected": lambda t: lucid.std(t, 0, correction=0),
    "mean-keep": lambda t: t - t.mean(0, keepdim=True),
    "mean-all": lambda t: t.mean(),
    "nanmean": lambda t: lucid.nanmean(t, 0),
    "norm": lambda t: lucid.linalg.norm(t, dim=0),
    "layer-norm-all": lambda t: F.layer_norm(t, t.shape[1:]),
    "mse": lambda t: F.mse_loss(t, t * 0.5),
    "cross-entropy": lambda t: F.cross_entropy(t, lucid.argmax(-t, 1)),
    "kl-batchmean": lambda t: F.kl_div(
        F.log_softmax(t, 1), F.softmax(t * 2, 1), reduction="batchmean"
    ),
    "bce": lambda t: F.binary_cross_entropy_with_logits(t, _positive(t * 2)),
}


@pytest.mark.parametrize("order", ((3, 2, 5, 1), (2, 5, 1), (5, 1, 2)), ids=str)
@pytest.mark.parametrize("name", sorted(_VALUES))
def test_a_value_counted_over_the_batch_follows_it(name: str, order: tuple[int, ...]) -> None:
    fn = _VALUES[name]
    compiled = lc.compile(fn, dynamic=True)
    for n in order:
        x = _batch(n, (4,))
        _same(compiled(x), fn(x), f"{name}: batch {n}")


@pytest.mark.parametrize("order", ((3, 2, 5), (5, 2, 3), (2, 5, 4)), ids=str)
@pytest.mark.parametrize(
    "norm, shape",
    (
        (nn.BatchNorm1d, (6,)),
        (nn.BatchNorm1d, (6, 3)),
        (nn.BatchNorm2d, (6, 3, 3)),
        (nn.BatchNorm3d, (6, 2, 2, 2)),
    ),
    ids=("1d", "1d-length", "2d", "3d"),
)
def test_training_statistics_count_the_batch_of_the_call(
    norm: type[nn.Module], shape: Shape, order: tuple[int, ...]
) -> None:
    model, eager = norm(6).to("metal").train(), norm(6).to("metal").train()
    compiled = lc.compile(model, dynamic=True)
    for n in order:
        x = _batch(n, shape)
        _same(compiled(x), eager(x), f"batch {n}")
        _same(
            (model.running_mean, model.running_var),
            (eager.running_mean, eager.running_var),
            f"statistics, batch {n}",
        )


# A saved dynamic executable.


def _times_two(x: lucid.Tensor) -> lucid.Tensor:
    return x * 2 + 1


@pytest.mark.parametrize("calls", ((2, 5), (6, 4, 1, 1), (1, 1, 6, 4)), ids=str)
def test_a_saved_dynamic_function_takes_every_batch(calls: tuple[int, ...], tmp_path: Path) -> None:
    compiled = lc.compile(_times_two, dynamic=True)
    for n in calls:
        compiled(_batch(n, (4,)))
    path = str(tmp_path / "saved")
    assert lc.save_compiled(compiled, path)
    loaded = lc.load_compiled(path)
    for n in (1, 3, 6):
        x = _batch(n, (4,))
        _same(loaded(x), _times_two(x), f"batch {n}")


def test_loaded_feeds_whose_batches_disagree_are_refused(tmp_path: Path) -> None:
    compiled = lc.compile(lambda a, b: a - b, dynamic=True)
    for n in (4, 6):
        compiled(_batch(n, (4,)), _batch(n, (4,)))
    path = str(tmp_path / "two")
    assert lc.save_compiled(compiled, path)
    loaded = lc.load_compiled(path)
    with pytest.raises(ValueError, match="disagree"):
        loaded(_batch(2, (4,)), _batch(4, (4,)))


def test_a_dynamic_file_of_an_earlier_version_says_to_save_again(tmp_path: Path) -> None:
    compiled = lc.compile(_times_two, dynamic=True)
    for n in (4, 6):
        compiled(_batch(n, (4,)))
    path = str(tmp_path / "old")
    assert lc.save_compiled(compiled, path)
    meta = Path(path + ".meta")
    raw = bytearray(meta.read_bytes())
    raw[4] = 2  # the format version, after the four magic bytes
    meta.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="compile the function and save it again"):
        lc.load_compiled(path)


# A dynamic executable takes a size it was not traced at only once a second
# size has recorded the same computation (LCD-1286, LCD-1288).


class _ReturnsItsSize(nn.Module):
    def forward(self, x: lucid.Tensor) -> tuple[lucid.Tensor, int]:
        return x * 2, x.shape[0]


def _full_of_the_batch(x: lucid.Tensor) -> lucid.Tensor:
    return x * lucid.full((), float(x.shape[0]), device="metal")


#: name → (function, whether one executable serves every size).
_PROOF: dict[str, tuple[Callable[[lucid.Tensor], object], bool]] = {
    "divide-by-size": (lambda x: x / x.shape[0], False),
    "times-len": (lambda x: x * len(x), False),
    "slice-literal": (lambda x: x[:2] * 2, False),
    "slice-shape": (lambda x: x[:, : x.shape[0]] * 2, False),
    "slice-shape-less-one": (lambda x: x[: x.shape[0] - 1] * 2, False),
    "reshape-literal": (lambda x: x.reshape(2, -1) + 1, False),
    "reshape-shape": (lambda x: x.reshape(x.shape[0], 2, 2) + 1, True),
    "view": (lambda x: x.view(x.shape[0], 2, 2) * 2, True),
    "unflatten": (lambda x: x.unflatten(1, (2, 2)) * 2, True),
    "expand": (lambda x: x.unsqueeze(1).expand(x.shape[0], 3, 4) * 2, False),
    "split": (lambda x: lucid.split(x, 2, dim=0)[0] * 2, False),
    "chunk": (lambda x: lucid.chunk(x, 2, dim=0)[0] * 2, False),
    "zeros-of-batch": (lambda x: x + lucid.zeros(x.shape[0], 1, device="metal"), False),
    "full-of-batch": (_full_of_the_batch, False),
    "tensor-of-batch": (lambda x: x * lucid.tensor([float(x.shape[0])], device="metal"), False),
    "arange-of-batch": (
        lambda x: x + lucid.arange(x.shape[0], device="metal").float().unsqueeze(1),
        False,
    ),
    "branch": (lambda x: x * 2 if x.shape[0] > 3 else x * 3, False),
    "size-returned": (_ReturnsItsSize(), False),
    "plain": (lambda x: (x * 0.5).relu() + 1, True),
    "draw-of-literal": (lambda x: x + lucid.randn(4, device="metal"), False),
    "draw-below-batch": (
        lambda x: x * lucid.randint(0, x.shape[0], (1,), device="metal").float(),
        False,
    ),
    "dropout": (lambda x: F.dropout(x, 0.5, True), False),
}

#: Both sizes take the same side of what these read off the batch, so two sizes
#: cannot tell them from a function that does not read it (the documented limit).
_ALIKE_AT_FOUR_AND_EIGHT = {"slice-shape", "branch"}


def _answer(value: object) -> object:
    if isinstance(value, tuple):
        return [_answer(v) for v in value]
    if isinstance(value, lucid.Tensor):
        return tuple(value.shape), value.to("cpu").flatten().tolist()
    return value


@pytest.mark.parametrize("sizes", ((2, 5), (5, 2), (4, 8), (1, 3)), ids=str)
@pytest.mark.parametrize("name", sorted(_PROOF))
def test_a_second_size_proves_the_executable_or_keys_by_size(
    name: str, sizes: tuple[int, int]
) -> None:
    fn, shared = _PROOF[name]
    if sizes == (4, 8) and name in _ALIKE_AT_FOUR_AND_EIGHT:
        pytest.skip("4 and 8 take the same side: the documented two-size limit")
    compiled = lc.compile(fn, dynamic=True)
    a, b = sizes
    for call, n in enumerate((a, b, 3, 6, a, b)):
        x = _batch(n, (4,))
        lucid.manual_seed(100 + call)
        want = _answer(fn(x))
        lucid.manual_seed(100 + call)
        assert _answer(compiled(x)) == want, f"{name}: call {call}, batch {n}"
    if shared:
        # A batch of one keeps its own beside the one for every other size.
        assert compiled.cache_info()["entries"] == 1 + (1 in sizes)
    else:
        assert not any(entry.any_batch for entry in compiled._cache.values())


@pytest.mark.parametrize(
    "model, shape",
    (
        (lambda: nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 2)), (4,)),
        (lambda: nn.TransformerEncoderLayer(8, 2, 16, batch_first=True), (5, 8)),
    ),
    ids=("mlp", "encoder"),
)
def test_a_model_keeps_one_executable_for_eight_sizes(
    model: Callable[[], nn.Module], shape: Shape
) -> None:
    net = model().to("metal").eval()
    compiled = lc.compile(net, dynamic=True)
    for n in (2, 3, 4, 5, 6, 7, 8, 16):
        x = _batch(n, shape)
        _same(compiled(x), net(x), f"batch {n}")
    assert compiled.cache_info()["entries"] == 1


def test_the_second_size_runs_the_forward_once_and_the_third_not_at_all() -> None:
    # A text buffer, a library's object: a list the forward appends to would be a
    # value the call writes, which leaves it eager (LCD-1291).
    seen = io.StringIO()

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        seen.write(f"{x.shape[0]} ")
        return x * 2

    compiled = lc.compile(fn, dynamic=True)
    for n in (2, 5, 3, 7):
        compiled(_batch(n, (4,)))
    assert seen.getvalue().split() == ["2", "5"]


def test_a_forward_that_raises_at_one_size_proves_nothing_there() -> None:
    def fn(x: lucid.Tensor) -> lucid.Tensor:
        if x.shape[0] == 3:
            raise ValueError("three")
        return x * 2

    compiled = lc.compile(fn, dynamic=True)
    compiled(_batch(2, (4,)))
    with pytest.raises(ValueError, match="three"):
        compiled(_batch(3, (4,)))
    for n in (5, 2, 4):
        x = _batch(n, (4,))
        _same(compiled(x), x * 2, f"batch {n}")
    assert compiled.cache_info()["entries"] == 1


def test_a_failure_at_two_sizes_is_the_verdict_for_all(monkeypatch: pytest.MonkeyPatch) -> None:
    traced: list[int] = []

    def never(
        self: object, args: tuple[lucid.Tensor, ...], kwargs: dict[str, object], **options: object
    ) -> None:
        traced.append(args[0].shape[0])

    monkeypatch.setattr(CompiledModule, "_compile_for", never)
    compiled = lc.compile(_times_two, dynamic=True)
    for n in (2, 3, 4, 5, 2):
        x = _batch(n, (4,))
        _same(compiled(x), _times_two(x), f"batch {n}")
    assert traced == [2, 3]


@pytest.mark.parametrize(
    "fn", (lambda x: x * 2.0, lambda x: x.unsqueeze(0)), ids=("shared", "per-shape")
)
def test_a_failure_at_one_batch_leaves_the_other_sizes_compiled(
    fn: Op, monkeypatch: pytest.MonkeyPatch
) -> None:
    compile_for = CompiledModule._compile_for

    def fails_at_three(
        self: object, args: tuple[lucid.Tensor, ...], kwargs: dict[str, object], **options: object
    ) -> object:
        return None if args[0].shape[0] == 3 else compile_for(self, args, kwargs, **options)

    monkeypatch.setattr(CompiledModule, "_compile_for", fails_at_three)
    compiled = lc.compile(fn, dynamic=True)
    for n in (2, 3, 4, 2, 3, 4):
        x = _batch(n, (4,))
        _same(compiled(x), fn(x), f"batch {n}")
    # Batches 2 and 4 always ran compiled; batch 3 ran eagerly, but for the
    # call after batch 4 had proven the executable that serves every size.
    ran = sum(timing["n_hits"] for timing in compiled.timing())
    assert ran == (5 if compiled.cache_info()["entries"] == 1 else 4), compiled.timing()


@pytest.mark.parametrize("calls", ((2,), (1,), (1, 1), (2, 2), (1, 2)), ids=str)
def test_saving_an_unproven_dynamic_executable_is_refused(
    calls: tuple[int, ...], tmp_path: Path
) -> None:
    compiled = lc.compile(_times_two, dynamic=True)
    for n in calls:
        compiled(_batch(n, (4,)))
    with pytest.raises(ValueError, match="two different batch sizes"):
        lc.save_compiled(compiled, str(tmp_path / "saved"))


def test_a_function_keyed_by_size_saves_a_file_for_one_size(tmp_path: Path) -> None:
    def fn(x: lucid.Tensor) -> lucid.Tensor:
        return x / x.shape[0]

    compiled = lc.compile(fn, dynamic=True)
    for n in (2, 5):
        compiled(_batch(n, (4,)))
    path = str(tmp_path / "saved")
    assert lc.save_compiled(compiled, path)
    loaded = lc.load_compiled(path)
    _same(loaded(_batch(5, (4,))), fn(_batch(5, (4,))), "batch 5")
    with pytest.raises((ValueError, RuntimeError), match="shape"):
        loaded(_batch(3, (4,)))


# A tensor from outside is read and written where it is: one that only holds the
# same value at both proving sizes is another tensor (LCD-1286).


class _ByParity(nn.Module):
    """Two buffers of equal value, one picked by the batch size being 2."""

    def __init__(self, fn: Callable[[lucid.Tensor, lucid.Tensor], object]) -> None:
        super().__init__()
        self.register_buffer("a", lucid.ones(4).to("metal"))
        self.register_buffer("b", lucid.ones(4).to("metal"))
        self.fn = fn

    def forward(self, x: lucid.Tensor) -> object:
        return self.fn(x, self.a if x.shape[0] == 2 else self.b)


@pytest.mark.parametrize(
    "fn", (lambda x, t: x * t, lambda x, t: (x * 2, t)), ids=("read", "returned")
)
def test_a_second_size_reading_another_tensor_proves_nothing(
    fn: Callable[[lucid.Tensor, lucid.Tensor], object],
) -> None:
    model = _ByParity(fn).to("metal").eval()
    compiled = lc.compile(model, dynamic=True)
    for n in (2, 5):
        compiled(_batch(n, (4,)))
    model.b.mul_(3.0)
    for n in (5, 3, 2):
        x = _batch(n, (4,))
        assert _answer(compiled(x)) == _answer(model(x)), f"batch {n}"
    assert not any(entry.any_batch for entry in compiled._cache.values())


@pytest.mark.parametrize(
    "write",
    (lambda x, t: t.zero_(), lambda x, t: t.copy_(x[0]), lambda x, t: t.add_(1.0)),
    ids=("zero", "copy", "add"),
)
def test_a_second_size_writing_another_tensor_proves_nothing(
    write: Callable[[lucid.Tensor, lucid.Tensor], object],
) -> None:
    def fn(x: lucid.Tensor, t: lucid.Tensor) -> lucid.Tensor:
        write(x, t)
        return x * 2

    model, eager = (_ByParity(fn).to("metal").eval() for _ in range(2))
    compiled = lc.compile(model, dynamic=True)
    for n in (2, 5, 3):
        for twin in (model, eager):
            twin.a.fill_(7.0)
            twin.b.fill_(7.0)
        x = _batch(n, (4,))
        compiled(x)
        eager(x)
        _same((model.a, model.b), (eager.a, eager.b), f"batch {n}")


class _Scaled(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(lucid.ones(4).to("metal"))
        self.register_buffer("seen", lucid.zeros(4).to("metal"))

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        self.seen.add_(1.0)
        return x * self.w.detach() * self.w.data + self.seen


def _sgd_step(model: _Scaled) -> None:
    opt = lucid.optim.SGD(model.parameters(), lr=0.5)
    with lucid.enable_grad():
        model.w.sum().backward()
    opt.step()


@pytest.mark.parametrize(
    "update",
    (lambda m: m.w.mul_(3.0), lambda m: m.w.copy_(m.w * 2.0), _sgd_step),
    ids=("mul_", "copy_", "sgd"),
)
def test_an_update_in_place_between_the_sizes_still_shares_one_executable(
    update: Callable[[_Scaled], object],
) -> None:
    model, eager = (_Scaled().to("metal").eval() for _ in range(2))
    compiled = lc.compile(model, dynamic=True)
    for n in (2, 5, 3):
        x = _batch(n, (4,))
        _same(compiled(x), eager(x), f"batch {n}")
        update(model)
        update(eager)
    assert compiled.cache_info()["entries"] == 1


def test_an_argument_returned_unread_keeps_one_executable_and_is_the_calls_own() -> None:
    def fn(x: lucid.Tensor, y: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
        return x * 2, y

    compiled = lc.compile(fn, dynamic=True)
    for n in (2, 5, 3):
        x, y = _batch(n, (4,)), _batch(n, (3,))
        got = compiled(x, y)
        _same(got[0], x * 2, f"batch {n}")
        assert got[1] is y, f"batch {n}"
    assert compiled.cache_info()["entries"] == 1


def test_a_second_size_returning_another_argument_proves_nothing() -> None:
    def fn(x: lucid.Tensor, y: lucid.Tensor, z: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
        return x * 2, y if x.shape[0] == 2 else z

    compiled = lc.compile(fn, dynamic=True)
    for n in (2, 5, 3):
        x, y, z = _batch(n, (4,)), _batch(n, (3,)), _batch(n, (5,))
        assert compiled(x, y, z)[1] is (y if n == 2 else z), f"batch {n}"
    assert not any(entry.any_batch for entry in compiled._cache.values())


def test_saving_picks_a_file_it_may_write_over_a_newer_batch_of_one(tmp_path: Path) -> None:
    def fn(x: lucid.Tensor) -> lucid.Tensor:
        return x / x.shape[0]

    compiled = lc.compile(fn, dynamic=True)
    for n in (2, 5, 1):
        compiled(_batch(n, (4,)))
    path = str(tmp_path / "saved")
    assert lc.save_compiled(compiled, path)
    x = _batch(5, (4,))
    _same(lc.load_compiled(path)(x), fn(x), "batch 5")


def test_a_compiled_step_keeps_one_executable_per_size() -> None:
    lucid.manual_seed(0)
    model = nn.Linear(4, 3).to("metal")
    step = lc.make_step(model, lambda out: out.sum(), dynamic=True)
    for n in (2, 5, 3):
        x = _batch(n, (4,))
        with lucid.enable_grad():
            model.zero_grad()
            (step(x) / n).backward()
            got = model.weight.grad.to("cpu")
            model.zero_grad()
            (model(x).sum() / n).backward()
        _same(got, model.weight.grad.to("cpu"), f"batch {n}")


@pytest.mark.parametrize("order", ((2, 5, 1, 4), (1, 4, 2), (3, 2)), ids=str)
@pytest.mark.parametrize("size", (8, 6), ids=("8px", "6px"))
def test_a_convolutional_net_keeps_one_executable(order: tuple[int, ...], size: int) -> None:
    def net() -> nn.Module:
        lucid.manual_seed(0)
        return (
            nn.Sequential(
                nn.Conv2d(3, 4, 3, padding=1),
                nn.BatchNorm2d(4),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(4 * (size // 2) ** 2, 5),
            )
            .to("metal")
            .eval()
        )

    model = net()
    model.train()
    model(_batch(4, (3, size, size)))  # statistics that are not the initial ones
    model.eval()
    compiled = lc.compile(model, dynamic=True)
    before = [b.to("cpu").tolist() for b in model.buffers()]
    for n in order:
        x = _batch(n, (3, size, size))
        _same(compiled(x), model(x), f"batch {n}")
    assert compiled.cache_info()["entries"] == 1 + (1 in order)
    assert [b.to("cpu").tolist() for b in model.buffers()] == before


@pytest.mark.parametrize("norm, shape", ((nn.BatchNorm1d, (6, 3)), (nn.BatchNorm3d, (6, 2, 2, 2))))
def test_eval_batch_norm_of_every_rank_keeps_one_executable(
    norm: type[nn.Module], shape: Shape
) -> None:
    model = norm(6).to("metal").eval()
    compiled = lc.compile(model, dynamic=True)
    for n in (2, 5, 3):
        x = _batch(n, shape)
        _same(compiled(x), model(x), f"batch {n}")
    assert compiled.cache_info()["entries"] == 1
