"""``lucid.compile(fn, dynamic=True)`` answers as eager at every batch size (LCD-1283).

One symbolic executable serves every batch, so a size read off a tensor at build time,
an op that moves or resizes axis 0, or a result the runner resizes by a wrong rule shows
only at a batch other than the traced one, or when the traced batch equals another axis.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.compile as lc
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


C = {}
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
    compiled(_batch(2, shape))
    assert compiled._symbolic_resolved is True


def test_a_batch_of_one_first_does_not_settle_the_other_sizes() -> None:
    compiled = lc.compile(lambda t: t * 2.0, dynamic=True)
    for n in (1, 3, 5):
        compiled(_batch(n, (3, 4)))
    assert compiled._symbolic_resolved is True
    assert compiled.cache_info()["entries"] == 2


def test_a_lowering_declined_after_the_first_moves_to_per_shape_keys() -> None:
    # Traced at batch 1 the axis-0 unsqueeze settles nothing; at 5 its
    # symbolic lowering declines, and the static entry must not answer 2.
    compiled = lc.compile(lambda t: t.unsqueeze(0), dynamic=True)
    for n in (1, 5, 2, 3):
        x = _batch(n, (3, 4))
        _same(compiled(x), x.unsqueeze(0), f"batch {n}")
    assert compiled._symbolic_resolved is False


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
