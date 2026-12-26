"""Every route through half attention scores in float32 (LCD-1257).

The routes: MLX's fused kernel, Lucid's widening around the calls it does not
fuse, the materialised weights (dropout and ``need_weights``), the graph
backward of ``create_graph=True`` and the compiled step.  Which of the first
two a shape takes is Lucid's copy of MLX's own rule, so a shape grid with
scores past float16's range guards it: a call Lucid wrongly takes for fused
comes back NaN.
"""

import warnings

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.compile import make_step
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.nn.functional.attention import _masked_attention
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.skipif(not metal_available(), reason="needs Metal")

_HALF = ["float16", "bfloat16"]
_BOUND = {"float16": 5e-4, "bfloat16": 4e-3}
_LARGE = 250.0  # q·kᵀ far past float16's 65504
# (Lq, Lk, D): up to and past 8 queries, more queries than keys, head dims on
# and off both of MLX's fused kernels.
_SHAPES = [
    (4, 2, 64),
    (8, 4, 128),
    (4, 9, 64),
    (8, 40, 72),
    (12, 12, 32),
    (40, 24, 96),
    (1, 40, 256),
    (24, 24, 256),
    (1, 8, 192),
]
_ROUTES = ["plain", "dropout", "weights", "create_graph", "compiled"]


def _randn(shape: tuple[int, ...], seed: int, std: float, dtype: str) -> lucid.Tensor:
    """Normal values rounded to ``dtype`` and held in float32."""
    x = lucid.randn(*shape, generator=lucid.Generator(seed)) * std
    return x.to(getattr(lucid, dtype)).to(lucid.float32)


def _leaf(t: lucid.Tensor, device: str, dtype: object) -> lucid.Tensor:
    return t.to(device).to(dtype).detach().clone().requires_grad_(True)


def _rel(got: lucid.Tensor, want: lucid.Tensor) -> float:
    diff = got.to(lucid.float32).to("cpu") - want.to("cpu")
    norm = float((want.to("cpu") ** 2).sum().item()) ** 0.5
    return float((diff**2).sum().item()) ** 0.5 / max(norm, 1e-30)


def _operands(lq: int, lk: int, d: int, std: float, dtype: str) -> list[lucid.Tensor]:
    """Distinct q, k, v and a cotangent for the output."""
    return [
        _randn((1, 2, lq, d), 1, std, dtype),
        _randn((1, 2, lk, d), 2, std, dtype),
        _randn((1, 2, lk, d), 3, std, dtype),
        _randn((1, 2, lq, d), 4, 1.0, dtype),
    ]


class _Compiled(nn.Module):
    def __init__(self, q: lucid.Tensor, k: lucid.Tensor, v: lucid.Tensor) -> None:
        super().__init__()
        self.q = nn.Parameter(q)
        self.k = nn.Parameter(k)
        self.v = nn.Parameter(v)

    def forward(self, g: lucid.Tensor) -> lucid.Tensor:
        return (F.scaled_dot_product_attention(self.q, self.k, self.v) * g).sum()


def _run(
    route: str, ops: list[lucid.Tensor], device: str, dtype: object
) -> tuple[list[lucid.Tensor], list[lucid.Tensor]]:
    """The loss and ``[dq, dk, dv]`` along ``route``."""
    q, k, v = (_leaf(t, device, dtype) for t in ops[:3])
    g = ops[3].to(device).to(dtype)
    if route == "compiled":
        model = _Compiled(q.detach().clone(), k.detach().clone(), v.detach().clone())
        loss = make_step(model, lambda y: y)(g)
        loss.backward()
        return [loss], [model.q.grad, model.k.grad, model.v.grad]
    if route == "weights":
        out, weights = _masked_attention(q, k, v, None, q.shape[-1] ** -0.5, need_weights=True)
        assert weights is not None and weights.dtype == out.dtype
    else:
        p = 1e-9 if route == "dropout" else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
    assert out.dtype == q.dtype
    loss = (out * g).sum()
    grads = lucid.autograd.grad(loss, [q, k, v], create_graph=route == "create_graph")
    return [out], [t.detach() for t in grads]


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("route", _ROUTES)
def test_route_matches_float32(route: str, shape: tuple[int, int, int], dtype: str) -> None:
    # A wider spread puts dQ below float16's smallest value at D = 256.
    ops = _operands(*shape, 4.0, dtype)
    _, want = _run("plain", ops, "cpu", lucid.float32)
    _, got = _run(route, ops, "metal", getattr(lucid, dtype))
    for name, g, w in zip(("dq", "dk", "dv"), got, want):
        assert _rel(g, w) <= _BOUND[dtype], name


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("route", _ROUTES)
def test_route_stays_finite_past_float16_scores(
    route: str, shape: tuple[int, int, int], dtype: str
) -> None:
    ops = _operands(*shape, _LARGE, dtype)
    out, grads = _run(route, ops, "metal", getattr(lucid, dtype))
    for t in out + grads:
        assert bool(lucid.isfinite(t).all().item())


# The guard on the rule itself: the forward alone, over the boundaries MLX's
# kernels draw, including the long causal call it does fuse at 256.
_GRID = [
    (lq, lk, d)
    for lq in (1, 4, 8, 9, 33)
    for lk in (2, 8, 33, 64)
    for d in (32, 64, 72, 80, 96, 128, 192, 256, 512)
]
_LONG = [(2048, 2048, 256), (2047, 2047, 256), (600, 600, 40), (1, 1024, 512)]


@pytest.mark.parametrize("mask", ["none", "causal", "additive"])
@pytest.mark.parametrize("shape", _GRID + _LONG)
def test_fused_rule_never_overflows(shape: tuple[int, int, int], mask: str) -> None:
    lq, lk, d = shape
    q, k, v, _ = _operands(lq, lk, d, _LARGE, "float16")
    v = v / _LARGE
    attn = _randn((lq, lk), 9, 2.0, "float16") if mask == "additive" else None
    kwargs = {"is_causal": mask == "causal"}
    want = F.scaled_dot_product_attention(q, k, v, attn_mask=attn, **kwargs)
    got = F.scaled_dot_product_attention(
        q.to("metal").to(lucid.float16),
        k.to("metal").to(lucid.float16),
        v.to("metal").to(lucid.float16),
        attn_mask=None if attn is None else attn.to("metal").to(lucid.float16),
        **kwargs,
    )
    assert bool(lucid.isfinite(got).all().item())
    assert _rel(got, want) <= 2e-3


# MLX also fuses two unequal pairs of q and v widths.
@pytest.mark.parametrize("lq", [4, 12])
@pytest.mark.parametrize("dq, dv", [(96, 64), (64, 96), (192, 128), (32, 200)])
def test_unequal_widths_never_overflow(lq: int, dq: int, dv: int) -> None:
    q = _randn((1, 2, lq, dq), 1, _LARGE, "float16")
    k = _randn((1, 2, 16, dq), 2, _LARGE, "float16")
    v = _randn((1, 2, 16, dv), 3, 1.0, "float16")
    want = F.scaled_dot_product_attention(q, k, v)
    got = F.scaled_dot_product_attention(*(t.to("metal").to(lucid.float16) for t in (q, k, v)))
    assert bool(lucid.isfinite(got).all().item())
    assert _rel(got, want) <= 2e-3


def _extra_peak(lq: int, lk: int, causal: bool) -> int:
    """Bytes the forward holds above its float16 operands, at its peak."""
    q, k, v = (lucid.randn(1, 8, n, 256, device="metal").to(lucid.float16) for n in (lq, lk, lk))
    lucid.metal.synchronize()
    with lucid.no_grad():
        lucid.metal.empty_cache()
        lucid.metal.reset_peak_memory_stats()
        base = lucid.metal.memory_allocated()
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        float(out.sum().item())
    return lucid.metal.max_memory_allocated() - base


# Calls MLX fuses must not be widened: the float32 copy takes MLX's unfused
# path and holds the (Lq, Lk) scores or the whole keys and values again.
@pytest.mark.parametrize(
    ("lq", "lk", "causal", "limit_mb"),
    [(2048, 2048, True, 40), (1, 16384, False, 20)],
    ids=["long_causal", "decode"],
)
def test_fused_half_calls_stay_fused(lq: int, lk: int, causal: bool, limit_mb: int) -> None:
    assert _extra_peak(lq, lk, causal) < limit_mb * 1_000_000


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_autocast_result_dtypes_are_unchanged(device: str, dtype: str) -> None:
    """Float32 operands under autocast: the float32 scores are not visible."""
    ops = _operands(12, 12, 32, 8.0, "float32")
    q, k, v = (t.to(device) for t in ops[:3])
    with lucid.amp.autocast(device, dtype=getattr(lucid, dtype)):
        fused = F.scaled_dot_product_attention(q, k, v)
        explicit, weights = _masked_attention(q, k, v, None, 0.2, need_weights=True)
    assert explicit.dtype == fused.dtype
    assert weights is not None
    assert weights.dtype == (lucid.float32 if device == "metal" else fused.dtype)


@pytest.mark.parametrize("dtype", _HALF)
def test_second_derivative_matches_float32(dtype: str) -> None:
    ops = _operands(12, 12, 32, 4.0, dtype)

    def second(device: str, as_dtype: object) -> lucid.Tensor:
        q, k, v = (_leaf(t, device, as_dtype) for t in ops[:3])
        out = F.scaled_dot_product_attention(q, k, v)
        (dq,) = lucid.autograd.grad(
            (out * ops[3].to(device).to(as_dtype)).sum(), q, create_graph=True
        )
        (ddq,) = lucid.autograd.grad(dq.sum(), q)
        return ddq

    got = second("metal", getattr(lucid, dtype))
    # Two backwards and the first one's narrowing: a few rounding steps.
    assert _rel(got, second("cpu", lucid.float32)) <= 4 * _BOUND[dtype]


class _Weighted(nn.Module):
    def __init__(self, x: lucid.Tensor) -> None:
        super().__init__()
        self.x = nn.Parameter(x)

    def forward(self, g: lucid.Tensor) -> lucid.Tensor:
        out, weights = _masked_attention(self.x, self.x, self.x, None, 0.2, need_weights=True)
        assert weights is not None
        return (out * g).sum() + weights.sum()


@pytest.mark.parametrize("dtype", _HALF)
def test_materialised_weights_stay_compiled(dtype: str) -> None:
    """Widening must not put an op the compiled graph cannot hold in the trace."""
    dt = getattr(lucid, dtype)
    ops = _operands(8, 8, 16, 1.0, dtype)
    model = _Weighted(ops[0].to("metal").to(dt))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        make_step(model, lambda y: y)(ops[3].to("metal").to(dt)).backward()
    assert bool(lucid.isfinite(model.x.grad).all().item())
