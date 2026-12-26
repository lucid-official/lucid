"""Half-precision attention on Metal is computed in float32 (LCD-1257).

The backward ran MLX's VJP on the half operands, which rebuilds the scores and
softmax in half: bfloat16 gradients were up to 40x less accurate than they can
be, and float16 gradients were NaN once a score passed 65504.  The forward had
the same overflow at the head dims MLX's fused kernel does not take, and the
compiled graph at every width.

The reference is Lucid's own float32 result on the same rounded inputs, so an
error bound is a count of the half dtype's rounding steps.  CPU is the control.
"""

import math

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid.compile import make_step
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.skipif(not metal_available(), reason="needs Metal")

_HALF = ["float16", "bfloat16"]
_DEVICES = ["cpu", "metal"]
# Relative error of a gradient.  Metal rounds only the result (one half step,
# 2e-4 / 1.7e-3); the CPU kernel also keeps its saved weights in half.
_BOUND = {
    ("metal", "float16"): 5e-4,
    ("metal", "bfloat16"): 4e-3,
    ("cpu", "float16"): 3e-3,
    ("cpu", "bfloat16"): 2e-2,
}
_MASKS = ["none", "causal", "bool", "neg_inf", "bias"]
_LARGE = 250.0  # q·kᵀ far past float16's 65504


def _randn(shape: tuple[int, ...], seed: int, std: float = 1.0) -> lucid.Tensor:
    gen = lucid.Generator(seed)
    return lucid.randn(*shape, generator=gen) * std


def _rounded(t: lucid.Tensor, dtype: str) -> lucid.Tensor:
    """``t`` rounded to ``dtype`` and held in float32."""
    return t.to(getattr(lucid, dtype)).to(lucid.float32)


def _rel(got: lucid.Tensor, want: lucid.Tensor) -> float:
    diff = got.to(lucid.float32).to("cpu") - want.to("cpu")
    norm = float((want.to("cpu") ** 2).sum().item()) ** 0.5
    return float((diff**2).sum().item()) ** 0.5 / max(norm, 1e-30)


def _leaf(t: lucid.Tensor, device: str, dtype: object) -> lucid.Tensor:
    """A fresh leaf holding ``t``; ``to`` alone may return ``t`` itself."""
    return t.to(device).to(dtype).detach().clone().requires_grad_(True)


def _mask(kind: str, lq: int, lk: int) -> lucid.Tensor | None:
    if kind == "bool":
        return lucid.tensor(
            [[j == 0 or (i + 2 * j) % 3 != 0 for j in range(lk)] for i in range(lq)]
        )
    if kind == "neg_inf":
        return lucid.tensor(
            [[-math.inf if j % 5 == 4 else 0.0 for j in range(lk)] for _ in range(lq)]
        )
    if kind == "bias":
        return _randn((lq, lk), 7, 2.0)
    return None


def _grads(
    inputs: list[lucid.Tensor],
    cotangent: lucid.Tensor,
    mask: lucid.Tensor | None,
    kind: str,
    device: str,
    dtype: str,
) -> list[lucid.Tensor]:
    """dQ, dK, dV and, for a learned bias, dM, computed in ``dtype``."""
    dt = getattr(lucid, dtype)
    leaves = [_leaf(t, device, dt) for t in inputs]
    attn = None
    if kind == "bias":
        assert mask is not None
        attn = _leaf(mask, device, dt)
        leaves.append(attn)
    elif mask is not None:
        attn = mask.to(device)
        if kind != "bool":
            attn = attn.to(dt)
    out = F.scaled_dot_product_attention(*leaves[:3], attn_mask=attn, is_causal=kind == "causal")
    out.backward(cotangent.to(device).to(dt))
    return [leaf.grad for leaf in leaves]


def _check_grads(shape: tuple[int, ...], kind: str, std: float, device: str, dtype: str) -> None:
    inputs = [_rounded(_randn(shape, s, std), dtype) for s in (1, 2, 3)]
    cotangent = _rounded(_randn(shape, 4), dtype)
    mask = _mask(kind, shape[-2], shape[-2])
    if mask is not None and kind != "bool":
        mask = _rounded(mask, dtype)
    want = _grads(inputs, cotangent, mask, kind, "cpu", "float32")
    got = _grads(inputs, cotangent, mask, kind, device, dtype)
    for name, g, w in zip(("dq", "dk", "dv", "dm"), got, want):
        assert g.dtype == getattr(lucid, dtype)
        assert _rel(g, w) <= _BOUND[device, dtype], name


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("std", [4.0, 8.0])
@pytest.mark.parametrize("kind", _MASKS)
def test_gradients_match_float32(kind: str, std: float, device: str, dtype: str) -> None:
    _check_grads((1, 2, 64, 64), kind, std, device, dtype)


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("shape", [(24, 32), (3, 24, 16), (2, 2, 3, 24, 72), (1, 4, 700, 16)])
def test_gradients_at_every_rank_and_head_dim(
    shape: tuple[int, ...], device: str, dtype: str
) -> None:
    _check_grads(shape, "none", 8.0, device, dtype)


# Head dims on and off MLX's fused kernel, short and long enough to be padded.
@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("length", [1, 8, 40, 600])
@pytest.mark.parametrize("head_dim", [16, 32, 33, 64, 72, 80, 96, 128, 200])
def test_large_scores_stay_finite(head_dim: int, length: int, dtype: str) -> None:
    x = _rounded(_randn((1, 2, length, head_dim), 5, _LARGE), dtype)
    want = F.scaled_dot_product_attention(x, x, x)
    a = x.to("metal").to(getattr(lucid, dtype)).requires_grad_(True)
    out = F.scaled_dot_product_attention(a, a, a)
    out.sum().backward()
    assert _rel(out, want) <= _BOUND["metal", dtype]
    assert bool(lucid.isfinite(a.grad).all().item())


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("kind", ["none", "causal", "bool", "neg_inf", "bias"])
def test_returned_weights_path(kind: str, dtype: str) -> None:
    """The weights-materialising forward forms the scores in float32 too."""
    dt = getattr(lucid, dtype)
    x = _rounded(_randn((1, 2, 12, 16), 6, _LARGE), dtype)
    mask = _mask(kind, 12, 12)

    def run(device: str, as_dtype: object) -> list[lucid.Tensor]:
        leaf = x.to(device).to(as_dtype)
        attn = None if mask is None else mask.to(device)
        if attn is not None and kind != "bool":
            attn = _rounded(attn, dtype).to(as_dtype)
        pair = _C_engine.nn.scaled_dot_product_attention_with_weights(
            _unwrap(leaf),
            _unwrap(leaf),
            _unwrap(leaf),
            None if attn is None else _unwrap(attn),
            0.25,
            kind == "causal",
        )
        return [_wrap(t) for t in pair]

    for got, want in zip(run("metal", dt), run("cpu", lucid.float32)):
        assert got.dtype == dt
        assert _rel(got, want) <= _BOUND["metal", dtype]


class _Attention(nn.Module):
    def __init__(self, kind: str, bias: lucid.Tensor | None) -> None:
        super().__init__()
        self.kind = kind
        self.scale = nn.Parameter(lucid.ones(1))
        self.bias = None if bias is None else nn.Parameter(bias)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        out = F.scaled_dot_product_attention(
            x[0], x[1], x[2], attn_mask=self.bias, is_causal=self.kind == "causal"
        )
        return (out * x[3]).sum() * self.scale[0]


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("std", [8.0, _LARGE])
@pytest.mark.parametrize("kind", ["none", "causal", "bias"])
def test_compiled_step(kind: str, std: float, dtype: str) -> None:
    dt = getattr(lucid, dtype)
    shape = (1, 2, 32, 32)
    stacked = lucid.stack([_randn(shape, s, std) for s in (1, 2, 3)] + [_randn(shape, 4)])
    x = _rounded(stacked, dtype)
    bias = _mask(kind, 32, 32) if kind == "bias" else None
    if bias is not None:
        bias = _rounded(bias, dtype)

    ref_x = x.clone().requires_grad_(True)
    ref_model = _Attention(kind, None if bias is None else bias.clone())
    ref_loss = ref_model(ref_x)
    ref_loss.backward()

    model = _Attention(kind, None if bias is None else bias.clone())
    model = model.to("metal").to(dt)
    leaf = _leaf(x, "metal", dt)
    step = make_step(model, lambda y: y)
    loss = step(leaf)
    loss.backward()

    assert math.isfinite(float(loss.item()))
    assert bool(lucid.isfinite(leaf.grad).all().item())
    if std < _LARGE:  # past it softmax is one-hot and dQ, dK are zero
        assert _rel(leaf.grad[:3], ref_x.grad[:3]) <= _BOUND["metal", dtype]
        if bias is not None:
            assert model.bias is not None and ref_model.bias is not None
            assert _rel(model.bias.grad, ref_model.bias.grad) <= _BOUND["metal", dtype]


@pytest.mark.parametrize("dtype", _HALF)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("std", [4.0, 8.0])
def test_softmax_backward_matches_float32(std: float, device: str, dtype: str) -> None:
    dt = getattr(lucid, dtype)
    x = _rounded(_randn((8, 512), 1, std), dtype)
    g = _rounded(_randn((8, 512), 2), dtype)
    ref = x.clone().requires_grad_(True)
    F.softmax(ref, dim=-1).backward(g)
    leaf = _leaf(x, device, dt)
    F.softmax(leaf, dim=-1).backward(g.to(device).to(dt))
    # The softmax output is saved in half, so this is not one rounding step.
    bound = {"float16": 1.5e-3, "bfloat16": 1.2e-2}[dtype]
    assert _rel(leaf.grad, ref.grad) <= bound
