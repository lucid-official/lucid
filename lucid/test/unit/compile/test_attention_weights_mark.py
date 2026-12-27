"""Which ops between ``softmax`` and ``@ v`` keep the attention-weights mark (LCD-1295).

On an affected GPU MPSGraph's fused attention gives wrong values, and the matmul emitter
breaks the pattern (label ``matmul_attn``) for a matmul reading marked weights.  MPSGraph
folds the ops below away and fuses through them, so each has to keep the mark.  These read
the emitted graph: an unaffected GPU computes the right value either way.
"""

from collections.abc import Callable, Iterator

import pytest

import lucid
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.test.unit.compile._rank_twins import Side, emitted

Fn = Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]


@pytest.fixture(autouse=True)
def _affected_gpu() -> Iterator[None]:
    state = _C_engine.compile.attention_workaround_state()
    _C_engine.compile.set_attention_workaround_state(1)
    yield
    _C_engine.compile.set_attention_workaround_state(state)


def _labels(chain: Fn, device: str, shape: tuple[int, ...] = (2, 3, 4, 4)) -> list[str]:
    def fn(q: lucid.Tensor, k: lucid.Tensor, v: lucid.Tensor) -> lucid.Tensor:
        return chain(F.softmax(q @ k.mT, dim=-1), v)

    args = tuple(lucid.ones(*shape, device=device) for _ in range(3))
    nodes = emitted(Side(fn, args))
    return [label for cls, label, _, _ in nodes if cls == "MPSGraphMatrixMultiplicationOp"]


_FUSED: dict[str, Fn] = {
    "plain": lambda w, v: w @ v,
    "detach": lambda w, v: w.detach() @ v,
    "copy": lambda w, v: w.clone() @ v,
    "same-dtype": lambda w, v: w.to(lucid.float32) @ v,
    "unsqueeze-squeeze": lambda w, v: w.unsqueeze(0).squeeze(0) @ v,
    "transposed-twice": lambda w, v: w.mT.mT @ v,
    "heads-permuted-twice": lambda w, v: w.permute(1, 0, 2, 3).permute(1, 0, 2, 3) @ v,
    "transposed-around-views": lambda w, v: w.mT.detach().clone().mT @ v,
    "views-then-swapped-back": lambda w, v: w.view(6, 4, 4).view(2, 3, 4, 4).mT.mT @ v,
}


def _swapped_views(w: lucid.Tensor, view: Callable[[lucid.Tensor], lucid.Tensor]) -> lucid.Tensor:
    return view(w.mT).mT


# Views of a permuted value: the order can no longer be told, so the left operand is guarded.
_FUSED |= {
    "swapped-unsqueeze": lambda w, v: _swapped_views(w, lambda t: t.unsqueeze(0).squeeze(0)) @ v,
    "swapped-view": lambda w, v: _swapped_views(w, lambda t: t.view(*t.shape)) @ v,
    "swapped-flatten": lambda w, v: (
        _swapped_views(w, lambda t: t.flatten(0, 1).reshape(*t.shape)) @ v
    ),
    "permuted-reshaped-back": lambda w, v: (
        w.permute(1, 0, 2, 3).reshape(6, 4, 4).reshape(3, 2, 4, 4).permute(1, 0, 2, 3) @ v
    ),
    "one-input-cat": lambda w, v: lucid.cat([w], 0) @ v,
    "swapped-cat": lambda w, v: _swapped_views(w, lambda t: lucid.cat([t], 0)) @ v,
    "one-input-stack": lambda w, v: lucid.stack([w], 0).squeeze(0) @ v,
    "zero-pad": lambda w, v: F.pad(w, (0, 0)) @ v,
    "zero-roll": lambda w, v: lucid.roll(w, 0, 0) @ v,
    "swapped-zero-roll": lambda w, v: _swapped_views(w, lambda t: lucid.roll(t, 0, 0)) @ v,
}

_OTHER_RANKS: dict[str, tuple[tuple[int, ...], Fn]] = {
    "rank3-swapped-view": (
        (3, 4, 4),
        lambda w, v: _swapped_views(w, lambda t: t.view(*t.shape)) @ v,
    ),
    "rank3-permuted-twice": ((3, 4, 4), lambda w, v: w.permute(0, 2, 1).permute(0, 2, 1) @ v),
    "rank5-permuted-reshaped-back": (
        (2, 2, 3, 4, 4),
        lambda w, v: (
            w.permute(0, 2, 1, 3, 4)
            .reshape(6, 2, 4, 4)
            .reshape(2, 3, 2, 4, 4)
            .permute(0, 2, 1, 3, 4)
            @ v
        ),
    ),
    "rank5-swapped-flatten": (
        (2, 2, 3, 4, 4),
        lambda w, v: _swapped_views(w, lambda t: t.flatten(0, 2).reshape(*t.shape)) @ v,
    ),
}

# A view of transposed weights as the right operand must stay plain: transposing it for the
# guard would put the weights on the left.
_PLAIN_RIGHT: dict[str, Fn] = {
    "viewed-swapped-weights-second": lambda w, v: v.mT @ w.mT.view(*w.mT.shape),
    "both-operands-weights": lambda w, v: w.mT.view(*w.mT.shape) @ w.mT,
}


@pytest.mark.parametrize("name", _OTHER_RANKS)
def test_the_mark_survives_views_at_other_ranks(name: str, device_gpu_only: str) -> None:
    shape, chain = _OTHER_RANKS[name]
    assert "matmul_attn" in _labels(chain, device_gpu_only, shape)


@pytest.mark.parametrize("name", _PLAIN_RIGHT)
def test_viewed_transposed_weights_stay_plain_on_the_right(name: str, device_gpu_only: str) -> None:
    assert "matmul_attn" not in _labels(_PLAIN_RIGHT[name], device_gpu_only)


# MPSGraph does not fuse these, so marking them would only cost speed.  A transposed weights operand
# must stay unmarked: transposing it again would hand MPSGraph the fused form.
_UNFUSED: dict[str, Fn] = {
    "transposed-once": lambda w, v: w.mT @ v,
    "heads-permuted-once": lambda w, v: w.permute(1, 0, 2, 3) @ v.permute(1, 0, 2, 3),
    "by-transposed-weights": lambda w, v: v.mT @ w.mT,
    "times-one": lambda w, v: (w * 1.0) @ v,
    "plus-zero": lambda w, v: (w + 0) @ v,
    "flipped-twice": lambda w, v: w.flip(-1).flip(-1) @ v,
}


# Every op that ends in a matrix product MPSGraph fuses has to take the guarded form.
_CONSUMERS: dict[str, Fn] = {
    "linear": lambda w, v: F.linear(w, v[0, 0]),
    "linear-bias": lambda w, v: F.linear(w, v[0, 0], v[0, 0, 0]),
    "linear-relu": lambda w, v: F.relu(F.linear(w, v[0, 0], v[0, 0, 0])),
    "einsum": lambda w, v: lucid.einops.einsum("bhij,bhjd->bhid", w, v),
    "bmm": lambda w, v: lucid.bmm(w[:].view(6, 4, 4), v.view(6, 4, 4)),
    "tensordot-one-batch-axis": lambda w, v: lucid.tensordot(w.view(1, 24, 4), v[0, 0], dims=1),
    "inner-one-batch-axis": lambda w, v: lucid.linalg.inner(w.view(24, 4), v[0, 0]),
}

# Products MPSGraph does not fuse, which stay plain.
_PLAIN_CONSUMERS: dict[str, Fn] = {
    "tensordot-two-batch-axes": lambda w, v: lucid.tensordot(w, v[0, 0], dims=1),
    "inner-two-batch-axes": lambda w, v: lucid.linalg.inner(w, v[0, 0]),
    "inner-weights-second": lambda w, v: lucid.linalg.inner(v[0, 0], w.view(24, 4)),
}


@pytest.mark.parametrize("name", _CONSUMERS)
def test_every_fused_consumer_takes_the_guarded_form(name: str, device_gpu_only: str) -> None:
    assert "matmul_attn" in _labels(_CONSUMERS[name], device_gpu_only)


@pytest.mark.parametrize("name", _PLAIN_CONSUMERS)
def test_an_unfused_consumer_stays_plain(name: str, device_gpu_only: str) -> None:
    assert "matmul_attn" not in _labels(_PLAIN_CONSUMERS[name], device_gpu_only)


def test_linear_on_unmarked_input_is_the_same_graph_either_way(device_gpu_only: str) -> None:
    def fn(x: lucid.Tensor, weight: lucid.Tensor, bias: lucid.Tensor) -> lucid.Tensor:
        return F.linear(x, weight, bias)

    shapes = ((2, 4, 4), (3, 4), (3,))
    args = tuple(lucid.ones(*shape, device=device_gpu_only) for shape in shapes)
    guarded = emitted(Side(fn, args))
    _C_engine.compile.set_attention_workaround_state(0)
    assert emitted(Side(fn, args)) == guarded


@pytest.mark.parametrize("name", _FUSED)
def test_weights_mpsgraph_fuses_through_stay_marked(name: str, device_gpu_only: str) -> None:
    assert "matmul_attn" in _labels(_FUSED[name], device_gpu_only)


@pytest.mark.parametrize("name", _UNFUSED)
def test_weights_mpsgraph_does_not_fuse_through_are_unmarked(
    name: str, device_gpu_only: str
) -> None:
    assert "matmul_attn" not in _labels(_UNFUSED[name], device_gpu_only)
